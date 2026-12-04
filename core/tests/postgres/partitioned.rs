//! Partitioned (ctid range) scans against a real Postgres server.

use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::Int64Array;
use async_trait::async_trait;
use datafusion::catalog::TableProvider;
use datafusion::common::TableReference;
use datafusion::error::Result as DataFusionResult;
use datafusion::execution::context::SessionContext;
use datafusion::physical_plan::{collect, displayable, ExecutionPlan};
use datafusion::prelude::SessionConfig;
use datafusion::sql::sqlparser::dialect::PostgreSqlDialect as ParserPostgreSqlDialect;
use datafusion::sql::unparser::dialect::PostgreSqlDialect;
use futures::StreamExt;

use datafusion_table_providers::postgres::DynPostgresConnectionPool;
use datafusion_table_providers::sql::db_connection_pool::postgrespool::PostgresConnectionPool;
use datafusion_table_providers::sql::sql_provider_datafusion::{
    ScanPartitioner, SharedParserDialect, SqlTable,
};
use datafusion_table_providers::util::secrets::to_secret_map;
use datafusion_table_providers_postgres::partition::{PgCtidPartitioner, PgPrimaryKeyPartitioner};
use datafusion_table_providers_postgres::{PostgresScanPartitioning, PostgresTableFactory};

use crate::postgres::common;

const ROWS: i64 = 300_000;
const TARGET_PARTITIONS: usize = 4;

async fn make_pool(port: u16, size: u32) -> Arc<PostgresConnectionPool> {
    let mut params = common::get_pg_params(port);
    params.insert("connection_pool_size".to_string(), size.to_string());
    Arc::new(
        PostgresConnectionPool::new(to_secret_map(params))
            .await
            .expect("Postgres connection pool should be created"),
    )
}

async fn execute(pool: &PostgresConnectionPool, sql: &str) {
    let conn = pool.connect_direct().await.expect("connection");
    conn.conn.batch_execute(sql).await.expect(sql);
}

async fn seed(pool: &PostgresConnectionPool) {
    execute(
        pool,
        &format!(
            "CREATE TABLE part_big (id BIGINT PRIMARY KEY, grp INT NOT NULL, payload TEXT NOT NULL);
             INSERT INTO part_big SELECT g, g % 10, repeat('x', 100) FROM generate_series(1, {ROWS}) g;
             CREATE TABLE part_small (id BIGINT PRIMARY KEY);
             INSERT INTO part_small SELECT g FROM generate_series(1, 10) g;
             CREATE VIEW part_view AS SELECT id, grp FROM part_big;"
        ),
    )
    .await;
}

fn make_ctx(target_partitions: usize) -> SessionContext {
    SessionContext::new_with_config(SessionConfig::new().with_target_partitions(target_partitions))
}

async fn sql_table(
    pool: &Arc<PostgresConnectionPool>,
    table: &str,
    partitioner: Arc<dyn ScanPartitioner>,
) -> Arc<dyn TableProvider> {
    let dyn_pool: Arc<DynPostgresConnectionPool> =
        Arc::clone(pool) as Arc<DynPostgresConnectionPool>;
    Arc::new(
        SqlTable::new("postgres", &dyn_pool, TableReference::bare(table))
            .await
            .expect("table provider")
            .with_dialect(Arc::new(PostgreSqlDialect {}))
            .with_partitioner(partitioner),
    )
}

fn ctid(pool: &Arc<PostgresConnectionPool>) -> Arc<dyn ScanPartitioner> {
    Arc::new(PgCtidPartitioner::new(Arc::clone(pool)))
}

/// The partition count of the plan's `SqlExec`, or `None` if there is no `SqlExec`.
fn sql_exec_partitions(plan: &Arc<dyn ExecutionPlan>) -> Option<usize> {
    let text = displayable(plan.as_ref()).indent(false).to_string();
    let line = text.lines().find(|line| line.contains("SqlExec"))?;
    match line.split_once("SqlExec partitions=") {
        Some((_, rest)) => rest.split_whitespace().next()?.parse().ok(),
        None => Some(1),
    }
}

async fn plan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    ctx.sql(sql)
        .await
        .expect(sql)
        .create_physical_plan()
        .await
        .expect(sql)
}

async fn int64_column(ctx: &SessionContext, sql: &str) -> Vec<i64> {
    let plan = plan(ctx, sql).await;
    let batches = collect(plan, ctx.task_ctx()).await.expect(sql);
    let mut values = Vec::new();
    for batch in batches {
        let column = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64 column");
        values.extend((0..column.len()).map(|i| column.value(i)));
    }
    values.sort_unstable();
    values
}

async fn active_queries_containing(pool: &PostgresConnectionPool, marker: &str) -> i64 {
    let conn = pool.connect_direct().await.expect("connection");
    conn.conn
        .query_one(
            "SELECT count(*) FROM pg_stat_activity \
             WHERE state = 'active' AND pid <> pg_backend_pid() AND position($1 in query) > 0",
            &[&marker],
        )
        .await
        .expect("pg_stat_activity")
        .get(0)
}

/// Each partition sleeps `seconds` before returning its rows.
#[derive(Debug)]
struct SleepingPartitioner {
    seconds: u32,
}

#[async_trait]
impl ScanPartitioner for SleepingPartitioner {
    async fn partition_predicates(
        &self,
        _table: &TableReference,
        target: usize,
    ) -> DataFusionResult<Vec<String>> {
        Ok((0..target)
            .map(|i| {
                format!(
                    "\"id\" % {target} = {i} AND (SELECT 1 FROM pg_sleep({})) = 1",
                    self.seconds
                )
            })
            .collect())
    }

    fn parser_dialect(&self) -> SharedParserDialect {
        Arc::new(ParserPostgreSqlDialect {})
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_postgres_partitioned_scans() {
    let port = crate::get_random_port();
    let container = common::start_postgres_docker_container(port)
        .await
        .expect("Postgres container to start");

    let pool = make_pool(port, 8).await;
    seed(&pool).await;
    let expected_ids: Vec<i64> = (1..=ROWS).collect();

    // Full scan: split into ctid ranges, same rows as an unpartitioned read.
    let ctx = make_ctx(TARGET_PARTITIONS);
    ctx.register_table("part_big", sql_table(&pool, "part_big", ctid(&pool)).await)
        .expect("register");
    // ctid ranges need Postgres 14+ (TID Range Scan); before that the partitioner
    // turns itself off and the scan runs as one query.
    let ctid_supported = pool.server_version_num().unwrap_or(0) >= 140_000;
    let ctid_partitions = |n: usize| if ctid_supported { n } else { 1 };
    let full = plan(&ctx, "SELECT id FROM part_big").await;
    assert_eq!(
        sql_exec_partitions(&full),
        Some(ctid_partitions(TARGET_PARTITIONS))
    );
    let verbose = displayable(full.as_ref()).indent(true).to_string();
    assert_eq!(
        verbose.contains("ctid"),
        ctid_supported,
        "partition predicates in EXPLAIN VERBOSE:\n{verbose}"
    );
    assert_eq!(
        int64_column(&ctx, "SELECT id FROM part_big").await,
        expected_ids
    );

    // Pushed-down filters are kept in every partition.
    let filtered = int64_column(&ctx, "SELECT id FROM part_big WHERE grp = 3 OR id < 100").await;
    let expected: Vec<i64> = (1..=ROWS).filter(|id| id % 10 == 3 || *id < 100).collect();
    assert_eq!(filtered, expected);

    // Aggregate over a partitioned scan. (`COUNT(*)`, an empty projection, fails on
    // SqlTable without federation regardless of partitioning: the physical schema is
    // `SELECT 1`'s one column, the logical one has none.)
    assert_eq!(
        int64_column(&ctx, "SELECT count(id) FROM part_big").await,
        vec![ROWS]
    );

    // LIMIT: one partition.
    let limited = plan(&ctx, "SELECT id FROM part_big LIMIT 10").await;
    assert_eq!(sql_exec_partitions(&limited), Some(1));
    assert_eq!(
        int64_column(&ctx, "SELECT id FROM part_big LIMIT 10")
            .await
            .len(),
        10
    );

    // A table smaller than two partitions' worth of pages, and a view: one partition.
    ctx.register_table(
        "part_small",
        sql_table(&pool, "part_small", ctid(&pool)).await,
    )
    .expect("register");
    ctx.register_table(
        "part_view",
        sql_table(&pool, "part_view", ctid(&pool)).await,
    )
    .expect("register");
    assert_eq!(
        sql_exec_partitions(&plan(&ctx, "SELECT id FROM part_small").await),
        Some(1)
    );
    assert_eq!(
        sql_exec_partitions(&plan(&ctx, "SELECT id FROM part_view").await),
        Some(1)
    );
    assert_eq!(
        int64_column(&ctx, "SELECT id FROM part_view").await,
        expected_ids
    );

    // A pool of 2 leaves room for 1 partition only.
    let small_pool = make_pool(port, 2).await;
    let small_ctx = make_ctx(TARGET_PARTITIONS);
    small_ctx
        .register_table(
            "part_big",
            sql_table(&small_pool, "part_big", ctid(&small_pool)).await,
        )
        .expect("register");
    assert_eq!(
        sql_exec_partitions(&plan(&small_ctx, "SELECT id FROM part_big").await),
        Some(1)
    );

    // Through PostgresTableFactory (federation-wrapped provider, no federation optimizer).
    let factory = PostgresTableFactory::new(Arc::clone(&pool))
        .with_scan_partitioning(PostgresScanPartitioning::Ctid)
        .with_max_scan_partitions(3);
    let factory_ctx = make_ctx(TARGET_PARTITIONS);
    factory_ctx
        .register_table(
            "part_big",
            factory
                .table_provider(TableReference::bare("part_big"))
                .await
                .expect("table provider"),
        )
        .expect("register");
    assert_eq!(
        sql_exec_partitions(&plan(&factory_ctx, "SELECT id FROM part_big").await),
        Some(ctid_partitions(3))
    );
    assert_eq!(
        int64_column(&factory_ctx, "SELECT id FROM part_big").await,
        expected_ids
    );

    // With the federation optimizer, the whole query is pushed down as one query.
    let federated_ctx =
        SessionContext::new_with_state(datafusion_federation::default_session_state());
    federated_ctx
        .register_table(
            "part_big",
            factory
                .table_provider(TableReference::bare("part_big"))
                .await
                .expect("table provider"),
        )
        .expect("register");
    let federated = plan(&federated_ctx, "SELECT id FROM part_big").await;
    assert_ne!(
        sql_exec_partitions(&federated),
        Some(3),
        "federated plan should not be partitioned"
    );
    assert_eq!(
        int64_column(&federated_ctx, "SELECT id FROM part_big").await,
        expected_ids
    );

    // Partitions run in parallel, each on its own connection.
    let sleepy = sql_table(
        &pool,
        "part_big",
        Arc::new(SleepingPartitioner { seconds: 2 }),
    )
    .await;
    let sleepy_ctx = make_ctx(TARGET_PARTITIONS);
    sleepy_ctx
        .register_table("sleepy", sleepy)
        .expect("register");
    let sleepy_plan = plan(&sleepy_ctx, "SELECT id FROM sleepy").await;
    assert_eq!(sql_exec_partitions(&sleepy_plan), Some(TARGET_PARTITIONS));
    let started = Instant::now();
    let run = tokio::spawn(collect(sleepy_plan, sleepy_ctx.task_ctx()));
    tokio::time::sleep(Duration::from_millis(1000)).await;
    assert_eq!(
        active_queries_containing(&pool, "pg_sleep(2)").await,
        i64::try_from(TARGET_PARTITIONS).unwrap(),
        "all partitions should be running at once"
    );
    let batches = run.await.expect("join").expect("collect");
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, usize::try_from(ROWS).unwrap());
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "4 partitions sleeping 2s each took {:?}; they ran one after another",
        started.elapsed()
    );

    // Dropping a partition stream early cancels its server-side query.
    let stuck = sql_table(
        &pool,
        "part_big",
        Arc::new(SleepingPartitioner { seconds: 30 }),
    )
    .await;
    let stuck_ctx = make_ctx(2);
    stuck_ctx.register_table("stuck", stuck).expect("register");
    let stuck_plan = plan(&stuck_ctx, "SELECT id FROM stuck").await;
    let stuck_exec = find_sql_exec(&stuck_plan);
    let mut stream = stuck_exec
        .execute(0, stuck_ctx.task_ctx())
        .expect("execute");
    assert!(
        tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .is_err(),
        "the sleeping partition shouldn't return rows yet"
    );
    assert_eq!(active_queries_containing(&pool, "pg_sleep(30)").await, 1);
    drop(stream);
    let deadline = Instant::now() + Duration::from_secs(5);
    while active_queries_containing(&pool, "pg_sleep(30)").await > 0 {
        assert!(
            Instant::now() < deadline,
            "the abandoned query should have been cancelled"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // The pool still works afterwards.
    assert_eq!(
        int64_column(&ctx, "SELECT count(id) FROM part_big").await,
        vec![ROWS]
    );

    container
        .remove()
        .await
        .expect("to stop postgres container");
}

/// The `SqlExec` leaf of a plan.
fn find_sql_exec(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    if plan.name() == "SqlExec" {
        return Arc::clone(plan);
    }
    plan.children()
        .into_iter()
        .find_map(|child| {
            let found = find_sql_exec(child);
            (found.name() == "SqlExec").then_some(found)
        })
        .unwrap_or_else(|| Arc::clone(plan))
}

async fn count_sessions_in_transaction(pool: &PostgresConnectionPool) -> i64 {
    let conn = pool.connect_direct().await.expect("connection");
    conn.conn
        .query_one(
            "SELECT count(*) FROM pg_stat_activity \
             WHERE state LIKE 'idle in transaction%' AND pid <> pg_backend_pid()",
            &[],
        )
        .await
        .expect("pg_stat_activity")
        .get(0)
}

/// Waits up to 5s for every session to leave its transaction.
async fn assert_no_open_transactions(pool: &PostgresConnectionPool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let open = count_sessions_in_transaction(pool).await;
        if open == 0 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{open} sessions still idle in a transaction"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Runs `plan`'s scan partition by partition: starts partition 0 and reads one batch
/// (so a snapshot scan has taken its snapshot), runs `insert`, then reads everything.
/// Returns the number of rows read. New rows go to the last partition (highest keys).
async fn rows_inserting_mid_run(
    plan: &Arc<dyn ExecutionPlan>,
    ctx: &SessionContext,
    pool: &PostgresConnectionPool,
    insert: &str,
) -> usize {
    let exec = find_sql_exec(plan);
    let task_ctx = ctx.task_ctx();
    let mut first = exec.execute(0, Arc::clone(&task_ctx)).expect("execute");
    let mut rows = first
        .next()
        .await
        .expect("a batch")
        .expect("first batch")
        .num_rows();
    execute(pool, insert).await;
    while let Some(batch) = first.next().await {
        rows += batch.expect("batch").num_rows();
    }
    for partition in 1..exec.properties().partitioning.partition_count() {
        let mut stream = exec
            .execute(partition, Arc::clone(&task_ctx))
            .expect("execute");
        while let Some(batch) = stream.next().await {
            rows += batch.expect("batch").num_rows();
        }
    }
    rows
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_postgres_primary_key_partitions_and_snapshots() {
    let port = crate::get_random_port();
    let container = common::start_postgres_docker_container(port)
        .await
        .expect("Postgres container to start");

    let pool = make_pool(port, 8).await;
    execute(
        &pool,
        &format!(
            "CREATE TABLE pk_stats (id BIGINT PRIMARY KEY, payload TEXT NOT NULL) WITH (autovacuum_enabled = false);
             INSERT INTO pk_stats SELECT g, repeat('x', 100) FROM generate_series(1, {ROWS}) g;
             CREATE TABLE pk_nostats (id BIGINT PRIMARY KEY, payload TEXT NOT NULL) WITH (autovacuum_enabled = false);
             INSERT INTO pk_nostats SELECT g * 3, repeat('x', 100) FROM generate_series(1, {ROWS}) g;
             CREATE TABLE pk_uuid (id UUID PRIMARY KEY, n BIGINT NOT NULL, payload TEXT NOT NULL) WITH (autovacuum_enabled = false);
             INSERT INTO pk_uuid SELECT md5(g::text)::uuid, g, repeat('x', 100) FROM generate_series(1, {ROWS}) g;
             CREATE TABLE pk_uuid_nostats (id UUID PRIMARY KEY, n BIGINT NOT NULL, payload TEXT NOT NULL) WITH (autovacuum_enabled = false);
             INSERT INTO pk_uuid_nostats SELECT md5(g::text)::uuid, g, repeat('x', 100) FROM generate_series(1, {ROWS}) g;
             CREATE TABLE pk_two_cols (a BIGINT, b BIGINT, payload TEXT NOT NULL, PRIMARY KEY (a, b)) WITH (autovacuum_enabled = false);
             INSERT INTO pk_two_cols SELECT g, g, repeat('x', 100) FROM generate_series(1, {ROWS}) g;
             CREATE TABLE pk_none (id BIGINT NOT NULL, payload TEXT NOT NULL) WITH (autovacuum_enabled = false);
             INSERT INTO pk_none SELECT g, repeat('x', 100) FROM generate_series(1, {ROWS}) g;
             ANALYZE pk_stats;
             ANALYZE pk_uuid;
             CREATE TABLE snap (id BIGINT PRIMARY KEY, payload TEXT NOT NULL);
             INSERT INTO snap SELECT g, repeat('x', 100) FROM generate_series(1, {ROWS}) g;"
        ),
    )
    .await;
    let expected_ids: Vec<i64> = (1..=ROWS).collect();
    let pk = |pool: &Arc<PostgresConnectionPool>| -> Arc<dyn ScanPartitioner> {
        Arc::new(PgPrimaryKeyPartitioner::new(Arc::clone(pool)))
    };

    let ctx = make_ctx(TARGET_PARTITIONS);
    for table in [
        "pk_stats",
        "pk_nostats",
        "pk_uuid",
        "pk_uuid_nostats",
        "pk_two_cols",
        "pk_none",
    ] {
        ctx.register_table(table, sql_table(&pool, table, pk(&pool)).await)
            .expect("register");
    }

    // Histogram bounds (after ANALYZE).
    let stats_plan = plan(&ctx, "SELECT id FROM pk_stats").await;
    assert_eq!(sql_exec_partitions(&stats_plan), Some(TARGET_PARTITIONS));
    let verbose = displayable(stats_plan.as_ref()).indent(true).to_string();
    assert!(
        verbose.contains("::bigint"),
        "typed key bounds in:\n{verbose}"
    );
    assert_eq!(
        int64_column(&ctx, "SELECT id FROM pk_stats").await,
        expected_ids
    );
    let filtered = int64_column(
        &ctx,
        "SELECT id FROM pk_stats WHERE id BETWEEN 1000 AND 2000 OR id > 299990",
    )
    .await;
    let expected: Vec<i64> = (1..=ROWS)
        .filter(|id| (1000..=2000).contains(id) || *id > 299_990)
        .collect();
    assert_eq!(filtered, expected);

    // No statistics, integer key: min/max split.
    assert_eq!(
        sql_exec_partitions(&plan(&ctx, "SELECT id FROM pk_nostats").await),
        Some(TARGET_PARTITIONS)
    );
    let tripled: Vec<i64> = (1..=ROWS).map(|g| g * 3).collect();
    assert_eq!(
        int64_column(&ctx, "SELECT id FROM pk_nostats").await,
        tripled
    );

    // uuid key: partitioned with statistics, not without.
    assert_eq!(
        sql_exec_partitions(&plan(&ctx, "SELECT n FROM pk_uuid").await),
        Some(TARGET_PARTITIONS)
    );
    assert_eq!(
        int64_column(&ctx, "SELECT n FROM pk_uuid").await,
        expected_ids
    );
    assert_eq!(
        sql_exec_partitions(&plan(&ctx, "SELECT n FROM pk_uuid_nostats").await),
        Some(1)
    );

    // Multi-column key and no key: one query.
    assert_eq!(
        sql_exec_partitions(&plan(&ctx, "SELECT a FROM pk_two_cols").await),
        Some(1)
    );
    assert_eq!(
        sql_exec_partitions(&plan(&ctx, "SELECT id FROM pk_none").await),
        Some(1)
    );

    // Snapshot mode: once a run's first partition has started, rows committed later
    // aren't seen by any partition of that run. (The primary-key partitioner works on
    // every Postgres version; snapshots only apply to partitioned scans, since a single
    // query is consistent by itself.)
    let snap_ctx = make_ctx(TARGET_PARTITIONS);
    snap_ctx
        .register_table(
            "snap",
            sql_table(
                &pool,
                "snap",
                Arc::new(PgPrimaryKeyPartitioner::new(Arc::clone(&pool)).with_snapshot(true)),
            )
            .await,
        )
        .expect("register");
    let plain_ctx = make_ctx(TARGET_PARTITIONS);
    plain_ctx
        .register_table(
            "snap",
            sql_table(
                &pool,
                "snap",
                Arc::new(PgPrimaryKeyPartitioner::new(Arc::clone(&pool)).with_snapshot(false)),
            )
            .await,
        )
        .expect("register");

    let snapshot_plan = plan(&snap_ctx, "SELECT id FROM snap").await;
    let plain_plan = plan(&plain_ctx, "SELECT id FROM snap").await;
    assert_eq!(sql_exec_partitions(&snapshot_plan), Some(TARGET_PARTITIONS));
    assert_eq!(sql_exec_partitions(&plain_plan), Some(TARGET_PARTITIONS));
    assert_eq!(
        count_sessions_in_transaction(&pool).await,
        0,
        "planning a snapshot scan opens no transaction"
    );

    let rows = usize::try_from(ROWS).unwrap();
    let snapshot_rows = rows_inserting_mid_run(
        &snapshot_plan,
        &snap_ctx,
        &pool,
        &format!(
            "INSERT INTO snap SELECT g, 'new' FROM generate_series({}, {}) g",
            ROWS + 1,
            ROWS + 1000
        ),
    )
    .await;
    assert_eq!(
        snapshot_rows, rows,
        "snapshot scan saw rows inserted mid-run"
    );
    assert_no_open_transactions(&pool).await;

    let plain_rows = rows_inserting_mid_run(
        &plain_plan,
        &plain_ctx,
        &pool,
        &format!(
            "INSERT INTO snap SELECT g, 'new' FROM generate_series({}, {}) g",
            ROWS + 1001,
            ROWS + 2000
        ),
    )
    .await;
    assert_eq!(
        plain_rows,
        rows + 2000,
        "plain partitions read their own snapshots"
    );

    // Running the same plan again takes a fresh snapshot.
    let rerun_rows: usize = collect(Arc::clone(&snapshot_plan), snap_ctx.task_ctx())
        .await
        .expect("snapshot rerun")
        .iter()
        .map(|b| b.num_rows())
        .sum();
    assert_eq!(rerun_rows, rows + 2000);
    assert_no_open_transactions(&pool).await;

    // Snapshots are on by default through the factory: while a partition is running,
    // the coordinator sits idle in its transaction.
    let factory_ctx = make_ctx(TARGET_PARTITIONS);
    factory_ctx
        .register_table(
            "pk_stats",
            PostgresTableFactory::new(Arc::clone(&pool))
                .with_scan_partitioning(PostgresScanPartitioning::PrimaryKey)
                .table_provider(TableReference::bare("pk_stats"))
                .await
                .expect("table provider"),
        )
        .expect("register");
    let factory_plan = plan(&factory_ctx, "SELECT id FROM pk_stats").await;
    assert_eq!(sql_exec_partitions(&factory_plan), Some(TARGET_PARTITIONS));
    let mut stream = find_sql_exec(&factory_plan)
        .execute(0, factory_ctx.task_ctx())
        .expect("execute");
    assert!(stream.next().await.expect("a batch").is_ok());
    assert!(
        count_sessions_in_transaction(&pool).await >= 1,
        "default factory scan holds a snapshot"
    );
    drop(stream);
    drop(factory_plan);
    assert_no_open_transactions(&pool).await;
    assert_eq!(
        int64_column(&factory_ctx, "SELECT id FROM pk_stats").await,
        expected_ids
    );
    assert_no_open_transactions(&pool).await;

    // An abandoned snapshot partition rolls back; nothing stays in a transaction.
    let abandoned_plan = plan(&snap_ctx, "SELECT id FROM snap").await;
    let exec = find_sql_exec(&abandoned_plan);
    let mut stream = exec.execute(0, snap_ctx.task_ctx()).expect("execute");
    assert!(stream.next().await.expect("a batch").is_ok());
    assert!(
        count_sessions_in_transaction(&pool).await >= 1,
        "coordinator holds the snapshot"
    );
    drop(stream);
    drop(exec);
    drop(abandoned_plan);
    assert_no_open_transactions(&pool).await;

    // Every pooled connection is clean and usable afterwards.
    let used = int64_column(&ctx, "SELECT id FROM pk_stats").await;
    assert_eq!(used, expected_ids);

    container
        .remove()
        .await
        .expect("to stop postgres container");
}
