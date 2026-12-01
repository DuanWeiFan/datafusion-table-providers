//! `read_mode = copy` (binary COPY) must return exactly what `read_mode = query` returns.

use std::sync::Arc;

use arrow::array::RecordBatch;
use datafusion::common::TableReference;
use datafusion::physical_plan::collect;
use datafusion::prelude::SessionContext;
use futures::TryStreamExt;

use datafusion_table_providers::sql::db_connection_pool::dbconnection::AsyncDbConnection;
use datafusion_table_providers::sql::db_connection_pool::postgrespool::PostgresConnectionPool;
use datafusion_table_providers::util::secrets::to_secret_map;
use datafusion_table_providers::UnsupportedTypeAction;
use datafusion_table_providers_postgres::conn::PostgresReadMode;
use datafusion_table_providers_postgres::PostgresTableFactory;

use crate::postgres::common;

const SETUP: &str = r"
CREATE TYPE copy_mood AS ENUM ('sad', 'ok', 'happy');
CREATE TYPE copy_pair AS (a INTEGER, b TEXT);

CREATE TABLE copy_types (
    id BIGINT PRIMARY KEY,
    small_col SMALLINT,
    int_col INTEGER,
    big_col BIGINT,
    numeric_col NUMERIC(10, 2),
    numeric_free_col NUMERIC,
    real_col REAL,
    double_col DOUBLE PRECISION,
    char_col CHAR(10),
    varchar_col VARCHAR(50),
    text_col TEXT,
    bytea_col BYTEA,
    date_col DATE,
    time_col TIME,
    timestamp_col TIMESTAMP,
    timestamptz_col TIMESTAMPTZ,
    interval_col INTERVAL,
    bool_col BOOLEAN,
    mood_col copy_mood,
    uuid_col UUID,
    json_col JSON,
    jsonb_col JSONB,
    int_array_col INTEGER[],
    text_array_col TEXT[],
    varchar_array_col VARCHAR(20)[],
    numeric_array_col NUMERIC(8, 3)[],
    pair_col copy_pair,
    money_col MONEY,
    point_col POINT
);

INSERT INTO copy_types
SELECT
    g,
    (g % 100)::smallint,
    g * 7,
    g::bigint * 1000000007,
    (g * 1.25)::numeric(10, 2),
    (g::numeric / 7),
    g * 0.5,
    g * 0.25,
    'c' || (g % 10),
    'varchar ' || g,
    repeat('t', g % 50),
    decode(lpad(to_hex(g), 8, '0'), 'hex'),
    DATE '2024-01-01' + g,
    TIME '00:00:00' + (g || ' seconds')::interval,
    TIMESTAMP '2024-01-01 00:00:00' + (g || ' minutes')::interval,
    TIMESTAMPTZ '2024-01-01 00:00:00+00' + (g || ' minutes')::interval,
    (g || ' days ' || (g % 24) || ' hours')::interval,
    g % 2 = 0,
    (ARRAY['sad', 'ok', 'happy']::copy_mood[])[1 + g % 3],
    md5(g::text)::uuid,
    json_build_object('n', g, 's', 'x' || g),
    jsonb_build_object('n', g, 'list', jsonb_build_array(g, g + 1)),
    ARRAY[g, g + 1, g + 2],
    ARRAY['a' || g, 'b' || g],
    ARRAY['v' || g]::varchar(20)[],
    ARRAY[(g * 0.001)::numeric(8, 3), 1.5],
    ROW(g, 'pair ' || g)::copy_pair,
    (g * 1.11)::numeric::money,
    point(g, -g)
FROM generate_series(1, 9999) g;

-- A row of NULLs.
INSERT INTO copy_types (id) VALUES (10000);
";

async fn pool(port: u16, read_mode: &str) -> Arc<PostgresConnectionPool> {
    let mut params = common::get_pg_params(port);
    params.insert("read_mode".to_string(), read_mode.to_string());
    Arc::new(
        PostgresConnectionPool::new(to_secret_map(params))
            .await
            .expect("Postgres connection pool should be created")
            .with_unsupported_type_action(UnsupportedTypeAction::String),
    )
}

async fn read(
    pool: &PostgresConnectionPool,
    sql: &str,
    schema: Option<arrow::datatypes::SchemaRef>,
) -> Result<Vec<RecordBatch>, String> {
    let conn = pool.connect_direct().await.map_err(|e| e.to_string())?;
    let stream = conn
        .query_arrow(sql, &[], schema)
        .await
        .map_err(|e| e.to_string())?;
    stream.try_collect().await.map_err(|e| e.to_string())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_postgres_copy_read_mode_matches_query_mode() {
    let port = crate::get_random_port();
    let container = common::start_postgres_docker_container(port)
        .await
        .expect("Postgres container to start");

    let query_pool = pool(port, "query").await;
    let copy_pool = pool(port, "copy").await;
    assert_eq!(query_pool.read_mode(), PostgresReadMode::Query);
    assert_eq!(copy_pool.read_mode(), PostgresReadMode::Copy);

    query_pool
        .connect_direct()
        .await
        .expect("connection")
        .conn
        .batch_execute(SETUP)
        .await
        .expect("setup");

    // COPY can't wrap SHOW, so this only works in query mode: proof the COPY path runs.
    assert!(read(&query_pool, "SHOW server_version", None).await.is_ok());
    let copy_show = read(&copy_pool, "SHOW server_version", None).await;
    assert!(copy_show.is_err(), "copy mode should send COPY (SHOW …)");

    let schema = query_pool
        .connect_direct()
        .await
        .expect("connection")
        .with_unsupported_type_action(UnsupportedTypeAction::String)
        .get_schema(&TableReference::bare("copy_types"))
        .await
        .expect("schema");

    for sql in [
        "SELECT * FROM copy_types ORDER BY id",
        "SELECT id, numeric_col, jsonb_col FROM copy_types WHERE id % 3 = 0 OR id = 10000 ORDER BY id",
        "SELECT * FROM copy_types WHERE id < 0",
        "SELECT * FROM copy_types ORDER BY id LIMIT 5;",
    ] {
        let from_query = read(&query_pool, sql, None).await.expect(sql);
        let from_copy = read(&copy_pool, sql, None).await.expect(sql);
        assert_eq!(from_query, from_copy, "{sql}");
    }

    // With the table's schema projected (the path SqlExec uses).
    let sql = "SELECT * FROM copy_types ORDER BY id";
    let from_query = read(&query_pool, sql, Some(Arc::clone(&schema)))
        .await
        .expect(sql);
    let from_copy = read(&copy_pool, sql, Some(Arc::clone(&schema)))
        .await
        .expect(sql);
    assert_eq!(from_query, from_copy);
    let rows: usize = from_copy.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 10_000);
    assert!(from_copy.len() > 1, "expected several batches");

    // Parameterised queries fall back to query mode even on a COPY pool.
    let conn = copy_pool.connect_direct().await.expect("connection");
    let batches: Vec<RecordBatch> = conn
        .query_arrow("SELECT id FROM copy_types WHERE id = $1", &[&5_i64], None)
        .await
        .expect("parameterised query")
        .try_collect()
        .await
        .expect("batches");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);

    // End to end through DataFusion.
    let ctx_query = SessionContext::new();
    let ctx_copy = SessionContext::new();
    for (ctx, pool) in [(&ctx_query, &query_pool), (&ctx_copy, &copy_pool)] {
        let provider = PostgresTableFactory::new(Arc::clone(pool))
            .table_provider(TableReference::bare("copy_types"))
            .await
            .expect("table provider");
        ctx.register_table("copy_types", provider)
            .expect("register");
    }
    let sql = "SELECT id, text_col, timestamptz_col, int_array_col FROM copy_types WHERE bool_col ORDER BY id";
    let plan_query = ctx_query
        .sql(sql)
        .await
        .expect(sql)
        .create_physical_plan()
        .await
        .expect(sql);
    let plan_copy = ctx_copy
        .sql(sql)
        .await
        .expect(sql)
        .create_physical_plan()
        .await
        .expect(sql);
    assert_eq!(
        collect(plan_query, ctx_query.task_ctx()).await.expect(sql),
        collect(plan_copy, ctx_copy.task_ctx()).await.expect(sql),
    );

    container
        .remove()
        .await
        .expect("to stop postgres container");
}
