//! Benchmark: Postgres → Parquet export with each read mode and partition count.
//!
//! Compares `read_mode` `query` vs `copy` and 1 vs N ctid partitions, on a narrow and a
//! wide table, by exporting `SELECT * FROM <table>` to Parquet with `write_parquet`.
//!
//! ```bash
//! docker run -d --name pg-bench -e POSTGRES_PASSWORD=bench -p 5433:5432 --shm-size=1g postgres:16
//! cargo run --release -p datafusion-table-providers --example postgres_read_bench --features postgres
//! ```
//!
//! Settings (environment variables):
//! - `PG_BENCH_HOST` / `PG_BENCH_PORT` / `PG_BENCH_USER` / `PG_BENCH_PASS` / `PG_BENCH_DB`
//!   (default `localhost` / `5433` / `postgres` / `bench` / `postgres`)
//! - `PG_BENCH_ROWS`: rows per table, created on first run (default 2,000,000)
//! - `PG_BENCH_PARTITIONS`: comma-separated partition counts (default `1,4,8`)
//! - `PG_BENCH_RUNS`: runs per configuration; the median is reported (default 3)

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion::common::TableReference;
use datafusion::dataframe::DataFrameWriteOptions;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_table_providers::postgres::{PostgresScanPartitioning, PostgresTableFactory};
use datafusion_table_providers::sql::db_connection_pool::postgrespool::PostgresConnectionPool;
use datafusion_table_providers::util::secrets::to_secret_map;

fn env(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn params(pool_size: usize, read_mode: &str) -> HashMap<String, String> {
    HashMap::from([
        ("host".to_string(), env("PG_BENCH_HOST", "localhost")),
        ("port".to_string(), env("PG_BENCH_PORT", "5433")),
        ("user".to_string(), env("PG_BENCH_USER", "postgres")),
        ("pass".to_string(), env("PG_BENCH_PASS", "bench")),
        ("db".to_string(), env("PG_BENCH_DB", "postgres")),
        ("sslmode".to_string(), "disable".to_string()),
        ("connection_pool_size".to_string(), pool_size.to_string()),
        ("read_mode".to_string(), read_mode.to_string()),
    ])
}

async fn setup(rows: u64) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let pool = PostgresConnectionPool::new(to_secret_map(params(2, "query"))).await?;
    let conn = pool.connect_direct().await?;

    let wide_columns: String = (0..10)
        .map(|i| format!(", i{i} INTEGER, b{i} BIGINT, d{i} DOUBLE PRECISION, t{i} TEXT"))
        .collect();
    let wide_values: String = (0..10)
        .map(|i| format!(", g + {i}, g * {i}, g / ({i} + 1.5), 'text ' || g || ' {i}'"))
        .collect();

    for (table, create, insert) in [
        (
            "bench_narrow",
            "CREATE TABLE bench_narrow (id BIGINT, a INTEGER, b DOUBLE PRECISION)".to_string(),
            format!("INSERT INTO bench_narrow SELECT g, g % 1000, g * 0.5 FROM generate_series(1, {rows}) g"),
        ),
        (
            "bench_wide",
            format!("CREATE TABLE bench_wide (id BIGINT{wide_columns})"),
            format!("INSERT INTO bench_wide SELECT g{wide_values} FROM generate_series(1, {rows}) g"),
        ),
    ] {
        let existing: i64 = conn
            .conn
            .query_one(
                "SELECT count(*) FROM pg_class WHERE relname = $1 AND relkind = 'r'",
                &[&table],
            )
            .await?
            .get(0);
        if existing > 0 {
            let count: i64 = conn
                .conn
                .query_one(&format!("SELECT count(*) FROM {table}"), &[])
                .await?
                .get(0);
            if u64::try_from(count)? == rows {
                continue;
            }
            conn.conn.batch_execute(&format!("DROP TABLE {table}")).await?;
        }
        println!("creating {table} ({rows} rows)…");
        conn.conn.batch_execute(&create).await?;
        conn.conn.batch_execute(&insert).await?;
        conn.conn.batch_execute(&format!("VACUUM ANALYZE {table}")).await?;
    }
    Ok(())
}

async fn export_once(
    table: &str,
    read_mode: &str,
    partitions: usize,
) -> Result<Duration, Box<dyn std::error::Error + Send + Sync>> {
    let pool = Arc::new(
        PostgresConnectionPool::new(to_secret_map(params(partitions + 1, read_mode))).await?,
    );
    let mut factory = PostgresTableFactory::new(pool);
    if partitions > 1 {
        factory = factory
            .with_scan_partitioning(PostgresScanPartitioning::Ctid)
            .with_max_scan_partitions(partitions);
    }
    let ctx = SessionContext::new_with_config(
        SessionConfig::new().with_target_partitions(partitions.max(1)),
    );
    ctx.register_table(
        "t",
        factory.table_provider(TableReference::bare(table)).await?,
    )?;

    let out = tempfile::tempdir()?;
    let started = Instant::now();
    ctx.sql("SELECT * FROM t")
        .await?
        .write_parquet(
            out.path().to_str().ok_or("temp path")?,
            DataFrameWriteOptions::new(),
            None,
        )
        .await?;
    Ok(started.elapsed())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let rows: u64 = env("PG_BENCH_ROWS", "2000000").parse()?;
    let runs: usize = env("PG_BENCH_RUNS", "3").parse()?;
    let partition_counts: Vec<usize> = env("PG_BENCH_PARTITIONS", "1,4,8")
        .split(',')
        .map(|p| p.trim().parse())
        .collect::<Result<_, _>>()?;

    setup(rows).await?;

    println!("| table | read_mode | partitions | median s | rows/s |");
    println!("|---|---|---:|---:|---:|");
    for table in ["bench_narrow", "bench_wide"] {
        for read_mode in ["query", "copy"] {
            for &partitions in &partition_counts {
                let mut times = Vec::with_capacity(runs);
                for _ in 0..runs {
                    times.push(export_once(table, read_mode, partitions).await?);
                }
                times.sort();
                let median = times[times.len() / 2].as_secs_f64();
                #[allow(clippy::cast_precision_loss)]
                let rate = rows as f64 / median;
                println!("| {table} | {read_mode} | {partitions} | {median:.2} | {rate:.0} |");
            }
        }
    }
    Ok(())
}
