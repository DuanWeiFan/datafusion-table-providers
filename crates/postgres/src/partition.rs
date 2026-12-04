//! Partitioned scans for Postgres tables.
//!
//! [`PgCtidPartitioner`] splits a scan into ranges of the table's physical pages, using
//! `ctid` (the row's physical location). Postgres 14+ runs each range as a TID Range
//! Scan, which reads only those pages. That makes the partitions roughly equal in size
//! and needs no primary key.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use datafusion::common::TableReference;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;
use datafusion_table_providers_common::sql::sql_provider_datafusion::{
    ScanPartitioner, SharedParserDialect,
};

use crate::conn::{quote_pg_identifier, PostgresVariant};
use crate::pool::PostgresConnectionPool;

/// Tables smaller than two of these (8 KiB pages, so 16 MiB) aren't split. Each
/// partition gets at least this many pages.
pub const DEFAULT_MIN_PAGES_PER_PARTITION: u64 = 1024;

/// How long a table's size is reused before it's read from the catalog again.
pub const DEFAULT_CACHE_TTL: Duration = Duration::from_secs(60);

/// The first Postgres version with TID Range Scans (`server_version_num`). Before
/// that, every ctid range would scan the whole table.
const MIN_SERVER_VERSION_NUM: u32 = 140_000;

/// Splits scans of a Postgres table into ranges of physical pages (`ctid` ranges).
///
/// Partitions only plain tables and materialized views, only on Postgres 14+, and not
/// on Redshift. In every other case it returns no predicates and the scan runs as one
/// query.
///
/// The first range has no lower bound and the last has no upper bound, so rows on
/// pages added after the table size was read are still returned. Each partition
/// sees its own snapshot of the table, and an `UPDATE` writes the new row version
/// wherever there's room, possibly in another partition's range. So a row updated
/// during the scan may be missed (new version in a range read before the update) or
/// returned twice (old version read before the update, new version read after it).
#[derive(Debug)]
pub struct PgCtidPartitioner {
    pool: Arc<PostgresConnectionPool>,
    min_pages_per_partition: u64,
    cache_ttl: Duration,
    /// Per table: when it was read, and its size in pages (`None` = not partitionable).
    cache: Mutex<HashMap<TableReference, (Instant, Option<u64>)>>,
}

impl PgCtidPartitioner {
    #[must_use]
    pub fn new(pool: Arc<PostgresConnectionPool>) -> Self {
        Self {
            pool,
            min_pages_per_partition: DEFAULT_MIN_PAGES_PER_PARTITION,
            cache_ttl: DEFAULT_CACHE_TTL,
            cache: Mutex::default(),
        }
    }

    /// Sets the minimum number of 8 KiB pages per partition (default
    /// [`DEFAULT_MIN_PAGES_PER_PARTITION`]). At least 1.
    #[must_use]
    pub fn with_min_pages_per_partition(mut self, pages: u64) -> Self {
        self.min_pages_per_partition = pages.max(1);
        self
    }

    /// Sets how long a table's size is cached (default [`DEFAULT_CACHE_TTL`]).
    #[must_use]
    pub fn with_cache_ttl(mut self, ttl: Duration) -> Self {
        self.cache_ttl = ttl;
        self
    }

    /// Whether the server can run ctid range scans efficiently.
    fn server_supported(&self) -> bool {
        if self.pool.variant() != PostgresVariant::Default {
            tracing::debug!("ctid partitioning is off: not supported on Redshift");
            return false;
        }
        match self.pool.server_version_num() {
            Some(version) if version >= MIN_SERVER_VERSION_NUM => true,
            version => {
                tracing::debug!(
                    "ctid partitioning is off: needs Postgres 14+ (TID Range Scan), server_version_num is {version:?}"
                );
                false
            }
        }
    }

    /// The table's size in pages, or `None` if it isn't a plain table or materialized
    /// view (or doesn't exist).
    async fn relation_pages(&self, table: &TableReference) -> DataFusionResult<Option<u64>> {
        if let Some((read_at, pages)) = self.cache_get(table) {
            if read_at.elapsed() < self.cache_ttl {
                return Ok(pages);
            }
        }

        let conn = self
            .pool
            .connect_direct()
            .await
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        let row = conn
            .conn
            .query_opt(
                "SELECT c.relkind::text, \
                        (pg_relation_size(c.oid) / current_setting('block_size')::bigint)::bigint \
                 FROM pg_catalog.pg_class c \
                 WHERE c.oid = to_regclass($1)",
                &[&regclass_name(table)],
            )
            .await
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let pages = match row {
            None => None,
            Some(row) => {
                let relkind: String = row
                    .try_get(0)
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
                let pages: i64 = row
                    .try_get(1)
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
                match relkind.as_str() {
                    // Plain table or materialized view.
                    "r" | "m" => Some(u64::try_from(pages).unwrap_or(0)),
                    other => {
                        tracing::debug!(
                            "ctid partitioning is off for {table}: relkind {other:?} isn't a plain table"
                        );
                        None
                    }
                }
            }
        };

        self.cache_put(table, pages);
        Ok(pages)
    }

    fn cache_get(&self, table: &TableReference) -> Option<(Instant, Option<u64>)> {
        self.cache
            .lock()
            .ok()
            .and_then(|cache| cache.get(table).copied())
    }

    fn cache_put(&self, table: &TableReference, pages: Option<u64>) {
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(table.clone(), (Instant::now(), pages));
        }
    }
}

#[async_trait]
impl ScanPartitioner for PgCtidPartitioner {
    async fn partition_predicates(
        &self,
        table: &TableReference,
        target: usize,
    ) -> DataFusionResult<Vec<String>> {
        if target < 2 || !self.server_supported() {
            return Ok(vec![]);
        }
        let Some(pages) = self.relation_pages(table).await? else {
            return Ok(vec![]);
        };

        let by_size = usize::try_from(pages / self.min_pages_per_partition).unwrap_or(usize::MAX);
        let partitions = target.min(by_size);
        Ok(ctid_range_predicates(pages, partitions))
    }

    /// One connection is left free for other queries (and, in snapshot mode, for the
    /// connection that holds the snapshot).
    fn max_partitions(&self) -> Option<usize> {
        let max_size = usize::try_from(self.pool.max_size()).unwrap_or(usize::MAX);
        Some(max_size.saturating_sub(1))
    }

    fn parser_dialect(&self) -> SharedParserDialect {
        Arc::new(PostgreSqlDialect {})
    }
}

/// The `to_regclass` argument for a table: quoted identifiers, ignoring the catalog
/// (Postgres can't reference another database).
fn regclass_name(table: &TableReference) -> String {
    match table.schema() {
        Some(schema) => format!(
            "{}.{}",
            quote_pg_identifier(schema),
            quote_pg_identifier(table.table())
        ),
        None => quote_pg_identifier(table.table()),
    }
}

/// Splits pages `0..pages` into `partitions` equal ranges, as `ctid` predicates. The
/// first range is open below and the last open above. Returns no predicates when
/// `partitions < 2`.
#[must_use]
pub fn ctid_range_predicates(pages: u64, partitions: usize) -> Vec<String> {
    let partitions = u64::try_from(partitions)
        .unwrap_or(u64::MAX)
        .min(pages.max(1));
    if partitions < 2 {
        return vec![];
    }

    let bound = |i: u64| -> u64 {
        // pages * i / partitions without overflow.
        u64::try_from(u128::from(pages) * u128::from(i) / u128::from(partitions))
            .unwrap_or(u64::MAX)
    };
    let tid = |page: u64| format!("'({page},0)'::tid");

    (0..partitions)
        .map(|i| {
            let lower = (i > 0).then(|| format!("ctid >= {}", tid(bound(i))));
            let upper = (i + 1 < partitions).then(|| format!("ctid < {}", tid(bound(i + 1))));
            match (lower, upper) {
                (Some(lower), Some(upper)) => format!("{lower} AND {upper}"),
                (Some(only), None) | (None, Some(only)) => only,
                (None, None) => unreachable!("partitions >= 2"),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_cover_everything_without_overlap() {
        assert_eq!(
            ctid_range_predicates(3000, 3),
            vec![
                "ctid < '(1000,0)'::tid",
                "ctid >= '(1000,0)'::tid AND ctid < '(2000,0)'::tid",
                "ctid >= '(2000,0)'::tid",
            ]
        );
    }

    #[test]
    fn uneven_split() {
        assert_eq!(
            ctid_range_predicates(10, 3),
            vec![
                "ctid < '(3,0)'::tid",
                "ctid >= '(3,0)'::tid AND ctid < '(6,0)'::tid",
                "ctid >= '(6,0)'::tid",
            ]
        );
    }

    #[test]
    fn too_few_partitions_or_pages() {
        assert!(ctid_range_predicates(3000, 1).is_empty());
        assert!(ctid_range_predicates(3000, 0).is_empty());
        assert!(ctid_range_predicates(0, 4).is_empty());
        assert!(ctid_range_predicates(1, 4).is_empty());
        // Never more partitions than pages.
        assert_eq!(ctid_range_predicates(2, 8).len(), 2);
    }

    #[test]
    fn regclass_names_are_quoted() {
        assert_eq!(regclass_name(&TableReference::bare("Users")), "\"Users\"");
        assert_eq!(
            regclass_name(&TableReference::partial("my schema", "t\"x")),
            "\"my schema\".\"t\"\"x\""
        );
        assert_eq!(
            regclass_name(&TableReference::full("db", "public", "t")),
            "\"public\".\"t\""
        );
    }
}
