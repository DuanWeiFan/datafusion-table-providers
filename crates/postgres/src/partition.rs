//! Partitioned scans for Postgres tables.
//!
//! - [`PgCtidPartitioner`] splits a scan into ranges of the table's physical pages,
//!   using `ctid` (the row's physical location). Postgres 14+ runs each range as a TID
//!   Range Scan, which reads only those pages. Partitions are roughly equal in size and
//!   no primary key is needed.
//! - [`PgPrimaryKeyPartitioner`] splits a scan into ranges of a single-column primary
//!   key, using the column's `pg_stats` histogram (or its min/max for integer keys).
//!   It works on any Postgres version and suits scans whose filters use the key's index.
//!
//! By default both run every partition in one snapshot: when the scan starts, a
//! coordinator connection exports its snapshot and each partition imports it, so the
//! partitions together see the table as of one moment. The coordinator uses one more
//! connection while the scan runs, and snapshots can't be shared through PgBouncer in
//! transaction mode. `with_snapshot(false)` turns this off
//! ([`PgCtidPartitioner::with_snapshot`], [`PgPrimaryKeyPartitioner::with_snapshot`]);
//! each partition then reads its own snapshot, so a row updated during the scan can be
//! missed or returned twice.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use datafusion::common::TableReference;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;
use datafusion_table_providers_common::sql::sql_provider_datafusion::{
    ScanPartitioner, ScanSession, SharedParserDialect,
};

use crate::conn::{quote_pg_identifier, PostgresConnection, PostgresVariant};
use crate::pool::PostgresConnectionPool;

/// Tables smaller than two of these (8 KiB pages, so 16 MiB) aren't split. Each
/// partition gets at least this many pages.
pub const DEFAULT_MIN_PAGES_PER_PARTITION: u64 = 1024;

/// How long a table's catalog information is reused before it's read again.
pub const DEFAULT_CACHE_TTL: Duration = Duration::from_secs(60);

/// The first Postgres version with TID Range Scans (`server_version_num`). Before
/// that, every ctid range would scan the whole table.
const MIN_CTID_SERVER_VERSION_NUM: u32 = 140_000;

fn external(e: impl std::error::Error + Send + Sync + 'static) -> DataFusionError {
    DataFusionError::External(Box::new(e))
}

/// Catalog facts about a table, shared by the partitioners.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RelationInfo {
    schema: String,
    name: String,
    /// `pg_class.relkind`: `r` table, `m` materialized view, `p` partitioned table, ...
    relkind: String,
    /// Size in pages (`pg_relation_size / block_size`).
    pages: u64,
}

impl RelationInfo {
    fn is_plain(&self) -> bool {
        matches!(self.relkind.as_str(), "r" | "m")
    }

    /// The table as a quoted, schema-qualified SQL name.
    fn qualified_name(&self) -> String {
        format!(
            "{}.{}",
            quote_pg_identifier(&self.schema),
            quote_pg_identifier(&self.name)
        )
    }
}

/// Per-table cache of catalog lookups.
#[derive(Debug)]
struct CatalogCache<V> {
    ttl: Duration,
    entries: Mutex<HashMap<TableReference, (Instant, V)>>,
}

impl<V: Clone> CatalogCache<V> {
    fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            entries: Mutex::default(),
        }
    }

    fn get(&self, table: &TableReference) -> Option<V> {
        let entries = self.entries.lock().ok()?;
        let (read_at, value) = entries.get(table)?;
        (read_at.elapsed() < self.ttl).then(|| value.clone())
    }

    fn put(&self, table: &TableReference, value: V) {
        if let Ok(mut entries) = self.entries.lock() {
            entries.insert(table.clone(), (Instant::now(), value));
        }
    }
}

/// Looks up `table` in the catalog. `None` if it doesn't exist.
async fn relation_info(
    conn: &PostgresConnection,
    table: &TableReference,
) -> DataFusionResult<Option<RelationInfo>> {
    let row = conn
        .conn
        .query_opt(
            "SELECT n.nspname::text, c.relname::text, c.relkind::text, \
                    (pg_relation_size(c.oid) / current_setting('block_size')::bigint)::bigint \
             FROM pg_catalog.pg_class c \
             JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace \
             WHERE c.oid = to_regclass($1)",
            &[&regclass_name(table)],
        )
        .await
        .map_err(external)?;
    let Some(row) = row else {
        return Ok(None);
    };
    let pages: i64 = row.try_get(3).map_err(external)?;
    Ok(Some(RelationInfo {
        schema: row.try_get(0).map_err(external)?,
        name: row.try_get(1).map_err(external)?,
        relkind: row.try_get(2).map_err(external)?,
        pages: u64::try_from(pages).unwrap_or(0),
    }))
}

/// `min(target, pages / min_pages_per_partition)`: no partition smaller than the minimum.
fn partition_count(target: usize, pages: u64, min_pages_per_partition: u64) -> usize {
    let by_size = usize::try_from(pages / min_pages_per_partition.max(1)).unwrap_or(usize::MAX);
    target.min(by_size)
}

/// One connection is left free for other queries and for a snapshot coordinator.
fn pool_partition_limit(pool: &PostgresConnectionPool) -> Option<usize> {
    let max_size = usize::try_from(pool.max_size()).unwrap_or(usize::MAX);
    Some(max_size.saturating_sub(1))
}

/// Splits scans of a Postgres table into ranges of physical pages (`ctid` ranges).
///
/// Partitions only plain tables and materialized views, only on Postgres 14+, and not
/// on Redshift. In every other case it returns no predicates and the scan runs as one
/// query.
///
/// The first range has no lower bound and the last has no upper bound, so rows on
/// pages added after the table size was read are still returned. Without a shared
/// snapshot (see [`PgCtidPartitioner::with_snapshot`]), each partition sees its own
/// snapshot of the table, and an `UPDATE` writes the new row version
/// wherever there's room, possibly in another partition's range. So a row updated
/// during the scan may be missed (new version in a range read before the update) or
/// returned twice (old version read before the update, new version read after it).
#[derive(Debug)]
pub struct PgCtidPartitioner {
    pool: Arc<PostgresConnectionPool>,
    min_pages_per_partition: u64,
    snapshot: bool,
    cache: CatalogCache<Option<RelationInfo>>,
}

impl PgCtidPartitioner {
    #[must_use]
    pub fn new(pool: Arc<PostgresConnectionPool>) -> Self {
        Self {
            pool,
            min_pages_per_partition: DEFAULT_MIN_PAGES_PER_PARTITION,
            snapshot: true,
            cache: CatalogCache::new(DEFAULT_CACHE_TTL),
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
        self.cache = CatalogCache::new(ttl);
        self
    }

    /// Whether all partitions of a scan read one exported snapshot (on by default; see
    /// the module docs).
    #[must_use]
    pub fn with_snapshot(mut self, snapshot: bool) -> Self {
        self.snapshot = snapshot;
        self
    }

    /// Whether the server can run ctid range scans efficiently.
    fn server_supported(&self) -> bool {
        if self.pool.variant() != PostgresVariant::Default {
            tracing::debug!("ctid partitioning is off: not supported on Redshift");
            return false;
        }
        match self.pool.server_version_num() {
            Some(version) if version >= MIN_CTID_SERVER_VERSION_NUM => true,
            version => {
                tracing::debug!(
                    "ctid partitioning is off: needs Postgres 14+ (TID Range Scan), server_version_num is {version:?}"
                );
                false
            }
        }
    }

    async fn relation(&self, table: &TableReference) -> DataFusionResult<Option<RelationInfo>> {
        if let Some(info) = self.cache.get(table) {
            return Ok(info);
        }
        let conn = self.pool.connect_direct().await.map_err(external)?;
        let info = relation_info(&conn, table).await?;
        self.cache.put(table, info.clone());
        Ok(info)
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
        let Some(info) = self.relation(table).await? else {
            return Ok(vec![]);
        };
        if !info.is_plain() {
            tracing::debug!(
                "ctid partitioning is off for {table}: relkind {:?} isn't a plain table",
                info.relkind
            );
            return Ok(vec![]);
        }
        let partitions = partition_count(target, info.pages, self.min_pages_per_partition);
        Ok(ctid_range_predicates(info.pages, partitions))
    }

    fn max_partitions(&self) -> Option<usize> {
        pool_partition_limit(&self.pool)
    }

    fn parser_dialect(&self) -> SharedParserDialect {
        Arc::new(PostgreSqlDialect {})
    }

    async fn begin_scan(
        &self,
        _table: &TableReference,
    ) -> DataFusionResult<Option<Arc<dyn ScanSession>>> {
        begin_snapshot_if(self.snapshot, &self.pool).await
    }
}

/// A table's single-column primary key.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PrimaryKey {
    column: String,
    /// `format_type` of the column, for typed literals (e.g. `bigint`, `uuid`).
    sql_type: String,
    /// `pg_type.typname` (e.g. `int8`), to tell which types can use min/max bounds.
    type_name: String,
}

impl PrimaryKey {
    fn is_integer(&self) -> bool {
        matches!(self.type_name.as_str(), "int2" | "int4" | "int8")
    }
}

/// Splits scans of a Postgres table into ranges of its single-column primary key.
///
/// Cut points come from the key column's `pg_stats` histogram, so partitions hold
/// about the same number of rows. That needs statistics (`ANALYZE`, or autovacuum).
/// Without them, integer keys fall back to splitting `min..max` evenly, which can be
/// skewed if the keys aren't evenly spread. Other key types without statistics, tables
/// without a primary key or with a multi-column one, and Redshift run as one query.
///
/// The first range has no lower bound and the last no upper bound, and key values are
/// never NULL, so every row lands in exactly one partition.
#[derive(Debug)]
pub struct PgPrimaryKeyPartitioner {
    pool: Arc<PostgresConnectionPool>,
    min_pages_per_partition: u64,
    snapshot: bool,
    cache: CatalogCache<Option<(RelationInfo, PrimaryKey, Vec<String>)>>,
}

impl PgPrimaryKeyPartitioner {
    #[must_use]
    pub fn new(pool: Arc<PostgresConnectionPool>) -> Self {
        Self {
            pool,
            min_pages_per_partition: DEFAULT_MIN_PAGES_PER_PARTITION,
            snapshot: true,
            cache: CatalogCache::new(DEFAULT_CACHE_TTL),
        }
    }

    /// Sets the minimum number of 8 KiB pages per partition (default
    /// [`DEFAULT_MIN_PAGES_PER_PARTITION`]). At least 1.
    #[must_use]
    pub fn with_min_pages_per_partition(mut self, pages: u64) -> Self {
        self.min_pages_per_partition = pages.max(1);
        self
    }

    /// Sets how long a table's key statistics are cached (default
    /// [`DEFAULT_CACHE_TTL`]).
    #[must_use]
    pub fn with_cache_ttl(mut self, ttl: Duration) -> Self {
        self.cache = CatalogCache::new(ttl);
        self
    }

    /// Whether all partitions of a scan read one exported snapshot (on by default; see
    /// the module docs).
    #[must_use]
    pub fn with_snapshot(mut self, snapshot: bool) -> Self {
        self.snapshot = snapshot;
        self
    }

    /// The table, its key, and the key's histogram bounds (as text, in order; empty
    /// without statistics). `None` if the table can't be partitioned by key.
    async fn key_info(
        &self,
        table: &TableReference,
    ) -> DataFusionResult<Option<(RelationInfo, PrimaryKey, Vec<String>)>> {
        if let Some(info) = self.cache.get(table) {
            return Ok(info);
        }
        let conn = self.pool.connect_direct().await.map_err(external)?;
        let info = Self::read_key_info(&conn, table).await?;
        self.cache.put(table, info.clone());
        Ok(info)
    }

    async fn read_key_info(
        conn: &PostgresConnection,
        table: &TableReference,
    ) -> DataFusionResult<Option<(RelationInfo, PrimaryKey, Vec<String>)>> {
        let Some(relation) = relation_info(conn, table).await? else {
            return Ok(None);
        };
        if relation.relkind != "r" {
            tracing::debug!(
                "primary key partitioning is off for {table}: relkind {:?} isn't a plain table",
                relation.relkind
            );
            return Ok(None);
        }

        let key = conn
            .conn
            .query_opt(
                "SELECT a.attname::text, pg_catalog.format_type(a.atttypid, a.atttypmod), t.typname::text \
                 FROM pg_catalog.pg_index i \
                 JOIN pg_catalog.pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0] \
                 JOIN pg_catalog.pg_type t ON t.oid = a.atttypid \
                 WHERE i.indrelid = to_regclass($1) AND i.indisprimary AND i.indnatts = 1",
                &[&relation.qualified_name()],
            )
            .await
            .map_err(external)?;
        let Some(key) = key else {
            tracing::debug!(
                "primary key partitioning is off for {table}: no single-column primary key"
            );
            return Ok(None);
        };
        let key = PrimaryKey {
            column: key.try_get(0).map_err(external)?,
            sql_type: key.try_get(1).map_err(external)?,
            type_name: key.try_get(2).map_err(external)?,
        };

        // `histogram_bounds` is `anyarray`; going through text keeps every key type.
        let bounds = conn
            .conn
            .query(
                "SELECT b FROM pg_catalog.pg_stats s, \
                        unnest(s.histogram_bounds::text::text[]) WITH ORDINALITY AS u(b, n) \
                 WHERE s.schemaname = $1 AND s.tablename = $2 AND s.attname = $3 \
                 ORDER BY n",
                &[&relation.schema, &relation.name, &key.column],
            )
            .await
            .map_err(external)?
            .iter()
            .map(|row| row.try_get::<_, String>(0))
            .collect::<Result<Vec<_>, _>>()
            .map_err(external)?;

        Ok(Some((relation, key, bounds)))
    }

    /// `n - 1` evenly spaced integer cut points between the key's min and max.
    async fn min_max_cuts(
        &self,
        relation: &RelationInfo,
        key: &PrimaryKey,
        partitions: usize,
    ) -> DataFusionResult<Vec<String>> {
        let conn = self.pool.connect_direct().await.map_err(external)?;
        let column = quote_pg_identifier(&key.column);
        let row = conn
            .conn
            .query_one(
                &format!(
                    "SELECT min({column})::bigint, max({column})::bigint FROM {}",
                    relation.qualified_name()
                ),
                &[],
            )
            .await
            .map_err(external)?;
        let (Some(min), Some(max)) = (
            row.try_get::<_, Option<i64>>(0).map_err(external)?,
            row.try_get::<_, Option<i64>>(1).map_err(external)?,
        ) else {
            return Ok(vec![]);
        };
        Ok(even_integer_cuts(min, max, partitions))
    }
}

#[async_trait]
impl ScanPartitioner for PgPrimaryKeyPartitioner {
    async fn partition_predicates(
        &self,
        table: &TableReference,
        target: usize,
    ) -> DataFusionResult<Vec<String>> {
        if target < 2 || self.pool.variant() != PostgresVariant::Default {
            return Ok(vec![]);
        }
        let Some((relation, key, bounds)) = self.key_info(table).await? else {
            return Ok(vec![]);
        };
        let partitions = partition_count(target, relation.pages, self.min_pages_per_partition);
        if partitions < 2 {
            return Ok(vec![]);
        }

        let cuts = if bounds.len() >= 2 {
            histogram_cuts(&bounds, partitions)
        } else if key.is_integer() {
            tracing::debug!(
                "No pg_stats histogram for {table}.{}; splitting min..max evenly (run ANALYZE for better balance)",
                key.column
            );
            self.min_max_cuts(&relation, &key, partitions).await?
        } else {
            tracing::debug!(
                "primary key partitioning is off for {table}: no pg_stats histogram for {} (run ANALYZE)",
                key.column
            );
            return Ok(vec![]);
        };

        Ok(key_range_predicates(
            &quote_pg_identifier(&key.column),
            &key.sql_type,
            &cuts,
        ))
    }

    fn max_partitions(&self) -> Option<usize> {
        pool_partition_limit(&self.pool)
    }

    fn parser_dialect(&self) -> SharedParserDialect {
        Arc::new(PostgreSqlDialect {})
    }

    async fn begin_scan(
        &self,
        _table: &TableReference,
    ) -> DataFusionResult<Option<Arc<dyn ScanSession>>> {
        begin_snapshot_if(self.snapshot, &self.pool).await
    }
}

async fn begin_snapshot_if(
    snapshot: bool,
    pool: &PostgresConnectionPool,
) -> DataFusionResult<Option<Arc<dyn ScanSession>>> {
    if !snapshot {
        return Ok(None);
    }
    let session = PgSnapshotSession::begin(pool).await.map_err(|e| {
        DataFusionError::Execution(format!(
            "{e}. Partitions share a snapshot by default; set scan_snapshot 'false' \
             (or with_scan_snapshot(false)) to read without one"
        ))
    })?;
    Ok(Some(Arc::new(session)))
}

/// Holds a transaction that exported its snapshot, so every partition of one scan can
/// import it and see the same data.
///
/// The coordinator connection stays checked out (inside its transaction) until the
/// session is dropped, which happens after the scan's last partition finishes. It then
/// rolls back before going back to the pool.
pub struct PgSnapshotSession {
    snapshot_id: String,
    coordinator: Option<PostgresConnection>,
}

impl std::fmt::Debug for PgSnapshotSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgSnapshotSession")
            .field("snapshot_id", &self.snapshot_id)
            .finish_non_exhaustive()
    }
}

impl PgSnapshotSession {
    /// Starts a `REPEATABLE READ` transaction on a pooled connection and exports its
    /// snapshot.
    ///
    /// # Errors
    ///
    /// Returns an error if no connection is available or the snapshot can't be
    /// exported (for example, on a hot standby before Postgres 10, or through PgBouncer).
    pub async fn begin(pool: &PostgresConnectionPool) -> DataFusionResult<Self> {
        let conn = pool.connect_direct().await.map_err(external)?;
        conn.conn
            .batch_execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            .await
            .map_err(external)?;
        // From here on, dropping `session` rolls the transaction back.
        let mut session = Self {
            snapshot_id: String::new(),
            coordinator: Some(conn),
        };
        let coordinator = session
            .coordinator
            .as_ref()
            .ok_or_else(|| DataFusionError::Internal("coordinator missing".to_string()))?;
        let snapshot_id: String = coordinator
            .conn
            .query_one("SELECT pg_export_snapshot()", &[])
            .await
            .map_err(external)?
            .try_get(0)
            .map_err(external)?;
        // Snapshot ids look like `00000003-0000001B-1`; anything else would be unsafe to
        // put in `SET TRANSACTION SNAPSHOT '…'`.
        if snapshot_id.is_empty()
            || !snapshot_id
                .chars()
                .all(|c| c.is_ascii_hexdigit() || c == '-')
        {
            return Err(DataFusionError::Execution(format!(
                "Unexpected snapshot id {snapshot_id:?}"
            )));
        }
        session.snapshot_id = snapshot_id;
        Ok(session)
    }

    /// The exported snapshot's id.
    #[must_use]
    pub fn snapshot_id(&self) -> &str {
        &self.snapshot_id
    }
}

impl ScanSession for PgSnapshotSession {
    fn partition_prelude(&self) -> Vec<String> {
        vec![
            "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY".to_string(),
            format!("SET TRANSACTION SNAPSHOT '{}'", self.snapshot_id),
        ]
    }

    fn partition_epilogue(&self) -> Vec<String> {
        vec!["COMMIT".to_string()]
    }

    fn partition_abort(&self) -> Vec<String> {
        vec!["ROLLBACK".to_string()]
    }
}

impl Drop for PgSnapshotSession {
    fn drop(&mut self) {
        let Some(coordinator) = self.coordinator.take() else {
            return;
        };
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                handle.spawn(async move {
                    if let Err(e) = coordinator.conn.batch_execute("ROLLBACK").await {
                        tracing::debug!("Rolling back the snapshot coordinator failed: {e}");
                    }
                    drop(coordinator);
                });
            }
            Err(_) => {
                tracing::warn!(
                    "No Tokio runtime to roll back the snapshot coordinator; its connection returns to the pool inside a transaction"
                );
            }
        }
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
    let cuts: Vec<String> = (1..partitions)
        .map(|i| format!("'({},0)'::tid", bound(i)))
        .collect();
    range_predicates("ctid", &cuts)
}

/// `partitions - 1` cut points picked evenly from a histogram (deduplicated, in order).
fn histogram_cuts(bounds: &[String], partitions: usize) -> Vec<String> {
    let last = bounds.len().saturating_sub(1);
    let mut cuts: Vec<String> = Vec::new();
    for k in 1..partitions {
        let cut = &bounds[(k * last / partitions).min(last)];
        if cuts.last() != Some(cut) {
            cuts.push(cut.clone());
        }
    }
    cuts
}

/// `partitions - 1` evenly spaced cut points in `min..=max` (deduplicated, in order).
fn even_integer_cuts(min: i64, max: i64, partitions: usize) -> Vec<String> {
    if partitions < 2 || max <= min {
        return vec![];
    }
    let span = i128::from(max) - i128::from(min) + 1;
    let partitions = i128::try_from(partitions).unwrap_or(i128::MAX);
    let mut cuts: Vec<String> = Vec::new();
    for k in 1..partitions {
        let cut = i128::from(min) + span * k / partitions;
        // A cut at `min` would leave the first partition empty.
        if cut <= i128::from(min) {
            continue;
        }
        let cut = cut.to_string();
        if cuts.last() != Some(&cut) {
            cuts.push(cut);
        }
    }
    cuts
}

/// Range predicates on a key column from text cut points, as typed literals.
fn key_range_predicates(column: &str, sql_type: &str, cuts: &[String]) -> Vec<String> {
    let literals: Vec<String> = cuts
        .iter()
        .map(|cut| format!("'{}'::{sql_type}", cut.replace('\'', "''")))
        .collect();
    range_predicates(column, &literals)
}

/// `column < c1`, `column >= c1 AND column < c2`, …, `column >= cN`. No predicates for
/// no cut points.
fn range_predicates(column: &str, cuts: &[String]) -> Vec<String> {
    if cuts.is_empty() {
        return vec![];
    }
    (0..=cuts.len())
        .map(|i| {
            let lower = i
                .checked_sub(1)
                .map(|prev| format!("{column} >= {}", cuts[prev]));
            let upper = cuts.get(i).map(|cut| format!("{column} < {cut}"));
            match (lower, upper) {
                (Some(lower), Some(upper)) => format!("{lower} AND {upper}"),
                (Some(only), None) | (None, Some(only)) => only,
                (None, None) => unreachable!("at least one cut point"),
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

    #[test]
    fn histogram_cuts_are_even_and_deduplicated() {
        let bounds: Vec<String> = (0..=100).map(|i| (i * 10).to_string()).collect();
        assert_eq!(histogram_cuts(&bounds, 4), vec!["250", "500", "750"]);
        let flat = vec![
            "5".to_string(),
            "5".to_string(),
            "5".to_string(),
            "9".to_string(),
        ];
        assert_eq!(histogram_cuts(&flat, 4), vec!["5"]);
    }

    #[test]
    fn even_integer_cuts_split_the_span() {
        assert_eq!(even_integer_cuts(1, 100, 4), vec!["26", "51", "76"]);
        assert_eq!(even_integer_cuts(-10, -1, 2), vec!["-5"]);
        assert!(even_integer_cuts(5, 5, 4).is_empty());
        assert_eq!(even_integer_cuts(1, 2, 8), vec!["2"]);
        assert_eq!(
            even_integer_cuts(i64::MIN, i64::MAX, 2),
            vec!["0".to_string()]
        );
    }

    #[test]
    fn key_predicates_use_typed_escaped_literals() {
        assert_eq!(
            key_range_predicates("\"id\"", "bigint", &["10".into(), "20".into()]),
            vec![
                "\"id\" < '10'::bigint",
                "\"id\" >= '10'::bigint AND \"id\" < '20'::bigint",
                "\"id\" >= '20'::bigint",
            ]
        );
        assert_eq!(
            key_range_predicates("\"name\"", "text", &["o'neil".into()]),
            vec!["\"name\" < 'o''neil'::text", "\"name\" >= 'o''neil'::text"]
        );
        assert!(key_range_predicates("\"id\"", "bigint", &[]).is_empty());
    }

    #[test]
    fn partition_count_respects_the_minimum_size() {
        assert_eq!(partition_count(8, 5000, 1024), 4);
        assert_eq!(partition_count(2, 5000, 1024), 2);
        assert_eq!(partition_count(8, 1500, 1024), 1);
        assert_eq!(partition_count(8, 5000, 0), 8);
    }
}
