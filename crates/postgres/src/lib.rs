pub mod arrow_sql_gen;
pub mod conn;
pub mod partition;
pub mod pool;

use crate::arrow_sql_gen::statement_ext::CreateTableBuilderPostgresExt;
use crate::conn::PostgresConnection;
use crate::conn::PostgresPooledConnection;
use crate::pool::PostgresConnectionPool;
use arrow::{
    array::RecordBatch,
    datatypes::{Schema, SchemaRef},
};
use async_trait::async_trait;
use bb8_postgres::tokio_postgres::{types::ToSql, Transaction};
use datafusion::catalog::Session;
use datafusion::sql::unparser::dialect::PostgreSqlDialect;
use datafusion::{
    catalog::TableProviderFactory,
    common::Constraints,
    common::TableReference,
    datasource::TableProvider,
    error::{DataFusionError, Result as DataFusionResult},
    logical_expr::CreateExternalTable,
};
use datafusion_table_providers_common::sql::arrow_sql_gen::statement::{
    CreateTableBuilder, Error as SqlGenError, IndexBuilder, InsertBuilder,
};
use datafusion_table_providers_common::sql::db_connection_pool::{
    self, dbconnection::DbConnection, DbConnectionPool,
};
use datafusion_table_providers_common::sql::sql_provider_datafusion::SqlTable;
use datafusion_table_providers_common::util::schema::SchemaValidator;
use datafusion_table_providers_common::UnsupportedTypeAction;
use snafu::prelude::*;
use std::{collections::HashMap, sync::Arc};

use datafusion_table_providers_common::util::{
    self,
    column_reference::{self, ColumnReference},
    constraints::{self, get_primary_keys_from_constraints},
    indexes::IndexType,
    on_conflict::{self, OnConflict},
    secrets::to_secret_map,
    to_datafusion_error,
};

use self::write::PostgresTableWriter;

pub mod write;

pub type DynPostgresConnectionPool =
    dyn DbConnectionPool<PostgresPooledConnection, &'static (dyn ToSql + Sync)> + Send + Sync;
pub type DynPostgresConnection =
    dyn DbConnection<PostgresPooledConnection, &'static (dyn ToSql + Sync)>;

#[derive(Debug, Snafu)]
pub enum Error {
    #[snafu(display("DbConnectionError: {source}"))]
    DbConnectionError {
        source: db_connection_pool::dbconnection::GenericError,
    },

    #[snafu(display("Unable to create Postgres connection pool: {source}"))]
    UnableToCreatePostgresConnectionPool { source: crate::pool::Error },

    #[snafu(display("Unable to downcast DbConnection to PostgresConnection"))]
    UnableToDowncastDbConnection {},

    #[snafu(display("Unable to begin Postgres transaction: {source}"))]
    UnableToBeginTransaction {
        source: tokio_postgres::error::Error,
    },

    #[snafu(display("Unable to create the Postgres table: {source}"))]
    UnableToCreatePostgresTable {
        source: tokio_postgres::error::Error,
    },

    #[snafu(display("Unable to create an index for the Postgres table: {source}"))]
    UnableToCreateIndexForPostgresTable {
        source: tokio_postgres::error::Error,
    },

    #[snafu(display("Unable to commit the Postgres transaction: {source}"))]
    UnableToCommitPostgresTransaction {
        source: tokio_postgres::error::Error,
    },

    #[snafu(display("Unable to generate SQL: {source}"))]
    UnableToGenerateSQL { source: DataFusionError },

    #[snafu(display("Unable to delete all data from the Postgres table: {source}"))]
    UnableToDeleteAllTableData {
        source: tokio_postgres::error::Error,
    },

    #[snafu(display("Unable to delete data from the Postgres table: {source}"))]
    UnableToDeleteData {
        source: tokio_postgres::error::Error,
    },

    #[snafu(display("Unable to insert Arrow batch to Postgres table: {source}"))]
    UnableToInsertArrowBatch {
        source: tokio_postgres::error::Error,
    },

    #[snafu(display("Unable to create insertion statement for Postgres table: {source}"))]
    UnableToCreateInsertStatement { source: SqlGenError },

    #[snafu(display("The table '{table_name}' doesn't exist in the Postgres server"))]
    TableDoesntExist { table_name: String },

    #[snafu(display("Constraint Violation: {source}"))]
    ConstraintViolation { source: constraints::Error },

    #[snafu(display("Error parsing column reference: {source}"))]
    UnableToParseColumnReference { source: column_reference::Error },

    #[snafu(display("Error parsing on_conflict: {source}"))]
    UnableToParseOnConflict { source: on_conflict::Error },

    #[snafu(display(
        "Failed to create '{table_name}': creating a table with a schema is not supported"
    ))]
    TableWithSchemaCreationNotSupported { table_name: String },

    #[snafu(display("Schema validation error: the provided data schema does not match the expected table schema: '{table_name}'"))]
    SchemaValidationError { table_name: String },
}

type Result<T, E = Error> = std::result::Result<T, E>;

/// How scans of a Postgres table are split into parallel partitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PostgresScanPartitioning {
    /// One query per scan (the default).
    #[default]
    None,
    /// Ranges of physical pages (`ctid`); see [`partition::PgCtidPartitioner`].
    /// Needs Postgres 14+; ignored on older servers and on Redshift.
    Ctid,
    /// Ranges of a single-column primary key; see
    /// [`partition::PgPrimaryKeyPartitioner`]. Works on any Postgres version; needs
    /// `pg_stats` (or an integer key) for its cut points.
    PrimaryKey,
}

impl std::str::FromStr for PostgresScanPartitioning {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "ctid" => Ok(Self::Ctid),
            "primary_key" | "pk" => Ok(Self::PrimaryKey),
            other => Err(format!(
                "unknown scan_partitioning {other:?}; expected \"none\", \"ctid\" or \"primary_key\""
            )),
        }
    }
}

/// Scan partitioning settings for the tables a factory creates.
#[derive(Debug, Clone, Copy)]
struct ScanPartitioningOptions {
    mode: PostgresScanPartitioning,
    max_partitions: Option<usize>,
    snapshot: bool,
}

impl Default for ScanPartitioningOptions {
    fn default() -> Self {
        Self {
            mode: PostgresScanPartitioning::default(),
            max_partitions: None,
            // Without a shared snapshot, rows updated during a scan can be missed or
            // returned twice, so consistency is the default.
            snapshot: true,
        }
    }
}

/// Applies scan partitioning options to a Postgres `SqlTable`.
fn with_scan_partitioning(
    table: SqlTable<PostgresPooledConnection, &'static (dyn ToSql + Sync)>,
    pool: &Arc<PostgresConnectionPool>,
    options: ScanPartitioningOptions,
) -> SqlTable<PostgresPooledConnection, &'static (dyn ToSql + Sync)> {
    let table = match options.mode {
        PostgresScanPartitioning::None => return table,
        PostgresScanPartitioning::Ctid => table.with_partitioner(Arc::new(
            partition::PgCtidPartitioner::new(Arc::clone(pool)).with_snapshot(options.snapshot),
        )),
        PostgresScanPartitioning::PrimaryKey => table.with_partitioner(Arc::new(
            partition::PgPrimaryKeyPartitioner::new(Arc::clone(pool))
                .with_snapshot(options.snapshot),
        )),
    };
    match options.max_partitions {
        Some(max) => table.with_max_partitions(max),
        None => table,
    }
}

pub struct PostgresTableFactory {
    pool: Arc<PostgresConnectionPool>,
    scan_partitioning: ScanPartitioningOptions,
}

impl PostgresTableFactory {
    #[must_use]
    pub fn new(pool: Arc<PostgresConnectionPool>) -> Self {
        Self {
            pool,
            scan_partitioning: ScanPartitioningOptions::default(),
        }
    }

    /// Splits scans of the tables this factory creates into parallel partitions.
    ///
    /// The partition count is at most the session's `target_partitions`, the pool size
    /// minus one, and [`PostgresTableFactory::with_max_scan_partitions`]. Scans with a
    /// `LIMIT` stay whole. Queries that `datafusion-federation` pushes down as a whole
    /// (when the federation optimizer is registered) run as one query.
    #[must_use]
    pub fn with_scan_partitioning(mut self, mode: PostgresScanPartitioning) -> Self {
        self.scan_partitioning.mode = mode;
        self
    }

    /// Caps the number of partitions per scan.
    #[must_use]
    pub fn with_max_scan_partitions(mut self, max: usize) -> Self {
        self.scan_partitioning.max_partitions = Some(max);
        self
    }

    /// Whether all partitions of a scan read one snapshot of the table, exported by a
    /// coordinator connection held while the scan runs. **On by default.**
    ///
    /// Turning it off saves that connection, but each partition then reads its own
    /// snapshot, so rows updated during the scan can be missed or returned twice. Only
    /// turn it off for tables that aren't updated while they're read, or where shared
    /// snapshots don't work (such as PgBouncer in transaction mode).
    #[must_use]
    pub fn with_scan_snapshot(mut self, snapshot: bool) -> Self {
        self.scan_partitioning.snapshot = snapshot;
        self
    }

    pub async fn table_provider(
        &self,
        table_reference: TableReference,
    ) -> Result<Arc<dyn TableProvider + 'static>, Box<dyn std::error::Error + Send + Sync>> {
        let pool = Arc::clone(&self.pool);
        let dyn_pool: Arc<DynPostgresConnectionPool> = pool;

        let table_provider = Arc::new(with_scan_partitioning(
            SqlTable::new("postgres", &dyn_pool, table_reference)
                .await
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?
                .with_dialect(Arc::new(PostgreSqlDialect {})),
            &self.pool,
            self.scan_partitioning,
        ));

        #[cfg(feature = "federation")]
        let table_provider = Arc::new(
            table_provider
                .create_federated_table_provider()
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)?,
        );

        Ok(table_provider)
    }

    pub async fn read_write_table_provider(
        &self,
        table_reference: TableReference,
    ) -> Result<Arc<dyn TableProvider + 'static>, Box<dyn std::error::Error + Send + Sync>> {
        let read_provider = Self::table_provider(self, table_reference.clone()).await?;
        let schema = read_provider.schema();

        let postgres = Postgres::new(
            table_reference,
            Arc::clone(&self.pool),
            schema,
            Constraints::default(),
        );

        Ok(PostgresTableWriter::create(read_provider, postgres, None))
    }
}

#[derive(Debug)]
pub struct PostgresTableProviderFactory;

impl PostgresTableProviderFactory {
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }
}

impl Default for PostgresTableProviderFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl TableProviderFactory for PostgresTableProviderFactory {
    async fn create(
        &self,
        _state: &dyn Session,
        cmd: &CreateExternalTable,
    ) -> DataFusionResult<Arc<dyn TableProvider>> {
        if cmd.name.schema().is_some() {
            TableWithSchemaCreationNotSupportedSnafu {
                table_name: cmd.name.to_string(),
            }
            .fail()
            .map_err(to_datafusion_error)?;
        }

        let name = cmd.name.clone();
        let mut options = cmd.options.clone();
        let schema: Schema = cmd.schema.as_ref().as_arrow().clone();

        let indexes_option_str = options.remove("indexes");
        let unparsed_indexes: HashMap<String, IndexType> = match indexes_option_str {
            Some(indexes_str) => util::hashmap_from_option_string(&indexes_str),
            None => HashMap::new(),
        };

        let unparsed_indexes = unparsed_indexes
            .into_iter()
            .map(|(key, value)| {
                let columns = ColumnReference::try_from(key.as_str())
                    .context(UnableToParseColumnReferenceSnafu)
                    .map_err(to_datafusion_error);
                (columns, value)
            })
            .collect::<Vec<(Result<ColumnReference, DataFusionError>, IndexType)>>();

        let mut indexes: Vec<(ColumnReference, IndexType)> = Vec::new();
        for (columns, index_type) in unparsed_indexes {
            let columns = columns?;
            indexes.push((columns, index_type));
        }

        let mut on_conflict: Option<OnConflict> = None;
        if let Some(on_conflict_str) = options.remove("on_conflict") {
            on_conflict = Some(
                OnConflict::try_from(on_conflict_str.as_str())
                    .context(UnableToParseOnConflictSnafu)
                    .map_err(to_datafusion_error)?,
            );
        }

        let scan_partitioning = options
            .remove("scan_partitioning")
            .map(|mode| mode.parse::<PostgresScanPartitioning>())
            .transpose()
            .map_err(DataFusionError::Plan)?
            .unwrap_or_default();
        let max_scan_partitions = options
            .remove("max_scan_partitions")
            .map(|max| {
                max.trim().parse::<usize>().map_err(|e| {
                    DataFusionError::Plan(format!("invalid max_scan_partitions {max:?}: {e}"))
                })
            })
            .transpose()?;

        let scan_snapshot = options
            .remove("scan_snapshot")
            .map(|value| match value.trim().to_ascii_lowercase().as_str() {
                "true" | "on" | "1" => Ok(true),
                "false" | "off" | "0" => Ok(false),
                other => Err(DataFusionError::Plan(format!(
                    "invalid scan_snapshot {other:?}; expected true or false"
                ))),
            })
            .transpose()?
            .unwrap_or(true);

        let params = to_secret_map(options);

        let pool = Arc::new(
            PostgresConnectionPool::new(params)
                .await
                .context(UnableToCreatePostgresConnectionPoolSnafu)
                .map_err(to_datafusion_error)?,
        );

        let schema: SchemaRef = Arc::new(schema);
        PostgresConnection::handle_unsupported_schema(&schema, UnsupportedTypeAction::default())
            .map_err(|e| DataFusionError::External(e.into()))?;

        let postgres = Postgres::new(
            name.clone(),
            Arc::clone(&pool),
            Arc::clone(&schema),
            cmd.constraints.clone(),
        );

        let mut db_conn = pool
            .connect()
            .await
            .context(DbConnectionSnafu)
            .map_err(to_datafusion_error)?;
        let postgres_conn = Postgres::postgres_conn(&mut db_conn).map_err(to_datafusion_error)?;

        let tx = postgres_conn
            .conn
            .transaction()
            .await
            .context(UnableToBeginTransactionSnafu)
            .map_err(to_datafusion_error)?;

        let primary_keys = get_primary_keys_from_constraints(&cmd.constraints, &schema);

        postgres
            .create_table(Arc::clone(&schema), &tx, primary_keys)
            .await
            .map_err(to_datafusion_error)?;

        for index in indexes {
            postgres
                .create_index(&tx, index.0.iter().collect(), index.1 == IndexType::Unique)
                .await
                .map_err(to_datafusion_error)?;
        }

        tx.commit()
            .await
            .context(UnableToCommitPostgresTransactionSnafu)
            .map_err(to_datafusion_error)?;

        let dyn_pool: Arc<DynPostgresConnectionPool> =
            Arc::clone(&pool) as Arc<DynPostgresConnectionPool>;

        let read_provider = Arc::new(with_scan_partitioning(
            SqlTable::new_with_schema("postgres", &dyn_pool, Arc::clone(&schema), name)
                .with_dialect(Arc::new(PostgreSqlDialect {})),
            &pool,
            ScanPartitioningOptions {
                mode: scan_partitioning,
                max_partitions: max_scan_partitions,
                snapshot: scan_snapshot,
            },
        ));

        #[cfg(feature = "federation")]
        let read_provider = Arc::new(read_provider.create_federated_table_provider()?);

        Ok(PostgresTableWriter::create(
            read_provider,
            postgres,
            on_conflict,
        ))
    }
}

#[derive(Clone)]
pub struct Postgres {
    table: TableReference,
    pool: Arc<PostgresConnectionPool>,
    schema: SchemaRef,
    constraints: Constraints,
}

impl std::fmt::Debug for Postgres {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Postgres")
            .field("table_name", &self.table)
            .field("schema", &self.schema)
            .field("constraints", &self.constraints)
            .finish()
    }
}

impl Postgres {
    #[must_use]
    pub fn new(
        table: TableReference,
        pool: Arc<PostgresConnectionPool>,
        schema: SchemaRef,
        constraints: Constraints,
    ) -> Self {
        Self {
            table,
            pool,
            schema,
            constraints,
        }
    }

    #[must_use]
    pub fn table_name(&self) -> &str {
        self.table.table()
    }

    #[must_use]
    pub fn constraints(&self) -> &Constraints {
        &self.constraints
    }

    pub async fn connect(&self) -> Result<Box<DynPostgresConnection>> {
        let mut conn = self.pool.connect().await.context(DbConnectionSnafu)?;

        let pg_conn = Self::postgres_conn(&mut conn)?;

        if !self.table_exists(pg_conn).await {
            TableDoesntExistSnafu {
                table_name: self.table.to_string(),
            }
            .fail()?;
        }

        Ok(conn)
    }

    pub fn postgres_conn(
        db_connection: &mut Box<DynPostgresConnection>,
    ) -> Result<&mut PostgresConnection> {
        db_connection
            .as_any_mut()
            .downcast_mut::<PostgresConnection>()
            .context(UnableToDowncastDbConnectionSnafu)
    }

    async fn table_exists(&self, postgres_conn: &PostgresConnection) -> bool {
        let sql = match self.table.schema() {
            Some(schema) => format!(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = '{name}' AND table_schema = '{schema}')",
                name = self.table.table(),
                schema = schema
            ),
            None => format!(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = '{name}')",
                name = self.table.table()
            )
        };

        tracing::trace!("{sql}");

        let Ok(row) = postgres_conn.conn.query_one(&sql, &[]).await else {
            return false;
        };

        row.get(0)
    }

    async fn insert_batch(
        &self,
        transaction: &Transaction<'_>,
        batch: RecordBatch,
        on_conflict: Option<OnConflict>,
    ) -> Result<()> {
        let batches = vec![batch];
        let insert_table_builder = InsertBuilder::new(&self.table, &batches);

        let sea_query_on_conflict =
            on_conflict.map(|oc| oc.build_sea_query_on_conflict(&self.schema));

        let sql = insert_table_builder
            .build_postgres(sea_query_on_conflict)
            .context(UnableToCreateInsertStatementSnafu)?;

        transaction
            .execute(&sql, &[])
            .await
            .context(UnableToInsertArrowBatchSnafu)?;

        Ok(())
    }

    async fn delete_all_table_data(&self, transaction: &Transaction<'_>) -> Result<()> {
        transaction
            .execute(
                format!("DELETE FROM {}", self.table.to_quoted_string()).as_str(),
                &[],
            )
            .await
            .context(UnableToDeleteAllTableDataSnafu)?;

        Ok(())
    }

    async fn create_table(
        &self,
        schema: SchemaRef,
        transaction: &Transaction<'_>,
        primary_keys: Vec<String>,
    ) -> Result<()> {
        let create_table_statement =
            CreateTableBuilder::new(schema, self.table.table()).primary_keys(primary_keys);
        let create_stmts = create_table_statement.build_postgres();

        for create_stmt in create_stmts {
            transaction
                .execute(&create_stmt, &[])
                .await
                .context(UnableToCreatePostgresTableSnafu)?;
        }

        Ok(())
    }

    async fn create_index(
        &self,
        transaction: &Transaction<'_>,
        columns: Vec<&str>,
        unique: bool,
    ) -> Result<()> {
        let mut index_builder = IndexBuilder::new(self.table.table(), columns);
        if unique {
            index_builder = index_builder.unique();
        }
        let sql = index_builder.build_postgres();

        transaction
            .execute(&sql, &[])
            .await
            .context(UnableToCreateIndexForPostgresTableSnafu)?;

        Ok(())
    }
}
