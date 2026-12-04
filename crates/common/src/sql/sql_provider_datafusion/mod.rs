//! # SQL DataFusion TableProvider
//!
//! This module implements a SQL TableProvider for DataFusion.
//!
//! This is used as a fallback if the `datafusion-federation` optimizer is not enabled.

use crate::sql::db_connection_pool::{
    self,
    dbconnection::{get_schema, query_arrow},
    DbConnectionPool,
};
use async_trait::async_trait;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::ChildrenPropertiesMode;
use datafusion::physical_plan::ReplaceChildrenOptions;
use datafusion::{
    catalog::Session,
    physical_plan::execution_plan::{Boundedness, EmissionType},
    sql::unparser::dialect::{DefaultDialect, Dialect},
};
use futures::{StreamExt, TryStreamExt};
use snafu::prelude::*;
use std::{fmt, sync::Arc};
use std::{
    fmt::{Display, Formatter},
    sync::LazyLock,
};

use datafusion::{
    arrow::datatypes::{DataType, Field, Schema, SchemaRef},
    common::Constraints,
    common::TableReference,
    config::ConfigOptions,
    datasource::TableProvider,
    error::{DataFusionError, Result as DataFusionResult},
    execution::TaskContext,
    logical_expr::{
        logical_plan::builder::LogicalTableSource, Expr, LogicalPlan, LogicalPlanBuilder,
        TableProviderFilterPushDown, TableType,
    },
    physical_expr::{EquivalenceProperties, PhysicalSortExpr},
    physical_plan::{
        filter_pushdown::{
            ChildPushdownResult, FilterPushdownPhase, FilterPushdownPropagation, PushedDown,
        },
        sort_pushdown::SortOrderPushdownResult,
        stream::RecordBatchStreamAdapter,
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
        SendableRecordBatchStream,
    },
    sql::unparser::Unparser,
};

mod expr;
#[cfg(feature = "federation")]
pub mod federation;
mod partition;

pub use partition::{
    inject_predicate, ScanPartitioner, ScanPartitions, ScanSession, SharedParserDialect,
};

#[derive(Debug, Snafu)]
pub enum Error {
    #[snafu(display("Unable to get a DB connection from the pool: {source}"))]
    UnableToGetConnectionFromPool { source: db_connection_pool::Error },

    #[snafu(display("Unable to get schema: {source}"))]
    UnableToGetSchema {
        source: db_connection_pool::dbconnection::Error,
    },

    #[snafu(display("Unable to generate SQL: {source}"))]
    UnableToGenerateSQL { source: DataFusionError },
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Clone)]
pub struct SqlTable<T: 'static, P: 'static> {
    name: String,
    pool: Arc<dyn DbConnectionPool<T, P> + Send + Sync>,
    schema: SchemaRef,
    pub table_reference: TableReference,
    dialect: Option<Arc<dyn Dialect + Send + Sync>>,
    constraints: Option<Constraints>,
    partitioner: Option<Arc<dyn ScanPartitioner>>,
    max_partitions: Option<usize>,
}

impl<T, P> fmt::Debug for SqlTable<T, P> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("SqlTable")
            .field("name", &self.name)
            .field("schema", &self.schema)
            .field("table_reference", &self.table_reference)
            .field("partitioner", &self.partitioner)
            .field("max_partitions", &self.max_partitions)
            .finish()
    }
}

impl<T, P> SqlTable<T, P> {
    pub async fn new(
        name: &str,
        pool: &Arc<dyn DbConnectionPool<T, P> + Send + Sync>,
        table_reference: impl Into<TableReference>,
    ) -> Result<Self> {
        let table_reference = table_reference.into();
        let conn = pool
            .connect()
            .await
            .context(UnableToGetConnectionFromPoolSnafu)?;

        let schema = get_schema(conn, &table_reference)
            .await
            .context(UnableToGetSchemaSnafu)?;

        Ok(Self::new_with_schema(name, pool, schema, table_reference))
    }

    pub fn new_with_schema(
        name: &str,
        pool: &Arc<dyn DbConnectionPool<T, P> + Send + Sync>,
        schema: impl Into<SchemaRef>,
        table_reference: impl Into<TableReference>,
    ) -> Self {
        Self {
            name: name.to_owned(),
            pool: Arc::clone(pool),
            schema: schema.into(),
            table_reference: table_reference.into(),
            dialect: None,
            constraints: None,
            partitioner: None,
            max_partitions: None,
        }
    }

    pub fn scan_to_sql(
        &self,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DataFusionResult<String> {
        let logical_plan = self.create_logical_plan(projection, filters, limit)?;
        let sql = Unparser::new(self.dialect())
            .plan_to_sql(&logical_plan)?
            .to_string();

        Ok(sql)
    }

    fn create_logical_plan(
        &self,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DataFusionResult<LogicalPlan> {
        let table_source = LogicalTableSource::new(self.schema());
        LogicalPlanBuilder::scan_with_filters(
            self.table_reference.clone(),
            Arc::new(table_source),
            projection.cloned(),
            filters.to_vec(),
        )?
        .limit(0, limit)?
        .build()
    }

    fn create_physical_plan(
        &self,
        projection: Option<&Vec<usize>>,
        sql: String,
    ) -> DataFusionResult<SqlExec<T, P>> {
        SqlExec::new(
            projection,
            &self.schema(),
            Arc::clone(&self.pool),
            sql,
            self.dialect_arc(),
        )
    }

    /// Splits `exec` into partitions using the table's [`ScanPartitioner`].
    ///
    /// Partitioning is an optimisation, so it never fails the scan: if the partitioner
    /// errors or its predicates can't be applied, this logs a warning and returns the
    /// single-partition `exec` unchanged.
    async fn partition_exec(
        &self,
        exec: SqlExec<T, P>,
        partitioner: &Arc<dyn ScanPartitioner>,
        target_partitions: usize,
    ) -> SqlExec<T, P> {
        let target = target_partitions
            .min(self.max_partitions.unwrap_or(usize::MAX))
            .min(partitioner.max_partitions().unwrap_or(usize::MAX));
        if target < 2 {
            return exec;
        }

        let predicates = match partitioner
            .partition_predicates(&self.table_reference, target)
            .await
        {
            Ok(predicates) => predicates,
            Err(e) => {
                tracing::warn!("Not partitioning the scan of {}: {e}", self.table_reference);
                return exec;
            }
        };
        if predicates.len() < 2 {
            return exec;
        }
        if predicates.len() > target {
            tracing::warn!(
                "Not partitioning the scan of {}: the partitioner returned {} predicates for at most {target} partitions",
                self.table_reference,
                predicates.len()
            );
            return exec;
        }

        // Any session (e.g. a shared snapshot) starts when the scan runs, not now.
        let partitions = ScanPartitions::new(predicates, partitioner.parser_dialect())
            .with_sessions_from(Arc::clone(partitioner), self.table_reference.clone());
        match exec.with_scan_partitions(partitions) {
            Ok(partitioned) => partitioned,
            Err(e) => {
                tracing::warn!("Not partitioning the scan of {}: {e}", self.table_reference);
                exec
            }
        }
    }

    #[must_use]
    pub fn with_dialect(self, dialect: Arc<dyn Dialect + Send + Sync>) -> Self {
        Self {
            dialect: Some(dialect),
            ..self
        }
    }

    /// Declares the constraints (primary key, unique) that hold on the remote table.
    ///
    /// The provider does not discover these itself. A caller that already knows them,
    /// from a catalog probe or from the schema it created the table with, supplies
    /// them here so that DataFusion's optimizer and any catalog consumer can see them.
    #[must_use]
    pub fn with_constraints(self, constraints: Constraints) -> Self {
        Self {
            constraints: Some(constraints),
            ..self
        }
    }

    /// Splits scans of this table into partitions that run in parallel, each on its own
    /// connection. See [`ScanPartitioner`].
    ///
    /// Scans with a `LIMIT` are never partitioned. The partition count is at most the
    /// session's `target_partitions`, [`SqlTable::with_max_partitions`], and the
    /// partitioner's own [`ScanPartitioner::max_partitions`].
    #[must_use]
    pub fn with_partitioner(self, partitioner: Arc<dyn ScanPartitioner>) -> Self {
        Self {
            partitioner: Some(partitioner),
            ..self
        }
    }

    /// Caps the number of partitions a scan of this table is split into.
    #[must_use]
    pub fn with_max_partitions(self, max_partitions: usize) -> Self {
        Self {
            max_partitions: Some(max_partitions),
            ..self
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn clone_pool(&self) -> Arc<dyn DbConnectionPool<T, P> + Send + Sync> {
        Arc::clone(&self.pool)
    }

    fn dialect(&self) -> &(dyn Dialect + Send + Sync) {
        match &self.dialect {
            Some(dialect) => dialect.as_ref(),
            None => &DefaultDialect {},
        }
    }

    /// Returns a cloneable Arc of the dialect for passing to SqlExec.
    pub fn dialect_arc(&self) -> Arc<dyn Dialect + Send + Sync> {
        match &self.dialect {
            Some(dialect) => Arc::clone(dialect),
            None => Arc::new(DefaultDialect {}),
        }
    }
}

#[async_trait]
impl<T, P> TableProvider for SqlTable<T, P> {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn constraints(&self) -> Option<&Constraints> {
        self.constraints.as_ref()
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DataFusionResult<Vec<TableProviderFilterPushDown>> {
        let filter_push_down = default_filter_pushdown(filters, self.dialect());
        Ok(filter_push_down)
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let sql = self.scan_to_sql(projection, filters, limit)?;
        let exec = self.create_physical_plan(projection, sql)?;

        // A LIMIT can't be split across range partitions, so those scans stay whole.
        let exec = match (&self.partitioner, limit) {
            (Some(partitioner), None) => {
                self.partition_exec(exec, partitioner, state.config().target_partitions())
                    .await
            }
            _ => exec,
        };

        Ok(Arc::new(exec))
    }
}

pub fn default_filter_pushdown(
    filters: &[&Expr],
    dialect: &dyn Dialect,
) -> Vec<TableProviderFilterPushDown> {
    filters
        .iter()
        .map(|f| match Unparser::new(dialect).expr_to_sql(f) {
            // The DataFusion unparser currently does not correctly handle unparsing subquery expressions on TableScan filters.
            Ok(_) => match expr::expr_contains_subquery(f) {
                Ok(true) => TableProviderFilterPushDown::Unsupported,
                Ok(false) => TableProviderFilterPushDown::Exact,
                Err(_) => TableProviderFilterPushDown::Unsupported,
            },
            Err(_) => TableProviderFilterPushDown::Unsupported,
        })
        .collect()
}

impl<T, P> Display for SqlTable<T, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SqlTable {}", self.name)
    }
}

static ONE_COLUMN_SCHEMA: LazyLock<SchemaRef> =
    LazyLock::new(|| Arc::new(Schema::new(vec![Field::new("1", DataType::Int64, true)])));

pub fn project_schema_safe(
    schema: &SchemaRef,
    projection: Option<&Vec<usize>>,
) -> DataFusionResult<SchemaRef> {
    let schema = match projection {
        Some(columns) => {
            if columns.is_empty() {
                // If the projection is Some([]) then it gets unparsed as `SELECT 1`, so return a schema with a single Int64 column.
                //
                // See: <https://github.com/apache/datafusion/blob/83ce79c39412a4f150167d00e40ea05948c4870f/datafusion/sql/src/unparser/plan.rs#L998>
                Arc::clone(&ONE_COLUMN_SCHEMA)
            } else {
                Arc::new(schema.project(columns)?)
            }
        }
        None => Arc::clone(schema),
    };
    Ok(schema)
}

pub struct SqlExec<T, P> {
    projected_schema: SchemaRef,
    pool: Arc<dyn DbConnectionPool<T, P> + Send + Sync>,
    /// The scan's SQL. Sort, limit and filter pushdown rewrite this string; partition
    /// predicates are added on top of it in `execute`.
    sql: String,
    properties: Arc<PlanProperties>,
    dialect: Arc<dyn Dialect + Send + Sync>,
    /// `None` = one partition running `sql` as is.
    partitions: Option<ScanPartitions>,
}

impl<T, P> Clone for SqlExec<T, P> {
    fn clone(&self) -> Self {
        Self {
            projected_schema: Arc::clone(&self.projected_schema),
            pool: Arc::clone(&self.pool),
            sql: self.sql.clone(),
            properties: self.properties.clone(),
            dialect: Arc::clone(&self.dialect),
            partitions: self.partitions.clone(),
        }
    }
}

impl<T, P> SqlExec<T, P> {
    pub fn new(
        projection: Option<&Vec<usize>>,
        schema: &SchemaRef,
        pool: Arc<dyn DbConnectionPool<T, P> + Send + Sync>,
        sql: String,
        dialect: Arc<dyn Dialect + Send + Sync>,
    ) -> DataFusionResult<Self> {
        let projected_schema = project_schema_safe(schema, projection)?;

        Ok(Self {
            projected_schema: Arc::clone(&projected_schema),
            pool,
            sql,
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(projected_schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            )),
            dialect,
            partitions: None,
        })
    }

    /// Returns a copy of this exec that runs one query per partition, each with that
    /// partition's predicate added to the SQL. Fewer than two partitions turns
    /// partitioning off.
    ///
    /// # Errors
    ///
    /// Returns an error if a predicate can't be injected into this exec's SQL (for
    /// example, the SQL isn't a plain `SELECT`).
    pub fn with_scan_partitions(&self, partitions: ScanPartitions) -> DataFusionResult<Self> {
        let partitions = (partitions.len() >= 2).then_some(partitions);
        if let Some(partitions) = &partitions {
            for partition in 0..partitions.len() {
                partitions.sql_for(&self.sql, partition)?;
            }
        }
        let count = partitions.as_ref().map_or(1, ScanPartitions::len);

        let mut exec = self.clone();
        exec.partitions = partitions;
        exec.properties = Arc::new(
            PlanProperties::clone(&self.properties)
                .with_partitioning(Partitioning::UnknownPartitioning(count)),
        );
        Ok(exec)
    }

    /// The number of partitions (queries) this exec runs.
    #[must_use]
    pub fn partition_count(&self) -> usize {
        self.partitions.as_ref().map_or(1, ScanPartitions::len)
    }

    /// The partitions, if this exec is partitioned.
    #[must_use]
    pub fn scan_partitions(&self) -> Option<&ScanPartitions> {
        self.partitions.as_ref()
    }

    /// The SQL that `execute(partition)` sends to the database.
    ///
    /// # Errors
    ///
    /// Returns an error if `partition` is out of range or its predicate can't be added.
    pub fn sql_for_partition(&self, partition: usize) -> DataFusionResult<String> {
        match &self.partitions {
            Some(partitions) => partitions.sql_for(&self.sql, partition),
            None if partition == 0 => Ok(self.sql.clone()),
            None => Err(DataFusionError::Internal(format!(
                "Partition {partition} requested from a single-partition SqlExec"
            ))),
        }
    }

    /// The SQL of every partition, in partition order.
    ///
    /// # Errors
    ///
    /// Returns an error if a partition predicate can't be added.
    pub fn partition_sqls(&self) -> DataFusionResult<Vec<String>> {
        (0..self.partition_count())
            .map(|partition| self.sql_for_partition(partition))
            .collect()
    }

    /// A copy of this exec with different SQL and the same partitions and properties.
    fn with_sql(&self, sql: String) -> Self {
        Self {
            sql,
            ..self.clone()
        }
    }

    #[must_use]
    pub fn clone_pool(&self) -> Arc<dyn DbConnectionPool<T, P> + Send + Sync> {
        Arc::clone(&self.pool)
    }

    pub fn sql(&self) -> Result<String> {
        Ok(self.sql.clone())
    }

    fn dialect(&self) -> &(dyn Dialect + Send + Sync) {
        self.dialect.as_ref()
    }
}

impl<T, P> std::fmt::Debug for SqlExec<T, P> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.fmt_as(DisplayFormatType::Default, f)
    }
}

impl<T, P> DisplayAs for SqlExec<T, P> {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> std::fmt::Result {
        let sql = self.sql().unwrap_or_default();
        let Some(partitions) = &self.partitions else {
            return write!(f, "SqlExec sql={sql}");
        };
        write!(f, "SqlExec partitions={} sql={sql}", partitions.len())?;
        if matches!(t, DisplayFormatType::Verbose) {
            for (partition, predicate) in partitions.predicates().iter().enumerate() {
                write!(f, " partition[{partition}]=({predicate})")?;
            }
        }
        Ok(())
    }
}

/// Convert a `PhysicalExpr` to a logical `Expr` for use with the Unparser.
/// Returns `None` if the expression cannot be safely converted.
fn physical_expr_to_logical_expr(
    expr: &Arc<dyn datafusion::physical_plan::PhysicalExpr>,
) -> Option<Expr> {
    use datafusion::physical_expr::expressions::{
        BinaryExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, Literal, NegativeExpr,
        NotExpr,
    };

    if let Some(col) = expr.downcast_ref::<Column>() {
        return Some(Expr::Column(datafusion::common::Column::new_unqualified(
            col.name(),
        )));
    }

    if let Some(lit) = expr.downcast_ref::<Literal>() {
        return Some(Expr::Literal(lit.value().clone(), None));
    }

    if let Some(bin) = expr.downcast_ref::<BinaryExpr>() {
        let left = physical_expr_to_logical_expr(bin.left())?;
        let right = physical_expr_to_logical_expr(bin.right())?;
        return Some(Expr::BinaryExpr(datafusion::logical_expr::BinaryExpr::new(
            Box::new(left),
            *bin.op(),
            Box::new(right),
        )));
    }

    if let Some(not) = expr.downcast_ref::<NotExpr>() {
        let inner = physical_expr_to_logical_expr(not.arg())?;
        return Some(Expr::Not(Box::new(inner)));
    }

    if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
        let inner = physical_expr_to_logical_expr(is_null.arg())?;
        return Some(Expr::IsNull(Box::new(inner)));
    }

    if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
        let inner = physical_expr_to_logical_expr(is_not_null.arg())?;
        return Some(Expr::IsNotNull(Box::new(inner)));
    }

    if let Some(neg) = expr.downcast_ref::<NegativeExpr>() {
        let inner = physical_expr_to_logical_expr(neg.arg())?;
        return Some(Expr::Negative(Box::new(inner)));
    }

    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        let inner = physical_expr_to_logical_expr(cast.expr())?;
        return Some(Expr::Cast(datafusion::logical_expr::Cast::new(
            Box::new(inner),
            cast.cast_type().clone(),
        )));
    }

    if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
        let value = physical_expr_to_logical_expr(in_list.expr())?;
        let list: Option<Vec<Expr>> = in_list
            .list()
            .iter()
            .map(physical_expr_to_logical_expr)
            .collect();
        let list = list?;
        return Some(Expr::InList(datafusion::logical_expr::expr::InList::new(
            Box::new(value),
            list,
            in_list.negated(),
        )));
    }

    None
}

/// Convert a `PhysicalExpr` to a SQL string fragment for filter pushdown,
/// using the Unparser with the given dialect for correct identifier quoting
/// and operator support.
/// Returns `None` if the expression cannot be safely converted.
fn physical_expr_to_sql(
    expr: &Arc<dyn datafusion::physical_plan::PhysicalExpr>,
    dialect: &dyn Dialect,
) -> Option<String> {
    let logical_expr = physical_expr_to_logical_expr(expr)?;
    let unparser = Unparser::new(dialect);
    unparser
        .expr_to_sql(&logical_expr)
        .ok()
        .map(|e| e.to_string())
}

/// Insert additional WHERE conditions into a SQL string.
/// Handles the case where a WHERE clause already exists (appends with AND)
/// and where it doesn't (inserts WHERE before ORDER BY / LIMIT / end).
fn insert_where_clause(sql: &str, conditions: &str) -> String {
    let upper = sql.to_uppercase();

    // Find existing WHERE clause
    if let Some(where_pos) = upper.find(" WHERE ") {
        // Find the end of the WHERE clause (before ORDER BY, LIMIT, GROUP BY, HAVING)
        let after_where = where_pos + 7; // skip " WHERE "

        // Find the position of the next major clause
        let next_clause_pos = [" ORDER BY ", " LIMIT ", " GROUP BY ", " HAVING "]
            .iter()
            .filter_map(|kw| upper[after_where..].find(kw).map(|p| after_where + p))
            .min()
            .unwrap_or(sql.len());

        format!(
            "{} AND ({conditions}){}",
            &sql[..next_clause_pos],
            &sql[next_clause_pos..]
        )
    } else {
        // No WHERE clause — insert before ORDER BY / LIMIT or at end
        let insert_pos = [" ORDER BY ", " LIMIT ", " GROUP BY ", " HAVING "]
            .iter()
            .filter_map(|kw| upper.find(kw))
            .min()
            .unwrap_or(sql.len());

        format!(
            "{} WHERE {conditions}{}",
            &sql[..insert_pos],
            &sql[insert_pos..]
        )
    }
}

impl<T: 'static, P: 'static> ExecutionPlan for SqlExec<T, P> {
    fn name(&self) -> &'static str {
        "SqlExec"
    }

    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.projected_schema)
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn replace_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn supports_limit_pushdown(&self) -> bool {
        true
    }

    fn fetch(&self) -> Option<usize> {
        let upper = self.sql.to_uppercase();
        let limit_pos = upper.rfind(" LIMIT ")?;
        let after_limit = &self.sql[limit_pos + 7..]; // skip " LIMIT "
        after_limit.trim().parse::<usize>().ok()
    }

    fn try_pushdown_sort(
        &self,
        order: &[PhysicalSortExpr],
    ) -> DataFusionResult<SortOrderPushdownResult<Arc<dyn ExecutionPlan>>> {
        use datafusion::logical_expr::expr::Sort;
        use datafusion::physical_expr::expressions::Column;

        if order.is_empty() {
            return Ok(SortOrderPushdownResult::Unsupported);
        }

        let unparser = Unparser::new(self.dialect());

        // Build ORDER BY clause from physical sort expressions using the Unparser
        let mut order_by_parts = Vec::with_capacity(order.len());
        for sort_expr in order {
            let Some(col) = sort_expr.expr.downcast_ref::<Column>() else {
                return Ok(SortOrderPushdownResult::Unsupported);
            };
            let logical_sort = Sort::new(
                Expr::Column(datafusion::common::Column::new_unqualified(col.name())),
                !sort_expr.options.descending,
                sort_expr.options.nulls_first,
            );
            let order_by_expr = unparser.sort_to_sql(&logical_sort).map_err(|e| {
                DataFusionError::Internal(format!("Failed to unparse sort expression: {e}"))
            })?;
            order_by_parts.push(order_by_expr.to_string());
        }

        let order_by_clause = format!("ORDER BY {}", order_by_parts.join(", "));

        // Insert ORDER BY before LIMIT (if present) or at the end
        let sql = &self.sql;
        let new_sql = if let Some(limit_pos) = sql.to_uppercase().rfind(" LIMIT ") {
            format!(
                "{} {order_by_clause}{}",
                &sql[..limit_pos],
                &sql[limit_pos..]
            )
        } else {
            format!("{sql} {order_by_clause}")
        };

        let mut new_exec = self.with_sql(new_sql);

        // Update equivalence properties to reflect the output ordering
        let eq_properties = EquivalenceProperties::new_with_orderings(
            Arc::clone(&self.projected_schema),
            vec![order.to_vec()],
        );
        new_exec.properties =
            Arc::new(PlanProperties::clone(&new_exec.properties).with_eq_properties(eq_properties));

        // Return Inexact rather than Exact so DataFusion keeps the SortExec wrapper
        // above us. Exact would replace the SortExec with `inner`, which loses the
        // SortExec's embedded fetch (`ORDER BY ... LIMIT N` is represented as a
        // single SortExec with fetch=N in DF 52). Keeping the SortExec preserves the
        // fetch as a TopK applied to our already-sorted SQL output.
        // We can use Exact once we use DF version which includes PR https://github.com/apache/datafusion/pull/21182
        Ok(SortOrderPushdownResult::Inexact {
            inner: Arc::new(new_exec),
        })
    }

    fn with_fetch(&self, limit: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        let limit = limit?;

        let sql = &self.sql;
        let upper = sql.to_uppercase();

        // Replace existing LIMIT or append one
        let new_sql = if let Some(limit_pos) = upper.rfind(" LIMIT ") {
            format!("{} LIMIT {limit}", &sql[..limit_pos])
        } else {
            format!("{sql} LIMIT {limit}")
        };

        // DataFusion may treat this node's fetch as the limit of the whole query, so
        // the LIMIT must apply to all rows, not to each partition: run one query.
        let mut new_exec = self.with_sql(new_sql);
        if new_exec.partitions.take().is_some() {
            new_exec.properties = Arc::new(
                PlanProperties::clone(&new_exec.properties)
                    .with_partitioning(Partitioning::UnknownPartitioning(1)),
            );
        }
        Some(Arc::new(new_exec))
    }

    fn handle_child_pushdown_result(
        &self,
        _phase: FilterPushdownPhase,
        child_pushdown_result: ChildPushdownResult,
        _config: &ConfigOptions,
    ) -> DataFusionResult<FilterPushdownPropagation<Arc<dyn ExecutionPlan>>> {
        let mut accepted_filters = Vec::new();
        let mut filter_results = Vec::with_capacity(child_pushdown_result.parent_filters.len());
        let mut any_accepted = false;

        for parent_filter in &child_pushdown_result.parent_filters {
            match physical_expr_to_sql(&parent_filter.filter, self.dialect()) {
                Some(sql_fragment) => {
                    accepted_filters.push(sql_fragment);
                    filter_results.push(PushedDown::Yes);
                    any_accepted = true;
                }
                None => {
                    filter_results.push(PushedDown::No);
                }
            }
        }

        if !any_accepted {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                filter_results,
            ));
        }

        let where_clause = accepted_filters.join(" AND ");

        // Insert WHERE conditions into the SQL
        let new_sql = insert_where_clause(&self.sql, &where_clause);

        let new_exec = self.with_sql(new_sql);

        Ok(
            FilterPushdownPropagation::with_parent_pushdown_result(filter_results)
                .with_updated_node(Arc::new(new_exec) as Arc<dyn ExecutionPlan>),
        )
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let schema = self.schema();

        let Some(partitions) = &self.partitions else {
            let sql = self.sql().map_err(to_execution_error)?;
            tracing::debug!("SqlExec sql: {sql}");
            let fut = get_stream(Arc::clone(&self.pool), sql, Arc::clone(&schema));
            let stream = futures::stream::once(fut).try_flatten();
            return Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)));
        };

        let sql = partitions.sql_for(&self.sql, partition)?;
        tracing::debug!(
            "SqlExec partition {partition}/{} sql: {sql}",
            partitions.len()
        );
        // Taken now (not when first polled) so the run counts this partition even if
        // its stream is dropped unpolled.
        let lease = partitions.lease_session(&context);
        let pool = Arc::clone(&self.pool);
        let projected_schema = Arc::clone(&schema);
        let fut = async move {
            let session = match &lease {
                Some(lease) => lease.session().await?,
                None => None,
            };
            let stream =
                get_stream_holding_connection(pool, sql, projected_schema, session).await?;
            // The lease lives as long as the partition's stream.
            Ok::<_, DataFusionError>(stream.map(move |batch| {
                let _lease = &lease;
                batch
            }))
        };
        let stream = futures::stream::once(fut).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

pub async fn get_stream<T: 'static, P: 'static>(
    pool: Arc<dyn DbConnectionPool<T, P> + Send + Sync>,
    sql: String,
    projected_schema: SchemaRef,
) -> DataFusionResult<SendableRecordBatchStream> {
    let conn = pool.connect().await.map_err(to_execution_error)?;

    query_arrow(conn, sql, Some(projected_schema))
        .await
        .map_err(to_execution_error)
}

/// Calls `$call` (the same method name on the sync and async connection APIs) on a
/// held connection. The async reference is taken in its own statement so nothing that
/// isn't `Sync` is borrowed across the `.await`.
macro_rules! on_held_connection {
    ($held:expr, $conn:ident => $call:expr) => {{
        let async_conn = $held.async_conn()?;
        match async_conn {
            Some($conn) => $call.await.map_err(to_execution_error),
            None => {
                let $conn = $held.sync_conn()?;
                $call.map_err(to_execution_error)
            }
        }
    }};
}

/// Like [`get_stream`], but the returned stream keeps its pooled connection until the
/// stream is dropped.
///
/// `get_stream` gives the connection back to the pool once the query has started. For
/// clients that queue queries on one connection (such as tokio-postgres), the next
/// caller can then get the same connection and wait for this whole result set first.
/// Partitions must not share a connection like that, or they run one after another.
///
/// With a `session`, its prelude runs before the query and its epilogue after the last
/// batch. If the stream (or this future) is dropped before the results are fully read,
/// the connection is passed to [`DbConnection::abandon`](db_connection_pool::dbconnection::DbConnection::abandon)
/// with the session's abort statements, which may cancel the query. Because the
/// connection is still held at that point, a cancel can't reach another caller's query.
pub async fn get_stream_holding_connection<T: 'static, P: 'static>(
    pool: Arc<dyn DbConnectionPool<T, P> + Send + Sync>,
    sql: String,
    projected_schema: SchemaRef,
    session: Option<Arc<dyn ScanSession>>,
) -> DataFusionResult<SendableRecordBatchStream> {
    let abort = session
        .as_ref()
        .map(|session| session.partition_abort())
        .unwrap_or_default();
    let mut held = HeldConnection {
        conn: Some(pool.connect().await.map_err(to_execution_error)?),
        finished: false,
        abort,
        session: session.clone(),
    };

    if let Some(session) = &session {
        for statement in session.partition_prelude() {
            on_held_connection!(held, conn => conn.execute(&statement, &[]))?;
        }
    }

    let stream = on_held_connection!(held, conn => conn.query_arrow(&sql, &[], Some(Arc::clone(&projected_schema))))?;

    let schema = stream.schema();
    let epilogue = session
        .map(|session| session.partition_epilogue())
        .unwrap_or_default();

    // Runs once `stream` is exhausted (`chain` polls it only then). If the stream is
    // dropped earlier, this future is dropped unstarted and `held` abandons the query.
    let finish = futures::stream::once(async move {
        for statement in &epilogue {
            on_held_connection!(held, conn => conn.execute(statement, &[]))?;
        }
        held.mark_finished();
        Ok::<_, DataFusionError>(())
    })
    .filter_map(|result| async move { result.err().map(Err) });

    Ok(Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream.chain(finish),
    )))
}

/// A connection that stays out of the pool until its query's results are read.
struct HeldConnection<T: 'static, P: 'static> {
    conn: Option<Box<dyn db_connection_pool::dbconnection::DbConnection<T, P>>>,
    /// Set once the results were read to the end (and any epilogue ran).
    finished: bool,
    /// Statements for `abandon` (from the scan session).
    abort: Vec<String>,
    /// Keeps the scan session alive until this partition is done with it.
    session: Option<Arc<dyn ScanSession>>,
}

impl<T: 'static, P: 'static> HeldConnection<T, P> {
    fn connection(
        &self,
    ) -> DataFusionResult<&dyn db_connection_pool::dbconnection::DbConnection<T, P>> {
        self.conn
            .as_deref()
            .ok_or_else(|| DataFusionError::Internal("held connection missing".to_string()))
    }

    /// The connection's async API, or `None` if it's a sync connection.
    fn async_conn(
        &self,
    ) -> DataFusionResult<Option<&dyn db_connection_pool::dbconnection::AsyncDbConnection<T, P>>>
    {
        Ok(self.connection()?.as_async())
    }

    fn sync_conn(
        &self,
    ) -> DataFusionResult<&dyn db_connection_pool::dbconnection::SyncDbConnection<T, P>> {
        self.connection()?.as_sync().ok_or_else(|| {
            to_execution_error(
                db_connection_pool::dbconnection::Error::UnableToDowncastConnection {},
            )
        })
    }

    fn mark_finished(&mut self) {
        self.finished = true;
    }
}

impl<T: 'static, P: 'static> Drop for HeldConnection<T, P> {
    fn drop(&mut self) {
        if let Some(conn) = self.conn.take() {
            if !self.finished {
                conn.abandon(std::mem::take(&mut self.abort));
            }
        }
        // The session (if this was its last user) is released after the connection.
        self.session.take();
    }
}

#[allow(clippy::needless_pass_by_value)]
pub fn to_execution_error(
    e: impl Into<Box<dyn std::error::Error + Send + Sync>>,
) -> DataFusionError {
    DataFusionError::Execution(format!("{}", e.into()).to_string())
}

#[cfg(test)]
mod tests {
    use std::{error::Error, sync::Arc};

    use datafusion::common::TableReference;
    use tracing::{level_filters::LevelFilter, subscriber::DefaultGuard, Dispatch};

    use crate::sql::sql_provider_datafusion::SqlTable;

    fn setup_tracing() -> DefaultGuard {
        let subscriber: tracing_subscriber::FmtSubscriber = tracing_subscriber::fmt()
            .with_max_level(LevelFilter::DEBUG)
            .finish();

        let dispatch = Dispatch::new(subscriber);
        tracing::dispatcher::set_default(&dispatch)
    }

    mod sql_table_plan_to_sql_tests {
        use std::any::Any;

        use async_trait::async_trait;
        use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
        use datafusion::sql::unparser::dialect::{Dialect, SqliteDialect};
        use datafusion::{
            common::TableReference,
            logical_expr::{col, lit},
        };

        use crate::sql::db_connection_pool::{
            dbconnection::DbConnection, DbConnectionPool, JoinPushDown,
        };

        use super::*;

        struct MockConn {}

        impl DbConnection<(), &'static dyn ToString> for MockConn {
            fn as_any(&self) -> &dyn Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }

        struct MockDBPool {}

        #[async_trait]
        impl DbConnectionPool<(), &'static dyn ToString> for MockDBPool {
            async fn connect(
                &self,
            ) -> Result<
                Box<dyn DbConnection<(), &'static dyn ToString>>,
                Box<dyn Error + Send + Sync>,
            > {
                Ok(Box::new(MockConn {}))
            }

            fn join_push_down(&self) -> JoinPushDown {
                JoinPushDown::Disallow
            }
        }

        fn new_sql_table(
            table_reference: &'static str,
            dialect: Option<Arc<dyn Dialect + Send + Sync>>,
        ) -> Result<SqlTable<(), &'static dyn ToString>, Box<dyn Error + Send + Sync>> {
            let fields = vec![
                Field::new("name", DataType::Utf8, false),
                Field::new("age", DataType::Int16, false),
                Field::new(
                    "createdDate",
                    DataType::Timestamp(TimeUnit::Millisecond, None),
                    false,
                ),
                Field::new("userId", DataType::LargeUtf8, false),
                Field::new("active", DataType::Boolean, false),
                Field::new("5e48", DataType::LargeUtf8, false),
            ];
            let schema = Arc::new(Schema::new(fields));
            let pool = Arc::new(MockDBPool {})
                as Arc<dyn DbConnectionPool<(), &'static dyn ToString> + Send + Sync>;
            let table_ref = TableReference::parse_str(table_reference);

            let sql_table = SqlTable::new_with_schema(table_reference, &pool, schema, table_ref);
            if let Some(dialect) = dialect {
                Ok(sql_table.with_dialect(dialect))
            } else {
                Ok(sql_table)
            }
        }

        #[tokio::test]
        async fn test_sql_to_string() -> Result<(), Box<dyn Error + Send + Sync>> {
            let sql_table = new_sql_table("users", Some(Arc::new(SqliteDialect {})))?;
            let result = sql_table.scan_to_sql(Some(&vec![0]), &[], None)?;
            assert_eq!(result, "SELECT `users`.`name` FROM `users`");
            Ok(())
        }

        #[tokio::test]
        async fn test_sql_to_string_with_filters_and_limit(
        ) -> Result<(), Box<dyn Error + Send + Sync>> {
            let filters = vec![col("age").gt_eq(lit(30)).and(col("name").eq(lit("x")))];
            let sql_table = new_sql_table("users", Some(Arc::new(SqliteDialect {})))?;
            let result = sql_table.scan_to_sql(Some(&vec![0, 1]), &filters, Some(3))?;
            assert_eq!(
                result,
                "SELECT `users`.`name`, `users`.`age` FROM `users` WHERE ((`users`.`age` >= 30) AND (`users`.`name` = 'x')) LIMIT 3"
            );
            Ok(())
        }
    }

    mod sort_pushdown_tests {
        use crate::sql::sql_provider_datafusion::SqlExec;
        use arrow::compute::SortOptions;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::physical_expr::expressions::Column;
        use datafusion::physical_expr::PhysicalSortExpr;
        use datafusion::physical_plan::sort_pushdown::SortOrderPushdownResult;
        use datafusion::physical_plan::ExecutionPlan;
        use datafusion::sql::unparser::dialect::DefaultDialect;
        use std::sync::Arc;

        use crate::sql::db_connection_pool::{
            dbconnection::DbConnection, DbConnectionPool, JoinPushDown,
        };

        struct MockConn {}

        impl DbConnection<(), &'static dyn ToString> for MockConn {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        struct MockDBPool {}

        #[async_trait::async_trait]
        impl DbConnectionPool<(), &'static dyn ToString> for MockDBPool {
            async fn connect(
                &self,
            ) -> Result<
                Box<dyn DbConnection<(), &'static dyn ToString>>,
                Box<dyn std::error::Error + Send + Sync>,
            > {
                Ok(Box::new(MockConn {}))
            }

            fn join_push_down(&self) -> JoinPushDown {
                JoinPushDown::Disallow
            }
        }

        fn make_exec(sql: &str) -> SqlExec<(), &'static dyn ToString> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("name", DataType::Utf8, false),
                Field::new("age", DataType::Int16, false),
            ]));
            let pool = Arc::new(MockDBPool {})
                as Arc<dyn DbConnectionPool<(), &'static dyn ToString> + Send + Sync>;
            SqlExec::new(
                None,
                &schema,
                pool,
                sql.to_string(),
                Arc::new(DefaultDialect {}),
            )
            .unwrap()
        }

        #[test]
        fn test_sort_pushdown_single_column_asc() {
            let exec = make_exec("SELECT \"name\", \"age\" FROM \"users\"");
            let order = vec![PhysicalSortExpr {
                expr: Arc::new(Column::new("name", 0)),
                options: SortOptions {
                    descending: false,
                    nulls_first: true,
                },
            }];

            match exec.try_pushdown_sort(&order).unwrap() {
                SortOrderPushdownResult::Inexact { inner } => {
                    let sql_exec = inner
                        .downcast_ref::<SqlExec<(), &'static dyn ToString>>()
                        .unwrap();
                    assert_eq!(
                        sql_exec.sql().unwrap(),
                        "SELECT \"name\", \"age\" FROM \"users\" ORDER BY \"name\" ASC NULLS FIRST"
                    );
                }
                other => panic!("Expected Inexact, got {:?}", sort_result_name(&other)),
            }
        }

        #[test]
        fn test_sort_pushdown_desc_nulls_last() {
            let exec = make_exec("SELECT \"name\", \"age\" FROM \"users\"");
            let order = vec![PhysicalSortExpr {
                expr: Arc::new(Column::new("age", 1)),
                options: SortOptions {
                    descending: true,
                    nulls_first: false,
                },
            }];

            match exec.try_pushdown_sort(&order).unwrap() {
                SortOrderPushdownResult::Inexact { inner } => {
                    let sql_exec = inner
                        .downcast_ref::<SqlExec<(), &'static dyn ToString>>()
                        .unwrap();
                    assert_eq!(
                        sql_exec.sql().unwrap(),
                        "SELECT \"name\", \"age\" FROM \"users\" ORDER BY age DESC NULLS LAST"
                    );
                }
                other => panic!("Expected Inexact, got {:?}", sort_result_name(&other)),
            }
        }

        #[test]
        fn test_sort_pushdown_multiple_columns() {
            let exec = make_exec("SELECT \"name\", \"age\" FROM \"users\"");
            let order = vec![
                PhysicalSortExpr {
                    expr: Arc::new(Column::new("age", 1)),
                    options: SortOptions {
                        descending: true,
                        nulls_first: true,
                    },
                },
                PhysicalSortExpr {
                    expr: Arc::new(Column::new("name", 0)),
                    options: SortOptions {
                        descending: false,
                        nulls_first: false,
                    },
                },
            ];

            match exec.try_pushdown_sort(&order).unwrap() {
                SortOrderPushdownResult::Inexact { inner } => {
                    let sql_exec = inner
                        .downcast_ref::<SqlExec<(), &'static dyn ToString>>()
                        .unwrap();
                    assert_eq!(
                        sql_exec.sql().unwrap(),
                        "SELECT \"name\", \"age\" FROM \"users\" ORDER BY age DESC NULLS FIRST, \"name\" ASC NULLS LAST"
                    );
                }
                other => panic!("Expected Inexact, got {:?}", sort_result_name(&other)),
            }
        }

        #[test]
        fn test_sort_pushdown_with_limit() {
            let exec =
                make_exec("SELECT \"name\", \"age\" FROM \"users\" WHERE \"age\" > 30 LIMIT 10");
            let order = vec![PhysicalSortExpr {
                expr: Arc::new(Column::new("name", 0)),
                options: SortOptions {
                    descending: false,
                    nulls_first: true,
                },
            }];

            match exec.try_pushdown_sort(&order).unwrap() {
                SortOrderPushdownResult::Inexact { inner } => {
                    let sql_exec = inner
                        .downcast_ref::<SqlExec<(), &'static dyn ToString>>()
                        .unwrap();
                    assert_eq!(
                        sql_exec.sql().unwrap(),
                        "SELECT \"name\", \"age\" FROM \"users\" WHERE \"age\" > 30 ORDER BY \"name\" ASC NULLS FIRST LIMIT 10"
                    );
                }
                other => panic!("Expected Inexact, got {:?}", sort_result_name(&other)),
            }
        }

        #[test]
        fn test_sort_pushdown_empty_order_returns_unsupported() {
            let exec = make_exec("SELECT \"name\" FROM \"users\"");
            match exec.try_pushdown_sort(&[]).unwrap() {
                SortOrderPushdownResult::Unsupported => {}
                other => panic!("Expected Unsupported, got {:?}", sort_result_name(&other)),
            }
        }

        #[test]
        fn test_sort_pushdown_updates_output_ordering() {
            let exec = make_exec("SELECT \"name\", \"age\" FROM \"users\"");
            let order = vec![PhysicalSortExpr {
                expr: Arc::new(Column::new("name", 0)),
                options: SortOptions {
                    descending: false,
                    nulls_first: true,
                },
            }];

            match exec.try_pushdown_sort(&order).unwrap() {
                SortOrderPushdownResult::Inexact { inner } => {
                    let orderings = inner.properties().output_ordering();
                    assert!(orderings.is_some(), "Output ordering should be set");
                    let output_order = orderings.unwrap();
                    assert_eq!(output_order.len(), 1);
                }
                other => panic!("Expected Inexact, got {:?}", sort_result_name(&other)),
            }
        }

        fn sort_result_name(
            result: &SortOrderPushdownResult<Arc<dyn ExecutionPlan>>,
        ) -> &'static str {
            match result {
                SortOrderPushdownResult::Exact { .. } => "Exact",
                SortOrderPushdownResult::Inexact { .. } => "Inexact",
                SortOrderPushdownResult::Unsupported => "Unsupported",
            }
        }
    }

    mod with_fetch_tests {
        use crate::sql::sql_provider_datafusion::SqlExec;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::physical_plan::ExecutionPlan;
        use datafusion::sql::unparser::dialect::DefaultDialect;
        use std::sync::Arc;

        use crate::sql::db_connection_pool::{
            dbconnection::DbConnection, DbConnectionPool, JoinPushDown,
        };

        struct MockConn {}

        impl DbConnection<(), &'static dyn ToString> for MockConn {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        struct MockDBPool {}

        #[async_trait::async_trait]
        impl DbConnectionPool<(), &'static dyn ToString> for MockDBPool {
            async fn connect(
                &self,
            ) -> Result<
                Box<dyn DbConnection<(), &'static dyn ToString>>,
                Box<dyn std::error::Error + Send + Sync>,
            > {
                Ok(Box::new(MockConn {}))
            }

            fn join_push_down(&self) -> JoinPushDown {
                JoinPushDown::Disallow
            }
        }

        fn make_exec(sql: &str) -> SqlExec<(), &'static dyn ToString> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("name", DataType::Utf8, false),
                Field::new("age", DataType::Int16, false),
            ]));
            let pool = Arc::new(MockDBPool {})
                as Arc<dyn DbConnectionPool<(), &'static dyn ToString> + Send + Sync>;
            SqlExec::new(
                None,
                &schema,
                pool,
                sql.to_string(),
                Arc::new(DefaultDialect {}),
            )
            .unwrap()
        }

        #[test]
        fn test_with_fetch_appends_limit() {
            let exec = make_exec("SELECT \"name\", \"age\" FROM \"users\"");
            let result = exec.with_fetch(Some(10)).unwrap();
            let sql_exec = result
                .downcast_ref::<SqlExec<(), &'static dyn ToString>>()
                .unwrap();
            assert_eq!(
                sql_exec.sql().unwrap(),
                "SELECT \"name\", \"age\" FROM \"users\" LIMIT 10"
            );
        }

        #[test]
        fn test_with_fetch_replaces_existing_limit() {
            let exec = make_exec("SELECT \"name\", \"age\" FROM \"users\" LIMIT 100");
            let result = exec.with_fetch(Some(5)).unwrap();
            let sql_exec = result
                .downcast_ref::<SqlExec<(), &'static dyn ToString>>()
                .unwrap();
            assert_eq!(
                sql_exec.sql().unwrap(),
                "SELECT \"name\", \"age\" FROM \"users\" LIMIT 5"
            );
        }

        #[test]
        fn test_with_fetch_none_returns_none() {
            let exec = make_exec("SELECT \"name\" FROM \"users\"");
            assert!(exec.with_fetch(None).is_none());
        }

        #[test]
        fn test_with_fetch_preserves_order_by() {
            let exec = make_exec(
                "SELECT \"name\", \"age\" FROM \"users\" ORDER BY \"name\" ASC NULLS FIRST LIMIT 50",
            );
            let result = exec.with_fetch(Some(10)).unwrap();
            let sql_exec = result
                .downcast_ref::<SqlExec<(), &'static dyn ToString>>()
                .unwrap();
            assert_eq!(
                sql_exec.sql().unwrap(),
                "SELECT \"name\", \"age\" FROM \"users\" ORDER BY \"name\" ASC NULLS FIRST LIMIT 10"
            );
        }
    }

    #[test]
    fn test_references() {
        let table_ref = TableReference::bare("test");
        assert_eq!(format!("{table_ref}"), "test");
    }

    mod fetch_tests {
        use crate::sql::sql_provider_datafusion::SqlExec;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::physical_plan::ExecutionPlan;
        use datafusion::sql::unparser::dialect::DefaultDialect;
        use std::sync::Arc;

        use crate::sql::db_connection_pool::{
            dbconnection::DbConnection, DbConnectionPool, JoinPushDown,
        };

        struct MockConn {}
        impl DbConnection<(), &'static dyn ToString> for MockConn {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }
        struct MockDBPool {}
        #[async_trait::async_trait]
        impl DbConnectionPool<(), &'static dyn ToString> for MockDBPool {
            async fn connect(
                &self,
            ) -> Result<
                Box<dyn DbConnection<(), &'static dyn ToString>>,
                Box<dyn std::error::Error + Send + Sync>,
            > {
                Ok(Box::new(MockConn {}))
            }
            fn join_push_down(&self) -> JoinPushDown {
                JoinPushDown::Disallow
            }
        }

        fn make_exec(sql: &str) -> SqlExec<(), &'static dyn ToString> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("a", DataType::Int32, false),
                Field::new("b", DataType::Utf8, false),
            ]));
            let pool = Arc::new(MockDBPool {})
                as Arc<dyn DbConnectionPool<(), &'static dyn ToString> + Send + Sync>;
            SqlExec::new(
                None,
                &schema,
                pool,
                sql.to_string(),
                Arc::new(DefaultDialect {}),
            )
            .unwrap()
        }

        #[test]
        fn test_fetch_returns_none_when_no_limit() {
            let exec = make_exec("SELECT * FROM t");
            assert_eq!(exec.fetch(), None);
        }

        #[test]
        fn test_fetch_returns_limit_value() {
            let exec = make_exec("SELECT * FROM t LIMIT 42");
            assert_eq!(exec.fetch(), Some(42));
        }

        #[test]
        fn test_fetch_with_order_by_and_limit() {
            let exec = make_exec("SELECT * FROM t ORDER BY a LIMIT 10");
            assert_eq!(exec.fetch(), Some(10));
        }

        #[test]
        fn test_supports_limit_pushdown() {
            let exec = make_exec("SELECT * FROM t");
            assert!(exec.supports_limit_pushdown());
        }
    }

    mod physical_expr_to_sql_tests {
        use super::super::*;
        use datafusion::logical_expr::Operator;
        use datafusion::physical_expr::expressions::{
            BinaryExpr, Column, IsNotNullExpr, IsNullExpr, Literal, NotExpr,
        };
        use datafusion::scalar::ScalarValue;
        use datafusion::sql::unparser::dialect::DefaultDialect;

        fn col(name: &str) -> Arc<dyn datafusion::physical_plan::PhysicalExpr> {
            Arc::new(Column::new(name, 0))
        }

        fn lit_i32(v: i32) -> Arc<dyn datafusion::physical_plan::PhysicalExpr> {
            Arc::new(Literal::new(ScalarValue::Int32(Some(v))))
        }

        fn lit_str(s: &str) -> Arc<dyn datafusion::physical_plan::PhysicalExpr> {
            Arc::new(Literal::new(ScalarValue::Utf8(Some(s.to_string()))))
        }

        fn default_dialect() -> &'static dyn Dialect {
            &DefaultDialect {}
        }

        #[test]
        fn test_column() {
            let result = physical_expr_to_sql(&col("name"), default_dialect());
            assert_eq!(result, Some("\"name\"".to_string()));
        }

        #[test]
        fn test_literal_int() {
            let result = physical_expr_to_sql(&lit_i32(42), default_dialect());
            assert_eq!(result, Some("42".to_string()));
        }

        #[test]
        fn test_literal_string() {
            let result = physical_expr_to_sql(&lit_str("hello"), default_dialect());
            assert_eq!(result, Some("'hello'".to_string()));
        }

        #[test]
        fn test_literal_string_with_quote() {
            let result = physical_expr_to_sql(&lit_str("it's"), default_dialect());
            assert_eq!(result, Some("'it''s'".to_string()));
        }

        #[test]
        fn test_literal_null() {
            let expr: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(Literal::new(ScalarValue::Null));
            let result = physical_expr_to_sql(&expr, default_dialect());
            assert_eq!(result, Some("NULL".to_string()));
        }

        #[test]
        fn test_binary_eq() {
            let expr: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(BinaryExpr::new(col("age"), Operator::Gt, lit_i32(30)));
            let result = physical_expr_to_sql(&expr, default_dialect());
            assert_eq!(result, Some("(age > 30)".to_string()));
        }

        #[test]
        fn test_and_expression() {
            let left: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(BinaryExpr::new(col("a"), Operator::Gt, lit_i32(1)));
            let right: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(BinaryExpr::new(col("b"), Operator::Eq, lit_str("x")));
            let expr: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(BinaryExpr::new(left, Operator::And, right));
            let result = physical_expr_to_sql(&expr, default_dialect());
            assert_eq!(result, Some("((a > 1) AND (b = 'x'))".to_string()));
        }

        #[test]
        fn test_is_null() {
            let expr: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(IsNullExpr::new(col("x")));
            let result = physical_expr_to_sql(&expr, default_dialect());
            assert_eq!(result, Some("x IS NULL".to_string()));
        }

        #[test]
        fn test_is_not_null() {
            let expr: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(IsNotNullExpr::new(col("x")));
            let result = physical_expr_to_sql(&expr, default_dialect());
            assert_eq!(result, Some("x IS NOT NULL".to_string()));
        }

        #[test]
        fn test_not() {
            let inner: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(BinaryExpr::new(col("active"), Operator::Eq, lit_i32(1)));
            let expr: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(NotExpr::new(inner));
            let result = physical_expr_to_sql(&expr, default_dialect());
            assert_eq!(result, Some("NOT (active = 1)".to_string()));
        }

        #[test]
        fn test_literal_bool() {
            let expr: Arc<dyn datafusion::physical_plan::PhysicalExpr> =
                Arc::new(Literal::new(ScalarValue::Boolean(Some(true))));
            let result = physical_expr_to_sql(&expr, default_dialect());
            assert_eq!(result, Some("true".to_string()));
        }
    }

    mod insert_where_clause_tests {
        use super::super::insert_where_clause;

        #[test]
        fn test_no_existing_where() {
            let sql = "SELECT * FROM t";
            let result = insert_where_clause(sql, "\"a\" > 1");
            assert_eq!(result, "SELECT * FROM t WHERE \"a\" > 1");
        }

        #[test]
        fn test_existing_where() {
            let sql = "SELECT * FROM t WHERE \"b\" = 2";
            let result = insert_where_clause(sql, "\"a\" > 1");
            assert_eq!(result, "SELECT * FROM t WHERE \"b\" = 2 AND (\"a\" > 1)");
        }

        #[test]
        fn test_no_where_with_order_by() {
            let sql = "SELECT * FROM t ORDER BY a";
            let result = insert_where_clause(sql, "\"x\" = 1");
            assert_eq!(result, "SELECT * FROM t WHERE \"x\" = 1 ORDER BY a");
        }

        #[test]
        fn test_no_where_with_limit() {
            let sql = "SELECT * FROM t LIMIT 10";
            let result = insert_where_clause(sql, "\"x\" = 1");
            assert_eq!(result, "SELECT * FROM t WHERE \"x\" = 1 LIMIT 10");
        }

        #[test]
        fn test_existing_where_with_order_by_and_limit() {
            let sql = "SELECT * FROM t WHERE \"a\" = 1 ORDER BY b LIMIT 5";
            let result = insert_where_clause(sql, "\"c\" > 3");
            assert_eq!(
                result,
                "SELECT * FROM t WHERE \"a\" = 1 AND (\"c\" > 3) ORDER BY b LIMIT 5"
            );
        }

        #[test]
        fn test_no_where_with_order_by_and_limit() {
            let sql = "SELECT * FROM t ORDER BY b LIMIT 5";
            let result = insert_where_clause(sql, "\"c\" > 3");
            assert_eq!(result, "SELECT * FROM t WHERE \"c\" > 3 ORDER BY b LIMIT 5");
        }
    }

    mod constraints_tests {
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::common::{Constraint, Constraints};
        use datafusion::datasource::TableProvider;
        use std::sync::Arc;

        use crate::sql::db_connection_pool::{
            dbconnection::DbConnection, DbConnectionPool, JoinPushDown,
        };
        use crate::sql::sql_provider_datafusion::SqlTable;

        struct MockConn {}

        impl DbConnection<(), &'static dyn ToString> for MockConn {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        struct MockDBPool {}

        #[async_trait::async_trait]
        impl DbConnectionPool<(), &'static dyn ToString> for MockDBPool {
            async fn connect(
                &self,
            ) -> Result<
                Box<dyn DbConnection<(), &'static dyn ToString>>,
                Box<dyn std::error::Error + Send + Sync>,
            > {
                Ok(Box::new(MockConn {}))
            }

            fn join_push_down(&self) -> JoinPushDown {
                JoinPushDown::Disallow
            }
        }

        fn new_sql_table() -> SqlTable<(), &'static dyn ToString> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("email", DataType::Utf8, false),
            ]));
            let pool = Arc::new(MockDBPool {})
                as Arc<dyn DbConnectionPool<(), &'static dyn ToString> + Send + Sync>;
            SqlTable::new_with_schema("users", &pool, schema, "users")
        }

        #[test]
        fn test_constraints_default_to_none() {
            assert!(new_sql_table().constraints().is_none());
        }

        #[test]
        fn test_with_constraints_round_trips() {
            let constraints = Constraints::new_unverified(vec![
                Constraint::PrimaryKey(vec![0]),
                Constraint::Unique(vec![1]),
            ]);

            let table = new_sql_table().with_constraints(constraints.clone());

            assert_eq!(table.constraints(), Some(&constraints));
        }
    }

    mod partitioned_scan_tests {
        use std::sync::Arc;

        use async_trait::async_trait;
        use datafusion::arrow::compute::SortOptions;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::common::TableReference;
        use datafusion::datasource::TableProvider;
        use datafusion::error::{DataFusionError, Result as DataFusionResult};
        use datafusion::execution::TaskContext;
        use datafusion::physical_expr::expressions::Column;
        use datafusion::physical_expr::PhysicalSortExpr;
        use datafusion::physical_plan::displayable;
        use datafusion::physical_plan::sort_pushdown::SortOrderPushdownResult;
        use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
        use datafusion::prelude::{col, lit, SessionConfig, SessionContext};
        use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;

        use crate::sql::db_connection_pool::{
            dbconnection::DbConnection, DbConnectionPool, JoinPushDown,
        };
        use crate::sql::sql_provider_datafusion::{
            ScanPartitioner, SharedParserDialect, SqlExec, SqlTable,
        };

        type Exec = SqlExec<(), &'static dyn ToString>;

        struct MockConn {}

        impl DbConnection<(), &'static dyn ToString> for MockConn {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
                self
            }
        }

        struct MockDBPool {}

        #[async_trait]
        impl DbConnectionPool<(), &'static dyn ToString> for MockDBPool {
            async fn connect(
                &self,
            ) -> Result<
                Box<dyn DbConnection<(), &'static dyn ToString>>,
                Box<dyn std::error::Error + Send + Sync>,
            > {
                Ok(Box::new(MockConn {}))
            }

            fn join_push_down(&self) -> JoinPushDown {
                JoinPushDown::Disallow
            }
        }

        /// Returns `target` range predicates on "id" (or a fixed outcome).
        #[derive(Debug)]
        enum MockPartitioner {
            Ranges,
            Fails,
            TooMany,
            Capped(usize),
        }

        #[async_trait]
        impl ScanPartitioner for MockPartitioner {
            async fn partition_predicates(
                &self,
                _table: &TableReference,
                target: usize,
            ) -> DataFusionResult<Vec<String>> {
                match self {
                    MockPartitioner::Fails => {
                        Err(DataFusionError::Execution("catalog unavailable".into()))
                    }
                    MockPartitioner::TooMany => Ok((0..=target)
                        .map(|i| format!("\"id\" % {} = {i}", target + 1))
                        .collect()),
                    MockPartitioner::Ranges | MockPartitioner::Capped(_) => Ok((0..target)
                        .map(|i| format!("\"id\" % {target} = {i}"))
                        .collect()),
                }
            }

            fn max_partitions(&self) -> Option<usize> {
                match self {
                    MockPartitioner::Capped(max) => Some(*max),
                    _ => None,
                }
            }

            fn parser_dialect(&self) -> SharedParserDialect {
                Arc::new(PostgreSqlDialect {})
            }
        }

        fn table(partitioner: MockPartitioner) -> SqlTable<(), &'static dyn ToString> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("name", DataType::Utf8, false),
            ]));
            let pool = Arc::new(MockDBPool {})
                as Arc<dyn DbConnectionPool<(), &'static dyn ToString> + Send + Sync>;
            SqlTable::new_with_schema("users", &pool, schema, "users")
                .with_partitioner(Arc::new(partitioner))
        }

        async fn scan(
            table: &SqlTable<(), &'static dyn ToString>,
            target_partitions: usize,
            filters: &[datafusion::logical_expr::Expr],
            limit: Option<usize>,
        ) -> Arc<dyn ExecutionPlan> {
            let ctx = SessionContext::new_with_config(
                SessionConfig::new().with_target_partitions(target_partitions),
            );
            table
                .scan(&ctx.state(), None, filters, limit)
                .await
                .expect("scan should succeed")
        }

        fn exec(plan: &Arc<dyn ExecutionPlan>) -> &Exec {
            plan.downcast_ref::<Exec>()
                .expect("plan should be a SqlExec")
        }

        #[tokio::test]
        async fn splits_into_target_partitions() {
            let plan = scan(&table(MockPartitioner::Ranges), 3, &[], None).await;
            assert_eq!(plan.output_partitioning().partition_count(), 3);
            assert_eq!(
                exec(&plan).partition_sqls().unwrap(),
                vec![
                    r#"SELECT * FROM users WHERE "id" % 3 = 0"#,
                    r#"SELECT * FROM users WHERE "id" % 3 = 1"#,
                    r#"SELECT * FROM users WHERE "id" % 3 = 2"#,
                ]
            );
            assert_eq!(
                displayable(plan.as_ref()).one_line().to_string().trim(),
                r#"SqlExec partitions=3 sql=SELECT * FROM users"#
            );
        }

        #[tokio::test]
        async fn keeps_pushed_down_filters() {
            let plan = scan(
                &table(MockPartitioner::Ranges),
                2,
                &[col("name").eq(lit("a")).or(col("id").gt(lit(5_i64)))],
                None,
            )
            .await;
            let sqls = exec(&plan).partition_sqls().unwrap();
            assert_eq!(sqls.len(), 2);
            for (i, sql) in sqls.iter().enumerate() {
                assert!(
                    sql.ends_with(&format!(r#") AND ("id" % 2 = {i})"#)),
                    "unexpected partition SQL: {sql}"
                );
                assert!(sql.contains("WHERE ("), "filter must stay grouped: {sql}");
            }
        }

        #[tokio::test]
        async fn limit_keeps_one_partition() {
            let plan = scan(&table(MockPartitioner::Ranges), 4, &[], Some(10)).await;
            assert_eq!(plan.output_partitioning().partition_count(), 1);
            assert!(exec(&plan).scan_partitions().is_none());
        }

        #[tokio::test]
        async fn one_target_partition_keeps_one_partition() {
            let plan = scan(&table(MockPartitioner::Ranges), 1, &[], None).await;
            assert_eq!(plan.output_partitioning().partition_count(), 1);
        }

        #[tokio::test]
        async fn caps_partition_count() {
            let capped = table(MockPartitioner::Ranges).with_max_partitions(2);
            let plan = scan(&capped, 8, &[], None).await;
            assert_eq!(plan.output_partitioning().partition_count(), 2);

            let plan = scan(&table(MockPartitioner::Capped(3)), 8, &[], None).await;
            assert_eq!(plan.output_partitioning().partition_count(), 3);
        }

        #[tokio::test]
        async fn partitioner_errors_fall_back_to_one_partition() {
            let plan = scan(&table(MockPartitioner::Fails), 4, &[], None).await;
            assert_eq!(plan.output_partitioning().partition_count(), 1);

            let plan = scan(&table(MockPartitioner::TooMany), 4, &[], None).await;
            assert_eq!(plan.output_partitioning().partition_count(), 1);
        }

        #[tokio::test]
        async fn with_fetch_collapses_to_one_partition() {
            let plan = scan(&table(MockPartitioner::Ranges), 3, &[], None).await;
            let limited = exec(&plan).with_fetch(Some(5)).expect("fetch supported");
            assert_eq!(limited.output_partitioning().partition_count(), 1);
            assert_eq!(limited.fetch(), Some(5));
            assert_eq!(
                exec(&limited).partition_sqls().unwrap(),
                vec![r#"SELECT * FROM users LIMIT 5"#]
            );
        }

        #[tokio::test]
        async fn sort_pushdown_keeps_partitions() {
            let plan = scan(&table(MockPartitioner::Ranges), 2, &[], None).await;
            let order = vec![PhysicalSortExpr {
                expr: Arc::new(Column::new("id", 0)),
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            }];
            let SortOrderPushdownResult::Inexact { inner } =
                exec(&plan).try_pushdown_sort(&order).unwrap()
            else {
                panic!("expected Inexact sort pushdown");
            };
            assert_eq!(inner.output_partitioning().partition_count(), 2);
            for (i, sql) in exec(&inner).partition_sqls().unwrap().iter().enumerate() {
                assert_eq!(
                    sql,
                    &format!(
                        r#"SELECT * FROM users WHERE "id" % 2 = {i} ORDER BY id ASC NULLS LAST"#
                    )
                );
            }
        }

        #[tokio::test]
        async fn execute_rejects_unknown_partition() {
            let plan = scan(&table(MockPartitioner::Ranges), 2, &[], None).await;
            assert!(plan.execute(2, Arc::new(TaskContext::default())).is_err());
        }

        #[tokio::test]
        async fn single_partition_display_is_unchanged() {
            let plan = scan(&table(MockPartitioner::Ranges), 1, &[], None).await;
            assert_eq!(
                displayable(plan.as_ref()).one_line().to_string().trim(),
                r#"SqlExec sql=SELECT * FROM users"#
            );
        }

        /// Scan sessions start when a run's first partition is polled, once per run,
        /// and end when the run's partitions are all dropped.
        mod sessions {
            use std::sync::atomic::{AtomicUsize, Ordering};

            use futures::StreamExt;

            use super::*;
            use crate::sql::sql_provider_datafusion::ScanSession;

            #[derive(Debug, Default)]
            struct Counts {
                begun: AtomicUsize,
                ended: AtomicUsize,
            }

            #[derive(Debug)]
            struct CountingSession(Arc<Counts>);

            impl ScanSession for CountingSession {
                fn partition_prelude(&self) -> Vec<String> {
                    vec![]
                }
                fn partition_epilogue(&self) -> Vec<String> {
                    vec![]
                }
                fn partition_abort(&self) -> Vec<String> {
                    vec![]
                }
            }

            impl Drop for CountingSession {
                fn drop(&mut self) {
                    self.0.ended.fetch_add(1, Ordering::SeqCst);
                }
            }

            #[derive(Debug)]
            struct SessionPartitioner {
                counts: Arc<Counts>,
                fail: bool,
            }

            #[async_trait]
            impl ScanPartitioner for SessionPartitioner {
                async fn partition_predicates(
                    &self,
                    _table: &TableReference,
                    target: usize,
                ) -> DataFusionResult<Vec<String>> {
                    Ok((0..target)
                        .map(|i| format!("\"id\" % {target} = {i}"))
                        .collect())
                }

                fn parser_dialect(&self) -> SharedParserDialect {
                    Arc::new(PostgreSqlDialect {})
                }

                async fn begin_scan(
                    &self,
                    _table: &TableReference,
                ) -> DataFusionResult<Option<Arc<dyn ScanSession>>> {
                    if self.fail {
                        return Err(DataFusionError::Execution("no snapshots here".into()));
                    }
                    self.counts.begun.fetch_add(1, Ordering::SeqCst);
                    Ok(Some(Arc::new(CountingSession(Arc::clone(&self.counts)))))
                }
            }

            async fn session_plan(fail: bool) -> (Arc<dyn ExecutionPlan>, Arc<Counts>) {
                let counts = Arc::new(Counts::default());
                let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
                let pool = Arc::new(MockDBPool {})
                    as Arc<dyn DbConnectionPool<(), &'static dyn ToString> + Send + Sync>;
                let table = SqlTable::new_with_schema("users", &pool, schema, "users")
                    .with_partitioner(Arc::new(SessionPartitioner {
                        counts: Arc::clone(&counts),
                        fail,
                    }));
                (scan(&table, 3, &[], None).await, counts)
            }

            /// Runs every partition with one task context and returns each one's first
            /// item. (The mock connection can't run queries, so each one is an error
            /// raised after the session was started.)
            async fn run(plan: &Arc<dyn ExecutionPlan>) -> Vec<String> {
                let context = Arc::new(TaskContext::default());
                let mut streams: Vec<_> = (0..3)
                    .map(|p| plan.execute(p, Arc::clone(&context)).expect("execute"))
                    .collect();
                let mut errors = vec![];
                for stream in &mut streams {
                    let item = stream.next().await.expect("an item");
                    errors.push(item.expect_err("mock connection can't query").to_string());
                }
                errors
            }

            #[tokio::test]
            async fn planning_starts_no_session() {
                let (plan, counts) = session_plan(false).await;
                assert_eq!(exec(&plan).partition_count(), 3);
                let _ = displayable(plan.as_ref()).indent(true).to_string();
                assert_eq!(counts.begun.load(Ordering::SeqCst), 0);
            }

            #[tokio::test]
            async fn one_session_per_run_released_after_the_run() {
                let (plan, counts) = session_plan(false).await;

                run(&plan).await;
                assert_eq!(counts.begun.load(Ordering::SeqCst), 1, "shared by the run");
                // The run's partitions are gone, so the session ended though the plan
                // is still alive.
                assert_eq!(counts.ended.load(Ordering::SeqCst), 1);

                run(&plan).await;
                assert_eq!(counts.begun.load(Ordering::SeqCst), 2, "fresh per run");
                assert_eq!(counts.ended.load(Ordering::SeqCst), 2);
            }

            #[tokio::test]
            async fn partitions_run_one_after_another_share_the_session() {
                let (plan, counts) = session_plan(false).await;
                let context = Arc::new(TaskContext::default());
                for p in 0..3 {
                    let mut stream = plan.execute(p, Arc::clone(&context)).expect("execute");
                    let _ = stream.next().await;
                }
                assert_eq!(counts.begun.load(Ordering::SeqCst), 1);
                assert_eq!(counts.ended.load(Ordering::SeqCst), 1);
            }

            #[tokio::test]
            async fn partly_run_session_ends_with_the_plan() {
                let (plan, counts) = session_plan(false).await;
                let mut stream = plan
                    .execute(0, Arc::new(TaskContext::default()))
                    .expect("execute");
                let _ = stream.next().await;
                drop(stream);
                assert_eq!(counts.ended.load(Ordering::SeqCst), 0, "plan holds the run");
                drop(plan);
                assert_eq!(counts.ended.load(Ordering::SeqCst), 1);
            }

            #[tokio::test]
            async fn session_errors_fail_every_partition() {
                let (plan, _counts) = session_plan(true).await;
                assert_eq!(exec(&plan).partition_count(), 3, "still partitioned");
                for error in run(&plan).await {
                    assert!(
                        error.contains("Couldn't start the scan session")
                            && error.contains("no snapshots here"),
                        "{error}"
                    );
                }
            }
        }
    }
}
