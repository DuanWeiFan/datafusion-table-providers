//! Partitioned scans: splitting one table scan into several range queries.
//!
//! A [`ScanPartitioner`] returns one extra SQL predicate per partition (for example a
//! `ctid` or primary-key range). [`SqlTable`](super::SqlTable) asks it for predicates
//! at planning time, and [`SqlExec`](super::SqlExec) runs one query per partition,
//! with that partition's predicate `AND`ed into the scan's `WHERE` clause.
//!
//! The predicates are injected by parsing the generated SQL with sqlparser, rather
//! than by string splicing, so the existing `WHERE` clause keeps its meaning and the
//! predicates can use database-specific SQL (such as Postgres `ctid`) that isn't part
//! of DataFusion's schema.
//!
//! Partitioned output has no global order. Each partition still honours an
//! `ORDER BY` pushed down into the scan, and DataFusion merges the partitions.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use async_trait::async_trait;
use datafusion::common::TableReference;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::sql::sqlparser::{
    ast::{BinaryOperator, Expr as SqlExpr, SetExpr, Statement},
    dialect::{Dialect as ParserDialect, GenericDialect},
    parser::Parser,
};

/// A sqlparser dialect that can be shared across threads.
pub type SharedParserDialect = Arc<dyn ParserDialect + Send + Sync>;

/// Splits a table scan into partitions, each selected by an extra SQL predicate.
#[async_trait]
pub trait ScanPartitioner: Send + Sync + fmt::Debug {
    /// Returns one SQL predicate per partition, for at most `target` partitions.
    ///
    /// The predicates must be mutually exclusive and together select every row of
    /// `table`, or the scan returns duplicate or missing rows. Returning fewer than two
    /// predicates means "don't partition this scan".
    async fn partition_predicates(
        &self,
        table: &TableReference,
        target: usize,
    ) -> DataFusionResult<Vec<String>>;

    /// The most partitions this partitioner can serve at once (for example, what the
    /// connection pool can run in parallel). `None` means no limit of its own.
    fn max_partitions(&self) -> Option<usize> {
        None
    }

    /// The dialect used to parse the scan SQL and the predicates. Override it when the
    /// predicates use syntax the generic dialect doesn't parse.
    fn parser_dialect(&self) -> SharedParserDialect {
        Arc::new(GenericDialect {})
    }

    /// Called once each time a partitioned scan runs, when its first partition starts
    /// (not at planning time). Return a [`ScanSession`] to run statements around every
    /// partition's query, for example so all partitions read the same snapshot. The
    /// default returns `None`.
    ///
    /// # Errors
    ///
    /// An error fails every partition of that run. By the time a scan runs, its
    /// partition count is fixed, so it can't fall back to one query.
    async fn begin_scan(
        &self,
        _table: &TableReference,
    ) -> DataFusionResult<Option<Arc<dyn ScanSession>>> {
        Ok(None)
    }
}

/// Statements run on each partition's connection around its query. The session lives
/// until every partition of the run has finished or was dropped, or until the plan is
/// dropped or run again, whichever comes first.
pub trait ScanSession: Send + Sync + fmt::Debug {
    /// Run before the partition's query, in order.
    fn partition_prelude(&self) -> Vec<String>;

    /// Run after the partition's results were read to the end.
    fn partition_epilogue(&self) -> Vec<String>;

    /// Run when the partition was abandoned before its results were read (passed to
    /// `DbConnection::abandon`).
    fn partition_abort(&self) -> Vec<String>;
}

/// The partition predicates chosen for one scan.
#[derive(Clone)]
pub struct ScanPartitions {
    predicates: Arc<[String]>,
    parser_dialect: SharedParserDialect,
    sessions: Option<Arc<ScanSessionStarter>>,
}

impl fmt::Debug for ScanPartitions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScanPartitions")
            .field("predicates", &self.predicates)
            .field("sessions", &self.sessions)
            .finish_non_exhaustive()
    }
}

impl ScanPartitions {
    #[must_use]
    pub fn new(predicates: Vec<String>, parser_dialect: SharedParserDialect) -> Self {
        Self {
            predicates: predicates.into(),
            parser_dialect,
            sessions: None,
        }
    }

    /// Starts `partitioner`'s [`ScanSession`] for `table` each time the scan runs
    /// (see [`ScanPartitioner::begin_scan`]), and runs its statements around every
    /// partition's query.
    #[must_use]
    pub fn with_sessions_from(
        mut self,
        partitioner: Arc<dyn ScanPartitioner>,
        table: TableReference,
    ) -> Self {
        let partitions = self.predicates.len();
        self.sessions = Some(Arc::new(ScanSessionStarter {
            partitioner,
            table,
            partitions,
            current: Mutex::default(),
        }));
        self
    }

    /// Joins the run that `context` belongs to, so `partition` shares its session
    /// with the run's other partitions. Hold the returned lease until the partition
    /// is done. `None` when the scan has no sessions.
    pub(crate) fn lease_session(&self, context: &Arc<TaskContext>) -> Option<SessionLease> {
        self.sessions
            .as_ref()
            .map(|starter| ScanSessionStarter::lease(starter, context))
    }

    /// The number of partitions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.predicates.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.predicates.is_empty()
    }

    /// The predicate of each partition, in partition order.
    #[must_use]
    pub fn predicates(&self) -> &[String] {
        &self.predicates
    }

    /// The SQL for one partition: `base_sql` with that partition's predicate added.
    ///
    /// # Errors
    ///
    /// Returns an error if `partition` is out of range, or if `base_sql` or the
    /// predicate can't be parsed (see [`inject_predicate`]).
    pub fn sql_for(&self, base_sql: &str, partition: usize) -> DataFusionResult<String> {
        let predicate = self.predicates.get(partition).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "Partition {partition} requested from a scan with {} partitions",
                self.predicates.len()
            ))
        })?;
        inject_predicate(base_sql, predicate, self.parser_dialect.as_ref())
    }
}

/// Starts a partitioner's [`ScanSession`] when a partitioned scan runs, once per run.
///
/// A run is identified by its [`TaskContext`]: DataFusion passes the same one to every
/// partition of one execution, and a new one to each execution. So all partitions of
/// a run share one session (one snapshot), and running the plan again starts a fresh
/// one. The session starts on the first partition's first poll, not at planning time,
/// so planning (or `EXPLAIN`) never opens a transaction.
pub(crate) struct ScanSessionStarter {
    partitioner: Arc<dyn ScanPartitioner>,
    table: TableReference,
    /// Partitions per run.
    partitions: usize,
    /// The latest run. Held so partitions that a consumer runs one after another still
    /// share it; released once all of its partitions are done.
    current: Mutex<Option<CurrentRun>>,
}

impl fmt::Debug for ScanSessionStarter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScanSessionStarter")
            .field("partitioner", &self.partitioner)
            .field("table", &self.table)
            .finish_non_exhaustive()
    }
}

struct CurrentRun {
    context: Weak<TaskContext>,
    run: Arc<ScanRun>,
}

/// What `begin_scan` returned, with an error kept as its message so every partition of
/// the run can report it.
type StartedSession = Result<Option<Arc<dyn ScanSession>>, String>;

/// One execution of a partitioned scan.
struct ScanRun {
    /// `None` until the first partition starts the session.
    session: futures::lock::Mutex<Option<StartedSession>>,
    /// Partitions of this run that haven't been dropped yet.
    remaining: AtomicUsize,
}

impl ScanSessionStarter {
    fn lease(starter: &Arc<Self>, context: &Arc<TaskContext>) -> SessionLease {
        let mut current = starter
            .current
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let run = match current.as_ref() {
            Some(current) if Weak::ptr_eq(&current.context, &Arc::downgrade(context)) => {
                Arc::clone(&current.run)
            }
            _ => {
                let run = Arc::new(ScanRun {
                    session: futures::lock::Mutex::new(None),
                    remaining: AtomicUsize::new(starter.partitions),
                });
                *current = Some(CurrentRun {
                    context: Arc::downgrade(context),
                    run: Arc::clone(&run),
                });
                run
            }
        };
        SessionLease {
            starter: Arc::clone(starter),
            run,
        }
    }

    /// Forgets `run` if it's still the current one.
    fn release(&self, run: &Arc<ScanRun>) {
        let mut current = self
            .current
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if current
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(&current.run, run))
        {
            *current = None;
        }
    }
}

/// One partition's share of a run's [`ScanSession`]. Dropping the last lease of a run
/// (with the plan no longer holding it) ends the session.
pub(crate) struct SessionLease {
    starter: Arc<ScanSessionStarter>,
    run: Arc<ScanRun>,
}

impl SessionLease {
    /// The run's session, starting it if this is the run's first partition to ask.
    pub(crate) async fn session(&self) -> DataFusionResult<Option<Arc<dyn ScanSession>>> {
        let mut session = self.run.session.lock().await;
        if session.is_none() {
            *session = Some(
                self.starter
                    .partitioner
                    .begin_scan(&self.starter.table)
                    .await
                    .map_err(|e| e.to_string()),
            );
        }
        match session.as_ref() {
            Some(Ok(session)) => Ok(session.clone()),
            Some(Err(e)) => Err(DataFusionError::Execution(format!(
                "Couldn't start the scan session for {}: {e}",
                self.starter.table
            ))),
            None => Err(DataFusionError::Internal(
                "scan session missing".to_string(),
            )),
        }
    }
}

impl Drop for SessionLease {
    fn drop(&mut self) {
        // A partition run twice in one run would take the count below zero; stop at 0.
        let previous = self
            .run
            .remaining
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1));
        if previous == Ok(1) {
            self.starter.release(&self.run);
        }
    }
}

/// `AND`s `predicate` into the `WHERE` clause of the single `SELECT` in `sql`.
///
/// The existing condition and the predicate are each wrapped in parentheses, so
/// `a OR b` stays `(a OR b) AND (predicate)`. Everything else in the statement,
/// including `ORDER BY` and `LIMIT`, is kept.
///
/// # Errors
///
/// Returns an error if `sql` isn't exactly one query whose body is a plain `SELECT`
/// (set operations such as `UNION` are rejected), or if either input fails to parse.
pub fn inject_predicate(
    sql: &str,
    predicate: &str,
    dialect: &dyn ParserDialect,
) -> DataFusionResult<String> {
    let mut statements = Parser::parse_sql(dialect, sql)
        .map_err(|e| DataFusionError::Plan(format!("Can't parse scan SQL to partition it: {e}")))?;
    if statements.len() != 1 {
        return Err(DataFusionError::Plan(format!(
            "Expected one statement to partition, found {}",
            statements.len()
        )));
    }
    let Statement::Query(query) = &mut statements[0] else {
        return Err(DataFusionError::Plan(
            "Only queries can be partitioned".to_string(),
        ));
    };
    let SetExpr::Select(select) = query.body.as_mut() else {
        return Err(DataFusionError::Plan(
            "Only a plain SELECT can be partitioned".to_string(),
        ));
    };

    let predicate = Parser::new(dialect)
        .try_with_sql(predicate)
        .and_then(|mut parser| parser.parse_expr())
        .map_err(|e| {
            DataFusionError::Plan(format!(
                "Can't parse partition predicate {predicate:?}: {e}"
            ))
        })?;

    select.selection = Some(match select.selection.take() {
        None => predicate,
        Some(existing) => SqlExpr::BinaryOp {
            left: Box::new(SqlExpr::Nested(Box::new(existing))),
            op: BinaryOperator::And,
            right: Box::new(SqlExpr::Nested(Box::new(predicate))),
        },
    });

    Ok(statements[0].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;

    const CTID: &str = "ctid >= '(10,0)'::tid AND ctid < '(20,0)'::tid";

    fn pg(sql: &str, predicate: &str) -> DataFusionResult<String> {
        inject_predicate(sql, predicate, &PostgreSqlDialect {})
    }

    #[test]
    fn adds_where_when_there_is_none() {
        assert_eq!(
            pg(r#"SELECT "a", "B" FROM "public"."t""#, CTID).unwrap(),
            format!(r#"SELECT "a", "B" FROM "public"."t" WHERE {CTID}"#)
        );
    }

    #[test]
    fn empty_projection() {
        assert_eq!(
            pg(r#"SELECT 1 FROM "t""#, CTID).unwrap(),
            format!(r#"SELECT 1 FROM "t" WHERE {CTID}"#)
        );
    }

    #[test]
    fn keeps_or_precedence_and_limit() {
        assert_eq!(
            pg(
                r#"SELECT "a" FROM "t" WHERE "a" > 5 OR "a" < 1 LIMIT 10"#,
                CTID
            )
            .unwrap(),
            format!(r#"SELECT "a" FROM "t" WHERE ("a" > 5 OR "a" < 1) AND ({CTID}) LIMIT 10"#)
        );
    }

    #[test]
    fn keeps_order_by_after_where() {
        assert_eq!(
            pg(
                r#"SELECT "a" FROM "t" WHERE "a" IS NOT NULL ORDER BY "a" ASC NULLS LAST"#,
                "\"id\" >= 5"
            )
            .unwrap(),
            r#"SELECT "a" FROM "t" WHERE ("a" IS NOT NULL) AND ("id" >= 5) ORDER BY "a" ASC NULLS LAST"#
        );
    }

    #[test]
    fn keeps_casts_ilike_and_in_lists() {
        let sql = r#"SELECT "a" FROM "t" WHERE "ts" >= CAST('2024-01-01 00:00:00' AS TIMESTAMP) AND "name" ILIKE '%x%' AND "x" IN (1, 2, 3)"#;
        assert_eq!(
            pg(sql, "TRUE").unwrap(),
            format!(
                r#"SELECT "a" FROM "t" WHERE ({}) AND (true)"#,
                sql.split_once(" WHERE ").unwrap().1
            )
        );
    }

    #[test]
    fn rejects_union_and_non_queries() {
        assert!(pg(r#"SELECT "a" FROM "t" UNION ALL SELECT "a" FROM "u""#, CTID).is_err());
        assert!(pg(r#"DELETE FROM "t""#, CTID).is_err());
        assert!(pg("SELECT 1; SELECT 2", CTID).is_err());
    }

    #[test]
    fn rejects_unparseable_predicate() {
        assert!(pg(r#"SELECT "a" FROM "t""#, "a >=").is_err());
    }

    #[test]
    fn sql_for_checks_the_partition_index() {
        let parts = ScanPartitions::new(
            vec!["\"id\" < 5".to_string(), "\"id\" >= 5".to_string()],
            Arc::new(PostgreSqlDialect {}),
        );
        assert_eq!(parts.len(), 2);
        assert_eq!(
            parts.sql_for(r#"SELECT "id" FROM "t""#, 1).unwrap(),
            r#"SELECT "id" FROM "t" WHERE "id" >= 5"#
        );
        assert!(parts.sql_for(r#"SELECT "id" FROM "t""#, 2).is_err());
    }
}
