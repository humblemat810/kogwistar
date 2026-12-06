//! The native TCP transport for the PGlite socket server.
//!
//! PGlite's socket server speaks the Postgres wire protocol, so the native
//! transport and the browser transport carry exactly the same statements.

use crate::transport::PgliteTransport;
use crate::{PgliteSqlError, Statement};
use serde_json::{Map, Value};
use std::sync::Arc;
use tokio_postgres::types::{ToSql, Type};
use tokio_postgres::{Client, NoTls, Row};

/// A PGlite transport that talks the Postgres wire protocol over TCP.
///
/// The transport is cloneable because the connection is shared. A host that
/// borrows the transport in a `&self` method and moves the work into a future
/// has to clone it, and the browser transport is already cloneable.
#[derive(Clone)]
pub struct PgliteTcpTransport {
    client: Arc<Client>,
}

impl PgliteTcpTransport {
    /// Connect to a PGlite socket server.
    ///
    /// The connection is retried, because a server that is still recovering
    /// after an abrupt termination closes a client connection that arrives
    /// before it finished the recovery.
    pub async fn connect(dsn: &str) -> Result<Self, PgliteSqlError> {
        let mut last_error = None;
        for _ in 0..3 {
            match Self::connect_once(dsn).await {
                Ok(store) => return Ok(store),
                Err(error) => {
                    last_error = Some(error);
                    tokio::task::yield_now().await;
                }
            }
        }
        Err(last_error
            .unwrap_or_else(|| PgliteSqlError::Contract("the connection failed".to_owned())))
    }

    async fn connect_once(dsn: &str) -> Result<Self, PgliteSqlError> {
        let (client, connection) = tokio_postgres::connect(dsn, NoTls)
            .await
            .map_err(|error| PgliteSqlError::Contract(error.to_string()))?;
        tokio::spawn(async move {
            let _ = connection.await;
        });
        // The PGlite socket server multiplexes every client connection onto one
        // database session. The server prepares its own statements in that
        // session with the same names the client uses ("s0", "s1", ...), and the
        // server rejects the second one with "prepared statement s0 already
        // exists". Clearing the session before the client prepares anything
        // removes the server statements and leaves the names free.
        client
            .batch_execute("DEALLOCATE ALL")
            .await
            .map_err(|error| {
                PgliteSqlError::Contract(format!("failed to reset the session: {error}"))
            })?;
        Ok(Self {
            client: Arc::new(client),
        })
    }
}

impl PgliteTransport for PgliteTcpTransport {
    async fn query(
        &self,
        statement: &Statement,
    ) -> Result<Vec<Map<String, Value>>, PgliteSqlError> {
        let params: Vec<Option<String>> = statement.params.iter().map(text_param).collect();
        let binds: Vec<&(dyn ToSql + Sync)> = params
            .iter()
            .map(|value| value as &(dyn ToSql + Sync))
            .collect();
        let rows = self
            .client
            .query(&statement.sql, &binds)
            .await
            .map_err(|error| {
                PgliteSqlError::Contract(format!(
                    "{} [{}]",
                    describe_db_error(&error),
                    &statement.sql[..statement.sql.len().min(160)]
                ))
            })?;
        Ok(rows.iter().map(row_to_map).collect())
    }

    async fn exec(&self, sql: &str) -> Result<(), PgliteSqlError> {
        self.client.batch_execute(sql).await.map_err(|error| {
            PgliteSqlError::Contract(format!(
                "{} [{}]",
                describe_db_error(&error),
                &sql[..sql.len().min(160)]
            ))
        })
    }
}

/// Describe a database error with the details the server sent.
///
/// `tokio_postgres::error::DbError` renders as "db error" on its own; the
/// message and the database code live in its source chain.
fn describe_db_error(error: &tokio_postgres::Error) -> String {
    let mut description = error.to_string();
    let mut source = std::error::Error::source(error);
    while let Some(current) = source {
        description.push_str(": ");
        description.push_str(&current.to_string());
        source = current.source();
    }
    description
}

/// Bind a JSON value as a PostgreSQL text parameter.
///
/// A JSON null binds as SQL NULL, not as an empty string: the statements cast
/// their binds (`$4::TEXT::vector`), so an empty string would be parsed as a
/// vector instead of staying NULL.
fn text_param(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    }
}

/// Decode a PostgreSQL row into the neutral JSON row shape.
fn row_to_map(row: &Row) -> Map<String, Value> {
    let mut map = Map::new();
    for column in row.columns() {
        let name = column.name().to_owned();
        let value = if column.type_() == &Type::FLOAT8 || column.type_() == &Type::FLOAT4 {
            row.get::<_, Option<f64>>(name.as_str())
                .map(Value::from)
                .unwrap_or(Value::Null)
        } else if column.type_() == &Type::INT2
            || column.type_() == &Type::INT4
            || column.type_() == &Type::INT8
        {
            row.get::<_, Option<i64>>(name.as_str())
                .map(Value::from)
                .unwrap_or(Value::Null)
        } else if column.type_() == &Type::BOOL {
            row.get::<_, Option<bool>>(name.as_str())
                .map(Value::from)
                .unwrap_or(Value::Null)
        } else {
            row.get::<_, Option<&str>>(name.as_str())
                .map(|text| Value::String(text.to_owned()))
                .unwrap_or(Value::Null)
        };
        map.insert(name, value);
    }
    map
}
