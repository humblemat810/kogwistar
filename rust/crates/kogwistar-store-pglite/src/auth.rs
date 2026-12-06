//! PGlite identity-store adapter, isolated from graph/event persistence.

use kogwistar_store::{
    AuthIdentityStore, AuthUser, ExternalIdentity, ResolveExternalIdentity, StoreError, StoreResult,
};
use serde_json::{Map, Value};

use crate::transport::PgliteTransport;

#[derive(Clone)]
pub struct PgliteAuthStore<T: PgliteTransport> {
    transport: T,
}

impl<T: PgliteTransport> PgliteAuthStore<T> {
    pub fn new(transport: T) -> Self {
        Self { transport }
    }

    pub fn transport(&self) -> &T {
        &self.transport
    }

    pub async fn ensure_schema(&self) -> StoreResult<()> {
        self.transport
            .exec(
                "CREATE TABLE IF NOT EXISTS users (\
                    user_id VARCHAR(64) NOT NULL PRIMARY KEY, \
                    email VARCHAR(255) NOT NULL UNIQUE, \
                    display_name VARCHAR(255), \
                    is_active BOOLEAN NOT NULL, \
                    global_role VARCHAR(32), \
                    global_ns VARCHAR(255), \
                    created_at TIMESTAMP WITHOUT TIME ZONE NOT NULL, \
                    last_login_at TIMESTAMP WITHOUT TIME ZONE\
                ); \
                CREATE INDEX IF NOT EXISTS ix_users_email ON users (email); \
                CREATE TABLE IF NOT EXISTS external_identities (\
                    issuer VARCHAR(255) NOT NULL, \
                    subject VARCHAR(255) NOT NULL, \
                    user_id VARCHAR(64) NOT NULL REFERENCES users(user_id), \
                    email VARCHAR(255), \
                    PRIMARY KEY (issuer, subject)\
                ); \
                CREATE INDEX IF NOT EXISTS ix_external_identities_user_id ON external_identities (user_id); \
                CREATE TABLE IF NOT EXISTS workflow_acl (\
                    workflow_id VARCHAR(255) NOT NULL, \
                    user_id VARCHAR(64) NOT NULL REFERENCES users(user_id), \
                    role VARCHAR(32) NOT NULL, \
                    PRIMARY KEY (workflow_id, user_id)\
                );",
            )
            .await
            .map_err(auth_error)
    }

    async fn rows(&self, sql: &str, params: Vec<Value>) -> StoreResult<Vec<Map<String, Value>>> {
        self.transport
            .query(&crate::Statement {
                sql: sql.to_owned(),
                params,
            })
            .await
            .map_err(auth_error)
    }
}

fn user_from_row(row: &Map<String, Value>) -> AuthUser {
    let text = |column: &str| {
        row.get(column)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    AuthUser {
        user_id: text("user_id"),
        email: text("email"),
        display_name: row
            .get("display_name")
            .and_then(Value::as_str)
            .map(str::to_owned),
        is_active: row
            .get("is_active")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        global_role: row
            .get("global_role")
            .and_then(Value::as_str)
            .map(str::to_owned),
        global_ns: row
            .get("global_ns")
            .and_then(Value::as_str)
            .map(str::to_owned),
    }
}

fn auth_error(error: crate::PgliteSqlError) -> StoreError {
    StoreError::Backend {
        backend: "pglite-auth".to_owned(),
        message: error.to_string(),
    }
}

impl<T: PgliteTransport> AuthIdentityStore for PgliteAuthStore<T> {
    async fn auth_user(&self, user_id: &str) -> StoreResult<Option<AuthUser>> {
        let rows = self
            .rows(
                "SELECT user_id,email,display_name,is_active,global_role,global_ns \
                 FROM users WHERE user_id=$1",
                vec![Value::String(user_id.to_owned())],
            )
            .await?;
        Ok(rows.first().map(user_from_row))
    }

    async fn external_identity(
        &self,
        issuer: &str,
        subject: &str,
    ) -> StoreResult<Option<ExternalIdentity>> {
        let rows = self
            .rows(
                "SELECT issuer,subject,user_id,email FROM external_identities \
                 WHERE issuer=$1 AND subject=$2",
                vec![
                    Value::String(issuer.to_owned()),
                    Value::String(subject.to_owned()),
                ],
            )
            .await?;
        Ok(rows.first().map(|row| {
            let text = |column: &str| {
                row.get(column)
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned()
            };
            ExternalIdentity {
                issuer: text("issuer"),
                subject: text("subject"),
                user_id: text("user_id"),
                email: row.get("email").and_then(Value::as_str).map(str::to_owned),
            }
        }))
    }

    async fn workflow_acl_role(
        &self,
        workflow_id: &str,
        user_id: &str,
    ) -> StoreResult<Option<String>> {
        let rows = self
            .rows(
                "SELECT role FROM workflow_acl WHERE workflow_id=$1 AND user_id=$2",
                vec![
                    Value::String(workflow_id.to_owned()),
                    Value::String(user_id.to_owned()),
                ],
            )
            .await?;
        Ok(rows
            .first()
            .and_then(|row| row.get("role"))
            .and_then(Value::as_str)
            .map(str::to_owned))
    }

    async fn resolve_external_identity(
        &self,
        request: ResolveExternalIdentity,
    ) -> StoreResult<AuthUser> {
        self.transport.exec("BEGIN").await.map_err(auth_error)?;
        let result = async {
            self.rows(
                "SELECT pg_advisory_xact_lock(hashtextextended($1::TEXT, hashtextextended($2::TEXT, 0)))::TEXT AS locked",
                vec![
                    Value::String(request.issuer.clone()),
                    Value::String(request.subject.clone()),
                ],
            )
            .await?;
            let existing = self
                .rows(
                    "SELECT user_id FROM external_identities WHERE issuer=$1 AND subject=$2 FOR UPDATE",
                    vec![
                        Value::String(request.issuer.clone()),
                        Value::String(request.subject.clone()),
                    ],
                )
                .await?;
            let user_id = if let Some(existing) = existing.first() {
                existing
                    .get("user_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned()
            } else {
                self.rows(
                    "INSERT INTO users(user_id,email,display_name,is_active,global_role,global_ns,created_at) \
                     VALUES ($1,$2,$3,TRUE,$4,$5,CURRENT_TIMESTAMP) ON CONFLICT(email) DO NOTHING \
                     RETURNING user_id",
                    vec![
                        Value::String(request.new_user_id.clone()),
                        Value::String(request.email.clone()),
                        request.display_name.clone().map_or(Value::Null, Value::String),
                        Value::String(request.default_role.clone()),
                        Value::String(request.default_ns.clone()),
                    ],
                )
                .await?;
                let selected = self
                    .rows(
                        "SELECT user_id FROM users WHERE email=$1",
                        vec![Value::String(request.email.clone())],
                    )
                    .await?;
                let user_id = selected
                    .first()
                    .and_then(|row| row.get("user_id"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                self.rows(
                    "INSERT INTO external_identities(issuer,subject,user_id,email) \
                     VALUES ($1,$2,$3,$4) ON CONFLICT(issuer,subject) DO NOTHING RETURNING user_id",
                    vec![
                        Value::String(request.issuer.clone()),
                        Value::String(request.subject.clone()),
                        Value::String(user_id.clone()),
                        Value::String(request.email.clone()),
                    ],
                )
                .await?;
                user_id
            };
            let updated = self
                .rows(
                    "UPDATE users SET last_login_at=CURRENT_TIMESTAMP WHERE user_id=$1 \
                     RETURNING user_id,email,display_name,is_active,global_role,global_ns",
                    vec![Value::String(user_id)],
                )
                .await?;
            updated
                .first()
                .map(user_from_row)
                .ok_or_else(|| StoreError::Backend {
                    backend: "pglite-auth".to_owned(),
                    message: "external identity resolution returned no user".to_owned(),
                })
        }
        .await;
        match result {
            Ok(user) => {
                self.transport.exec("COMMIT").await.map_err(auth_error)?;
                Ok(user)
            }
            Err(error) => {
                let _ = self.transport.exec("ROLLBACK").await;
                Err(error)
            }
        }
    }
}
