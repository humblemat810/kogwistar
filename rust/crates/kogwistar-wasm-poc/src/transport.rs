//! The browser transport that carries the shared kogwistar SQL into the
//! in-page PGlite database.
//!
//! This is the browser half of the proof: the same statements, the same
//! conflict target and the same row decoding that the native Postgres backend
//! uses, executed against Postgres compiled to WebAssembly.

use futures_channel::oneshot;
use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::{PgliteSqlError, Statement};
use serde_json::{Map, Value};
use std::cell::RefCell;
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

thread_local! {
    static DATABASE: RefCell<Option<JsValue>> = const { RefCell::new(None) };
}

/// Bind the in-page PGlite instance.
pub fn bind_database(database: JsValue) {
    DATABASE.with(|cell| {
        *cell.borrow_mut() = Some(database);
    });
}

/// Report whether a PGlite database is bound.
pub fn database_is_bound() -> bool {
    DATABASE.with(|cell| cell.borrow().is_some())
}

/// The browser transport.
///
/// It is zero-sized on purpose: a `JsValue` is neither `Send` nor `Sync`, so
/// the database cannot live inside a `Send + Sync` transport. It lives in the
/// wasm thread-local instead, and the transport reads it per call.
pub struct PgliteWasmTransport;

impl PgliteWasmTransport {
    /// Create the browser transport.
    pub fn new() -> Self {
        Self
    }
}

impl Default for PgliteWasmTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl PgliteTransport for PgliteWasmTransport {
    async fn query(
        &self,
        statement: &Statement,
    ) -> Result<Vec<Map<String, Value>>, PgliteSqlError> {
        let params = bind_params(&statement.params)?;
        let sql = JsValue::from(js_sys::JsString::from(statement.sql.as_str()));
        let outcome = call_pglite("query".to_owned(), vec![sql, params.into()]).await?;
        let parsed: Value = serde_json::from_str(&outcome)
            .map_err(|error| PgliteSqlError::Contract(error.to_string()))?;
        Ok(parsed
            .get("rows")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|row| row.as_object().cloned())
            .collect())
    }

    async fn exec(&self, sql: &str) -> Result<(), PgliteSqlError> {
        let statement = JsValue::from(js_sys::JsString::from(sql));
        call_pglite("exec".to_owned(), vec![statement])
            .await
            .map(|_| ())
    }
}

/// Bind the statement parameters in PostgreSQL text format.
///
/// A JSON null binds as JavaScript null, not as an empty string: the
/// statements cast their binds (`$4::TEXT::vector`), so an empty string would
/// be parsed as a vector instead of staying NULL.
fn bind_params(params: &[Value]) -> Result<js_sys::Array, PgliteSqlError> {
    let array = js_sys::Array::new();
    for param in params {
        let value = match param {
            Value::Null => JsValue::NULL,
            Value::String(text) => JsValue::from(js_sys::JsString::from(text.as_str())),
            other => JsValue::from(js_sys::JsString::from(other.to_string().as_str())),
        };
        array.push(&value);
    }
    Ok(array)
}

/// Call a PGlite method and await its promise across the `Send` boundary.
///
/// The JavaScript promise is awaited inside `spawn_local`, and the result is
/// handed back as JSON text over a oneshot channel so the caller only ever
/// holds `Send` data. The browser is single-threaded, so this boundary is safe.
async fn call_pglite(method: String, args: Vec<JsValue>) -> Result<String, PgliteSqlError> {
    let (sender, receiver) = oneshot::channel::<Result<String, String>>();
    wasm_bindgen_futures::spawn_local(async move {
        let outcome = run_pglite_call(method, args).await;
        let _ = sender.send(outcome);
    });
    receiver
        .await
        .map_err(|error| PgliteSqlError::Contract(format!("{error}")))?
        .map_err(PgliteSqlError::Contract)
}

/// Invoke one PGlite method, await its promise, and return the result as JSON.
async fn run_pglite_call(method: String, args: Vec<JsValue>) -> Result<String, String> {
    let database = DATABASE
        .with(|cell| cell.borrow().clone())
        .ok_or_else(|| "PGlite database is not bound; call bind_database first".to_owned())?;
    let name = js_sys::JsString::from(method.as_str());
    let function = js_sys::Reflect::get(&database, name.as_ref())
        .map_err(|error| format!("PGlite.{method} is unavailable: {error:?}"))?;
    let function: js_sys::Function = function
        .dyn_into()
        .map_err(|_| format!("PGlite.{method} is not callable"))?;
    let argument_list = js_sys::Array::new();
    for argument in args {
        argument_list.push(&argument);
    }
    let promise = function
        .apply(&database, &argument_list)
        .map_err(|error| format!("PGlite.{method} failed: {error:?}"))?;
    let promise: js_sys::Promise = promise.into();
    let value = wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .map_err(|error| js_error_message(&error))?;
    js_sys::JSON::stringify(&value)
        .map(|text| text.as_string().unwrap_or_default())
        .map_err(|error| format!("{error:?}"))
}

/// Read the message of a JavaScript error.
fn js_error_message(error: &JsValue) -> String {
    error
        .as_string()
        .or_else(|| {
            js_sys::Reflect::get(error, js_sys::JsString::from("message").as_ref())
                .ok()
                .and_then(|value| value.as_string())
        })
        .unwrap_or_else(|| format!("{error:?}"))
}
