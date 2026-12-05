//! W3C trace context with explicit span identity.
//!
//! The existing `x-trace-id` compatibility path keeps carrying a single
//! identifier. This module adds the full context so a trace id, the parent
//! span id, the trace flags and the tracestate survive the trip instead of
//! being collapsed into one string.
//!
//! This is the transport level context. It is deliberately separate from
//! `RuntimeTraceContextV1`, which is the server installed runtime identity of
//! a run, token and step and is never taken from caller state.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum length the W3C specification allows for a tracestate header.
const TRACESTATE_MAX_LENGTH: usize = 512;

/// Errors raised while parsing a W3C trace context.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum W3cTraceContextError {
    /// The traceparent header does not have the four required fields.
    #[error("traceparent must have four dash separated fields")]
    InvalidTraceparent,
    /// The traceparent version is not supported.
    #[error("traceparent version is not supported")]
    UnsupportedVersion,
    /// The trace id is not 32 lowercase hexadecimal characters.
    #[error("traceparent trace id must be 32 hexadecimal characters")]
    InvalidTraceId,
    /// The span id is not 16 lowercase hexadecimal characters.
    #[error("traceparent span id must be 16 hexadecimal characters")]
    InvalidSpanId,
    /// The trace flags byte is not two hexadecimal characters.
    #[error("traceparent trace flags must be two hexadecimal characters")]
    InvalidTraceFlags,
    /// The tracestate header is malformed or too long.
    #[error("tracestate is malformed")]
    InvalidTracestate,
    /// The supplied span id is not a valid W3C span id.
    #[error("span id must be 16 hexadecimal characters")]
    InvalidChildSpanId,
}

/// An explicit W3C trace context.
///
/// `span_id` identifies the span this context belongs to. `parent_span_id` is
/// only set when the local code created a child span of a remote span.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct W3cTraceContext {
    /// 32 hexadecimal characters identifying the whole trace.
    pub trace_id: String,
    /// 16 hexadecimal characters identifying the current span.
    pub span_id: String,
    /// The parent of the current span, when the context describes a child.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_span_id: Option<String>,
    /// The W3C trace flags byte.
    pub trace_flags: u8,
    /// The opaque tracestate value, preserved verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tracestate: Option<String>,
}

impl W3cTraceContext {
    /// Parse a `traceparent` header.
    ///
    /// The header identifies the remote span, so the parsed context carries
    /// that span as `span_id` and leaves `parent_span_id` empty until a child
    /// span is created.
    pub fn parse_traceparent(header: &str) -> Result<Self, W3cTraceContextError> {
        let header = header.trim();
        let parts: Vec<&str> = header.split('-').collect();
        if parts.len() != 4 {
            return Err(W3cTraceContextError::InvalidTraceparent);
        }
        if parts[0] != "00" {
            return Err(W3cTraceContextError::UnsupportedVersion);
        }
        if !is_lower_hex(parts[1], 32) || is_all_zero(parts[1]) {
            return Err(W3cTraceContextError::InvalidTraceId);
        }
        if !is_lower_hex(parts[2], 16) || is_all_zero(parts[2]) {
            return Err(W3cTraceContextError::InvalidSpanId);
        }
        if parts[3].len() != 2 || !is_lower_hex(parts[3], 2) {
            return Err(W3cTraceContextError::InvalidTraceFlags);
        }
        let trace_flags = u8::from_str_radix(parts[3], 16)
            .map_err(|_| W3cTraceContextError::InvalidTraceFlags)?;
        Ok(Self {
            trace_id: parts[1].to_owned(),
            span_id: parts[2].to_owned(),
            parent_span_id: None,
            trace_flags,
            tracestate: None,
        })
    }

    /// Build a context from a traceparent and a tracestate header.
    pub fn parse_headers(
        traceparent: &str,
        tracestate: Option<&str>,
    ) -> Result<Self, W3cTraceContextError> {
        let mut context = Self::parse_traceparent(traceparent)?;
        if let Some(state) = tracestate {
            context = context.with_tracestate(state.to_owned())?;
        }
        Ok(context)
    }

    /// Attach a tracestate value, preserved verbatim.
    pub fn with_tracestate(mut self, tracestate: String) -> Result<Self, W3cTraceContextError> {
        if tracestate.len() > TRACESTATE_MAX_LENGTH
            || tracestate.chars().any(|character| character.is_control())
        {
            return Err(W3cTraceContextError::InvalidTracestate);
        }
        self.tracestate = Some(tracestate);
        Ok(self)
    }

    /// Derive a child span of this context.
    pub fn with_child_span(mut self, span_id: String) -> Result<Self, W3cTraceContextError> {
        if !is_lower_hex(&span_id, 16) || is_all_zero(&span_id) {
            return Err(W3cTraceContextError::InvalidChildSpanId);
        }
        self.parent_span_id = Some(std::mem::replace(&mut self.span_id, span_id));
        Ok(self)
    }

    /// Render the context as a `traceparent` header.
    pub fn to_traceparent(&self) -> String {
        format!(
            "00-{}-{}-{:02x}",
            self.trace_id, self.span_id, self.trace_flags
        )
    }

    /// Render the tracestate header, when the context carries one.
    pub fn to_tracestate(&self) -> Option<&str> {
        self.tracestate.as_deref()
    }

    /// Build a context from a legacy `x-trace-id` value.
    ///
    /// Legacy identifiers are not W3C trace ids, so no context is fabricated.
    /// The legacy field keeps carrying the original value.
    pub fn from_legacy_trace_id(_trace_id: &str) -> Option<Self> {
        None
    }
}

/// Report whether the value is lowercase hexadecimal of the expected length.
fn is_lower_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .chars()
            .all(|character| character.is_ascii_digit() || ('a'..='f').contains(&character))
}

/// Report whether every character of the hexadecimal value is zero.
fn is_all_zero(value: &str) -> bool {
    value.bytes().all(|byte| byte == b'0')
}
