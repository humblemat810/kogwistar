//! Frozen acceptance batch for the W3C trace context contract.
//!
//! The contract keeps the existing `x-trace-id` compatibility path intact and
//! adds an explicit context that carries the trace id, the parent span id,
//! the trace flags and the tracestate instead of collapsing them into one
//! string.

use kogwistar_contracts::{W3cTraceContext, W3cTraceContextError};

const VALID_TRACEPARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

#[test]
fn parse_traceparent_keeps_every_w3c_field() {
    let context = W3cTraceContext::parse_traceparent(VALID_TRACEPARENT).expect("valid traceparent");
    assert_eq!(context.trace_id, "4bf92f3577b34da6a3ce929d0e0e4736");
    // The traceparent parent-id field identifies the remote span, so the
    // parsed context carries it as the current span and has no local parent
    // until a child span is created.
    assert_eq!(context.span_id, "00f067aa0ba902b7");
    assert_eq!(context.parent_span_id, None);
    assert_eq!(context.trace_flags, 0x01);
    assert_eq!(context.tracestate, None);
}

#[test]
fn a_child_span_records_the_remote_span_as_its_parent() {
    let remote = W3cTraceContext::parse_traceparent(VALID_TRACEPARENT).expect("valid traceparent");
    let child = remote
        .clone()
        .with_child_span("aaaaaaaaaaaaaaaa".to_owned())
        .expect("valid child span id");
    assert_eq!(child.trace_id, remote.trace_id);
    assert_eq!(child.span_id, "aaaaaaaaaaaaaaaa");
    assert_eq!(child.parent_span_id.as_deref(), Some("00f067aa0ba902b7"));
    assert_eq!(child.trace_flags, remote.trace_flags);
}

#[test]
fn parse_traceparent_rejects_an_unsupported_version() {
    assert_eq!(
        W3cTraceContext::parse_traceparent(
            "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
        ),
        Err(W3cTraceContextError::UnsupportedVersion)
    );
}

#[test]
fn parse_traceparent_rejects_a_malformed_trace_id() {
    for malformed in [
        "00-4bf92f3577b34da6a3ce929d0e0e473-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736f-00f067aa0ba902b7-01",
        "00-zzzz92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
    ] {
        assert_eq!(
            W3cTraceContext::parse_traceparent(malformed),
            Err(W3cTraceContextError::InvalidTraceId),
            "traceparent {malformed} must be rejected"
        );
    }
}

#[test]
fn parse_traceparent_rejects_an_all_zero_trace_id() {
    assert_eq!(
        W3cTraceContext::parse_traceparent(
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01"
        ),
        Err(W3cTraceContextError::InvalidTraceId)
    );
}

#[test]
fn parse_traceparent_rejects_a_malformed_span_id() {
    for malformed in [
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7ff-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-zzzz67aa0ba902b7-01",
    ] {
        assert_eq!(
            W3cTraceContext::parse_traceparent(malformed),
            Err(W3cTraceContextError::InvalidSpanId),
            "traceparent {malformed} must be rejected"
        );
    }
}

#[test]
fn parse_traceparent_rejects_an_all_zero_span_id() {
    assert_eq!(
        W3cTraceContext::parse_traceparent(
            "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01"
        ),
        Err(W3cTraceContextError::InvalidSpanId)
    );
}

#[test]
fn parse_traceparent_rejects_a_malformed_flag_byte() {
    assert_eq!(
        W3cTraceContext::parse_traceparent(
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-0"
        ),
        Err(W3cTraceContextError::InvalidTraceFlags)
    );
}

#[test]
fn to_traceparent_round_trips_the_context() {
    let context = W3cTraceContext::parse_traceparent(VALID_TRACEPARENT).expect("valid traceparent");
    assert_eq!(context.to_traceparent(), VALID_TRACEPARENT);
}

#[test]
fn tracestate_is_preserved_verbatim() {
    let context = W3cTraceContext::parse_traceparent(VALID_TRACEPARENT).expect("valid traceparent");
    let tracestate = "vendor=value,other=thing";
    let with_state = context
        .clone()
        .with_tracestate(tracestate.to_owned())
        .expect("valid tracestate");
    assert_eq!(with_state.tracestate.as_deref(), Some(tracestate));
    assert_eq!(with_state.to_tracestate(), Some(tracestate));
}

#[test]
fn tracestate_rejects_control_characters_and_oversized_values() {
    let context = W3cTraceContext::parse_traceparent(VALID_TRACEPARENT).expect("valid traceparent");
    assert_eq!(
        context.clone().with_tracestate("bad\nvalue".to_owned()),
        Err(W3cTraceContextError::InvalidTracestate)
    );
    let oversized = "k=".to_owned() + &"v".repeat(512);
    assert_eq!(
        context.with_tracestate(oversized),
        Err(W3cTraceContextError::InvalidTracestate)
    );
}

#[test]
fn legacy_trace_ids_never_fabricate_a_w3c_context() {
    assert!(W3cTraceContext::from_legacy_trace_id("trace-1").is_none());
    assert!(W3cTraceContext::from_legacy_trace_id("not-a-uuid").is_none());
}

#[test]
fn the_wire_shape_survives_a_json_round_trip() {
    let context = W3cTraceContext::parse_traceparent(VALID_TRACEPARENT).expect("valid traceparent");
    let encoded = serde_json::to_string(&context).expect("encode");
    let decoded: W3cTraceContext = serde_json::from_str(&encoded).expect("decode");
    assert_eq!(decoded, context);
    let value: serde_json::Value = serde_json::from_str(&encoded).expect("json");
    assert_eq!(value["trace_id"], "4bf92f3577b34da6a3ce929d0e0e4736");
    assert_eq!(value["span_id"], "00f067aa0ba902b7");
    assert_eq!(value["trace_flags"], 1);
}
