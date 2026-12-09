// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-conversation/src/native_answer_generation.rs; python=kogwistar/conversation/agentic_answering.py
#![cfg_attr(not(feature = "native-provider"), allow(dead_code, unused_imports))]
include!("native_answer_generation/provider.rs");
include!("native_answer_generation/trace.rs");
include!("native_answer_generation/context.rs");
include!("native_answer_generation/tests.rs");
