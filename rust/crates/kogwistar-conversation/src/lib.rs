//! Portable conversation and agentic-answer operations.
//!
//! The crate owns the shared operation registry, evidence projection,
//! memory-pin graph intent and provider-event stream parser. The default
//! feature set is browser-safe and contains no HTTP transport. Native
//! OpenAI-compatible provider calls live behind `native-provider`.

pub mod native_answer_generation;
pub mod native_answer_lifecycle;
pub mod native_answer_link;
pub mod native_answer_materialize;
pub mod native_answer_persist;
pub mod native_answer_prepare;
pub mod native_answer_project;
pub mod native_answer_state;
pub mod native_answer_view;
pub mod native_event_stream;
pub mod native_memory_pin;

pub use native_answer_persist::registry;
