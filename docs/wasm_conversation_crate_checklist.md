# WASM Conversation Crate Checklist (core)

Source requirement: the approved full-browser-stack goal in
`kogwistar-llm-wiki`, which requires `kogwistar-memory` and
`kogwistar-conversation` to become portable crates.

This checklist is the separately linked core requirement for the conversation
extraction. Every acceptance selector is frozen before implementation.
Skipped or unrun cases are not passes.

## WR-5 — The conversation answer path becomes a portable crate

**Problem.** The agentic-answer conversation path is currently embedded in
the native `kogwistar-api` crate. The portable operation registry, evidence
projection, memory-pin mutation and provider-event parser do not need the
Axum server, SQLite authority lock, Postgres pool or native authentication
transport. Keeping them inside `kogwistar-api` makes the browser conversation
layer depend on a crate that cannot compile for `wasm32-unknown-unknown`.

**Invariant.** This is a structural extraction. The operation names, state
transitions, deterministic identifiers, graph mutation batches, ACL defaults,
provenance fields, provider-event framing and Python-compatible outputs stay
unchanged. The API crate keeps its existing internal call paths through
re-exports.

**Architecture.** A new `kogwistar-conversation` crate owns the native answer
operations, the memory-pin operation, the provider-event stream parser and
their tests. The pure default feature has no HTTP client. The optional
`native-provider` feature owns the OpenAI-compatible HTTP transport used by
the native API. `kogwistar-api` depends on that feature and re-exports the
operation modules so existing `crate::native_answer_*` paths continue to
resolve.

## Frozen acceptance set

The 59 new-crate unit selectors are:

- `native_answer_generation::tests::selection_snapshot_is_a_stable_conversation_graph_batch`
- `native_answer_generation::tests::aliases_are_deterministic_and_keep_canonical_ids_out_of_evidence_text`
- `native_answer_generation::tests::provider_answer_restores_known_alias_and_rejects_unknown_alias`
- `native_answer_generation::tests::answer_provider_extra_fields_match_python_golden_contract`
- `native_answer_generation::tests::configuration_rejects_non_http_endpoint_and_blank_model`
- `native_answer_generation::tests::native_answer_snapshot_records_the_exact_aliased_provider_messages`
- `native_answer_generation::tests::provider_trace_summaries_exclude_text_and_arguments`
- `native_answer_generation::tests::native_answer_operation_rejects_citations_outside_selected_evidence`
- `native_answer_generation::tests::native_citation_repair_revalidates_repaired_span_coordinates`
- `native_answer_generation::tests::provider_uses_json_schema_and_restores_aliases_from_local_http_fixture`
- `native_answer_generation::tests::streaming_provider_normalizes_sse_into_the_existing_answer_contract`
- `native_answer_generation::tests::streaming_provider_accepts_shared_generic_request_and_emits_typed_events`
- `native_answer_generation::tests::generic_streaming_provider_rejects_unpinned_model_and_non_streaming_mode`
- `native_answer_generation::tests::streaming_provider_rejects_length_terminated_structured_output_and_retries`
- `native_answer_generation::tests::streaming_provider_records_transport_failure_after_truncated_body`
- `native_answer_lifecycle::tests::lifecycle_handlers_match_python_state_contract`
- `native_answer_link::tests::edge_identity_list_format_matches_python_repr_for_ids`
- `native_answer_link::tests::links_assistant_turn_as_atomic_conversation_graph_effect`
- `native_answer_link::tests::rejects_link_state_from_a_different_owner_or_turn`
- `native_answer_materialize::tests::materializer_projects_authorized_records_and_drops_ephemeral_context`
- `native_answer_materialize::tests::materializer_requires_complete_host_authorized_record_set`
- `native_answer_materialize::tests::materializer_fails_closed_without_host_read_context_and_bounds_limits`
- `native_answer_persist::tests::python_deterministic_assistant_ids_are_reproduced`
- `native_answer_persist::tests::response_persistence_returns_python_compatible_state_and_atomic_graph_intent`
- `native_answer_persist::tests::response_persistence_rejects_mismatched_conversation_and_missing_scope`
- `native_answer_persist::tests::response_turn_index_follows_the_admitted_user_turn_not_stale_summary_tail`
- `native_answer_prepare::tests::prepare_initializes_state_and_emits_python_compatible_run_anchor`
- `native_answer_prepare::tests::prepare_defaults_policy_and_fails_closed_on_scope_drift`
- `native_answer_project::tests::projects_unique_pointers_and_usage_edges_as_one_atomic_batch`
- `native_answer_project::tests::existing_pointer_is_not_rewritten_but_missing_usage_edge_is_repaired`
- `native_answer_project::tests::existing_pointer_and_usage_edge_produce_no_graph_mutations`
- `native_answer_project::tests::rejects_unowned_or_unreadable_projection_context`
- `native_answer_state::tests::maybe_iterate_matches_python_loop_predicate_and_advances_only_when_routed`
- `native_answer_state::tests::maybe_iterate_stops_for_sufficient_or_exhausted_runs_and_uses_python_defaults`
- `native_answer_state::tests::maybe_iterate_fails_closed_when_frozen_routes_do_not_match_its_decision`
- `native_answer_state::tests::bm25_evidence_selection_matches_python_overlap_order_and_limit`
- `native_answer_state::tests::debug_rag_native_steps_match_python_state_and_answer_shape`
- `native_answer_state::tests::candidate_retrieval_requires_host_authorized_records_and_projects_canonical_candidates`
- `native_answer_state::tests::candidate_retrieval_rejects_malformed_host_projection`
- `native_answer_state::tests::python_default_and_legacy_llm_selector_match_shared_bm25_contract`
- `native_answer_state::tests::evidence_selection_rejects_unknown_strategy`
- `native_answer_state::tests::evidence_selection_rejects_malformed_strategy_type`
- `native_answer_state::tests::answer_evaluation_matches_python_shared_contract_fixture`
- `native_answer_view::tests::projects_python_compatible_question_and_system_prompt`
- `native_answer_view::tests::fails_closed_for_mismatched_turn_scope_or_non_user_turn`
- `native_answer_view::tests::host_authorized_context_is_required_and_inactive_turns_are_rejected`
- `native_answer_view::tests::projects_last_eight_authorized_turns_in_chronological_order`
- `native_event_stream::tests::normalizes_split_sse_frames_and_structured_json`
- `native_event_stream::tests::rejects_malformed_and_oversized_streams`
- `native_event_stream::tests::assembles_tool_call_fragments_and_emits_only_after_successful_finish`
- `native_event_stream::tests::incomplete_or_malformed_tool_arguments_fail_without_emitting_calls`
- `native_event_stream::tests::tool_call_limits_and_non_function_tools_fail_closed`
- `native_event_stream::tests::eof_without_terminal_marker_is_failed_not_completed`
- `native_event_stream::tests::non_success_finish_reasons_are_failed`
- `native_event_stream::tests::emits_a_field_only_after_its_complete_json_value_and_only_once`
- `native_event_stream::tests::completed_field_scanner_handles_escaped_strings_and_nested_values`
- `native_memory_pin::tests::native_memory_pin_emits_atomic_acl_graph_batch_and_unicode_state_delta`
- `native_memory_pin::tests::native_memory_pin_without_selection_is_state_only`
- `native_memory_pin::tests::native_memory_pin_requires_server_scope_and_rejects_duplicate_sources`

The nine API seam selectors are:

- `tests::answer_workflow_admission_supports_per_node_python_and_registered_rust_executors`
- `tests::in_memory_native_provider_request_persists_semantic_events_and_keeps_deltas_transient`
- `tests::in_memory_run_owner_revalidation_rejects_revoked_inactive_and_changed_scope`
- `tests::sqlite_native_answer_view_projects_only_the_admitted_conversation`
- `tests::provider_event_publication_requires_matching_private_graph_event_and_conversation_edge`
- `tests::provider_event_ack_graph_mutations_link_event_to_ack_step`
- `tests::provider_event_links_match_python_producer_and_handler_contract`
- `tests::sqlite_native_provider_event_request_persists_semantic_events`
- `tests::sqlite_runtime_answer_execution::sqlite_chroma_native_answer_snapshots_before_provider_and_persists_stream_events`

| # | Selector | Cell | Assertion |
|---|----------|------|------------|
| WR-5.1 | `cargo test -p kogwistar-conversation --features native-provider --lib` | native | all 59 moved unit selectors pass in their new crate |
| WR-5.2.1 | `cargo test -p kogwistar-api --lib -- tests::answer_workflow_admission_supports_per_node_python_and_registered_rust_executors` | API seam | the registered answer operation is still discoverable |
| WR-5.2.2 | `cargo test -p kogwistar-api --lib -- tests::in_memory_native_provider_request_persists_semantic_events_and_keeps_deltas_transient` | API seam | native provider events and transient deltas keep their behavior |
| WR-5.2.3 | `cargo test -p kogwistar-api --lib -- tests::in_memory_run_owner_revalidation_rejects_revoked_inactive_and_changed_scope` | API seam | run-owner revalidation still fails closed |
| WR-5.2.4 | `cargo test -p kogwistar-api --lib -- tests::sqlite_native_answer_view_projects_only_the_admitted_conversation` | API seam | the admitted conversation view is unchanged |
| WR-5.2.5 | `cargo test -p kogwistar-api --lib -- tests::provider_event_publication_requires_matching_private_graph_event_and_conversation_edge` | API seam | provider-event publication keeps its causal contract |
| WR-5.2.6 | `cargo test -p kogwistar-api --lib -- tests::provider_event_ack_graph_mutations_link_event_to_ack_step` | API seam | provider-event acknowledgement keeps its graph link |
| WR-5.2.7 | `cargo test -p kogwistar-api --lib -- tests::provider_event_links_match_python_producer_and_handler_contract` | API seam | provider-event links still match Python |
| WR-5.2.8 | `cargo test -p kogwistar-api --lib -- tests::sqlite_native_provider_event_request_persists_semantic_events` | API seam | SQLite provider events keep their behavior |
| WR-5.2.9 | `cargo test -p kogwistar-api --lib -- tests::sqlite_runtime_answer_execution::sqlite_chroma_native_answer_snapshots_before_provider_and_persists_stream_events` | API seam | snapshots still precede the provider and stream events persist |
| WR-5.3 | `cargo build -p kogwistar-conversation --target wasm32-unknown-unknown` | browser compile | the pure conversation crate compiles for the browser target |
| WR-5.4 | `cargo check -p kogwistar-api --lib --locked` | native compile | the API crate consumes the extracted crate without a source-path break |

## Baseline before implementation

The `kogwistar-conversation` crate does not exist, so WR-5.1 and WR-5.3
fail. The nine API seam cases and WR-5.4 pass before extraction but are
unrun against the new crate until the extraction compiles. The initial
enumeration found 53 unit names but omitted six existing provider tests. The
first executed new-crate batch reported the authoritative count of 59, so the
denominator is corrected to 70: 59 moved unit cases, nine API seam cases and
two compile cases. No new test was added.

## Result

PASS. 70 of 70 frozen cases pass.

- WR-5.1 PASS: all 59 moved unit tests pass in `kogwistar-conversation` with
  `native-provider` enabled.
- The additional default-feature unit batch passes 53 of 53. Its normal
  browser dependency tree contains no reqwest, Tokio, Mio, Hyper or Rustls.
- WR-5.2.1 through WR-5.2.9 PASS: every frozen API seam test resolves the
  extracted operation modules and preserves the previous behavior.
- WR-5.3 PASS: the default, browser-safe crate compiles for
  `wasm32-unknown-unknown`.
- WR-5.4 PASS: `kogwistar-api` compiles against the extracted crate with the
  locked workspace.
- The additional full API regression reports 440 passed, 0 failed and 65
  ignored. The ignored cases require external PostgreSQL and remain unrun,
  not passes.
- `cargo fmt --all -- --check` passes. Clippy passes with warnings denied for
  the default crate, the `native-provider` crate and the API library.

The API crate now re-exports only the generation and persistence module paths
that it still consumes. The remaining moved modules are owned by
`kogwistar-conversation` and no longer create a source dependency from the
portable crate back to `kogwistar-api`.

## Progress

| Slice | Frozen count | Passed | Failed | Unrun | State |
|-------|---------------|--------|--------|-------|-------|
| WR-5 | 70 | 70 | 0 | 0 | PASS |
