# Kogwistar 0.8.7

## Directed endpoint incidence read

- Add GraphQuery.endpoint_incidence(edge_id, endpoint_type, role, doc_id) returning directed endpoint IDs for an edge.
- Direction is encoded by ole (src/	gt); hyperedge attachment is encoded by endpoint_type (
ode/edge).
- Used by Gremlin out/in/outE/inE/oth/othE and GraphQL incidence facades.
- Preserves ACL, provenance, lifecycle, and vector-search invariants.

## Verification

- Python endpoint incidence unit tests: 6/6 passed.
- GraphQL schema adapter tests: 3/3 passed.
- Gremlin bounded subset parser/executor tests: 20/20 passed.
- Cross-facade parity tests: 12/12 passed.

