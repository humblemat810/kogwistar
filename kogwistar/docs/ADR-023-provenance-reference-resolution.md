# ADR-023: Provenance References, Lineage Resolution, and Safe Views

**Status:** Accepted; read-side implementation complete
**Date:** 2026-12-10
**Owner:** Maintainers

## Context

Kogwistar already has several complementary provenance mechanisms:

- Core [`Span`](../engine_core/span_models.py) stores `doc_id`,
  `collection_page_url`, `document_page_url`, character offsets, excerpts, and
  an optional `source_cluster_id`.
- Core [source-pointer validation](../utils/source_pointers.py) validates
  character intervals and supports exclusive core offsets and inclusive parser
  offsets. It does not resolve URLs or graph lineage.
- Conversation pinning creates `reference_pointer` artifacts and `references`
  edges. Conversation summarization creates `summarizes` edges and merges
  provenance spans from turns and referenced knowledge.
- llm-wiki pins immutable parse revisions and source digests in
  [`ParseGeneration`](../../../src/kogwistar_llm_wiki/parsing/parse_views.py),
  merges mentions into derived knowledge in
  [`worker_derived`](../../../src/kogwistar_llm_wiki/maintenance/worker_derived.py),
  and emits execution wisdom with run evidence.
- kg-doc-parser keeps exact source maps and inclusive hydrated pointers in
  [`semantics`](../../../kg-doc-parser/kg_doc_parser/workflow_ingest/semantics.py).
  Its [boundary-first parsing ADR](../../../kg-doc-parser/doc/adr_boundary_first_layerwise_parser.md)
  requires final graph provenance to point to exact source spans even when
  parent units are summaries.
- The [ACL taint decision](../../docs/security/acl-taint-and-declassification.md)
  deliberately separates source visibility from derived-output taint.

These mechanisms do not yet form one safe resolver. In particular:

1. `document_page_url` and `collection_page_url` are unrestricted strings, not a
   typed identity contract. Internal paths, custom schemes, external URLs, and
   opaque legacy values share the same fields.
2. A bare node ID is already an internal reference. Turning it into a URL would
   invent a second identity and may produce an invalid or unauthorized route.
3. Derived knowledge and wisdom can have multiple direct and transitive
   sources. A single `source_uri` or a flattened list of spans cannot describe
   that lineage DAG without losing derivation meaning.
4. Copying mentions into a derived node preserves evidence internally, but an
   external projection must not automatically republish the copied private
   excerpts, source IDs, URLs, or metadata.
5. `visibility = "projection"`, `projection_visible = True`, and guarded
   declassification govern the derived artifact. None is proof that every
   source in its lineage may be disclosed.
6. Structural edge endpoints are not automatically provenance. `source_ids`
   and `target_ids` on an ordinary edge must not be recursively followed as if
   every relationship were semantic derivation.
7. Current summary-span deduplication uses `(doc_id, start_char, end_char)`.
   That is insufficient when revisions, source clusters, workspaces, or locator
   kinds differ.
8. The llm-wiki projection currently serializes node and edge metadata. A
   provenance view therefore needs an explicit external allowlist rather than
   another metadata passthrough.

This ADR defines the missing contract. It does not change production behavior
by itself and does not introduce another event store or graph authority.

Implementation evidence and the frozen 275-test acceptance batch are recorded
in [ADR-023 Implementation Checklist](ADR-023-implementation-checklist.md).

## Decision

Adopt five rules:

1. **Use typed references, not URL guessing.** Identity, revision, locator,
   lineage, and presentation are separate concerns.
2. **Resolve lineage as a bounded DAG.** Preserve direct evidence separately
   from transitive derivation and never infer missing lineage from prose.
3. **Authorize every reference independently.** Derived-artifact visibility
   does not override source visibility.
4. **Default external projection to redaction, not disclosure or deletion.**
   Preserve an explicit account of redacted and unresolved provenance without
   leaking the hidden reference.
5. **Keep internal IDs as IDs.** A node ID, edge ID, document ID, or parser
   cluster ID is not converted into a URL by Core. A host UI may render a typed
   reference as navigation through a separate application adapter. A versioned
   internal URI such as `node-id://...` is only another serialization of that
   same ID, not conversion into an HTTP resource.

### No Persistent Data-Model Change Is Required

The `Provenance*V1` types below are **read-side projection DTOs**, not new graph
schemas or new append-only event types. Existing nodes, edges, spans, ACL facts,
source maps, and redaction events remain the only authoritative history.

Where the ACL graph already models redaction as an append-only event, the
projector consumes that event directly. Redaction is therefore a visibility
fact in the existing history, not a deletion, a rewrite, or a second redaction
store. Legacy values without a resolvable redaction event are marked as
computed/unresolved visibility decisions; the resolver must not fabricate a
historical redaction event for them.

## Current Reference Forms

The resolver must accept the following existing forms for compatibility. This
is an interpretation table, not permission to fetch or publish the value.

| Existing form | Typed interpretation | Required behavior |
| --- | --- | --- |
| Bare canonical node/edge ID or a resolvable existing alias | `graph_node` or `graph_edge` in a caller-supplied graph scope | Exact lookup only. Do not URL-ify. Temporary `nn:`/`ne:` tokens must be canonicalized during ingestion, not treated as durable references. |
| `node-id://{workspace}/{graph_space}/node/{id}` | Internal URI serialization of a graph node | Resolve to the same `graph_node` identity and append-only history. `node-id` is used because `_` is not legal in an RFC 3986 scheme; `node_id://` is therefore not a standards-compliant URI scheme. The custom scheme does not imply browser or HTTP resolvability. |
| `document/{doc_id}` | Logical document reference | Resolve `doc_id`; if revision metadata exists, resolve the immutable revision separately. Do not treat this as an HTTP path. |
| `document_collection/{doc_id}` | Logical collection/document reference | Keep collection semantics distinct from a character span. |
| `conversation/{conversation_id}` | Conversation artifact scope | Resolve within the conversation graph and workspace. |
| `conversation/{conversation_id}#{node_or_call_id}` | Conversation scope plus an internal fragment | Resolve the fragment as an internal node/tool-call/result identity where supported; do not treat it as an external URL fragment. |
| `workflow/{doc_id}` | Workflow artifact scope | Resolve within the workflow graph. Dummy `_wf:` values remain system placeholders, not external documents. |
| `doc://{doc_id}#{source_cluster_id}` | Parser document plus source cluster | Resolve the cluster in the pinned parser source map. `#UNKNOWN` and `#synthetic` are non-locatable markers, not evidence clusters. |
| `http://...` or `https://...` | External resource URI | Preserve as an external reference subject to host policy. Never fetch during resolution. Reject userinfo and unsafe publication; apply the host allowlist before any later fetch. |
| Parser `source_uri`, `MediaRef.uri`, skill/provider refs, and other custom schemes | External resource or opaque application reference | Classify explicitly. `file`, `data`, and `javascript` are not publishable links. Local paths are restricted resources, not graph IDs. |
| Empty string, `N/A`, dummy spans, arbitrary legacy text, or an unknown shape | `opaque` or `unresolved` | Retain internally for diagnosis. Do not fabricate an ID, URL, source span, or derivation path. |
| `source_cluster_id` plus `start_char`/`end_char` | Revision-local locator | Validate against the exact revision source text. Convert parser-inclusive ends to core-exclusive ends at the parser seam. |
| `SpanRef(source_node_id, mention_index, span_index)` | Run-local citation coordinate | Resolve against the originating evidence pack. Indices are ephemeral and must not be persisted as durable provenance by themselves. |

`doc_id`, `source_cluster_id`, `source_revision_id`, `revision_document_id`,
and `source_digest` are separate coordinates. A URL-shaped field must never be
the only authority for any of them when structured values exist.

## Data Model

Introduce a versioned, storage-neutral **read-side** contract in Core. Existing
`Span`, `MaintenanceProvenance`, parse-generation records, graph edges, and ACL
redaction events remain readable and are adapted into this model without a
persistent data-model migration.

### ProvenanceReferenceV1

```text
ProvenanceReferenceV1
  kind: graph_node | graph_edge | document | collection | external_resource | opaque
  id: string
  workspace_id: string | null
  graph_space: string | null
  source_revision_id: string | null
  revision_document_id: string | null
  source_digest: string | null
  source_cluster_id: string | null
  locator: ProvenanceLocatorV1 | null
  raw_ref: string | null                 # internal diagnostic value only
```

Semantics:

- For a graph node or edge, `id` is the existing append-only internal ID,
  including a bare node ID. Node content does not drift and requires no
  revision lookup or latest-version fallback. Tombstones and redirects are
  lifecycle facts, not edits to the node's historical identity. An optional
  `node-id://...` serialization carries the same identity and is not an HTTP
  URL.
- For a document, `id` is the logical source document ID. When revision data is
  available, `revision_document_id` identifies the immutable bytes and
  `source_digest` verifies them. Resolvers must not silently substitute the
  latest document for the pinned revision.
- For an external resource, `id` is the original URI. The resolver does not
  normalize away query parameters or fragments because doing so may change the
  resource identity. Publication can reject the URI instead.
- `raw_ref` preserves a legacy value for diagnosis. It is excluded from
  external views by default and is never used to bypass typed resolution.

### ProvenanceLocatorV1

Use a discriminated union rather than treating every source as text:

- `character_span`: `start_char`, exclusive `end_char`, optional page number,
  optional source cluster, and optional verified excerpt internally.
- `page_region`: page identity plus optional bounding box and coordinate
  system.
- `temporal_interval`: millisecond start/end for audio or video.
- `structural_path`: a parser/document-tree path.
- `opaque`: a bounded legacy payload with no claim of precise locatability.

The parser's inclusive end is normalized to an exclusive end only at the
adapter boundary. No offset is recomputed against a different revision or
against normalized parser text whose digest differs from the pinned source.

### ProvenanceStepV1 and ProvenancePathV1

```text
ProvenanceStepV1
  from: ProvenanceReferenceV1
  to: ProvenanceReferenceV1
  relation: references | summarizes | derived_from | has_source_evidence | generated_from
  derivation_id: string | null
  run_id: string | null
  direct: boolean

ProvenancePathV1
  root: ProvenanceReferenceV1
  steps: ordered bounded list<ProvenanceStepV1>
  lifecycle: active | redirected | tombstoned | missing | unknown
  resolution: resolved | unresolved | not_locatable | cycle | cross_workspace | truncated
  resolution_detail: string | null
```

Only declared derivation relations and declared metadata links are traversed.
`references` counts as evidence only when the reference was pinned or selected
as evidence. `summarizes`, `derived_from`, `has_source_evidence`, and an
application-declared `generated_from` retain their distinct meanings.

`depends_on_ids` and invalidation links are not automatically evidence. Ordinary
structural endpoints, `supersedes`, tombstones, and redirects are lifecycle or
topology information, not proof of semantic derivation. Lifecycle is projected
separately so a tombstoned source remains auditable without becoming a current
fact source.

Direct evidence and transitive lineage remain distinguishable even when a view
deduplicates terminal references. Deduplication uses the full tuple of
workspace, reference kind, ID, revision, source cluster, and locator. It never
uses only document ID and character offsets.

### ProvenanceViewV1

```text
ProvenanceViewV1
  view: internal | external
  root: ProvenanceReferenceV1
  items: list<ProvenanceItemV1>
  visible_source_count: integer
  redacted_source_count: integer
  unresolved_source_count: integer
  truncated: boolean
  complete: boolean
  policy_version: string
  view_digest: string
```

`complete = true` means every required lineage item is visible and locatable at
the requested strictness. It does not mean merely that at least one source was
found.

An external item has an optional safe label, typed reference, public URI, and
locator. It has no `raw_ref`, raw metadata, parser source map, raw text,
`context_before`, `context_after`, or private excerpt. A redacted item contains
only a redaction token and non-sensitive counts. When an existing append-only
redact event is safe to expose, its event ID can be the token. Otherwise use a
tenant-keyed HMAC or a view-local random identifier, never an unkeyed hash of a
predictable private ID. The token identifies the visibility decision; it does
not create new graph history.

The external view cache key includes principal/scope, source revisions, ACL
join, visibility-policy version, and the lineage fingerprint. It must not reuse
one principal's expanded view for another principal.

## Resolver Pipeline

### 1. LegacyReferenceParser

Parses only the recognized forms above and returns a typed reference plus the
original value. Unknown strings become `opaque`. It never converts a bare node
ID into a URL and never treats a string as both a node and a document by
guesswork.

### 2. SourceLocatorResolver

Graph nodes and edges bypass revision resolution entirely: their IDs are stable
and append-only. Only document/parser references that actually carry revision
metadata use revision resolution. For those references, the resolver verifies
the digest before validating locators. If a required source revision is missing
or its digest differs, the result is `unresolved`, not a best-effort pointer
into different text. This document-specific case must never be reported as a
graph-node revision failure.

For kg-doc-parser, source-map identity is
`collection/page/cluster`, parser text is explicitly distinguished from source
text, and parent summaries retain leaf pointers. Multimodal references use
their resource revision, content SHA, and spatial/temporal locator.

### 3. GraphLineageResolver

Traverses only the allowed relation set and declared metadata references,
including `refers_to_id`, `source_node_ids`, `derived_from_ids`, parse-generation
parents, and declared run evidence. It enforces:

- exact workspace and graph-scope checks;
- a visited set and cycle marker;
- configurable depth, node, and time bounds;
- deterministic ordering before truncation;
- separate direct/transitive markers;
- missing, tombstoned, redirected, and cross-workspace outcomes;
- no inference of an ultimate external source when the chain stops.

### 4. ProvenanceVisibilityResolver

Evaluates the root artifact and every lineage reference independently for the
current principal. It keeps the existing strict ACL join for the derived
artifact while making a separate disclosure decision for each source. Existing
append-only redact events are consumed as visibility facts; they are not
replayed as new mutations and are not treated as semantic evidence links.

The default is:

```text
artifact visibility = existing ACL/taint/lifecycle decision
source visibility   = independent source ACL/scope decision
external provenance = visible typed references + redacted/unresolved accounting
```

There is no default `public`, `show`, or `override` fallback.

### 5. ProvenanceProjector

Builds two views from the same resolved DAG:

- **Internal view:** authorized lineage, source revisions where applicable,
  locators, lifecycle, run evidence, and diagnostics. Denied items are redacted
  or cause an authorized strict read to fail; they are not silently omitted.
- **External view:** an allowlisted projection suitable for API/Obsidian/export.
  It includes only visible typed references and safe external URIs, plus
  redacted and unresolved accounting.

Core returns typed references. llm-wiki, Obsidian, or another host decides
whether and how to render an application route. An `href` is a host presentation
field, not a Core identity.

## Redaction, Overrides, and Declassification

The default external policy is `redact`. An optional strict export policy is
`require_complete`, which fails publication when any required source is denied,
unresolved, non-locatable, or truncated.

The following are explicitly **not** overrides:

- `visibility = "projection"` or `projection_visible = True`;
- a public derived answer or a public wisdom artifact;
- a guarded declassification of derived text;
- a maintenance/provider request to expose a source URL;
- knowing internally where a derived artifact came from.

A guarded declassification applies to the derived artifact only. Releasing a
private source reference requires its own source-authorization or separately
audited source-declassification decision. If such a decision is absent, the
reference remains redacted even when the derived text is public.

`requires_provenance` is an internal artifact-quality requirement. Redacted
external accounting does not erase the stored lineage and therefore does not
retroactively make the artifact ungrounded. Conversely, an export that requires
public, complete provenance must fail closed rather than publish a misleading
partial chain.

## Example Outcomes

| Case | Internal authorized view | External default view |
| --- | --- | --- |
| Bare node `node-123` | `graph_node(id="node-123")` resolved by exact ID. No URL is created. | The same typed ID only when disclosure is allowed; otherwise a redaction token. Never `http://node-123`. |
| Internal node URI `node-id://ws/facts/node/node-123` | The same append-only `graph_node(id="node-123", workspace_id="ws", graph_space="facts")`, with no revision lookup. | May remain `node-id://...` for consumers that understand the internal scheme; it is never rewritten as HTTP. Other consumers receive the typed ID or a redaction token. |
| Public document `doc://doc-a#cluster-7` | Document revision, cluster, and exact exclusive character span. | Public source URI/label and locator if the source is visible and the URI is safe to publish. |
| Derived knowledge from private A and public B | Direct `derived_from` links to A and B, with independent ACL decisions. | B is visible; A contributes `redacted_source_count = 1`. Strict output ACL remains private unless an explicit declassification exists. |
| Public summary approved from the same A+B | Full lineage remains stored. The summary's declassification is audited. | B remains visible and A remains redacted. The public summary does not make A public. `require_complete` export fails. |
| Summary of summaries | A DAG with each `summarizes` step, direct inputs, and deduplicated terminal evidence. | Bounded visible/redacted accounting without exponential expansion or pretending the prior summary is a primary document. |
| Wisdom distilled from execution failures | Wisdom -> failure pattern -> run evidence -> only the derivation links that actually exist. | Safe run/pattern references when visible. If no link to an external document exists, the chain ends as execution-derived/unresolved; no external origin is invented. |
| Wisdom or summary from multiple private owners | High-water ACL is retained and each source is independently evaluated. | No global unredacted source list. An owner may see authorized items plus redacted counts for others, subject to host policy. |
| Missing/deleted source, redirect, or tombstone | Lifecycle and historical reference are preserved when authorized. Redirect following is bounded and ACL-checked. | `unresolved` or lifecycle-safe reference; never silently drop the evidence gap or expose the redirect target without authorization. |
| `N/A`, `#UNKNOWN`, dummy span, or malformed legacy URL | `opaque`/`not_locatable` with diagnostics. | Non-locatable accounting. No made-up URL or source span. |
| Parser summary over normalized OCR text | Revision-pinned source map and exact leaf pointers; multimodal locators remain typed. | Only source-safe references. No republishing parser text or raw OCR payload as a side effect of showing provenance. |

## Compatibility and Migration

1. Add the read-side DTOs and resolvers without changing existing `Span`,
   graph-edge, maintenance, or ACL-event schemas. Existing append-only redact
   events remain authoritative and need no replacement event or backfill.
2. Adapt current forms and record unresolved/unsupported metrics. Do not
   backfill ambiguous strings by guessing.
3. Use the internal view in inspection and debugging first, then place the
   external projector at API, workbench, and Obsidian projection boundaries.
   Existing response adapters may keep the legacy shape for authorized callers;
   the safe projection need not introduce a new response version unless new
   fields are exposed.
4. Replace metadata passthrough for provenance fields with the external
   allowlist. Other metadata requires its own review; this ADR does not declare
   every metadata field public.
5. Add typed references incrementally to `MaintenanceProvenance`, derived
   knowledge, wisdom, and parse-generation adapters. Existing raw values stay
   available internally for compatibility and audit.
6. Keep Python and Rust contracts aligned when the resolver is implemented;
   neither language gets a different redaction default or lineage relation
   allowlist.

No migration may change a source ACL, reinterpret ordinary structural edges as
derivation, replace a pinned revision with the latest document, or convert an
internal ID into a URL.

## Required Test Matrix

### Core

- Every current reference form, unknown schemes, local paths, userinfo,
  fragments, dummy values, bare IDs, and `node-id://` serialization. Append-only
  nodes undergo no revision lookup; lifecycle changes do not create content
  drift.
- Parser-inclusive to core-exclusive offsets, revision/digest mismatch, source
  cluster collisions, and duplicate locators across revisions/workspaces.
- Summary-of-summary DAGs, cycles, depth/node truncation, missing IDs,
  redirects, tombstones, and cross-workspace references.
- Mixed public/private and multi-owner sources, guarded declassification,
  `projection_visible`, redaction-token stability, and cache isolation between
  principals.
- Existing append-only redact events resolve without a new event type or
  history rewrite. Legacy values lacking a resolvable redact event are marked
  as computed/unresolved rather than assigned invented history. Authorized
  legacy response shapes remain parseable.
- No traversal through ordinary structural endpoints or invalidation-only
  metadata.

### kg-doc-parser

- Exact leaf grounding after boundary and hierarchical summaries, synthetic and
  unknown pointers, multimodal locators, source-map revisions, and normalized
  versus authoritative text.
- Existing pointer and summary tests remain valid; new projection tests prove
  that parser raw text and private source maps are not emitted externally.

### llm-wiki

- Derived knowledge from mixed sources, execution wisdom with and without
  actual document lineage, multiple private owners, and strict export failure.
- Projection snapshots, workbench/API views, and Obsidian exports contain no
  redacted ID, URL, excerpt, raw text, source map, or private metadata.
- Source-agent restrictions remain intact: no resolver-triggered network fetch,
  unsafe scheme publication, credential forwarding, or host-allowlist bypass.

Run existing Core source-pointer, provenance, ACL, lifecycle, parser-pointer,
document-adapter, derivation, and projection tests as regression suites. A green
legacy suite alone is not evidence that the redaction matrix is complete.

## Non-Goals

- Fetching, crawling, or revalidating external resources during resolution.
- Replacing the graph/event store or introducing a second lineage authority.
- Treating all metadata or all relationships as provenance.
- Automatically making a derived artifact or its sources public.
- Guaranteeing a complete external chain when the stored graph does not contain
  one.

## Consequences

The system gains one auditable way to explain direct evidence, derived
knowledge, summaries, and wisdom across Core, kg-doc-parser, and llm-wiki.
Internal users retain precise provenance where authorized. External consumers
receive useful provenance without an accidental private-source disclosure.

The cost is a new versioned contract and explicit adapters for each current
reference family. That cost is intentional: it prevents a small URL resolver
from silently becoming an ACL bypass, a second graph model, or a source of
fabricated lineage.
