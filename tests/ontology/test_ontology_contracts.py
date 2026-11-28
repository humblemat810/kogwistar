from __future__ import annotations

import json
from pathlib import Path

import pytest

from kogwistar.agent import (
    CatalogEntry,
    CatalogStore,
    DurableCatalogStore,
    OntologyCatalogProvider,
)
from kogwistar.engine_core.in_memory_meta import InMemoryMetaStore
from kogwistar.cli import main
from kogwistar.ontology import (
    OntologyClassDescriptor,
    OntologyCompositionError,
    OntologyEdgeRole,
    OntologyEdgeShapeDescriptor,
    OntologyImport,
    OntologyPackage,
    OntologyPropertyDescriptor,
    OntologyRelationDescriptor,
    OntologyValidationError,
    compose_ontology_packages,
    ontology_package_json_schema,
    validate_edge_roles,
    validate_payload,
)

pytestmark = [pytest.mark.ci, pytest.mark.core]


def _package(*, ontology_id: str = "communication", imports=()) -> OntologyPackage:
    descriptors = [
        OntologyPropertyDescriptor(
            descriptor_id="subject",
            name="Subject",
            value_kind="string",
            min_count=1,
        ),
        OntologyPropertyDescriptor(
            descriptor_id="body",
            name="Body",
            value_kind="string",
            min_count=1,
        ),
        OntologyClassDescriptor(
            descriptor_id="Message",
            name="Message",
            property_ids=("subject", "body"),
        ),
        OntologyClassDescriptor(descriptor_id="Person", name="Person"),
        OntologyRelationDescriptor(
            descriptor_id="exchange",
            name="Exchange",
            source_class_ids=("Message",),
            target_class_ids=("Person",),
        ),
        OntologyEdgeShapeDescriptor(
            descriptor_id="message_exchange",
            name="Message exchange",
            relation_id="exchange",
            roles=(
                OntologyEdgeRole(
                    role_id="message",
                    target_kind="node",
                    allowed_class_ids=("Message",),
                ),
                OntologyEdgeRole(
                    role_id="recipient",
                    target_kind="node",
                    allowed_class_ids=("Person",),
                    min_count=1,
                    max_count=None,
                ),
            ),
        ),
    ]
    return OntologyPackage.create(
        ontology_id=ontology_id,
        version="1.0.0",
        title="Communication",
        imports=imports,
        descriptors=descriptors,
    )


def test_package_digest_is_stable_and_json_round_trips() -> None:
    package = _package()
    payload = json.loads(package.to_json(indent=None))
    reordered = {
        "descriptors": list(reversed(payload["descriptors"])),
        "manifest": payload["manifest"],
    }

    loaded = OntologyPackage.model_validate(reordered)

    assert loaded.identity == package.identity
    assert loaded.content_digest() == package.manifest.content_sha256


def test_package_identifiers_and_references_are_trimmed_before_digest_validation() -> None:
    fixture_path = (
        Path(__file__).parents[2] / "contracts/ontology/fixtures/ontology-dependent-v1.json"
    )
    package = OntologyPackage.model_validate(
        json.loads(fixture_path.read_text(encoding="utf-8"))
    )
    payload = package.model_dump(mode="json")
    payload["manifest"]["ontology_id"] = " dependent "
    payload["manifest"]["version"] = " 1.0.0 "
    for imported in payload["manifest"]["imports"]:
        imported["ontology_id"] = f" {imported['ontology_id']} "
        imported["version"] = f" {imported['version']} "
    for descriptor in payload["descriptors"]:
        descriptor["descriptor_id"] = f" {descriptor['descriptor_id']} "
        if descriptor["kind"] == "ontology_class":
            descriptor["property_ids"] = [f" {value} " for value in descriptor["property_ids"]]
        elif descriptor["kind"] == "ontology_relation":
            descriptor["source_class_ids"] = [
                f" {value} " for value in descriptor["source_class_ids"]
            ]
            descriptor["target_class_ids"] = [
                f" {value} " for value in descriptor["target_class_ids"]
            ]
        elif descriptor["kind"] == "ontology_edge_shape":
            for role in descriptor["roles"]:
                role["role_id"] = f" {role['role_id']} "
                role["allowed_class_ids"] = [
                    f" {value} " for value in role["allowed_class_ids"]
                ]
            if descriptor["relation_id"] is not None:
                descriptor["relation_id"] = f" {descriptor['relation_id']} "

    loaded = OntologyPackage.model_validate(payload)

    assert loaded == package
    assert loaded.manifest.content_sha256 == package.manifest.content_sha256


def test_bad_digest_is_rejected() -> None:
    package = _package()
    payload = package.model_dump(mode="json")
    payload["manifest"]["content_sha256"] = "f" * 64

    with pytest.raises(ValueError, match="content_sha256 mismatch"):
        OntologyPackage.model_validate(payload)


@pytest.mark.parametrize("version", ["1.2.3-", "1.2.3+", "1.2.3-alpha+build"])
def test_semver_validation_rejects_suffixes_python_regex_disallows(version: str) -> None:
    fixture_path = Path(__file__).parents[2] / "contracts/ontology/fixtures/ontology-package-v1.json"
    payload = json.loads(fixture_path.read_text(encoding="utf-8"))
    payload["manifest"]["version"] = version

    with pytest.raises(ValueError, match="version must be a semantic version"):
        OntologyPackage.model_validate(payload)


def test_composition_is_order_independent_and_validates_payload_and_roles() -> None:
    package = _package()
    first = compose_ontology_packages([package])
    second = compose_ontology_packages([package], root_ontology_ids=("communication",))

    assert first.composition_sha256 == second.composition_sha256
    assert first.get("communication:Message") is not None
    validate_payload(
        first,
        class_id="communication:Message",
        payload={"subject": "Status", "body": "Ready"},
    )
    validate_edge_roles(
        first,
        shape_id="communication:message_exchange",
        roles={
            "message": [{"target_kind": "node", "class_id": "communication:Message"}],
            "recipient": [
                {"target_kind": "node", "class_id": "communication:Person"},
                {"target_kind": "node", "class_id": "communication:Person"},
            ],
        },
    )


def test_composition_includes_all_versions_and_rejects_duplicate_identity() -> None:
    fixture_path = Path(__file__).parents[2] / "contracts/ontology/fixtures/ontology-package-v1.json"
    first = OntologyPackage.model_validate(
        json.loads(fixture_path.read_text(encoding="utf-8"))
    )
    second = OntologyPackage.create(
        ontology_id=first.identity.ontology_id,
        version="2.0.0",
        title="Interop v2",
        descriptors=[OntologyClassDescriptor(descriptor_id="Other", name="Other")],
    )

    composed = compose_ontology_packages([second, first])

    assert [item.version for item in composed.package_identities] == ["1.0.0", "2.0.0"]
    assert composed.get("interop:Thing") is not None
    assert composed.get("interop:Other") is not None
    with pytest.raises(OntologyCompositionError, match="duplicate package identities"):
        compose_ontology_packages([first, first])


def test_validation_rejects_missing_required_payload_and_bad_role() -> None:
    view = compose_ontology_packages([_package()])

    with pytest.raises(OntologyValidationError, match="required property"):
        validate_payload(view, class_id="communication:Message", payload={"subject": "Only"})
    with pytest.raises(OntologyValidationError, match="required property is missing: subject"):
        validate_payload(
            view,
            class_id="communication:Message",
            payload={"communication:subject": "Status", "body": "Ready"},
        )
    with pytest.raises(OntologyValidationError, match="invalid target kind"):
        validate_edge_roles(
            view,
            shape_id="communication:message_exchange",
            roles={
                "message": [{"target_kind": "edge", "class_id": "communication:Message"}],
                "recipient": [{"target_kind": "node", "class_id": "communication:Person"}],
            },
        )


def test_edge_roles_can_bind_existing_edges_without_creating_graph_entities() -> None:
    base = _package()
    edge_shape = OntologyEdgeShapeDescriptor(
        descriptor_id="exchange_link",
        name="Exchange link",
        roles=(
            OntologyEdgeRole(
                role_id="related_exchange",
                target_kind="edge",
                allowed_class_ids=("message_exchange",),
            ),
        ),
    )
    package = OntologyPackage.create(
        ontology_id=base.identity.ontology_id,
        version=base.identity.version,
        title=base.manifest.title,
        descriptors=[*base.descriptors, edge_shape],
    )
    view = compose_ontology_packages([package])

    validate_edge_roles(
        view,
        shape_id="communication:exchange_link",
        roles={
            "related_exchange": [
                {
                    "target_kind": "edge",
                    "class_id": "communication:message_exchange",
                }
            ]
        },
    )


def test_exact_imports_are_required_and_shared_dependencies_deduplicate() -> None:
    dependency = _package(ontology_id="base")
    dependent = OntologyPackage.create(
        ontology_id="email",
        version="1.0.0",
        title="Email",
        imports=[
            OntologyImport(
                ontology_id=dependency.identity.ontology_id,
                version=dependency.identity.version,
                content_sha256=dependency.identity.content_sha256,
            )
        ],
        descriptors=[OntologyClassDescriptor(descriptor_id="EmailMessage", name="Email message")],
    )

    view = compose_ontology_packages([dependent, dependency], root_ontology_ids=("email",))

    assert [item.ontology_id for item in view.package_identities] == ["base", "email"]
    with pytest.raises(OntologyCompositionError, match="missing exact ontology import"):
        compose_ontology_packages([dependent], root_ontology_ids=("email",))


def test_catalog_acl_filters_before_semantic_ranking() -> None:
    fixture_path = Path(__file__).parents[2] / "contracts/ontology/fixtures/ontology-package-v1.json"
    package = OntologyPackage.model_validate(
        json.loads(fixture_path.read_text(encoding="utf-8"))
    )
    seen: list[str] = []

    def ranker(_query: str, entries) -> dict[str, float]:
        seen.extend(item.name for item in entries)
        return {item.logical_id: 1.0 for item in entries}

    catalog = CatalogStore(
        acl_enabled=True,
        acl_checker=lambda entry, _principal: entry.name != "Thing",
        semantic_ranker=ranker,
    )
    provider = OntologyCatalogProvider(package)
    indexed_entries = tuple(
        entry.model_copy(update={"semantic_ready": True})
        for entry in provider.catalog_entries()
    )
    catalog.ingest_descriptors(indexed_entries)
    catalog.search("body", principal="user", mode="semantic")

    assert seen
    assert "Thing" not in seen


def test_catalog_global_extra_field_matches_shared_visibility_fixture() -> None:
    fixture_path = (
        Path(__file__).parents[2]
        / "contracts/ontology/fixtures/catalog-global-visibility-v1.json"
    )
    entries = tuple(
        CatalogEntry.model_validate(item)
        for item in json.loads(fixture_path.read_text(encoding="utf-8"))
    )
    catalog = CatalogStore(acl_enabled=True, acl_checker=lambda _entry, _principal: True)
    catalog.ingest_descriptors(entries)

    results = catalog.search("shared resource", principal="alice")

    assert [item.entry.logical_id for item in results] == ["catalog:shared"]
    assert results[0].entry.is_global is True


def test_durable_catalog_search_refreshes_and_enforces_store_scope() -> None:
    fixture_path = Path(__file__).parents[2] / "contracts/ontology/fixtures/ontology-package-v1.json"
    package = OntologyPackage.model_validate(
        json.loads(fixture_path.read_text(encoding="utf-8"))
    )
    metadata = InMemoryMetaStore()
    tenant_id = "tenant-a"
    project_id = "project-7"
    provider = OntologyCatalogProvider(package, tenant_id=tenant_id, project_id=project_id)
    provider.ingest(
        DurableCatalogStore(
            metadata, tenant_id=tenant_id, project_id=project_id, acl_enabled=False
        )
    )
    reader = DurableCatalogStore(
        metadata, tenant_id=tenant_id, project_id=project_id, acl_enabled=False
    )
    writer = DurableCatalogStore(
        metadata, tenant_id=tenant_id, project_id=project_id, acl_enabled=False
    )
    writer.upsert(
        CatalogEntry(
            logical_id="fixture:refresh-marker",
            provider_id="fixture:test",
            provider_local_id="refresh-marker",
            kind="ontology_class",
            name="refresh marker",
            source_fingerprint="refresh-fixture",
            tenant_id=tenant_id,
            project_id=project_id,
        )
    )

    refreshed = reader.search(
        "refresh marker",
        tenant_id=tenant_id,
        project_id=project_id,
        mode="lexical",
    )

    assert [item.entry.logical_id for item in refreshed] == ["fixture:refresh-marker"]
    assert (
        reader.search(
            "refresh marker",
            tenant_id="tenant-b",
            project_id=project_id,
            mode="lexical",
        )
        == ()
    )


def test_ontology_provider_ingest_persists_and_reloads_shared_fixture() -> None:
    fixture_path = Path(__file__).parents[2] / "contracts/ontology/fixtures/ontology-package-v1.json"
    package = OntologyPackage.model_validate(
        json.loads(fixture_path.read_text(encoding="utf-8"))
    )
    metadata = InMemoryMetaStore()
    provider = OntologyCatalogProvider(package, tenant_id="tenant-a", project_id="project-7")
    catalog = DurableCatalogStore(
        metadata, tenant_id="tenant-a", project_id="project-7", acl_enabled=False
    )

    ingested = provider.ingest(catalog)
    restarted = DurableCatalogStore(
        metadata, tenant_id="tenant-a", project_id="project-7", acl_enabled=False
    )

    thing = restarted.get(
        "interop:Thing", tenant_id="tenant-a", project_id="project-7"
    )
    assert thing is not None
    assert thing == next(entry for entry in ingested if entry.logical_id == "interop:Thing")
    assert [entry.revision for entry in restarted.history(
        "interop:Thing", tenant_id="tenant-a", project_id="project-7"
    )] == [1]


def test_durable_catalog_history_keeps_acl_visible_revisions_after_provider_removal() -> None:
    fixture_path = Path(__file__).parents[2] / "contracts/ontology/fixtures/ontology-package-v1.json"
    package = OntologyPackage.model_validate(
        json.loads(fixture_path.read_text(encoding="utf-8"))
    )
    metadata = InMemoryMetaStore()
    provider = OntologyCatalogProvider(package, tenant_id="tenant-a", project_id="project-7")
    first = next(
        entry.model_copy(update={"scope": "team"})
        for entry in provider.catalog_entries()
        if entry.logical_id == "interop:Thing"
    )
    second = first.model_copy(
        update={"revision": 2, "name": "Thing v2", "source_fingerprint": "fixture-v2"}
    )
    acl_checker = lambda _entry, principal: principal == "alice"
    catalog = DurableCatalogStore(
        metadata,
        tenant_id="tenant-a",
        project_id="project-7",
        acl_checker=acl_checker,
    )
    catalog.upsert(first)
    catalog.upsert(second)
    assert catalog.remove_provider(provider.provider_id, provider_version="0.9.0") == ()
    assert catalog.remove_provider(provider.provider_id, lifecycle_token="stale") == ()
    assert catalog.remove_provider(provider.provider_id) == ("interop:Thing",)

    restarted = DurableCatalogStore(
        metadata,
        tenant_id="tenant-a",
        project_id="project-7",
        acl_checker=acl_checker,
    )
    assert restarted.get(
        "interop:Thing", principal="alice", tenant_id="tenant-a", project_id="project-7"
    ) is None
    assert restarted.history(
        "interop:Thing",
        principal="alice",
        scope="team",
        tenant_id="tenant-a",
        project_id="project-7",
    ) == (first, second)
    assert restarted.history(
        "interop:Thing", principal="bob", scope="team", tenant_id="tenant-a", project_id="project-7"
    ) == ()
    assert restarted.history(
        "interop:Thing", principal="alice", scope="other", tenant_id="tenant-a", project_id="project-7"
    ) == ()
    assert restarted.history(
        "interop:Thing", principal="alice", scope="team", tenant_id="tenant-b", project_id="project-7"
    ) == ()


def test_ontology_provider_ingest_is_idempotent_and_scope_isolated() -> None:
    fixture_path = Path(__file__).parents[2] / "contracts/ontology/fixtures/ontology-package-v1.json"
    package = OntologyPackage.model_validate(
        json.loads(fixture_path.read_text(encoding="utf-8"))
    )
    metadata = InMemoryMetaStore()

    for tenant_id, project_id in (
        ("tenant-a", "project-7"),
        ("tenant-b", "project-7"),
        ("tenant-a", "project-8"),
    ):
        provider = OntologyCatalogProvider(
            package, tenant_id=tenant_id, project_id=project_id
        )
        catalog = DurableCatalogStore(
            metadata, tenant_id=tenant_id, project_id=project_id, acl_enabled=False
        )
        first = provider.ingest(catalog)
        second = provider.ingest(catalog)
        assert first == second
        restarted = DurableCatalogStore(
            metadata, tenant_id=tenant_id, project_id=project_id, acl_enabled=False
        )
        for expected in first:
            assert restarted.get(
                expected.logical_id,
                tenant_id=tenant_id,
                project_id=project_id,
            ) == expected
            assert restarted.history(
                expected.logical_id,
                tenant_id=tenant_id,
                project_id=project_id,
            ) == (expected,)


def test_cli_schema_and_validation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    package_path = tmp_path / "communication.json"
    package_path.write_text(_package().to_json(), encoding="utf-8")

    assert main(["ontology", "schema"]) == 0
    assert '"$defs"' in capsys.readouterr().out
    assert main(["ontology", "validate", str(package_path), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] is True
    assert result["package"]["ontology_id"] == "communication"

    dependency = OntologyPackage.create(
        ontology_id="base",
        version="1.0.0",
        title="Base",
        descriptors=[OntologyClassDescriptor(descriptor_id="Record", name="Record")],
    )
    dependent = OntologyPackage.create(
        ontology_id="email",
        version="1.0.0",
        title="Email",
        imports=[
            OntologyImport(
                ontology_id=dependency.identity.ontology_id,
                version=dependency.identity.version,
                content_sha256=dependency.identity.content_sha256,
            )
        ],
        descriptors=[OntologyClassDescriptor(descriptor_id="Message", name="Message")],
    )
    dependency_path = tmp_path / "base.json"
    dependent_path = tmp_path / "email.json"
    dependency_path.write_text(dependency.to_json(), encoding="utf-8")
    dependent_path.write_text(dependent.to_json(), encoding="utf-8")
    assert (
        main(
            [
                "ontology",
                "validate",
                str(dependent_path),
                "--compose-with",
                str(dependency_path),
                "--json",
            ]
        )
        == 0
    )
    composed = json.loads(capsys.readouterr().out)
    assert composed["composition"]["package_count"] == 2


def test_cli_help_lists_supported_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])

    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    for command in ("quickstart", "serve", "api", "demo", "ontology"):
        assert command in help_text


def test_checked_in_schema_matches_pydantic_source_of_truth() -> None:
    schema_path = Path(__file__).parents[2] / "contracts/ontology/ontology_package.v1.schema.json"
    assert json.loads(schema_path.read_text(encoding="utf-8")) == ontology_package_json_schema()


def test_cli_reports_shape_and_composition_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    assert main(["ontology", "validate", str(malformed), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["valid"] is False

    invalid_digest = tmp_path / "invalid-digest.json"
    invalid_payload = _package().model_dump(mode="json")
    invalid_payload["manifest"]["content_sha256"] = "f" * 64
    invalid_digest.write_text(json.dumps(invalid_payload), encoding="utf-8")
    assert main(["ontology", "validate", str(invalid_digest), "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["valid"] is False
