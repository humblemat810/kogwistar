fn assert_metadata_store_capabilities<T>()
where
    T: kogwistar_store::EventReadStore
        + kogwistar_store::EventWriteStore
        + kogwistar_store::ProjectionReadStore
        + kogwistar_store::ProjectionWriteStore
        + kogwistar_store::ServerRunReadStore
        + kogwistar_store::ServerRunWriteStore
        + kogwistar_store::IndexJobReadStore
        + kogwistar_store::IndexJobWriteStore
        + kogwistar_store::LaneMessageReadStore
        + kogwistar_store::LaneMessageWriteStore
        + kogwistar_store::WorkflowDesignHistoryReadStore
        + kogwistar_store::WorkflowDesignHistoryWriteStore
        + kogwistar_store::DocumentStore,
{
}

#[test]
fn builtin_metadata_stores_share_the_rust_capability_contract() {
    assert_metadata_store_capabilities::<kogwistar_store_memory::InMemoryStore>();
    assert_metadata_store_capabilities::<kogwistar_store_sqlite::SqliteStore>();
    assert_metadata_store_capabilities::<kogwistar_store_postgres::PostgresStore>();
}
