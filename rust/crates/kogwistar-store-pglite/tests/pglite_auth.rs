#![cfg(feature = "native")]

//! Native integration test for the PGlite auth identity store.

use kogwistar_store::{AuthIdentityStore, ResolveExternalIdentity};
use kogwistar_store_pglite::auth::PgliteAuthStore;
use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::transport::tcp::PgliteTcpTransport;

#[tokio::test(flavor = "multi_thread")]
async fn auth_identity_resolves_and_replays_external_users() {
    let Ok(dsn) = std::env::var("PGLITE_DSN") else {
        eprintln!("environment-blocked: PGLITE_DSN is not set; this case did not run");
        return;
    };
    let transport = PgliteTcpTransport::connect(&dsn).await.unwrap();
    let store = PgliteAuthStore::new(transport);
    store.ensure_schema().await.unwrap();
    store
        .transport()
        .exec(
            "DELETE FROM external_identities WHERE issuer='pglite-test-issuer' \
             OR user_id LIKE 'pglite-auth-%'; \
             DELETE FROM workflow_acl WHERE user_id LIKE 'pglite-auth-%'; \
             DELETE FROM users WHERE user_id LIKE 'pglite-auth-%' OR email='pglite-auth@example.com'",
        )
        .await
        .unwrap();

    let request = ResolveExternalIdentity {
        issuer: "pglite-test-issuer".to_owned(),
        subject: "subject-1".to_owned(),
        email: "pglite-auth@example.com".to_owned(),
        display_name: Some("PGlite Auth".to_owned()),
        new_user_id: "pglite-auth-1".to_owned(),
        default_role: "viewer".to_owned(),
        default_ns: "pglite-auth".to_owned(),
    };
    let user = AuthIdentityStore::resolve_external_identity(&store, request.clone())
        .await
        .unwrap();
    assert_eq!(user.email, "pglite-auth@example.com");
    assert_eq!(user.user_id, "pglite-auth-1");
    assert!(user.is_active);
    let replay = AuthIdentityStore::resolve_external_identity(&store, request)
        .await
        .unwrap();
    assert_eq!(replay.user_id, user.user_id);
    assert_eq!(
        AuthIdentityStore::auth_user(&store, "pglite-auth-1")
            .await
            .unwrap()
            .unwrap()
            .email,
        user.email
    );
    let identity = AuthIdentityStore::external_identity(&store, "pglite-test-issuer", "subject-1")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(identity.user_id, user.user_id);
    assert!(
        AuthIdentityStore::workflow_acl_role(&store, "workflow-1", "pglite-auth-1")
            .await
            .unwrap()
            .is_none()
    );
}
