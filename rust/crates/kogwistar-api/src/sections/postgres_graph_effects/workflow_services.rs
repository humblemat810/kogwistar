impl PostgresRunApplicationService {
    async fn execute_workflow_service_effects(
        &self,
        request: &ApiEffectRequest,
    ) -> Option<ApiEffectResponse> {
        if request.method == "POST"
            && request.path_and_query.split('?').next() == Some("/api/workflow/runs")
        {
            if !capability_allowed(
                request,
                &self.capabilities,
                "spawn_process",
                &["spawn_process", "workflow.run.write"],
            ) {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Submitting workflow run requires spawn_process and workflow.run.write capabilities",
                ));
            }
            return Some(self.submit_run(request).await);
        }
        None
    }
}
