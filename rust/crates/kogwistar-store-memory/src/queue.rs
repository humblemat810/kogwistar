use super::*;

impl IndexJobReadStore for InMemoryStore {
    async fn index_jobs(
        &self,
        namespace: Option<&str>,
        status: Option<&str>,
        entity_kind: Option<&str>,
        entity_id: Option<&str>,
        index_kind: Option<&str>,
        limit: usize,
    ) -> StoreResult<Vec<IndexJob>> {
        let mut rows = self
            .state
            .read()
            .expect("in-memory store lock poisoned")
            .index_jobs
            .values()
            .filter(|row| namespace.is_none_or(|value| row.namespace == value))
            .filter(|row| status.is_none_or(|value| row.status == value))
            .filter(|row| entity_kind.is_none_or(|value| row.entity_kind == value))
            .filter(|row| entity_id.is_none_or(|value| row.entity_id == value))
            .filter(|row| index_kind.is_none_or(|value| row.index_kind == value))
            .cloned()
            .collect::<Vec<_>>();
        rows.sort_by(|left, right| {
            (timestamp_i64(&left.created_at), &left.job_id)
                .cmp(&(timestamp_i64(&right.created_at), &right.job_id))
        });
        rows.truncate(limit);
        Ok(rows)
    }
}

impl LaneMessageReadStore for InMemoryStore {
    async fn projected_lane_message(
        &self,
        message_id: &str,
    ) -> StoreResult<Option<ProjectedLaneMessage>> {
        Ok(self
            .state
            .read()
            .expect("in-memory store lock poisoned")
            .lane_messages
            .get(message_id)
            .cloned())
    }

    async fn projected_lane_messages(
        &self,
        filter: LaneMessageFilter,
    ) -> StoreResult<Vec<ProjectedLaneMessage>> {
        let mut rows = self
            .state
            .read()
            .expect("in-memory store lock poisoned")
            .lane_messages
            .values()
            .filter(|row| {
                filter
                    .namespace
                    .as_ref()
                    .is_none_or(|v| row.namespace == *v)
            })
            .filter(|row| filter.purpose.as_ref().is_none_or(|v| row.purpose == *v))
            .filter(|row| filter.inbox_id.as_ref().is_none_or(|v| row.inbox_id == *v))
            .filter(|row| {
                filter
                    .conversation_id
                    .as_ref()
                    .is_none_or(|v| row.conversation_id == *v)
            })
            .filter(|row| filter.status.as_ref().is_none_or(|v| row.status == *v))
            .filter(|row| filter.msg_type.as_ref().is_none_or(|v| row.msg_type == *v))
            .filter(|row| {
                filter
                    .sender_id
                    .as_ref()
                    .is_none_or(|v| row.sender_id == *v)
            })
            .filter(|row| {
                filter
                    .recipient_id
                    .as_ref()
                    .is_none_or(|v| row.recipient_id == *v)
            })
            .filter(|row| {
                filter
                    .correlation_id
                    .as_ref()
                    .is_none_or(|v| row.correlation_id.as_ref() == Some(v))
            })
            .filter(|row| filter.created_at_gte.is_none_or(|v| row.created_at >= v))
            .filter(|row| filter.created_at_lte.is_none_or(|v| row.created_at <= v))
            .filter(|row| {
                filter
                    .available_at_gte
                    .is_none_or(|v| row.available_at >= v)
            })
            .filter(|row| {
                filter
                    .available_at_lte
                    .is_none_or(|v| row.available_at <= v)
            })
            .cloned()
            .collect::<Vec<_>>();
        rows.sort_by(|a, b| {
            (a.created_at, a.seq, &a.message_id).cmp(&(b.created_at, b.seq, &b.message_id))
        });
        if filter.newest_first {
            rows.reverse();
        }
        rows.truncate(filter.limit);
        Ok(rows)
    }
}

impl LaneMessageWriteStore for InMemoryStore {
    async fn project_lane_message(&self, row: NewProjectedLaneMessage) -> StoreResult<()> {
        namespace(&row.namespace)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        if state.lane_messages.contains_key(&row.message_id) {
            return Ok(());
        }
        let inbox_tail = state
            .lane_messages
            .values()
            .filter(|v| v.namespace == row.namespace && v.inbox_id == row.inbox_id)
            .max_by_key(|v| (v.seq, v.created_at))
            .cloned();
        let conversation_tail = state
            .lane_messages
            .values()
            .filter(|v| v.namespace == row.namespace && v.conversation_id == row.conversation_id)
            .max_by_key(|v| (v.conversation_seq, v.created_at))
            .cloned();
        let seq = inbox_tail.as_ref().map_or(1, |v| v.seq + 1);
        let conversation_seq = conversation_tail
            .as_ref()
            .map_or(1, |v| v.conversation_seq + 1);
        state.lane_messages.insert(
            row.message_id.clone(),
            ProjectedLaneMessage {
                message_id: row.message_id.clone(),
                namespace: row.namespace,
                purpose: if row.purpose.is_empty() {
                    "user_visible".to_owned()
                } else {
                    row.purpose
                },
                inbox_id: row.inbox_id,
                conversation_id: row.conversation_id,
                recipient_id: row.recipient_id,
                sender_id: row.sender_id,
                msg_type: row.msg_type,
                status: row.status,
                seq,
                conversation_seq,
                claimed_by: None,
                lease_until: None,
                retry_count: 0,
                created_at: row.created_at,
                available_at: row.available_at,
                run_id: row.run_id,
                step_id: row.step_id,
                correlation_id: row.correlation_id,
                payload_json: row.payload_json,
                error_json: row.error_json,
                prev_message_id: inbox_tail.map(|v| v.message_id),
                next_message_id: None,
                inbox_tail_message_id: Some(row.message_id.clone()),
                conversation_tail_message_id: Some(row.message_id),
            },
        );
        Ok(())
    }
    async fn update_projected_lane_message_status(
        &self,
        message_id: &str,
        status: &str,
        error_json: Option<String>,
    ) -> StoreResult<()> {
        if let Some(row) = self
            .state
            .write()
            .expect("in-memory store lock poisoned")
            .lane_messages
            .get_mut(message_id)
        {
            row.status = status.to_owned();
            if error_json.is_some() {
                row.error_json = error_json;
            }
            if matches!(status, "completed" | "failed" | "cancelled") {
                row.claimed_by = None;
                row.lease_until = None;
            }
        }
        Ok(())
    }
    async fn compare_and_set_projected_lane_message_status(
        &self,
        message_id: &str,
        expected_status: &str,
        status: &str,
        error_json: Option<String>,
    ) -> StoreResult<bool> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let Some(row) = state.lane_messages.get_mut(message_id) else {
            return Ok(false);
        };
        if row.status != expected_status {
            return Ok(false);
        }
        row.status = status.to_owned();
        if error_json.is_some() {
            row.error_json = error_json;
        }
        if matches!(status, "completed" | "failed" | "cancelled") {
            row.claimed_by = None;
            row.lease_until = None;
        }
        Ok(true)
    }
    async fn update_projected_lane_message_links(
        &self,
        message_id: &str,
        prev: Option<String>,
        next: Option<String>,
        inbox_tail: Option<String>,
        conversation_tail: Option<String>,
    ) -> StoreResult<()> {
        if let Some(row) = self
            .state
            .write()
            .expect("in-memory store lock poisoned")
            .lane_messages
            .get_mut(message_id)
        {
            row.prev_message_id = prev;
            row.next_message_id = next;
            row.inbox_tail_message_id = inbox_tail;
            row.conversation_tail_message_id = conversation_tail;
        }
        Ok(())
    }
    async fn clear_projected_lane_messages(&self, namespace_value: &str) -> StoreResult<u64> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let before = state.lane_messages.len();
        state
            .lane_messages
            .retain(|_, row| row.namespace != namespace_value);
        Ok((before - state.lane_messages.len()) as u64)
    }
    async fn claim_projected_lane_messages(
        &self,
        namespace_value: &str,
        inbox_id: &str,
        claimed_by: &str,
        limit: usize,
        lease_seconds: i64,
    ) -> StoreResult<Vec<ProjectedLaneMessage>> {
        if limit == 0 {
            return Ok(vec![]);
        }
        let now = now_seconds();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let mut ids = state
            .lane_messages
            .values()
            .filter(|row| {
                row.namespace == namespace_value
                    && row.inbox_id == inbox_id
                    && ((row.status == "pending" && row.available_at <= now)
                        || (row.status == "claimed"
                            && row
                                .lease_until
                                .as_ref()
                                .is_some_and(|v| timestamp_i64(v) < now)))
            })
            .map(|row| row.message_id.clone())
            .collect::<Vec<_>>();
        ids.sort_by_key(|id| {
            let r = &state.lane_messages[id];
            (r.seq, r.created_at)
        });
        ids.truncate(limit);
        for id in &ids {
            let row = state
                .lane_messages
                .get_mut(id)
                .expect("selected lane row missing");
            row.status = "claimed".to_owned();
            row.claimed_by = Some(claimed_by.to_owned());
            row.lease_until = Some(integer_timestamp(now + lease_seconds));
        }
        Ok(ids
            .into_iter()
            .map(|id| state.lane_messages[&id].clone())
            .collect())
    }
    async fn claim_projected_lane_messages_filtered(
        &self,
        filter: LaneMessageClaimFilter,
    ) -> StoreResult<Vec<ProjectedLaneMessage>> {
        if filter.limit == 0 {
            return Ok(vec![]);
        }
        let now = now_seconds();
        let allowed_ids = filter
            .message_ids
            .as_ref()
            .map(|ids| ids.iter().collect::<std::collections::HashSet<_>>());
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let mut ids = state
            .lane_messages
            .values()
            .filter(|row| {
                row.namespace == filter.namespace
                    && row.inbox_id == filter.inbox_id
                    && allowed_ids
                        .as_ref()
                        .is_none_or(|ids| ids.contains(&row.message_id))
                    && filter
                        .run_id
                        .as_ref()
                        .is_none_or(|value| row.run_id.as_deref() == Some(value))
                    && filter
                        .msg_type
                        .as_ref()
                        .is_none_or(|value| row.msg_type == *value)
                    && filter
                        .recipient_id
                        .as_ref()
                        .is_none_or(|value| row.recipient_id == *value)
                    && ((row.status == "pending" && row.available_at <= now)
                        || (row.status == "claimed"
                            && row
                                .lease_until
                                .as_ref()
                                .is_some_and(|value| timestamp_i64(value) < now)))
            })
            .map(|row| row.message_id.clone())
            .collect::<Vec<_>>();
        ids.sort_by_key(|id| {
            let row = &state.lane_messages[id];
            (row.seq, row.created_at)
        });
        ids.truncate(filter.limit);
        for id in &ids {
            let row = state
                .lane_messages
                .get_mut(id)
                .expect("selected lane row missing");
            row.status = "claimed".to_owned();
            row.claimed_by = Some(filter.claimed_by.clone());
            row.lease_until = Some(integer_timestamp(now + filter.lease_seconds));
        }
        Ok(ids
            .into_iter()
            .map(|id| state.lane_messages[&id].clone())
            .collect())
    }
    async fn ack_projected_lane_message(
        &self,
        message_id: &str,
        claimed_by: &str,
    ) -> StoreResult<()> {
        if let Some(row) = self
            .state
            .write()
            .expect("in-memory store lock poisoned")
            .lane_messages
            .get_mut(message_id)
            && !matches!(
                row.status.as_str(),
                "completed" | "failed" | "cancelled" | "dead-letter"
            )
            && row.claimed_by.as_deref().is_none_or(|v| {
                row.status == "claimed"
                    && v == claimed_by
                    && row
                        .lease_until
                        .as_ref()
                        .is_some_and(|until| timestamp_i64(until) >= now_seconds())
            })
        {
            row.status = "completed".to_owned();
            row.claimed_by = None;
            row.lease_until = None;
        }
        Ok(())
    }
    async fn renew_projected_lane_message_claim(
        &self,
        message_id: &str,
        claimed_by: &str,
        lease_seconds: i64,
    ) -> StoreResult<bool> {
        if lease_seconds <= 0 {
            return Err(StoreError::Backend {
                backend: "in-memory lane message".to_owned(),
                message: "lease duration must be positive".to_owned(),
            });
        }
        let now = now_seconds();
        let until = now
            .checked_add(lease_seconds)
            .ok_or_else(|| StoreError::Backend {
                backend: "in-memory lane message".to_owned(),
                message: "lease duration overflows timestamp".to_owned(),
            })?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let Some(row) = state.lane_messages.get_mut(message_id) else {
            return Ok(false);
        };
        if row.status != "claimed"
            || row.claimed_by.as_deref() != Some(claimed_by)
            || row
                .lease_until
                .as_ref()
                .is_none_or(|lease_until| timestamp_i64(lease_until) < now)
        {
            return Ok(false);
        }
        row.lease_until = Some(integer_timestamp(until));
        Ok(true)
    }
    async fn requeue_projected_lane_message(
        &self,
        message_id: &str,
        claimed_by: &str,
        error_json: Option<String>,
        delay: i64,
    ) -> StoreResult<()> {
        let now = now_seconds();
        if let Some(row) = self
            .state
            .write()
            .expect("in-memory store lock poisoned")
            .lane_messages
            .get_mut(message_id)
            && !matches!(
                row.status.as_str(),
                "completed" | "failed" | "cancelled" | "dead-letter"
            )
            && row.claimed_by.as_deref().is_none_or(|v| {
                row.status == "claimed"
                    && v == claimed_by
                    && row
                        .lease_until
                        .as_ref()
                        .is_some_and(|until| timestamp_i64(until) >= now)
            })
        {
            row.status = "pending".to_owned();
            row.claimed_by = None;
            row.lease_until = None;
            row.retry_count += 1;
            row.available_at = now + delay.max(0);
            if error_json.is_some() {
                row.error_json = error_json;
            }
        }
        Ok(())
    }
    async fn dead_letter_projected_lane_message(
        &self,
        message_id: &str,
        claimed_by: &str,
        error_json: Option<String>,
    ) -> StoreResult<()> {
        if let Some(row) = self
            .state
            .write()
            .expect("in-memory store lock poisoned")
            .lane_messages
            .get_mut(message_id)
            && !matches!(
                row.status.as_str(),
                "completed" | "failed" | "cancelled" | "dead-letter"
            )
            && row.claimed_by.as_deref().is_none_or(|v| {
                row.status == "claimed"
                    && v == claimed_by
                    && row
                        .lease_until
                        .as_ref()
                        .is_some_and(|until| timestamp_i64(until) >= now_seconds())
            })
        {
            row.status = "dead-letter".to_owned();
            row.claimed_by = None;
            row.lease_until = None;
            if error_json.is_some() {
                row.error_json = error_json;
            }
        }
        Ok(())
    }
}

impl IndexJobWriteStore for InMemoryStore {
    async fn enqueue_index_job(&self, job: NewIndexJob) -> StoreResult<String> {
        namespace(&job.namespace)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        Ok(enqueue_index_job_into_state(&mut state, job))
    }

    async fn claim_index_jobs(
        &self,
        limit: usize,
        lease_seconds: i64,
        namespace_filter: Option<&str>,
    ) -> StoreResult<Vec<IndexJob>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let now = now_seconds();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let mut ids = state
            .index_jobs
            .values()
            .filter(|row| namespace_filter.is_none_or(|value| row.namespace == value))
            .filter(|row| {
                (row.status == "PENDING"
                    && row
                        .next_run_at
                        .as_ref()
                        .is_none_or(|value| timestamp_i64(value) <= now))
                    || (row.status == "DOING"
                        && row
                            .lease_until
                            .as_ref()
                            .is_some_and(|value| timestamp_i64(value) < now))
            })
            .map(|row| row.job_id.clone())
            .collect::<Vec<_>>();
        ids.sort_by(|left, right| {
            let left = &state.index_jobs[left];
            let right = &state.index_jobs[right];
            (timestamp_i64(&left.created_at), &left.job_id)
                .cmp(&(timestamp_i64(&right.created_at), &right.job_id))
        });
        ids.truncate(limit);
        let mut claimed = Vec::with_capacity(ids.len());
        for id in ids {
            state.next_claim_token += 1;
            let token = format!("memory-claim-{}", state.next_claim_token);
            let row = state.index_jobs.get_mut(&id).expect("selected job missing");
            row.status = "DOING".to_owned();
            row.lease_until = Some(integer_timestamp(now + lease_seconds));
            row.claim_token = Some(token);
            row.updated_at = integer_timestamp(now);
            claimed.push(row.clone());
        }
        Ok(claimed)
    }

    async fn mark_index_job_done(
        &self,
        job_id: &str,
        claim_token: Option<&str>,
    ) -> StoreResult<bool> {
        let now = now_seconds();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let Some(row) = state.index_jobs.get_mut(job_id) else {
            return Ok(false);
        };
        if row.status != "DOING"
            || claim_token.is_some_and(|token| {
                row.claim_token.as_deref() != Some(token)
                    || row
                        .lease_until
                        .as_ref()
                        .is_none_or(|lease_until| timestamp_i64(lease_until) < now)
            })
        {
            return Ok(false);
        }
        row.status = "DONE".to_owned();
        row.lease_until = None;
        row.claim_token = None;
        row.updated_at = integer_timestamp(now);
        Ok(true)
    }

    async fn accept_index_job_result(
        &self,
        job_id: &str,
        claim_token: &str,
        result_json: &str,
        result_sha256: &str,
    ) -> StoreResult<AcceptedIndexJobResult> {
        let now = now_seconds();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let Some(row) = state.index_jobs.get_mut(job_id) else {
            return Ok(AcceptedIndexJobResult {
                status: "rejected".to_owned(),
                result_json: None,
                result_sha256: None,
                accepted_at: None,
            });
        };
        if let Some(existing) = row.accepted_result_json.as_ref() {
            return Ok(AcceptedIndexJobResult {
                status: "existing".to_owned(),
                result_json: Some(existing.clone()),
                result_sha256: row.accepted_result_sha256.clone(),
                accepted_at: row.accepted_at.clone(),
            });
        }
        if row.status != "DOING"
            || row.claim_token.as_deref() != Some(claim_token)
            || row
                .lease_until
                .as_ref()
                .is_some_and(|value| timestamp_i64(value) < now)
        {
            return Ok(AcceptedIndexJobResult {
                status: "rejected".to_owned(),
                result_json: None,
                result_sha256: None,
                accepted_at: None,
            });
        }
        row.accepted_result_json = Some(result_json.to_owned());
        row.accepted_result_sha256 = Some(result_sha256.to_owned());
        row.accepted_at = Some(integer_timestamp(now));
        Ok(AcceptedIndexJobResult {
            status: "accepted".to_owned(),
            result_json: Some(result_json.to_owned()),
            result_sha256: Some(result_sha256.to_owned()),
            accepted_at: row.accepted_at.clone(),
        })
    }

    async fn index_job_result(&self, job_id: &str) -> StoreResult<Option<AcceptedIndexJobResult>> {
        let state = self.state.read().expect("in-memory store lock poisoned");
        Ok(state.index_jobs.get(job_id).and_then(|row| {
            row.accepted_result_json
                .as_ref()
                .map(|result_json| AcceptedIndexJobResult {
                    status: "existing".to_owned(),
                    result_json: Some(result_json.clone()),
                    result_sha256: row.accepted_result_sha256.clone(),
                    accepted_at: row.accepted_at.clone(),
                })
        }))
    }

    async fn mark_index_job_failed(
        &self,
        job_id: &str,
        error: &str,
        final_: bool,
        claim_token: Option<&str>,
    ) -> StoreResult<()> {
        let now = now_seconds();
        if let Some(row) = self
            .state
            .write()
            .expect("in-memory store lock poisoned")
            .index_jobs
            .get_mut(job_id)
            && row.status == "DOING"
            && claim_token.is_none_or(|token| {
                row.claim_token.as_deref() == Some(token)
                    && row
                        .lease_until
                        .as_ref()
                        .is_some_and(|lease_until| timestamp_i64(lease_until) >= now)
            })
        {
            if final_ {
                row.status = "FAILED".to_owned();
            }
            row.lease_until = None;
            row.last_error = Some(error.chars().take(2000).collect());
            row.updated_at = integer_timestamp(now);
        }
        Ok(())
    }

    async fn bump_retry_and_requeue(
        &self,
        job_id: &str,
        error: &str,
        next_run_at_seconds: i64,
        claim_token: Option<&str>,
    ) -> StoreResult<()> {
        let now = now_seconds();
        if let Some(row) = self
            .state
            .write()
            .expect("in-memory store lock poisoned")
            .index_jobs
            .get_mut(job_id)
            && row.status == "DOING"
            && claim_token.is_none_or(|token| {
                row.claim_token.as_deref() == Some(token)
                    && row
                        .lease_until
                        .as_ref()
                        .is_some_and(|lease_until| timestamp_i64(lease_until) >= now)
            })
        {
            row.retry_count += 1;
            row.last_error = Some(error.chars().take(2000).collect());
            row.lease_until = None;
            row.updated_at = integer_timestamp(now);
            if row.retry_count >= row.max_retries {
                row.status = "FAILED".to_owned();
                row.next_run_at = None;
            } else {
                row.status = "PENDING".to_owned();
                row.next_run_at = Some(integer_timestamp(now + next_run_at_seconds.max(0)));
            }
        }
        Ok(())
    }

    async fn renew_index_job_lease(
        &self,
        job_id: &str,
        claim_token: &str,
        lease_seconds: i64,
    ) -> StoreResult<bool> {
        let now = now_seconds();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let Some(row) = state.index_jobs.get_mut(job_id) else {
            return Ok(false);
        };
        if row.status != "DOING"
            || row.claim_token.as_deref() != Some(claim_token)
            || row
                .lease_until
                .as_ref()
                .is_some_and(|value| timestamp_i64(value) < now)
        {
            return Ok(false);
        }
        row.lease_until = Some(integer_timestamp(now + lease_seconds));
        row.updated_at = integer_timestamp(now);
        Ok(true)
    }

    async fn requeue_index_job_at_tail(
        &self,
        job_id: &str,
        payload_json: String,
        delay_seconds: i64,
        claim_token: Option<&str>,
    ) -> StoreResult<()> {
        let now = now_seconds();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let tail = state
            .index_jobs
            .values()
            .map(|row| timestamp_i64(&row.created_at))
            .max()
            .unwrap_or(now)
            + 1;
        if let Some(row) = state.index_jobs.get_mut(job_id)
            && row.status == "DOING"
            && claim_token.is_none_or(|token| {
                row.claim_token.as_deref() == Some(token)
                    && row
                        .lease_until
                        .as_ref()
                        .is_some_and(|lease_until| timestamp_i64(lease_until) >= now)
            })
        {
            row.status = "PENDING".to_owned();
            row.lease_until = None;
            row.claim_token = None;
            row.next_run_at = Some(integer_timestamp(now + delay_seconds.max(0)));
            row.payload_json = Some(payload_json);
            row.created_at = integer_timestamp(tail);
            row.updated_at = integer_timestamp(now);
        }
        Ok(())
    }
}
