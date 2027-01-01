// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Keep the entry stage busy while the final stage finishes another sequence.
//! There is still only one receiver, and every row retains its own wire identity,
//! reply deadline and position in the batch. No stage or protocol changes.
//!
//! Used by: RemotePipelineRuntime in runtime.rs.

use std::collections::HashSet;

use mlxcel_core::autotune::precision::InferencePhase;

use super::*;

impl ExchangeMatch<'_> {
    fn expired(&self, timeout: Duration) -> StageUnreachable {
        StageUnreachable {
            peer: self.peer.addr.clone(),
            cause: StageUnreachableCause::Timeout(timeout),
        }
    }

    // Tokio polls the inner future first even when a timer has expired.
    fn live_deadline(&self, timeout: Duration) -> Result<tokio::time::Instant> {
        let deadline = self.deadline.expect("oldest row has finished sending");
        if tokio::time::Instant::now() >= deadline {
            return Err(self.expired(timeout).into());
        }
        Ok(deadline)
    }
}

impl RemotePipelineRuntime {
    /// Used by: both ordinary exchanges and the two-row decode window.
    pub(super) fn prepare_exchange<'a>(
        &'a self,
        peer: &'a StagePeer,
        request: RemoteStageCommand,
        row: usize,
    ) -> Result<(ExchangeMatch<'a>, TransportMessage)> {
        let reply_addr = self.transport.local_addr()?;
        let nonce = self.auth.random_u64();
        let run_key = match &request {
            RemoteStageCommand::RunEntry {
                request_id,
                micro_batch_id,
                ..
            } => Some((request_id.clone(), *micro_batch_id)),
            _ => None,
        };
        let result_peer = if run_key.is_some() {
            self.stage_peers
                .last()
                .expect("the runtime refuses an empty stage peer set")
        } else {
            peer
        };
        let error_peers: &[StagePeer] = if run_key.is_some() {
            &self.stage_peers[..]
        } else {
            std::slice::from_ref(peer)
        };
        let payload = serde_json::to_vec(&RemoteStageRequest {
            reply_addr,
            nonce,
            command: request,
        })?;
        let frame = TransportMessage::Control {
            operation: PIPELINE_STAGE_COMMAND_OPERATION.to_string(),
            payload: payload.into(),
        };
        let matcher = ExchangeMatch {
            peer,
            result_peer,
            error_peers,
            nonce,
            run: run_key,
            row,
            deadline: None,
        };
        Ok((matcher, frame))
    }

    /// Used by: both ordinary exchanges and the two-row decode window.
    pub(super) async fn send_exchange(
        &self,
        peer: &StagePeer,
        frame: TransportMessage,
        timeout: Duration,
    ) -> Result<tokio::time::Instant> {
        self.transport
            .send(&peer.addr, frame)
            .await
            .map_err(|err| StageUnreachable {
                peer: peer.addr.clone(),
                cause: StageUnreachableCause::SendFailed(format!("{err:#}")),
            })?;
        Ok(tokio::time::Instant::now() + timeout)
    }

    /// Wait only as long as the oldest outstanding command allows. A reply to
    /// the other command, or an unrelated frame, never restarts that timer.
    ///
    /// Used by: both ordinary exchanges and the two-row decode window.
    pub(super) async fn receive_exchange(
        &self,
        pending: &[ExchangeMatch<'_>],
        timeout: Duration,
    ) -> Result<(usize, RemoteStageResponse)> {
        let mut dropped = 0;
        loop {
            // A closed channel is a coordinator failure, not a silent peer.
            let deadline = pending[0].live_deadline(timeout)?;
            let (from, msg) = tokio::time::timeout_at(deadline, self.transport.recv())
                .await
                .map_err(|_| pending[0].expired(timeout))??;
            let TransportMessage::Control { operation, payload } = msg else {
                continue;
            };
            if operation != PIPELINE_STAGE_RESPONSE_OPERATION {
                continue;
            }
            let response = match serde_json::from_slice::<RemoteStageResponse>(&payload) {
                Ok(response) => response,
                Err(err) => {
                    Self::note_dropped(&mut dropped, &from, &malformed_reply_reason(&err));
                    continue;
                }
            };
            let mut reason = "nonce does not match this exchange";
            for (slot, matcher) in pending.iter().enumerate() {
                if matcher.nonce != response.nonce() {
                    continue;
                }
                match matcher.reject_reason(&from, &response) {
                    None => return Ok((slot, response)),
                    Some(why) => reason = why,
                }
            }
            Self::note_dropped(&mut dropped, &from, reason);
        }
    }

    pub(super) fn can_overlap_decode(&self, ids: &[SequenceId], shape: &[i32]) -> bool {
        // Engine::forward marks decode. A one-token prefill cohort has the
        // same shape; an unmarked call is not proof of decode either.
        self.stage_peers.len() > 1
            && ids.len() > 1
            && shape == [ids.len() as i32, 1]
            && mlxcel_core::fp4_runtime::phase() == InferencePhase::Decode
            && ids.iter().collect::<HashSet<_>>().len() == ids.len()
    }

    fn finish_row(
        &self,
        pending: &mut Vec<ExchangeMatch<'_>>,
        rows: &mut Vec<(usize, UniquePtr<MlxArray>)>,
        (slot, reply): (usize, RemoteStageResponse),
    ) -> Result<()> {
        let logits = self.forward_logits(reply, 1)?;
        // With no configured vocabulary, individually valid logits can
        // still disagree. MLX cannot concatenate those safely.
        if let Some((_, first)) = rows.first()
            && mlxcel_core::array_shape(first) != mlxcel_core::array_shape(&logits)
        {
            bail!(
                "remote stage returned inconsistent logits shapes for row {}",
                pending[slot].row
            );
        }
        rows.push((pending.remove(slot).row, logits));
        Ok(())
    }

    pub(super) async fn send_window_row<'a>(
        &'a self,
        pending: &mut Vec<ExchangeMatch<'a>>,
        rows: &mut Vec<(usize, UniquePtr<MlxArray>)>,
        row: usize,
        command: RemoteStageCommand,
    ) -> Result<()> {
        let peer = &self.stage_peers[0];
        let (next, frame) = self.prepare_exchange(peer, command, row)?;
        if let Some(first) = pending.first() {
            first.live_deadline(self.stage_timeout)?;
        }
        // Register before polling: a failed write may have reached the peer,
        // and even its reply can arrive before the socket returns to the pool.
        pending.push(next);
        let send = self.send_exchange(peer, frame, self.stage_timeout);
        tokio::pin!(send);
        let deadline = loop {
            if pending.first().is_none_or(|old| old.row == row) {
                break send.await?;
            }
            // Keep one send alive while draining replies. TCP InboundQueue
            // and the mock channel take no frame when recv is cancelled.
            tokio::select! {
                biased;
                sent = &mut send => break sent?,
                reply = self.receive_exchange(pending, self.stage_timeout) => {
                    self.finish_row(pending, rows, reply?)?;
                }
            }
        };
        if let Some(next) = pending.last_mut().filter(|next| next.row == row) {
            next.deadline = Some(deadline);
        }
        Ok(())
    }

    /// Used by: batched single-token decode for independent remote sequences.
    pub(super) fn forward_window(
        &self,
        ids: &[SequenceId],
        input: &MlxArray,
    ) -> Result<UniquePtr<MlxArray>> {
        let peer = &self.stage_peers[0];
        // Prepare every input before advancing any stage's KV state.
        let mut requests = Vec::with_capacity(ids.len());
        let mut commands = Vec::with_capacity(ids.len());
        for (row, &id) in ids.iter().enumerate() {
            let request = self.request_id_for(id)?;
            // As in forward_sequence_at, refuse a known outage before
            // materializing any input or looking up another sequence.
            if row == 0 {
                self.ensure_stages_available()
                    .inspect_err(|_| self.fail_sequence(id, &request))?;
            }
            let token = slice(input, &[row as i32, 0], &[row as i32 + 1, 1]);
            commands.push(RemoteStageCommand::RunEntry {
                request_id: request.as_str().to_owned(),
                micro_batch_id: 0,
                input_ids: serialize_mlx_array(&token)?,
                attention_mask: None,
                last_pos: None,
            });
            requests.push(request);
        }
        let mut pending: Vec<ExchangeMatch<'_>> = Vec::with_capacity(2);
        let result = self
            .io_runtime
            .lock()
            .expect("remote pipeline runtime poisoned")
            .block_on(async {
                let mut rows: Vec<(usize, UniquePtr<MlxArray>)> = Vec::with_capacity(ids.len());
                for (row, command) in commands.into_iter().enumerate() {
                    if pending.len() == 2 {
                        let reply = self.receive_exchange(&pending, self.stage_timeout).await?;
                        self.finish_row(&mut pending, &mut rows, reply)?;
                    }
                    self.send_window_row(&mut pending, &mut rows, row, command)
                        .await?;
                }
                while !pending.is_empty() {
                    let reply = self.receive_exchange(&pending, self.stage_timeout).await?;
                    self.finish_row(&mut pending, &mut rows, reply)?;
                }
                rows.sort_unstable_by_key(|(row, _)| *row);
                let refs: Vec<_> = rows
                    .iter()
                    .map(|(_, logits)| logits.as_ref().unwrap())
                    .collect();
                Ok(mlxcel_core::concatenate_many(&refs, 0))
            });
        // The scheduler finishes every row with an error and closes it
        // without donating KV (#2727). Completed and unsent rows take that
        // ordinary release path. Cancel only rows whose outcome is uncertain,
        // outside the I/O lock. Share one sequence's ACK wait between them;
        // each teardown still gets a full transport send, including retries.
        if let Err(err) = &result {
            self.record_exchange_failure(peer, true, err);
            let ack_wait = self.teardown_ack_timeout / (pending.len().max(1) as u32);
            for row in pending.iter().map(|entry| entry.row) {
                self.fail_sequence_with_budget(ids[row], &requests[row], ack_wait);
            }
        }
        result
    }
}
