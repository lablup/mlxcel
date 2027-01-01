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

//! Authenticated loopback stages with a reply barrier. Serial dispatch
//! cannot cross the barrier, regardless of machine or network speed.
//! Timing tests use the same scripts on a mock transport and paused clock.

use super::super::activation_transfer::{ActivationMessage, StageLifecycleState};
use super::*;
use crate::distributed::cluster_auth::ClusterSecret;
use crate::distributed::mock_transport::{MockRouter, MockTransport, MockTransportConfig};
use crate::distributed::tensor_protocol::TensorDtype;
use crate::distributed::{TcpTransport, TcpTransportConfig};
use mlxcel_core::autotune::precision::InferencePhase;

#[derive(Clone, Copy)]
enum Reply {
    Reverse,
    Error,
    DropFirst,
    // Only the middle row completes. Stage 1 also drops teardown ACKs.
    OnlySecond,
    UnequalWidths,
}

#[derive(Debug, PartialEq, Eq)]
enum Teardown {
    Cancel(String),
    Release(String),
}
use Teardown::{Cancel, Release};

#[derive(Default)]
struct Trace {
    inputs: Vec<(String, i32)>,
    teardown: Vec<Teardown>,
    unacked_at: Vec<tokio::time::Instant>,
    probes: usize,
}

struct Pair {
    runtime: RemotePipelineRuntime,
    stages: [Arc<Mutex<Trace>>; 2],
    _workers: Option<tokio::runtime::Runtime>,
}

async fn respond(endpoint: &dyn Transport, to: &str, reply: RemoteStageResponse) {
    endpoint
        .send(
            to,
            TransportMessage::Control {
                operation: PIPELINE_STAGE_RESPONSE_OPERATION.to_owned(),
                payload: serde_json::to_vec(&reply).unwrap().into(),
            },
        )
        .await
        .unwrap();
}

async fn stage(
    source: Arc<dyn Transport>,
    last: Arc<dyn Transport>,
    stage_index: u32,
    mode: Reply,
    trace: Arc<Mutex<Trace>>,
) {
    let mut count = 0;
    let mut held = None;
    while let Ok((from, msg)) = source.recv().await {
        let TransportMessage::Control { payload, .. } = msg else {
            continue;
        };
        let request: RemoteStageRequest = serde_json::from_slice(&payload).unwrap();
        let nonce = request.nonce;
        if let RemoteStageCommand::RunEntry {
            request_id,
            micro_batch_id,
            input_ids,
            ..
        } = request.command
        {
            assert_eq!(stage_index, 0);
            let tensor = ActivationMessage::deserialize_activation(&input_ids).unwrap();
            assert_eq!(tensor.shape, [1, 1]);
            assert_eq!(tensor.dtype, TensorDtype::Int32);
            let token = i32::from_le_bytes(tensor.data.try_into().unwrap());
            trace
                .lock()
                .unwrap()
                .inputs
                .push((request_id.clone(), token));
            count += 1;
            let width = if count == 1 && matches!(mode, Reply::UnequalWidths) {
                2
            } else {
                1
            };
            let result = |value: f32| RemoteStageResponse::RunResult {
                stage_index: 1,
                nonce,
                request_id: request_id.clone(),
                micro_batch_id,
                logits: ActivationMessage::serialize_activation(
                    TensorDtype::Float32,
                    &[1, 1, width],
                    &value.to_le_bytes().repeat(width as usize),
                )
                .unwrap(),
            };
            if matches!(mode, Reply::OnlySecond) {
                if count == 2 {
                    respond(last.as_ref(), &from, result(token as f32)).await;
                }
                continue;
            }
            if count == 1 {
                held = Some(result(token as f32));
                continue;
            }
            if matches!(mode, Reply::DropFirst) && count <= 3 {
                // On the paused clock, rows 2 and 3 complete at 400 and
                // 800 ms, leaving only 200 ms of the first row's wait.
                tokio::time::sleep(Duration::from_millis(400)).await;
            }
            if count == 2 {
                // Wrong source and wrong micro-batch must not complete row 2.
                respond(source.as_ref(), &from, result(99.0)).await;
                let mut stale = result(98.0);
                if let RemoteStageResponse::RunResult { micro_batch_id, .. } = &mut stale {
                    *micro_batch_id += 1;
                }
                respond(last.as_ref(), &from, stale).await;
                let mut wrong_id = result(97.0);
                if let RemoteStageResponse::RunResult { request_id, .. } = &mut wrong_id {
                    request_id.push_str("-other");
                }
                respond(last.as_ref(), &from, wrong_id).await;
                if matches!(mode, Reply::Error) {
                    respond(
                        last.as_ref(),
                        &from,
                        RemoteStageResponse::Error {
                            stage_index: 1,
                            nonce,
                            request_id: Some(request_id.clone()),
                            message: "stage refused row".into(),
                            state: None,
                        },
                    )
                    .await;
                } else {
                    respond(last.as_ref(), &from, result(token as f32)).await;
                }
                if !matches!(mode, Reply::DropFirst) {
                    // For an error this is a late reply during cleanup.
                    respond(last.as_ref(), &from, held.take().unwrap()).await;
                }
            } else {
                respond(last.as_ref(), &from, result(token as f32)).await;
            }
        } else {
            let state = StageLifecycleState::default().snapshot();
            let mut response = RemoteStageResponse::Ack {
                stage_index,
                nonce,
                state,
            };
            let teardown = match request.command {
                RemoteStageCommand::ReleaseSequence { request_id } => Some(Release(request_id)),
                RemoteStageCommand::CancelRequest { request_id } => Some(Cancel(request_id)),
                RemoteStageCommand::ProbeState => {
                    trace.lock().unwrap().probes += 1;
                    response = RemoteStageResponse::State {
                        stage_index,
                        nonce,
                        state: StageLifecycleState::default().snapshot(),
                    };
                    None
                }
                _ => None,
            };
            if let Some(event) = teardown {
                let mut trace = trace.lock().unwrap();
                trace.teardown.push(event);
                if stage_index == 1 && matches!(mode, Reply::OnlySecond) {
                    trace.unacked_at.push(tokio::time::Instant::now());
                    continue;
                }
            }
            respond(source.as_ref(), &from, response).await;
        }
    }
}

fn pair(mode: Reply, mock: Option<&MockRouter>) -> Pair {
    let auth = Arc::new(ClusterAuth::new(&ClusterSecret::random()));
    // Mock stages share the coordinator's clock. The TCP stages need their
    // own runtime, since the coordinator runs only during an exchange.
    let workers = if mock.is_some() {
        tokio::runtime::Builder::new_current_thread()
            .start_paused(true)
            .enable_all()
            .build()
            .unwrap()
    } else {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap()
    };
    let endpoint = |port: u16| -> Arc<dyn Transport> {
        if let Some(router) = mock {
            Arc::new(workers.block_on(MockTransport::new(
                format!("127.0.0.1:{port}"),
                router.clone(),
                MockTransportConfig::default(),
            )))
        } else {
            Arc::new(
                workers
                    .block_on(TcpTransport::bind(TcpTransportConfig {
                        bind_address: "127.0.0.1:0".into(),
                        auth: Some(Arc::clone(&auth)),
                        ..Default::default()
                    }))
                    .unwrap(),
            )
        }
    };
    let entry = endpoint(1);
    let last = endpoint(2);
    let stage_peers = vec![entry.local_addr().unwrap(), last.local_addr().unwrap()];
    let stages = [Arc::default(), Arc::default()];
    for (index, source) in [entry, Arc::clone(&last)].into_iter().enumerate() {
        workers.spawn(stage(
            source,
            Arc::clone(&last),
            index as u32,
            mode,
            Arc::clone(&stages[index]),
        ));
    }
    let coordinator = mock.map(|_| endpoint(3));
    let config = RemotePipelineRuntimeConfig {
        stage_peers,
        transport_backend: TransportBackend::Tcp,
        bind_address: "127.0.0.1:0".into(),
        auth,
        vocab_size: (!matches!(mode, Reply::UnequalWidths)).then_some(1),
        stage_timeout: Duration::from_secs(1),
    };
    let (runtime, workers) = match coordinator {
        Some(transport) => (
            RemotePipelineRuntime::with_io_runtime(config, transport, workers).unwrap(),
            None,
        ),
        None => (RemotePipelineRuntime::new(config).unwrap(), Some(workers)),
    };
    Pair {
        runtime,
        stages,
        _workers: workers,
    }
}

fn clock(runtime: &RemotePipelineRuntime) -> tokio::time::Instant {
    runtime
        .io_runtime
        .lock()
        .unwrap()
        .block_on(async { tokio::time::Instant::now() })
}

#[test]
fn decode_crosses_reply_barrier_and_restores_row_order() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    check_decode_batch(2, None);
    check_decode_batch(3, None);
}

#[test]
fn a_slow_refill_does_not_starve_an_earlier_reply() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    check_decode_batch(3, Some(&MockRouter::new()));
}

fn check_decode_batch(batch: usize, mock: Option<&MockRouter>) {
    let pair = pair(Reply::Reverse, mock);
    let runtime = &pair.runtime;
    let ids = &[5, 8, 2].map(SequenceId::from_raw)[..batch];
    for &id in ids {
        runtime.prepare_sequence_state(id).unwrap();
    }
    if let Some(router) = mock {
        // Replies 2 and 1 arrive at 1200ms. Row 1 expires at 1600ms
        // if the receiver waits for send 3 to finish at 1800ms.
        router.slow_sends(
            &runtime.stage_peers[0].addr,
            Duration::from_millis(600),
            true,
        );
    }
    let shape = [batch as i32, 1];
    assert!(!runtime.can_overlap_decode(ids, &shape));
    let _phase = mlxcel_core::fp4_runtime::enter(InferencePhase::Decode);
    assert!(!runtime.can_overlap_decode(&ids[..1], &[1, 1]));
    assert!(!runtime.can_overlap_decode(&[ids[0], ids[0]], &[2, 1]));
    assert!(!runtime.can_overlap_decode(ids, &[batch as i32, 2]));
    {
        let _prefill = mlxcel_core::fp4_runtime::enter(InferencePhase::Prefill);
        assert!(!runtime.can_overlap_decode(ids, &shape));
    }
    let tokens = &[4, 5, 6][..batch];
    let input = mlxcel_core::from_slice_i32(tokens, &shape);
    let logits = runtime.forward_batched(ids, &input).unwrap();
    assert_eq!(mlxcel_core::array_shape(&logits), [batch as i32, 1, 1]);
    assert_eq!(
        mlxcel_core::utils::array_to_vec_f32(&logits),
        [4., 5., 6.][..batch]
    );
    let expected = ids
        .iter()
        .copied()
        .zip(tokens.iter().copied())
        .map(|(id, token)| {
            (
                runtime.request_id_for(id).unwrap().as_str().to_owned(),
                token,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(pair.stages[0].lock().unwrap().inputs, expected);
    let one = mlxcel_core::from_slice_i32(&[7], &[1, 1]);
    let logits = runtime.forward_batched(&ids[..1], &one).unwrap();
    assert_eq!(mlxcel_core::utils::array_to_vec_f32(&logits), [7.]);
    for &id in ids {
        runtime.release_sequence_state_by_id(id);
    }
}

#[test]
fn unavailable_stage_refuses_first_row_before_looking_up_the_next() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _phase = mlxcel_core::fp4_runtime::enter(InferencePhase::Decode);
    let mut pair = pair(Reply::Reverse, Some(&MockRouter::new()));
    let runtime = &mut pair.runtime;
    let ids = [4, 7].map(SequenceId::from_raw);
    // The missing second mapping would mask an outage if checked first.
    runtime.prepare_sequence_state(ids[0]).unwrap();
    let name = runtime.request_id_for(ids[0]).unwrap().as_str().to_owned();
    runtime.probe_interval = Duration::from_secs(60);
    {
        let mut gate = runtime.availability.lock().unwrap();
        let now = Instant::now();
        gate.mark_unavailable(None, now);
        assert!(matches!(
            gate.decide(now, runtime.probe_interval),
            GateDecision::Probe { .. }
        ));
    }
    let input = mlxcel_core::from_slice_i32(&[4, 5], &[2, 1]);
    let err = runtime
        .forward_batched(&ids, &input)
        .err()
        .expect("open gate");
    assert!(err.is::<super::super::stage_availability::PipelineUnavailable>());
    assert!(runtime.request_id_for(ids[0]).is_err());
    runtime.release_sequence_state_by_id(ids[0]);
    let expected = [Cancel(name.clone()), Release(name)];
    for stage in &pair.stages {
        let trace = stage.lock().unwrap();
        assert!(trace.inputs.is_empty());
        assert_eq!(trace.teardown, expected);
    }
}

#[test]
fn failed_window_cancels_only_unresolved_rows_and_only_timeout_opens_gate() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _phase = mlxcel_core::fp4_runtime::enter(InferencePhase::Decode);
    for mode in [Reply::Error, Reply::DropFirst] {
        let timeout = matches!(mode, Reply::DropFirst);
        let mock = timeout.then(MockRouter::new);
        let pair = pair(mode, mock.as_ref());
        let runtime = &pair.runtime;
        let ids = [4, 7, 8].map(SequenceId::from_raw);
        for id in ids {
            runtime.prepare_sequence_state(id).unwrap();
        }
        let names = ids.map(|id| runtime.request_id_for(id).unwrap().as_str().to_owned());
        let input = mlxcel_core::from_slice_i32(&[4, 5, 6], &[3, 1]);
        let start = clock(runtime);
        let err = runtime
            .forward_batched(&ids, &input)
            .err()
            .expect("failed batch");
        if timeout {
            // A fresh deadline on either completion would expire at
            // 1400/1800ms instead. Allow Tokio's timer-wheel rounding.
            let elapsed = clock(runtime) - start;
            assert!((1000..=1010).contains(&elapsed.as_millis()), "{elapsed:?}");
        }
        assert!(
            err.to_string().contains(if timeout {
                "timed out"
            } else {
                "stage refused row"
            }),
            "{err:#}"
        );
        // An error in row 2 must prevent dispatching row 3. A dropped
        // reply instead leaves room for row 3 when row 2 completes.
        let unresolved = if timeout { 1 } else { 2 };
        assert_eq!(
            pair.stages[0].lock().unwrap().inputs.len(),
            if timeout { 3 } else { 2 }
        );
        let mut expected = Vec::new();
        for (row, (id, name)) in ids.into_iter().zip(names).enumerate() {
            assert_eq!(runtime.request_id_for(id).is_err(), row < unresolved);
            if row < unresolved {
                expected.push(Cancel(name.clone()));
            }
            expected.push(Release(name));
            // Same close the scheduler runs on every row after a failed step.
            runtime.release_sequence_state_by_id(id);
        }
        for stage in &pair.stages {
            assert_eq!(stage.lock().unwrap().teardown, expected);
        }
        let next = SequenceId::from_raw(9);
        runtime.prepare_sequence_state(next).unwrap();
        for stage in &pair.stages {
            assert_eq!(stage.lock().unwrap().probes, usize::from(timeout));
        }
        let one = mlxcel_core::from_slice_i32(&[7], &[1, 1]);
        let logits = runtime.forward_sequence(next, &one, None).unwrap();
        assert_eq!(mlxcel_core::utils::array_to_vec_f32(&logits), [7.]);
        runtime.release_sequence_state_by_id(next);
    }
}

#[test]
fn noncontiguous_pending_rows_share_the_teardown_ack_wait() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _phase = mlxcel_core::fp4_runtime::enter(InferencePhase::Decode);
    let mut pair = pair(Reply::OnlySecond, Some(&MockRouter::new()));
    let runtime = &mut pair.runtime;
    runtime.teardown_ack_timeout = Duration::from_millis(100);
    let ids = [4, 7, 8].map(SequenceId::from_raw);
    for id in ids {
        runtime.prepare_sequence_state(id).unwrap();
    }
    let [first, middle, last] =
        ids.map(|id| runtime.request_id_for(id).unwrap().as_str().to_owned());
    let input = mlxcel_core::from_slice_i32(&[4, 5, 6], &[3, 1]);
    let start = clock(runtime);
    let err = runtime
        .forward_batched(&ids, &input)
        .err()
        .expect("lost replies");
    let end = clock(runtime);
    assert_eq!(
        err.downcast_ref::<StageUnreachable>().unwrap().cause,
        StageUnreachableCause::Timeout(runtime.stage_timeout)
    );
    assert_eq!(
        pair.stages[0].lock().unwrap().inputs,
        [(first.clone(), 4), (middle.clone(), 5), (last.clone(), 6)]
    );

    // After the 1 s run deadline, stage 1 costs four 50 ms waits. Include
    // the return time to check the final release and allow timer rounding.
    let unacked = pair.stages[1].lock().unwrap().unacked_at.clone();
    assert_eq!(unacked.len(), 4);
    for (at, ms) in unacked
        .into_iter()
        .chain([end])
        .zip([1000, 1050, 1100, 1150, 1200])
    {
        let elapsed = at - start;
        assert!(
            (ms..=ms + 10).contains(&elapsed.as_millis()),
            "expected {ms} ms, got {elapsed:?}"
        );
    }

    assert!(runtime.request_id_for(ids[0]).is_err());
    assert_eq!(runtime.request_id_for(ids[1]).unwrap().as_str(), middle);
    assert!(runtime.request_id_for(ids[2]).is_err());
    let expected = [
        Cancel(first.clone()),
        Release(first),
        Cancel(last.clone()),
        Release(last),
        Release(middle),
    ];
    for stage in &pair.stages {
        assert_eq!(stage.lock().unwrap().teardown, expected[..4]);
    }
    // The scheduler closes every row. Only the completed row still owns state.
    for id in ids {
        runtime.release_sequence_state_by_id(id);
        assert!(runtime.request_id_for(id).is_err());
    }
    // Its release waits the full 100 ms for the missing stage 1 ACK.
    let total = clock(runtime) - start;
    assert!((1300..=1310).contains(&total.as_millis()), "{total:?}");
    for stage in &pair.stages {
        assert_eq!(stage.lock().unwrap().teardown, expected);
    }
}

#[test]
fn reversed_rows_must_agree_on_width_even_without_a_configured_vocabulary() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _phase = mlxcel_core::fp4_runtime::enter(InferencePhase::Decode);
    let pair = pair(Reply::UnequalWidths, Some(&MockRouter::new()));
    let runtime = &pair.runtime;
    let ids = [4, 7].map(SequenceId::from_raw);
    for id in ids {
        runtime.prepare_sequence_state(id).unwrap();
    }
    let input = mlxcel_core::from_slice_i32(&[4, 5], &[2, 1]);
    let err = runtime
        .forward_batched(&ids, &input)
        .err()
        .expect("inconsistent logits");
    // Row 1 established width one. Row 0 arrives last, with width two.
    assert_eq!(
        err.to_string(),
        "remote stage returned inconsistent logits shapes for row 0"
    );
    assert!(runtime.request_id_for(ids[0]).is_err());
    assert!(runtime.request_id_for(ids[1]).is_ok());
    for id in ids {
        runtime.release_sequence_state_by_id(id);
    }
}

#[test]
fn expired_row_does_not_poll_even_an_immediately_ready_send() {
    let router = MockRouter::new();
    let mut pair = pair(Reply::Reverse, Some(&router));
    let runtime = &mut pair.runtime;
    // Count completed sends at the sender, not probes observed by a worker
    // that might not have had a chance to receive the frame yet.
    let sender = Arc::new(
        runtime
            .io_runtime
            .lock()
            .unwrap()
            .block_on(MockTransport::new(
                "127.0.0.1:4".into(),
                router,
                MockTransportConfig::default(),
            )),
    );
    runtime.transport = sender.clone();
    let peer = &runtime.stage_peers[0];
    let expired = ExchangeMatch {
        peer,
        result_peer: peer,
        error_peers: &runtime.stage_peers,
        nonce: 1,
        run: None,
        row: 0,
        deadline: Some(clock(runtime)),
    };
    let mut pending = vec![expired];
    let mut rows = Vec::new();
    let result = runtime
        .io_runtime
        .lock()
        .unwrap()
        .block_on(runtime.send_window_row(
            &mut pending,
            &mut rows,
            1,
            RemoteStageCommand::ProbeState,
        ));
    assert!(result.unwrap_err().is::<StageUnreachable>());
    assert_eq!(pending.len(), 1);
    assert_eq!(sender.sent_count(), 0);
}

#[test]
fn failed_send_preserves_cleanup_even_when_reconnect_exceeds_ack_wait() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _phase = mlxcel_core::fp4_runtime::enter(InferencePhase::Decode);
    let router = MockRouter::new();
    let mut pair = pair(Reply::Reverse, Some(&router));
    let runtime = &mut pair.runtime;
    let ids = [1, 2].map(SequenceId::from_raw);
    for id in ids {
        runtime.prepare_sequence_state(id).unwrap();
    }
    let failed = runtime.request_id_for(ids[0]).unwrap().as_str().to_owned();
    // Stage 0 stops accepting sends. Stage 1 can still free the KV, but
    // only after a reconnect longer than even the unsplit ACK wait.
    runtime
        .io_runtime
        .lock()
        .unwrap()
        .block_on(router.partition_node(&runtime.stage_peers[0].addr));
    router.slow_sends(&runtime.stage_peers[1].addr, Duration::from_secs(4), true);
    runtime.teardown_ack_timeout = Duration::from_millis(50);
    let input = mlxcel_core::from_slice_i32(&[4, 5], &[2, 1]);
    let err = runtime
        .forward_batched(&ids, &input)
        .err()
        .expect("send failure");
    assert!(matches!(
        err.downcast_ref::<StageUnreachable>().unwrap().cause,
        StageUnreachableCause::SendFailed(_)
    ));
    assert_eq!(
        runtime.availability.lock().unwrap().failed_peer(),
        Some(runtime.stage_peers[0].addr.as_str())
    );
    assert!(runtime.request_id_for(ids[0]).is_err());
    assert!(runtime.request_id_for(ids[1]).is_ok());
    let trace = pair.stages[1].lock().unwrap();
    assert_eq!(trace.teardown, [Cancel(failed.clone()), Release(failed)]);
}
