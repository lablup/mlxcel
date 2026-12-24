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

//! A result reaches only a request of the router that asked (#4428): the real
//! decode role loop and the real router demux over TCP, beside another member of
//! the cluster that hands off to the same decode node.

use std::sync::Arc;
use std::time::Duration;

use mlxcel_core::generate::SamplingConfig;
use tokio_util::sync::CancellationToken;

use super::role_parts_tests::{Prefilled, native};
use super::role_shutdown::RoleShutdown;
use super::role_shutdown_tests::{LONG_DRAIN, prefilled, run};
use super::{ServingCoordinator, disaggregated_role_transport_config, native_handoff};
use crate::distributed::cluster_auth::{ClusterAuth, ClusterSecret};
use crate::distributed::disaggregated::handoff_impl::send_handoff_payload;
use crate::distributed::disaggregated::nixl::Policy;
use crate::distributed::disaggregated::serving::ServingMode;
use crate::distributed::disaggregated::serving_protocol::{
    DecodeMetaFrame, RouterEpoch, sampling_to_serializable,
};
use crate::distributed::tcp_transport::TcpTransport;
use crate::distributed::test_log::Log;
use crate::distributed::transport::Transport;
use crate::server::batch::scheduler::cycle_llama_scheduler_for_tests;
use crate::server::router_front::{RouterState, spawn_result_demux};
use crate::server::{ChatTemplateProcessor, ServerConfig};
use crate::tokenizer::MlxcelTokenizer;

const FRAME: usize = 64 << 20;
const REQUEST: u64 = 42;

async fn hand_off(
    from: &TcpTransport,
    decode: &str,
    meta: &DecodeMetaFrame,
    (kv, feedback): &Prefilled,
    ticketed: bool,
) {
    if !ticketed {
        from.send(decode, meta.encode().unwrap()).await.unwrap();
        return send_handoff_payload(from, decode, kv).await.unwrap();
    }
    let transfer = native_handoff::Transfer {
        request: native_handoff::Request::of(meta),
        layout: native(FRAME).layout,
        prompt: 4,
        metadata: meta,
        feedback: *feedback,
        bytes: kv.clone().into(),
        max_frame: FRAME,
    };
    let sent = transfer
        .send(from, decode, &mut Default::default(), Policy::Tcp)
        .await;
    sent.expect("the handoff is imported");
}

/// Another holder of the cluster secret names this router, and a request that it
/// waits for, in a handoff to one of its decode nodes. The node serves it, and
/// the router takes only the stream of its own request.
#[test]
fn a_handoff_of_another_member_does_not_reach_the_stream_of_a_router() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut scheduler = cycle_llama_scheduler_for_tests();
    let kv = prefilled(&mut scheduler);
    for ticketed in [true, false] {
        let (log, _collecting) = Log::collect();
        run(async {
            let auth = Arc::new(ClusterAuth::new(&ClusterSecret::random()));
            let bind = async || {
                let any = "127.0.0.1:0".parse().unwrap();
                let config = disaggregated_role_transport_config(any, Arc::clone(&auth));
                TcpTransport::bind(config).await.unwrap()
            };
            let (prefill, attacker) = (bind().await, bind().await);
            let transport = bind().await;
            let decode_addr = transport.local_addr().unwrap();
            let mut decode =
                ServingCoordinator::new(ServingMode::DecodeOnly, Box::new(transport), "");
            decode.native = ticketed.then(|| native(FRAME));

            let transport = Arc::new(bind().await);
            let reply_to = transport.local_addr().unwrap();
            let config = ServerConfig {
                prefill_peers: vec![prefill.local_addr().unwrap().parse().unwrap()],
                decode_peers: vec![decode_addr.parse().unwrap()],
                ..ServerConfig::default()
            };
            let router = RouterState::build(
                Arc::new(config),
                transport,
                reply_to.clone(),
                Arc::new(ChatTemplateProcessor::with_template(String::new())),
                Arc::new(MlxcelTokenizer::stub()),
                "router-test-model".into(),
            );
            let router = Arc::new(router.unwrap());
            let (tx, mut results) = tokio::sync::mpsc::unbounded_channel();
            router.pending.lock().unwrap().insert(REQUEST, tx);
            spawn_result_demux(Arc::clone(&router));

            let meta = |router_epoch, max_tokens| DecodeMetaFrame {
                router_epoch,
                request_id: REQUEST,
                max_tokens,
                sampling: sampling_to_serializable(&SamplingConfig::greedy()),
                reply_to: reply_to.clone(),
            };
            let shutdown = RoleShutdown {
                stop: CancellationToken::new(),
                drain: LONG_DRAIN,
            };
            let peers = async {
                let forged = meta(RouterEpoch::random(), 4);
                hand_off(&attacker, &decode_addr, &forged, &kv, ticketed).await;
                // The node served it, and its result reached the router.
                let dropped = "it does not name this router process";
                while !log.text().contains(dropped) {
                    assert!(results.try_recv().is_err(), "a foreign result got through");
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                let own = meta(router.epoch, 8);
                hand_off(&prefill, &decode_addr, &own, &kv, ticketed).await;
                let mut tokens = 0;
                loop {
                    let result = results.recv().await.unwrap();
                    assert_eq!((result.router_epoch, result.error), (router.epoch, None));
                    if result.done {
                        assert_eq!(result.generated_tokens, Some(7));
                        break;
                    }
                    assert_eq!(result.start_sequence, tokens + 1);
                    tokens += result.tokens.len() as u64;
                }
                assert_eq!(tokens, 7);
                assert!(results.try_recv().is_err());
                shutdown.stop.cancel();
            };
            let (status, ()) = tokio::join!(
                decode.run_decode_role_networked(&mut scheduler, &shutdown),
                peers
            );
            status.expect("a requested stop is not an error");
        });
    }
}
