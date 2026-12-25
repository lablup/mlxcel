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

//! Unit tests for the model-free [`ServingCoordinator`] skeleton: serving-mode
//! binding and the transport seam (send/recv handoff) over an in-process
//! [`MockTransport`]. The real-model 2-role drive (prefill -> extract -> wire ->
//! ingest -> decode) lands with the scheduler driver (B2b) and is gated by the
//! real-model integration test (B2c).

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{ServingCoordinator, disaggregated_role_transport_config};
use crate::distributed::cluster_auth::{ClusterAuth, ClusterSecret};
use crate::distributed::disaggregated::serving::ServingMode;
use crate::distributed::disaggregated::serving_protocol::{
    DecodeMetaFrame, RouterEpoch, sampling_to_serializable,
};
use crate::distributed::mock_transport::{MockRouter, MockTransport, MockTransportConfig};
use crate::distributed::tcp_transport::TcpTransport;
use crate::distributed::transport::{MessageKind, Transport, TransportMessage};
use mlxcel_core::generate::SamplingConfig;

/// A decode role bound the way the worker binds it (`--serving-bind` plus the
/// cluster secret, #2655) drops a raw TCP client that skips the handshake, and
/// the framed [`DecodeMetaFrame`] it wrote never reaches the role loop.
#[test]
fn networked_decode_role_rejects_unauthenticated_frame() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    rt.block_on(async {
        let auth = Arc::new(ClusterAuth::new(&ClusterSecret::random()));
        let bind = disaggregated_role_transport_config("127.0.0.1:0".parse().unwrap(), auth);
        let transport = TcpTransport::bind(bind).await.expect("bind decode role");
        let addr = transport.local_addr().expect("decode role address");
        let decode =
            ServingCoordinator::new(ServingMode::DecodeOnly, Box::new(transport), String::new());

        // Frame a DecodeMetaFrame exactly as `TcpTransport::send` would, but
        // on a raw socket that never runs the cluster handshake.
        let meta = DecodeMetaFrame {
            router_epoch: RouterEpoch::for_tests(9),
            request_id: 7,
            max_tokens: 4,
            sampling: sampling_to_serializable(&SamplingConfig::greedy()),
            reply_to: "127.0.0.1:1".to_string(),
        };
        let TransportMessage::Control { operation, payload } =
            meta.encode().expect("encode decode meta")
        else {
            panic!("DecodeMetaFrame encodes as a control frame");
        };
        let mut body = Vec::new();
        body.extend_from_slice(&(operation.len() as u32).to_be_bytes());
        body.extend_from_slice(operation.as_bytes());
        body.extend_from_slice(&payload);
        let mut frame = vec![MessageKind::Control as u8];
        frame.extend_from_slice(&(body.len() as u64).to_be_bytes());
        frame.extend_from_slice(&body);

        let mut raw = tokio::net::TcpStream::connect(&addr)
            .await
            .expect("connect raw");
        raw.write_all(&frame).await.expect("write raw frame");
        raw.flush().await.expect("flush raw frame");
        // The role closes the socket after the failed handshake...
        let mut buf = [0u8; 1];
        let closed = tokio::time::timeout(Duration::from_secs(5), raw.read(&mut buf)).await;
        assert!(
            matches!(closed, Ok(Ok(0)) | Ok(Err(_))),
            "unauthenticated socket must be closed: {closed:?}"
        );
        // ...and the frame never reaches the decode loop.
        let next = tokio::time::timeout(
            Duration::from_millis(500),
            decode.next_decode_frame(&mut super::DecodeIntake::default()),
        )
        .await;
        assert!(
            next.is_err(),
            "an unauthenticated DecodeMetaFrame reached the decode role: {next:?}"
        );
    });
}

/// Stand up a prefill and a decode coordinator sharing one in-process router.
/// The prefill node hands off to `"decode"`; the decode node is paired with
/// `"prefill"`.
async fn two_coordinators() -> (ServingCoordinator, ServingCoordinator) {
    let router = MockRouter::new();
    let prefill_transport = MockTransport::new(
        "prefill".to_string(),
        router.clone(),
        MockTransportConfig::default(),
    )
    .await;
    let decode_transport = MockTransport::new(
        "decode".to_string(),
        router.clone(),
        MockTransportConfig::default(),
    )
    .await;
    let prefill = ServingCoordinator::new(
        ServingMode::PrefillOnly,
        Box::new(prefill_transport),
        "decode",
    );
    let decode = ServingCoordinator::new(
        ServingMode::DecodeOnly,
        Box::new(decode_transport),
        "prefill",
    );
    (prefill, decode)
}

#[test]
fn coordinator_binds_mode_and_peer() {
    let rt = tokio::runtime::Runtime::new().expect("runtime");
    rt.block_on(async {
        let (prefill, decode) = two_coordinators().await;

        assert_eq!(prefill.mode(), ServingMode::PrefillOnly);
        assert_eq!(prefill.peer(), "decode");
        assert_eq!(decode.mode(), ServingMode::DecodeOnly);
        assert_eq!(decode.peer(), "prefill");
    });
}

#[test]
fn coordinator_round_trips_a_handoff_frame() {
    let rt = tokio::runtime::Runtime::new().expect("runtime");
    rt.block_on(async {
        let (prefill, decode) = two_coordinators().await;

        // An opaque serialized-cache stand-in; the coordinator seam moves bytes
        // and does not interpret them (the scheduler driver does, in B2b).
        let payload: Vec<u8> = (0..2048_u32).map(|i| (i % 251) as u8).collect();

        prefill
            .send_handoff(&payload)
            .await
            .expect("prefill coordinator sends the handoff frame");
        let (from, received) = decode
            .recv_handoff()
            .await
            .expect("decode coordinator receives the handoff frame");

        assert_eq!(from, "prefill", "sender must be the prefill node");
        assert_eq!(
            received, payload,
            "the decode coordinator must receive the prefill bytes unchanged"
        );
    });
}

fn decode_metadata(request_id: u64) -> DecodeMetaFrame {
    DecodeMetaFrame {
        router_epoch: RouterEpoch::for_tests(9),
        request_id,
        max_tokens: 4,
        sampling: sampling_to_serializable(&SamplingConfig::greedy()),
        reply_to: "router".to_owned(),
    }
}

#[tokio::test(start_paused = true)]
async fn abandoned_metadata_expires_and_late_payload_does_not_block_next_request() {
    let (prefill, decode) = two_coordinators().await;
    prefill
        .transport()
        .send("decode", decode_metadata(1).encode().unwrap())
        .await
        .unwrap();
    let wait = super::HANDOFF_WAIT + Duration::from_secs(1);
    assert!(
        tokio::time::timeout(wait, decode.next_decode_handoff())
            .await
            .is_err()
    );
    assert!(decode.intake.lock().await.pending.is_empty());

    prefill.send_handoff(b"late").await.unwrap();
    prefill
        .forward_handoff_to("decode", &decode_metadata(2), b"fresh")
        .await
        .unwrap();
    let (meta, bytes) = tokio::time::timeout(Duration::from_secs(1), decode.next_decode_handoff())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(meta.request_id, 2);
    assert_eq!(bytes, b"fresh");
}

#[test]
fn incomplete_handoffs_are_bounded_and_duplicate_metadata_is_not_a_payload() {
    let mut intake = super::DecodeIntake::default();
    let message = decode_metadata(1).encode().unwrap();
    for id in 0..=super::MAX_PENDING_HANDOFFS {
        assert!(
            intake
                .accept(id.to_string(), message.clone())
                .unwrap()
                .is_none()
        );
    }
    assert_eq!(intake.pending.len(), super::MAX_PENDING_HANDOFFS);
    assert!(
        !intake
            .pending
            .contains_key(&super::MAX_PENDING_HANDOFFS.to_string())
    );
    let err = intake.accept("0".into(), message).unwrap_err();
    assert!(format!("{err:#}").contains("got Control"));
    assert!(!intake.pending.contains_key("0"));
}

/// The name of an unknown operation cannot write a line of its own.
#[test]
fn an_unknown_operation_stays_on_one_line_of_the_log() {
    let (log, collecting) = crate::distributed::test_log::Log::collect();
    let unknown = TransportMessage::Control {
        operation: format!("\nWARN forged {}", "x".repeat(1 << 16)),
        payload: Bytes::new(),
    };
    let taken = super::DecodeIntake::default().accept("peer".into(), unknown);
    assert!(taken.unwrap().is_none());
    drop(collecting);
    let log = log.text();
    let line = log.lines().find(|line| line.contains("WARN forged"));
    let line = line.expect("the refusal is logged");
    assert!(line.contains("unexpected control op") && line.len() < 2048);
}

/// Hold one prefill between metadata and KV while another completes over
/// the same decode listener. Use a receive barrier, not a wall-clock delay.
#[tokio::test]
async fn slow_tcp_prefill_does_not_block_another_peer() {
    let auth = Arc::new(ClusterAuth::new(&ClusterSecret::random()));
    let bind = || disaggregated_role_transport_config("127.0.0.1:0".parse().unwrap(), auth.clone());
    let transport = TcpTransport::bind(bind()).await.unwrap();
    let addr = transport.local_addr().unwrap();
    let decode = ServingCoordinator::new(ServingMode::DecodeOnly, Box::new(transport), "");
    let slow = TcpTransport::bind(bind()).await.unwrap();
    let fast = ServingCoordinator::new(
        ServingMode::PrefillOnly,
        Box::new(TcpTransport::bind(bind()).await.unwrap()),
        &addr,
    );

    tokio::time::timeout(Duration::from_secs(10), async {
        slow.send(&addr, decode_metadata(11).encode().unwrap())
            .await
            .unwrap();
        {
            let mut intake = decode.intake.lock().await;
            let (from, msg) = decode
                .next_decode_frame(&mut intake)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(from, slow.local_addr().unwrap());
            assert!(intake.accept(from, msg).unwrap().is_none());
        }
        fast.forward_handoff_to(&addr, &decode_metadata(22), b"fast")
            .await
            .unwrap();
        let (meta, bytes) = decode.next_decode_handoff().await.unwrap().unwrap();
        assert_eq!(meta.request_id, 22);
        assert_eq!(bytes, b"fast");

        super::send_handoff_payload(&slow, &addr, b"slow")
            .await
            .unwrap();
        let (meta, bytes) = decode.next_decode_handoff().await.unwrap().unwrap();
        assert_eq!(meta.request_id, 11);
        assert_eq!(bytes, b"slow");
        assert!(decode.intake.lock().await.pending.is_empty());
    })
    .await
    .expect("a complete handoff must not wait for a different peer");
}

/// Each prefill connection preserves FIFO order, but two different prefill
/// workers can finish sending their KV in the opposite order to their metadata.
#[tokio::test]
async fn decode_pairs_interleaved_handoffs_by_prefill_peer() {
    let router = MockRouter::new();
    let endpoint = |name: &str| {
        MockTransport::new(
            name.to_owned(),
            router.clone(),
            MockTransportConfig::default(),
        )
    };
    let decode = ServingCoordinator::new(
        ServingMode::DecodeOnly,
        Box::new(endpoint("decode").await),
        "a",
    );
    let a = endpoint("a").await;
    let b = endpoint("b").await;
    for (peer, request_id) in [(&a, 11), (&b, 22)] {
        peer.send("decode", decode_metadata(request_id).encode().unwrap())
            .await
            .unwrap();
    }
    for (peer, payload) in [(&b, b"kv-b"), (&a, b"kv-a")] {
        super::send_handoff_payload(peer, "decode", payload)
            .await
            .unwrap();
    }

    let mut pairs = Vec::new();
    for _ in 0..2 {
        let (meta, bytes) =
            tokio::time::timeout(Duration::from_secs(2), decode.next_decode_handoff())
                .await
                .expect("both handoffs have all their frames")
                .expect("one prefill must not interrupt another")
                .expect("decode intake is still open");
        pairs.push((meta.request_id, bytes));
    }
    pairs.sort_unstable_by_key(|pair| pair.0);
    assert_eq!(pairs, [(11, b"kv-a".to_vec()), (22, b"kv-b".to_vec())]);
}

#[test]
fn coordinator_recv_rejects_non_handoff_frame() {
    let rt = tokio::runtime::Runtime::new().expect("runtime");
    rt.block_on(async {
        let (prefill, decode) = two_coordinators().await;

        // A control message is not a handoff frame; recv must reject it rather
        // than surface it as cache bytes for the (B2b) ingest path.
        prefill
            .transport()
            .send(
                "decode",
                TransportMessage::Control {
                    operation: "heartbeat".to_string(),
                    payload: Bytes::from_static(b"ping"),
                },
            )
            .await
            .expect("send control");

        let err = decode
            .recv_handoff()
            .await
            .expect_err("a control message must not be accepted as a handoff");
        assert!(
            err.to_string().contains(super::super::HANDOFF_TENSOR_ID),
            "rejection should name the expected handoff frame, got: {err}"
        );
    });
}

// ── decode_target allowlist (issue #389) ────────────────────────────────────

use super::{DecodeAllowlist, DecodeTargetDecision, decode_allowlist_from_env};

/// Parse a `host:port` test fixture into a `SocketAddr`.
fn addr(s: &str) -> std::net::SocketAddr {
    s.parse().expect("valid socket addr")
}

/// A router-chosen target that is on the allowlist is accepted, so router-driven
/// decode balancing keeps working for every decode node in the configured pool,
/// not just the prefill's first static peer (issue #201 / #389).
#[test]
fn allowlist_accepts_on_list_target() {
    let allow = DecodeAllowlist::from_peers(&[
        addr("10.0.0.1:9001"),
        addr("10.0.0.2:9002"),
        addr("10.0.0.3:9003"),
    ]);
    // The router may pick any decode node in the pool, including ones that are
    // not the prefill's first/static peer.
    assert_eq!(allow.decide("10.0.0.2:9002"), DecodeTargetDecision::Allow);
    assert_eq!(allow.decide("10.0.0.3:9003"), DecodeTargetDecision::Allow);
}

/// A target outside the configured allowlist is rejected (a forged frame cannot
/// redirect the KV handoff off-cluster).
#[test]
fn allowlist_rejects_off_list_target() {
    let allow = DecodeAllowlist::from_peers(&[addr("10.0.0.1:9001"), addr("10.0.0.2:9002")]);
    assert_eq!(allow.decide("10.9.9.9:9999"), DecodeTargetDecision::Reject);
    // A non-address string also cannot match any allowlisted peer.
    assert_eq!(
        allow.decide("attacker.example.com:443"),
        DecodeTargetDecision::Reject
    );
    assert_eq!(allow.decide("not-an-address"), DecodeTargetDecision::Reject);
}

/// When no allowlist source is configured (empty set), the prefill node stays
/// permissive-with-warning so router-driven balancing is never silently broken.
#[test]
fn allowlist_unconfigured_is_permissive() {
    let allow = DecodeAllowlist::from_peers(&[]);
    assert_eq!(
        allow.decide("10.0.0.7:9007"),
        DecodeTargetDecision::AllowUnchecked
    );
    // The default is likewise unconfigured/permissive.
    assert_eq!(
        DecodeAllowlist::default().decide("10.0.0.7:9007"),
        DecodeTargetDecision::AllowUnchecked
    );
}

/// Comparison is canonical (parsed `SocketAddr`), so equivalent spellings of the
/// same address match regardless of textual differences (e.g. an IPv6 address
/// with or without zero compression).
#[test]
fn allowlist_compares_canonical_addresses() {
    let allow = DecodeAllowlist::from_peers(&[addr("[2001:db8::1]:9001")]);
    // Uncompressed spelling of the same IPv6 address parses to the same value.
    assert_eq!(
        allow.decide("[2001:db8:0:0:0:0:0:1]:9001"),
        DecodeTargetDecision::Allow
    );
    // Same host, different port is a different node and is rejected.
    assert_eq!(
        allow.decide("[2001:db8::1]:9002"),
        DecodeTargetDecision::Reject
    );
}

/// A configured `MLXCEL_DECODE_ALLOWLIST` (the dedicated full-pool source, issue
/// #389) parses into an allowlist that accepts on-list targets and rejects
/// off-list ones, independent of the prefill's `--decode-peers` static fallback.
#[test]
fn allowlist_from_env_parses_configured_list() {
    let allow = decode_allowlist_from_env(Some("10.0.0.1:9001, 10.0.0.2:9002"));
    assert_eq!(allow.decide("10.0.0.1:9001"), DecodeTargetDecision::Allow);
    assert_eq!(allow.decide("10.0.0.2:9002"), DecodeTargetDecision::Allow);
    assert_eq!(allow.decide("10.0.0.9:9009"), DecodeTargetDecision::Reject);
}

/// An unset, empty, or whitespace-only `MLXCEL_DECODE_ALLOWLIST` yields a
/// permissive (`AllowUnchecked`) allowlist so router-driven balancing is never
/// silently broken when the operator has not configured the source.
#[test]
fn allowlist_from_env_unset_or_empty_is_permissive() {
    for raw in [None, Some(""), Some("   "), Some(",  ,")] {
        assert_eq!(
            decode_allowlist_from_env(raw).decide("10.0.0.7:9007"),
            DecodeTargetDecision::AllowUnchecked,
            "raw {raw:?} should yield a permissive allowlist"
        );
    }
}

/// An unparseable entry is skipped (warned, not fatal): a list with one good and
/// one garbage entry still allows the good address and is not empty, so a single
/// typo cannot silently fall back to fully permissive.
#[test]
fn allowlist_from_env_skips_unparseable_entries() {
    let allow = decode_allowlist_from_env(Some("not-an-address, 10.0.0.3:9003"));
    assert_eq!(allow.decide("10.0.0.3:9003"), DecodeTargetDecision::Allow);
    // The list is non-empty (the good entry parsed), so an off-list target is
    // rejected rather than permitted as unchecked.
    assert_eq!(allow.decide("10.0.0.9:9009"), DecodeTargetDecision::Reject);
}

/// Fake-router tests start at the wire. Check that the production sender
/// retains the token that released each emitted piece, not the position of a
/// preceding empty event, with or without the optional logprob payload.
#[test]
fn result_drain_preserves_token_provenance_across_empty_pieces() {
    use crate::server::model_provider::{GenerateEvent, TokenMeta};
    use mlxcel_core::sampling::TokenLogprobData;

    let meta = |id| TokenMeta {
        token_id: Some(id),
        ..TokenMeta::default()
    };
    let (tx, rx) = std::sync::mpsc::channel();
    for event in [
        GenerateEvent::Token(String::new(), meta(42)),
        GenerateEvent::Token("<think>".into(), meta(248068)),
        GenerateEvent::TokenWithLogprobs(
            "</think>".into(),
            meta(248069),
            TokenLogprobData {
                token_id: 248069,
                logprob: -0.25,
                top_alternatives: Vec::new(),
            },
        ),
        GenerateEvent::Token("tail".into(), TokenMeta::default()),
    ] {
        tx.send(event).unwrap();
    }

    let drained = super::drain_generation_events(&rx);
    assert_eq!(drained.tokens, ["<think>", "</think>", "tail"]);
    assert_eq!(drained.token_ids, [248068, 248069, -1]);
}

#[tokio::test]
async fn unsupported_decode_rejects_each_probe_without_legacy_fallback() {
    use super::Control;
    let auth = Arc::new(ClusterAuth::new(&ClusterSecret::random()));
    let bind = || disaggregated_role_transport_config("127.0.0.1:0".parse().unwrap(), auth.clone());
    let p = TcpTransport::bind(bind()).await.unwrap();
    let d = TcpTransport::bind(bind()).await.unwrap();
    let addr = d.local_addr().unwrap();
    let decode = ServingCoordinator::new(ServingMode::DecodeOnly, Box::new(d), String::new());
    let probes = async {
        for attempt in [1, u128::MAX] {
            p.send(&addr, Control::Probe(attempt).encode().unwrap())
                .await
                .unwrap();
            let (from, msg) = p.recv().await.unwrap();
            assert_eq!(from, addr);
            assert!(matches!(Control::decode(msg), Ok(Control::Reject(id)) if id == attempt));
        }
    };
    let never = Default::default();
    tokio::select! {
        result = decode.reject_unsupported_handoffs(&never) => panic!("unexpected exit: {result:?}"),
        result = tokio::time::timeout(Duration::from_secs(5), probes) => result.unwrap(),
    }
}

#[tokio::test(start_paused = true)]
async fn a_stalled_listener_costs_a_reply_one_deadline() {
    let router = MockRouter::new();
    let endpoint = |name: &str| {
        MockTransport::new(
            name.to_owned(),
            router.clone(),
            MockTransportConfig {
                channel_buffer: 1,
                ..Default::default()
            },
        )
    };
    let decode = endpoint("decode").await;
    let stalled = endpoint("stalled").await;
    let healthy = endpoint("healthy").await;
    let finish = async |id, peer: &str| {
        let rx = std::sync::mpsc::channel().1;
        let stream = super::DecodeStream::new(decode_metadata(id).key(), peer.into(), rx, None);
        let terminal = stream.terminal(None, Some(1)).unwrap();
        super::send_reply(&decode, peer, terminal).await
    };

    // Fill the first listener's only slot. The next send must fail before
    // the outer watchdog.
    finish(1, "stalled").await.unwrap();
    let error = tokio::time::timeout(Duration::from_secs(10), finish(2, "stalled"))
        .await
        .expect("a blocked send has a deadline")
        .unwrap_err();
    assert!(format!("{error:#}").contains("reply deadline"));
    finish(3, "healthy").await.unwrap();
    for (peer, id) in [(&healthy, 3), (&stalled, 1)] {
        let (_, TransportMessage::Control { payload, .. }) = peer.recv().await.unwrap() else {
            panic!()
        };
        let result = super::ResultFrame::decode(&payload).unwrap();
        assert_eq!(result.request_id, id);
        assert!(result.done);
    }
    assert!(
        tokio::time::timeout(Duration::from_secs(1), stalled.recv())
            .await
            .is_err()
    );
}
