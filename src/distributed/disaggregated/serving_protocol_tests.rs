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

//! Unit tests for the serving control-frame wire protocol (#126 B3b2a).
//!
//! Model-free: exercise the frame encode/decode round-trips, the control/tensor
//! discrimination, and the sampling-config mirror, with no GPU or model load.

use super::*;
use crate::distributed::transport::TransportMessage;
use bytes::Bytes;
use mlxcel_core::generate::SamplingConfig;

const EPOCH: RouterEpoch = RouterEpoch::for_tests(9);

fn sample_sampling() -> SerializableSamplingState {
    sampling_to_serializable(&SamplingConfig::greedy())
}

#[test]
fn prefill_request_frame_round_trips_through_a_control_message() {
    let mut sampling = sample_sampling();
    sampling.reasoning_budget = 12;
    sampling.thinking_enter_block_on_start = true;
    let frame = PrefillRequestFrame {
        router_epoch: EPOCH,
        request_id: 7,
        prompt_tokens: vec![1, 2, 3, 42],
        sampling,
        max_tokens: 64,
        reply_to: "127.0.0.1:5555".to_string(),
        decode_target: None,
    };
    let message = frame.encode().expect("encode prefill request");
    let (op, payload) = control_parts(message).expect("control parts");
    assert_eq!(op, OP_PREFILL_REQUEST);
    assert_eq!(op, PrefillRequestFrame::OPERATION);

    let decoded = PrefillRequestFrame::decode(&payload).expect("decode prefill request");
    assert_eq!(decoded.request_id, 7);
    assert_eq!(decoded.prompt_tokens, vec![1, 2, 3, 42]);
    assert_eq!(decoded.max_tokens, 64);
    assert_eq!(decoded.reply_to, "127.0.0.1:5555");
    assert_eq!(decoded.decode_target, None);
    assert_eq!(decoded.sampling.reasoning_budget, 12);
    assert!(decoded.sampling.thinking_enter_block_on_start);
}

/// A request is answered at the authenticated identity of its router (#4427). An
/// unspecified IP stands for it; another port or another concrete IP does not.
#[test]
fn a_return_address_is_the_authenticated_router_or_refused() {
    let accepted = |reply_to: &str, router: &str| {
        let frame = PrefillRequestFrame {
            router_epoch: EPOCH,
            request_id: 1,
            prompt_tokens: vec![1],
            sampling: sample_sampling(),
            max_tokens: 8,
            reply_to: reply_to.to_owned(),
            decode_target: None,
        };
        frame.accepted_from(router).map(|frame| frame.reply_to)
    };
    let (v4, v6) = ("10.0.0.3:8306", "[2001:db8::3]:8306");
    for (reply_to, router) in [
        (v4, v4),
        ("0.0.0.0:8306", v4),
        ("[::]:8306", v4),
        ("[::ffff:0.0.0.0]:8306", v4),
        ("[::ffff:10.0.0.3]:8306", v4),
        (v6, v6),
        ("[::]:8306", v6),
    ] {
        assert_eq!(accepted(reply_to, router).as_deref(), Some(router));
    }
    for (reply_to, router) in [
        ("0.0.0.0:8307", v4),
        ("10.0.0.3:8307", v4),
        ("10.0.0.4:8306", v4),
        ("127.0.0.1:8306", v4),
        ("[::ffff:10.0.0.4]:8306", v4),
        (v6, v4),
        ("[::]:8307", v6),
        ("[2001:db8::3]:8307", v6),
        ("[2001:db8::4]:8306", v6),
        ("[::1]:8306", v6),
        (v4, v6),
        ("router:8306", v4),
        ("", v4),
    ] {
        assert_eq!(accepted(reply_to, router), None, "{reply_to} from {router}");
    }
}

/// Issue #201: a router-chosen decode target round-trips through the frame so
/// the prefill node forwards the KV handoff to the router-balanced decode node.
#[test]
fn prefill_request_frame_carries_router_chosen_decode_target() {
    let frame = PrefillRequestFrame {
        router_epoch: EPOCH,
        request_id: 9,
        prompt_tokens: vec![5, 6],
        sampling: sample_sampling(),
        max_tokens: 16,
        reply_to: "127.0.0.1:5555".to_string(),
        decode_target: Some("127.0.0.1:7001".to_string()),
    };
    let message = frame.encode().expect("encode prefill request");
    let (_op, payload) = control_parts(message).expect("control parts");
    let decoded = PrefillRequestFrame::decode(&payload).expect("decode prefill request");
    assert_eq!(decoded.decode_target.as_deref(), Some("127.0.0.1:7001"));
}

/// Issue #201: `decode_target` is `serde(default)` so a frame from a router
/// predating the field (no `decode_target` key) decodes to `None`, and the
/// prefill node falls back to its configured `--decode-peers` target.
#[test]
fn prefill_request_frame_decode_target_defaults_to_none() {
    let payload = serde_json::json!({
        "router_epoch": 9,
        "request_id": 4,
        "prompt_tokens": [1, 2],
        "sampling": sample_sampling(),
        "max_tokens": 8,
        "reply_to": "127.0.0.1:5555"
    });
    let decoded: PrefillRequestFrame =
        serde_json::from_slice(&serde_json::to_vec(&payload).unwrap()).expect("decode");
    assert_eq!(decoded.decode_target, None);
}

#[test]
fn decode_meta_frame_round_trips_through_a_control_message() {
    let mut sampling = sample_sampling();
    sampling.reasoning_budget = 7;
    sampling.thinking_enter_block_on_start = true;
    let frame = DecodeMetaFrame {
        router_epoch: EPOCH,
        request_id: 11,
        max_tokens: 32,
        sampling,
        reply_to: "127.0.0.1:6666".to_string(),
    };
    let message = frame.encode().expect("encode decode meta");
    let (op, payload) = control_parts(message).expect("control parts");
    assert_eq!(op, OP_DECODE_META);

    let decoded = DecodeMetaFrame::decode(&payload).expect("decode decode meta");
    assert_eq!(decoded.request_id, 11);
    assert_eq!(decoded.max_tokens, 32);
    assert_eq!(decoded.reply_to, "127.0.0.1:6666");
    assert_eq!(decoded.sampling.reasoning_budget, 7);
    assert!(decoded.sampling.thinking_enter_block_on_start);
}

#[test]
fn result_frame_round_trips_both_phases() {
    let first = ResultFrame {
        router_epoch: EPOCH,
        request_id: 3,
        phase: ResultPhase::FirstToken,
        tokens: vec![" Hello".to_string()],
        token_ids: Vec::new(),
        start_sequence: 0,
        done: false,
        error: None,
        generated_tokens: Some(1),
        prompt_cache_enabled: Some(true),
    };
    let cont = ResultFrame {
        router_epoch: EPOCH,
        request_id: 3,
        phase: ResultPhase::Continuation,
        tokens: vec![" world".to_string(), "!".to_string()],
        token_ids: Vec::new(),
        start_sequence: 1,
        done: true,
        error: None,
        generated_tokens: Some(2),
        prompt_cache_enabled: None,
    };
    for frame in [first, cont] {
        let message = frame.encode().expect("encode result");
        let (op, payload) = control_parts(message).expect("control parts");
        assert_eq!(op, OP_RESULT);
        let decoded = ResultFrame::decode(&payload).expect("decode result");
        assert_eq!(decoded.request_id, frame.request_id);
        assert_eq!(decoded.phase, frame.phase);
        assert_eq!(decoded.tokens, frame.tokens);
        assert_eq!(decoded.start_sequence, frame.start_sequence);
        assert_eq!(decoded.done, frame.done);
        assert_eq!(decoded.generated_tokens, frame.generated_tokens);
        assert_eq!(decoded.prompt_cache_enabled, frame.prompt_cache_enabled);
    }
}

#[test]
fn result_frame_token_ids_are_backward_compatible() {
    let mut payload = serde_json::json!({
        "router_epoch": 9,
        "request_id": 8,
        "phase": "continuation",
        "tokens": ["</think>", "x"],
        "start_sequence": 1,
        "done": true,
        "error": null
    });
    let legacy = ResultFrame::decode(&serde_json::to_vec(&payload).unwrap()).unwrap();
    assert!(legacy.token_ids.is_empty());

    payload["token_ids"] = serde_json::json!([248069, -1]);
    let with_ids = ResultFrame::decode(&serde_json::to_vec(&payload).unwrap()).unwrap();
    let (_, encoded) = control_parts(with_ids.encode().unwrap()).unwrap();
    let decoded = ResultFrame::decode(&encoded).unwrap();
    assert_eq!(decoded.tokens, ["</think>", "x"]);
    assert_eq!(decoded.token_ids, [248069, -1]);
}

/// Issue #387: the worker's authoritative generated-token count round-trips
/// through the result frame so the router can report exact usage for byte-
/// fallback tokenizers instead of counting emitted text pieces.
#[test]
fn result_frame_carries_authoritative_generated_token_count() {
    let frame = ResultFrame {
        router_epoch: EPOCH,
        request_id: 21,
        phase: ResultPhase::Continuation,
        tokens: Vec::new(),
        token_ids: Vec::new(),
        start_sequence: 0,
        done: true,
        error: None,
        generated_tokens: Some(15),
        prompt_cache_enabled: None,
    };
    let message = frame.encode().expect("encode result");
    let (_op, payload) = control_parts(message).expect("control parts");
    let decoded = ResultFrame::decode(&payload).expect("decode result");
    assert_eq!(decoded.generated_tokens, Some(15));
}

/// Issue #387: `generated_tokens` is `serde(default)` so a frame from a sender
/// predating the field (no `generated_tokens` key) decodes to `None`, which
/// makes the router fall back to counting emitted text pieces.
#[test]
fn result_frame_generated_tokens_defaults_to_none() {
    let payload = serde_json::json!({
        "router_epoch": 9,
        "request_id": 8,
        "phase": "continuation",
        "tokens": ["x"],
        "start_sequence": 1,
        "done": true,
        "error": null
    });
    let decoded: ResultFrame =
        serde_json::from_slice(&serde_json::to_vec(&payload).unwrap()).expect("decode");
    assert_eq!(decoded.generated_tokens, None);
}

/// Issue #2715: a frame from a prefill node predating `prompt_cache_enabled`
/// (no key) decodes to `None`, which makes the router fall back to its own
/// prompt-cache flag; an explicit `false` survives the round trip.
#[test]
fn result_frame_prompt_cache_enabled_defaults_to_none() {
    let mut payload = serde_json::json!({
        "router_epoch": 9,
        "request_id": 9,
        "phase": "first_token",
        "tokens": ["x"],
        "start_sequence": 0,
        "done": false,
        "error": null,
        "generated_tokens": 1
    });
    let decoded: ResultFrame =
        serde_json::from_slice(&serde_json::to_vec(&payload).unwrap()).expect("decode");
    assert_eq!(decoded.prompt_cache_enabled, None);

    payload["prompt_cache_enabled"] = serde_json::json!(false);
    let decoded: ResultFrame =
        serde_json::from_slice(&serde_json::to_vec(&payload).unwrap()).expect("decode");
    assert_eq!(decoded.prompt_cache_enabled, Some(false));
}

/// `start_sequence` is `serde(default)` so frames from senders predating
/// issue #199 decode with the "unchecked" 0.
#[test]
fn result_frame_start_sequence_defaults_to_zero() {
    let payload = serde_json::json!({
        "router_epoch": 9,
        "request_id": 7,
        "phase": "continuation",
        "tokens": ["x"],
        "done": true,
        "error": null
    });
    let decoded: ResultFrame =
        serde_json::from_slice(&serde_json::to_vec(&payload).unwrap()).expect("decode");
    assert_eq!(decoded.start_sequence, 0);
}

#[test]
fn control_parts_rejects_a_tensor_data_frame() {
    let message = TransportMessage::TensorData {
        tensor_id: "kv-cache-handoff".to_string(),
        shape: vec![4],
        data: Bytes::from_static(&[0, 1, 2, 3]),
    };
    let err = control_parts(message).expect_err("a tensor frame is not a control frame");
    assert!(
        err.to_string().contains("TensorData"),
        "error should name the offending frame kind, got: {err}"
    );
}

#[test]
fn sampling_round_trips_through_the_serializable_mirror() {
    let mut config = SamplingConfig::greedy();
    config.temperature = 0.7;
    config.top_k = 40;
    config.top_p = 0.95;
    config.min_p = 0.05;
    config.seed = Some(1234);
    config.repetition_penalty = 1.1;
    config.frequency_penalty = 0.2;
    config.presence_penalty = 0.3;
    config.stop_token_ids = vec![13, 14];
    config.dry_sequence_breakers = vec![198];
    config.top_n_sigma = 1.5;
    config.typical_p = 0.5;
    config.p_less = true;
    config.penalty_last_n = 32;
    config.visual_prefix_len = 7;
    config.token_bias.insert(41, 0.25);
    config.token_bias.insert(42, f32::NEG_INFINITY);
    config.token_bias.insert_byte_fragment(43, -0.5);
    config.loop_detection = mlxcel_core::LoopDetectionConfig::new(2, 8, 3);

    let serialized = sampling_to_serializable(&config);
    assert_eq!(
        serialized
            .token_bias
            .iter()
            .map(|entry| entry.token_id)
            .collect::<Vec<_>>(),
        vec![41, 42, 43],
        "token-bias entries should have deterministic wire order"
    );
    let restored = sampling_from_serializable(&serialized);

    assert_eq!(restored.temperature, 0.7);
    assert_eq!(restored.top_k, 40);
    assert_eq!(restored.top_p, 0.95);
    assert_eq!(restored.min_p, 0.05);
    assert_eq!(restored.seed, Some(1234));
    assert_eq!(restored.repetition_penalty, 1.1);
    assert_eq!(restored.frequency_penalty, 0.2);
    assert_eq!(restored.presence_penalty, 0.3);
    assert_eq!(restored.stop_token_ids, vec![13, 14]);
    assert_eq!(restored.dry_sequence_breakers, vec![198]);
    assert_eq!(restored.top_n_sigma, 1.5);
    assert!(restored.p_less);
    assert_eq!(restored.typical_p, 0.5);
    assert_eq!(restored.penalty_last_n, 32);
    assert_eq!(restored.visual_prefix_len, 7);
    assert_eq!(
        restored.token_bias.get(&41).copied().map(f32::to_bits),
        Some(0.25f32.to_bits())
    );
    assert_eq!(
        restored.token_bias.get(&42).copied().map(f32::to_bits),
        Some(f32::NEG_INFINITY.to_bits())
    );
    assert_eq!(
        restored.token_bias.get(&43).copied().map(f32::to_bits),
        Some((-0.5f32).to_bits())
    );
    assert!(!restored.token_bias.is_byte_fragment(41));
    assert!(restored.token_bias.is_byte_fragment(43));
    assert_eq!(
        restored.loop_detection,
        mlxcel_core::LoopDetectionConfig::new(2, 8, 3)
    );
}

#[test]
fn sampling_state_encodes_negative_infinity_as_json_safe_bits() {
    let mut config = SamplingConfig::greedy();
    config
        .token_bias
        .insert_byte_fragment(17, f32::NEG_INFINITY);

    let state = sampling_to_serializable(&config);
    let json = serde_json::to_value(&state).expect("non-finite token bias must remain JSON-safe");
    assert_eq!(
        json["token_bias"][0]["bias_bits"].as_u64(),
        Some(u64::from(f32::NEG_INFINITY.to_bits()))
    );
    assert_eq!(json["token_bias"][0]["byte_fragment"], true);
    assert!(
        !json.to_string().contains("inf"),
        "the wire JSON must never contain a non-finite float literal"
    );

    let decoded: SerializableSamplingState =
        serde_json::from_value(json).expect("decode JSON-safe token bias");
    let restored = sampling_from_serializable(&decoded);
    assert_eq!(
        restored.token_bias.get(&17).copied().map(f32::to_bits),
        Some(f32::NEG_INFINITY.to_bits())
    );
    assert!(restored.token_bias.is_byte_fragment(17));
}

#[test]
fn sampling_state_new_fields_default_for_older_peers() {
    let mut value = serde_json::to_value(sampling_to_serializable(&SamplingConfig::greedy()))
        .expect("serialize sampling state");
    let object = value
        .as_object_mut()
        .expect("sampling state serializes as an object");
    for field in [
        "token_bias",
        "loop_detection",
        "reasoning_budget",
        "thinking_enter_block_on_start",
    ] {
        object.remove(field);
    }

    let state: SerializableSamplingState =
        serde_json::from_value(value).expect("deserialize legacy sampling state");
    assert!(state.token_bias.is_empty());
    assert_eq!(
        state.loop_detection,
        mlxcel_core::LoopDetectionConfig::disabled()
    );
    assert_eq!(state.reasoning_budget, -1);
    assert!(!state.thinking_enter_block_on_start);
}

#[test]
fn sampling_state_from_an_older_peer_without_penalty_last_n_defaults_to_full_history() {
    // An old peer applied its penalties over the whole history, so the serde
    // default must be the full-history -1, not a zero that would DISABLE the
    // penalties the peer was applying.
    let mut value = serde_json::to_value(sampling_to_serializable(&SamplingConfig::greedy()))
        .expect("serialize sampling state");
    value
        .as_object_mut()
        .expect("sampling state serializes as an object")
        .remove("penalty_last_n");
    let state: SerializableSamplingState =
        serde_json::from_value(value).expect("deserialize legacy sampling state");
    assert_eq!(state.penalty_last_n, -1);
    assert_eq!(sampling_from_serializable(&state).penalty_last_n, -1);
}

#[test]
fn sampling_state_from_an_older_peer_without_visual_prefix_len_keeps_the_full_history() {
    // A frame serialized before Nemotron 3.5 Parse carries no
    // `visual_prefix_len`; the serde default must be 0 so the decode node
    // penalizes the complete history exactly as the older prefill node did.
    let mut config = SamplingConfig::greedy();
    config.visual_prefix_len = 3329;
    let mut value =
        serde_json::to_value(sampling_to_serializable(&config)).expect("serialize sampling state");
    value
        .as_object_mut()
        .expect("sampling state serializes as an object")
        .remove("visual_prefix_len");
    let state: SerializableSamplingState =
        serde_json::from_value(value).expect("deserialize legacy sampling state");
    assert_eq!(state.visual_prefix_len, 0);
    assert_eq!(sampling_from_serializable(&state).visual_prefix_len, 0);
}

#[test]
fn sampling_state_from_an_older_peer_without_top_n_sigma_defaults_to_disabled() {
    // A frame serialized before #1375 carries no `top_n_sigma`; the
    // `#[serde(default)]` on the wire struct must resolve it to the disabled
    // baseline instead of failing the handoff.
    let mut value = serde_json::to_value(sampling_to_serializable(&SamplingConfig::greedy()))
        .expect("serialize sampling state");
    value
        .as_object_mut()
        .expect("sampling state serializes as an object")
        .remove("top_n_sigma");
    let state: SerializableSamplingState =
        serde_json::from_value(value).expect("deserialize legacy sampling state");
    assert_eq!(state.top_n_sigma, 0.0);
    assert_eq!(sampling_from_serializable(&state).top_n_sigma, 0.0);
}

#[test]
fn sampling_state_from_an_older_peer_without_typical_p_defaults_to_disabled() {
    // The serde default must be the DISABLED value 1.0, not the f32 zero
    // default, which would be an invalid always-on cutoff.
    let mut value = serde_json::to_value(sampling_to_serializable(&SamplingConfig::greedy()))
        .expect("serialize sampling state");
    value
        .as_object_mut()
        .expect("sampling state serializes as an object")
        .remove("typical_p");
    let state: SerializableSamplingState =
        serde_json::from_value(value).expect("deserialize legacy sampling state");
    assert_eq!(state.typical_p, 1.0);
    assert_eq!(sampling_from_serializable(&state).typical_p, 1.0);
}

#[test]
fn sampling_state_from_an_older_peer_without_the_1485_fields_stays_on_the_pre_1485_chain() {
    // A frame serialized before #1485 carries none of the mirostat /
    // dynatemp / adaptive-p / min_keep / breaker-head fields; the serde
    // defaults must resolve every one of them to its DISABLED baseline (the
    // adaptive target in particular must default to -1.0, because the f32
    // zero default would be an ACTIVE target).
    let mut value = serde_json::to_value(sampling_to_serializable(&SamplingConfig::greedy()))
        .expect("serialize sampling state");
    let obj = value
        .as_object_mut()
        .expect("sampling state serializes as an object");
    for key in [
        "mirostat",
        "mirostat_tau",
        "mirostat_eta",
        "dynatemp_range",
        "dynatemp_exponent",
        "adaptive_target",
        "adaptive_decay",
        "min_keep",
        "dry_breaker_heads",
    ] {
        obj.remove(key);
    }
    let state: SerializableSamplingState =
        serde_json::from_value(value).expect("deserialize legacy sampling state");
    let config = sampling_from_serializable(&state);
    assert_eq!(config.effective_mirostat(), 0);
    assert_eq!(config.effective_dynatemp_range(), 0.0);
    assert_eq!(config.effective_adaptive_target(), -1.0);
    assert_eq!(config.effective_min_keep(), 0);
    assert!(config.dry_breaker_heads.is_empty());
    assert!(!config.needs_extended_chain());
    assert!(!config.needs_sampler_feedback_state());
}

#[test]
fn sampling_state_round_trips_the_1485_fields() {
    let mut config = SamplingConfig {
        temperature: 0.8,
        mirostat: 2,
        mirostat_tau: 4.0,
        mirostat_eta: 0.2,
        dynatemp_range: 0.5,
        dynatemp_exponent: 1.7,
        adaptive_target: 0.3,
        adaptive_decay: 0.85,
        min_keep: 3,
        ..Default::default()
    };
    config.dry_breaker_heads =
        std::sync::Arc::new(std::collections::HashMap::from([(7, vec![vec![8, 9]])]));
    let state = sampling_to_serializable(&config);
    let back = sampling_from_serializable(&state);
    assert_eq!(back.mirostat, 2);
    assert_eq!(back.mirostat_tau, 4.0);
    assert_eq!(back.mirostat_eta, 0.2);
    assert_eq!(back.dynatemp_range, 0.5);
    assert_eq!(back.dynatemp_exponent, 1.7);
    assert_eq!(back.adaptive_target, 0.3);
    assert_eq!(back.adaptive_decay, 0.85);
    assert_eq!(back.min_keep, 3);
    assert_eq!(back.dry_breaker_heads.get(&7), Some(&vec![vec![8, 9]]));
}

#[test]
fn sampling_state_from_an_older_peer_without_p_less_defaults_to_disabled() {
    let mut value = serde_json::to_value(sampling_to_serializable(&SamplingConfig::greedy()))
        .expect("serialize sampling state");
    value
        .as_object_mut()
        .expect("sampling state serializes as an object")
        .remove("p_less");
    let state: SerializableSamplingState =
        serde_json::from_value(value).expect("deserialize legacy sampling state");
    assert!(!state.p_less);
    assert!(!sampling_from_serializable(&state).p_less);
}

/// Every frame carries the epoch of the router (#4428), and none decodes without
/// one, so a node cannot answer a request whose router it does not know. An
/// epoch of zero is none.
#[test]
fn every_frame_carries_the_epoch_and_needs_it() {
    const DIGITS: &str = "1234567890123456789";
    let router_epoch = RouterEpoch::for_tests(DIGITS.parse().unwrap());
    let request = PrefillRequestFrame {
        router_epoch,
        request_id: 1,
        prompt_tokens: vec![1],
        sampling: sample_sampling(),
        max_tokens: 8,
        reply_to: "127.0.0.1:5555".to_owned(),
        decode_target: None,
    };
    let meta = DecodeMetaFrame {
        router_epoch,
        request_id: 1,
        max_tokens: 8,
        sampling: sample_sampling(),
        reply_to: "127.0.0.1:5555".to_owned(),
    };
    let result = ResultFrame {
        router_epoch,
        request_id: 1,
        phase: ResultPhase::FirstToken,
        tokens: Vec::new(),
        token_ids: Vec::new(),
        start_sequence: 0,
        done: true,
        error: None,
        generated_tokens: None,
        prompt_cache_enabled: None,
    };
    type Epoch = fn(&[u8]) -> Result<RouterEpoch>;
    let frames: [(TransportMessage, String, Epoch); 3] = [
        (request.encode().unwrap(), format!("{request:?}"), |p| {
            Ok(PrefillRequestFrame::decode(p)?.router_epoch)
        }),
        (meta.encode().unwrap(), format!("{meta:?}"), |p| {
            Ok(DecodeMetaFrame::decode(p)?.router_epoch)
        }),
        (result.encode().unwrap(), format!("{result:?}"), |p| {
            Ok(ResultFrame::decode(p)?.router_epoch)
        }),
    ];
    for (message, debug, epoch) in frames {
        let (_, payload) = control_parts(message).unwrap();
        assert_eq!(epoch(&payload).unwrap(), router_epoch);
        assert!(!debug.contains(DIGITS), "{debug}");
        let mut json: serde_json::Value = serde_json::from_slice(&payload).unwrap();
        assert_eq!(json["router_epoch"].to_string(), DIGITS);
        for none in [Some(serde_json::json!(0)), None] {
            json.as_object_mut().unwrap().remove("router_epoch");
            if let Some(none) = none {
                json["router_epoch"] = none;
            }
            assert!(epoch(&serde_json::to_vec(&json).unwrap()).is_err());
        }
    }
}

#[test]
fn a_cancellation_names_its_request() {
    let request = RequestKey {
        router_epoch: EPOCH,
        request_id: 77,
    };
    let (_, payload) = control_parts(cancel_request(request)).unwrap();
    assert_eq!(cancelled_request(&payload).unwrap(), request);
    assert!(cancelled_request(&payload[..15]).is_err());
    assert!(cancelled_request(&[&payload[..], &[0]].concat()).is_err());
    assert!(cancelled_request(&[0; 16]).is_err());
}
