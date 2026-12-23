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

//! Regression test for the bound on declared quantization params that the
//! Llama 4 `SwitchLinear` loader applies before it stores them on a quantized
//! expert plane (issue #958).

use mlxcel_core::weights::WeightMap;

use super::{SwitchLinear, TextArgs};
use crate::models::switch_layers::{HOSTILE_QUANT_PARAMS, insert_stacked_quantized_expert_plane};

/// Honest 4-bit expert geometry: `packed_in * 32 == bits * num_groups *
/// group_size` (8 * 32 == 4 * 1 * 64), so the positive control below is a plane
/// MLX can actually describe.
const EXPERTS: i32 = 3;
const OUT: i32 = 4;
const PACKED_IN: i32 = 8;
const NUM_GROUPS: i32 = 1;
const GROUP_SIZE: i32 = 64;
const BITS: i32 = 4;

const PREFIX: &str = "language_model.model.layers.0.feed_forward.experts.gate_proj";

/// Smallest Llama 4 text config that parses, varying only the declared
/// quantization pair. Llama 4 spells it as flat top-level `group_size` / `bits`
/// keys rather than a nested `quantization` block. Built through serde rather
/// than a struct literal so every `#[serde(default)]` field fills itself in.
fn args_with(group_size: i32, bits: i32) -> TextArgs {
    serde_json::from_value(serde_json::json!({
        "model_type": "llama4",
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "intermediate_size": 8,
        "intermediate_size_mlp": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-5,
        "vocab_size": 32,
        "head_dim": 4,
        "max_position_embeddings": 16,
        "attention_chunk_size": 8,
        "interleave_moe_layer_step": 1,
        "num_local_experts": 3,
        "num_experts_per_tok": 1,
        "group_size": group_size,
        "bits": bits,
    }))
    .expect("test config must parse")
}

/// The pair this loader stores is handed straight to `gather_qmm`, which
/// crosses the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`. A C++
/// throw there is an uncatchable `std::terminate`,
/// so losing the bound turns a rejected load into an uncatchable abort at the
/// first routed forward pass in production. This test asserts on the load
/// result rather than running a forward pass, so a regression fails cleanly
/// here instead of aborting the test binary.
#[test]
fn llama4_switch_linear_rejects_quantization_params_that_would_abort_gather_qmm() {
    let mut weights = WeightMap::new();
    insert_stacked_quantized_expert_plane(
        &mut weights,
        PREFIX,
        EXPERTS,
        OUT,
        PACKED_IN,
        NUM_GROUPS,
    );

    // Positive control first, so a guard that rejected every quantized plane
    // could not pass this test.
    SwitchLinear::from_weights(&weights, &args_with(GROUP_SIZE, BITS), PREFIX)
        .expect("honest 4-bit expert plane must load");

    for (group_size, bits, field) in HOSTILE_QUANT_PARAMS {
        let err = match SwitchLinear::from_weights(&weights, &args_with(group_size, bits), PREFIX) {
            Ok(_) => panic!(
                "(group_size {group_size}, bits {bits}) must be refused at load, \
                 not stored for gather_qmm"
            ),
            Err(e) => e,
        };
        assert!(
            err.contains(field),
            "(group_size {group_size}, bits {bits}) must be blamed on {field}, got: {err}"
        );
    }

    // Unpacked weights must load even with invalid quantization settings.
    let dtype = crate::models::switch_layers::test_expert_plane_dtype();
    let mut regular = WeightMap::new();
    regular.insert(
        format!("{PREFIX}.weight"),
        mlxcel_core::ones(&[EXPERTS, OUT, PACKED_IN], dtype),
    );
    SwitchLinear::from_weights(&regular, &args_with(0, 0), PREFIX)
        .expect("an unpacked expert plane must not be gated on quantization params");
}

// -----------------------------------------------------------------
// Exact-prefix snapshot prompt-cache support (issue #1335).
//
// Llama 4 is the only family holding a `ChunkedKVCache`, and it holds it
// beside an ordinary `KVCache` on every fourth layer. The fixture below is
// four layers under `attention_chunk_size = 8`, so layers 0 to 2 carry the
// chunked cache and layer 3 the dense one, and a prompt past eight tokens has
// already trimmed the chunked front by the time the snapshot is taken.
mod snapshot_prompt_cache {
    /// Sequence-id base for this module, so the ids stay readable as
    /// "issue 1335, sequence N" without tripping the inconsistent-digit-
    /// grouping lint that `1335_01` does.
    const SEQ_BASE: u64 = 1_335_000;

    use super::super::{FeedForward, Llama4Cache, Llama4CxxModel, Llama4Wrapper, MLP, TextArgs};
    use crate::models::pooled_model::Pooled;
    use mlxcel_core::cache::{KVCacheMode, SequenceId};
    use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
    use mlxcel_core::layers::{ChunkedKVCache, KVCache};
    use mlxcel_core::weights::WeightMap;
    use mlxcel_core::{MlxArray, UniquePtr};

    const HIDDEN: i32 = 8;
    pub(super) const VOCAB: i32 = 16;
    const INTER: i32 = 8;
    const HEAD_DIM: i32 = 4;
    const HEADS: i32 = 2;
    const KV_HEADS: i32 = 1;
    const EXPERTS: i32 = 2;
    const LAYERS: usize = 4;
    const CHUNK: i32 = 8;

    /// Deterministic small-magnitude weights. Constant fills would collapse
    /// every logit to the same value and make the comparisons below vacuous.
    fn tensor(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
        let len = shape.iter().product::<i32>() as usize;
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let data: Vec<f32> = (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                unit * 0.4 - 0.2
            })
            .collect();
        mlxcel_core::from_slice_f32(&data, shape)
    }

    fn ones(shape: &[i32]) -> UniquePtr<MlxArray> {
        let len = shape.iter().product::<i32>() as usize;
        mlxcel_core::from_slice_f32(&vec![1.0_f32; len], shape)
    }

    fn synthetic_config(layers: usize) -> serde_json::Value {
        serde_json::json!({
            "model_type": "llama4",
            "hidden_size": HIDDEN,
            "num_hidden_layers": layers,
            "intermediate_size": INTER,
            "intermediate_size_mlp": INTER,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "rms_norm_eps": 1e-5,
            "vocab_size": VOCAB,
            "head_dim": HEAD_DIM,
            "max_position_embeddings": 64,
            "attention_chunk_size": CHUNK,
            "num_local_experts": EXPERTS,
            "num_experts_per_tok": 1,
        })
    }

    fn synthetic_args(layers: usize) -> TextArgs {
        let mut config = synthetic_config(layers);
        config["interleave_moe_layer_step"] = serde_json::json!(1);
        serde_json::from_value(config).expect("synthetic Llama 4 config must parse")
    }

    fn synthetic_weights(layers: usize) -> WeightMap {
        let mut w = WeightMap::new();
        w.insert(
            "language_model.model.embed_tokens.weight".into(),
            tensor(&[VOCAB, HIDDEN], 1),
        );
        w.insert(
            "language_model.lm_head.weight".into(),
            tensor(&[VOCAB, HIDDEN], 2),
        );
        w.insert("language_model.model.norm.weight".into(), ones(&[HIDDEN]));
        for layer in 0..layers {
            let seed = 200 + layer as u64 * 20;
            let prefix = format!("language_model.model.layers.{layer}");
            let attn = format!("{prefix}.self_attn");
            w.insert(
                format!("{attn}.q_proj.weight"),
                tensor(&[HEADS * HEAD_DIM, HIDDEN], seed),
            );
            w.insert(
                format!("{attn}.k_proj.weight"),
                tensor(&[KV_HEADS * HEAD_DIM, HIDDEN], seed + 1),
            );
            w.insert(
                format!("{attn}.v_proj.weight"),
                tensor(&[KV_HEADS * HEAD_DIM, HIDDEN], seed + 2),
            );
            w.insert(
                format!("{attn}.o_proj.weight"),
                tensor(&[HIDDEN, HEADS * HEAD_DIM], seed + 3),
            );

            let moe = format!("{prefix}.feed_forward");
            w.insert(
                format!("{moe}.router.weight"),
                tensor(&[EXPERTS, HIDDEN], seed + 4),
            );
            w.insert(
                format!("{moe}.experts.gate_proj.weight"),
                tensor(&[EXPERTS, INTER, HIDDEN], seed + 5),
            );
            w.insert(
                format!("{moe}.experts.up_proj.weight"),
                tensor(&[EXPERTS, INTER, HIDDEN], seed + 6),
            );
            w.insert(
                format!("{moe}.experts.down_proj.weight"),
                tensor(&[EXPERTS, HIDDEN, INTER], seed + 7),
            );
            w.insert(
                format!("{moe}.shared_expert.gate_proj.weight"),
                tensor(&[INTER, HIDDEN], seed + 8),
            );
            w.insert(
                format!("{moe}.shared_expert.up_proj.weight"),
                tensor(&[INTER, HIDDEN], seed + 9),
            );
            w.insert(
                format!("{moe}.shared_expert.down_proj.weight"),
                tensor(&[HIDDEN, INTER], seed + 10),
            );

            w.insert(format!("{prefix}.input_layernorm.weight"), ones(&[HIDDEN]));
            w.insert(
                format!("{prefix}.post_attention_layernorm.weight"),
                ones(&[HIDDEN]),
            );
        }
        w
    }

    fn insert_dense_mlp(weights: &mut WeightMap, prefix: &str, width: i32) {
        for proj in ["gate_proj", "up_proj"] {
            weights.insert(format!("{prefix}.{proj}.weight"), ones(&[width, HIDDEN]));
        }
        weights.insert(format!("{prefix}.down_proj.weight"), ones(&[HIDDEN, width]));
    }

    // Supply both sets of projections so the selected layer kind depends only
    // on the deserialized config, even when it disagrees with the stride.
    fn load_moe_schedule(step: Option<usize>, listed: Option<&[u64]>) -> Result<Vec<bool>, String> {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut config = synthetic_config(LAYERS);
        if let Some(step) = step {
            config["interleave_moe_layer_step"] = serde_json::json!(step);
        }
        if let Some(listed) = listed {
            config["moe_layers"] = serde_json::json!(listed);
        }
        let args = serde_json::from_value(config).expect("synthetic Llama 4 config must parse");
        let mut weights = synthetic_weights(LAYERS);
        for layer in 0..LAYERS {
            let prefix = format!("language_model.model.layers.{layer}.feed_forward");
            insert_dense_mlp(&mut weights, &prefix, INTER);
        }
        let model = Llama4CxxModel::from_weights(&weights, &args)?;
        Ok(model
            .layers
            .iter()
            .map(|layer| matches!(layer.feed_forward, FeedForward::MoE(_)))
            .collect())
    }

    /// Transformers' `Llama4TextConfig` and `Llama4TextDecoderLayer` use
    /// membership in `moe_layers` even when it overrides the entire stride.
    #[test]
    fn llama4_moe_layers_override_the_stride() {
        assert_eq!(
            load_moe_schedule(Some(1), Some(&[0, 2])).unwrap(),
            [true, false, true, false]
        );
        assert_eq!(
            load_moe_schedule(Some(1), Some(&[])).unwrap(),
            [false; LAYERS]
        );
    }

    /// vLLM's Llama 4 zero-step convention, shared with OpenXLA through
    /// `mlxcel_model_spec::llama4::moe_layer_mask`, leaves every layer dense.
    #[test]
    fn llama4_zero_step_without_moe_layers_is_dense() {
        assert_eq!(load_moe_schedule(Some(0), None).unwrap(), [false; LAYERS]);
    }

    /// Transformers' `Llama4TextConfig` only derives indices from the step
    /// when there is no explicit `moe_layers` list.
    #[test]
    fn llama4_moe_layers_override_a_zero_step() {
        assert_eq!(
            load_moe_schedule(Some(0), Some(&[1, 3])).unwrap(),
            [false, true, false, true]
        );
    }

    /// Transformers' `Llama4TextConfig` defaults the interleave step to one.
    #[test]
    fn llama4_missing_moe_step_defaults_to_one() {
        assert_eq!(load_moe_schedule(None, None).unwrap(), [true; LAYERS]);
        assert_eq!(
            load_moe_schedule(Some(2), None).unwrap(),
            [false, true, false, true]
        );
    }

    /// As in OpenXLA, `mlxcel_model_spec::llama4::moe_layer_mask` rejects
    /// indices outside the decoder instead of silently ignoring the list.
    #[test]
    fn llama4_rejects_out_of_range_moe_layers() {
        let err = load_moe_schedule(Some(1), Some(&[7])).unwrap_err();
        assert!(err.contains("moe_layers") && err.contains('7'), "{err}");
    }

    /// Transformers' `Llama4TextDecoderLayer` names the dense MLP
    /// `feed_forward`. Older mlxcel loaders looked under `mlp`.
    #[test]
    fn llama4_dense_mlp_prefers_feed_forward_and_accepts_legacy_mlp() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let args = synthetic_args(1);
        let prefix = "language_model.model.layers.0";
        let mut weights = WeightMap::new();
        for (name, width) in [("mlp", INTER), ("feed_forward", 2 * INTER)] {
            insert_dense_mlp(&mut weights, &format!("{prefix}.{name}"), width);
            let mlp = MLP::from_weights(&weights, &args, prefix).unwrap();
            assert_eq!(
                mlxcel_core::array_shape(&mlp.gate_proj.dequantized_weight()),
                [width, HIDDEN],
                "expected {name} projections"
            );
        }
    }

    pub(super) fn build_wrapper() -> Pooled<Llama4Wrapper> {
        build_wrapper_with_layers(LAYERS)
    }

    pub(crate) fn build_raw_wrapper() -> Llama4Wrapper {
        let args = synthetic_args(LAYERS);
        let weights = synthetic_weights(LAYERS);
        Llama4Wrapper::new(
            Llama4CxxModel::from_weights(&weights, &args).expect("synthetic Llama 4 must load"),
        )
    }

    fn build_wrapper_with_layers(layers: usize) -> Pooled<Llama4Wrapper> {
        let args = synthetic_args(layers);
        let weights = synthetic_weights(layers);
        Pooled::new(Llama4Wrapper::new(
            Llama4CxxModel::from_weights(&weights, &args).expect("synthetic Llama 4 must load"),
        ))
    }

    fn kv(start: i32, n: i32, base: f32) -> UniquePtr<MlxArray> {
        let mut data = Vec::with_capacity((KV_HEADS * n * HEAD_DIM) as usize);
        for h in 0..KV_HEADS {
            for t in 0..n {
                for d in 0..HEAD_DIM {
                    data.push(base + (h as f32) * 100.0 + ((start + t) as f32) * 10.0 + (d as f32));
                }
            }
        }
        mlxcel_core::from_slice_f32(&data, &[1, KV_HEADS, n, HEAD_DIM])
    }

    pub(super) fn to_vec_f32(arr: &MlxArray) -> Vec<f32> {
        let arr_f32 = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&arr_f32);
        mlxcel_core::array_to_raw_bytes(&arr_f32)
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    pub(super) fn ids(range: std::ops::Range<i32>) -> Vec<i32> {
        range.map(|i| i.rem_euclid(VOCAB - 1) + 1).collect()
    }

    pub(super) fn prefill(wrapper: &Pooled<Llama4Wrapper>, seq: SequenceId, tokens: &[i32]) {
        wrapper.prepare_sequence_state(seq);
        let prompt = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let _ = wrapper.forward_with_sequence_id(&prompt, Some(seq), &mut [], None);
    }

    pub(super) fn decode(wrapper: &Pooled<Llama4Wrapper>, seq: SequenceId, token: i32) -> Vec<f32> {
        let input = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
        let logits = wrapper.forward_with_sequence_id(&input, Some(seq), &mut [], None);
        to_vec_f32(logits.as_ref().expect("logits"))
    }

    #[test]
    fn llama4_chunked_cache_round_trips_through_a_snapshot() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut source = Llama4Cache::Chunked(ChunkedKVCache::new(CHUNK));
        if let Llama4Cache::Chunked(cache) = &mut source {
            let _ = cache.update_and_fetch(kv(0, 20, 0.0), kv(0, 20, 10_000.0));
            cache.maybe_trim_front();
            assert_eq!(cache.start_position, 12);
            assert_eq!(cache.offset, 20);
        }

        let mut snapshot = ModelStateSnapshot::new("llama4", 20);
        source
            .snapshot_into(&mut snapshot, "layer0")
            .expect("chunked snapshot must succeed");
        assert!(snapshot.tensor("layer0.chunked.keys").is_some());

        let mut restored = Llama4Cache::Chunked(ChunkedKVCache::new(CHUNK));
        restored
            .restore_from(&snapshot, "layer0")
            .expect("chunked restore must succeed");
        assert_eq!(restored.offset(), 20);
        assert_eq!(restored.start_position(), 12);

        let (source_k, source_v) = source.update_and_fetch(kv(20, 1, 0.0), kv(20, 1, 10_000.0));
        let (restored_k, restored_v) =
            restored.update_and_fetch(kv(20, 1, 0.0), kv(20, 1, 10_000.0));
        assert!(mlxcel_core::item_bool(&mlxcel_core::array_equal(
            &restored_k,
            &source_k,
            false
        )));
        assert!(mlxcel_core::item_bool(&mlxcel_core::array_equal(
            &restored_v,
            &source_v,
            false
        )));
    }

    #[test]
    fn llama4_regular_cache_round_trips_through_a_snapshot() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut source = Llama4Cache::Regular(KVCache::new());
        source.update_and_fetch(kv(0, 12, 0.0), kv(0, 12, 10_000.0));

        let mut snapshot = ModelStateSnapshot::new("llama4", 12);
        source
            .snapshot_into(&mut snapshot, "layer3")
            .expect("standard snapshot must succeed");
        assert!(snapshot.tensor("layer3.standard.keys").is_some());

        let mut restored = Llama4Cache::Regular(KVCache::new());
        restored
            .restore_from(&snapshot, "layer3")
            .expect("standard restore must succeed");
        assert_eq!(restored.offset(), 12);

        let (source_k, _) = source.update_and_fetch(kv(12, 1, 0.0), kv(12, 1, 10_000.0));
        let (restored_k, _) = restored.update_and_fetch(kv(12, 1, 0.0), kv(12, 1, 10_000.0));
        assert!(mlxcel_core::item_bool(&mlxcel_core::array_equal(
            &restored_k,
            &source_k,
            false
        )));
    }

    #[test]
    fn llama4_truncation_declines_once_the_chunked_front_is_trimmed() {
        let mut untrimmed = Llama4Cache::Chunked(ChunkedKVCache::new(CHUNK));
        untrimmed.update_and_fetch(kv(0, 6, 0.0), kv(0, 6, 10_000.0));
        untrimmed.maybe_trim_front();
        let mut before = ModelStateSnapshot::new("llama4", 6);
        untrimmed
            .snapshot_into(&mut before, "layer0")
            .expect("snapshot");
        assert!(Llama4Cache::snapshot_truncatable_to(&before, "layer0", 4));

        let mut trimmed = Llama4Cache::Chunked(ChunkedKVCache::new(CHUNK));
        trimmed.update_and_fetch(kv(0, 20, 0.0), kv(0, 20, 10_000.0));
        trimmed.maybe_trim_front();
        let mut after = ModelStateSnapshot::new("llama4", 20);
        trimmed
            .snapshot_into(&mut after, "layer0")
            .expect("snapshot");
        assert!(!Llama4Cache::snapshot_truncatable_to(&after, "layer0", 4));
    }

    /// Issue #2790: the chunked layers build `ChunkedKVCache`s, which store
    /// FP16 whatever the table says, so under `int8` only the full-attention
    /// layers (by default every fourth: 3 and 7 of 8) report `Int8`.
    #[test]
    fn llama4_chunked_layers_report_fp16_storage_under_int8() {
        let wrapper = build_wrapper_with_layers(8);
        wrapper.set_kv_cache_layer_modes(vec![KVCacheMode::Int8; 8]);
        let expected: Vec<_> = (0..8)
            .map(|layer| {
                Some(if layer % 4 == 3 {
                    KVCacheMode::Int8
                } else {
                    KVCacheMode::Fp16
                })
            })
            .collect();
        assert_eq!(wrapper.kv_cache_storage_modes(), Some(expected));
    }

    /// The NoPE schedule and the q/k norm eps come from the config (issue
    /// #4245): transformers' `Llama4TextAttention` reads
    /// `config.no_rope_layers[layer_idx]` and builds
    /// `Llama4TextL2Norm(config.rms_norm_eps)`, and Meta's `model.py` takes
    /// `nope_layer_interval` and `norm_eps` from its `ModelArgs`. mlx-lm
    /// hard-codes every fourth layer and 1e-6. The OpenXLA reader's
    /// `llama4_tests` expect the same layer sets.
    #[test]
    fn llama4_layer_schedule_and_qk_norm_eps_follow_the_config() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let build = |edit: &dyn Fn(&mut TextArgs)| {
            let mut args = synthetic_args(4);
            args.use_qk_norm = true;
            args.rms_norm_eps = 1e-3;
            edit(&mut args);
            Llama4CxxModel::from_weights(&synthetic_weights(4), &args)
        };
        let rope = |model: &Llama4CxxModel| -> Vec<bool> {
            model.layers.iter().map(|l| l.self_attn.use_rope).collect()
        };

        let default = build(&|_| {}).expect("loads");
        assert_eq!(rope(&default), [true, true, true, false]);
        let interval = build(&|args| args.no_rope_layer_interval = Some(2)).expect("loads");
        assert_eq!(rope(&interval), [true, false, true, false]);
        let listed = build(&|args| {
            args.no_rope_layer_interval = Some(2);
            args.no_rope_layers = Some(vec![0, 1, 1, 0]);
        })
        .expect("loads");
        assert_eq!(rope(&listed), [false, true, true, false], "the list wins");
        for layer in &listed.layers {
            assert_eq!(layer.self_attn.qk_norm_eps, 1e-3);
            assert_eq!(layer.self_attn.use_qk_norm, layer.self_attn.use_rope);
            assert_eq!(layer.chunked, layer.self_attn.use_rope);
        }
        let typed = build(&|args| {
            args.layer_types = Some(
                ["full_attention", "chunked_attention"]
                    .iter()
                    .cycle()
                    .take(4)
                    .map(ToString::to_string)
                    .collect(),
            );
        })
        .expect("loads");
        let chunked: Vec<bool> = typed.layers.iter().map(|l| l.chunked).collect();
        assert_eq!(chunked, [false, true, false, true]);

        for edit in [
            (&|args: &mut TextArgs| args.no_rope_layers = Some(vec![1, 0]))
                as &dyn Fn(&mut TextArgs),
            &|args| args.no_rope_layer_interval = Some(0),
        ] {
            assert!(build(edit).is_err());
        }

        // With a full-attention layer 0, decoding past the chunked caches'
        // front trim still matches a prefill of the same tokens.
        let wrapper = Pooled::new(Llama4Wrapper::new(listed));
        let tokens = ids(0..(CHUNK * 2 + 3));
        let (head, tail) = tokens.split_at(tokens.len() - 5);
        prefill(&wrapper, SequenceId::from_raw(1), head);
        let (mut stepped, mut whole) = (Vec::new(), Vec::new());
        for &token in tail {
            stepped = decode(&wrapper, SequenceId::from_raw(1), token);
        }
        prefill(
            &wrapper,
            SequenceId::from_raw(2),
            &tokens[..tokens.len() - 1],
        );
        whole.extend(decode(
            &wrapper,
            SequenceId::from_raw(2),
            tokens[tokens.len() - 1],
        ));
        for (s, w) in stepped.iter().zip(&whole) {
            assert!((s - w).abs() < 2e-3, "{s} != {w}");
        }
    }

    #[test]
    fn llama4_declares_snapshot_reuse() {
        assert!(build_wrapper().supports_snapshot_reuse());
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn snapshot_restore_matches_cold_decode() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        // 20 prefill tokens past an 8-token chunk means the chunked layers
        // have already trimmed their front when the snapshot is taken, which
        // is the state an exact restore has to reproduce.
        let cold = build_wrapper();
        let seq_cold = SequenceId::from_raw(SEQ_BASE + 11);
        prefill(&cold, seq_cold, &ids(0..20));
        for token in ids(20..24) {
            let _ = decode(&cold, seq_cold, token);
        }

        let snapshot = cold
            .snapshot_sequence_state(seq_cold, 24)
            .expect("Llama 4 must donate a non-empty snapshot");
        assert_eq!(snapshot.family(), "llama4");

        let restored = build_wrapper();
        let seq_restored = SequenceId::from_raw(SEQ_BASE + 12);
        restored.prepare_sequence_state(seq_restored);
        restored
            .restore_sequence_state(seq_restored, &snapshot)
            .expect("Llama 4 must restore its own snapshot");

        for token in ids(24..28) {
            let reference = decode(&cold, seq_cold, token);
            let got = decode(&restored, seq_restored, token);
            assert_eq!(got.len(), reference.len());
            for (i, (&g, &w)) in got.iter().zip(reference.iter()).enumerate() {
                let abs = (g - w).abs();
                let rel = abs / w.abs().max(1.0);
                assert!(
                    abs < 1e-3 || rel < 1e-3,
                    "logit[{i}] differs after Llama 4 snapshot restore: restored={g}, reference={w}, abs={abs}, rel={rel}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn a_foreign_family_snapshot_is_refused() {
        let wrapper = build_wrapper();
        let foreign = ModelStateSnapshot::new("gemma3", 4);
        let err = wrapper
            .restore_sequence_state(SequenceId::from_raw(SEQ_BASE + 13), &foreign)
            .expect_err("a Gemma 3 snapshot must not land in Llama 4");
        assert!(err.contains("gemma3"), "unexpected error: {err}");
        assert!(!wrapper.snapshot_truncatable_to(&foreign, 2));
    }

    #[test]
    #[ignore = "requires serial MLX execution"]
    fn a_quantized_dense_layer_declines_the_restore() {
        // Only the dense (`Regular`) layer carries a mode: the chunked layers
        // ignore `set_kv_cache_layer_modes` outright, because `ChunkedKVCache`
        // has no quantized variant. This exercises the one layer in the
        // fixture that can actually disagree on mode.
        let cold = build_wrapper();
        let seq_cold = SequenceId::from_raw(SEQ_BASE + 14);
        prefill(&cold, seq_cold, &ids(0..6));
        let snapshot = cold
            .snapshot_sequence_state(seq_cold, 6)
            .expect("Llama 4 must donate a non-empty snapshot");

        let quantized = build_wrapper();
        quantized.set_kv_cache_layer_modes(vec![KVCacheMode::Int8; LAYERS]);
        let err = quantized
            .restore_sequence_state(SequenceId::from_raw(SEQ_BASE + 15), &snapshot)
            .expect_err("an Fp16 snapshot must not land in an Int8-configured dense layer");
        assert!(
            err.contains("does not match configured cache mode"),
            "unexpected error: {err}"
        );
    }

    /// Issue #3100: the chunked layers run their prefill per query chunk over
    /// the cache's own keys. A prompt prefilled in one pass and the same
    /// prompt split mid-chunk (5 + 15 tokens, the second piece starting
    /// behind cached keys of its chunk and crossing two chunk boundaries)
    /// must decode the same next-token logits.
    /// A one-row prefill wider than the attention chunk hands the chunked
    /// layers no dense `[L, S]` mask: `ChunkedKVCache::attend` splits it per
    /// query chunk in MLX's causal mode (#3100). A Scout prefill past 8192
    /// relies on this to stay near the weights (#3132). Batched rows keep the
    /// array mask.
    #[test]
    fn a_one_row_prefill_past_the_chunk_builds_no_dense_chunk_mask() {
        let wrapper = build_wrapper();
        let model = &wrapper.model;
        let caches = model.make_llama4_caches();
        let len = 2 * CHUNK + 3;
        assert!(model.chunked_prefill_mask(len, 1, &caches).is_none());
        assert!(model.chunked_prefill_mask(len, 2, &caches).is_some());
    }

    /// The chunked mask spans the keys a chunked layer still holds. A
    /// full-attention layer 0 is never trimmed, so its cache must not size the
    /// mask (issue #4245).
    #[test]
    fn the_chunk_mask_follows_a_trimmed_cache_behind_a_full_layer_0() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let mut args = synthetic_args(2);
        args.layer_types = Some(vec!["full_attention".into(), "chunked_attention".into()]);
        let model = Llama4CxxModel::from_weights(&synthetic_weights(2), &args).expect("loads");
        let mut caches = model.make_llama4_caches();
        let len = CHUNK + 3;
        let prompt: Vec<i32> = (0..2 * len).map(|i| i % VOCAB).collect();
        let prompt = mlxcel_core::from_slice_i32(&prompt, &[2, len]);
        let _ = model.forward_igqa(&prompt, &mut caches, None);
        caches[1].maybe_trim_front();
        assert_eq!(caches[0].start_position(), 0);
        let start = caches[1].start_position();
        assert!(start > 0, "the chunked cache was trimmed");

        let mask = model.chunked_prefill_mask(3, 2, &caches).expect("a mask");
        let shape = mlxcel_core::array_shape(&mask);
        assert_eq!(shape[shape.len() - 2..], [3, len + 3 - start]);
    }

    #[test]
    fn a_mid_chunk_split_prefill_matches_the_single_pass() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let whole = build_wrapper();
        let seq_whole = SequenceId::from_raw(SEQ_BASE + 16);
        prefill(&whole, seq_whole, &ids(0..20));

        let split = build_wrapper();
        let seq_split = SequenceId::from_raw(SEQ_BASE + 17);
        prefill(&split, seq_split, &ids(0..5));
        let rest = ids(5..20);
        let rest = mlxcel_core::from_slice_i32(&rest, &[1, rest.len() as i32]);
        let _ = split.forward_with_sequence_id(&rest, Some(seq_split), &mut [], None);

        for token in ids(20..23) {
            let want = decode(&whole, seq_whole, token);
            let got = decode(&split, seq_split, token);
            assert_eq!(got.len(), want.len());
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() < 1e-4,
                    "logit[{i}] differs between split and single-pass prefill: {g} vs {w}"
                );
            }
        }
    }

    /// Issue #3105: a decode step whose context crosses a chunk boundary
    /// attends only to its own chunk, as mlx-lm's per-forward `chunk_mask`
    /// does. The reference is one maskless prefill of the whole sequence from
    /// an empty cache, whose per-position logits apply that rule (#3100; the
    /// dense-mask agreement is pinned in `llama4_helpers_tests`). Token by
    /// token decode from a 5-token prompt runs positions 5..24 over chunks
    /// [0, 8), [8, 16) and [16, 24), with the front trim leaving keys of the
    /// previous chunk in the visible window from position 8 on. Before the
    /// fix every decode position from 8 on attended over those keys too.
    #[test]
    fn decode_across_chunk_boundaries_matches_the_one_pass_prefill() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let total = 3 * CHUNK;
        let tokens = ids(0..total);
        let vocab = VOCAB as usize;

        let whole = build_wrapper();
        let seq_whole = SequenceId::from_raw(SEQ_BASE + 18);
        whole.prepare_sequence_state(seq_whole);
        let prompt = mlxcel_core::from_slice_i32(&tokens, &[1, total]);
        let logits = whole.forward_with_sequence_id(&prompt, Some(seq_whole), &mut [], None);
        assert_eq!(mlxcel_core::array_shape(&logits), vec![1, total, VOCAB]);
        let want = to_vec_f32(&logits);

        let stepped = build_wrapper();
        let seq_step = SequenceId::from_raw(SEQ_BASE + 19);
        let prompt_len = 5;
        prefill(&stepped, seq_step, &tokens[..prompt_len]);
        let mut worst = (0.0f32, 0usize);
        for (pos, &token) in tokens.iter().enumerate().skip(prompt_len) {
            let got = decode(&stepped, seq_step, token);
            let row = &want[pos * vocab..(pos + 1) * vocab];
            let diff = got
                .iter()
                .zip(row)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0f32, f32::max);
            if diff > worst.0 {
                worst = (diff, pos);
            }
        }
        assert!(
            worst.0 < 1e-4,
            "decode at position {} differs from the one-pass prefill by {} (chunk {CHUNK})",
            worst.1,
            worst.0
        );
    }
}

// -----------------------------------------------------------------
// The cache-owned attention entry (issue #2172, ADR 0008 / ADR 0009).
//
// `CxxAttention::forward_llama4` used to spell out `update_and_fetch` plus a
// three-way SDPA choice, and the batched decode selected a dense-pointer paged
// kernel from the scheduler's `DecodeBatchContext`. Both now hand the
// projected Q/K/V to `Llama4Cache::attend` (`ChunkedKVCache::attend` for an
// iGQA chunked layer, `KVCache::attend` for a dense one). The first module
// pins that the entry runs the same ops the block ran for FP16 storage, bit
// for bit, prefill and decode inside one chunk; the second pins the
// batched decode of the synthetic model against single-row decode.
mod cache_attend_entry {
    use super::super::Llama4Cache;
    use mlxcel_core::cache::{KVCacheMode, KvAttention};
    use mlxcel_core::layers::{ChunkedKVCache, KVCache};
    use mlxcel_core::{MlxArray, UniquePtr};

    const HEADS: i32 = 2;
    const KV_HEADS: i32 = 1;
    const DIM: i32 = 4;
    const SCALE: f32 = 0.5;

    struct Rng(u64);

    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }
        fn array(&mut self, shape: &[i32]) -> UniquePtr<MlxArray> {
            let n: usize = shape.iter().map(|d| *d as usize).product();
            let data: Vec<f32> = (0..n).map(|_| self.next_f32()).collect();
            let f32_arr = mlxcel_core::from_slice_f32(&data, shape);
            mlxcel_core::astype(&f32_arr, mlxcel_core::dtype::FLOAT16)
        }
        fn step(
            &mut self,
            len: i32,
        ) -> (
            UniquePtr<MlxArray>,
            UniquePtr<MlxArray>,
            UniquePtr<MlxArray>,
        ) {
            (
                self.array(&[1, HEADS, len, DIM]),
                self.array(&[1, KV_HEADS, len, DIM]),
                self.array(&[1, KV_HEADS, len, DIM]),
            )
        }
    }

    fn to_vec_f32(arr: &MlxArray) -> Vec<f32> {
        let arr_f32 = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&arr_f32);
        mlxcel_core::array_to_raw_bytes(&arr_f32)
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    /// What `forward_llama4` did before #2172, verbatim.
    fn block_reference(
        cache: &mut Llama4Cache,
        q: &MlxArray,
        k: UniquePtr<MlxArray>,
        v: UniquePtr<MlxArray>,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let l = mlxcel_core::array_shape(q)[2];
        let (cache_k, cache_v) = cache.update_and_fetch(k, v);
        if l > 1 && mask.is_none() {
            mlxcel_core::causal_attention(q, &cache_k, &cache_v, SCALE, 0.0, 0)
        } else if let Some(m) = mask {
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    q,
                    &cache_k,
                    &cache_v,
                    SCALE,
                    m as *const _,
                    0.0,
                    0,
                )
            }
        } else {
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    q,
                    &cache_k,
                    &cache_v,
                    SCALE,
                    std::ptr::null(),
                    0.0,
                    0,
                )
            }
        }
    }

    fn assert_entry_matches_block(
        mut got: Llama4Cache,
        mut want: Llama4Cache,
        prefill: i32,
        decode_steps: usize,
        label: &str,
    ) {
        let mut rng = Rng(0x0002_1729 | 1);
        let (q, k, v) = rng.step(prefill);
        let (k2, v2) = (mlxcel_core::copy(&k), mlxcel_core::copy(&v));
        let a = got.attend(&q, k, v, SCALE, None);
        let b = block_reference(&mut want, &q, k2, v2, None);
        assert_eq!(to_vec_f32(&a), to_vec_f32(&b), "{label}: prefill differs");
        for i in 0..decode_steps {
            // The per-step front trim the model runs on its chunked layers.
            got.maybe_trim_front();
            want.maybe_trim_front();
            let (q, k, v) = rng.step(1);
            let (k2, v2) = (mlxcel_core::copy(&k), mlxcel_core::copy(&v));
            let a = got.attend(&q, k, v, SCALE, None);
            let b = block_reference(&mut want, &q, k2, v2, None);
            assert_eq!(
                to_vec_f32(&a),
                to_vec_f32(&b),
                "{label}: decode {i} differs"
            );
            assert_eq!(
                (got.offset(), got.start_position()),
                (want.offset(), want.start_position()),
                "{label}: cursors at {i}"
            );
        }
    }

    /// Inside one chunk the chunked entry is the block's route op for op.
    /// Across a chunk boundary it deliberately is not: a decode step there
    /// skips the previous chunk's keys (#3105), pinned against mlx-lm's chunk
    /// mask in `mlxcel_core::cache::attend_tests` and against the one-pass
    /// prefill in `snapshot_prompt_cache`.
    #[test]
    fn chunked_fp16_layer_takes_the_route_the_block_ran_inside_one_chunk() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let chunk = 16;
        assert_entry_matches_block(
            Llama4Cache::Chunked(ChunkedKVCache::new(chunk)),
            Llama4Cache::Chunked(ChunkedKVCache::new(chunk)),
            6,
            5,
            "chunked fp16",
        );
    }

    #[test]
    fn dense_fp16_layer_takes_the_route_the_block_ran() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        assert_entry_matches_block(
            Llama4Cache::Regular(KVCache::new()),
            Llama4Cache::Regular(KVCache::new()),
            6,
            4,
            "dense fp16",
        );
    }

    /// Int8 storage has no dequant-first decode variant, so a dense Int8
    /// layer still runs `update_and_fetch` plus SDPA, op for op.
    #[test]
    fn dense_int8_layer_takes_the_route_the_block_ran() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        assert_entry_matches_block(
            Llama4Cache::Regular(KVCache::new_with_mode(KVCacheMode::Int8)),
            Llama4Cache::Regular(KVCache::new_with_mode(KVCacheMode::Int8)),
            6,
            4,
            "dense int8",
        );
    }
}

mod batched_decode_entry {
    use super::snapshot_prompt_cache::*;

    crate::models::last_row_logits_harness::last_row_case!(
        llama4_last_row_logits,
        build_wrapper,
        embeddings
    );
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::LanguageModel;
    use mlxcel_core::layers::KVCache;

    const SEQ_BASE: u64 = 2_172_100;

    /// Batched decode (`forward_batched_with_ids`, the entry `Engine::step`
    /// takes for `B > 1`) of two sequences whose chunked layers have trimmed
    /// their front agrees with single-row decode of twin sequences. The RoPE
    /// layers take the batched-projection route (`forward_batched_decode_rows`),
    /// the NoPE layer the per-row block; both attend through
    /// `Llama4Cache::attend`.
    #[test]
    fn batched_decode_matches_single_row_decode_past_the_chunk() {
        let _guard = crate::models::embedding_test_support::mlx_test_guard();
        let wrapper = build_wrapper();
        let vocab = VOCAB as usize;
        let prompts = [ids(0..20), ids(4..17)];
        let batched = [
            SequenceId::from_raw(SEQ_BASE + 1),
            SequenceId::from_raw(SEQ_BASE + 2),
        ];
        let single = [
            SequenceId::from_raw(SEQ_BASE + 3),
            SequenceId::from_raw(SEQ_BASE + 4),
        ];
        for row in 0..2 {
            prefill(&wrapper, batched[row], &prompts[row]);
            prefill(&wrapper, single[row], &prompts[row]);
        }

        for (step, pair) in [(1, 2), (5, 7), (3, 3)].into_iter().enumerate() {
            let want = [
                decode(&wrapper, single[0], pair.0),
                decode(&wrapper, single[1], pair.1),
            ];
            let input = mlxcel_core::from_slice_i32(&[pair.0, pair.1], &[2, 1]);
            let mut c0: Vec<KVCache> = Vec::new();
            let mut c1: Vec<KVCache> = Vec::new();
            let mut batch_caches = [c0.as_mut_slice(), c1.as_mut_slice()];
            let logits = wrapper.forward_batched_with_ids(
                &input,
                Some(&batched[..]),
                &mut batch_caches,
                None,
            );
            assert_eq!(mlxcel_core::array_shape(&logits), vec![2, 1, VOCAB]);
            let got = to_vec_f32(&logits);
            for row in 0..2 {
                for (i, (&g, &w)) in got[row * vocab..(row + 1) * vocab]
                    .iter()
                    .zip(want[row].iter())
                    .enumerate()
                {
                    let abs = (g - w).abs();
                    let rel = abs / w.abs().max(1.0);
                    assert!(
                        abs < 1e-3 || rel < 1e-3,
                        "step {step} row {row} logit[{i}]: batched={g}, single={w}, abs={abs}, rel={rel}"
                    );
                }
            }
        }
    }
}

pub(crate) use snapshot_prompt_cache::build_raw_wrapper as synthetic_llama4_wrapper;

#[path = "llama4_layer_state_tests.rs"]
mod layer_state_tests;
