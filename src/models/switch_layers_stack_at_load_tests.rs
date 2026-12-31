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

//! Per-expert MoE planes are stacked while the checkpoint loads, not inside the
//! first forward (issue #4211).
//!
//! The four families here stack in the three ways the tree has: Mixtral and
//! DeepSeek v1 leave it to a loader that borrows the weight map, OLMoE drains
//! the map in a loop of its own, and PhiMoE builds a second map from the first.
//! `nemotron_h_cascade3_tests.rs` covers the shared drain on a whole model.
//!
//! Everything goes through loaders and sanitizers that are older than the fix,
//! so the same fixtures can measure the first forward on an unpatched tree.
//! Keep the drain test independent of the helper's return type.

use std::path::{Path, PathBuf};

use mlxcel_core::generate::LanguageModel;
use mlxcel_core::{MlxArray, UniquePtr};
use safetensors::tensor::{Dtype, TensorView};
use serde_json::{Value, json};

use crate::models::embedding_test_support::{Rng, max_abs_diff, mlx_test_guard, temp_dir, to_vec};
use crate::models::{DeepSeekModel, MixtralModel, OlmoeModel, PhiMoeModel};

const LAYERS: usize = 2;
const EXPERTS: usize = 8;
const HIDDEN: usize = 64;
const VOCAB: usize = 32;

/// One tensor of a checkpoint: name, shape and row-major values.
type Tensor = (String, Vec<usize>, Vec<f32>);

#[derive(Clone, Copy, Debug)]
enum Layout {
    /// `experts.{e}.{proj}`, one tensor per expert.
    PerExpert,
    /// `switch_mlp.{proj}`, as an MLX conversion ships it.
    Stacked,
}

/// A family as its checkpoint names it.
struct Family {
    model_type: &'static str,
    /// The module of a layer that holds the router and the experts.
    moe: &'static str,
    /// Per-expert names of the gate, up and down projections.
    per_expert: [&'static str; 3],
    /// Names of the same projections in the stacked layout.
    stacked: [&'static str; 3],
    load: fn(&Path) -> Result<Box<dyn LanguageModel>, String>,
}

const SWIGLU: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
const MIXTRAL: [&str; 3] = ["w1", "w3", "w2"];

fn mixtral() -> Family {
    Family {
        model_type: "mixtral",
        moe: "block_sparse_moe",
        per_expert: MIXTRAL,
        stacked: MIXTRAL,
        load: |dir| MixtralModel::load(dir).map(|(model, _)| boxed(model)),
    }
}

fn deepseek() -> Family {
    Family {
        model_type: "deepseek",
        moe: "mlp",
        per_expert: SWIGLU,
        stacked: SWIGLU,
        load: |dir| DeepSeekModel::load(dir).map(|(model, _)| boxed(model)),
    }
}

fn olmoe() -> Family {
    Family {
        model_type: "olmoe",
        moe: "mlp",
        per_expert: SWIGLU,
        stacked: SWIGLU,
        load: |dir| OlmoeModel::load(dir).map(|(model, _)| boxed(model)),
    }
}

fn phimoe() -> Family {
    Family {
        model_type: "phimoe",
        moe: "block_sparse_moe",
        per_expert: MIXTRAL,
        stacked: SWIGLU,
        load: |dir| PhiMoeModel::load(dir).map(|(model, _)| boxed(model)),
    }
}

fn phimoe_swiglu() -> Family {
    Family {
        per_expert: SWIGLU,
        ..phimoe()
    }
}

fn boxed<M: LanguageModel + 'static>(model: M) -> Box<dyn LanguageModel> {
    Box::new(model)
}

impl Family {
    /// One config the four families all parse: each reads its own spelling of
    /// the expert count and width and ignores the others.
    fn config(&self, ffn: usize) -> Value {
        json!({
            "model_type": self.model_type,
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": ffn,
            "moe_intermediate_size": ffn,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 256,
            "num_local_experts": EXPERTS,
            "num_experts": EXPERTS,
            "n_routed_experts": EXPERTS,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
        })
    }

    fn tensors(&self, layout: Layout, ffn: usize) -> Vec<Tensor> {
        let mut rng = Rng::new(0x4211);
        let mut out: Vec<Tensor> = Vec::new();
        let mut random = |out: &mut Vec<Tensor>, name: String, shape: &[usize]| {
            let values = rng.values(shape.iter().product(), 0.2);
            out.push((name, shape.to_vec(), values));
        };
        let ones = |name: String| (name, vec![HIDDEN], vec![1.0; HIDDEN]);

        random(
            &mut out,
            "model.embed_tokens.weight".into(),
            &[VOCAB, HIDDEN],
        );
        random(&mut out, "lm_head.weight".into(), &[VOCAB, HIDDEN]);
        out.push(ones("model.norm.weight".into()));
        for layer in 0..LAYERS {
            let prefix = format!("model.layers.{layer}");
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                random(
                    &mut out,
                    format!("{prefix}.self_attn.{proj}.weight"),
                    &[HIDDEN, HIDDEN],
                );
            }
            // Only OLMoE reads the two attention norms.
            for norm in [
                "self_attn.q_norm",
                "self_attn.k_norm",
                "input_layernorm",
                "post_attention_layernorm",
            ] {
                out.push(ones(format!("{prefix}.{norm}.weight")));
            }
            let moe = format!("{prefix}.{}", self.moe);
            random(&mut out, format!("{moe}.gate.weight"), &[EXPERTS, HIDDEN]);
            for slot in 0..3 {
                let shape = if slot == 2 {
                    [HIDDEN, ffn]
                } else {
                    [ffn, HIDDEN]
                };
                // Drawn in one order for both layouts, so the two checkpoints
                // hold the same experts.
                let mut experts: Vec<Tensor> = Vec::new();
                for e in 0..EXPERTS {
                    let name = format!("{moe}.experts.{e}.{}.weight", self.per_expert[slot]);
                    random(&mut experts, name, &shape);
                }
                match layout {
                    Layout::PerExpert => out.append(&mut experts),
                    Layout::Stacked => out.push((
                        format!("{moe}.switch_mlp.{}.weight", self.stacked[slot]),
                        vec![EXPERTS, shape[0], shape[1]],
                        experts
                            .into_iter()
                            .flat_map(|(_, _, values)| values)
                            .collect(),
                    )),
                }
            }
        }
        out
    }

    /// Write `tensors` and the config as a model directory.
    fn write(&self, tensors: &[Tensor], ffn: usize, dtype: Dtype) -> PathBuf {
        let bytes: Vec<Vec<u8>> = tensors
            .iter()
            .map(|(_, _, values)| match dtype {
                Dtype::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                // bf16 is the upper half of an f32.
                Dtype::BF16 => values
                    .iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
                other => panic!("the fixtures are f32 or bf16, not {other:?}"),
            })
            .collect();
        let views: Vec<(&str, TensorView<'_>)> = tensors
            .iter()
            .zip(&bytes)
            .map(|((name, shape, _), bytes)| {
                let view = TensorView::new(dtype, shape.clone(), bytes).expect("shape fits");
                (name.as_str(), view)
            })
            .collect();
        let dir = temp_dir(&format!("stack_at_load_{}", self.model_type));
        std::fs::write(dir.join("config.json"), self.config(ffn).to_string()).unwrap();
        safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
        dir
    }
}

fn prompt_logits(model: &dyn LanguageModel) -> UniquePtr<MlxArray> {
    let ids: Vec<i32> = (0..5).map(|i| (i * 7 + 3) % VOCAB as i32).collect();
    let input = mlxcel_core::from_slice_i32(&ids, &[1, 5]);
    let logits = model.forward(&input, &mut model.make_caches(), None);
    mlxcel_core::eval(&logits);
    logits
}

/// The error of a load that has to fail.
fn load_error(family: &Family, tensors: &[Tensor], ffn: usize) -> String {
    let dir = family.write(tensors, ffn, Dtype::F32);
    let loaded = (family.load)(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    loaded
        .err()
        .unwrap_or_else(|| panic!("{}: the load must fail", family.model_type))
}

/// The same experts give the same logits from either layout, so stacking keeps
/// every value, the expert order and the projection each plane belongs to.
#[test]
fn per_expert_and_prestacked_checkpoints_agree() {
    let _guard = mlx_test_guard();
    let ffn = 16;
    for family in [mixtral(), deepseek(), olmoe(), phimoe(), phimoe_swiglu()] {
        let [per_expert, stacked] = [Layout::PerExpert, Layout::Stacked].map(|layout| {
            let dir = family.write(&family.tensors(layout, ffn), ffn, Dtype::F32);
            let model = (family.load)(&dir)
                .unwrap_or_else(|e| panic!("{} {layout:?}: {e}", family.model_type));
            let logits = to_vec(&prompt_logits(&*model));
            let _ = std::fs::remove_dir_all(&dir);
            logits
        });
        assert!(per_expert.iter().chain(&stacked).all(|v| v.is_finite()));
        let diff = max_abs_diff(&per_expert, &stacked);
        assert!(
            diff < 1e-5,
            "{}: the two layouts' logits differ by {diff}",
            family.model_type
        );
    }
}

/// A checkpoint whose experts cannot be stacked is refused under the key at
/// fault, in the last layer as in the first.
#[test]
fn malformed_experts_fail_the_load_by_name() {
    let _guard = mlx_test_guard();
    let ffn = 16;
    let experts = |family: &Family| format!("model.layers.1.{}.experts", family.moe);

    // An expert of another width.
    for family in [mixtral(), deepseek(), olmoe(), phimoe(), phimoe_swiglu()] {
        let key = format!("{}.3.{}.weight", experts(&family), family.per_expert[1]);
        let mut tensors = family.tensors(Layout::PerExpert, ffn);
        let odd = tensors
            .iter_mut()
            .find(|(name, _, _)| *name == key)
            .expect("the fixture has the expert");
        odd.1 = vec![ffn, HIDDEN / 2];
        odd.2.truncate(ffn * HIDDEN / 2);
        let err = load_error(&family, &tensors, ffn);
        assert!(
            err.contains(&key) && err.contains("[16, 32]") && err.contains("[16, 64]"),
            "{err}"
        );
    }

    // A missing interior PhiMoE expert must not renumber later router slots.
    let family = phimoe();
    let missing = "model.layers.1.block_sparse_moe.experts.3.w1.weight";
    let mut tensors = family.tensors(Layout::PerExpert, ffn);
    tensors.retain(|(name, _, _)| name != missing);
    let err = load_error(&family, &tensors, ffn);
    assert!(err.contains(missing), "{err}");

    let family = olmoe();
    let missing = "model.layers.1.mlp.experts.3.up_proj.weight";
    let mut tensors = family.tensors(Layout::PerExpert, ffn);
    tensors.retain(|(name, _, _)| name != missing);
    let err = load_error(&family, &tensors, ffn);
    assert!(err.contains(missing), "{err}");

    // DeepSeek v1 knows how many experts there must be.
    let family = deepseek();
    let last = format!("{}.{}.", experts(&family), EXPERTS - 1);
    let mut tensors = family.tensors(Layout::PerExpert, ffn);
    tensors.retain(|(name, _, _)| !name.starts_with(&last));
    let err = load_error(&family, &tensors, ffn);
    assert!(err.contains("only 7 of the 8 experts"), "{err}");

    // Expert 0 carries scales and expert 1 does not.
    let family = mixtral();
    let mut tensors = family.tensors(Layout::PerExpert, ffn);
    tensors.push((
        format!("{}.0.w1.scales", experts(&family)),
        vec![ffn, 1],
        vec![1.0; ffn],
    ));
    let err = load_error(&family, &tensors, ffn);
    assert!(
        err.contains(&format!("{}.1.w1.scales is missing", experts(&family))),
        "{err}"
    );
}

/// What a load and the first use of its experts allocate. CUDA only: that is
/// where the stacks are evaluated at load, and the counters are process-wide,
/// which only the single-threaded CUDA suite keeps to one test.
#[cfg(feature = "cuda")]
mod cuda {
    use super::*;

    use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
    use mlxcel_core::memory::{active_memory, cache_memory, peak_memory, reset_peak_memory};
    use mlxcel_core::weight_materialize::{MaterializationPolicy, MaterializationScope};
    use mlxcel_core::weights::{WeightMap, load_weights_from_dir};
    use mlxcel_core::{clear_memory_cache, dtype, synchronize_default};

    use crate::models::switch_layers::drain_numbered_expert_planes;
    use crate::models::{DeepSeekV3Model, MellumModel, mimo_v2_weights, mistral4, mixtral};

    /// A stacked plane is 8 experts of 2048 x 64 bf16, 2 MiB; the activations
    /// of a five-token forward are a few hundred KiB.
    const FFN: usize = 2048;
    const PLANE: u64 = (EXPERTS * FFN * HIDDEN * 2) as u64;

    /// A CUDA build also runs on a host without a device and under
    /// `MLXCEL_DEVICE=cpu`. Neither evaluates its stacks at load.
    fn on_cuda() -> bool {
        let gpu = mlxcel_core::default_device_is_gpu();
        let backend = gpu_backend_kind();
        let cuda = gpu && backend == GpuBackendKind::Cuda;
        if !cuda {
            eprintln!(
                "skipping: needs a CUDA GPU as MLX's default device (backend {}, default device \
                 {})",
                backend.display_name(),
                if gpu { "GPU" } else { "CPU" }
            );
        }
        cuda
    }

    /// Bytes above what was in use when the load started, except
    /// `first_forward`, which is above the loaded model.
    #[derive(Debug)]
    struct Cost {
        load_peak: u64,
        cached_after_load: u64,
        resident: u64,
        first_forward: u64,
    }

    /// Load as `load_model` does: the scope is finished once the family loader
    /// has returned and evaluates every checkpoint tensor the model still
    /// refers to, per-expert sources of a lazy stack included.
    fn cost(load: impl FnOnce() -> Result<Box<dyn LanguageModel>, String>) -> Cost {
        synchronize_default();
        clear_memory_cache();
        let base = active_memory();
        reset_peak_memory();
        let scope = MaterializationScope::begin_with(MaterializationPolicy::Eager);
        let model = load().expect("the fixture loads");
        scope.finish().expect("no other scope is open");
        synchronize_default();
        let load_peak = peak_memory().saturating_sub(base);
        let cached_after_load = cache_memory();

        clear_memory_cache();
        let loaded = active_memory();
        reset_peak_memory();
        let logits = prompt_logits(&*model);
        let first_forward = peak_memory().saturating_sub(loaded);
        let values = to_vec(&logits);
        assert!(!values.is_empty() && values.iter().all(|v| v.is_finite()));
        Cost {
            load_peak,
            cached_after_load,
            resident: loaded.saturating_sub(base),
            first_forward,
        }
    }

    /// The first forward allocates no stacked plane, and the load does not pay
    /// for that with a second copy of the experts, which is what evaluating the
    /// stacks while something still holds their sources would cost.
    #[test]
    fn per_expert_checkpoints_are_stacked_at_load() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }

        // Control arm: a model built from a map its caller owns. The stacks stay
        // lazy there, so the measurement has to see the first forward build them.
        let family = super::mixtral();
        let dir = family.write(&family.tensors(Layout::PerExpert, FFN), FFN, Dtype::BF16);
        let args: mixtral::ModelArgs =
            serde_json::from_value(family.config(FFN)).expect("the config parses");
        let lazy = cost(|| {
            let weights = load_weights_from_dir(&dir)?;
            MixtralModel::from_weights(&weights, &args).map(boxed)
        });
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            lazy.first_forward >= PLANE,
            "control: a lazily stacked model shows no {PLANE}-byte plane in its first forward, so \
             the measurement cannot see the bug: {lazy:?}"
        );

        for family in [
            super::mixtral(),
            deepseek(),
            olmoe(),
            phimoe(),
            phimoe_swiglu(),
        ] {
            for layout in [Layout::PerExpert, Layout::Stacked] {
                let dir = family.write(&family.tensors(layout, FFN), FFN, Dtype::BF16);
                let cost = cost(|| (family.load)(&dir));
                let _ = std::fs::remove_dir_all(&dir);
                let name = family.model_type;
                assert!(
                    cost.first_forward < PLANE / 2,
                    "{name} {layout:?}: a {PLANE}-byte plane was stacked at the first token: \
                     {cost:?}"
                );
                if matches!(layout, Layout::PerExpert) {
                    assert!(
                        cost.cached_after_load < PLANE,
                        "{name}: a plane or more left cached after the load: {cost:?}"
                    );
                }
                // Six planes in all. The plane being stacked and its sources
                // are the only bytes held twice; a second copy would add six.
                assert!(
                    cost.load_peak < cost.resident + 3 * PLANE,
                    "{name} {layout:?}: the load held the experts twice: {cost:?}"
                );
            }
        }
    }

    #[test]
    fn olmoe_adapter_stacks_before_borrowing_the_map() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        use crate::lora::test_support::{
            adapter_pair_tensors, write_adapter_dir, write_tiny_tokenizer,
        };

        // Keep the outer eager scope: the public loader's nested scope is inert.
        // Retaining the unfused map during stacking pins all six source planes.
        let adapter = temp_dir("stack_at_load_adapter");
        write_adapter_dir(
            &adapter,
            "lora",
            2,
            adapter_pair_tensors("model.layers.0.self_attn.q_proj", HIDDEN, 2, HIDDEN),
        );
        for family in [olmoe(), phimoe(), phimoe_swiglu()] {
            let dir = family.write(&family.tensors(Layout::PerExpert, FFN), FFN, Dtype::BF16);
            write_tiny_tokenizer(&dir);
            let measured = cost(|| {
                let (model, _) =
                    crate::load_model_with_adapter(&dir, &adapter).map_err(|e| e.to_string())?;
                match model {
                    crate::LoadedModel::OLMoE(model) => Ok(boxed(model)),
                    crate::LoadedModel::PhiMoe(model) => Ok(boxed(model)),
                    _ => Err("unexpected adapter loader".into()),
                }
            });
            let _ = std::fs::remove_dir_all(&dir);
            assert!(measured.first_forward < PLANE / 2, "{measured:?}");
            assert!(measured.cached_after_load < PLANE, "{measured:?}");
            assert!(
                measured.load_peak < measured.resident + 3 * PLANE,
                "{measured:?}"
            );
        }
        let family = olmoe();
        let mut tensors = family.tensors(Layout::PerExpert, 16);
        tensors.retain(|(name, _, _)| name != "model.layers.1.mlp.experts.3.up_proj.weight");
        let dir = family.write(&tensors, 16, Dtype::BF16);
        write_tiny_tokenizer(&dir);
        let error = crate::load_model_with_adapter(&dir, &adapter)
            .err()
            .expect("the adapter must not hide a truncated expert bank");
        let message = format!("{error:#}");
        assert!(
            message.contains("up_proj") && message.contains("only 3 of the 8 experts"),
            "{message}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&adapter);
    }

    #[test]
    fn olmoe_releases_stacks_on_missing_norm() {
        check_missing_norm(olmoe());
    }

    #[test]
    fn deepseek_releases_stacks_on_missing_norm() {
        check_missing_norm(deepseek());
    }

    #[test]
    fn phimoe_releases_stacks_on_missing_norm() {
        check_missing_norm(phimoe());
        check_missing_norm(phimoe_swiglu());
    }

    fn check_missing_norm(family: Family) {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        use crate::lora::test_support::{
            adapter_pair_tensors, write_adapter_dir, write_tiny_tokenizer,
        };
        let mut tensors = family.tensors(Layout::PerExpert, FFN);
        tensors.retain(|t| t.0 != "model.norm.weight");
        let dir = family.write(&tensors, FFN, Dtype::BF16);
        write_tiny_tokenizer(&dir);
        let adapter = temp_dir("missing_norm_adapter");
        write_adapter_dir(
            &adapter,
            "lora",
            2,
            adapter_pair_tensors("model.layers.0.self_attn.q_proj", HIDDEN, 2, HIDDEN),
        );
        for with_adapter in [false, true] {
            synchronize_default();
            clear_memory_cache();
            let base = active_memory();
            reset_peak_memory();
            let message = if with_adapter {
                let err = crate::load_model_with_adapter(&dir, &adapter)
                    .err()
                    .expect("missing norm");
                format!("{err:#}")
            } else {
                (family.load)(&dir).err().expect("missing norm")
            };
            assert!(message.contains("model.norm.weight"), "{message}");
            synchronize_default();
            let peak = peak_memory().saturating_sub(base);
            assert!(
                peak >= LAYERS as u64 * 3 * PLANE,
                "{} adapter={with_adapter}: peak {peak}",
                family.model_type
            );
            assert!(
                cache_memory() < PLANE,
                "adapter={with_adapter}, cached: {}",
                cache_memory()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&adapter);
    }

    #[test]
    fn failed_olmoe_load_releases_partially_stacked_planes() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let family = olmoe();
        let mut tensors = family.tensors(Layout::PerExpert, FFN);
        let key = "model.layers.1.mlp.experts.3.gate_proj.weight";
        let odd = tensors.iter_mut().find(|t| t.0 == key).unwrap();
        odd.1 = vec![FFN, HIDDEN / 2];
        odd.2.truncate(FFN * HIDDEN / 2);
        synchronize_default();
        clear_memory_cache();
        let base = active_memory();
        reset_peak_memory();
        let err = load_error(&family, &tensors, FFN);
        assert!(err.contains(key), "{err}");
        synchronize_default();
        // load_error writes F32 tensors, twice the BF16 plane size.
        let peak = peak_memory().saturating_sub(base);
        assert!(peak >= 5 * 2 * PLANE, "peak {peak}");
        assert!(cache_memory() < PLANE, "cached: {}", cache_memory());
    }

    #[test]
    fn mixtral_releases_stacks_on_router_mismatch() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let family = super::mixtral();
        let mut tensors = family.tensors(Layout::PerExpert, FFN);
        let router = tensors
            .iter_mut()
            .find(|t| t.0 == "model.layers.1.block_sparse_moe.gate.weight")
            .unwrap();
        router.1[0] = EXPERTS - 1;
        router.2.truncate((EXPERTS - 1) * HIDDEN);
        synchronize_default();
        clear_memory_cache();
        let base = active_memory();
        reset_peak_memory();
        let err = load_error(&family, &tensors, FFN);
        assert!(err.contains("router scores 7 experts"), "{err}");
        synchronize_default();
        // load_error writes F32 tensors, twice the BF16 plane size.
        let peak = peak_memory().saturating_sub(base);
        assert!(peak >= 6 * 2 * PLANE, "peak {peak}");
        assert!(cache_memory() < PLANE, "cached: {}", cache_memory());
    }

    #[test]
    fn deepseek_rejects_block_float_before_stacking() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let family = deepseek();
        let mut config = family.config(16);
        config["quantization"] = json!({"mode":"mxfp4","bits":4,"group_size":32});
        let dir = family.write(&family.tensors(Layout::PerExpert, 16), 16, Dtype::F32);
        let mut weights = load_weights_from_dir(&dir).unwrap();
        let err = crate::loading::config_backed::try_load_config_backed_model_from_weights(
            crate::models::ModelType::DeepSeek,
            &config.to_string(),
            &mut weights,
        )
        .err()
        .expect("block float")
        .to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(err.contains("mxfp4") && err.contains("affine"), "{err}");
        assert!(weights.contains_key("model.layers.0.mlp.experts.0.gate_proj.weight"));
    }

    type Sanitize = fn(WeightMap) -> Result<WeightMap, String>;

    /// The shared drain and the family-local passes that take a map of
    /// `model.layers.{l}.mlp` experts. OLMoE's and PhiMoE's are private and run
    /// through their loaders above.
    fn sanitizers() -> [(&'static str, Sanitize); 7] {
        [
            ("drain_numbered_expert_planes", |mut weights| {
                let mut materialized = false;
                for layer in 0..LAYERS {
                    let mlp = format!("model.layers.{layer}.mlp");
                    for proj in SWIGLU {
                        materialized |=
                            weights.contains_key(&format!("{mlp}.experts.0.{proj}.weight"));
                        drain_numbered_expert_planes(
                            &mut weights,
                            &format!("{mlp}.experts"),
                            proj,
                            &format!("{mlp}.switch_mlp.{proj}"),
                        )?;
                    }
                }
                if materialized {
                    synchronize_default();
                    clear_memory_cache();
                }
                Ok(weights)
            }),
            ("Qwen3.5", |weights| {
                let config = serde_json::from_value(olmoe().config(FFN)).expect("config parses");
                crate::models::qwen3_5::sanitize_weights(weights, &config)
            }),
            ("DeepSeek-V3", |weights| {
                let config = serde_json::from_value(expert_config()).expect("config parses");
                DeepSeekV3Model::sanitize_weights_with_args(weights, &config)
            }),
            ("Mistral4", |mut weights| {
                let config = serde_json::from_value(expert_config()).expect("config parses");
                mistral4::sanitize_weights(&mut weights, &config, "")?;
                Ok(weights)
            }),
            ("Flint", |mut weights| {
                let mut config = expert_config();
                config["rope_theta"] = json!(10000.0);
                config["hidden_act"] = json!("silu");
                config["router_score_function"] = json!("sigmoid");
                config["softmax_type"] = json!("softmax");
                config["shared_expert_intermediate_size"] = json!(FFN);
                let args = serde_json::from_value(config).expect("config parses");
                crate::models::flint_sanitize::sanitize(&mut weights, &args)?;
                Ok(weights)
            }),
            ("Mellum", |mut weights| {
                let config = serde_json::from_value(expert_config()).expect("config parses");
                MellumModel::sanitize(&mut weights, &config)?;
                Ok(weights)
            }),
            ("MiMo-V2", |weights| {
                mimo_v2_weights::stack_experts(weights, LAYERS)
            }),
        ]
    }

    /// The fields DeepSeek-V3, Mistral4 and Mellum need to stack experts.
    fn expert_config() -> Value {
        json!({
            "model_type": "stack_at_load",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": FFN,
            "moe_intermediate_size": FFN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-5,
            "kv_lora_rank": 4,
            "qk_rope_head_dim": 2,
            "qk_nope_head_dim": 2,
            "v_head_dim": 4,
            "n_routed_experts": EXPERTS,
            "num_experts": EXPERTS,
            "num_experts_per_tok": 2,
            "layer_types": ["full_attention", "full_attention"],
        })
    }

    /// An unevaluated bf16 array.
    fn lazy_bf16(shape: &[i32], value: f32) -> UniquePtr<MlxArray> {
        let n: i32 = shape.iter().product();
        let data = mlxcel_core::from_slice_f32(&vec![value; n as usize], shape);
        mlxcel_core::astype(&data, dtype::BFLOAT16)
    }

    fn plane_shape(proj: &str) -> [i32; 2] {
        if proj == "down_proj" {
            [HIDDEN as i32, FFN as i32]
        } else {
            [FFN as i32, HIDDEN as i32]
        }
    }

    fn marker(layer: usize, proj: &str, expert: usize) -> f32 {
        let slot = SWIGLU.iter().position(|&name| name == proj).unwrap();
        ((layer * SWIGLU.len() + slot) * EXPERTS + expert + 1) as f32
    }

    /// Resident per-expert planes, as the materialization scope leaves them.
    fn per_expert_map() -> WeightMap {
        let mut weights = WeightMap::new();
        for layer in 0..LAYERS {
            for e in 0..EXPERTS {
                for proj in SWIGLU {
                    let plane = lazy_bf16(&plane_shape(proj), marker(layer, proj, e));
                    mlxcel_core::eval(&plane);
                    weights.insert(
                        format!("model.layers.{layer}.mlp.experts.{e}.{proj}.weight"),
                        plane,
                    );
                }
            }
        }
        weights
    }

    /// Unevaluated planes a checkpoint ships stacked.
    fn stacked_map() -> WeightMap {
        let mut weights = WeightMap::new();
        for layer in 0..LAYERS {
            for proj in SWIGLU {
                let [rows, cols] = plane_shape(proj);
                weights.insert(
                    format!("model.layers.{layer}.mlp.switch_mlp.{proj}.weight"),
                    lazy_bf16(&[EXPERTS as i32, rows, cols], 1.0),
                );
            }
        }
        weights
    }

    /// Bytes evaluating every stacked plane allocates.
    fn first_use(weights: &WeightMap) -> u64 {
        synchronize_default();
        clear_memory_cache();
        let before = active_memory();
        reset_peak_memory();
        for (key, plane) in weights {
            if key.contains(".switch_mlp.") {
                mlxcel_core::eval(plane);
            }
        }
        peak_memory().saturating_sub(before)
    }

    #[test]
    fn mellum_stacks_sparse_layers_after_a_dense_first_layer() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let mut config = expert_config();
        config["mlp_layer_types"] = json!(["dense", "sparse"]);
        let args = serde_json::from_value(config).expect("Mellum config");
        let mut weights = per_expert_map();
        weights.retain(|key, _| key.starts_with("model.layers.1."));
        MellumModel::sanitize(&mut weights, &args).unwrap();
        synchronize_default();
        assert!(cache_memory() < PLANE / 2);
        assert_eq!(weights.len(), SWIGLU.len());
        for proj in SWIGLU {
            assert!(weights.contains_key(&format!("model.layers.1.mlp.switch_mlp.{proj}.weight")));
        }
        assert!(first_use(&weights) < PLANE / 2);
    }

    #[test]
    fn mellum_preserves_modelopt_scales_after_a_dense_first_layer() {
        use crate::models::switch_layers::{
            insert_modelopt_expert_plane, stacked_inv_global_scale,
        };

        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let mut config = expert_config();
        config["mlp_layer_types"] = json!(["dense", "sparse"]);
        let args = serde_json::from_value(config).expect("Mellum config");
        let mut weights = WeightMap::new();
        for proj in SWIGLU {
            for e in 0..EXPERTS {
                insert_modelopt_expert_plane(
                    &mut weights,
                    &format!("model.layers.1.mlp.experts.{e}.{proj}"),
                    32,
                    64,
                    marker(1, proj, e),
                    e as u32,
                );
            }
        }
        MellumModel::sanitize(&mut weights, &args).unwrap();
        // Check even the small scale planes before the value reader evaluates them.
        assert_eq!(first_use(&weights), 0, "lazy ModelOpt planes");
        for proj in SWIGLU {
            let prefix = format!("model.layers.1.mlp.switch_mlp.{proj}");
            let expected: Vec<_> = (0..EXPERTS).map(|e| marker(1, proj, e)).collect();
            assert_eq!(stacked_inv_global_scale(&weights, &prefix), expected);
            for leaf in ["weight", "scales"] {
                assert!(weights.contains_key(&format!("{prefix}.{leaf}")));
            }
        }
        assert_eq!(weights.len(), 3 * SWIGLU.len());
    }

    #[test]
    fn late_tokenizer_failure_releases_expert_stacks() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        use crate::lora::test_support::{adapter_pair_tensors, write_adapter_dir};
        let family = olmoe();
        let dir = family.write(&family.tensors(Layout::PerExpert, FFN), FFN, Dtype::BF16);
        let adapter = temp_dir("stack_late_failure");
        write_adapter_dir(
            &adapter,
            "lora",
            2,
            adapter_pair_tensors("model.layers.0.self_attn.q_proj", HIDDEN, 2, HIDDEN),
        );
        std::fs::write(dir.join("tokenizer.json"), "{").unwrap();
        let expected = crate::tokenizer::load_tokenizer(&dir)
            .err()
            .expect("invalid tokenizer")
            .to_string();
        for mode in 0..3 {
            synchronize_default();
            clear_memory_cache();
            let base = active_memory();
            reset_peak_memory();
            let result = match mode {
                0 => crate::load_model(&dir),
                1 => crate::load_model_with_adapter(&dir, &adapter),
                _ => crate::loading::load_model_with_adapter_specs(&dir, &[], None),
            };
            let err = result.err().expect("invalid tokenizer");
            assert_eq!(err.root_cause().to_string(), expected);
            synchronize_default();
            let peak = peak_memory().saturating_sub(base);
            assert!(
                peak >= LAYERS as u64 * 3 * PLANE,
                "mode {mode}: peak {peak}"
            );
            assert!(
                cache_memory() < PLANE,
                "mode {mode}: cached {}",
                cache_memory()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&adapter);
    }

    /// Every sanitizer hands over planes that are already evaluated, with the
    /// experts in order.
    #[test]
    fn sanitizers_leave_no_stacking_to_the_first_use() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let control = first_use(&stacked_map());
        assert!(
            control >= PLANE,
            "control: evaluating lazy {PLANE}-byte planes allocated only {control} bytes"
        );

        for (name, sanitize) in sanitizers() {
            let weights = sanitize(per_expert_map()).unwrap_or_else(|e| panic!("{name}: {e}"));
            synchronize_default();
            let cached = cache_memory();
            assert!(
                cached < PLANE / 2,
                "{name}: {cached} bytes left cached after stacking"
            );
            let extra = first_use(&weights);
            assert!(
                extra < PLANE / 2,
                "{name}: the first use of the stacks allocated {extra} bytes; a {PLANE}-byte \
                 plane was left lazy"
            );

            assert_eq!(
                weights.len(),
                LAYERS * SWIGLU.len(),
                "{name}: leftover keys"
            );
            for layer in 0..LAYERS {
                for proj in SWIGLU {
                    let key = format!("model.layers.{layer}.mlp.switch_mlp.{proj}.weight");
                    let plane = &weights[&key];
                    let [rows, cols] = plane_shape(proj);
                    assert_eq!(
                        mlxcel_core::array_shape(plane),
                        [EXPERTS as i32, rows, cols],
                        "{name}: {key}"
                    );
                    assert_eq!(mlxcel_core::array_dtype(plane), dtype::BFLOAT16);
                    let per_plane = (rows * cols) as usize;
                    let values = to_vec(plane);
                    for e in 0..EXPERTS {
                        assert!(
                            values[e * per_plane..(e + 1) * per_plane]
                                .iter()
                                .all(|&v| v == marker(layer, proj, e)),
                            "{name}: {key} expert {e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn phimoe_swiglu_rejects_a_gap_in_the_gate_bank() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let family = phimoe_swiglu();
        let mut tensors = family.tensors(Layout::PerExpert, 16);
        tensors.retain(|(key, _, _)| {
            key != "model.layers.1.block_sparse_moe.experts.3.gate_proj.weight"
        });
        let err = load_error(&family, &tensors, 16);
        assert!(
            err.contains("gate_proj") && err.contains("only 3 of the 8 experts"),
            "{err}"
        );
    }

    #[test]
    fn a_missing_expert_cannot_shift_later_router_slots() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        for (name, sanitize) in sanitizers() {
            if !matches!(name, "Mistral4" | "Mellum" | "Flint" | "DeepSeek-V3") {
                continue;
            }
            let mut weights = per_expert_map();
            let key = "model.layers.1.mlp.experts.3.up_proj.weight";
            assert!(weights.remove(key).is_some());
            let err = sanitize(weights).err().expect("expert gap must fail");
            assert!(err.contains(key), "{name}: {err}");
            synchronize_default();
            assert!(cache_memory() < PLANE, "{name}: cached {}", cache_memory());
        }
    }

    #[test]
    fn qwen35_releases_stacks_on_missing_embedding() {
        check_directory_failure("qwen3_5_moe", |dir| {
            crate::models::Qwen35Model::load(dir).err()
        });
    }

    #[test]
    fn qwen_next_releases_stacks_on_missing_embedding() {
        check_directory_failure("qwen3_next", |dir| {
            crate::models::Qwen3NextModel::load(dir).err()
        });
    }

    #[test]
    fn flint_releases_stacks_on_missing_embedding() {
        check_directory_failure("flint", |dir| crate::models::flint::load(dir).err());
    }

    #[test]
    fn qwen3_moe_releases_stacks_on_missing_embedding() {
        check_directory_failure("qwen3_moe", |dir| {
            crate::models::Qwen3MoeModel::load(dir).err()
        });
    }

    #[test]
    fn qwen3_moe_adapter_releases_stacks_on_missing_embedding() {
        check_directory_failure("qwen3_moe", |dir| {
            let mut weights = load_weights_from_dir(dir).unwrap();
            let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
            crate::loading::config_backed::try_load_config_backed_model_from_weights(
                crate::models::ModelType::Qwen3Moe,
                &config,
                &mut weights,
            )
            .err()
            .map(|e| format!("{e:#}"))
        });
    }

    #[test]
    fn qwen3_vl_moe_releases_text_stacks_on_vision_failure() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let family = olmoe();
        let mut tensors = family.tensors(Layout::PerExpert, FFN);
        for (key, shape, values) in &mut tensors {
            *key = key.replacen("model.", "model.language_model.", 1);
            if key.ends_with(".q_norm.weight") || key.ends_with(".k_norm.weight") {
                shape[0] = HIDDEN / 2;
                values.truncate(HIDDEN / 2);
            }
        }
        tensors.push((
            "model.visual.norm.weight".into(),
            vec![HIDDEN],
            vec![1.0; HIDDEN],
        ));
        let dir = family.write(&tensors, FFN, Dtype::BF16);
        let mut text = expert_config();
        text["model_type"] = json!("qwen3_vl_moe");
        let config = json!({
            "model_type":"qwen3_vl_moe", "text_config":text,
            "vision_config":{"hidden_size":HIDDEN},
            "architectures":["Qwen3VLMoeForConditionalGeneration"]
        });
        synchronize_default();
        clear_memory_cache();
        let base = active_memory();
        reset_peak_memory();
        check_vlm_error(
            &dir,
            config,
            crate::models::ModelType::Qwen3VLMoe,
            "Failed to load Qwen3VLMoe vision encoder",
        )
        .expect("missing vision weights");
        synchronize_default();
        let peak = peak_memory().saturating_sub(base);
        assert!(
            peak >= LAYERS as u64 * 3 * PLANE,
            "text stacks not evaluated: {peak}"
        );
        assert!(cache_memory() < PLANE, "cached {}", cache_memory());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen3_vl_moe_stacks_numbered_banks_and_rejects_gaps() {
        for fixture in [Fixture::Text, Fixture::Gap("weight")] {
            check_expert_failure("qwen3_vl_moe", fixture, |dir| {
                let text: Value =
                    serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap())
                        .unwrap();
                let wrapper = json!({
                    "model_type":"qwen3_vl_moe", "text_config":text,
                    "vision_config":{"hidden_size":HIDDEN},
                    "architectures":["Qwen3VLMoeForConditionalGeneration"]
                });
                check_vlm_error(
                    dir,
                    wrapper,
                    crate::models::ModelType::Qwen3VLMoe,
                    "Qwen3VLMoe text model",
                )
            });
        }
    }

    #[test]
    fn qwen35_vlm_releases_stacks_on_missing_embedding() {
        check_expert_failure("qwen3_5_moe", Fixture::Vision, |dir| {
            let path = dir.join("config.json");
            let text: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let wrapper = json!({
                "model_type":"qwen3_5_moe", "text_config":text,
                "vision_config":{"hidden_size":HIDDEN},
                "architectures":["Qwen3_5MoeForConditionalGeneration"]
            });
            check_vlm_error(
                dir,
                wrapper,
                crate::models::ModelType::Qwen35MoeVLM,
                "Qwen3.5 text model",
            )
        });
    }

    #[test]
    fn kimi_vl_releases_stacks_on_missing_embedding() {
        check_directory_failure("kimi_vl", |dir| {
            let mut text = expert_config();
            text["model_type"] = json!("deepseek_v3");
            text["first_k_dense_replace"] = json!(0);
            let config = json!({"model_type":"kimi_vl","text_config":text,"vision_config":{"hidden_size":HIDDEN}});
            check_vlm_error(
                dir,
                config,
                crate::models::ModelType::KimiVL,
                "Kimi-VL text model",
            )
        });
    }

    #[test]
    fn mimo_v2_releases_stacks_on_missing_embedding() {
        check_directory_failure("mimo_v2", |dir| {
            let mut config: Value =
                serde_json::from_str(include_str!("../../tests/fixtures/mimo_v2_v26_config.json"))
                    .unwrap();
            config["num_hidden_layers"] = json!(LAYERS);
            config["hybrid_layer_pattern"] = json!(vec![0; LAYERS]);
            config["moe_layer_freq"] = json!(vec![1; LAYERS]);
            config["n_routed_experts"] = json!(EXPERTS);
            check_vlm_error(
                dir,
                config,
                crate::models::ModelType::MiMoV2VLM,
                "MiMo-V2 text model",
            )
        });
    }

    fn check_vlm_error(
        dir: &std::path::Path,
        config: Value,
        kind: crate::models::ModelType,
        context: &str,
    ) -> Option<String> {
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        crate::lora::test_support::write_tiny_tokenizer(dir);
        assert_eq!(crate::models::get_model_type(dir).unwrap(), kind);
        let message = crate::load_model(dir).err().map(|e| format!("{e:#}"))?;
        assert!(message.contains(context), "{message}");
        Some(message)
    }

    #[test]
    fn qwen35_rejects_a_missing_expert_scale() {
        check_expert_failure("qwen3_5_moe", Fixture::Gap("scales"), |dir| {
            crate::models::Qwen35Model::load(dir).err()
        });
    }

    #[test]
    fn qwen_next_rejects_a_missing_expert_bias() {
        check_expert_failure("qwen3_next", Fixture::Gap("biases"), |dir| {
            crate::models::Qwen3NextModel::load(dir).err()
        });
    }

    enum Fixture {
        Text,
        Vision,
        Gap(&'static str),
    }

    #[test]
    fn cohere2_moe_rejects_a_missing_middle_expert() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let mut cfg = expert_config();
        cfg["model_type"] = json!("cohere2_moe");
        cfg["num_experts"] = json!(4);
        let mut tensors = Vec::new();
        for e in 0..4 {
            for p in ["gate_proj", "up_proj", "down_proj"] {
                if e == 1 && p == "up_proj" {
                    continue;
                }
                tensors.push((
                    format!("model.layers.1.mlp.experts.{e}.{p}.weight"),
                    vec![8, 8],
                    vec![1.; 64],
                ));
            }
        }
        let dir = olmoe().write(&tensors, 8, Dtype::BF16);
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let err = crate::models::Cohere2MoeModel::load(&dir)
            .err()
            .expect("truncated bank");
        let mut map = load_weights_from_dir(&dir).unwrap();
        let adapter = crate::loading::config_backed::try_load_config_backed_model_from_weights(
            crate::models::ModelType::Cohere2Moe,
            &cfg.to_string(),
            &mut map,
        )
        .err()
        .expect("truncated adapter bank");
        let _ = std::fs::remove_dir_all(&dir);
        for error in [err, format!("{adapter:#}")] {
            assert!(
                error.contains("mlp.switch_mlp.up_proj")
                    && error.contains("only 1 of the 4 experts"),
                "{error}"
            );
        }
    }

    #[test]
    fn minimax_m3_rejects_a_missing_middle_expert() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let mut cfg = expert_config();
        cfg["model_type"] = json!("minimax_m3");
        cfg["num_local_experts"] = json!(4);
        let mut tensors = Vec::new();
        for e in [0, 2, 3] {
            for p in ["w1", "w3", "w2"] {
                tensors.push((
                    format!("model.layers.0.block_sparse_moe.experts.{e}.{p}.weight"),
                    vec![8, 8],
                    vec![1.; 64],
                ));
            }
        }
        let dir = olmoe().write(&tensors, 8, Dtype::BF16);
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        let err = crate::models::MiniMaxM3Model::load(&dir)
            .err()
            .expect("truncated bank");
        let mut map = load_weights_from_dir(&dir).unwrap();
        let adapter = crate::loading::config_backed::try_load_config_backed_model_from_weights(
            crate::models::ModelType::MiniMaxM3,
            &cfg.to_string(),
            &mut map,
        )
        .err()
        .expect("truncated adapter bank");
        let _ = std::fs::remove_dir_all(&dir);
        for error in [err, format!("{adapter:#}")] {
            assert!(
                error.contains("block_sparse_moe.switch_mlp.w1")
                    && error.contains("only 1 of the 4 experts"),
                "{error}"
            );
        }
    }

    #[test]
    fn gemma4_rejects_a_missing_middle_expert() {
        check_owned_load("gemma4", true, false);
    }

    #[test]
    fn gemma4_releases_stacks_on_missing_embedding() {
        check_owned_load("gemma4", false, false);
    }

    #[test]
    fn nemotron_h_releases_stacks_on_missing_embedding() {
        check_owned_load("nemotron_h", false, false);
    }

    #[test]
    fn gemma4_stage_skips_an_unowned_broken_bank() {
        check_owned_load("gemma4", true, true);
    }

    fn check_owned_load(name: &str, gap: bool, stage: bool) {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let gemma = name == "gemma4";
        let mut cfg = expert_config();
        cfg["model_type"] = json!(name);
        let mut tensors = olmoe().tensors(Layout::PerExpert, FFN);
        tensors.retain(|(key, _, _)| {
            key.contains(".mlp.experts.") && (gemma || !key.ends_with(".gate_proj.weight"))
        });
        for (key, _, _) in &mut tensors {
            *key = if gemma {
                format!(
                    "language_model.{}",
                    key.replace(".mlp.experts.", ".experts.")
                )
            } else {
                key.replace("model.layers.", "backbone.layers.")
                    .replace(".mlp.", ".mixer.")
            };
        }
        let missing = "language_model.model.layers.1.experts.3.up_proj.weight";
        if gap {
            let index = tensors.iter().position(|t| t.0 == missing).unwrap();
            tensors.swap_remove(index);
        }
        let dir = olmoe().write(&tensors, FFN, Dtype::BF16);
        if gemma {
            cfg["enable_moe_block"] = json!(true);
            cfg["top_k_experts"] = json!(2);
            cfg["rope_parameters"] = json!({});
            cfg["sliding_window"] = json!(128);
            cfg["max_position_embeddings"] = json!(256);
            cfg = json!({"model_type":"gemma4","text_config":cfg});
        } else {
            cfg["hybrid_override_pattern"] = json!("EE");
            cfg["mamba_num_heads"] = json!(2);
            cfg["mamba_head_dim"] = json!(4);
            cfg["ssm_state_size"] = json!(4);
            cfg["conv_kernel"] = json!(4);
            cfg["n_groups"] = json!(1);
        }
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        synchronize_default();
        clear_memory_cache();
        let base = active_memory();
        reset_peak_memory();
        let err = if stage {
            let filter = crate::distributed::pipeline::LayerFilter {
                layer_range: 0..1,
                has_embedding: true,
                has_lm_head: false,
            };
            crate::models::gemma4::Gemma4StageModel::load(&dir, &filter, 0).err()
        } else if gemma {
            crate::models::Gemma4Model::load(&dir).err()
        } else {
            crate::models::NemotronHModel::load(dir.to_str().unwrap())
                .err()
                .map(|e| e.to_string())
        }
        .expect("incomplete checkpoint");
        let _ = std::fs::remove_dir_all(&dir);
        let expected = if gap && !stage {
            missing
        } else if gemma {
            "language_model.model.embed_tokens.weight"
        } else {
            "backbone.embeddings.weight"
        };
        assert!(err.contains(expected), "{err}");
        synchronize_default();
        let planes = if stage {
            3
        } else if gap {
            4
        } else if gemma {
            6
        } else {
            4
        };
        let peak = peak_memory().saturating_sub(base);
        assert!(peak >= planes * PLANE, "{name}: peak {peak}");
        assert!(cache_memory() < PLANE, "{name}: cached {}", cache_memory());
    }

    #[test]
    fn qwen2_moe_rejects_a_missing_middle_expert() {
        check_expert_failure("qwen2_moe", Fixture::Gap("weight"), |dir| {
            crate::models::Qwen2MoeModel::load(dir).err()
        });
    }

    #[test]
    fn qwen3_moe_rejects_a_missing_middle_expert() {
        check_expert_failure("qwen3_moe", Fixture::Gap("weight"), |dir| {
            crate::models::Qwen3MoeModel::load(dir).err()
        });
    }

    #[test]
    fn qwen3_moe_adapter_rejects_a_missing_middle_expert() {
        check_expert_failure("qwen3_moe", Fixture::Gap("weight"), |dir| {
            let mut weights = load_weights_from_dir(dir).unwrap();
            let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
            crate::loading::config_backed::try_load_config_backed_model_from_weights(
                crate::models::ModelType::Qwen3Moe,
                &config,
                &mut weights,
            )
            .err()
            .map(|e| format!("{e:#}"))
        });
    }

    #[test]
    fn ernie_releases_stacks_on_missing_embedding() {
        check_directory_failure("ernie4_5_moe", |dir| {
            crate::models::ernie4_5_moe::Ernie45MoeModel::load(dir).err()
        });
    }

    #[test]
    fn qwen35_rejects_a_missing_middle_expert() {
        check_expert_failure("qwen3_5_moe", Fixture::Gap("weight"), |dir| {
            crate::models::Qwen35Model::load(dir).err()
        });
    }

    #[test]
    fn qwen_next_rejects_a_missing_middle_expert() {
        check_expert_failure("qwen3_next", Fixture::Gap("weight"), |dir| {
            crate::models::Qwen3NextModel::load(dir).err()
        });
    }

    fn check_directory_failure(name: &str, load: impl FnOnce(&std::path::Path) -> Option<String>) {
        check_expert_failure(name, Fixture::Text, load);
    }

    fn check_expert_failure(
        name: &str,
        fixture: Fixture,
        load: impl FnOnce(&std::path::Path) -> Option<String>,
    ) {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let family = olmoe();
        let mut tensors = family.tensors(Layout::PerExpert, FFN);
        tensors.retain(|t| t.0.contains(".mlp.experts."));
        let mut expected = "model.embed_tokens.weight".to_string();
        let mut completed = LAYERS as u64;
        match fixture {
            Fixture::Text => {}
            Fixture::Vision => tensors.push((
                "model.visual.norm.weight".into(),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            )),
            Fixture::Gap(leaf) => {
                completed = 1;
                let root = "model.layers.1.mlp.experts";
                if leaf != "weight" {
                    for e in 0..EXPERTS {
                        for suffix in ["scales", "biases"] {
                            tensors.push((
                                format!("{root}.{e}.up_proj.{suffix}"),
                                vec![FFN, 1],
                                vec![1.0; FFN],
                            ));
                        }
                    }
                }
                expected = format!("{root}.3.up_proj.{leaf}");
                let count = tensors.len();
                tensors.retain(|t| t.0 != expected);
                assert_eq!(tensors.len() + 1, count);
                // The SwitchGLU loader validates every prefix before evaluating any layer.
                if matches!(name, "qwen2_moe" | "qwen3_moe" | "qwen3_vl_moe") {
                    completed = 0;
                    expected = "only 3 of the 8 experts".into();
                }
            }
        }
        if name == "qwen3_vl_moe" {
            for (key, _, _) in &mut tensors {
                *key = key.replacen("model.", "model.language_model.", 1);
            }
            tensors.push((
                "model.visual.norm.weight".into(),
                vec![HIDDEN],
                vec![1.0; HIDDEN],
            ));
        }
        let dir = family.write(&tensors, FFN, Dtype::BF16);
        let mut config = expert_config();
        config.as_object_mut().unwrap().extend(
            json!({
                "model_type":name, "moe_num_experts":EXPERTS, "moe_layer_start_index":0, "decoder_sparse_step":1, "shared_expert_intermediate_size":FFN,
                "linear_num_value_heads":2, "linear_num_key_heads":2, "linear_key_head_dim":32,
                "linear_value_head_dim":32, "linear_conv_kernel_dim":4, "rope_theta":10000.0,
                "hidden_act":"silu", "router_score_function":"sigmoid", "softmax_type":"learnable"
            })
            .as_object()
            .unwrap()
            .clone(),
        );
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        synchronize_default();
        clear_memory_cache();
        let base = active_memory();
        reset_peak_memory();
        let err = load(&dir).expect("incomplete checkpoint");
        assert!(err.contains(&expected), "{name}: {err}");
        synchronize_default();
        let peak = peak_memory().saturating_sub(base);
        if completed == 0 {
            assert!(
                err.contains("model.layers.1.mlp.switch_mlp.up_proj"),
                "{err}"
            );
            assert!(
                peak < PLANE,
                "{name}: evaluated before rejecting the gap: {peak}"
            );
        } else {
            assert!(peak >= completed * 3 * PLANE, "{name}: peak {peak}");
        }
        assert!(cache_memory() < PLANE, "{name}: cached {}", cache_memory());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_v3_releases_stacks_on_missing_embedding() {
        check_missing_embedding(crate::models::ModelType::DeepSeekV3, "deepseek_v3");
    }

    #[test]
    fn mellum_releases_stacks_on_missing_embedding() {
        check_missing_embedding(crate::models::ModelType::Mellum, "mellum");
    }

    #[test]
    fn mistral4_releases_stacks_on_missing_embedding() {
        check_missing_embedding(crate::models::ModelType::Mistral4, "mistral4");
    }

    // A complete set of expert planes and no embedding: the sanitizer must
    // succeed and the constructor must fail. The peak check rules out a
    // false pass from a loader that simply never evaluates the stacks.
    fn check_missing_embedding(kind: crate::models::ModelType, name: &str) {
        use crate::models::ModelType;
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let family = olmoe();
        let mut tensors = family.tensors(Layout::PerExpert, FFN);
        tensors.retain(|t| t.0.contains(".mlp.experts."));
        let dir = family.write(&tensors, FFN, Dtype::BF16);
        let mut config = expert_config();
        config["model_type"] = json!(name);
        config["first_k_dense_replace"] = json!(0);
        let config = config.to_string();
        std::fs::write(dir.join("config.json"), &config).unwrap();
        for adapter in [false, true] {
            synchronize_default();
            clear_memory_cache();
            let base = active_memory();
            reset_peak_memory();
            let err = if adapter {
                let mut weights = load_weights_from_dir(&dir).unwrap();
                let error =
                    crate::loading::config_backed::try_load_config_backed_model_from_weights(
                        kind,
                        &config,
                        &mut weights,
                    )
                    .err()
                    .expect("missing embedding");
                assert!(
                    weights.is_empty(),
                    "{name}: failed builder retained its stacks"
                );
                format!("{error:#}")
            } else {
                match kind {
                    ModelType::DeepSeekV3 => DeepSeekV3Model::load(&dir).err(),
                    ModelType::Mellum => MellumModel::load(&dir).err(),
                    ModelType::Mistral4 => mistral4::Mistral4Model::load(&dir).err(),
                    _ => unreachable!(),
                }
                .expect("missing embedding")
            };
            assert!(err.contains("model.embed_tokens.weight"), "{name}: {err}");
            synchronize_default();
            let peak = peak_memory().saturating_sub(base);
            assert!(peak >= LAYERS as u64 * 3 * PLANE, "{name}: peak {peak}");
            assert!(
                cache_memory() < PLANE,
                "{name}: adapter={adapter}, cached {}",
                cache_memory()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deepseek_releases_experts_when_kv_decomposition_fails() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        let config = serde_json::from_value(expert_config()).expect("config parses");
        let mut weights = per_expert_map();
        let prefix = "model.layers.0.self_attn.kv_b_proj";
        // Missing zero points are rejected after all expert planes were built.
        for leaf in ["weight", "scales"] {
            weights.insert(format!("{prefix}.{leaf}"), lazy_bf16(&[12, 1], 1.0));
        }
        synchronize_default();
        clear_memory_cache();
        let err = DeepSeekV3Model::sanitize_weights_with_args(weights, &config)
            .err()
            .expect("missing biases must fail");
        assert!(err.contains(&format!("{prefix}.biases")), "{err}");
        synchronize_default();
        assert!(cache_memory() < PLANE, "cached {}", cache_memory());
    }

    #[test]
    fn failed_owned_sanitizers_release_earlier_planes() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        for (name, sanitize) in sanitizers() {
            if name == "drain_numbered_expert_planes" {
                continue;
            }
            let mut weights = per_expert_map();
            let key = "model.layers.1.mlp.experts.3.gate_proj.weight";
            weights.insert(key.into(), lazy_bf16(&[FFN as i32, 32], 0.0));
            synchronize_default();
            clear_memory_cache();
            let err = sanitize(weights).err().expect("bad last layer must fail");
            assert!(err.contains(key), "{name}: {err}");
            synchronize_default();
            assert!(cache_memory() < PLANE, "{name}: cached {}", cache_memory());
        }
    }

    /// A pre-stacked pack goes through unread, and nothing clears the buffer
    /// cache on its behalf.
    #[test]
    fn prestacked_planes_are_not_read_and_the_cache_is_kept() {
        let _guard = mlx_test_guard();
        if !on_cuda() {
            return;
        }
        for (name, sanitize) in sanitizers() {
            let weights = stacked_map();
            // A freed buffer that a clear would return to the driver.
            let filler = lazy_bf16(&[1024, 1024], 1.0);
            mlxcel_core::eval(&filler);
            drop(filler);
            synchronize_default();
            let (active, cached) = (active_memory(), cache_memory());
            assert!(cached > 0, "{name}: control: the freed buffer is cached");

            reset_peak_memory();
            let weights = sanitize(weights).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(weights.len(), LAYERS * SWIGLU.len(), "{name}");
            assert!(
                peak_memory() <= active,
                "{name}: a pre-stacked plane was evaluated ({} bytes over {active})",
                peak_memory().saturating_sub(active)
            );
            assert!(
                cache_memory() >= cached,
                "{name}: the cache was cleared ({} of {cached} bytes left)",
                cache_memory()
            );
        }
    }
}
