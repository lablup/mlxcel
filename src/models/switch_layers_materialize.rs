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

//! Stacked expert planes are evaluated while the checkpoint loads (#4211).
//!
//! `mlxcel_core::stack` builds a graph node. The weight materialization scope
//! ([`mlxcel_core::weight_materialize`]) evaluates the per-expert tensors a
//! node consumes, not the node, so a plane left lazy is stacked by the first
//! forward: each stack allocates a fresh plane while its sources, resident
//! since the load, are freed into MLX's buffer cache, where no later plane can
//! reuse them. That is a second copy of the expert weights at the first token,
//! and on the 63 GB bf16 Cascade-3 it ran a 121 GB host out of memory (#4161).
//!
//! Evaluated one plane at a time during the load, the sources of a plane are
//! freed before the next plane is read and their buffers serve its reads, so
//! the peak stays about one plane above the weights for lazy disk sources.
//! This bound does not cover inputs already resident before stacking (e.g.
//! repacked ModelOpt weights). Their freed buffers can accumulate in the
//! cache until the end of the pass; active-memory peak excludes that cache.
//! For the lazy case two conditions make reuse possible:
//!
//! - nothing else may keep the sources: not the map they came from, and not a
//!   second map that shares their handles;
//! - the cache is cleared once, when the pass has stacked every layer. A clear
//!   per plane would send every buffer back to the driver just before the next
//!   plane asks for the same sizes.
//!
//! The evaluation is limited to a CUDA GPU, where the failure was measured.
//! Everywhere else a stack stays lazy as before, except in the sanitizers that
//! already evaluated theirs on every backend and call [`eval_stacked_planes`].

use mlxcel_core::MlxArray;
use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use mlxcel_core::weights::WeightMap;
use mlxcel_model_spec::expert_layout::{SWITCH_MLP_BANK, per_expert_name, split_switch_mlp_prefix};

use super::{
    INV_GLOBAL_SCALE_LEAF, StackedParts, refuse_truncated_experts,
    stack_individual_experts_with_count,
};

/// Whether this process evaluates stacked expert planes while it loads them.
/// False for a CUDA build running on the CPU (`MLXCEL_DEVICE=cpu`, or no
/// device).
fn evaluates_stacks_at_load() -> bool {
    mlxcel_core::default_device_is_gpu() && gpu_backend_kind() == GpuBackendKind::Cuda
}

fn eval_stacked_plane(key: &str, plane: &MlxArray) -> Result<(), String> {
    mlxcel_core::try_eval(plane).map_err(|e| format!("stacking {key}: {e}"))
}

// try_eval can return before CUDA completion handlers release the sources.
// Waiting only at the end leaves several planes live at once. Synchronize
// before reading the next one, but keep the freed buffers for reuse.
fn eval_cuda_plane(key: &str, plane: &MlxArray) -> Result<(), String> {
    eval_stacked_plane(key, plane)?;
    mlxcel_core::try_synchronize_default().map_err(|e| format!("synchronizing {key}: {e}"))
}

/// Evaluate `plane`, just stacked for `key`, on a CUDA GPU.
///
/// Call it only on a stack the caller built, never on a tensor the checkpoint
/// ships pre-stacked. Set the pass flag before evaluation: even a failed
/// evaluation can allocate buffers, and its error must not bypass cleanup.
///
/// Used by: the shared drain and family-local expert stacking passes.
pub(crate) fn materialize_stacked_plane(
    key: &str,
    plane: &MlxArray,
    materialized: &mut bool,
) -> Result<(), String> {
    if evaluates_stacks_at_load() {
        *materialized = true;
        eval_cuda_plane(key, plane)?;
    }
    Ok(())
}

// Like the materialization registry, this scope belongs to one synchronous
// loader thread. None outside a load; Some(true) only once a family has
// actually requested a trim. Never hold a model or weight handle here.
thread_local! {
    static PENDING_TRIM: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A text constructor can succeed before a vision tower, runtime adapter
/// check or tokenizer fails. Trim after those steps have dropped the model
/// and its weights, once for the outermost load. Standalone family loaders
/// still trim immediately.
pub(crate) fn with_model_stack_cache<T, E>(
    load: impl FnOnce() -> Result<T, E>,
    cleanup_error: impl FnOnce(String) -> E,
) -> Result<T, E> {
    if PENDING_TRIM.get().is_some() {
        return load();
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            PENDING_TRIM.set(None);
        }
    }
    with_owned_stack_cache(
        |materialized| {
            PENDING_TRIM.set(Some(false));
            let _reset = Reset;
            let result = load();
            *materialized = PENDING_TRIM.get() == Some(true);
            result
        },
        cleanup_error,
    )
}

/// CUDA returns buffers from completion handlers. Drain any remaining
/// work (including a failed evaluation) before trimming. Preserve an earlier
/// load error if the stream also failed.
///
/// Used by: Jamba, OLMoE and the shared stack passes below.
pub(crate) fn finish_stack_cache<T, E: From<String>>(
    result: Result<T, E>,
    weights: Option<&mut WeightMap>,
) -> Result<T, E> {
    let sync = if evaluates_stacks_at_load() {
        mlxcel_core::try_synchronize_default()
            .map_err(|e| format!("synchronizing stacked experts: {e}"))
    } else {
        Ok(())
    };
    finish_after_sync(result, sync, weights, || {
        if PENDING_TRIM.get().is_some() {
            PENDING_TRIM.set(Some(true));
            return Ok(());
        }
        mlxcel_core::try_clear_memory_cache()
            .map_err(|e| format!("clearing stacked expert cache: {e}"))
    })
}

// Do not short-circuit cleanup. A late stream error invalidates the model
// just like a build error: drop it and any retained planes before trimming.
fn finish_after_sync<T, E: From<String>>(
    result: Result<T, E>,
    sync: Result<(), String>,
    mut weights: Option<&mut WeightMap>,
    trim: impl FnOnce() -> Result<(), String>,
) -> Result<T, E> {
    let result = result.and_then(|value| sync.map(|()| value).map_err(E::from));
    if result.is_err()
        && let Some(map) = weights.as_deref_mut()
    {
        map.clear();
    }
    let cleared = trim();
    if cleared.is_err()
        && let Some(map) = weights
    {
        map.clear();
    }
    result.and_then(|value| cleared.map(|()| value).map_err(E::from))
}

/// The loader owns the map. Run cleanup after it has dropped the map and
/// any partially built model, not between sanitization and construction.
/// Keep the original load error, including its concrete type and context.
pub(crate) fn with_owned_stack_cache<T, E>(
    load: impl FnOnce(&mut bool) -> Result<T, E>,
    cleanup_error: impl FnOnce(String) -> E,
) -> Result<T, E> {
    let mut materialized = false;
    let result = load(&mut materialized);
    if !materialized {
        return result;
    }
    match result {
        Ok(value) => finish_stack_cache(Ok::<_, String>(value), None).map_err(cleanup_error),
        Err(error) => {
            let _ = finish_stack_cache(Ok::<_, String>(()), None);
            Err(error)
        }
    }
}

/// Finish a stacking pass even when a later layer fails. A map whose
/// sources have already been consumed is not usable on failure. Release it
/// before trimming the cache; never trim for a pre-stacked checkpoint,
/// including when a separate validation fails.
///
/// Used by: PhiMoE, DeepSeek-V3, Mistral4, Mellum, Flint, Gemma 4 and MiMo-V2
pub(crate) fn with_stack_cache<T>(
    weights: &mut WeightMap,
    stack: impl FnOnce(&mut WeightMap, &mut bool) -> Result<T, String>,
) -> Result<T, String> {
    let mut materialized = false;
    let result = stack(weights, &mut materialized);
    if materialized {
        return finish_stack_cache(result, Some(weights));
    }
    result
}

/// Evaluate every leaf stacked under `stacked_prefix`, on every backend.
///
/// For the sanitizers that evaluated their stacks at load before #4211 made
/// `drain_numbered_expert_planes` do so on CUDA. There the leaves are already
/// evaluated and this is a no-op.
///
/// Used by: Nemotron-H, ERNIE 4.5 MoE, Kolibri-1
pub(crate) fn eval_stacked_planes(weights: &WeightMap, stacked_prefix: &str) -> Result<(), String> {
    for leaf in ["weight", "scales", "biases", INV_GLOBAL_SCALE_LEAF] {
        let key = format!("{stacked_prefix}.{leaf}");
        if let Some(plane) = weights.get(&key) {
            eval_stacked_plane(&key, plane)?;
        }
    }
    Ok(())
}

/// Only a layout that will be rewritten needs a second validation before
/// construction. In particular, skip it on CPU, Metal and pre-stacked packs.
pub(crate) fn will_stack_experts(weights: &WeightMap, layers: usize) -> bool {
    evaluates_stacks_at_load() && unstacked_prefixes(weights, 0..layers).next().is_some()
}

fn unstacked_prefixes(
    weights: &WeightMap,
    layers: std::ops::Range<usize>,
) -> impl Iterator<Item = String> + '_ {
    weights
        .keys()
        .filter(|key| !mlxcel_core::drafter::is_native_mtp_tensor_name(key))
        .filter(move |key| expert_key_layer(key).is_some_and(|layer| layers.contains(&layer)))
        .filter_map(|key| unstacked_plane_prefix(key))
        .filter(|prefix| !weights.contains_key(&format!("{prefix}.weight")))
}

/// Stack the per-expert planes `SwitchLinear` would otherwise stack while the
/// model is built, on a CUDA GPU (a no-op elsewhere).
///
/// `SwitchLinear::from_weights` borrows the map, and a borrowed map keeps every
/// per-expert source until the whole model is built. Evaluating the stacks
/// there would only move the second copy from the first token to the load. A
/// loader that owns its map calls this right before it builds: each
/// `{root}.experts.{e}.{proj}` bank becomes the `{root}.switch_mlp.{proj}` plane
/// `SwitchLinear` looks up first, with its sources removed.
///
/// The checks and their messages are the ones that fallback applies, and they
/// all run before the first plane is read. `layers` keeps a layer the model
/// never builds (a trailing MTP block) out. `expected` is the count
/// `stack_individual_experts` would be given; pass `None` where the family
/// checks the count itself or never did.
///
/// Used by: BailingMoe, BailingMoeLinear, BailingHybrid, BailingMoeV3,
/// Cohere2Moe, DeepSeek v1 (text and the DeepSeek-OCR, Unlimited-OCR and
/// DeepSeek-VL2 loaders), GLM-5 Next, Jamba, LLaDA2-MoE, MiniCPM5-MoE,
/// MiniMax-M3 (text and VL), Qwen2-MoE, Qwen3-MoE, Qwen3-VL-MoE and
/// Qwen3-Omni-MoE
/// and the DBRX, PhiMoE, Mixtral, OLMoE, Mellum and Mistral4 loaders.
///
/// On build failure drop the evaluated planes before the single cache trim.
pub(crate) fn build_with_stacked_experts<T>(
    weights: &mut WeightMap,
    layers: usize,
    expected: Option<usize>,
    build: impl FnOnce(&WeightMap) -> Result<T, String>,
) -> Result<T, String> {
    let stacked = stack_experts_in_range(weights, 0..layers, expected)?;
    let result = build(weights);
    if stacked {
        return finish_stack_cache(result, Some(weights));
    }
    result
}

/// Pipeline stages keep unowned banks lazy even when building a full model.
/// The caller trims the cache once if true, after dropping any failed build.
///
/// Used by: Jamba, [`build_with_stacked_experts`]
pub(crate) fn stack_experts_in_range(
    weights: &mut WeightMap,
    layers: std::ops::Range<usize>,
    expected_experts: Option<usize>,
) -> Result<bool, String> {
    if !evaluates_stacks_at_load() {
        return Ok(false);
    }
    stack_unstacked_experts(weights, layers, expected_experts)
}

/// [`build_with_stacked_experts`] without the backend check. Returns whether
/// anything was stacked.
fn stack_unstacked_experts(
    weights: &mut WeightMap,
    layers: std::ops::Range<usize>,
    expected_experts: Option<usize>,
) -> Result<bool, String> {
    // Read off the keys that exist: `num_layers` is an unchecked config value,
    // so it bounds the layers rather than driving a loop.
    let mut prefixes: Vec<String> = unstacked_prefixes(weights, layers).collect();
    prefixes.sort_unstable();

    // Lazy, so a malformed expert in any layer fails before a plane is read.
    let mut planes = Vec::with_capacity(prefixes.len());
    for prefix in prefixes {
        if let Some((parts, found)) = stack_individual_experts_with_count(weights, &prefix)? {
            refuse_truncated_experts(&prefix, found, expected_experts)?;
            planes.push((prefix, parts, found));
        }
    }

    let stacked_any = !planes.is_empty();
    let evaluate = move |weights: &mut WeightMap| -> Result<(), String> {
        for (prefix, parts, found) in planes {
            let (root, proj) = split_switch_mlp_prefix(&prefix)
                .expect("`unstacked_plane_prefix` builds this form");
            let StackedParts {
                weight,
                scales,
                biases,
                inv_global_scale,
                native_global_scale: _,
                input_scale,
            } = parts;
            for (source_leaf, stacked_leaf, plane) in [
                ("weight", "weight", Some(weight)),
                ("scales", "scales", scales),
                ("biases", "biases", biases),
                ("global_scale", INV_GLOBAL_SCALE_LEAF, inv_global_scale),
            ] {
                // Expert 0 lacks this leaf, so none was stacked. One that another
                // expert carries stays in the map: `SwitchLinear` refuses a scale
                // sidecar left behind.
                let Some(plane) = plane else {
                    continue;
                };
                for expert in 0..found {
                    weights.remove(&per_expert_name(root, expert, proj, source_leaf));
                }
                let key = format!("{prefix}.{stacked_leaf}");
                eval_cuda_plane(&key, &plane)?;
                weights.insert(key, plane);
            }
            // Static activation calibration is optional. Remove every source
            // alias even when the bank was partial or invalid and therefore
            // deliberately not stacked: leaving one behind makes a later
            // loader appear to have calibration for a different expert bank.
            for expert in 0..found {
                weights.remove(&per_expert_name(root, expert, proj, "input_scale"));
            }
            if let Some(input_scale) = input_scale {
                let key = format!("{prefix}.input_scale");
                eval_cuda_plane(&key, &input_scale)?;
                weights.insert(key, input_scale);
            }
        }
        Ok(())
    };
    if let Err(error) = evaluate(weights) {
        // Unlike a validation failure, an eval failure occurs after sources
        // have been consumed. The map is no longer usable.
        return finish_stack_cache(Err(error), Some(weights));
    }
    Ok(stacked_any)
}

/// `{root}.switch_mlp.{proj}` for an expert 0 weight
/// `{root}.experts.0.{proj}.weight`, `None` for any other key.
fn unstacked_plane_prefix(key: &str) -> Option<String> {
    let (root, leaf) = key.split_once(".experts.0.")?;
    let proj = leaf.strip_suffix(".weight")?;
    (!proj.is_empty() && !proj.contains('.')).then(|| format!("{root}.{SWITCH_MLP_BANK}.{proj}"))
}

/// The decoder layer of a numbered expert's tensor
/// (`...layers.{layer}....experts.{e}....`), `None` for any other key, a stacked
/// bank kept under an `experts` module included.
///
/// Used by: [`build_with_stacked_experts`], and the pipeline-stage loaders
/// through `partial_loading::drop_experts_outside_stage`
pub(crate) fn expert_key_layer(key: &str) -> Option<usize> {
    let (module, expert) = key.split_once(".experts.")?;
    expert.split('.').next()?.parse::<usize>().ok()?;
    if let Some(block) = module.strip_prefix("transformer.blocks.") {
        return block.strip_suffix(".ffn")?.parse().ok();
    }
    let (_, layer) = module.rsplit_once("layers.")?;
    layer.split('.').next()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::embedding_test_support::{mlx_test_guard, to_vec};

    #[test]
    fn late_stack_errors_release_the_model_and_preserve_the_first_error() {
        use std::rc::Rc;
        let _guard = mlx_test_guard();
        let mut weights = WeightMap::new();
        insert_experts(&mut weights, "layer", "w1", 1);
        let model = Rc::new(());
        let weak = Rc::downgrade(&model);
        let trim = std::cell::Cell::new(false);
        let result = finish_after_sync(
            Ok::<_, String>(model),
            Err("sync".into()),
            Some(&mut weights),
            || {
                assert!(weak.upgrade().is_none());
                trim.set(true);
                Err("trim".into())
            },
        );
        assert!(trim.get());
        assert!(weights.is_empty());
        assert_eq!(result.unwrap_err(), "sync");
        assert_eq!(
            finish_after_sync(
                Err::<(), String>("build".into()),
                Err("sync".into()),
                None,
                || Err("trim".into())
            )
            .unwrap_err(),
            "build"
        );
        assert_eq!(
            finish_after_sync(Ok::<_, String>(()), Ok(()), None, || Err("trim".into()))
                .unwrap_err(),
            "trim"
        );
    }

    /// `experts` experts of `[2, 2]` planes under `{root}.experts.{e}.{proj}`,
    /// expert `e`'s `weight` filled with `e + 1`.
    fn insert_experts(weights: &mut WeightMap, root: &str, proj: &str, experts: usize) {
        for e in 0..experts {
            weights.insert(
                format!("{root}.experts.{e}.{proj}.weight"),
                mlxcel_core::from_slice_f32(&[(e + 1) as f32; 4], &[2, 2]),
            );
        }
    }

    fn insert_leaf(weights: &mut WeightMap, root: &str, e: usize, leaf: &str, value: f32) {
        weights.insert(
            format!("{root}.experts.{e}.w1.{leaf}"),
            mlxcel_core::from_slice_f32(&[value], &[1]),
        );
    }

    fn sorted_keys(weights: &WeightMap) -> Vec<String> {
        let mut keys: Vec<String> = weights.keys().cloned().collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn stage_stacks_only_its_own_experts() {
        let _guard = mlx_test_guard();
        let mut weights = WeightMap::new();
        for layer in 0..3 {
            insert_experts(
                &mut weights,
                &format!("model.layers.{layer}.mlp"),
                "gate_proj",
                2,
            );
        }
        assert!(stack_unstacked_experts(&mut weights, 1..2, None).unwrap());
        for layer in 0..3 {
            let root = format!("model.layers.{layer}.mlp");
            assert_eq!(
                weights.contains_key(&format!("{root}.switch_mlp.gate_proj.weight")),
                layer == 1
            );
            assert_eq!(
                weights.contains_key(&format!("{root}.experts.0.gate_proj.weight")),
                layer != 1
            );
        }
    }

    /// Every leaf expert 0 carries is stacked in expert order under the source
    /// projection's own name, the scale sidecar as the output multiplier, and
    /// its per-expert keys are gone.
    #[test]
    fn unstacked_planes_replace_their_sources() {
        let _guard = mlx_test_guard();
        let root = "model.layers.1.block_sparse_moe";
        let mut weights = WeightMap::new();
        insert_experts(&mut weights, root, "w1", 3);
        for e in 0..3 {
            insert_leaf(&mut weights, root, e, "scales", 10.0 + e as f32);
            insert_leaf(&mut weights, root, e, "biases", 20.0 + e as f32);
            insert_leaf(&mut weights, root, e, "global_scale", 0.5 * (e + 1) as f32);
            insert_leaf(&mut weights, root, e, "input_scale", 0.25 * (e + 1) as f32);
        }
        weights.insert(
            format!("{root}.gate.weight"),
            mlxcel_core::from_slice_f32(&[0.0; 6], &[3, 2]),
        );

        assert!(stack_unstacked_experts(&mut weights, 0..2, Some(3)).expect("well-formed experts"));

        let bank = format!("{root}.switch_mlp.w1");
        assert_eq!(
            sorted_keys(&weights),
            [
                format!("{root}.gate.weight"),
                format!("{bank}.biases"),
                format!("{bank}.input_scale"),
                format!("{bank}.{INV_GLOBAL_SCALE_LEAF}"),
                format!("{bank}.scales"),
                format!("{bank}.weight"),
            ]
        );
        let weight = &weights[&format!("{bank}.weight")];
        assert_eq!(mlxcel_core::array_shape(weight), [3, 2, 2]);
        assert_eq!(
            to_vec(weight),
            [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
        );
        assert_eq!(
            to_vec(&weights[&format!("{bank}.scales")]),
            [10.0, 11.0, 12.0]
        );
        assert_eq!(
            to_vec(&weights[&format!("{bank}.biases")]),
            [20.0, 21.0, 22.0]
        );
        let multiplier = &weights[&format!("{bank}.{INV_GLOBAL_SCALE_LEAF}")];
        assert_eq!(mlxcel_core::array_shape(multiplier), [3]);
        assert_eq!(to_vec(multiplier), [0.5, 1.0, 1.5]);
        assert_eq!(
            to_vec(&weights[&format!("{bank}.input_scale")]),
            [0.25, 0.5, 0.75]
        );
    }

    #[test]
    fn partial_input_scale_bank_is_removed_without_enabling_static_routing() {
        let _guard = mlx_test_guard();
        let root = "model.layers.0.mlp";
        let mut weights = WeightMap::new();
        insert_experts(&mut weights, root, "w1", 3);
        insert_leaf(&mut weights, root, 0, "input_scale", 0.25);
        insert_leaf(&mut weights, root, 2, "input_scale", 0.75);

        assert!(stack_unstacked_experts(&mut weights, 0..1, Some(3)).unwrap());
        assert!(!weights.contains_key(&format!("{root}.switch_mlp.w1.input_scale")));
        assert!(
            !weights.keys().any(|key| key.ends_with(".input_scale")),
            "partial calibration aliases must not survive materialization"
        );
        assert!(weights.contains_key(&format!("{root}.switch_mlp.w1.weight")));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn production_numbered_nvfp4_loader_binds_materialized_calibration() {
        use crate::models::switch_layers::{
            RoutedNvfp4Activation, RoutedNvfp4Adapter, SwitchGLU, insert_modelopt_expert_plane,
        };

        let _guard = mlx_test_guard();
        if !evaluates_stacks_at_load() {
            eprintln!("skipping: production numbered expert materialization needs a CUDA GPU");
            return;
        }
        let root = "model.layers.0.mlp";
        let mut weights = WeightMap::new();
        for (projection, seed) in [("gate_proj", 1_u32), ("up_proj", 11), ("down_proj", 21)] {
            for expert in 0..2 {
                let source = format!("{root}.experts.{expert}.{projection}");
                insert_modelopt_expert_plane(
                    &mut weights,
                    &source,
                    16,
                    16,
                    1.0,
                    seed + expert as u32,
                );
                weights.insert(
                    format!("{source}.input_scale"),
                    mlxcel_core::from_slice_f32(&[0.25 * (expert + 1) as f32], &[1]),
                );
            }
        }

        build_with_stacked_experts(&mut weights, 1, Some(2), |stacked| {
            let prefix = format!("{root}.switch_mlp");
            let layer = SwitchGLU::from_weights_with_mode(stacked, &prefix, 16, 4, "nvfp4")?;
            let prefixes = [
                format!("{prefix}.gate_proj"),
                format!("{prefix}.up_proj"),
                format!("{prefix}.down_proj"),
            ];
            for projection in &prefixes {
                assert_eq!(
                    to_vec(&stacked[&format!("{projection}.input_scale")]),
                    [0.25, 0.5]
                );
            }
            assert!(
                RoutedNvfp4Adapter::from_weights_when_available(
                    stacked,
                    [
                        prefixes[0].as_str(),
                        prefixes[1].as_str(),
                        prefixes[2].as_str(),
                    ],
                    [&layer.gate_proj, &layer.up_proj, &layer.down_proj],
                    RoutedNvfp4Activation::SwiGlu,
                    1.0,
                )
                .is_some(),
                "the production numbered loader must leave a bindable routed adapter"
            );
            Ok(())
        })
        .unwrap();
    }

    /// A plane the checkpoint ships stacked, a layer past the decoder and a
    /// key outside any layer are left as they are.
    #[test]
    fn prestacked_planes_and_unbuilt_layers_are_left_alone() {
        let _guard = mlx_test_guard();
        let mut weights = WeightMap::new();
        insert_experts(&mut weights, "model.layers.0.mlp", "gate_proj", 2);
        weights.insert(
            "model.layers.0.mlp.switch_mlp.gate_proj.weight".into(),
            mlxcel_core::from_slice_f32(&[9.0; 8], &[2, 2, 2]),
        );
        insert_experts(&mut weights, "mtp.layers.0.mlp", "gate_proj", 2);
        insert_experts(&mut weights, "model.layers.2.mlp", "gate_proj", 2);
        insert_experts(&mut weights, "head.mlp", "gate_proj", 2);
        let before = sorted_keys(&weights);

        assert!(!stack_unstacked_experts(&mut weights, 0..2, None).expect("nothing to stack"));
        assert_eq!(sorted_keys(&weights), before);
        assert_eq!(
            to_vec(&weights["model.layers.0.mlp.switch_mlp.gate_proj.weight"]),
            [9.0; 8]
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn owned_prestacked_load_neither_evaluates_nor_clears_cache() {
        use mlxcel_core::memory::{active_memory, cache_memory, peak_memory, reset_peak_memory};
        let _guard = mlx_test_guard();
        if !evaluates_stacks_at_load() {
            eprintln!("skipping: needs a CUDA GPU");
            return;
        }
        let mut weights = WeightMap::new();
        let key = "model.layers.0.mlp.switch_mlp.gate_proj.weight";
        weights.insert(
            key.into(),
            mlxcel_core::full_f32(&[8, 512, 512], 1.0, mlxcel_core::dtype::BFLOAT16),
        );
        let marker = mlxcel_core::full_f32(&[1024, 1024], 2.0, mlxcel_core::dtype::BFLOAT16);
        mlxcel_core::eval(&marker);
        drop(marker);
        mlxcel_core::synchronize_default();
        let (active, cached) = (active_memory(), cache_memory());
        assert!(cached > 0);
        reset_peak_memory();
        build_with_stacked_experts(&mut weights, 1, Some(8), |_| Ok(())).unwrap();
        assert!(weights.contains_key(key));
        assert!(peak_memory() <= active);
        assert!(cache_memory() >= cached);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn xing_adapter_consumes_wrapped_experts_before_build() {
        check_xing_adapter("language_model.model.layers.0.mlp");
    }

    #[test]
    fn xing_adapter_consumes_unwrapped_experts_before_build() {
        check_xing_adapter("model.layers.0.mlp");
    }

    fn check_xing_adapter(root: &str) {
        let _guard = mlx_test_guard();
        if !evaluates_stacks_at_load() {
            eprintln!("skipping: needs a CUDA GPU");
            return;
        }
        let mut weights = WeightMap::new();
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            insert_experts(&mut weights, root, proj, 2);
        }
        let config = serde_json::json!({
            "model_type": "xing4_0", "vocab_size": 32, "hidden_size": 64,
            "intermediate_size": 32, "moe_intermediate_size": 2,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5, "kv_lora_rank": 4, "qk_rope_head_dim": 2,
            "qk_nope_head_dim": 2, "v_head_dim": 4, "n_routed_experts": 2, "num_experts_per_tok": 1
        });
        use mlxcel_core::memory::{active_memory, cache_memory, peak_memory, reset_peak_memory};
        mlxcel_core::synchronize_default();
        mlxcel_core::clear_memory_cache();
        let base = active_memory();
        reset_peak_memory();
        let result = crate::loading::config_backed::try_load_config_backed_model_from_weights(
            crate::models::ModelType::Xing40,
            &config.to_string(),
            &mut weights,
        );
        let err = result.err().expect("missing embedding");
        assert!(
            format!("{err:#}").contains("model.embed_tokens.weight"),
            "{err:#}"
        );
        mlxcel_core::synchronize_default();
        assert!(peak_memory() > base);
        assert!(weights.is_empty());
        assert_eq!(cache_memory(), 0);
    }

    /// A sidecar expert 0 lacks is not stacked and not dropped either, so the
    /// check in `SwitchLinear` that refuses a leftover one still sees it.
    #[test]
    fn a_stray_sidecar_stays_in_the_map() {
        let _guard = mlx_test_guard();
        let root = "model.layers.0.mlp";
        let mut weights = WeightMap::new();
        insert_experts(&mut weights, root, "w1", 2);
        insert_leaf(&mut weights, root, 1, "global_scale", 2.0);

        assert!(stack_unstacked_experts(&mut weights, 0..1, None).expect("the weights stack"));
        assert_eq!(
            sorted_keys(&weights),
            [
                format!("{root}.experts.1.w1.global_scale"),
                format!("{root}.switch_mlp.w1.weight"),
            ]
        );
    }

    /// Every malformed bank is refused with the fallback's own message, and
    /// before anything is taken out of the map, whichever layer it is in.
    #[test]
    fn malformed_experts_are_refused_before_anything_is_stacked() {
        let _guard = mlx_test_guard();
        let root = "model.layers.1.mlp";
        let good = |weights: &mut WeightMap| {
            insert_experts(weights, "model.layers.0.mlp", "w1", 3);
            insert_experts(weights, root, "w1", 3);
        };

        let mut missing_leaf = WeightMap::new();
        good(&mut missing_leaf);
        insert_leaf(&mut missing_leaf, root, 0, "scales", 1.0);
        insert_leaf(&mut missing_leaf, root, 2, "scales", 1.0);

        let mut odd_shape = WeightMap::new();
        good(&mut odd_shape);
        odd_shape.insert(
            format!("{root}.experts.2.w1.weight"),
            mlxcel_core::from_slice_f32(&[0.0; 6], &[2, 3]),
        );

        let mut truncated = WeightMap::new();
        good(&mut truncated);
        truncated.remove(&format!("{root}.experts.1.w1.weight"));

        for (mut weights, wanted) in [
            (
                missing_leaf,
                format!("{root}.experts.1.w1.scales is missing"),
            ),
            (odd_shape, format!("{root}.experts.2.w1.weight")),
            (truncated, "only 1 of the 3 experts".to_string()),
        ] {
            let before = sorted_keys(&weights);
            let err = stack_unstacked_experts(&mut weights, 0..2, Some(3))
                .expect_err("a malformed bank must fail the load");
            assert!(err.contains(&wanted), "{err}");
            assert_eq!(sorted_keys(&weights), before);
        }
    }

    #[test]
    fn numbered_expert_keys_name_their_layer() {
        for (key, layer) in [
            ("model.layers.7.mlp.experts.0.w1.weight", Some(7)),
            (
                "model.language_model.layers.12.experts.3.gate_proj.weight",
                Some(12),
            ),
            ("model.layers.7.mlp.shared_experts.w1.weight", None),
            ("model.layers.7.mlp.switch_mlp.w1.weight", None),
            ("model.layers.7.experts.switch_glu.up_proj.weight", None),
            ("model.layers.7.mlp.experts.gate_up_proj", None),
            ("transformer.blocks.2.ffn.experts.0.v1.weight", Some(2)),
            ("transformer.blocks.2.attn.experts.0.w1.weight", None),
            ("mlp.experts.0.w1.weight", None),
        ] {
            assert_eq!(expert_key_layer(key), layer, "{key}");
        }
    }
}
