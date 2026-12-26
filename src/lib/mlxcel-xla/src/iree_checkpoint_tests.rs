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

//! Checkpoint-layout tests for the dense weight upload (issue #4191): quant
//! companions in another shard, per-expert MoE tensors, and failure naming.

use super::*;
use crate::checkpoint_shards::tests::{RawTensor, temp_dir, write_shard};
use crate::checkpoint_shards::{Shards, map_shards};
use crate::emitter::QuantConfig;

const F16_ONE: [u8; 2] = 0x3C00u16.to_le_bytes();
const F16_HALF: [u8; 2] = 0x3800u16.to_le_bytes();
const F16_QUARTER: [u8; 2] = 0x3400u16.to_le_bytes();

/// A one-layer 4-bit Llama small enough to write by hand.
fn tiny_quantized_llama() -> Config {
    let mut c = Config::llama_3_2_1b();
    c.hidden = 32;
    c.inter = 32;
    c.n_layers = 1;
    c.n_q = 2;
    c.n_kv = 1;
    c.head_dim = 16;
    c.vocab = 8;
    c.tie_word_embeddings = true;
    c.quantization = Some(QuantConfig::affine(4, 32));
    c
}

/// The tensors of [`tiny_quantized_llama`]: f32 embedding and norms, every
/// projection affine-packed (zero codes, scale 1, bias `bias`).
fn tiny_tensors(c: &Config, bias: [u8; 2]) -> Vec<RawTensor> {
    let mut out: Vec<RawTensor> = Vec::new();
    for name in crate::weight_names::weight_names(c) {
        let rows_cols = |n: &str| -> Option<(usize, usize)> {
            let qd = c.n_q * c.head_dim;
            let kvd = c.n_kv * c.head_dim;
            [
                ("q_proj", (qd, c.hidden)),
                ("k_proj", (kvd, c.hidden)),
                ("v_proj", (kvd, c.hidden)),
                ("o_proj", (c.hidden, qd)),
                ("gate_proj", (c.inter, c.hidden)),
                ("up_proj", (c.inter, c.hidden)),
                ("down_proj", (c.hidden, c.inter)),
            ]
            .into_iter()
            .find(|(p, _)| n.contains(p))
            .map(|(_, d)| d)
        };
        if let Some((rows, cols)) = rows_cols(&name) {
            let stem = name.strip_suffix(".weight").unwrap();
            out.push((
                name.clone(),
                "U32",
                vec![rows, cols / 8],
                vec![0; rows * cols / 2],
            ));
            let groups = cols / 32;
            out.push((
                format!("{stem}.scales"),
                "F16",
                vec![rows, groups],
                F16_ONE.repeat(rows * groups),
            ));
            out.push((
                format!("{stem}.biases"),
                "F16",
                vec![rows, groups],
                bias.repeat(rows * groups),
            ));
        } else {
            let shape = if name.contains("embed_tokens") {
                vec![c.vocab, c.hidden]
            } else {
                vec![c.hidden]
            };
            let len: usize = shape.iter().product();
            out.push((name, "F32", shape, 1.0f32.to_le_bytes().repeat(len)));
        }
    }
    out
}

fn write_index(dir: &Path, shards: &[(&str, &[RawTensor])]) {
    let mut map = serde_json::Map::new();
    for (file, tensors) in shards {
        for (name, ..) in *tensors {
            map.insert(name.clone(), serde_json::json!(file));
        }
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": map }).to_string(),
    )
    .unwrap();
}

/// olmo-3.1-32b-think-4bit stores a `.biases` companion in the next shard
/// from its `.weight` and `.scales`; it must resolve by name and upload.
#[test]
fn quant_companion_in_another_shard_resolves_and_uploads() {
    let c = tiny_quantized_llama();
    let dir = temp_dir("cross-shard-companion");
    let mut first = tiny_tensors(&c, F16_HALF);
    let moved = "model.layers.0.mlp.up_proj.biases";
    let at = first.iter().position(|(n, ..)| n == moved).unwrap();
    let mut companion = first.remove(at);
    companion.3 = F16_QUARTER.repeat(companion.3.len() / 2);
    let second = vec![companion];
    write_shard(&dir.join("model-00001-of-00002.safetensors"), &first);
    write_shard(&dir.join("model-00002-of-00002.safetensors"), &second);
    write_index(
        &dir,
        &[
            ("model-00001-of-00002.safetensors", &first),
            ("model-00002-of-00002.safetensors", &second),
        ],
    );

    let weights = load_host_weights(&dir, &c, false).unwrap();
    let names = crate::weight_names::weight_names(&c);
    let value = |name: &str| -> f32 {
        let index = names.iter().position(|n| n == name).unwrap();
        match &weights[index].0 {
            HostWeight::F32(values) => {
                assert!(values.iter().all(|v| *v == values[0]), "{name}");
                values[0]
            }
            HostWeight::F16(_) => panic!("{name} uploaded as f16"),
        }
    };
    // Zero codes dequantize to the bias: the moved companion is the one read.
    assert_eq!(value("model.layers.0.mlp.up_proj.weight"), 0.25);
    assert_eq!(value("model.layers.0.mlp.gate_proj.weight"), 0.5);
    std::fs::remove_dir_all(dir).unwrap();
}

/// Stock Mixtral / Qwen1.5-MoE checkpoints name experts one tensor each; the
/// stacked expert name resolves, and a missing tensor still fails naming the
/// exact expected name.
#[test]
fn dense_names_resolve_per_expert_banks_and_name_missing_tensors() {
    let dir = temp_dir("per-expert-names");
    let path = dir.join("model.safetensors");
    let root = "model.layers.0.block_sparse_moe";
    let mut tensors: Vec<RawTensor> =
        vec![("model.norm.weight".into(), "F32", vec![1], vec![0; 4])];
    for e in 0..2 {
        tensors.push((
            format!("{root}.experts.{e}.w3.weight"),
            "F32",
            vec![1],
            vec![0; 4],
        ));
    }
    write_shard(&path, &tensors);
    let paths = vec![path];
    let maps = map_shards(&paths).unwrap();
    let shards = Shards::new(&paths, &maps).unwrap();
    let stacked = format!("{root}.switch_mlp.up_proj.weight");
    let names = vec!["model.norm.weight".to_string(), stacked.clone()];
    let resolved = resolve_dense_checkpoint_names(
        &shards,
        &names,
        crate::checkpoint_root::CheckpointRoot::IDENTITY,
        Some(2),
    )
    .unwrap();
    assert_eq!(resolved, names);

    let mut with_missing = names.clone();
    with_missing.push("model.embed_tokens.weight".into());
    let error = resolve_dense_checkpoint_names(
        &shards,
        &with_missing,
        crate::checkpoint_root::CheckpointRoot::IDENTITY,
        Some(2),
    )
    .unwrap_err();
    assert!(
        error.contains("missing 1 graph weight(s): model.embed_tokens.weight"),
        "{error}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// The dtype probes behind the native head, packed-projection, and packed
/// expert-bank decisions resolve the checkpoint root as the upload does: an
/// mlx-vlm Qwen3.5 conversion (`language_model.model.*`) reports its packed
/// tensors instead of reading as absent and silently dequantizing (#4191).
#[test]
fn dtype_probe_follows_the_resolved_checkpoint_root() {
    let dir = temp_dir("dtype-probe-root");
    let tensors: Vec<RawTensor> = vec![
        (
            "language_model.model.embed_tokens.weight".into(),
            "U32",
            vec![1],
            vec![0; 4],
        ),
        (
            "language_model.model.layers.0.mlp.up_proj.scales".into(),
            "F16",
            vec![2],
            vec![0; 4],
        ),
    ];
    write_shard(&dir.join("model.safetensors"), &tensors);
    let mut c = Config::llama_3_2_1b();
    c.weight_scheme = WeightScheme::Qwen35;
    let cfg = RuntimeConfig::Dense(Box::new(c));
    let wanted = vec![
        "model.language_model.embed_tokens.weight".to_string(),
        "model.language_model.layers.0.mlp.up_proj.scales".to_string(),
        "model.language_model.norm.weight".to_string(),
    ];
    let found = checkpoint_tensor_dtypes(&dir, &cfg, &wanted).unwrap();
    assert_eq!(found.get(&wanted[0]), Some(&Dtype::U32));
    assert_eq!(found.get(&wanted[1]), Some(&Dtype::F16));
    assert_eq!(found.get(&wanted[2]), None);
    assert_eq!(
        checkpoint_tensor_dtype(&dir, &cfg, &wanted[0]).unwrap(),
        Some(Dtype::U32)
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// Load `dir` as `c` through the upload, counting the weights that reach it.
fn upload_count(dir: &Path, c: &Config) -> (Result<(), String>, usize) {
    let mut uploaded = 0;
    let result = upload_weights_with_sink(
        dir,
        &RuntimeConfig::Dense(Box::new(c.clone())),
        false,
        c.projection_layout,
        |_, _, _, _, _| {
            uploaded += 1;
            Ok(())
        },
    );
    (result, uploaded)
}

/// A tensor whose header disagrees with the config is refused before any
/// tensor is read: the bad one is visited last, and nothing was uploaded
/// (issue #4272).
#[test]
fn a_mismatched_tensor_is_refused_before_anything_is_uploaded() {
    let c = tiny_quantized_llama();
    let dir = temp_dir("shape-mismatch");
    let path = dir.join("model.safetensors");
    let mut tensors = tiny_tensors(&c, F16_HALF);
    write_shard(&path, &tensors);
    let weights = weight_specs(&c).len();
    assert_eq!(upload_count(&dir, &c), (Ok(()), weights));

    let last = tensors.iter().map(|(name, ..)| name).max().unwrap().clone();
    assert_eq!(last, "model.norm.weight");
    let bad = tensors.iter_mut().find(|(name, ..)| *name == last).unwrap();
    bad.2 = vec![2 * c.hidden];
    bad.3 = 1.0f32.to_le_bytes().repeat(2 * c.hidden);
    write_shard(&path, &tensors);
    assert_eq!(
        upload_count(&dir, &c),
        (
            Err(
                "checkpoint tensor model.norm.weight has shape [64], config.json implies [32]"
                    .to_string()
            ),
            0
        )
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// A raw packed upload also refuses a float weight before its oversized
/// `.biases`, which sorts first, is uploaded.
#[test]
fn a_float_weight_on_the_packed_path_is_refused_before_its_companions_upload() {
    let mut c = tiny_quantized_llama();
    let mut tensors = tiny_tensors(&c, F16_HALF);
    c.packed_args = true;
    let dir = temp_dir("packed-float-weight");
    let path = dir.join("model.safetensors");
    write_shard(&path, &tensors);
    assert_eq!(upload_count(&dir, &c), (Ok(()), weight_specs(&c).len()));

    let stem = "model.layers.0.mlp.down_proj";
    for (name, dtype, shape, data) in &mut tensors {
        if *name == format!("{stem}.weight") {
            (*dtype, *shape, *data) = ("BF16", vec![32, 32], vec![0; 2048]);
        } else if *name == format!("{stem}.biases") {
            (*shape, *data) = (vec![128, 1], vec![0; 256]);
        }
    }
    write_shard(&path, &tensors);
    let (result, uploaded) = upload_count(&dir, &c);
    let error = result.unwrap_err();
    assert!(error.contains("dtype BF16, expected U32"), "{error}");
    assert_eq!(uploaded, 0);
    // The packing decision refuses it too, so an engine dequantizes at load.
    let cfg = RuntimeConfig::Dense(Box::new(c));
    let error = packed_experts::packed_parts_scale_dtype(&dir, &cfg).unwrap_err();
    assert!(error.contains("not an MLX-packed U32"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A bank stored one tensor per expert is checked at its stacked shape before
/// it is restacked.
#[test]
fn a_mismatched_per_expert_bank_is_refused_before_it_is_restacked() {
    let c = Config::from_json_str(include_str!("../assets/qwen2-moe-tiny/config.json")).unwrap();
    let experts = c.moe.as_ref().unwrap().n_experts;
    let dir = temp_dir("per-expert-mismatch");
    let path = dir.join("model.safetensors");
    let write = |widen: usize| {
        let mut tensors: Vec<RawTensor> = Vec::new();
        for (spec, mut shape) in crate::emitter::graph_weight_shapes(&c).unwrap() {
            let name = spec.tensor_name();
            let zeros = |shape: &[usize]| vec![0; 4 * shape.iter().product::<usize>()];
            let Some((root, part)) = name.split_once("switch_mlp.") else {
                tensors.push((name.to_string(), "F32", shape.clone(), zeros(&shape)));
                continue;
            };
            assert_eq!(shape.remove(0), experts);
            shape[1] *= widen;
            for e in 0..experts {
                let name = format!("{root}experts.{e}.{part}");
                tensors.push((name, "F32", shape.clone(), zeros(&shape)));
            }
        }
        write_shard(&path, &tensors);
    };
    write(1);
    assert_eq!(upload_count(&dir, &c), (Ok(()), weight_specs(&c).len()));
    write(2);
    let (result, uploaded) = upload_count(&dir, &c);
    let error = result.unwrap_err();
    assert!(
        error.contains("switch_mlp") && error.contains("config.json implies"),
        "{error}"
    );
    assert_eq!(uploaded, 0);
    std::fs::remove_dir_all(dir).unwrap();
}

/// The model check keeps every weight as f32, so a config whose total exceeds
/// host memory is refused before the checkpoint is opened (issue #4272).
#[test]
fn the_model_check_refuses_weights_that_exceed_host_memory() {
    let mut c = tiny_quantized_llama();
    let missing = Path::new("/nonexistent/model-check");
    let error = load_host_weights_with_host(missing, &c, false, Some(16)).err();
    let error = error.expect("a 16-byte host cannot hold the weights");
    assert!(error.contains("every weight as f32"), "{error}");
    assert!(!error.contains("nonexistent"), "{error}");

    let dir = temp_dir("model-check-host");
    write_shard(&dir.join("model.safetensors"), &tiny_tensors(&c, F16_HALF));
    for layout in [ProjectionLayout::OutIn, ProjectionLayout::InOut] {
        c.projection_layout = layout;
        let loaded = load_host_weights_with_host(&dir, &c, false, None).unwrap();
        let bytes: u128 = loaded
            .iter()
            .map(|(_, shape)| 4 * shape.iter().product::<usize>() as u128)
            .sum();
        // The limit is exactly what an f32 load keeps.
        assert!(load_host_weights_with_host(&dir, &c, false, Some(bytes)).is_ok());
        assert!(load_host_weights_with_host(&dir, &c, false, Some(bytes - 1)).is_err());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// What the sweep found for one checkpoint directory.
enum Swept {
    Checked,
    Skipped(String),
    Refused(String),
}

/// Read the config of `dir`, resolve its names and check its shapes, as the
/// upload does, from headers alone.
fn sweep_one(dir: &Path) -> Swept {
    let resolved = || -> Result<Result<(), String>, String> {
        let cfg = RuntimeConfig::from_json(dir, "local-task", 1, 512)?;
        let names: Vec<String> = cfg
            .weight_specs()
            .iter()
            .map(|spec| spec.tensor_name().to_string())
            .collect();
        let (paths, family) = language_shard_paths(dir, &cfg, &names)?;
        let maps = map_shards(&paths)?;
        let shards = Shards::new(&paths, &maps)?;
        let checkpoint = resolve_checkpoint_names(&cfg, &shards, &names, family)?;
        Ok(check_checkpoint_shapes(&cfg, &shards, &names, &checkpoint))
    };
    match resolved() {
        Ok(Ok(())) => Swept::Checked,
        Ok(Err(error)) => Swept::Refused(error),
        Err(reason) => Swept::Skipped(reason),
    }
}

/// Run the check over every checkpoint directory under
/// `MLXCEL_XLA_SHAPE_SWEEP_DIR` and refuse none (issue #4272).
#[test]
#[ignore = "needs a directory of real checkpoints in MLXCEL_XLA_SHAPE_SWEEP_DIR"]
fn shape_sweep_refuses_no_real_checkpoint() {
    let root = std::env::var_os("MLXCEL_XLA_SHAPE_SWEEP_DIR")
        .map(PathBuf::from)
        .expect("MLXCEL_XLA_SHAPE_SWEEP_DIR names a directory of checkpoints");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.join("config.json").is_file())
        .collect();
    dirs.sort();
    let (mut checked, mut skipped, mut refused) = (0, 0, Vec::new());
    for dir in &dirs {
        let name = dir.file_name().unwrap().to_string_lossy();
        match sweep_one(dir) {
            Swept::Checked => {
                checked += 1;
                println!("checked {name}");
            }
            Swept::Skipped(reason) => {
                skipped += 1;
                println!("skipped {name}: {reason}");
            }
            Swept::Refused(error) => {
                println!("refused {name}: {error}");
                refused.push(format!("{name}: {error}"));
            }
        }
    }
    println!(
        "{} directories: {checked} checked, {skipped} skipped, {} refused",
        dirs.len(),
        refused.len()
    );
    assert!(
        checked > 0,
        "no checkpoint under {} was checked",
        root.display()
    );
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}
