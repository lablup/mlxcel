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

//! Loader side of the packed per-layer token embedding table (issue #4250).
//!
//! `embed_tokens_per_layer` is the largest tensor of a Gemma 4 E2B / E4B
//! checkpoint (about 9.4 GB and 11.3 GB of f32), and a graph reads one row of it
//! per token. Both engines (`IreeLlama::load` and the ragged batch loader) reach
//! [`resolve_packed_ple`] through `resolve_packed_parts`, so the emitted
//! graphs and the uploaded buffers read the same `Config::packed_ple` flag.

use std::path::Path;

use super::RuntimeConfig;
use super::packed_experts::packed_parts_scale_dtype;
use crate::emitter::packed_runs_on;

/// Keep the per-layer embedding table of `cfg` packed on `device` when the
/// checkpoint stores it as an affine triple the graph can dequantize, and record
/// that (with the metadata dtype it implies) in the config. Otherwise the table
/// is dequantized to f32 at load, with a warning when the checkpoint is the
/// reason.
pub(super) fn resolve_packed_ple(model_dir: &Path, cfg: &mut RuntimeConfig, device: &str) {
    if !packed_runs_on(device, true) {
        return;
    }
    cfg.set_packed_ple(true);
    if !matches!(&*cfg, RuntimeConfig::Dense(config) if config.packed_ple_table().is_some()) {
        cfg.set_packed_ple(false);
        return;
    }
    match packed_parts_scale_dtype(model_dir, cfg) {
        Ok(dtype) => cfg.set_quant_scale_dtype(dtype),
        Err(blocker) => {
            cfg.set_packed_ple(false);
            eprintln!(
                "mlxcel: cannot keep embed_tokens_per_layer packed ({blocker}); dequantizing it \
                 at load instead"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_shards::tests::{RawTensor, temp_dir, write_shard};
    use crate::emitter::{Config, QuantConfig, QuantScaleDtype};

    const E2B_TINY: &str = include_str!("../assets/gemma4-e2b-tiny/config.json");
    const TABLE: &str = "model.embed_tokens_per_layer";

    /// The tiny E2B config quantized in 4-bit groups of eight, whose table is
    /// `[12, 24]`, and a checkpoint directory holding `tensors`.
    fn checkpoint(tag: &str, tensors: &[RawTensor]) -> (std::path::PathBuf, RuntimeConfig) {
        let mut config = Config::from_json_str(E2B_TINY).unwrap();
        config.quantization = Some(QuantConfig::affine(4, 8));
        let dir = temp_dir(tag);
        write_shard(&dir.join("model.safetensors"), tensors);
        (dir, RuntimeConfig::Dense(Box::new(config)))
    }

    fn table(scales: &'static str, biases: &'static str) -> Vec<RawTensor> {
        let meta = |part: &str, dtype: &'static str| {
            let size = if dtype == "F32" { 4 } else { 2 };
            let name = format!("{TABLE}.{part}");
            (name, dtype, vec![12, 3], vec![0; 36 * size])
        };
        vec![
            (format!("{TABLE}.weight"), "U32", vec![12, 3], vec![0; 144]),
            meta("scales", scales),
            meta("biases", biases),
        ]
    }

    fn resolved(cfg: &RuntimeConfig) -> Option<QuantScaleDtype> {
        match cfg {
            RuntimeConfig::Dense(c) => c.packed_ple_table().map(|_| c.quant_scale_dtype),
            RuntimeConfig::Gemma3n(_) => None,
        }
    }

    /// The table stays packed with the dtype its own metadata has, except on
    /// Metal, where the packed in-graph dequant does not run.
    #[test]
    fn the_table_stays_packed_where_the_dequant_runs() {
        for (stored, dtype) in [
            ("F16", QuantScaleDtype::F16),
            ("BF16", QuantScaleDtype::Bf16),
            ("F32", QuantScaleDtype::F32),
        ] {
            let (dir, base) = checkpoint("packed-ple", &table(stored, stored));
            for (device, want) in [
                ("cuda", Some(dtype)),
                ("local-task", Some(dtype)),
                ("metal", None),
            ] {
                let mut cfg = base.clone();
                super::super::resolve_packed_parts(&dir, &mut cfg, device).unwrap();
                assert_eq!(resolved(&cfg), want, "{stored} on {device}");
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// A table the graph cannot dequantize keeps the f32 path.
    #[test]
    fn a_table_that_cannot_pack_is_dequantized() {
        let dense = vec![(
            format!("{TABLE}.weight"),
            "BF16",
            vec![12, 24],
            vec![0; 576],
        )];
        for tensors in [table("F16", "F32"), dense] {
            let (dir, mut cfg) = checkpoint("unpacked-ple", &tensors);
            super::super::resolve_packed_parts(&dir, &mut cfg, "cuda").unwrap();
            assert_eq!(resolved(&cfg), None);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}
