// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Quantization modes as MLX names them, and the checks that need no MLX.
//!
//! The closed set of mode strings MLX's `string_to_quantization_mode` parses,
//! the declared-mode allowlist, and the bias-presence rule that picks a mode
//! for a loaded plane. Which modes a GPU backend can run, and everything that
//! reads an `MlxArray`, stays in `mlxcel-core` (`mlxcel_core::hardware` and
//! `mlxcel_core::layers`), which re-exports these items at their old paths.
//!
//! - [`layout`]: what a packed plane's shapes and scale dtype say about its
//!   bits, group size and block-float mode.
//! - [`decode`]: the E2M1, E4M3 and E8M0 scalar decoders.
//! - [`QuantPlan`] / [`QuantSpec`]: a checkpoint's declared quantization and
//!   its per-tensor resolution, shared by the MLX and OpenXLA loaders
//!   (issue #4193).

pub mod decode;
pub mod layout;
mod plan;

pub use decode::{e8m0_to_f32, f8_e4m3_to_f32, fp4_e2m1_to_f32};
pub use layout::{LOADABLE_AFFINE_BITS, block_float_layout, infer_quantization_bits};
pub use plan::{ModuleQuant, QuantPlan, QuantSpec};

/// MLX's NVFP4 tensor-scale divisor (E4M3 maximum times E2M1 maximum).
pub const NVFP4_GLOBAL_SCALE_ENCODING: f32 = 448.0 * 6.0;

/// A quantization mode, as MLX names it.
///
/// The closed set MLX's `string_to_quantization_mode` parses; the string form
/// is [`QuantMode::as_str`], which matches
/// [`SUPPORTED_QUANTIZATION_MODES`] entry for entry (a test
/// holds the two together).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantMode {
    Affine,
    Mxfp4,
    Mxfp8,
    Nvfp4,
}

impl QuantMode {
    /// Every mode, in the order of `SUPPORTED_QUANTIZATION_MODES`.
    pub const ALL: [QuantMode; 4] = [
        QuantMode::Affine,
        QuantMode::Mxfp4,
        QuantMode::Mxfp8,
        QuantMode::Nvfp4,
    ];

    /// The mode string MLX parses (`"affine"`, `"mxfp4"`, `"mxfp8"`, `"nvfp4"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            QuantMode::Affine => "affine",
            QuantMode::Mxfp4 => "mxfp4",
            QuantMode::Mxfp8 => "mxfp8",
            QuantMode::Nvfp4 => "nvfp4",
        }
    }

    /// Parse an MLX mode string. Exact comparison, like
    /// [`validate_quantization_mode`]: `None` for anything MLX
    /// itself would not parse.
    #[must_use]
    pub fn from_mlx_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.as_str() == name)
    }
}

impl std::fmt::Display for QuantMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Every quantization mode MLX accepts, in the order its own parser tests them.
///
/// This mirrors `string_to_quantization_mode` in
/// [ml-explore/mlx `mlx/primitives.cpp`](https://github.com/ml-explore/mlx/blob/main/mlx/primitives.cpp),
/// which is a closed four-value C++ enum with no interior values. Exposed so
/// the family-level config guards (gemma4's `validate_quantization_scheme`)
/// cannot keep a private copy that drifts from the one the loaders enforce.
///
/// Used by: [`validate_quantization_mode`], [`infer_quantization_mode`] (which
///          returns only values from this set by construction), and
///          `mlxcel::models::gemma4::validate_quantization_scheme` in the
///          consuming crate
pub const SUPPORTED_QUANTIZATION_MODES: [&str; 4] = ["affine", "mxfp4", "mxfp8", "nvfp4"];

/// Reject a declared quantization mode MLX cannot parse.
///
/// Unlike `mlxcel_core::layers::validate_quantization_params` this is an allowlist, and the
/// reasoning that made the `group_size` / `bits` guard a bounds check does not
/// transfer. That guard stays permissive because mlxcel deliberately re-derives
/// an effective bit width from the tensor shapes (see
/// `mlxcel_core::layers::reconcile_quantization_layout`), so an allowlist of the widths MLX
/// supports would reject legitimate mixed-precision exports. There is no
/// analogous re-derivation from the declared mode string:
/// [`infer_quantization_mode`] derives a mode from bias presence and ignores
/// the declaration entirely, and the accepted set is a closed four-value C++
/// enum. Mirroring MLX's own parser is the whole check.
///
/// An unrecognized mode is not rejected and not silently defaulted anywhere
/// else. On the shared loader path it takes the block-float branch of
/// `mlxcel_core::layers::reconcile_quantization_layout`, which on a genuine affine tensor
/// re-derives the group size back onto the declared value, so not even the
/// divergence warning fires; the string is then stored verbatim and handed to
/// `quantized_matmul` / `gather_qmm` / `dequantize` on every forward pass.
/// Those cross the cxx bridge as `UniquePtr<MlxArray>` rather than `Result`, so
/// MLX's `std::invalid_argument` is an uncatchable `std::terminate` at the
/// FIRST forward pass rather than a load error (issue #973).
///
/// The comparison is exact: no trimming, no case folding, and an empty string
/// is rejected rather than read as "not declared". The string compared here has
/// to be byte-identical to the one MLX parses, because it is the same string:
/// normalizing before the comparison would accept `" Affine"` and then store
/// and forward the raw spelling, which is precisely the gap this exists to
/// close. "Not declared" is expressed by the absence of the key, which every
/// config reader already resolves to `"affine"` before calling here.
///
/// Used by: every quantizing family through `mlxcel_core::layers::reconcile_quantization_layout`
///          (dense projections and quantized embeddings); the by-hand
///          constructor `mlxcel_core::layers::QuantizedWeight::new_with_mode`, which never reaches
///          the reconciler; `mlxcel_core::layers::validate_quantization_biases`; and in the
///          consuming crate `mlxcel::models::switch_layers::SwitchLinear`
///          (MoE experts), `mlxcel::models::gpt_oss` (which reads
///          `quantization.mode` out of `config.json` at both
///          `Quantization::validate` and `ExpertLinear::from_weights`),
///          Jamba's `JambaModel::from_weights` (which reads the
///          declared mode only to refuse anything its affine-only loaders would
///          silently reinterpret),
///          `QuantizationArgs::get_mode` in `models/config.rs`,
///          the DeepSeekV4 config, the DeepSeekV41 config and Gemma4's
///          `validate_quantization_scheme`.
pub fn validate_quantization_mode(mode: &str) -> Result<(), String> {
    if SUPPORTED_QUANTIZATION_MODES.contains(&mode) {
        return Ok(());
    }
    let accepted = SUPPORTED_QUANTIZATION_MODES.join(", ");
    Err(format!(
        "quantization.mode ({mode:?}) must be one of {accepted}: MLX parses the mode with an \
         exact, case-sensitive string comparison in string_to_quantization_mode and throws on \
         anything else, and that throw crosses the cxx bridge as an uncatchable abort at the \
         first forward pass rather than a load error"
    ))
}

/// Pick the quantization mode a `.biases`-carrying checkpoint implies.
///
/// Affine stores zero-point `biases`, so their absence means a block-float
/// scheme (mxfp4 / nvfp4 / mxfp8) distinguished by bits and group size. Shared
/// so the linear loader, the embedding loader, and the family-level weight
/// validators cannot drift apart on which mode a given triple will load as.
///
/// Every arm returns a member of [`SUPPORTED_QUANTIZATION_MODES`] by
/// construction, which is why a caller that goes through here can never trip
/// [`validate_quantization_mode`] or `mlxcel_core::layers::validate_quantization_biases`.
///
/// Used by: `mlxcel_core::layers::infer_plane_quantization_mode` (the linear and separate-QKV
///          loaders), QuantizedEmbedding::from_weights,
///          `mlxcel_core::layers::QuantizedMultiLinear::new` and
///          `mlxcel_core::layers::QuantizedMultiLinear::from_weights` (MLA `embed_q` /
///          `unembed_out`), BailingMoe weight validation, `kimi_linear`'s
///          private `MultiLinear` in the consuming crate, and `kimi_k3`'s
///          expert-plane probe (`expert_quantization`), plus the consuming
///          crate's quantization-aware vision learned-parameter loaders and
///          further family-level weight validators. The files that call it
///          directly are too many to enumerate by name without going stale.
///          Regenerate the exact list with
///          `grep -rln '\binfer_quantization_mode(' src --include='*.rs'
///          | grep -v 'tests\.rs$'`.
pub fn infer_quantization_mode(has_biases: bool, group_size: i32, bits: i32) -> &'static str {
    if has_biases {
        "affine"
    } else if bits == 8 {
        "mxfp8"
    } else if group_size == 16 {
        "nvfp4"
    } else {
        "mxfp4"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_mode_names_match_the_mlx_mode_allowlist() {
        let names: Vec<&str> = QuantMode::ALL.iter().map(|m| m.as_str()).collect();
        assert_eq!(names, SUPPORTED_QUANTIZATION_MODES);
        for mode in QuantMode::ALL {
            assert_eq!(QuantMode::from_mlx_name(mode.as_str()), Some(mode));
            assert_eq!(mode.to_string(), mode.as_str());
        }
        // Exact, like MLX's own parser.
        assert_eq!(QuantMode::from_mlx_name("NVFP4"), None);
        assert_eq!(QuantMode::from_mlx_name(" affine"), None);
        assert_eq!(QuantMode::from_mlx_name(""), None);
    }

    /// The declared `mode` is the third value in the same `quantization` block
    /// and, unlike `group_size` / `bits`, is bounded by an allowlist: MLX's
    /// `string_to_quantization_mode` is a closed four-value enum and mlxcel
    /// re-derives nothing from the declared string, so mirroring that parser is
    /// the whole check (issue #973).
    #[test]
    fn quantization_mode_allowlist_mirrors_mlx_exactly() {
        for mode in SUPPORTED_QUANTIZATION_MODES {
            validate_quantization_mode(mode)
                .unwrap_or_else(|e| panic!("MLX accepts {mode:?}, so mlxcel must too: {e}"));
        }

        // `infer_quantization_mode` is the only producer of a mode on the shared
        // loader path, so every value it can return must be accepted or the
        // guard would reject checkpoints that load today.
        for has_biases in [true, false] {
            for (group_size, bits) in [(64, 4), (32, 4), (16, 4), (64, 8)] {
                let mode = infer_quantization_mode(has_biases, group_size, bits);
                validate_quantization_mode(mode).unwrap_or_else(|e| {
                    panic!("inferred mode {mode:?} must be in the allowlist: {e}")
                });
            }
        }

        // The comparison is exact on purpose: no trimming, no case folding, and
        // an empty string is a declared value rather than "not declared". The
        // string checked here is the same string MLX parses byte-for-byte, so
        // normalizing would accept a spelling that is then stored and forwarded
        // verbatim into the abort this exists to prevent.
        for mode in [
            "optiq", "gptq", "int4", "", "  ", "Affine", "AFFINE", " mxfp4", "mxfp4 ",
        ] {
            let Err(err) = validate_quantization_mode(mode) else {
                panic!("MLX would throw on {mode:?}, so the load must fail first")
            };
            assert!(
                err.contains("affine") && err.contains("nvfp4"),
                "the message must name the accepted set: {err}"
            );
        }
    }

    #[test]
    fn quantization_mode_inference_is_shared_by_the_linear_and_embedding_loaders() {
        assert_eq!(infer_quantization_mode(true, 64, 4), "affine");
        assert_eq!(infer_quantization_mode(true, 16, 8), "affine");
        assert_eq!(infer_quantization_mode(false, 64, 8), "mxfp8");
        assert_eq!(infer_quantization_mode(false, 16, 4), "nvfp4");
        assert_eq!(infer_quantization_mode(false, 64, 4), "mxfp4");
        assert_eq!(infer_quantization_mode(false, 32, 4), "mxfp4");
    }
}
