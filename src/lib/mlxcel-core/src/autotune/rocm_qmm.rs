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

//! Exact ROCm route profiles. The native selector sees effective contiguous
//! matrices after MLX normalizes the source strides and folds singleton batches.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use super::catalog::{DeviceSignature, ModelSignature};
use crate::ffi;

// Bump when the selector, kernel arithmetic or layout ABI changes.
const ABI: u32 = 1;
const MAX_CELLS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    Qmv = 1,
    Wmma = 2,
    DequantGemm = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub group: i32,
}

impl Shape {
    #[must_use]
    pub fn supported(self, quant: &str) -> bool {
        (2..=512).contains(&self.m)
            && (16..=32768).contains(&self.n)
            && self.n % 16 == 0
            && (64..=32768).contains(&self.k)
            && self.k % 64 == 0
            && matches!((quant, self.group), ("affine4", 32 | 64 | 128) | ("nvfp4", 16))
            && self.k % self.group == 0
            // Up to 256 MiB of BF16 scratch per dense dequantization.
            && i64::from(self.k) * i64::from(self.n) <= 1 << 27
    }

    pub(crate) fn publish(self, route: Option<Route>) -> bool {
        ffi::rocm_qmm_set(
            self.m,
            self.n,
            self.k,
            self.group,
            route.map_or(0, |r| r as i32),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QmmProfile {
    abi: u32,
    version: String,
    arch: String,
    hip_runtime: u64,
    rocblas: bool,
    hipblaslt: bool,
    wmma: bool,
    quant: String,
    dtype: String,
    bias: bool,
    transpose: bool,
    stride: String,
    pub cells: Vec<(Shape, Route)>,
}

pub(super) fn clear() {
    ffi::rocm_qmm_set(0, 0, 0, 0, 0);
}

fn overridden(key: &str) -> bool {
    [
        "MLX_ROCM_QMM_",
        "MLX_ROCM_WMMA_QMM",
        "MLX_ROCM_QMV_",
        "MLX_ROCM_NVFP4_",
        "MLX_ROCM_FORCE_",
        "MLX_ROCM_HIPBLAS",
        "MLX_ROCM_GEMM_BF16",
        "MLX_ROCM_ROCBLAS",
    ]
    .iter()
    .any(|prefix| key.starts_with(prefix))
}

impl QmmProfile {
    fn new(arch: &str, quant: &str, caps: u64) -> Result<Self, &'static str> {
        if !matches!(
            arch,
            "gfx1100"
                | "gfx1101"
                | "gfx1102"
                | "gfx1103"
                | "gfx1150"
                | "gfx1151"
                | "gfx1152"
                | "gfx1153"
                | "gfx1200"
                | "gfx1201"
        ) || caps >> 8 == 0
        {
            return Err("requires a known RDNA wave32 device and HIP runtime");
        }
        if !matches!(quant, "affine4" | "nvfp4") {
            return Err("requires affine4 or NVFP4 (MXFP4 has only QMV)");
        }
        Ok(Self {
            abi: ABI,
            version: env!("CARGO_PKG_VERSION").into(),
            arch: arch.into(),
            hip_runtime: caps >> 8,
            wmma: caps & 1 != 0,
            rocblas: caps & 2 != 0,
            hipblaslt: caps & 4 != 0,
            quant: quant.into(),
            dtype: "bf16".into(),
            bias: quant == "affine4",
            transpose: true,
            stride: "row_contiguous".into(),
            cells: vec![],
        })
    }

    pub fn current(device: &DeviceSignature, model: &ModelSignature) -> Result<Self, &'static str> {
        if std::env::vars_os().any(|(k, _)| overridden(&k.to_string_lossy())) {
            return Err("operator overrides ROCm dispatch");
        }
        Self::new(
            device.arch.as_deref().unwrap_or_default(),
            &model.quantization,
            ffi::rocm_qmm_caps(),
        )
    }

    #[must_use]
    pub fn candidates(&self, s: Shape) -> Vec<Route> {
        if !s.supported(&self.quant) {
            return vec![];
        }
        let mut choices = vec![Route::Qmv];
        if self.wmma && s.group == 64 {
            choices.push(Route::Wmma);
        }
        if self.rocblas {
            choices.push(Route::DequantGemm);
        }
        choices
    }

    fn check(&self, current: &Self) -> Result<(), &'static str> {
        if self.cells.len() > MAX_CELLS {
            return Err("too many QMM entries");
        }
        let mut metadata = self.clone();
        metadata.cells.clear();
        if &metadata != current {
            return Err("incompatible architecture, runtime, layout or kernel ABI");
        }
        let mut seen = HashSet::new();
        for &(s, r) in &self.cells {
            if !seen.insert(s) || !current.candidates(s).contains(&r) {
                return Err("duplicate or unsupported QMM tactic");
            }
        }
        Ok(())
    }

    pub(super) fn apply(
        &self,
        device: &DeviceSignature,
        model: &ModelSignature,
    ) -> Result<usize, &'static str> {
        if std::env::var_os(super::AUTOTUNE_ENV).is_some() && !super::mode().reads_cache() {
            return Err("autotuning explicitly disabled");
        }
        self.check(&Self::current(device, model)?)?;
        for &(s, r) in &self.cells {
            if !s.publish(Some(r)) {
                s.publish(None);
                return Err("native table rejected a QMM tactic");
            }
        }
        Ok(self.cells.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_reject_stale_or_incompatible_routes() {
        let base = QmmProfile::new("gfx1151", "affine4", 25607).unwrap();
        let s = Shape {
            m: 9,
            n: 1024,
            k: 4096,
            group: 64,
        };
        let mut p = base.clone();
        p.cells.push((s, Route::DequantGemm));
        let json = serde_json::to_string(&p).unwrap();
        let parsed: QmmProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, p);
        assert_eq!(parsed.check(&base), Ok(()));
        for arch in ["sm_100", "gfx9999", ""] {
            assert!(QmmProfile::new(arch, "affine4", 25607).is_err());
        }
        for other in [
            QmmProfile::new("gfx1201", "affine4", 25607),
            QmmProfile::new("gfx1151", "affine4", 25605),
            QmmProfile::new("gfx1151", "affine4", 25863),
        ] {
            assert!(p.check(&other.unwrap()).is_err());
        }
        assert!(
            serde_json::from_str::<QmmProfile>(&json.replace("dequant_gemm", "bogus")).is_err()
        );
        p.abi += 1;
        assert!(p.check(&base).is_err());
        p.abi = ABI;
        p.cells.push((s, Route::Qmv));
        assert!(p.check(&base).is_err());
    }

    #[test]
    fn reject_wrong_layout_missing_blas_and_overrides() {
        let s = Shape {
            m: 9,
            n: 1024,
            k: 4096,
            group: 64,
        };
        let base = QmmProfile::new("gfx1151", "affine4", 25601).unwrap();
        assert_eq!(base.candidates(s), [Route::Qmv, Route::Wmma]);
        assert_eq!(base.candidates(Shape { group: 32, ..s }), [Route::Qmv]);
        assert!(base.candidates(Shape { group: 16, ..s }).is_empty());
        assert!(base.candidates(Shape { group: 0, ..s }).is_empty());
        assert!(
            base.candidates(Shape {
                n: 32768,
                k: 32768,
                ..s
            })
            .is_empty()
        );
        assert!(base.candidates(Shape { m: 1, ..s }).is_empty());
        let nv = QmmProfile::new("gfx1151", "nvfp4", 25607).unwrap();
        assert_eq!(
            nv.candidates(Shape { group: 16, ..s }),
            [Route::Qmv, Route::DequantGemm]
        );
        assert!(overridden("MLX_ROCM_WMMA_QMM"));
        assert!(overridden("MLX_ROCM_QMM_DEQUANT_GEMM"));
        assert!(!overridden("MLXCEL_ROCM_QMM_TRACE"));
    }
}
