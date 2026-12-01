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

//! Row-offloaded engram hash tables.
//!
//! The two V4.1 engram tables are ~384M rows by 256 dims each and dominate a
//! 239 GB checkpoint even at 2 bits. Keeping them resident costs more memory
//! than the rest of the model, so the offloaded path reads only the rows a
//! forward pass asks for:
//!
//! * the safetensors header is parsed once (`data_offsets`, `dtype`, `shape`);
//! * each lookup seeks to the requested rows in the shard and reads just
//!   those bytes;
//! * a quantized table (`weight` packed in `uint32`, plus `scales` and
//!   optionally `biases`) is dequantized on the host before the rows enter
//!   the graph.
//!
//! The loader is a separate module from [`super::engram`] so the row I/O and
//! the hash math can be tested apart. The resident path stays available (the
//! model builder picks it unless `MLXCEL_ENGRAM_OFFLOAD` is set).

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use mlxcel_core::{MlxArray, UniquePtr};

/// One tensor plane inside a shard.
struct RowSource {
    path: PathBuf,
    /// Byte offset of element zero (header length included).
    data_offset: u64,
    /// Bytes per row.
    row_bytes: u64,
    /// Number of rows.
    rows: usize,
    /// Shape of one row.
    row_shape: Vec<i32>,
    /// MLX dtype code for `from_bytes`.
    dtype: i32,
}

impl RowSource {
    fn read(&self, start: usize, count: usize) -> Result<Vec<u8>, String> {
        let mut file = std::fs::File::open(&self.path)
            .map_err(|e| format!("open {}: {e}", self.path.display()))?;
        let offset = self.data_offset + (start as u64) * self.row_bytes;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek {}: {e}", self.path.display()))?;
        let mut bytes = vec![0_u8; count * self.row_bytes as usize];
        file.read_exact(&mut bytes)
            .map_err(|e| format!("read {}: {e}", self.path.display()))?;
        Ok(bytes)
    }

    fn to_array(&self, bytes: &[u8], count: usize) -> UniquePtr<MlxArray> {
        let mut shape = vec![count as i32];
        shape.extend_from_slice(&self.row_shape);
        mlxcel_core::from_bytes(bytes, &shape, self.dtype)
    }
}

/// A hash table whose rows are read from a safetensors shard on demand.
pub(crate) struct OffloadedEngramTable {
    rows: usize,
    dims: usize,
    weight: RowSource,
    scales: Option<RowSource>,
    biases: Option<RowSource>,
    group_size: i32,
    bits: i32,
    mode: String,
}

fn mlx_dtype(name: &str) -> Option<(i32, u64)> {
    Some(match name {
        "F32" => (mlxcel_core::dtype::FLOAT32, 4),
        "F16" => (mlxcel_core::dtype::FLOAT16, 2),
        "BF16" => (mlxcel_core::dtype::BFLOAT16, 2),
        "U32" => (mlxcel_core::dtype::UINT32, 4),
        "U8" | "I8" | "F8_E4M3" => (mlxcel_core::dtype::UINT8, 1),
        _ => return None,
    })
}

fn canonical(raw: &str) -> String {
    let key = raw.strip_prefix("language_model.").unwrap_or(raw);
    if let Some(rest) = key.strip_prefix("layers.") {
        format!("model.layers.{rest}")
    } else {
        key.to_string()
    }
}

/// Canonical tensor name -> (shard filename, raw tensor name).
fn tensor_index(model_dir: &Path) -> Result<HashMap<String, (String, String)>, String> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let mut out = HashMap::new();
    if index_path.exists() {
        let raw = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("read {}: {e}", index_path.display()))?;
        let value: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| format!("parse {}: {e}", index_path.display()))?;
        let map = value
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| format!("{}: missing weight_map", index_path.display()))?;
        for (name, shard) in map {
            let shard = shard
                .as_str()
                .ok_or_else(|| format!("{}: shard is not a string", index_path.display()))?;
            out.insert(canonical(name), (shard.to_string(), name.clone()));
        }
        return Ok(out);
    }
    let shard = "model.safetensors";
    let (_, header) = parse_shard(&model_dir.join(shard))?;
    for name in header.keys() {
        out.insert(canonical(name), (shard.to_string(), name.clone()));
    }
    Ok(out)
}

fn parse_shard(path: &Path) -> Result<(u64, serde_json::Map<String, serde_json::Value>), String> {
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut header_len = [0_u8; 8];
    file.read_exact(&mut header_len)
        .map_err(|e| format!("read header length {}: {e}", path.display()))?;
    let len = u64::from_le_bytes(header_len);
    if len == 0 || len > 512 * 1024 * 1024 {
        return Err(format!(
            "{}: implausible safetensors header length {len}",
            path.display()
        ));
    }
    let mut header_bytes = vec![0_u8; len as usize];
    file.read_exact(&mut header_bytes)
        .map_err(|e| format!("read header {}: {e}", path.display()))?;
    let value: serde_json::Value = serde_json::from_slice(&header_bytes)
        .map_err(|e| format!("parse header {}: {e}", path.display()))?;
    let map = value
        .as_object()
        .ok_or_else(|| format!("{}: header is not an object", path.display()))?
        .clone();
    Ok((8 + len, map))
}

fn row_source(
    model_dir: &Path,
    index: &HashMap<String, (String, String)>,
    name: &str,
) -> Result<Option<RowSource>, String> {
    let Some((shard, raw)) = index.get(name) else {
        return Ok(None);
    };
    let path = model_dir.join(shard);
    let (data_start, header) = parse_shard(&path)?;
    let tensor = header
        .get(raw)
        .ok_or_else(|| format!("{}: missing tensor {raw}", path.display()))?;
    let dtype_name = tensor
        .get("dtype")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("{raw}: missing dtype"))?;
    let (dtype, item_size) = mlx_dtype(dtype_name)
        .ok_or_else(|| format!("{raw}: unsupported safetensors dtype {dtype_name}"))?;
    let shape: Vec<i32> = tensor
        .get("shape")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("{raw}: missing shape"))?
        .iter()
        .map(|v| v.as_i64().unwrap_or(0) as i32)
        .collect();
    let offsets = tensor
        .get("data_offsets")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("{raw}: missing data_offsets"))?;
    let start = offsets.first().and_then(|v| v.as_u64()).unwrap_or(0);
    if shape.is_empty() {
        return Err(format!("{raw}: empty shape"));
    }
    let row_shape = shape[1..].to_vec();
    let per_row: i64 = row_shape.iter().map(|&d| i64::from(d)).product();
    Ok(Some(RowSource {
        path,
        data_offset: data_start + start,
        row_bytes: per_row as u64 * item_size,
        rows: shape[0] as usize,
        row_shape,
        dtype,
    }))
}

impl OffloadedEngramTable {
    /// Open the table under `prefix`, or return `None` when the shard has no
    /// such tensor.
    pub(crate) fn open(
        model_dir: &Path,
        prefix: &str,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<Option<Self>, String> {
        let index = tensor_index(model_dir)?;
        let Some(weight) = row_source(model_dir, &index, &format!("{prefix}.weight"))? else {
            return Ok(None);
        };
        let rows = weight.rows;
        // The reference accepts both the converted `scales` name and the
        // native singular `scale` alias (`removesuffix("s")`), so a pack that
        // stores native names is not mis-read as unquantized.
        let scales = match row_source(model_dir, &index, &format!("{prefix}.scales"))? {
            Some(source) => Some(source),
            None => row_source(model_dir, &index, &format!("{prefix}.scale"))?,
        };
        let biases = row_source(model_dir, &index, &format!("{prefix}.biases"))?;
        // A packed plane stores `dims * bits / 32` uint32 per row.
        let dims = if scales.is_some() && weight.dtype == mlxcel_core::dtype::UINT32 {
            weight.row_shape[0] as usize * 32 / bits.max(1) as usize
        } else {
            weight.row_shape[0] as usize
        };
        Ok(Some(Self {
            rows,
            dims,
            weight,
            scales,
            biases,
            group_size,
            bits,
            mode: mode.to_string(),
        }))
    }

    #[cfg(test)]
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    #[cfg(test)]
    pub(crate) fn dims(&self) -> usize {
        self.dims
    }

    /// Read `count` rows starting at `start` and dequantize them.
    fn read_rows(&self, start: usize, count: usize) -> Result<UniquePtr<MlxArray>, String> {
        if start + count > self.rows {
            return Err(format!(
                "engram row range {start}..{} exceeds {} rows",
                start + count,
                self.rows
            ));
        }
        let weight = self
            .weight
            .to_array(&self.weight.read(start, count)?, count);
        let Some(scales) = &self.scales else {
            return Ok(mlxcel_core::astype(&weight, mlxcel_core::dtype::FLOAT32));
        };
        let scales_arr = scales.to_array(&scales.read(start, count)?, count);
        let biases_arr = match &self.biases {
            Some(b) => Some(b.to_array(&b.read(start, count)?, count)),
            None => None,
        };
        let bias_ptr = biases_arr
            .as_ref()
            .map_or(std::ptr::null(), |b| &**b as *const MlxArray);
        // SAFETY: the planes were checked above; MLX only reads them for the
        // duration of the call, and `bias_ptr` is either null or a live array.
        let out = unsafe {
            mlxcel_core::dequantize(
                &weight,
                &scales_arr,
                bias_ptr,
                self.group_size,
                self.bits,
                &self.mode,
            )
        };
        Ok(mlxcel_core::astype(&out, mlxcel_core::dtype::FLOAT32))
    }

    /// Gather the requested rows. `indices` is any int32 shape; the result is
    /// `indices.shape ++ [dims]`.
    pub(crate) fn gather(&self, indices: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(indices);
        let flat = host_i32(indices);
        let mut combined: Option<UniquePtr<MlxArray>> = None;
        for &row in &flat {
            let row_arr = self
                .read_rows(row as usize, 1)
                .unwrap_or_else(|e| panic!("engram offloaded row read: {e}"));
            combined = Some(match combined {
                None => row_arr,
                Some(acc) => mlxcel_core::concatenate(&acc, &row_arr, 0),
            });
        }
        let total: i32 = shape.iter().product();
        let combined = combined.unwrap_or_else(|| {
            mlxcel_core::zeros(&[total, self.dims as i32], mlxcel_core::dtype::FLOAT32)
        });
        let mut out_shape = shape;
        out_shape.push(self.dims as i32);
        mlxcel_core::reshape(&combined, &out_shape)
    }
}

/// Read an int32 array back to the host exactly (no f32 round trip, which
/// would lose rows above 2**24).
fn host_i32(arr: &MlxArray) -> Vec<i32> {
    let as_i32 = if mlxcel_core::array_dtype(arr) == mlxcel_core::dtype::INT32 {
        mlxcel_core::copy(arr)
    } else {
        mlxcel_core::astype(arr, mlxcel_core::dtype::INT32)
    };
    mlxcel_core::eval(&as_i32);
    mlxcel_core::array_to_raw_bytes(&as_i32)
        .chunks_exact(4)
        .map(|chunk| i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

#[cfg(test)]
#[path = "deepseek_v41_engram_table_tests.rs"]
mod deepseek_v41_engram_table_tests;
