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
//! The shard is untrusted input, so [`parse_shard`] and [`row_source`]
//! validate every field that could size an allocation, index the file, or
//! reach a tensor constructor: the header length must fit the file, every
//! shape entry must be a positive integer that fits in `i32`, the tensor's
//! `data_offsets` must match its declared byte extent and stay inside the
//! file, and all offset math is checked. A malformed shard returns an error at
//! open instead of panicking or reading past a tensor or the file.
//!
//! The loader is a separate module from [`super::engram`] so the row I/O and
//! the hash math can be tested apart. The resident path stays available (the
//! model builder picks it unless `MLXCEL_ENGRAM_OFFLOAD` is set).

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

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
    /// Read the requested rows into one contiguous buffer, opening the shard
    /// once for the whole gather instead of once per row.
    fn read_rows(&self, rows: &[usize]) -> Result<Vec<u8>, String> {
        let row_bytes = usize::try_from(self.row_bytes).map_err(|_| {
            format!(
                "{}: row width {} does not fit in memory",
                self.path.display(),
                self.row_bytes
            )
        })?;
        let total = rows.len().checked_mul(row_bytes).ok_or_else(|| {
            format!(
                "{}: requested rows overflow the read size",
                self.path.display()
            )
        })?;
        let mut bytes = vec![0_u8; total];
        let mut file = std::fs::File::open(&self.path)
            .map_err(|e| format!("open {}: {e}", self.path.display()))?;
        let mut cursor = 0_usize;
        for &row in rows {
            if row >= self.rows {
                return Err(format!(
                    "{}: engram row {row} is out of range for {} rows",
                    self.path.display(),
                    self.rows
                ));
            }
            let offset = (row as u64)
                .checked_mul(self.row_bytes)
                .and_then(|delta| self.data_offset.checked_add(delta))
                .ok_or_else(|| format!("{}: engram row offset overflows", self.path.display()))?;
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seek {}: {e}", self.path.display()))?;
            file.read_exact(&mut bytes[cursor..cursor + row_bytes])
                .map_err(|e| format!("read {}: {e}", self.path.display()))?;
            cursor += row_bytes;
        }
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

/// Resolve a shard name from the index against the model directory, refusing
/// names that escape it (an absolute path or a `..` component would let a
/// malicious index read an arbitrary file).
fn shard_path(model_dir: &Path, shard: &str) -> Result<PathBuf, String> {
    let candidate = Path::new(shard);
    if candidate.is_absolute()
        || candidate.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(format!(
            "safetensors index shard {shard:?} escapes the model directory"
        ));
    }
    Ok(model_dir.join(candidate))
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
            shard_path(model_dir, shard)?;
            out.insert(canonical(name), (shard.to_string(), name.clone()));
        }
        return Ok(out);
    }
    let shard = "model.safetensors";
    let (_, header, _) = parse_shard(&model_dir.join(shard))?;
    for name in header.keys() {
        out.insert(canonical(name), (shard.to_string(), name.clone()));
    }
    Ok(out)
}

/// Parse one shard header. Returns `(data_start, tensor map, file length)`,
/// where `data_start` is the byte offset at which tensor data begins.
fn parse_shard(
    path: &Path,
) -> Result<(u64, serde_json::Map<String, serde_json::Value>, u64), String> {
    let mut file =
        std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len();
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
    let data_start = 8_u64
        .checked_add(len)
        .ok_or_else(|| format!("{}: safetensors header length overflows", path.display()))?;
    if data_start > file_len {
        return Err(format!(
            "{}: safetensors header length {len} runs past the {file_len}-byte file",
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
    Ok((data_start, map, file_len))
}

fn row_source(
    model_dir: &Path,
    index: &HashMap<String, (String, String)>,
    name: &str,
) -> Result<Option<RowSource>, String> {
    let Some((shard, raw)) = index.get(name) else {
        return Ok(None);
    };
    let path = shard_path(model_dir, shard)?;
    let (data_start, header, file_len) = parse_shard(&path)?;
    let tensor = header
        .get(raw)
        .ok_or_else(|| format!("{}: missing tensor {raw}", path.display()))?;
    let dtype_name = tensor
        .get("dtype")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("{raw}: missing dtype"))?;
    let (dtype, item_size) = mlx_dtype(dtype_name)
        .ok_or_else(|| format!("{raw}: unsupported safetensors dtype {dtype_name}"))?;
    let shape_values = tensor
        .get("shape")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("{raw}: missing shape"))?;
    if shape_values.is_empty() {
        return Err(format!("{raw}: empty shape"));
    }
    let mut shape = Vec::with_capacity(shape_values.len());
    for (axis, value) in shape_values.iter().enumerate() {
        let dim = value
            .as_i64()
            .ok_or_else(|| format!("{raw}: shape[{axis}] is not an integer"))?;
        let dim = i32::try_from(dim)
            .map_err(|_| format!("{raw}: shape[{axis}] {dim} does not fit in i32"))?;
        if dim <= 0 {
            return Err(format!("{raw}: shape[{axis}] must be positive, got {dim}"));
        }
        shape.push(dim);
    }
    let offset_values = tensor
        .get("data_offsets")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| format!("{raw}: missing data_offsets"))?;
    let [start_value, end_value] = offset_values.as_slice() else {
        return Err(format!(
            "{raw}: data_offsets must hold exactly two offsets, got {}",
            offset_values.len()
        ));
    };
    let start = start_value
        .as_u64()
        .ok_or_else(|| format!("{raw}: data_offsets start is not an unsigned integer"))?;
    let end = end_value
        .as_u64()
        .ok_or_else(|| format!("{raw}: data_offsets end is not an unsigned integer"))?;
    if end < start {
        return Err(format!(
            "{raw}: data_offsets end {end} precedes start {start}"
        ));
    }
    let row_shape = shape[1..].to_vec();
    let mut per_row: u64 = 1;
    for &dim in &row_shape {
        per_row = per_row
            .checked_mul(u64::from(dim as u32))
            .ok_or_else(|| format!("{raw}: row width overflows"))?;
    }
    let row_bytes = per_row
        .checked_mul(item_size)
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| format!("{raw}: row width is empty or overflows"))?;
    let rows = shape[0] as u64;
    let declared = end - start;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| format!("{raw}: tensor byte length overflows"))?;
    if declared != expected {
        return Err(format!(
            "{raw}: data_offsets span {declared} bytes, but {rows} rows of {row_bytes} bytes need {expected}"
        ));
    }
    let data_offset = data_start
        .checked_add(start)
        .ok_or_else(|| format!("{raw}: data offset overflows"))?;
    let data_end = data_start
        .checked_add(end)
        .ok_or_else(|| format!("{raw}: data end overflows"))?;
    if data_end > file_len {
        return Err(format!(
            "{raw}: tensor ends at byte {data_end}, past the {file_len}-byte shard"
        ));
    }
    Ok(Some(RowSource {
        path,
        data_offset,
        row_bytes,
        rows: rows as usize,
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
        if weight.row_shape.is_empty() {
            return Err(format!(
                "{prefix}.weight: engram weights need at least two dimensions"
            ));
        }
        let rows = weight.rows;
        // The reference accepts both the converted `scales` name and the
        // native singular `scale` alias (`removesuffix("s")`), so a pack that
        // stores native names is not mis-read as unquantized.
        let scales = match row_source(model_dir, &index, &format!("{prefix}.scales"))? {
            Some(source) => Some(source),
            None => row_source(model_dir, &index, &format!("{prefix}.scale"))?,
        };
        let biases = row_source(model_dir, &index, &format!("{prefix}.biases"))?;
        // The weight range is checked against `rows`; the side planes must
        // cover the same range or a read would cross into a neighbouring
        // tensor.
        if let Some(scales) = &scales
            && scales.rows != rows
        {
            return Err(format!(
                "{prefix}.scales has {} rows, but the weight has {rows}",
                scales.rows
            ));
        }
        if let Some(biases) = &biases
            && biases.rows != rows
        {
            return Err(format!(
                "{prefix}.biases has {} rows, but the weight has {rows}",
                biases.rows
            ));
        }
        // A quantized table is dequantized on every lookup, and MLX's
        // `dequantize` throws on a non-uint32 packed plane, or on non-uint8
        // scales of a bias-free (block-float) one, mid-generation where the
        // throw is an uncatchable abort. Refuse both at open (issue #4119).
        if let Some(scales) = &scales {
            let weight_name = format!("{prefix}.weight");
            mlxcel_core::layers::check_packed_weight_dtype(&weight_name, weight.dtype)?;
            if biases.is_none() {
                mlxcel_core::layers::check_block_float_scales_dtype(
                    &weight_name,
                    &format!("{prefix}.scales"),
                    scales.dtype,
                )?;
            }
        }
        // A packed plane stores `dims * bits / 32` uint32 per row.
        let dims = if scales.is_some() && weight.dtype == mlxcel_core::dtype::UINT32 {
            if bits <= 0 {
                return Err(format!(
                    "{prefix}: quantized engram table needs a positive bit width, got {bits}"
                ));
            }
            if group_size <= 0 {
                return Err(format!(
                    "{prefix}: quantized engram table needs a positive group size, got {group_size}"
                ));
            }
            let packed = u64::from(weight.row_shape[0] as u32)
                .checked_mul(32)
                .ok_or_else(|| format!("{prefix}.weight: packed width overflows"))?
                / bits as u64;
            usize::try_from(packed)
                .map_err(|_| format!("{prefix}.weight: packed width does not fit in memory"))?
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

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    #[cfg(test)]
    pub(crate) fn dims(&self) -> usize {
        self.dims
    }

    /// Read `rows` and dequantize them into one array of `rows.len()` rows.
    fn read_rows(&self, rows: &[usize]) -> Result<UniquePtr<MlxArray>, String> {
        let count = rows.len();
        let weight = self.weight.to_array(&self.weight.read_rows(rows)?, count);
        let Some(scales) = &self.scales else {
            return Ok(mlxcel_core::astype(&weight, mlxcel_core::dtype::FLOAT32));
        };
        let scales_arr = scales.to_array(&scales.read_rows(rows)?, count);
        let biases_arr = match &self.biases {
            Some(b) => Some(b.to_array(&b.read_rows(rows)?, count)),
            None => None,
        };
        let bias_ptr = biases_arr
            .as_ref()
            .map_or(std::ptr::null(), |b| &**b as *const MlxArray);
        // SAFETY: the planes were validated at open to cover the same rows;
        // MLX only reads them for the duration of the call, and `bias_ptr` is
        // either null or a live array.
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
        // The hash layout and table size are checked at load, so a valid
        // configuration only produces ids in range. Clamp defensively so a
        // mismatch can never read out of bounds or panic mid-decode.
        let last_row = self.rows.saturating_sub(1) as i64;
        let rows: Vec<usize> = flat
            .iter()
            .map(|&row| i64::from(row).clamp(0, last_row) as usize)
            .collect();
        let combined = if rows.is_empty() {
            mlxcel_core::zeros(&[0, self.dims as i32], mlxcel_core::dtype::FLOAT32)
        } else {
            self.read_rows(&rows)
                .unwrap_or_else(|e| panic!("engram offloaded row read: {e}"))
        };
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
