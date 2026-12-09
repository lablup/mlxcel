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

//! FLUX.3 layout boxes.
//!
//! A port of `to_canvas` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/flux3/bbox.py>
//! and of the no-expansion branch of `Flux3Image._prepare_prompt` in
//! `flux3/pipeline.py`: boxes normalized to `0..1` are mapped to the `0..1000`
//! canvas and appended to the prompt as one space plus their JSON, written the
//! way Python's `json.dumps(rows, ensure_ascii=False)` writes it (`", "` and
//! `": "` separators, non-ASCII kept), because those bytes are what the text
//! encoder reads.

use anyhow::{Result, bail};
use serde_json::Value;

/// Side of the box canvas.
pub const SCALE: f64 = 1000.0;

/// One canvas row: a target box, or an edit's source and target boxes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanvasRow {
    Box {
        id: String,
        bbox: [i64; 4],
        desc: String,
    },
    Edit {
        id: String,
        from: String,
        src_bbox: Option<[i64; 4]>,
        tgt_bbox: Option<[i64; 4]>,
        desc: String,
    },
}

/// Python truthiness of an optional JSON value.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `str(value or default)`.
fn text_or(v: Option<&Value>, default: &str) -> String {
    if !truthy(v) {
        return default.to_string();
    }
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(other) => other.to_string(),
        None => default.to_string(),
    }
}

/// `grid(box)`: `round(clamp(v, 0, 1) * 1000)` per coordinate, Python's
/// round-half-to-even; `None` for a missing or empty box.
fn grid(index: usize, value: Option<&Value>) -> Result<Option<[i64; 4]>> {
    if !truthy(value) {
        return Ok(None);
    }
    let Some(Value::Array(items)) = value else {
        bail!(
            "box {index}: a box is [y_min, x_min, y_max, x_max], got {}",
            value.unwrap_or(&Value::Null)
        );
    };
    if items.len() != 4 {
        bail!(
            "box {index}: a box is [y_min, x_min, y_max, x_max], got {}",
            Value::Array(items.clone())
        );
    }
    let mut out = [0_i64; 4];
    for (slot, item) in out.iter_mut().zip(items) {
        let Some(v) = item.as_f64() else {
            bail!("box {index}: box coordinates must be numbers, got {item}");
        };
        *slot = (v.clamp(0.0, 1.0) * SCALE).round_ties_even() as i64;
    }
    Ok(Some(out))
}

/// Upstream `to_canvas`: `0..1` boxes to rows on the `0..1000` canvas.
pub fn to_canvas(boxes: &[Value]) -> Result<Vec<CanvasRow>> {
    let mut rows = Vec::with_capacity(boxes.len());
    for (i, b) in boxes.iter().enumerate() {
        let Some(map) = b.as_object() else {
            bail!("box {i} must be an object, got {b}");
        };
        let id = text_or(map.get("id"), &format!("obj_{}", i + 1));
        let desc = text_or(map.get("desc"), "");
        if truthy(map.get("bbox")) {
            let bbox = grid(i, map.get("bbox"))?.expect("truthy box");
            rows.push(CanvasRow::Box { id, bbox, desc });
        } else if truthy(map.get("src_bbox")) || truthy(map.get("tgt_bbox")) {
            rows.push(CanvasRow::Edit {
                id,
                from: text_or(map.get("from"), ""),
                src_bbox: grid(i, map.get("src_bbox"))?,
                tgt_bbox: grid(i, map.get("tgt_bbox"))?,
                desc,
            });
        } else {
            bail!("box {i} has neither bbox nor src_bbox/tgt_bbox");
        }
    }
    Ok(rows)
}

/// A JSON string literal as Python's `json.dumps(..., ensure_ascii=False)`
/// writes it: the same escapes as `serde_json` (`\"`, `\\`, `\n`, `\r`, `\t`,
/// `\b`, `\f` and lowercase `\u00XX` for other control characters).
fn py_string(s: &str) -> String {
    serde_json::to_string(s).expect("a string always serializes")
}

fn py_box(b: Option<&[i64; 4]>) -> String {
    match b {
        None => "null".to_string(),
        Some(b) => format!("[{}, {}, {}, {}]", b[0], b[1], b[2], b[3]),
    }
}

/// `json.dumps(rows, ensure_ascii=False)`.
#[must_use]
pub fn rows_json(rows: &[CanvasRow]) -> String {
    let items: Vec<String> = rows
        .iter()
        .map(|row| match row {
            CanvasRow::Box { id, bbox, desc } => format!(
                "{{\"id\": {}, \"bbox\": {}, \"desc\": {}}}",
                py_string(id),
                py_box(Some(bbox)),
                py_string(desc)
            ),
            CanvasRow::Edit {
                id,
                from,
                src_bbox,
                tgt_bbox,
                desc,
            } => format!(
                "{{\"id\": {}, \"from\": {}, \"src_bbox\": {}, \"tgt_bbox\": {}, \"desc\": {}}}",
                py_string(id),
                py_string(from),
                py_box(src_bbox.as_ref()),
                py_box(tgt_bbox.as_ref()),
                py_string(desc)
            ),
        })
        .collect();
    format!("[{}]", items.join(", "))
}

/// The prompt the text encoder reads: unchanged without boxes, else
/// `f"{prompt.rstrip()} {json}"`.
pub fn prompt_with_boxes(prompt: &str, boxes: &[Value]) -> Result<String> {
    if boxes.is_empty() {
        return Ok(prompt.to_string());
    }
    let rows = to_canvas(boxes)?;
    // Python's `str.rstrip()` also strips the separators U+001C..U+001F,
    // which Rust does not count as whitespace.
    let stripped =
        prompt.trim_end_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c));
    Ok(format!("{stripped} {}", rows_json(&rows)))
}

#[cfg(test)]
#[path = "boxes_tests.rs"]
mod tests;
