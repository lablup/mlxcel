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

use serde_json::json;

use super::*;

fn boxes(v: Value) -> Vec<Value> {
    v.as_array().unwrap().clone()
}

#[test]
fn to_canvas_clamps_and_rounds_half_to_even() {
    let rows = to_canvas(&boxes(json!([
        {"id": "cat", "desc": "a cat", "bbox": [-0.2, 0.0005, 0.0015, 1.7]},
        {"bbox": [0.25, 0.5, 0.75, 1.0]}
    ])))
    .unwrap();
    assert_eq!(
        rows,
        vec![
            // -0.2 -> 0, 0.5 -> 0 (half to even), 1.5 -> 2, 1.7 -> 1000.
            CanvasRow::Box {
                id: "cat".into(),
                bbox: [0, 0, 2, 1000],
                desc: "a cat".into()
            },
            // A missing id is `obj_{i + 1}`, a missing desc empty.
            CanvasRow::Box {
                id: "obj_2".into(),
                bbox: [250, 500, 750, 1000],
                desc: String::new()
            },
        ]
    );
}

#[test]
fn edit_rows_keep_missing_boxes_as_null() {
    let rows = to_canvas(&boxes(json!([
        {"id": "mug", "from": "ref_image_1", "src_bbox": [0.1, 0.1, 0.2, 0.2], "desc": "move it"},
        {"tgt_bbox": [0, 0, 1, 1]}
    ])))
    .unwrap();
    assert_eq!(
        rows_json(&rows),
        "[{\"id\": \"mug\", \"from\": \"ref_image_1\", \"src_bbox\": [100, 100, 200, 200], \
         \"tgt_bbox\": null, \"desc\": \"move it\"}, {\"id\": \"obj_2\", \"from\": \"\", \
         \"src_bbox\": null, \"tgt_bbox\": [0, 0, 1000, 1000], \"desc\": \"\"}]"
    );
}

#[test]
fn malformed_boxes_are_errors() {
    for (value, needle) in [
        (
            json!([{"bbox": [0.1, 0.2, 0.3]}]),
            "[y_min, x_min, y_max, x_max]",
        ),
        (
            json!([{"desc": "nothing"}]),
            "neither bbox nor src_bbox/tgt_bbox",
        ),
        (json!([{"bbox": [0.1, "a", 0.3, 0.4]}]), "must be numbers"),
        (json!(["not a box"]), "must be an object"),
        // An empty bbox is falsy, as upstream, so it needs src/tgt boxes.
        (json!([{"bbox": []}]), "neither bbox"),
    ] {
        let e = to_canvas(&boxes(value)).unwrap_err().to_string();
        assert!(e.contains(needle), "{e}");
    }
}

#[test]
fn the_json_is_written_as_python_json_dumps() {
    // `ensure_ascii=False`: non-ASCII kept; quotes, backslashes and control
    // characters escaped; ", " and ": " separators.
    let rows = to_canvas(&boxes(json!([
        {"id": "주전자", "desc": "a \"blue\"\\teapot\n\u{1}", "bbox": [0, 0, 0.5, 0.5]}
    ])))
    .unwrap();
    assert_eq!(
        rows_json(&rows),
        "[{\"id\": \"주전자\", \"bbox\": [0, 0, 500, 500], \"desc\": \"a \\\"blue\\\"\\\\teapot\\n\\u0001\"}]"
    );
}

#[test]
fn the_prompt_gets_one_space_and_the_rows() {
    let b = boxes(json!([{"id": "a", "bbox": [0, 0, 1, 1], "desc": "x"}]));
    assert_eq!(
        prompt_with_boxes("A teapot  \n", &b).unwrap(),
        "A teapot [{\"id\": \"a\", \"bbox\": [0, 0, 1000, 1000], \"desc\": \"x\"}]"
    );
    // Without boxes the prompt is untouched, trailing whitespace included.
    assert_eq!(prompt_with_boxes("A teapot  ", &[]).unwrap(), "A teapot  ");
    // Python's rstrip also removes U+001C..U+001F.
    assert!(prompt_with_boxes("p\u{1f}", &b).unwrap().starts_with("p ["));
}

#[test]
fn non_string_ids_are_stringified_and_falsy_ones_defaulted() {
    let rows = to_canvas(&boxes(json!([
        {"id": 7, "bbox": [0, 0, 1, 1]},
        {"id": "", "bbox": [0, 0, 1, 1]},
        {"id": 0, "bbox": [0, 0, 1, 1]}
    ])))
    .unwrap();
    let ids: Vec<&str> = rows
        .iter()
        .map(|r| match r {
            CanvasRow::Box { id, .. } | CanvasRow::Edit { id, .. } => id.as_str(),
        })
        .collect();
    assert_eq!(ids, ["7", "obj_2", "obj_3"]);
}
