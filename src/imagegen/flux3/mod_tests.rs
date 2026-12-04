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

use image::{Rgb, RgbImage};
use serde_json::json;

use super::*;

fn extra(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
}

fn options_err(v: Value, n: u32) -> String {
    format!("{:#}", Flux3Options::from_extra(&extra(v), n).unwrap_err())
}

#[test]
fn options_default_to_upstreams_no_expansion_path() {
    let o = Flux3Options::from_extra(&Map::new(), 1).unwrap();
    assert_eq!(o, Flux3Options::default());
    let o = Flux3Options::from_extra(
        &extra(json!({
            "max_sequence_length": 4096,
            "num_images": 3,
            "upsample_prompt": false,
            "prompt_expansion_model": null,
            "boxes": [{"bbox": [0, 0, 1, 1]}],
            "tiled_vae": true
        })),
        3,
    )
    .unwrap();
    assert_eq!(o.max_sequence_length, Some(4096));
    assert_eq!(o.boxes.len(), 1);
}

#[test]
fn prompt_expansion_is_refused_with_the_reason() {
    let e = options_err(json!({"upsample_prompt": true}), 1);
    assert!(e.contains("upsample_prompt is not supported"), "{e}");
    assert!(e.contains("flux-3-image-klein-pup"), "{e}");
    assert!(e.contains("detailed caption"), "{e}");
    let e = options_err(json!({"prompt_expansion_model": "org/pup"}), 1);
    assert!(e.contains("prompt_expansion_model is not supported"), "{e}");
    let e = options_err(json!({"upsample_prompt": "yes"}), 1);
    assert!(e.contains("true or false"), "{e}");
}

#[test]
fn option_bounds() {
    for bad in [json!(0), json!(4097), json!(-1), json!(1.5), json!("80")] {
        let e = options_err(json!({ "max_sequence_length": bad }), 1);
        assert!(e.contains("between 1 and 4096"), "{e}");
    }
    let one = Flux3Options::from_extra(&extra(json!({"max_sequence_length": 1})), 1).unwrap();
    assert_eq!(one.max_sequence_length, Some(1));
    let e = options_err(json!({"num_images": 2}), 1);
    assert!(e.contains("num_images") && e.contains("n = 1"), "{e}");
    let e = options_err(json!({"boxes": {"bbox": [0, 0, 1, 1]}}), 1);
    assert!(e.contains("list of box objects"), "{e}");
    let e = options_err(json!({"boxes": [{"bbox": [0, 0, 1]}]}), 1);
    assert!(e.contains("[y_min, x_min, y_max, x_max]"), "{e}");
}

fn picture(w: u32, h: u32) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
        Rgb([(x % 256) as u8, (y % 256) as u8, 7])
    }))
}

fn edit(references: Vec<DynamicImage>, size: (u32, u32)) -> ImageRequest {
    let mut req = ImageRequest::generate("Make it blue", 42);
    req.task = ImageTask::Edit;
    req.reference_images = references;
    (req.width, req.height) = size;
    req
}

#[test]
fn a_lone_reference_without_a_size_is_cropped_back() {
    // 1000x750 pads to 1008x752; the default edit size is that canvas.
    let size = default_edit_size(1000, 750);
    assert_eq!(size, (1008, 752));
    let plan = Flux3Model::plan(&edit(vec![picture(1000, 750)], size)).unwrap();
    assert_eq!(plan.size, (1008, 752));
    assert_eq!(plan.crop, Some((4, 1, 1004, 751)));
    // An explicit other size samples at that size and keeps it.
    let plan = Flux3Model::plan(&edit(vec![picture(1000, 750)], (512, 512))).unwrap();
    assert_eq!((plan.size, plan.crop), ((512, 512), None));
    // A reference already on the grid has nothing to crop.
    let plan = Flux3Model::plan(&edit(vec![picture(512, 512)], (512, 512))).unwrap();
    assert_eq!((plan.size, plan.crop), ((512, 512), None));
}

#[test]
fn several_references_default_to_the_first_ones_own_size() {
    let refs = vec![picture(3000, 2000), picture(64, 64)];
    let plan = Flux3Model::plan(&edit(refs, default_edit_size(3000, 2000))).unwrap();
    assert_eq!(plan.size, (1248, 832));
    assert_eq!(plan.crop, None);
    assert_eq!(plan.references[0].dimensions(), (1248, 832));
    assert_eq!(plan.references[1].dimensions(), (64, 64));
    // Ten references are accepted by the planner; the count is checked in
    // check_request.
    let ten: Vec<DynamicImage> = (0..10).map(|_| picture(64, 64)).collect();
    assert_eq!(
        Flux3Model::plan(&edit(ten, (64, 64)))
            .unwrap()
            .references
            .len(),
        10
    );
}

#[test]
fn a_plan_too_small_for_the_model_is_an_error() {
    // Two tiny references: the first one's own 16x16 size is below 64.
    let refs = vec![picture(10, 7), picture(10, 7)];
    let e = Flux3Model::plan(&edit(refs, default_edit_size(10, 7)))
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("[64, 4096]"), "{e}");
    let e = Flux3Model::plan(&edit(Vec::new(), (64, 64)))
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("at least one reference"), "{e}");
}
