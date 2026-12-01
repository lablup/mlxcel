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

//! Time the first and subsequent tower forwards of a fresh process separately.
use mlxcel::{LoadedModel, initialize_runtime, load_model};
use mlxcel_core as mx;
use std::{path::Path, time::Instant};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let [_, model_path, size] = args.as_slice() else {
        panic!("usage: qwen3_vl_tower_timing MODEL_DIR 256x256|640x384");
    };
    let (width, height) = match size.as_str() {
        "256x256" => (256, 256),
        "640x384" => (640, 384),
        _ => panic!("unsupported size: {size}"),
    };
    let _runtime = initialize_runtime();
    let (LoadedModel::Qwen3VL(model), _) = load_model(Path::new(model_path)).unwrap() else {
        panic!("expected Qwen3-VL");
    };
    let image = image::RgbImage::from_fn(width, height, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    });
    let (pixels, grid) = model.processor.preprocess_with_grid(&[image.into()]);
    let embedding = model
        .text_model
        .get_embed_tokens(&mx::from_slice_i32(&[0], &[1, 1]));
    let pixels = mx::astype(&pixels, mx::array_dtype(&embedding));
    mx::eval(&pixels);
    let encoder = model.vision_encoder.as_ref().unwrap();
    let mut samples = Vec::new();
    for _ in 0..13 {
        let start = Instant::now();
        let output = encoder.forward_with_grid(&pixels, &grid);
        mx::eval(&output.hidden_states);
        for feature in &output.deepstack_features {
            mx::eval(feature);
        }
        samples.push(start.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "size={size} grid={grid:?} first_ms={} warm_ms={:?}",
        samples[0],
        &samples[3..]
    );
}
