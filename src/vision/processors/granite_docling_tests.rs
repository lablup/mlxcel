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

use super::*;

#[test]
fn granite_docling_reference_grids() {
    // get_tile_grid in mlx-vlm bea7610f, rechecked at 4a59281a: (width, height, rows, cols).
    let p = GraniteDoclingProcessor::default();
    for (width, height, rows, cols) in [
        (612, 792, 4, 3),
        (1700, 2200, 4, 3),
        (2200, 1700, 3, 4),
        (512, 512, 1, 1),
        (300, 4000, 13, 1),
        (4000, 4000, 5, 5),
        (5120, 2048, 2, 5),
        (2048, 1000, 2, 4),
    ] {
        assert_eq!(p.tile_grid(width, height), PageGrid { rows, cols });
    }
}

#[test]
fn granite_docling_checkpoint_dense_rule_and_seq_len() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("processor_config.json"),
        r#"{"image_seq_len":256,"image_processor":{"dense_max_aspect":2.5,"dense_max_patches":54,"dense_max_scale":0.75}}"#).unwrap();
    let p = GraniteDoclingProcessor::from_model_dir(dir.path(), 512, 256).unwrap();
    assert_eq!(p.tile_grid(4000, 4000), PageGrid { rows: 7, cols: 7 });
    assert_eq!(p.tile_grid(5120, 2048), PageGrid { rows: 4, cols: 10 });
    assert_eq!(p.image_seq_len, 256);
    assert!(GraniteDoclingProcessor::from_model_dir(dir.path(), 512, 64).is_err());
}

#[test]
fn granite_docling_published_dense_rule_matches_upstream() {
    // GraniteDoclingImageProcessor(**processor_config["image_processor"]).get_tile_grid
    // in mlx-vlm 4a59281a, for each published processor_config.json:
    // (width, height, rows, cols).
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/granite_docling");
    for (config, seq_len, expected) in [
        (
            "ref",
            256,
            [
                (612, 792, 4, 3),
                (1700, 2200, 4, 3),
                (2200, 1700, 3, 4),
                (512, 512, 1, 1),
                (300, 4000, 13, 1),
                (4000, 4000, 7, 7),
                (5120, 2048, 4, 10),
                (2048, 1000, 2, 4),
            ],
        ),
        (
            "ref-500m",
            64,
            [
                (612, 792, 4, 3),
                (1700, 2200, 4, 3),
                (2200, 1700, 3, 4),
                (512, 512, 1, 1),
                (300, 4000, 13, 1),
                (4000, 4000, 5, 5),
                (5120, 2048, 4, 10),
                (2048, 1000, 2, 4),
            ],
        ),
    ] {
        let p =
            GraniteDoclingProcessor::from_model_dir(&fixtures.join(config), 512, seq_len).unwrap();
        for (width, height, rows, cols) in expected {
            assert_eq!(
                p.tile_grid(width, height),
                PageGrid { rows, cols },
                "{config} {width}x{height}"
            );
        }
    }
}

#[test]
fn granite_docling_local_and_global_tiles_match_pillow() {
    let p = GraniteDoclingProcessor {
        size: TileSize {
            width: 2,
            height: 2,
        },
        max_patches: 2,
        ..Default::default()
    };
    let page = DynamicImage::ImageRgb8(RgbImage::from_fn(5, 3, |x, y| {
        image::Rgb([
            (x * 47 + y * 19) as u8,
            (x * 11 + y * 83) as u8,
            (x * 21 + y * 57) as u8,
        ])
    }));
    let (values, grid) = p.normalized_page(&page).unwrap();
    assert_eq!(grid, PageGrid { rows: 1, cols: 2 });
    // mlx-vlm bea7610f _tiles: Pillow BICUBIC 4x2 canvas and 2x2 global.
    let bytes = [
        12u8, 28, 21, 70, 41, 47, 38, 142, 99, 96, 155, 125, 130, 55, 73, 188, 68, 99, 156, 169,
        151, 214, 182, 177, 46, 35, 36, 154, 61, 84, 72, 149, 114, 180, 175, 162,
    ];
    let means = [0.48145466, 0.4578275, 0.40821073];
    let stds = [0.26862954, 0.261_302_6, 0.275_777_1];
    assert_eq!(values.len(), bytes.len());
    for (i, byte) in bytes.iter().enumerate() {
        let want = (f32::from(*byte) / 255. - means[i % 3]) / stds[i % 3];
        assert!(
            (values[i] - want).abs() < 1e-5,
            "index {i}: {} != {want}",
            values[i]
        );
    }
}

#[test]
fn granite_docling_alpha_is_composited_onto_white() {
    let page = DynamicImage::ImageRgba8(
        image::RgbaImage::from_raw(2, 1, vec![0, 0, 0, 0, 10, 20, 30, 128]).unwrap(),
    );
    assert_eq!(
        white_background(&page).unwrap().as_raw(),
        &[255, 255, 255, 132, 137, 142]
    );
    let invalid = DynamicImage::ImageRgba32F(
        image::ImageBuffer::from_raw(1, 1, vec![1.1, 0., 0., 1.]).unwrap(),
    );
    assert!(white_background(&invalid).is_err());
}

#[test]
fn granite_docling_gray16_matches_pillow_rgb_conversion() {
    let page = DynamicImage::ImageLuma16(
        image::ImageBuffer::from_raw(6, 1, vec![0, 1, 254, 255, 256, 65535]).unwrap(),
    );
    let rgb = white_background(&page).unwrap();
    for (pixel, expected) in rgb.pixels().zip([0, 1, 254, 255, 255, 255]) {
        assert_eq!(pixel.0, [expected; 3]);
    }
}

// Transformers 5.24.1, Pillow 13.0.0: processor(text="<image><doclang>",
// images=[docling_technical_report_p1.png], return_tensors="np").
fn check_published_page(config: &str, seq_len: usize, ids_sha256: &str) -> Result<()> {
    use crate::multimodal::granite_docling_prompt::expand_pages;
    use crate::sha256_hex::sha256_hex;
    use sha2::{Digest, Sha256};

    let tokenizer_path =
        std::path::PathBuf::from(std::env::var("MLXCEL_TEST_GRANITE_DOCLING_TOKENIZER")?);
    let page = image::open(tokenizer_path.with_file_name("docling_technical_report_p1.png"))?;
    let tokenizer = tokenizers::Tokenizer::from_file(tokenizer_path).map_err(anyhow::Error::msg)?;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/granite_docling")
        .join(config);
    let processor = GraniteDoclingProcessor::from_model_dir(&dir, 512, seq_len)?;
    let (pixels, grid) = processor.normalized_page(&page)?;
    assert_eq!(grid, PageGrid { rows: 4, cols: 3 });
    assert_eq!(pixels.len(), 13 * 512 * 512 * 3);
    let prompt = expand_pages("<image><doclang>", &[grid], processor.image_seq_len)?;
    let ids = tokenizer.encode(prompt, true).map_err(anyhow::Error::msg)?;
    assert_eq!(
        sha256_hex(
            ids.get_ids()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        ),
        ids_sha256
    );

    // The runtime stores NHWC, while the published oracle hashes NCHW f32 LE.
    let mut hash = Sha256::new();
    for tile in pixels.chunks_exact(512 * 512 * 3) {
        for channel in 0..3 {
            let plane: Vec<_> = tile[channel..]
                .iter()
                .step_by(3)
                .flat_map(|v| v.to_le_bytes())
                .collect();
            hash.update(plane);
        }
    }
    assert_eq!(
        crate::sha256_hex::hex_lower(hash.finalize()),
        "3ed7d664f528cc560e2c79a0258377fe9d508276cded230671220daa7c0981e5"
    );
    Ok(())
}

#[test]
#[ignore = "set MLXCEL_TEST_GRANITE_DOCLING_TOKENIZER to the published tokenizer.json beside docling_technical_report_p1.png"]
fn granite_docling_2b_report_page_digests() -> Result<()> {
    check_published_page(
        "ref",
        256,
        "ce740a7edd315be51bf06ef1c2385542d7c43e67cf727aa32d1aaaae8de6655d",
    )
}

#[test]
#[ignore = "set MLXCEL_TEST_GRANITE_DOCLING_TOKENIZER to the published tokenizer.json beside docling_technical_report_p1.png"]
fn granite_docling_500m_report_page_digests() -> Result<()> {
    check_published_page(
        "ref-500m",
        64,
        "287122ee7178edc17963961c8cacf53340bebe634d60379da3ab4ed172462467",
    )
}
