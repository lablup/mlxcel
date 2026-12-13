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
use crate::models::embedding_test_support::mlx_test_guard;

const MAX: usize = 1000;

fn latents(frames: i32) -> mlxcel_core::UniquePtr<MlxArray> {
    mlxcel_core::zeros(&[frames, 128], dtype::FLOAT32)
}

fn window(reference: Option<&MlxArray>, redo: usize) -> LatentRequest<'_> {
    LatentRequest::new(LatentMode::Window { reference, redo }, 0)
}

fn error(tokens: &[u32], request: &LatentRequest<'_>) -> String {
    Layout::check(tokens, request, MAX).unwrap_err().to_string()
}

#[test]
fn layouts_of_both_modes() {
    let _guard = mlx_test_guard();
    let whole = LatentRequest::new(LatentMode::WholeSong, 0);
    assert_eq!((whole.steps, whole.cfg_scale), (15, 1.0));
    for (frames, rows) in [(1, 2), (12, 12), (13, 14)] {
        let got = Layout::check(&vec![0; frames as usize], &whole, MAX).unwrap();
        let want = Layout {
            frames,
            rows,
            attended: rows,
            mark_padding: true,
            reference: 0,
            locked: 0,
        };
        assert_eq!(got, want);
    }
    let reference = latents(6);
    let got = Layout::check(&[1; 13], &window(Some(&reference), 2), MAX).unwrap();
    let want = Layout {
        frames: 13,
        rows: 768,
        attended: 13,
        mark_padding: false,
        reference: 6,
        locked: 4,
    };
    assert_eq!(got, want);
}

#[test]
fn bad_requests_name_the_value() {
    let _guard = mlx_test_guard();
    let whole = LatentRequest::new(LatentMode::WholeSong, 0);
    let (six, wrong) = (latents(6), mlxcel_core::zeros(&[6, 64], dtype::FLOAT32));
    let ids = mlxcel_core::zeros(&[6, 128], dtype::INT32);
    // An odd song needs a row for its padding too.
    let odd = Layout::check(&[0; 999], &whole, 999).unwrap_err();
    assert!(odd.to_string().contains("limit of 998"), "{odd}");
    assert!(Layout::check(&[0; 998], &whole, 999).is_ok());
    let cases = [
        (vec![], whole, "got 0"),
        (vec![3, 32768], whole, "32768 at position 1"),
        (vec![0; 1001], whole, "1001"),
        (vec![0; 769], window(None, 0), "769"),
        (vec![0; 6], window(Some(&six), 0), "6 frames"),
        (vec![0; 9], window(Some(&six), 7), "(7)"),
        (vec![0; 9], window(None, 1), "(1)"),
        (vec![0; 9], window(Some(&six), usize::MAX), "redo"),
        (vec![0; 9], window(Some(&wrong), 0), "[6, 64]"),
        (vec![0; 9], window(Some(&ids), 0), "float"),
        (vec![0; 9], LatentRequest { steps: 0, ..whole }, "got 0"),
        (
            vec![0; 9],
            LatentRequest {
                steps: 1001,
                ..whole
            },
            "steps must be in 1..=1000, got 1001",
        ),
        (
            vec![0; 9],
            LatentRequest {
                cfg_scale: f64::NAN,
                ..whole
            },
            "NaN",
        ),
        (
            vec![0; 9],
            LatentRequest {
                cfg_scale: 1e39,
                ..whole
            },
            "cfg_scale must be finite in float32",
        ),
        (
            vec![0; 9],
            LatentRequest {
                noise: Some(&six),
                ..whole
            },
            "noise has 6 frames, expected 9",
        ),
        (
            vec![0; 9],
            LatentRequest {
                noise: Some(&six),
                ..window(None, 0)
            },
            "expected 9 or 768",
        ),
    ];
    for (tokens, request, want) in &cases {
        let got = error(tokens, request);
        assert!(got.contains(want), "{want}: {got}");
    }
}
