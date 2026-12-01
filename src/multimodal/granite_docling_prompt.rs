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

//! Page prompt expansion, derived from mlx-vlm bea7610f (MIT) and the
//! Transformers GraniteDocling processor (Apache-2.0); see NOTICE.
use crate::vision::processors::granite_docling::PageGrid;
use anyhow::{Result, ensure};
use std::fmt::Write;

const IMAGE: &str = "<image>";
const FRAME: &str = "<fake_token_around_image>";

pub(crate) fn check_placeholders(prompt: &str, pages: usize) -> Result<()> {
    let markers = prompt.matches(IMAGE).count();
    ensure!(
        markers == pages,
        "Granite Docling prompt has {markers} image placeholders for {pages} pages"
    );
    Ok(())
}

/// Expand the rendered text before tokenization: a tokenizer may encode the
/// two newlines before the global tile as one BPE token, or join a final row's
/// newline with text immediately following a single-tile page.
pub(crate) fn expand_pages(
    prompt: &str,
    grids: &[PageGrid],
    tokens_per_tile: usize,
) -> Result<String> {
    check_placeholders(prompt, grids.len())?;
    let tokens = IMAGE.repeat(tokens_per_tile);
    let mut parts = prompt.split(IMAGE);
    let mut output = String::from(parts.next().unwrap_or_default());
    for (grid, suffix) in grids.iter().zip(parts) {
        for row in 1..=grid.rows {
            for col in 1..=grid.cols {
                write!(output, "{FRAME}<row_{row}_col_{col}>{tokens}")?;
            }
            output.push('\n');
        }
        if grid.tile_count() > 1 {
            write!(output, "\n{FRAME}<global-img>{tokens}{FRAME}")?;
        }
        output.push_str(suffix);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granite_docling_matches_upstream_single_and_split_page_framing() {
        // mlx-vlm bea7610f GraniteDoclingProcessor._page_prompt, short runs.
        let output = expand_pages(
            "a<image>b<image>c",
            &[PageGrid { rows: 1, cols: 1 }, PageGrid { rows: 2, cols: 3 }],
            2,
        )
        .unwrap();
        let expected = concat!(
            "a<fake_token_around_image><row_1_col_1><image><image>\nb",
            "<fake_token_around_image><row_1_col_1><image><image>",
            "<fake_token_around_image><row_1_col_2><image><image>",
            "<fake_token_around_image><row_1_col_3><image><image>\n",
            "<fake_token_around_image><row_2_col_1><image><image>",
            "<fake_token_around_image><row_2_col_2><image><image>",
            "<fake_token_around_image><row_2_col_3><image><image>\n\n",
            "<fake_token_around_image><global-img><image><image><fake_token_around_image>c"
        );
        assert_eq!(output, expected);
    }

    #[test]
    fn granite_docling_rejects_missing_or_extra_page() {
        assert!(check_placeholders("<doclang>", 1).is_err());
        assert!(check_placeholders("<image><image>", 1).is_err());
    }
    // Reference IDs from mlx-vlm bea7610f _page_prompt, encoded with the published
    // ibm-granite/granite-docling-v2-{2b,500m} tokenizer.json (SHA256
    // 15021f1dcf6a15acdd41da0894165be39af26e75ca96b0bcd9db9a444fa62461).
    // The two processor configs use 256 and 64 tokens per coarse tile respectively.
    #[test]
    #[ignore = "set MLXCEL_TEST_GRANITE_DOCLING_TOKENIZER to the published tokenizer.json"]
    fn published_tokenizer_matches_upstream_page_prompt() {
        let path = std::env::var("MLXCEL_TEST_GRANITE_DOCLING_TOKENIZER").unwrap();
        let tokenizer = tokenizers::Tokenizer::from_file(path).unwrap();
        for seq_len in [64, 256] {
            for (grid, fixture) in [
                ((1, 1), &[100328, 100867, 100337, 198][..]),
                (
                    (2, 3),
                    &[
                        100328, 100867, 100337, 100328, 100868, 100337, 100328, 100869, 100337,
                        198, 100328, 100883, 100337, 100328, 100884, 100337, 100328, 100885,
                        100337, 271, 100328, 100333, 100337, 100328,
                    ][..],
                ),
            ] {
                let prompt = expand_pages(
                    "<image>",
                    &[PageGrid {
                        rows: grid.0,
                        cols: grid.1,
                    }],
                    seq_len,
                )
                .unwrap();
                let ids = tokenizer.encode(prompt, false).unwrap();
                let expected: Vec<u32> = fixture
                    .iter()
                    .flat_map(|&id| std::iter::repeat_n(id, if id == 100337 { seq_len } else { 1 }))
                    .collect();
                assert_eq!(ids.get_ids(), expected, "grid {grid:?}, length {seq_len}");
            }
        }
    }
}
