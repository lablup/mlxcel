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

//! LLaVA-OneVision prompt expansion for still images and native video clips.

use anyhow::{Result, ensure};
use image::DynamicImage;

use crate::vision::LlavaOnevisionVLModel;
use crate::vision::merge::InputEmbeddings;

pub(crate) fn prepare_media(
    model: &LlavaOnevisionVLModel,
    tokens: &mut Vec<i32>,
    images: &[DynamicImage],
    videos: &[Vec<DynamicImage>],
) -> Result<InputEmbeddings> {
    let image_counts: Vec<_> = images
        .iter()
        .map(|image| model.image_token_count(image))
        .collect();
    let video_counts: Vec<_> = videos
        .iter()
        .map(|clip| model.video_token_count(clip.len()))
        .collect();
    let expanded = expand_media(
        tokens,
        [
            ("image", model.image_token_index, image_counts.as_slice()),
            ("video", model.video_token_index, video_counts.as_slice()),
        ],
    )?;
    let ids = mlxcel_core::from_slice_i32(&expanded, &[1, i32::try_from(expanded.len())?]);
    let embeddings = model.media_embeddings(&ids, images, videos)?;
    *tokens = expanded;
    Ok(embeddings)
}

fn expand_media(tokens: &[i32], media: [(&str, i32, &[i32]); 2]) -> Result<Vec<i32>> {
    let mut expanded = Vec::new();
    // Raw CLI prompts have no template markers. Put media before the text in
    // argument order. Templates carrying markers preserve the user's ordering.
    let has_markers = tokens
        .iter()
        .any(|&token| media.iter().any(|&(_, id, _)| token == id));
    let mut markers = Vec::new();
    for (kind, marker, counts) in media {
        let actual = tokens.iter().filter(|&&token| token == marker).count();
        ensure!(
            !has_markers || actual == counts.len(),
            "LLaVA-OneVision prompt has {actual} {kind} placeholders for {} {kind} inputs",
            counts.len(),
        );
        ensure!(
            counts.iter().all(|&count| count > 0),
            "empty LLaVA-OneVision {kind} feature span"
        );
        if !has_markers {
            markers.extend(std::iter::repeat_n(marker, counts.len()));
        }
    }

    let mut images = media[0].2.iter();
    let mut clips = media[1].2.iter();
    for &token in markers.iter().chain(tokens) {
        let copies = if token == media[0].1 {
            *images.next().expect("validated image placeholder count")
        } else if token == media[1].1 {
            *clips.next().expect("validated video placeholder count")
        } else {
            1
        };
        expanded.extend(std::iter::repeat_n(token, copies as usize));
    }
    Ok(expanded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_and_video_spans_follow_prompt_order() {
        let media = [("image", 10, &[2, 3][..]), ("video", 20, &[4][..])];
        assert_eq!(
            expand_media(&[0, 10, 1, 20, 2, 10], media).unwrap(),
            [0, 10, 10, 1, 20, 20, 20, 20, 2, 10, 10, 10]
        );
        assert_eq!(
            expand_media(&[1], media).unwrap(),
            [10, 10, 10, 10, 10, 20, 20, 20, 20, 1]
        );
        let error = expand_media(&[10, 20], media).unwrap_err().to_string();
        assert!(error.contains("1 image placeholders for 2 image inputs"));
    }
}
