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

use mlxcel::server::anthropic_translator::{AnthropicTranslated, anthropic_request_to_chat};

#[test]
fn anthropic_translation_can_be_reconstructed_with_public_fields() {
    let request = serde_json::from_value(serde_json::json!({
        "model": "test",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "question"}],
    }))
    .unwrap();
    let AnthropicTranslated {
        chat_request,
        has_audio_block,
    } = anthropic_request_to_chat(&request);
    let reconstructed = AnthropicTranslated {
        chat_request,
        has_audio_block,
    };
    assert_eq!(reconstructed.chat_request.messages.len(), 1);
}

#[cfg(unix)]
#[test]
fn video_fd_variant_can_be_constructed_and_unpacked_with_owned_fd() {
    use mlxcel::multimodal::video::VideoSource;
    use std::os::fd::{AsRawFd, OwnedFd};
    use std::path::PathBuf;

    let fd: OwnedFd = std::fs::File::open("/dev/null").unwrap().into();
    let original = fd.as_raw_fd();
    let canonical = PathBuf::from("/dev/null");
    let source = VideoSource::Fd { fd, canonical };
    let VideoSource::Fd { fd, canonical } = source else {
        unreachable!();
    };
    let fd: OwnedFd = fd;
    assert_eq!(fd.as_raw_fd(), original);
    assert_eq!(canonical, PathBuf::from("/dev/null"));
}
