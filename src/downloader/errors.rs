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

//! Translate failed Hub requests into actionable messages for end users.

use anyhow::{Error as AnyError, anyhow};

/// Why a repository metadata request failed.
#[derive(Debug)]
pub(super) enum HubRequestError {
    /// The Hub answered with a non-success HTTP status.
    Status(u16),
    /// No usable answer: connection, body, or parse failure.
    Other(AnyError),
}

impl From<AnyError> for HubRequestError {
    fn from(err: AnyError) -> Self {
        Self::Other(err)
    }
}

/// Word a failed manifest request for the user, with a one-line action for the
/// common HTTP failures (auth, not found, rate limit, server error).
pub(super) fn map_hf_error(
    err: HubRequestError,
    repo_id: &str,
    revision: Option<&str>,
) -> AnyError {
    let rev = revision.unwrap_or("main");
    let context_prefix = format!("repo '{repo_id}' (rev '{rev}')");
    match err {
        HubRequestError::Status(status @ (401 | 403)) => anyhow!(
            "{context_prefix}: authentication failed (HTTP {status}). \
             Pass --token or set HF_TOKEN / HUGGING_FACE_HUB_TOKEN if the repo is gated."
        ),
        HubRequestError::Status(404) => anyhow!(
            "{context_prefix}: not found (HTTP 404). \
             Verify the repository id and that revision '{rev}' exists."
        ),
        HubRequestError::Status(429) => anyhow!(
            "{context_prefix}: rate-limited by Hugging Face (HTTP 429). \
             Retry after a short delay or set HF_TOKEN to use an authenticated quota."
        ),
        HubRequestError::Status(status @ 500..=599) => anyhow!(
            "{context_prefix}: Hugging Face server error (HTTP {status}). \
             This is usually transient, retry shortly."
        ),
        HubRequestError::Status(status) => anyhow!("{context_prefix}: HTTP {status}"),
        HubRequestError::Other(err) => anyhow!("{context_prefix}: {err:#}"),
    }
}

#[cfg(test)]
mod tests {
    use super::{HubRequestError, map_hf_error};

    fn message(err: HubRequestError) -> String {
        format!("{}", map_hf_error(err, "owner/repo", Some("v1")))
    }

    #[test]
    fn common_statuses_name_the_repo_and_an_action() {
        for (status, expected) in [
            (401, "Pass --token or set HF_TOKEN"),
            (403, "Pass --token or set HF_TOKEN"),
            (404, "revision 'v1' exists"),
            (429, "Retry after a short delay"),
            (503, "retry shortly"),
        ] {
            let text = message(HubRequestError::Status(status));
            assert!(text.contains("repo 'owner/repo' (rev 'v1')"), "{text}");
            assert!(text.contains(&format!("HTTP {status}")), "{text}");
            assert!(text.contains(expected), "{text}");
        }
    }

    #[test]
    fn other_failures_keep_their_cause() {
        assert!(message(HubRequestError::Status(418)).ends_with("HTTP 418"));
        let text = message(anyhow::anyhow!("connection refused").into());
        assert!(
            text.contains("owner/repo") && text.contains("connection refused"),
            "{text}"
        );
    }
}
