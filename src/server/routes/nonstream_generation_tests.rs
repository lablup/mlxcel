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

use super::task_failure;

#[tokio::test]
async fn a_generation_task_panic_message_stays_out_of_the_response() {
    let join_err = tokio::task::spawn_blocking(|| panic!("internal detail"))
        .await
        .expect_err("the task panicked");
    assert!(join_err.to_string().contains("internal detail"));
    let response = crate::server::routes::generation_error_to_response(task_failure(&join_err));
    assert_eq!(
        response.status,
        axum::http::StatusCode::INTERNAL_SERVER_ERROR
    );
    assert_eq!(
        response.error.message,
        "Generation error: the generation task failed"
    );
}
