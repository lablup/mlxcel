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

//! Stream orphans left after #4040 (#4044): thinking markers inside a call's
//! arguments never cost the call the streamer started.

use super::*;

/// Item 1: a lone `</think>` inside a call's arguments keeps the call.
#[test]
fn a_lone_think_close_inside_call_arguments_is_never_orphaned() {
    for raw in [
        r#"<tool_call>{"name":"get_time","arguments":{"tz":"</think>UTC"}}</tool_call>"#,
        r#"A <tool_call>{"name":"get_time","arguments":{"tz":"</think>UTC"}}</tool_call> B"#,
        r#"<|tool_call|>[{"name": "get_time", "arguments": {"tz": "</think>UTC"}}] after"#,
    ] {
        assert_eq!(assert_no_orphan(raw), 1, "{raw}");
    }
}

/// Item 2: a `<think>` block inside a bare call keeps the arguments the
/// streamer sent.
#[test]
fn a_think_block_inside_a_bare_call_is_never_orphaned() {
    for raw in [
        "<function=get_time><parameter=tz><think>x</think>UTC</parameter></function>",
        "A <function=get_time><parameter=tz><think>x</think>UTC</parameter></function> B",
    ] {
        assert_eq!(assert_no_orphan(raw), 1, "{raw}");
    }
}
