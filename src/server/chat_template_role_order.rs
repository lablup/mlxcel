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

//! Detect role-order limitations once per template, without rewriting histories
//! for templates that already render them correctly.

use std::sync::OnceLock;

use serde_json::{Value, json};

use super::{ChatTemplateKwargs, ChatTemplateProcessor, Tool};
use crate::server::types::request::FunctionDefinition;

#[derive(Default)]
pub(super) struct RoleOrderProbes {
    fold_system: OnceLock<bool>,
    fold_tool: OnceLock<bool>,
}

pub(super) struct Folds {
    system: bool,
    tool: bool,
}

impl ChatTemplateProcessor {
    pub(super) fn role_order_folds<'a>(&self, roles: impl Iterator<Item = &'a str>) -> Folds {
        let mut folds = Folds {
            system: false,
            tool: false,
        };
        let mut prev = "";
        for (i, role) in roles.enumerate() {
            let mut effective = role;
            if i > 0
                && role == "system"
                && *self
                    .role_order
                    .fold_system
                    .get_or_init(|| self.needs_system_fold())
            {
                folds.system = true;
                effective = "user";
            }
            if prev == "tool" && effective == "user" {
                folds.tool = *self
                    .role_order
                    .fold_tool
                    .get_or_init(|| self.needs_tool_fold());
            }
            prev = effective;
        }
        folds
    }

    fn probe_renders(&self, mut messages: Value, tools: Option<&[Tool]>, markers: &[&str]) -> bool {
        if self.wrap_string_content {
            for message in messages.as_array_mut().unwrap() {
                message["content"] = json!([{"type":"text", "text":message["content"]}]);
            }
        }
        self.render_raw(&messages, tools, &ChatTemplateKwargs::new(), true)
            .is_ok_and(|s| markers.iter().all(|marker| s.contains(marker)))
    }

    fn needs_system_fold(&self) -> bool {
        let first = "mlxcel_first_system";
        let later = "mlxcel_later_system";
        let system = json!({"role":"system","content":first});
        let user = json!({"role":"user","content":"hello"});
        let assistant = json!({"role":"assistant","content":"hi"});
        !self.probe_renders(
            json!([system,user,{"role":"system","content":later},assistant,user]),
            None,
            &[first, later],
        ) && self.probe_renders(
            json!([{"role":"user","content":later},assistant,user]),
            None,
            &[later],
        )
    }

    fn needs_tool_fold(&self) -> bool {
        let tool = Tool {
            tool_type: "function".into(),
            function: FunctionDefinition {
                name: "f".into(),
                description: Some("test".into()),
                parameters: Some(json!({"type":"object"})),
            },
        };
        let tools = Some(std::slice::from_ref(&tool));
        let user = json!({"role":"user","content":"hello"});
        let call = json!({"role":"assistant","content":"","tool_calls":[{"id":"abcdefghi","type":"function","function":{"name":"f","arguments":{}}}]});
        let result = json!({"role":"tool","tool_call_id":"abcdefghi","content":"mlxcel_result"});
        !self.probe_renders(
            json!([user,call,result,{"role":"user","content":"mlxcel_followup"}]),
            tools,
            &["mlxcel_result", "mlxcel_followup"],
        ) && self.probe_renders(json!([user, call, result]), tools, &["mlxcel_result"])
    }
}

impl Folds {
    pub(super) fn needed(&self) -> bool {
        self.system || self.tool
    }

    pub(super) fn apply(&self, messages: Vec<Value>) -> Value {
        let mut out: Vec<Value> = Vec::with_capacity(messages.len());
        // Whether the last emitted message holds folded system text. Only
        // those user runs are joined, so two user turns the client sent back
        // to back stay separate on a template that accepts them.
        let mut last_folded = false;
        for (i, mut message) in messages.into_iter().enumerate() {
            let folded_system = self.system && i > 0 && message["role"] == "system";
            if folded_system {
                message["role"] = json!("user");
            }
            if message["role"] == "user"
                && let Some(last) = out.last_mut()
                && ((last["role"] == "user" && (folded_system || last_folded))
                    || (self.tool && last["role"] == "tool"))
                && append_content(&mut last["content"], &mut message["content"])
            {
                last_folded |= folded_system;
                continue;
            }
            last_folded = folded_system;
            out.push(message);
        }
        Value::Array(out)
    }
}

/// Preserve typed media parts and tool-call metadata; never stringify them.
fn append_content(left: &mut Value, right: &mut Value) -> bool {
    if let (Value::String(a), Value::String(b)) = (&mut *left, &*right) {
        a.push_str("\n\n");
        a.push_str(b);
        return true;
    }
    if !(left.is_string() || left.is_array()) || !(right.is_string() || right.is_array()) {
        return false;
    }
    if left.is_string() {
        *left = json!([{"type":"text", "text":left.take()}]);
    }
    let parts = left.as_array_mut().expect("content normalized to parts");
    parts.push(json!({"type":"text","text":"\n\n"}));
    match right.take() {
        Value::Array(mut items) => parts.append(&mut items),
        text => parts.push(json!({"type":"text","text":text})),
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::chat_template::ChatMessage;

    #[test]
    fn later_system_text_survives_a_template_that_silently_drops_it() {
        let processor = ChatTemplateProcessor::with_template("{% for m in messages %}{% if m.role != 'system' or loop.first %}[{{m.role}}:{{m.content}}]{% endif %}{% endfor %}".into());
        let messages: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role":"system","content":"first"},{"role":"user","content":"question"},
            {"role":"system","content":"later"},{"role":"assistant","content":"reply"}
        ]))
        .unwrap();
        assert_eq!(
            processor.apply(&messages, None).unwrap(),
            "[system:first][user:question\n\nlater][assistant:reply]"
        );
    }

    #[test]
    fn system_fold_joins_only_the_user_run_that_holds_folded_text() {
        let folds = Folds {
            system: true,
            tool: false,
        };
        let out = folds.apply(vec![
            json!({"role":"system","content":"first"}),
            json!({"role":"user","content":"a"}),
            json!({"role":"user","content":"b"}),
            json!({"role":"assistant","content":"reply"}),
            json!({"role":"system","content":"later"}),
            json!({"role":"user","content":"c"}),
        ]);
        assert_eq!(
            out,
            json!([
                {"role":"system","content":"first"},
                {"role":"user","content":"a"},
                {"role":"user","content":"b"},
                {"role":"assistant","content":"reply"},
                {"role":"user","content":"later\n\nc"},
            ])
        );
    }

    #[test]
    fn user_after_tool_is_joined_without_losing_the_id() {
        let processor = ChatTemplateProcessor::with_template("{% for m in messages %}{% if not loop.first and m.role == 'user' and messages[loop.index0-1].role == 'tool' %}{{raise_exception('bad order')}}{% endif %}[{{m.role}}:{{m.tool_call_id}}:{{m.content}}]{% endfor %}".into());
        let messages = json!([{"role":"tool","tool_call_id":"abcdefghi","content":"result"},{"role":"user","content":"followup"}]);
        assert_eq!(
            processor.apply_raw(&messages, None).unwrap(),
            "[tool:abcdefghi:result\n\nfollowup]"
        );
    }
}
