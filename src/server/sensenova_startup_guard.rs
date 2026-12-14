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

//! Startup refusals for the looped Qwen 3.5 families: SenseNova-Loop
//! (`sensenova_loop`, #3217) and the ACE-Music language model (#3938).
//!
//! The speculative round loops (MTP, DFlash, full-model drafters), the
//! tensor-parallel runtime and pipeline stages all run the Qwen 3.5 decoder
//! over its physical layers once each, without the loop.
//! The worker's own dispatch would only decline a drafter and fall back to
//! classic decode, so the pairing is refused here, by name, before the model
//! loads.

use anyhow::Result;

use super::ServerStartupConfig;

/// Refuse a draft model, tensor parallelism or pipeline parallelism on a
/// looped checkpoint; every other model passes. Named after the first family;
/// [`crate::models::looped_runtime`] holds the list.
///
/// Used by: `start_server` and the WebUI next-load profile admission.
pub(crate) fn validate_sensenova_loop_unsupported_startup(
    startup: &ServerStartupConfig,
) -> Result<()> {
    // An unreadable checkpoint is reported by the loader.
    let Ok(model_type) = crate::models::get_model_type(&startup.model_path) else {
        return Ok(());
    };
    let speculative = startup.draft_model_path.is_some()
        || startup.draft_kind.is_some()
        || startup.draft_block_size.is_some();
    let pipeline = startup.pp_layers.is_some()
        || startup.pp_auto.is_some()
        || startup.pp_peer
        || startup.enable_elastic_pp;
    match crate::models::looped_runtime::unsupported_runtime_reason(
        model_type,
        speculative,
        startup.tp_size > 1,
        pipeline,
    ) {
        Some(reason) => Err(anyhow::anyhow!("{reason}")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::validate_sensenova_loop_unsupported_startup;
    use crate::server::ServerStartupConfig;

    fn model_dir(config: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("temp model dir");
        std::fs::write(dir.path().join("config.json"), config).expect("config.json");
        dir
    }

    fn sensenova_dir() -> tempfile::TempDir {
        model_dir(r#"{"model_type":"sensenova_loop","vision_config":{"depth":27}}"#)
    }

    fn refusal(mutate: impl FnOnce(&mut ServerStartupConfig)) -> String {
        let dir = sensenova_dir();
        let mut startup = ServerStartupConfig {
            model_path: dir.path().to_path_buf(),
            ..ServerStartupConfig::default()
        };
        mutate(&mut startup);
        validate_sensenova_loop_unsupported_startup(&startup)
            .expect_err("refused")
            .to_string()
    }

    #[test]
    fn drafters_tensor_and_pipeline_parallelism_are_refused_by_name() {
        let speculative: [Box<dyn FnOnce(&mut ServerStartupConfig)>; 3] = [
            Box::new(|s| s.draft_model_path = Some(PathBuf::from("/drafter"))),
            Box::new(|s| s.draft_kind = Some("mtp".to_string())),
            Box::new(|s| s.draft_block_size = Some(16)),
        ];
        for mutate in speculative {
            let error = refusal(mutate);
            assert!(error.contains("speculative decoding"), "{error}");
            assert!(error.contains("sensenova_loop"), "{error}");
        }
        let error = refusal(|s| s.tp_size = 2);
        assert!(error.contains("tensor-parallel"), "{error}");
        let error = refusal(|s| s.pp_layers = Some("0-15,16-31".to_string()));
        assert!(error.contains("pipeline-parallel"), "{error}");
        let error = refusal(|s| s.enable_elastic_pp = true);
        assert!(error.contains("pipeline-parallel"), "{error}");
    }

    #[test]
    fn a_plain_launch_and_other_models_pass() {
        let dir = sensenova_dir();
        let plain = ServerStartupConfig {
            model_path: dir.path().to_path_buf(),
            ..ServerStartupConfig::default()
        };
        validate_sensenova_loop_unsupported_startup(&plain).expect("plain launch");
        let other = model_dir(r#"{"model_type":"llama"}"#);
        let drafted = ServerStartupConfig {
            model_path: other.path().to_path_buf(),
            draft_kind: Some("mtp".to_string()),
            ..ServerStartupConfig::default()
        };
        validate_sensenova_loop_unsupported_startup(&drafted).expect("not this family");
    }
}

#[cfg(test)]
mod ace_music_tests {
    use super::validate_sensenova_loop_unsupported_startup as validate;
    use crate::server::ServerStartupConfig;

    #[test]
    fn a_drafter_is_refused_for_a_directory_with_a_loop() {
        let dir = tempfile::tempdir().expect("temp model dir");
        let config = r#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text"}}"#;
        std::fs::write(dir.path().join("config.json"), config).expect("config.json");
        let mut startup = ServerStartupConfig {
            model_path: dir.path().to_path_buf(),
            draft_kind: Some("mtp".to_string()),
            ..ServerStartupConfig::default()
        };
        validate(&startup).expect("plain Qwen 3.5 takes a drafter");

        std::fs::create_dir(dir.path().join("loop")).expect("loop dir");
        std::fs::write(dir.path().join("loop/config.json"), "{}").expect("loop config");
        let error = validate(&startup).expect_err("refused").to_string();
        assert!(error.contains("ACE-Music"), "{error}");
        startup.draft_kind = None;
        validate(&startup).expect("a plain launch");
    }
}
