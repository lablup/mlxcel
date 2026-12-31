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
use clap::Parser;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    args: TuneArgs,
}

fn parse(extra: &[&str]) -> Result<TuneArgs, clap::Error> {
    Cli::try_parse_from(
        ["tune", "--all", "-m", "model"]
            .into_iter()
            .chain(extra.iter().copied()),
    )
    .map(|c| c.args)
}

#[test]
fn consent_and_mode_conflicts() {
    for flag in [
        "--precision",
        "--serving",
        "--kernels",
        "--show-profile",
        "--serve-arg=--verbose",
        "--combined-profile",
    ] {
        assert!(parse(&[flag]).is_err(), "{flag}");
    }
    for flags in [
        &["--max-trials", "1"][..],
        &["--include-numeric"],
        &["--clients", "32"],
        &["--input-len", "0"],
    ] {
        assert!(validate(&parse(flags).unwrap()).is_err(), "{flags:?}");
    }
    assert!(parse(&["--dry-run", "--include-numeric"]).is_ok());
}

#[test]
fn child_profiles_are_explicit_and_tf32_is_inherited() -> Result<()> {
    let output = Path::new("private/trial.json");
    let args = parse(&[
        "--include-numeric",
        "--eval-corpus",
        "corpus",
        "--max-ppl-increase",
        "1.2345%",
        "--max-trials",
        "2",
        "--knob",
        "MLXCEL_PREFILL_CHUNK",
        "--quick",
    ])?;
    for step in [Step::Serving, Step::Kernels, Step::Precision] {
        let cmd = child(&args, step, output)?;
        let env: std::collections::HashMap<_, _> = cmd.get_envs().collect();
        use std::ffi::OsStr;
        assert!(!env.contains_key(OsStr::new("MLX_ENABLE_TF32")));
        assert_eq!(env[OsStr::new(AUTOTUNE_ENV)], None);
        assert_eq!(
            env[OsStr::new(TUNING_PROFILE_ENV)],
            Some(if step == Step::Precision {
                output.as_os_str()
            } else {
                OsStr::new("off")
            })
        );
        assert!(cmd.get_args().all(|s| s != "--include-numeric"));
        let parsed = Cli::try_parse_from(cmd.get_args())?.args;
        assert_eq!(parsed.output.as_deref(), Some(output));
        assert_eq!(parsed.combined_profile, step == Step::Precision);
        assert_eq!(parsed.precision, step == Step::Precision);
        if parsed.precision {
            assert_eq!(parsed.max_ppl_increase, args.max_ppl_increase);
        }
    }
    assert!(child(&parse(&[])?, Step::Precision, output).is_err());
    Ok(())
}

#[test]
#[cfg(unix)]
fn failed_and_timed_out_children_are_not_successes() {
    assert!(
        execute(Command::new("false"), Duration::from_secs(3))
            .unwrap_err()
            .to_string()
            .contains("exited")
    );
    let mut slow = Command::new("sleep");
    slow.arg("10");
    assert!(
        execute(slow, Duration::ZERO)
            .unwrap_err()
            .to_string()
            .contains("timed out")
    );
}
