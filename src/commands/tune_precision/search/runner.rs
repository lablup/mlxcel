// Copyright 2026 Lablup Inc.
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

//! Command plumbing, resumable tuning evidence and one-shot validation.

use super::*;
use mlxcel::precision_quality::{QualityEvaluator, QualityPlan};
use mlxcel_core::{
    cache::{BatchKvQuantConfig, KVCacheMode},
    fp4_runtime,
};
use serde::{Deserialize, Serialize};
use std::{fs, io::Write, process::Command};

/// What the worker sets for itself. None may be one of `PRECISION_SETTINGS`:
/// those are part of an entry's identity, so a value the operator's own
/// starts do not have would make each of them refuse the entry (#4618).
const WORKER_PINS: [(&str, &str); 2] =
    [("MLXCEL_FP4_TRACE", "mask"), ("MLXCEL_DECODE_GRAPHS", "0")];

#[derive(Serialize, Deserialize, PartialEq)]
struct Key {
    identity: PrecisionIdentity,
    search: PrecisionSearch,
    tokenizer: CorpusFingerprint,
    requests: u32,
    min_gain: f64,
}
#[derive(Serialize, Deserialize)]
struct Progress {
    key: Key,
    report: PrecisionReport,
    seeds: Vec<PrecisionCandidate>,
    sealed: bool,
}
impl Progress {
    fn resume(key: Key, path: &Path, seeds: Vec<PrecisionCandidate>) -> Result<Self> {
        if path.try_exists()? {
            let data = read_regular_file_bounded(path, 64 * 1024 * 1024).map_err(|e| anyhow!(e))?;
            let old: Self = serde_json::from_str(&data)?;
            old.report.validate()?;
            ensure!(
                old.key == key && old.report.search == key.search,
                "incompatible precision progress at {}. Choose a different output",
                path.display()
            );
            ensure!(
                !old.sealed
                    && old.report.selected.is_none()
                    && old
                        .report
                        .trials
                        .iter()
                        .all(|t| t.quality.iter().all(|q| q.split == EvaluationSplit::Tuning)),
                "held-out validation already started. Inspect {}",
                path.display()
            );
            return Ok(old);
        }
        Ok(Self {
            report: PrecisionReport::new(key.search.clone()),
            key,
            seeds,
            sealed: false,
        })
    }

    fn save(&self, path: &Path) -> Result<()> {
        self.report.validate()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let temp = path.with_added_extension(format!("{}.tmp", std::process::id()));
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        serde_json::to_writer(&mut f, self)?;
        f.write_all(b"\n")?;
        f.sync_all()?;
        fs::rename(&temp, path)?;
        Ok(())
    }
}

/// How well forced W4A16 repeats itself, the floor under every comparison.
fn repeat_line(repeat: &[QualityMeasurement]) -> String {
    let error = repeat.iter().map(|q| q.logit_error_max).fold(0.0, f64::max);
    let flips: u64 = repeat.iter().map(|q| q.decided_flips).sum();
    format!("W4A16 reference repeated: largest logit error {error}, {flips} decided flips")
}

pub(in crate::commands::tune_precision) fn run(
    args: &TuneArgs,
    plan: &PrecisionPlan,
) -> Result<()> {
    // Restart before any measurement. Never mutate a live inference process.
    if WORKER_PINS
        .iter()
        .any(|(k, v)| std::env::var(k).as_deref() != Ok(*v))
    {
        let status = Command::new(std::env::current_exe()?)
            .args(std::env::args_os().skip(1))
            .envs(WORKER_PINS)
            .status()?;
        ensure!(status.success(), "precision worker exited with {status}");
        return Ok(());
    }
    ensure!(
        plan.switches
            .iter()
            .all(|s| s == "MLXCEL_FP4_MODE" && std::env::var(s).as_deref() == Ok("auto")),
        "unset FP4 overrides before tuning"
    );
    ensure!(
        plan.candidates.len() == 1,
        "a profile requires a single eligible FP4 format"
    );
    let (format, starting) = &plan.candidates[0];
    ensure!(
        (0.0..1.0).contains(&args.min_gain),
        "--min-gain must be a fraction below one"
    );
    let (path, fingerprint) = plan.corpus.as_ref().context("missing corpus")?;
    let text = read_regular_file_bounded(path, MAX_CORPUS_BYTES).map_err(|e| anyhow!(e))?;
    ensure!(
        CorpusFingerprint::of(text.as_bytes()) == *fingerprint,
        "corpus changed during planning"
    );
    let search = PrecisionSearch {
        format: *format,
        objective: plan.objective,
        workloads: vec![plan.workload],
        budget: plan.budget.context("missing quality budget")?,
        corpus: fingerprint.clone(),
        max_trials: plan.max_trials,
    };
    let setup = ProcessSetup {
        kv: KvStorage::resolve(KVCacheMode::Fp16, &BatchKvQuantConfig::default()),
        changes_model_at_load: false,
    };
    let identify = || {
        PrecisionIdentity::read(
            &plan.model_dir,
            &[],
            &setup,
            &DigestCache::from_cache_root(),
        )
    };
    let identity = identify()?;
    check_precision_target(&plan.output, &plan.device, &plan.model, &identity)?;
    let progress = plan.output.with_added_extension("precision-progress.json");
    if let Some(parent) = progress.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(progress.with_added_extension("lock"))?;
    lock.try_lock().context("another search owns this output")?;
    let mut seeds = starting.clone();
    if !progress.try_exists()? && plan.max_trials as usize > seeds.len() {
        seeds.extend(
            crate::commands::tune_kernels::precision_shortlist(args)?
                .into_iter()
                .filter(|c| c.format() == *format),
        );
    }
    let full = PrecisionCandidate::new(
        *format,
        PhaseModes::uniform(Fp4Mode::W4a4),
        RowRules::all(),
        vec![],
    )?;
    let (model, tokenizer) =
        fp4_runtime::with_candidate(&full, || mlxcel::load_model(&plan.model_dir))?;
    let mut quality = QualityPlan::default();
    // Exercise the actual prefill width as well as the chunk boundary.
    quality.short_context = plan.workload.input_len.max(2);
    quality.long_context = quality
        .long_context
        .max(quality.short_context.saturating_add(1));
    quality.chunk = quality.chunk.max(quality.long_context.div_ceil(128));
    // Bound both splits and both decode histories within the profile list limit.
    quality.decode_tokens = plan.workload.output_len.clamp(32, 128);
    let mut gate = QualityEvaluator::new(&model, &tokenizer, &text, quality, search.budget)?;
    let token_digest = CorpusFingerprint::of(&serde_json::to_vec(&tokenizer.encode(&text, true)?)?);
    let key = Key {
        identity,
        search,
        tokenizer: token_digest,
        requests: plan.requests,
        min_gain: args.min_gain,
    };
    let mut state = Progress::resume(key, &progress, seeds)?;
    let baseline = PrecisionCandidate::w4a16(*format);
    while let Some(candidate) = next(&state.report, &state.seeds, plan.layers)? {
        eprintln!("Measuring {candidate}");
        let result = gate.evaluate(&candidate, EvaluationSplit::Tuning)?;
        if state.report.trials.is_empty() {
            eprintln!("{}", repeat_line(&result.repeat));
            for (arm, measurements, policy) in [
                (TrialArm::ForcedW4a16, result.reference, Some(&baseline)),
                (TrialArm::UnchangedDefault, result.unchanged_default, None),
            ] {
                let t = timing::time(&model, gate.tuning_tokens(), plan, policy)?;
                state.report.trials.push(Trial {
                    arm,
                    outcome: TrialOutcome::Control,
                    quality: measurements,
                    timing: vec![t],
                    dispatch: vec![],
                });
            }
        }
        let mut trial = Trial {
            arm: TrialArm::Candidate(candidate.clone()),
            quality: result.candidate,
            dispatch: result.dispatch,
            timing: vec![],
            outcome: TrialOutcome::Accepted,
        };
        if let Some(r) = result.rejection {
            trial.outcome = TrialOutcome::Rejected(r);
        } else {
            let t = timing::time(&model, gate.tuning_tokens(), plan, Some(&candidate))?;
            let reference = state
                .report
                .trials
                .iter()
                .find(|t| t.arm == TrialArm::UnchangedDefault)
                .and_then(|t| t.timing.first())
                .context("missing default measurement")?;
            if !promotion(&t, reference, plan.objective, args.min_gain) {
                trial.outcome = reject(
                    RejectionReason::NoSpeedup,
                    format!(
                        "{} ms vs default {} ms, relative spread {}",
                        t.total_ms, reference.total_ms, t.relative_spread
                    ),
                );
            }
            trial.timing.push(t);
        }
        if let Some(change) = result.ppl_increase {
            eprintln!("Tuning PPL change {:+.3}%", change * 100.0);
        }
        if let Some(t) = trial.timing.first() {
            eprintln!(
                "{:.2} ms, {:.2} output tok/s, {} peak bytes",
                t.total_ms,
                t.output_tok_s,
                t.peak_memory_bytes.unwrap_or_default()
            );
        }
        if let TrialOutcome::Rejected(reason) = &trial.outcome {
            eprintln!("Rejected ({:?}) {}", reason.reason, reason.detail);
        }
        state.report.trials.push(trial);
        state.save(&progress)?;
    }
    // A cancelled validation must never lead to reranking on held-out data.
    state.sealed = true;
    state.save(&progress)?;
    finish(&mut state.report, |winner| {
        let r = gate.evaluate(winner, EvaluationSplit::HeldOut)?;
        if let Some(change) = r.ppl_increase {
            eprintln!("Held-out PPL change {:+.3}%", change * 100.0);
        }
        if let Some(reason) = &r.rejection {
            eprintln!("Held-out rejection ({:?}) {}", reason.reason, reason.detail);
        }
        Ok((r.reference, r.candidate, r.rejection))
    })?;
    state.save(&progress)?;
    if let Some(c) = &state.report.selected {
        ensure!(
            identify()? == state.key.identity,
            "checkpoint or runtime changed while tuning"
        );
        let entry = PrecisionEntry::from_report(
            state.key.identity,
            &state.report,
            &crate::commands::tune_serving::utc_date_today(),
        )?;
        store_precision_entry(&plan.output, &plan.device, &plan.model, &entry)?;
        println!("Selected {c} in {}", plan.output.display());
    } else {
        println!("No candidate cleared both gates. Existing profile unchanged.");
    }
    println!("Measurement report saved to {}", progress.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> Key {
        Key {
            identity: PrecisionIdentity {
                checkpoint: CheckpointIdentity {
                    weights_sha256: "a".repeat(64),
                    weight_files: 1,
                    weight_bytes: 10,
                    metadata_sha256: "b".repeat(64),
                },
                adapters: vec![],
                execution: ExecutionIdentity {
                    backend: "cuda".into(),
                    device: DeviceSignature {
                        name: "device".into(),
                        arch: Some("sm_121".into()),
                    },
                    kv_cache: "fp16".into(),
                    settings: Default::default(),
                    build: BuildIdentity {
                        mlxcel_version: "1".into(),
                        mlx_commit: "a".repeat(40),
                        kernel_sources_sha256: "b".repeat(64),
                        cublaslt_version: 1,
                        fp4_kernels: vec!["test".into()],
                    },
                },
            },
            search: PrecisionSearch {
                format: Fp4Format::MxFp4,
                objective: PrecisionObjective::Latency,
                workloads: vec![PrecisionWorkload {
                    input_len: 32,
                    output_len: 8,
                    concurrency: 1,
                }],
                budget: QualityBudget::new(0.02).unwrap(),
                corpus: CorpusFingerprint::of(b"test corpus"),
                max_trials: 4,
            },
            tokenizer: CorpusFingerprint::of(b"tokens"),
            requests: 3,
            min_gain: 0.02,
        }
    }
    /// A pinned setting that an entry records would keep every ordinary
    /// start from following the entry.
    #[test]
    fn the_worker_changes_no_setting_an_entry_is_bound_to() {
        for (name, _) in WORKER_PINS {
            assert!(!PRECISION_SETTINGS.contains(&name), "{name}");
        }
    }

    #[test]
    fn a_search_does_not_resume_under_another_tf32_setting() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("progress.json");
        let with = |value: Option<&str>| {
            let mut key = key();
            if let Some(value) = value {
                let settings = &mut key.identity.execution.settings;
                settings.insert("MLX_ENABLE_TF32".into(), value.into());
            }
            key
        };
        let saved = Progress::resume(with(Some("0")), &file, vec![]).unwrap();
        saved.save(&file).unwrap();
        assert!(Progress::resume(with(Some("0")), &file, vec![]).is_ok());
        assert!(Progress::resume(with(None), &file, vec![]).is_err());
        assert!(Progress::resume(with(Some("1")), &file, vec![]).is_err());
    }

    #[test]
    fn interruption_preserves_seeds_and_cannot_reopen_validation() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("progress.json");
        let seeds = starting_candidates(Fp4Format::MxFp4, 24).unwrap();
        let mut saved = Progress::resume(key(), &file, seeds.clone()).unwrap();
        saved.save(&file).unwrap();
        assert_eq!(Progress::resume(key(), &file, vec![]).unwrap().seeds, seeds);
        let mut different = key();
        different.identity.execution.device.name = "other".into();
        assert!(Progress::resume(different, &file, vec![]).is_err());
        let mut other = key();
        other.search.workloads[0].input_len = 16;
        assert!(Progress::resume(other, &file, vec![]).is_err());
        saved.sealed = true;
        saved.save(&file).unwrap();
        assert!(Progress::resume(key(), &file, vec![]).is_err());
    }
}
