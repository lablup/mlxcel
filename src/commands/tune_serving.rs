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

//! `mlxcel tune --serving`: end-to-end tuning of the process-wide knobs in
//! [`mlxcel_core::autotune::catalog::KNOBS`] for one model on this device.
//!
//! Each knob is read once per process, so every candidate is a fresh
//! `mlxcel serve` child with the candidate's environment, driven by a
//! built-in streaming load generator (unique random-word prompts, greedy,
//! `ignore_eos`). The search is coordinate descent from the defaults: each
//! knob in turn tries its allowed values on top of the best set so far and
//! keeps a value only when output tokens per second improve by more than
//! `--min-gain`; the winner and the defaults are then measured once more,
//! alternately, and the winner is kept only if it still clears the gain. The
//! result is written as a [`TuningProfile`] that later starts pick up
//! automatically (see the catalog module for the lookup order).

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use futures::StreamExt;
use mlxcel_core::autotune::catalog::{
    DeviceSignature, KNOBS, Knob, Measured, ModelSignature, TUNING_PROFILE_ENV, TuningProfile,
    Workload, knob_applies, user_profile_dir,
};
use mlxcel_core::autotune::profile_file::{check_profile_target, read_profile, update_profile};

use super::tune::TuneArgs;
use mlxcel::tokenizer::{MlxcelTokenizer, load_tokenizer};

/// One measured serving run.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ServingResult {
    pub(crate) output_tok_s: f64,
    pub(crate) mean_ttft_ms: f64,
    pub(super) mean_total_ms: f64,
    pub(super) complete: bool,
    pub(crate) mean_tpot_ms: f64,
    pub(crate) prompt_tokens: f64,
}

const WORDS: &[&str] = &[
    "time", "river", "system", "light", "number", "garden", "market", "theory", "signal", "window",
    "history", "engine", "forest", "language", "pattern", "silver", "machine", "harbor", "energy",
    "village", "memory", "picture", "science", "planet", "letter", "bridge", "winter", "circle",
    "network", "mountain", "color", "kitchen", "problem", "station", "answer", "measure", "ocean",
    "record", "teacher", "summer", "result", "moment", "battery", "island", "method", "paper",
    "travel", "control", "weather", "library",
];

/// Prompt `index` of run `seed`: about `words` pseudo-random words, different
/// from its first word on, so no two requests (and no two runs) share a
/// prefix a prompt cache could reuse.
pub(crate) fn prompt_text(seed: u64, index: u64, words: usize) -> String {
    let mut state = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(index.wrapping_mul(0xD1B5_4A32_D192_ED03))
        | 1;
    let mut out = String::with_capacity(words * 8);
    for i in 0..words {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if i > 0 {
            out.push(' ');
        }
        out.push_str(WORDS[(state % WORDS.len() as u64) as usize]);
    }
    out
}

// Clip in token space, before the clock starts. The server takes text and
// may prepend BOS, so verify the round trip with its own encoding policy.
pub(super) fn make_prompt(
    tokenizer: &MlxcelTokenizer,
    seed: u64,
    i: u64,
    width: usize,
) -> Result<String> {
    let text = prompt_text(seed, i, width + 8);
    let ids = tokenizer.encode(&text, false)?;
    let special = tokenizer
        .encode_prompt(&text)?
        .len()
        .saturating_sub(ids.len());
    let take = width.saturating_sub(special);
    let clipped = tokenizer.decode(
        ids.get(..take).context("could not fill serving prompt")?,
        false,
    )?;
    anyhow::ensure!(
        tokenizer.encode_prompt(&clipped)?.len() == width,
        "cannot represent the requested {width}-token serving prompt"
    );
    Ok(clipped)
}

/// The knobs to search: the explicit `--knob` selection, or every knob that
/// applies to this device and checkpoint (numerics-changing ones only with
/// `--include-numeric`).
pub(crate) fn search_space<'a>(
    args_knobs: &[String],
    include_numeric: bool,
    device: &DeviceSignature,
    model: &ModelSignature,
) -> Result<Vec<&'a Knob>> {
    if !args_knobs.is_empty() {
        return args_knobs
            .iter()
            .map(|name| {
                let k = mlxcel_core::autotune::catalog::knob(name)
                    .with_context(|| format!("--knob {name}: not a tunable knob"))?;
                if device.arch.as_deref().is_some_and(|a| a.starts_with("gfx"))
                    && (!knob_applies(k, device, model) || (k.changes_numerics && !include_numeric))
                {
                    bail!("--knob {name} is unavailable for this ROCm tuning run");
                }
                Ok(k)
            })
            .collect();
    }
    Ok(KNOBS
        .iter()
        .filter(|k| knob_applies(k, device, model) && (include_numeric || !k.changes_numerics))
        .collect())
}

pub(super) struct ServerChild {
    child: Child,
    log: PathBuf,
}

impl Drop for ServerChild {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return;
        }
        // Give Unix servers a chance to release the device on SIGTERM.
        // Windows goes straight to Child::kill and wait.
        #[cfg(unix)]
        {
            // SAFETY: plain signal to a child pid we own.
            unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) };
            for _ in 0..100 {
                if matches!(self.child.try_wait(), Ok(Some(_))) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn log_tail(path: &Path) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(15)..].join("\n")
}

pub(super) fn server_command(
    args: &TuneArgs,
    model: &Path,
    env: &BTreeMap<String, String>,
    port: u16,
    profile: Option<&Path>,
) -> Result<Command> {
    let exe = std::env::current_exe().context("locating the mlxcel binary")?;
    let mut cmd = Command::new(exe);
    cmd.arg("serve")
        .arg("-m")
        .arg(model)
        .args(["--parallel", &args.parallel.to_string()])
        .args(["--ctx-size", &args.ctx_size.to_string()])
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args(&args.serve_args);
    // The caller chooses the entire profile explicitly for each arm.
    // Ambient knobs must not affect comparisons.
    match profile {
        Some(p) => cmd.env(TUNING_PROFILE_ENV, p),
        None => cmd.env(TUNING_PROFILE_ENV, "off"),
    };
    for k in KNOBS {
        cmd.env_remove(k.name);
    }
    cmd.envs(env);
    Ok(cmd)
}

pub(super) fn spawn_server(mut cmd: Command, log: PathBuf) -> Result<ServerChild> {
    let out = std::fs::File::create(&log).with_context(|| format!("creating {}", log.display()))?;
    cmd.stdout(out.try_clone()?)
        .stderr(out)
        .stdin(Stdio::null());
    let child = cmd.spawn().context("spawning mlxcel serve")?;
    Ok(ServerChild { child, log })
}

pub(super) async fn wait_healthy(
    client: &reqwest::Client,
    server: &mut ServerChild,
    port: u16,
) -> Result<()> {
    let url = format!("http://127.0.0.1:{port}/health");
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(1800) {
        if let Ok(Some(status)) = server.child.try_wait() {
            bail!(
                "server exited ({status}) before becoming healthy:\n{}",
                log_tail(&server.log)
            );
        }
        if let Ok(r) = client.get(&url).send().await
            && r.status().is_success()
        {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    bail!(
        "server not healthy after 30 minutes:\n{}",
        log_tail(&server.log)
    )
}

/// (completion tokens, prompt tokens, ttft, total) of one streamed request.
async fn one_request(
    client: &reqwest::Client,
    port: u16,
    model: &str,
    prompt: String,
    max_tokens: u32,
) -> Result<(u64, u64, Duration, Duration)> {
    let body = serde_json::json!({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": true,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    let start = Instant::now();
    let resp = client
        .post(format!("http://127.0.0.1:{port}/v1/completions"))
        .json(&body)
        .send()
        .await?
        .error_for_status()?;
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    let mut ttft = None;
    let (mut completion, mut prompt_tokens, mut chunks) = (0u64, 0u64, 0u64);
    while let Some(bytes) = stream.next().await {
        buf.extend_from_slice(&bytes?);
        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else {
                continue;
            };
            let has_text = v["choices"].as_array().is_some_and(|c| {
                c.iter()
                    .any(|c| c["text"].as_str().is_some_and(|t| !t.is_empty()))
            });
            if has_text {
                chunks += 1;
                ttft.get_or_insert_with(|| start.elapsed());
            }
            if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
                completion = u["completion_tokens"].as_u64().unwrap_or(completion);
                prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(prompt_tokens);
            }
        }
    }
    let total = start.elapsed();
    if completion == 0 {
        completion = chunks;
    }
    Ok((completion, prompt_tokens, ttft.unwrap_or(total), total))
}

pub(super) async fn drive(
    client: &reqwest::Client,
    port: u16,
    model: &str,
    args: &TuneArgs,
    seed: u64,
    prompts: u32,
    prepared: Option<std::sync::Arc<Vec<String>>>,
) -> Result<ServingResult> {
    let words = (args.input_len as usize * 3 / 4).max(1);
    let next = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let start = Instant::now();
    let mut workers = Vec::new();
    for _ in 0..args.concurrency() {
        let (client, model, next) = (client.clone(), model.to_string(), next.clone());
        let out = args.output_len;
        let prepared = prepared.clone();
        workers.push(tokio::spawn(async move {
            let mut done = Vec::new();
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= u64::from(prompts) {
                    break;
                }
                let prompt = match &prepared {
                    Some(texts) => texts[i as usize].clone(),
                    None => prompt_text(seed, i, words),
                };
                done.push(one_request(&client, port, &model, prompt, out).await?);
            }
            anyhow::Ok(done)
        }));
    }
    let mut all = Vec::new();
    for w in workers {
        all.extend(w.await??);
    }
    let wall = start.elapsed().as_secs_f64();
    let n = all.len().max(1) as f64;
    let tokens: u64 = all.iter().map(|r| r.0).sum();
    Ok(ServingResult {
        output_tok_s: tokens as f64 / wall,
        mean_total_ms: all.iter().map(|r| r.3.as_secs_f64() * 1e3).sum::<f64>() / n,
        complete: all.len() == prompts as usize
            && all
                .iter()
                .all(|r| r.0 == u64::from(args.output_len) && r.1 == u64::from(args.input_len)),
        mean_ttft_ms: all.iter().map(|r| r.2.as_secs_f64() * 1e3).sum::<f64>() / n,
        mean_tpot_ms: all
            .iter()
            .map(|r| (r.3 - r.2).as_secs_f64() * 1e3 / (r.0.max(2) - 1) as f64)
            .sum::<f64>()
            / n,
        prompt_tokens: all.iter().map(|r| r.1 as f64).sum::<f64>() / n,
    })
}

/// Start a server with `env`, warm it with one round of requests, and
/// measure `--prompts` requests at `--clients`.
fn measure(
    rt: &tokio::runtime::Runtime,
    args: &TuneArgs,
    model: &Path,
    env: &BTreeMap<String, String>,
    run: u64,
    log_dir: &Path,
    profile: Option<&Path>,
) -> Result<ServingResult> {
    let port = args.port;
    let log = log_dir.join(format!("run{run:03}.log"));
    let cmd = server_command(args, model, env, port, profile)?;
    let mut server = spawn_server(cmd, log)?;
    // The standalone sweep historically estimates tokens from word count.
    // A combined run uses identical, exact-width prompts across candidates.
    let tokenizer = args
        .combined_serving
        .then(|| load_tokenizer(model))
        .transpose()?;
    let prepared = |seed, count| -> Result<Option<std::sync::Arc<Vec<String>>>> {
        let Some(tok) = &tokenizer else {
            return Ok(None);
        };
        let texts = (0..count)
            .map(|i| make_prompt(tok, seed, u64::from(i), args.input_len as usize))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(texts.into()))
    };
    let client = mlxcel::http_tls::client_builder()
        .timeout(Duration::from_secs(3600))
        .build()?;
    let model_name = model.to_string_lossy().to_string();
    rt.block_on(async {
        wait_healthy(&client, &mut server, port).await?;
        drive(
            &client,
            port,
            &model_name,
            args,
            1_000_000 + run,
            args.concurrency(),
            prepared(0, args.concurrency())?,
        )
        .await?;
        tokio::time::sleep(Duration::from_secs(2)).await;
        let measured = drive(
            &client,
            port,
            &model_name,
            args,
            run,
            args.prompts(),
            prepared(1, args.prompts())?,
        )
        .await?;
        anyhow::ensure!(
            !args.combined_serving || measured.complete,
            "serving sweep returned a different workload"
        );
        Ok(measured)
    })
}

/// Today's UTC date as `YYYY-MM-DD` (civil-from-days, H. Hinnant).
pub(crate) fn utc_date_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    civil_date((secs / 86_400) as i64)
}

pub(crate) fn civil_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

fn describe(env: &BTreeMap<String, String>) -> String {
    if env.is_empty() {
        "defaults".to_string()
    } else {
        env.iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Where `mlxcel tune --serving` / `--kernels` write their profile.
pub(crate) fn profile_output(
    args: &TuneArgs,
    device: &DeviceSignature,
    model: &ModelSignature,
) -> Result<PathBuf> {
    Ok(match &args.output {
        Some(p) => p.clone(),
        None => user_profile_dir()
            .context("no cache directory; pass --output")?
            .join(format!("{}.json", file_stem(device, model))),
    })
}

fn file_stem(device: &DeviceSignature, model: &ModelSignature) -> String {
    let raw = format!(
        "{}-{}-{}-{}x{}",
        device.name,
        model.model_type,
        model.quantization,
        model.num_hidden_layers,
        model.hidden_size
    );
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

/// Write the parts of a profile that a serving tune measures. The slot
/// eligibility evidence belongs to the workload being replaced, so it goes;
/// the sections of the other tuners stay as they are on disk now.
pub(crate) fn write_serving(
    output: &Path,
    device: &DeviceSignature,
    model: &ModelSignature,
    workload: Workload,
    env: BTreeMap<String, String>,
    measured: Measured,
) -> Result<()> {
    update_profile(output, device, model, |profile| {
        let TuningProfile {
            schema,
            name,
            device,
            model,
            ..
        } = TuningProfile::empty_for(device, model);
        profile.schema = schema;
        profile.name = name;
        profile.device = device;
        profile.model = model;
        profile.workload = Some(workload);
        profile.env = env;
        profile.measured = Some(measured);
        profile.rocm_slots = None;
        Ok(())
    })?;
    Ok(())
}

/// `mlxcel tune --serving`.
pub(crate) fn run_serving_tune(args: &TuneArgs) -> Result<()> {
    let model = args
        .model
        .clone()
        .context("--serving needs a local model directory (-m)")?;
    let model_sig = ModelSignature::from_model_dir(&model)
        .with_context(|| format!("reading {}/config.json", model.display()))?;
    let device = DeviceSignature::current();
    let knobs = search_space(&args.knobs, args.include_numeric, &device, &model_sig)?;
    if !args.dry_run
        && mlxcel_core::hardware::gpu_backend_kind() == mlxcel_core::hardware::GpuBackendKind::Rocm
    {
        // Child parallelism is explicit, so unified KV is opt-in. Use the
        // more conservative full-window estimate for any override spelling.
        let unified = std::env::var_os("LLAMA_ARG_KV_UNIFIED").is_some()
            || args
                .serve_args
                .iter()
                .any(|arg| arg.starts_with("--kv-unified"));
        mlxcel::server::rocm_serving_budget(
            &model,
            args.parallel as usize,
            args.ctx_size as usize,
            unified,
        )
        .map_err(|why| anyhow::anyhow!("ROCm serving preflight: {why}"))?;
    }
    let output = profile_output(args, &device, &model_sig)?;
    let log_dir = std::env::temp_dir().join(format!("mlxcel-tune-{}", std::process::id()));
    std::fs::create_dir_all(&log_dir)?;
    // Kernel tactics measured earlier (`--kernels`) stay in the profile and
    // apply to every serving arm.
    let (kernel_tactics, rocm_qmm) = read_profile(&output, &device, &model_sig)?
        .map(|p| (p.kernel_tactics, p.rocm_qmm))
        .unwrap_or_default();
    let child = if kernel_tactics.is_empty() && rocm_qmm.is_none() {
        None
    } else {
        let mut p = TuningProfile::empty_for(&device, &model_sig);
        p.kernel_tactics = kernel_tactics.clone();
        p.rocm_qmm = rocm_qmm.clone();
        let path = log_dir.join("kernel-tactics.json");
        std::fs::write(&path, serde_json::to_string_pretty(&p)?)?;
        println!(
            "  serving arms apply the {} kernel tactics already in {}",
            kernel_tactics.len() + rocm_qmm.as_ref().map_or(0, |q| q.cells.len()),
            output.display()
        );
        Some(path)
    };
    println!(
        "serving tune: {} on {} ({}), {} knobs, --parallel {} c={} {} prompts {}x{}",
        model.display(),
        device.name,
        device.arch.as_deref().unwrap_or("?"),
        knobs.len(),
        args.parallel,
        args.concurrency(),
        args.prompts(),
        args.input_len,
        args.output_len
    );
    for k in &knobs {
        println!("  {} in {:?} ({})", k.name, k.values, k.summary);
    }
    println!("  server logs: {}", log_dir.display());
    if args.dry_run {
        return Ok(());
    }
    // Hours of measuring follow, so find out now whether they can be saved.
    check_profile_target(&output, &device, &model_sig)?;
    let rt = tokio::runtime::Runtime::new()?;
    let mut run = 0u64;
    let mut step = |env: &BTreeMap<String, String>| -> Result<ServingResult> {
        run += 1;
        let r = measure(&rt, args, &model, env, run, &log_dir, child.as_deref())?;
        println!(
            "  [{run:3}] {:8.1} tok/s  ttft {:7.1} ms  tpot {:6.2} ms  prompt {:5.0} tok  ({})",
            r.output_tok_s,
            r.mean_ttft_ms,
            r.mean_tpot_ms,
            r.prompt_tokens,
            describe(env)
        );
        let _ = std::io::stdout().flush();
        Ok(r)
    };
    let defaults = BTreeMap::new();
    let baseline = step(&defaults)?;
    let mut best_env = defaults.clone();
    let mut best = baseline;
    for k in &knobs {
        for value in k.values {
            let mut env = best_env.clone();
            env.insert(k.name.to_string(), value.to_string());
            let r = step(&env)?;
            if r.output_tok_s > best.output_tok_s * (1.0 + args.min_gain) {
                best = r;
                best_env = env;
            }
        }
    }
    // Confirm against fresh runs of both, so one lucky run cannot win.
    let (mut confirmed_env, mut final_tok_s, mut final_base) = (
        BTreeMap::new(),
        baseline.output_tok_s,
        baseline.output_tok_s,
    );
    if !best_env.is_empty() {
        let base2 = step(&defaults)?;
        let best2 = step(&best_env)?;
        let base_mean = (baseline.output_tok_s + base2.output_tok_s) / 2.0;
        let best_mean = (best.output_tok_s + best2.output_tok_s) / 2.0;
        final_base = base_mean;
        if best_mean > base_mean * (1.0 + args.min_gain) {
            confirmed_env = best_env;
            final_tok_s = best_mean;
        } else {
            println!(
                "  the winner did not hold up on rerun ({best_mean:.1} against {base_mean:.1} tok/s); keeping the defaults"
            );
            final_tok_s = base_mean;
        }
    }
    println!(
        "profile: {} -> {:.1} tok/s against {:.1} with the defaults",
        describe(&confirmed_env),
        final_tok_s,
        final_base
    );
    write_serving(
        &output,
        &device,
        &model_sig,
        Workload {
            parallel: Some(args.parallel),
            concurrency: Some(args.concurrency()),
            input_len: Some(args.input_len),
            output_len: Some(args.output_len),
        },
        confirmed_env,
        Measured {
            mlxcel_version: env!("CARGO_PKG_VERSION").to_string(),
            date: utc_date_today(),
            output_tok_s: (final_tok_s * 10.0).round() / 10.0,
            baseline_tok_s: (final_base * 10.0).round() / 10.0,
        },
    )?;
    println!("written to {}", output.display());
    println!(
        "later starts of this model on this device apply it; copy it to <model>/mlxcel-tuning.json or a MLXCEL_TUNING_CATALOG directory to share it."
    );
    Ok(())
}

#[cfg(test)]
#[path = "tune_serving_tests.rs"]
mod tune_serving_tests;
