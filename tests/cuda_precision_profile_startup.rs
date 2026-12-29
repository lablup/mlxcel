// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Cold `mlxcel generate` and `mlxcel serve` processes under a precision entry
//! of a tuning profile (issue #4593).
//!
//! FP4 settings are cached at their first use, so every case is its own
//! process. A case looks at the kernels that ran (`MLXCEL_FP4_TRACE=1`) and at
//! the token ids, not at the exit code. A case that must not follow the entry
//! has to equal a start without any profile in both.
//!
//! The entries are invented for the test, in a temporary directory that also
//! replaces the user's cache, so nothing here reads or writes real profiles.
//!
//! ```sh
//! MLXCEL_REQUIRE_MODELS=1 gpu-lock run --tag precision -- cargo test --features cuda \
//!   --profile test-fast --test cuda_precision_profile_startup -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! None of the checkpoints it names replays decode graphs on a server.
//! `MLXCEL_TEST_PRECISION_MODEL` names one that does and that has dense MXFP4
//! layers, such as Llama 3.2 1B quantized to MXFP4 outside the embeddings.
#![cfg(feature = "cuda")]

mod common;
#[path = "common/precision_fixture.rs"]
mod precision_fixture;

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use mlxcel_core::autotune::precision::{
    DigestCache, ExecutionIdentity, KvStorage, LayerRange, PhaseModes, PrecisionCandidate,
    PrecisionIdentity, ProcessSetup, ProtectedRange, RowRules,
};
use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::fp4_policy::{Fp4Format, Fp4Mode};
use serde_json::{Value, json};

const TOKENS: &str = "24";

/// What a process ran and said.
#[derive(Debug)]
struct Outcome {
    tokens: Vec<i64>,
    /// `(op, phase, rows, requested, effective, kernel)` of each launch.
    launches: BTreeSet<(String, String, i64, String, String, String)>,
    /// `(layer, requested)` of each planned projection.
    planned: BTreeSet<(String, String)>,
    log: String,
}

impl Outcome {
    fn new(tokens: Vec<i64>, log: String) -> Self {
        let mut launches = BTreeSet::new();
        let mut planned = BTreeSet::new();
        for line in log.lines().filter(|l| l.contains("mlxcel_fp4_trace")) {
            let at = line.find('{').expect("a JSON line");
            let v: Value = serde_json::from_str(&line[at..]).expect(line);
            let text = |name: &str| v[name].as_str().unwrap_or("").to_string();
            if v["stage"] == "plan" {
                planned.insert((text("layer"), text("requested_mode")));
            } else if v["stage"] == "execution" {
                launches.insert((
                    text("op"),
                    text("phase"),
                    v["shape"]["rows"].as_i64().unwrap_or(0)
                        * v["shape"]["batch"].as_i64().unwrap_or(1),
                    text("requested_mode"),
                    text("effective_mode"),
                    text("kernel"),
                ));
            }
        }
        assert!(!tokens.is_empty(), "no tokens:\n{log}");
        Self {
            tokens,
            launches,
            planned,
            log,
        }
    }

    fn w4a4_phases(&self) -> BTreeSet<&str> {
        self.launches
            .iter()
            .filter(|l| l.4 == "w4a4")
            .map(|l| l.1.as_str())
            .collect()
    }

    /// Decode steps a captured graph answered, from `/metrics` of a server.
    fn replays(&self) -> u64 {
        self.log
            .lines()
            .find_map(|l| l.strip_prefix("mlxcel_batch_decode_graph_replays_total "))
            .and_then(|n| n.trim().parse().ok())
            .expect("the replay counter")
    }

    fn says(&self, text: &str) -> bool {
        self.log.contains(text)
    }

    /// Whether the two ran the same kernels and gave the same tokens.
    fn assert_same_as(&self, other: &Self, case: &str) {
        assert_eq!(self.launches, other.launches, "{case}: kernels");
        assert_eq!(self.tokens, other.tokens, "{case}: tokens");
    }
}

struct Bench<'a> {
    model: &'a Path,
    cache: &'a Path,
    prompt: String,
    serve: bool,
}

impl Bench<'_> {
    fn command(&self, name: &str, env: &[(&str, &str)]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mlxcel"));
        for name in [
            "MLXCEL_FP4_MODE",
            "MLXCEL_TUNING_PROFILE",
            "MLXCEL_TUNING_CATALOG",
        ] {
            command.env_remove(name);
        }
        command
            .arg(name)
            .env("MLXCEL_CACHE_DIR", self.cache)
            .env("MLXCEL_SDPA_DETERMINISTIC", "1")
            .env("MLXCEL_PRINT_TOKEN_IDS", "1")
            .envs(env.iter().copied());
        command
    }

    /// One cold process with the trace on.
    fn run(&self, env: &[(&str, &str)], args: &[&str]) -> Outcome {
        let mut all = vec![("MLXCEL_FP4_TRACE", "1")];
        all.extend_from_slice(env);
        self.run_untraced(&all, args)
    }

    fn run_untraced(&self, env: &[(&str, &str)], args: &[&str]) -> Outcome {
        if self.serve {
            self.serve(env, args)
        } else {
            self.generate(env, args)
        }
    }

    fn generate(&self, env: &[(&str, &str)], args: &[&str]) -> Outcome {
        let output = self
            .command("generate", env)
            .args(["-m", self.model.to_str().unwrap(), "-p", &self.prompt])
            .args(["-n", TOKENS, "--temp", "0", "--no-chat-template"])
            .args(args)
            .output()
            .expect("run mlxcel generate");
        let log = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.status.success(), "{log}");
        let ids = log
            .lines()
            .find_map(|l| l.strip_prefix("[token ids"))
            .and_then(|l| l.trim_end().trim_end_matches(']').rsplit(':').next())
            .expect("a token id line")
            .split_whitespace()
            .filter_map(|id| id.parse().ok())
            .collect();
        Outcome::new(ids, log)
    }

    fn serve(&self, env: &[(&str, &str)], args: &[&str]) -> Outcome {
        let port = TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .expect("a free port")
            .port();
        let log_path = self.cache.join(format!("serve-{port}.log"));
        let log_file = std::fs::File::create(&log_path).unwrap();
        let mut command = self.command("serve", env);
        if !args.contains(&"--kv-cache-mode") {
            // A checkpoint can ask a server, and only a server, for fp8.
            command.args(["--kv-cache-mode", "fp16"]);
        }
        let mut child = Server(
            command
                .args(["-m", self.model.to_str().unwrap()])
                .args(["--port", &port.to_string(), "--parallel", "2", "--metrics"])
                .args(["--ctx-size", "4096"])
                .args(args)
                .stdout(Stdio::from(log_file.try_clone().unwrap()))
                .stderr(Stdio::from(log_file))
                .spawn()
                .expect("run mlxcel serve"),
        );
        drop(command);
        let started = Instant::now();
        while http(port, "GET", "/health", "").is_none_or(|(status, _)| status != 200) {
            let log = || std::fs::read_to_string(&log_path).unwrap_or_default();
            assert!(child.0.try_wait().unwrap().is_none(), "exited:\n{}", log());
            assert!(started.elapsed() < Duration::from_secs(400), "{}", log());
            std::thread::sleep(Duration::from_millis(200));
        }
        let body = json!({
            "prompt": self.prompt,
            "n_predict": TOKENS.parse::<u32>().unwrap(),
            "temperature": 0,
            "return_tokens": true,
        });
        let (status, reply) = http(port, "POST", "/completion", &body.to_string()).unwrap();
        assert_eq!(status, 200, "{reply}");
        let reply: Value = serde_json::from_str(&reply).expect("a JSON reply");
        let tokens = reply["tokens"]
            .as_array()
            .expect("token ids")
            .iter()
            .filter_map(Value::as_i64)
            .collect();
        let (_, metrics) = http(port, "GET", "/metrics", "").unwrap();
        drop(child);
        let log = std::fs::read_to_string(&log_path).unwrap();
        Outcome::new(tokens, format!("{log}\n{metrics}"))
    }
}

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// One HTTP/1.0 exchange, so that the reply ends with the connection.
fn http(port: u16, method: &str, path: &str, body: &str) -> Option<(u16, String)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream
        .set_read_timeout(Some(Duration::from_secs(300)))
        .ok()?;
    write!(
        stream,
        "{method} {path} HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .ok()?;
    let mut reply = String::new();
    stream.read_to_string(&mut reply).ok()?;
    let status = reply.split_whitespace().nth(1)?.parse().ok()?;
    let (_, body) = reply.split_once("\r\n\r\n")?;
    Some((status, body.to_string()))
}

fn profile(path: &Path, identity: &PrecisionIdentity, candidate: &PrecisionCandidate) -> PathBuf {
    let entry = precision_fixture::invented_entry(identity.clone(), candidate);
    let text = json!({
        "schema": 1,
        "name": "invented",
        "precision": {"schema": 1, "entries": [entry]},
    });
    std::fs::write(path, text.to_string()).unwrap();
    path.to_path_buf()
}

/// `replays`: whether a server without a profile replays decode graphs on this
/// model.
fn matrix(model: &Path, format: Fp4Format, replays: bool) {
    // Digests are not kept in a directory that a group can write.
    let dir = tempfile::Builder::new()
        .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
        .tempdir()
        .unwrap();
    // SAFETY: this target runs with `--test-threads=1`, and the tests start no
    // thread before this.
    unsafe { std::env::set_var("MLXCEL_CACHE_DIR", dir.path()) };
    let setup = ProcessSetup {
        kv: KvStorage::resolve(KVCacheMode::Fp16, &Default::default()),
        changes_model_at_load: false,
    };
    // Reads the weights, so that the starts below find their digests.
    let identity =
        PrecisionIdentity::read(model, &[], &setup, &DigestCache::from_cache_root()).unwrap();
    let prefill = |protected| {
        PrecisionCandidate::new(
            format,
            PhaseModes::prefill_only(),
            RowRules::all(),
            protected,
        )
        .unwrap()
    };
    let protect = |first, last| {
        vec![ProtectedRange {
            projection: None,
            layers: LayerRange { first, last },
        }]
    };
    let at = |name: &str| dir.path().join(name);
    let entry = profile(&at("entry.json"), &identity, &prefill(vec![]));
    let outer = profile(&at("outer.json"), &identity, &prefill(protect(0, 3)));
    let every = profile(&at("every.json"), &identity, &prefill(protect(0, 9999)));
    let everywhere = PrecisionCandidate::new(
        format,
        PhaseModes::uniform(Fp4Mode::W4a4),
        RowRules::all(),
        vec![],
    )
    .unwrap();
    let decode = profile(&at("decode.json"), &identity, &everywhere);
    let mut other = identity.clone();
    other.execution.kv_cache = ExecutionIdentity::current(&ProcessSetup {
        kv: KvStorage::resolve(KVCacheMode::Fp8E4m3, &Default::default()),
        changes_model_at_load: false,
    })
    .unwrap()
    .kv_cache;
    let fp8_entry = profile(&at("fp8.json"), &other, &prefill(vec![]));
    let mut other = identity.clone();
    other.execution.build.mlx_commit = "another".into();
    let stale = profile(&at("stale.json"), &other, &prefill(vec![]));
    let mut other = identity.clone();
    other.execution.device.arch = Some("sm_100".into());
    let elsewhere = profile(&at("elsewhere.json"), &other, &prefill(vec![]));
    let mut other = identity.clone();
    other.checkpoint.metadata_sha256 = "0".repeat(64);
    let unrelated = profile(&at("unrelated.json"), &other, &prefill(vec![]));

    let prompt = "The library keeps its oldest maps in a room below the main hall. ".repeat(12);
    for serve in [false, true] {
        let bench = Bench {
            model,
            cache: dir.path(),
            prompt: prompt.clone(),
            serve,
        };
        let label = if serve { "serve" } else { "generate" };
        let env = |path: &PathBuf| path.to_str().unwrap().to_string();
        let started = Instant::now();
        let note = |case: &str, o: &Outcome| {
            println!(
                "{label} {case}: {} kernel groups, w4a4 in {:?}, first ids {:?} ({:.0?})",
                o.launches.len(),
                o.w4a4_phases(),
                &o.tokens[..6.min(o.tokens.len())],
                started.elapsed()
            );
        };
        const APPLIED: &str = "precision profile applied";
        const REFUSED: &str = "precision profile not applied";

        let none = bench.run(&[], &[]);
        note("no entry", &none);
        assert!(!none.says("precision profile"), "{}", none.log);

        // The entry: W4A4 in prefill and nowhere else.
        let applied = bench.run(&[("MLXCEL_TUNING_PROFILE", &env(&entry))], &[]);
        note("entry", &applied);
        assert!(
            applied.says(APPLIED) && !applied.says(REFUSED),
            "{}",
            applied.log
        );
        let phases = applied.w4a4_phases();
        assert!(!phases.is_empty(), "no W4A4 kernel ran");
        assert!(
            phases
                .iter()
                .all(|p| ["prefill", "chunked_prefill"].contains(p)),
            "{phases:?}"
        );
        assert!(applied.launches.iter().any(|l| l.1 == "decode"));
        // Every launch of a text request is labelled, the memory plan's too.
        assert!(
            applied.launches.iter().all(|l| l.1 != "unknown"),
            "{:?}",
            applied.launches
        );

        // Without the trace the decode graphs may replay; the tokens stay.
        let replay = bench.run_untraced(&[("MLXCEL_TUNING_PROFILE", &env(&entry))], &[]);
        assert_eq!(replay.tokens, applied.tokens, "{label}: decode graphs");
        let checked = bench.run_untraced(
            &[
                ("MLXCEL_TUNING_PROFILE", &env(&entry)),
                ("MLXCEL_DECODE_GRAPHS", "0"),
            ],
            &[],
        );
        assert_eq!(checked.tokens, applied.tokens, "{label}: no decode graphs");
        // A server replays under the entry where it does without one.
        let mut graphs_replay = false;
        if serve {
            let plain = bench.run_untraced(&[], &[]);
            assert_eq!(plain.tokens, none.tokens);
            println!(
                "serve: {} replayed steps, {} under the entry",
                plain.replays(),
                replay.replays()
            );
            graphs_replay = plain.replays() > 0;
            assert_eq!(graphs_replay, replays);
            assert_eq!(replay.replays() > 0, graphs_replay);
            assert_eq!(checked.replays(), 0);
        }

        // W4A4 in decode too, with every replay checked by an evaluation.
        let traced = bench.run(&[("MLXCEL_TUNING_PROFILE", &env(&decode))], &[]);
        note("W4A4 in every phase", &traced);
        assert!(traced.w4a4_phases().contains("decode"));
        for graphs in ["0", "verify", "1"] {
            let run = bench.run_untraced(
                &[
                    ("MLXCEL_TUNING_PROFILE", &env(&decode)),
                    ("MLXCEL_DECODE_GRAPHS", graphs),
                ],
                &[],
            );
            assert_eq!(run.tokens, traced.tokens, "{label}: graphs {graphs}");
            assert!(!run.says("decode graph verify: the replayed step"));
            if serve {
                println!("serve W4A4 decode, {graphs}: {} replays", run.replays());
                assert_eq!(run.replays() > 0, graphs_replay && graphs != "0");
            }
        }

        let auto = bench.run(
            &[
                ("MLXCEL_TUNING_PROFILE", &env(&entry)),
                ("MLXCEL_FP4_MODE", "auto"),
            ],
            &[],
        );
        auto.assert_same_as(&applied, "auto");
        assert!(auto.says(APPLIED));

        // Protected layers are planned as W4A16 in every phase.
        let excluded = bench.run(&[("MLXCEL_TUNING_PROFILE", &env(&outer))], &[]);
        note("layers 0-3 protected", &excluded);
        assert!(excluded.says(APPLIED));
        for layer in 0..4 {
            let layer = format!("Decoder({layer})");
            assert!(excluded.planned.contains(&(layer.clone(), "w4a16".into())));
            assert!(!excluded.planned.contains(&(layer, "w4a4".into())));
        }
        assert!(
            excluded
                .planned
                .contains(&("Decoder(4)".into(), "w4a4".into()))
        );
        let shielded = bench.run(&[("MLXCEL_TUNING_PROFILE", &env(&every))], &[]);
        note("every layer protected", &shielded);
        assert!(
            shielded
                .launches
                .iter()
                .all(|l| l.4 != "w4a4" || l.0 != "routed_moe"),
            "{:?}",
            shielded.launches
        );

        // An explicit mode gives that mode and nothing of the entry.
        for mode in ["w4a16", "w4a4"] {
            let plain = bench.run(&[("MLXCEL_FP4_MODE", mode)], &[]);
            let with = bench.run(
                &[
                    ("MLXCEL_TUNING_PROFILE", &env(&entry)),
                    ("MLXCEL_FP4_MODE", mode),
                ],
                &[],
            );
            note(mode, &with);
            with.assert_same_as(&plain, mode);
            assert!(with.says(REFUSED) && with.says("MLXCEL_FP4_MODE"));
            if mode == "w4a16" {
                assert!(with.w4a4_phases().is_empty(), "rollback ran W4A4");
            }
        }

        // Legacy controls: also one that asks for less, and also beside auto.
        for legacy in [
            ("MLXCEL_NVFP4_W4A4_PREFILL", "0"),
            ("MLXCEL_FUSED_MOE_NVFP4", "0"),
        ] {
            let plain = bench.run(&[legacy], &[]);
            let with = bench.run(
                &[
                    ("MLXCEL_TUNING_PROFILE", &env(&entry)),
                    ("MLXCEL_FP4_MODE", "auto"),
                    legacy,
                ],
                &[],
            );
            note(legacy.0, &with);
            with.assert_same_as(&plain, legacy.0);
            assert!(with.says(REFUSED) && with.says(legacy.0));
        }

        // Entries that do not fit leave the unprofiled start.
        for (case, path, reason) in [
            ("stale", &stale, Some("stale")),
            ("another device", &elsewhere, Some("another device")),
            ("another checkpoint", &unrelated, None),
        ] {
            let with = bench.run(&[("MLXCEL_TUNING_PROFILE", &env(path))], &[]);
            note(case, &with);
            with.assert_same_as(&none, case);
            match reason {
                Some(reason) => assert!(with.says(REFUSED) && with.says(reason)),
                None => assert!(!with.says("precision profile"), "{}", with.log),
            }
        }

        // The entry is for fp16 KV.
        let plain = bench.run(&[], &["--kv-cache-mode", "int8"]);
        let with = bench.run(
            &[("MLXCEL_TUNING_PROFILE", &env(&entry))],
            &["--kv-cache-mode", "int8"],
        );
        note("int8 KV", &with);
        with.assert_same_as(&plain, "int8 KV");
        assert!(with.says(REFUSED) && with.says("kv_cache"));

        if serve {
            // An fp8 entry holds where the worker settles on fp8. Where it
            // does not, the model is loaded again and runs as without one.
            let fp8 = ["--kv-cache-mode", "fp8_e4m3"];
            let with = bench.run(&[("MLXCEL_TUNING_PROFILE", &env(&fp8_entry))], &fp8);
            note("fp8 KV", &with);
            if with.says(APPLIED) {
                assert!(!with.w4a4_phases().is_empty());
            } else {
                // A hybrid model keeps fp16 whatever the storage backend.
                assert!(!replays && with.says("loading the model again without it"));
                with.assert_same_as(&bench.run(&[], &fp8), "fp8 KV");
            }
            let dense = [fp8[0], fp8[1], "--decode-storage-backend", "dense"];
            let plain = bench.run(&[], &dense);
            let with = bench.run(&[("MLXCEL_TUNING_PROFILE", &env(&fp8_entry))], &dense);
            note("fp8 KV declined", &with);
            assert_eq!(with.tokens, plain.tokens, "fp8 KV declined");
            assert!(with.w4a4_phases().is_empty(), "{:?}", with.launches);
            assert!(!with.says(APPLIED) && with.says("loading the model again without it"));
        }

        let off = bench.run(&[("MLXCEL_TUNING_PROFILE", "off")], &[]);
        off.assert_same_as(&none, "off");
        assert!(!off.says("precision profile"));
    }

    // `--show-profile` agrees with the starts.
    let show = |path: &PathBuf, mode: Option<&str>| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_mlxcel"));
        command
            .args(["tune", "--show-profile", "-m", model.to_str().unwrap()])
            .env("MLXCEL_CACHE_DIR", dir.path())
            .env("MLXCEL_TUNING_PROFILE", path)
            .env_remove("MLXCEL_FP4_MODE");
        if let Some(mode) = mode {
            command.env("MLXCEL_FP4_MODE", mode);
        }
        String::from_utf8(command.output().unwrap().stdout).unwrap()
    };
    let text = show(&outer, None);
    println!("{text}");
    assert!(text.contains(": applies, from") && text.contains("protected: layers 0-3"));
    assert!(show(&stale, None).contains("stale"));
    assert!(show(&entry, Some("w4a16")).contains("none (measured"));
}

fn model_dir(name: &str) -> Option<PathBuf> {
    let dir = common::repo_model_dir(name);
    if dir.exists() {
        return Some(dir);
    }
    println!("skipping: checkpoint {name} is not here");
    None
}

#[test]
#[ignore = "starts about 50 processes on a real checkpoint"]
fn routed_mxfp4_starts_follow_an_entry_only_where_it_applies() {
    if let Some(dir) = model_dir("gpt-oss-20b-mxfp4-q4") {
        matrix(&dir, Fp4Format::MxFp4, false);
    }
}

#[test]
#[ignore = "starts about 50 processes on a real checkpoint"]
fn routed_nvfp4_starts_follow_an_entry_only_where_it_applies() {
    if let Some(dir) = model_dir("qwen3-30b-a3b-nvfp4") {
        matrix(&dir, Fp4Format::NvFp4, false);
    }
}

#[test]
#[ignore = "starts about 50 processes on a real checkpoint"]
fn dense_mxfp4_starts_follow_an_entry_only_where_it_applies() {
    if let Some(dir) = model_dir("minicpm-v-4.6-mxfp4") {
        matrix(&dir, Fp4Format::MxFp4, false);
    }
}

#[test]
#[ignore = "starts about 50 processes on a real checkpoint"]
fn decode_graphs_replay_under_an_entry() {
    match std::env::var_os("MLXCEL_TEST_PRECISION_MODEL") {
        Some(dir) => matrix(Path::new(&dir), Fp4Format::MxFp4, true),
        None => println!("skipping: MLXCEL_TEST_PRECISION_MODEL names no checkpoint"),
    }
}
