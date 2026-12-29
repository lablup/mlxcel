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

//! Tests of precision entries in tuning profiles: identity, storage and
//! lookup (issue #4588).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};

use super::digest_cache::{DigestCache, FileStamp, hash_file};
use super::identity::{CheckpointFiles, read_adapters, settings_from};
use super::lookup::{holds_entry_for, lookup_in};
use super::precision_tests::{candidate, report};
use super::*;
use crate::autotune::catalog::{
    DeviceSignature, ModelSignature, ProfileFileRead, ProfileSource, TuningProfile, parse_profiles,
};
use crate::autotune::profile_file::{ProfileFileError, read_profile_text, update_profile};
use crate::fp4_policy::{FP4_MODE_ENV, Fp4Format};

const CONFIG: &str = r#"{"model_type": "nemotron_h", "hidden_size": 2688}"#;
const HF_QUANT: &str = r#"{"quantization": {"quant_algo": "NVFP4"}}"#;
const SHARDS: [&str; 2] = [
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
];

fn index(names: &[&str]) -> String {
    let map: BTreeMap<String, &str> = names
        .iter()
        .enumerate()
        .map(|(i, name)| (format!("layers.{i}.weight"), *name))
        .collect();
    json!({"metadata": {"total_size": 20}, "weight_map": map}).to_string()
}

/// A checkpoint of one architecture with the given shard contents.
fn checkpoint(weights: [&str; 2]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    put(&dir, "config.json", CONFIG);
    put(&dir, "hf_quant_config.json", HF_QUANT);
    put(&dir, "model.safetensors.index.json", &index(&SHARDS));
    for (name, body) in SHARDS.iter().zip(weights) {
        put(&dir, name, body);
    }
    dir
}

fn put(dir: &tempfile::TempDir, name: &str, body: &str) {
    std::fs::write(dir.path().join(name), body).unwrap();
}

fn drop_file(dir: &tempfile::TempDir, name: &str) {
    std::fs::remove_file(dir.path().join(name)).unwrap();
}

fn read(dir: &tempfile::TempDir) -> Result<CheckpointIdentity, IdentityError> {
    CheckpointIdentity::read(
        dir.path(),
        &DigestCache::disabled(),
        WeightHashing::HashMissing,
    )
}

fn execution() -> ExecutionIdentity {
    ExecutionIdentity {
        backend: "cuda".into(),
        device: DeviceSignature {
            name: "NVIDIA GB10".into(),
            arch: Some("sm_121".into()),
        },
        kv_cache: "fp16".into(),
        settings: BTreeMap::new(),
        build: BuildIdentity {
            mlxcel_version: "0.10.0".into(),
            mlx_commit: "abc123".into(),
            kernel_sources_sha256: "0".repeat(64),
            cublaslt_version: 130_000,
            fp4_kernels: vec!["mxfp4-dense-blackwell-cutlass".into()],
        },
    }
}

fn entry_for(dir: &tempfile::TempDir) -> PrecisionEntry {
    let identity = PrecisionIdentity {
        checkpoint: read(dir).unwrap(),
        adapters: vec![],
        execution: execution(),
    };
    PrecisionEntry::from_report(identity, &report(), "2026-12-29").unwrap()
}

fn section(entries: &[PrecisionEntry]) -> Value {
    json!({"schema": 1, "entries": entries})
}

fn file(source: ProfileSource, entries: &[PrecisionEntry]) -> ProfileFileRead {
    ProfileFileRead {
        source,
        profiles: Ok(vec![TuningProfile {
            schema: 1,
            precision: Some(section(entries)),
            ..Default::default()
        }]),
        writable_by: None,
    }
}

fn user(name: &str) -> ProfileSource {
    ProfileSource::UserCache(PathBuf::from(name))
}

fn look(
    files: Vec<ProfileFileRead>,
    dir: &Path,
    execution: &ExecutionIdentity,
) -> Result<PrecisionSelection, PrecisionRefusal> {
    look_with(files, dir, execution, &[], WeightHashing::HashMissing)
}

fn look_with(
    files: Vec<ProfileFileRead>,
    dir: &Path,
    execution: &ExecutionIdentity,
    adapters: &[AdapterFiles],
    hashing: WeightHashing,
) -> Result<PrecisionSelection, PrecisionRefusal> {
    lookup_in(
        files,
        &PrecisionLookup {
            model_dir: dir,
            adapters,
            execution,
            digests: &DigestCache::disabled(),
            hashing,
        },
    )
}

fn setup(mode: crate::cache::KVCacheMode) -> ProcessSetup {
    ProcessSetup {
        kv: KvStorage::resolve(mode, &Default::default()),
        changes_model_at_load: false,
    }
}

fn device() -> DeviceSignature {
    execution().device
}

fn signature(dir: &Path) -> ModelSignature {
    ModelSignature::from_model_dir(dir).unwrap()
}

// ── Checkpoint identity ──────────────────────────────────────────────────────

#[test]
fn identity_follows_content_and_not_place_or_time() {
    let a = checkpoint(["one", "two"]);
    let b = checkpoint(["one", "two"]);
    let old = std::fs::File::options()
        .write(true)
        .open(b.path().join(SHARDS[0]))
        .unwrap();
    old.set_modified(std::time::SystemTime::UNIX_EPOCH).unwrap();
    assert_eq!(read(&a), read(&b));
    // Files that do not change what the weights compute.
    put(&b, "README.md", "text");
    put(&b, "tokenizer.json", "{}");
    put(&b, "mlxcel-tuning.json", "{}");
    assert_eq!(read(&a), read(&b));

    // Other weights of the same shape, and the same bytes split elsewhere.
    for weights in [["one", "twa"], ["onet", "wo"], ["two", "one"]] {
        let c = checkpoint(weights);
        let (a, c) = (read(&a).unwrap(), read(&c).unwrap());
        assert_ne!(a.weights_sha256, c.weights_sha256, "{weights:?}");
        assert_eq!(a.metadata_sha256, c.metadata_sha256);
        assert_eq!(a.weight_bytes, c.weight_bytes);
    }

    let single = tempfile::tempdir().unwrap();
    put(&single, "config.json", CONFIG);
    put(&single, "model.safetensors", "onetwo");
    let id = read(&single).unwrap();
    assert_eq!((id.weight_files, id.weight_bytes), (1, 6));
}

/// Some ModelOpt checkpoints declare FP4 nowhere but in
/// `hf_quant_config.json`, so an edit or a loss of it is another checkpoint.
#[test]
fn identity_binds_every_metadata_file_and_its_absence() {
    let base = read(&checkpoint(["one", "two"])).unwrap();
    let changes: [fn(&tempfile::TempDir); 6] = [
        |d| put(d, "config.json", r#"{"model_type": "nemotron_h"}"#),
        |d| put(d, "hf_quant_config.json", "{}"),
        |d| drop_file(d, "hf_quant_config.json"),
        |d| {
            put(
                d,
                "model.safetensors.index.json",
                &index(&[SHARDS[1], SHARDS[0]]),
            )
        },
        |d| put(d, "engram_token_map.json", "{}"),
        |d| put(d, "engram_token_map.json", ""),
    ];
    let mut seen = vec![base.metadata_sha256.clone()];
    for change in changes {
        let dir = checkpoint(["one", "two"]);
        change(&dir);
        let id = read(&dir).unwrap();
        assert_eq!(id.weights_sha256, base.weights_sha256);
        assert!(!seen.contains(&id.metadata_sha256));
        seen.push(id.metadata_sha256);
    }
}

#[test]
fn an_ambiguous_checkpoint_has_no_identity() {
    type Break = fn(&tempfile::TempDir);
    type Expect = fn(&IdentityError) -> bool;
    let cases: [(&str, Break, Expect); 15] = [
        (
            "missing shard",
            |d| drop_file(d, SHARDS[1]),
            |e| matches!(e, IdentityError::MissingWeights(f) if f == SHARDS[1]),
        ),
        (
            "stray shard",
            |d| put(d, "model-00003-of-00003.safetensors", "x"),
            |e| matches!(e, IdentityError::StrayWeights(_)),
        ),
        (
            "index naming a path",
            |d| {
                put(
                    d,
                    "model.safetensors.index.json",
                    &index(&["../x.safetensors"]),
                )
            },
            |e| matches!(e, IdentityError::Malformed { .. }),
        ),
        (
            "malformed index",
            |d| put(d, "model.safetensors.index.json", "{"),
            |e| matches!(e, IdentityError::Malformed { .. }),
        ),
        (
            "index without weights",
            |d| put(d, "model.safetensors.index.json", "{}"),
            |e| matches!(e, IdentityError::Malformed { .. }),
        ),
        (
            "two files and no index",
            |d| {
                drop_file(d, "model.safetensors.index.json");
                drop_file(d, SHARDS[0]);
                drop_file(d, SHARDS[1]);
                put(d, "a.safetensors", "x");
                put(d, "b.safetensors", "x");
            },
            |e| matches!(e, IdentityError::StrayWeights(_)),
        ),
        (
            "one shard of two and no index",
            |d| {
                drop_file(d, "model.safetensors.index.json");
                drop_file(d, SHARDS[1]);
            },
            |e| matches!(e, IdentityError::MissingWeights(_)),
        ),
        (
            "no weights",
            |d| {
                drop_file(d, "model.safetensors.index.json");
                drop_file(d, SHARDS[0]);
                drop_file(d, SHARDS[1]);
            },
            |e| matches!(e, IdentityError::MissingWeights(_)),
        ),
        (
            "weights in another container",
            |d| put(d, "model.gguf", "x"),
            |e| matches!(e, IdentityError::UnsupportedWeights(_)),
        ),
        (
            "an external table",
            |d| put(d, "ple-store.json", "{}"),
            |e| matches!(e, IdentityError::UnsupportedWeights(_)),
        ),
        (
            "an external table named by the config",
            |d| {
                put(
                    d,
                    "config.json",
                    r#"{"ple_storage": {"manifest": "/x.json"}}"#,
                )
            },
            |e| matches!(e, IdentityError::UnsupportedWeights(_)),
        ),
        (
            "no config",
            |d| drop_file(d, "config.json"),
            |e| matches!(e, IdentityError::Malformed { .. }),
        ),
        (
            "malformed config",
            |d| put(d, "config.json", "[]"),
            |e| matches!(e, IdentityError::Malformed { .. }),
        ),
        (
            "malformed quantization config",
            |d| put(d, "hf_quant_config.json", "{"),
            |e| matches!(e, IdentityError::Malformed { .. }),
        ),
        (
            "a directory for a shard",
            |d| {
                drop_file(d, SHARDS[0]);
                std::fs::create_dir(d.path().join(SHARDS[0])).unwrap();
            },
            |e| matches!(e, IdentityError::Unreadable { .. }),
        ),
    ];
    for (name, break_it, expected) in cases {
        let dir = checkpoint(["one", "two"]);
        break_it(&dir);
        let error = read(&dir).expect_err(name);
        assert!(expected(&error), "{name}: {error:?}");
        let text = error.to_string();
        assert!(
            !text.contains(dir.path().to_str().unwrap()),
            "{name}: {text}"
        );
    }
}

#[cfg(unix)]
#[test]
fn an_unreadable_or_dangling_file_has_no_identity() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    // The loader ignores a quantization config it cannot read, which would
    // load the checkpoint as another format.
    let dir = checkpoint(["one", "two"]);
    drop_file(&dir, "hf_quant_config.json");
    symlink("gone", dir.path().join("hf_quant_config.json")).unwrap();
    assert!(matches!(read(&dir), Err(IdentityError::Unreadable { .. })));
    if crate::private_dir::current_euid() == 0 {
        eprintln!("skipped the mode half: root reads everything");
        return;
    }
    for name in ["hf_quant_config.json", SHARDS[1]] {
        let dir = checkpoint(["one", "two"]);
        let none = std::fs::Permissions::from_mode(0o000);
        std::fs::set_permissions(dir.path().join(name), none).unwrap();
        assert!(read(&dir).is_err(), "{name}");
    }
}

#[test]
fn a_file_that_changes_while_it_is_read_has_no_identity() {
    let dir = checkpoint(["one", "two"]);
    let cache = DigestCache::disabled();
    let before = CheckpointFiles::scan(dir.path()).unwrap();
    let stamp = FileStamp::of_path(&dir.path().join(SHARDS[0])).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    put(&dir, SHARDS[0], "ONE");
    let hashed = hash_file(
        dir.path(),
        SHARDS[0],
        &stamp,
        &cache,
        WeightHashing::HashMissing,
    );
    assert_eq!(hashed, Err(IdentityError::Changed(SHARDS[0].into())));
    assert!(matches!(
        before.identity(&cache, WeightHashing::HashMissing),
        Err(IdentityError::Changed(_))
    ));
    // Every shard is untouched, but the set or the metadata is not.
    let edits: [fn(&tempfile::TempDir); 2] = [
        |d| put(d, "extra.safetensors", "x"),
        |d| put(d, "hf_quant_config.json", "{}"),
    ];
    for edit in edits {
        let dir = checkpoint(["one", "two"]);
        let before = CheckpointFiles::scan(dir.path()).unwrap();
        edit(&dir);
        assert!(before.identity(&cache, WeightHashing::HashMissing).is_err());
    }
}

// ── Digest cache ─────────────────────────────────────────────────────────────

#[cfg(unix)]
fn caching(root: &tempfile::TempDir) -> DigestCache {
    use std::os::unix::fs::PermissionsExt;
    // A umask of 002 leaves the directory group-writable, which is refused.
    std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut cache = DigestCache::at(root.path().to_path_buf());
    // The fixtures were written a moment ago.
    cache.settle = Duration::ZERO;
    cache
}

#[cfg(unix)]
#[test]
fn a_start_reads_no_weights_once_they_were_hashed() {
    let dir = checkpoint(["one", "two"]);
    let root = tempfile::tempdir().unwrap();
    let cache = caching(&root);
    let get = |hashing| CheckpointIdentity::read(dir.path(), &cache, hashing);
    assert!(matches!(
        get(WeightHashing::CachedOnly),
        Err(IdentityError::NotHashed(_))
    ));
    let id = get(WeightHashing::HashMissing).unwrap();
    assert_eq!(id, read(&dir).unwrap());
    assert_eq!(get(WeightHashing::CachedOnly).unwrap(), id);

    // An edit of one byte that keeps the size and puts the modification time
    // back still moves the change time.
    let path = dir.path().join(SHARDS[1]);
    let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    let mut file = std::fs::File::options().write(true).open(&path).unwrap();
    std::io::Write::write_all(&mut file, b"twO").unwrap();
    file.set_modified(modified).unwrap();
    drop(file);
    assert_eq!(
        std::fs::metadata(&path).unwrap().modified().unwrap(),
        modified
    );
    assert_eq!(
        get(WeightHashing::CachedOnly),
        Err(IdentityError::NotHashed(SHARDS[1].into()))
    );
    let edited = get(WeightHashing::HashMissing).unwrap();
    assert_ne!(edited.weights_sha256, id.weights_sha256);

    // A copy put in place of a shard is another file, whatever its times.
    let copy = dir.path().join("copy");
    std::fs::copy(&path, &copy).unwrap();
    std::fs::rename(&copy, &path).unwrap();
    assert!(get(WeightHashing::CachedOnly).is_err());
}

#[cfg(unix)]
#[test]
fn a_cache_that_cannot_be_trusted_counts_as_empty() {
    use std::os::unix::fs::PermissionsExt;
    let dir = checkpoint(["one", "two"]);
    let root = tempfile::tempdir().unwrap();
    let cache = caching(&root);
    let get = |cache: &DigestCache, hashing| CheckpointIdentity::read(dir.path(), cache, hashing);
    let id = get(&cache, WeightHashing::HashMissing).unwrap();
    let records = root.path().join("checkpoint-digests");
    let chmod = |path: &Path, mode| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    chmod(&records, 0o777);
    assert!(get(&cache, WeightHashing::CachedOnly).is_err());
    chmod(&records, 0o700);
    assert!(get(&cache, WeightHashing::CachedOnly).is_ok());

    let paths: Vec<PathBuf> = std::fs::read_dir(&records)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(paths.len(), 2);
    for path in &paths {
        // Neither the name nor the content reveals where the model is.
        let text = std::fs::read_to_string(path).unwrap();
        let place = dir.path().file_name().unwrap().to_str().unwrap();
        assert!(!text.contains(place) && !text.contains("model-0"));
        std::fs::write(path, "{\"schema\": 1").unwrap();
    }
    assert!(get(&cache, WeightHashing::CachedOnly).is_err());
    assert_eq!(get(&cache, WeightHashing::HashMissing).unwrap(), id);

    // A record someone else could have written is refused and then repaired.
    for path in &paths {
        chmod(path, 0o664);
    }
    assert!(get(&cache, WeightHashing::CachedOnly).is_err());
    get(&cache, WeightHashing::HashMissing).unwrap();
    assert_eq!(get(&cache, WeightHashing::CachedOnly).unwrap(), id);

    // A file written within the timestamp granularity is hashed every time.
    let fresh = checkpoint(["a", "b"]);
    let strict = DigestCache::at(root.path().to_path_buf());
    CheckpointIdentity::read(fresh.path(), &strict, WeightHashing::HashMissing).unwrap();
    assert!(CheckpointIdentity::read(fresh.path(), &strict, WeightHashing::CachedOnly).is_err());
}

// ── Adapters and process ─────────────────────────────────────────────────────

fn adapter(weights: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    put(&dir, "adapter_config.json", "{\"r\": 8}");
    put(&dir, "adapters.safetensors", weights);
    dir
}

fn adapter_files(dir: &tempfile::TempDir, scale: f32) -> AdapterFiles {
    AdapterFiles {
        path: dir.path().to_path_buf(),
        scale,
    }
}

#[test]
fn adapters_are_bound_by_content_scale_and_order() {
    let (a, b) = (adapter("a"), adapter("b"));
    let get = |list: &[AdapterFiles]| {
        read_adapters(list, &DigestCache::disabled(), WeightHashing::HashMissing)
    };
    let one = get(&[adapter_files(&a, 1.0)]).unwrap();
    assert_eq!(one, get(&[adapter_files(&adapter("a"), 1.0)]).unwrap());
    assert_ne!(one, get(&[adapter_files(&a, 0.1)]).unwrap());
    assert_ne!(one, get(&[adapter_files(&b, 1.0)]).unwrap());
    let ab = get(&[adapter_files(&a, 1.0), adapter_files(&b, 1.0)]).unwrap();
    let ba = get(&[adapter_files(&b, 1.0), adapter_files(&a, 1.0)]).unwrap();
    assert_ne!(ab, ba);
    assert!(get(&[adapter_files(&a, f32::NAN)]).is_err());
    drop_file(&a, "adapter_config.json");
    assert!(get(&[adapter_files(&a, 1.0)]).is_err());
    drop_file(&b, "adapters.safetensors");
    assert!(get(&[adapter_files(&b, 1.0)]).is_err());
}

#[test]
fn settings_record_what_is_set_and_treat_auto_as_unset() {
    let get = |name: &'static str, value: &'static str| {
        settings_from(|n| (n == name).then(|| OsString::from(value)))
    };
    assert!(settings_from(|_| None).unwrap().is_empty());
    for auto in ["auto", " AUTO "] {
        assert!(get(FP4_MODE_ENV, auto).unwrap().is_empty(), "{auto:?}");
    }
    // These select W4A16.
    for set in ["", "w4a16", "typo"] {
        assert_eq!(get(FP4_MODE_ENV, set).unwrap()[FP4_MODE_ENV], set);
    }
    for &name in PRECISION_SETTINGS {
        let set = get(name, "0").unwrap();
        assert_eq!(set.get(name).map(String::as_str), Some("0"), "{name}");
        assert!(get(name, "a\nb").is_err(), "{name}");
    }
    assert!(get("MLXCEL_PREFILL_CHUNK", "2048").unwrap().is_empty());
}

/// Needs the device of the machine it runs on.
#[test]
fn this_process_has_a_stable_identity_or_says_why_not() {
    let kv = &setup(crate::cache::KVCacheMode::Fp16);
    match ExecutionIdentity::current(kv) {
        Ok(current) => {
            println!("{current:?}");
            assert_eq!(ExecutionIdentity::current(kv).unwrap(), current);
            assert_eq!(
                current.backend == "cuda",
                current.build.cublaslt_version > 0
            );
            let other =
                ExecutionIdentity::current(&setup(crate::cache::KVCacheMode::Int8)).unwrap();
            assert_eq!(current.differences(&other), ["kv_cache"]);
            let mut changed = *kv;
            changed.changes_model_at_load = true;
            assert!(ExecutionIdentity::current(&changed).is_err());
            let dir = checkpoint(["one", "two"]);
            let identity = PrecisionIdentity::read(dir.path(), &[], kv, &DigestCache::disabled());
            let entry =
                PrecisionEntry::from_report(identity.unwrap(), &report(), "2026-12-29").unwrap();
            look(vec![file(user("a"), &[entry])], dir.path(), &current).unwrap();
        }
        Err(e) => assert!(matches!(e, IdentityError::Process(_)), "{e:?}"),
    }
}

// ── Entries ──────────────────────────────────────────────────────────────────

fn decode(entry: &Value) -> Result<PrecisionEntry, PrecisionError> {
    decode_precision_section(&json!({"schema": 1, "entries": [entry]}))
        .unwrap()
        .remove(0)
}

#[test]
fn repeated_decode_shapes_consume_distinct_reference_histories() {
    let identity = entry_for(&checkpoint(["one", "two"])).identity;
    let mut measured = report();
    let mut later = measured.trials[0].quality[0];
    later.nll_sum *= 2.0;
    measured.trials[1].quality.push(later);
    let build = |report: &PrecisionReport| {
        PrecisionEntry::from_report(identity.clone(), report, "2026-12-29")
    };
    assert!(build(&measured).is_err());
    measured.trials[0].quality.push(later);
    // The reported increase pools both histories. Comparing the second one
    // with the first control would show an absurd number.
    let split = later.split;
    let once = build(&report()).unwrap().ppl_increase(split).unwrap();
    let pooled = build(&measured).unwrap().ppl_increase(split).unwrap();
    assert!(once > 0.0);
    assert!((pooled - (once.ln_1p() / 2.0).exp_m1()).abs() < 1e-9);
}

#[test]
fn an_entry_round_trips_through_a_profile_file() {
    let dir = checkpoint(["one", "two"]);
    let out = tempfile::tempdir().unwrap();
    let path = out.path().join("p.json");
    let model = signature(dir.path());
    let entry = entry_for(&dir);
    let store = || store_precision_entry(&path, &device(), &model, &entry).unwrap();
    store();
    let text = std::fs::read_to_string(&path).unwrap();
    let read = parse_profiles(&text).unwrap().remove(0);
    let decoded = decode_precision_section(read.precision.as_ref().unwrap()).unwrap();
    assert_eq!(decoded.len(), 1);
    let decoded = decoded[0].clone().unwrap();
    assert_eq!(decoded.identity, entry.identity);
    assert_eq!(decoded.candidate(), Some(&candidate()));
    assert_eq!(decoded.provenance.candidates_measured, 2);
    assert_eq!(
        serde_json::to_value(&decoded).unwrap(),
        serde_json::to_value(&entry).unwrap()
    );
    store();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text, "stable");
}

/// The report may hold free text. Nothing of it, and nothing about this
/// machine, may reach a file that people share.
#[test]
fn the_written_file_holds_no_text_prompt_or_path() {
    let dir = checkpoint(["one", "two"]);
    let out = tempfile::tempdir().unwrap();
    let path = out.path().join("p.json");
    let secret = "the quick brown fox";
    let mut report = report();
    report.search.corpus = CorpusFingerprint::of(secret.as_bytes());
    for trial in &mut report.trials {
        if let TrialOutcome::Rejected(r) = &mut trial.outcome {
            r.detail = format!("flipped at: {secret}");
        }
        for d in &mut trial.dispatch {
            d.fallback_reason = Some(format!("{secret} in {}", dir.path().display()));
        }
    }
    let identity = entry_for(&dir).identity;
    let entry = PrecisionEntry::from_report(identity.clone(), &report, "2026-12-29").unwrap();
    store_precision_entry(&path, &device(), &signature(dir.path()), &entry).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains(&report.search.corpus.sha256));
    let host = std::fs::read_to_string("/etc/hostname").unwrap_or_default();
    let mut banned = vec![
        "quick".to_string(),
        "flipped".to_string(),
        dir.path().file_name().unwrap().to_str().unwrap().into(),
        out.path().file_name().unwrap().to_str().unwrap().into(),
        "tmp".to_string(),
        "/".to_string(),
    ];
    if host.trim().len() > 3 {
        banned.push(host.trim().to_string());
    }
    for word in banned {
        assert!(!text.contains(&word), "{word}");
    }
    // A kernel name is the one free string left, so it must look like one.
    for trial in &mut report.trials {
        for d in &mut trial.dispatch {
            d.kernel = secret.into();
        }
    }
    assert!(PrecisionEntry::from_report(identity, &report, "2026-12-29").is_err());
}

/// Remove each field, and add one, at every level: nothing is guessed.
#[test]
fn a_missing_or_unknown_field_refuses_the_entry() {
    fn objects(value: &Value, at: &str, out: &mut Vec<String>) {
        match value {
            Value::Object(fields) => {
                out.push(at.to_string());
                for (name, value) in fields {
                    objects(value, &format!("{at}/{name}"), out);
                }
            }
            Value::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    objects(item, &format!("{at}/{i}"), out);
                }
            }
            _ => {}
        }
    }
    let mut entry = entry_for(&checkpoint(["one", "two"]));
    entry.identity.adapters.push(AdapterIdentity {
        sha256: "1".repeat(64),
        scale: 0.5,
    });
    let good = serde_json::to_value(entry).unwrap();
    decode(&good).unwrap();
    let mut paths = Vec::new();
    objects(&good, "", &mut paths);
    assert!(paths.len() > 20, "{paths:?}");
    let mut removed = 0;
    for path in &paths {
        let fields = good.pointer(path).unwrap().as_object().unwrap().clone();
        // Settings are a map: an absent one means it was not set.
        if path.ends_with("/settings") {
            continue;
        }
        for name in fields.keys() {
            let mut bad = good.clone();
            bad.pointer_mut(path)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(name);
            assert!(decode(&bad).is_err(), "without {path}/{name}");
            removed += 1;
        }
        let mut bad = good.clone();
        bad.pointer_mut(path)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("later".into(), json!(1));
        assert!(decode(&bad).is_err(), "with {path}/later");
    }
    assert!(removed > 80, "{removed}");
}

#[test]
fn an_entry_that_contradicts_itself_is_refused() {
    let good = serde_json::to_value(entry_for(&checkpoint(["one", "two"]))).unwrap();
    let nll = "/report/trials/1/quality/1/nll_sum";
    assert_eq!(
        good.pointer("/report/trials/1/quality/1/split"),
        Some(&json!("held_out"))
    );
    let cases = [
        // A held-out loss of 5% under a budget of 2%.
        (nll, json!(2048.8)),
        ("/report/selected", Value::Null),
        ("/report/schema", json!(2)),
        ("/provenance/date", json!("yesterday")),
        ("/provenance/candidates_measured", json!(0)),
        ("/identity/checkpoint/weights_sha256", json!("abc")),
        ("/identity/checkpoint/weight_files", json!(0)),
        ("/identity/execution/device/arch", json!("")),
        ("/identity/execution/build/mlx_commit", json!("a\nb")),
        (
            "/identity/execution/build/mlxcel_version",
            json!("9".repeat(300)),
        ),
        (
            "/identity/execution/build/fp4_kernels",
            json!(vec!["k"; 1025]),
        ),
        (
            "/identity/execution/settings",
            json!({"LD_PRELOAD": "x.so"}),
        ),
    ];
    for (path, value) in cases {
        let mut bad = good.clone();
        *bad.pointer_mut(path).unwrap() = value.clone();
        assert!(decode(&bad).is_err(), "{path}");
    }
    let mut newer = good.clone();
    *newer.pointer_mut("/report/schema").unwrap() = json!(2);
    assert!(matches!(
        decode(&newer),
        Err(PrecisionError::UnsupportedSchema { found: 2, .. })
    ));
    let mut unselected = report();
    unselected.selected = None;
    let identity = decode(&good).unwrap().identity;
    assert!(PrecisionEntry::from_report(identity, &unselected, "2026-12-29").is_err());
}

/// The knobs and tables of a file keep working whatever its precision
/// section holds, and a tuner does not replace a section it cannot read.
#[test]
fn a_bad_section_does_not_spoil_the_profile_and_is_not_overwritten() {
    let dir = checkpoint(["one", "two"]);
    let out = tempfile::tempdir().unwrap();
    let path = out.path().join("p.json");
    let model = signature(dir.path());
    let entry = entry_for(&dir);
    for bad in [
        json!("text"),
        json!([1, 2]),
        json!({}),
        json!({"schema": 2, "entries": [], "new": {}}),
        json!({"schema": "1", "entries": []}),
        json!({"schema": 1}),
        json!({"schema": 1, "entries": {}}),
        json!({"schema": 1, "entries": [], "extra": 1}),
        json!({"schema": 1, "entries": vec![json!({}); MAX_PRECISION_ENTRIES + 1]}),
    ] {
        update_profile(&path, &device(), &model, |p| {
            p.env.insert("MLXCEL_PREFILL_CHUNK".into(), "2048".into());
            p.precision = Some(bad.clone());
            Ok(())
        })
        .unwrap();
        let before = std::fs::read_to_string(&path).unwrap();
        let profile = parse_profiles(&before).unwrap().remove(0);
        assert_eq!(profile.env["MLXCEL_PREFILL_CHUNK"], "2048");
        assert!(decode_precision_section(&bad).is_err(), "{bad}");
        assert!(matches!(
            store_precision_entry(&path, &device(), &model, &entry),
            Err(ProfileFileError::Refused(_))
        ));
        assert!(check_precision_target(&path, &device(), &model, &entry.identity).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
        let refusal = look(
            vec![ProfileFileRead {
                source: user("a"),
                profiles: Ok(vec![profile]),
                writable_by: None,
            }],
            dir.path(),
            &execution(),
        )
        .unwrap_err();
        assert!(
            matches!(refusal.reason, RefusalReason::Unreadable(_)),
            "{bad}"
        );
    }
}

/// Two checkpoints of one architecture share a default output file.
#[test]
fn checkpoints_that_share_a_file_keep_their_own_entries() {
    let (a, b) = (checkpoint(["one", "two"]), checkpoint(["uno", "dos"]));
    let model = signature(a.path());
    assert_eq!(model, signature(b.path()));
    let out = tempfile::tempdir().unwrap();
    let path = out.path().join("p.json");
    let store = |entry: &PrecisionEntry| {
        let p = store_precision_entry(&path, &device(), &model, entry).unwrap();
        p.precision.unwrap()["entries"].as_array().unwrap().len()
    };
    let for_a = entry_for(&a);
    let mut for_b = entry_for(&b);
    for_b.provenance.date = "2026-12-30".into();
    assert_eq!(store(&for_a), 1);
    // An entry this build cannot read belongs to someone, so it stays.
    update_profile(&path, &device(), &model, |p| {
        let entries = p.precision.as_mut().unwrap()["entries"].as_array_mut();
        entries.unwrap().push(json!({"from": "elsewhere"}));
        Ok(())
    })
    .unwrap();
    assert_eq!(store(&for_b), 3);
    let find = |dir: &tempfile::TempDir, execution: &ExecutionIdentity| {
        let read = read_profile_text(&path, false).unwrap();
        let file = ProfileFileRead {
            source: ProfileSource::UserCache(path.clone()),
            profiles: parse_profiles(&read.text),
            writable_by: read.writable_by,
        };
        look(vec![file], dir.path(), execution)
    };
    assert_eq!(
        find(&a, &execution()).unwrap().entry.provenance.date,
        "2026-12-29"
    );
    assert_eq!(
        find(&b, &execution()).unwrap().entry.provenance.date,
        "2026-12-30"
    );

    // A new measurement after an upgrade replaces only its own old entry.
    let mut upgraded = for_a.clone();
    upgraded.identity.execution.build.mlxcel_version = "0.11.0".into();
    assert_eq!(store(&upgraded), 3);
    assert!(find(&a, &execution()).is_err());
    assert!(find(&a, &upgraded.identity.execution).is_ok());
    assert!(find(&b, &execution()).is_ok());
    // Another device or setting is a separate entry.
    let mut elsewhere = for_a.clone();
    elsewhere.identity.execution.kv_cache = "int8".into();
    assert_eq!(store(&elsewhere), 4);
}

#[test]
fn a_full_section_refuses_one_more_entry() {
    let dir = checkpoint(["one", "two"]);
    let out = tempfile::tempdir().unwrap();
    let path = out.path().join("p.json");
    let model = signature(dir.path());
    let mut entry = entry_for(&dir);
    for n in 0..=MAX_PRECISION_ENTRIES {
        entry.identity.checkpoint.weight_bytes = n as u64 + 1;
        let checked = check_precision_target(&path, &device(), &model, &entry.identity);
        assert_eq!(checked.is_ok(), n < MAX_PRECISION_ENTRIES, "{n}");
        let stored = store_precision_entry(&path, &device(), &model, &entry);
        assert_eq!(stored.is_ok(), n < MAX_PRECISION_ENTRIES, "{n}");
    }
}

// ── Lookup ───────────────────────────────────────────────────────────────────

#[test]
fn a_matching_entry_is_selected_with_its_evidence() {
    let dir = checkpoint(["one", "two"]);
    let entry = entry_for(&dir);
    let found = look(
        vec![file(user("a"), std::slice::from_ref(&entry))],
        dir.path(),
        &execution(),
    )
    .unwrap();
    assert_eq!(found.candidate, candidate());
    assert_eq!(found.candidate.format(), Fp4Format::MxFp4);
    assert_eq!(found.source, user("a"));
    assert_eq!(found.entry.identity, entry.identity);
    assert!(found.findings.is_empty());
}

#[test]
fn every_difference_has_its_own_reason() {
    type Edit = fn(&mut PrecisionEntry);
    let cases: [(Edit, RefusalReason); 15] = [
        (
            |e| e.identity.checkpoint.weights_sha256 = "f".repeat(64),
            RefusalReason::DifferentCheckpoint(vec!["weights"]),
        ),
        (
            |e| e.identity.checkpoint.metadata_sha256 = "f".repeat(64),
            RefusalReason::DifferentCheckpoint(vec!["metadata"]),
        ),
        (
            |e| e.identity.checkpoint.weight_files = 3,
            RefusalReason::DifferentCheckpoint(vec!["weight files"]),
        ),
        (
            |e| e.identity.checkpoint.weight_bytes += 1,
            RefusalReason::DifferentCheckpoint(vec!["weight files"]),
        ),
        (
            |e| {
                e.identity.adapters = vec![AdapterIdentity {
                    sha256: "1".repeat(64),
                    scale: 1.0,
                }]
            },
            RefusalReason::DifferentCheckpoint(vec!["adapters"]),
        ),
        (
            |e| e.identity.execution.backend = "rocm".into(),
            RefusalReason::IncompatibleExecution(vec!["backend"]),
        ),
        (
            |e| e.identity.execution.device.name = "NVIDIA B200".into(),
            RefusalReason::IncompatibleExecution(vec!["device"]),
        ),
        (
            |e| e.identity.execution.device.arch = Some("sm_100".into()),
            RefusalReason::IncompatibleExecution(vec!["device"]),
        ),
        (
            |e| e.identity.execution.kv_cache = "int8".into(),
            RefusalReason::IncompatibleExecution(vec!["kv_cache"]),
        ),
        (
            |e| {
                let settings = &mut e.identity.execution.settings;
                settings.insert(FP4_MODE_ENV.into(), "w4a16".into());
            },
            RefusalReason::IncompatibleExecution(vec![FP4_MODE_ENV]),
        ),
        (
            |e| e.identity.execution.build.mlxcel_version = "0.9.0".into(),
            RefusalReason::Stale(vec!["mlxcel_version"]),
        ),
        (
            |e| e.identity.execution.build.mlx_commit = "def".into(),
            RefusalReason::Stale(vec!["mlx_commit"]),
        ),
        (
            |e| e.identity.execution.build.kernel_sources_sha256 = "f".repeat(64),
            RefusalReason::Stale(vec!["kernel_sources_sha256"]),
        ),
        (
            |e| e.identity.execution.build.cublaslt_version = 1,
            RefusalReason::Stale(vec!["cublaslt_version"]),
        ),
        (
            |e| e.identity.execution.build.fp4_kernels.clear(),
            RefusalReason::Stale(vec!["fp4_kernels"]),
        ),
    ];
    let dir = checkpoint(["one", "two"]);
    for (edit, reason) in cases {
        let mut entry = entry_for(&dir);
        edit(&mut entry);
        let refusal = look(vec![file(user("a"), &[entry])], dir.path(), &execution()).unwrap_err();
        assert_eq!(refusal.reason, reason);
        assert_eq!(refusal.findings.len(), 1);
    }
}

#[test]
fn changed_shards_no_longer_match() {
    let dir = checkpoint(["one", "two"]);
    let entry = entry_for(&dir);
    let find = || {
        look(
            vec![file(user("a"), std::slice::from_ref(&entry))],
            dir.path(),
            &execution(),
        )
    };
    find().unwrap();
    put(&dir, SHARDS[1], "TWO");
    assert_eq!(
        find().unwrap_err().reason,
        RefusalReason::DifferentCheckpoint(vec!["weights"])
    );
    put(&dir, SHARDS[1], "two");
    find().unwrap();
    drop_file(&dir, SHARDS[1]);
    assert!(matches!(
        find().unwrap_err().reason,
        RefusalReason::Unidentified(IdentityError::MissingWeights(_))
    ));
}

#[test]
fn an_adapter_must_match_too() {
    let dir = checkpoint(["one", "two"]);
    let (a, b) = (adapter("a"), adapter("b"));
    let mut entry = entry_for(&dir);
    let loaded = [adapter_files(&a, 1.0)];
    entry.identity.adapters = read_adapters(
        &loaded,
        &DigestCache::disabled(),
        WeightHashing::HashMissing,
    )
    .unwrap();
    let find = |adapters: &[AdapterFiles]| {
        look_with(
            vec![file(user("a"), std::slice::from_ref(&entry))],
            dir.path(),
            &execution(),
            adapters,
            WeightHashing::HashMissing,
        )
        .map_err(|r| r.reason)
    };
    find(&loaded).unwrap();
    let differs = Err(RefusalReason::DifferentCheckpoint(vec!["adapters"]));
    assert_eq!(find(&[]).map(|_| ()), differs);
    assert_eq!(find(&[adapter_files(&b, 1.0)]).map(|_| ()), differs);
    assert_eq!(find(&[adapter_files(&a, 0.5)]).map(|_| ()), differs);
}

/// An entry that arrived with a model or from a shared directory is reported
/// and never applied, however well it matches.
#[test]
fn an_untrusted_entry_is_reported_and_never_selected() {
    let dir = checkpoint(["one", "two"]);
    let entry = entry_for(&dir);
    let at = |source| file(source, std::slice::from_ref(&entry));
    let place = PathBuf::from("mlxcel-tuning.json");
    let mut foreign = at(user("a"));
    foreign.writable_by = Some("every user can write the file");
    for untrusted in [
        at(ProfileSource::ModelDir(place.clone())),
        at(ProfileSource::SharedCatalog(place.clone())),
        foreign,
    ] {
        let source = untrusted.source.clone();
        let refusal = look(vec![untrusted], dir.path(), &execution()).unwrap_err();
        assert!(matches!(refusal.reason, RefusalReason::Untrusted(_)));
        assert_eq!(refusal.findings.len(), 1);
        assert_eq!(refusal.findings[0].source, source);
    }
    // The same file, named by the operator or found in the binary.
    for trusted in [
        ProfileSource::Explicit(place.clone()),
        ProfileSource::BuiltIn("x.json"),
    ] {
        look(vec![at(trusted)], dir.path(), &execution()).unwrap();
    }
    // One does not hide a trusted entry that is searched later.
    let files = vec![
        at(ProfileSource::ModelDir(place)),
        at(ProfileSource::BuiltIn("x.json")),
    ];
    let found = look(files, dir.path(), &execution()).unwrap();
    assert_eq!(found.source, ProfileSource::BuiltIn("x.json"));
    assert_eq!(found.findings.len(), 1);
}

#[cfg(unix)]
#[test]
fn a_file_others_can_write_is_marked() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.json");
    let chmod = |path: &Path, mode| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    chmod(dir.path(), 0o755);
    std::fs::write(&path, "{}").unwrap();
    for (mode, marked) in [(0o600, false), (0o644, false), (0o646, true), (0o666, true)] {
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        let read = read_profile_text(&path, false).unwrap();
        assert_eq!(read.writable_by.is_some(), marked, "{mode:o}");
    }
    chmod(&path, 0o644);
    let marked = |path: &Path| read_profile_text(path, false).unwrap().writable_by;
    assert_eq!(marked(&path), None);
    // Anyone who can write the directory could have linked the user's own
    // copy of a downloaded model here.
    let link = dir.path().join("link.json");
    std::os::unix::fs::symlink(&path, &link).unwrap();
    assert_eq!(marked(&link), Some("it is a link"));
    chmod(dir.path(), 0o777);
    assert_eq!(marked(&path), Some("others can write its directory"));
}

fn another_candidate(mut entry: PrecisionEntry) -> PrecisionEntry {
    let other = PrecisionCandidate::new(
        Fp4Format::MxFp4,
        PhaseModes::prefill_only(),
        RowRules::all(),
        vec![],
    )
    .unwrap();
    for trial in &mut entry.report.trials {
        if matches!(trial.arm, TrialArm::Candidate(_)) {
            trial.arm = TrialArm::Candidate(other.clone());
        }
    }
    entry.report.selected = Some(other);
    entry
}

#[test]
fn the_first_source_decides_and_a_tie_within_one_is_refused() {
    let dir = checkpoint(["one", "two"]);
    let entry = entry_for(&dir);
    let other = another_candidate(entry.clone());
    let (one, two) = ([entry.clone()], [other]);
    let found = look(
        vec![
            file(user("a"), &one),
            file(ProfileSource::BuiltIn("x"), &two),
        ],
        dir.path(),
        &execution(),
    )
    .unwrap();
    assert_eq!((found.source, found.candidate), (user("a"), candidate()));
    let tie = look(
        vec![file(user("a"), &one), file(user("b"), &two)],
        dir.path(),
        &execution(),
    );
    assert_eq!(tie.unwrap_err().reason, RefusalReason::Ambiguous);
    // The same answer twice is not a contradiction.
    look(
        vec![file(user("a"), &one), file(user("b"), &one)],
        dir.path(),
        &execution(),
    )
    .unwrap();
    // A stale entry in an earlier source does not stop the search.
    let mut stale = entry;
    stale.identity.execution.build.mlxcel_version = "0.9.0".into();
    let found = look(
        vec![
            file(user("a"), &[stale]),
            file(ProfileSource::BuiltIn("x"), &two),
        ],
        dir.path(),
        &execution(),
    )
    .unwrap();
    assert_eq!(found.source, ProfileSource::BuiltIn("x"));
}

#[test]
fn one_bad_entry_does_not_hide_the_others() {
    let dir = checkpoint(["one", "two"]);
    let mut bad = file(user("a"), &[entry_for(&dir)]);
    let section = bad.profiles.as_mut().unwrap()[0].precision.as_mut();
    let entries = section.unwrap()["entries"].as_array_mut().unwrap();
    entries.insert(0, json!({"identity": 1}));
    let found = look(vec![bad], dir.path(), &execution()).unwrap();
    assert_eq!(found.findings.len(), 1);
    let broken = ProfileFileRead {
        source: user("b"),
        profiles: Err("b.json: bad\u{1b}[2J".into()),
        writable_by: None,
    };
    let refusal = look(vec![broken], dir.path(), &execution()).unwrap_err();
    // It may have nothing to do with precision, so it is only a finding.
    assert_eq!(refusal.reason, RefusalReason::NoEntry);
    let printed = format!("{} / {refusal}", refusal.findings[0]);
    assert!(!printed.contains('\u{1b}'), "{printed:?}");
}

/// A start without precision entries must not pay for their existence, and
/// one with them reads weights only for an entry that fits otherwise.
#[test]
fn the_checkpoint_is_read_only_as_far_as_needed() {
    let nowhere = Path::new("/no/such/model");
    let refusal = look(vec![file(user("a"), &[])], nowhere, &execution()).unwrap_err();
    assert_eq!(refusal.reason, RefusalReason::NoEntry);

    let dir = checkpoint(["one", "two"]);
    let entry = entry_for(&dir);
    let find = |entry: &PrecisionEntry| {
        look_with(
            vec![file(user("a"), std::slice::from_ref(entry))],
            dir.path(),
            &execution(),
            &[],
            WeightHashing::CachedOnly,
        )
        .unwrap_err()
        .reason
    };
    // Nothing is cached, so reaching the weights shows as `NotHashed`.
    assert!(matches!(
        find(&entry),
        RefusalReason::Unidentified(IdentityError::NotHashed(_))
    ));
    let mut stale = entry.clone();
    stale.identity.execution.build.mlxcel_version = "0.9.0".into();
    assert!(matches!(find(&stale), RefusalReason::Stale(_)));
}

/// `tune --show-profile` runs with fp16 KV. It must still compute the digests
/// that a start with another KV format was refused for.
#[cfg(unix)]
#[test]
fn hashing_does_not_depend_on_the_kv_format() {
    let dir = checkpoint(["one", "two"]);
    let root = tempfile::tempdir().unwrap();
    let digests = caching(&root);
    let mut entry = entry_for(&dir);
    entry.identity.execution.kv_cache = "fp8_e4m3".into();
    let find = |execution: &ExecutionIdentity, hashing| {
        lookup_in(
            vec![file(user("a"), std::slice::from_ref(&entry))],
            &PrecisionLookup {
                model_dir: dir.path(),
                adapters: &[],
                execution,
                digests: &digests,
                hashing,
            },
        )
        .map_err(|r| r.reason)
    };
    let fp8 = entry.identity.execution.clone();
    assert!(matches!(
        find(&fp8, WeightHashing::CachedOnly),
        Err(RefusalReason::Unidentified(IdentityError::NotHashed(_)))
    ));
    assert_eq!(
        find(&execution(), WeightHashing::HashMissing).unwrap_err(),
        RefusalReason::IncompatibleExecution(vec!["kv_cache"])
    );
    find(&fp8, WeightHashing::CachedOnly).unwrap();
}

/// A downloaded file can list any number of profiles.
#[test]
fn a_file_with_many_sections_is_cut_off() {
    let dir = checkpoint(["one", "two"]);
    let mut many = file(user("a"), &[]);
    let bad = many.profiles.as_mut().unwrap();
    bad[0].precision = Some(json!({"schema": 1, "entries": vec![json!({}); 20]}));
    let one = bad[0].clone();
    bad.resize(10_000, one);
    let refusal = look(vec![many], dir.path(), &execution()).unwrap_err();
    assert!(refusal.findings.len() < 2 * MAX_PRECISION_ENTRIES);
}

/// An entry for another model says nothing about this one, not even when
/// this one has no identity.
#[test]
fn entries_of_other_models_do_not_name_the_refusal() {
    let dir = checkpoint(["one", "two"]);
    let mut other = file(user("a"), &[entry_for(&dir)]);
    other.profiles.as_mut().unwrap()[0].model.model_type = Some("llama".into());
    drop_file(&dir, SHARDS[1]);
    let refusal = look(vec![other], dir.path(), &execution()).unwrap_err();
    assert_eq!(
        refusal.reason,
        RefusalReason::DifferentCheckpoint(vec!["model"])
    );
}

#[test]
fn a_derived_token_map_binds_the_tokenizer() {
    let dir = checkpoint(["one", "two"]);
    put(&dir, "tokenizer.json", "{}");
    let plain = read(&dir).unwrap();
    put(&dir, "tokenizer.json", "{\"a\": 1}");
    assert_eq!(read(&dir).unwrap(), plain);
    put(&dir, "config.json", "{\"engram_layer_ids\": [1]}");
    let derived = read(&dir).unwrap();
    put(&dir, "tokenizer.json", "{\"a\": 2}");
    assert_ne!(read(&dir).unwrap(), derived);
    put(&dir, "engram_token_map.json", "[0]");
    let shipped = read(&dir).unwrap();
    put(&dir, "tokenizer.json", "{}");
    assert_eq!(read(&dir).unwrap(), shipped);
}

/// A trace holds one record a launch, most of them equal.
#[test]
fn repeated_launches_are_stored_once() {
    let identity = entry_for(&checkpoint(["one", "two"])).identity;
    let mut long = report();
    for trial in &mut long.trials {
        let records = trial.dispatch.clone();
        for _ in 0..2000 {
            trial.dispatch.extend(records.clone());
        }
    }
    let same = PrecisionEntry::from_report(identity.clone(), &report(), "2026-12-29").unwrap();
    let entry = PrecisionEntry::from_report(identity, &long, "2026-12-29").unwrap();
    assert_eq!(entry, same);
}

/// Cost and result on a real sharded checkpoint, on request only because it
/// reads every weight byte. It uses the real cache root, so set
/// `MLXCEL_CACHE_DIR` to a scratch directory; the entry it stores there is a
/// fixture for `mlxcel tune --show-profile`, not a measurement.
#[test]
#[ignore = "hashes the checkpoint named by MLXCEL_TEST_PRECISION_MODEL"]
fn a_real_checkpoint_is_identified_cheaply_once_it_was_hashed() {
    use std::time::Instant;
    let model_dir = std::env::var_os("MLXCEL_TEST_PRECISION_MODEL").map(PathBuf::from);
    let model_dir = model_dir.expect("MLXCEL_TEST_PRECISION_MODEL");
    assert!(std::env::var_os("MLXCEL_CACHE_DIR").is_some());
    let cache = DigestCache::from_cache_root();
    let kv = &setup(crate::cache::KVCacheMode::Fp16);
    let started = Instant::now();
    let identity = PrecisionIdentity::read(&model_dir, &[], kv, &cache).unwrap();
    println!("hash or cache: {:?}", started.elapsed());
    println!("{}", serde_json::to_string_pretty(&identity).unwrap());

    let entry = PrecisionEntry::from_report(identity, &report(), "2026-12-29").unwrap();
    let device = DeviceSignature::current();
    let model = signature(&model_dir);
    let path = crate::autotune::catalog::user_profile_dir()
        .unwrap()
        .join(format!("fixture-{}.json", model.model_type));
    store_precision_entry(&path, &device, &model, &entry).unwrap();
    let execution = ExecutionIdentity::current(kv).unwrap();
    let lookup = PrecisionLookup {
        model_dir: &model_dir,
        adapters: &[],
        execution: &execution,
        digests: &cache,
        hashing: WeightHashing::CachedOnly,
    };
    for _ in 0..5 {
        let started = Instant::now();
        let found = lookup_precision(&lookup).unwrap();
        println!("cached start lookup: {:?}", started.elapsed());
        assert_eq!(found.entry.identity, entry.identity);
    }
}

/// Otherwise the ordinary profile would change the identity between a tuner,
/// which applies none, and a start, which does.
#[test]
fn no_ordinary_knob_is_part_of_the_identity() {
    for knob in crate::autotune::catalog::KNOBS {
        assert!(!PRECISION_SETTINGS.contains(&knob.name), "{}", knob.name);
    }
}

#[test]
fn the_kv_text_names_what_is_lossy() {
    use crate::cache::{BatchKvQuantConfig, KVCacheMode, KvQuantScheme};
    let text = |mode, bits, skip| {
        let batch = BatchKvQuantConfig::new(KvQuantScheme::Uniform, bits, 64, skip).unwrap();
        KvStorage::resolve(mode, &batch).to_string()
    };
    let (fp16, turbo) = (KVCacheMode::Fp16, KVCacheMode::Turbo4);
    assert_eq!(text(fp16, 0, true), "fp16");
    // `--kv-cache-mode` counts while `--kv-bits` is off, and not after.
    assert_eq!(text(turbo, 0, true), "turbo4");
    assert_eq!(text(turbo, 8, false), "int8");
    assert_eq!(text(fp16, 8, true), "int8, last layer fp16");
}

/// The MLA latent precision has a flag, which no environment variable shows.
#[test]
fn the_latent_option_in_force_is_recorded() {
    use crate::mla::{MLA_LATENT_QUANT_ENV, MlaLatentQuant, with_mla_latent_quant};
    let get = |option| {
        with_mla_latent_quant(option, || {
            ExecutionIdentity::current(&setup(crate::cache::KVCacheMode::Fp16))
        })
    };
    let Ok(auto) = get(MlaLatentQuant::Auto) else {
        return; // No GPU: covered by this_process_has_a_stable_identity.
    };
    assert!(!auto.settings.contains_key(MLA_LATENT_QUANT_ENV));
    let int4 = get(MlaLatentQuant::Int4).unwrap();
    assert_eq!(int4.settings[MLA_LATENT_QUANT_ENV], "int4");
    assert_eq!(auto.differences(&int4), [MLA_LATENT_QUANT_ENV]);
}

/// A start that cannot follow any entry still says so when there is one for
/// its checkpoint, and only then (issue #4593).
#[test]
fn an_entry_for_a_checkpoint_is_noticed_without_reading_its_weights() {
    let dir = checkpoint(["one", "two"]);
    let entry = entry_for(&dir);
    let source = || user("a.json");
    assert!(holds_entry_for(
        vec![file(source(), std::slice::from_ref(&entry))],
        dir.path()
    ));
    assert!(!holds_entry_for(vec![], dir.path()));
    assert!(!holds_entry_for(vec![file(source(), &[])], dir.path()));
    let mut other = entry;
    other.identity.checkpoint.metadata_sha256 = "0".repeat(64);
    assert!(!holds_entry_for(vec![file(source(), &[other])], dir.path()));
}
