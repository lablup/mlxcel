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

//! Store-side faults through the real scheduler (issue #3699): damaged and
//! missing chunks, disk quota, staging and write-queue backpressure, and a
//! crash between the object writes and the manifest commit.

use super::fault_tests::{gated_process, shard_files, temp_files};
use super::*;
use crate::distributed::external_prefix::fs_adapter::{FsAdapter, FsLimits};
use crate::distributed::external_prefix::metrics::PublishDrop;

#[test]
fn corruption_and_a_missing_middle_chunk_end_the_attached_prefix() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    // Three chunks, so the middle one can go missing.
    let mut writer_prompt = tokens(3 * CHUNK, 1);
    writer_prompt.extend(tokens(5, 2));
    let mut reader_prompt = writer_prompt[..3 * CHUNK].to_vec();
    reader_prompt.extend(tokens(7, 3));
    let specs = {
        let mut a = process(dir.path());
        run(&mut a, &writer_prompt, 2);
        settle(&a);
        assert_eq!(published(&a), 3);
        runtime(&a)
            .chain(
                &super::super::super::scheduler_model_owned_cache_tests::cache_ctx(),
                &writer_prompt,
                3,
            )
            .unwrap()
    };
    let chunk_dir = |index: usize| {
        let name: String = specs[index]
            .key()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        dir.path()
            .join("v1")
            .join("chunks")
            .join(&name[..2])
            .join(name)
    };
    let (control, _) = cold(&reader_prompt, 8);

    // The middle chunk's manifest is gone: coverage stops before the hole and
    // the third chunk is never attached past it.
    std::fs::remove_file(chunk_dir(1).join("manifest.xpm")).unwrap();
    let mut b = process(dir.path());
    let result = run(&mut b, &reader_prompt, 8);
    let last = runtime(&b).metrics.last_frontiers();
    assert_eq!(
        (last.manifest, last.verified, last.attached),
        (CHUNK, CHUNK, CHUNK)
    );
    assert_eq!(result.cached_tokens, CHUNK);
    assert_parity(&control, &result);
    assert_baseline(&mut b);

    // A flipped byte in a shard of the first chunk: the checksum refuses it
    // and nothing is attached.
    let shard = shard_files(dir.path())
        .into_iter()
        .find(|p| p.starts_with(chunk_dir(0)))
        .expect("chunk 0 has shards");
    let mut bytes = std::fs::read(&shard).unwrap();
    *bytes.last_mut().unwrap() ^= 0x40;
    std::fs::write(&shard, &bytes).unwrap();
    let mut c = process(dir.path());
    let result = run(&mut c, &reader_prompt, 8);
    let metrics = runtime(&c).metrics.clone();
    assert_eq!(metrics.fallbacks(FallbackReason::Corrupt), 1);
    assert_eq!(loaded(&metrics.restores_total), 0);
    assert_eq!(result.cached_tokens, 0);
    assert_eq!(metrics.last_frontiers().verified, 0);
    assert_parity(&control, &result);
    // The damaged chunk was unpublished and this request's donation wrote it
    // again, so the damage does not outlive one request.
    settle(&c);
    assert!(published(&c) >= 1, "the damaged chunk is republished");
    assert_baseline(&mut c);
    let mut repaired = process(dir.path());
    let result = run(&mut repaired, &reader_prompt, 8);
    assert_eq!(
        result.cached_tokens,
        3 * CHUNK,
        "the repaired chain restores"
    );
    assert_parity(&control, &result);
    assert_baseline(&mut repaired);

    // A shard truncated by one byte (a corrupted length) is refused the same
    // way.
    let shard = shard_files(dir.path())
        .into_iter()
        .find(|p| p.starts_with(chunk_dir(0)))
        .expect("chunk 0 has shards");
    let bytes = std::fs::read(&shard).unwrap();
    std::fs::write(&shard, &bytes[..bytes.len() - 1]).unwrap();
    let mut d = process(dir.path());
    let result = run(&mut d, &reader_prompt, 8);
    assert_eq!(runtime(&d).metrics.fallbacks(FallbackReason::Corrupt), 1);
    assert_eq!(result.cached_tokens, 0);
    assert_parity(&control, &result);
    assert_baseline(&mut d);
}

#[test]
fn an_exhausted_disk_quota_drops_the_write_and_serving_continues() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    // Too small for a single chunk.
    let config = ExternalPrefixConfig {
        quota_bytes: 1024,
        ..tier_config(dir.path())
    };
    let mut a = process_with(config, identity("ns"));
    let first = run(&mut a, &writer_prompt, 4);
    settle(&a);
    let metrics = runtime(&a).metrics.clone();
    assert_eq!(published(&a), 0);
    assert!(metrics.publish_dropped(PublishDrop::Quota) >= 1);
    assert_eq!(temp_files(dir.path()), 0, "nothing half-written remains");
    assert!(shard_files(dir.path()).is_empty());
    // Serving is unaffected, and the next request still reuses locally.
    let (control, _) = cold(&writer_prompt, 4);
    assert_parity(&control, &first);
    let second = run(&mut a, &reader_prompt, 4);
    assert!(second.cached_tokens >= CHUNK, "local reuse still works");
    assert_baseline(&mut a);
}

#[test]
fn full_staging_and_a_full_write_queue_drop_optional_writes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (writer_prompt, _) = prompt_pair(2 * CHUNK);
    // Staging smaller than one chunk: the copy is never made.
    let config = ExternalPrefixConfig {
        staging_bytes: 64,
        ..tier_config(dir.path())
    };
    let mut a = process_with(config, identity("ns"));
    run(&mut a, &writer_prompt, 2);
    let metrics = runtime(&a).metrics.clone();
    assert_eq!(metrics.publish_dropped(PublishDrop::StagingFull), 1);
    assert_eq!(published(&a), 0);
    assert_baseline(&mut a);
    drop(a);

    // A write queue of one behind a stuck store: the second chunk is dropped
    // at the boundary instead of waiting.
    let config = ExternalPrefixConfig {
        max_pending_writes: 1,
        ..tier_config(dir.path())
    };
    let (mut b, gate) = gated_process(dir.path(), config);
    gate.hold();
    run(&mut b, &writer_prompt, 2);
    let metrics = runtime(&b).metrics.clone();
    assert_eq!(metrics.publish_dropped(PublishDrop::WriteBackpressure), 1);
    assert_eq!(
        loaded(&metrics.source_pins),
        0,
        "pins never outlive the copy"
    );
    gate.release();
    settle(&b);
    assert_eq!(published(&b), 1, "the chunk that was queued commits");
    assert_baseline(&mut b);
}

#[test]
fn a_crash_between_object_write_and_manifest_commit_is_invisible_to_the_next_process() {
    use crate::distributed::external_prefix::adapter::PrefixAdapter;
    use crate::distributed::external_prefix::codec::{encode_manifest, encode_shard};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    // Derive the first chunk's real key, then write its objects and die
    // before the manifest commit.
    let specs = {
        let a = process(dir.path());
        runtime(&a)
            .chain(
                &super::super::super::scheduler_model_owned_cache_tests::cache_ctx(),
                &writer_prompt,
                1,
            )
            .unwrap()
    };
    {
        let (mut crashed, _) = FsAdapter::open(dir.path(), FsLimits::default()).unwrap();
        let spec = &specs[0];
        let payload = vec![0u8; spec.payload_bytes()];
        let (digests, shards): (Vec<_>, Vec<_>) = (0..spec.shard_count())
            .map(|i| encode_shard(spec, i, &payload).unwrap())
            .unzip();
        let writer = crashed
            .begin(
                spec.clone(),
                encode_manifest(spec, &digests).unwrap().into(),
                60,
            )
            .unwrap();
        for (i, shard) in shards.into_iter().enumerate() {
            crashed.write(writer, i, shard.into()).unwrap();
        }
        // No commit, no release: the process is gone.
    }
    assert!(!shard_files(dir.path()).is_empty(), "objects were written");

    // The restarted process sees no hit, serves cold, and then publishes the
    // chunk properly over the abandoned generation.
    let mut b = process(dir.path());
    let result = run(&mut b, &reader_prompt, 8);
    let metrics = runtime(&b).metrics.clone();
    assert_eq!(
        result.cached_tokens, 0,
        "a partial generation is never a hit"
    );
    assert_eq!(metrics.fallbacks(FallbackReason::Miss), 1);
    let (control, _) = cold(&reader_prompt, 8);
    assert_parity(&control, &result);
    settle(&b);
    assert_eq!(published(&b), 2);
    assert_eq!(temp_files(dir.path()), 0);
    assert_baseline(&mut b);
    drop(b);

    // And a third process restores what the second one committed.
    let mut c = process(dir.path());
    let result = run(&mut c, &reader_prompt, 8);
    assert_eq!(result.cached_tokens, 2 * CHUNK);
    assert_parity(&control, &result);
    assert_baseline(&mut c);
}
