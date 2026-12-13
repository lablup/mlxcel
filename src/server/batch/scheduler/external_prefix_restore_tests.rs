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

//! Restore through the real scheduler (issue #3699): the two-process SSD
//! checkpoint, the exact-prompt final-token rule, local-first reuse, identity
//! misses, scope, and the disabled mode. Harness: `external_prefix_tests`.

use super::*;

#[test]
fn a_restarted_process_restores_two_chunks_and_matches_the_cold_control() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);

    // Process A publishes both full chunks and exits after the commit.
    {
        let mut a = process(dir.path());
        let first = run(&mut a, &writer_prompt, 4);
        assert_eq!(first.cached_tokens, 0, "the writer starts cold");
        settle(&a);
        assert_eq!(
            published(&a),
            2,
            "two full chunks, the partial tail stays local"
        );
        assert_baseline(&mut a);
    }

    // Process B: empty local cache, same directory, model, namespace, layout.
    let mut b = process(dir.path());
    let warm = run(&mut b, &reader_prompt, 8);
    let n = reader_prompt.len();
    let metrics = runtime(&b).metrics.clone();
    assert_eq!(
        metrics.last_frontiers(),
        RestoreFrontiers {
            manifest: 2 * CHUNK,
            verified: 2 * CHUNK,
            attached: 2 * CHUNK,
            local_hit: 0,
            suffix: n - 2 * CHUNK,
        }
    );
    assert_eq!(loaded(&metrics.restores_total), 1);
    assert_eq!(loaded(&metrics.tokens_adopted_total), (2 * CHUNK) as u64);
    assert_eq!(loaded(&metrics.suffix_tokens_total), (n - 2 * CHUNK) as u64);
    assert_eq!(loaded(&metrics.local_hit_tokens_total), 0);
    assert_eq!(
        warm.cached_tokens,
        2 * CHUNK,
        "the request reports the reuse"
    );
    // The prefill really ran the suffix only.
    assert_eq!(
        b.prefill_forward_lengths.iter().sum::<usize>(),
        n - 2 * CHUNK
    );

    let (control, control_prefill) = cold(&reader_prompt, 8);
    assert_eq!(control_prefill, n, "the cold control prefills every token");
    assert_parity(&control, &warm);
    assert_baseline(&mut b);
}

#[test]
fn an_exact_prompt_hit_still_recomputes_the_final_token() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let block = DEFAULT_PAGED_BLOCK_SIZE;
    // The prompt is exactly two chunks: the store covers every token.
    let prompt = tokens(2 * CHUNK, 1);
    {
        let mut a = process(dir.path());
        run(&mut a, &prompt, 2);
        settle(&a);
        assert_eq!(published(&a), 2);
    }
    let mut b = process(dir.path());
    let warm = run(&mut b, &prompt, 8);
    // `whole_prompt_reuse_cap` leaves the last token for prefill and the pool
    // attaches whole blocks, so the attach stops one block short.
    let attached = 2 * CHUNK - block;
    assert_eq!(attachable_tokens(2 * CHUNK, prompt.len(), block), attached);
    let last = runtime(&b).metrics.last_frontiers();
    assert_eq!((last.manifest, last.verified), (2 * CHUNK, 2 * CHUNK));
    assert_eq!((last.attached, last.suffix), (attached, block));
    assert_eq!(warm.cached_tokens, attached);
    assert_eq!(b.prefill_forward_lengths.iter().sum::<usize>(), block);
    let (control, _) = cold(&prompt, 8);
    assert_parity(&control, &warm);

    // One token past the stored prefix: everything stored is attached and
    // prefill forwards exactly that token.
    let mut longer = prompt.clone();
    longer.push(5);
    let mut c = process(dir.path());
    let warm = run(&mut c, &longer, 8);
    assert_eq!(warm.cached_tokens, 2 * CHUNK);
    assert_eq!(c.prefill_forward_lengths.iter().sum::<usize>(), 1);
    let (control, _) = cold(&longer, 8);
    assert_parity(&control, &warm);
    assert_baseline(&mut c);
}

#[test]
fn the_local_hit_is_kept_and_only_additional_coverage_is_fetched() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    {
        let mut a = process(dir.path());
        run(&mut a, &writer_prompt, 2);
        settle(&a);
        assert_eq!(published(&a), 2);
    }
    let mut b = process(dir.path());
    let metrics = runtime(&b).metrics.clone();
    // Warm B's local cache with the first chunk only (a prompt that shares
    // one chunk and then diverges).
    let mut one_chunk = reader_prompt[..CHUNK].to_vec();
    one_chunk.extend(tokens(9, 4));
    run(&mut b, &one_chunk, 2);
    let read_before = loaded(&metrics.bytes_read_total);
    let restores_before = loaded(&metrics.restores_total);

    // The reader prompt hits the local chunk; the store extends it by one.
    let warm = run(&mut b, &reader_prompt, 8);
    let last = metrics.last_frontiers();
    assert_eq!(last.local_hit, CHUNK, "the verified local boundary is kept");
    assert_eq!(last.attached, 2 * CHUNK);
    assert_eq!(loaded(&metrics.restores_total), restores_before + 1);
    let one_chunk_bytes = runtime(&b).layout.layers as u64
        * (4 * CHUNK * runtime(&b).layout.kv_heads as usize * runtime(&b).layout.head_dim as usize)
            as u64;
    assert_eq!(
        loaded(&metrics.bytes_read_total) - read_before,
        one_chunk_bytes,
        "only the chunk past the local hit is read"
    );
    assert_eq!(warm.cached_tokens, 2 * CHUNK);
    let (control, _) = cold(&reader_prompt, 8);
    assert_parity(&control, &warm);

    // Now the local cache covers the whole stored prefix: the store is not
    // even asked.
    let lookups = loaded(&metrics.lookups_total);
    let again = run(&mut b, &reader_prompt, 8);
    assert_eq!(loaded(&metrics.lookups_total), lookups);
    assert!(again.cached_tokens >= 2 * CHUNK);
    assert_parity(&control, &again);
    assert_baseline(&mut b);
}

#[test]
fn a_wrong_namespace_or_revision_misses_and_prefills_cold() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    {
        let mut a = process(dir.path());
        run(&mut a, &writer_prompt, 2);
        settle(&a);
    }
    let (control, _) = cold(&reader_prompt, 4);
    let other_weights = ModelIdentity {
        weights_revision: b"sha256:another".to_vec(),
        ..identity("ns")
    };
    for foreign in [identity("other-tenant"), other_weights] {
        let mut b = process_with(tier_config(dir.path()), foreign);
        let result = run(&mut b, &reader_prompt, 4);
        let metrics = runtime(&b).metrics.clone();
        assert_eq!(result.cached_tokens, 0);
        assert_eq!(loaded(&metrics.restores_total), 0);
        assert_eq!(metrics.fallbacks(FallbackReason::Miss), 1);
        assert_eq!(metrics.last_frontiers().manifest, 0);
        assert_parity(&control, &result);
        assert_baseline(&mut b);
    }
}

#[test]
fn the_tier_refuses_models_outside_its_scope() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // A model-owned family routed through the paged backend for accounting.
    let sched = super::super::scheduler_model_owned_cache_tests::scheduler(
        super::super::scheduler_model_owned_cache_tests::test_store(),
    );
    assert!(sched.external_prefix_geometry().is_err());
    // The tiny float16 llama is in scope.
    let sched = local_scheduler();
    assert!(sched.external_prefix_geometry().is_ok());
}

#[test]
fn a_scheduler_without_the_tier_never_parks_or_publishes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (writer_prompt, _) = prompt_pair(2 * CHUNK);
    let mut sched = local_scheduler();
    assert!(sched.external_prefix.is_none());
    let (rx, _) = submit(&mut sched, &writer_prompt, 4);
    assert_eq!(sched.external_prefix_parked(), 0);
    assert_eq!(sched.prefill_queue.len(), 1, "queued at once, as before");
    finish(&mut sched, &rx).unwrap();
    let metrics = &sched.batch_metrics.external_prefix;
    assert!(!metrics.is_enabled());
    assert!(metrics.render_prometheus().is_empty());
    assert_eq!(loaded(&metrics.lookups_total), 0);
    assert_eq!(loaded(&metrics.chunks_published_total), 0);
}
