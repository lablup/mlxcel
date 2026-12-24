# PR #4321 - Stop a speculative burst when its client disconnects

**Date**: 2026-12-23
**Status**: Complete (closes #4307)
**Languages**: Rust, Markdown
**Risk Level**: Medium (changes cancellation on every text-generation route; explicit cancel, resumable streams and background Responses keep their behaviour)

## Executive Summary

The server noticed a client disconnect only when a send failed. A speculative burst hands its tokens over when it ends, so a request whose client had left ran to its full length while queued requests waited. Non-streaming routes never noticed at all. Now every text-generation route cancels its generation when the client leaves, and a burst stops within one round. The other requests in the same batch are not affected.

## 1. Problem

With a drafter attached, a client that left mid-burst kept the worker busy until the whole answer had been generated. The same held for any non-streaming request, with or without a drafter.

## 2. Root Cause

- The SSE senders set the cancellation token on a failed send, and a burst sends nothing until it ends.
- Non-streaming handlers waited for the generation on an async worker thread, without anything that reacts to the handler being dropped.
- The equal-length DFlash and MTP batched loops took no cancellation flag.

## 3. Changes

- **Streaming** (`streaming_disconnect.rs`): the chat, completion, native completion, Responses and Messages channels share one guard, `DisconnectCancel`, that cancels the generation when the response body is dropped. With a resumable session attached it does nothing.
- **Completion races**: `GenerationResult` gains `ran_to_end`. The guard undoes its own late cancel only when the generation ran to its end, and never undoes an explicit cancel. A client that leaves during delivery still leaves a completed request in the metrics and in the Responses status.
- **Non-streaming** (`routes/nonstream_generation.rs`): five routes and the compaction summary generate on a blocking thread under the existing `CancelOnDrop`.
- **Batched loops**: the equal-length DFlash and MTP loops check one flag per row every round. A cancelled row follows the path of a row that reached a stop token.
- **Review fixes**: a request that ended on its first token, and requests on the diffusion, Florence-2 and Nemotron-Parse workers, were recorded as cancelled when the client left right after they ended. A failed generation task now returns a fixed message and logs the detail, as the other routes do.

## 4. Verification

New tests cover each streaming and non-streaming route, a real TCP listener, resumable replay, both sides of the completion race, and release through the scheduler. Cancelling each row in turn leaves the other rows' tokens identical in the Glimmer window and in both batched loops. With parts of the fix switched off, the matching tests fail. The disconnect tests passed 20 runs in a row. On a live server with Glimmer 1.0 and its assistant drafter, a streaming and a non-streaming request closed mid-burst both ended early, and the next request started promptly. On the tree merged with main: fmt, workspace clippy (metal), the coverage contracts, the server and core speculative tests, and the env-doc, used-by and binary-asset checks. Not run: CUDA, Linux, an OpenXLA build, a load test with many concurrent non-streaming requests, the full test suite.

## 5. Limits and follow-ups

- Each non-streaming request holds one blocking-pool thread, as streaming requests already did. It used to block an async worker thread, of which there are far fewer.
- `/slots` can show a slot as idle for a moment while the worker finishes its current round. Admission does not use that value.
- A client that closes only its sending side while waiting for a non-streaming answer is treated as disconnected, as streaming already did.
- An abandoned non-streaming Responses request is no longer stored or counted in the request metrics.
