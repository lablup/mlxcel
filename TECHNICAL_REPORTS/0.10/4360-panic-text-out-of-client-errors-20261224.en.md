# PR #4360 - Keep internal panic text out of client errors

**Date**: 2026-12-24
**Status**: Complete (closes #4355)
**Languages**: Rust
**Risk Level**: Low (error wording and log lines only; status codes, error types and ordinary error messages are unchanged)

## Executive Summary

Several server routes returned the message of an internal panic in their error body. Clients now get a fixed message, and the full text is logged at error level. One module, `src/server/panic_report.rs`, is the only place that reads a panic payload for these paths.

## 1. Problem

A panic message is written for developers and can hold tensor shapes, internal names or file paths. It is of no use to an API client. PR #4321 fixed this for the non-streaming generation routes only.

## 2. Root Cause

- Each worker thread had its own copy of the code that extracts a panic message, and put the result in the error it returned.
- Routes that wait on a blocking task formatted the tokio `JoinError` into the response. Its `Display` includes the panic message.

## 3. Changes

- **Shared helper**: `report_panic` and `report_join_error` log the text and return `the <label> failed`. The label is fixed at the call site and never comes from the request. `panic_text` serves logs and startup messages to the operator.
- **Workers**: embedding, rerank, image, audio, realtime, the batch output thread and the OpenXLA image preprocessor.
- **Routes**: images, token counting, video frames, router model load, and the WebUI catalog, runtime and events routes.
- **Review fix**: a panic while loading the extra CA certificates reached the image-URL errors through the error chain. It was not in the issue's list.

## 4. Verification

The affected server modules pass on an Apple M3 Ultra. With the helpers returning the panic text again, 16 tests fail, and the certificate and OpenXLA tests fail without their fixes. An ordinary error is tested to keep its message. The OpenXLA preprocessor was built under `xla-iree` with an older cached IREE runtime (3.12.0rc, the pin is 3.14.0), which these tests do not execute. Before the merge: fmt, workspace clippy (metal), the MLX test guard, the server modules, and the env-doc, used-by and binary-asset checks. Not run: CUDA, Linux, a live server, the full test suite. Token counting, video frames, the WebUI routes and the certificate path are tested through their error helpers, not by a panic in a live request.

## 5. Notes for operators

- The phrase `<kind> worker recovered from panic:` no longer appears in client errors.
- Panics of the embedding, rerank, image and audio workers are logged under the target `mlxcel::server::panic_report` instead of per-worker targets such as `mlxcel::embeddings`. A log filter on the old targets misses them.
- The decision worker logs its panic in the route, so a request that has already timed out leaves no log line. This was so before the change.
