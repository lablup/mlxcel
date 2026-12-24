# Technical Report: PR #4064 - Count only real changes in a WebUI catalog refresh

**Date**: 2026-12-15
**Status**: Complete (closes #4062)
**Languages**: Rust, Markdown
**Risk Level**: Low (a reported count and the moment the catalog cache is cleared)

## Executive Summary

A WebUI catalog refresh reported every model that was not loaded or downloading as changed, even when no file had changed. `changed_entries` now counts each added, removed, moved or edited model once, and is 0 when nothing changed. The WebUI does not display this number; API clients see it in the result of the refresh operation.

## 1. Problem

The refresh compares one signature per model from before and after the rescan. Two things made the count wrong:

- The signature contained the lifecycle generation, which a rescan renews for every idle entry.
- Signatures were keyed by an id that includes the source, so a model that moved to another source counted as one removal and one addition.

## 2. The planned fix was not enough

The issue proposed to drop the generation and key by name. With only that, an edited model counts 0: both signatures were read from disk after the edit, and only the generation told them apart. An existing test shows it, with 0 instead of 2.

## 3. Technical Decisions

| Topic | Decision |
|---|---|
| Signature | Source, path, name and content fingerprint, keyed by the model name, which is unique in the pool |
| Baseline | The fingerprint the catalog last showed. The files are read only for a model that has no cached entry |
| After the rescan | The new signatures come from entries projected into the cache, so they are the next baseline and the next listing does not read the files again |
| Cache clearing | After a successful rescan instead of before it. A failed refresh no longer loses a pending edit |

The cache key, the rescan and the lifecycle counters are unchanged.

## 4. Verification

**Checks** (orchestrator, on the branch merged with main 7cb250c4c): the `server::router` and `server::webui` library tests pass (368, 1 ignored), as do clippy with `-D warnings`, fmt, five CI scripts and the contract tests.

**Failing first** (implementing agent): on the old code an unchanged refresh, a single edit and a moved model each report 3, instead of 0, 1 and 1. The index-edit, addition and removal cases were not shown to fail separately.

Not run: a refresh from a browser, a refresh while a real model loads, the workspace-wide suite, Linux.

## 5. Known Limits

- An edit made before the first listing or refresh is not counted, because there is nothing to compare it with.
- An edit is not counted when the entry has no fingerprint before and after it, for example next to an index above its size limit.
- Additions and removals that a legacy reload or a finished download already picked up are not counted again.
- A refresh now does the disk accounting that the next listing used to do, so the refresh takes longer and that listing is faster.
- After a failed refresh, listings keep the cached metadata.
- With more than 1,000 models, one addition can count as 2, because it pushes another model out of the window. This is older than the PR.
