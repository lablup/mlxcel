# Technical Report: PR #4053 - Accept large index and config files in the WebUI catalog

**Date**: 2026-12-15
**Status**: Complete (closes #4047; only one of the affected checkpoints was loaded)
**Languages**: Rust, TypeScript, Markdown
**Risk Level**: Medium (the catalog reads files up to 100 MB that it used to refuse)

## Executive Summary

The WebUI catalog refused a SafeTensors index above 512 KiB and a `config.json` above 256 KiB, and then called the checkpoint incomplete or unsupported, which disabled Load. On the reporting host this hit 11 of 101 entries. None is refused for its size now: ten are complete and supported, and the eleventh, `zai-org/GLM-4.7-Flash`, really is missing a shard. The other 90 entries did not change.

## 1. Problem

Large mixture-of-experts checkpoints have indexes of several megabytes (up to 15.8 MB here). The size limit was a guard against hostile files, but its refusal was reported as a fact about the checkpoint. The loader has no such limit, so a model that loads from the command line could not be loaded from the WebUI.

## 2. Technical Decisions

| Topic | Decision |
|---|---|
| Limits | 100,000,000 bytes for the index and 16 MiB for `config.json`, the values #3954 plans for the load paths |
| Memory for the index | Parsed as a stream. Only distinct shard names (at most 4,096) and a few flags about tensor names are kept |
| Memory for the config | Also refused above 500,000 `{`, `[` and `,` bytes, because small nested objects cost about a hundred times their text size once parsed. The largest known config has 28,756 |
| Wording | The reason names the size and the limit. A new optional field, `metadata_too_large`, gives the WebUI its own badge |
| Concurrency | One projection at a time. At most four router requests hold a blocking thread on a cache miss; the others wait without one |

The last row comes from the security review. With larger files a projection takes longer, and abandoned requests could have used up the blocking pool that inference and model loading share.

## 3. Implementation

- `catalog_files.rs` reads each metadata file once, with bounds. The size is checked before the file is opened and again on the open file. Symlinks are refused as before, now also when swapped in after the check, and a FIFO cannot block.
- `catalog_index.rs` is the streaming index reader.
- `CatalogProjectionCache::admit` takes the model snapshot again after waiting, since one from before a reload would displace the current entries.
- Inkling 2 detection used an unbounded index reader when `mtp.safetensors` exists. The catalog now answers that through its bounded probe; the loader's own check is unchanged.

## 4. Measurements

Reported by the implementing agent: `catalog?limit=200` on 101 entries, two runs each.

| Build | First request | Second request | Max RSS |
|---|---|---|---|
| Before, debug | 702 / 567 ms | 6.3 / 6.2 ms | 120 / 119 MB |
| After, debug | 1683 / 1622 ms | 6.7 / 6.7 ms | 153 / 153 MB |
| After, optimized | 114 / 115 ms | 1.2 / 1.3 ms | 81 / 80 MB |

The first request is slower because it reads the files it used to refuse. There is no optimized build of the old code to compare with. Hostile indexes just under 100 MB took 66 to 301 ms, with a peak footprint of 115 to 116 MB, and 316 MB for one 100 MB string with an escape.

## 5. Verification

**Checks** (orchestrator, at 8fe8c2e51, which is the branch merged with main d27978a0b): `server::webui` 119, `server::router` 238, `downloader` 210 and `models::detection` 126 tests pass, as do clippy with `-D warnings`, fmt, five CI scripts and the contract tests. WebUI typecheck, lint, 859 unit tests and the contract check (49 fixtures) pass too.

`olmoe-1b-7b-0125-4bit` was loaded through the request the Load button sends and answered a chat request (implementing agent).

Not run: loading the other affected checkpoints, the Playwright browser tests, the workspace-wide suite, Linux.

## 6. Known Limits

- An index that names one tensor twice counts every shard it names. The loader uses the last one.
- The single-model route has no limit on waiting requests.
- With about 1,000 models, entries that were removed can push current ones out of the cache. This is older than the PR.
- The server itself still reads `config.json` without a limit at startup and load. That is #3954.
