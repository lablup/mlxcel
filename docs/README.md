# mlxcel documentation layout

This directory is the shared documentation root for public release material.
It may contain:

1. **GitHub-facing Markdown documents** linked directly from the root `README.md`.
2. **MkDocs site content** under MkDocs-specific source trees. None is present
   here; see "The MkDocs manual" below.
3. **Git/GitHub workflow documents** for maintainers and contributors.

The current top-level files are GitHub-facing documents linked from the root
README. They should remain readable as standalone Markdown files even if richer
MkDocs pages are added later.

Current GitHub-facing docs:

1. `installation.md` - platform prerequisites and build flags for macOS, Linux with CUDA, Linux with AMD ROCm, Windows with AMD ROCm, and Windows with NVIDIA CUDA (experimental).
2. `environment-variables.md` - `MLXCEL_*` runtime, build, downloader, cache, and diagnostic knobs. See [FP4 execution](fp4-execution.md) for the activation policy and consumer inventory.
3. `benchmarks.md` - benchmark methodology and the requirements for future raw result tables.
4. `supported-models.md` - maintained architecture/checkpoint support matrix.
5. `architecture.md` - runtime architecture and major components, including mlxcelverse (the per-backend MLX overlays and mlxcel kernels under `src/lib/mlxcelverse/`).
6. `distributed.md` - tensor/pipeline parallel setup and limitations.
7. `turbo-kv-cache.md` - TurboQuant modes, the unified paged KV cache, quality/performance trade-offs, and flags.
8. `CONTINUOUS_BATCHING.md` - continuous-batching scheduler, paged decode, and disaggregated prefill/decode/router serving.
9. `responses-api.md` - implemented `/v1/responses` subset and gaps.
10. `server-features.md` - operator guide to server routes, model-store and router semantics, LoRA, settings, streaming, observability, transport, and security boundaries.
11. `audio-api.md` - implemented `/v1/audio` endpoints: audio-capable chat and Whisper STT setup, container and streaming behavior, request/response reference, WAV output, and validation order.
12. `adding-models.md` - contribution guide for new model architectures.
13. `block-diffusion.md` - Block diffusion and self-speculative decoding with DiffusionGemma, Nemotron-Labs-Diffusion and MIR: how they decode, CLI and server flags, streaming and previews, throughput.
14. `python-client.md` (Korean: `python-client.ko.md`) - the `mlxcel` Python client over the OpenAI-compatible server, covering engine-binary resolution and on-demand provisioning (`python -m mlxcel install`, `MLXCEL_NO_DOWNLOAD`, the version-keyed cache), managed and connect modes, streaming, chat, structured output, the `openai_client` escape hatch, async usage, and troubleshooting.
15. `audio-preprocessing.md` - shared WAV/MP3/FLAC model-input normalization, loaded family policy, resource limits, cancellation, metrics, and current XLA capability boundary.
16. `speculative-acceptance.md` - speculative-decoding acceptance rules, which rule each code path runs, the distribution-preservation guarantee, offline `--draft-model` routing, and per-request acceptance reporting.
17. `mla-absorbed-decode.md` - DeepSeek-family matrix-absorbed MLA decode over a compressed-latent KV cache: the identity, the cache layout, the flags, and what is and is not verified.
18. `cascade-attention.md` - shared-prompt-prefix (cascade) decode: computing a prefix shared by several concurrent sequences once per step instead of once per sequence, the two-level decomposition, the flags, and how to tell which path a launch took.
19. `sparse-paged-decode.md` - sparse attention reduced to page indirection over the fused v2 decode kernel: the addressing argument, the MiniMax-M3 routing, why DeepSeek Sparse Attention is not routed, where the dispatch floor sits, the kill switch, and the benchmark harness.
20. `mtp-policy-api.md` - the supported read interface for the adaptive B=1 MTP verdict (`GET /v1/internal/mtp-policy`): the response body, the four states, the unavailable reasons, and the schema versioning and compatibility policy.
21. `code-guidelines.md` - the file-size and module-split thresholds, including when to extract a `<name>_helpers.rs` and when inline tests move to a sibling `_tests.rs`, the `// Used by:` annotation convention for shared functions, the JIT kernel rule that every varying input dtype must appear in `template_args` because CUDA keys the compiled-module cache on it, and the `HashMap` iteration-order rule covering what counts as an order-sensitive consumer, why a stable sort on a non-total key does not pin the result, the fresh-map-per-iteration testing requirement, and why no static check enforces it.
22. `embeddings.md` - the `/v1/embeddings` and `/v1/rerank` endpoints plus `mlxcel embed` and `mlxcel rerank`: embedding and reranker detection, pooling and scoring, multimodal and late-interaction inputs, request/response schemas, server flags, error codes, and family-registration guidance.
23. `token-classification.md` - `mlxcel tag` and `mlxcel extract`: BIO / BIOES token classification with windowed scoring, span decoding and redaction, the span-extraction request and output shapes, detection, load-time errors, and how to add a family.
24. `llama-server-compat.md` - the verified llama-server v1.2.0 compatibility boundary: how to read the machine-readable manifest under `compat/llama-server/b13368/`, the compatibility-policy states, the area sharding used by epic #1431, the CI gates, and the deterministic regeneration procedure.
25. `webui/README.md` - the bundled browser WebUI (`--webui`): the English and Korean user guide (quickstarts, keys, remote access, models, settings and privacy, troubleshooting), the contributor workflow, and the API, state-machine, UX, and design-system contracts behind it. `webui-integration-matrix.md` is its release evidence record.
26. `model-triage.md` - dispositions for reported model-coverage gaps, each with the evidence it rests on, and what a port of the remaining candidates would add.
27. `vision-model-scope.md` - the scope record for detection, segmentation, 3D body, grounding, and image or video generation families: which are supported, which moved to the image-generation and dense-prediction epics with their port issues, which remain out of scope, and the criteria for re-scoping one.
28. `dense-prediction.md` - the `mlxcel predict` image/video CLI, tensor and preview file contract, shared interpolation/preprocessing APIs, and family-registration guide.
29. `macos-memory.md` - macOS memory guardrails: the available-now figure and reserve, footprint metrics, optional weight wiring, stepped growth, and the soak procedure.
30. `decisions.md` - the typed decisions API (`POST /v1/decisions`, `--decision-model`, `mlxcel decide`): the request schema, the eight validation rules with their exact messages, the answer shapes, error codes, and how a decision model registers.
31. `docker.md` and `kubernetes.md` (Korean: `docker.ko.md`, `kubernetes.ko.md`) - the CUDA container image and the Helm chart: tags, GPU host requirements, volumes and the kernel cache trust rules, health, shutdown, API keys, router mode, metrics, installing the chart from `oci://ghcr.io/lablup/charts/mlxcel`, and what has not been validated.
32. `releasing.md` - the maintainer checklist for cutting a release: `make bump-version`, the recipes registry snapshot, the changelog section, the release pointers to update, the annotated tag and the draft GitHub release, and what publishing the draft starts in `release.yml`.
33. `music-generation.md` - `mlxcel generate-music` and `POST /v1/audio/music`: the ACE-Music checkpoints and language model variants, the options and request fields with their limits, status codes and cancellation, streaming, drafting, loudness, measured time and memory, and the license of the weights.
34. [Choosing a checkpoint](choosing-a-checkpoint.md) - MLX exports, GGUF alternatives and a memory check before loading.
35. [Running models from the command line](cli.md) - `mlxcel run`, `generate`, `inspect` and `split-mtp`: model names, chat commands, reasoning output, speculative decoding, runtime modifiers and memory estimates.
36. [Image generation](image-generation.md) - `mlxcel generate-image`, `POST /v1/images/generations` and `POST /v1/images/edits`: registered diffusion families, probe rules, CLI options and image-only serving mode.
37. [Nemotron VoiceChat](nemotron-voicechat.md) - full-duplex speech-to-speech serving over `/v1/realtime` WebSockets, codec details and example clients.
38. [Runtime model surgery](model-surgery.md) - load-time weight operations (`--surgery` / `MLXCEL_SURGERY`): YAML schema, `scale` / `add` / `prune` / `replace` / `interpolate` operations, examples and troubleshooting.
39. [LoRA adapters](lora.md) - directory and tensor contract, `adapter_config.json`, embedding/output-head pairs, CLI fused loading and server unfused/fused runtime behavior.
40. [Language bias](lang-bias.md) - vocabulary-level logit steering (`--lang-bias`, `--lang-bias-config`), Conservative vs Strict inclusion policies, byte-fragment handling, cache and Prometheus metrics.
41. [Anthropic Messages API](anthropic-messages.md) - `/v1/messages`, `/v1/messages/count_tokens`, `/api/hello`, content blocks, extended thinking, billing-stamp pinning and history compaction.
42. [Prompt cache: design and operator guide](prompt-cache.md) - prefix KV cache architecture, cache keys, Automatic Prefix Caching (APC), session snapshots, reproducibility, metrics and troubleshooting.
43. [Vision-language models](vision-language-models.md) - VLM pipeline, OCR/encoder-decoder families (Florence-2, Falcon-OCR, GOT-OCR 2.0, Nemotron-Parse), CLI/API image/video/audio inputs and the vision feature cache.
44. [Tuning profiles](tuning-profiles.md) - process-wide serving knobs and per-row-bucket kernel tactics (`mlxcel tune --serving`, `mlxcel tune --kernels`, ROCm QMM profiles) and the FP4 precision search plan (`mlxcel tune --precision --dry-run`).
45. [Sharing prompt prefixes with Mooncake Store](mooncake-store.md) - optional ADR 0011 external prefix adapter for sharing immutable KV chunks across local server processes.
46. [Nemotron-H request memory admission](request-memory-admission.md) - Metal text-only Nemotron-H memory admission checks and single-row clamp behavior.
47. [Model catalog](model-catalog.md) (`model-catalog.tsv`) - inventory of checkpoints in the benchmark store and their verification evidence.
48. [OpenXLA / IREE backend](openxla-backend.md) - opt-in StableHLO compiler backend (`--features xla-backend` / `xla-iree`), target builds (`local-task`, `cuda`, `hip`, `metal`), model coverage and `MLXCEL_XLA_*` runtime switches.

## Audits and investigation notes

Focused engineering audits, reproducers and hardware benchmark notes live under [`notes/`](notes/README.md):

- [`notes/f32-attention-widen-audit.md`](notes/f32-attention-widen-audit.md) - audit of float32 attention widening guards across model families.
- [`notes/f32-promotion-audit.md`](notes/f32-promotion-audit.md) - audit of unintended float32 promotion from host scalar arrays.
- [`notes/gelu-call-sites.md`](notes/gelu-call-sites.md) - inventory of GELU call sites and upstream activation matching.
- [`notes/kv-contents-reproducer-spec.md`](notes/kv-contents-reproducer-spec.md) and [`notes/temperature-0-block-history-flip.md`](notes/temperature-0-block-history-flip.md) - specification and investigation of temperature-0 plain vs block-built KV history flips.
- [`notes/rocm-cohort-prefill.md`](notes/rocm-cohort-prefill.md), [`notes/rocm-paired-benchmark.md`](notes/rocm-paired-benchmark.md) and [`notes/rocm-qmm-sweep.md`](notes/rocm-qmm-sweep.md) - ROCm `gfx1151` prefill, paired benchmark and quantized matmul sweep notes.
- [`notes/sensenova-loop-row-2794.md`](notes/sensenova-loop-row-2794.md) - SenseNova-Loop-9B bf16 prefill-split sensitivity note.

## mlxcelverse maintenance

The [cuda-oxide feasibility review](mlxcelverse/cuda-oxide-feasibility.md) evaluates optional Rust-authored CUDA kernels, the MLX integration boundary, hardware/toolchain constraints, and a proposed validation plan. Its experiments are recorded in `mlxcelverse/cuda-oxide-smoke-evidence.md` (#2831), `mlxcelverse/cuda-oxide-fused-norm-evidence.md` (#2832), `mlxcelverse/cuda-oxide-mlx-adapter-evidence.md` (#2833, the default-off MLX adapter behind `fused_add_rms_norm`) and `mlxcelverse/cuda-oxide-benchmark-evidence.md` (#2834, the GB10 benchmark and its recorded result: correct, no benefit, recommendation to stop).

`mlxcelverse/rocm-overlay.md` is the procedure for keeping the ROCm overlay in step with the MLX pin and with the NripeshN/mlx fork it is vendored from, including the `scripts/mlxcelverse/` tools and the `make verify-rocm-overlay` gate. `mlxcelverse/upstream/` holds fork-side fix packages kept as historical reference, not submitted: fixes to the fork stay in the overlay and no PRs go to NripeshN/mlx; its README is the index.

## Architecture Decision Records

`adr/` holds numbered Architecture Decision Records, one significant decision per file, immutable once Accepted. See `adr/README.md` for the index.

## Technical reports

`../TECHNICAL_REPORTS/` holds one technical report per merged change, in English and Korean, recording what the change did, how it was validated and what it left open. Reports are grouped into one folder per minor release line (`0.8/`, `0.9/`); `../TECHNICAL_REPORTS/README.md` describes the layout and the filing rule. Each released line has a generated index by PR number at `<X.Y>/README.md` (`make reports-index`), and `make reports-index-current` prints the index of the line under development.

## The MkDocs manual

The manual published at <https://www.mlxcel.ai/en/manual/> (Korean: <https://www.mlxcel.ai/ko/manual/>; model recipes at <https://www.mlxcel.ai/en/recipes/>) is not built from
this directory. Its sources (`docs/en`, `docs/ko`, `docs/shared`,
`docs/requirements.txt`, `docs/scripts`) are maintained in a separate
documentation tree and are not part of this repository.

The four mkdocs configs at the repository root (`mkdocs.yml`, `mkdocs.ko.yml`,
`mkdocs.pdf.yml`, `mkdocs.ko.pdf.yml`) belong to that tree and are kept here in
sync with it. Read their `docs_dir`, `custom_dir`, and `nav:` entries as paths
into that tree: none of them names a file listed above, and none of the files
listed above appears in a `nav:`. That is deliberate, not drift. The
GitHub-facing documents here are meant to read as plain Markdown on GitHub, and
the manual is a separately authored artifact.

The `docs-*` Makefile targets build the manual from those sources. In this
repository they stop immediately with an explanation rather than failing partway
through a `uv`, symlink, or site build. Read the published manual instead.

Expected future layout examples:

- `docs/github/...` for GitHub issue/PR/release workflow notes.
- `docs/git/...` for branch, commit, tag, and mirroring procedures.

Keep root README links stable unless the corresponding top-level document is
intentionally replaced with a redirect-style index page.
