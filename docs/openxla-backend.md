# OpenXLA / IREE backend

mlxcel uses MLX as its production compute backend on Apple Silicon, NVIDIA CUDA and AMD ROCm. Alongside MLX, the repository ships an opt-in **OpenXLA / StableHLO + IREE** compiler backend in `src/lib/mlxcel-xla/`, gated behind `xla-backend` and `xla-iree` in `Cargo.toml`.

A model is lowered to a StableHLO graph by the Rust emitter, compiled by `iree-compile` to an IREE VMFB artifact and executed by the IREE runtime on CPU (`local-task`), Metal, NVIDIA CUDA or AMD ROCm/HIP (`MLXCEL_XLA_DEVICE`). Because the feature gates are default-off, standard release builds compile none of the OpenXLA path unless enabled explicitly.

## Table of contents

- [Feature gates and build setup](#feature-gates-and-build-setup)
- [Running with OpenXLA](#running-with-openxla)
- [Supported targets and quantization](#supported-targets-and-quantization)
- [Model coverage](#model-coverage)
- [Environment variables](#environment-variables)
- [Architecture and references](#architecture-and-references)

---

## Feature gates and build setup

| Cargo feature | What compiles | Toolchain requirement |
|---|---|---|
| `--features xla-backend` | Pure-Rust compute-backend seam (`Backend::Xla`, `MLXCEL_BACKEND=xla`) and StableHLO emitter; no native execution runtime. | None (builds cleanly in standard CI) |
| `--features xla-iree` | `xla-backend` plus the C runtime shim (`mlxcel-xla/iree`) for real execution and VMFB caching. | Prebuilt `IREE_DIST` or source-built IREE (`make iree`) |
| `--features xla-diagnostics`, `xla-diagnostics-cpu`, `xla-diagnostics-rocm`, `xla-reference-diagnostics`, `xla-micro-oracle` | Diagnostic and operator-oracle harnesses layered on top of `xla-iree`. | Same as `xla-iree` (plus target GPU runtime when requested) |

`make iree` auto-detects the host and builds the matching IREE runtime and pinned `iree-compile` (or call `make iree-cuda`, `make iree-rocm` or `scripts/iree/setup-macos.sh` directly):

```bash
# Auto-detect host (CUDA, ROCm, or macOS Metal) and prepare IREE runtime + iree-compile.
make iree

# Export IREE_*_HOME / MLXCEL_XLA_IREE_COMPILE for the detected host, e.g. on CUDA:
eval "$(scripts/iree/setup-cuda.sh --env)"

# Build mlxcel and mlxcel-server with real OpenXLA/IREE execution enabled.
cargo build --release --features xla-iree
```

For CPU-only execution (`local-task`), you can point `IREE_DIST` at an extracted prebuilt IREE distribution instead of building IREE from source. See [OpenXLA / StableHLO backend (`xla-backend`, `xla-iree`)](installation.md#openxla--stablehlo-backend-xla-backend-xla-iree) for full prerequisite details and VMFB cache trust rules.

---

## Running with OpenXLA

Select the backend with `MLXCEL_BACKEND=xla` and pick the target HAL device with `MLXCEL_XLA_DEVICE` (`local-task`, `cuda`, `hip` or `metal`):

```bash
# CPU (local-task)
MLXCEL_BACKEND=xla ./target/release/mlxcel generate \
  -m gemma-4-E2B-it-qat-4bit -p "Hello, world!" -n 64

# NVIDIA CUDA
MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda ./target/release/mlxcel generate \
  -m gemma-4-E2B-it-qat-4bit -p "Hello, world!" -n 64

# AMD ROCm/HIP (set MLXCEL_XLA_ROCM_TARGET, e.g. gfx1151)
MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=hip MLXCEL_XLA_ROCM_TARGET=gfx1151 \
  ./target/release/mlxcel generate -m gemma-4-E2B-it-qat-4bit -p "Hello, world!" -n 64
```

Compiled VMFB artifacts are cached per user under `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/xla/`, so subsequent loads of the same model geometry reuse the compiled module.

On CUDA the prefill is compiled for the compute capability of the GPU that runs it, which lets its matmuls use the tensor cores. On a GB10 this made a 512-token prefill 10 times faster on Gemma 4 31B and 3.8 times faster on GLM-4.5-Air than IREE's default target; see [the measurements](benchmark_results/xla-cuda-prefill-gb10-2026-12-24.md).

The prefill runs in chunks of 1024 tokens against the KV cache, so the number of graph calls follows the prompt and not the context capacity. The time and scratch memory of one call grow linearly with the capacity. Some model families still prefill in one pass over the whole capacity; the [crate README](../src/lib/mlxcel-xla/README.md#chunked-prefill) lists them with the reason. The memory and timings are in [the chunked prefill measurements](benchmark_results/xla-chunked-prefill-gb10-2026-12-25.md).

---

## Supported targets and quantization

- **Targets**: CPU (`local-task`), NVIDIA CUDA (`cuda`), AMD ROCm/HIP (`hip`, qualified on `gfx1151` including single-sequence decode, ragged continuous batching via `XlaBatchEngine`, and HTTP serving) and Apple Silicon Metal (`metal`, development path). On Metal, a load is refused when the f32 token embedding, per-layer embedding or KV cache is larger than 4 GiB, or a stacked MoE expert weight larger than 3 GiB, because IREE addresses such a buffer wrong there. For the model families that still prefill in one pass, a long context capacity that is not a multiple of 16 is refused for a similar reason. This covers Gemma 4 31B, E2B and E4B at any size, and larger models at a high context capacity ([details](../src/lib/mlxcel-xla/README.md#buffers-over-4-gib-on-metal-issue-4452-2026-12)). Some MoE models and PLaMo 2 1B do not compile for Metal. Use the MLX backend in these cases.
- **Quantization**: The loader resolves checkpoint quantization through the shared `mlxcel-model-spec` `QuantPlan` (affine 2-to-8-bit, MXFP4 and NVFP4 dequantized at load, plus packed in-graph affine and native 4-bit projection GEMV via `MLXCEL_XLA_QUANT=native` on HIP and single-sequence CUDA). MoE expert banks (affine or MXFP4) and the Gemma 4 E2B/E4B per-layer embedding table stay packed by default off Metal. Unsupported `quant_method` formats are refused by name before weights load.

---

## Model coverage

The StableHLO emitter and IREE runtime cover:

- **Dense decoders**: declarative family table covering Llama, Mistral, Ministral 3 and Devstral Small 2 (text only), Qwen 2/2.5/3, Gemma 2/3/3n/4 (including Gemma 4 E2B/E4B KV sharing and per-layer input embeddings), MiniCPM, Seed-OSS / MiMo / InternLM3, EXAONE / EXAONE 4, Granite, Cohere / Cohere2, StableLM, StarCoder2, ERNIE 4.5, Hunyuan v1 Dense, OLMo and GLM-4, with YaRN and generalized LongRoPE scaling.
- **MoE and MLA decoders**: shared MoE routing and packed expert emitters covering Mixtral, Qwen MoE, Llama 4 (chunked attention and top-1 routed MoE), Gemma 4 26B-A4B (parallel dense + routed MoE), gpt-oss (attention sinks and clamped SwiGLU experts) and MLA + MoE families.
- **SSM, recurrent and hybrid decoders**: Mamba / Mamba2, Jamba, Falcon-H1, Nemotron-H, PLaMo 2, RecurrentGemma (RG-LRU), RWKV-7, Kimi Linear, Qwen3-Next (gated delta) and short-conv hybrids (LFM2, LFM2-MoE, GraniteMoeHybrid).
- **Vision and audio paths (prepared-prefill)**: LLaVA, Molmo / Molmo 2, Qwen2-VL, Qwen2.5-VL (windowed vision attention), Qwen3-VL (with DeepStack mergers), Youtu-VL, Gemma 3 VLM, Gemma 3n audio and Phi-4 audio.

Checkpoints or multimodal paths outside the OpenXLA coverage table return an explicit unsupported error rather than silently miscomputing.

---

## Environment variables

All `MLXCEL_XLA_*` variables (`MLXCEL_BACKEND`, `MLXCEL_XLA_DEVICE`, `MLXCEL_XLA_PRECISION`, `MLXCEL_XLA_QUANT`, `MLXCEL_XLA_ROCM_TARGET`, `MLXCEL_XLA_VISION_BACKEND`, `MLXCEL_XLA_CONTEXT_CAPACITY`, `MLXCEL_XLA_IREE_COMPILE` and diagnostic switches) are documented in [OpenXLA / StableHLO backend variables](environment-variables.md#openxla--stablehlo-backend-variables).

---

## Architecture and references

- Session-level compute-backend contract: [ADR 0004](adr/0004-compute-backend-session-seam-and-stablehlo-family.md)
- Detailed crate implementation and profiling notes: [`src/lib/mlxcel-xla/README.md`](../src/lib/mlxcel-xla/README.md)
- Shared backend-neutral model facts: [`mlxcel-model-spec`](architecture.md#mlxcel-model-spec)
- ROCm IREE qualification report: [xla_iree_rocm_qualification.md](benchmark_results/xla_iree_rocm_qualification.md)
