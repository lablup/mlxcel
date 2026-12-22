# mlxcel

[![License: Apache 2.0](https://img.shields.io/github/license/lablup/mlxcel)](LICENSE)
[![Latest Release](https://img.shields.io/github/v/release/lablup/mlxcel)](https://github.com/lablup/mlxcel/releases/latest)
[![CI](https://github.com/lablup/mlxcel/actions/workflows/ci.yml/badge.svg)](https://github.com/lablup/mlxcel/actions/workflows/ci.yml)

mlxcel runs language and multimodal models locally from the command line or as an API server. It supports text generation, embeddings, reranking, images, music and speech on Apple Silicon, NVIDIA CUDA and AMD ROCm. Model and backend support varies by [checkpoint](docs/supported-models.md).

## Why mlxcel

- Load MLX SafeTensors checkpoints directly from Hugging Face, without converting them.
- Run native Rust binaries backed by MLX C++, with no Python interpreter in the request path.
- Serve concurrent requests with continuous batching and prompt caching enabled by default.
- Reuse existing server configurations with [llama-server flags and environment variables](docs/llama-server-compat.md).
- Apply reproducible weight edits at load time with a YAML file and `--surgery`.

[What's new on main](CHANGELOG.md#current-main-highlights)

## Quick start

### Install with Homebrew

The Homebrew formula installs the latest released `mlxcel` and `mlxcel-server` binaries on macOS Apple Silicon:

```bash
brew tap lablup/tap
brew install lablup/tap/mlxcel
```

### Install on Linux

Linux binaries are not published to the Homebrew tap. Download an archive from the [latest release](https://github.com/lablup/mlxcel/releases/latest) or [build from source](#build-from-source).

- **NVIDIA:** Choose the `mlxcel-linux-*-cuda13` archive for your CPU architecture.
- **AMD (x86_64):** Download `mlxcel-linux-x86_64-rocm.zip` for the CLI or `mlxcel-server-linux-x86_64-rocm.zip` for the server. Both require a [ROCm 10 runtime with hipRTC headers](docs/installation.md#runtime-bundle), OpenBLAS and OpenSSL 3.

On Linux with an NVIDIA GPU, releases also ship the CUDA container image `ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13` and the Helm chart `oci://ghcr.io/lablup/charts/mlxcel`; see [Docker](docs/docker.md) and [Kubernetes](docs/kubernetes.md).

### Run a model

Use an MLX SafeTensors checkpoint directory or its Hugging Face repo ID, not a GGUF file.
Look for a matching export from [mlx-community](https://huggingface.co/mlx-community) or the model publisher.
If you find only GGUF quantizations, start from the original SafeTensors weights and convert them with MLX-LM for supported text models. See [Choosing a checkpoint](docs/choosing-a-checkpoint.md) for an example and a memory check.

`mlxcel run` resolves the model, downloads it on first use, reuses it afterward, and starts an interactive chat REPL. A bare model name resolves under `mlx-community` by default.

```bash
# Interactive chat.
mlxcel run Qwen3.5-0.8B-4bit

# One-shot generation, then exit.
mlxcel run Qwen3.5-0.8B-4bit -p "Hello, world!" -n 100

# With no model argument, use mlx-community/gemma-4-e2b-it-4bit.
mlxcel run
```

`generate`, `serve`, and `inspect` accept the same model forms through `-m`: an existing local path, a HuggingFace `owner/name` repository id, or a bare name. `MLXCEL_DEFAULT_ORG` changes the bare-name organization.

Thinking-capable checkpoints may generate reasoning before the final answer. `run` and `generate` hide reasoning from terminal output by default; pass `--show-reasoning` to display it without the raw marker tokens.

`run` and its chat REPL are clients of the server engine: they start the `mlxcel-server` model worker in-process (one slot, no HTTP listener) and send each turn through the same `/v1/chat/completions` request path, so `mlxcel run -p` and the server give the same output for the same request. Sampling flags map onto the server options of the same name (`--temp`, `--top-k`, `--repeat-last-n`, `--frequency-penalty`, `--dry-sequence-breaker`, `--stop`, ...); with none given, the base sampler stays greedy unless `generation_config.json` sets one. `--draft-model` (with `--draft-kind dflash|mtp` when the drafter does not say) runs speculative decoding through the server's DFlash and MTP paths. In the REPL, `/clear` starts a new conversation, `/image <path>` attaches an image to the next message, and Ctrl-C stops the reply being generated without leaving the chat (a second Ctrl-C quits). The whole conversation is re-sent every turn, so `/image` and `--image` refuse an image once the conversation would hold more than the server's per-request image cap (16 by default); `/clear` starts over.

With no `-n/--max-tokens`, generation continues until EOS or the effective context limit. Pass `-n N` to set a cap.

```bash
mlxcel generate -m Qwen3.5-0.8B-4bit -p "Hello, world!" -n 100

# Read-only memory estimate before loading.
mlxcel inspect -m Qwen3.5-0.8B-4bit --max-tokens 32768

# Emit the same estimate as machine-readable bytes for recipe builders or schedulers.
mlxcel inspect --json -m Qwen3.5-0.8B-4bit --max-tokens 32768 | python3 -m json.tool

# Abort before generation if the estimated model and KV cache do not fit.
mlxcel generate -m Qwen3.5-0.8B-4bit -p "Hello" -n 32768 --estimate-memory
```

`generate` is the raw-completion client of the same batch-native engine (`mlxcel_core::engine::DirectEngine`): no server worker or HTTP request path in between, the rendered prompt goes straight through the engine's prefill and decode, so it decodes with the same sampler, finish step and lookahead pipeline as the server's single-sequence row (`MLXCEL_FORCE_SYNC` turns the pipeline off). `--prompt-lookup` runs drafter-free speculative decoding on that engine for any model. `--draft-model` takes an MTP drafter, a DFlash drafter on a target with an offline round loop, or an ordinary smaller checkpoint that shares the target's tokenizer, which drafts from its own KV caches on the same engine loop (`--draft-kind full-model`, auto-detected); `mlxcel-server` serves the same pairing.

`mlxcel inspect --json` prints a single JSON object with byte-exact `weights_bytes`, `kv_bytes_total`, `activation_bytes`, `backend_inflight_bytes` (ROCm builds only, else 0), `headroom_bytes`, `budget_bytes`, `total_bytes`, `fits`, input flags, and per-token FP16/INT8 KV rates when the model config exposes KV geometry. TurboQuant per-token sizing is reported as `null` until the estimator models those widths directly.

### Start a server

`mlxcel-server` and `mlxcel serve` start the same server. Their server flag surfaces are kept aligned; `mlxcel serve` additionally has the one-shot preflight flags `--estimate-memory` and `--force`.

```bash
mlxcel-server -m Qwen3.5-0.8B-4bit --port 8080

curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.5-0.8B-4bit","messages":[{"role":"user","content":"Hello"}]}'
```

Common deployment controls work on both server entry points:

```bash
# API keys from a list or file; both sources are combined.
mlxcel-server -m Qwen3.5-0.8B-4bit --api-key alice-key,bob-key
mlxcel-server -m Qwen3.5-0.8B-4bit --api-key-file /etc/mlxcel/api-keys

# Restrict browser CORS, or serve HTTPS.
mlxcel-server -m Qwen3.5-0.8B-4bit \
  --allowed-origins https://app.example.com,https://admin.example.com
mlxcel-server -m Qwen3.5-0.8B-4bit \
  --ssl-cert-file cert.pem --ssl-key-file key.pem

# Serve below a path prefix or on a Unix domain socket.
mlxcel-server -m Qwen3.5-0.8B-4bit --api-prefix /llama
mlxcel-server -m Qwen3.5-0.8B-4bit --host /run/mlxcel.sock
```

Downloaded models normally live at `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/models/<owner>/<name>`. On `generate`, `run`, `inspect`, `download`, `list`, and `rm`, use `--models-dir` to override that store. On the two server entry points, the store override is `--model-store-root`; `--models-dir` now selects multi-model router discovery and cannot be combined with `-m`.

```bash
# Router mode: discover direct checkpoint subdirectories under /srv/models,
# use the global store as another source, and keep at most four models loaded.
mlxcel-server --models-dir /srv/models \
  --model-store-root /var/lib/mlxcel/models --models-max 4
```

Router management, live LoRA, native routes, runtime settings, context sizing, idle sleep, and compatibility migration details are in [Server features](docs/server-features.md).

### Use the bundled WebUI

`--webui` adds a browser interface to either server entry point: a model library with load, unload, download, and delete; local chat; runtime activity; and scoped settings. It is compiled into the binary and makes no external requests.

```bash
# From an interactive terminal: prints a one-time session key, then open
# http://127.0.0.1:8080/webui/ and paste it.
mlxcel-server --webui --models-dir ~/models/mlx

# As a service, or anywhere without a terminal: use a key file.
mkdir -p ~/.config/mlxcel
(umask 077 && openssl rand -hex 32 > ~/.config/mlxcel/webui.key)
mlxcel serve --webui --api-key-file ~/.config/mlxcel/webui.key --models-dir ~/models/mlx
```

The [WebUI guide](docs/webui/README.md) ([한국어](docs/webui/user-guide.ko.md)) covers keys, remote access over TLS or a reverse proxy, offline use, privacy, and troubleshooting.

### Embed and rerank

The offline commands use the same loaders and batching paths as `POST /v1/embeddings` and `POST /v1/rerank`.

```bash
# Embed two texts and print vectors plus cosine similarity.
mlxcel embed -m sentence-transformers/all-MiniLM-L6-v2 \
  -p "The weather is lovely" -p "It is sunny"

# Rank documents against one query.
mlxcel rerank -m BAAI/bge-reranker-v2-m3 \
  -q "what is panda?" -d "hi" -d "The giant panda is a bear species."

# Serve an embedding model alone, or a reranker beside a chat model.
mlxcel-server -m sentence-transformers/all-MiniLM-L6-v2 --port 8080
mlxcel-server -m Qwen3.5-0.8B-4bit \
  --reranker-model mlx-community/Qwen3-Reranker-0.6B-4bit --port 8080
```

See [Embeddings and reranking](docs/embeddings.md) for multimodal inputs, supported families, pooling, request schemas, and side-model serving.

Typed decision models (named `choice`, `score`, `bool` and `multi_label` questions answered with calibrated probabilities) are served with `--decision-model` on `POST /v1/decisions` and run offline with `mlxcel decide`; see [Typed decisions](docs/decisions.md). Ported families: LiquidAI d1-3B, Decider-2b (`decider2`), Clef / Clef-Flash (`clef`), Laya (`laya`), LiquidAI d1-omni (`d1_omni`), LiquidAI d1-2B and d1-Omni-2B on LFM3, and NVIDIA Nemotron 3.5 Decision (`nemotron_decision`).

### Tag and redact entities

`mlxcel tag` runs a BIO / BIOES token classifier (BERT or XLM-RoBERTa `ForTokenClassification`) and prints the tagged spans with character offsets plus a redacted copy of the text.

```bash
mlxcel tag -m nativ-community/rampart-mlx-fp16 --keep CITY,STATE,ZIP_CODE \
  "I'm Sarah Connor, 1984 Cyberdyne Ave, Los Angeles CA 90012, sarah@sky.net"
# "redacted_text": "I'm <GIVEN_NAME> <SURNAME>, <BUILDING_NUMBER> <STREET_NAME>, Los Angeles CA 90012, <EMAIL>"
```

See [Token classification and span extraction](docs/token-classification.md) for the pipeline, the output schema, and `mlxcel extract` for span extractors that take labels per request.

### Transcribe and synthesize audio

An audio-capable chat checkpoint serves transcription, a Whisper checkpoint serves transcription and translation, and a Kokoro checkpoint serves text-to-speech.

```bash
mlxcel-server -m models/whisper-base --port 8080

curl http://localhost:8080/v1/audio/transcriptions \
  -F file=@recording.wav -F model=whisper-base
```

A Nemotron VoiceChat checkpoint adds the full-duplex `/v1/realtime` WebSocket. See [Audio API](docs/audio-api.md) for accepted containers, model layout, request formats, streaming, and limits, and [Nemotron VoiceChat](docs/nemotron-voicechat.md#realtime-websocket-v1realtime) for the realtime protocol and its example clients.

### Generate and edit images

`mlxcel generate-image` runs a Diffusers-layout checkpoint for text-to-image generation and editing, and both server entry points serve the same models at `POST /v1/images/generations` and `POST /v1/images/edits` behind `--image-model`.

```bash
# Generate, or edit a reference image.
mlxcel generate-image -m models/flux2-klein -p "a watercolor fox" -o fox.png
mlxcel generate-image -m models/flux2-klein --task edit --image fox.png -p "make it night"

# Image-only serving, with no chat model loaded.
mlxcel-server --image-model models/flux2-klein --port 8080
```

See [Image generation](docs/image-generation.md) for the registered families, per-family step and guidance defaults, the request schema, and the image-only mode.

### Generate music

`mlxcel generate-music` writes a song as a 48 kHz stereo WAV from a description and optional lyrics. Both server entry points serve the same model at `POST /v1/audio/music` behind `--music-model`, and can stream the audio while the song is written.

```bash
mlxcel generate-music -m mlx-community/ACE-Music-V1-Flash-8bit \
  -p "a warm instrumental jazz trio" --duration 60 -o trio.wav

mlxcel-server --music-model mlx-community/ACE-Music-V1-Flash-8bit --port 8080
```

See [Music generation](docs/music-generation.md) for the options, the request schema, and the license of the weights.

### Manage downloaded models

```bash
mlxcel list                  # name, size, and modified time
mlxcel list --sort size      # largest first
mlxcel list --json           # stable machine-readable array
mlxcel list -q               # repository ids only
mlxcel list -v               # include absolute paths

mlxcel rm mlx-community/Qwen3.5-0.8B-4bit
mlxcel rm mlx-community/Qwen3.5-0.8B-4bit --yes
```

`mlxcel rm` deletes only from the mlxcel-managed store. A checkpoint that exists solely in the read-only HuggingFace cache is reported but not removed.

### Other CLI tools

```bash
# Object or document-layout detection.
mlxcel detect -m models/rt-detr-v2 -i image.jpg --format json
mlxcel detect -m models/PP-DocLayoutV3 -i page.png --format json

# Inspect the hardware-specific kernel tuning matrix without profiling it.
mlxcel tune --dry-run

# Split the GLM-4.7-Flash MTP block out of the raw checkpoint into a 4-bit
# drafter, then pair it with a glm4_moe_lite target.
mlxcel split-mtp -m models/glm-4.7-flash-bf16 -o models/glm-4.7-flash-mtp-4bit --q-bits 4
mlxcel generate -m models/glm-4.7-flash-4bit --draft-model models/glm-4.7-flash-mtp-4bit -p "Hello"
```

`mlxcel tune` can profile supported kernel tactics into the local autotune cache; set `MLXCEL_AUTOTUNE=cache` to consume recorded winners. Use `mlxcel --help` or a subcommand's `--help` for the complete flag surface.

### Build from source

Apple Silicon is the primary target. Linux/CUDA is supported as a secondary target. For AMD GPUs, Linux users can download prebuilt x86_64 ROCm archives tested on `gfx1151` or build from source. Windows ROCm requires a source build. Native Windows with NVIDIA CUDA is experimental. An opt-in OpenXLA/IREE backend is available as an alpha development path.

Apple Silicon prerequisites are Rust, Xcode Command Line Tools, CMake, and the Metal toolchain component:

```bash
xcodebuild -downloadComponent MetalToolchain
git clone https://github.com/lablup/mlxcel.git
cd mlxcel
cargo build --release --features metal,accelerate
```

Linux/NVIDIA builds require the CUDA toolkit and MLX's CUDA system dependencies:

```bash
cargo build --release --features cuda
```

A CUDA container image for `linux/amd64` and `linux/arm64` builds from [`docker/Dockerfile.cuda`](docker/Dockerfile.cuda); see [Running mlxcel in Docker](docs/docker.md). Its runtime target carries NVIDIA CUDA and cuDNN libraries and the CUDA headers the kernel JIT reads, taken from NVIDIA's apt repository and distributed under the CUDA EULA and the cuDNN license as described in [NOTICE](NOTICE); they are not under mlxcel's Apache-2.0 license.

Linux/AMD builds are supported and need a ROCm installation with its HIP, rocBLAS, rocWMMA, hipBLASLt, and hipRTC CMake packages:

```bash
cargo build --release --features rocm
```

Native Windows builds with NVIDIA CUDA are experimental and single-node: run `cargo build --release --features cuda` from a Visual Studio developer prompt with `CUDA_PATH` pointing at a CUDA 13 toolkit that has cuDNN 9. See [Windows with NVIDIA CUDA](docs/installation.md#windows-with-nvidia-cuda-experimental).

Native Windows builds with AMD ROCm are supported since 0.8 and single-node: run `cargo build --release --features rocm` from the x64 Visual Studio developer prompt with `ROCM_PATH` pointing at a ROCm 10.x SDK. See [Windows with AMD ROCm](docs/installation.md#windows-with-amd-rocm) for the SDK layout and the validated configuration.

A plain Linux build has no GPU feature and runs on the CPU, which is not a validated release target and is much slower. See [Installation](docs/installation.md) for the complete prerequisite, CUDA and ROCm architecture, runtime-header, and packaging matrix, and [Linux with AMD ROCm](docs/installation.md#linux-with-amd-rocm) for the ROCm build and validated configuration.

## Performance

On an M5 Max, mlxcel decodes text at about the same speed as `mlx-lm` and runs vision-language models slightly faster than `mlx-vlm`. The table shows the median across checkpoints, where 100% means equal speed.

| Workload | Compared with | mlxcel speed |
|---|---|--:|
| Text decode | `mlx-lm` | 99% |
| Text prefill | `mlx-lm` | 109% |
| VLM decode | `mlx-vlm` | 105% |

These figures were measured on v0.7.0 in September 2026; an update for newer versions is planned. See the [per-model results](docs/benchmark_results/model_tests.md) for details and other hardware, and the [methodology](docs/benchmarks.md) to benchmark your own workload.

## Supported models

Model support is architecture- and checkpoint-dependent. Run:

```bash
mlxcel arch
mlxcel arch --json
```

for the architecture catalog compiled into the current binary. The `--json` form emits the stable recipes registry snapshot used by downstream site builds and automation, including standalone runtime families such as detector-only checkpoints. [Supported models](docs/supported-models.md) maintains the family table, quantization support, distributed coverage, checkpoint qualifications, and known caveats.

## Python

The pure-Python `mlxcel` client manages a local `mlxcel serve` process or connects to an existing server, discovers the served model id, and exposes the underlying OpenAI client for the full API surface.

```python
import mlxcel

with mlxcel.LLM("mlx-community/Qwen3-4B-4bit") as llm:
    print(llm.generate("def fib(n):", max_tokens=128))
    for delta in llm.stream("Write a haiku about autumn"):
        print(delta, end="", flush=True)
```

Install with `pip install ./python`. See [Python client](docs/python-client.md) for managed and connect modes, async use, streaming, structured output, and troubleshooting.

## Optional GUI

`mlxcel-server --webui` serves the bundled browser WebUI described in [docs/webui](docs/webui/README.md). `mlxcel-server` can also be used directly through HTTP clients, and [Backend.AI Go](https://go.backend.ai) is available as a companion desktop UI for local chat, model management, and multi-model routing.

## Documentation

- [Server features and route map](docs/server-features.md)
- [Bundled WebUI](docs/webui/README.md)
- [llama-server b10621 compatibility boundary](docs/llama-server-compat.md)
- [Installation and build prerequisites](docs/installation.md)
- [Running mlxcel in Docker](docs/docker.md) and [on Kubernetes](docs/kubernetes.md)
- [Environment variables](docs/environment-variables.md)
- [Supported models](docs/supported-models.md)
- [Architecture overview](docs/architecture.md)
- [Continuous batching and disaggregated serving](docs/CONTINUOUS_BATCHING.md)
- [Tensor and pipeline parallelism](docs/distributed.md)
- [OpenAI Responses API](docs/responses-api.md)
- [Embeddings and reranking](docs/embeddings.md)
- [Image generation](docs/image-generation.md)
- [Music generation](docs/music-generation.md)
- [Dense prediction maps and keypoints](docs/dense-prediction.md)
- [Audio API](docs/audio-api.md)
- [Nemotron VoiceChat (full-duplex speech)](docs/nemotron-voicechat.md)
- [TurboQuant KV cache](docs/turbo-kv-cache.md)
- [Speculative-decoding acceptance](docs/speculative-acceptance.md)
- [Adaptive MTP policy API](docs/mtp-policy-api.md)
- [Benchmarks and methodology](docs/benchmarks.md)
- [Python client](docs/python-client.md)
- [Adding a new model](docs/adding-models.md)

The [documentation index](docs/README.md) lists design notes, benchmark records, and specialized implementation guides that do not need to live in this README.

## Contributing

Issues and pull requests are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the contributor workflow, local quality gates, and commit conventions. For larger changes, open an issue first so the scope and validation plan can be discussed.

For security vulnerabilities, see [`SECURITY.md`](SECURITY.md); do not file them as public issues.

## Contributors

mlxcel is built by the people who file issues, send pull requests, and re-run the benchmarks on their own hardware. Thank you.

<a href="https://github.com/lablup/mlxcel/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=lablup/mlxcel" alt="Contributors to lablup/mlxcel" />
</a>

The image above is generated from the repository's commit history. See the [contributor graph](https://github.com/lablup/mlxcel/graphs/contributors) for the full list of commit authors.

## License

Apache License 2.0 unless otherwise noted. See [LICENSE](LICENSE). Third-party attributions carried forward under Apache-2.0 Section 4(d) are listed in [NOTICE](NOTICE).

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx), Copyright © 2023 Apple Inc., licensed under the MIT License, provides the runtime and source adapted for mlxcel's fused xIELU `expm1f` routine. See [NOTICE](NOTICE).
- [NripeshN/mlx](https://github.com/NripeshN/mlx), whose `rocm-support` branch is the AMD GPU (ROCm/HIP) MLX backend vendored as the ROCm part of mlxcelverse, under the MIT License. See [NOTICE](NOTICE).
- [mlx-lm](https://github.com/ml-explore/mlx-lm), [mlx-vlm](https://github.com/Blaizzy/mlx-vlm), and [mlx-audio](https://github.com/Blaizzy/mlx-audio), whose model coverage and behavior mlxcel ports and mirrors. See [NOTICE](NOTICE).
- [MLX Community](https://huggingface.co/mlx-community), pre-converted MLX checkpoints.
- [turboquant_plus](https://github.com/TheTom/turboquant_plus), whose TurboQuant KV-cache algorithms are ported under Apache-2.0. See [NOTICE](NOTICE).
- [backend.ai-go](https://github.com/lablup/backend.ai-go), source of the WebUI theme tokens (Apache-2.0). See [NOTICE](NOTICE).
- [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3), whose tiktoken pre-tokenization pattern and XTML chat grammar are reimplemented in Rust under the Kimi K3 License. See [NOTICE](NOTICE).
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), whose tiktoken pre-tokenization pattern, 276-slot control-token block and chat template are reimplemented or bundled in Rust under the Apache License 2.0, Copyright 2026 Alibaba Cloud. See [NOTICE](NOTICE).
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer), whose paged-attention, split-KV, cascade state-merge, and sampling designs inform mlxcel's serving kernels.
- [CCCL](https://github.com/NVIDIA/cccl) (Apache-2.0 with LLVM exceptions) and [CUTLASS](https://github.com/NVIDIA/cutlass) (BSD-3-Clause), whose headers the Linux CUDA archives and container image bundle for the runtime kernel JIT. See [NOTICE](NOTICE).
- [IREE](https://github.com/iree-org/iree) and [StableHLO](https://github.com/openxla/stablehlo), the runtime and graph format behind the alpha OpenXLA backend: mlxcel emits StableHLO, `iree-compile` lowers it, and the IREE runtime executes it under the opt-in `xla-iree` build. See [NOTICE](NOTICE).
