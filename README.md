# mlxcel

[![License: Apache 2.0](https://img.shields.io/github/license/lablup/mlxcel)](LICENSE)
[![Latest Release](https://img.shields.io/github/v/release/lablup/mlxcel)](https://github.com/lablup/mlxcel/releases/latest)
[![CI](https://github.com/lablup/mlxcel/actions/workflows/ci.yml/badge.svg)](https://github.com/lablup/mlxcel/actions/workflows/ci.yml)

[Website](https://www.mlxcel.ai) · [Model Recipes](https://www.mlxcel.ai/en/recipes/) ([한국어](https://www.mlxcel.ai/ko/recipes/)) · [Manual](https://www.mlxcel.ai/en/manual/) ([한국어](https://www.mlxcel.ai/ko/manual/))

mlxcel runs language and multimodal models locally from the command line or as an API server. It supports text generation, embeddings, reranking, images, music and speech across Apple Silicon (Metal), NVIDIA CUDA, AMD ROCm and an opt-in [OpenXLA / IREE](docs/openxla-backend.md) compiler backend. Model and backend support varies by [checkpoint](docs/supported-models.md).

## Why mlxcel

- Load MLX SafeTensors checkpoints directly from Hugging Face, without converting them.
- Run native Rust binaries backed by MLX C++, with no Python interpreter in the request path.
- Serve concurrent requests with continuous batching and [prompt caching](docs/prompt-cache.md) enabled by default.
- Reuse existing server configurations with [llama-server flags and environment variables](docs/llama-server-compat.md).
- Apply reproducible weight edits at load time with a YAML file and [`--surgery`](docs/model-surgery.md).

See [CHANGELOG.md](CHANGELOG.md#current-main-highlights) for what's new on `main` and in released versions.

## Quick start

### Install on macOS

The Homebrew formula installs the latest released `mlxcel` and `mlxcel-server` binaries on Apple Silicon Macs with macOS 15 or later:

```bash
brew tap lablup/tap
brew install lablup/tap/mlxcel
```

Prebuilt `mlxcel-macos-aarch64.zip` archives are also attached to the [latest release](https://github.com/lablup/mlxcel/releases/latest).

### Install on Linux

Linux binaries are not published to the Homebrew tap. Install `mlxcel` and `mlxcel-server` with one command:

```bash
curl -fsSL https://github.com/lablup/mlxcel/releases/latest/download/install.sh | sh
```

It picks the archives for your architecture and GPU stack (NVIDIA CUDA, or AMD ROCm on x86_64), verifies their checksums, installs into `~/.local`, and names the runtime libraries your system still lacks. The [installer section](docs/installation.md#one-line-installer) lists the options. v0.10.0 is the first release to include it; for earlier releases, or to choose the archive yourself, install by hand:

<details>
<summary>Install from the release archives</summary>

Download an archive from the [latest release](https://github.com/lablup/mlxcel/releases/latest) or [build from source](#build-from-source):

- **NVIDIA:** Download `mlxcel-linux-*-cuda13.zip` for the CLI or `mlxcel-server-linux-*-cuda13.zip` for the server (both `x86_64` and `aarch64` are published).
- **AMD (x86_64):** Download `mlxcel-linux-x86_64-rocm.zip` for the CLI or `mlxcel-server-linux-x86_64-rocm.zip` for the server. Both require a [ROCm 10 runtime with hipRTC headers](docs/installation.md#runtime-bundle), OpenBLAS and OpenSSL 3.

The Linux archives need glibc 2.39 or newer, that is Ubuntu 24.04 or later. The `x86_64` CUDA archives up to v0.10.0-rc.1 can need glibc 2.43 (Ubuntu 26.04).

Check each archive with `sha256sum -c` against its `.sha256` file, unpack it, and link `bin/mlxcel` (or `bin/mlxcel-server`) into a directory on your `PATH`. Do not move the binary out of the unpacked directory: the CUDA builds need the `include/` directory beside `bin/` at run time.

</details>

On Linux with an NVIDIA GPU, releases also ship the CUDA container image `ghcr.io/lablup/mlxcel:vX.Y.Z-cuda13` and the Helm chart `oci://ghcr.io/lablup/charts/mlxcel`; see [Docker](docs/docker.md) and [Kubernetes](docs/kubernetes.md).

On Windows (AMD ROCm supported since 0.8; NVIDIA CUDA experimental), [build from source](#build-from-source). Platform downloads and hardware-matched launch commands are also available at [mlxcel.ai](https://www.mlxcel.ai).

### Run a model

Pass a model name to `mlxcel run`. It downloads the model on first use and starts an interactive chat:

```bash
mlxcel run gemma-4-E2B-it-qat-4bit
```

Add `-p` for a single reply, and `-n` to limit its length:

```bash
mlxcel run gemma-4-E2B-it-qat-4bit -p "Hello, world!" -n 100
```

A model can be a name from [mlx-community](https://huggingface.co/mlx-community), a Hugging Face `owner/name` ID or a local directory. It must be an MLX SafeTensors checkpoint, not a GGUF file; see [Choosing a checkpoint](docs/choosing-a-checkpoint.md) if you only find GGUF.

To check whether a model fits in memory before loading it:

```bash
mlxcel inspect -m gemma-4-E2B-it-qat-4bit --max-tokens 32768
```

See [Running models from the command line](docs/cli.md) for chat commands, `mlxcel generate`, reasoning output, speculative decoding and JSON memory estimates, and [Vision-language models](docs/vision-language-models.md) for image, video and audio inputs.

### Start a server

Start an OpenAI-compatible server with one model:

```bash
mlxcel-server -m gemma-4-E2B-it-qat-4bit --port 8080
```

Then send a chat request from another terminal:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-E2B-it-qat-4bit","messages":[{"role":"user","content":"Hello"}]}'
```

To serve several models, pass a directory of checkpoints instead of `-m`. Each request selects a model by name, and `--models-max` limits how many stay loaded:

```bash
mlxcel-server --models-dir /srv/models --models-max 4 --port 8080
```

`mlxcel serve` starts the same server. Before exposing it to a network, set up [API keys, CORS and HTTPS](docs/server-features.md#transport-and-access-control). See [Server features](docs/server-features.md) for routes, multi-model routing, LoRA adapters and context sizing, and [Anthropic Messages API](docs/anthropic-messages.md) for `/v1/messages`.

### Use the WebUI or desktop app

The experimental WebUI lets you download and manage models, chat with them and monitor the server from a browser. Start it from a terminal:

```bash
mlxcel-server --webui
```

Open `http://127.0.0.1:8080/webui/` and sign in with the session key printed in the terminal. Choose a model and press **Run** before chatting.

The key gives full control over the server's models, so keep it private. See the [WebUI guide](docs/webui/user-guide.md) ([한국어](docs/webui/user-guide.ko.md)) to use your own model directory, run it as a service or allow remote access.

For a desktop app with a much wider range of features, use [AI:GO](https://go.backend.ai). Beyond local chat and model management, it can run a multi-model router and AI agents.

## More workloads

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
mlxcel-server -m gemma-4-E2B-it-qat-4bit \
  --reranker-model mlx-community/Qwen3-Reranker-0.6B-4bit --port 8080
```

See [Embeddings and reranking](docs/embeddings.md) for multimodal inputs, supported families, pooling, request schemas and side-model serving.

### Typed decisions

Decision models answer named `choice`, `score`, `bool` and `multi_label` questions with calibrated probabilities instead of free-form text.

```bash
mlxcel decide -m LiquidAI/d1-3B-MLX-8bit \
  --state "I was charged twice, please refund one." \
  --questions '{"refund": {"type": "bool", "instructions": "Is the customer asking for a refund?"}}'

mlxcel-server --decision-model LiquidAI/d1-3B-MLX-8bit --port 8080
```

See [Typed decisions](docs/decisions.md) for `POST /v1/decisions`, supported decision families, validation rules and multimodal inputs.

### Tag and extract entities

`mlxcel tag` runs a BIO / BIOES token classifier and prints tagged character spans plus a redacted copy of the text; `mlxcel extract` runs span extractors that take labels per request.

```bash
mlxcel tag -m nativ-community/rampart-mlx-fp16 --keep CITY,STATE,ZIP_CODE \
  "I'm Sarah Connor, 1984 Cyberdyne Ave, Los Angeles CA 90012, sarah@sky.net"
# "redacted_text": "I'm <GIVEN_NAME> <SURNAME>, <BUILDING_NUMBER> <STREET_NAME>, Los Angeles CA 90012, <EMAIL>"
```

See [Token classification and span extraction](docs/token-classification.md) for supported families, pipelines and output schemas.

### Transcribe and synthesize audio

An audio-capable chat checkpoint serves transcription, a Whisper checkpoint serves transcription and translation, and a Kokoro checkpoint serves text-to-speech.

```bash
# Speech-to-text with Whisper (or an audio-capable chat checkpoint).
mlxcel-server -m mlx-community/whisper-tiny-4bit --port 8080
curl http://localhost:8080/v1/audio/transcriptions \
  -F file=@recording.wav -F model=whisper-tiny-4bit

# Text-to-speech with Kokoro-82M.
mlxcel-server -m hexgrad/Kokoro-82M --port 8080
curl -s http://localhost:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kokoro","input":"Hello world"}' --output speech.wav
```

A Nemotron VoiceChat checkpoint adds the full-duplex `/v1/realtime` WebSocket. See [Audio API](docs/audio-api.md) for accepted containers, model layout, request formats, streaming and limits, and [Nemotron VoiceChat](docs/nemotron-voicechat.md#realtime-websocket-v1realtime) for the realtime protocol and example clients.

### Generate and edit images

`mlxcel generate-image` runs a Diffusers-layout checkpoint for text-to-image generation and editing, and both server entry points serve the same models at `POST /v1/images/generations` and `POST /v1/images/edits` behind `--image-model`.

```bash
# Generate or edit a reference image using a local checkpoint directory.
mlxcel generate-image -m models/flux2-klein -p "a watercolor fox" -o fox.png
mlxcel generate-image -m models/flux2-klein --task edit --image fox.png -p "make it night"

# Image-only serving, with no chat model loaded.
mlxcel-server --image-model models/flux2-klein --port 8080
```

See [Image generation](docs/image-generation.md) for the registered families, per-family step and guidance defaults, the request schema and image-only mode.

### Generate music

`mlxcel generate-music` writes a song as a 48 kHz stereo WAV from a description and optional lyrics. Both server entry points serve the same model at `POST /v1/audio/music` behind `--music-model`, and can stream the audio while the song is written.

```bash
mlxcel generate-music -m mlx-community/ACE-Music-V1-Flash-8bit \
  -p "a warm instrumental jazz trio" --duration 60 -o trio.wav

mlxcel-server --music-model mlx-community/ACE-Music-V1-Flash-8bit --port 8080
```

See [Music generation](docs/music-generation.md) for the options, request schema and weight license.

### Manage downloaded models

```bash
mlxcel download mlx-community/gemma-4-E2B-it-qat-4bit

mlxcel list                  # name, size and modified time
mlxcel list --sort size      # largest first
mlxcel list --json           # stable machine-readable array
mlxcel list -q               # repository ids only
mlxcel list -v               # include absolute paths

mlxcel rm mlx-community/gemma-4-E2B-it-qat-4bit
mlxcel rm mlx-community/gemma-4-E2B-it-qat-4bit --yes
```

Models are stored under `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/models/<owner>/<name>`. `mlxcel rm` deletes only from the mlxcel-managed store. A checkpoint that exists solely in the read-only Hugging Face cache is reported but not removed.

### Other CLI tools

```bash
# Object or document-layout detection (local checkpoint directories).
mlxcel detect -m models/rt-detr-v2 -i image.jpg --format json
mlxcel detect -m models/PP-DocLayoutV3 -i page.png --format json

# Dense vision prediction (depth, matting, segmentation, 3D reconstruction).
mlxcel predict -m models/depth-pro-2 -i photo.jpg -o out/

# Inspect the hardware-specific kernel tuning matrix without profiling it.
mlxcel tune --dry-run

# Apply load-time weight surgery from a YAML pipeline.
mlxcel generate -m gemma-4-E2B-it-qat-4bit --surgery ./surgery.yaml -p "Hello"
```

See [Dense prediction](docs/dense-prediction.md) for `mlxcel predict`, [Tuning profiles](docs/tuning-profiles.md) for `mlxcel tune` (including `--serving`, `--kernels` and `MLXCEL_AUTOTUNE=cache`), [Runtime model surgery](docs/model-surgery.md) for `--surgery` and [Language bias](docs/lang-bias.md) for `--lang-bias`. Use `mlxcel --help` or a subcommand's `--help` for the complete flag surface.

## Build from source

Apple Silicon is the primary target. Linux/CUDA is supported as a secondary target. For AMD GPUs, Linux users can download prebuilt x86_64 ROCm archives tested on `gfx1151` or build from source. Windows ROCm requires a source build. Native Windows with NVIDIA CUDA is experimental. An opt-in OpenXLA/IREE backend is available as an alpha development path.

Apple Silicon prerequisites are Rust, Xcode Command Line Tools, CMake and the Metal toolchain component:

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

Linux/AMD builds are supported and need a ROCm installation with its HIP, rocBLAS, rocWMMA, hipBLASLt and hipRTC CMake packages:

```bash
cargo build --release --features rocm
```

Native Windows builds with NVIDIA CUDA are experimental and single-node: run `cargo build --release --features cuda` from a Visual Studio developer prompt with `CUDA_PATH` pointing at a CUDA 13 toolkit that has cuDNN 9. See [Windows with NVIDIA CUDA](docs/installation.md#windows-with-nvidia-cuda-experimental).

Native Windows builds with AMD ROCm are supported since 0.8 and single-node: run `cargo build --release --features rocm` from the x64 Visual Studio developer prompt with `ROCM_PATH` pointing at a ROCm 10.x SDK. See [Windows with AMD ROCm](docs/installation.md#windows-with-amd-rocm) for the SDK layout and the validated configuration.

OpenXLA / IREE builds (opt-in StableHLO compiler backend for CPU, CUDA, ROCm/HIP and Metal) prepare a pinned IREE runtime and build with `--features xla-iree`:

```bash
make iree
cargo build --release --features xla-iree
MLXCEL_BACKEND=xla ./target/release/mlxcel generate -m gemma-4-E2B-it-qat-4bit -p "Hello" -n 64
```

See [OpenXLA / IREE backend](docs/openxla-backend.md) and [OpenXLA / StableHLO backend](docs/installation.md#openxla--stablehlo-backend-xla-backend-xla-iree) for target setup, environment variables and model coverage.

A plain Linux build has no GPU feature and runs on the CPU, which is not a validated release target and is much slower. See [Installation](docs/installation.md) for the complete prerequisite, CUDA and ROCm architecture, runtime-header and packaging matrix, and [Linux with AMD ROCm](docs/installation.md#linux-with-amd-rocm) for the ROCm build and validated configuration.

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

for the architecture catalog compiled into the current binary. The `--json` form emits the stable recipes registry snapshot used by downstream site builds and automation, including standalone runtime families such as detector-only checkpoints.

- Browse ready-to-run model commands, memory fit and throughput rankings by hardware profile, and verified recipes at [mlxcel.ai/en/recipes](https://www.mlxcel.ai/en/recipes/) ([한국어](https://www.mlxcel.ai/ko/recipes/)).
- See [Supported models](docs/supported-models.md) for the maintained family table, quantization support, distributed coverage, checkpoint qualifications and known caveats.

## Python

The pure-Python `mlxcel` client manages a local `mlxcel serve` process or connects to an existing server, discovers the served model id and exposes the underlying OpenAI client for the full API surface.

```python
import mlxcel

with mlxcel.LLM("mlx-community/gemma-4-E2B-it-qat-4bit") as llm:
    print(llm.generate("def fib(n):", max_tokens=128))
    for delta in llm.stream("Write a haiku about autumn"):
        print(delta, end="", flush=True)
```

Install from a repository checkout with `pip install ./python`. See [Python client](docs/python-client.md) ([한국어](docs/python-client.ko.md)) for engine provisioning, managed and connect modes, async use, streaming, structured output and troubleshooting.

## Documentation

The full hosted [Manual](https://www.mlxcel.ai/en/manual/) ([한국어](https://www.mlxcel.ai/ko/manual/)), [Model Recipes](https://www.mlxcel.ai/en/recipes/) ([한국어](https://www.mlxcel.ai/ko/recipes/)) and release downloads live at [mlxcel.ai](https://www.mlxcel.ai). Standalone Markdown guides in this repository:

### Getting started and CLI

- [Installation and build prerequisites](docs/installation.md)
- [Choosing a checkpoint](docs/choosing-a-checkpoint.md)
- [Running models from the command line](docs/cli.md)
- [Bundled WebUI](docs/webui/README.md) ([user guide](docs/webui/user-guide.md), [한국어](docs/webui/user-guide.ko.md))
- [Python client](docs/python-client.md) ([한국어](docs/python-client.ko.md))
- [Environment variables](docs/environment-variables.md)

### Serving, APIs and deployment

- [Server features and route map](docs/server-features.md)
- [Anthropic Messages API](docs/anthropic-messages.md)
- [OpenAI Responses API](docs/responses-api.md)
- [llama-server v1.2.0 compatibility boundary](docs/llama-server-compat.md)
- [Running mlxcel in Docker](docs/docker.md) ([한국어](docs/docker.ko.md)) and [on Kubernetes](docs/kubernetes.md) ([한국어](docs/kubernetes.ko.md))
- [Continuous batching and disaggregated serving](docs/CONTINUOUS_BATCHING.md)
- [Prompt cache: design and operator guide](docs/prompt-cache.md)
- [Tensor and pipeline parallelism](docs/distributed.md)

### Workloads and models

- [Supported models](docs/supported-models.md)
- [Vision-language models](docs/vision-language-models.md)
- [Embeddings and reranking](docs/embeddings.md)
- [Typed decisions](docs/decisions.md)
- [Token classification and span extraction](docs/token-classification.md)
- [Audio API](docs/audio-api.md) and [Nemotron VoiceChat (full-duplex speech)](docs/nemotron-voicechat.md)
- [Image generation](docs/image-generation.md)
- [Music generation](docs/music-generation.md)
- [Dense prediction maps and keypoints](docs/dense-prediction.md)
- [Block-diffusion generation](docs/block-diffusion.md)

### Customization, performance and internals

- [Runtime model surgery (`--surgery`)](docs/model-surgery.md)
- [LoRA adapters](docs/lora.md)
- [Language bias (`--lang-bias`)](docs/lang-bias.md)
- [TurboQuant KV cache](docs/turbo-kv-cache.md)
- [Tuning profiles](docs/tuning-profiles.md)
- [Speculative-decoding acceptance](docs/speculative-acceptance.md) and [Adaptive MTP policy API](docs/mtp-policy-api.md)
- [Benchmarks and methodology](docs/benchmarks.md)
- [OpenXLA / IREE backend](docs/openxla-backend.md)
- [Architecture overview](docs/architecture.md)
- [Adding a new model](docs/adding-models.md)

The [documentation index](docs/README.md) lists design notes, benchmark records and specialized implementation guides that do not need to live in this README.

## Contributing

Issues and pull requests are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the contributor workflow, local quality gates and commit conventions. For larger changes, open an issue first so the scope and validation plan can be discussed.

For security vulnerabilities, see [`SECURITY.md`](SECURITY.md); do not file them as public issues.

## Contributors

mlxcel is built by the people who file issues, send pull requests and re-run the benchmarks on their own hardware. Thank you.

<a href="https://github.com/lablup/mlxcel/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=lablup/mlxcel" alt="Contributors to lablup/mlxcel" />
</a>

The image above is generated from the repository's commit history. See the [contributor graph](https://github.com/lablup/mlxcel/graphs/contributors) for the full list of commit authors.

## License

Apache License 2.0 unless otherwise noted. See [LICENSE](LICENSE). Third-party attributions carried forward under Apache-2.0 Section 4(d) are listed in [NOTICE](NOTICE).

## Acknowledgments

- [MLX](https://github.com/ml-explore/mlx), Copyright © 2023 Apple Inc., licensed under the MIT License, provides the runtime and source adapted for mlxcel's fused xIELU `expm1f` routine. See [NOTICE](NOTICE).
- [NripeshN/mlx](https://github.com/NripeshN/mlx), whose `rocm-support` branch is the AMD GPU (ROCm/HIP) MLX backend vendored as the ROCm part of mlxcelverse, under the MIT License. See [NOTICE](NOTICE).
- [mlx-lm](https://github.com/ml-explore/mlx-lm), [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) and [mlx-audio](https://github.com/Neywa-Labs/mlx-audio), whose model coverage and behavior mlxcel ports and mirrors. See [NOTICE](NOTICE).
- [MLX Community](https://huggingface.co/mlx-community), pre-converted MLX checkpoints.
- [turboquant_plus](https://github.com/TheTom/turboquant_plus), whose TurboQuant KV-cache algorithms are ported under Apache-2.0. See [NOTICE](NOTICE).
- [backend.ai-go](https://github.com/lablup/backend.ai-go), source of the WebUI theme tokens (Apache-2.0). See [NOTICE](NOTICE).
- [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3), whose tiktoken pre-tokenization pattern and XTML chat grammar are reimplemented in Rust under the Kimi K3 License. See [NOTICE](NOTICE).
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), whose tiktoken pre-tokenization pattern, 276-slot control-token block and chat template are reimplemented or bundled in Rust under the Apache License 2.0, Copyright 2026 Alibaba Cloud. See [NOTICE](NOTICE).
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer), whose paged-attention, split-KV, cascade state-merge and sampling designs inform mlxcel's serving kernels.
- [CCCL](https://github.com/NVIDIA/cccl) (Apache-2.0 with LLVM exceptions) and [CUTLASS](https://github.com/NVIDIA/cutlass) (BSD-3-Clause), whose headers the Linux CUDA archives and container image bundle for the runtime kernel JIT. See [NOTICE](NOTICE).
- [IREE](https://github.com/iree-org/iree) and [StableHLO](https://github.com/openxla/stablehlo), the runtime and graph format behind the alpha OpenXLA backend: mlxcel emits StableHLO, `iree-compile` lowers it, and the IREE runtime executes it under the opt-in `xla-iree` build. See [NOTICE](NOTICE).
