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

use clap::{Args, Parser, Subcommand};
use mlxcel::tokenizer::MlxcelTokenizer;
use std::ffi::OsStr;
use std::path::PathBuf;

mod commands;
use mlxcel::cli::batch_quant_args::BatchKvQuantArgs;
use mlxcel::cli::cache_args::CacheCompatArgs;
use mlxcel::cli::chat_compat_args::ChatCompatArgs;
use mlxcel::cli::context_args::ContextCompatArgs;
use mlxcel::cli::ggml_compat_args::GgmlCompatArgs;
use mlxcel::cli::multimodal_compat_args::MultimodalCompatArgs;
use mlxcel::cli::rope_args::RopeOverrideArgs;
use mlxcel::cli::slot_args::SlotCompatArgs;
use mlxcel::cli::spec_compat_args::SpecCompatArgs;
use mlxcel::cli::speculative_args::SpeculativeArgs;
use mlxcel::cli::turbo_args::TurboKvCacheArgs;
use mlxcel::cli::ui_compat_args::UiCompatArgs;
use mlxcel::downloader::DownloadArgs;
use mlxcel::lang_bias::LangBiasCliArgs;

/// mlxcel: High-performance model inference on Apple Silicon and CUDA GPUs
///
/// Runs generation, embedding, reranking, vision-language, and
/// vision-language-action workloads efficiently using the MLX framework.
#[derive(Parser, Debug)]
#[command(
    name = "mlxcel",
    styles = mlxcel::cli::style::HELP,
    author = "Lablup Inc.",
    version,
    // b10621's `--version` is a common option, so `mlxcel serve` must
    // answer it as `mlxcel-server` already does (#1448).
    propagate_version = true,
    about = "High-performance model inference on Apple Silicon and CUDA GPUs",
    long_about = None,
    after_help = mlxcel::cli::style::help_footer("\
Environment Variables:
  MLXCEL_DEVICE          Runtime device: \"gpu\" (default), \"metal\", \"cpu\"
  MLXCEL_WIRED_LIMIT     Apple Silicon wired memory limit
                           unset/\"max\", use MLX gpu_max_memory_size (default)
                           \"0\"/\"none\", disable the wired limit
                           \"96GB\", explicit limit (GB/G, MB/M, KB/K, or bytes)
  MLXCEL_MEMORY_LIMIT    Soft MLX allocator memory cap (fails fast on overflow)
                           unset/\"0\"/\"none\", let MLX use its backend default (default)
                           \"32GB\", explicit limit (GB/G, MB/M, KB/K, or bytes)
  MLX_MAX_OPS_PER_BUFFER MLX command-buffer op cap (decode dispatch-gap lever)
                           unset, auto-defaults to 1000 on pre-M5 Apple Silicon (M1-M4),
                             MLX default on M5+ and non-Apple (hardware-gated)
                           explicit value always wins (manual override / sweeps)
  MLXCEL_DECODE_MB_PER_BUFFER Metal command-buffer input budget, decode steps only
                           unset, 1000 on pre-M5 Apple Silicon (M1-M4), off elsewhere;
                             prefill keeps MLX's default to bound peak memory
                           \"0\"/\"off\", disable; a positive value replaces the default
                           ignored when MLX_MAX_MB_PER_BUFFER is set (pins both phases)
  MLX_CUDA_GRAPH_CACHE_SIZE CUDA graph-cache LRU capacity (CUDA only)
                           unset, auto-defaults to 2000 on CUDA builds (MLX default 400
                             aborts long-lived shape-diverse decode)
                           explicit value always wins
  MLX_CUDA_SDPA_CACHE_SIZE CUDA cuDNN SDPA plan-cache LRU capacity (CUDA only)
                           unset, auto-defaults to 2000 on CUDA builds (MLX default 256
                             aborts on prompt-length diversity)
                           explicit value always wins
  MLXCEL_SDPA_FALLBACK_MAX_QUERIES  CUDA only: masked SDPA calls with 2..=N query rows over a
                           longer key sequence (a speculative verify block) bypass cuDNN
                           and take MLX's ops fallback, so no cuDNN plan is rebuilt per
                           round. Default 32; 0 restores upstream dispatch.

Model and Runtime Support:
  `mlxcel arch` lists the supported model-architecture catalog.
  Checkpoint-specific capabilities and limitations:
    https://github.com/lablup/mlxcel/blob/main/docs/supported-models.md
  Distributed setup and current constraints:
    https://github.com/lablup/mlxcel/blob/main/docs/distributed.md

For more information, visit: https://github.com/lablup/mlxcel")
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run a model: interactive chat, or one-shot generation with `-p`.
    ///
    /// Pass a HuggingFace `owner/name` repo-id or a local model directory
    /// (auto-downloaded and resolved exactly like `mlxcel generate -m`):
    ///
    ///     mlxcel run mlx-community/Qwen3-4B-4bit            # interactive chat
    ///     mlxcel run mlx-community/Qwen3-4B-4bit -p "Hi"    # one-shot, then exit
    ///     mlxcel run Qwen3-4B-4bit                          # bare name -> mlx-community/Qwen3-4B-4bit
    ///     mlxcel run                                        # default model, interactive
    ///
    /// A bare name without a slash (e.g. `Qwen3-4B-4bit`) is resolved as
    /// `mlx-community/<name>`; override the org with `MLXCEL_DEFAULT_ORG`.
    ///
    /// With no `-p/--prompt`, `run` drops into the interactive multi-turn chat
    /// REPL. With `-p`, it produces a single completion and exits, identical
    /// to the equivalent `mlxcel generate` invocation. With no model argument,
    /// it falls back to the default model
    /// `mlx-community/gemma-4-e2b-it-4bit`.
    #[command(verbatim_doc_comment)]
    Run(commands::RunArgs),

    /// Generate text from a prompt and print the completion.
    ///
    /// With `-p/--prompt`, produces a single completion and exits, the
    /// same behavior `mlxcel run -p` gives. Without `-p`, it drops into
    /// the same interactive multi-turn chat REPL `mlxcel run` opens.
    ///
    /// Examples:
    ///
    ///     mlxcel generate -m models/llama-3.2-1b-instruct-4bit -p "Hello"
    ///     mlxcel generate -m mlx-community/Qwen3-4B-4bit -p "Write a haiku" -n 128 --temp 0.7
    #[command(verbatim_doc_comment, visible_alias = "gen")]
    Generate(GenerateArgs),

    /// Start an OpenAI/llama-server compatible HTTP server.
    ///
    /// Serves the OpenAI-compatible chat, completions, embeddings, and
    /// rerank endpoints (family-dependent) and accepts the same CLI flags
    /// and `LLAMA_ARG_*` environment variables as `llama-server`, so
    /// existing deployment scripts keep working. See below for multi-node
    /// distributed setup and model-store resolution details.
    ///
    /// Examples:
    ///
    ///     mlxcel serve -m models/llama-3.2-1b-instruct-4bit
    ///     mlxcel serve -m models/llama-3.2-1b-instruct-4bit --host 0.0.0.0 --port 8080
    #[command(verbatim_doc_comment)]
    Serve(ServeArgs),

    /// List downloaded models in the local store.
    ///
    /// Enumerates models downloaded into the global store (or
    /// `--models-dir`), mirroring `ollama list`. The default table shows
    /// NAME / SIZE / MODIFIED; the supported model-architecture catalog
    /// lives under the separate `mlxcel arch` verb.
    ///
    /// Examples:
    ///
    ///     mlxcel list
    ///     mlxcel list -v
    ///     mlxcel list --json
    ///     mlxcel list --sort modified
    #[command(verbatim_doc_comment, visible_alias = "ls")]
    List(ListArgs),

    /// List supported model architectures.
    ///
    /// Reports the model-architecture catalog this build actually knows
    /// how to load: the authoritative answer to "is this checkpoint
    /// supported?" for the current binary.
    ///
    /// Examples:
    ///
    ///     mlxcel arch
    ///     mlxcel arch --json
    #[command(verbatim_doc_comment, visible_alias = "supported")]
    Arch(ArchArgs),

    /// Print a pre-load memory budget for a model without running generation.
    ///
    /// Reports the byte breakdown for weights / KV cache / runtime
    /// activation headroom and compares against available unified
    /// memory. Use this before launching `mlxcel generate` or `mlxcel
    /// serve` to decide whether a model + context length will fit.
    ///
    /// Examples:
    ///
    ///     mlxcel inspect -m models/llama-3.2-1b-instruct-4bit
    ///     mlxcel inspect -m models/llama-3.2-1b-instruct-4bit --max-tokens 32768
    ///     mlxcel inspect -m models/llama-3.2-1b-instruct-4bit --cache-type-k int8 --cache-type-v int8
    #[command(verbatim_doc_comment)]
    Inspect(InspectArgs),

    /// Download a HuggingFace model repository snapshot.
    ///
    /// Fetches an `owner/name` repo-id into the global mlxcel store (or a
    /// custom destination via `--local-dir`/`--models-dir`), reusing an
    /// existing HuggingFace cache copy when one is already present instead
    /// of re-fetching it. See the Examples section below for revision,
    /// token, and file-filtering invocations.
    #[command(verbatim_doc_comment)]
    Download(DownloadArgs),

    /// Detect objects or document regions in an image.
    ///
    /// Loads an RT-DETRv2, PP-DocLayoutV3, YOLO11, or RF-DETR checkpoint and
    /// prints bounding boxes (`l, t, r, b`), class labels, and confidences in
    /// original-image pixel coordinates. PP-DocLayoutV3 detections also carry
    /// the model's global reading order. RF-DETR Seg Small can also write one
    /// instance-mask PNG per detection with `--masks-dir`. YOLO11 accepts
    /// `--size` (longest-side resize) and `--iou` (NMS IoU). Detection models
    /// output boxes and masks rather than a token stream, so this is separate
    /// from `generate`.
    ///
    /// Examples:
    ///
    ///     mlxcel detect -m models/PP-DocLayoutV3 -i page.png --format json
    ///     mlxcel detect -m models/rt-detr-v2 -i img.jpg --threshold 0.5 --format json
    ///     mlxcel detect -m axiom-of-choice/OmniParser-v2-icon-detect -i ui.png --size 1280 --format json
    ///     mlxcel detect -m models/rf-detr-seg-small -i img.jpg --masks-dir masks --format json
    #[command(verbatim_doc_comment)]
    Detect(DetectArgs),

    /// Predict dense maps or keypoints from an image or video.
    ///
    /// Writes f32 tensors to `result.safetensors`, run metadata to
    /// `meta.json`, optional `keypoints.json`, and PNG map previews.
    ///
    /// Examples:
    ///
    ///     mlxcel predict -m models/video-depth --video clip.mp4 -o depth
    ///     mlxcel predict -m models/sapiens2-pose --image person.jpg -o pose
    #[command(verbatim_doc_comment)]
    Predict(PredictArgs),

    /// Generate or edit an image with a Diffusers-style checkpoint.
    ///
    /// Runs text-to-image generation (`--task generate`, the default) or
    /// reference-image editing (`--task edit`, one or more `--image`) and
    /// writes PNG files. Image models produce pixels rather than tokens, so
    /// this is a separate surface from `generate`. The seed is printed so a
    /// run can be reproduced; with `-n` greater than one, image `i` uses seed
    /// `seed + i` and is written as `<output>-01.png`, `<output>-02.png`, and
    /// so on. Serve the same models over HTTP with `mlxcel-server --image-model`.
    ///
    /// Examples:
    ///
    ///     mlxcel generate-image -m models/flux2-klein -p "a watercolor fox"
    ///     mlxcel generate-image -m models/flux2-klein -p "a fox" --size 768x512 --seed 7 -n 2 -o fox.png
    ///     mlxcel generate-image -m models/flux2-klein --task edit --image fox.png -p "make it night"
    #[command(verbatim_doc_comment)]
    GenerateImage(GenerateImageArgs),

    /// Generate a song with a music checkpoint and write a WAV file.
    ///
    /// The model writes a plan and a score, then the music. Give lyrics for a
    /// song with vocals; without them it is an instrumental. The seed is
    /// printed so a run can be repeated. Serve the same models over HTTP with
    /// `mlxcel-server --music-model`. See docs/music-generation.md.
    ///
    /// Examples:
    ///
    ///     mlxcel generate-music -m models/ACE-Music-V1-Flash-8bit -p "slow piano waltz" --duration 60
    ///     mlxcel generate-music -m models/ACE-Music-V1-Flash-8bit -p "folk ballad" --lyrics-file song.txt --language en --seed 7 -o song.wav
    #[command(verbatim_doc_comment)]
    GenerateMusic(commands::GenerateMusicArgs),

    /// Embed texts (or images) with an embedding checkpoint and print the vectors.
    ///
    /// Loads a checkpoint the way `/v1/embeddings` does (pooling from
    /// `1_Pooling/config.json`, L2 normalization, right-padded batching) and
    /// prints one vector per input, plus the cosine-similarity matrix when
    /// two or more inputs are given. This is the offline validation tool for
    /// every embedding family. `--pooling` and `--embd-normalize` override the
    /// two defaults with the same values the server's flags take, so a
    /// configuration can be reproduced here before it is deployed.
    ///
    /// Examples:
    ///
    ///     mlxcel embed -m sentence-transformers/all-MiniLM-L6-v2 -p "The weather is lovely" -p "It is sunny"
    ///     mlxcel embed -m models/qwen3-embedding-0.6b -p "query" --instruction "Retrieve passages" --dimensions 256 --json
    #[command(verbatim_doc_comment)]
    Embed(commands::EmbedArgs),

    /// Score query/document relevance with a reranker checkpoint.
    ///
    /// Loads a checkpoint the way `/v1/rerank` does (pair tokenization for a
    /// cross-encoder, the yes/no prompt for a generative reranker) and prints
    /// one relevance score per document plus the ranking. This is the offline
    /// validation tool for every reranker family.
    ///
    /// Examples:
    ///
    ///     mlxcel rerank -m BAAI/bge-reranker-v2-m3 -q "what is panda?" -d "hi" -d "The giant panda is a bear species endemic to China."
    ///     mlxcel rerank -m mlx-community/Qwen3-Reranker-0.6B-4bit -q "What is the capital of China?" -d "The capital of China is Beijing." -d "Berlin is in Germany."
    ///     mlxcel rerank -m Qwen/Qwen3-VL-Reranker-2B -q "a chart of quarterly revenue" --image chart.png --image cat.jpg
    #[command(verbatim_doc_comment)]
    Rerank(commands::RerankArgs),

    /// Answer typed questions with a decision checkpoint.
    ///
    /// Loads a decision model the way `--decision-model` does and answers
    /// named `choice`, `score`, `bool` and `multi_label` questions about a
    /// state (text) and optional media with calibrated probabilities. Prints
    /// the `POST /v1/decisions` response JSON. Questions are checked before
    /// the model loads. See docs/decisions.md.
    ///
    /// Examples:
    ///
    ///     mlxcel decide -m <decision checkpoint> --state "My invoice was charged twice" --questions '{"topic": {"type": "choice", "instructions": "Route the ticket", "criteria": ["billing", "technical", "sales"]}}'
    ///     mlxcel decide -m <decision checkpoint> --image screenshot.png --questions-file questions.json
    #[command(verbatim_doc_comment)]
    Decide(commands::DecideArgs),

    /// Tag and redact entities with a token-classification checkpoint.
    ///
    /// Runs a fixed-label BIO / BIOES token classifier (BERT / XLM-RoBERTa
    /// `ForTokenClassification`, e.g. Rampart, or OpenAI Privacy Filter) over
    /// the text in context-sized windows and prints the detected spans with
    /// character offsets plus a redacted copy, as `python -m
    /// mlx_vlm.token_classification` and `mlx_vlm.privacy_filter` do.
    ///
    /// Examples:
    ///
    ///     mlxcel tag -m nativ-community/rampart-mlx-fp16 --keep CITY,STATE,ZIP_CODE "I'm Sarah Connor, 1984 Cyberdyne Ave, Los Angeles CA 90012, sarah@sky.net"
    ///     mlxcel tag -m nativ-community/rampart-mlx-4bit --replacement "[REDACTED]" "Call Maria Garcia on 617-555-0142."
    ///     mlxcel tag -m mlx-community/openai-privacy-filter-bf16 "Alice Smith can be reached at alice@example.com."
    ///     mlxcel tag -m mlx-community/openai-privacy-filter-8bit --argmax --keep private_email "Alice Smith can be reached at alice@example.com."
    #[command(verbatim_doc_comment)]
    Tag(commands::TagArgs),

    /// Extract spans for labels chosen per request, or classify the text.
    ///
    /// For span-extraction checkpoints (GLiNER2.5, e.g.
    /// `fastino/gliner2.5-small-v1`) that take their labels with every
    /// request, as `mlx_vlm.models.gliner2_5` does. A token-classification
    /// checkpoint is refused with a pointer to `mlxcel tag`.
    ///
    /// Examples:
    ///
    ///     mlxcel extract -m fastino/gliner2.5-small-v1 --labels company,person,location --include-confidence --include-spans "Apple hired Sam in New York."
    ///     mlxcel extract -m fastino/gliner2.5-small-v1 --labels-json '{"person": "a human name"}' "Ada Lovelace worked with Charles Babbage."
    ///     mlxcel extract -m fastino/gliner2.5-small-v1 --classify '{"sentiment": ["positive", "neutral", "negative"]}' "The launch was excellent."
    #[command(verbatim_doc_comment)]
    Extract(commands::ExtractArgs),

    /// Remove a downloaded model from the global store.
    ///
    /// Deletes `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/models/<owner>/<name>`
    /// for the given repo-id and frees the space. Prompts for confirmation
    /// unless `--yes` is passed. Models that exist only in the read-only
    /// HuggingFace cache are reported but never deleted (mlxcel does not manage
    /// the HuggingFace cache).
    ///
    /// Examples:
    ///
    ///     mlxcel rm mlx-community/Qwen3-4B-4bit
    ///     mlxcel rm mlx-community/Qwen3-4B-4bit --yes
    #[command(verbatim_doc_comment)]
    Rm(RmArgs),

    /// Profile kernel launch configurations and cache the winners.
    ///
    /// Times each candidate launch shape for the tunable ops on this machine
    /// and writes the min-latency choice to
    /// `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/autotune`. Nothing consumes
    /// those entries until you also set `MLXCEL_AUTOTUNE`, so tuning is safe to
    /// run on a production host.
    ///
    /// Examples:
    ///
    ///     mlxcel tune                                        # every op the backend supports
    ///     mlxcel tune --op paged-decode-splits               # one op
    ///     mlxcel tune -m models/llama-3.2-1b-instruct-4bit   # head geometry from a checkpoint
    ///     mlxcel tune --dry-run                              # print the matrix, profile nothing
    ///     mlxcel tune --precision --dry-run -m models/gpt-oss-20b-mxfp4-q4  # plan an FP4 precision search
    ///
    /// Then run with `MLXCEL_AUTOTUNE=cache` to consume the tuned tactics, or
    /// `MLXCEL_AUTOTUNE=1` to additionally tune unseen shapes on first use.
    #[command(verbatim_doc_comment)]
    Tune(commands::TuneArgs),

    /// Split the GLM-4.7-Flash MTP block into a standalone drafter directory.
    ///
    /// Reads the raw `zai-org/GLM-4.7-Flash` checkpoint (the community 4-bit
    /// conversions drop the `model.layers.47.*` next-token-prediction
    /// tensors) and writes a `glm4_moe_lite_mtp` directory that
    /// `mlxcel generate --draft-model` and `mlxcel-server --model-draft`
    /// pair with any `glm4_moe_lite` target of the same geometry:
    ///
    ///     mlxcel split-mtp -m models/glm-4.7-flash-bf16 -o models/glm-4.7-flash-mtp-4bit --q-bits 4
    ///     mlxcel generate -m models/glm-4.7-flash-4bit --draft-model models/glm-4.7-flash-mtp-4bit -p "Hi"
    #[cfg(feature = "surgery")]
    #[command(name = "split-mtp", verbatim_doc_comment)]
    SplitMtp(commands::SplitMtpArgs),

    /// Build a Qwen3.8-Flash-Next model view whose n-gram table is read from
    /// disk instead of kept resident: hard links for the non-table shards plus
    /// a `ple-store.json` manifest and, by default, a `ple-q4.rows` file.
    ///
    ///     mlxcel prepare-external-ple -m models/qwen3.8-flash -o models/qwen3.8-flash-external-ple
    ///     MLXCEL_PLE_IO=direct mlxcel generate -m models/qwen3.8-flash-external-ple -p "Hi"
    #[command(name = "prepare-external-ple", verbatim_doc_comment)]
    PrepareExternalPle(commands::PrepareExternalPleArgs),

    /// Write a contiguous copy of a Qwen3.8-Flash-Next checkpoint's routed
    /// experts for SSD expert streaming, so one read fetches a whole expert.
    ///
    ///     mlxcel prepare-expert-stream -m models/qwen3.8-flash
    #[command(name = "prepare-expert-stream", verbatim_doc_comment)]
    PrepareExpertStream(commands::PrepareExpertStreamArgs),
}

/// Arguments for `mlxcel list`.
///
/// `list` enumerates the models you have downloaded into the global store,
/// mirroring `ollama list`. The default table shows NAME / SIZE / MODIFIED;
/// `-v/--verbose` restores the absolute PATH column. `--json` and `-q/--quiet`
/// give machine-readable and pipe-friendly output. The supported
/// model-architecture catalog lives under the separate `mlxcel arch` verb.
#[derive(Args, Debug)]
pub(crate) struct ListArgs {
    /// Model-store root to list instead of the default location.
    ///
    /// Lists snapshots directly under `<PATH>/<owner>/<name>` (no extra
    /// `models/` subdir). Overrides the `MLXCEL_MODELS_DIR` environment
    /// variable.
    #[arg(long, value_name = "PATH")]
    pub(crate) models_dir: Option<PathBuf>,

    /// Emit a JSON array of `{repo_id, size_bytes, path, modified}` (modified is
    /// Unix epoch seconds, or null). Disables the table, header, and styling.
    ///
    /// Mutually exclusive with `--quiet` and `--verbose`.
    #[arg(long, conflicts_with_all = ["quiet", "verbose"])]
    pub(crate) json: bool,

    /// Print only repo-ids, one per line, no header or columns, so the output
    /// pipes cleanly (e.g. `mlxcel list -q | xargs -n1 mlxcel rm`).
    ///
    /// Mutually exclusive with `--json` and `--verbose`.
    #[arg(short, long, conflicts_with = "verbose")]
    pub(crate) quiet: bool,

    /// Append the absolute on-disk PATH column back to the default table.
    #[arg(short, long)]
    pub(crate) verbose: bool,

    /// Sort order: `name` (repo-id, default), `size` (largest first), or
    /// `modified` (most-recent first; unknown mtimes last). Applies to the
    /// table and `--json` alike.
    #[arg(long, value_enum, default_value_t = commands::models::SortKey::Name)]
    pub(crate) sort: commands::models::SortKey,
}

/// Arguments for `mlxcel arch`.
#[derive(Args, Debug)]
pub(crate) struct ArchArgs {
    /// Emit the machine-readable recipes registry schema as JSON.
    #[arg(long)]
    pub(crate) json: bool,
}

/// Arguments for `mlxcel rm`.
#[derive(Args, Debug)]
pub(crate) struct RmArgs {
    /// HuggingFace repository id to remove, e.g. `mlx-community/Qwen3-4B-4bit`.
    #[arg(value_name = "REPO_ID")]
    pub(crate) repo_id: String,

    /// Model-store root to remove from instead of the default location.
    ///
    /// Removes the snapshot at `<PATH>/<owner>/<name>` (no extra `models/`
    /// subdir). Overrides the `MLXCEL_MODELS_DIR` environment variable. The
    /// path is used verbatim as the store root: deletion only ever touches
    /// `<PATH>/<owner>/<name>`, so point it at a real model store.
    #[arg(long, value_name = "PATH")]
    pub(crate) models_dir: Option<PathBuf>,

    /// Skip the interactive confirmation prompt.
    #[arg(long, short = 'y', default_value_t = false)]
    pub(crate) yes: bool,

    /// Repository revision used only to locate an HF-cache snapshot when the
    /// model is not in the mlxcel store (defaults to `main`). The mlxcel store
    /// itself is not revision-namespaced.
    #[arg(long, value_name = "REV")]
    pub(crate) revision: Option<String>,
}

/// Prompt-lookup (n-gram) speculative decoding options
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Prompt Lookup Options")]
pub(crate) struct PromptLookupOptions {
    /// Speculate with prompt lookup: propose the tokens that followed an
    /// earlier occurrence of the sequence's last few tokens, and verify them
    /// in one target forward. No draft model is needed. Pays off on replies
    /// that copy the prompt (edits, rewrites, reformatting); on other replies
    /// proposals are shortened or paused so decoding stays near plain speed.
    /// Text-only, attention-cache models.
    #[arg(long, conflicts_with = "draft_model")]
    pub(crate) prompt_lookup: bool,

    /// Longest suffix n-gram matched against the context
    #[arg(
        long,
        requires = "prompt_lookup",
        default_value_t = mlxcel::PromptLookupConfig::default().ngram_max,
        value_name = "N"
    )]
    pub(crate) prompt_lookup_ngram_max: usize,

    /// Shortest suffix n-gram matched against the context
    #[arg(
        long,
        requires = "prompt_lookup",
        default_value_t = mlxcel::PromptLookupConfig::default().ngram_min,
        value_name = "N"
    )]
    pub(crate) prompt_lookup_ngram_min: usize,

    /// Maximum tokens proposed per round (the verify block is one wider)
    #[arg(
        long,
        requires = "prompt_lookup",
        default_value_t = mlxcel::PromptLookupConfig::default().max_draft,
        value_name = "N"
    )]
    pub(crate) prompt_lookup_max_draft: usize,

    /// Propose up to the maximum every round, instead of shortening or pausing
    /// proposals while they stop landing (for A/B measurement)
    #[arg(long, requires = "prompt_lookup")]
    pub(crate) prompt_lookup_no_adaptive: bool,

    /// How proposals are shortened and resumed: `gated` (narrow or full
    /// blocks, resume only after a looked-up proposal comes true unverified;
    /// tuned on CUDA), `graded` (block follows recent acceptance, probe again
    /// after a short pause; tuned on Apple Silicon), or `auto` (`gated` on
    /// CUDA builds, `graded` otherwise)
    #[arg(
        long,
        value_enum,
        requires = "prompt_lookup",
        default_value_t = PromptLookupPolicyArg::Auto,
        value_name = "POLICY"
    )]
    pub(crate) prompt_lookup_policy: PromptLookupPolicyArg,
}

/// `--prompt-lookup-policy` values; see [`mlxcel::DraftPolicy`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum PromptLookupPolicyArg {
    /// The build's default: `gated` on CUDA, `graded` elsewhere.
    #[default]
    Auto,
    /// Block follows recent acceptance; probe again after a short pause.
    Graded,
    /// Narrow or full blocks; resume only after an unverified proposal came
    /// true.
    Gated,
}

impl PromptLookupPolicyArg {
    fn resolve(self) -> mlxcel::DraftPolicy {
        match self {
            Self::Auto => mlxcel::DraftPolicy::default_for_backend(),
            Self::Graded => mlxcel::DraftPolicy::Graded,
            Self::Gated => mlxcel::DraftPolicy::Gated,
        }
    }
}

/// `--speech-mode` values for LFM3-Audio's `--output-audio` slot loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum SpeechModeArg {
    /// Infer the mode from the prompt; the model may open speech itself.
    #[default]
    Auto,
    /// Start with a speech block (`<|audio_start|>`).
    Audio,
    /// Alternate six text slots and twelve speech frames (`<|mixed_start|>`).
    Interleaved,
    /// Text only; rejects `--output-audio`.
    Text,
}

impl Default for PromptLookupOptions {
    fn default() -> Self {
        let config = mlxcel::PromptLookupConfig::default();
        Self {
            prompt_lookup: false,
            prompt_lookup_ngram_max: config.ngram_max,
            prompt_lookup_ngram_min: config.ngram_min,
            prompt_lookup_max_draft: config.max_draft,
            prompt_lookup_no_adaptive: !config.adaptive,
            prompt_lookup_policy: PromptLookupPolicyArg::Auto,
        }
    }
}

impl PromptLookupOptions {
    pub(crate) fn config(&self) -> mlxcel::PromptLookupConfig {
        mlxcel::PromptLookupConfig {
            ngram_max: self.prompt_lookup_ngram_max,
            ngram_min: self.prompt_lookup_ngram_min,
            max_draft: self.prompt_lookup_max_draft,
            adaptive: !self.prompt_lookup_no_adaptive,
            policy: self.prompt_lookup_policy.resolve(),
            ..mlxcel::PromptLookupConfig::default()
        }
    }
}

#[derive(Args, Debug)]
pub(crate) struct GenerateArgs {
    #[command(flatten)]
    pub(crate) model: ModelOptions,

    #[command(flatten)]
    pub(crate) generation: GenerationOptions,

    #[command(flatten)]
    pub(crate) sampling: SamplingOptions,

    #[command(flatten)]
    pub(crate) pipeline_parallel: PipelineParallelOptions,

    #[command(flatten)]
    pub(crate) tensor_parallel: TensorParallelOptions,

    #[command(flatten)]
    pub(crate) lang_bias: LangBiasCliArgs,

    /// Speculative-decoding flag group (`--draft-kind`, `--draft-block-size`).
    /// The `--draft-model` flag stays on [`ModelOptions`] above to keep its
    /// existing scope and to preserve
    /// the llama-server-compat naming on `mlxcel-server`. See
    /// [`SpeculativeArgs`] for the rationale.
    #[command(flatten)]
    pub(crate) speculative: SpeculativeArgs,

    #[command(flatten)]
    pub(crate) prompt_lookup: PromptLookupOptions,

    // Axis A weight-load surgery configuration.
    // The closed-repo references stay in this non-doc comment so the
    // user-facing `--help` block does not advertise tracker URLs (see
    // `tests/cli_help_consistency.rs::FORBIDDEN_SUBSTRINGS`).
    /// Apply weight-load surgery configuration from a YAML file.
    ///
    /// Path to a YAML configuration file describing structural
    /// fine-tuning operations (scale / add / prune / replace /
    /// interpolate). When omitted, model loading is bit-exact identical
    /// to the pre-surgery baseline, no extra work, no observable
    /// difference in generated tokens for any seed.
    ///
    /// Example:
    ///
    ///     mlxcel generate -m models/foo --surgery surgery.yaml -p "Hello"
    ///
    /// The supported surgery operations are summarised in the project README.
    #[cfg(feature = "surgery")]
    #[arg(long = "surgery", value_name = "FILE", env = "MLXCEL_SURGERY")]
    pub(crate) surgery: Option<PathBuf>,
}

/// Model loading options
#[derive(Args, Debug)]
#[command(next_help_heading = "Model Options")]
pub(crate) struct ModelOptions {
    /// Path to a local model directory, or a HuggingFace `owner/name`
    /// repo-id to auto-download.
    ///
    /// An existing local path is used as-is. Otherwise an `owner/name`
    /// repo-id (e.g. `mlx-community/Qwen3-4B-4bit`) is resolved from a
    /// legacy `./models/<name>` directory, the HuggingFace cache, or the
    /// mlxcel store, and downloaded into the mlxcel store on a miss so it
    /// runs from any directory. A bare name without a slash (e.g.
    /// `Qwen3-4B-4bit`) is resolved as `mlx-community/<name>`; override
    /// the org with the `MLXCEL_DEFAULT_ORG` environment variable.
    #[arg(short, long, value_name = "PATH_OR_REPO_ID")]
    pub(crate) model: PathBuf,

    /// Model-store root for resolving / downloading an `owner/name` repo-id.
    ///
    /// Sets the directory that directly holds snapshots, so a repo-id resolves
    /// to / downloads at `<PATH>/<owner>/<name>` (no extra `models/` subdir).
    /// Overrides the `MLXCEL_MODELS_DIR` environment variable. No effect when
    /// the model argument is already an existing local path.
    #[arg(long, value_name = "PATH")]
    pub(crate) models_dir: Option<PathBuf>,

    /// Repository revision (branch, tag, or commit hash). Defaults to `main`.
    ///
    /// Resolves the HuggingFace cache snapshot for that revision, and fetches
    /// that revision on a miss. The mlxcel store is not revision-namespaced, so
    /// a repo already present there is not reused for a revision-qualified
    /// request and the request is refused rather than answered with an unknown
    /// revision; use `--models-dir` to give each revision its own root. Not
    /// valid when the model argument is an existing local path.
    #[arg(long, value_name = "REV")]
    pub(crate) revision: Option<String>,

    /// Path to LoRA adapter directory (optional)
    #[arg(long, value_name = "PATH")]
    pub(crate) adapter: Option<PathBuf>,

    /// Speculative drafter checkpoint (optional), a path or an `owner/name`
    /// repo id resolved like `-m`. Takes an MTP or DFlash drafter
    /// (`--draft-kind mtp`, `--draft-kind dflash`, or auto-detected), or an
    /// ordinary smaller checkpoint that shares the target's tokenizer
    /// (`--draft-kind full-model`, auto-detected for any other model directory),
    /// which drafts from its own KV caches on the engine's token-only loop.
    /// A target checkpoint that keeps its own MTP head (Inkling, a Nemotron 3.5
    /// Super VL `nemotron_h_omni` checkpoint, or a
    /// Qwen3.8-Flash-Next `qwen4_exp` or Qwen4-35B-A3B `qwen4_moe` checkpoint
    /// with `mtp.*` tensors) is passed again here, as the same directory as
    /// `-m`.
    /// `--prompt-lookup` needs no checkpoint.
    #[arg(long, value_name = "PATH")]
    pub(crate) draft_model: Option<PathBuf>,
}

/// Text generation options
#[derive(Args, Debug)]
#[command(next_help_heading = "Generation Options")]
pub(crate) struct GenerationOptions {
    /// The prompt to generate text from.
    ///
    /// When omitted, `mlxcel generate` drops into an interactive multi-turn
    /// chat REPL (streaming output, `/bye` / `/clear` / `/?` slash commands,
    /// and `"""` multiline blocks) instead of running a single completion.
    #[arg(short, long, value_name = "TEXT")]
    pub(crate) prompt: Option<String>,

    /// Image file paths for vision-language models (VLM)
    #[arg(long, value_name = "PATH", num_args = 1..)]
    pub(crate) image: Vec<PathBuf>,

    /// Soft-token budget per `--image` (Gemma 4 only).
    ///
    /// Controls how much detail the vision tower keeps: the image is resized to
    /// fit this many soft tokens, so a larger budget means a denser patch grid
    /// and a longer prompt. Must be one of 70, 140, 280, 560, or 1120. When
    /// omitted, the budget configured in the checkpoint's
    /// `processor_config.json` is used (280 for the shipped Gemma 4
    /// checkpoints). Ignored by every other model family.
    #[arg(long, value_name = "N", value_parser = parse_image_soft_tokens)]
    pub(crate) image_soft_tokens: Option<usize>,

    /// Layout detections for region-wise OCR (Falcon-OCR only).
    ///
    /// Path to a JSON file of already-detected page regions. Each region is
    /// cropped from `--image`, OCRed with the instruction its layout class maps
    /// to, and printed in the order the file lists it, so supply the detections
    /// in reading order. Boxes mostly contained in a larger box are dropped, and
    /// classes that carry no text (`picture`, `chart`, `figure`, `seal`) are
    /// skipped. `-p/--prompt` is not used on this path: every region's prompt
    /// comes from its class.
    ///
    /// PP-DocLayoutV3 detections can be produced by `mlxcel detect --format
    /// json`. The accepted shape is:
    ///
    ///     {"detections": [{"label": "title", "confidence": 0.95,
    ///                      "box": {"l": 60, "t": 55, "r": 940, "b": 140}}]}
    ///
    /// A bare top-level array works too, as does the `{"category": ...,
    /// "bbox": [l, t, r, b], "score": ...}` spelling that mlx-vlm's
    /// `falcon_ocr/layout.py` emits.
    #[arg(long, value_name = "PATH")]
    pub(crate) layout_detections: Option<PathBuf>,

    /// Write the IndicOCR page result as JSON.
    ///
    /// The document is `{image, width, height, blocks: [{order, label, type,
    /// bbox_xyxy, conf, text}]}`, where `order` is zero-based reading order and
    /// `bbox_xyxy` is in page pixels. Markdown still goes to stdout.
    #[arg(long, value_name = "PATH")]
    pub(crate) output_json: Option<PathBuf>,

    /// Table transcription format for IndicOCR (`html` or `markdown`).
    #[arg(long, value_name = "FORMAT", default_value = "html")]
    pub(crate) table_format: String,

    /// Audio file path for audio-language models (e.g. Gemma4 with audio).
    /// May be combined with `--video` on `gemma4_unified` checkpoints, which
    /// merge video frames and audio into one prompt; other families reject
    /// that combination. Nemotron VoiceChat checkpoints require it: the WAV
    /// is the user's side of the duplex timeline and `-p` is the system prompt.
    #[arg(long, value_name = "PATH")]
    pub(crate) audio: Option<PathBuf>,

    /// Video file paths. Families with a native video path (Gemma 4,
    /// GLM-5 Next, Inkling, Kimi-VL, Muse Glimmer, Qwen-VL) consume the clip through their
    /// own temporal processor; every other VLM with a vision tower decodes the clip and
    /// sends the sampled frames as ordered images (see `--video-max-frames`).
    /// Pass the flag multiple times for multiple videos: `--video clip1.mp4
    /// --video clip2.mp4`. Frame extraction requires `ffmpeg` on PATH.
    /// `gemma4_unified` also accepts `--video` together with `--audio` in the
    /// same prompt.
    #[arg(long, value_name = "PATH", num_args = 1..)]
    pub(crate) video: Vec<PathBuf>,

    /// Target sampling FPS for `--video` decoding. Frames are
    /// uniformly resampled to this rate before being fed to the
    /// vision tower. Defaults to 2.0.
    #[arg(long, value_name = "FLOAT", default_value_t = 2.0)]
    pub(crate) fps: f64,

    /// Maximum frames kept when `--video` is served as ordered still images,
    /// because the loaded checkpoint has no native video path.
    ///
    /// The clip is decoded at `--fps`, then evenly subsampled to this many
    /// frames, always keeping the first and the last. Ignored by families with
    /// a native video path. Values below 2 are raised to 2.
    #[arg(
        long = "video-max-frames",
        env = "MLXCEL_VIDEO_MAX_FRAMES",
        value_name = "N",
        default_value_t = mlxcel::multimodal::video::DEFAULT_FALLBACK_MAX_FRAMES
    )]
    pub(crate) video_max_frames: usize,

    /// Exact number of frames to sample from a `--video` clip, overriding
    /// `--fps` sampling.
    ///
    /// Read by the ordered-image fallback and by the native-video decode, so
    /// the frames handed to the model are the requested count whenever the
    /// checkpoint can take them. Two limits still apply: on the fallback the
    /// count is capped by `--video-max-frames`, and the Gemma 4 VLM processor
    /// samples at most its own 32-frame cap regardless (a larger request is
    /// clamped and logged with a warning). Inkling pairs adjacent frames, so it
    /// ignores this flag. Also reads `MLXCEL_VIDEO_NUM_FRAMES`.
    // See #2399.
    #[arg(
        long = "video-num-frames",
        env = "MLXCEL_VIDEO_NUM_FRAMES",
        value_name = "N"
    )]
    pub(crate) video_num_frames: Option<usize>,

    /// Lower bound on the number of frames sampled from a `--video` clip.
    ///
    /// Applied before the `--video-max-frames` cap on the fallback and before
    /// each native-video family's own sampling. `--video-num-frames` wins when
    /// both are set, and Inkling ignores both. Also reads
    /// `MLXCEL_VIDEO_MIN_FRAMES`.
    // See #2399.
    #[arg(
        long = "video-min-frames",
        env = "MLXCEL_VIDEO_MIN_FRAMES",
        value_name = "N"
    )]
    pub(crate) video_min_frames: Option<usize>,

    /// Write synthesized speech for the generated answer to this WAV path
    /// (mono PCM16). Qwen3-Omni: 24 kHz, the talker + code2wav speech stack
    /// is loaded lazily after text generation completes, text-only prompts
    /// for now (no --image / --audio / --video). LFM3-Audio: 24 kHz, the text
    /// and speech slots are generated in one interleaved loop.
    /// Nemotron VoiceChat: 22.05 kHz assistant speech for the whole `--audio`
    /// timeline.
    #[arg(long, value_name = "PATH")]
    pub(crate) output_audio: Option<PathBuf>,

    /// System message prepended to the chat template turn. Overrides the
    /// family default; with LFM3-Audio and `--audio` the default is an
    /// `Perform ASR in English.` transcription instruction.
    #[arg(long = "system-prompt", alias = "sys", value_name = "TEXT")]
    pub(crate) system_prompt: Option<String>,

    /// LFM3-Audio `--output-audio` slot mode: let the model open speech itself
    /// (`auto`), force speech first (`audio`), force the 6-text/12-frame
    /// alternation (`interleaved`), or reject `--output-audio` (`text`).
    #[arg(
        long = "speech-mode",
        value_enum,
        default_value_t = SpeechModeArg::Auto,
        value_name = "MODE"
    )]
    pub(crate) speech_mode: SpeechModeArg,

    /// Seconds of silence appended to the `--audio` input so a Nemotron
    /// VoiceChat model can finish answering after the user stops speaking.
    /// Ignored by every other family.
    #[arg(long, value_name = "SECONDS", default_value_t = 3.0)]
    pub(crate) extra_decoding_seconds: f32,

    /// Nemotron VoiceChat: drive the cache-aware online session in 80 ms
    /// frames instead of the offline timeline, printing text and transcript
    /// deltas as each frame produces them. Combine with `--profile` for the
    /// per-stage latency summary.
    #[arg(long, default_value_t = false)]
    pub(crate) stream: bool,

    /// Nemotron VoiceChat `--stream`: stop with an error once the session
    /// has consumed this many seconds of audio.
    #[arg(long, value_name = "SECONDS")]
    pub(crate) max_streaming_seconds: Option<f32>,

    /// Speaker voice for `--output-audio` (Qwen3-Omni talker; the released
    /// checkpoints ship ethan, chelsie, and aiden).
    #[arg(long, value_name = "NAME", default_value = "ethan")]
    pub(crate) speaker: String,

    /// Maximum number of tokens to generate.
    ///
    /// Defaults to `-1` (unlimited), matching llama.cpp: generation runs until
    /// the model emits an end-of-sequence token or fills its context window.
    /// Pass an explicit `-n N` to cap output at exactly `N` tokens. Internally
    /// `-1` is stored as a sentinel and resolved to `context_window - prompt`
    /// once the model is loaded.
    #[arg(
        short = 'n',
        long,
        default_value = "-1",
        value_parser = mlxcel::cli::max_tokens::parse_max_tokens,
        allow_negative_numbers = true,
        value_name = "N"
    )]
    pub(crate) max_tokens: usize,

    /// Enable profiling mode with detailed timing breakdown
    #[arg(long, default_value_t = false)]
    pub(crate) profile: bool,

    /// Disable automatic chat template application
    #[arg(long, default_value_t = false)]
    pub(crate) no_chat_template: bool,

    /// Show the model's reasoning channel in the output.
    ///
    /// Reasoning-capable checkpoints (e.g. Gemma 4) emit a hidden
    /// chain-of-thought channel before the answer. By default it is suppressed
    /// so only the final answer prints. Pass this flag to also print the
    /// reasoning (dimmed on a terminal); the raw channel markers are never
    /// shown either way.
    #[arg(long, default_value_t = false)]
    pub(crate) show_reasoning: bool,

    /// Reasoning effort handed to the chat template, for checkpoints whose
    /// template reads one (Inkling 2).
    ///
    /// Inkling 2 takes a named level (`none`, `minimal`, `low`, `medium`,
    /// `high`, `xhigh`, `max`) or a number in [0.0, 0.99]; without the flag the
    /// template default (0.9) applies. A template that does not read a reasoning
    /// level ignores the flag and renders the same prompt. The template decides
    /// which values are valid and its own message is shown for a bad one. The
    /// template part has no effect with `--no-chat-template`.
    ///
    /// Raon-1 mini applies the level in its weights (reasoning-effort steering):
    /// `none`, `low`, `medium`, `high` (the default), `xhigh` or `max`; `none`
    /// also turns thinking off in the prompt, and any other value is refused.
    /// The steering applies with `--no-chat-template` too.
    #[arg(long, value_name = "LEVEL", value_parser = parse_reasoning_effort)]
    pub(crate) reasoning_effort: Option<String>,

    /// Print the recommended quantization mode for this model on the current hardware.
    ///
    /// Detects Apple Silicon generation and available memory, estimates model
    /// parameter count from config.json, then suggests the optimal quantization
    /// (int8, int4, or fp16). On M5 hardware with sufficient memory, INT8 is
    /// recommended because the Neural Accelerator delivers ~2x throughput over
    /// FP16 for 8-bit integer matmuls.
    ///
    /// Also warns when the model uses BFloat16 weights on M5 hardware, since
    /// the Neural Accelerator does not support BFloat16 computation.
    #[arg(long, default_value_t = false)]
    pub(crate) recommend_quant: bool,

    /// Run a pre-load memory estimate; abort when the model will not fit.
    ///
    /// Computes weights + KV cache + runtime activation headroom and
    /// compares the total against available unified memory. When the
    /// total exceeds the available budget, generation aborts with a
    /// clear error pointing at the over-budget figure. Use `--force`
    /// (alias `--no-memory-check`) to bypass the preflight when you
    /// have verified the estimate is conservative.
    ///
    /// Always runs before model load. Safe to combine with
    /// `--recommend-quant`: both consume the same estimator.
    #[arg(long, default_value_t = false)]
    pub(crate) estimate_memory: bool,

    /// Bypass the `--estimate-memory` preflight abort.
    ///
    /// When `--estimate-memory` would refuse to load a model because
    /// total > available, `--force` (or its alias `--no-memory-check`)
    /// downgrades the abort to a warning and continues. No-op when
    /// `--estimate-memory` is not set.
    #[arg(long = "force", alias = "no-memory-check", default_value_t = false)]
    pub(crate) force_memory: bool,

    // Shared TurboQuant KV-cache flag group (--cache-type-k, --cache-type-v,
    // --kv-cache-mode, --turbo-boundary-v). Defined once in
    // mlxcel::cli::turbo_args so all three binaries (mlxcel generate,
    // mlxcel serve, mlxcel-server) expose identical help text and flags.
    #[command(flatten)]
    pub(crate) turbo: TurboKvCacheArgs,

    // Block-diffusion flag group (--max-denoising-steps,
    // --diffusion-sampler, ...). Only affects diffusion models such as
    // DiffusionGemma; autoregressive models ignore it.
    #[command(flatten)]
    pub(crate) diffusion: DiffusionCliOptions,
}

/// Arguments for the `mlxcel inspect` subcommand.
///
/// Read-only: prints the unified memory estimate (weights / KV cache /
/// runtime headroom / total vs available unified memory) and exits
/// without loading the model. Mirrors the relevant flag surface of
/// `mlxcel generate` so an operator can sanity-check a configuration
/// before launching a real load.
#[derive(Args, Debug)]
#[command(next_help_heading = "Inspect Options")]
pub(crate) struct InspectArgs {
    /// Path to a local model directory, or a HuggingFace `owner/name`
    /// repo-id to auto-download.
    ///
    /// An existing local path is used as-is; an `owner/name` repo-id
    /// (e.g. `mlx-community/Qwen3-4B-4bit`) is resolved from a legacy
    /// `./models/<name>` directory, the HuggingFace cache, or the mlxcel
    /// store, and downloaded into the mlxcel store on a miss. A bare name
    /// without a slash (e.g. `Qwen3-4B-4bit`) is resolved as
    /// `mlx-community/<name>`; override the org with the
    /// `MLXCEL_DEFAULT_ORG` environment variable.
    #[arg(short, long, value_name = "PATH_OR_REPO_ID")]
    pub(crate) model: std::path::PathBuf,

    /// Model-store root for resolving / downloading an `owner/name` repo-id.
    ///
    /// Sets the directory that directly holds snapshots, so a repo-id resolves
    /// to / downloads at `<PATH>/<owner>/<name>` (no extra `models/` subdir).
    /// Overrides the `MLXCEL_MODELS_DIR` environment variable. No effect when
    /// the model argument is already an existing local path.
    #[arg(long, value_name = "PATH")]
    pub(crate) models_dir: Option<PathBuf>,

    /// Repository revision (branch, tag, or commit hash). Defaults to `main`.
    ///
    /// Resolves the HuggingFace cache snapshot for that revision, and fetches
    /// that revision on a miss. The mlxcel store is not revision-namespaced, so
    /// a repo already present there is not reused for a revision-qualified
    /// request and the request is refused rather than answered with an unknown
    /// revision; use `--models-dir` to give each revision its own root. Not
    /// valid when the model argument is an existing local path.
    #[arg(long, value_name = "REV")]
    pub(crate) revision: Option<String>,

    /// Maximum number of tokens to estimate KV cache for.
    ///
    /// Treated as the context length input to the KV cache estimator.
    /// Larger values yield larger KV-cache totals. Defaults to 8192 to
    /// match the historical sizing used by `--recommend-quant`.
    #[arg(short = 'n', long, default_value_t = 8192, value_name = "N")]
    pub(crate) max_tokens: u64,

    /// Batch size used in the KV-cache estimate. Defaults to 1 for
    /// interactive use.
    #[arg(long, default_value_t = 1, value_name = "N")]
    pub(crate) batch: u64,

    /// Quantization mode label (does not affect the byte total, the
    /// safetensors header is taken at face value because mlxcel
    /// quantizes lazily). One of: default, fp16, int8, int4.
    #[arg(long, default_value = "default", value_name = "MODE")]
    pub(crate) quant: String,

    /// Emit the estimate as one JSON object instead of the banner; every
    /// number is the same the banner prints.
    #[arg(long)]
    pub(crate) json: bool,

    /// Tokenize FILE with this model's tokenizer and print one compact JSON id
    /// array per input line, then exit.
    ///
    /// Lines are split on `\n`; a trailing `\r` stays part of the line and the
    /// newline itself is excluded. Special-token spellings written into the
    /// text are NOT recognized (`<|open|>` encodes as ordinary characters),
    /// which is the convention a chat renderer encodes message bodies with.
    /// Nothing else runs in this mode: no safetensors scan and no memory
    /// estimate, so it works on a tokenizer-only directory.
    #[arg(long, value_name = "FILE")]
    pub(crate) tokenize: Option<PathBuf>,

    /// With `--tokenize`, encode the whole file as one document and print a
    /// single id array instead of one per line.
    ///
    /// Exercises the pattern's newline alternatives, which per-line encoding
    /// never reaches.
    ///
    /// `requires` rather than a silent no-op: on its own this flag reads like
    /// a request to tokenize something, and answering it with the ordinary
    /// memory estimate would look like the tokenizer disagreeing.
    #[arg(long, requires = "tokenize")]
    pub(crate) tokenize_whole: bool,

    // Shared TurboQuant KV-cache flag group, gives `inspect` the same
    // `--cache-type-k` / `--cache-type-v` surface as `generate` so the
    // estimate matches what the loaded model would actually allocate.
    #[command(flatten)]
    pub(crate) turbo: TurboKvCacheArgs,
}

/// Arguments for the `mlxcel detect` subcommand.
#[derive(Args, Debug)]
pub(crate) struct DetectArgs {
    /// Path to an RT-DETRv2, PP-DocLayoutV3, YOLO11, or RF-DETR model directory.
    #[arg(short, long, value_name = "PATH")]
    pub(crate) model: std::path::PathBuf,

    /// Path to the input image file (PNG, JPEG, etc.).
    #[arg(short, long, value_name = "PATH")]
    pub(crate) image: std::path::PathBuf,

    /// Confidence threshold in [0, 1]. Unset uses the detector's own default
    /// (RT-DETRv2 0.3, PP-DocLayoutV3 0.3, RF-DETR 0.5, YOLO11 0.05).
    #[arg(short, long, value_name = "FLOAT")]
    pub(crate) threshold: Option<f32>,

    /// Longest side in pixels before inference. Unset keeps the native
    /// resolution. YOLO11 only; detectors with a fixed input size ignore it
    /// with a warning.
    #[arg(long, value_name = "PIXELS")]
    pub(crate) size: Option<usize>,

    /// NMS IoU threshold in [0, 1] (default 0.1). YOLO11 only.
    #[arg(long, value_name = "FLOAT")]
    pub(crate) iou: Option<f32>,

    /// Save one binary instance-mask PNG per detection (RF-DETR segmentation
    /// checkpoints only). JSON output includes each saved mask path.
    #[arg(long, value_name = "DIR")]
    pub(crate) masks_dir: Option<std::path::PathBuf>,

    /// Output format.
    #[arg(long, value_enum, default_value_t = commands::detect::OutputFormat::Text)]
    pub(crate) format: commands::detect::OutputFormat,
}

/// Arguments for the `mlxcel predict` subcommand.
#[derive(Args, Debug)]
pub(crate) struct PredictArgs {
    /// Object mask image (SAM 3D Objects only); RGBA alpha is used when omitted.
    #[arg(long, value_name = "PATH", conflicts_with = "video")]
    pub(crate) mask: Option<std::path::PathBuf>,
    /// Safetensors file with an HWC XYZ `points` tensor (SAM 3D Objects only).
    #[arg(long, value_name = "PATH", conflicts_with = "video")]
    pub(crate) pointmap: Option<std::path::PathBuf>,
    /// Path to a dense-prediction model directory.
    #[arg(short, long, value_name = "PATH")]
    pub(crate) model: std::path::PathBuf,

    /// Input image. Conflicts with `--video`.
    #[arg(
        long,
        value_name = "PATH",
        conflicts_with = "video",
        required_unless_present = "video"
    )]
    pub(crate) image: Option<std::path::PathBuf>,

    /// Input video. Conflicts with `--image`.
    #[arg(
        long,
        value_name = "PATH",
        conflicts_with = "image",
        required_unless_present = "image"
    )]
    pub(crate) video: Option<std::path::PathBuf>,

    /// Output directory, created when absent.
    #[arg(short, long, value_name = "DIR")]
    pub(crate) output: std::path::PathBuf,

    /// Model task. Required when the family supports more than one task.
    #[arg(long, value_name = "NAME")]
    pub(crate) task: Option<String>,

    /// Text prompt. Repeat to run several prompts against the same input.
    #[arg(long, value_name = "TEXT")]
    pub(crate) prompt: Vec<String>,

    /// Pixel-coordinate xyxy boxes. Repeat the flag or separate boxes with `;`.
    #[arg(long, value_name = "X1,Y1,X2,Y2[;...]")]
    pub(crate) boxes: Vec<String>,

    /// Maximum sampled video frames (default: 32).
    #[arg(long, value_name = "N")]
    pub(crate) max_frames: Option<usize>,

    /// Target video sampling rate.
    #[arg(long, value_name = "FPS")]
    pub(crate) target_fps: Option<f64>,

    /// Model-specific options as a JSON object.
    #[arg(long, value_name = "JSON")]
    pub(crate) opts: Option<String>,
}

/// Arguments for the `mlxcel generate-image` subcommand.
#[derive(Args, Debug)]
pub(crate) struct GenerateImageArgs {
    /// Path to the image model directory (Diffusers layout: model_index.json
    /// plus component folders).
    #[arg(short, long, value_name = "PATH")]
    pub(crate) model: std::path::PathBuf,

    /// Text prompt (for `--task edit`, the edit instruction).
    #[arg(short, long, value_name = "TEXT")]
    pub(crate) prompt: String,

    /// Negative prompt; the model default applies when omitted.
    #[arg(long, value_name = "TEXT")]
    pub(crate) negative_prompt: Option<String>,

    /// Task to run.
    #[arg(long, value_enum, default_value_t = commands::generate_image::TaskArg::Generate)]
    pub(crate) task: commands::generate_image::TaskArg,

    /// Reference image for `--task edit`. Repeat for several references.
    #[arg(long, value_name = "PATH")]
    pub(crate) image: Vec<std::path::PathBuf>,

    /// Output size as WIDTHxHEIGHT. Defaults to 512x512 for generation and to
    /// the first reference image's size for editing. Both sides must be
    /// multiples of the model's grid (16 for most families).
    #[arg(long, value_name = "WxH")]
    pub(crate) size: Option<String>,

    /// Denoising steps; the model default applies when omitted.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub(crate) steps: Option<u32>,

    /// Classifier-free guidance scale; the model default applies when omitted.
    #[arg(long, value_name = "FLOAT")]
    pub(crate) guidance: Option<f32>,

    /// Seed for reproducible output. A random 32-bit seed is used, and printed,
    /// when omitted.
    #[arg(long, value_name = "N")]
    pub(crate) seed: Option<u64>,

    /// Number of images to generate (1 to 10). Image `i` uses seed `seed + i`.
    #[arg(
        short = 'n',
        value_name = "N",
        default_value_t = 1,
        value_parser = clap::value_parser!(u32).range(1..=10)
    )]
    pub(crate) n: u32,

    /// Output PNG path. Defaults to outputs/image-<seed>.png. With `-n` greater
    /// than one, `-01`, `-02`, ... is added before the extension.
    #[arg(short, long, value_name = "PATH")]
    pub(crate) output: Option<std::path::PathBuf>,

    /// Model-specific options as a JSON object, passed to the model untouched.
    #[arg(long, value_name = "JSON")]
    pub(crate) gen_kwargs: Option<String>,
}

/// Sampling strategy options
#[derive(Args, Debug)]
#[command(next_help_heading = "Sampling Options")]
pub(crate) struct SamplingOptions {
    /// Sampling temperature (0.0 = greedy, higher = more random)
    #[arg(short, long, default_value_t = 0.0, value_name = "FLOAT")]
    pub(crate) temp: f32,

    /// Top-P (nucleus) sampling threshold
    #[arg(long, default_value_t = 1.0, value_name = "FLOAT")]
    pub(crate) top_p: f32,

    /// Top-K sampling limit
    #[arg(long, default_value_t = 0, value_name = "K")]
    pub(crate) top_k: i32,

    /// Min-P sampling threshold (0.0 = disabled)
    #[arg(long, default_value_t = 0.0, value_name = "FLOAT")]
    pub(crate) min_p: f32,

    /// Top-n-sigma logit filter: keep only tokens whose raw logit lies within
    /// N standard deviations of the row maximum (0.0 = disabled). Stable at
    /// high temperature; invariant to the temperature value itself.
    #[arg(
        long = "top-n-sigma",
        alias = "top-nsigma",
        default_value_t = 0.0,
        value_name = "FLOAT",
        value_parser = parse_non_negative_f32
    )]
    pub(crate) top_n_sigma: f32,

    /// Locally typical sampling: keep tokens whose surprisal is closest to
    /// the row entropy until P probability mass accumulates (1.0 = disabled)
    #[arg(
        long = "typical-p",
        alias = "typical",
        default_value_t = 1.0,
        value_name = "FLOAT",
        value_parser = parse_typical_p
    )]
    pub(crate) typical_p: f32,

    /// Hyperparameter-free p-less sampling: keep tokens whose probability is
    /// at least the sum of squared probabilities of the tempered distribution
    #[arg(long = "p-less")]
    pub(crate) p_less: bool,

    /// Repetition penalty multiplier
    #[arg(long, default_value_t = 1.0, value_name = "FLOAT")]
    pub(crate) repetition_penalty: f32,

    /// DRY (Don't Repeat Yourself) penalty multiplier (0.0 = disabled).
    /// CLI DRY matches across all boundaries; the server's
    /// `--dry-sequence-breaker` has no CLI equivalent.
    #[arg(long, default_value_t = 0.0, value_name = "FLOAT")]
    pub(crate) dry_multiplier: f32,

    /// DRY exponential base for penalty scaling
    #[arg(long, default_value_t = DEFAULT_DRY_BASE, value_name = "FLOAT")]
    pub(crate) dry_base: f32,

    /// DRY minimum match length before penalty applies
    #[arg(long, default_value_t = 2, value_name = "N")]
    pub(crate) dry_allowed_length: usize,

    /// DRY lookback window size (-1 = full history, 0 = disable DRY,
    /// N = last N tokens; b10621 sentinels)
    // See #1436.
    #[arg(long, default_value_t = -1, value_name = "N", allow_negative_numbers = true)]
    pub(crate) dry_penalty_last_n: i64,

    /// Repetition / frequency / presence penalty lookback window
    /// (-1 = full history, the default; 0 = disable those penalties;
    /// N = last N tokens, matching llama-server's --repeat-last-n)
    #[arg(long = "repeat-last-n", default_value_t = -1, value_name = "N", allow_negative_numbers = true)]
    pub(crate) repeat_last_n: i32,

    /// Random seed for MLX's global RNG. Makes sampled generation
    /// reproducible, including the random canvas noise of diffusion models
    /// (e.g. DiffusionGemma). Unset = nondeterministic.
    #[arg(long, value_name = "N")]
    pub(crate) seed: Option<u64>,
}

/// The DRY exponential-base default shared by the clap default and the
/// below-1.0 fallback in `resolved_cli_sampling_params`, so the two cannot
/// silently drift apart.
pub(crate) const DEFAULT_DRY_BASE: f32 = 1.75;

/// Clap value parser: a finite f32 that is zero or positive.
///
/// Used by: `--top-n-sigma` (reject a negative or non-finite value at parse
/// time instead of masking the whole vocabulary at the first decode step).
fn parse_non_negative_f32(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("not a number: {e}"))?;
    if v.is_finite() && v >= 0.0 {
        Ok(v)
    } else {
        Err(format!("must be >= 0.0, got {v}"))
    }
}

/// Clap value parser: a finite f32 in the half-open interval (0, 1].
///
/// Used by: `--typical-p` (reject zero, negative, above-one, and non-finite
/// values at parse time; `1.0` is the explicit disabled form).
fn parse_typical_p(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("not a number: {e}"))?;
    if v.is_finite() && v > 0.0 && v <= 1.0 {
        Ok(v)
    } else {
        Err(format!("must be in (0.0, 1.0], got {v}"))
    }
}

/// Clap value parser: an f32 in the closed interval [0, 1].
///
/// Used by: `--diffusion-threshold` (fail fast at startup instead of
/// surfacing a per-request engine error under the confidence sampler).
fn parse_unit_interval(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("not a number: {e}"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("must be between 0 and 1, got {v}"))
    }
}

/// Clap value parser: a finite, strictly positive f32.
///
/// Used by: `--diffusion-scaling-factor`. The factor feeds the positional
/// threshold `1 - factor / (rank + 2)`, which only makes sense for a positive
/// finite value; NaN, infinity, zero and negatives fail at startup instead of
/// on every request.
fn parse_positive_finite(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("not a number: {e}"))?;
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(format!("must be a finite number greater than 0, got {v}"))
    }
}

/// Validate `--image-soft-tokens` at parse time so an off-ladder value is
/// rejected before any model or image is loaded.
fn parse_image_soft_tokens(s: &str) -> Result<usize, String> {
    let v: usize = s.parse().map_err(|e| format!("not a number: {e}"))?;
    mlxcel::vision::processors::gemma4::validate_image_soft_tokens(v)
}

/// Normalize `--reasoning-effort` (trimmed, lowercase) at parse time so an
/// empty value is rejected before any model is loaded.
fn parse_reasoning_effort(s: &str) -> Result<String, String> {
    mlxcel::server::in_process::reasoning_effort::parse_reasoning_effort(s)
}

/// Block-diffusion generation options.
///
/// These flags only affect diffusion models (e.g. DiffusionGemma); ordinary
/// autoregressive models ignore them.
#[derive(Args, Debug)]
#[command(next_help_heading = "Diffusion Options")]
pub(crate) struct DiffusionCliOptions {
    /// Maximum denoising steps per canvas block (diffusion models only;
    /// default: the checkpoint's generation_config, typically 48; MIR's
    /// default is its block length, plus 2 with editing)
    #[arg(long = "max-denoising-steps", value_name = "N")]
    pub(crate) max_denoising_steps: Option<usize>,

    /// Per-step acceptance sampler for diffusion models
    #[arg(
        long = "diffusion-sampler",
        value_name = "SAMPLER",
        default_value = "entropy-bound",
        value_parser = ["entropy-bound", "confidence-threshold"]
    )]
    pub(crate) diffusion_sampler: String,

    /// Confidence threshold for `--diffusion-sampler confidence-threshold`
    /// and for Nemotron-Labs-Diffusion and MIR block diffusion (default 0.9;
    /// Nemotron-Labs-Diffusion takes the checkpoint's
    /// `default_diffusion_threshold` first)
    #[arg(
        long = "diffusion-threshold",
        value_name = "FLOAT",
        value_parser = parse_unit_interval
    )]
    pub(crate) diffusion_threshold: Option<f32>,

    /// Smallest canvas allocated for the generation tail (diffusion only)
    #[arg(
        long = "diffusion-min-canvas-length",
        value_name = "N",
        default_value_t = 64
    )]
    pub(crate) diffusion_min_canvas_length: usize,

    /// Cap on the per-block canvas length (diffusion only; default: the
    /// model's canvas_length, typically 256)
    #[arg(long = "diffusion-max-canvas-length", value_name = "N")]
    pub(crate) diffusion_max_canvas_length: Option<usize>,

    /// Always allocate the model's full canvas length per block (diffusion
    /// only)
    #[arg(long = "diffusion-full-canvas", default_value_t = false)]
    pub(crate) diffusion_full_canvas: bool,

    /// Decode mode for models trained for autoregressive, block-diffusion
    /// and self-speculative decoding (Nemotron-Labs-Diffusion and MIR;
    /// default: the checkpoint's `default_generation_mode`, `ar` when absent
    /// and for MIR). Other models refuse `diffusion` and
    /// `linear_speculative` and ignore `ar`.
    #[arg(
        long = "generation-mode",
        value_name = "MODE",
        value_parser = ["ar", "diffusion", "linear_speculative"]
    )]
    pub(crate) generation_mode: Option<String>,

    /// Show the block being denoised in the terminal, redrawn in place with
    /// the changed characters underlined (DiffusionGemma, and MIR's
    /// diffusion and linear_speculative modes; other models and interactive
    /// chat print a notice and run as usual). No effect when stdout is not a
    /// terminal or TERM=dumb
    #[arg(long = "diffusing", default_value_t = false)]
    pub(crate) diffusing: bool,

    /// With `--diffusing`, update the shown block every N denoising steps,
    /// or every N rounds of MIR's self-speculation
    #[arg(
        long = "diffusing-interval",
        value_name = "N",
        default_value = "1",
        requires = "diffusing"
    )]
    pub(crate) diffusing_interval: std::num::NonZeroUsize,

    #[command(flatten)]
    pub(crate) nld: NldDiffusionCliOptions,
}

/// Flags of the Nemotron-Labs-Diffusion and MIR decode modes, shared by
/// `generate`/`run` and `serve`. The last two are MIR's; the others are
/// Nemotron-Labs-Diffusion's block-diffusion sampler. Each is refused for
/// every other family and mode.
#[derive(Args, Debug, Clone, Default, PartialEq)]
pub(crate) struct NldDiffusionCliOptions {
    /// Reveal rule of Nemotron-Labs-Diffusion block diffusion: native,
    /// fixed, confidence_threshold_ref, confidence_threshold_bound or
    /// cumulative_error (default: the checkpoint's
    /// `default_diffusion_sampler`, `native` when absent)
    #[arg(
        long = "diffusion-transfer-sampler",
        value_name = "NAME",
        value_parser = parse_nld_sampler
    )]
    pub(crate) diffusion_transfer_sampler: Option<String>,

    /// Lower confidence bound of the confidence_threshold_bound sampler
    /// (default: the checkpoint's `default_diffusion_min_threshold`, else
    /// 0.45)
    #[arg(
        long = "diffusion-min-threshold",
        value_name = "FLOAT",
        value_parser = parse_unit_interval
    )]
    pub(crate) diffusion_min_threshold: Option<f32>,

    /// Factor of the positional threshold `1 - factor / (rank + 2)` of the
    /// confidence_threshold_ref and confidence_threshold_bound samplers
    /// (default: 2.0 for confidence_threshold_bound, else 1.0)
    #[arg(
        long = "diffusion-scaling-factor",
        value_name = "FLOAT",
        value_parser = parse_positive_finite
    )]
    pub(crate) diffusion_scaling_factor: Option<f32>,

    /// Positions the fixed sampler reveals per denoising step (default 1)
    #[arg(long = "diffusion-num-to-transfer", value_name = "N")]
    pub(crate) diffusion_num_to_transfer: Option<usize>,

    /// Cap on the positions one denoising step reveals (the native sampler
    /// ignores it; default: none)
    #[arg(long = "diffusion-max-transfer-per-step", value_name = "N")]
    pub(crate) diffusion_max_transfer_per_step: Option<usize>,

    /// Weight in [0, 1] of the causal hidden states mixed into each
    /// denoising step (default 0: no extra forward)
    #[arg(
        long = "ar-weight",
        value_name = "FLOAT",
        value_parser = parse_unit_interval
    )]
    pub(crate) ar_weight: Option<f32>,

    /// Tokens per block of MIR's diffusion and linear_speculative modes: 8,
    /// 16 or 32, and 6 for linear_speculative only (default 16; for
    /// linear_speculative on Apple GPUs 8, or 6 when the model is quantized)
    #[arg(
        long = "diffusion-block-length",
        value_name = "N",
        value_parser = mlxcel::models::mir::parse_block_length
    )]
    pub(crate) diffusion_block_length: Option<usize>,

    /// Let MIR block diffusion rewrite a token it already placed when its new
    /// prediction reaches this confidence, with up to two extra passes per
    /// block (0.9 is the checkpoint's setting; 0 or unset: no editing)
    #[arg(
        long = "diffusion-edit-threshold",
        value_name = "FLOAT",
        value_parser = parse_unit_interval
    )]
    pub(crate) diffusion_edit_threshold: Option<f32>,
}

impl NldDiffusionCliOptions {
    /// The first Nemotron-Labs-Diffusion flag the command line set, as it is
    /// spelled.
    pub(crate) fn first_set(&self) -> Option<&'static str> {
        [
            (
                self.diffusion_transfer_sampler.is_some(),
                "--diffusion-transfer-sampler",
            ),
            (
                self.diffusion_min_threshold.is_some(),
                "--diffusion-min-threshold",
            ),
            (
                self.diffusion_scaling_factor.is_some(),
                "--diffusion-scaling-factor",
            ),
            (
                self.diffusion_num_to_transfer.is_some(),
                "--diffusion-num-to-transfer",
            ),
            (
                self.diffusion_max_transfer_per_step.is_some(),
                "--diffusion-max-transfer-per-step",
            ),
            (self.ar_weight.is_some(), "--ar-weight"),
        ]
        .into_iter()
        .find_map(|(set, flag)| set.then_some(flag))
    }

    /// The first MIR flag the command line set, as it is spelled.
    pub(crate) fn first_mir_set(&self) -> Option<&'static str> {
        [
            (
                self.diffusion_block_length.is_some(),
                "--diffusion-block-length",
            ),
            (
                self.diffusion_edit_threshold.is_some(),
                "--diffusion-edit-threshold",
            ),
        ]
        .into_iter()
        .find_map(|(set, flag)| set.then_some(flag))
    }
}

/// Validate `--diffusion-transfer-sampler` at parse time against the
/// Nemotron-Labs-Diffusion sampler names and aliases.
fn parse_nld_sampler(s: &str) -> Result<String, String> {
    mlxcel::models::nemotron_labs_diffusion::NldSampler::parse(s).map(|_| s.to_string())
}

// Manual `Default` kept in lock-step with the `#[arg(default_value*)]`
// attributes above, same contract as the parallelism option groups.
impl Default for DiffusionCliOptions {
    fn default() -> Self {
        Self {
            max_denoising_steps: None,
            diffusion_sampler: "entropy-bound".to_string(),
            diffusion_threshold: None,
            diffusion_min_canvas_length: 64,
            diffusion_max_canvas_length: None,
            diffusion_full_canvas: false,
            generation_mode: None,
            diffusing: false,
            diffusing_interval: std::num::NonZeroUsize::MIN,
            nld: NldDiffusionCliOptions::default(),
        }
    }
}

/// Tensor-parallel options
#[derive(Args, Debug)]
#[command(next_help_heading = "Tensor Parallel Options")]
pub(crate) struct TensorParallelOptions {
    /// Number of tensor-parallel ranks (must be a power of 2).
    ///
    /// Current multi-rank runtime support is limited to dense Llama, Qwen2/2.5,
    /// Qwen3, Qwen3.5 text, Gemma 3 text, Gemma 4 text, ERNIE 4.5, and
    /// Hunyuan v1 Dense models, plus Qwen3 MoE (experts sharded within each
    /// expert whatever `--tp-moe-mode` says).
    #[arg(long = "tp-size", default_value_t = 1, value_name = "N")]
    pub(crate) tp_size: usize,

    /// MoE expert sharding mode: "expert_parallel" or "within_expert"
    #[arg(
        long = "tp-moe-mode",
        default_value = "expert_parallel",
        value_name = "MODE"
    )]
    pub(crate) tp_moe_mode: String,

    /// Embedding sharding mode: "vocab_parallel" or "replicated".
    ///
    /// The current in-process tensor-parallel runtime requires "replicated".
    #[arg(
        long = "tp-embedding-mode",
        default_value = "replicated",
        value_name = "MODE"
    )]
    pub(crate) tp_embedding_mode: String,

    /// LM head sharding mode: "vocab_parallel" or "replicated".
    ///
    /// The current in-process tensor-parallel runtime requires "replicated".
    #[arg(
        long = "tp-lm-head-mode",
        default_value = "replicated",
        value_name = "MODE"
    )]
    pub(crate) tp_lm_head_mode: String,
}

/// Pipeline-parallel options
#[derive(Args, Debug)]
#[command(next_help_heading = "Pipeline Parallel Options")]
pub(crate) struct PipelineParallelOptions {
    /// Number of pipeline stages. Values <= 1 disable pipeline mode.
    #[arg(long = "pp-size", default_value_t = 1, value_name = "N")]
    pub(crate) pp_size: usize,

    /// Manual pipeline-parallel layer partition (e.g. "0-15,16-31").
    ///
    /// When omitted and `--pp-size >= 2`, the CLI path auto-partitions
    /// the model into equal-capacity in-process stages.
    #[arg(long = "pp-layers", value_name = "RANGES")]
    pub(crate) pp_layers: Option<String>,

    /// Micro-batch size for pipeline parallelism.
    #[arg(long = "pp-micro-batch-size", default_value_t = 1, value_name = "N")]
    pub(crate) pp_micro_batch_size: usize,
}

// `Default` impls for the parallelism option groups so the `mlxcel run`
// dispatcher (`commands::run`) can build a `GenerateArgs` while leaving these
// advanced groups at their inert single-device defaults, `run` deliberately
// does not expose tensor/pipeline parallelism. These MUST stay in lock-step
// with the `#[arg(default_value*)]` attributes above; the
// `run_defaults_match_clap_defaults` test in `main_tests.rs` fails the build if
// they ever drift.

impl Default for TensorParallelOptions {
    fn default() -> Self {
        Self {
            tp_size: 1,
            tp_moe_mode: "expert_parallel".to_string(),
            tp_embedding_mode: "replicated".to_string(),
            tp_lm_head_mode: "replicated".to_string(),
        }
    }
}

impl Default for PipelineParallelOptions {
    fn default() -> Self {
        Self {
            pp_size: 1,
            pp_layers: None,
            pp_micro_batch_size: 1,
        }
    }
}

/// clap value parser for `--kv-cache-budget`: a raw byte count or the
/// literal `auto` (epic #116 #122 b3). Delegates to
/// [`mlxcel::memory_estimate::PagedBudgetDirective`]'s `FromStr`.
fn parse_kv_cache_budget(s: &str) -> Result<mlxcel::memory_estimate::PagedBudgetDirective, String> {
    s.parse()
}

/// Server options
#[derive(Args, Debug)]
// `allow_negative_numbers` lands on the generated `serve` subcommand the same
// way the `after_help` below does, so `mlxcel serve --seed -1` parses like the
// b10621 `llama-server --seed -1` it is copied from (#1459). See the matching
// comment on the `mlxcel-server` root command in `src/bin/mlx_server.rs` for
// why this is not `allow_hyphen_values`.
#[command(allow_negative_numbers = true)]
// b10621 spells the help option `-h`, `--help` and `--usage`; clap's
// generated help argument cannot carry an alias, so it is declared by hand
// on this struct instead (#1448).
#[command(disable_help_flag = true)]
#[command(after_help = mlxcel::cli::style::help_footer("\
Model store:
  -m/--model accepts either a local path or a HuggingFace owner/name repo-id.
  Repo-ids resolve to legacy ./models/<name>, then the HuggingFace cache, then
  the mlxcel store, with auto-download on miss.
  Use --model-store-root (or MLXCEL_MODELS_DIR) to point the mlxcel store at another
  volume; snapshots live at <root>/<owner>/<name> under that root.

WebUI:
  --webui serves the bundled browser UI at <api-prefix>/webui/, for example
  http://127.0.0.1:8080/webui/. Without --api-key or --api-key-file it starts
  only on an interactive loopback terminal, which prints a session key once.
  User guide, remote access, and troubleshooting:
    https://github.com/lablup/mlxcel/blob/main/docs/webui/README.md

Embeddings and Reranking:
  -m <embedding checkpoint> serves POST /v1/embeddings without a chat model.
  --embedding-model <checkpoint> adds embeddings beside the chat model in -m.
  -m <cross-encoder checkpoint> serves POST /v1/rerank without a chat model.
  --reranker-model <checkpoint> adds reranking beside chat and is required for
  generative rerankers. Queue depth and timeout use the --embedding-* worker
  flags for both endpoints.
  Full request schemas, examples, and supported families:
    https://github.com/lablup/mlxcel/blob/main/docs/embeddings.md

Typed Decisions:
  --decision-model <checkpoint> serves POST /v1/decisions beside the chat model
  in -m: named choice, score, bool and multi_label questions answered with
  calibrated probabilities. A load failure is a startup error.
  Request schema and validation rules:
    https://github.com/lablup/mlxcel/blob/main/docs/decisions.md

Remote Pipeline Parallel Example (TCP):
  1. Generate a shared cluster config:
       CLUSTER_NAME=studio-pp \\
       TRANSPORT_BACKEND=tcp \\
       COORDINATOR_CONTROL_ADDR=192.168.1.22:19000 \\
       STAGE0_ADDR=192.168.1.22:19001 \\
       STAGE1_ADDR=192.168.1.24:19001 \\
       scripts/benchmark_pipeline_remote_rollout.sh write-config \\
         examples/distributed/generated_pipeline_remote_2node_tcp.toml

  2. Start stage-1 on machine B:
       mlxcel serve -m models/llama-3.2-1b-instruct-4bit \\
         --distributed-config examples/distributed/generated_pipeline_remote_2node_tcp.toml \\
         --node-id stage-1 --host 0.0.0.0 --port 18081 --no-warmup

  3. Start stage-0 on machine A:
       mlxcel serve -m models/llama-3.2-1b-instruct-4bit \\
         --distributed-config examples/distributed/generated_pipeline_remote_2node_tcp.toml \\
         --node-id stage-0 --host 0.0.0.0 --port 18081 --no-warmup

  4. Start the coordinator on machine A:
       mlxcel serve -m models/llama-3.2-1b-instruct-4bit --alias llama-remote-pp \\
         --distributed-config examples/distributed/generated_pipeline_remote_2node_tcp.toml \\
         --node-id coordinator --host 0.0.0.0 --port 18080 \\
         --parallel 2 --max-batch-size 2 --pp-micro-batch-size 2 \\
         --metrics --no-warmup

Thunderbolt mode:
  Use the same workflow with TRANSPORT_BACKEND=thunderbolt and each node's
  Thunderbolt Bridge IP (for example 169.254.x.x). The current Thunderbolt
  path uses the shared TCP transport core over the Bridge network.

See also: docs/distributed.md"))]
pub(crate) struct ServeArgs {
    /// Print usage and exit.
    ///
    /// Declared by hand, with `disable_help_flag`, rather than left to clap's
    /// generated help argument: b10621 spells this option `-h`, `--help` and
    /// `--usage`, and clap's built-in help argument cannot carry an alias
    /// through the derive. Declared first so it lands before any
    /// `next_help_heading` group.
    #[arg(
        short = 'h',
        long = "help",
        visible_alias = "usage",
        action = clap::ArgAction::Help
    )]
    help: Option<bool>,

    /// Path to a local model directory, or a HuggingFace `owner/name`
    /// repo-id to auto-download.
    ///
    /// An existing local path is used as-is; an `owner/name` repo-id
    /// (e.g. `mlx-community/Qwen3-4B-4bit`) is resolved from a legacy
    /// `./models/<name>` directory, the HuggingFace cache, or the mlxcel
    /// store, and downloaded into the mlxcel store on a miss. A bare name
    /// without a slash (e.g. `Qwen3-4B-4bit`) is resolved as
    /// `mlx-community/<name>`; override the org with the
    /// `MLXCEL_DEFAULT_ORG` environment variable.
    /// Optional so `--hf-repo <owner>/<name>` can supply the source instead,
    /// matching llama-server; exactly one of the two is required.
    #[arg(short, long, env = "LLAMA_ARG_MODEL", value_name = "PATH_OR_REPO_ID")]
    model: Option<PathBuf>,

    /// HuggingFace repository to serve, as `<owner>/<name>`.
    ///
    /// llama-server compatible spelling. Resolved exactly like the same value
    /// passed to `-m`: reused from `./models/`, the HuggingFace cache, or the
    /// mlxcel store, and downloaded into the mlxcel store on a miss. Takes
    /// precedence over `-m` when both are given, matching llama-server. The
    /// `:<quant>` suffix llama-server accepts selects a GGUF quantization and
    /// is rejected; MLX checkpoints carry their quantization in the repository
    /// name (`mlx-community/Qwen3-4B-4bit`).
    #[arg(
        long = "hf-repo",
        env = "LLAMA_ARG_HF_REPO",
        value_name = "<owner>/<name>"
    )]
    hf_repo: Option<String>,

    /// HuggingFace access token used when downloading a repository.
    ///
    /// Takes precedence over the `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN`
    /// environment variables. The value is never rendered in `--help`, logged,
    /// or written to disk.
    #[arg(
        long = "hf-token",
        env = "HF_TOKEN",
        hide_env_values = true,
        value_name = "TOKEN"
    )]
    hf_token: Option<String>,

    /// Offline mode: resolve models from local caches only, never download.
    ///
    /// A repository identifier that is not already present in `./models/`, the
    /// HuggingFace cache, or the mlxcel store is an error instead of a
    /// download. Also reads `LLAMA_ARG_OFFLINE`.
    #[arg(long = "offline", default_value_t = false)]
    offline: bool,

    /// Accepted for llama-server CLI compatibility; rejected at startup
    /// (selects one GGUF file inside a repository, and MLX loads a whole
    /// SafeTensors snapshot).
    #[arg(
        long = "hf-file",
        env = "LLAMA_ARG_HF_FILE",
        value_name = "FILE",
        hide = true
    )]
    hf_file: Option<String>,

    /// Accepted for llama-server CLI compatibility; rejected at startup
    /// (mlxcel resolves models by repository identifier, not by URL).
    #[arg(
        long = "model-url",
        env = "LLAMA_ARG_MODEL_URL",
        value_name = "MODEL_URL",
        hide = true
    )]
    model_url: Option<String>,

    /// Accepted for llama-server CLI compatibility; rejected at startup
    /// (Docker Hub model repositories distribute GGUF artifacts).
    #[arg(
        long = "docker-repo",
        env = "LLAMA_ARG_DOCKER_REPO",
        value_name = "[<repo>/]<model>[:quant]",
        hide = true
    )]
    docker_repo: Option<String>,

    /// Model-store root for resolving / downloading an `owner/name` repo-id.
    ///
    /// Sets the directory that directly holds snapshots, so a repo-id resolves
    /// to / downloads at `<PATH>/<owner>/<name>` (no extra `models/` subdir).
    /// Overrides the `MLXCEL_MODELS_DIR` environment variable. No effect when
    /// the model argument is already an existing local path.
    #[arg(long = "model-store-root", value_name = "PATH")]
    model_store_root: Option<PathBuf>,

    /// Directory containing models for the router server (default: disabled)
    #[arg(long = "models-dir", env = "LLAMA_ARG_MODELS_DIR", value_name = "PATH")]
    models_dir: Option<PathBuf>,

    /// For router server, maximum number of models to load simultaneously (0 = unlimited)
    #[arg(
        long = "models-max",
        env = "LLAMA_ARG_MODELS_MAX",
        default_value_t = 4,
        value_name = "N"
    )]
    models_max: usize,

    /// For router server, whether to automatically load models
    ///
    /// Also reads `LLAMA_ARG_MODELS_AUTOLOAD` when neither this flag nor
    /// `--no-models-autoload` is on the command line
    /// (`env_fallback_models_autoload`); clap's own `env` binding would turn
    /// that variable into a hard conflict with `--no-models-autoload`.
    #[arg(
        long = "models-autoload",
        default_value_t = true,
        overrides_with = "_no_models_autoload"
    )]
    models_autoload: bool,

    /// Disable automatic model loading in router mode
    #[arg(
        long = "no-models-autoload",
        overrides_with = "models_autoload",
        hide = true
    )]
    _no_models_autoload: bool,

    /// Path to INI file containing model presets for the router server (default: disabled)
    #[arg(
        long = "models-preset",
        env = "LLAMA_ARG_MODELS_PRESET",
        value_name = "PATH"
    )]
    models_preset: Option<PathBuf>,

    /// Set model tags, comma-separated (informational, not used for routing)
    #[arg(long = "tags", env = "LLAMA_ARG_TAGS", value_name = "TAGS")]
    tags: Option<String>,

    /// Repository revision (branch, tag, or commit hash). Defaults to `main`.
    ///
    /// Resolves the HuggingFace cache snapshot for that revision, and fetches
    /// that revision on a miss. The mlxcel store is not revision-namespaced, so
    /// a repo already present there is not reused for a revision-qualified
    /// request and the request is refused rather than answered with an unknown
    /// revision; use `--model-store-root` to give each revision its own root. Not
    /// valid when the model argument is an existing local path.
    #[arg(long, value_name = "REV")]
    revision: Option<String>,

    /// Path to LoRA adapter (use comma-separated values to load multiple adapters)
    #[arg(long, visible_alias = "lora", value_name = "FNAME")]
    adapter: Option<String>,

    /// Path to LoRA adapter with user defined scaling (format: FNAME:SCALE,...) note: use comma-separated values
    #[arg(long = "lora-scaled", value_name = "FNAME:SCALE,...")]
    lora_scaled: Option<String>,

    /// Load LoRA adapters without applying them (apply later via POST /lora-adapters)
    #[arg(long = "lora-init-without-apply")]
    lora_init_without_apply: bool,

    /// Fuse LoRA adapters into the base weights at load (mlxcel-native, zero decode overhead; runtime scale changes and per-request selection are then refused)
    #[arg(long = "lora-fuse")]
    lora_fuse: bool,

    /// Model alias (shown in API responses instead of directory name)
    #[arg(short = 'a', long, env = "LLAMA_ARG_ALIAS", value_name = "NAME")]
    alias: Option<String>,

    /// Addresses to listen on, comma-separated (one ending in .sock is served as a Unix domain socket)
    #[arg(long, env = "LLAMA_ARG_HOST", default_value = "127.0.0.1")]
    host: String,

    /// Port number to listen on (0 = bind an ephemeral port; ignored when --host ends in .sock)
    #[arg(long, env = "LLAMA_ARG_PORT", default_value_t = 8080)]
    port: u16,

    /// API key for authentication; multiple keys can be given as a
    /// comma-separated list
    ///
    /// Repeatable, and every occurrence adds to the same key set, matching
    /// llama-server b10621. The value is split the way b10621 splits it: a
    /// field may be quoted to contain a comma, and whitespace is NOT trimmed,
    /// so `--api-key "a, b"` configures `a` and `" b"`.
    ///
    /// `LLAMA_API_KEY` adds to the set rather than replacing it, which is
    /// also what b10621 does (it applies environment variables first and the
    /// command line second, appending both times).
    #[arg(long = "api-key", value_name = "KEY")]
    api_key: Vec<String>,

    /// Path to a file containing API keys, one per line
    ///
    /// Lines starting with `#` are comments and blank lines are skipped;
    /// nothing else is trimmed, so trailing whitespace is part of the key.
    /// Repeatable, and `LLAMA_ARG_API_KEY_FILE` adds to the same set, matching
    /// llama-server b10621.
    #[arg(long = "api-key-file", value_name = "FNAME")]
    api_key_file: Vec<PathBuf>,

    /// Number of parallel request slots (default: -1, -1 = auto)
    ///
    /// b10621's `-1` (the default) lets the server choose; the automatic
    /// count resolves to 4 slots, which is also what upstream's auto picks,
    /// except on a discrete CUDA GPU, where it takes the largest of 64, 48,
    /// 32, 16 or 8 slots that fits the startup memory estimate.
    /// Auto also enables unified context budgeting by default: every slot can
    /// use the whole --ctx-size window, while all live sequences share that
    /// total token budget. An explicit --parallel N keeps split windows unless
    /// --kv-unified is also set.
    /// Sets the maximum concurrent decode batch for multi-client serving:
    /// batched decode amortizes the per-step weight reads across the batch,
    /// raising aggregate throughput and keeping time-to-first-token low under
    /// concurrent load. On CUDA the amortizing kernel covers decode batches
    /// of up to 7 rows; keep this at 7 or below there (see
    /// docs/CONTINUOUS_BATCHING.md). The scheduler clamps this to 1 for model
    /// families that cannot batch (SSM / hybrid / mixed-cache). Use `--parallel
    /// 1` (or `--no-batch`) to restore single-slot sequential serving. Both
    /// `--parallel` and `--n-parallel` are accepted on `mlxcel serve` and on
    /// `mlxcel-server`, so this flag parses on either binary.
    // See #725.
    #[arg(
        long,
        visible_alias = "parallel",
        env = "LLAMA_ARG_N_PARALLEL",
        default_value_t = -1,
        allow_hyphen_values = true
    )]
    n_parallel: i64,

    /// Total context budget (split across explicit slots, whole-window under auto unified; 0 = model default)
    #[arg(long, env = "LLAMA_ARG_CTX_SIZE", default_value_t = 0)]
    ctx_size: usize,

    /// Maximum tokens to predict (-1 = unlimited)
    #[arg(
        long = "n-predict",
        visible_alias = "predict",
        env = "LLAMA_ARG_N_PREDICT",
        default_value_t = -1
    )]
    n_predict: i32,

    /// Path to drafter checkpoint for server speculative decoding
    ///
    /// Accepts the mlx-lm-style `--draft-model` spelling (primary) and the
    /// llama-server-style `--model-draft` spelling (alias, matches
    /// `mlxcel-server`) so commands copied between the two binaries work
    /// unchanged.
    ///
    /// Whether the singleton (B=1) speculative burst runs is decided by an
    /// adaptive policy: the first few requests per (target, drafter,
    /// hardware, block size) pairing are profiled with measured classic-step
    /// probes, and the pairing is enabled or declined from the measured
    /// speedup. `MLXCEL_ENABLE_MTP_B1` pins the decision, and
    /// `MLXCEL_MTP_ADAPTIVE=0` restores the static per-hardware gates. See
    /// docs/CONTINUOUS_BATCHING.md and docs/environment-variables.md.
    #[arg(
        long,
        visible_alias = "model-draft",
        alias = "spec-draft-model",
        env = "LLAMA_ARG_SPEC_DRAFT_MODEL",
        value_name = "PATH"
    )]
    draft_model: Option<PathBuf>,

    /// Maximum number of draft tokens per speculation step. Accepts the
    /// b10621 canonical spelling --spec-draft-n-max and its env; the removed
    /// b10621 spellings --draft / --draft-max stay as compatibility aliases
    /// (b10621 itself errors on them), and the legacy LLAMA_ARG_DRAFT_MAX
    /// env is honored as a fallback when the canonical one is unset.
    #[arg(
        long,
        visible_alias = "draft",
        alias = "spec-draft-n-max",
        alias = "draft-n",
        env = "LLAMA_ARG_SPEC_DRAFT_N_MAX",
        default_value_t = 16
    )]
    draft_max: usize,

    /// Largest active decode batch at which a prompt-lookup or full-model
    /// sequence runs its own verify round (`--draft-kind prompt-lookup`, or a
    /// full-model `--draft-model`). Each proposing
    /// row costs one verify forward on top of the batched step, so on ticks
    /// with more concurrent rows every row takes the plain batched step and
    /// the drafter keeps observing the emitted tokens until the batch
    /// shrinks. Must be at least 1. Defaults to 2, the largest batch at which
    /// the GB10 concurrency measurement showed no aggregate loss.
    #[arg(long, value_name = "N", default_value_t = mlxcel::server::speculative_dispatch::DEFAULT_PROMPT_LOOKUP_MAX_BATCH)]
    prompt_lookup_max_batch: usize,

    /// Maximum concurrent decode sequences; explicit value keeps split --ctx-size windows
    #[arg(long, value_name = "N")]
    max_batch_size: Option<usize>,

    /// Disable continuous batching and use the legacy sequential worker.
    ///
    /// When set, requests are processed one at a time in FIFO order with no
    /// batch scheduler overhead. Equivalent to using `--max-batch-size 1` but
    /// with explicit sequential semantics and no prefill chunking.
    #[arg(long)]
    no_batch: bool,

    /// Maximum number of requests waiting in the prefill queue (default: the
    /// larger of 32 and the slot count, so one burst of `--parallel` requests
    /// is admitted)
    #[arg(long)]
    max_queue_depth: Option<usize>,

    /// Bound on the audio worker command queue; a full queue returns 503 (default: 8)
    ///
    /// Caps how many audio (speech-to-text / text-to-speech) requests may wait
    /// behind the one in flight before admission is shed, so a burst cannot grow
    /// memory without bound (each queued command holds the full audio payload).
    /// A `0` clamps to at least one queued command.
    #[arg(long, env = "MLXCEL_AUDIO_QUEUE_DEPTH", default_value_t = 8)]
    audio_queue_depth: usize,

    /// Per-request audio reply timeout in seconds; 0 falls back to the default (default: 120)
    ///
    /// A stuck or pathologically slow audio request frees its blocking thread
    /// and returns a structured 504 after this, instead of hanging the worker.
    #[arg(long, env = "MLXCEL_AUDIO_REQUEST_TIMEOUT_SECS", default_value_t = 120)]
    audio_request_timeout_secs: u64,

    /// Embedding checkpoint to serve on /v1/embeddings next to the chat model
    ///
    /// A local directory or a HuggingFace `owner/name` repo-id (resolved like
    /// `-m`). Loads on its own worker thread; `-m` keeps serving chat. When
    /// `-m` itself is an embedding checkpoint this flag must be omitted (that
    /// checkpoint is then served on /v1/embeddings and chat stays unloaded).
    /// Also reads `MLXCEL_EMBEDDING_MODEL`.
    #[arg(
        long,
        env = "LLAMA_ARG_EMBEDDING_MODEL",
        value_name = "PATH_OR_REPO_ID"
    )]
    embedding_model: Option<String>,

    /// Image-generation checkpoint to serve on /v1/images next to the chat model
    ///
    /// A local directory or a HuggingFace `owner/name` repo-id (resolved like
    /// `-m`). Loads on its own worker thread and serves
    /// POST /v1/images/generations and POST /v1/images/edits (JSON bodies, base64
    /// PNG responses); `-m` keeps serving chat. Without `-m`, the server starts
    /// image-only: this checkpoint is the served model, and chat, completion and
    /// tokenizer routes answer 501. Requests run one at a time. Startup fails
    /// when the checkpoint is not a supported image-generation family. Also
    /// reads `MLXCEL_IMAGE_MODEL`. See docs/image-generation.md.
    #[arg(long, env = "MLXCEL_IMAGE_MODEL", value_name = "PATH_OR_REPO_ID")]
    image_model: Option<String>,

    /// Music checkpoint to serve on /v1/audio/music next to the chat model
    ///
    /// A local directory or a HuggingFace `owner/name` repo-id (resolved like
    /// `-m`). Loads on its own worker thread and serves POST /v1/audio/music
    /// (JSON body, WAV response); `-m` keeps serving chat. Without `-m`, this
    /// checkpoint is the only served model, and chat, completion and tokenizer
    /// routes answer 501. Songs are made one at a time, and at most
    /// `--audio-queue-depth` requests wait. Startup fails when the checkpoint
    /// is not a supported music family. Also reads `MLXCEL_MUSIC_MODEL`. See
    /// docs/music-generation.md.
    #[arg(long, env = "MLXCEL_MUSIC_MODEL", value_name = "PATH_OR_REPO_ID")]
    music_model: Option<String>,

    /// Language model directory, for a music checkpoint that has several
    #[arg(long, value_name = "NAME", requires = "music_model")]
    music_lm_variant: Option<String>,

    /// How often the music language model repeats its loop: 1, 2 or 3 (default:
    /// the checkpoint's setting)
    #[arg(long, value_name = "N", requires = "music_model")]
    music_loop_depth: Option<usize>,

    /// Draft music tokens ahead with the checkpoint's drafter: `on`, `off`, or
    /// a length per stage such as `plan=4,score=8,music=3`, 0 to 8 each
    /// (default: on when the checkpoint has a drafter that fits)
    ///
    /// Drafting changes the speed and not how songs are distributed, but a
    /// seed can give another song than without it. Without this option a
    /// drafter that cannot be used is passed over with a warning; with it,
    /// that is an error.
    #[arg(long, value_name = "SETTING", requires = "music_model")]
    music_draft: Option<String>,

    /// Per-request music reply timeout in seconds; 0 falls back to the default
    /// (default: 1800)
    ///
    /// A request that takes longer is cancelled and answered with a 504.
    /// `--audio-request-timeout-secs` covers speech only.
    #[arg(
        long,
        env = "MLXCEL_MUSIC_REQUEST_TIMEOUT_SECS",
        default_value_t = 1800
    )]
    music_request_timeout_secs: u64,

    /// Texts per embedding forward pass (default: 16)
    ///
    /// `/v1/embeddings` sorts text inputs by token length and cuts them into
    /// micro-batches of this size, each right-padded to its longest member.
    #[arg(long, env = "MLXCEL_EMBEDDING_BATCH_SIZE", default_value_t = 16)]
    embedding_batch_size: usize,

    /// Token cap per embedding input (default: derived from the checkpoint)
    ///
    /// Lowers the limit derived from `sentence_bert_config.json`,
    /// `tokenizer_config.json` and `config.json` (hard cap 8192). Longer
    /// inputs are truncated from the right, keeping a trailing special token.
    #[arg(long, env = "MLXCEL_EMBEDDING_MAX_LENGTH", value_name = "N")]
    embedding_max_length: Option<usize>,

    /// Bound on each embedding/reranking worker command queue; a full queue returns 503 (default: 8)
    #[arg(long, env = "MLXCEL_EMBEDDING_QUEUE_DEPTH", default_value_t = 8)]
    embedding_queue_depth: usize,

    /// Per-request embedding/reranking reply timeout in seconds; 0 uses the default (default: 120)
    #[arg(
        long,
        env = "MLXCEL_EMBEDDING_REQUEST_TIMEOUT_SECS",
        default_value_t = 120
    )]
    embedding_request_timeout_secs: u64,

    /// Reranker checkpoint to serve on /v1/rerank next to the chat model
    ///
    /// A local directory or a HuggingFace `owner/name` repo-id (resolved like
    /// `-m`). Loads on its own worker thread; `-m` keeps serving chat. A
    /// one-label `ForSequenceClassification` cross-encoder is also detected
    /// from `-m` alone; the Qwen3 and Qwen3-VL generative rerankers are
    /// indistinguishable from chat checkpoints and are only reachable through
    /// this flag. Naming the same directory in `-m` and here serves that one
    /// checkpoint as a reranker and leaves chat unloaded. Also reads
    /// `MLXCEL_RERANKER_MODEL`.
    #[arg(long, env = "LLAMA_ARG_RERANKER_MODEL", value_name = "PATH_OR_REPO_ID")]
    reranker_model: Option<String>,

    /// Decision checkpoint to serve on /v1/decisions next to the chat model
    ///
    /// A local directory or a HuggingFace `owner/name` repo-id (resolved like
    /// `-m`). Loads on its own worker thread and answers typed questions
    /// (`choice`, `score`, `bool`, `multi_label`) with calibrated
    /// probabilities; `-m` keeps serving chat. A decision model is never
    /// served through `-m`. A load failure, including a checkpoint that is not
    /// a decision model, is a startup error. Queue depth and timeout use the
    /// `--embedding-*` worker flags. Also reads `MLXCEL_DECISION_MODEL`. See
    /// docs/decisions.md.
    #[arg(long, env = "MLXCEL_DECISION_MODEL", value_name = "PATH_OR_REPO_ID")]
    decision_model: Option<String>,

    /// Query/document pairs per rerank forward pass (0 = the reranker kind's default)
    ///
    /// `/v1/rerank` scores documents in micro-batches of this size. The
    /// default is 8 for a text reranker and 2 for the multimodal one, whose
    /// rows each carry a full image's worth of visual tokens.
    #[arg(
        long,
        env = "MLXCEL_RERANK_BATCH_SIZE",
        default_value_t = 0,
        value_name = "N"
    )]
    rerank_batch_size: usize,

    /// Prefill chunk size in tokens (0 = disabled).
    ///
    /// Long prompts are broken into chunks of this size and decode steps are
    /// interleaved between chunks to prevent latency spikes for active
    /// sequences. [default: 2048 when no other sequence is decoding, 512 when
    /// one is; MLXCEL_PREFILL_CHUNK overrides]
    #[arg(long)]
    prefill_chunk_size: Option<usize>,

    /// Decode ticks a parked chunked prefill yields before it is granted one.
    ///
    /// A prompt longer than `--prefill-chunk-size` admitted next to a busy
    /// decode batch runs one chunk and is then parked. This bounds how long it
    /// stays parked: after N consecutive decode ticks the next tick is granted
    /// to the prefill, so a C-chunk prompt reaches its first token within
    /// `C * (N + 1)` ticks however long the batch keeps decoding. The price is
    /// paid by the decoding streams, whose mean inter-token latency during that
    /// window rises by roughly one chunk forward per N decode steps, so this is
    /// the TTFT-versus-ITL dial: lower is faster to first token and noisier for
    /// everyone else. `0` disables the grant and restores the earlier
    /// behaviour, in which a parked prefill waits for the batch to drain and
    /// its time to first token has no bound. Env:
    /// `MLXCEL_PREFILL_GRANT_INTERVAL` (the flag wins).
    // See #1011.
    #[arg(long, value_name = "N")]
    prefill_grant_interval: Option<usize>,

    /// Per-step token budget, vLLM's `max_num_batched_tokens`.
    ///
    /// When set, every scheduler step decodes each running sequence one token
    /// and spends the rest of the N tokens on prefill in the same step: first
    /// the parked chunked prompt, then queued prompts in arrival order, up to
    /// `--max-batch-prefill` prompts and at most `--prefill-chunk-size` tokens
    /// per prompt. Admission no longer waits for a parked prefill, and
    /// `--prefill-grant-interval` is ignored. Unset (the default on every
    /// backend) keeps the decode/prefill tick alternation. Not applied with
    /// `--parallel 1`, speculative decoding, or the request-memory admission
    /// policy. Env: `MLXCEL_MAX_NUM_BATCHED_TOKENS` (the flag wins).
    // See #3670.
    #[arg(long, env = "MLXCEL_MAX_NUM_BATCHED_TOKENS", value_name = "N")]
    max_num_batched_tokens: Option<usize>,

    /// Prefill batch size [llama-server alias for --prefill-chunk-size]
    #[arg(
        short = 'b',
        long = "batch-size",
        env = "LLAMA_ARG_BATCH",
        value_name = "N"
    )]
    batch_size: Option<usize>,

    /// Physical micro-batch size [not applicable on Apple Silicon unified memory; ignored]
    #[arg(long = "ubatch-size", env = "LLAMA_ARG_UBATCH", value_name = "N")]
    ubatch_size: Option<usize>,

    /// Enable preemptive eviction of lower-priority sequences
    ///
    /// When enabled and the batch is full, a high-priority incoming
    /// request may evict a lower-priority active sequence (which will
    /// be re-queued for re-prefill).
    #[arg(long)]
    enable_preemption: bool,

    /// Enable experimental VLM (image/audio) prompt-prefix cache sharing
    /// (default off). When on, multimodal chat requests may adopt and donate
    /// KV prefixes for multi-turn same-image conversations (the prefilled
    /// suffix is the newly-appended text turn). Text-only and non-VLM behavior
    /// is unchanged. Also reads `MLXCEL_ENABLE_VLM_PREFIX_CACHE` (true/false/1/0).
    #[arg(
        long = "enable-vlm-prefix-cache",
        env = "MLXCEL_ENABLE_VLM_PREFIX_CACHE"
    )]
    enable_vlm_prefix_cache: bool,

    /// External prefix KV tier flags (`--external-prefix-*`).
    // See #3699.
    #[command(flatten)]
    external_prefix: mlxcel::distributed::external_prefix::config::ExternalPrefixArgs,

    /// Comma-separated list of allowed CORS origins (e.g.
    /// `https://app.example.com,https://admin.example.com`). When set,
    /// the server restricts cross-origin requests to exactly these origins
    /// instead of the default permissive policy that reflects any origin.
    /// Unset (default) keeps the permissive behavior. Only affects the
    /// browser-reachable TCP HTTP listener. Also reads
    /// `MLXCEL_ALLOWED_ORIGINS` after parsing: `--cors-origins` on the
    /// command line makes it ignored, and setting it together with
    /// `LLAMA_ARG_CORS_ORIGINS` is a startup error.
    // See #2664.
    #[arg(
        long = "allowed-origins",
        value_delimiter = ',',
        value_name = "ORIGINS"
    )]
    allowed_origins: Vec<String>,

    /// Lines from the `env_fallback_*` helpers (a warning about an invalid
    /// or ignored environment variable, or the INFO line saying a flag took
    /// precedence over one), collected by `run_serve` before logging exists
    /// and logged at their own level by `start_server`.
    /// Not a command-line argument.
    // See #2664, #2697.
    #[arg(skip)]
    startup_notices: Vec<mlxcel::server::StartupNotice>,

    /// Preemption policy: "longest-first" (default) or "lowest-priority"
    ///
    /// Controls which active sequence is evicted when preemption is
    /// triggered. "longest-first" evicts the sequence with the most
    /// generated tokens; "lowest-priority" evicts the lowest-priority
    /// sequence (ties broken by longest).
    #[arg(long, default_value = "longest-first")]
    preemption_policy: String,

    /// Maximum number of waiting requests to prefill together (default: 4)
    ///
    /// When two or more requests wait, the scheduler takes up to this many
    /// into one prefill window, unless the first prompt is longer than half
    /// the `--max-batch-prefill-tokens` cap. Model families with batched
    /// prefill can run the window's uncached text prompts as one padded
    /// forward pass, which lowers time-to-first-token under concurrent
    /// arrivals. Other families take just as many requests and run one
    /// forward pass per prompt.
    ///
    /// Prompts in a window are not split into `--prefill-chunk-size` pieces,
    /// so this setting can change greedy text. Set to 1 to prefill waiting
    /// requests one at a time. Batches that speculative decoding forms are
    /// not limited by this setting.
    ///
    /// With `--max-num-batched-tokens`, this is also the largest number of
    /// prompts prefilled in one step, including one that an earlier step left
    /// unfinished.
    ///
    /// Models that pad prompts of different lengths into one pass (Gemma 4,
    /// Llama 3 and Qwen 3 among them) raise the default to 64 requests and
    /// the token cap to 16384 when both are left at their defaults. An
    /// explicit 4 counts as the default; `MLXCEL_PREFILL_COHORT_CAPS=0` keeps
    /// the lower defaults.
    #[arg(long, default_value_t = 4)]
    max_batch_prefill: usize,

    /// Cap on the transient memory of a single batched prefill.
    ///
    /// The batched-prefill path pads every prompt in a window to the longest
    /// prompt L, and some model families also build a stacked `[B, L, L]` FP32
    /// attention mask, an O(B*L^2) transient. This caps the window by total
    /// padded tokens (rows * L): prompts past the budget wait for a later
    /// tick, and one longer than half the budget prefills on its own in
    /// chunks. Unset derives `2 * max_batch_prefill * min(prefill_chunk_size,
    /// 512)` (2 * 4 * 512 = 4096), or 16384 for a model that raises the
    /// `--max-batch-prefill` default. `0` disables the cap.
    /// `MLXCEL_MAX_BATCH_PREFILL_TOKENS` applies when this flag is not given.
    // See #715.
    #[arg(long)]
    max_batch_prefill_tokens: Option<usize>,

    /// Maximum KV cache size for plain (non-sliding) caches (0 = unbounded, the default).
    ///
    /// When set to `N > 0`, the batch scheduler caps each per-sequence plain
    /// `KVCache` to `N` tokens by dropping the oldest entries once `offset`
    /// exceeds the bound. Sliding-window models (Gemma 3/4, Exaone 4,
    /// RecurrentGemma, Step 3.5, gpt-oss) keep their model-specific window.
    /// Not supported with Turbo KV quantization.
    /// Also reads `LLAMA_ARG_MAX_KV_SIZE`.
    #[arg(
        long = "max-kv-size",
        env = "LLAMA_ARG_MAX_KV_SIZE",
        default_value_t = 0,
        value_name = "N"
    )]
    max_kv_size: usize,

    /// Paged KV-cache pool block budget: `auto` (default), a byte count, or `none`.
    ///
    /// Bounds the unified paged KV cache so the server evicts cold
    /// cross-request prompt prefixes (then preempts running sequences) instead
    /// of growing the pool without limit. `auto` derives the cap from the
    /// memory estimate (`(available - weights - activation) / per-block bytes`);
    /// a raw byte count (e.g. `8589934592` for 8 GiB) sets an explicit cap;
    /// `none` / `0` leaves the pool unbounded. Only affects pool-backed (Fp16,
    /// dense-natural-backend) models under the paged decode backend (the
    /// `--n-parallel > 1` default). Model-owned and quantized families keep
    /// dense caches and ignore it. Defaults to `auto` so the batched-decode
    /// default is memory-guarded. On CUDA with the startup memory plan, a byte
    /// count caps the planned KV budget and keeps the plan. Also reads
    /// `MLXCEL_KV_CACHE_BUDGET`.
    // See #4313.
    #[arg(
        long = "kv-cache-budget",
        env = "MLXCEL_KV_CACHE_BUDGET",
        value_name = "BYTES|auto|none",
        default_value = "auto",
        value_parser = parse_kv_cache_budget
    )]
    kv_cache_budget: Option<mlxcel::memory_estimate::PagedBudgetDirective>,

    /// Fraction of the paged KV block budget a prefill admission keeps free
    /// for running rows to keep decoding, in `0.0..=0.5`.
    ///
    /// Under a tight `--kv-cache-budget`, admitting a request into exactly the
    /// free blocks leaves the decoding rows no room to grow, so the next decode
    /// ticks preempt them and they re-prefill from scratch. With a watermark,
    /// admission waits until the free blocks cover the request plus this share
    /// of the budget, evicting cold prompt-cache prefixes (and, for a
    /// higher-priority request, preempting strictly lower-priority rows) to
    /// make that room. It applies only
    /// while rows are decoding, so a request that fits the budget is never
    /// refused. `0` disables it. Ignored without a block budget. Defaults to
    /// 0.01. Also reads `MLXCEL_KV_ADMISSION_WATERMARK`.
    // See #2088.
    #[arg(
        long = "kv-admission-watermark",
        env = "MLXCEL_KV_ADMISSION_WATERMARK",
        value_name = "FRACTION",
        value_parser = mlxcel::server::parse_kv_admission_watermark
    )]
    kv_admission_watermark: Option<f64>,

    /// Share of device memory the CUDA server plans for at startup,
    /// in `(0, 1]`, named after vLLM's option. After the weights
    /// load, the server profiles one prefill and sizes the paged KV pool from
    /// `utilization * total - (weights + activation peak + cache limit)`,
    /// bounded by free memory, and refuses to start when `--parallel`
    /// sequences at the per-slot context do not fit. Read with
    /// `--kv-cache-budget auto` or a byte count, which caps the planned KV
    /// budget; not read with `none`. CUDA only: Metal and ROCm ignore
    /// it. Defaults to 0.90. Also reads `MLXCEL_GPU_MEMORY_UTILIZATION`.
    // See #3664, #4313.
    #[arg(
        long = "gpu-memory-utilization",
        env = "MLXCEL_GPU_MEMORY_UTILIZATION",
        value_name = "FRACTION",
        value_parser = mlxcel::server::memory_plan::parse_gpu_memory_utilization
    )]
    gpu_memory_utilization: Option<f64>,

    /// Maximum number of responses persisted by the OpenAI
    /// `/v1/responses` store (in-memory). `0` disables persistence
    /// entirely, in which case `GET /v1/responses/:id` and
    /// `previous_response_id` chaining return 400.
    /// Also reads `LLAMA_ARG_RESPONSES_STORE_MAX_ENTRIES`.
    #[arg(
        long = "responses-store-max-entries",
        env = "LLAMA_ARG_RESPONSES_STORE_MAX_ENTRIES",
        default_value_t = 1024,
        value_name = "N"
    )]
    responses_store_max_entries: usize,

    /// Approximate byte budget for the OpenAI `/v1/responses` store.
    /// `0` keeps response storage enabled but immediately evicts every stored
    /// response. Also reads `MLXCEL_RESPONSES_STORE_MAX_BYTES`.
    #[arg(
        long = "responses-store-max-bytes",
        env = "MLXCEL_RESPONSES_STORE_MAX_BYTES",
        default_value_t = mlxcel::server::responses_store::DEFAULT_RESPONSES_STORE_MAX_BYTES,
        value_name = "BYTES"
    )]
    responses_store_max_bytes: usize,

    /// TTL (seconds) for in-memory Responses-API response
    /// entries. `0` disables TTL, entries are evicted only when the
    /// max-entries cap is hit.
    /// Also reads `LLAMA_ARG_RESPONSES_STORE_TTL_SECS`.
    #[arg(
        long = "responses-store-ttl-secs",
        env = "LLAMA_ARG_RESPONSES_STORE_TTL_SECS",
        default_value_t = 3600,
        value_name = "SECS"
    )]
    responses_store_ttl_secs: u64,

    /// Maximum number of concurrently active `background: true` Responses
    /// API jobs. Each active job holds one generation thread. `0` disables
    /// background mode. Also reads `MLXCEL_RESPONSES_BACKGROUND_MAX_JOBS`.
    #[arg(
        long = "responses-background-max-jobs",
        env = "MLXCEL_RESPONSES_BACKGROUND_MAX_JOBS",
        default_value_t = mlxcel::server::responses_store::DEFAULT_RESPONSES_BACKGROUND_MAX_JOBS,
        value_name = "N"
    )]
    responses_background_max_jobs: usize,

    /// Seconds a finished `background: true` response created with
    /// `store: false` stays readable by polling. It is never readable through
    /// `previous_response_id`. Must be at least 1. Also reads
    /// `MLXCEL_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS`.
    #[arg(
        long = "responses-background-ephemeral-ttl-secs",
        env = "MLXCEL_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS",
        default_value_t = mlxcel::server::responses_store::DEFAULT_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS,
        value_parser = clap::value_parser!(u64).range(1..),
        value_name = "SECS"
    )]
    responses_background_ephemeral_ttl_secs: u64,

    /// Byte budget of the replayable event log of one `background: true`
    /// Responses API response created with `stream: true`. The oldest events
    /// are dropped when it is full. `0` refuses `stream: true` on background
    /// responses. Also reads `MLXCEL_RESPONSES_BACKGROUND_EVENT_LOG_BYTES`.
    #[arg(
        long = "responses-background-event-log-bytes",
        env = "MLXCEL_RESPONSES_BACKGROUND_EVENT_LOG_BYTES",
        default_value_t = mlxcel::server::responses_store::DEFAULT_RESPONSES_BACKGROUND_EVENT_LOG_BYTES,
        value_name = "BYTES"
    )]
    responses_background_event_log_bytes: usize,

    /// Maximum number of conversation transcripts persisted
    /// for the OpenAI Responses API `conversation` field. `0` disables
    /// the conversation store; requests referencing `conversation` are
    /// still accepted but operate against an empty transcript.
    /// Also reads `LLAMA_ARG_CONVERSATION_STORE_MAX_ENTRIES`.
    #[arg(
        long = "conversation-store-max-entries",
        env = "LLAMA_ARG_CONVERSATION_STORE_MAX_ENTRIES",
        default_value_t = 256,
        value_name = "N"
    )]
    conversation_store_max_entries: usize,

    /// Approximate byte budget for conversation transcripts.
    /// `0` keeps the conversation store enabled but immediately evicts every
    /// transcript. Also reads `MLXCEL_CONVERSATION_STORE_MAX_BYTES`.
    #[arg(
        long = "conversation-store-max-bytes",
        env = "MLXCEL_CONVERSATION_STORE_MAX_BYTES",
        default_value_t = mlxcel::server::conversation_store::DEFAULT_CONVERSATION_STORE_MAX_BYTES,
        value_name = "BYTES"
    )]
    conversation_store_max_bytes: usize,

    /// TTL (seconds) for conversation transcript entries.
    /// `0` disables TTL.
    /// Also reads `LLAMA_ARG_CONVERSATION_STORE_TTL_SECS`.
    #[arg(
        long = "conversation-store-ttl-secs",
        env = "LLAMA_ARG_CONVERSATION_STORE_TTL_SECS",
        default_value_t = 3600,
        value_name = "SECS"
    )]
    conversation_store_ttl_secs: u64,

    /// HTTP socket read/write timeout in seconds (llama-server `--timeout`)
    ///
    /// Bounds how long one socket read or write may block, matching
    /// llama-server b10621 and its 3600-second default. It does NOT cancel a
    /// slow generation: that is `--decode-timeout`.
    ///
    /// BREAKING: `--timeout` / `LLAMA_ARG_TIMEOUT` used to be the decode
    /// watchdog, with a 600-second default. A command line that
    /// relied on the old meaning should now pass `--decode-timeout`.
    // See #1432.
    #[arg(
        long,
        env = "LLAMA_ARG_TIMEOUT",
        default_value_t = 3600,
        value_name = "N"
    )]
    timeout: u64,

    /// Per-request decode watchdog in seconds (mlxcel-native)
    ///
    /// Cancels a request whose generation stops producing tokens. This is the
    /// control `--timeout` used to carry; the default is unchanged.
    /// Also reads `MLXCEL_DECODE_TIMEOUT`.
    // See #1432.
    #[arg(
        long = "decode-timeout",
        env = "MLXCEL_DECODE_TIMEOUT",
        default_value_t = 600,
        value_name = "N"
    )]
    decode_timeout: u64,

    /// Seconds without scheduler progress before /health returns 503 (0 disables)
    #[arg(
        long,
        env = "MLXCEL_STALL_TIMEOUT",
        default_value_t = 0,
        value_name = "SECONDS"
    )]
    stall_timeout: u64,

    /// Seconds live connections get to finish after SIGTERM or SIGINT
    ///
    /// On the first signal the server stops accepting, lets in-flight
    /// responses (streams included) complete, aborts what is still open at
    /// this deadline, joins its model workers and exits 0. `0` aborts in-flight
    /// connections at once. A second signal exits 1 without draining. Also
    /// reads `MLXCEL_SHUTDOWN_TIMEOUT`.
    ///
    /// With `--node-role decode` it also bounds, up to 90 seconds, the streams
    /// decoded for the router, and with `--node-role prefill`, up to 30
    /// seconds, the prompt being computed.
    // See #3483.
    #[arg(
        long = "shutdown-timeout",
        env = "MLXCEL_SHUTDOWN_TIMEOUT",
        default_value_t = mlxcel::server::transport::DEFAULT_SHUTDOWN_TIMEOUT_SECS,
        value_name = "SECONDS"
    )]
    shutdown_timeout: u64,

    /// Prefix path the server serves from, without the trailing slash
    ///
    /// `--api-prefix /llama` moves every route under `/llama`, so
    /// `/v1/chat/completions` becomes `/llama/v1/chat/completions`. Matching
    /// llama-server b10621, the public health endpoints are recognised by
    /// their unprefixed paths, so `/llama/health` requires authentication when
    /// an API key is configured. Also reads `LLAMA_ARG_API_PREFIX`.
    #[arg(
        long = "api-prefix",
        env = "LLAMA_ARG_API_PREFIX",
        default_value = "",
        value_name = "PREFIX"
    )]
    api_prefix: String,

    /// Server SSE ping interval in seconds (-1 = disabled)
    ///
    /// Interval between SSE comment pings emitted while a stream stays silent,
    /// which is what keeps a reverse proxy from dropping a long prefill. Also
    /// reads `LLAMA_ARG_SSE_PING_INTERVAL`.
    #[arg(
        long = "sse-ping-interval",
        env = "LLAMA_ARG_SSE_PING_INTERVAL",
        default_value_t = 30,
        value_name = "N",
        allow_negative_numbers = true
    )]
    sse_ping_interval: i64,

    /// Number of threads used to process HTTP requests (-1 = automatic)
    ///
    /// mlxcel serves HTTP on a Tokio runtime, so this sizes the runtime's
    /// worker threads. `-1` uses llama-server b10621's own formula,
    /// `max(--parallel + 4, cores - 1)`. Also reads `LLAMA_ARG_THREADS_HTTP`.
    #[arg(
        long = "threads-http",
        env = "LLAMA_ARG_THREADS_HTTP",
        default_value_t = -1,
        value_name = "N",
        allow_negative_numbers = true
    )]
    threads_http: i64,

    /// Allow multiple sockets to bind to the same port (SO_REUSEPORT)
    ///
    /// Also reads `LLAMA_ARG_REUSE_PORT`.
    #[arg(long = "reuse-port")]
    reuse_port: bool,

    /// Path to a file with a PEM-encoded SSL certificate
    ///
    /// Serves HTTPS instead of HTTP. Must be given together with
    /// `--ssl-key-file`. Also reads `LLAMA_ARG_SSL_CERT_FILE`.
    #[arg(
        long = "ssl-cert-file",
        env = "LLAMA_ARG_SSL_CERT_FILE",
        value_name = "FNAME"
    )]
    ssl_cert_file: Option<PathBuf>,

    /// Path to a file with a PEM-encoded SSL private key
    ///
    /// Must be given together with `--ssl-cert-file`. Also reads
    /// `LLAMA_ARG_SSL_KEY_FILE`.
    #[arg(
        long = "ssl-key-file",
        env = "LLAMA_ARG_SSL_KEY_FILE",
        value_name = "FNAME"
    )]
    ssl_key_file: Option<PathBuf>,

    /// Allowed origins for CORS (default: `*`)
    ///
    /// Follows llama-server v1.2.0: `*` allows every origin, `localhost`
    /// allows same-origin requests only, and any other value is a
    /// comma-separated list of allowed origins. Unless the value is `*`, other
    /// cross-origin requests are refused with 403. The mlxcel-native
    /// `--allowed-origins` only sets the response header; the two are
    /// mutually exclusive on the command line. Also reads
    /// `LLAMA_ARG_CORS_ORIGINS` after parsing: `--allowed-origins` on
    /// the command line makes it ignored, and setting it together with
    /// `MLXCEL_ALLOWED_ORIGINS` is a startup error.
    // See #2664.
    #[arg(
        long = "cors-origins",
        default_value = "*",
        value_name = "ORIGINS",
        conflicts_with = "allowed_origins"
    )]
    cors_origins: String,

    /// Comma-separated list of allowed methods for CORS
    ///
    /// Sent as `Access-Control-Allow-Methods` on a preflight. Also reads
    /// `LLAMA_ARG_CORS_METHODS`.
    #[arg(
        long = "cors-methods",
        env = "LLAMA_ARG_CORS_METHODS",
        default_value = "GET, POST, DELETE, OPTIONS",
        value_name = "METHODS"
    )]
    cors_methods: String,

    /// Comma-separated list of allowed headers for CORS
    ///
    /// Sent as `Access-Control-Allow-Headers` on a preflight. Also reads
    /// `LLAMA_ARG_CORS_HEADERS`.
    #[arg(
        long = "cors-headers",
        env = "LLAMA_ARG_CORS_HEADERS",
        default_value = "*",
        value_name = "HEADERS"
    )]
    cors_headers: String,

    /// Whether to allow credentials for CORS (default: enabled)
    ///
    /// With this enabled and `--cors-origins *` (the default), the `Origin`
    /// header is echoed back and credentials are always allowed, matching
    /// llama-server b10621. Also reads `LLAMA_ARG_CORS_CREDENTIALS`.
    #[arg(
        long = "cors-credentials",
        default_value_t = true,
        overrides_with = "_no_cors_credentials"
    )]
    cors_credentials: bool,

    /// Disable CORS credentials (llama-server `--no-cors-credentials`)
    #[arg(
        long = "no-cors-credentials",
        overrides_with = "cors_credentials",
        hide = true
    )]
    _no_cors_credentials: bool,

    /// Override chat template (Jinja2 template string)
    #[arg(long, env = "LLAMA_ARG_CHAT_TEMPLATE", value_name = "TEMPLATE")]
    chat_template: Option<String>,

    /// Path to chat template file
    #[arg(long, env = "LLAMA_ARG_CHAT_TEMPLATE_FILE", value_name = "PATH")]
    chat_template_file: Option<PathBuf>,

    /// Alias emitted next to reasoning_content on Chat Completions responses
    #[arg(
        long = "reasoning-alias-field",
        env = "MLXCEL_REASONING_ALIAS_FIELD",
        default_value_t = mlxcel::server::ReasoningAliasField::default(),
        value_name = "none|reasoning"
    )]
    reasoning_alias_field: mlxcel::server::ReasoningAliasField,

    /// Enable /slots endpoint
    #[arg(long = "slots", default_value_t = true, overrides_with = "_no_slots")]
    slots: bool,

    /// Disable /slots endpoint
    #[arg(long = "no-slots", overrides_with = "slots", hide = true)]
    _no_slots: bool,

    /// Enable /props endpoint
    ///
    /// Also reads `LLAMA_ARG_ENDPOINT_PROPS`.
    #[arg(long)]
    props: bool,

    /// Enable /metrics endpoint
    ///
    /// Also reads `LLAMA_ARG_ENDPOINT_METRICS`.
    #[arg(long)]
    metrics: bool,

    /// Enable authenticated GET/PATCH /v1/settings endpoints
    #[arg(long = "settings")]
    settings: bool,

    /// b10621 `--sleep-idle-seconds`: sleep after this many idle seconds,
    /// freeing the model until the next request wakes it (-1 disables).
    #[arg(
        long = "sleep-idle-seconds",
        value_name = "SECONDS",
        default_value_t = -1,
        allow_negative_numbers = true,
        hide = true
    )]
    sleep_idle_seconds: i64,

    /// Path to save slot kv cache (default: disabled)
    #[arg(
        long = "slot-save-path",
        env = "LLAMA_ARG_SLOT_SAVE_PATH",
        value_name = "PATH"
    )]
    slot_save_path: Option<PathBuf>,

    /// Enable model warmup on startup
    #[arg(long = "warmup", overrides_with = "_no_warmup", default_value_t = true)]
    warmup: bool,

    /// Disable model warmup on startup
    #[arg(long = "no-warmup", overrides_with = "warmup", hide = true)]
    _no_warmup: bool,

    // Default sampling parameters.
    /// Default sampling temperature
    #[arg(
        long = "temp",
        visible_alias = "temperature",
        env = "LLAMA_ARG_TEMPERATURE",
        default_value_t = 0.8
    )]
    temp: f32,

    /// Default top-K sampling
    #[arg(long, env = "LLAMA_ARG_TOP_K", default_value_t = 40)]
    top_k: i32,

    /// Default top-P (nucleus) sampling
    #[arg(long, env = "LLAMA_ARG_TOP_P", default_value_t = 0.95)]
    top_p: f32,

    /// Default min-P sampling
    #[arg(long, env = "LLAMA_ARG_MIN_P", default_value_t = 0.05)]
    min_p: f32,

    /// Default locally typical sampling, parameter p (1.0 = disabled)
    #[arg(
        long = "typical",
        alias = "typical-p",
        value_name = "N",
        default_value_t = 1.0
    )]
    typical_p: f32,

    /// Default top-n-sigma sampling (-1.0 or 0.0 = disabled, b10621 sentinel)
    #[arg(
        long = "top-nsigma",
        alias = "top-n-sigma",
        value_name = "N",
        default_value_t = -1.0,
        allow_negative_numbers = true
    )]
    top_n_sigma: f32,

    /// Default XTC removal probability (0.0 = disabled)
    #[arg(long = "xtc-probability", value_name = "N", default_value_t = 0.0)]
    xtc_probability: f32,

    /// Default XTC probability threshold (values above 0.5 make XTC inert)
    #[arg(long = "xtc-threshold", value_name = "N", default_value_t = 0.1)]
    xtc_threshold: f32,

    /// Suppress end-of-generation tokens so generation runs to the token budget or a stop string (b10621 --ignore-eos)
    #[arg(long = "ignore-eos")]
    ignore_eos: bool,

    /// Add a server-wide stop string, merged into every request's stop set (repeatable; b10621 -r / --reverse-prompt)
    #[arg(short = 'r', long = "reverse-prompt", value_name = "PROMPT")]
    reverse_prompt: Vec<String>,

    /// Sampler chain order. mlxcel's chain order is fixed to b10621's default; any other order is rejected at startup
    #[arg(long = "samplers", value_name = "SAMPLERS")]
    samplers: Option<String>,

    /// Sampler chain order in b10621's single-character form; same fixed order rule as --samplers
    #[arg(long = "sampler-seq", alias = "sampling-seq", value_name = "SEQUENCE")]
    sampler_seq: Option<String>,

    /// Random seed (-1 = random)
    #[arg(
        short = 's',
        long,
        default_value = "-1",
        allow_negative_numbers = true,
        value_parser = mlxcel::server::cli_input::parse_seed_arg
    )]
    seed: i128,

    /// Default repetition penalty lookback window
    #[arg(long, default_value_t = 64)]
    repeat_last_n: usize,

    /// Default repetition penalty multiplier
    #[arg(long, env = "LLAMA_ARG_REPEAT_PENALTY", default_value_t = 1.0)]
    repeat_penalty: f32,

    /// Default presence penalty
    #[arg(long, env = "LLAMA_ARG_PRESENCE_PENALTY", default_value_t = 0.0)]
    presence_penalty: f32,

    /// Default frequency penalty
    #[arg(long, env = "LLAMA_ARG_FREQUENCY_PENALTY", default_value_t = 0.0)]
    frequency_penalty: f32,

    // DRY sampling parameters.
    /// DRY penalty multiplier (0.0 = disabled)
    #[arg(long, default_value_t = 0.0)]
    dry_multiplier: f32,

    /// DRY exponential base
    #[arg(long, default_value_t = 1.75)]
    dry_base: f32,

    /// DRY minimum match length before penalty
    #[arg(long, default_value_t = 2)]
    dry_allowed_length: usize,

    /// DRY lookback window (0 = disable DRY, matching b10621; negatives
    /// rejected at parse time exactly as b10621 does)
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(i32).range(0..))]
    dry_penalty_last_n: i32,

    /// DRY sequence breaker strings (default: "\n", ":", "\"", "*"; "none" = no breakers)
    ///
    /// Sets the server-wide default that a request without its own
    /// `dry_sequence_breakers` field inherits; a request that sends the field
    /// overrides it. When the flag is absent, b10621's default breaker set
    /// (`\n`, `:`, `"`, `*`) applies; giving the flag replaces that default
    /// with exactly the given values, and the sentinel value `none` runs DRY
    /// with no breakers at all, both matching b10621.
    ///
    /// A breaker no longer has to encode to one token: breaker token data is
    /// derived by scanning the vocabulary for tokens whose decoded text
    /// carries the breaker string (upstream's
    /// `get_overlapping_token_sequences`), so multi-character and
    /// multi-token breakers work as they do in b10621. Strings longer than
    /// 40 characters are truncated with a warning, upstream's cap. The
    /// escapes `\n`, `\t`, `\r` and `\\` are interpreted, since a shell does
    /// not expand them inside quotes; any other backslash sequence is taken
    /// literally. The value is comma-separated, so a comma cannot itself be
    /// a breaker.
    ///
    /// The singular `--dry-sequence-breaker` is the primary spelling on both
    /// server binaries, matching llama-server. The plural
    /// `--dry-sequence-breakers` is accepted as an alias on both, so no
    /// command line that worked before stops working.
    // See #1485.
    #[arg(
        long = "dry-sequence-breaker",
        visible_alias = "dry-sequence-breakers",
        value_delimiter = ','
    )]
    dry_sequence_breakers: Vec<String>,

    /// Mirostat sampling (0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0). Replaces the truncation samplers and penalties while active, as in b10621

    /// BNF-like grammar to constrain generations (see samples in grammars/ dir)
    #[arg(long = "grammar", value_name = "GRAMMAR")]
    grammar: Option<String>,

    /// file to read grammar from
    #[arg(long = "grammar-file", value_name = "FNAME")]
    grammar_file: Option<std::path::PathBuf>,

    /// JSON schema to constrain generations (https://json-schema.org/), e.g. `{}` for any JSON object For schemas w/ external $refs, use --grammar + example/json_schema_to_grammar.py instead
    #[arg(short = 'j', long = "json-schema", value_name = "SCHEMA")]
    json_schema: Option<String>,

    /// File containing a JSON schema to constrain generations (https://json-schema.org/), e.g. `{}` for any JSON object For schemas w/ external $refs, use --grammar + example/json_schema_to_grammar.py instead
    #[arg(long = "json-schema-file", value_name = "FILE")]
    json_schema_file: Option<std::path::PathBuf>,

    #[arg(long = "mirostat", value_name = "N", default_value_t = 0)]
    mirostat: i32,

    /// Mirostat learning rate, parameter eta
    #[arg(long = "mirostat-lr", value_name = "N", default_value_t = 0.1)]
    mirostat_eta: f32,

    /// Mirostat target entropy, parameter tau
    #[arg(long = "mirostat-ent", value_name = "N", default_value_t = 5.0)]
    mirostat_tau: f32,

    /// Dynamic temperature range (0.0 = disabled)
    #[arg(long = "dynatemp-range", value_name = "N", default_value_t = 0.0)]
    dynatemp_range: f32,

    /// Dynamic temperature exponent
    #[arg(long = "dynatemp-exp", value_name = "N", default_value_t = 1.0)]
    dynatemp_exponent: f32,

    /// adaptive-p: select tokens near this probability (0.0 to 1.0; negative = disabled). Runs only when the sampler list names adaptive_p, as in b10621
    #[arg(
        long = "adaptive-target",
        value_name = "N",
        default_value_t = -1.0,
        allow_negative_numbers = true
    )]
    adaptive_target: f32,

    /// adaptive-p: decay rate for target adaptation over time (0.0 to 0.99)
    #[arg(long = "adaptive-decay", value_name = "N", default_value_t = 0.9)]
    adaptive_decay: f32,

    /// Bias a token id in every request: TOKEN_ID(+/-)BIAS, e.g. 15043+1 raises token 15043, 15043-1 lowers it (repeatable; b10621 -l / --logit-bias)
    #[arg(short = 'l', long = "logit-bias", value_name = "TOKEN_ID(+/-)BIAS")]
    logit_bias: Vec<String>,

    // Logging.
    /// Enable verbose logging: every mlxcel message.
    ///
    /// Equivalent to the top `--verbosity` tier, and unconditional: a
    /// command-line `--verbose` beats `RUST_LOG`, matching b10621's `-v`.
    /// `--log-verbose` is the b10621 twin spelling.
    #[arg(short = 'v', long, visible_alias = "log-verbose")]
    verbose: bool,

    /// Disable all logging
    #[arg(long)]
    log_disable: bool,

    /// Log output file
    #[arg(long, env = "LLAMA_ARG_LOG_FILE", value_name = "PATH")]
    log_file: Option<PathBuf>,

    // Distributed inference.
    /// Path to TOML cluster configuration file for distributed inference
    #[arg(long, value_name = "PATH")]
    distributed_config: Option<std::path::PathBuf>,

    /// Role this node plays in the cluster (prefill, decode, router, pipeline_stage, tensor_parallel_rank, pipeline_tensor_parallel, hybrid).
    ///
    /// `prefill`, `decode` and `router` are the disaggregated serving roles;
    /// each requires `--serving-bind` and a cluster secret
    /// (`--cluster-secret-file` or its alternatives) and refuses to start
    /// without one. `hybrid` (the default) is single-node serving and needs
    /// neither. A running `prefill` or `decode` node answers HTTP generation
    /// requests with 503; send them to the router.
    #[arg(long, value_name = "ROLE")]
    node_role: Option<String>,

    /// Unique identifier for this node in the cluster
    #[arg(long, value_name = "ID")]
    node_id: Option<String>,

    /// Comma-separated list of peer addresses (host:port) for static discovery
    #[arg(long, value_delimiter = ',', value_name = "ADDR")]
    peers: Vec<std::net::SocketAddr>,

    /// Comma-separated prefill-node addresses. Decode nodes use this to identify
    /// accepted handoff sources; routers use it to select a prefill target.
    /// Consumed when `--node-role decode` or `--node-role router`.
    #[arg(long, value_delimiter = ',', value_name = "ADDR")]
    prefill_peers: Vec<std::net::SocketAddr>,

    /// Comma-separated decode-node addresses. Prefill nodes hand KV state to one
    /// of these targets; routers use it to route decode continuations.
    /// Consumed when `--node-role prefill` or `--node-role router`.
    #[arg(long, value_delimiter = ',', value_name = "ADDR")]
    decode_peers: Vec<std::net::SocketAddr>,

    /// This node's own bind address (host:port) for the disaggregated
    /// serving-role transport. Required for `--node-role prefill`,
    /// `--node-role decode`, and `--node-role router`: prefill nodes receive
    /// prompt frames, decode nodes receive KV handoffs, and routers receive
    /// role-result frames.
    // See #126.
    #[arg(long, value_name = "ADDR")]
    serving_bind: Option<std::net::SocketAddr>,

    /// Manual pipeline-parallel layer partition (e.g. "0-15,16-31")
    ///
    /// Specifies explicit layer ranges per pipeline stage. Each range is
    /// inclusive on both ends. When omitted, layers are auto-partitioned
    /// proportionally to device memory.
    #[arg(long = "pp-layers", value_name = "RANGES")]
    pp_layers: Option<String>,

    /// Micro-batch size for pipeline parallelism
    ///
    /// Splits incoming batches into micro-batches of this size to fill the
    /// pipeline and reduce bubble time. Smaller values improve pipeline
    /// utilization but add scheduling overhead. Default: 1.
    #[arg(long = "pp-micro-batch-size", default_value_t = 1, value_name = "N")]
    pp_micro_batch_size: usize,

    /// Zero-config pipeline bring-up: run as the coordinator of N stages.
    ///
    /// Resolves N `--pp-peer` processes (from `--cluster-peers` or their
    /// beacons with `--cluster-discovery=mdns`), pushes a stage assignment to
    /// each over the authenticated cluster handshake, and starts serving once
    /// all N committed. The coordinator runs no stage itself. See the
    /// "Zero-config bring-up" section of `docs/distributed.md`. Mutually
    /// exclusive with `--distributed-config`.
    #[arg(long = "pp-auto", value_name = "N")]
    pp_auto: Option<u32>,

    /// Zero-config pipeline bring-up: run as a stage that receives its
    /// assignment from a `--pp-auto` coordinator.
    ///
    /// Listens on `--cluster-control-addr` (announcing it by signed UDP
    /// beacon with `--cluster-discovery=mdns`), verifies the coordinator's
    /// secret, cluster name, model, and mlxcel version, then serves the
    /// assigned stage. `--distributed-config` and `--node-id` are optional;
    /// given together they skip the wait.
    #[arg(long = "pp-peer")]
    pp_peer: bool,

    /// Cluster discovery mechanism: "static" (default) or "mdns".
    ///
    /// "static" uses `--cluster-peers` on the coordinator; "mdns" has each
    /// peer send HMAC-signed UDP beacons to `--cluster-discovery-target` on
    /// `--cluster-discovery-port` (plain UDP, not DNS-SD).
    #[arg(
        long = "cluster-discovery",
        default_value = "static",
        value_name = "MODE"
    )]
    cluster_discovery: String,

    /// Human-readable cluster name for discovery and TOML header (default: `mlxcel-cluster`).
    #[arg(long = "cluster-name", value_name = "NAME")]
    cluster_name: Option<String>,

    /// Static peer addresses for zero-config bring-up (host:port, comma-separated).
    ///
    /// Each entry is the `--cluster-control-addr` of one `--pp-peer` process.
    #[arg(long = "cluster-peers", value_delimiter = ',', value_name = "ADDR")]
    cluster_peers: Vec<std::net::SocketAddr>,

    /// UDP port for the discovery beacon when `--cluster-discovery=mdns` (default: 49555).
    #[arg(long = "cluster-discovery-port", value_name = "PORT")]
    cluster_discovery_port: Option<u16>,

    /// Where a `--pp-peer` sends its beacons with `--cluster-discovery=mdns`.
    ///
    /// The limited broadcast (default) leaves only through the default-route
    /// interface; name a directed subnet broadcast (`192.168.1.255`) or the
    /// coordinator's IP (`127.0.0.1` for a loopback test). Peer side only.
    #[arg(
        long = "cluster-discovery-target",
        default_value = "255.255.255.255",
        value_name = "IP"
    )]
    cluster_discovery_target: std::net::IpAddr,

    /// Cluster control address (host:port): the coordinator's control bind
    /// address on `--pp-auto` (default: the `--host` IP on port 19000), the
    /// stage listen address on `--pp-peer` (required with a concrete port for
    /// static discovery, `0.0.0.0:0` by default for mdns).
    #[arg(long = "cluster-control-addr", value_name = "ADDR")]
    cluster_control_addr: Option<std::net::SocketAddr>,

    /// Output path for the cluster TOML this process writes (coordinator
    /// default `.mlxcel/cluster.toml`, peer default `.mlxcel/cluster-<node-id>.toml`).
    #[arg(long = "cluster-config-out", value_name = "PATH")]
    cluster_config_out: Option<PathBuf>,

    /// File holding the pre-shared cluster secret (at least 16 bytes).
    ///
    /// Required by every distributed role: the pipeline roles and the
    /// disaggregated `--node-role prefill`, `decode` and `router` roles.
    /// Precedence: this flag, then `MLXCEL_CLUSTER_SECRET_FILE`, then
    /// `MLXCEL_CLUSTER_SECRET`, then `[cluster] secret_file` in the cluster
    /// TOML. See `docs/distributed.md`.
    #[arg(long = "cluster-secret-file", value_name = "PATH")]
    cluster_secret_file: Option<PathBuf>,

    /// Plan the cluster topology and emit the TOML without starting workers.
    #[arg(long = "dry-run", default_value_t = false)]
    dry_run: bool,

    /// Number of tensor-parallel ranks (must be a power of 2).
    ///
    /// When set to N > 1, model weights are sharded across N in-process ranks.
    /// Current multi-rank runtime support is limited to dense Llama, Qwen2/2.5,
    /// Qwen3, Qwen3.5 text, Gemma 3 text, Gemma 4 text, ERNIE 4.5, and
    /// Hunyuan v1 Dense models, plus Qwen3 MoE (experts sharded within each
    /// expert whatever `--tp-moe-mode` says).
    #[arg(long = "tp-size", default_value_t = 1, value_name = "N")]
    tp_size: usize,

    /// MoE expert sharding mode: "expert_parallel" or "within_expert"
    #[arg(
        long = "tp-moe-mode",
        default_value = "expert_parallel",
        value_name = "MODE"
    )]
    tp_moe_mode: String,

    /// Embedding sharding mode: "vocab_parallel" or "replicated".
    ///
    /// The current in-process tensor-parallel runtime requires "replicated".
    #[arg(
        long = "tp-embedding-mode",
        default_value = "replicated",
        value_name = "MODE"
    )]
    tp_embedding_mode: String,

    /// LM head sharding mode: "vocab_parallel" or "replicated".
    ///
    /// The current in-process tensor-parallel runtime requires "replicated".
    #[arg(
        long = "tp-lm-head-mode",
        default_value = "replicated",
        value_name = "MODE"
    )]
    tp_lm_head_mode: String,

    /// Decode storage backend for continuous batching.
    ///
    /// Accepted values: `auto`, `dense`, `paged`. When omitted, the server
    /// uses `MLXCEL_SERVER_DECODE_STORAGE` if set, otherwise automatic
    /// selection.
    #[arg(long = "decode-storage-backend", value_name = "BACKEND")]
    decode_storage_backend: Option<mlxcel::server::DecodeStorageBackend>,

    /// Maximum number of cached post-projection image features per loaded VLM.
    ///
    /// Multi-turn conversations that revisit the same image can reuse cached
    /// vision features and skip the vision tower + multimodal embedder on
    /// subsequent turns. `0` disables caching. Default: 20.
    #[arg(long = "vision-cache-size", default_value_t = 20, value_name = "N")]
    vision_cache_size: usize,

    /// Maximum sampled frames kept when a `video_url` block is served as
    /// ordered still images.
    ///
    /// Applies only when the loaded checkpoint has no native video path; a
    /// native video family samples through its own processor and ignores this.
    /// Values below 2 are raised to 2, so the first and last sampled frame are
    /// always kept. Also reads `MLXCEL_VIDEO_MAX_FRAMES`.
    #[arg(
        long = "video-max-frames",
        env = "MLXCEL_VIDEO_MAX_FRAMES",
        default_value_t = mlxcel::multimodal::video::DEFAULT_FALLBACK_MAX_FRAMES,
        value_name = "N"
    )]
    video_max_frames: usize,

    /// Frames-per-second the video-to-images fallback decodes a clip at when
    /// the request carries no per-`video_url` `fps` of its own.
    ///
    /// Applies only when the loaded checkpoint has no native video path. Also
    /// reads `MLXCEL_VIDEO_FPS`.
    #[arg(
        long = "video-fps",
        env = "MLXCEL_VIDEO_FPS",
        default_value_t = mlxcel::multimodal::video::DEFAULT_FPS,
        value_name = "FLOAT"
    )]
    video_fps: f64,

    /// Exact number of frames to sample from a video, overriding `--video-fps`
    /// sampling.
    ///
    /// Read by the no-native-video-path fallback and by the native-video
    /// decode, so the frames handed to the model are the requested count
    /// whenever the checkpoint can take them. Two limits still apply: on the
    /// fallback the count is capped by `--video-max-frames`, and the Gemma 4 VLM
    /// processor samples at most its own 32-frame cap regardless (a larger
    /// request is clamped and logged with a warning). Inkling pairs adjacent
    /// frames, so it ignores this flag. Also reads `MLXCEL_VIDEO_NUM_FRAMES`.
    // See #2399.
    #[arg(
        long = "video-num-frames",
        env = "MLXCEL_VIDEO_NUM_FRAMES",
        value_name = "N"
    )]
    video_num_frames: Option<usize>,

    /// Lower bound on the number of frames sampled from a video.
    ///
    /// Applied before the frame cap on the fallback and before each
    /// native-video family's own sampling. `--video-num-frames` wins when both
    /// are set, and Inkling ignores both. Also reads
    /// `MLXCEL_VIDEO_MIN_FRAMES`.
    // See #2399.
    #[arg(
        long = "video-min-frames",
        env = "MLXCEL_VIDEO_MIN_FRAMES",
        value_name = "N"
    )]
    video_min_frames: Option<usize>,

    /// Maximum encoded bytes accepted for each image input.
    ///
    /// Also reads `LLAMA_ARG_MAX_IMAGE_PAYLOAD_SIZE`.
    #[arg(
        long = "max-image-payload-size",
        env = "LLAMA_ARG_MAX_IMAGE_PAYLOAD_SIZE",
        default_value_t = mlxcel::server::DEFAULT_MAX_IMAGE_PAYLOAD_SIZE,
        value_name = "BYTES"
    )]
    max_image_payload_size: usize,

    /// Maximum number of image inputs accepted in one request.
    ///
    /// Also reads `LLAMA_ARG_MAX_IMAGES`.
    #[arg(
        long = "max-images",
        env = "LLAMA_ARG_MAX_IMAGES",
        default_value_t = mlxcel::server::DEFAULT_MAX_IMAGES_PER_REQUEST,
        value_name = "N"
    )]
    max_images_per_request: usize,

    /// Maximum decoded image width accepted by the VLM image decoder.
    #[arg(
        long = "max-image-width",
        env = "LLAMA_ARG_MAX_IMAGE_WIDTH",
        default_value_t = mlxcel::server::DEFAULT_MAX_IMAGE_WIDTH,
        value_name = "PX"
    )]
    max_image_width: u32,

    /// Maximum decoded image height accepted by the VLM image decoder.
    #[arg(
        long = "max-image-height",
        env = "LLAMA_ARG_MAX_IMAGE_HEIGHT",
        default_value_t = mlxcel::server::DEFAULT_MAX_IMAGE_HEIGHT,
        value_name = "PX"
    )]
    max_image_height: u32,

    /// Maximum decoder allocation budget for a single image.
    #[arg(
        long = "max-image-decode-alloc-bytes",
        env = "LLAMA_ARG_MAX_IMAGE_DECODE_ALLOC_BYTES",
        default_value_t = mlxcel::server::DEFAULT_MAX_IMAGE_DECODE_ALLOC_BYTES,
        value_name = "BYTES"
    )]
    max_image_decode_alloc_bytes: u64,

    /// Per-request budget for decoded video frames, in bytes.
    ///
    /// Summed over every clip in one request at the decoded size, after each
    /// native-video family downscales frames larger than its processor uses.
    /// A request over the budget is refused with a 400 before ffmpeg starts.
    /// Also reads `MLXCEL_VIDEO_MAX_DECODE_BYTES`.
    // See #3879.
    #[arg(
        long = "max-video-decode-bytes",
        env = "MLXCEL_VIDEO_MAX_DECODE_BYTES",
        default_value_t = mlxcel::server::DEFAULT_MAX_VIDEO_DECODE_BYTES,
        value_name = "BYTES"
    )]
    max_video_decode_bytes: u64,

    /// Enable experimental elastic pipeline-parallel repartitioning.
    #[arg(long = "enable-elastic-pp", default_value_t = false)]
    enable_elastic_pp: bool,

    /// Drain timeout (seconds) for elastic repartitioning.
    #[arg(
        long = "elastic-pp-drain-timeout",
        default_value_t = 120,
        value_name = "SECONDS"
    )]
    elastic_pp_drain_timeout: u64,

    /// Memory-pressure trigger fraction for elastic repartitioning.
    #[arg(
        long = "elastic-pp-pressure-fraction",
        default_value_t = 0.92,
        value_name = "FRACTION"
    )]
    elastic_pp_pressure_fraction: f64,

    /// Cool-down (seconds) between memory-pressure repartition triggers.
    #[arg(
        long = "elastic-pp-cool-down",
        default_value_t = 30,
        value_name = "SECONDS"
    )]
    elastic_pp_cool_down: u64,

    /// Enable `/metrics` and advertise this port as the scrape target.
    #[arg(long = "metrics-port", value_name = "PORT")]
    metrics_port: Option<u16>,

    /// Write chrome-tracing JSON for pipeline scheduler actions.
    #[arg(long = "debug-pp-trace", value_name = "PATH")]
    debug_pp_trace: Option<PathBuf>,

    /// Run a pre-load memory estimate; refuse to start when the model will not fit.
    ///
    /// Computes weights + KV cache + runtime activation headroom and
    /// compares the total against available unified memory before the
    /// server begins loading. When the total exceeds the available
    /// budget the process exits with a non-zero status and a clear
    /// over-budget message. Use `--force` (alias `--no-memory-check`)
    /// to bypass.
    #[arg(long, default_value_t = false)]
    estimate_memory: bool,

    /// Bypass the `--estimate-memory` preflight abort.
    ///
    /// When `--estimate-memory` would refuse to start the server
    /// because total > available, `--force` (or its alias
    /// `--no-memory-check`) downgrades the abort to a warning and
    /// continues. No-op when `--estimate-memory` is not set.
    #[arg(long = "force", alias = "no-memory-check", default_value_t = false)]
    force_memory: bool,

    // Shared TurboQuant KV-cache flag group (--cache-type-k, --cache-type-v,
    // --kv-cache-mode, --turbo-boundary-v). Defined once in
    // mlxcel::cli::turbo_args so all three binaries (mlxcel generate,
    // mlxcel serve, mlxcel-server) expose identical help text and flags.
    //
    // Placed immediately before the `lang_bias` flatten so that the
    // `KV Cache (TurboQuant) Options` heading introduced by `TurboKvCacheArgs`
    // does not bleed into sibling fields below; the next `next_help_heading`
    // (`Batch KV Quantization Options`, set on `BatchKvQuantArgs`, then
    // `Language Bias Options`, set on `LangBiasCliArgs`) takes over the
    // moment the next group is parsed.
    #[command(flatten)]
    turbo: TurboKvCacheArgs,

    /// llama-server b10621 GGML runtime, placement, and memory options
    /// (`--n-gpu-layers`, `--split-mode`, `--mlock`, `--numa`, `--rpc`, the
    /// CPU thread-pool knobs, ...). Every one is hidden and its value is
    /// classified at startup: inert values are accepted, values whose b10621
    /// meaning mlxcel cannot reproduce are rejected with a diagnostic. Defined
    /// once in `mlxcel::cli::ggml_compat_args` so both server binaries accept
    /// exactly the same set.
    // See #1445.
    #[command(flatten)]
    ggml_compat: GgmlCompatArgs,

    /// b10621 speculative compatibility surface, defined once in
    /// `mlxcel::cli::spec_compat_args` so both server binaries accept the
    /// same spellings and classify the same values.
    // See #1433.
    #[command(flatten)]
    spec_compat: SpecCompatArgs,

    /// llama-server b10621 chat-template, reasoning, and output-parsing
    /// options (`--reasoning`, `--reasoning-format`, `--skip-chat-parsing`,
    /// `--prefill-assistant`, ...). Hidden compatibility surfaces, classified
    /// at startup like the GGML group. Defined once in
    /// `mlxcel::cli::chat_compat_args` so both server binaries accept exactly
    /// the same set.
    // See #1447.
    #[command(flatten)]
    chat_compat: ChatCompatArgs,

    /// llama-server b10621 multimodal projector and media options
    /// (`--mmproj`, `--mmproj-url`, `--mmproj-auto`, `--mmproj-offload`,
    /// `--mmproj-device`, `--image-min-tokens`, `--image-max-tokens`,
    /// `--mtmd-batch-max-tokens`, `--media-path`). Every projector flag is a
    /// hidden compatibility surface classified at startup like the GGML group;
    /// `--media-path` is a real mlxcel feature and is visible. Defined once in
    /// `mlxcel::cli::multimodal_compat_args` so both server binaries accept
    /// exactly the same set.
    // See #1451.
    #[command(flatten)]
    multimodal_compat: MultimodalCompatArgs,

    /// b10621 Web UI / tools / MCP / CORS-proxy / agent compatibility
    /// surface, shared with `mlxcel-server` through
    /// `mlxcel::cli::ui_compat_args`: inert forms accepted, enabling forms
    /// refused at startup.
    // See #1435.
    #[command(flatten)]
    ui_compat: UiCompatArgs,

    /// Continuous-batching KV quantization flag group
    /// (`--kv-bits`, `--kv-group-size`, `--kv-quant-scheme`,
    /// `--kv-skip-last-layer`). Defined once in
    /// `mlxcel::cli::batch_quant_args` so both server binaries
    /// (`mlxcel serve`, `mlxcel-server`) expose identical help text and
    /// flags. Not flattened on `mlxcel generate`; the offline path has no
    /// continuous-batching scheduler to feed.
    #[command(flatten)]
    batch_quant: BatchKvQuantArgs,

    /// Speculative-decoding flag group (`--draft-kind`, `--draft-block-size`).
    /// Defined once in `mlxcel::cli::speculative_args` so all three
    /// binaries (`mlxcel generate`, `mlxcel serve`, `mlxcel-server`) expose
    /// identical help text and parsing. The `--draft-model` / `--draft-max`
    /// flags stay above on this struct because their primary spelling is
    /// mlx-lm-style; each also carries a visible alias (`--model-draft`,
    /// `--draft`) matching the llama-server-compatible naming
    /// `mlxcel-server` uses, so a command line built for either binary
    /// parses on both.
    #[command(flatten)]
    speculative: SpeculativeArgs,

    /// RoPE / YaRN runtime-override flag group (`--rope-scaling`,
    /// `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale`, and the five
    /// `--yarn-*` knobs). Defined once in `mlxcel::cli::rope_args` so both
    /// server binaries (`mlxcel serve`, `mlxcel-server`) accept the same
    /// llama-server b10621 command line. Resolved before the model is loaded;
    /// see `ServerStartupConfig::rope_override`.
    #[command(flatten)]
    pub(crate) rope: RopeOverrideArgs,

    /// Prompt-cache and continuous-batching flag group (`--cache-prompt`,
    /// `--no-cache-prompt`, `--cache-reuse`, `--cache-ram`, `--cont-batching`,
    /// `--no-cont-batching`). Defined once in `mlxcel::cli::cache_args` so both
    /// server binaries accept the same llama-server b10621 command line.
    #[command(flatten)]
    pub(crate) cache_compat: CacheCompatArgs,

    /// Context-retention flag group (`--context-shift`, `--no-context-shift`,
    /// `--keep`, `--swa-full`). Defined once in `mlxcel::cli::context_args` so
    /// both server binaries accept the same llama-server b10621 command line.
    #[command(flatten)]
    pub(crate) context_compat: ContextCompatArgs,

    /// Slot-state and context-checkpoint flag group (`--cache-idle-slots`,
    /// `--slot-prompt-similarity`, `--kv-unified`, `--ctx-checkpoints`,
    /// `--checkpoint-min-step`). Defined once in `mlxcel::cli::slot_args` so
    /// both server binaries refuse the same command lines with one message.
    #[command(flatten)]
    pub(crate) slot_compat: SlotCompatArgs,

    /// Fill-in-the-middle flag group (`--spm-infill`). Defined once in
    /// `mlxcel::cli::infill_args` so both server binaries accept the same
    /// llama-server b10621 command line.
    #[command(flatten)]
    pub(crate) infill: mlxcel::cli::infill_args::InfillArgs,

    /// llama-server b10621 embedding and reranking mode flag group
    /// (`--embedding`, `--rerank`, `--pooling`, `--embd-normalize`). Defined
    /// once in `mlxcel::cli::embedding_compat_args` so both server binaries
    /// accept the same command line.
    #[command(flatten)]
    pub(crate) embedding_compat: mlxcel::cli::embedding_compat_args::EmbeddingCompatArgs,

    /// llama-server b10621 logging, introspection, and built-in preset
    /// options (`--log-colors`, `--log-prefix`, `--log-timestamps`,
    /// `--verbosity`, `--cache-list`, `--completion-bash`, `--log-prompts-dir`
    /// and the twelve GGUF model presets). Defined once in
    /// `mlxcel::cli::logging_compat_args` so both server binaries accept
    /// exactly the same set.
    #[command(flatten)]
    pub(crate) logging_compat: mlxcel::cli::logging_compat_args::LoggingCompatArgs,

    /// Language-bias options for server-wide output
    /// steering. Mirrors the same flags exposed on the `generate` subcommand.
    ///
    /// The `--lang-bias` flag also reads from the `LLAMA_ARG_LANG_BIAS` env var
    /// when running as a server. CLI flag takes precedence.
    #[command(flatten)]
    lang_bias: LangBiasCliArgs,

    /// Default thinking-token budget for reasoning models.
    ///
    /// Caps the number of tokens generated inside the `<think>...</think>`
    /// reasoning block. Matches llama.cpp `--reasoning-budget` semantics:
    ///   -1 = unrestricted (default)
    ///    0 = immediate end of thinking (force </think> on first reasoning token)
    ///    N > 0 = cap reasoning at N tokens
    ///
    /// Also honors canonical `LLAMA_ARG_THINK_BUDGET` and legacy
    /// `LLAMA_ARG_REASONING_BUDGET`; CLI flag wins on conflict.
    /// Per-request `thinking_budget_tokens` / `thinking_token_budget` /
    /// `thinking_budget` on `/v1/chat/completions` or `/completion` overrides
    /// this value.
    #[arg(
        long = "reasoning-budget",
        default_value_t = -1,
        value_name = "N"
    )]
    reasoning_budget: i32,

    /// Default chat-template kwargs (JSON object).
    ///
    /// Forwarded verbatim as Jinja template kwargs when rendering chat
    /// conversations. Matches llama.cpp's `--chat-template-kwargs` shape so
    /// a client switching from llama-server needs no request changes.
    ///
    /// Examples:
    ///   --chat-template-kwargs '{"preserve_thinking": true}'
    ///   --chat-template-kwargs '{"enable_thinking": false, "preserve_thinking": true}'
    ///
    /// Per-request `chat_template_kwargs` (top-level or under `extra_body`)
    /// overrides server defaults on a per-key basis; unrelated server-default
    /// keys persist through the merge. The `preserve_thinking` alias is also
    /// accepted via nested `extra_body.preserve_thinking` and the OpenAI SDK's
    /// flattened root-level `extra_body={"preserve_thinking": ...}` shape.
    ///
    /// Also honors `LLAMA_ARG_CHAT_TEMPLATE_KWARGS`; CLI wins on conflict.
    /// Malformed JSON causes the server to refuse to start with a clear
    /// error. Non-thinking models silently ignore `preserve_thinking`.
    ///
    /// Note: quality benefits of `preserve_thinking` are only validated on
    /// Qwen3.6. Qwen3 / Qwen3.5 accept the flag but were not trained on
    /// multi-turn thinking traces.
    #[arg(long = "chat-template-kwargs", value_name = "JSON")]
    chat_template_kwargs: Option<String>,

    // cross-request prompt-prefix KV cache knobs.
    /// Enable or disable the cross-request prompt-prefix KV cache (default: true).
    ///
    /// When disabled, the server performs no prefix-match lookup and no memory
    /// is reserved for the cache. Disabling eliminates lock contention and
    /// matcher overhead.
    ///
    /// Also reads `MLXCEL_PROMPT_CACHE_ENABLED` (on/off/true/false/1/0) when
    /// the CLI flag is absent. `LLAMA_ARG_CACHE_REUSE` is a separate integer
    /// minimum-chunk setting; only its no-op value `0` is currently supported.
    #[arg(
        long = "prompt-cache-enabled",
        default_value_t = true,
        value_name = "BOOL",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    prompt_cache_enabled: bool,

    /// Disable the prompt-prefix KV cache (shorthand for
    /// `--prompt-cache-enabled=false`).
    ///
    /// The prompt cache is on by default; this flag is a clean opt-out that
    /// overrides `--prompt-cache-enabled` and the prompt-cache env vars.
    #[arg(long = "no-prompt-cache")]
    no_prompt_cache: bool,

    /// Maximum byte budget for the prompt-prefix KV cache (default: 2 GiB).
    ///
    /// Also reads `MLXCEL_PROMPT_CACHE_CAPACITY_BYTES` when the CLI flag is absent.
    #[arg(long = "prompt-cache-capacity-bytes", value_name = "BYTES")]
    prompt_cache_capacity_bytes: Option<usize>,

    /// Maximum number of live entries in the prompt-prefix KV cache (default: 1024).
    ///
    /// Also reads `MLXCEL_PROMPT_CACHE_MAX_ENTRIES` when the CLI flag is absent.
    #[arg(long = "prompt-cache-max-entries", value_name = "N")]
    prompt_cache_max_entries: Option<usize>,

    /// Time-to-live for a prompt-cache entry in seconds (default: 3600).
    ///
    /// Also reads `MLXCEL_PROMPT_CACHE_TTL` when the CLI flag is absent.
    #[arg(long = "prompt-cache-ttl", value_name = "SECONDS")]
    prompt_cache_ttl: Option<u64>,

    /// Minimum prompt-prefix length (tokens) required before caching (default: 32).
    ///
    /// Also reads `MLXCEL_PROMPT_CACHE_MIN_PREFIX` when the CLI flag is absent.
    #[arg(long = "prompt-cache-min-prefix", value_name = "N")]
    prompt_cache_min_prefix: Option<usize>,

    /// Byte budget for the exact-prefix snapshot store (default: 512 MiB).
    ///
    /// Snapshot-only families (SSM / linear-attention) park a whole recurrent
    /// state per conversation, and that state scales with model width, not with
    /// prompt length: a few MiB on a small model, 300 MB or more on a 30B-class
    /// one. The 512 MiB default suits small and medium models; for a large one,
    /// size the store from measurement: read `snapshot_bytes` on
    /// `/v1/cache/stats` after one turn, then multiply by the number of entries
    /// you expect to hold at once. Count turns as well as concurrent sessions,
    /// because a conversation keeps one entry per turn until its snapshots
    /// start superseding each other (see `--prompt-cache-snapshot-max-entries`).
    ///
    /// Also reads `MLXCEL_PROMPT_CACHE_SNAPSHOT_CAPACITY_BYTES` when the CLI
    /// flag is absent.
    #[arg(long = "prompt-cache-snapshot-capacity-bytes", value_name = "BYTES")]
    prompt_cache_snapshot_capacity_bytes: Option<usize>,

    /// Maximum number of live snapshot entries (default: 4096).
    ///
    /// Also reads `MLXCEL_PROMPT_CACHE_SNAPSHOT_MAX_ENTRIES` when the CLI flag
    /// is absent.
    #[arg(long = "prompt-cache-snapshot-max-entries", value_name = "N")]
    prompt_cache_snapshot_max_entries: Option<usize>,

    /// Time-to-live for a snapshot entry in seconds (default: 7200).
    ///
    /// Also reads `MLXCEL_PROMPT_CACHE_SNAPSHOT_TTL` when the CLI flag is
    /// absent.
    #[arg(long = "prompt-cache-snapshot-ttl", value_name = "SECONDS")]
    prompt_cache_snapshot_ttl: Option<u64>,

    // Automatic Prefix Caching (APC) knobs.
    /// Enable Automatic Prefix Caching (APC) with block-granularity hash chains
    /// (default: true). Disable with `--apc-enabled=false`.
    ///
    /// APC layers on top of the existing prompt-prefix cache to enable
    /// finer-grained KV reuse: without it, a stored prefix is reusable only
    /// when it is fully contained in the new request, so requests that share
    /// a long system prompt but diverge afterwards never reuse KV. With the
    /// non-consuming paged adoption a partial match shares the prefix blocks
    /// without copying or destroying the stored entry, so APC is on by
    /// default. When enabled on a recurrent or hybrid SSM / linear-attention
    /// model (Mamba, Jamba, Nemotron-H, Qwen3-Next, Qwen 3.5, Granite 4.0-H,
    /// Falcon-H1, PLaMo 2, ...), APC is automatically disabled at runtime
    /// since recurrent state cannot be decomposed into hashable blocks.
    ///
    /// Also reads `APC_ENABLED`.
    #[arg(
        long = "apc-enabled",
        default_value_t = true,
        value_name = "BOOL",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    apc_enabled: bool,

    /// Tokens per APC block (default: 16).
    ///
    /// Smaller values increase reuse granularity at the cost of per-block
    /// hashing overhead. Also reads `APC_BLOCK_SIZE`.
    #[arg(long = "apc-block-size", value_name = "N")]
    apc_block_size: Option<usize>,

    /// Maximum number of APC block entries to track. `None` falls back to
    /// the heuristic derived from `--prompt-cache-max-entries`.
    ///
    /// Also reads `APC_NUM_BLOCKS`.
    #[arg(long = "apc-num-blocks", value_name = "N")]
    apc_num_blocks: Option<usize>,

    /// APC hash algorithm (default: `sha256`).
    ///
    /// Accepted values: `sha256`, `blake3`. SHA-256 is the default for
    /// wire-compatibility with upstream APC artifacts; BLAKE3 is faster but
    /// not wire-compatible.
    ///
    /// Also reads `APC_HASH`.
    #[arg(long = "apc-hash", value_name = "ALGO")]
    apc_hash: Option<String>,

    // Axis A weight-load surgery configuration.
    // Closed-repo references kept in a non-doc comment to avoid leaking
    // tracker URLs into `--help` text.
    /// Apply weight-load surgery configuration from a YAML file.
    ///
    /// Path to a YAML configuration file describing structural
    /// fine-tuning operations (scale / add / prune / replace /
    /// interpolate). When omitted, weight loading is bit-exact identical
    /// to the pre-surgery baseline, every served request runs against
    /// unmodified weights, so the server's response stream is unchanged.
    ///
    /// Also reads `MLXCEL_SURGERY`; CLI flag wins on conflict.
    ///
    /// Example:
    ///
    ///     mlxcel serve -m models/foo --surgery surgery.yaml
    ///
    /// The supported surgery operations are summarised in the project README.
    #[cfg(feature = "surgery")]
    #[arg(long = "surgery", value_name = "FILE", env = "MLXCEL_SURGERY")]
    pub(crate) surgery: Option<PathBuf>,

    // Block-diffusion serve-level flag group (--max-denoising-steps,
    // --diffusion-sampler, --diffusion-threshold). Only affects diffusion
    // models such as DiffusionGemma; autoregressive models ignore it. The flags
    // set the per-request diffusion defaults for the single-stream worker loop.
    #[command(flatten)]
    pub(crate) diffusion: DiffusionServeOptions,
}

/// Serve-level block-diffusion options.
///
/// A focused subset of [`DiffusionCliOptions`] exposing only the knobs that
/// the single-stream diffusion serving loop honors per request
/// (`--diffusion-sampler`, `--diffusion-threshold`, `--max-denoising-steps`,
/// and `--diffusing-interval`).
/// They only affect diffusion models (e.g. DiffusionGemma); ordinary
/// autoregressive models ignore them. Canvas-shaping flags from the generate
/// CLI are intentionally not exposed in serve mode.
#[derive(Args, Debug)]
#[command(next_help_heading = "Diffusion Options")]
pub(crate) struct DiffusionServeOptions {
    /// Maximum denoising steps per canvas block (diffusion models only;
    /// default: the checkpoint's generation_config, typically 48; MIR's
    /// default is its block length, plus 2 with editing)
    #[arg(long = "max-denoising-steps", value_name = "N")]
    pub(crate) max_denoising_steps: Option<usize>,

    /// Emit a diffusion progress update every N denoising steps, or every
    /// N rounds of MIR's self-speculation.
    #[arg(long, value_name = "N", default_value = "1")]
    pub(crate) diffusing_interval: std::num::NonZeroUsize,

    /// Per-step acceptance sampler for diffusion models
    #[arg(
        long = "diffusion-sampler",
        value_name = "SAMPLER",
        default_value = "entropy-bound",
        value_parser = ["entropy-bound", "confidence-threshold"]
    )]
    pub(crate) diffusion_sampler: String,

    /// Confidence threshold for `--diffusion-sampler confidence-threshold`
    /// and for Nemotron-Labs-Diffusion and MIR block diffusion (diffusion
    /// models only; default 0.9, and Nemotron-Labs-Diffusion takes the
    /// checkpoint's `default_diffusion_threshold` first)
    #[arg(
        long = "diffusion-threshold",
        value_name = "FLOAT",
        value_parser = parse_unit_interval
    )]
    pub(crate) diffusion_threshold: Option<f32>,

    /// Decode mode the server runs a Nemotron-Labs-Diffusion or MIR
    /// checkpoint in for every request (default: the checkpoint's
    /// `default_generation_mode`, `ar` when absent and for MIR). `ar` keeps
    /// the batched scheduler; `diffusion` and `linear_speculative` serve one
    /// request at a time. Other models refuse them.
    #[arg(
        long = "generation-mode",
        value_name = "MODE",
        value_parser = ["ar", "diffusion", "linear_speculative"]
    )]
    pub(crate) generation_mode: Option<String>,

    #[command(flatten)]
    pub(crate) nld: NldDiffusionCliOptions,
}

// Manual `Default` kept in lock-step with the `#[arg(default_value*)]`
// attributes above, same contract as the other serve option groups.
impl Default for DiffusionServeOptions {
    fn default() -> Self {
        Self {
            max_denoising_steps: None,
            diffusing_interval: std::num::NonZeroUsize::MIN,
            diffusion_sampler: "entropy-bound".to_string(),
            diffusion_threshold: None,
            generation_mode: None,
            nld: NldDiffusionCliOptions::default(),
        }
    }
}

/// Install a `tracing` subscriber for the offline CLI commands.
///
/// The CLI shipped without any global subscriber, so every `tracing::*` call
/// reached by `mlxcel generate`, `inspect`, `tune` and friends was silently
/// discarded no matter what `RUST_LOG` said. That is exactly backwards: the
/// instrumentation is unreachable precisely when someone has set `RUST_LOG`
/// because they are trying to diagnose something. Notably it hid the drafter
/// auto-detection line, which is what a benchmark needs to state which
/// round loop it ran.
///
/// By default the subscriber filters at `warn`, so the warnings and errors an
/// offline command raises (environment fallbacks, deprecated flags) reach
/// stderr without any setup. `RUST_LOG` still overrides the filter and keeps
/// its usual `tracing` directive syntax, which is how `info!` lines such as
/// `autotune: applied ...` stay opt-in.
///
/// Two deliberate constraints:
///
/// * **stdout is untouched.** Every line the subscriber writes goes to stderr,
///   so piped output stays byte-for-byte unchanged whether or not `RUST_LOG`
///   is set.
/// * **stderr carries a bounded default.** Only `WARN` and above are emitted
///   when `RUST_LOG` is unset.
///
/// `Serve` is skipped because `server::startup` installs its own subscriber and
/// would panic on the double `init()`. `try_init` is used anyway so a future
/// second initializer degrades to a no-op rather than aborting the process.
fn init_cli_tracing(command: &Commands) {
    if matches!(command, Commands::Serve(_)) {
        return;
    }
    let rust_log = std::env::var_os("RUST_LOG");
    let _ = tracing_subscriber::fmt()
        .with_env_filter(cli_tracing_filter(rust_log.as_deref()))
        .with_writer(std::io::stderr)
        // The default colors a redirected log too.
        .with_ansi(mlxcel::cli::style::stderr_color())
        .try_init();
}

/// The filter an offline command's subscriber runs with.
///
/// Unset `RUST_LOG` means `warn`, so lost diagnostics are recovered without
/// changing stdout. A set value is used verbatim, matching
/// `EnvFilter::from_default_env()` at the call site. Kept pure and separate
/// from installation so the selection is testable without touching the
/// process environment or the global subscriber.
fn cli_tracing_filter(rust_log: Option<&OsStr>) -> tracing_subscriber::EnvFilter {
    match rust_log {
        Some(value) => tracing_subscriber::EnvFilter::new(value.to_string_lossy()),
        None => tracing_subscriber::EnvFilter::new("warn"),
    }
}

/// The checkpoint a command was given, for the GB10 graph budget default
/// (#1798): the `-m` argument as typed. A repo id that is not on disk, router
/// mode (`serve --models-dir` with no model) and a command without a model
/// all yield `None` or a path with no `config.json`, both of which the
/// applier reads as dense and leaves MLX's defaults alone.
fn cli_model_dir(command: &Commands) -> Option<&std::path::Path> {
    match command {
        Commands::Run(args) => args.model.as_deref(),
        Commands::Generate(args) => Some(args.model.model.as_path()),
        Commands::Serve(args) => args.model.as_deref(),
        Commands::Embed(args) => Some(args.model.as_path()),
        Commands::Rerank(args) => Some(args.model.as_path()),
        Commands::Decide(args) => Some(args.model.as_path()),
        Commands::Tag(args) => Some(args.model.as_path()),
        Commands::Extract(args) => Some(args.model.as_path()),
        Commands::Tune(args) => args.model.as_deref(),
        Commands::Inspect(args) => Some(args.model.as_path()),
        Commands::Detect(args) => Some(args.model.as_path()),
        Commands::Predict(args) => Some(args.model.as_path()),
        Commands::GenerateImage(args) => Some(args.model.as_path()),
        Commands::GenerateMusic(args) => Some(args.model.as_path()),
        Commands::List(_)
        | Commands::Arch(_)
        | Commands::Download(_)
        | Commands::Rm(_)
        | Commands::PrepareExternalPle(_)
        | Commands::PrepareExpertStream(_) => None,
        // Gated exactly like the variant itself and its dispatch arm below;
        // without the gate this arm does not compile in feature sets that
        // exclude `surgery`.
        #[cfg(feature = "surgery")]
        Commands::SplitMtp(_) => None,
    }
}

/// Runs before any library constructor, so the threads OpenBLAS starts in one
/// block the stop signals too (#4551). `settle` in `main` undoes it for
/// commands that do not serve.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[used]
#[unsafe(link_section = ".preinit_array")]
static BLOCK_STOP_SIGNALS: extern "C" fn() = mlxcel::server::stop_signals::block_before_main;

fn main() -> std::process::ExitCode {
    mlxcel::cli::style::exit_code(run())
}

fn run() -> anyhow::Result<()> {
    // reqwest is built without a bundled rustls provider; install ring before
    // any client exists (the client builders also do this, so it is belt only).
    mlxcel::http_tls::install_default_crypto_provider();
    // Hidden machine interface for the llama-server b10621 compatibility
    // manifest (issue #1443): `mlxcel serve --dump-flag-surface` prints the
    // complete clap surface of the `serve` subcommand, hidden compatibility
    // arguments included, as deterministic JSON and exits. Intercepted before
    // `Cli::parse` and matched positionally over `args_os` (never `args`,
    // which panics on a non-UTF-8 argument), so the operator-facing `--help`
    // surface and ordinary argument values are unaffected. See
    // `src/cli/flag_surface.rs` for the contract and consumers.
    let raw_args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if mlxcel::cli::flag_surface::serve_dump_requested(&raw_args) {
        use clap::CommandFactory;
        let mut cli_cmd = Cli::command();
        cli_cmd.build();
        let mut serve_cmd = cli_cmd
            .find_subcommand("serve")
            .expect("the `serve` subcommand is statically defined")
            .clone();
        println!(
            "{}",
            mlxcel::cli::flag_surface::flag_surface_json("mlxcel serve", &mut serve_cmd)
        );
        return Ok(());
    }

    // llama.cpp writes its multi-letter options with one dash (`-hf`, `-hft`,
    // `-mu`); clap reads that as a cluster of one-letter shorts, so `-hf`
    // parses as `-h -f` and renders `--help` with exit status 0. Rewrite those
    // exact tokens to their long spellings before clap sees them, so a
    // llama-server command line reaches the real option (issue #1434). Scoped
    // to `mlxcel serve`, which is the drop-in surface; the other subcommands
    // have their own vocabulary and are not llama-server compatible.
    let cli = if raw_args.get(1).is_some_and(|a| a == "serve") {
        use clap::CommandFactory;
        let mut cli_cmd = Cli::command();
        cli_cmd.build();
        let mut serve_cmd = cli_cmd
            .find_subcommand("serve")
            .expect("the `serve` subcommand is statically defined")
            .clone();
        let args =
            mlxcel::cli::llama_short_flags::expand_llama_short_options(&mut serve_cmd, raw_args, 2);
        Cli::parse_from(args)
    } else {
        Cli::parse()
    };

    // b10621 introspection options (issue #1448): `mlxcel serve --cache-list`
    // reports the model store and `--completion-bash` prints a completion
    // script, both before any model is resolved and both exiting 0, exactly as
    // upstream's parser-level handlers do. Placed before `init_cli_tracing` so
    // the machine-readable output on stdout can never be interleaved with log
    // lines, and before the MLX environment defaults so neither pays for them.
    if let Commands::Serve(ref serve_args) = cli.command
        && let Some(action) = serve_args.logging_compat.early_action()
    {
        use clap::CommandFactory;
        let mut cli_cmd = Cli::command();
        cli_cmd.build();
        let mut serve_cmd = cli_cmd
            .find_subcommand("serve")
            .expect("the `serve` subcommand is statically defined")
            .clone();
        print!(
            "{}",
            mlxcel::cli::logging_compat_args::render_early_action(
                action,
                "mlxcel",
                "mlxcel serve",
                &mut serve_cmd,
                serve_args.model_store_root.as_deref(),
            )
        );
        return Ok(());
    }

    // Before anything below can start a thread, which would inherit the mask.
    mlxcel::server::stop_signals::settle(matches!(cli.command, Commands::Serve(_)));

    init_cli_tracing(&cli.command);

    // Fix `--mla-latent-quant` (or `MLXCEL_MLA_LATENT_QUANT`) for the process
    // before the command resolves a KV cache mode, so the banner, the
    // estimators and the caches read one value (issue #3179). The commands
    // that take the flag validate it, and so do `tune` and `predict`, which
    // take no flag but load or size a model from `-m`: a bad environment
    // value is a startup error there too. The remaining commands never build
    // a KV cache; should one reach the option anyway, the lazy read reports a
    // bad value on stderr.
    let mla_latent_cli = match &cli.command {
        Commands::Run(args) => Some(args.generation.turbo.mla_latent_quant),
        Commands::Generate(args) => Some(args.generation.turbo.mla_latent_quant),
        Commands::Serve(args) => Some(args.turbo.mla_latent_quant),
        Commands::Inspect(args) => Some(args.turbo.mla_latent_quant),
        Commands::Tune(_) | Commands::Predict(_) => Some(None),
        _ => None,
    };
    if let Some(cli_value) = mla_latent_cli {
        mlxcel::cli::mla_latent_option::init_mla_latent_quant(cli_value)?;
    }

    // Default the CUDA kernel JIT cache to a persistent, MLX-pin-scoped dir so
    // the first-run kernel compilation is paid once per machine, not every boot.
    mlxcel_core::ensure_persistent_ptx_cache();
    // Rule 1 of the ROCm kernel disk cache's trust check (#3527): its own
    // group, when provably private, counts as the user's on a cache path.
    mlxcel_core::ensure_hsaco_cache_trust();

    // Raise MLX_MAX_OPS_PER_BUFFER on pre-M5 Apple Silicon to close decode
    // command-buffer dispatch-gap idle (#353). Hardware-gated, a no-op when the
    // variable is already set, and must run before any MLX op.
    mlxcel_core::hardware::apply_metal_ops_per_buffer_default();

    // On a CUDA build, raise MLX_CUDA_GRAPH_CACHE_SIZE so long-lived,
    // shape-diverse decode (especially speculative/batched) does not abort on
    // MLX's fatal "Cache thrashing" throw at the default capacity (#818). No-op
    // off CUDA, a no-op when the variable is already set, and must run before
    // any MLX op.
    mlxcel_core::hardware::apply_cuda_graph_cache_default();
    // Same class of abort for the cuDNN SDPA plan cache, which prefill shape
    // diversity alone can cross (#1799). Same contract: CUDA only, env wins.
    mlxcel_core::hardware::apply_cuda_sdpa_cache_default();
    // On GB10 (sm_121) raise MLX's CUDA graph capture budgets
    // (MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER) to the row MLX gives
    // every other Hopper and Blackwell part: the 25 "MB" default commits a
    // graph on every large-input op (#1798). Gated on the compute capability,
    // per-variable env wins, and must run before any MLX op.
    mlxcel_core::hardware::apply_cuda_graph_budget_default(cli_model_dir(&cli.command));

    // Publish autotuned CUDA kernel knobs (qmm CTA tile, multirow-qmv row
    // window) into the environment the patched MLX kernels read (#906). Inert
    // unless MLXCEL_AUTOTUNE is set and a tuned entry exists, never overwrites
    // an operator-set variable, and must run before any MLX op.
    // `serve` installs its subscriber inside `start_server`, so its lines go
    // through the startup notices; every other command has one by now (#2722).
    let mut cli = cli;
    for (var, value) in mlxcel_core::autotune::ops::apply_tuned_cuda_kernel_env(
        mlxcel_core::autotune::ops::cuda_kernel_knobs::TILE_M_CAP_BLACKWELL,
    ) {
        let line = format!("autotune: applied {var}={value} from the tactic cache");
        match &mut cli.command {
            Commands::Serve(args) => args
                .startup_notices
                .push(mlxcel::server::StartupNotice::info(line)),
            _ => tracing::info!("{line}"),
        }
    }

    // Publish the matching tuning profile's knob values (measured by
    // `mlxcel tune --serving`, or from the model directory, a shared catalog
    // or the built-in one). Operator-set variables win; must run before any
    // MLX op or worker thread. `tune` sets its children's knobs itself.
    // The combined search checks quality under the staged tactics and knobs.
    // Other tune commands never read a catalog entry implicitly.
    let staged = matches!(&cli.command, Commands::Tune(args) if args.combined_profile);
    if staged {
        let Commands::Tune(args) = &cli.command else {
            unreachable!()
        };
        let path = args
            .output
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("missing staged profile"))?;
        anyhow::ensure!(
            std::env::var_os(mlxcel_core::autotune::catalog::TUNING_PROFILE_ENV).as_deref()
                == Some(path.as_os_str()),
            "mismatched staged profile"
        );
    }
    if staged || !matches!(cli.command, Commands::Tune(_)) {
        let lines =
            mlxcel_core::autotune::catalog::apply_tuning_profile(cli_model_dir(&cli.command));
        if staged {
            anyhow::ensure!(
                !lines.is_empty()
                    && !lines
                        .iter()
                        .any(|line| line.starts_with("tuning profile: ignored")),
                "could not load the staged profile"
            );
        }
        for line in lines {
            match &mut cli.command {
                Commands::Serve(args) => args
                    .startup_notices
                    .push(mlxcel::server::StartupNotice::info(line)),
                _ => tracing::info!("{line}"),
            }
        }
    }

    // `serve` reports these from `start_server`, where its subscriber exists.
    if !matches!(cli.command, Commands::Serve(_)) {
        mlxcel_core::native_env::log_effective_native_env();
    }

    match cli.command {
        Commands::Run(args) => commands::run_run(args),
        Commands::Generate(args) => commands::run_generate(args),
        Commands::Serve(args) => commands::run_serve(args),
        Commands::List(args) => commands::run_list_local(args.models_dir.as_deref(), &args),
        Commands::Arch(args) => {
            if args.json {
                write_supported_models_json(std::io::stdout())?;
            } else {
                print_supported_models()?;
            }
            Ok(())
        }
        Commands::Inspect(args) => commands::run_inspect(args),
        Commands::Download(args) => commands::run_download(args),
        Commands::Detect(args) => commands::run_detect(args),
        Commands::Predict(args) => commands::run_predict(args),
        Commands::GenerateImage(args) => commands::run_generate_image(args),
        Commands::GenerateMusic(args) => commands::run_generate_music(args),
        Commands::Embed(args) => commands::run_embed(args),
        Commands::Rerank(args) => commands::run_rerank(args),
        Commands::Decide(args) => commands::run_decide(args),
        Commands::Tag(args) => commands::run_tag(args),
        Commands::Extract(args) => commands::run_extract(args),
        Commands::Rm(args) => commands::run_remove(
            &args.repo_id,
            args.yes,
            args.revision.as_deref(),
            args.models_dir.as_deref(),
        ),
        Commands::Tune(args) => commands::run_tune(args),
        #[cfg(feature = "surgery")]
        Commands::SplitMtp(args) => commands::run_split_mtp(args),
        Commands::PrepareExternalPle(args) => commands::run_prepare_external_ple(args),
        Commands::PrepareExpertStream(args) => commands::run_prepare_expert_stream(args),
    }
}

/// Preferred family ordering for the `mlxcel arch` output. Any family that
/// appears in `ModelType::family()` but is missing from this slice is
/// appended after these, sorted alphabetically, so the output remains
/// exhaustive even if a new family is introduced without updating this
/// table. The same drift is also caught at test time by
/// `family_order_is_exhaustive` in `main_tests.rs`, which makes the
/// missing-family case a CI failure rather than a silently-reordered
/// section.
const FAMILY_ORDER: &[&str] = &[
    "Llama",
    "Qwen",
    "Gemma",
    "Mistral",
    "Phi",
    "DeepSeek",
    "Cohere",
    "InternLM",
    "GLM",
    "ERNIE",
    "Hunyuan",
    "Tencent",
    "Bailing",
    "Arcee",
    "Klear",
    "Granite",
    "ExaOne",
    "Solar",
    "OLMo",
    "Nemotron",
    "MoE (other)",
    "Mamba / SSM",
    "Hybrid",
    "Falcon",
    "Liquid",
    "Gear",
    "Inkling",
    "PLaMo",
    "Spark",
    "Aleph Alpha",
    "RWKV",
    "Z1T",
    "BitNet",
    "Speech-to-text",
    "Text-to-speech",
    "Speech",
    "Embedding",
    "Reranker",
    "Diffusion",
    "Specialized",
    "Llama VLM",
    "Qwen VLM",
    "Gemma VLM",
    "Mistral VLM",
    "Phi VLM",
    "DeepSeek VLM",
    "Cohere VLM",
    "Granite VLM",
    "Nemotron VLM",
    "GLM VLM",
    "Kimi VLM",
    "PaddleOCR VLM",
    "MiniMax VLM",
    "Muse VLM",
    "Step VLM",
    "Xiaomi",
    "LLaVA-OneVision",
    "Other VLM",
];

fn print_supported_models() -> std::io::Result<()> {
    use std::io::Write;
    let mut out = String::new();
    // Writing to a `String` cannot fail, `fmt::Write` for `String` is
    // infallible, so `expect` is appropriate here.
    write_supported_models(&mut out).expect("writing to a String cannot fail");
    // `print!` panics on a write error, so write through the locked handle and
    // keep the error instead.
    let out = mlxcel::cli::style::headings(&out, mlxcel::cli::style::stdout_color());
    let mut stdout = std::io::stdout().lock();
    ignore_broken_pipe(
        stdout
            .write_all(out.as_bytes())
            .and_then(|()| stdout.flush()),
    )
}

/// Treat a reader that closed early (`mlxcel arch | head`) as the normal end
/// of output. Rust ignores SIGPIPE, so the write returns `BrokenPipe` instead
/// of ending the process the way a C tool would; any other error is kept.
fn ignore_broken_pipe(result: std::io::Result<()>) -> std::io::Result<()> {
    match result {
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        other => other,
    }
}

/// Render the human-readable `mlxcel arch` output into `out`.
///
/// Separated from [`print_supported_models`] so unit tests can capture the
/// exact bytes that the CLI would print without spawning a subprocess.
fn write_supported_models<W: std::fmt::Write>(out: &mut W) -> std::fmt::Result {
    use mlxcel::models::ALL_MODEL_TYPES;
    use mlxcel::vision::dense::FAMILIES as DENSE_FAMILIES;

    writeln!(
        out,
        "Supported Model Architectures ({}):",
        ALL_MODEL_TYPES.len() + DENSE_FAMILIES.len()
    )?;
    writeln!(out)?;

    // Bucket variants by family in declaration order. Members within a
    // family stay in their `ALL_MODEL_TYPES` order (which mirrors the
    // enum), so the output is deterministic across builds.
    let mut buckets: Vec<(&'static str, Vec<&'static str>)> = Vec::new();
    for &mt in ALL_MODEL_TYPES {
        let (display, family) = mt.metadata();
        if let Some(existing) = buckets.iter_mut().find(|(f, _)| *f == family) {
            existing.1.push(display);
        } else {
            buckets.push((family, vec![display]));
        }
    }

    // Sort by FAMILY_ORDER index, with unknown families appended
    // alphabetically. This keeps the rendered output stable while still
    // tolerating a new family that the order table has not learned about
    // yet (the test `family_order_is_exhaustive` flags such drift).
    buckets.sort_by(|a, b| {
        let ai = FAMILY_ORDER.iter().position(|&f| f == a.0);
        let bi = FAMILY_ORDER.iter().position(|&f| f == b.0);
        match (ai, bi) {
            (Some(x), Some(y)) => x.cmp(&y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.0.cmp(b.0),
        }
    });

    for (family, members) in &buckets {
        writeln!(out, "{family}:")?;
        for name in members {
            writeln!(out, "  - {name}")?;
        }
        writeln!(out)?;
    }

    if !DENSE_FAMILIES.is_empty() {
        writeln!(out, "Dense Prediction:")?;
        for family in DENSE_FAMILIES {
            writeln!(out, "  - {}", family.model_type)?;
        }
        writeln!(out)?;
    }

    writeln!(out, "Serving interfaces:")?;
    writeln!(
        out,
        "  - Embedding entries: mlxcel embed or POST /v1/embeddings."
    )?;
    writeln!(
        out,
        "  - Reranker entries: auto-detected cross-encoders for mlxcel rerank or POST /v1/rerank."
    )?;
    writeln!(
        out,
        "  - Qwen3 and Qwen3-VL generative rerankers reuse their Qwen architecture entries;"
    )?;
    writeln!(
        out,
        "    use mlxcel rerank offline or --reranker-model when serving them."
    )?;
    writeln!(
        out,
        "  - Version aliases share architecture entries: Qwen 3.6 -> Qwen 3.5 MoE"
    )?;
    writeln!(
        out,
        "    (model_type: qwen3_5_moe); Qwen 3.8 -> Qwen 3.5 dense/VLM (qwen3_5)."
    )?;
    writeln!(
        out,
        "  - Details: docs/embeddings.md and docs/supported-models.md"
    )?;
    writeln!(out)?;

    Ok(())
}

fn write_supported_models_json<W: std::io::Write>(mut out: W) -> anyhow::Result<()> {
    let registry = mlxcel::models::registry::build_architecture_registry(env!("CARGO_PKG_VERSION"));
    let mut payload = Vec::new();
    serde_json::to_writer_pretty(&mut payload, &registry)?;
    payload.push(b'\n');
    ignore_broken_pipe(out.write_all(&payload).and_then(|()| out.flush()))?;
    Ok(())
}

#[cfg(test)]
#[path = "main_tests.rs"]
mod tests;
