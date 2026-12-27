// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Backend-neutral model facts shared by the MLX and OpenXLA paths.
//!
//! The MLX models (`mlxcel-core` and the root `mlxcel` crate) and the OpenXLA
//! emitter (`mlxcel-xla`) both need to know how a Hugging Face checkpoint is
//! laid out and configured. Facts that do not depend on a tensor runtime live
//! here, once, so the two backends cannot drift apart. This crate depends on
//! `serde_json` only; `mlxcel-core` re-exports what moved here at
//! the old paths.
//!
//! - [`config`]: tolerant readers for `config.json` text with Python's
//!   non-finite tokens.
//! - [`config_defaults`]: Hugging Face class defaults for fields a LLaVA
//!   `text_config` leaves implicit.
//! - [`gemma4_layout`] and [`gemma4_per_layer`]: Gemma 4's per-layer
//!   attention facts (sliding or full, head size, KV heads, `k_eq_v`, RoPE,
//!   KV sharing) and the `per_layer_config` rule behind them.
//! - [`gemma4_moe`]: the Gemma 4 26B-A4B MoE block's config fields and
//!   tensor names (router, expert bank, the three extra norms).
//! - [`dense_family`]: norm kind, block layout, query/key norm, RoPE layout
//!   and tie default of the dense decoder families, plus OLMo's config
//!   mapping and the NTK-alpha RoPE base.
//! - [`expert_layout`]: per-expert MoE tensor names and the stacked
//!   `switch_mlp` name they restack into.
//! - [`fused_gate_up`]: the GraniteMoE fused gate/up expert bank split.
//! - [`gpt_oss`]: gpt-oss tensor names, the clamped SwiGLU constants and
//!   the per-layer attention kinds.
//! - [`llama4`]: Llama 4's NoPE, MoE and chunked-attention schedules, the
//!   temperature-tuning query scale and the MoE tensor names.
//! - [`falcon_h1_layout`]: which muP contract a Falcon-H1 checkpoint follows,
//!   from tensor shapes alone.
//! - [`hybrid_layers`]: the LFM2 and GraniteMoeHybrid layer schedules, the
//!   LFM2 short-conv `in_proj` split and FFN width.
//! - [`kv_sharing`]: which layer a KV-shared Gemma 3n / Gemma 4 layer reads
//!   its keys and values from.
//! - [`layout`]: depthwise conv orientation, from shapes alone.
//! - [`ministral3`]: which `ministral3` checkpoints are the bidirectional
//!   Nemotron decision models rather than causal decoders.
//! - [`mla`]: the multi-head latent attention expansion layout, from tensor
//!   names, and the DeepSeek YaRN softmax-scale correction.
//! - [`moe_router`]: which experts a MoE router's top-k may pick, how their
//!   scores become combine weights, and ERNIE-4.5-MoE's correction-bias names.
//! - [`quant`]: MLX quantization mode names, the runtime-free mode and layout
//!   checks, the block-float scalar decoders, and the per-tensor quantization
//!   plan.
//! - [`qwen4_layout`] and [`qwen4_ngram`]: Qwen4 norm storage and the
//!   n-gram table layout, multipliers and EOS-aware hashing.
//! - [`shard`]: the shard file-name rule for untrusted
//!   `model.safetensors.index.json` files.
//! - [`stop_tokens`]: per-family stop and chat turn-end tokens, resolved
//!   through the checkpoint tokenizer.
//! - [`tensor_names`]: per-family tensor-name roots (wrapper prefixes) and
//!   the once-per-checkpoint root resolution.

pub mod config;
pub mod config_defaults;
pub mod dense_family;
pub mod expert_layout;
pub mod falcon_h1_layout;
pub mod fused_gate_up;
pub mod gemma4_layout;
pub mod gemma4_moe;
pub mod gemma4_per_layer;
pub mod gpt_oss;
pub mod hybrid_layers;
pub mod kv_sharing;
pub mod layout;
pub mod llama4;
pub mod ministral3;
pub mod mla;
pub mod moe_router;
pub mod quant;
pub mod qwen4_layout;
pub mod qwen4_ngram;
pub mod shard;
pub mod stop_tokens;
pub mod tensor_names;
