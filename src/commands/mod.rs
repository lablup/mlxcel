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

//! Binary-only command handlers.
//!
//! Keeping subcommand implementations out of `main.rs` leaves the root file as
//! argument/schema wiring while command-specific execution logic evolves in
//! isolated modules.

pub(crate) mod chat;
mod chat_transcript;
mod cli_server;
mod cli_turn;
pub(crate) mod decide;
mod denoising_output;
#[cfg(test)]
mod denoising_test_terminal;
mod denoising_view;
pub(crate) mod detect;
pub(crate) mod download;
pub(crate) mod embed;
pub(crate) mod extract;
pub(crate) mod generate;
mod generate_dflash;
mod generate_dflash_glimmer;
mod generate_diffusion;
mod generate_falcon_ocr;
mod generate_florence2;
pub(crate) mod generate_image;
mod generate_indic_ocr;
mod generate_lfm3_audio;
mod generate_llada2;
mod generate_mir;
pub(crate) mod generate_music;
mod generate_nemotron_parse;
mod generate_nld;
mod generate_vlm;
mod generate_voicechat;
#[cfg(feature = "xla-backend")]
mod generate_xla_media;
pub(crate) mod inspect;
pub(crate) mod models;
pub(crate) mod predict;
pub(crate) mod prepare_expert_stream;
pub(crate) mod prepare_external_ple;
pub(crate) mod rerank;
pub(crate) mod run;
mod serve;
#[cfg(feature = "surgery")]
pub(crate) mod split_mtp;
pub(crate) mod tag;
pub(crate) mod tune;
mod tune_all;
mod tune_kernels;
mod tune_precision;
mod tune_serving;
mod tune_show_precision;

pub(crate) use chat::{ChatOptions, run_chat};
pub(crate) use decide::{DecideArgs, run_decide};
pub(crate) use detect::run_detect;
pub(crate) use download::run_download;
pub(crate) use embed::{EmbedArgs, run_embed};
pub(crate) use extract::{ExtractArgs, run_extract};
pub(crate) use generate::run_generate;
pub(crate) use generate_image::run_generate_image;
pub(crate) use generate_music::{GenerateMusicArgs, run_generate_music};
pub(crate) use inspect::run_inspect;
pub(crate) use models::{run_list_local, run_remove};
pub(crate) use predict::run_predict;
pub(crate) use prepare_expert_stream::{PrepareExpertStreamArgs, run_prepare_expert_stream};
pub(crate) use prepare_external_ple::{PrepareExternalPleArgs, run_prepare_external_ple};
pub(crate) use rerank::{RerankArgs, run_rerank};
pub(crate) use run::{RunArgs, run_run};
pub(crate) use serve::run_serve;
#[cfg(feature = "surgery")]
pub(crate) use split_mtp::{SplitMtpArgs, run_split_mtp};
pub(crate) use tag::{TagArgs, run_tag};
pub(crate) use tune::{TuneArgs, run_tune};
