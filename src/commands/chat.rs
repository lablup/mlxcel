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

//! Interactive multi-turn chat REPL (epic #92, issue #96), a client of the
//! in-process model server since epic #2166 Phase 5 (issue #2173).
//!
//! A line-edited, streaming chat loop in the spirit of `mlx_lm.chat` /
//! `ollama run`. The REPL keeps the terminal and the transcript; everything
//! about generation is the server's:
//!
//! * model resolution: [`mlxcel::downloader::resolve_model_source_with_override`]
//!   (the `-m`-accepts-a-repo-id resolver, issue #94);
//! * the model worker: [`InProcessServer`], started at one slot with the CLI's
//!   sampling flags as its defaults ([`super::cli_server`]);
//! * each turn: [`InProcessServer::chat`], the `/v1/chat/completions` request
//!   path (chat template, Kimi K3's native renderer, worker options, the
//!   server's `StreamFilter` for reasoning, tool-call parsing, stop strings);
//! * `--no-chat-template`: [`InProcessServer::complete`], the
//!   `/v1/completions` path over the raw transcript.
//!
//! ## Multi-turn context
//!
//! The whole transcript is sent every turn, as a chat client sends it. The
//! server's prompt cache (on for the REPL, the server default) reuses the KV
//! of the history prefix the previous turn left, so a follow-up prefills only
//! the new messages. Each conversation carries its own `prompt_cache_key`;
//! `/clear` empties the transcript and moves to a new key, so nothing cached
//! for the old conversation is adopted again.
//!
//! ## Interrupting a reply
//!
//! Ctrl-C while a reply streams cancels that request through the worker's
//! cancellation path (the one a disconnected HTTP client uses) and returns to
//! the prompt; the interrupted exchange is dropped from the transcript. A
//! second Ctrl-C while that reply is still stopping ends the process.
//! Ctrl-C at the prompt cancels the line, as before.
//!
//! ## Images
//!
//! The transcript, images included, is re-sent every turn, so the images in
//! the conversation count against the server's per-request image cap
//! ([`mlxcel::current_image_input_limits`]). `/image` and `--image` refuse an
//! image that would go over it, instead of letting every later turn fail until
//! `/clear`.

use std::io::{self, IsTerminal};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Result, anyhow};
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use serde_json::json;

use mlxcel::cli::style;
use mlxcel::initialize_runtime_checked;
use mlxcel::server::chat_template::ChatMessage;
use mlxcel::server::in_process::InProcessServer;
use mlxcel::server::in_process::chat::{chat_request_from_json, completion_request_from_json};

use super::chat_transcript::{
    Turn, check_image_budget, image_data_uri, image_data_uris, messages_json, server_image_cap,
    transcript_image_count, transcript_messages,
};
use super::cli_turn::{
    TurnDisplay, TurnPrinter, run_cancellable, shutdown_then_fail, warn_if_base_model,
};
use mlxcel::cli::in_process_client::CliServerSettings;

/// Triple-quote fence that opens / closes an ollama-style multiline input
/// block.
const MULTILINE_FENCE: &str = "\"\"\"";

/// Self-contained configuration for the interactive chat REPL, built by
/// `mlxcel run` and by `mlxcel generate` without `-p`.
#[derive(Debug, Clone)]
pub struct ChatOptions {
    /// Local model directory **or** a HuggingFace `owner/name` repo-id,
    /// resolved like `generate -m`. A bare name without a slash resolves as
    /// `mlx-community/<name>` (override the org with `MLXCEL_DEFAULT_ORG`).
    pub model: PathBuf,
    /// Model-store root override (`--models-dir`, issue #107).
    pub models_dir: Option<PathBuf>,
    /// Repository revision override (`--revision`, issue #1113).
    pub revision: Option<String>,
    /// What the in-process server is started with: sampling flags, `-n`,
    /// the KV cache mode, the adapter and the speculative drafter.
    pub(crate) server: CliServerSettings,
    /// Send the raw transcript as a completion instead of rendering the chat
    /// template (mirrors `generate --no-chat-template`).
    pub no_chat_template: bool,
    /// Also print the reasoning channel (dimmed on a TTY). The raw channel
    /// markers never print.
    pub show_reasoning: bool,
    /// Images attached to the first user message (`--image`).
    pub images: Vec<PathBuf>,
    /// `--image-soft-tokens`: the Gemma 4 image budget sent with every image.
    pub image_soft_tokens: Option<usize>,
}

/// Outcome of interpreting a single submitted line / block.
enum Action {
    /// A complete user message ready to send to the model.
    Send(String),
    /// `/bye` (or EOF) — leave the REPL.
    Exit,
    /// Empty input — reprompt without sending.
    Empty,
}

/// Result of dispatching a slash command.
#[derive(Debug, PartialEq, Eq)]
enum SlashOutcome {
    /// Input was not a slash command — treat it as a user message.
    NotACommand,
    /// A command was handled; continue the loop (no conversation reset).
    Handled,
    /// `/clear` — the transcript was emptied; the caller also starts a new
    /// server-side conversation.
    Cleared,
    /// `/image <path>` — attach an image to the next message.
    Image(PathBuf),
    /// `/bye` — leave the REPL cleanly.
    Exit,
}

/// Families the chat worker cannot hold a conversation with, and what to run
/// instead. Checked before the weights load.
fn non_chat_family_error(model_path: &Path) -> Option<anyhow::Error> {
    use mlxcel::models::ModelType;
    let model_type = mlxcel::models::get_model_type(model_path).ok()?;
    let message = match model_type {
        ModelType::DiffusionGemma | ModelType::Llada2Moe => {
            "Block-diffusion models do not support interactive chat yet; use a one-shot prompt: \
             mlxcel generate -m <model> -p \"...\""
        }
        ModelType::Florence2VLM => {
            "Florence-2 is an image-task model without a chat surface; run a task instead: \
             mlxcel generate -m <model> --image <image> -p '<CAPTION>' (or <OD>, <OCR>, ...)"
        }
        ModelType::NemotronVoiceChat => {
            "Nemotron VoiceChat is a speech-to-speech model without a text chat surface; run a \
             turn instead: mlxcel generate -m <model> --audio question.wav --output-audio \
             answer.wav [-p '<system prompt>']"
        }
        ModelType::NemotronParseVLM => {
            "Nemotron-Parse is a document-parsing model without a chat surface; parse a page \
             instead: mlxcel generate -m <model> --image <page> -p \
             '</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>'"
        }
        ModelType::NemotronParseV35VLM => {
            "Nemotron 3.5 Parse takes a single page and control prompt. Use \
             mlxcel generate -m <model> --image <page> -p \
             '</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>'"
        }
        _ => return None,
    };
    Some(anyhow!(message))
}

/// Run the interactive multi-turn chat REPL until the user exits.
///
/// # Errors
///
/// Returns an error if the model cannot be resolved or served, or the
/// terminal line editor cannot be initialized. A failed turn is reported and
/// the loop continues.
pub fn run_chat(mut opts: ChatOptions) -> Result<()> {
    let runtime = initialize_runtime_checked()?;
    super::generate::print_runtime_setup(&runtime);

    let model_path = mlxcel::downloader::resolve_model_source_with_override(
        &opts.model,
        opts.models_dir.as_deref(),
        opts.revision.as_deref(),
    )?;
    if let Some(err) = non_chat_family_error(&model_path) {
        return Err(err);
    }
    // `--image` files are read once, before the model loads, so a bad path
    // fails fast and the transcript holds the encoded bytes from then on.
    let initial_images = if opts.no_chat_template {
        if !opts.images.is_empty() {
            mlxcel::cli_notice!(
                "Note: --image is ignored with --no-chat-template; raw turns carry no media."
            );
        }
        Vec::new()
    } else {
        let images = image_data_uris(&opts.images)?;
        // The first message carries them all, and the transcript re-sends
        // them every turn, so more than the server's cap would fail turn one.
        check_image_budget(0, images.len(), server_image_cap())
            .map_err(|reason| anyhow!("--image: {reason}"))?;
        images
    };
    // issue #1350: the KV cache mode this family can really run, announced
    // once before the load banner.
    opts.server.kv_cache_mode = mlxcel::cli::turbo_args::resolve_and_announce_kv_cache_mode(
        opts.server.kv_cache_mode,
        &model_path,
    );
    // The REPL keeps the server default: prompt cache on, no warmup beyond
    // the first turn's own prefill.
    opts.server.prompt_cache = true;
    opts.server.warmup = false;

    mlxcel::cli_status!("Loading model from {model_path:?}...");
    let load_start = Instant::now();
    let server = InProcessServer::start(&opts.server.startup(&model_path))?;
    mlxcel::cli_status!(
        "Model loaded in {:.2}s.",
        load_start.elapsed().as_secs_f64()
    );
    if opts.server.max_tokens.is_none() {
        mlxcel::cli_status!(
            "Per-turn output: unlimited (-1) -> until EOS or the model context window."
        );
    }
    warn_if_base_model(&server, opts.no_chat_template);

    let mut editor = match DefaultEditor::new() {
        Ok(editor) => editor,
        Err(e) => {
            return shutdown_then_fail(
                server,
                anyhow!("Failed to initialize the interactive line editor: {e}"),
            );
        }
    };
    let interactive = io::stdin().is_terminal();
    print_banner(interactive);

    let display = TurnDisplay {
        show_reasoning: opts.show_reasoning,
    };
    let mut transcript: Vec<Turn> = Vec::new();
    let mut pending_images = initial_images;
    let mut conversation = 0u64;
    let session = std::process::id();

    loop {
        let user_text = match read_input(&mut editor, interactive) {
            Action::Exit => break,
            Action::Empty => continue,
            Action::Send(text) => text,
        };
        match handle_slash_command(&user_text, &mut transcript) {
            SlashOutcome::Exit => break,
            SlashOutcome::Cleared => {
                conversation += 1;
                pending_images.clear();
                continue;
            }
            SlashOutcome::Image(_) if opts.no_chat_template => {
                mlxcel::cli_notice!(
                    "error: /image needs the chat template; raw turns carry no media."
                );
                continue;
            }
            SlashOutcome::Image(path) => {
                // The whole transcript is re-sent every turn, so an image past
                // the server's per-request cap would fail every later turn
                // until `/clear`; refuse it here instead.
                if let Err(reason) = check_image_budget(
                    transcript_image_count(&transcript) + pending_images.len(),
                    1,
                    server_image_cap(),
                ) {
                    mlxcel::cli_notice!("error: cannot attach {}: {reason}", path.display());
                    continue;
                }
                // Read now, once: the transcript keeps the encoded image, so
                // later turns never depend on the file still being there.
                match image_data_uri(&path) {
                    Ok(uri) => {
                        mlxcel::cli_status!(
                            "Image {} attached to the next message.",
                            path.display()
                        );
                        pending_images.push(uri);
                    }
                    Err(err) => mlxcel::cli_notice!("error: {err:#}"),
                }
                continue;
            }
            SlashOutcome::Handled => continue,
            SlashOutcome::NotACommand => {}
        }

        transcript.push(Turn {
            message: ChatMessage {
                role: "user".to_string(),
                content: user_text,
            },
            images: std::mem::take(&mut pending_images),
        });
        let mut printer = TurnPrinter::new(display);
        let cache_key = format!("mlxcel-chat-{session}-{conversation}");
        let outcome = run_cancellable(|cancel| {
            if opts.no_chat_template {
                let body = mlxcel::cli::in_process_client::completion_request_body(
                    &concat_plaintext(&transcript_messages(&transcript)),
                    &opts.server,
                );
                server.complete(completion_request_from_json(body)?, cancel, |delta| {
                    printer.on_delta(delta)
                })
            } else {
                let mut body = mlxcel::cli::in_process_client::chat_request_body(
                    messages_json(&transcript, opts.image_soft_tokens),
                    &opts.server,
                );
                body["prompt_cache_key"] = json!(cache_key);
                server.chat(chat_request_from_json(body)?, cancel, |delta| {
                    printer.on_delta(delta)
                })
            }
        });
        match outcome {
            Ok(turn) => {
                printer.finish(&turn, "Restart");
                println!();
                if turn.cancelled {
                    // The interrupted exchange leaves the transcript, so the
                    // next turn does not answer a half-finished reply.
                    transcript.pop();
                } else {
                    transcript.push(Turn {
                        message: ChatMessage {
                            role: "assistant".to_string(),
                            content: turn.content,
                        },
                        images: Vec::new(),
                    });
                }
            }
            Err(err) => {
                println!();
                mlxcel::cli_notice!("error: {err:#}");
                transcript.pop();
            }
        }
    }

    mlxcel::cli_status!("Bye!");
    server.shutdown()
}

/// Print the one-time greeting / help hint.
fn print_banner(interactive: bool) {
    println!();
    mlxcel::cli_status!("mlxcel interactive chat. Type a message and press Enter.");
    mlxcel::cli_status!(
        "Commands: /bye (exit), /clear (reset conversation), /image <path>, /? or /help."
    );
    mlxcel::cli_status!(
        "Multiline: open and close a block with {MULTILINE_FENCE} on their own lines."
    );
    mlxcel::cli_status!("Ctrl-C while a reply streams stops that reply; a second Ctrl-C quits.");
    if !interactive {
        // Piped / redirected stdin: say so instead of looking hung.
        eprintln!("(non-interactive stdin detected: reading messages until EOF)");
    }
    println!();
}

/// Read one logical user submission: a single line, or a `"""`-fenced
/// multiline block. Returns an [`Action`] describing what to do next.
fn read_input(editor: &mut DefaultEditor, interactive: bool) -> Action {
    let prompt = if interactive { ">>> " } else { "" };
    let line = match editor.readline(prompt) {
        Ok(line) => line,
        // Ctrl-D / EOF (also fired at end of a piped stdin) exits cleanly so a
        // non-interactive invocation never hangs.
        Err(ReadlineError::Eof) => return Action::Exit,
        // Ctrl-C cancels the current line without exiting the REPL.
        Err(ReadlineError::Interrupted) => {
            mlxcel::cli_status!("(^C — type /bye to exit)");
            return Action::Empty;
        }
        Err(_) => return Action::Exit,
    };

    // Record the raw line in history (best-effort; history is non-essential).
    let _ = editor.add_history_entry(line.as_str());

    let trimmed = line.trim();

    // Triple-quote opens a multiline block: keep reading until the closing
    // fence (ollama-style). The opening fence may carry inline text after it.
    if let Some(rest) = trimmed.strip_prefix(MULTILINE_FENCE) {
        return read_multiline_block(editor, rest);
    }

    if trimmed.is_empty() {
        return Action::Empty;
    }

    Action::Send(trimmed.to_string())
}

/// Continue reading lines after an opening `"""` until the closing `"""`.
///
/// `first_rest` is whatever followed the opening fence on the same line. The
/// closing fence may appear alone or with trailing text before it; everything
/// up to (but not including) the fence is part of the message.
fn read_multiline_block(editor: &mut DefaultEditor, first_rest: &str) -> Action {
    let mut buf = String::new();

    // Inline text after the opening fence, e.g. `"""hello` starts the body.
    let first = first_rest.trim_start();
    if let Some(before) = first.strip_suffix(MULTILINE_FENCE) {
        // Single-line `"""body"""` form.
        return finalize_multiline(before);
    }
    if !first.is_empty() {
        buf.push_str(first);
        buf.push('\n');
    }

    loop {
        match editor.readline("... ") {
            Ok(line) => {
                let _ = editor.add_history_entry(line.as_str());
                if let Some(before) = line.strip_suffix(MULTILINE_FENCE) {
                    buf.push_str(before);
                    return finalize_multiline(&buf);
                }
                buf.push_str(&line);
                buf.push('\n');
            }
            // EOF mid-block: send whatever was accumulated so we never hang.
            Err(ReadlineError::Eof) => return finalize_multiline(&buf),
            Err(ReadlineError::Interrupted) => {
                mlxcel::cli_status!("(^C — multiline input discarded)");
                return Action::Empty;
            }
            Err(_) => return Action::Exit,
        }
    }
}

/// Trim a finished multiline body and turn it into a [`Action::Send`], or
/// [`Action::Empty`] when nothing meaningful was entered.
fn finalize_multiline(body: &str) -> Action {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        Action::Empty
    } else {
        Action::Send(trimmed.to_string())
    }
}

/// Handle a slash command, returning a [`SlashOutcome`] that tells the loop
/// whether to send the input as a message, continue, reset, or exit.
fn handle_slash_command(input: &str, transcript: &mut Vec<Turn>) -> SlashOutcome {
    if !input.starts_with('/') {
        return SlashOutcome::NotACommand;
    }
    // First whitespace-delimited token is the command.
    let mut words = input.split_whitespace();
    let command = words.next().unwrap_or(input);
    match command {
        "/bye" => SlashOutcome::Exit,
        "/clear" => {
            transcript.clear();
            mlxcel::cli_status!("Conversation cleared.");
            SlashOutcome::Cleared
        }
        "/image" => {
            let path = input["/image".len()..].trim();
            if path.is_empty() {
                println!("Usage: /image <path>");
                SlashOutcome::Handled
            } else {
                SlashOutcome::Image(PathBuf::from(path))
            }
        }
        "/?" | "/help" => {
            print_help();
            SlashOutcome::Handled
        }
        other => {
            println!("Unknown command: {other}. Type /? for the list of commands.");
            SlashOutcome::Handled
        }
    }
}

/// Print the slash-command help block (`/?`).
fn print_help() {
    let help = format!(
        "Available commands:\n\
         \x20 /bye           Exit the chat.\n\
         \x20 /clear         Reset the conversation (clears all prior turns).\n\
         \x20 /image <path>  Attach an image to the next message (vision models).\n\
         \x20 /?, /help      Show this help.\n\
         \x20 {MULTILINE_FENCE} ... {MULTILINE_FENCE}   Wrap multiline input as one message."
    );
    println!("{}", style::entries(&help, style::stdout_color()));
}

/// Raw, role-less concatenation for the explicit `--no-chat-template` path
/// (and template render-failure fallback when the user has opted into raw
/// mode). One newline between turns, nothing else — mirrors offline
/// `generate --no-chat-template` so completion-style usage is unaffected by
/// the structured fallback added in issue #133.
fn concat_plaintext(conversation: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in conversation {
        out.push_str(&msg.content);
        out.push('\n');
    }
    out
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod tests;
