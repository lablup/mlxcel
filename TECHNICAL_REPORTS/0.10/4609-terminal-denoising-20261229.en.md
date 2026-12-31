# Technical Report: PR #4609 - Denoising display in the terminal

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4606)
**Languages**: Rust, documentation
**Risk Level**: Low to medium (new code runs only with `--diffusing`, but it handles signals and terminal state)

## Executive Summary

`mlxcel generate --diffusing` and one-shot `mlxcel run -p` redraw the block that is being denoised in place, after the final text, with the changed characters underlined. MIR (`diffusion`, `linear_speculative`) and DiffusionGemma support it. Without the flag, or when stdout is not a terminal, output is what it was. Most of the work was not the drawing but leaving the terminal right in every case: wide characters, resizes, signals, job control and terminals that stop reading.

## 1. Problem Statement

The engine already reported intermediate states to the server, but the command line printed only final tokens. Redrawing text in a terminal is harder than in a page: the program does not know where the cursor is, terminals disagree about character widths, and whatever scrolls off the window can no longer be erased.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Alternate screen | Rejected: the answer would vanish when the program ends |
| Compute the column where the block starts | Replaced during review: VS Code and tmux measure many emoji differently, and erasing from a computed column removed final text |
| **Adopted: the terminal keeps the position (save and restore cursor)** | Independent of how the terminal measures width |
| Draw a block taller than the window in full | Rejected: provisional text would stay in the scrollback. The rows that fit are drawn |
| Draw from the generating thread | Rejected: a slow or stopped terminal would hold up generation. A separate thread draws the newest state, at most about 30 times per second |
| Hide the cursor while drawing | Rejected: it would stay hidden if the process is killed |
| Pass control characters of the answer through | Rejected while redrawing: they would move the cursor. They are shown as symbols |
| Keep drawing after `bg` | Rejected: it erased the shell's prompt. In the background only final text is added |

## 3. Implementation

| File | Change |
|---|---|
| `src/commands/denoising_view.rs` | Turns final text, open block and window size into bytes; knows no model and no thread |
| `src/commands/denoising_output.rs` | Chooses plain or redrawn output, the drawing thread, signals and job control |
| `src/commands/denoising_test_terminal.rs` | Small terminal model that the unit tests draw into |
| `src/commands/generate_mir.rs`, `generate_diffusion.rs` | Pass final tokens and snapshots to the output |
| `src/server/model_worker.rs` | `provisional_text`, the server's decoding of a snapshot, shared with the command line |
| `src/main.rs` | `--diffusing`, `--diffusing-interval` |

## 4. Verification

Mac Studio, M3 Ultra, Metal, `test-fast` build, `mir-11b-preview`, greedy.

- Screen text and token ids equal the run without the flag in eight combinations of mode, prompt language and window size. Time per token differs by less than 1%.
- Piped output of `generate` and `run` is identical with and without the flag apart from timing.
- Ctrl+C, SIGTERM, Ctrl+Z with `fg` and `bg`, typed keys, resizes, `NO_COLOR` and `TERM=dumb` were run in a pseudo-terminal.
- Random emoji-heavy answers at a fixed window size, runs that differ from plain output: xterm.js with VS Code widths 266 of 300 before the position fix and 0 after, tmux 23 of 100 before and 0 after.
- A frame after about 1,800 tabs on one line took 1.07 s before the width was kept incrementally; the worst frame is 0.49 ms at 16,000 tabs after it.

## 5. Limits and Open Points

- Not run: DiffusionGemma on a real checkpoint, and Linux and Windows, including compiling there.
- A terminal with yet other emoji widths (Unicode 6), or a resize that ends right after such an emoji, can cost one character of the answer on the screen.
- Where Ctrl+Z cannot stop the process, for example as the only process of a container session, one line break stays in the answer on the screen.

## 6. Learning Points

- A program cannot know a terminal's cursor column from the text it wrote. Whatever must not be erased needs a position kept by the terminal.
- Job control has three states, not two. A program that redraws has to ask before each frame whether it still owns the terminal.
- Replaying recorded output in other terminal emulators found defects that a terminal model written with the code's own width rules could not.
