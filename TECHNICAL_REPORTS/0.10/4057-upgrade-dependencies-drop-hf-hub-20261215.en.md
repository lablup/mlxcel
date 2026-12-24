# Technical Report: PR #4057 - Upgrade Rust and web dependencies and drop hf-hub

**Date**: 2026-12-15
**Status**: Complete
**Languages**: Rust, TypeScript, YAML, Markdown
**Risk Level**: Medium (the TLS provider, the download client and the YAML parser changed)

## Executive Summary

Every Rust and web dependency moved to its latest release, so upstream bug and security fixes are picked up. Two changes go past version numbers: `hf-hub` is replaced by the reqwest client the downloader already had, and rustls runs on `aws-lc-rs` instead of `ring`. Generated text is the same as with the 0.9.0 binary on every model compared.

## 1. Technical Decisions

- **Remove `hf-hub` instead of upgrading it.** It was used only for the repository manifest and one tokenizer file, and it brought ureq, native-tls, openssl and a second reqwest. With one client, `MLXCEL_EXTRA_CA_CERTS` and the refusal to send a token over plain HTTP also cover the manifest request.
- **Switch to `aws-lc-rs` instead of allowing the deprecation.** rustls deprecated its ring provider, which has no post-quantum key exchange, and the warning failed clippy. The `ring` crate itself is not deprecated, so cluster authentication, frame protection and the connection pool still use it.
- **Accept the stricter YAML typing.** `serde-saphyr` 3 reads a quoted scalar as a string. A quoted number in a surgery config is now an error instead of a silent conversion. Tests pin both this and the string form that language-bias values accept.
- **Test for either form of disabled.** ui-common 0.2.2 keeps disabled buttons focusable and marks them with `aria-disabled`, so `element.disabled` is false. `design-system/disabled.ts` covers both forms.

## 2. Behavior Changes

| Area | Before | After |
|---|---|---|
| Quoted numbers and booleans in surgery YAML | converted | refused |
| Token saved in `$HF_HOME/token` | sent with the manifest request | not read; use `--token` or `HF_TOKEN` |
| HTTPS key exchange | X25519 and NIST curves | also X25519MLKEM768 |
| HTTPS server keys | P-521 and RSA-8192 refused | accepted |
| Initial WebUI JS, gzipped | 314 kB main chunk | 367 kB main chunk, within budget |

An EC key written with explicit curve parameters, the default of macOS LibreSSL's `openssl req`, is refused by both providers. The message changed from a parse failure to a key mismatch. Generate the key with `-pkeyopt ec_param_enc:named_curve`.

## 3. Verification

- **Gate:** `make verify` on the branch merged with main 965ba17a4 gave 20,593 passes and 5 failures, all present on main. Four fail every time on this host. `a_batched_causal_prefill_matches_each_row_alone` draws unseeded random input and fails at random: 30 of 40 runs with main's binary, 25 of 40 with this branch's.
- **WebUI:** contract, bundle, unit and Chromium gates pass. One headed WebKit timing budget (150 ms) fails here and on main; other jobs were running on the host.
- **Models:** greedy output was compared on Gemma 3, Granite 3.3, Granite 4.0 H, Falcon-H1, EXAONE 3.5, Qwen 2.5, Qwen4 and Phi-3 small (tiktoken, which uses fancy-regex), Florence-2 and moondream2.
- **Download:** published hashes match, and the files equal those from the old binary.
- **TLS:** 15 certificate and key pairs were loaded with both providers. Every pair `ring` accepted, `aws-lc-rs` accepts.
- **Supply chain:** the four crates that came with `aws-lc-rs` were compared file by file with their upstream commits and match.

Not run: the ACE-Music YAML path with a real checkpoint.

## 4. Held Back and Known Limits

- TypeScript 7 is outside the peer ranges of typescript-eslint and eslint-config-next. `matchit` and `generic-array` are pinned by their parents.
- The Windows ARM64 CUDA build fails on main's `qmv.cu`: the `__attribute__((weak))` from #3650 does not compile with MSVC as the host compiler. `aws-lc-sys` had already built in the same job.
- The Windows ARM64 build needs clang-cl for `aws-lc-sys`, according to its documentation; the hosted runner built it without extra setup.
