# GPT-OSS MXFP4 W4A4 qualification on GB10 — 2026-12-28

## Decision

Keep automatic execution on W4A16 for both GPT-OSS checkpoints.

- **GPT-OSS 20B:** do not promote. Explicit W4A4 reached `mxfp4_cutlass_grouped_gemm`, remained finite, and changed 1 of 439 decided positions, but increased held-out corpus perplexity by 16.379%. No throughput result offsets that regression.
- **GPT-OSS 120B:** do not promote. Explicit W4A4 reached `mxfp4_cutlass_grouped_gemm`, remained finite, and changed 1 of 474 decided positions with a 0.628% perplexity increase. The final shared-adapter and offset-cache rerun reproduces the earlier result byte for byte, but the width/context ladder, task accuracy, serving throughput, and memory cells are unrun.

This is a conservative default decision, not a rejection of the explicit experiment. `MLXCEL_FP4_MODE=w4a4` remains available on supported shapes and exact registered Blackwell images. The evidence does not authorize a family-wide or per-model automatic exception to the weight-only policy.

## Scope and pinned inputs

| Item | Value |
|---|---|
| Hardware used by the retained traces | NVIDIA GB10, compute capability 12.1 |
| W4A16 baseline source | `e8b07ca23` (`test(fp4): add independent arithmetic and execution evidence`) |
| Final shared-adapter implementation source | `3c1e3ac7b` (`refactor(fp4): share routed expert adapters`), merged unchanged as `256bdb5c3` |
| Offset-cache runtime source | PR #4582 commit `85274365c`; the rerun binary was built at local merge `a94c24de3`, whose only additional #4579 changes are a Qwen4 assertion and its explanatory comment |
| Rerun binary | `/tmp/mlx-fp4-plan-4525/cache4545`, SHA-256 `03c82a7e63ab4ab66e68a60167c11e154d36060cae8d31fe098af0bfe7d6a43e` |
| Rerun command | `/tmp/mlx-fp4-plan-4525/routed.sh cache4545 <model>`, which ran each mode under `gpu-lock` with the fixed corpus and TF32 disabled |
| 20B checkpoint | `mlx-community/gpt-oss-20b-MXFP4-Q4@f356f2747216d7e98fee755df25987459fc19089` |
| 120B checkpoint | `mlx-community/gpt-oss-120b-MXFP4-Q4@bce781bef0f2fc85ed4e575af74054f5aad73ddd` |
| Checkpoint conversion | mlx-lm 0.27.0, weight-only MXFP4 experts; affine attention; 8-bit routers |
| Corpus | `/tmp/mlx-fp4-plan-4525/corpus.md`, SHA-256 `8de577aa727bcb529ba0ffd474109a1813bbba8886890262bd5f9b0397fedd6d`, 6,262 tokens |
| Retained trace shape | One invocation per arm with two sequential 512-position teacher-forced chunks, top-8 logits, no separate prefill, TF32 disabled |
| Decision margin | Reference top-two gap at least 2.0 logits |

The local checkpoint metadata files match the pinned repository revisions. For 20B, SHA-256 is `e8ec3c105ab83e913a75baf587de778083ada1af3fac68d807e75ff926240e38` for `config.json`, `0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3` for `tokenizer.json`, and `065001869dd5ffd332419a432127467191b1bb0fd5c463dd0dc51f1359728a27` for `model.safetensors.index.json`. For 120B, the corresponding hashes are `d15a4db435befc6d28eff75c34f25386fb77ae56b88630857f372fd1fc25289d`, `0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3`, and `6b2aab23124d1b9761c64a4f0076c8ecaf8955ed1d09f217aa9fb82c568991a6`.

## Quality evidence

The W4A16 artifact is the unchanged base. `auto` is the weight-only control and must remain W4A16 with a non-null fallback reason. Explicit W4A4 is compared against the W4A16 artifact over the identical forced token stream.

| Model | Candidate provenance | Arm | Requested → effective path | Kernel | Positions | Top-1 flips | Decided flips (gap ≥ 2) | Largest flipped gap | Reference-choice logit delta p50 / p90 / p99 / max | Perplexity, baseline → arm | Non-finite |
|---|---|---|---|---|---:|---:|---:|---:|---|---|---:|
| GPT-OSS 20B | `cache4545`, GPT-OSS runtime at `85274365c` | `auto` | auto → W4A16 | `dequant_grouped_gemm` | 1,024 | 0 (0.000%) | 0 / 439 (0.000%) | none | 0 / 0 / 0 / 0 | 9.3207 → 9.3207 (+0.000%) | 0 / 0 |
| GPT-OSS 20B | `cache4545`, GPT-OSS runtime at `85274365c` | `w4a4` | W4A4 → W4A4 | `mxfp4_cutlass_grouped_gemm` | 1,024 | 134 (13.086%) | 1 / 439 (0.228%) | 2.312 | 0.500 / 2.250 / 4.875 / 9.250 | 9.3207 → 10.8473 (+16.379%) | 0 / 0 |
| GPT-OSS 120B | `cache4545`, GPT-OSS runtime at `85274365c` | `auto` | auto → W4A16 | `fp_gather_qmv` | 1,024 | 0 (0.000%) | 0 / 474 (0.000%) | none | 0 / 0 / 0 / 0 | 6.5153 → 6.5153 (+0.000%) | 0 / 0 |
| GPT-OSS 120B | `cache4545`, GPT-OSS runtime at `85274365c` | `w4a4` | W4A4 → W4A4 | `mxfp4_cutlass_grouped_gemm` | 1,024 | 64 (6.250%) | 1 / 474 (0.211%) | 2.625 | 0.250 / 0.875 / 2.875 / 6.250 | 6.5153 → 6.5563 (+0.628%) | 0 / 0 |

The final shared-adapter and offset-cache rerun is complete for both sizes. The 20B `auto` and W4A4 TSVs are byte-identical to `adapt4544-gpt-oss-20b-mxfp4-{auto,w4a4}.tsv`; the 120B pair is byte-identical to `mxr-cleared-gpt-oss-120b-mxfp4-q4-{auto,w4a4}.tsv`. Their generated `.compare` files are also byte-identical. This both resolves the earlier 120B integration-provenance gap and shows that the view-and-offset-aware cache change did not move these fixed-corpus logits. It does not establish any performance result.

The arithmetic tolerance is defined independently in [`docs/fp4-execution.md`](../fp4-execution.md): `gamma(K) * sum(abs(a_i * w_i))` plus one ULP of the declared output dtype. The grouped implementation's independent per-expert oracle, swapped-scale negative control, route validation, affine-attention boundary, per-expert bias order, and clamped/alpha-scaled SwiGLU tests were recorded by PR #4573 and PR #4581. This qualification did not rebuild or rerun them.

The campaign froze a 2.0-logit decided-position boundary and required zero non-finite values before the retained candidate traces. It did not freeze acceptable decided-flip, perplexity, or task-accuracy thresholds before observing the candidates. Consequently, these traces may reject a default on clear regression or incomplete evidence, but cannot retrospectively approve one.

## Phase switching on GB10

A separate experiment on `c7441702e` used a temporary GPT-OSS expert mask in the CUDA test-fast build with TF32 disabled. It toggled grouped W4A4 independently by layer before prefill and before decode, with ordinary W4A16 sorting thresholds for disabled layers. The mask was local instrumentation. Production automatic selection is unchanged.

For timing, use the first 512 README tokens, evaluate the final prompt logits, then feed 64 fixed continuation tokens individually through the same KV state. Synchronize each forward. Warm each arm once, rotate the starting arm between rounds and take independent medians of rates and paired wall times. This excludes sampling and HTTP overhead. The 20B runs used five rounds and 120B used three.

| Model | Expert prefill | Expert decode | Prompt tok/s | Decode tok/s | Total s |
|---|---|---|---:|---:|---:|
| 20B | W4A16 | W4A16 | 936 | 79.7 | 1.349 |
| 20B | W4A4 | W4A4 | 3,817 | 60.0 | 1.200 |
| 20B | W4A4 | W4A16 | 3,803 | 80.0 | 0.933 |
| 20B | W4A4 on layers 4–19 only | W4A16 | 1,867 | 77.3 | 1.102 |
| 120B | W4A16 | W4A16 | 406 | 53.6 | 2.453 |
| 120B | W4A4 | W4A4 | 1,299 | 41.7 | 1.927 |
| 120B | W4A4 | W4A16 | 1,297 | 52.2 | 1.620 |

At 256 single-token steps on 20B, the median total over three measured rounds rose from 3.789 s on W4A16 to 4.417 s on full W4A4. Switching back to W4A16 after prefill took 3.425 s. A faster prompt can conceal slower decoding in short runs.

### Continuation quality with retained KV

On the same build, split the first 5,184 tokens of `docs/architecture.md` into nine disjoint windows. For each arm and window reset state, evaluate the last prompt row after 512 tokens, then feed 63 identical ground-truth tokens one by one with the original KV state. Score 64 targets per window including the first prediction. Switch precision only after evaluating the prompt. Compare with a zero mask for all expert projections using the same binary. Both models traced `mxfp4_cutlass_grouped_gemm` and W4A16 kernels. The corpus informed earlier exploratory work and cannot serve as an independent acceptance set.

| Model | W4A4 expert coverage | Relative PPL | Top-1 flips | Decided flips | Largest flipped margin |
|---|---|---:|---:|---:|---:|
| 20B | Prefill only | +5.060% | 35/576 | 0/132 | 0.8125 |
| 20B | Prefill only, layers 4–19 (zero-based) | +1.644% | 32/576 | 0/132 | 1.5625 |
| 20B | Prefill and decode | +7.483% | 60/576 | 0/132 | 1.125 |
| 120B | Prefill only | +0.831% | 35/576 | 0/163 | 0.75 |
| 120B | Prefill and decode | +3.069% | 46/576 | 0/163 | 0.75 |

The PPL change uses the exponential of the mean paired NLL difference, minus one. All recorded NLLs and top-eight logits were finite. On 20B the faster all-layer prefill exceeded the exploratory 2% budget. Protecting the outer layers reduced that loss. Neither result establishes a safe default. Recheck candidate selection through the production path and independent held-out data in #4586.

## Serving acceptance matrix

The original traces provide no serving throughput measurement. The per-chunk wall times in the trace logs are single readings from different binaries and cache states; they are not repeated, counterbalanced, or serving-path measurements.

| Hardware / CC | Model | Mode | Shape / concurrency | Repeats | Prefill rate | Decode rate | TTFT | TPOT | Output throughput | Peak memory | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| GB10 / SM121 | 20B | W4A16 / auto / W4A4 | pp512/tg128, c=1/8/32 | 0 | — | — | — | — | — | — | Not run |
| GB10 / SM121 | 20B | W4A16 / auto / W4A4 | pp4096/tg128, c=1/8/32 | 0 | — | — | — | — | — | — | Not run |
| GB10 / SM121 | 120B | W4A16 / auto / W4A4 | pp512/tg128, c=1/8/32 | 0 | — | — | — | — | — | — | Not run |
| GB10 / SM121 | 120B | W4A16 / auto / W4A4 | pp4096/tg128, c=1/8/32 | 0 | — | — | — | — | — | — | — | Not run |
| SM100/103 | 20B and 120B | W4A16 / auto / W4A4 | all | 0 | — | — | — | — | — | — | Hardware unavailable |
| SM110 | 20B and 120B | W4A16 / auto / W4A4 | all | 0 | — | — | — | — | — | — | Hardware unavailable |
| SM120 | 20B and 120B | W4A16 / auto / W4A4 | all | 0 | — | — | — | — | — | — | Hardware unavailable |

The 120B checkpoint did fit the GB10 host for the retained teacher-forced trace. That proves a reproducible larger-memory correctness run, not c=32 capacity or throughput.

## Reproduce the retained quality cells

Build the baseline and candidate in separate worktrees with the CUDA target pinned to the host. The commands below intentionally keep the baseline W4A16, automatic fallback, and explicit W4A4 in clean processes.

```bash
export MLX_ENABLE_TF32=0
export MLXCEL_FP4_TRACE=1
export CORPUS=/tmp/mlx-fp4-plan-4525/corpus.md
export OUT=/tmp/gpt-oss-mxfp4-qualification
mkdir -p "$OUT"

# Build examples from clean worktrees at e8b07ca23 and the exact candidate source, PR #4582 commit 85274365c (or local merge a94c24de3 when reproducing the retained binary).
# CARGO_TARGET_DIR=/tmp/target-fp4-baseline MLX_CUDA_ARCHITECTURES=121 cargo build --profile test-fast --features cuda --example logit_trace
# CARGO_TARGET_DIR=/tmp/target-fp4-candidate MLX_CUDA_ARCHITECTURES=121 cargo build --profile test-fast --features cuda --example logit_trace
export BASE=/tmp/target-fp4-baseline/test-fast/examples/logit_trace
export CAND=/tmp/target-fp4-candidate/test-fast/examples/logit_trace

for model in gpt-oss-20b-mxfp4 gpt-oss-120b-mxfp4-q4; do
  gpu-lock run --tag "4548-baseline-$model" -- env MLXCEL_FP4_MODE=w4a16 "$BASE" "models/$model" "$CORPUS" 512 2 8 > "$OUT/$model-w4a16.tsv" 2> "$OUT/$model-w4a16.trace"
  for mode in auto w4a4; do
    gpu-lock run --tag "4548-$mode-$model" -- env MLXCEL_FP4_MODE="$mode" "$CAND" "models/$model" "$CORPUS" 512 2 8 > "$OUT/$model-$mode.tsv" 2> "$OUT/$model-$mode.trace"
    python3 scripts/compare_logit_traces.py "$OUT/$model-w4a16.tsv" "$OUT/$model-$mode.tsv" --decided 2.0 > "$OUT/$model-$mode.compare"
  done
  python3 scripts/fp4_reference.py validate-trace "$OUT/$model-auto.trace" --format mxfp4 --op routed_moe --effective w4a16
  ! python3 scripts/fp4_reference.py validate-trace "$OUT/$model-auto.trace" --format mxfp4 --op routed_moe --effective w4a4
  python3 scripts/fp4_reference.py validate-trace "$OUT/$model-w4a4.trace" --format mxfp4 --op routed_moe --effective w4a4
done
```

## Runnable missing quality cells

The retained 512-wide trace is a prefill-like grouped projection. It does not cover decode, a verification block, a wider continuation behind context, or chunked prefill. Run the same forced token stream at widths 1, 4, and 32 behind both 512 and 4,096 tokens of context. These commands also preserve the W4A16 fallback control and actual-kernel validation.

```bash
export MLX_ENABLE_TF32=0
export MLXCEL_FP4_TRACE=1
export MLXCEL_TRACE_BATCH_ROWS=1
export MLXCEL_TRACE_PREFILL_CHUNK=512
export CORPUS=/tmp/mlx-fp4-plan-4525/corpus.md
export BIN=./target/test-fast/examples/logit_trace
export OUT=/tmp/gpt-oss-mxfp4-widths
mkdir -p "$OUT"

for model in gpt-oss-20b-mxfp4 gpt-oss-120b-mxfp4-q4; do
  for prefill in 512 4096; do
    for width in 1 4 32; do
      chunks=$((256 / width))
      for mode in w4a16 auto w4a4; do
        tag="$OUT/$model-p${prefill}-w${width}-$mode"
        gpu-lock run --tag "4548-$model-p${prefill}-w${width}-$mode" -- env MLXCEL_FP4_MODE="$mode" "$BIN" "models/$model" "$CORPUS" "$width" "$chunks" 8 "$prefill" > "$tag.tsv" 2> "$tag.trace"
      done
      python3 scripts/fp4_reference.py validate-trace "$OUT/$model-p${prefill}-w${width}-auto.trace" --format mxfp4 --op routed_moe --effective w4a16
      ! python3 scripts/fp4_reference.py validate-trace "$OUT/$model-p${prefill}-w${width}-auto.trace" --format mxfp4 --op routed_moe --effective w4a4
      python3 scripts/fp4_reference.py validate-trace "$OUT/$model-p${prefill}-w${width}-w4a4.trace" --format mxfp4 --op routed_moe --effective w4a4
      python3 scripts/compare_logit_traces.py "$OUT/$model-p${prefill}-w${width}-w4a16.tsv" "$OUT/$model-p${prefill}-w${width}-w4a4.tsv" --decided 2.0 > "$OUT/$model-p${prefill}-w${width}.compare"
      cmp "$OUT/$model-p${prefill}-w${width}-w4a16.tsv" "$OUT/$model-p${prefill}-w${width}-auto.tsv"
    done
  done
done
```

`MLXCEL_TRACE_BATCH_ROWS=1` keeps the traced row on the production batched path, and `MLXCEL_TRACE_PREFILL_CHUNK=512` makes the 4,096-token context arrive as eight prefill forwards. Task accuracy is not measured. The repository has no frozen GPT-OSS task suite for this decision, and selecting a dataset or tolerance after seeing the logit results would not be a predeclared gate. A follow-up must name the dataset revision, few-shot/template settings, seeds, scoring implementation, and per-model non-regression threshold before running either arm.

## Runnable missing performance and memory cells

Use the same release binary for all three modes. Run each serving matrix three times with distinct output directories; `serving_compare.py` uses the same third-party client, checks request completion and decode activity, and reports TTFT, TPOT, and output throughput. `MLXCEL_FP4_TRACE=1` leaves kernel evidence in each server log. The whole matrix must hold `gpu-lock` on shared GB10 hosts.

```bash
export BIN=./target/release/mlxcel-server
export CSV=/tmp/gpt-oss-mxfp4-serving.csv
export MLX_ENABLE_TF32=0

for model in gpt-oss-20b-mxfp4 gpt-oss-120b-mxfp4-q4; do
  for mode in w4a16 auto w4a4; do
    for rep in 1 2 3; do
      out="/tmp/gpt-oss-mxfp4-serving/$model/$mode/rep-$rep"
      MLXCEL_FP4_MODE="$mode" MLXCEL_FP4_TRACE=1 gpu-lock run --tag "4548-serving-$model-$mode-$rep" -- python3 scripts/bench/serving_compare.py --engine mlxcel --mlxcel-bin "$BIN" --model "models/$model" --concurrency 1,8,32 --shapes 512x128,4096x128 --out-dir "$out" --csv "$CSV"
      if [ "$mode" = w4a4 ]; then
        python3 scripts/fp4_reference.py validate-trace "$out/mlxcel_server.log" --format mxfp4 --op routed_moe --effective w4a4
      else
        python3 scripts/fp4_reference.py validate-trace "$out/mlxcel_server.log" --format mxfp4 --op routed_moe --effective w4a16
      fi
    done
  done
done
```

Capture B=1 prefill/decode rates and MLX allocator peak memory with the existing decode harness. Keep its raw logs outside the tracked result tree and retain only the final summary rows.

```bash
export MLX_ENABLE_TF32=0
for model in gpt-oss-20b-mxfp4 gpt-oss-120b-mxfp4-q4; do
  for mode in w4a16 auto w4a4; do
    for prompt in 512 4096; do
      for rep in 1 2 3; do
        raw="/tmp/gpt-oss-mxfp4-memory/$model/$mode/p$prompt/rep-$rep"
        mkdir -p "$raw"
        MLXCEL_FP4_MODE="$mode" MLXCEL_FP4_TRACE=1 BENCHMARKS_DIR=/tmp/gpt-oss-mxfp4-memory/csv BENCH_RAW_DIR="$raw" gpu-lock run --tag "4548-memory-$model-$mode-p$prompt-r$rep" -- ./scripts/bench_decode.sh "models/$model" --prompt-tokens "$prompt" --max-tokens 128 --no-pre-warm --suffix "4548-$mode-p$prompt-r$rep"
      done
    done
  done
done
```

The three modes are intentionally separate processes because the policy is process-global. Treat `auto` as the forced fallback control only when its trace says `effective_mode=w4a16` with a non-null reason. A requested W4A4 mode without a matching execution record is not a W4A4 result.

## Unverified cells and limitations

- The original full-width evidence uses the completed GB10 `gpu-lock` reruns under `/tmp/mlx-fp4-plan-4525/cache4545-*`, produced with the test-fast `cache4545` binary, the fixed corpus, and TF32 disabled.
- Runtime execution is available only for GB10/SM121. SM100/103, SM110, and SM120 are unverified hardware cells, not passes.
- The original full-width traces do not cover widths 1, 4, or 32 behind fixed context, chunked prefill, deterministic replay at those widths, task accuracy, serving c=1/8/32, TTFT, TPOT, output throughput, or peak memory.
- The full-width 20B and 120B reruns cover only this one 512-wide, no-prefill teacher-forced shape. Byte identity with earlier artifacts is a correctness and regression result, not throughput, latency, memory, decode-width, or long-context coverage.
- The issue remains incomplete until the missing matrices are run or explicitly waived. This report does not enable a default and does not close issue #4548.

## References

- [FP4 execution contract and evidence recipe](../fp4-execution.md)
- [Benchmark methodology](../benchmarks.md#judging-a-change-that-moves-the-numbers)
- [PR #4573 grouped MXFP4 report](../../TECHNICAL_REPORTS/0.10/4573-grouped-mxfp4-gpt-oss-20261228.en.md)
- [PR #4581 shared routed-adapter report](../../TECHNICAL_REPORTS/0.10/4581-routed-fp4-model-adapters-20261228.en.md)
- Epic #4534 and issue #4548
