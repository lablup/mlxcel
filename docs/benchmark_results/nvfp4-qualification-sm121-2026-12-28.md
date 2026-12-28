# NVFP4 qualification on SM121 — 2026-12-28

Status: **partial; keep automatic selection on W4A16**. This record preserves the usable evidence gathered during epic #4534 and makes every missing acceptance cell explicit. It does not claim completion of issue #4547.

## Decision

- Keep `MLXCEL_FP4_MODE=auto` on W4A16 for every tested NVFP4 projection. All five automatic arms matched the explicit W4A16 reference at every scored position.
- Do not promote dynamic dense W4A4 for the static Gemma 4 31B checkpoint. The exploratory native-kernel arm flipped 88/743 decided positions, increased corpus perplexity by 82.376%, and flipped a position whose W4A16 margin was 14.188 logits. Current production policy correctly refuses this arm and uses W4A16.
- Do not promote routed W4A4 for Gemma 4 26B-A4B. The production route flipped 46/630 decided positions, increased corpus perplexity by 1.540%, and reached a maximum flipped margin of 9.000 logits.
- Qwen3 30B-A3B routed W4A4 is promising but remains explicit-only: it flipped 0/568 decided positions and changed corpus perplexity by +0.101%, but verification widths, downstream tasks, serving throughput, peak memory and non-SM121 devices remain unqualified.
- Nemotron 3 Nano is a weight-only negative control for automatic selection, not full routed-W4A4 qualification. Automatic mode stayed W4A16. Explicit W4A4 selected the dense kernel while its incompatible two-projection ReLU-squared expert bank remained W4A16.

## Provenance and fixed inputs

The saved traces were captured on an NVIDIA GB10 (SM121) with CUDA 13.0.88. The unchanged W4A16 reference binary was `e8b07ca23`. Dense native-kernel exploration used `a461c6a08`; the later production-policy trace used `33ff33e8f`. Routed production integration used `3c1e3ac7b`, whose implementation is present on `main` as merge commit `256bdb5c3`.

Every quality comparison used TF32 disabled, bfloat16 checkpoint output dtype, the README corpus at `abc520dab`, two independent 512-position chunks, top eight logits, no context prefill, and the same forced token stream. Teacher forcing has no sampling seed. Graph mode and checkpoint repository revisions were not recorded. The checkpoint identities below therefore use the local directory name and `config.json` SHA-256; they are not substitutes for a Hugging Face revision.

| Checkpoint | Role | `config.json` SHA-256 |
|---|---|---|
| `models/gemma-4-31b-it-nvfp4` | Static dense NVFP4 | `aa03a6a490fb743b8186f09c60ec39a30fdbaf7c3a18dfef8e52a62c2beb9ae4` |
| `models/qwen3-8b-nvfp4` | Static dense non-Gemma control | `3442fb5c8fa88d838108bdb7b2ffdba7811d39741759644ac06b4787f5e8346a` |
| `models/gemma-4-26b-a4b-it-nvfp4` | Static routed GeGLU | `4e379cc809c617a49179a49140f553a2d6a5ec538ed480832b0c54f6ace43d98` |
| `models/qwen3-30b-a3b-nvfp4` | Static routed SwiGLU non-Gemma control | `f094c6e1e40663ef7e43fa74209540b5fc39ad4b5f5223f3939e312754d1444e` |
| `models/nvidia-nemotron-3-nano-30b-a3b-nvfp4` | Weight-only/mixed-path negative control | `f4fcbaaaed3ee215f86205a7600636cd930bde069f2b603d7ff908c046a0cd96` |

The machine-readable quality rows are in [`nvfp4-sm121-quality-2026-12-28.csv`](nvfp4-sm121-quality-2026-12-28.csv).

## Production-path quality evidence

All rows compare against the explicit W4A16 trace from `e8b07ca23`. “Decided” means the reference top-two gap was at least 2.0 logits. All candidate and reference traces had zero non-finite NLL or logit values.

| Checkpoint and arm | Observed execution | Top-1 flips | Decided flips | Max flipped margin | Reference-choice logit delta p50/p90/p99/max | Perplexity change |
|---|---|---:|---:|---:|---|---:|
| Gemma 4 31B, auto | dense W4A16 `qmm_sm80` | 0/1,024 | 0/743 | none | 0/0/0/0 | 0.000% |
| Gemma 4 31B, explicit W4A4 on production policy | dense W4A16 fallback, `w4a4_path_unavailable` | 0/1,024 | 0/743 | none | 0/0/0/0 | 0.000% |
| Qwen3 8B, auto | dense W4A16 `qmm_sm80` | 0/1,024 | 0/567 | none | 0/0/0/0 | 0.000% |
| Qwen3 8B, explicit W4A4 on production policy | dense W4A16 fallback, `w4a4_path_unavailable` | 0/1,024 | 0/567 | none | 0/0/0/0 | 0.000% |
| Gemma 4 26B-A4B, auto | routed W4A16 `gather_qmm_rhs_sm80` | 0/1,024 | 0/630 | none | 0/0/0/0 | 0.000% |
| Gemma 4 26B-A4B, explicit W4A4 | routed W4A4 `fused_moe_sm12x` | 237/1,024 | 46/630 | 9.000 | 0.875/3.438/10.828/23.758 | +1.540% |
| Qwen3 30B-A3B, auto | dense and routed W4A16 | 0/1,024 | 0/568 | none | 0/0/0/0 | 0.000% |
| Qwen3 30B-A3B, explicit W4A4 | dense W4A16 plus routed W4A4 `fused_moe_sm12x` | 41/1,024 | 0/568 | 0.875 | 0.375/1.125/3.000/5.375 | +0.101% |
| Nemotron 3 Nano, auto | dense and routed W4A16 | 0/1,024 | 0/543 | none | 0/0/0/0 | 0.000% |
| Nemotron 3 Nano, explicit W4A4 | dense W4A4 plus routed W4A16 fallback | 50/1,024 | 0/543 | 1.000 | 0.250/0.750/1.750/2.625 | +0.305% |

The metadata-only implementation behind PR #4567 was also a numerical negative control: explicit W4A16 matched the pre-change trace at 1,024/1,024 Gemma 4 26B-A4B positions and at the 64/64 Qwen3 8B positions that were captured. It proves that carrying calibration in configuration did not itself move W4A16. It is not the required combined config-only weight-only/auto cell; that cell remains runnable below.

### Exploratory dense-kernel evidence

Before the production static-activation guard landed, `a461c6a08` directly exercised the dynamic dense W4A4 kernel. These rows establish the kernel's numerical effect, not a currently admitted checkpoint path.

| Checkpoint | Observed execution | Top-1 flips | Decided flips | Max flipped margin | Reference-choice logit delta p50/p90/p99/max | Perplexity change |
|---|---|---:|---:|---:|---|---:|
| Gemma 4 31B | `nvfp4_cublaslt_block_scaled_prefill` | 234/1,024 | 88/743 | 14.188 | 1.000/4.562/9.750/16.438 | +82.376% |
| Qwen3 8B | `nvfp4_cublaslt_block_scaled_prefill` | 83/1,024 | 1/567 | 4.625 | 0.500/1.750/4.875/11.000 | +0.070% |

The largest Gemma 4 31B flip occurred at chunk 0 position 11: W4A16 chose token 236771 with a 14.188-logit margin, while W4A4 chose token 236781 and ranked the reference choice third. Gemma 4 26B-A4B's largest flip was chunk 1 position 411: W4A16 chose token 49699 with a 9.000-logit margin, while W4A4 chose token 3555 and ranked the reference choice fifth. Qwen3 8B's only decided flip was chunk 0 position 279 at a 4.625-logit margin; the W4A16 choice fell to rank four. These are not near-tie-only differences.

No downstream task suite or checkpoint-compatible model-wide W4A4 reference was captured. Corpus perplexity and decided-position disagreement are therefore the strongest available quality signals, not a complete downstream-quality verdict.

## Performance observations, not acceptance measurements

The trace logs contain one 512-row forward time per warm second chunk. They used the same candidate binary for auto and W4A4, but have no repetitions, dispersion, isolated thermal state, memory sample, TTFT, TPOT, or server workload. The static dense W4A4 rows also predate the production guard. They are retained only as directional observations.

| Checkpoint | Auto/W4A16, ms | W4A4, ms | Ratio | Interpretation |
|---|---:|---:|---:|---|
| Gemma 4 31B dense exploration | 878.39 | 334.92 | 2.62x | Numerically rejected and no longer production-admitted |
| Qwen3 8B dense exploration | 142.74 | 68.25 | 2.09x | Current static checkpoint falls back in production |
| Gemma 4 26B-A4B routed | 301.84 | 138.23 | 2.18x | Numerically rejected |
| Qwen3 30B-A3B routed | 297.51 | 135.88 | 2.19x | Promising; needs repeated acceptance cells |
| Nemotron 3 Nano mixed | 419.26 | 442.85 | 0.95x | Dense W4A4 cannot compensate for routed fallback in this observation |

Do not cite these ratios as throughput results. They explain which candidates merit the repeated runs below.

### Fixed-token timing on GB10

A follow-up used CUDA test-fast at `c7441702e` with a temporary timing loop around `forward_last_logits` and `forward`. The NVFP4 dispatch code was unchanged. For each checkpoint, run forced W4A16 and then explicit W4A4 in separate processes with TF32 off and execution tracing on. Use the first 512 token IDs from the README corpus and 64 single-token forwards with fixed continuation IDs, synchronizing each forward. Reset state between repetitions. Skip one warm-up and report medians of three runs per arm. Each total is the median of the paired sums.

| Checkpoint | Requested | Observed path | Prompt tok/s | Decode tok/s | Total s |
|---|---|---|---:|---:|---:|
| Gemma 4 26B-A4B | W4A16 | routed W4A16 | 2,041.2 | 29.2 | 2.446 |
| Gemma 4 26B-A4B | W4A4 | routed W4A4 | 4,361.8 | 29.7 | 2.275 |
| Qwen3 30B-A3B | W4A16 | routed W4A16 | 1,904.3 | 58.4 | 1.363 |
| Qwen3 30B-A3B | W4A4 | routed W4A4 | 4,243.1 | 60.0 | 1.188 |
| Gemma 4 31B | W4A16 | dense W4A16 | 914.0 | 6.9 | 9.901 |
| Gemma 4 31B | W4A4 | dense W4A16 | 837.5 | 6.7 | 10.126 |

The observed path describes only the indicated projection class. A W4A4 request with a W4A16 execution record measures fallback. Fixed process order, a single token stream and synchronous evaluation limit these results to screening. Startup, sampling, HTTP, concurrency and peak memory are outside this measurement. The broader acceptance matrix remains open.

## Missing acceptance matrix

| Cell | SM121 | SM100/103/110/120 | Status |
|---|---|---|---|
| 2 × 512 teacher-forced positions, width 512, no prefill | Recorded | Unavailable | Partial; current evidence above |
| Width 1/4/32 behind 512-token context | Not run | Unavailable | Required to exercise decode and verification shapes |
| Config-only weight-only auto negative control | Not run | Unavailable | Metadata-only W4A16 control and native weight-only checkpoint exist separately |
| Trusted checkpoint-compatible W4A4 reference | Not run | Unavailable | Required for declared static activation arithmetic |
| Held-out loss and downstream task quality | Not run | Unavailable | README corpus is not a held-out benchmark |
| Local short/512/long prompt performance with repeats | Not run | Unavailable | Required; include peak memory |
| Server 512/128 at c=1/8/32 with repeats | Not run | Unavailable | Required; include TTFT, TPOT and output throughput |
| Graph-off and graph-replay arms | Not run | Unavailable | Required where supported |
| Exact checkpoint repository revisions | Not recorded | Not recorded | Re-download or recover revisions before final acceptance |

## Runnable missing cells

These commands are intentionally not marked as passed. On GB10, run every GPU command through `gpu-lock`; on other shared hosts use their required lock. Build the exact revision first, record `git rev-parse HEAD`, `nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader`, CUDA version, checkpoint revision and config hash, and keep the two arms in clean processes.

### Teacher-forced decode and verification widths

```bash
MODEL=models/qwen3-30b-a3b-nvfp4
OP=routed_moe
CORPUS=docs/architecture.md
OUT=bench-results/nvfp4-qwen3-30b
mkdir -p "$OUT"

for width in 1 4 32; do
  chunks=$((256 / width))
  for mode in w4a16 auto w4a4; do
    gpu-lock run --tag "nvfp4-${mode}-w${width}" -- env MLX_ENABLE_TF32=0 MLXCEL_FP4_TRACE=1 MLXCEL_FP4_MODE="$mode" \
      ./target/test-fast/examples/logit_trace "$MODEL" "$CORPUS" "$width" "$chunks" 8 512 \
      >"$OUT/${mode}-w${width}.tsv" 2>"$OUT/${mode}-w${width}.trace"
  done
  python3 scripts/fp4_reference.py validate-trace "$OUT/w4a4-w${width}.trace" --format nvfp4 --op "$OP" --effective w4a4
  python3 scripts/compare_logit_traces.py "$OUT/w4a16-w${width}.tsv" "$OUT/auto-w${width}.tsv" --decided 2.0 >"$OUT/auto-w${width}.compare"
  python3 scripts/compare_logit_traces.py "$OUT/w4a16-w${width}.tsv" "$OUT/w4a4-w${width}.tsv" --decided 2.0 >"$OUT/w4a4-w${width}.compare"
done
```

Repeat with `gemma-4-26b-a4b-it-nvfp4`/`routed_moe`. For static dense Gemma 4 31B and Qwen3 8B, require `effective w4a16` on current production policy and confirm that requiring W4A4 fails; a W4A4-quality experiment must use a separately approved checkpoint-compatible path rather than bypassing the guard.

### Config-only weight-only negative control

```bash
SOURCE_MODEL=models/qwen3-8b-nvfp4
CONTROL_DIR=$(mktemp -d /tmp/nvfp4-weight-only.XXXXXX)
cp -as "$(realpath "$SOURCE_MODEL")"/. "$CONTROL_DIR"/
rm "$CONTROL_DIR/config.json"
jq 'del(.quantization_config.config_groups[].input_activations)' "$SOURCE_MODEL/config.json" >"$CONTROL_DIR/config.json"

for mode in w4a16 auto; do
  gpu-lock run --tag "nvfp4-weight-only-${mode}" -- env MLX_ENABLE_TF32=0 MLXCEL_FP4_TRACE=1 MLXCEL_FP4_MODE="$mode" \
    ./target/test-fast/examples/logit_trace "$CONTROL_DIR" docs/architecture.md 32 8 8 512 \
    >"bench-results/weight-only-${mode}.tsv" 2>"bench-results/weight-only-${mode}.trace"
done
python3 scripts/fp4_reference.py validate-trace bench-results/weight-only-auto.trace --format nvfp4 --op dense --effective w4a16
python3 scripts/compare_logit_traces.py bench-results/weight-only-w4a16.tsv bench-results/weight-only-auto.tsv --decided 2.0
```

Inspect the edited JSON before running and preserve its SHA-256 with the results. The temporary directory contains symlinks to the original checkpoint and a private config copy; deleting it must not touch the source model.

### Repeated local 32/512/8192 prompt performance

```bash
MODEL=models/qwen3-30b-a3b-nvfp4
QUAL_DIR=bench-results/nvfp4-local-qwen3-30b
mkdir -p "$QUAL_DIR"

for mode in w4a16 auto w4a4; do
  for prompt_tokens in 32 512 8192; do
    for rep in 1 2 3 4 5; do
      gpu-lock run --tag "nvfp4-local-${mode}-${prompt_tokens}-${rep}" -- env MLX_ENABLE_TF32=0 MLXCEL_FP4_TRACE=1 MLXCEL_FP4_MODE="$mode" \
        BENCH_RAW_DIR="$QUAL_DIR/raw-${mode}-${prompt_tokens}-${rep}" \
        ./scripts/bench_decode.sh --prompt-tokens "$prompt_tokens" --max-tokens 128 --warmup-tokens 20 \
        --cooldown 30 --big-cooldown 30 --output "$QUAL_DIR/${mode}-${prompt_tokens}-${rep}.csv" "$MODEL"
    done
  done
done
```

Report the median, p10/p90 or min/max, and per-repetition values for prefill and decode. Extract the MLX peak-memory lines from each raw log. Refuse comparisons when model, token counts, binary commit, pinned MLX commit, effective FP4 trace, or output text differ.

### Repeated 512/128 server ladder

```bash
MODEL=models/qwen3-30b-a3b-nvfp4
QUAL_DIR=bench-results/nvfp4-serving-qwen3-30b
mkdir -p "$QUAL_DIR"

for mode in w4a16 auto w4a4; do
  for rep in 1 2 3; do
    gpu-lock run --tag "nvfp4-serving-${mode}-${rep}" -- env MLX_ENABLE_TF32=0 MLXCEL_FP4_TRACE=1 MLXCEL_FP4_MODE="$mode" \
      python3 scripts/bench/serving_compare.py --engine mlxcel --model "$MODEL" --concurrency 1,8,32 --shapes 512x128 \
      --seed 4547 --out-dir "$QUAL_DIR/${mode}-${rep}" --csv "$QUAL_DIR/${mode}.csv"
  done
done
```

Preserve every raw client JSON and server log. Report mean and p99 TTFT/TPOT plus output throughput per repetition, dispersion across repetitions, request failures, OOMs, and peak memory. Run graph-off and graph-replay as separate arms with the exact server arguments recorded. On smaller devices, report an OOM or unavailable cell instead of reducing concurrency without saying so.

## References

- [FP4 execution and repeatable evidence](../fp4-execution.md#repeatable-correctness-and-quality-evidence)
- [Benchmark methodology](../benchmarks.md#judging-a-change-that-moves-the-numbers)
- [Serving comparison harness](../../scripts/bench/serving_compare.md)
- PR #4567: FP4 metadata preservation
- PR #4569: native NVFP4 dense W4A4
- PR #4572: routed NVFP4 across Blackwell
- PR #4576: production dense FP4 policy integration
- PR #4581: shared routed FP4 model adapters
- Issues #4525, #4534, #4547
