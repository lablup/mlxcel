# FP4 execution in inference

The [global override](environment-variables.md#fp4-execution-policy) controls activation precision. A weight tag alone cannot establish the activation scheme. NVFP4 and MXFP4 both store E2M1 values, but NVFP4 uses blocks of 16 with E4M3 scales and MXFP4 uses blocks of 32 with E8M0 scales. Keep the original scale interpretation when selecting a kernel.

CUDA FP4 dispatch uses `mlxcel_core::fp4_capability`, which keeps compatible feature-specific target images, linked kernel entry points, and live per-device compute capabilities as separate facts. Device attributes are cached once per physical device; selection reads only the current default device index. The Sm100 CUTLASS NVFP4 dense and gated kernels are registered for exact SM100a, exact SM103a, and the SM100f family image. NVIDIA defines SM100f as compatible with compute capabilities 10.0, 10.3 and later 10.x devices, while SM100a remains valid only on 10.0 ([NVIDIA's family-specific architecture guidance](https://developer.nvidia.com/blog/nvidia-blackwell-and-nvidia-cuda-12-9-introduce-family-specific-architecture-features/)). A plain `100` build retains its generic target and adds an exact SM100a image only to the FP4 translation units, including with CUDA 12.8 and older. Operators can request `100f` explicitly on CUDA 12.9 or later to emit the compatible family image. If `100` and a real `100f` target are both requested, the generic entry retains compute_100 PTX but omits its colliding real image so nvcc emits only one SM100-family real-code slot. Exact SM110, SM120 and SM121 builds register cuBLASLt's NVFP4 block-scaled dense implementation. The static gated cuBLASLt entry point is retained only for direct experimental tests: production does not call it because a lazy cuBLASLt no-algorithm result cannot cross the primitive boundary safely. Production composes the shared dense projections when their activation contract permits it and otherwise retains W4A16. The routed grouped kernel has separate exact registrations for SM100a (B200), SM103a (B300), SM110a, SM120a and SM121a; SM100, SM103 and SM110 share one CUTLASS Sm100 definition, while SM120 and SM121 retain the Sm120 definition. Direct CUDA 13.0 compiles and SASS inspection confirm native block-scaled `UTCOMMA` instructions in all three Sm100-definition images. SM100f does not inherit routed support. Unknown minor and future major versions report unavailable until a compatible target is registered. A generic cubin or forward-JIT PTX match never implies FP4 MMA compatibility. The cuBLASLt dequantized NVFP4/MXFP8 W4A16 fallback on compute capability 10.x remains separate from this native W4A4 registration.

Dense MXFP4 uses a separate CUTLASS translation unit and native `mx_float4_t` block-scaled MMA, never the NVFP4 cuBLASLt mode. Exact SM100, SM103, SM110, SM120 and SM121 images are registered only when their architecture-specific target is compiled; unknown minor and future major versions decline. Its dynamic packer owns the group-32 arithmetic: E2M1 round-to-nearest/ties-to-even, low nibble first, `ceil(log2(amax / 6))` clamped to `[-127, 127]`, UE8M0 code zero for an all-zero block, and UE8M0 `0xff` plus zero data codes for a block containing NaN or infinity. The dense kernel requires output features and K to be multiples of 128. The grouped expert capability is registered separately with expert-major layout, output features in multiples of 8 and K in multiples of 32, including GPT-OSS 20B's 2880-wide residue tiles. Its shared projection adapter is used by both `SwitchLinear` and bias-carrying custom experts, and clears the complete physical activation-scale plane before packing so CUTLASS K tails and padded expert rows cannot retain allocator data between launches. A partial shape falls back before either MX kernel launches. A generic cubin or forward-JIT PTX match never implies FP4 MMA compatibility. This exact-kernel registry does not disable the separately validated dequantized paths.

The current capability descriptors publish the activation scheme, operation, input dtype, weight layout, dimension alignment, device-workspace requirement and graph-capture support. Builds without a target image or optional entry point report `kernel not compiled` or `missing symbol` separately; neither path launches. CUDA weight-scale and tactic caches include the physical device and kernel variant so mixed-device serving cannot reuse another adapter's state.

### Scale reuse and serving checks

CUDA reuses tiled weight scales separately for dense, routed NVFP4 and routed MXFP4 layouts. Each cache checks the device, stream, kernel variant, source storage, byte offset and shape. Contiguous slices of one bank can carry different exponents. A cache miss drops entries whose only remaining storage owner is the cache, and each layout keeps at most 512 entries. The encoder retains each tile through its asynchronous use. Activation scales and workspaces belong to individual operations.

Run the following commands in separate terminals on a CUDA host with a local checkpoint. On GB10, run the server under `gpu-lock run --tag fp4-serving --` with the environment set before the lock command.

```sh
MLXCEL_FP4_MODE=w4a4 MLXCEL_FP4_TRACE=1 MLX_ENABLE_TF32=0 MLXCEL_DECODE_GRAPHS=verify \
  target/test-fast/mlxcel-server -m models/gpt-oss-20b-mxfp4 --metrics \
  --parallel 2 --ctx-size 4096 --prefill-chunk-size 64 --port 19454
python3 scripts/check_fp4_serving.py --port 19454
```

Repeat with `MLXCEL_DECODE_GRAPHS=0` and `MLXCEL_FP4_MODE=w4a16` as controls. Inspect the server trace for the effective kernel. The probe compares isolated greedy token IDs with concurrent requests of unequal lengths in both orders and prints prefill and graph counters. Use `--require-replay` on eligible paths. A zero replay count leaves graph execution unverified.

## Checkpoint metadata and calibration

The shared loader normalizes FP4 declarations from the root and `text_config`, including vendor `config_groups`, per-module `quantized_layers`, MLX quantization maps, and `ignore` / `exclude_modules`. Matching is performed against both the checkpoint path and the normalized text/VLM path. The most specific per-module declaration wins; conflicting weight formats are load errors, while conflicting activation declarations fall back to W4A16. A dynamic declaration remains dynamic, and an MXFP4 weight-only declaration such as GPT-OSS does not imply FP4 activations.

Static ModelOpt or compressed-tensors activation calibration is retained only for a projection that declares static NVFP4 and is not excluded. Projection scales are normalized to one-element f32 tensors. Per-expert scales are kept in router order as a flat f32 vector; a partial, malformed, non-finite, negative, or wholly-zero activation-scale bank is treated as unavailable without invalidating its W4A16 weights. Zero entries inside an otherwise usable bank are allowed because calibration may not route a sample to every expert.

Weight metadata is not optional. Packed shape, block-scale shape and dtype, the per-tensor scale convention, and scale values are validated before the native plane is bound. A weight tensor scale must be finite and positive. Block scales may be zero, but NaN, infinity, or negative decoded scales fail the load. Compressed-tensors reciprocal scales are inverted only for a static declaration; dynamic and weight-only declarations never synthesize static calibration.

After sanitization and namespace transforms, the production text and VLM loaders attach one normalized execution marker to each dense FP4 projection. `UnifiedLinear`, tied quantized heads and fused-QKV construction retain that disposition without copying the packed weight. Weight-only and dynamic projections may reach the existing dynamic dense W4A4 QMM only when an explicit global request or the existing NVFP4 rollout switch asks for it. MoE router/score projections are always excluded because changing their logits can change discrete expert selection; stacked `.experts`, `.switch_glu` and `.switch_mlp` banks remain owned by routed execution. Static, excluded, format-incompatible, conflicting-declaration and active-adapter projections add a broadcast singleton batch axis to the packed weight and scales. That is a supported QMM layout with the same output shape and dtype, but it fails the two-dimensional-weight preflight of both dynamic dense W4A4 kernels and therefore retains W4A16 without a float32 sentinel multiply. On CUDA, the evaluator removes only this singleton axis after all dynamic W4A4 admission has declined when the activation is an unbatched vector or matrix, restoring ordinary W4A16 qmv, qmm and dequant-GEMM selection through zero-copy views. Genuinely batched inputs retain the conservative batched composition. A fused attention or MLP helper that cannot carry this guard falls back to the projection-by-projection graph. Mixed q/k/v dispositions remain split rather than being concatenated under one decision.

## Consumer inventory

This table tracks integration work for [the FP4 epic](https://github.com/lablup/mlxcel/issues/4534). The last column describes planned coverage. An issue link does not imply that a kernel is available.

| Consumer | Current boundary | Test or planned adapter |
|---|---|---|
| Shared text and VLM loaders, including Gemma, Qwen VL and Youtu | ModelOpt and compressed-tensors aliases in `sanitize.rs` and per-module decisions in `modelopt_mixed_precision.rs` must survive namespace changes | #4536 checks original and normalized names, exclusions and conflicting declarations |
| Raon, Qwen4 experimental, Laguna, Kimi K3 and Inkling custom paths | Preserve custom export validation, mixed FP8/affine layers and per-expert scales. A converted dense or affine weight no longer has a native FP4 plane | #4536 audits the repackers and #4544 covers specialized experts |
| Shared `Linear` and quantized projections in `mlxcel-core/src/layers.rs`, including attention and output heads | Production loaders carry per-projection weight-only, dynamic, static, excluded and incompatible decisions into shared dense QMM. CUDA provides dynamic NVFP4 decode and prefill kernels on registered SM100/103, SM110 and SM120/121 targets, and native dynamic MXFP4 dense W4A4 only for an explicit `MLXCEL_FP4_MODE=w4a4`, an exact registered Blackwell image, group 32 and 128-aligned output/K dimensions | #4539 and #4540 check format-specific packing. #4541 connects and tests per-projection dispatch |
| Direct matmul callers in Kimi Linear and DiffusionGemma, tied heads, adapters and multimodal text paths | Shared fused accessors decline when they cannot carry the projection's W4A16 guard. Tied quantized heads use the same guard, and active adapters preserve the original W4A16 base projection | #4541 checks direct and shared paths with mixed layers |
| Gemma 4 dense GeGLU | Static NVFP4 remains registered only for SM100 CUTLASS. SM11/12 cuBLASLt static-gated packing is direct-test-only; production safely composes supported dense projections or stays on W4A16 | #4541 connects the production fallback; broader checkpoint traces remain part of epic acceptance |
| Gemma 4 routed GeGLU | The shared NVFP4 routed adapter binds exact SM100a/103a/110a/120a/121a stacked gate, up and down planes and calibrated scales. Gemma alone supplies its measured down-scale headroom; other consumers retain their calibration | #4542 covers the kernel arithmetic and #4544 covers the shared binding and fallback |
| Shared `SwitchGLU`, including Qwen text and VLM decoders | Explicit compatible NVFP4 uses the shared three-plane SwiGLU adapter when the caller provides routing weights; Qwen3-MoE is the production text path. Explicit MXFP4 uses the shared per-projection grouped adapter and forces expert sorting even for narrow decode. Mixed, uncalibrated, unsupported-activation and non-CUDA layers retain the same gather and weighted-sum graph | #4544 checks alternating loads, mixed planes, missing scales, unsupported activation and output-preserving fallback |
| Specialized DeepSeek and Nemotron experts | Families with a compatible `SwitchLinear` projection inherit grouped MXFP4 per projection without changing activation or routing order. Nemotron-H's two-stage ReLU² bank uses that MX path but cannot use the three-stage fused NVFP4 activation, so NVFP4 stays on `gather_qmm`; latent projections, routing normalization and shared experts are unchanged. Other custom layouts retain their tested gather fallback | #4544 records the semantic boundary; later kernels must add a distinct capability before these layouts can be fused |
| GPT-OSS `ExpertLinear` and `SwitchGLU` | Explicit W4A4 uses the same shared grouped MXFP4 projection adapter as `SwitchLinear`, including narrow decode. The custom wrapper still applies each expert bias, the clamped/alpha-scaled SwiGLU, the down projection and routing weights in their original order. `auto` remains weight-only W4A16, affine attention is unchanged, and unsupported valid shapes fall back before launch | #4543 covers both expert stages, #4544 consolidates adapter selection and #4548 compares 20B and 120B |
| Speculative verification, compiled graphs and server replay | The same model can run at different row widths and share caches with other models | #4545 checks shape changes, replay and isolation |

## Validation

Compare clean processes with the same checkpoint, token sequence, graph settings and row widths. Record the actual kernel as well as the requested mode. A fallback can produce identical logits while bypassing the path under test. Include an independently computed reference for quantized activation arithmetic and compare against W4A16 separately to quantify the user-visible change. See [benchmark guidance](benchmarks.md).

The [Blackwell hardware qualification matrix](benchmark_results/fp4-blackwell-qualification-2026-12-28/README.md) records matching-hardware, compile-only, composed, fallback, and untested cells separately. Use `scripts/fp4_hardware_qualification.sh` with prebuilt test binaries to fill a missing target; never promote a compiled image or another compute capability's result to hardware acceptance.

## Independent arithmetic reference

[`scripts/fp4_reference.py`](../scripts/fp4_reference.py) is a CPU-only oracle with no MLX, mlxcel, NumPy or production-decoder import. It manually decodes packed E2M1, E4M3 and E8M0, applies NVFP4 block-16 plus tensor scales or MXFP4 block-32 scales, quantizes static NV and dynamic MX activations, accumulates each product in FP32 and converts the final output to FP32, FP16 or BF16. Its committed vectors include zeros, signed values, round-to-even ties, clipping, exponent transitions, the smallest and largest scale codes, K widths 31/32/33 and 63/64/65, outliers, non-finite MX blocks and shuffled expert routes.

The fused NVFP4 MoE test adds the backend-facing handoff: it reads the packed weight and scale bytes produced by the real MLX quantizer, manually decodes those bytes instead of calling production `dequantize`, independently quantizes the static activations and compares the fused output against the FP32 host result. This makes the standalone vectors and an actual packed backend artifact cover each side of the boundary.

Run both format vectors and the unit tests without a GPU:

```bash
python3 scripts/fp4_reference.py golden --format nvfp4
python3 scripts/fp4_reference.py golden --format mxfp4
python3 -m unittest tests.test_fp4_reference
```

The oracle vectors are exact because their inputs, scale bytes, FP32 operation boundaries and final BF16 bytes are fixed. A production result may reassociate the FP32 reduction. Before seeing a candidate, set its operation-level tolerance to `gamma(K) * sum(abs(a_i * w_i)) + one ULP of the declared output dtype`, where `gamma(K) = K * 2^-24 / (1 - K * 2^-24)`. Use one BF16 ULP for BF16, one FP16 ULP for FP16 and one FP32 ULP for FP32. Do not widen this bound from a candidate result; a wider bound needs a separately justified accumulation contract.

The scale-block negative control must fail against the committed output:

```bash
! python3 scripts/fp4_reference.py golden --format nvfp4 --negative-control swap-scales
! python3 scripts/fp4_reference.py golden --format mxfp4 --negative-control swap-scales
```

## Execution evidence

Set `MLXCEL_FP4_TRACE=1` before the process starts. CUDA emits a bounded JSON-lines trace to stderr from the dispatch site that actually enqueues work. The disabled path performs only a cached boolean check; it does not allocate, query the device, execute an atomic, or synchronize. Enabled records use `stage=execution` to distinguish them from load-time selection and contain `format`, `op`, `shape`, `requested_mode`, `effective_mode`, `device`, `kernel` and `fallback_reason`.

Require the expected execution rather than grepping a load message:

```bash
python3 scripts/fp4_reference.py validate-trace candidate.trace --format nvfp4 --op dense --effective w4a4
python3 scripts/fp4_reference.py validate-trace candidate.trace --format nvfp4 --op gated_mlp --effective w4a4
python3 scripts/fp4_reference.py validate-trace candidate.trace --format nvfp4 --op routed_moe --effective w4a4
python3 scripts/fp4_reference.py validate-trace candidate.trace --format mxfp4 --op dense --effective w4a4
python3 scripts/fp4_reference.py validate-trace candidate.trace --format mxfp4 --op routed_moe --effective w4a4
```

The validator rejects a matching format and operation that executed only W4A16. This is the dispatch negative control: request W4A4 on a deliberately unsupported format, operation, shape or build, confirm its record says `effective_mode=w4a16` with a non-null fallback reason, then confirm the W4A4 requirement fails. For MXFP4 routed MoE, `auto` remains a repeatable weight-only W4A16 control while an explicit W4A4 request selects the grouped kernel on an eligible build and shape:

```bash
MLXCEL_FP4_MODE=auto MLXCEL_FP4_TRACE=1 ./target/test-fast/examples/logit_trace models/gpt-oss-20b-mxfp4-q4 docs/architecture.md 1 1 8 512 > mxfp4-fallback.tsv 2> mxfp4-fallback.trace
python3 scripts/fp4_reference.py validate-trace mxfp4-fallback.trace --format mxfp4 --op routed_moe --effective w4a16
! python3 scripts/fp4_reference.py validate-trace mxfp4-fallback.trace --format mxfp4 --op routed_moe --effective w4a4
```

On a shared GB10 host, wrap the `logit_trace` command in `gpu-lock run --tag fp4-evidence --`; the CPU oracle and trace validator need no lock.

## Repeatable correctness and quality evidence

Use the same revision, checkpoint path, corpus, 512-token context, 256 teacher-forced target tokens, top eight logits and chunk width in each pair. Run widths 1, 4 and 32 in separate clean processes; these cover decode, a verify block and a wider continuation without changing the scored token stream. Record `git rev-parse HEAD`, `nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader`, the checkpoint path and every command beside the results.

```bash
MODEL=models/gemma-4-26b-a4b-it-nvfp4
OP=routed_moe
CORPUS=docs/architecture.md
TOKENS=256
TOPK=8
PREFILL=512

for WIDTH in 1 4 32; do
  CHUNKS=$((TOKENS / WIDTH))
  MLXCEL_FP4_MODE=w4a16 MLXCEL_FP4_TRACE=1 \
    gpu-lock run --tag fp4-w4a16 -- ./target/test-fast/examples/logit_trace "$MODEL" "$CORPUS" "$WIDTH" "$CHUNKS" "$TOPK" "$PREFILL" \
    > "w4a16-w${WIDTH}.tsv" 2> "w4a16-w${WIDTH}.trace"
  MLXCEL_FP4_MODE=w4a4 MLXCEL_FP4_TRACE=1 \
    gpu-lock run --tag fp4-w4a4 -- ./target/test-fast/examples/logit_trace "$MODEL" "$CORPUS" "$WIDTH" "$CHUNKS" "$TOPK" "$PREFILL" \
    > "w4a4-w${WIDTH}.tsv" 2> "w4a4-w${WIDTH}.trace"
  python3 scripts/fp4_reference.py validate-trace "w4a4-w${WIDTH}.trace" --format nvfp4 --op "$OP" --effective w4a4
  python3 scripts/compare_logit_traces.py "w4a16-w${WIDTH}.tsv" "w4a4-w${WIDTH}.tsv" --decided 2.0 | tee "compare-w${WIDTH}.txt"
done
```

For routed validation, use `OP=routed_moe` on each exact target under test (SM100a, SM103a, SM110a, SM120a or SM121a). A dense or gated trace does not prove that the grouped expert kernel ran. Do not substitute one operation's record for another.

Freeze the arithmetic tolerance above and the decision margin (`2.0` logits here) before running. Every comparison must report zero non-finite NLL/logit values. Preserve the report's decided-position disagreement, largest disagreement margin, reference-choice logit-error p50/p90/p99/max and perplexity change; those measure the user-visible W4A4 tradeoff and are not substitutes for the arithmetic oracle. A downstream kernel or default-enablement PR must state its acceptance threshold for those quality metrics before evaluating its candidate. Report an unavailable checkpoint, unsupported device or missing kernel as skipped, never passed.

### Trial diagnostics

[Scoped precision trials](tuning-profiles.md#running-an-isolated-precision-trial)
can change precision between forwards, and so can a start that follows a
[precision entry](tuning-profiles.md#applying-an-entry). With `MLXCEL_FP4_TRACE=1`, dense and
grouped MXFP4 decisions emit `stage=plan` records with logical rows, phase,
layer, projection, requested mode, planned mode and resolver reason. Inspect
`stage=execution` to confirm the actual kernel. Phase-tagged dispatches are
reported on each use, so trial logs can grow with sequence length. Routed
gather fallbacks report W4A16 with the phase of the calling forward. A single excluded
expert keeps its entire stacked projection on W4A16 even under a forced
W4A4 request.
