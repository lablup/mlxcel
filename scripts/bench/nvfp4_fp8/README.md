# NVFP4 to E4M3 gate projection experiment (#3998)

**Do not promote this route.** The local Radeon 8060S is gfx1151. The host
rounding control changed the strongest gate channel in three of sixteen
outlier-heavy rows. This standalone experiment makes no changes to MLX
dispatch or the kernel tuner. It writes no profile.

## Reproduce

From the repository root, use an NVIDIA Gemma 4 31B IT NVFP4 snapshot at
revision `4135a98a9b728a548947683219633b25682223ac`. The small extractor reads
only layer zero's language MLP gate projection. It requires the NVIDIA packed
format. Its output SHA-256 is
`8715944fe1a45c152fc375f209b2ef0154481b36a5b419526196d098942249ef`.

```sh
set -eu
D=$(mktemp -d)
B=scripts/bench/nvfp4_fp8
python3 "$B/test_extract.py"
python3 "$B/extract.py" models/gemma-4-31b-it-nvfp4 "$D/gate"
sha256sum "$D/gate"
scripts/rocm_gpu_guard.sh --hold --max-wait 3600 -- \
  /opt/rocm/bin/hipcc -O3 --offload-arch=gfx1151 --offload-arch=gfx1200 \
  --offload-arch=gfx1201 -std=c++17 -Wl,-rpath,/opt/rocm/lib \
  "$B/probe.hip" -lhipblaslt -o "$D/probe"
"$D/probe" --self-test
"$D/probe" --host-control "$D/gate"
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- \
  "$D/probe" --benchmark "$D/gate"
```

For a descriptor-only check, replace `--benchmark "$D/gate"` with `--probe`
and omit extraction and the host control. Use `HIP_VISIBLE_DEVICES` to
select one device before starting the process. The binary uses device zero.

## Eligibility and costs

Each row count gets an independent hipBLASLt heuristic for contiguous
`[M,5376] @ [21504,5376].T`. In column-major storage this uses TN with
leading dimensions 5376, 5376 and 21504. Both BF16 and OCP E4M3 inputs
must have a successful algorithm with BF16 output, FP32 accumulation and
at most 32 MiB of workspace. Only gfx1200 and gfx1201 may execute the
benchmark. Other devices still query the descriptors. A skipped shape
does not open the fixture or allocate benchmark buffers. API failures
exit nonzero. Self-tests cover a missing route, a failed heuristic result,
an excessive workspace request, saturation, ties, subnormals and infinity.

The NVIDIA tensor stores low nibble first. Decode each E2M1 nibble,
multiply by its E4M3 group scale (16 values), then by the scalar
`weight_scale_2` in FP32. The BF16 reference rounds that product to BF16.
The candidate casts the FP32 product divided by 2⁻¹⁰ to E4M3. BF16
activations are divided by 2⁻⁶ and cast to E4M3. These fixed experimental
scales deliberately stress clipping. The HIP casts round to nearest,
ties to even, with finite saturation. The GEMM applies the product of the
two scales through FP32 alpha and stores BF16 with beta zero. Host counters
report inputs outside the finite range, nonzero values that round to zero
and nonfinite values.

Use identical seeded normal inputs with a 12.0 outlier every 997 values.
A warm-up pair compares every output channel. Five alternating pairs then
report device event times with fresh weight conversion and with converted
weights reused. Both FP8 times include activation conversion. The reported
peak is the sum of simultaneously live device buffers, including packed
weights, scales and the selected workspace. It excludes library internals.
Timings exclude checkpoint I/O, allocation, host copies and descriptor setup.

## Results and limits

The run used base `874787c83` with this probe on ROCm 10.1.0.
The host control uses 16 rows and the first 256 channels at full K. It
accumulates scalar FP32 dot products and rounds outputs to BF16. The
activation generator uses the C++ standard library's normal distribution,
which may differ across standard library implementations.

```text
host self-test passed
host_x saturation=87 underflow=2 nonfinite=0
host_w saturation=0 underflow=0 nonfinite=0
rows=16 columns=256 abs_p50=0.121094 abs_p99=0.484375 abs_max=0.837891 changed_max_channel=3
arch=gfx1151 hip=71626385 hipblaslt=100401 N=21504 K=5376 TN BF16_output FP32_compute
M=1 bf16=1 e4m3=0 SKIP
M=8 bf16=1 e4m3=0 SKIP
M=64 bf16=1 e4m3=0 SKIP
M=128 bf16=1 e4m3=0 SKIP
M=512 bf16=1 e4m3=0 SKIP
M=2048 bf16=1 e4m3=0 SKIP
```

All six shapes had BF16 algorithms. None had an E4M3 algorithm. The
GPU guard accepted the run. No GPU kernels were benchmarked and no
FP8 throughput or memory advantage can be inferred. The M=1 and M=8
checks concern dense layout eligibility only. Production NVFP4 uses its
native QMV kernel at small M.

A future RDNA 4 run must also compare native QMV on the same small-M
inputs and measure application peak memory. Gate-channel changes are
an intermediate diagnostic. Prompt logits, greedy tokens and held-out
quality were unmeasured. Before promotion, define a logit-error and
held-out quality budget, evaluate those metrics against BF16 on real
prompts, and require repeatable gains including packing and workspace.
Keep this experiment outside the automatic search until then.
