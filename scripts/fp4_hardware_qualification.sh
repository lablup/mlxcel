#!/usr/bin/env bash
set -euo pipefail

# Run the focused FP4 hardware qualification against prebuilt CUDA test binaries.
# Raw logs stay outside the checkout by default. The script never builds and never
# runs two test processes concurrently.

: "${MLXCEL_FP4_ROOT_TEST_BIN:?Set MLXCEL_FP4_ROOT_TEST_BIN to the prebuilt mlxcel test binary}"
: "${MLXCEL_FP4_CORE_TEST_BIN:?Set MLXCEL_FP4_CORE_TEST_BIN to the prebuilt mlxcel_core test binary}"
: "${MLXCEL_FP4_SOURCE_REVISION:?Set MLXCEL_FP4_SOURCE_REVISION to the source revision used to build the binaries}"
: "${MLXCEL_FP4_EXPECTED_CC:?Set MLXCEL_FP4_EXPECTED_CC to 10.0, 10.3, 11.0, 12.0, or 12.1}"

for binary in "$MLXCEL_FP4_ROOT_TEST_BIN" "$MLXCEL_FP4_CORE_TEST_BIN"; do
  if [[ ! -x "$binary" ]]; then
    echo "not an executable test binary: $binary" >&2
    exit 2
  fi
done

if ! command -v gpu-lock >/dev/null 2>&1; then
  echo "gpu-lock is required on shared NVIDIA hosts" >&2
  exit 2
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required to bind evidence to a physical device" >&2
  exit 2
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc is required to record the CUDA compiler version" >&2
  exit 2
fi

actual_cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits | sed -n '1p' | tr -d '[:space:]')
gpu_count=$(nvidia-smi --query-gpu=uuid --format=csv,noheader,nounits | wc -l)
if [[ "$gpu_count" -ne 1 ]]; then
  echo "qualification requires exactly one visible GPU; found $gpu_count" >&2
  exit 2
fi
if [[ "$actual_cc" != "$MLXCEL_FP4_EXPECTED_CC" ]]; then
  echo "device compute capability $actual_cc does not match expected $MLXCEL_FP4_EXPECTED_CC" >&2
  exit 2
fi

case "$actual_cc" in
  10.0|10.3|11.0|12.0|12.1) ;;
  *)
    echo "compute capability $actual_cc is not an exact registered FP4 target" >&2
    exit 2
    ;;
esac

repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
result_dir=${MLXCEL_FP4_RESULT_DIR:-/tmp/mlxcel-fp4-hardware-qualification-$(date -u +%Y%m%dT%H%M%SZ)-$$}
mkdir -p "$result_dir"

{
  echo "source_revision=$MLXCEL_FP4_SOURCE_REVISION"
  echo "expected_compute_capability=$MLXCEL_FP4_EXPECTED_CC"
  echo "root_test_binary=$MLXCEL_FP4_ROOT_TEST_BIN"
  echo "core_test_binary=$MLXCEL_FP4_CORE_TEST_BIN"
  sha256sum "$MLXCEL_FP4_ROOT_TEST_BIN" "$MLXCEL_FP4_CORE_TEST_BIN"
  nvidia-smi --query-gpu=name,uuid,compute_cap,driver_version --format=csv,noheader
  nvcc --version | tail -4
  rustc --version
} > "$result_dir/provenance.txt"

run_test() {
  local name=$1
  shift
  echo "== $name =="
  gpu-lock run --tag "fp4-qualification-$name" -- "$@" --exact --nocapture --test-threads=1 2>&1 | tee "$result_dir/$name.txt"
}

run_env_test() {
  local name=$1
  shift
  echo "== $name =="
  gpu-lock run --tag "fp4-qualification-$name" -- env MLXCEL_FP4_MODE=w4a4 MLXCEL_FP4_TRACE=1 "$@" --exact --nocapture --test-threads=1 2>&1 | tee "$result_dir/$name.txt"
}

run_test capability "$MLXCEL_FP4_CORE_TEST_BIN" fp4_capability_tests::runtime_probe_reports_the_real_build_without_launching
run_test negative-fixtures "$MLXCEL_FP4_CORE_TEST_BIN" fp4_capability_tests::sm90_unregistered_minors_and_unknown_future_targets_never_inherit_a_kernel
run_test missing-build-fixtures "$MLXCEL_FP4_CORE_TEST_BIN" fp4_capability_tests::non_cuda_missing_images_and_missing_symbols_have_distinct_reasons
run_env_test nv-dense "$MLXCEL_FP4_ROOT_TEST_BIN" ffi_tests::nvfp4_dynamic_dense_w4a4_rows_track_the_dequantized_reference
run_env_test nv-gated-direct "$MLXCEL_FP4_ROOT_TEST_BIN" ffi_tests::nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width
run_env_test nv-grouped "$MLXCEL_FP4_CORE_TEST_BIN" fused_moe_nvfp4_tests::fused_moe_nvfp4_matches_a_reference_that_quantizes_like_the_kernels
run_env_test nv-grouped-boundaries "$MLXCEL_FP4_CORE_TEST_BIN" fused_moe_nvfp4_tests::fused_moe_nvfp4_covers_route_boundaries_topk_and_both_activations
run_env_test mx-dense "$MLXCEL_FP4_CORE_TEST_BIN" mxfp4_w4a4_tests::mxfp4_w4a4_native_dense_matches_independent_oracle
run_env_test mx-grouped "$MLXCEL_FP4_ROOT_TEST_BIN" ffi_tests::grouped_mxfp4_w4a4_tracks_per_expert_reference_with_empty_and_skewed_routes

if rg -n -i 'invalid device function|no kernel image is available' "$result_dir"/*.txt; then
  echo "an invalid-device launch was observed" >&2
  exit 1
fi

if [[ -n "${MLXCEL_FP4_LOGIT_BIN:-}" ]]; then
  : "${MLXCEL_FP4_CORPUS:?Set MLXCEL_FP4_CORPUS when MLXCEL_FP4_LOGIT_BIN is set}"
  if [[ ! -x "$MLXCEL_FP4_LOGIT_BIN" ]]; then
    echo "not an executable logit trace binary: $MLXCEL_FP4_LOGIT_BIN" >&2
    exit 2
  fi
  sha256sum "$MLXCEL_FP4_LOGIT_BIN" >> "$result_dir/provenance.txt"

  run_trace_pair() {
    local label=$1
    local format=$2
    local operation=$3
    local model=$4
    local mode
    for mode in w4a16 w4a4; do
      gpu-lock run --tag "fp4-qualification-$label-$mode" -- env MLXCEL_FP4_MODE="$mode" MLXCEL_FP4_TRACE=1 MLX_ENABLE_TF32=0 "$MLXCEL_FP4_LOGIT_BIN" "$model" "$MLXCEL_FP4_CORPUS" 512 2 8 > "$result_dir/$label-$mode.tsv" 2> "$result_dir/$label-$mode.trace"
    done
    python3 "$repo_root/scripts/compare_logit_traces.py" "$result_dir/$label-w4a16.tsv" "$result_dir/$label-w4a4.tsv" --decided 2.0 | tee "$result_dir/$label.compare.txt"
    python3 "$repo_root/scripts/fp4_reference.py" validate-trace "$result_dir/$label-w4a4.trace" --format "$format" --op "$operation" --effective w4a4
  }

  [[ -z "${MLXCEL_FP4_NV_DENSE_MODEL:-}" ]] || run_trace_pair nv-dense-checkpoint nvfp4 dense "$MLXCEL_FP4_NV_DENSE_MODEL"
  [[ -z "${MLXCEL_FP4_NV_GROUPED_MODEL:-}" ]] || run_trace_pair nv-grouped-checkpoint nvfp4 routed_moe "$MLXCEL_FP4_NV_GROUPED_MODEL"
  [[ -z "${MLXCEL_FP4_MX_DENSE_MODEL:-}" ]] || run_trace_pair mx-dense-checkpoint mxfp4 dense "$MLXCEL_FP4_MX_DENSE_MODEL"
  [[ -z "${MLXCEL_FP4_MX_GROUPED_MODEL:-}" ]] || run_trace_pair mx-grouped-checkpoint mxfp4 routed_moe "$MLXCEL_FP4_MX_GROUPED_MODEL"
fi

echo "FP4 qualification completed; raw evidence: $result_dir"
