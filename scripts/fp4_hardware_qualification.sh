#!/usr/bin/env bash
set -euo pipefail

# Run the focused FP4 hardware qualification against a prebuilt CUDA test binary.
# Raw logs stay outside the checkout by default. The script never builds and never
# runs two test processes concurrently.

: "${MLXCEL_FP4_CORE_TEST_BIN:?Set MLXCEL_FP4_CORE_TEST_BIN to the prebuilt mlxcel_core test binary}"
: "${MLXCEL_FP4_SOURCE_REVISION:?Set MLXCEL_FP4_SOURCE_REVISION to the source revision used to build the binary}"
: "${MLXCEL_FP4_EXPECTED_CC:?Set MLXCEL_FP4_EXPECTED_CC to 10.0, 10.3, 11.0, 12.0, or 12.1}"

if [[ ! -x "$MLXCEL_FP4_CORE_TEST_BIN" ]]; then
  echo "not an executable test binary: $MLXCEL_FP4_CORE_TEST_BIN" >&2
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
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits | sed -n '1{s/^[[:space:]]*//;s/[[:space:]]*$//;p}')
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

use_gpu_lock=0
lock_policy="none (non-GB10 host)"
if [[ "$gpu_name" == "NVIDIA GB10" ]]; then
  if ! command -v gpu-lock >/dev/null 2>&1; then
    echo "gpu-lock is required on NVIDIA GB10 hosts" >&2
    exit 2
  fi
  use_gpu_lock=1
  lock_policy="gpu-lock (NVIDIA GB10 host rule)"
fi

repo_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
result_dir=${MLXCEL_FP4_RESULT_DIR:-/tmp/mlxcel-fp4-hardware-qualification-$(date -u +%Y%m%dT%H%M%SZ)-$$}
mkdir -p "$result_dir"

{
  echo "source_revision=$MLXCEL_FP4_SOURCE_REVISION"
  echo "expected_compute_capability=$MLXCEL_FP4_EXPECTED_CC"
  echo "core_test_binary=$MLXCEL_FP4_CORE_TEST_BIN"
  echo "lock_policy=$lock_policy"
  sha256sum "$MLXCEL_FP4_CORE_TEST_BIN"
  nvidia-smi --query-gpu=name,uuid,compute_cap,driver_version --format=csv,noheader
  nvcc --version | tail -4
  rustc --version
} > "$result_dir/provenance.txt"

run_on_target() {
  local tag=$1
  shift
  if [[ "$use_gpu_lock" -eq 1 ]]; then
    gpu-lock run --tag "$tag" -- "$@"
  else
    "$@"
  fi
}

summary_file="$result_dir/summary.tsv"
printf 'test\tstatus\tdetail\n' > "$summary_file"
passes=0
unverified=0
failures=0

record_result() {
  local name=$1
  local status=$2
  local detail=$3
  printf '%s\t%s\t%s\n' "$name" "$status" "$detail" | tee -a "$summary_file"
  case "$status" in
    PASS) ((passes += 1)) ;;
    UNVERIFIED) ((unverified += 1)) ;;
    FAIL) ((failures += 1)) ;;
  esac
}

run_test() {
  local name=$1
  local test_name=$2
  local format=${3:-}
  local operation=${4:-}
  local log="$result_dir/$name.txt"
  local command_status
  echo "== $name =="
  set +e
  if [[ -n "$format" ]]; then
    run_on_target "fp4-qualification-$name" env MLXCEL_FP4_MODE=w4a4 MLXCEL_FP4_TRACE=1 \
      "$MLXCEL_FP4_CORE_TEST_BIN" "$test_name" --exact --nocapture --test-threads=1 2>&1 | tee "$log"
  else
    run_on_target "fp4-qualification-$name" \
      "$MLXCEL_FP4_CORE_TEST_BIN" "$test_name" --exact --nocapture --test-threads=1 2>&1 | tee "$log"
  fi
  command_status=${PIPESTATUS[0]}
  set -e

  if [[ "$command_status" -ne 0 ]]; then
    record_result "$name" FAIL "test process exited $command_status"
    return
  fi
  if grep -Eq '^running 0 tests$|^test result: ok\. 0 passed;' "$log"; then
    record_result "$name" FAIL "zero tests matched exact filter $test_name"
    return
  fi
  if ! grep -Eq '^test result: ok\. [1-9][0-9]* passed; 0 failed;' "$log"; then
    record_result "$name" FAIL "no successful nonzero libtest result"
    return
  fi
  if grep -Eqi '(^|[[:space:]])(SKIP:|skipping[[:space:]])' "$log"; then
    record_result "$name" UNVERIFIED "test explicitly skipped"
    return
  fi
  if grep -Eqi 'invalid device function|no kernel image is available' "$log"; then
    record_result "$name" FAIL "invalid-device launch observed"
    return
  fi
  if [[ -n "$format" ]]; then
    local normalized_trace="$result_dir/$name.normalized.trace"
    local normalize_status
    local trace_status
    set +e
    python3 "$repo_root/scripts/fp4_reference.py" normalize-trace "$log" > "$normalized_trace"
    normalize_status=$?
    set -e
    if [[ "$normalize_status" -ne 0 ]]; then
      record_result "$name" FAIL "could not normalize $format/$operation execution trace"
      return
    fi
    set +e
    python3 "$repo_root/scripts/fp4_reference.py" validate-trace "$normalized_trace" \
      --format "$format" --op "$operation" --effective w4a4 \
      2>&1 | tee "$result_dir/$name.trace-validation.txt"
    trace_status=${PIPESTATUS[0]}
    set -e
    if [[ "$trace_status" -ne 0 ]]; then
      record_result "$name" FAIL "missing or invalid $format/$operation W4A4 execution trace"
      return
    fi
  fi
  record_result "$name" PASS "exact filter matched and required evidence was observed"
}

run_test capability fp4_capability_tests::runtime_probe_reports_the_real_build_without_launching
run_test negative-fixtures fp4_capability_tests::sm90_unregistered_minors_and_unknown_future_targets_never_inherit_a_kernel
run_test missing-build-fixtures fp4_capability_tests::non_cuda_missing_images_and_missing_symbols_have_distinct_reasons
run_test nv-dense ffi_tests::nvfp4_dynamic_dense_w4a4_rows_track_the_dequantized_reference nvfp4 dense
run_test nv-gated-direct ffi_tests::nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width nvfp4 gated_mlp
run_test nv-grouped fused_moe_nvfp4_tests::fused_moe_nvfp4_matches_a_reference_that_quantizes_like_the_kernels nvfp4 routed_moe
run_test nv-grouped-boundaries fused_moe_nvfp4_tests::fused_moe_nvfp4_covers_route_boundaries_topk_and_both_activations nvfp4 routed_moe
run_test mx-dense mxfp4_w4a4_tests::mxfp4_w4a4_native_dense_matches_independent_oracle mxfp4 dense
run_test mx-grouped ffi_tests::grouped_mxfp4_w4a4_tracks_per_expert_reference_with_empty_and_skewed_routes mxfp4 routed_moe

if [[ "$failures" -ne 0 || "$unverified" -ne 0 ]]; then
  echo "FP4 qualification incomplete: $passes passed, $unverified unverified, $failures failed; raw evidence: $result_dir" >&2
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
      run_on_target "fp4-qualification-$label-$mode" env MLXCEL_FP4_MODE="$mode" MLXCEL_FP4_TRACE=1 MLX_ENABLE_TF32=0 "$MLXCEL_FP4_LOGIT_BIN" "$model" "$MLXCEL_FP4_CORPUS" 512 2 8 > "$result_dir/$label-$mode.tsv" 2> "$result_dir/$label-$mode.trace"
    done
    python3 "$repo_root/scripts/compare_logit_traces.py" "$result_dir/$label-w4a16.tsv" "$result_dir/$label-w4a4.tsv" --decided 2.0 | tee "$result_dir/$label.compare.txt"
    python3 "$repo_root/scripts/fp4_reference.py" validate-trace "$result_dir/$label-w4a4.trace" --format "$format" --op "$operation" --effective w4a4
  }

  [[ -z "${MLXCEL_FP4_NV_DENSE_MODEL:-}" ]] || run_trace_pair nv-dense-checkpoint nvfp4 dense "$MLXCEL_FP4_NV_DENSE_MODEL"
  [[ -z "${MLXCEL_FP4_NV_GROUPED_MODEL:-}" ]] || run_trace_pair nv-grouped-checkpoint nvfp4 routed_moe "$MLXCEL_FP4_NV_GROUPED_MODEL"
  [[ -z "${MLXCEL_FP4_MX_DENSE_MODEL:-}" ]] || run_trace_pair mx-dense-checkpoint mxfp4 dense "$MLXCEL_FP4_MX_DENSE_MODEL"
  [[ -z "${MLXCEL_FP4_MX_GROUPED_MODEL:-}" ]] || run_trace_pair mx-grouped-checkpoint mxfp4 routed_moe "$MLXCEL_FP4_MX_GROUPED_MODEL"
fi

echo "FP4 qualification completed: $passes passed; raw evidence: $result_dir"
