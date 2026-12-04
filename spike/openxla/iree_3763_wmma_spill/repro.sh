#!/usr/bin/env bash
# Issue #3763 reproducer: compile one f16 WMMA matmul with two iree-compile
# builds, report the kernel's scratch size and the spill instructions inside
# its main loop, and time it on hip with rocprofv3.
#
# Usage: repro.sh <old-iree-root> <new-iree-root> [tuning-spec.mlir]
#   An iree root holds venv/bin/iree-compile and build/tools/iree-run-module
#   (the layout scripts/iree/setup-rocm.sh installs under ~/.cache/mlxcel).
#   [tuning-spec.mlir] is optional, e.g. the gfx11 spec mlxcel writes to its
#   cache as xla/vmfb/rocm-bigk-vecmat-gfx11-<hash>.mlir. That spec uses the
#   RDNA3 WMMA intrinsic, so pass it only with a gfx11 ROCM_TARGET.
# Needs ROCm (rocprofv3 under /opt/rocm/bin) and a gfx1151 device; set
# ROCM_TARGET for another gfx target. On a shared host run it under
# scripts/rocm_gpu_guard.sh --hold.
set -euo pipefail
OLD="$1"; NEW="$2"; SPEC="${3:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
IN="$HERE/matmul_nt_256x8192x2048.mlir"
TARGET="${ROCM_TARGET:-gfx1151}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
python3 -I - "$WORK/a.bin" "$WORK/w.bin" <<'PY'
import random, struct, sys
random.seed(0)
for path, n in ((sys.argv[1], 256 * 2048), (sys.argv[2], 8192 * 2048)):
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{n}e", *(random.uniform(-0.5, 0.5) for _ in range(n))))
PY
for ROOT in "$OLD" "$NEW"; do
  for VARIANT in default ${SPEC:+spec}; do
    D="$WORK/$(basename "$ROOT")-$VARIANT"
    mkdir -p "$D"
    EXTRA=()
    [ "$VARIANT" = spec ] && EXTRA=("--iree-codegen-tuning-spec-path=$SPEC")
    "$ROOT/venv/bin/iree-compile" --iree-input-type=stablehlo --iree-hal-target-device=hip \
      "--iree-rocm-target=$TARGET" "${EXTRA[@]}" "--iree-hal-dump-executable-files-to=$D/dump" \
      "$IN" -o "$D/m.vmfb"
    ASM="$(ls "$D"/dump/*.rocmasm)"
    LOOP_SPILLS="$(awk '/^\.LBB0_1:/{p=1} p && /scratch_(load|store)/{n++} p && /s_cbranch_scc1 \.LBB0_1/{print n+0; exit}' "$ASM")"
    LD_LIBRARY_PATH=/opt/rocm/lib /opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d "$D/prof" -o r -- \
      "$ROOT/build/tools/iree-run-module" --device=hip --module="$D/m.vmfb" --function=main \
      "--input=256x2048xf16=@$WORK/a.bin" "--input=8192x2048xf16=@$WORK/w.bin" >/dev/null 2>&1
    for _ in 1 2 3 4 5 6 7 8 9 10 11; do
      LD_LIBRARY_PATH=/opt/rocm/lib /opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d "$D/prof" -o r -- \
        "$ROOT/build/tools/iree-run-module" --device=hip --module="$D/m.vmfb" --function=main \
        "--input=256x2048xf16=@$WORK/a.bin" "--input=8192x2048xf16=@$WORK/w.bin" >/dev/null 2>&1
    done
    US="$(python3 -I - "$D/prof" <<'PY'
import csv, glob, sys
v = sorted((int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3
           for f in glob.glob(sys.argv[1] + "/**/*kernel_trace.csv", recursive=True)
           for r in csv.DictReader(open(f)) if "matmul" in r["Kernel_Name"])
print(f"{v[len(v) // 2]:.0f}" if v else "n/a")
PY
)"
    printf '%-40s %-8s scratch=%-4s loop_spill_insts=%-4s median_us=%s\n' \
      "$("$ROOT/venv/bin/iree-compile" --version | sed -n 's/.*compiler version \([^ ]*\).*/\1/p')" "$VARIANT" \
      "$(awk '/private_segment_fixed_size/{print $2; exit}' "$ASM")" "$LOOP_SPILLS" "$US"
  done
done
