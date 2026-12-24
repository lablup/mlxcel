# Engineering audits and investigation notes

Focused engineering audits, numeric reproducers and hardware benchmark notes kept separate from user-facing guides.

- [`f32-attention-widen-audit.md`](f32-attention-widen-audit.md) — audit of float32 attention widening guards across model families.
- [`f32-promotion-audit.md`](f32-promotion-audit.md) — audit of unintended float32 promotion from host scalar arrays.
- [`gelu-call-sites.md`](gelu-call-sites.md) — inventory of GELU call sites and upstream activation matching.
- [`kv-contents-reproducer-spec.md`](kv-contents-reproducer-spec.md) and [`temperature-0-block-history-flip.md`](temperature-0-block-history-flip.md) — specification and investigation of temperature-0 plain vs block-built KV history flips.
- [`rocm-cohort-prefill.md`](rocm-cohort-prefill.md), [`rocm-paired-benchmark.md`](rocm-paired-benchmark.md) and [`rocm-qmm-sweep.md`](rocm-qmm-sweep.md) — ROCm `gfx1151` prefill, paired benchmark and quantized matmul sweep notes.
- [`sensenova-loop-row-2794.md`](sensenova-loop-row-2794.md) — SenseNova-Loop-9B bf16 prefill-split sensitivity note.
