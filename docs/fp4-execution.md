# FP4 execution in inference

The [global override](environment-variables.md#fp4-execution-policy) controls activation precision. A weight tag alone cannot establish the activation scheme. NVFP4 and MXFP4 both store E2M1 values, but NVFP4 uses blocks of 16 with E4M3 scales and MXFP4 uses blocks of 32 with E8M0 scales. Keep the original scale interpretation when selecting a kernel.

## Checkpoint metadata and calibration

The shared loader normalizes FP4 declarations from the root and `text_config`, including vendor `config_groups`, per-module `quantized_layers`, MLX quantization maps, and `ignore` / `exclude_modules`. Matching is performed against both the checkpoint path and the normalized text/VLM path. The most specific per-module declaration wins; conflicting weight formats are load errors, while conflicting activation declarations fall back to W4A16. A dynamic declaration remains dynamic, and an MXFP4 weight-only declaration such as GPT-OSS does not imply FP4 activations.

Static ModelOpt or compressed-tensors activation calibration is retained only for a projection that declares static NVFP4 and is not excluded. Projection scales are normalized to one-element f32 tensors. Per-expert scales are kept in router order as a flat f32 vector; a partial, malformed, non-finite, negative, or wholly-zero activation-scale bank is treated as unavailable without invalidating its W4A16 weights. Zero entries inside an otherwise usable bank are allowed because calibration may not route a sample to every expert.

Weight metadata is not optional. Packed shape, block-scale shape and dtype, the per-tensor scale convention, and scale values are validated before the native plane is bound. A weight tensor scale must be finite and positive. Block scales may be zero, but NaN, infinity, or negative decoded scales fail the load. Compressed-tensors reciprocal scales are inverted only for a static declaration; dynamic and weight-only declarations never synthesize static calibration.

## Consumer inventory

This table tracks integration work for [the FP4 epic](https://github.com/lablup/mlxcel/issues/4534). The last column describes planned coverage. An issue link does not imply that a kernel is available.

| Consumer | Current boundary | Test or planned adapter |
|---|---|---|
| Shared text and VLM loaders, including Gemma, Qwen VL and Youtu | ModelOpt and compressed-tensors aliases in `sanitize.rs` and per-module decisions in `modelopt_mixed_precision.rs` must survive namespace changes | #4536 checks original and normalized names, exclusions and conflicting declarations |
| Raon, Qwen4 experimental, Laguna, Kimi K3 and Inkling custom paths | Preserve custom export validation, mixed FP8/affine layers and per-expert scales. A converted dense or affine weight no longer has a native FP4 plane | #4536 audits the repackers and #4544 covers specialized experts |
| Shared `Linear` and quantized projections in `mlxcel-core/src/layers.rs`, including attention and output heads | CUDA `quantized.cpp` selects dynamic NVFP4 decode or prefill on eligible SM10x shapes. Generic MXFP4 weight support in `qmv.cu` does not imply A4 | #4539 and #4540 check format-specific packing. #4541 exercises per-projection dispatch |
| Direct matmul callers in Kimi Linear and DiffusionGemma, tied heads, adapters and multimodal text paths | Preserve the caller's original dtype, tensor scales, tie and exclusion rules | #4541 checks direct and shared paths with mixed layers |
| Gemma 4 dense GeGLU | Static NVFP4 MLP requires compatible SM10x execution and usable input scales | #4541 compares fused and composed gate, up and down projections |
| Gemma 4 routed GeGLU | SM12x fused NVFP4 uses stacked gate, up and down planes and calibrated scales. Preserve the down-scale headroom regression test | #4542 covers sorted and unsorted routes and scale limits |
| Shared switch layers and specialized routed families including Qwen, DeepSeek and Nemotron | Preserve gather, routing weights, shared experts and activation semantics when no matching fusion exists | #4544 checks shared and custom implementations |
| GPT-OSS `ExpertLinear` and `SwitchGLU` | MXFP4 weights with expert biases and clamped SwiGLU use higher precision activations. Attention can be affine | #4543 covers both expert stages and #4548 compares 20B and 120B |
| Speculative verification, compiled graphs and server replay | The same model can run at different row widths and share caches with other models | #4545 checks shape changes, replay and isolation |

## Validation

Compare clean processes with the same checkpoint, token sequence, graph settings and row widths. Record the actual kernel as well as the requested mode. A fallback can produce identical logits while bypassing the path under test. Include an independently computed reference for quantized activation arithmetic and compare against W4A16 separately to quantify the user-visible change. See [benchmark guidance](benchmarks.md).
