# FP4 execution in inference

The [global override](environment-variables.md#fp4-execution-policy) controls activation precision. A weight tag alone cannot establish the activation scheme. NVFP4 and MXFP4 both store E2M1 values, but NVFP4 uses blocks of 16 with E4M3 scales and MXFP4 uses blocks of 32 with E8M0 scales. Keep the original scale interpretation when selecting a kernel.

CUDA FP4 dispatch uses `mlxcel_core::fp4_capability`, which keeps compatible feature-specific target images, linked kernel entry points, and live per-device compute capabilities as separate facts. Device attributes are cached once per physical device; selection reads only the current default device index. The existing Sm100 CUTLASS NVFP4 dense and gated kernels are registered for exact SM100a, exact SM103a, and the SM100f family image. NVIDIA defines SM100f as compatible with compute capabilities 10.0, 10.3 and later 10.x devices, while SM100a remains valid only on 10.0 ([NVIDIA's family-specific architecture guidance](https://developer.nvidia.com/blog/nvidia-blackwell-and-nvidia-cuda-12-9-introduce-family-specific-architecture-features/)). CUDA 12.8 and older retain the exact SM100a build spelling because family targets start in CUDA 12.9. SM120 and SM121 remain exact registrations for the routed grouped kernel. SM110 and unknown future major versions report unavailable until a compatible compiled kernel or verified library implementation is registered. A generic cubin or forward-JIT PTX match never implies FP4 MMA compatibility. This exact-kernel registry does not disable the separately validated cuBLASLt dequantized NVFP4/MXFP8 fallback on compute capability 10.x.

The current capability descriptors publish the activation scheme, operation, input dtype, weight layout, dimension alignment, device-workspace requirement and graph-capture support. Builds without a target image or optional entry point report `kernel not compiled` or `missing symbol` separately; neither path launches. CUDA weight-scale and tactic caches include the physical device and kernel variant so mixed-device serving cannot reuse another adapter's state.

## Consumer inventory

This table tracks integration work for [the FP4 epic](https://github.com/lablup/mlxcel/issues/4534). The last column describes planned coverage. An issue link does not imply that a kernel is available.

| Consumer | Current boundary | Test or planned adapter |
|---|---|---|
| Shared text and VLM loaders, including Gemma, Qwen VL and Youtu | ModelOpt and compressed-tensors aliases in `sanitize.rs` and per-module decisions in `modelopt_mixed_precision.rs` must survive namespace changes | #4536 checks original and normalized names, exclusions and conflicting declarations |
| Raon, Qwen4 experimental, Laguna, Kimi K3 and Inkling custom paths | Preserve custom export validation, mixed FP8/affine layers and per-expert scales. A converted dense or affine weight no longer has a native FP4 plane | #4536 audits the repackers and #4544 covers specialized experts |
| Shared `Linear` and quantized projections in `mlxcel-core/src/layers.rs`, including attention and output heads | CUDA `quantized.cpp` selects dynamic NVFP4 decode or prefill on eligible SM100f-family or exact SM100a/SM103a shapes. Generic MXFP4 weight support in `qmv.cu` does not imply A4 | #4539 and #4540 check format-specific packing. #4541 exercises per-projection dispatch |
| Direct matmul callers in Kimi Linear and DiffusionGemma, tied heads, adapters and multimodal text paths | Preserve the caller's original dtype, tensor scales, tie and exclusion rules | #4541 checks direct and shared paths with mixed layers |
| Gemma 4 dense GeGLU | Static NVFP4 MLP requires a compatible SM100f-family or exact SM100a/SM103a image and usable input scales | #4541 compares fused and composed gate, up and down projections |
| Gemma 4 routed GeGLU | SM12x fused NVFP4 uses stacked gate, up and down planes and calibrated scales. Preserve the down-scale headroom regression test | #4542 covers sorted and unsorted routes and scale limits |
| Shared switch layers and specialized routed families including Qwen, DeepSeek and Nemotron | Preserve gather, routing weights, shared experts and activation semantics when no matching fusion exists | #4544 checks shared and custom implementations |
| GPT-OSS `ExpertLinear` and `SwitchGLU` | MXFP4 weights with expert biases and clamped SwiGLU use higher precision activations. Attention can be affine | #4543 covers both expert stages and #4548 compares 20B and 120B |
| Speculative verification, compiled graphs and server replay | The same model can run at different row widths and share caches with other models | #4545 checks shape changes, replay and isolation |

## Validation

Compare clean processes with the same checkpoint, token sequence, graph settings and row widths. Record the actual kernel as well as the requested mode. A fallback can produce identical logits while bypassing the path under test. Include an independently computed reference for quantized activation arithmetic and compare against W4A16 separately to quantify the user-visible change. See [benchmark guidance](benchmarks.md).
