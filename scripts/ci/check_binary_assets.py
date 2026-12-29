#!/usr/bin/env python3
"""Require every tracked binary file to be declared, with a size budget.

Rationale
---------
Binary blobs enter a git repository silently. Nothing about ``git add`` warns
that a file will never delta-compress, that every later revision of it is stored
whole, and that removing it later does not shrink the history. The cost only
becomes visible as clone time, long after the commit that caused it.

That is not hypothetical here. ``webui/tests/screenshots/`` accumulated 24 PNG
baselines totalling ~1.9 MB across two platform directories without any review
step noticing, because each individual commit looked reasonable and no gate
looked at the aggregate. They were pixel baselines: renderer-, font- and
platform-specific, regenerated on a hosted runner and manually reviewed on every
font, Chromium or UI change. The browser suite's accessibility and geometry
assertions covered the same ground, so the images were dropped and the directory
is now ignored.

This check makes the next one impossible to add quietly.

The rule
--------
Every tracked file that git would treat as binary must match one ``Rule`` below.
A binary file matching nothing fails the job, and so does one that exceeds its
rule's ``max_bytes`` or pushes the declared set past ``TOTAL_BUDGET_BYTES``.

The list is inverted on purpose, the same way ``check_crate_versions.py``
inverts the crate list: a *new* binary path is the failure mode, so the default
for an undeclared path has to be "fail", not "ignore". An allowlist of paths to
*skip* would have stayed silent on exactly the directory that prompted this.

Adding a binary asset is therefore a deliberate act: add a ``Rule`` with a
reason, and the reason is what review reads. Generated artifacts, profiling
captures and test output belong in ``.gitignore`` instead.

Text bloat is out of scope. Large text files delta-compress and stay diffable,
so they do not carry the same one-way cost, and a ceiling on them would fire on
the generated WebUI bundle and the ``.mlir`` fixtures without telling anyone
anything they did not already know.

Usage
-----
    scripts/ci/check_binary_assets.py

Exits non-zero and names every undeclared or oversize file.
"""
import dataclasses
import fnmatch
import pathlib
import subprocess
import sys

# git's own binary heuristic: a NUL byte anywhere in the first 8000 bytes.
# See `buffer_is_binary()` in git's xdiff-interface.c.
BINARY_SNIFF_BYTES = 8000

# Ceiling on the declared set as a whole, so growth inside an existing rule is
# also a review event rather than a slow drift.
# Retain the original allowance plus exact DINOv2, Sapiens2, SAM 3, Video
# Depth Anything, SAM 3.1, Objects, PP-DocLayoutV3, SAM 3D Body,
# RF-DETR, FLUX.2, Z-Image, Bonsai, ERNIE-Image, Mage-Flow, Qwen-Image,
# and Ideogram 4 fixture bytes, the 31,464 bytes the cuda-oxide fused
# RMSNorm cubin grew by in #3518 (92,000 to 123,464), the 183,318-byte
# d1-omni speech clip from #3533, the 527,776-byte Depth Pro 2
# reference (#3226), three full 128k-vocabulary LFM3 fp32 reference
# rows (1,536,512 bytes, #3206), the 390,720-byte seeded synthetic
# Kimi-Linear checkpoint behind the XLA oracle gate (#3612), the
# LFM3-VL image and numerical references (4,767,018 bytes, #3604), the
# two tiny Qwen4-MoE layout checkpoints (320,531 bytes, #3767), and the
# 2,011,228-byte IDOL reference (#3232), and the 99,114-byte tiny GLM-5.2
# IndexShare checkpoint (#2964), plus the 16,528 bytes the IDOL reference
# grew by when it gained a Metal tanh-GELU table (#3797), and the
# 996,492-byte tiny GLM-5 Next model and mlx-vlm reference (#2403), the
# 135,228-byte tiny ACE-Music audio decoder and its reference (#3941), the
# 132,446 bytes of ACE-Music DiT and sequence tower references (#3940), and the
# 440,022-byte tiny ACE-Music looped language model and reference (#3938), and the
# 1,350,644 bytes of the eight WebUI font files (#4607).
TOTAL_BUDGET_BYTES = 55_688_740


@dataclasses.dataclass(frozen=True)
class Rule:
    """One declared binary asset path, its per-file ceiling, and why it exists."""

    pattern: str
    max_bytes: int
    why: str


DECLARED = (
    Rule(
        pattern="webui/src/design-system/fonts/*.woff2",
        max_bytes=268_752,
        why="WebUI fonts (Ubuntu Sans, Ubuntu Sans Mono, Pretendard), unmodified upstream releases listed with their checksums in fonts.json beside them.",
    ),
    Rule(
        pattern="src/distributed/external_prefix/fixtures/[01]-layer-[01].bin",
        max_bytes=144,
        why="Golden layer payloads for byte-for-byte external prefix shard codec tests.",
    ),
    Rule(
        pattern="src/distributed/external_prefix/fixtures/[01]-manifest.bin",
        max_bytes=192,
        why="Golden chunk manifests for byte-for-byte external prefix shard codec tests.",
    ),
    Rule(
        pattern="tests/fixtures/lfm3_vl/code.png",
        max_bytes=6_951,
        why="LFM3-VL OCR prompt image for the mlx-vlm parity tests; redrawn byte-identically by generate_fixture.py.",
    ),
    Rule(
        pattern="tests/fixtures/lfm3_vl/reference.safetensors",
        max_bytes=4_760_067,
        why="mlx-vlm LFM3-VL float32 image and video tower, projector and last-position logits references; regenerated by generate_reference.py.",
    ),
    Rule(
        pattern="tests/fixtures/ace_music_decoder/weights.safetensors",
        max_bytes=38_151,
        why="Tiny random-weight ACE-Music audio decoder for the upstream MLX parity tests; regenerated from a seed by generate_fixtures.py.",
    ),
    Rule(
        pattern="tests/fixtures/ace_music_decoder/expected.safetensors",
        max_bytes=97_077,
        why="Upstream MLX float32 outputs (bottleneck, each block type, output convolution, inverse STFT, PCM) for that decoder; regenerated by generate_fixtures.py.",
    ),
    Rule(
        pattern="tests/fixtures/glm5_next/model.safetensors",
        max_bytes=665_672,
        why="Tiny random-weight GLM-5 Next model (KDA, pooled sparse MLA, HyperConnection, MoE, vision tower) for the mlx-vlm parity tests; regenerated from a seed by generate_glm5_next_fixture.py.",
    ),
    Rule(
        pattern="tests/fixtures/glm5_next/expected.safetensors",
        max_bytes=330_820,
        why="mlx-vlm GLM-5 Next reference outputs (KDA layer, indexer selections, 4-layer logits, vision tower) for the parity tests; regenerated by generate_glm5_next_fixture.py.",
    ),
    Rule(
        pattern="tests/fixtures/ace_music_loop/*.safetensors",
        max_bytes=309_931,
        why="Tiny random-weight ACE-Music looped language model, its loop tensors and the flash_loop.py reference outputs for the parity tests; regenerated from a seed by generate_ace_music_loop_fixture.py.",
    ),
    Rule(
        pattern="tests/fixtures/glm_moe_dsa_indexshare/model.safetensors",
        max_bytes=110_000,
        why="Tiny float32 GLM-5.2 IndexShare model (full and shared DSA layers) for the mlx-lm parity tests; regenerated from a seed by generate_glm_moe_dsa_indexshare_fixture.py.",
    ),
    Rule(
        pattern="tests/fixtures/qwen4_moe/hf_layout.safetensors",
        max_bytes=161_510,
        why="Tiny float32 qwen4_moe model in the Hugging Face tensor layout, checked through mlx-vlm's sanitize; regenerated by generate_fixtures.py.",
    ),
    Rule(
        pattern="tests/fixtures/qwen4_moe/mlx_lm_layout.safetensors",
        max_bytes=159_021,
        why="The same tiny qwen4_moe model as the ml-explore/mlx-lm#2141 converter saves it (merged inject, per-head n-gram tables, folded norms); a converter's output cannot be rebuilt from a seed without reimplementing the converter under test.",
    ),
    Rule(
        pattern="tests/fixtures/lfm3/last_logits.safetensors",
        max_bytes=1_536_512,
        why="Three full-vocabulary float32 last-row logits from mlx-vlm for LFM3.",
    ),
    Rule(
        pattern="tests/fixtures/bonsai/generate_512_seed9909.safetensors",
        max_bytes=524_480,
        why="Pinned Bonsai FLUX.2 generation latent trajectory for full-model parity.",
    ),
    Rule(
        pattern="tests/fixtures/bonsai/transformer_step0_f32.safetensors",
        max_bytes=557_232,
        why="Pinned upstream Bonsai FLUX.2 first-step F32 transformer output.",
    ),
    Rule(
        pattern="tests/fixtures/bonsai/generate_512_seed9909.png",
        max_bytes=370_849,
        why="Pinned decoded Bonsai generation output compared pixelwise in parity tests.",
    ),
    Rule(
        pattern="tests/fixtures/flux2/edit_512_seed123.safetensors",
        max_bytes=524_480,
        why="Pinned FLUX.2 edit latent trajectory for upstream full-model parity.",
    ),
    Rule(
        pattern="tests/fixtures/flux2/generate_512_seed9909.safetensors",
        max_bytes=524_480,
        why="Pinned FLUX.2 generation latent trajectory for upstream full-model parity.",
    ),
    Rule(
        pattern="tests/fixtures/flux2/transformer_step0_f32.safetensors",
        max_bytes=557_232,
        why="Pinned upstream FLUX.2 first-step F32 transformer output.",
    ),
    Rule(
        pattern="tests/fixtures/flux2/edit_512_seed123.png",
        max_bytes=338_348,
        why="Pinned decoded FLUX.2 edit output compared pixelwise by parity tests.",
    ),
    Rule(
        pattern="tests/fixtures/flux2/edit_reference.png",
        max_bytes=348_745,
        why="Fixed upstream FLUX.2 edit input preserved at native 512-pixel resolution.",
    ),
    Rule(
        pattern="tests/fixtures/flux2/generate_512_seed9909.png",
        max_bytes=340_928,
        why="Pinned decoded FLUX.2 generation output compared pixelwise by parity tests.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/z_image_parity.safetensors",
        max_bytes=198_396,
        why="Compact upstream Z-Image full-model numerical parity references.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/ernie_image_parity.safetensors",
        max_bytes=247_627,
        why="Compact upstream ERNIE-Image full-model numerical parity references.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/z_image_tiny_refs.safetensors",
        max_bytes=1_638,
        why="Tiny upstream Z-Image transformer normalization and RoPE references.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/mage_flow_parity.safetensors",
        max_bytes=263_655,
        why="Pooled upstream Mage-Flow turbo and edit runs (latents, images, conditioner) for whole-run parity.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/mage_flow_tiny_refs.safetensors",
        max_bytes=289_328,
        why="Upstream Mage-Flow RoPE, tiny-transformer and real Mage-VAE stage references.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/qwen_image_parity.safetensors",
        max_bytes=95_601,
        why="Pooled upstream Qwen-Image generate and edit runs plus tokenizer ids for whole-run parity.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/qwen_image_tiny_refs.safetensors",
        max_bytes=303_683,
        why="Upstream Qwen-Image tiny transformer, KV cache, RoPE and residual/plain VAE references.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/ideogram4_parity.safetensors",
        max_bytes=45_936,
        why="Pooled upstream Ideogram 4 turbo run (token ids, noise checksum, latents, image) for whole-run parity.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/ideogram4_tiny_refs.safetensors",
        max_bytes=60_936,
        why="Tiny upstream Ideogram 4 transformer (random bf16 weights) with its M-RoPE tables and outputs.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/ming_image_parity.safetensors",
        max_bytes=103_154,
        why="Pooled upstream Ming-Image bf16 and 4-bit runs (token ids, noise checksum, latents, RGBA image) for whole-run parity.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/ming_image_tiny_refs.safetensors",
        max_bytes=2_092,
        why="Tiny upstream Ming-Image transformer outputs with and without the second caption stream.",
    ),
    Rule(
        pattern="tests/fixtures/rfdetr/base/input.safetensors",
        max_bytes=3_763_296,
        why="Exact authenticated RF-DETR Base processor output for full-model parity.",
    ),
    Rule(
        pattern="tests/fixtures/rfdetr/base/raw.safetensors",
        max_bytes=114_160,
        why="Authentic RF-DETR Base F32 logits and boxes from the released checkpoint.",
    ),
    Rule(
        pattern="tests/fixtures/rfdetr/seg/input.safetensors",
        max_bytes=1_769_568,
        why="Exact authenticated RF-DETR Seg Small processor output for full-model parity.",
    ),
    Rule(
        pattern="tests/fixtures/rfdetr/seg/raw.safetensors",
        max_bytes=3_724_640,
        why="Authentic RF-DETR Seg Small F32 logits, boxes, and mask logits.",
    ),
    Rule(
        pattern="tests/fixtures/rfdetr/seg/mask-000.png",
        max_bytes=2_898,
        why="Source-resolution upstream RF-DETR Seg Small mask for selected detection 0.",
    ),
    Rule(
        pattern="tests/fixtures/rfdetr/seg/mask-001.png",
        max_bytes=646,
        why="Source-resolution upstream RF-DETR Seg Small mask for selected detection 1.",
    ),
    Rule(
        pattern="tests/fixtures/rfdetr/seg/mask-002.png",
        max_bytes=2_527,
        why="Source-resolution upstream RF-DETR Seg Small mask for selected detection 2.",
    ),
    Rule(
        pattern="tests/fixtures/rfdetr/seg/mask-003.png",
        max_bytes=776,
        why="Source-resolution upstream RF-DETR Seg Small mask for selected detection 3.",
    ),
    Rule(
        pattern="tests/fixtures/pp_doclayout_v3/input.safetensors",
        max_bytes=13_697_116,
        why="Exact decoded RGB and Torchvision uint8-bicubic PP-DocLayoutV3 processor input.",
    ),
    Rule(
        pattern="tests/fixtures/pp_doclayout_v3/paddle_raw.safetensors",
        max_bytes=395_168,
        why="Authentic raw F32 outputs from the released Paddle PP-DocLayoutV3 checkpoint.",
    ),
    Rule(
        pattern="tests/fixtures/pp_doclayout_v3/hashnuke_raw.safetensors",
        max_bytes=395_168,
        why="Authentic raw F32 outputs from the released converted PP-DocLayoutV3 checkpoint.",
    ),
    Rule(
        pattern="tests/fixtures/pp_doclayout_v3/two_column_page.png",
        max_bytes=590_803,
        why="Licensed ACL 2019 BERT page used for PP reading-order and Falcon-OCR integration.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_body/reference-boxed.safetensors",
        max_bytes=666_588,
        why="Authentic complete SAM 3D Body boxed mesh, joints, camera and topology reference.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_body/reference-default.safetensors",
        max_bytes=666_588,
        why="Authentic complete SAM 3D Body default mesh, joints, camera and topology reference.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_body/geometry.safetensors",
        max_bytes=6_632,
        why="Authentic tiny CPU rotation, FK and ordered scatter outputs from pinned SAM 3D Body.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_body/crop-tiny.safetensors",
        max_bytes=2_824,
        why="Authentic OpenCV full and partial crop outputs from a synthetic tiny RGB image.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_objects/focal-solver-states-cpu.safetensors",
        max_bytes=1_035,
        why="Authentic CPU control for backend-specific compiled focal solver rounding, using the same sampled UV/XYZ inputs.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_objects/focal-solver-inputs.safetensors",
        max_bytes=82_084,
        why="Exact sampled UV/XYZ from authenticated MoGe affine output for the Objects compiled focal solver oracle.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_objects/focal-solver-states.safetensors",
        max_bytes=1_035,
        why="Pinned upstream focal solver initial and thirty compiled iteration states plus final focal/shift.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_objects/gelu-tanh-power-cpu.safetensors",
        max_bytes=197_600,
        why="Authentic CPU control for backend-specific F32 tanh GELU rounding; regenerated by generate_gelu_tanh_power_oracle.py --device cpu.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_objects/gelu-tanh-power.safetensors",
        max_bytes=197_600,
        why="Pinned exact-native BF16/F32 Objects tanh GELU Power graph oracle; regenerated by generate_gelu_tanh_power_oracle.py.",
    ),
    Rule(
        pattern="tests/fixtures/sam3d_objects/layers.safetensors",
        max_bytes=67_631,
        why="Pinned exact-native BF16 Objects graph helper and GELU reference literals; regenerated by generate_helper_oracles.py.",
    ),
    Rule(
        pattern="tests/fixtures/dinov2/small_reference.safetensors",
        max_bytes=1_392_288,
        why="Complete pinned HF DINOv2 small CPU f32 reference outputs and deterministic input; regenerated by generate_reference.py.",
    ),
    Rule(
        pattern="tests/fixtures/dinov2/register_small_reference.safetensors",
        max_bytes=1_398_448,
        why="Complete pinned HF DINOv2 register-small CPU f32 reference outputs and deterministic input; regenerated by generate_reference.py.",
    ),
    Rule(
        pattern="tests/fixtures/video_depth_anything/davis_64.mp4",
        max_bytes=69_065,
        why="Pinned 64-frame DAVIS car-turn clip for consecutive-frame Video Depth Anything parity and CLI validation.",
    ),
    Rule(
        pattern="tests/fixtures/video_depth_anything/davis_40_frames.safetensors",
        max_bytes=1_474_656,
        why="Exact decoded uint8 RGB frames shared by the authentic Video Depth Anything CPU references.",
    ),
    Rule(
        pattern="tests/fixtures/video_depth_anything/small_relative_40.safetensors",
        max_bytes=1_966_288,
        why="Complete pinned upstream Small relative Video Depth Anything CPU float32 output for 40 frames.",
    ),
    Rule(
        pattern="tests/fixtures/video_depth_anything/small_metric_40.safetensors",
        max_bytes=1_966_288,
        why="Complete pinned upstream Small metric Video Depth Anything CPU float32 output for 40 frames.",
    ),
    Rule(
        pattern="tests/fixtures/depth_pro_2/reference.safetensors",
        max_bytes=527_776,
        why=(
            "mlx-vlm float32 CPU Depth Pro 2 outputs (S, B, L and H on one DAVIS "
            "crop, S on two portrait crops, S buffered and unbuffered on a six-frame "
            "clip); regenerated by generate_reference.py."
        ),
    ),
    Rule(
        pattern="tests/fixtures/idol/reference.safetensors",
        max_bytes=2_027_756,
        why=(
            "mlx-vlm IDOL outputs on seeded random inputs: the 4-step sampled "
            "latent and camera (guided, batched-guided and unguided), the recorded "
            "octree uniforms, per-level cells and splits, points and the first "
            "4,096 Gaussians of a 32,768-Gaussian decode, and the f16 tanh-GELU "
            "table recorded on CUDA and on Metal (#3797); regenerated by "
            "generate_reference.py."
        ),
    ),
    Rule(
        pattern="tests/fixtures/sam3/cats.png",
        max_bytes=672 * 1024,
        why=(
            "Losslessly recompressed COCO two-cat image used for real-checkpoint "
            "SAM 3 image and box-prompt parity."
        ),
    ),
    Rule(
        pattern="tests/fixtures/sam3/car-clip.mp4",
        max_bytes=192 * 1024,
        why=(
            "Three-frame DAVIS car clip used for real-checkpoint SAM 3 memory "
            "tracking parity; codec-decoded pixels are part of the fixture."
        ),
    ),
    Rule(
        pattern="tests/fixtures/sam3/text-reference.safetensors",
        max_bytes=84 * 1024,
        why=(
            "Pinned mlx-vlm token IDs, attention mask, CLIP hidden states and "
            "projected tokens for stage-by-stage SAM 3 checkpoint parity."
        ),
    ),
    Rule(
        pattern="tests/fixtures/sam3/pixel-reference.safetensors",
        max_bytes=24 * 1024,
        why=(
            "Sampled pixels from the pinned Pillow bilinear SAM 3 processor, "
            "covering resize and normalization before model inference."
        ),
    ),
    Rule(
        pattern="tests/fixtures/sam3/cats-mask-0.png",
        max_bytes=2 * 1024,
        why="One-bit upstream SAM 3 mask for the right cat.",
    ),
    Rule(
        pattern="tests/fixtures/sam3/cats-mask-1.png",
        max_bytes=2 * 1024,
        why="One-bit upstream SAM 3 mask for the left cat.",
    ),
    Rule(
        pattern="tests/fixtures/sam3/box-mask-0.png",
        max_bytes=2 * 1024,
        why="One-bit upstream SAM 3 box-prompt mask for the right cat.",
    ),
    Rule(
        pattern="tests/fixtures/sam3/box-mask-1.png",
        max_bytes=5 * 1024,
        why="One-bit upstream SAM 3 box-prompt mask for the left cat.",
    ),
    Rule(
        pattern="tests/fixtures/sam3/video-native-mask-0.png",
        max_bytes=1024,
        why="One-bit pinned upstream SAM 3 native-resolution tracking mask, frame 0.",
    ),
    Rule(
        pattern="tests/fixtures/sam3/video-native-mask-1.png",
        max_bytes=1024,
        why="One-bit pinned upstream SAM 3 native-resolution tracking mask, frame 1.",
    ),
    Rule(
        pattern="tests/fixtures/sam3/video-native-mask-2.png",
        max_bytes=1024,
        why="One-bit pinned upstream SAM 3 native-resolution tracking mask, frame 2.",
    ),
    Rule(
        pattern="tests/fixtures/sam3/video-source-mask-0.png",
        max_bytes=1024,
        why="One-bit pinned upstream SAM 3 source-resolution tracking mask, frame 0.",
    ),
    Rule(
        pattern="tests/fixtures/sam3/video-source-mask-1.png",
        max_bytes=1024,
        why="One-bit pinned upstream SAM 3 source-resolution tracking mask, frame 1.",
    ),
    Rule(
        pattern="tests/fixtures/sam3/video-source-mask-2.png",
        max_bytes=1024,
        why="One-bit pinned upstream SAM 3 source-resolution tracking mask, frame 2.",
    ),
    Rule(
        pattern="tests/fixtures/sam3_1/three-cars.mp4",
        max_bytes=48 * 1024,
        why=(
            "Three consecutive frames from the genuine OpenGeos traffic video, "
            "used for nine-object SAM 3.1 multiplex tracking parity."
        ),
    ),
    Rule(
        pattern="tests/fixtures/sam3_1/*.png",
        max_bytes=2 * 1024,
        why=(
            "One-bit upstream SAM 3.1 cat and nine-object traffic masks. Exact "
            "checkpoint, source-video, and runtime provenance is stored beside them."
        ),
    ),
    Rule(
        pattern="tests/fixtures/imagegen/dit_blocks_refs.safetensors",
        max_bytes=6 * 1024,
        why="Tiny upstream DiT numerical references; generated by generate_imagegen_fixtures.py.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/qwen3_encoder_refs.safetensors",
        max_bytes=10 * 1024,
        why="Tiny upstream Qwen3 hidden-state references; generated by generate_imagegen_fixtures.py.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/vae_ernie_refs.safetensors",
        max_bytes=170 * 1024,
        why="Fixed-latent upstream VAE outputs for numerical parity; generated by generate_imagegen_fixtures.py.",
    ),
    Rule(
        pattern="tests/fixtures/imagegen/vae_tiny.safetensors",
        max_bytes=156 * 1024,
        why="Seeded tiny VAE weights and reference outputs; generated by generate_imagegen_fixtures.py.",
    ),
    Rule(
        pattern="tests/fixtures/sapiens2/person.jpg",
        max_bytes=50_427,
        why=(
            "Fixed upstream Sapiens2 pose and dense-prediction parity image. "
            "Its source URL and SHA-256 are pinned beside the numerical fixtures."
        ),
    ),
    Rule(
        pattern="tests/fixtures/sapiens2/person.png",
        max_bytes=766_288,
        why=(
            "Lossless canonical RGB input for Sapiens2 numerical parity. It is "
            "the Pillow-decoded form of the pinned JPEG and removes JPEG decoder "
            "rounding differences from cross-runtime comparisons."
        ),
    ),
    Rule(
        pattern="tests/fixtures/sapiens2/seg-bf16.png",
        max_bytes=8_481,
        why="Pinned Sapiens2 BF16 segmentation reference with provenance beside the fixture.",
    ),
    Rule(
        pattern="tests/fixtures/sapiens2/seg-a7d-rocm-bf16.png",
        max_bytes=8_487,
        why="Pinned Sapiens2 BF16 segmentation reference with provenance beside the fixture.",
    ),
    Rule(
        pattern="tests/fixtures/sapiens2/seg-rocm-bf16.png",
        max_bytes=8_510,
        why="Pinned Sapiens2 BF16 segmentation reference with provenance beside the fixture.",
    ),
    Rule(
        pattern="tests/fixtures/unlimited_ocr2/manifest.png",
        max_bytes=11_065,
        why=(
            "Shipping-manifest page whose first 128 greedy Unlimited-OCR-2 "
            "tokens are pinned in greedy.json beside it (image_sha256 there). "
            "The token parity depends on its exact pixels."
        ),
    ),
    Rule(
        pattern="tests/fixtures/*.png",
        max_bytes=32 * 1024,
        why=(
            "Synthetic images for the vision preprocessing tests: a solid probe, "
            "two aspect-ratio shape fixtures and one page of rendered text for "
            "the GOT-OCR path. Checked in because the expected patch grids are "
            "asserted against exact pixel content."
        ),
    ),
    Rule(
        pattern="tests/fixtures/kimi_k3_vision/*.png",
        max_bytes=32 * 1024,
        why=(
            "NaViT dynamic-resolution probe for the Kimi K3 vision tower. Its "
            "dimensions pick the tile grid under test, so it cannot be generated "
            "at an arbitrary size at run time."
        ),
    ),
    Rule(
        pattern="tests/fixtures/ace_music_dit/refs.safetensors",
        max_bytes=120 * 1024,
        why=(
            "Upstream outputs of a tiny ACE-Music DiT (#3940): text encoders at "
            "three precisions, one velocity evaluation and five sampled latents, "
            "in BF16 and float32. The weights are a closed form the tests "
            "regenerate, so only outputs are stored."
        ),
    ),
    Rule(
        pattern="tests/fixtures/qwen3_5_sequence_tower/refs.safetensors",
        max_bytes=16 * 1024,
        why=(
            "Reference outputs of one full-sequence Gated Delta Net and one tiny "
            "Qwen3.5-style tower, causal and bidirectional (#3940), written by "
            "tests/fixtures/generate_ace_music_dit_fixtures.py."
        ),
    ),
    Rule(
        pattern="tests/fixtures/audio/speech.flac",
        max_bytes=192 * 1024,
        why=(
            "10.4 s of read English speech (LibriSpeech, CC BY 4.0; attribution "
            "and SHA-256 in tests/fixtures/audio/README.md), the clip the "
            "LiquidAI/d1-omni-600M README uses. The d1-omni speech parity "
            "tests (#3533) compare against reference outputs computed from "
            "these exact samples, so the clip cannot be synthesized at run time."
        ),
    ),
    Rule(
        pattern="tests/fixtures/audio/tone.*",
        max_bytes=32 * 1024,
        why=(
            "One second of a pure tone in WAV, MP3 and FLAC. The three encodings "
            "are the point: they cover the decoder branches behind /v1/audio, "
            "and the MP3 and FLAC framing cannot be synthesized in the test."
        ),
    ),
    Rule(
        pattern="spike/cuda-oxide-smoke/artifacts/vecadd.sm_121.cubin",
        max_bytes=8 * 1024,
        why=(
            "Committed consumer artifact for the cuda-oxide GB10 smoke (#2831). "
            "The manifest and evidence report pin its SHA-256 and its ABI "
            "parameter layout, and reproducing it needs LLVM 21, CUDA 13.0 and "
            "the pinned cuda-oxide compiler, so the verified bytes ship with "
            "the evidence."
        ),
    ),
    Rule(
        pattern="spike/cuda-oxide-fused-norm/artifacts/fused_add_rms_norm.sm_121.cubin",
        max_bytes=128 * 1024,
        why=(
            "Committed consumer artifact for the cuda-oxide fused residual-add + "
            "RMSNorm kernel (#2832): one module, five dtype entry points. The "
            "five manifests and the evidence report pin its SHA-256 and ABI "
            "layout, and it was validated bit for bit against the existing "
            "fused CUDA kernel on GB10; reproducing it needs LLVM 21, CUDA 13.0 "
            "and the pinned cuda-oxide compiler, so the verified bytes ship "
            "with the evidence. Regenerated for #3510 with MLX's rms_norm "
            "sweep (8-wide vectors in three entries), which took the cubin "
            "from 77.5 KB to 89.8 KB, and for #3518 with word-wide loads and "
            "stores beside the element-wise ones and two vectors kept in "
            "registers, which took it to 120.6 KB."
        ),
    ),
    Rule(
        pattern="spike/openxla/kimi_linear_reference/model.safetensors",
        max_bytes=448 * 1024,
        why=(
            "Seeded synthetic Kimi-Linear checkpoint (4 layers, 3 KDA + 1 MLA, "
            "8 experts top-2) for the XLA oracle gate (#3612). The committed "
            "oracle.json continuation was recorded from mlxcel's MLX eager "
            "model on these exact weights, and regenerating them needs a full "
            "MLX build of examples/xla_kimi_linear_oracle.rs, so the bytes the "
            "gate logs were measured against ship with the evidence."
        ),
    ),
)


def repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def tracked_files(root: pathlib.Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [path for path in out.split("\0") if path]


def is_binary(path: pathlib.Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"\0" in handle.read(BINARY_SNIFF_BYTES)
    except OSError:
        return False  # A submodule or broken symlink is not ours to judge.


def main() -> int:
    root = repo_root()
    undeclared: list[str] = []
    oversize: list[str] = []
    declared_bytes = 0
    declared_count = 0

    for rel in sorted(tracked_files(root)):
        path = root / rel
        if not path.is_file() or path.is_symlink() or not is_binary(path):
            continue

        size = path.stat().st_size
        rule = next(
            (r for r in DECLARED if fnmatch.fnmatch(rel, r.pattern)),
            None,
        )
        if rule is None:
            undeclared.append(f"{rel} ({size / 1024:.1f} KB)")
            continue

        declared_count += 1
        declared_bytes += size
        if size > rule.max_bytes:
            oversize.append(
                f"{rel} is {size / 1024:.1f} KB, over the "
                f"{rule.max_bytes / 1024:.0f} KB ceiling on '{rule.pattern}'"
            )

    over_budget = declared_bytes > TOTAL_BUDGET_BYTES

    if undeclared or oversize or over_budget:
        print("binary-assets: FAIL")
        for entry in undeclared:
            print(f"  undeclared: {entry}")
        for entry in oversize:
            print(f"  oversize:   {entry}")
        if over_budget:
            print(
                f"  budget:     declared binaries total "
                f"{declared_bytes / 1024:.1f} KB, over the "
                f"{TOTAL_BUDGET_BYTES / 1024:.0f} KB ceiling"
            )
        print()
        if undeclared:
            print(
                "A tracked binary file has to be declared in DECLARED in\n"
                "scripts/ci/check_binary_assets.py, with a per-file ceiling and a\n"
                "reason review can read. Binary blobs never delta-compress and\n"
                "deleting one later does not shrink the history, so adding one is\n"
                "a decision, not a detail.\n"
                "\n"
                "If the file is generated output, a profiling capture or test\n"
                "debris, add it to .gitignore and `git rm --cached` it instead."
            )
        if oversize or over_budget:
            print(
                "A ceiling was raised by the file, not by a reviewer. Confirm the\n"
                "asset still needs to be this large, then raise the number in the\n"
                "rule (or TOTAL_BUDGET_BYTES) in the same commit."
            )
        return 1

    print(
        f"binary-assets: OK — {declared_count} declared binary files, "
        f"{declared_bytes / 1024:.1f} KB of "
        f"{TOTAL_BUDGET_BYTES / 1024:.0f} KB budget."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
