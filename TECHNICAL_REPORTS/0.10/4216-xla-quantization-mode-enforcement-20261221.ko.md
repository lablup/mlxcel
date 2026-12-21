# PR #4216 - OpenXLA에서 양자화 모드를 읽고 강제

**작성일**: 2026-12-21
**상태**: 완료, 머지 전 보고서 기록 (closes #4193, epic #4202의 일부)
**언어**: Rust (공용 spec crate, OpenXLA config, emitter와 가중치 로더, MLX core 래퍼), Python (HF oracle 스크립트)
**위험도**: 중간 (모든 양자화 OpenXLA 로드가 새 텐서별 resolver와 헤더 스캔을 거침. MLX 동작은 이동된 코드를 얇은 래퍼로 호출하는 구조라 바뀌지 않음)

## 요약

OpenXLA 로더는 모든 양자화 체크포인트를 MLX affine 4비트 또는 8비트로 취급했습니다. `QuantConfig`에는 `bits`와 `group_size`만 있어서, `olmoe-1b-7b-0924-nvfp4-gs`(`mode: nvfp4`)가 오류 없이 로드되고 affine 공식으로 디코딩되어 잘못된 가중치가 됐습니다. `dots.llm1.inst-mixed-4-6bit` 같은 mixed-bit 변환본은 6비트 모듈을 표현할 방법이 없었고, ModelOpt / fp8 체크포인트는 양자화 방식을 밝히지 않은 채 가중치 dtype에서 늦게 실패했습니다.

이 PR은 양자화 기술자(descriptor)를 백엔드 중립 crate `mlxcel-model-spec`으로 옮기고(`QuantSpec`, `QuantPlan`), OpenXLA가 가중치를 로드하기 전에 safetensors 헤더로 모든 packed 텐서를 이 기술자에 대해 해석하게 하며, mxfp4와 nvfp4, 그리고 2, 3, 4, 5, 6, 8비트 affine의 로드 시 역양자화를 추가합니다. 지원하지 않는 방식(`quant_method`, `mxfp8`, 알 수 없는 mode)은 약 1초 안에 이름을 밝혀 거부합니다. 그래프 내 packed 경로는 최상위 affine이면서 word 정렬 폭인 경우로 제한되고, 나머지는 모두 로드 시 역양자화 경로를 탑니다.

## 1. 문제 정의

### 1.1 배경

mlx-lm은 `config.json`에 `quantization` 블록을 씁니다. 최상위 `{bits, group_size, mode}`와 이와 다른 모듈마다 하나씩 override 항목(객체, 또는 부동소수점으로 남긴 모듈은 `false`)이 들어갑니다. Hugging Face 체크포인트는 대신 `quantization_config.quant_method`(ModelOpt, fp8, GPTQ)를 가집니다. MLX 백엔드는 이미 모두 처리했습니다: `mode`가 없으면 affine, 모듈별 bits는 텐서 shape로 풀고, block-float 레이아웃은 `uint8` scale plane에서 읽습니다. 나중에 추가된 OpenXLA 백엔드는 이 중 어느 것도 구현하지 않았습니다.

### 1.2 기존 문제점

- **조용히 잘못된 가중치**: nvfp4 체크포인트가 받아들여져 affine으로 디코딩됨. 실패 없이 생성 결과만 망가짐.
- **Mixed-bit 변환본**: 역양자화기가 4비트와 8비트만 받고 모듈별 override를 읽지 않아, 4/6비트 변환본에 올바른 경로가 없었음.
- **늦고 불친절한 실패**: ModelOpt와 fp8 체크포인트가 로드 깊숙한 곳에서 dtype 불일치로 실패하며 양자화 방식을 언급하지 않음.
- **지식 중복**: MLX 규칙이 `mlxcel-core/src/layers.rs`와 `src/models/sanitize.rs`에 `MlxArray`에 묶여 있어 OpenXLA가 재사용할 수 없었음.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| block-float 또는 mixed-bit 체크포인트가 오류 없이 잘못된 출력 | 높음 | 높음 (GB10 점검에서 실제 발생) |
| 큰 체크포인트 로드를 기다린 끝에 dtype 오류 | 중간 | 높음 |
| MLX와 OpenXLA 백엔드가 체크포인트 해석에서 어긋남 | 중간 | 중간 |

## 2. 기술적 검토 사항

### 2.1 보안 관점

새 헤더 스캔(`recurrent_checkpoint::header_tensors` 위의 `quant_plan::checkpoint_header`)은 모든 shard를 매핑하고 역직렬화하는 대신 safetensors 헤더만 읽으며, 크기 상한과 오프셋 검사가 있습니다. `QuantPlan::for_tensor`는 shape를 `try_from`으로 `i32`로 바꾸고 MLX packing 불변식 `words * 32 == bits * groups * group_size`를 checked 연산으로 검사하며, block-float 디코더는 인덱싱 전에 `checked_mul`로 버퍼 길이를 확인합니다. 잘못된 체크포인트는 panic이나 범위 밖 읽기 대신 텐서 이름과 함께 실패합니다. 발견된 문제 없음.

### 2.2 성능 관점

- 거부까지 걸리는 시간(프로세스 전체): `gemma-4-31b-it-nvfp4` 1.39초, `qwen3-30b-a3b-nvfp4` 0.92초, `qwen3.8-27b-fp8` 0.83초 (최종 head 재실행: 1.23초, 0.87초, 0.81초).
- block-float와 홀수 폭 affine 모델은 로드 시 역양자화 경로를 타므로 가중치가 packed가 아니라 f32/f16으로 상주합니다. 네이티브 packed 커널 대비 메모리와 로드 시간이 더 들며, 이는 범위 밖입니다.
- 이전에 packed였던 affine 4/8비트 모델은 그대로 packed이고, 게이트는 헤더 검사만 추가합니다. 이 PR에서 처리량 측정은 하지 않았습니다.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 사용자 입장에서는 없음. 내부적으로 `QuantConfig`가 `Arc<QuantPlan>`을 가지면서 더 이상 `Copy`가 아니므로 호출부가 `QuantConfig::affine(b, g)`와 `Option<&QuantConfig>`를 씀.
- **새 의존성**: 없음. `mlxcel-model-spec`은 `serde_json`만 쓰는 leaf crate로 유지.
- **동작 변경**: 이전에 받아들여 잘못 디코딩하던 체크포인트를 OpenXLA가 이제 거부함. 의도된 수정.

### 2.4 코드 품질 관점

- diff에 `#[test]` 함수 25개(일부는 코드와 함께 `mlxcel-core`에서 이동): spec crate의 plan, layout, 디코더 테스트, XLA `quant_plan` 테스트, 실제 체크포인트 비교를 포함한 block-float 테스트, 3/5/6비트 bit-stream 테스트.
- 복사가 아니라 이동: `infer_quantization_bits`, `LOADABLE_AFFINE_BITS`, E2M1 / E4M3 디코더. `layers.rs`에서 95줄, `sanitize.rs`에서 52줄이 빠짐.
- 기술 부채 감소: 두 백엔드에 걸쳐 양자화 규칙의 단일 출처.

## 3. 기술적 선택과 그 이유

### 3.1 기술자를 공용 spec crate에 둠

**컨텍스트:** OpenXLA에 MLX와 같은 규칙이 필요했는데, 그 규칙은 `MlxArray` 기준으로 작성돼 있었습니다.

| 대안 | 장점 | 단점 |
|------|------|------|
| A: `mlxcel-xla`에 규칙을 재구현 | crate 간 변경 없음 | 어긋나는 두 사본. 원래 결함이 바로 그런 어긋남 |
| B: `mlxcel-xla`가 `mlxcel-core`에 의존 | 그대로 재사용 | XLA 빌드에 MLX를 끌어들임 |
| **선택: shape/dtype만 쓰는 형태를 `mlxcel-model-spec`으로 이동** | 단일 출처, MLX 의존 없음, MLX는 래퍼로 계속 호출 | MLX 코드 경로를 건드리므로 MLX 테스트가 계속 통과해야 함 |

**선택 이유:** 규칙에 필요한 것은 shape, dtype, config JSON뿐이라 #4209에서 추가된 백엔드 중립 crate에 맞습니다. MLX도 같은 함수를 호출하므로 MLX 결과는 바뀌지 않습니다.

### 3.2 config만이 아니라 헤더로 텐서별 해석

**컨텍스트:** mlx-lm override는 불완전할 수 있고(`mode` 없는 override는 affine, 선언된 bits가 저장된 shape와 다를 수 있음), MLX 자체도 mode를 scale plane에서 고릅니다.

**결정:** `QuantPlan::for_tensor(name, weight_shape, scales_shape, scales_dtype, has_biases)`는 biases 없는 `uint8` scale plane을 block-float로 보고 word 대 group 비율로 mode를 읽으며, affine bits는 shape로 풀고, `global_scale`은 nvfp4에만 허용하고, 불일치가 있으면 텐서 이름과 함께 오류를 냅니다.

**트레이드오프:** 로드마다 헤더 스캔 한 번. 헤더만 읽고 packed 경로 검사와 `validate_checkpoint_quantization`이 공유하므로 한 번만 비용을 냅니다.

### 3.3 로드 시 역양자화, packed 경로는 게이트

**컨텍스트:** 그래프 내 `Builder::dequant_affine`은 각 u32를 `32 / bits` 레인으로 나누고 affine만 구현합니다.

| 대안 | 장점 | 단점 |
|------|------|------|
| A: 그래프 내 네이티브 packed nvfp4 / mxfp4 커널 | 메모리와 속도 | 큰 커널 작업. 정확성에는 불필요 |
| **선택: block-float와 3/5/6비트 affine은 로드 시 역양자화, packed는 최상위 affine 2/4/8비트이고 모든 packed 텐서가 최상위 spec과 같을 때만 유지** | 나열된 모든 체크포인트가 지금 정확함 | 해당 모델은 unpacked로 상주 |

`packed_parts_match_top_level`은 packed로 유지될 텐서의 spec이 다르면(4비트 변환본 속 6비트 override, mxfp4 expert bank) 오류를 반환합니다. `packed_scale_dtype`이 그 오류를 전파하고, 호출부는 이미 오류 시 로드 시 역양자화 경로로 fallback하므로 새 fallback 분기가 필요 없었습니다.

### 3.4 이름을 밝혀 일찍 거부

`Config::from_json_str`이 어떤 family reader보다 먼저 `parse_quantization`을 호출하므로, `quant_method`, `mxfp8`, 알 수 없는 mode는 그 이름과 MLX 백엔드 안내를 담은 메시지로 실패합니다. `mxfp8`은 아직 로드 시 디코더가 없어서 거부합니다.

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
config.json -> QuantConfig {bits, group_size} -> dequantize_affine (4/8비트만)

[After]
config.json -> QuantPlan::from_config (mlxcel-model-spec)
            -> refuse_unsupported (quant_method / mxfp8 / unknown)      [from_json_str]
            -> validate_checkpoint_quantization (헤더 스캔)              [from_json]
            -> 텐서별: QuantPlan::for_tensor -> QuantSpec
                 affine 2/3/4/5/6/8  -> dequantize_affine (3/5/6은 bit stream)
                 mxfp4 / nvfp4       -> dequantize_block_float[_stacked]
            -> 그래프 내 packed 경로는 최상위 affine, 32 % bits == 0,
               모든 packed 텐서가 최상위 spec으로 해석될 때만
```

### 4.2 주요 코드 변경

**파일: `src/lib/mlxcel-model-spec/src/quant/plan.rs`** (신규). `QuantPlan::from_config`는 `quantization`을 `text_config`, 다음 root 순으로 읽고, 없으면 `quantization_config`로 대체하며, 최상위 spec 없이 `quant_method`만 있으면 그것을 기록해 모든 packed 텐서를 이름과 함께 거부하게 합니다. `for_tensor`는 3.2의 규칙을 적용합니다.

**파일: `src/lib/mlxcel-xla/src/weights.rs`.** 3, 5, 6비트 값은 u32 word 경계를 넘나들며, MLX는 행마다 하나의 little-endian bit stream으로 pack합니다. 디코더는 `i * bits` 위치에서 2바이트 창을 읽습니다:

```rust
let bit = i * bits;
let byte = bit / 8;
let mut window = u32::from(row[byte]);
if byte + 1 < row.len() {
    window |= u32::from(row[byte + 1]) << 8;
}
let q = ((window >> (bit % 8)) & mask) as f32;
```

`bit % 8 + bits <= 7 + 6 = 13`이므로 2바이트면 충분합니다.

**파일: `src/lib/mlxcel-xla/src/weights_block_float.rs`** (신규). E2M1 nibble을 16항목 LUT로 풀고 group scale(mxfp4 group 32는 E8M0, nvfp4 group 16은 E4M3)을 곱합니다. nvfp4는 MLX와 같이 scale에 `global_scale / (448 * 6)`을 곱하고, stacked expert bank는 expert마다 자기 global scale을 적용합니다.

**파일: `src/lib/mlxcel-xla/src/emitter/config.rs`.** `supports_packed_quant`, `supports_packed_experts`, `native_qmv_supported`가 이제 `QuantConfig::is_affine`을 요구합니다.

**파일: `spike/openxla/oracle_continuation.py`.** `scripts/xla/validate_arch.sh`가 쓰는 HF oracle이 같은 텐서별 규칙을 따르고 `switch_mlp` bank를 expert별 HF 텐서로 풀어, block-float 체크포인트에서도 게이트가 올바른 기준과 비교합니다.

## 5. 학습 포인트

### 5.1 MLX block-float 레이아웃은 scale plane으로 식별

MLX는 block-float 텐서에 대해 선언된 mode를 믿지 않습니다. `.biases` 없는 `uint8` scale plane이면 block-float이고, packed u32 word 수와 scale group 수의 비율이 레이아웃을 정합니다: 4비트 group 16(nvfp4)은 group당 2 word, group 32(mxfp4)는 4 word, 8비트 group 32(mxfp8)는 8 word. config 대신 plane을 읽기 때문에 gpt-oss-20b-mxfp4가 한 체크포인트 안에서 mxfp4 expert와 affine override를 섞을 수 있습니다.

### 5.2 홀수 affine 폭은 레인이 아니라 bit stream

32를 나누는 폭에서는 각 u32에 `32 / bits`개 레인이 들어갑니다. 3, 5, 6비트에서는 MLX가 한 행을 연속된 little-endian bit stream으로 pack하므로 값 32개가 정확히 `bits`개 word를 채웁니다. 레인 단위로 unpack하는 그래프 내 코드는 이 폭에서 틀리며, 그래서 `check_packed_width`가 이 폭을 packed 경로에서 제외합니다.

## 6. 추가 학습 리소스

### 핵심 키워드

| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| `E2M1` | 4비트 float, 부호 1, 지수 2, 가수 1비트 | mxfp4와 nvfp4의 값 형식 |
| `E8M0` | 지수만 있는 8비트 scale (2의 거듭제곱, 0xFF는 NaN) | mxfp4 group scale |
| `E4M3` | 8비트 float, 최댓값 448 | nvfp4 group scale |
| `global_scale` | 텐서별(expert별) nvfp4 scale, `g / (448 * 6)`으로 합쳐짐 | ModelOpt에서 변환한 nvfp4 체크포인트에 필요 |

### 관련 PR/이슈

- 이슈 #4193: 이 PR이 닫는 결함.
- Epic #4202: 이 작업이 속한 OpenXLA 정확성 작업.
- PR #4209: 기술자가 옮겨 간 `mlxcel-model-spec` crate 추가.
- 이슈 #4189: 종단 간 검증에 필요한 olmoe 생성 의존성.

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|----|
| 변경 파일 | 27 |
| 추가 줄 | +2652 |
| 삭제 줄 | -465 |
| 추가 테스트 | diff 내 `#[test]` 함수 25개 |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|----|------|
| 정확성 | 4 | 텐서별 해석, block-float와 홀수 폭 affine 디코딩, packed 경로 게이트, 조기 거부 |
| 리팩터링 | 3 | 규칙과 디코더를 `mlxcel-model-spec`으로 이동, MLX 래퍼, 공유 헤더 스캔 |
| 도구 | 1 | HF oracle이 같은 규칙을 따름 |
| 문서 | 1 | `docs/architecture.md`에 `quant` 모듈 설명 |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `14395d835` | fix | fix(xla): read and enforce the quantization mode |
| `fba05c66d` | fix | fix(xla): satisfy clippy and rustfmt on the quant-mode loader |
| `b8dd4f2e7` | fix | fix(xla): keep odd affine widths off the packed path, share one header scan |
| `729c488f0` | test | test(xla): cover 3- and 5-bit affine bit-stream decoding |

## 8. 후속 조치

### 완료 필요

- 이 이슈에는 없음. #4193의 수용 기준이 모두 체크됨.

### 향후 개선 사항

- block-float 모델이 unpacked 가중치로 상주하지 않도록 그래프 내 네이티브 packed nvfp4 / mxfp4.
- `mxfp8` 거부를 없앨 mxfp8 로드 시 디코더.
- affine 모델에서 로드 시 역양자화와 packed의 처리량, 메모리 비교 (조용한 머신에서 한 번 측정).
- MLX 테스트 중 본 MLX CUDA `quantized_matmul` 공백(problem shape 3x64x32x2 group 32, 1x4x64x3 group 64)은 이 PR과 무관하며 여기서 조사하지 않음.

## 부록

### A. 테스트 결과

모두 spark-102(GB10), release `--features cuda,xla-iree`, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`.

- `olmoe-1b-7b-0924-nvfp4-gs` greedy 64 토큰: `mlxcel generate`와 `mlxcel-server` `/v1/completions` 모두 일관된 출력.
- 같은 모델의 `validate_arch.sh` 게이트: gate 1 `xla_oracle_check` TOKEN-EXACT PASS, gate 2 `xla_batch_bench`(B=4, N=8) REFERENCE-EXACT PASS. 게이트 바이너리는 스크립트 자체의 `cargo run` 대신 `cuda,xla-iree` 빌드로 직접 실행.
- `real_gpt_oss_mxfp4_expert_matches_mlx_dequantize`: `model.layers.0.mlp.experts.down_proj`의 expert 0이 `mlxcel_core::dequantize(..., "mxfp4")`와 비트 단위로 일치.
- `cargo test -p mlxcel-model-spec quant`: 16개 통과. `mlxcel-xla` lib 전체는 리뷰 수정 전 655개 통과, 수정 후 `quant` 필터(37개)와 새 테스트 통과.
- MLX 쪽: `mlxcel-core` `layers::` 145개, root `models::sanitize` 109개, root `quant` 필터 472개 통과, 기대값 변경 없음. MLX CUDA `quantized_matmul` 공백에 걸리는 forward 테스트는 건너뜀.
- `cargo clippy ... -D warnings`와 `cargo fmt --all --check` 통과.

### B. 미검증

- OpenXLA에서 `dots.llm1.inst-mixed-4-6bit`나 `gpt-oss-20b-mxfp4`의 종단 간 생성은 실행하지 않음. 둘 다 헤더 shape 테스트와 단일 텐서 테스트로만 확인.
