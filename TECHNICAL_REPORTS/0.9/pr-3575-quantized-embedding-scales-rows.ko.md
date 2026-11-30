# PR #3575: QuantizedEmbedding 로딩 시 scales와 biases 행 수 검증

**Date**: 2026-11-30
**Status**: PR open (#3568 종결, #3457의 임베딩 쪽 후속). GB10 CUDA에서 검증, Metal은 실행하지 않음

## 요약

`QuantizedEmbedding::from_weights_with_mode`가 `weight`보다 행이 적은 `scales` 또는 `biases` 플레인을 받아들였고, 그래서 잘못된 safetensors 파일이 로드된 뒤 C++ `quantized_embedding`의 take(와 tied head)가 플레인 버퍼 밖을 읽었습니다. 로더가 이제 레이아웃 정합 이전에 `check_scales_leading_axes`를 호출합니다. `UnifiedLinear::from_weights_with_mode`가 #3457부터 하던 것과 같습니다. 짧은 플레인은 `{prefix}.scales`(또는 `{prefix}.biases`)와 양쪽 shape를 명시한 에러로 로드 시점에 거부됩니다. 호출을 되돌리면 새 테스트 4개가 모두 실패합니다.

## 1. 문제 정의

### 1.1 범위 밖 읽기

Safetensors 파일은 신뢰할 수 없는 입력입니다. `mlx_cxx_bridge.cpp`의 `quantized_embedding`은 토큰 id(weight의 행 수로만 제한됨)로 `take(scales, ids, 0)`과 `take(biases, ids, 0)`을 실행합니다. Tied head(`as_linear`)는 qmv에서 출력 행으로 `scales`를 인덱싱합니다. `scales` 또는 `biases`의 행이 `weight`보다 적으면 두 경로 모두 버퍼 밖을 읽습니다. 로더는 마지막 축만 보는 `reconcile_quantization_layout_logged`만 호출했습니다.

### 1.2 일부 패밀리만 보호되던 이유

`UnifiedLinear`에는 이미 검사가 있었습니다(#3457). PR #3542는 임베딩 경우를 Lille(`lille_130m_shapes.rs`의 `check_packing`)에만 패치했습니다. 다른 패밀리는 `validate_embedding_table`을 호출하는 경우(BailingMoe, Gpt2, GptBigCode, GptNeoX, Mamba, Mamba2, Florence2)에만 보호되었고, 나머지 `UnifiedEmbedding::from_weights` 호출자는 무방비였습니다.

## 2. 변경 요약

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-core/src/layers.rs` | `QuantizedEmbedding::from_weights_with_mode`가 `b_shape`를 계산하고 `reconcile_quantization_layout_logged` 이전에 `check_scales_leading_axes(prefix, &w_shape, &s_shape, b_shape.as_deref())?`를 호출. `check_scales_leading_axes`의 "Used by" 목록에 임베딩 로더 추가. |
| `src/lib/mlxcel-core/src/layers_scales_axes_tests.rs` | 새 테스트 4개 (4절 참조). |
| `src/models/lille_130m_shapes.rs` | `check_packing` 문서 주석이 더 이상 임베딩 로더가 행 검사를 건너뛴다고 말하지 않음. 열 수도 검증하므로 검사 자체는 유지. |

3개 파일, +84 -6.

## 3. 기술적 선택과 그 이유

### 3.1 패밀리별이 아니라 공용 로더에서 수정

검사는 `QuantizedEmbedding::from_weights_with_mode`에 있습니다. `QuantizedEmbedding::from_weights`와 `UnifiedEmbedding::from_weights`가 모두 여기에 위임하고, 수작업 `new`는 #976에서 제거되었으며, 구조체에 private 필드(`runtime_loras`)가 있어 `layers.rs` 밖에서는 struct 리터럴로 만들 수 없습니다. `src/`(models, vision, drafter, distributed) grep에서 다른 생성자는 없었습니다. 따라서 호출 하나가 `validate_embedding_table`을 부르지 않던 패밀리까지 모두 덮습니다.

### 3.2 선행 축만 검사

`check_scales_leading_axes`는 행 축을 비교하고, `biases`가 있으면 `scales`와 일치할 것을 요구합니다. 열 수는 보지 않으므로 bits, group size, mode와 무관하며, `biases` 없는 block-float 테이블(mxfp4, nvfp4)도 같은 호출을 통과합니다. MLX 양자화는 `scales`와 `biases`를 weight의 행 축에 유지하고, tied head는 같은 텐서를 재사용합니다. 텐서 병렬 샤딩도 `weight`, `scales`, `biases`를 같은 스펙으로 자릅니다.

### 3.3 정합 이전에 배치

정합은 마지막 축만 읽으므로 행 검사를 먼저 실행해, 잘못된 테이블이 레이아웃 도출 전에 실패합니다.

### 3.4 Lille의 검사는 유지

`check_packing`은 공용 검사가 하지 않는 열 수도 검증하므로 유지하고 주석만 고쳤습니다.

## 4. 테스트

`layers_scales_axes_tests.rs`에 추가:

- `quantized_embedding_refuses_scales_with_fewer_rows_than_the_weight`, `unified_embedding_refuses_scales_with_fewer_rows_than_the_weight`: 두 진입점에서 짧은 `scales`. 에러는 `p.scales`, `[32, 1]`, `[64, 8]`을 명시.
- `quantized_embedding_refuses_short_biases_under_matching_scales`: `scales`는 일치하고 `biases`만 짧은 경우, 두 진입점.
- `block_float_embedding_checks_scales_rows_without_biases`: `scales`가 짧은 mxfp4 테이블(`biases` 없음).

각 테스트에 긍정 대조군이 있습니다(`affine_plane(64)`와 일치하는 mxfp4 테이블은 여전히 로드). `check_scales_leading_axes` 호출을 제거하면 4개 모두 실패하고, 복원하면 통과합니다.

## 5. 결과

spark-102, GB10, `--features cuda`, gpu-lock 하.

| 항목 | 결과 |
|---|---|
| `layers::scales_axes_tests` | 6 통과 |
| 필터 `embedding` / `quantiz` / `layers::` | 23 / 96 / 124 통과 |
| 루트 크레이트 `lille_130m`, `gpt2`, `gpt_neox`, `mamba`, `bailing_moe`, `florence`, `embedding_table`, `quantized_embedding`, `embed` | 통과 (19, 33, 36, 52, 88, 188, 7, 2, 420) |
| `--bin mlxcel` | 363 통과 |
| `gpt_bigcode` | 하나씩 실행 시 28개 통과. 필터 배치 실행은 `cudaStreamEndCapture`에서 한 번 중단되었으며, 이 호스트의 알려진 CUDA graph-capture flake이고 로드 시점 검사가 아님 |
| `cargo clippy --features cuda -p mlxcel-core -p mlxcel --lib --tests -- -D warnings` | 통과 |
| `check_used_by.py`, `check_cross_repo_refs.py`, `check_env_var_docs.py`, `check_technical_reports_layout.py`, `cargo fmt --all -- --check` | 통과 |

실제 체크포인트, 릴리스 빌드, `mlxcel generate --temp 0`:

| 체크포인트 | 레이아웃 | 결과 |
|---|---|---|
| `llama-3.2-1b-instruct-4bit` | affine 4-bit, tied 임베딩 | "The capital of France is Paris." |
| `olmoe-1b-7b-0924-nvfp4-gs` | nvfp4 임베딩, `scales` `[50304, 128]`, `biases` 없음 | 일관된 완성문 |
| `minicpm-v-4.6-mxfp4` | mxfp4 | 로드 및 생성 |

## 6. 한계

- **Metal은 실행하지 않았습니다.** Metal 전용 단계는 이 CUDA 호스트에서 실행하지 않았습니다.
- **`QuantizedWeight::new`는 범위 밖입니다.** 이 함수는 실패하지 않고 호출자가 플레인을 직접 만듭니다. 검사되지 않는 호출자를 감사에서 찾으면 후속으로 다룹니다.

## 7. 학습 포인트

- 로더 불변식을 한 생성자(`UnifiedLinear`, #3457)에 추가할 때 같은 종류의 형제 생성자를 grep하세요. 임베딩 로더가 이 때문에 누락되었고, 패밀리별 패치(Lille, #3542)는 나머지를 노출한 채 남겼습니다.
- 모든 경로가 거치는 단일 생성자에 검사를 두고, struct 리터럴을 막는 private 필드가 있으면 호출 하나로 충분합니다.
- 수정을 되돌려 새 테스트가 실패하는지 확인하면 각 테스트가 변경과 연결됩니다.

## 관련 항목

- 이슈 #3568: 이 PR이 종결.
- #3457: `UnifiedLinear`에 `check_scales_leading_axes` 추가.
- #3542: 임베딩 경우를 Lille에만 패치.
- #976: 수작업 `QuantizedEmbedding::new` 제거.

| Hash | Type | Message |
|---|---|---|
| `93148e39` | fix | validate scales and biases rows in QuantizedEmbedding loading |
