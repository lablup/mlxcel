# 기술 보고서: PR #3603 - DeepSeek-V4.1 텍스트 디코더(deepseek_v41) 추가

**작성일**: 2026-12-01
**상태**: PR 열림 (#2386 종료). 단위 및 정적 검증 통과, 실제 체크포인트 검증 없음(가장 작은 팩이 약 239GB이며 로컬 저장소에 없음).
**언어**: Rust, Python
**위험도**: 낮음

## 요약

DeepSeek-V4.1은 기존 DeepSeek-V4 계열의 설정 변형이 아니다. 컴프레서, 인덱서, 레이어 캐시, 계층 간 공유가 모두 새로 도입되었으므로 이 PR은 `deepseek_v4`를 확장하지 않고 별도의 `deepseek_v41` 모델 계열을 추가한다. 어텐션, 압축, 인덱서는 mlx-lm을 따르고, 엔그램은 mlx-vlm을 따른다. mlx-lm은 비어 있지 않은 `engram_layer_ids`를 거부하고 공개된 모든 체크포인트가 이 값을 설정하기 때문이다. 이 계열은 감지, 메타데이터, 로더, `mlxcel arch`, 메모리 추정기에 연결되었고, 실제 가중치 없이 확인 가능한 동작을 61개의 좁은 테스트가 덮는다.

## 1. 문제 정의

### 1.1 V4를 그대로 재사용할 수 없는 이유

`deepseek_v4`는 겹치는 윈도우로 kv를 풀링하고 HiSA를 사용한다. V4.1은 `ratio`개 토큰의 비중첩 그룹을 풀링하고 대기 행을 호출 간에 이월하며, 이후 인덱스 레이어의 범위를 제한하는 후보 블록 레이어를 추가하고, 명시적 소스 레이어 목록으로 압축 KV와 top-k를 공유한다. 이런 동작을 V4 모듈에 불리언 플래그로 넣으면 한 파일에 양립하지 않는 두 경로가 남고 V4 경로를 이해하기 어려워진다. 그래서 이 PR은 V4.1 전용 컴프레서와 인덱서 모듈을 작성하고, 계산이 동일한 부분에서만 V4를 재사용한다.

### 1.2 엔그램은 필수이며 mlx-lm은 이를 처리하지 못한다

공개된 모든 팩(`deepseek-ai/DeepSeek-V4.1-Flash`, 두 `mlx-community` 퀀트, `inferencerlabs`, `pipenetwork`)이 `engram_layer_ids: [1, 14]`를 설정한다. mlx-lm의 `ModelArgs.__post_init__`는 이 필드에서 예외를 던지므로 mlx-lm 형태의 포트는 실제 체크포인트를 적재할 수 없다. 따라서 엔그램은 이 텍스트 이슈의 범위이며, n-gram 해시, 게이트, 캐시의 토큰 이력, 약 3억 8400만 행 두 개를 상주시키지 않는 테이블 로더를 포함해 mlx-vlm에서 가져온다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| `src/models/deepseek_v41.rs`, `_config.rs`, `_block.rs` | 모델, 중첩 `text_config` 병합, 레이어 스택, forward, 기존 `ModelOwnedSequenceState` 패턴을 통한 캐시 소유. |
| `src/models/deepseek_v41_attention.rs`, `_rope.rs` | sink를 포함한 윈도우 및 선택 압축 어텐션, FP8/FP4 fake-quant, 역 RoPE, 그룹 `o_a`/`o_b`, 뒤쪽 64차원 인터리브 RoPE. |
| `src/models/deepseek_v41_compress.rs`, `_indexer.rs`, `_moe.rs` | 대기 행을 이월하는 비중첩 풀링, `_shared_reads`, 후보 블록 유지, -1을 선택 없음으로 보는 top-k, V4.1 라우터와 제한 SwiGLU. |
| `src/models/deepseek_v41_engram.rs`, `_engram_apply.rs`, `_engram_table.rs` | 소수 레이아웃, 해시 id, 게이트와 복사본별 잔차 기록, 토큰 이력, 행 오프셋 기반 오프로드 테이블. |
| `src/models/deepseek_v41_numpy_rng.rs` | 엔그램 승수에 쓰이는 비트 단위 정확한 NumPy `SeedSequence` + PCG64 + Lemire 포트. |
| `src/models/deepseek_v41_sanitize.rs`, `_fakequant.rs` | 세 가지 키 레이아웃, fp8/fp4 재패킹, `wo_a` 분할, 전문가 스태킹, 커버리지 검증, FP8/FP4 왕복. |
| `src/models/mod.rs`, `detection.rs`, `registry.rs`, `model_metadata.rs`, `loaded_model.rs`, `execution/memory_estimate.rs`, `distributed/tensor_parallel/inference.rs` | `ModelType::DeepSeekV41`, 최상위 `deepseek_v41`과 `deepseek_v41_text` 감지, 레지스트리 키, 로더 디스패치, arch 목록, 메모리 추정. |
| `src/models/deepseek_v4_hyper.rs` | V4 동작을 바꾸지 않고 `forward`에서 `coefficients()`를 분리해 V4.1이 pre/post/comb 계산을 재사용. |
| `docs/supported-models.md` | 메모리 요구사항과 미검증 항목을 포함한 V4.1 행. |

36개 파일, +6046 / -12줄.

## 3. 기술적 선택

### 3.1 엔그램 승수는 편의 해시가 아니라 NumPy PRNG 포트다

레퍼런스는 `np.random.default_rng(10007 * layer_id).integers(0, bound, size=max_ngram_size, dtype=np.int64)`로 (레이어, 룩백)마다 홀수 승수를 하나씩 만든다. 일반적인 64비트 믹서는 다른 승수를 만들고, 그러면 같은 토큰 n-gram에 대해 다른 테이블 행을 읽으며, 결과적으로 실제 체크포인트에서 엔그램이 잘못된 값을 더한다. 첫 구현은 SplitMix64를 썼고 리뷰에서 발견되었다. 이 PR은 이제 레퍼런스가 호출하는 NumPy 조각을 그대로 포팅한다. 4워드 `SeedSequence` 풀과 `hashmix`/`mix` 패스, `generate_state(4, uint64)`, PCG64 XSL RR 128/64 시딩과 출력, 거부 임계값을 포함한 Lemire 유계 추출이다. 포트는 numpy 2.0.2에서 생성한 골든 벡터로 고정된다. 시드 시퀀스 상태, 원시 PCG64 추출, 두 공개 압축 어휘 크기에서 레이어 1, 14, 20의 최종 승수 행이다. 이것이 "엔그램이 연결되었다"와 "엔그램이 레퍼런스 값을 낸다"의 차이다.

### 3.2 상주 대신 오프셋 기반 엔그램 테이블

2비트에서도 체크포인트는 약 239GB이고 엔그램 테이블이 그 대부분을 차지한다. `MLXCEL_ENGRAM_OFFLOAD=1`은 safetensors 헤더를 파싱하고 한 스텝에 필요한 행만 스케일, 바이어스와 함께 샤드에서 바이트 오프셋으로 읽어 호스트 측에서 역양자화한다. 테이블을 담을 수 있는 호스트를 위해 상주 경로가 기본으로 남는다. 오프로드 경로는 모델 파일을 입력 파서로 바꾸므로 이 PR의 보안 초점이 되었다(3.5절).

### 3.3 세 가지 키 레이아웃을 하나의 맵으로 정규화

실제 팩은 세 형태로 온다. 네이티브 DeepSeek 이름, mlx-lm 변환 `model.*`/`lm_head.*`, 그리고 `mlx-community/DeepSeek-V4.1-Flash-MLX-2bit`가 쓰는 mlx-vlm 레이아웃으로 `language_model.*`에 최상위 `vision.*`, `aligner.*`, `image_*`, `mtp.*`가 붙는다. mlx-lm의 sanitize는 앞의 두 개만 처리하므로 엔그램과 별개로도 mlx-community 팩을 적재할 수 없다. V4.1 sanitize는 세 가지를 모두 받아 `language_model.`을 제거하고 텍스트 모델을 위해 vision, aligner, MTP를 버린다. 테스트는 세 레이아웃을 키, 형상, 값 수준에서 비교하므로 텐서 값을 바꾸는 레이아웃은 실패한다.

### 3.4 fake-quant는 생략하지 않고 일치시킨다

mlx-lm은 FP8/FP4 왕복을 생략하면 더 정밀하지만 레퍼런스와 갈라진다고 적는다. 이 PR은 왕복을 한 번 구현하고 어텐션 KV 경로와 컴프레서/인덱서 경로가 모두 이를 사용한다. 테스트는 e4m3 반올림, 서브노멀 스텝, 포화, e2m1 임계표를 손으로 계산한 값과 대조해 고정한다.

### 3.5 Safetensors 파싱은 병합 전에 강화되었다

첫 오프로드 테이블 구현은 헤더를 신뢰했다. 형상 항목을 `unwrap_or(0)` 뒤 `as i32`로 캐스팅했고, 행 폭과 바이트 수를 검사 없이 곱했고, `data_offsets`를 파일 길이나 선언된 범위와 비교하지 않았다. 악의적인 샤드는 오버플로 패닉, 거대한 폭에 대한 할당, 파일 밖 읽기, MLX FFI로의 잘못된 차원 전달을 일으킬 수 있었다. 병합을 막은 수정은 헤더 길이, 정수이고 양수인 차원, 파일 길이에 대한 정확한 오프셋 범위, 스케일/바이어스 행 수를 검증하고 검사 연산을 쓴다. `model.safetensors.index.json`의 샤드 이름은 절대 경로이거나 `..`를 포함하면 거부하며, 각 레이어 테이블은 로드 시 해시 id 범위를 담을 만큼 큰지 검사한다. 각 거부 경로에 오프라인 테스트가 있다.

## 4. 검증

워크트리에서 좁은 검사와 정적 검사가 통과했다. `cargo test --lib models::deepseek_v41`(61개), `models::detection`(109개), `models::deepseek_v4`(111개), `models::registry`(22개), `models::metadata_tests`(4개), `cargo check --lib --tests`, `cargo clippy --lib --tests -- -D warnings`, `cargo fmt --all -- --check`, `scripts/ci/check_cross_repo_refs.py`, `scripts/ci/check_used_by.py`이다. 감지는 최상위 VLM 설정이 텍스트 모델로 라우팅되는 경우와 텍스트 전용 내보내기를 덮는다. 컴프레서 테스트는 청크 프리필이 단일 프리필과 같음을 증명하고, `_shared_reads`는 공개 레이어 목록에 대해 검사되며, 후보 선택은 항상 최신 블록을 유지하는지 검사되고, 엔그램 id는 커밋된 골든과 독립 정수 구현에 대조된다.

## 5. 검증되지 않은 것

실제 체크포인트는 적재하지 않았다. 가장 작은 팩인 `mlx-community/DeepSeek-V4.1-Flash-MLX-2bit`는 약 239GB이며 내려받지 않았다. 미검증 항목은 일관된 그리디 생성, 실제 팩에서의 `mlxcel arch`, 4096 토큰 초과 프롬프트를 포함한 `mlx_vlm.generate --temp 0`와의 그리디 일치, `mlxcel-server` 스모크 테스트이다. 리뷰 후 남은 위험은 상주 엔그램 테이블의 행 수를 `engram_num_embeddings`와 교차 검사하지 않는 점, 잘못된 fp8 타일 스케일이 Rust 오류가 아니라 MLX 오류로 드러나는 점, 엔그램 설정 값에 상한이 없어 악의적인 설정이 느린 소수 테이블 생성을 유발할 수 있는 점이다. 엔그램 id는 여전히 배포된 `engram_token_map.json`이 설정과 일치하는지에 달려 있고, `tokenizer.json`에서의 유도는 근사적이다.

## 6. 학습 포인트

설정 변형처럼 보이는 모델 계열도 캐시, 계층 간 공유, 필수 보조 테이블이 다르면 새 계열이 된다. 레퍼런스의 PRNG를 포팅하는 것은 레퍼런스를 포팅하는 일의 일부이지 부수적인 세부가 아니며, 잘못된 PRNG로 자기 일관적인 테스트를 만들면 통과하면서도 틀린다. 모델 파일을 입력 파서로 바꾸는 모든 경로는 네트워크 파서와 같은 경계 및 오버플로 규율이 필요하고, 그 리뷰는 첫 병합 전에 하는 것이 가장 싸다.
