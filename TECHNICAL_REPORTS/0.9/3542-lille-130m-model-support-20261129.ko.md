# 기술 보고서: PR #3542 - Lille 130M (lille-130m) fused-QKV GQA 텍스트 모델 추가

**작성일**: 2026-11-29
**상태**: PR 열림, 드래프트 (#1363 종료 예정). GB10 CUDA에서만 검증했다. Metal, 실제 체크포인트의 배치 디코드, bf16 팩, base 모델, 워크스페이스 전체 테스트는 실행하지 않았다
**언어**: Rust, Python
**위험도**: 낮음

## 요약

이 PR은 Nikity의 Lille 130M 디코더(`model_type` `lille-130m`, `lille_130m` 표기도 허용)를 config 기반 텍스트 모델로 추가한다. 작은 Llama 계열 네트워크이며, fused grouped-query `qkv_proj`, `attention`과 `feed_forward` 서브모듈 안에 있는 RMSNorm, traditional(인터리브) RoPE, `config.json`에 저장되지 않는 SwiGLU 폭, tied 출력 헤드가 특징이다. `mlxcel generate`와 `mlxcel-server`에서 동작하며 native 배치 디코드와 마지막 행 prefill 훅을 지원한다. 텐서 병렬은 활성화하지 않았다.

핵심 결정은 세 가지다. MLP 폭은 Python의 round-half-to-even으로 `n_embd`에서 유도하고, 로드 시 체크포인트 shape으로 검증한다. 임베딩 테이블을 포함한 모든 양자화 행렬은 첫 연산 전에 `scales`/`biases`를 `weight`와 대조한다. 공용 임베딩 로더가 이를 하지 않아 GPU gather가 짧은 버퍼 너머를 읽을 수 있기 때문이다. 컨텍스트 키 `block_size`는 Lille 모델 타입에서만 읽으므로 다른 패밀리의 config 의미는 바뀌지 않는다.

## 1. 문제 정의

이슈 #1363은 Lille 130M 지원을 요청했다. 이 아키텍처는 기존 패밀리의 config 항목 추가로 끝나지 않는다.

- **GQA를 쓰는 fused QKV.** bias 없는 `qkv_proj` 하나를 `[n_head * hd, n_kv * hd, n_kv * hd]`로 분할한다(공개된 instruct 체크포인트는 쿼리 헤드 10개, KV 헤드 2개).
- **서브모듈 내부의 norm.** 일반적인 블록 단위 `input_layernorm`, `post_attention_layernorm` 대신 `attention.norm`, `feed_forward.norm`을 쓴다. 블록에는 잔차 덧셈 두 개만 있고 자체 norm은 없다.
- **헤드 전체 폭에 대한 traditional RoPE.**
- **유도되는 MLP 폭.** `config.json`에 intermediate size가 없다. 레퍼런스는 `256 * round(int(8 * n_embd / 3) / 256)`로 계산한다.
- **이름이 너무 일반적인 컨텍스트 키.** 유일한 컨텍스트 길이 키는 `block_size`인데 다른 패밀리는 이를 다른 용도로 쓴다. 처리하지 않으면 서버가 잘못된 `n_ctx`를 보고하고 CLI는 512로 제한하지 못한다.
- **신뢰할 수 없는 체크포인트.** tied 헤드와 임베딩 gather는 `scales`를 행 단위로 인덱싱하면서 경계 검사를 하지 않는다.

## 2. 변경 요약

| 영역 | 파일 | 변경 내용 |
|---|---|---|
| 모델 | `src/models/lille_130m.rs` (신규, 476줄) | `Attention`, `FeedForward`, `Block`, `Lille130mModel`. `last_row_logits`, `BatchedDecodeKind::Native`, `forward_batched`를 갖춘 `LanguageModel` 구현. sanitize |
| Config | `src/models/lille_130m_config.rs` (신규) | base 모델 기본값(768 / 12 / 12 / 12 / 50304 / 2048)을 가진 `ModelArgs`, `mlp_hidden()`, 범위 검사 `validate()` |
| Shape 계약 | `src/models/lille_130m_shapes.rs` (신규) | 패킹된 레이아웃과 임베딩 plane을 포함해 모든 행렬을 로드 시 검사 |
| 연결 | `models/mod.rs`, `registry.rs`, `detection.rs`, `loaded_model.rs`, `model_metadata.rs`, `memory_estimate.rs`, `loading/mod.rs` | 두 표기의 감지, `ModelType::Lille130m`, `LoadedModel`, 레지스트리, 메모리 추정 |
| 컨텍스트 윈도우 | `src/loading/mod.rs` | `context_window_from_config`가 Lille 타입에서만 `block_size`를 읽음 |
| 텐서 병렬 | `src/distributed/tensor_parallel/inference.rs` | dispatch 테이블 완결성을 위한 arch 문자열 분기 `lille_130m`만 추가 |
| 코어 문서 | `mlxcel-core/src/layers.rs`, `utils.rs` | 공용 헬퍼의 사용처 doc 주석 갱신 |
| 문서 | `docs/supported-models.md`, `docs/CONTINUOUS_BATCHING.md` | 지원 모델 항목과 토크나이저 주의사항, 배치 디코드 커버리지 |
| 테스트 | `lille_130m_tests.rs`(620줄), `detection_tests.rs`, `loading/tests.rs`, `batched_decode_coverage_tests.rs`, `rope_parameters_lift_tests.rs` | 4절 참조 |

모델은 자체 구현을 늘리지 않고 공용 부품을 재사용한다. `FusedQKVLinear`, `compiled_swiglu_mlp`, 배치 디코드용 `forward_split_attention`(`SplitAttention` 트레이트 경유, `rope_batched`는 traditional RoPE 사용), `uniform_layer_metadata`, prefill 마지막 행 경로용 `select_row`가 그것이다. 최종 norm과 tied 헤드는 위치별로 동작하므로 norm 이전에 hidden 행을 자르는 것은 전체 logits를 자르는 것과 같다. 임베딩 입력은 거절(`last_row_logits`가 `None` 반환)하여 해당 경로는 기본 동작을 유지한다.

## 3. 기술적 선택과 그 이유

### 3.1 MLP 폭의 유도와 검증

`mlp_hidden()`은 `(8 * n_embd) / 3`을 정수 나눗셈으로 구한 뒤 `f64`로 256으로 나누고 `round_ties_even`을 적용한다. Python의 `round`는 ties-to-even이고 Rust의 `f64::round`는 0에서 먼 쪽으로 올리므로 정확히 절반인 값에서 결과가 갈린다. 640은 1792, 768은 2048이다. 이 유도는 레퍼런스에 대한 추정이므로 그대로 믿지 않는다. `shapes.rs`가 `gate_proj`, `up_proj`, `down_proj`의 논리 shape을 패킹된 양자화 레이아웃(논리 폭은 `packed * 32 / bits`)까지 포함해 대조한다. 불일치는 유도된 폭을 알려주는 로드 오류다. `round_ties_even`을 되돌리면 테스트가 실패한다.

### 3.2 임베딩을 포함한 양자화 plane의 경계 검사

linear 로더는 패킹된 weight에 대해 `scales`를 검사하지만 양자화 임베딩 로더는 하지 않는다. gather와 tied 헤드는 경계 검사 없이 `scales`를 행 단위로 인덱싱하므로, `vocab_size`보다 행이 적은 `tok_embeddings.scales`를 가진 조작된 체크포인트가 정상 로드된 뒤 첫 토큰에서 GPU가 버퍼 너머를 읽었다. 이제 `check_packing`은 `scales`와 `biases`가 행 축에서 `weight`와 일치하고(공용 `check_scales_leading_axes` 사용) `groups * group_size`가 언패킹된 입력 폭과 같을 것을 요구한다. 두 번째 조건도 독립적으로 중요하다. 그룹 수가 맞지 않으면 첫 forward에서 MLX가 예외를 던지고, MLX 예외는 프로세스를 중단시킨다. 대신 로드 시점에 문자열 오류를 반환한다. 이 수정은 리뷰 후 커밋 `6d56f0f5`로 추가되었고, 높이가 절반인 임베딩 scales plane을 로드하는 테스트가 함께 들어갔다.

검사는 공용 임베딩 로더가 아니라 Lille 전용 `shapes.rs`에 있다. PR의 영향 범위를 모델 하나로 유지하는 대신 같은 임베딩 로더를 쓰는 다른 패밀리는 여전히 노출되어 있다. 5절의 미해결 항목이다.

### 3.3 `block_size`는 모델 타입으로 제한

`context_window_from_config`는 이제 `block_size`를 읽되 `model_type`이 `lille-130m` 또는 `lille_130m`일 때만 읽는다(감지와 같게 소문자로 비교). 키 이름이 모든 config에 대해 읽기에는 너무 일반적이다. 전역으로 읽는 대안은 `block_size`를 다른 용도로 쓰는 패밀리의 컨텍스트 한도를 조용히 바꾼다. Lille에서는 서버가 `n_ctx` 512를 보고하고 CLI가 이에 맞춰 제한한다.

### 3.4 올바르게 서빙할 수 없는 것은 거절

`tie_word_embeddings: false`는 거절한다. 헤드는 항상 임베딩 테이블이므로 그대로 서빙하면 logits가 틀린다. `validate()`는 config에서 읽은 모든 아키텍처 스칼라를 할당 크기에 쓰기 전에 범위 검사하고(n_embd 1~65536, 레이어와 헤드 1~1024, vocab 1~4194304), `n_embd % n_head == 0`, `n_head % n_kv_heads == 0`, 2 이상의 짝수 head_dim, 유한하고 양수인 `rope_theta`와 `layer_norm_eps`를 요구한다. `layer_norm_eps`는 RMSNorm epsilon으로 쓰인다.

### 3.5 Sanitize

sanitize는 `lm_head.*`와 `rotary_emb`를 포함한 모든 키를 제거한다. f32 원본은 `cos_cached`, `sin_cached`, `inv_freq`를 저장하지만 여기서는 RoPE를 `rope_theta`로 다시 계산한다. 제거할 키가 있을 때만 실행하고, 두 번째 적용은 아무 변화가 없다.

### 3.6 텐서 병렬 미지원

dispatch 테이블 완결성을 위해 arch 문자열 분기만 추가했다. `attention.` 아래의 fused `qkv_proj`와 서브레이어 내부 norm 키 이름에 샤딩 규칙이 없어 플래너가 이 문자열을 거절한다. TP를 켜려면 fused 분할용 규칙이 새로 필요하며 이번 범위에서는 제외했다.

## 4. 결과

오라클은 mlx 0.32.5, CUDA 백엔드, GB10 위의 `mlx-lm` 0.32.2(자체 `lille-130m` 모델)다. chat template을 적용한 greedy 디코드, 프롬프트 6개, 각 48토큰이며, 프롬프트 토큰화가 동일함을 확인한 뒤 `mlxcel-server` `/completion`의 `return_tokens`로 토큰 id를 직접 비교했다(브랜치 최종 head 기준).

- `mlx-community/lille-130m-instruct-8bit`: 6개 프롬프트 모두 48/48 id 일치.
- `Nikity/lille-130m-instruct`(f32, `rotary_emb` 버퍼 포함, f16으로 로드): f32 오라클 대비 6개 모두 48/48 일치.
- `mlxcel generate --temp 0` 텍스트가 모든 프롬프트에서 오라클과 일치하며 서버는 `n_ctx` 512를 보고한다.

추가된 테스트는 MLP 공식, config 기본값과 거절, sanitize 멱등성, 10/2 QKV 분할, CPU 레퍼런스 대비 traditional RoPE, 96 대 48 토큰 causal prefill, 배치 디코드, 마지막 행 logits, 8비트 합성 체크포인트, 폭 불일치와 짧은 scales 로드 오류, 두 표기의 감지, `block_size` 제한이다. PR 본문에 따르면 `round_ties_even`, traditional RoPE, `rotary_emb` 필터, `block_size` 분기, 임베딩 scales 검사 중 어느 하나를 되돌려도 테스트가 실패한다. 좁은 CUDA 셀렉터, `cargo clippy --lib --tests --features cuda -- -D warnings`, `cargo fmt --check`, 네 가지 `scripts/ci` 검사가 통과했다. 이 결과는 PR 본문에 보고된 내용이며 이 보고서 작성 중 다시 실행하지 않았다.

## 5. 학습 포인트와 미해결 항목

- **토크나이저 주의사항은 실제 문제다.** `Nikity/lille-130m-instruct`는 느린 GPT-2 토크나이저 파일(`vocab.json`, `merges.txt`)만 제공하고, mlxcel은 Qwen2 클래스에 대해서만 이 쌍으로 토크나이저를 만든다. 그래서 새로 내려받으면 `No tokenizer found`로 실패한다. parity 실행에서는 mlx-community 팩의 `tokenizer.json`(동일한 32768 id 어휘)을 복사했고 `docs/supported-models.md`에 명시했다. 느린 쌍을 직접 로드하면 이 단계가 없어진다.
- **레퍼런스 확인이 문서 오류를 잡았다.** 모듈 문서는 처음에 mlx-lm 구현이 없다고 적었으나 mlx-lm 0.32.2에 `lille-130m.py`가 있고 이것이 parity 오라클이 되었다. sanitize 주석도 원본을 bf16이라 적었으나 실제로는 f32다.
- **미검증:** Metal, 실제 체크포인트의 배치 디코드(합성 parity 테스트만 있음), bf16 팩, base 모델, 워크스페이스 전체 테스트.
- **공용 로더의 공백.** 양자화 임베딩 로더에는 여전히 scales 검사가 없다. 이를 통해 양자화 임베딩을 로드하는 다른 패밀리도 조작된 체크포인트에서 같은 범위 밖 읽기가 가능하다. 검사를 공용 로더로 옮기면 이들을 모두 보호하고 `shapes.rs`도 단순해진다.
- **범용 llama 경로를 쓰지 않은 이유.** fused QKV, 모듈 내부 norm, traditional RoPE가 함께 있어 기존 Llama config 매핑에 맞지 않고 유도된 MLP 폭은 별도 검증이 필요하므로, 전용 모듈이 더 작은 변경이었다.
