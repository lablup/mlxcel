# 기술 보고서: PR #3545 - Qwen3-VL MRoPE 테이블을 forward당 한 번만 생성

**작성일**: 2026-11-29
**상태**: PR 열림, draft (closes #1686, 후속 #3546). GB10 CUDA에서만 검증했으며 Metal은 실행하지 않음
**언어**: Rust, Python
**위험도**: 낮음

## 요약

`qwen3_vl.rs`와 `qwen3_vl_moe.rs`는 매 레이어의 attention 안에서 같은 position id로 interleaved MRoPE cos/sin 테이블을 다시 만들었다. 36개 레이어 모델은 forward마다 동일한 배열을 36번 계산한 셈이다. 이 PR은 `InterleavedMRoPE`를 `Attention`에서 모델로 옮기고, 확정된 `position_ids`로 `(cos, sin)`을 forward당 한 번 만든 뒤 `DecoderLayer::forward`를 거쳐 `Attention::forward`로 전달한다. `5946fa58`에서 `qwen2_vl.rs`가 받은 것과 같은 패턴이다. native batched decode 그룹은 이제 첫 번째 레이어가 아니라 모델 수준의 MRoPE를 읽는다. DeepStack 주입과 text-only fast path는 바뀌지 않는다.

출력은 구조상으로도 측정상으로도 바이트 단위로 동일하다. GB10에서 `qwen3-vl-4b-4bit`의 이미지 프롬프트 decode는 중앙값 67.27에서 74.51 tok/s로 약 10% 올랐다. 또한 `docs/benchmark_results/model_tests_m5max.md`의 "standing optimization target" 문구를 #1686의 결과로 교체한다.

## 1. 문제 정의

#1686은 컨텍스트 길이에 따른 Qwen VL decode 속도 저하를 추적했다. 앞선 커밋(`5946fa58`)은 fused SDPA 앞의 `repeat_kv` 제거, 전부 0인 decode 마스크 생략, `qwen2_vl`에 한정한 MRoPE hoist를 처리했다. 남은 코드 항목은 `qwen3_vl`과 `qwen3_vl_moe`가 `Attention`마다 `InterleavedMRoPE`를 들고 레이어마다 `mrope.forward(position_ids)`를 호출한다는 점이었다. 테이블은 position id와 레이어와 무관한 rope 설정에만 의존하므로, forward당 첫 호출 이후의 호출은 모두 불필요한 연산이자 그래프 노드였다.

범위: 이미지 프롬프트와 이미지 prefill 이후의 decode(MRoPE 상태 유지)만 이 경로를 탄다. text-only 실행은 plain RoPE를 쓰는 `forward_text_only_hidden`을 탄다.

## 2. 변경 요약

| 파일 | 변경 |
|---|---|
| `src/models/qwen3_vl.rs` | `Attention`에서 `mrope` 제거, `Qwen3VLModel`에 `mrope: InterleavedMRoPE` 추가(`config.head_dim()`, `rope_theta`, `mrope_section()`로 생성). `Attention::forward`와 `DecoderLayer::forward`는 `position_ids` 대신 `cos, sin`을 받는다. forward는 시퀀스의 MRoPE 항목이 확정된 뒤 쌍을 한 번 만든다. native batched decode는 `layers.first().attn.mrope` 대신 `self.mrope`를 쓴다. |
| `src/models/qwen3_vl_moe.rs` | `Qwen3VLMoeModel`에 같은 변경. |
| `docs/benchmark_results/model_tests_m5max.md` | "standing optimization target" 문단을 해결 결과, `5946fa58`의 M5 Max 길이별 곡선, 그리고 forward당 MRoPE 공로를 `qwen2_vl`로 한정하고 `qwen3_vl`, `qwen3_vl_moe`는 이 PR 몫으로 밝히는 문구로 교체. |

3개 파일, +61 / -41. 새 테스트 없음.

## 3. 기술적 선택과 그 이유

- **MRoPE는 모델이 소유하고 테이블은 인자로 전달.** `qwen2_vl.rs`, mlx-vlm과 같은 구조다. 모델 내부에 position id 키로 테이블을 캐시하는 대안은 가변 상태와 무효화 규칙을 추가할 뿐, forward 시작에서 계산한 값보다 나을 게 없다.
- **`position_ids` 확정 이후에 생성.** `forward_with_sequence_id`가 여전히 해당 행의 MRoPE 항목을 먼저 고르고, 테이블은 그 결과로 계산하므로 시퀀스별 상태 의미(mlx-vlm PR #1095)는 그대로다.
- **레이어별 필드 제거로 잠재적 함정도 사라진다.** batched decode 경로는 `layers.first()`를 거쳐야 했고 레이어가 0개인 경우를 위한 `expect`가 있었다. 모델 필드를 읽으면 둘 다 없어진다.
- **의도적으로 새 테스트를 추가하지 않음.** 동일한 배열을 계산하는 위치만 옮기는 변경이라 되돌려도 관측 가능한 출력이 달라지지 않아 테스트가 둘을 구별할 수 없다. 근거는 바이트 단위로 동일한 trace 비교다. 기존 native batched decode 테스트가 모델 수준 테이블을 읽는 MRoPE scatter 경로를 다룬다.

## 4. 검증

모두 GB10(sm_121, CUDA 13, release, `--features cuda`), base `163fcffe` 기준.

- **동등성**(greedy `generate -n 64 --temp 0`과 `logit_trace` top-8 logit, `scripts/compare_logit_traces.py`와 max-abs-diff 스크립트로 비교): `qwen3-vl-4b-4bit`, `qwen3-vl-30b-a3b-4bit`(qwen3_vl_moe) 모두 텍스트/이미지 출력이 동일하고, 텍스트 256 위치와 이미지 128 위치에서 max abs diff 0.0, top-1 불일치 0건.
- **decode 속도**(`qwen3-vl-4b-4bit`, before/after 교차 실행, 중앙값): 텍스트 프롬프트 64는 81.90 대 80.62, 텍스트 2048은 74.17 대 72.55, 이미지 프롬프트 80(6회)은 67.27 대 74.51. 텍스트 행은 건드리지 않은 코드를 실행하므로 격차는 호스트 노이즈다(다른 빌드가 동시에 실행 중이었음). 이미지 6쌍 모두 after가 앞섰다.
- `cargo test --profile test-fast --features cuda --lib models::qwen3_vl`: 22개 통과. clippy `-D warnings`, fmt, 저장소 검사 스크립트 통과.
- **이전 #1686 변경**(2048 토큰 컨텍스트 뒤 width-1 decode, 세 arm: pre `bc627ed7`, fix `5946fa58`, head = 이 PR; pre와 fix arm은 임시 `MLXCEL_TRACE_START_TOKEN` 패치 필요): `qwen2.5-vl-3b-4bit`, `qwen3-vl-4b-4bit` 모두 확정된 위치(gap >= 2)에서 top-1 불일치 없음. `qwen3-vl-4b-4bit`의 0.125 차이(logit 약 22 부근의 bf16 1 ulp)는 `5946fa58`에서 왔고 fix 대 head는 0.0이다. `qwen2.5-vl-3b-4bit`의 head 대비 0.27은 중간에 들어온 무관한 커밋 때문이다.

## 5. 남은 항목과 위험

- **Metal 미실행.** `qwen2.5-vl-3b-4bit`의 64/2048 프롬프트 토큰 M5 Max 프로파일은 #3546으로 넘겼다. 문서의 M5 Max 곡선은 `5946fa58`에서 인용한 것이며 재측정하지 않았다.
- **속도 향상은 CUDA에서만 측정.** Metal의 lazy 그래프가 반복된 테이블 생성 일부를 융합하거나 중복 제거할 수 있어 이득이 더 작을 수 있다. 미검증.
- **text-only 수치는 근거가 아니다.** 건전성 확인용이며 각 arm 안에서 하향 drift가 있었다.
- 36회 반복 생성은 이미지 워크로드에서만 발생했으므로 체감 효과는 VLM 이미지 프롬프트와 그 decode에 한정된다.

## 6. 학습 포인트

- forward 입력과 레이어와 무관한 설정으로 계산되는 값은 모델 수준에 두어야 한다. 호출 하나하나는 저렴해서 레이어별 소유가 눈에 잘 띄지 않는다.
- 동일한 연산의 단순 이동이라면, 되돌려도 실패하지 않는 단위 테스트보다 바이트 단위로 같은 logit trace가 더 강한 근거다.
- 건드리지 않은 코드를 실행하는 벤치마크 행은 노이즈 추정치로 쓸 수 있다. arm을 교차하고 일부 실행의 순서를 뒤집으면 drift와 효과를 분리할 수 있다.
