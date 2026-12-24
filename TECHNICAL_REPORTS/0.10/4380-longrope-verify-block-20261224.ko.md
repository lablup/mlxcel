# 기술 보고서: PR #4380 - LongRoPE 경계를 넘는 verify block의 회전 테이블 분리

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4371을 닫음)
**언어**: Rust, 문서
**위험도**: 낮음 (경계를 넘는 speculative verify block에서만 동작이 바뀜)

## 요약

Phi-3.5와 PhiMoE는 위치 4096 미만에는 짧은 LongRoPE 테이블을, 그 이후에는 긴 테이블을 쓴다. 그런데 위치 4096을 넘는 speculative verify block은 모든 행에 긴 테이블을 썼다. 그래서 앞쪽 행의 logit이 틀렸고 `--prompt-lookup` 텍스트가 일반 decode와 달라졌다. 이제 block을 경계에서 나누어 계산한다. CUDA에서 `MLXCEL_SDPA_DETERMINISTIC=1`을 켜면 Phi-3.5 mini와 Phi-3.5 Vision의 block이 단일 토큰 decode와 바이트 단위로 같다.

## 1. 문제 정의

`SuRope::table_for`는 forward마다 마지막 위치를 기준으로 테이블 하나를 고른다. 프롬프트 전체가 같은 테이블을 써야 하는 prefill에서는 이 방식이 맞다. 그러나 verify block은 여러 decode 스텝을 한 번에 계산하는 것이고, 각 스텝은 자기 위치에 맞는 테이블을 골라야 한다. 채택된 행이 긴 테이블로 만든 key를 cache에 남기는 문제도 있었다.

## 2. 측정 결과

GB10, 4092토큰 프롬프트, 폭 8, 위치 4096 미만의 4개 행, 스위치 켬.

| 체크포인트 | 변경 전: logit 최대 차이, KL, 1순위 토큰이 바뀐 행 | 변경 후 |
|---|---|---|
| `phi-3.5-mini-instruct-4bit` | 12.1, 1.69, 4개 중 3개 | 0, 0, 없음 |
| `phi-3.5-vision-instruct-4bit` (텍스트만) | 6.7, 1.00, 4개 중 2개 | 0, 0, 없음 |
| `phi-3.5-moe-instruct-4bit` | 8.3, 2.68, 4개 중 4개 | 0.10, 0.0003, 없음 |

대조군인 3000토큰 프롬프트의 결과는 변경 전후가 같다. Phi-3.5 mini에서 4040~4092토큰 프롬프트 10개로 `--prompt-lookup` 텍스트를 일반 텍스트와 비교하면, 변경 전에는 8개가 달랐고 변경 후에는 모두 같다.

## 3. 기술적 결정

| 선택지 | 평가 |
|---|---|
| 여러 토큰을 처리하는 모든 forward에서 행마다 테이블 선택 | 기각: 경계보다 긴 프롬프트는 처음부터 끝까지 긴 테이블을 써야 한다 |
| 모델마다 따로 분할 | 기각: 같은 규칙을 Phi-3와 PhiMoE가 각각 갖게 된다 |
| projection은 한 번만 하고 회전만 두 번 | 기각: 4-bit용 fused launcher는 projection과 회전을 한 번에 처리하며, decode도 이 launcher를 쓴다 |
| **채택: `SuRope`의 공용 함수가 경계 양쪽에서 projection과 회전을 한 번씩 실행** | speculative append scope 안이고 prefill 길이가 announce되지 않았을 때만 나눈다 |

## 4. 구현

| 파일 | 변경 |
|---|---|
| `src/models/phi3.rs` | `SuRope::qkv_per_table` 추가. fused와 composed Q/K/V 경로가 모두 이 함수를 거친다 |
| `src/models/phimoe.rs` | projection과 회전을 `rotated_qkv`로 옮기고 공용 함수를 통해 호출 |
| `src/models/longrope_verify_block_tests.rs` | 작은 Phi-3와 PhiMoE(float, 4-bit)에서 block의 logit과 cache의 key를 단일 스텝과 비교 |
| `docs/` | 이 경우를 미지원으로 적은 설명을 측정 결과로 교체 |

## 5. 검증

- 분할을 끄면 경계를 넘는 테스트가 작은 모델 4개에서 모두 실패하고, 경계를 넘지 않는 테스트와 prefill 테스트는 통과한다. 분할을 켜면 모두 통과한다.
- `main` 머지 후 CUDA에서 Phi, dense verify block, prefill span, prompt lookup 테스트를 통과했다.
- fmt, main과 core crate의 clippy, 환경 변수 문서와 벤치마크 데이터 검사를 통과했다.

## 6. 한계와 후속 작업

- 경계를 넘는 프롬프트 10개 모두에서 일반 decode의 출력 자체가 위치 4096 부근부터 무너진다. transformers와 달리 mlxcel은 경계에서 시퀀스를 다시 인코딩하지 않는다. 이제 block은 이 출력과 같아졌을 뿐, 출력 자체를 고치지는 않는다.
- `FullModelDrafter`는 프롬프트 길이를 announce하지 않고 나누어 prefill한다. 그래서 LongRoPE 모델을 drafter로 쓰고 프롬프트가 4096토큰을 넘으면 여전히 두 테이블이 섞인다. 채택률이 낮아질 수 있지만 출력은 바뀌지 않는다.
- PhiMoE에는 expert layer의 block 폭에 따른 차이가 남아 있다.
- runtime LoRA adapter를 켠 상태로 경계를 넘는 경우는 테스트하지 않았다. Metal과 ROCm에서는 실행하지 않았다.
