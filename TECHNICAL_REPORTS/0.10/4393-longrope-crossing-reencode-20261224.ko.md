# 기술 보고서: PR #4393 - LongRoPE 경계에서 시퀀스 재인코딩

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4381을 닫음)
**언어**: Rust, 문서
**위험도**: 중간 (모든 decode 루프와 서버 tick을 바꾸지만, LongRoPE 테이블을 전환하는 모델에만 적용됨)

## 요약

Phi-3.5에서 위치 4096을 넘는 decode는 구두점과 반복으로 무너졌다. 새 토큰은 긴 LongRoPE 테이블을 쓰는데 cache의 key는 짧은 테이블로 회전된 채 남아 있었기 때문이다. 이제 KV에 4096개 위치가 차면 상태를 비우고 같은 토큰을 긴 테이블로 다시 prefill한다. CLI와 서버 모두 경계를 넘어도 텍스트가 정상으로 이어지며, Phi-3.5 mini에서 약 0.7초 동안 한 번 멈춘다. full-model drafter도 자체 prefill에서 두 테이블을 섞고 있었다. 이를 고치자 Phi-3.5 MoE를 target으로 한 긴 프롬프트의 채택률이 약 0.005에서 0.53~0.67로 올랐다.

## 1. 문제 정의

이 모델은 시퀀스마다 테이블 하나를 쓰도록 학습되었다. 4096개 위치까지는 짧은 테이블, 그보다 길면 긴 테이블이다. cache의 key는 기록될 때의 회전을 그대로 유지하므로, 경계를 넘은 decode는 긴 테이블의 query를 짧은 테이블의 key와 비교하게 된다. 이와 별개로 `FullModelDrafter`는 전체 길이를 announce하지 않고 context를 나누어 넣었다. 그래서 긴 context의 앞쪽 chunk가 짧은 테이블을 썼다.

## 2. 측정 결과

GB10, `phi-3.5-mini-instruct-4bit`, 텍스트 8개, 정답 토큰을 넣어 가며 잰 토큰당 평균 negative log-likelihood(낮을수록 좋음).

| 위치 | 그대로 전환 (변경 전) | 재인코딩 | 짧은 테이블 유지 | cache의 key를 다시 회전 |
|---|---|---|---|---|
| 4096~4160 | 9.50 | 1.75 | 1.64 | 2.20 |
| 4352~5120 | 9.75 | 1.83 | 4.04 | 1.99 |
| 8192~12288 | 10.29 | 1.55 | 10.14 | 1.57 |

4040~4092토큰 프롬프트 10개는 변경 전에 모두 무너졌고, 변경 후에는 모두 정상이다. 대조군인 3000토큰 프롬프트의 출력은 바이트 단위로 같다.

## 3. 기술적 결정

| 선택지 | 평가 |
|---|---|
| 짧은 테이블 유지 | 기각: 약 250개 위치까지는 좋지만 그 뒤 Phi-3.5 mini와 MoE에서 무너진다 |
| cache의 key를 다시 회전 | 기각: prefill은 필요 없지만 value가 짧은 테이블로 계산된 것이라 경계 직후 품질이 떨어진다 |
| 프롬프트 길이와 `max_tokens`의 합으로 테이블 선택 | 측정 없이 기각: 한도만 크고 실제로는 짧은 답변의 출력까지 바뀐다 |
| **채택: 경계에서 한 번 재인코딩** | 긴 테이블로 처음부터 prefill한 결과와 같다. 경계를 넘는 시퀀스마다 4096토큰 prefill 한 번의 비용이 든다 |

어느 테이블을 쓰는지는 시퀀스 길이만으로 정해진다. 따라서 어떤 경로도 cache에 든 테이블을 따로 기억할 필요가 없고, 경계를 넘은 답변을 prompt cache에 저장해 다시 쓸 수 있다.

## 4. 구현

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-core/src/engine/rope_reencode.rs` | 규칙을 담은 모듈: 재인코딩이 필요한 시점, 그 전에 넣을 수 있는 토큰 수, 상태 비우기 |
| `src/lib/mlxcel-core/src/engine/direct*.rs`, `speculative*.rs` | pipeline은 경계에서 비우고 verify block은 경계에서 멈춘 뒤 시퀀스를 다시 prefill |
| `src/server/batch/scheduler/rope_reencode.rs` | 다른 행이 decode하는 동안 tick마다 prefill chunk 하나씩 실행. 필요한 block은 paged 예산에서 예약 |
| `src/server/batch/scheduler/prompt_cache.rs`, `prefill.rs` | 경계를 넘은 답변은 긴 테이블 태그로 저장. 두 테이블이 필요한 padded 묶음은 행마다 따로 prefill |
| `src/lib/mlxcel-core/src/speculative/full_model_drafter.rs` | context 전체 길이를 announce하고, 짧은 테이블 범위를 넘으면 context를 다시 입력 |
| `src/models/`, `src/vision/` | Phi-3, PhiMoE, Phi VLM wrapper 3종에 `rope_table_threshold` 추가 |

## 5. 검증

- 수정을 끄면 엔진과 스케줄러 테스트 9개, drafter 테스트 2개가 실패한다. 켜면 모두 통과한다.
- 실제 체크포인트: Phi-3.5 mini(CLI, paged와 dense KV 서버, prompt lookup, batch, 5턴 대화), Phi-3.5 MoE, 이미지를 넣은 Phi-3.5 Vision과 Phi-4 multimodal.
- 체크포인트를 필수로 지정한 CUDA 게이트: 21973개 통과, 20개 실패. 17개는 이 호스트에 없는 체크포인트가 필요하고, DSpark 테스트 2개는 `MLXCEL_SDPA_DETERMINISTIC=1`을 켜면 통과한다. `q4_attention_tests`의 비트 일치 테스트 1개는 변경 없는 main에서도 똑같이 실패한다.
- main을 마지막으로 머지한 뒤에는 관련 모듈만 다시 실행해 통과를 확인했다. 전체 게이트와 실제 체크포인트 실행은 반복하지 않았다.

## 6. 한계와 후속 작업

- 서버에서는 0.75~0.84초 멈추고, 두 행이 함께 넘으면 1.2초 멈춘다. 경계를 넘지 않는 행은 tick마다 chunk 하나만큼만 기다린다.
- 멀티모달 행은 한 번에 재인코딩하므로 그동안 다른 행이 prefill 전체를 기다린다.
- 2048토큰 창에서 `--context-shift`를 켜면 이 변경과 무관하게 경계 전부터 텍스트가 나빠진다. 그래서 이 경우의 품질은 확인하지 못했다.
- Phi4 SigLIP은 실제 체크포인트로 실행하지 않았다. Metal과 ROCm에서도 실행하지 않았다.
