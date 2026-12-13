# PR #3936: CUDA에서 Nemotron-H B=1 MTP burst를 기본으로 켬

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 열려 있음; #3929를 닫음; GB10 sm_121에서만 측정; `MLXCEL_SDPA_DETERMINISTIC=1` 없이 adaptive profiling window를 거친 서버에서 마지막 두 토큰이 달라지는 원인은 밝혀지지 않음)
**언어**: Rust, Markdown
**위험도**: 중간 (기본값이 바뀐다: CUDA에서 Nemotron-H drafter와 함께 띄운 서버가 classic decode 대신 speculative burst를 실행한다; 모든 호스트의 저장된 MTP hint가 한 번 무효화됨)

## 요약

PR #3924가 Mellum과 Nemotron-H MTP 블록 verify를 바이트 동일하면서 배치되도록 만든 뒤에도, GB10에서 기본 설정의 `mlxcel-server --model-draft`는 두 조합 모두 classic decode로 동작했다. 원인은 두 가지였다. `~/.cache/mlxcel/mtp-policy/`의 hint 저장소에 배치 verify 이전에 정해진 v3 `decline` 판정이 남아 있었고, 정적 게이트 `mtp_b1_default`는 Apple Silicon이 아닌 곳에서 batch 가능한 모든 대상을 거절하는데, 애매한 adaptive profile과 `MLXCEL_MTP_ADAPTIVE=0`이 모두 이 값으로 돌아간다. 이 PR은 hint 형식을 v3에서 v4로 올려 이전 판정을 모두 무시하고 조합마다 한 번 다시 profiling하게 하며, `mtp_b1_default`에 네 번째 입력 `verify_batches_weight_reads`를 추가한다. batch 가능한 대상이라도 검증된 verify plan이 dense projection과 LM head를 블록당 한 번만 읽으면 기본으로 켠다. 이 입력은 Nemotron-H(와 Nano Omni VLM wrapper)에만 `true`를 돌려주는 family match가 답하므로, 같은 plan을 증명하는 Mellum은 계속 거절된다. GB10 서버 경유로 Nemotron 3.5 Super NVFP4 팩 블록 4를 강제로 켰을 때 classic decode 대비 코드 프롬프트에서 1.74~1.78배, 산문 프롬프트에서 1.56~1.67배였고, 빈 저장소에서 adaptive policy는 enable로 정착한다(추정치 1.71~1.75, 하한 1.5). Mellum 블록 2는 classic과 호스트 노이즈 범위 안이었고 정적 decline으로 정착한다. `MLXCEL_SDPA_DETERMINISTIC=1`에서는 chat과 completion 경로 모두 classic 서버와 바이트 단위로 같은 출력을 낸다.

---

## 1. 문제 정의

### 1.1 배경

PR #3924(#3912)는 `gemv_rows` 커널을 추가해 Mellum과 Nemotron-H verify forward가 classic decode와 바이트 동일성을 유지하면서 dense projection, router gate 곱, LM head를 배치하도록 했다. 그 뒤 B = 1 `speculative_bench`에서 Nemotron 3.5 Super 블록 4는 `Write a quicksort in Python.`에서 classic의 1.64~1.71배, 기본 프롬프트에서 1.30~1.39배였고, Mellum 2.1 12B 블록 2는 classic과 같은 수준이었다. #3924 리포트는 두 가지 후속 작업을 남겼다. `mlxcel-server --model-draft`를 다시 돌릴 것, 그리고 서버의 `MLXCEL_ENABLE_MTP_B1` 기본값을 다시 측정할 것. 이 호스트에서 서버는 이 변수를 설정하지 않으면 B = 1 burst를 거절했다(#3878 기록). 이슈 #3929는 그 측정과, 데이터가 뒷받침하는 게이트 변경(family 단위 또는 하드웨어 단위)을 요구했다.

### 1.2 기존 문제점

- **오래된 저장 판정.** adaptive policy(#333)는 (target, drafter, hardware, block size) 조합마다 enable/decline 판정 하나를 저장한다. 이 호스트에는 배치 verify 이전에 정해진 두 조합의 v3 hint가 `decline`으로 남아 있었고, 기본 실행은 profiling 없이 그 값을 읽었다.
- **batch 가능한 대상에 CUDA 경로가 없는 정적 게이트.** `mtp_b1_default`는 batch 불가능한 대상에는 `true`를, batch 가능한 대상에는 `wide_quantized_projections()`를 돌려준다. 이 값은 Apple GPU 15세대 이상에서만 참이고 CUDA에서는 항상 거짓이다. Mellum과 Nemotron-H 모두 `supports_batching() == true`이므로 GB10의 정적 답은 둘 다 decline이었다.
- **정적 게이트는 보이는 것보다 많이 결정한다.** `MLXCEL_MTP_ADAPTIVE=0`에서는 결정 전체이고, profiling window가 애매한 구간에 들어가면 `MtpPolicy`가 돌아가는 값이다. Nemotron 추정치는 enable 하한 1.5를 약 0.2 차이로만 넘으므로, 수락률이 낮은 workload에서는 애매한 구간으로 내려가 정적 decline을 만날 수 있다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|-------------|
| 기본 경로에서 burst가 classic decode와 다른 텍스트를 냄 | 높음 | `MLXCEL_SDPA_DETERMINISTIC=1`에서는 낮음(측정한 모든 arm에서 바이트 동일); 이 스위치 없이 adaptive profiling window를 거친 서버는 Nemotron 코드 프롬프트의 255, 256번째 위치에서 classic과 다르며 원인은 밝혀지지 않음(2.4 참고) |
| `MLXCEL_GEMV_ROWS=0`만으로는 burst가 멈추지 않음 | 중간 | 중간(저장된 adaptive `enable`은 plan 정보가 없어 그대로 재사용되므로 burst가 더 느린 행별 plan으로 실행됨; 이 호스트의 저장소에는 이제 Nemotron의 v4 `enable`이 있음; 확실한 끄기 스위치는 `MLXCEL_ENABLE_MTP_B1=0`) |
| 더 낮은 plan 단계(`ROW_ROUTER`, `ROW_ROPE`)를 제공하는 호스트가 측정 없이 기본으로 켜짐 | 중간 | 낮음~중간(두 단계 모두 `batches_weight_reads()`가 참; GB10에서는 `BATCHED`만 제공되고 측정됨; 다른 CUDA 장치는 돌리지 않음) |
| Nemotron-H Nano Omni VLM wrapper가 측정 없이 기본으로 켜짐 | 중간 | 중간(family match에 포함됨; 측정한 것은 Nemotron 3.5 Super 텍스트 팩뿐) |
| 업그레이드 후 모든 호스트의 모든 조합이 한 번 다시 profiling함 | 낮음 | 확실(버전 증가는 전역이며 Apple 호스트도 포함; profiling window는 요청 몇 개 분량) |
| burst chat turn이 decode가 쓴 snapshot을 저장함(#3934) | 중간 | 이전보다 높음(drafter가 설정되면 Nemotron-H에서 burst가 기본으로 실행됨) |

---

## 2. 기술 리뷰

### 2.1 기본 실행이 거절된 이유

| 원인 | 근거 | 이 PR의 수정 |
|---|---|---|
| #3924 이전의 v3 `decline` hint | 호스트 저장소에 두 조합 모두 남아 있었고, 기본 실행은 `MLXCEL_ENABLE_MTP_B1=1` 없이는 classic decode로 동작 | `HINT_VERSION` 3에서 4로: `PolicyStore::load`는 이미 버전 불일치에서 `None`을 돌려주므로(기존 `load_returns_none_on_version_mismatch`가 다룸) v3 파일이 다시 profiling을 일으킴 |
| 정적 게이트가 CUDA에서 batch 가능한 대상을 거절 | Apple Silicon 밖에서 `wide_quantized_projections()`가 거짓 | `mtp_b1_default(env, batching, wide, verify_batches_weight_reads)`가 batch 가능한 대상에 `wide || verify_batches_weight_reads`를 돌려줌 |

빈 저장소에서 adaptive policy는 다음과 같이 정착하며, 모든 round에서 같다.

| 조합 | round당 수락 | classic step | 추정치 | 구간 | 판정 |
|---|---|---|---|---|---|
| Nemotron 3.5 Super NVFP4, 블록 4 | 2.12 | 78.2~79.3 ms | 1.71, 1.73, 1.75 | Enable | enable |
| Mellum 2.1 12B, 블록 2 | 0.70 | 23.9~25.7 ms | 1.18, 1.20, 1.20 | Ambiguous | decline(정적 기본값) |

따라서 이 호스트의 Nemotron은 v4 증가만으로 해결된다. 정적 기본값 변경은 버전 증가가 다루지 못하는 경우, 즉 `MLXCEL_MTP_ADAPTIVE=0`과 추정치가 애매한 구간에 떨어지는 Nemotron workload를 다룬다.

### 2.2 family별 입력을 계산하는 방식

- `BlockVerifyPlan::batches_weight_reads()`는 `projections && head`다. `BATCHED`, `ROW_ROUTER`, `ROW_ROPE`에서 참이고 `ROW_PROJECTIONS`, `ROWS`에서 거짓이다(`proven_plan_reports_whether_the_block_batches_weight_reads`가 고정).
- `BlockVerifyWidths::proven_plan(width)`는 블록 verify가 켜져 있고(`MLXCEL_MTP_VERIFY_BLOCK`이 꺼져 있지 않음) 해당 폭의 판정이 `Proven`일 때만 제공 중인 plan을 돌려준다. 그 외에는 `None`이며 decode-step chain이 실행된다는 뜻이다.
- `NemotronHModel::mtp_verify_batches_weight_reads(block)`가 둘을 합친다. `speculative_burst::mtp_verify_batches_weight_reads(model, block)`는 `LoadedModel::NemotronH`와 `NemotronHNanoOmniVLM`에서 이를 호출하고, Mellum을 포함한 다른 모든 family에는 `false`를 돌려준다.
- 읽는 곳은 두 군데다. `BatchScheduler::with_mtp_policy`는 attach 시점에 `mtp_capable_target`이 제공 폭에서 exactness gate를 돌린 직후 한 번 읽어 `MtpPolicy::with_verify_batches_weight_reads`에 넘기고, `adaptive_disabled` snapshot의 `mtp_enabled`에도 쓴다. `BatchScheduler::mtp_b1_should_run`은 adaptive policy가 붙어 있지 않을 때(`MLXCEL_MTP_ADAPTIVE=0`) 요청마다 읽으며, cell 조회라 토큰당 비용은 없다.
- 입력이 제공 중인 plan을 따르므로 `MLXCEL_GEMV_ROWS=0`(게이트가 `ROW_PROJECTIONS`로 내려감)이나 `MLXCEL_MTP_VERIFY_BLOCK=0`(plan 없음)이면 정적 기본값은 다시 거절한다. 서버에서 확인했다. `MLXCEL_MTP_ADAPTIVE=0 MLXCEL_GEMV_ROWS=0`에서 endpoint는 `mtp_enabled: false`를 보고하고 두 프롬프트 모두 12.0, 12.6 tok/s로 classic decode한다. 이것은 정적 기본값에만 해당한다. 저장된 adaptive `enable`은 두 스위치 아래에서도 재사용된다.

### 2.3 성능

측정 방법(기록 기준): GB10, mlxcel `85a9a7f0e`(#3924 이후 main, 이 PR 변경 이전), `test-fast --features cuda`, arm마다 별도 `MLXCEL_CACHE_DIR`를 쓰는 독립 `mlxcel-server`, arm은 `classic`, `on`(`MLXCEL_ENABLE_MTP_B1=1`), `off`(drafter 로드, `=0`), `adaptive`(profiling 요청 네 개 먼저) 그리고 `null`(두 번째 classic 서버), round마다 순서 회전, 3 round, 256 토큰, temperature 0, 기본 attention, tok/s는 서버의 `predicted_per_second`. drafter가 처리한 행은 모두 `draft_n`을 보고한다. 이 sweep은 새 기본값이 선택하는 강제 arm과 adaptive arm을 측정한 것이고, 패치된 기본값 자체는 한 round로 검증했다(아래).

Nemotron 3.5 Super NVFP4, 블록 4, round별 tok/s:

| Arm | 코드 | 산문 |
|---|---|---|
| Classic | 12.9, -, 12.8 | 13.1, -, 13.0 |
| Classic 재실행(null arm) | 12.4, 12.3, 12.5 | 13.1, 12.3, 12.6 |
| Drafter, 스위치 `0` | 12.4, 12.7, 11.9 | 11.2, 13.1, 12.1 |
| Drafter, 스위치 `1` | 22.3, 21.9, 22.0 | 20.8, 19.2, 21.4 |
| Drafter, adaptive | 20.9, 21.4, 21.6 | 20.8, 19.8, 20.6 |

round별 classic 서버 평균 대비 강제 burst는 코드 1.74~1.78배, 산문 1.56~1.67배이고, adaptive는 코드 1.65~1.74배, 산문 1.59~1.61배다. round 2의 classic 서버는 다른 작업의 메모리 압박으로 warmup 중 종료되었고, null arm이 그 round를 대신한다. round 1과 3에서 두 classic 서버의 차이는 최대 0.5 tok/s이고, null arm 자체의 round 간 편차는 최대 0.8 tok/s다. 수락률은 코드 76~77퍼센트, 산문 69~71퍼센트.

Mellum 2.1 12B, 블록 2:

| Arm | 코드 | 산문 |
|---|---|---|
| Classic | 34.5, 41.2, 37.2 | 37.7, 42.2, 38.4 |
| Classic 재실행(null arm) | 42.6, 39.2, 40.3 | 43.3, 40.2, 41.8 |
| Drafter, 스위치 `0` | 41.7, 41.0, 41.6 | 42.4, 41.3, 41.0 |
| Drafter, 스위치 `1` | 45.0, 44.8, 42.0 | 43.9, 43.6, 40.3 |
| Drafter, adaptive(거절) | 42.1, 37.0, 41.2 | 43.4, 38.0, 41.9 |

강제 burst는 스위치 off arm보다 여섯 쌍 중 다섯에서 1~10퍼센트 앞서고 한 번 2퍼센트 뒤지지만, 두 classic 서버는 한 round 안에서 최대 8.1 tok/s 차이가 난다. 호스트 노이즈와 구분되지 않으며, 이것이 Mellum이 family match에서 빠진 이유다.

변경 후, 한 round, 환경 변수 override 없음, 실제 hint 저장소에 v3 판정 두 개가 남은 상태: Nemotron은 v3 hint를 무시하고 profiling한 뒤(`profiling`, 이어서 `settled` / `enable`, 추정치 1.72) v4 hint를 썼다. 코드와 산문은 20.8, 20.4 tok/s였고, 재시작은 profiling 없이 저장된 `enable`을 읽었다(21.3, 20.1). `MLXCEL_MTP_ADAPTIVE=0`에서는 endpoint가 `adaptive_disabled`와 `mtp_enabled: true`를 보고했고(이전에는 `false`) burst가 21.5, 21.1 tok/s로 실행되었다. Mellum은 profiling 후 decline으로 정착했고 정적 기본값은 `false`로 유지된다. 이 호스트의 mtp-policy 저장소에는 이제 v4 hint가 있다.

### 2.4 출력 동일성

- `MLXCEL_SDPA_DETERMINISTIC=1`에서: classic, 강제 on, 정착 후 adaptive, 두 번째 classic 서버가 `/v1/chat/completions`와 `/v1/completions`, 두 프롬프트, 256 토큰, 두 조합 모두에서 바이트 단위로 같은 텍스트를 낸다. drafter가 처리한 arm은 `draft_n`을 보고한다(Nemotron: 코드 231개 중 179개, 산문 265개 중 167개 수락). Mellum adaptive 서버는 decline으로 정착했으므로 그 행은 classic끼리 비교한 것이다. 변경 후 기본 실행(저장된 `enable` 복원)도 두 경로 모두에서 classic과 바이트 동일했다.
- 스위치 없이: Mellum 응답은 throughput sweep의 15개 서버 전체에서 두 프롬프트 모두 바이트 동일하다. Nemotron 산문은 context가 256 토큰을 넘고 두 classic 서버부터 서로 다르므로(#2128) 동일성을 판정할 수 없다. Nemotron 코드에서는 classic, null, `0`, `1` 서버가 모두 일치하지만 adaptive 서버 세 개는 마지막 두 토큰에서 다르다. 이 차이는 프로세스가 adaptive profiling window를 거쳤는지를 따라간다. 저장된 판정을 읽은 재시작, `MLXCEL_MTP_ADAPTIVE=0` 서버, 같은 warmup과 profiling 프롬프트를 재생한 classic 서버는 모두 classic 텍스트를 낸다. 원인은 밝혀지지 않았다. 각 조합의 첫 기본 실행은 그 window를 거치므로, 빈 저장소에서는 이 현상이 이제 기본 경로에 있다.

### 2.5 호환성 및 의존성

- **동작 변경**: CUDA에서 `--model-draft`를 쓰는 Nemotron-H 대상은 이제 기본으로 B = 1 burst를 실행한다(adaptive enable, 또는 adaptive가 꺼져 있거나 애매할 때 정적 enable). Apple GPU 15세대 이상은 영향 없음(이미 켜짐). batch 불가능한 대상도 영향 없음(이미 켜짐). CUDA의 Mellum과 다른 batch 가능한 family는 계속 거절. Nemotron-H 대상의 Apple 13세대도 증명된 plan을 따르겠지만 돌려 보지 않았다.
- **Hint 저장소**: v4 형식. 모든 호스트의 v3 hint는 한 번 무시되고 해당 조합은 다시 profiling한다.
- **API**: `GET /v1/internal/mtp-policy`는 plan이 증명된 Nemotron-H에 대해 `adaptive_disabled`에서 `mtp_enabled: true`를 보고한다(`docs/mtp-policy-api.md`).
- **스위치**: `MLXCEL_ENABLE_MTP_B1=0`은 항상 끔, `=1`은 항상 켬(Mellum opt-in). `MLXCEL_GEMV_ROWS=0`과 `MLXCEL_MTP_VERIFY_BLOCK=0`은 정적 예외만 제거한다.
- **새 의존성**: 없음.
- **돌리지 않은 것**: Metal, sm_121 이외의 CUDA 장치, drafter를 쓴 streaming 경로, exactness probe가 256 토큰을 넘을 만큼 긴 프롬프트의 Mellum, Nemotron-H Nano Omni VLM.

### 2.6 코드 품질

- **테스트 커버리지**: `mtp_b1_default_follows_batched_verify_off_apple`(Apple 밖의 정적 결정: plan이 있으면 켬, 없으면 끔, env override가 양방향으로 우선, 새 입력은 기존에 켜진 경로를 끄지 않음); `ambiguous_profile_enables_with_batched_verify_off_apple`(측정된 애매한 profile이 플래그가 있으면 enable, 없으면 decline으로 정착); `proven_plan_reports_whether_the_block_batches_weight_reads`(단계 매핑, 미증명 폭과 거절된 폭, 나중에 더 좁은 plan이 증명되면 속성이 사라짐). 테스트의 기존 `mtp_b1_default` 호출은 `false`를 추가로 받는다. v3 거부는 기존 버전 불일치 테스트에 의존하며, v3 전용 테스트는 없다.
- **오케스트레이터 gate**: b53fe0dc2에서 통과 (main 병합 head, GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` 경고 없음, 필터 mtp_policy 66, speculative_burst 76, mtp_block_verify 9, nemotron_h 118, mellum 34, mtp_b1 4, scheduler_burst_snapshot_tests 7, speculative_exactness 28 통과 (합계 342), 0 실패, 8 무시, contract 검사와 `cargo fmt --check` 통과
- **기술 부채**: 속성은 plan에서 계산하지만 대상 자격은 하드코딩된 family match다. family를 추가하려면 `mtp_verify_batches_weight_reads`를 수정해야 하며, Mellum을 뺀 이유는 doc comment에 기록되어 있다.

---

## 3. 기술적 선택과 그 이유

### 3.1 제공 중인 plan을 기준으로 하는 family별 게이트

**맥락:** 이슈는 family 단위 또는 하드웨어 단위 변경을 제시했다. 하드웨어 구분(`wide_quantized_projections`)은 이미 있고 CUDA에서는 의미가 없다.

**검토한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| hint 버전만 올림 | 이 호스트의 Nemotron 기본 실행이 해결됨 | `MLXCEL_MTP_ADAPTIVE=0`과 애매한 Nemotron profile은 1.56~1.78배로 측정된 조합을 여전히 거절 |
| 하드웨어 단위: CUDA에서 batch 가능한 대상을 켬 | 조건 하나 | Mellum이 측정 가능한 이득 없이 켜지고, CUDA의 다른 batch 가능한 family도 측정 없이 켜짐 |
| **선택: v4 증가와 증명된 plan을 읽는 family별 입력** | 측정이 뒷받침하는 곳에서만 켜고 plan과 함께 꺼짐 | 관리할 family allowlist; 낮은 plan 단계와 VLM wrapper는 측정 없이 이를 물려받음 |

**이유:** 이득은 verify가 각 dense weight를 블록당 한 번 읽는 데서 나오므로, 입력은 모델 이름만이 아니라 plan에 바로 그 성질을 묻는다. Mellum은 같은 plan을 증명하지만 블록 2에서 이기지 못하므로 family match가 Mellum을 제외한다.

**트레이드오프:** plan 확인은 allowlist를 좁히지만, plan을 증명한 모든 호스트에서 이득을 보장하지는 않는다.

### 3.2 Nemotron-H만이 아니라 모든 v3 hint를 무효화

**맥락:** 오래된 것으로 알려진 판정은 CUDA의 Nemotron-H뿐이었다.

**이유:** hint에는 plan이나 코드 시기 정보가 없으므로 판정을 폐기할 기존 수단은 버전 증가뿐이고, 그 load 경로는 이미 테스트되어 있다. 비용은 모든 호스트에서 조합마다 profiling window 한 번이다.

**트레이드오프:** hint는 여전히 plan을 key로 쓰지 않으며, 그래서 저장된 `enable`이 `MLXCEL_GEMV_ROWS=0` 이후에도 남는다(8 참고).

### 3.3 exactness gate 이후 attach 시점에 입력 계산

**맥락:** `proven_plan`은 해당 폭에서 gate가 돌기 전까지 `None`이다.

**이유:** `with_mtp_policy`는 이미 attach 시점에 `mtp_capable_target`을 돌리므로, 그 직후 입력을 읽어 policy에 저장한다. policy 없는 정적 경로는 같은 helper로 요청마다 읽는다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[이전]
B=1 결정, batch 가능한 대상:
  env MLXCEL_ENABLE_MTP_B1 설정 -> env
  adaptive: enable / decline 구간 -> 추정치; 애매함 -> 정적
  정적 = wide_quantized_projections (CUDA에서 false) -> decline
  저장된 v3 판정을 재시작 시 재사용

[이후]
  env MLXCEL_ENABLE_MTP_B1 설정 -> env (변경 없음)
  adaptive: 같은 구간; v3 hint 무시, v4 기록
  정적 = wide_quantized_projections || verify_batches_weight_reads
         verify_batches_weight_reads = family가 Nemotron-H
                                       && proven_plan(block).batches_weight_reads()
```

### 4.2 주요 코드 변경

| 파일 | 변경 내용 |
|------|-----------|
| `src/server/batch/speculative_burst.rs` | `mtp_b1_default`와 `mtp_b1_burst_enabled`가 `verify_batches_weight_reads`를 받음; 새 `mtp_verify_batches_weight_reads(model, block)`; 측정값과 스위치 범위를 담은 doc comment |
| `src/server/batch/mtp_policy.rs` | `HINT_VERSION` 4; `verify_batches_weight_reads` 필드와 `with_verify_batches_weight_reads`; `static_default`가 이를 전달 |
| `src/server/batch/scheduler/config.rs` | attach 시점에 입력을 읽어 policy와 `adaptive_disabled` snapshot에 전달 |
| `src/server/batch/scheduler/prefill.rs` | 정적 경로에서 `mtp_b1_should_run`이 요청마다 입력을 읽음 |
| `src/models/mtp_block_verify.rs`, `nemotron_h_mtp_probe.rs` | `batches_weight_reads`, `proven_plan`, `NemotronHModel::mtp_verify_batches_weight_reads` |
| 테스트: `mtp_block_verify_tests.rs`, `mtp_policy_tests.rs`, `speculative_burst.rs` 테스트, `qwen4_moe_mtp_checkpoint_tests.rs` | 2.6의 새 테스트; 호출부 갱신 |
| `docs/environment-variables.md`, `docs/mtp-policy-api.md`, `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md` | v4 hint, Nemotron-H 기본값과 스위치 범위, "Server B = 1 default, issue #3929" 절 |

### 4.3 데이터 모델 변경

저장 hint의 `version` 필드가 3에서 4로 바뀜. 그 외 스키마는 같다.

---

## 5. 학습 포인트

### 5.1 저장된 판정은 그것을 만든 코드보다 오래 산다

**개념:** 캐시된 측정은 그것을 만든 코드 시기에만 유효하다.

**이 PR에서의 적용:** #3924의 이득은 그 이전의 v3 판정이 재사용되어 기본 실행에서 보이지 않았다. 기록의 측정 방법은 arm마다 별도 `MLXCEL_CACHE_DIR`를 주어 이를 피했고, 수정은 버전 증가로 이전 시기를 폐기한다. 반대 방향의 공백은 남아 있다. v4 `enable`은 자신을 만든 plan을 모른다.

### 5.2 fallback도 결정이다

**개념:** "adaptive가 꺼졌을 때만 적용되는" 정적 기본값은 모든 애매한 adaptive window도 결정한다.

**이 PR에서의 적용:** Nemotron 추정치는 enable 하한보다 0.2 높을 뿐이라, workload가 조금만 바뀌어도 정적 기본값이 결정하게 된다. PR은 정적 경로를 독립된 결정으로 다루고 따로 검증했다(`MLXCEL_MTP_ADAPTIVE=0`, `MLXCEL_GEMV_ROWS=0` 유무).

### 5.3 바이트 동일성은 조건과 함께 말해야 한다

**개념:** "바이트 동일" 주장은 해당 context 길이에서 attention 커널의 결정성에 달려 있다.

**이 PR에서의 적용:** 이 주장은 `MLXCEL_SDPA_DETERMINISTIC=1`에서 성립한다. 스위치 없이는 긴 Nemotron context에서 두 classic 서버부터 다르고, profiling을 거친 adaptive 서버는 짧은 context의 마지막 두 토큰에서 아직 찾지 못한 이유로 다르다.

---

## 6. 추가 학습 자료

### 핵심 용어
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| `mtp_b1_default` | B = 1 MTP 정적 결정 핵심 함수 | family별 입력이 추가됨 |
| `MtpPolicy` / hint 저장소 | adaptive profiling과 저장 판정(#333) | v4 형식; 애매한 window는 정적 기본값으로 돌아감 |
| `BlockVerifyPlan::batches_weight_reads` | plan 속성: projection과 LM head를 블록당 한 번 읽음 | 정적 기본값의 기준 |
| `MLXCEL_ENABLE_MTP_B1` | 양방향 수동 override | 확실한 끄기 스위치 |
| `MLXCEL_GEMV_ROWS`, `MLXCEL_MTP_VERIFY_BLOCK` | 배치 plan의 kill switch | 정적 예외를 제거하지만 저장된 enable은 제거하지 않음 |
| `MLXCEL_SDPA_DETERMINISTIC=1` | CUDA의 결정적 decode SDPA | 바이트 동일성 결과의 조건 |

### 관련 PR/이슈
- 이슈 #3929: 이 작업.
- 이슈 #3912, PR #3924: 이 기본값이 의존하는 `gemv_rows` 배치 verify.
- 이슈 #3878, PR #3911: 블록 verify, plan 단계, probe; 이전의 서버 decline 기록.
- 이슈 #333: adaptive MTP policy. 이슈 #736: 측정 기반 추정기. 이슈 #165, #1217: 하드웨어별 정적 게이트.
- 이슈 #1201: MTP 바이트 동일성 계약. 이슈 #2128: 긴 context decode SDPA 비결정성.
- 이슈 #3934: burst chat turn이 decode가 쓴 snapshot을 저장하는 문제. Nemotron-H에서 burst가 기본으로 실행되므로 중요도가 커짐.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 12 |
| 추가 줄 | +417 |
| 삭제 줄 | -32 |
| 추가 테스트 | 3개(`mtp_b1_default_follows_batched_verify_off_apple`, `ambiguous_profile_enables_with_batched_verify_off_apple`, `proven_plan_reports_whether_the_block_batches_weight_reads`) |

### 분류별 변경

| 분류 | 개수 | 요약 |
|------|------|------|
| 동작 | 1 | 배치 plan이 증명되면 Apple Silicon 밖에서 Nemotron-H B = 1 burst를 기본으로 켬 |
| 저장 | 1 | hint 형식 v3에서 v4로 |
| 테스트 | 3 | 정적 게이트, adaptive 애매한 경우, plan 속성 |
| 문서 | 3 | 환경 변수, policy API, 벤치마크 기록 절 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `2ff87480a` | update | default the Nemotron-H B=1 MTP burst on for CUDA |
| `3a2360dbc` | docs | record the post-change MTP default validation on GB10 |
| `b1587ca58` | docs | scope the Nemotron-H MTP kill switches to the static default |

브랜치에는 main 병합(`b53fe0dc2`)도 있으나 여기서는 다루지 않는다.

---

## 8. 후속 조치

### 필수
- [ ] `MLXCEL_SDPA_DETERMINISTIC=1` 없이 adaptive profiling window를 거친 서버와 classic 서버 사이에서 Nemotron 코드 프롬프트의 마지막 두 토큰이 달라지는 원인을 밝힐 것. 빈 저장소에서는 기본 경로에 있다.
- [ ] #3934(burst chat turn이 decode가 쓴 snapshot을 저장)를 해결할 것. drafter가 있으면 Nemotron-H에서 이제 기본으로 도달한다.
- [ ] 저장 판정이 그것을 얻은 plan을 기록해 `MLXCEL_GEMV_ROWS=0`이나 `MLXCEL_MTP_VERIFY_BLOCK=0`이 adaptive `enable`도 폐기하게 할지 결정할 것. 그때까지 운영자는 `MLXCEL_ENABLE_MTP_B1=0`을 쓴다.

### 모니터링 필요
- 업그레이드 후 첫 실행은 모든 조합을 다시 profiling한다. `GET /v1/internal/mtp-policy`에서 정착 판정을 확인할 것.
- gate가 Nemotron-H에 `ROW_ROUTER`나 `ROW_ROPE`를 제공하는 호스트는 측정 없이 기본으로 켜진다.

### 향후 개선
- sm_121 이외의 CUDA 장치, Metal(Nemotron-H 대상의 Apple 13세대 포함), drafter를 쓴 streaming 경로, Nemotron-H Nano Omni VLM, 긴 프롬프트의 Mellum을 측정할 것.
- 이후 변경으로 Mellum의 토큰당 expert 트래픽이 줄면 Mellum을 다시 검토할 것.

---

## 부록

### A. 테스트 결과
- PR 본문 기준, GB10: `server::batch::mtp_policy::tests`(56), `speculative_burst::tests::mtp_b1*`(4), `models::mtp_block_verify::tests`(4), qwen4_moe 정적 게이트 테스트(1); `cargo clippy --profile test-fast --features cuda -p mlxcel --lib --tests -- -D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py` 통과.
- 실제 체크포인트 서버 sweep과 변경 후 기본 실행은 2.3, 2.4와 같다.
- 오케스트레이터 gate: b53fe0dc2에서 통과 (main 병합 head, GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` 경고 없음, 필터 mtp_policy 66, speculative_burst 76, mtp_block_verify 9, nemotron_h 118, mellum 34, mtp_b1 4, scheduler_burst_snapshot_tests 7, speculative_exactness 28 통과 (합계 342), 0 실패, 8 무시, contract 검사와 `cargo fmt --check` 통과

### B. 성능 벤치마크
2.3과 `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`("Server B = 1 default, issue #3929") 참고. 공유 단일 호스트이며 다른 빌드와 테스트 작업이 함께 돌았고, null arm이 그 영향을 측정한다.

### C. 참고 자료
- 이슈 #3929, #3936 PR 본문, 위 벤치마크 기록, #3924 리포트(`TECHNICAL_REPORTS/0.10/3924-mtp-verify-dense-gemv-rows-20261213.en.md`).
