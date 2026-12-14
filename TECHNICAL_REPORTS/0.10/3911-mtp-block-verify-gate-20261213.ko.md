# PR #3911 - Mellum과 Nemotron-H의 블록 MTP verify를 게이트로 제공

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 draft로 열려 있음; #3878을 닫음; 처리량 목표는 문서화된 음성 결과이며 후속은 #3912)
**언어**: Rust
**위험도**: 중간 (출시된 두 drafter의 verify forward를 변경함; 모든 블록 폭은 바이트 동일성 probe로 보호되고 `MLXCEL_MTP_VERIFY_BLOCK=0`으로 기존 경로를 복원할 수 있음)

## 요약

Mellum(#3868)과 Nemotron-H(#3869)의 번들 헤드 drafter는 `[bonus] ++ draft`를 위치마다 단일 토큰 decode step 하나씩 실행해 verify했다. 이 방식은 classic decode와 바이트 단위로 같지만 classic보다 느리다. 이 PR은 블록 verify forward와, 블록이 classic decode와 바이트 단위로 같은 경우에만 이를 사용하는 게이트를 추가한다. GB10에서 bit 단위로 정확하게 배치되는 것은 norm과 routed expert gather뿐이다. dense BF16 `matmul`이 `M = 1`과 `M = K` 사이에서 행 불변(row-invariant)이 아니기 때문이다(한 행은 `gemv_single`, 여러 행은 cuBLASLt). MLX의 NVFP4 `fp_qmv`는 행 단위로 동일하다. 이 리포트의 초기 버전은 `fp_qmv`를 원인으로 지목했으나 PR #3924가 이를 틀렸다고 확인했다. 블록 verify는 decode-step 체인보다 빠르지만(Nemotron-H 블록 4에서 12~14%) 두 조합 모두 classic decode보다 낮다(Nemotron-H는 12~17% 낮고, Mellum 블록 2는 classic 이상이 아니다). 따라서 이슈의 처리량 목표는 음성 결과로 문서화하며, 이를 바꿀 커널 작업은 #3912가 추적한다(`fp_qmv` 전제는 틀렸으며, PR #3924가 대신 dense GEMV 커널로 이를 닫았다).

---

## 1. 문제 정의

### 1.1 배경

#3878은 두 번들 MTP 헤드가 classic decode를 넘도록 배치 verify를 요구했다. NVFP4 120B 팩의 Nemotron-H는 블록 4에서 75.5~77.5%를 수락했지만 classic 12.9 tok/s 대비 8.6~9.0 tok/s로 디코딩했다. Mellum 블록 2는 18토큰 프롬프트에서 classic 42 tok/s 대비 31~40 tok/s였다. 두 이전 리포트가 지목한 원인은 위치별 재실행이다. 크기 B의 블록은 target step B개와 draft 비용이 들어 step을 건너뛰어 얻는 이득이 상쇄된다.

### 1.2 기존 문제점

- **바이트 동일성 계약(#1201)이 배치 가능한 범위를 제한한다.** 상태 없는 연산의 블록 호출은 각 행이 classic decode의 단일 행 호출과 같을 때만 쓸 수 있다. 이슈는 `MLXCEL_MTP_ALLOW_INEXACT`가 답이 아니라고 명시한다.
- **상태 있는 연산은 단순히 배치할 수 없다.** KV/rotating cache 쓰기, attention 호출, Mamba-2 convolution과 SSM step은 롤백 경로가 의존한다. Mellum rotating cache의 undo 로그는 decode write 단위이고 Nemotron-H Mamba 캡처는 위치 단위이다.
- **Mellum에는 probe가 없었다.** `mtp_exactness_allows`는 블록 크기와 FP16 거절만 확인해, 로드된 체크포인트에서 블록과 체인을 비교하는 곳이 없었다.
- **CUDA의 기본 긴 프롬프트 decode는 재현되지 않는다.** 긴 컨텍스트의 블록 대 체인 비교에는 반복 가능한 기준이 필요하다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|-------------|
| 조사하지 않은 호스트나 체크포인트에서 배치된 하위 연산이 출력 바이트를 바꿈 | 높음 | 낮음 (폭별 probe가 로드된 체크포인트에서 돌고 차이가 있으면 체인으로 되돌아감) |
| 거절된 블록의 롤백이 classic 상태와 달라짐 (rotating cache wrap 포함) | 높음 | 낮음 (캐시 쓰기와 attention은 위치별로 유지; 블록 안에 wrap 지점이 있는 테스트 포함) |
| 사용자가 블록 verify를 속도 향상으로 오해 | 중간 | 중간 (PR 본문, 벤치마크 기록, 이 리포트에 classic보다 낮다고 명시) |
| Mellum 기본 모드 probe가 긴 블록 폭에서 MTP를 거절 | 낮음 | 블록 15, 16에서 중간 (2.2 참고) |

---

## 2. 기술적 검토 사항

### 2.1 GB10에서 행 동일한 하위 연산

각 하위 연산을 `[1, K, ..]` 블록 전체와 같은 활성값의 K개 행을 하나씩 실행한 결과로 비교했다(K = 2, 3, 4, 바이트 비교). 조사는 `mellum_mtp_verify_survey_tests.rs`, `nemotron_h_mtp_verify_survey_tests.rs`, `mtp_verify_subop_survey.rs`의 ignored 테스트로 재현한다.

| 하위 연산 | Mellum (BF16) | Nemotron-H (NVFP4) |
|---|---|---|
| Embedding, RMS norm, final norm | 같음 | 같음 |
| Gated Mamba norm, causal conv1d | 해당 없음 | 같음 |
| RoPE (단일 offset) | 같음 | 해당 없음 |
| Attention q/k/v/o projection | 모든 K에서 다름 | 모든 K에서 다름 |
| Mamba `in_proj` / `out_proj`, MoE latent projection | 해당 없음 | 모든 K에서 다름 |
| MoE router gate | 6회 추출 중 1회 다름 | 모든 K에서 score가 다름 |
| Routed expert (gather), shared expert | 같음 | 같음 |
| LM head | 모든 K에서 다름 | 모든 K에서 다름 |

dense 곱은 조사한 블록 출력에서 5~885 바이트가 다르다. Nemotron-H의 `in_proj`와 LM head 곱은 팩에서 BF16이므로(NVFP4는 expert뿐) dense `matmul`을 타며, 이 연산은 `M == 1`을 `gemv_single`로, `M > 1`을 cuBLASLt로 보낸다(Mamba `in_proj` 블록 2에서 74240 중 80 바이트, LM head에서 524288 중 220 바이트). MLX의 NVFP4 `fp_qmv`는 행 단위로 동일하다(PR #3924). RoPE는 조사한 하나의 offset에서는 같았지만, MLX의 CUDA RoPE는 한 행과 여러 행에서 다른 커널을 쓰고 가끔 다르게 반올림하는 것으로 알려져 있어(#2191) 바이트 동일 plan은 RoPE를 행 단위로 유지한다.

plan별 probe 판정은 `2..=K`의 모든 폭에 대해, 사이에 거절된 블록을 롤백하며 수행했다.

| Plan | Mellum, K = 2, 3, 4 | Nemotron-H, K = 2, 3, 4 |
|---|---|---|
| Decode-step 체인 | 같음 | 같음 |
| 전부 배치 | 위치 0에서 다름 (logit 196608 바이트 중 89587) | 위치 0에서 다름 (262144 중 105186) |
| router 제외 전부 배치 | 위치 0에서 다름 | 위치 0에서 다름 |
| norm과 routed expert만 | 같음 | 같음 |

### 2.2 성능

verify 비용은 64토큰 프롬프트 뒤에서 K행을 한 번 verify한 값이며, classic decode step 1회를 단위로 한다(교차 실행한 9회의 중앙값).

| Plan | Mellum K=2 | K=3 | K=4 | Nemotron-H K=2 | K=3 | K=4 |
|---|---|---|---|---|---|---|
| Decode-step 체인 | 1.69 | 2.39 | 3.35 | 2.01 | 3.07 | 4.03 |
| norm과 expert만 (바이트 동일) | 1.66 | 2.23 | 2.80 | 1.79 | 2.65 | 3.42 |
| 전부 배치 (바이트 동일 아님) | 1.49 | 1.93 | 2.33 | 1.26 | 1.48 | 1.68 |

`speculative_bench`, B = 1, temperature 0, classic, 체인(`MLXCEL_MTP_VERIFY_BLOCK=0`), 블록 verify, 그리고 null arm으로 classic을 다시 실행하는 구성을 3라운드 교차 실행한 tok/s:

| Arm | Nemotron-H, 블록 4, 200 토큰 | Mellum, 블록 2, 256 토큰 |
|---|---|---|
| Classic | 13.7, 13.4, 13.3 | 44.4, 38.0, 40.7 |
| Classic 재실행 (null arm) | 13.6, 13.3, 13.8 | 44.5, 41.0, 39.7 |
| Drafter, 체인 | 10.1, 10.4, 10.3 | 40.1, 35.3, 33.2 |
| Drafter, 블록 verify | 11.4, 11.7, 11.7 | 41.3, 39.0, 37.8 |

Nemotron-H: 블록 verify는 모든 라운드에서 체인보다 12~14% 빠르고(null arm 변동은 최대 4%) classic보다 12~17% 느리다. 수락률은 모든 drafter 실행에서 같다(79.3%, 라운드당 수락된 draft 2.38개). verify logit이 같으면 그래야 한다. Mellum: 블록 verify는 매 라운드 체인을 1.2~4.6 tok/s 앞서지만 부하가 있는 이 호스트에서 null arm이 최대 3.0 tok/s 움직이므로 방향만 확인된다. 3라운드 중 2라운드에서 classic보다 낮고 나머지 1라운드는 null 변동 안에 있다. 수락률은 88.9%이다.

상한이 낮은 이유. 블록 4의 Nemotron-H 라운드는 약 3.4토큰을 내며, verify에 더해 head step 3개와 라운드 루프에 약 0.4~0.5 step을 쓴다. verify가 3.42 step이면 classic에 진다. 1.68 step이면 약 1.5배 빠르며, 행 불변이 아닌 dense BF16 `matmul`(`gemv_single`과 cuBLASLt)이 이를 막고 있다. Mellum 블록 2는 라운드당 약 1.87토큰을 내고, 바이트 동일이 아닌 전부 배치 verify(1.49)로도 classic을 넘지 못한다. 두 토큰이 서로 다른 expert 집합으로 라우팅되고 expert가 Mellum step 비용의 대부분이기 때문이다.

수치의 한계: 호스트를 빌드 작업 3개가 공유했고, 앞의 Nemotron-H 3라운드와 비용 조사는 같은 verify forward에 이전 형태의 probe를 쓴 중간 빌드에서 실행했다(최종 빌드의 4번째 라운드: classic 13.2, 체인 10.2, 블록 11.3, null 13.2). GB10의 단일 실행 decode는 이봉 분포이므로 비율이 아니라 방향으로 읽어야 한다.

### 2.3 호환성 및 의존성

- **Breaking Changes**: 없음. 바이트 동일 plan이 없는 폭은 체인으로 되돌아가며 MTP는 그대로 작동한다.
- **새 의존성**: 없음.
- **Kill switch**: `MLXCEL_MTP_VERIFY_BLOCK=0` (`false`, `no`, `off`도 가능)으로 모든 Mellum과 Nemotron-H verify가 체인을 쓴다. `docs/environment-variables.md`에 기록했다.
- **호환성**: GB10의 CUDA만 실행했다. Metal, affine 양자화된 Mellum/Nemotron-H 체크포인트, drafter를 설정한 이미지 요청은 실행하지 않았다.

### 2.4 출력 동일성과 재현성

- **CLI** (`mlxcel generate --temp 0 -n 256 --show-reasoning`, classic 대 target을 가리키는 `--draft-model`): 15토큰 프롬프트의 Mellum은 classic, 블록 2의 블록 verify(draft 137개 중 119개 수락, 거절된 꼬리 18개 롤백), 체인, 블록 4(299개 중 155개)에서 바이트 동일하다. `Write a quicksort in Python.`의 Nemotron-H는 classic, 블록 4(231개 중 179개 수락, 거절된 draft 52개 롤백), 체인에서 바이트 동일하다.
- **서버** (`/v1/completions` 160토큰, `/v1/chat/completions` 200토큰, temperature 0, drafter 서버 대 drafter 없는 서버): 두 체크포인트 모두 동일하다. drafter 서버에는 `MLXCEL_ENABLE_MTP_B1=1`이 필요하다. 없으면 이 호스트의 adaptive policy가 B = 1 burst를 거절해 요청이 classic decode로 실행되므로 비교가 MTP를 거치지 않는다. Mellum: chat 109 라운드 중 91 수락, completion 80 라운드 중 79 수락. Nemotron-H: chat 63 라운드에서 187개 중 137, completion 42 라운드에서 124개 중 118.
- **긴 프롬프트의 Mellum 동일성은 `MLXCEL_SDPA_DETERMINISTIC=1`에서 성립한다.** 2,563토큰 프롬프트에서 classic 3회, 블록 2(draft 142개 중 114 수락, 윈도 너머에서 거절된 draft 28개 롤백)와 블록 4(340개 중 142)의 블록 verify, 체인이 바이트 동일하다. classic 서버 2개와 drafter 서버가 동일한 completion과 chat 응답을 돌려준다(142, 141 라운드, 113, 114 수락).
- **기본 모드는 256토큰부터 재현되지 않는다.** 스위치 없이는 같은 프롬프트의 classic 실행 두 번이 drafter 유무와 무관하게 다르다. 원인은 CUDA의 cuDNN one-row decode SDPA(#2128)이며, #3898이 Mellum에서 같은 증상(한 긴 프롬프트의 cold 실행 10회에서 서로 다른 응답 7개; PR #3908)을 찾았다. `mellum_decode_reproducibility`(길이마다 5회 반복, 각 반복 classic decode step 4개)에서 차이가 나는 반복 수는 240토큰 0/5, 256토큰 5, 260토큰 1, 280토큰 3, 400토큰 1, 1000토큰 5, 1023토큰 0, 1500토큰 1이고, 스위치를 켜면 모든 길이에서 0이다. `MLXCEL_KV_INPLACE_WRITE=0`은 결과를 바꾸지 않으며, 2026-12-10에 main에서 빌드한 바이너리도 같은 변동을 보인다. drafter는 이를 키우지 않는다. verify logit이 체인의 logit이기 때문이다.
- **스위치를 켜면 probe가 18개 프롬프트 길이에서 통과한다** (16, 240~600, 1000, 블록 안에 rotating cache wrap이 들어가는 1021~1025, 1032, 1500). 대상은 블록 2와 4의 체인과 바이트 동일 plan이다. 스위치 없이는 260토큰부터 plan과 체인이 비슷한 비율로 실패하며, 이는 verify가 아니라 기준이 움직인 것이다.
- **Mellum 게이트는 16토큰 draw를 쓴다.** 기본 attention은 더 긴 draw의 기준이 될 수 없기 때문이다. 블록 15와 16에서는 probe 자체의 진행이 256토큰을 넘으므로 기본 모드에서 게이트가 MTP를 거절할 수 있다.

### 2.5 코드 품질

- **테스트 커버리지**: GB10에서 `gpu-lock` 아래 `--test-threads=1`로 `nemotron_h` 114개, `mellum` 29개, `mtp_block_verify` 7개, `speculative_exactness` 28개 lib 테스트가 통과했다. `mamba_rollback_matches_shorter_forward`와 `sliding_rollback_after_verify_matches_shorter_forward`는 체인과 블록 forward를 모두 구동하며, 후자는 wrap 지점이 블록 안에 있다. 강제로 inexact하게 만든 테스트는 게이트가 폭을 거절하고 verify가 체인으로 되돌아가는 것을 보인다. clippy `-D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py`를 draft 전에 실행했다.
- **기술 부채**: 블록 forward, probe 2개, ignored 실체크포인트 조사 모듈만큼 늘었다(diff +3262줄, 대부분 테스트와 조사 코드). GB10에서 게이트는 "norm과 expert" 단계만 제공하므로 더 많이 배치하는 단계는 probe에서만 실행된다.

---

## 3. 기술적 선택과 그 이유

### 3.1 상태 없는 연산만 배치하고, 상태 있는 연산은 decode step 자체의 호출에 둔다

**컨텍스트:** 거절된 블록의 롤백은 classic 상태와 일치해야 하며, rotating cache의 wrap 처리와 Mamba-2 위치별 캡처도 포함한다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| attention과 Mamba scan도 배치 | 이득이 가장 큼 | 블록 단위 rotating cache undo와 bit 동일한 T>1 SSM 경로가 필요; 이슈는 융합 T=1 커널과 청크 SSD scan의 bit가 다르다고 적음 |
| `MLXCEL_MTP_ALLOW_INEXACT` 뒤에 둠 | 빠름 | #1201 위반; 이슈가 배제함 |
| **선택: 캐시 쓰기, attention, conv, SSM은 위치별로 유지하고 상태 없는 연산을 plan에 따라 배치** | 롤백 코드 변경 없음; 하위 연산 단위로 바이트 동일성을 판정 가능 | 비용이 큰 상태 있는 부분은 weight 읽기를 공유하지 못함 |

**선택 이유:** 중요한 절감은 projection, expert, head의 weight 트래픽이며 모두 상태가 없다. 상태 있는 호출을 decode step과 같게 두면 새 롤백 설계가 필요 없다.

**트레이드오프:** attention과 Mamba 비용은 체인 수준으로 남는다.

### 3.2 고정 plan 대신 폭별 probe가 있는 plan 사다리

**컨텍스트:** 블록 호출이 행 동일한지는 로드된 체크포인트와 GPU에서 MLX가 `M = K`에 고르는 커널에 달려 있다.

**선택 이유:** `BlockVerifyPlan`은 하위 연산(projections, norms, RoPE, router, mlp, head)마다 플래그를 가진다. `candidate_plans()`는 `BATCHED`, `ROW_ROUTER`, `ROW_PROJECTIONS`(norm과 expert만) 순으로 시도하고, `mtp_exactness_gate`는 `2..=K`의 각 폭에서 probe가 같다고 판정한 첫 plan을 쓴다. probe는 거절된 블록을 롤백하고 같은 상태에서 classic decode step을 재실행하므로 롤백 경로도 검증 대상이다. 바이트 동일 plan이 없는 폭은 체인을 유지하고 MTP는 계속 작동한다. 증명된 plan보다 적게 배치하는 plan은 교집합으로 증명된다. 행 불변 커널을 가진 호스트는 코드 변경 없이 더 높은 단계로 올라간다.

**트레이드오프:** 사다리가 코드에 고정되어 있다. 새 단계(예: projection은 배치하고 RoPE와 router는 행 단위)에는 코드 변경이 필요하며, #3912가 그 단계를 지목한다.

### 3.3 Mellum을 16토큰 draw로 `mtp_exactness_gate`에 연결

**컨텍스트:** Mellum에는 probe가 없었다. 기본 attention에서 긴 draw는 기준이 될 수 없다.

**선택 이유:** Mellum probe는 공용 게이트와 `ProbeKey`를 재사용하고 FP16 전용 거절을 유지하며, 기본 attention이 더 긴 기준이 될 수 없으므로 16토큰 draw를 쓴다.

**트레이드오프:** 블록 15와 16에서는 기본 모드 probe가 거절할 수 있다.

### 3.4 음성 결과를 문서화하고 속도를 근거로 drafter를 기본 활성화하지 않는다

**컨텍스트:** 이슈의 수락 기준은 bit 정확한 배치가 classic을 넘지 못하면 음성 결과를 문서화하라고 허용한다.

**선택 이유:** 블록 verify는 정확하고, Nemotron-H에서 체인보다 12~14% 빠르며, Mellum에서는 슬라이딩 윈도 이후 더 싸다(1100토큰 프롬프트 뒤 블록 2에서 1.93 대신 1.57 step, 블록 4에서 3.76 대신 2.74). 게이트 뒤에 kill switch와 함께 제공하며, 기록은 두 조합 모두 이 호스트에서 classic을 넘지 못한다고 밝힌다.

**트레이드오프:** #3912가 들어오기 전까지 GB10에서 drafter는 순 처리량 손실이다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
verify([bonus] ++ draft) = 위치별 단일 토큰 decode step K개

[After]
mtp_exactness_allows -> mtp_exactness_gate -> candidate_plans()에 대한 폭별 probe
   probe: plan 아래 블록 대 같은 상태에서 classic decode step, 거절된 블록 롤백
verify:
   plan 있음 -> 블록 forward: [1, K, ..] 전체에 norm, routed expert gather;
                캐시 쓰기, attention, Mamba conv/SSM, projection, RoPE, router, LM head는 위치별
   없음 / MLXCEL_MTP_VERIFY_BLOCK=0 -> decode-step 체인
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/models/mtp_block_verify.rs` | `BlockVerifyPlan`, `MtpVerifyMode`, `candidate_plans()`, 폭별 게이트, `MLXCEL_MTP_VERIFY_BLOCK` 읽기; 설치된 plan과 강제 inexact fault용 테스트 훅 |
| `src/models/mellum_mtp_block_verify.rs`, `nemotron_h_mtp_block_verify.rs` | 각 family의 블록 verify forward |
| `src/models/mellum_mtp_probe.rs`, `nemotron_h_mtp_probe.rs` | 블록 대 체인 probe (Mellum은 신규; Nemotron-H는 이미 있었고 별도 파일로 이동) |
| `src/models/mellum_mtp_hooks.rs`, `nemotron_h_mtp_hooks.rs`, `mellum.rs`, `nemotron_h.rs` | 훅 연결과 family forward 진입점 |
| `src/models/mtp_verify_subop_survey.rs`, `*_mtp_verify_survey_tests.rs` | 하위 연산, plan, classic decode 재현성에 대한 ignored 실체크포인트 조사 |
| `src/models/mellum_mtp_block_verify_tests.rs`, `nemotron_h_mtp_block_verify_tests.rs`, `mellum_tests.rs`, `nemotron_h_tests.rs` | 체인과 블록 forward를 구동하는 롤백 테스트, 강제 inexact 테스트 |
| `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`, `docs/environment-variables.md`, `docs/supported-models.md` | 측정 기록, kill switch, family 행 |

### 4.3 데이터 모델 변경

없음.

---

## 5. 학습 포인트

### 5.1 행 불변성은 수학이 아니라 커널의 속성이다

**개념:** 수학적으로 `M = K` 곱의 한 행은 `M = 1` 곱과 같지만, MLX가 M마다 고르는 커널은 reduction 순서가 달라 바이트가 다르다.

**이 PR에서의 적용:** dense `matmul`은 모든 K에서 실패하고(NVFP4 `fp_qmv`도 처음에는 지목됐으나 PR #3924가 행 단위로 동일함을 보였다), norm과 expert gather는 통과한다. 따라서 모델에 대한 추론이 아니라 로드된 체크포인트에서의 측정으로 plan을 고른다.

### 5.2 기준과 대상을 분리하는 대조군

**개념:** 바이트 비교는 기준이 반복될 때만 의미가 있다.

**이 PR에서의 적용:** 긴 프롬프트 probe draw는 체인에서도 무작위로 거절됐다. 재현성 sweep과 `MLXCEL_SDPA_DETERMINISTIC=1`이 기준이 움직인다는 것(cuDNN decode SDPA)을 보였고, main 바이너리가 이 현상이 브랜치 이전부터 있었음을 확인했다. 첫 커밋의 문구는 경계를 약 1000토큰으로 적었으나 대조군 실험으로 KV cache의 증가 단위인 256토큰으로 바뀌었다(7장 참고).

### 5.3 Null arm

**개념:** 공유된 GB10에서 처리량 차이는 실제일 수도 잡음일 수도 있다.

**이 PR에서의 적용:** 라운드마다 classic을 두 번 실행했다. Nemotron-H의 차이(12~14%)는 null arm의 4%보다 크다. Mellum의 차이는 3.0 tok/s 변동보다 크지 않아 방향만 주장한다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 이 PR과의 관련성 |
|--------|------|------------------|
| `BlockVerifyPlan` | 블록 전체에 실행할 상태 없는 하위 연산을 나타내는 플래그 | 게이트가 고르는 단위 |
| 체인 | 위치마다 decode step 하나씩 verify | 폴백이자 기준 |
| Null arm | 동일한 코드를 반복 실행하는 대조 arm | tok/s 비교의 잡음 하한을 정함 |
| `fp_qmv` | CUDA에서 MLX의 NVFP4 양자화 행렬-벡터 커널 | 행 단위로 동일함(PR #3924). 1.68 step verify를 막는 것은 dense BF16 `matmul` |
| `MLXCEL_SDPA_DETERMINISTIC=1` | 비결정적 cuDNN decode SDPA를 끔 | 긴 프롬프트 바이트 동일성에 필요 |
| `MLXCEL_ENABLE_MTP_B1=1` | 이 호스트에서 B = 1 burst를 강제 | 서버 비교가 MTP를 거치려면 필요 |

### 관련 PR/이슈
- 이슈 #3878: 이 작업; PR이 닫음.
- 이슈 #3912: 행 불변 NVFP4 `fp_qmv`; Nemotron-H 블록 4 verify를 classic의 약 1.5배로 만들 수 있음.
  **정정:** PR #3924에서 #3912의 전제가 틀렸음을 확인했다. 결과가 달라진 원인은 `fp_qmv`가 아니라 dense BF16 `matmul`이었다.
- PR #3868, PR #3869: 배치 verify를 후속으로 지목한 Mellum, Nemotron-H drafter.
- 이슈 #1201: MTP 바이트 동일성 계약.
- 이슈 #2128, 이슈 #3898, PR #3908: cuDNN one-row decode SDPA와 그 비결정성.
- 이슈 #2191: CUDA RoPE의 한 행 대 여러 행 반올림 차이.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|----|
| 변경된 파일 | 20 |
| 추가된 줄 | +3262 |
| 삭제된 줄 | -307 |
| 추가된 테스트 | 신규 `mellum_mtp_block_verify_tests.rs`(181줄), `nemotron_h_mtp_block_verify_tests.rs`(104줄), ignored 조사 모듈 2개(385줄, 348줄), `mtp_verify_subop_survey.rs`(225줄), `mellum_tests.rs`와 `nemotron_h_tests.rs` 변경 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 기능 | 1 | 두 family의 블록 verify forward, plan 사다리, 게이트; Mellum probe |
| 성능 | 1 | Nemotron-H에서 블록 verify가 체인보다 12~14% 빠름; classic 대비로는 음성 |
| 테스트 | 1 | 체인과 블록을 통한 롤백, 강제 inexact 폴백, 실체크포인트 조사 |
| 문서 | 3 | 벤치마크 기록, `MLXCEL_MTP_VERIFY_BLOCK`, supported-models 행 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `cc27065e2` | update | gate a block MTP verify for Mellum and Nemotron-H (메시지는 classic Mellum decode가 약 1000토큰 이후 재현되지 않는다고 적음; squash 메시지로 쓰이는 PR 본문은 256토큰으로 정정된 문구를 담음) |
| `73d54e70c` | docs | correct where classic Mellum decode stops being reproducible |
| `5e8aceac1` | docs | attribute long-prompt nondeterminism to cuDNN decode SDPA |
| `876dc82d7` | merge | origin/main을 브랜치로 병합 |

---

## 8. 후속 조치

### 완료 필요
- [ ] #3912: 행 불변 NVFP4 `fp_qmv`. 커널 수준 bitwise 테스트와, 게이트가 Nemotron-H 팩에서 `ROW_ROUTER` 또는 `BATCHED`를 받아들이면 사다리 단계를 추가.
  **정정:** PR #3924에서 #3912의 전제가 틀렸음을 확인했다. 결과가 달라진 원인은 `fp_qmv`가 아니라 dense BF16 `matmul`이었다.

### 모니터링 필요
- `speculative_bench`에서 n >= 3 교차 라운드와 null arm으로 drafter tok/s를 classic과 비교. #3912나 동등한 변경이 들어오기 전에는 GB10에서 속도를 이유로 어느 drafter도 권장하지 않음.

### 향후 개선 사항
- Mellum용 dense BF16 행 불변성(Metal에서 Inkling이 `mlxcel_core::row_invariant`로 쓰는 방식): 측정만 해당. 바이트 동일이 아닌 verify(1.49)도 classic을 넘지 못함.
- 실행하지 않음: Metal, affine 양자화된 Mellum/Nemotron-H 체크포인트, drafter를 설정한 이미지 요청.
- Mellum 블록 15, 16은 기본 모드 probe가 거절할 수 있으며, 스위치로 피할 수 있다.

---

## 부록

### A. 테스트 결과
- GB10에서 `gpu-lock` 아래 `--test-threads=1`로 실행한 lib 테스트: `nemotron_h` 114, `mellum` 29, `mtp_block_verify` 7, `speculative_exactness` 28 통과.
- 두 family 모두 실체크포인트 probe가 블록 경로에서 통과 (plan: norm과 routed expert).
- CLI와 서버 바이트 동일성은 2.4와 같음.
- main을 병합한 head의 최종 게이트: clippy `-D warnings`(lib, tests), `cargo fmt --check`, `scripts/ci` 검사 네 개 통과; 테스트 모두 통과: `mellum` 33 (3 ignored), `nemotron_h` 117 (4 ignored), `mtp_block_verify` 7, `speculative_exactness` 28 (1 ignored), `drafter_loader` 5, `speculative_burst` 75, `speculative_args` 24, `mlxcel-core drafter::` 360 (2 ignored).
- 병합 시점 CI: 브랜치 실행은 의도적으로 취소했고, 병합은 위 로컬 게이트를 기준으로 한다.

### B. 성능 벤치마크
2.2와 `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md` 참고. 단일 호스트이며 빌드 작업 3개와 공유했으므로 방향만 나타낸다.

### C. 참고 자료
- 이슈 #3878, #3912, #3911의 PR 본문, 위의 벤치마크 기록.
