# 기술 보고서: PR #3717 - 디코드와 chunked prefill을 한 스텝에 섞는 스텝별 토큰 예산

**작성일**: 2026-12-03
**상태**: 열린 드래프트 (#3670 종료 예정, 에픽 #3671의 일부)
**언어**: Rust (tick policy, 새 스케줄러 실행 모듈, CLI와 설정 전달, 메트릭), Markdown (새 ADR 0014, ADR 0005 보완, 스케줄러와 환경 변수 문서), TypeScript (WebUI 설정 문자열 파일 하나)
**위험도**: 플래그를 설정하지 않으면 낮음, 설정하면 중간. 모든 백엔드에서 기본값은 미설정이고, 미설정 dispatcher가 `decide_tick`과 같다는 것을 전체 상태 공간에서 증명했으므로 기본 실행에서 스케줄러는 예전과 같이 동작한다. 공유 경로의 변경은 하나다. `execute_prefill`의 admission 핵심부가 `admit_queue_head`로 옮겨졌다. `--max-num-batched-tokens`를 설정하면 새 run-loop arm이 한 틱 안에서 디코드, 대기 중인 prefill 이어가기, 대기열 프롬프트 admission을 차례로 실행한다. 그래서 admission 시점과, 대기 중인 프롬프트가 paged KV 블록을 두고 경쟁하는 방식이 바뀐다. 되돌리는 방법은 플래그를 설정하지 않는 것이다.

## 요약

이 PR은 continuous batching 스케줄러에 vLLM 방식의 스텝별 토큰 예산인 `--max-num-batched-tokens N`(환경 변수 `MLXCEL_MAX_NUM_BATCHED_TOKENS`, 플래그가 우선)을 추가한다. 설정하면 매 틱마다 실행 중인 행을 모두 디코드하고(행마다 토큰 하나), 남은 예산을 대기 중인 chunked prefill과 대기열 프롬프트에 쓰며, 대기열 프롬프트는 같은 틱에 admission된다. admission이 더 이상 대기 중인 prefill 뒤에서 기다리지 않는다.

planner는 `decide_tick` 옆에 있는 순수 함수이므로 테스트가 실제로 배포되는 planner를 실행한다. executor는 계획을 참고만 한다. admission마다 대기열 head, 슬롯, 대기 슬롯, LoRA 호환성을 다시 확인하고, 다음 틱은 실제 상태에서 다시 계획한다. 디코드와 prefill은 한 틱 안에서 연달아 실행되는 두 forward이고, 하나로 합친 forward가 아니다. ADR 0014는 합치기를 다시 검토할 규칙을 기록하며, 그 규칙에는 B200 측정이 필요하다.

GB10에서 미설정 브랜치는 모든 parity 조건에서 `main@517ede2d7`과 토큰이 같다. 예산을 설정했을 때 greedy 출력은 `main`과 같다. 예외는 청크가 작아져 prefill reduction 순서가 바뀐 경우이며, 이는 `main`에서 같은 청크로 재현된다. 3.4절의 서빙 수치는 공유 GB10 호스트에서 얻었고 참고용일 뿐이다. 이 보고서의 어떤 수치도 B200 측정이 아니다.

## 1. 문제

mlxcel은 디코드 틱과 prefill 틱을 번갈아 실행했다. ADR 0005는 실행 중인 디코드 배치 옆에 대기 중인 chunked prefill이 매 틱 양보한다는 것을 발견했고, #1011은 `--prefill-grant-interval`(기본값은 경합 디코드 틱 16번마다 청크 하나 허용)로 그 대기 시간에 상한을 두었다. 한계가 두 가지 남았다.

- **grant 틱은 디코드를 멈춘다.** 청크 forward 하나가 끝날 때까지다.
- **대기 중인 프롬프트가 admission을 막는다.** 스케줄러는 대기 중인 프롬프트를 슬롯 하나에 두고, `decide_tick`의 chunked 분기가 admission 분기보다 먼저 반환한다. 그래서 프롬프트 하나가 prefill 도중이면 다른 요청은 admission되지 않는다. ADR 0005는 매 틱 섞는 정책이라면 대기 중인 prefill을 지나 admission도 진행해야 한다고 이미 적어 두었다.

vLLM의 `max_num_batched_tokens`에 대응하는 옵션도 없었다. vLLM 설정을 옮기는 운영자는 `--prefill-chunk-size`, `--max-batch-prefill`, `--max-batch-prefill-tokens`, `--prefill-grant-interval`을 찾게 되지만, 이 중 어느 것도 스텝별 예산이 아니다.

## 2. 설계

### 2.1 플래그와 적용 조건

`mlxcel serve`와 `mlxcel-server` 모두 플래그와 환경 변수를 받는다. 값은 `ServerConfig`, `model_provider`, `WorkerSchedulerConfig`, `with_max_num_batched_tokens`를 거쳐 스케줄러에 전달되고, 런타임 설정에도 나타난다(WebUI에서는 읽기 전용). llama-server에는 대응 옵션이 없고, 그쪽 `-b/--batch-size`는 이미 `--prefill-chunk-size`에 대응하므로 별칭은 두지 않았다.

시작 시 확인(`src/server/cli_input.rs`의 `resolve_max_num_batched_tokens`):

- `0`은 오류다.
- `--ctx-size`가 명시된 경우 `--ctx-size` 곱하기 `--parallel`보다 큰 값은 오류다. `--ctx-size 0`(모델 자체 길이)이면 이 상한은 확인하지 않는다.
- `--parallel`보다 작은 예산은 거부하지 않고 경고한다. 그런 스텝은 디코드만 한다.
- 예산이 있으면 `--prefill-grant-interval`과 `MLXCEL_MIXED_STEP`은 무시되고, 둘 중 하나를 함께 설정하면 시작 시 경고한다.

배치 폭이 1이거나(`--parallel 1`, `--no-cont-batching`), speculative decoding이 설정되어 있거나, request-memory admission 정책이 켜져 있으면 예산은 적용되지 않고 경고가 한 번 출력된다(`warn_budget_inactive_once`). speculative burst는 자체 prefill과 디코드를 가지므로, speculative 라운드와 mixed step이 서로 배타적이라는 기존 규칙이 유지된다. request-memory 분기는 현재 도달할 수 없다. 그 정책은 배치 폭 1을 요구하고, 첫 번째 확인이 그 경우를 잡기 때문이다. 이후 정책이 바뀌어도 두 기능이 조용히 섞이지 않도록 남겨 두었다.

### 2.2 planner

`src/server/batch/tick_policy.rs`의 `plan_budgeted_step(&BudgetState) -> BudgetedStep`은 순수 함수다.

1. 디코드 중인 행은 모두 스케줄되고 각각 토큰 하나를 쓴다.
2. 남은 `N - decode_rows` 토큰은 먼저 대기 중인 prefill에, 다음으로 대기열 프롬프트에 dequeue 순서대로(우선순위 레인 먼저, 레인 안에서는 FIFO) 배정된다. 프롬프트마다 `min(남은 프롬프트, 남은 예산, --prefill-chunk-size)`를 받는다.
3. 한 스텝에서 prefill 토큰을 받는 프롬프트는 대기 중인 것을 포함해 최대 `--max-batch-prefill`개이고, 배치 슬롯이 비어 있을 때만 admission된다. 대기 중인 프롬프트의 슬롯은 예약되어 있다.
4. 스텝이 끝내지 못하는 첫 프롬프트에서 계획이 끝난다. prefill 도중인 프롬프트는 항상 최대 하나이고(스케줄러의 대기 슬롯은 하나다), FIFO 순서가 유지된다.
5. 나눌 수 없는 프롬프트(미리 병합된 VLM 임베딩, 이미지나 오디오, chunked prefill이 없는 모델)는 들어맞으면 통째로, 또는 스텝의 첫 prefill이면 통째로 admission된다. 그래서 `N`보다 긴 프롬프트도 진행된다.
6. prompt cache 적중은 캐시되지 않은 접미부만 예산에서 차감한다. 프롬프트 전체가 적중해도 토큰 하나는 forward한다(#1760).

`decide_scheduler_tick(state, None)`은 정확히 `decide_tick(state)`를 반환한다. `budget_unset_reproduces_decide_tick_over_the_full_state_space`가 grant 임계값 양쪽에서 모든 boolean `TickState`를 순회해 이를 고정한다.

프롬프트별 상한은 512토큰 경합 청크가 아니라 idle 청크(`--prefill-chunk-size`, 기본값 2048)다. 경합 청크는 번갈아 실행할 때 디코드 지연을 보호하려고 있었다. 예산이 있으면 디코드와 한 스텝을 공유하는 prefill 양을 정하는 것은 `N`이다.

### 2.3 executor

`src/server/batch/scheduler/budgeted_step.rs`는 틱마다 `BatchSchedulerAction::BudgetedStep` 하나를 실행한다.

1. **디코드.** 계획 시점에 잡은 id 집합으로 활성 행을 모두 디코드한다(#3668이 적용되는 경우 재생되는 CUDA 디코드 그래프). 같은 틱 뒤쪽에서 admission된 프롬프트는 다음 틱에 배치에 합류한다. prefill 조각이 있는 스텝은 먼저 미리 만든 lookahead를 버리고(#632 무효화), 디코드만 하는 스텝은 lookahead 파이프라인을 유지한다.
2. **이어가기.** 대기 중인 prefill을 이어간다. 단, 대기 중인 프롬프트와 커서가 계획 때 본 것과 같을 때만이다. 조각 크기는 범위가 정해진 `prefill_chunk_override`로 고정하고 모든 경로에서 원래대로 되돌린다. 설정된 동안 `prefill_chunk_for_tick`은 이 값을 반환한다.
3. **admission.** 각 admission은 대기열 head가 계획한 시퀀스인지, 슬롯과 대기 슬롯이 비었는지, head의 LoRA 스냅샷이 배치와 맞는지를 다시 확인한다. 첫 불일치나 paged KV 지연에서 스텝이 멈춘다. 계획이 통째로 끝내는 연속된 프롬프트가 둘 이상이면 cold-cohort batched prefill 한 번으로 처리한다(`execute_batched_prefill_rows`, 그 개수로 제한). 계획이 일부만 처리하는 프롬프트는 chunked prefill을 시작하고 대기한다.

### 2.4 미설정 경로와 `admit_queue_head`

`execute_prefill`의 admission 핵심부(dequeue, 취소와 메모리 게이트, paged 블록 예산 게이트, speculative burst, 계획된 prefill)가 `admit_queue_head`로 옮겨졌다. 이 함수는 지연 시 디코드 스텝을 실행하는 대신 `HeadAdmission::{Empty, Started, Dropped, Deferred}`를 반환한다. 기존 `execute_prefill`은 이를 감싸고, head가 지연되면 여전히 #1982 디코드 스텝을 실행하므로 지연이 블록을 풀지 못한 채 공회전하지 않는다. 예산 executor는 `admit_queue_head`를 직접 호출하고 `Deferred`에서 멈춘다. 디코드 스텝은 이미 실행했기 때문이다.

플래그가 미설정이면 `budget_state()`는 아무것도 할당하기 전에 `None`을 반환하고, 틱은 `decide_tick`이다.

### 2.5 paged KV가 빠듯할 때의 대기 중인 prefill

계획은 디코드 스텝이 블록을 가져가기 전에 만들어지므로, 계획한 이어가기 조각이 더 이상 들어맞지 않을 수 있다. 첫 버전은 조각을 반으로 줄이다가 아무것도 맞지 않으면 배치가 비워질 때까지 건너뛰었다. 리뷰 후속 조치(014767efc, cd1495cda에서 보강)는 `fit_continuation_to_kv`를 다음과 같이 바꿨다.

1. `reclaim_chunk_blocks_without_preemption` 실행: 여분의 디코드 패드 행을 해제하고 차가운 prompt cache 접두부를 축출한다. 선점하지 않고, 대기열 요청이 채택한 접두부도 버리지 않는다.
2. 남은 블록에 맞을 때까지 조각을 반으로 줄인다.
3. 토큰 하나도 맞지 않으면 경합 청크 이하 길이의 조각을 기존 이어가기 예약(`reserve_prefill_chunk_blocks`)으로 실행한다. 이 예약은 번갈아 실행하는 틱과 똑같이 회수, 선점, 실패를 처리한다. 그래서 대기 중인 프롬프트가 배치 전체가 비워지기를 기다리는 일은 없다.

예산이 적용되는 동안 대기 중인 prefill의 예약 크기는 경합 청크가 아니라 planner 상한(`prefill_chunk_policy.alone`)으로 정해진다.

### 2.6 메트릭

`/metrics`에 `mlxcel_batch_budgeted_steps_total`(예산이 없으면 0이므로 dispatch 증거가 된다), `mlxcel_batch_budgeted_mixed_steps_total`(디코드하면서 prefill도 forward한 스텝), `mlxcel_batch_budgeted_prefill_tokens_total`이 추가된다. cd1495cda부터 토큰 카운터는 계획한 양이 아니라 실행된 양을 기록한다. 그 전에는 빠듯한 KV parity 조건에서 mixed step 167개와 41344토큰을 보고했는데, 실제 실행은 17개와 8145토큰이었다. 예산 arm은 이제 틱마다 메트릭을 두 번 publish하지 않는다.

### 2.7 합친 forward: ADR 0014의 규칙

ADR 0005는 Apple Silicon 수치를 근거로 MLX 경로에서 디코드와 prefill을 합치는 것을 기각했다. admission된 `C`토큰 청크 하나당 합친 forward가 회수할 수 있는 비율은 다음과 같다.

```
saving = D_lin / (C / P + D)
```

`D`는 측정 동시성에서의 디코드 스텝, `D_lin`은 그중 어텐션이 아닌 부분, `P`는 청크 `C`에서의 prefill 처리량이다. M1 Ultra에서는 7% 미만이었다. #3668 이후의 B200은 ADR 0005가 재검토 조건으로 든 "디코드에 비해 prefill이 빠른" 백엔드다. ADR 0014의 규칙은 이렇다. B200에서 `nvidia/Gemma-4-31B-IT-NVFP4`, c=32로 `D`, `D_lin`(재생되는 디코드 그래프의 nsys), `C` ∈ {256, 512, 1024}에서의 `P`를 측정한다. `saving`이 15% 이상이면 CUDA의 Gemma 4용 ragged 디코드+prefill 합친 forward 후속 이슈를 연다. 아니면 B200 수치와 함께 기각을 ADR에 기록한다. 이 PR은 어느 쪽도 구현하지 않는다.

## 3. 검증 (GB10, sm_121, 공유 호스트)

여기 수치는 모두 PR 본문에서 가져왔다. 이 보고서를 위해 다시 실행하지 않았다.

### 3.1 테스트

`test-fast` 프로필, `--features cuda`, `--test-threads=1`:

- `tick_budget` 13개 통과. 전체 상태 공간에서의 미설정 경로, 모든 백엔드에서 배포 기본값이 미설정임, 디코드 행이 항상 스케줄됨, 대기 중인 prefill 하나와 대기열 프롬프트 둘에 걸친 분할, 대기 중 admission, 디코드 행 수보다 작은 예산, 여러 스텝에 걸친 청크, 캐시되지 않은 접미부 차감, 나눌 수 없는 프롬프트, 슬롯과 시퀀스 상한, 닫힌 admission, 청크 상한, 순회 불변식을 다룬다.
- 같은 바이너리: `tick_policy` 32, `cli_input` 173, `runtime_settings` 14, `routes::metrics` 7, `structure_tests` 2, `batch::queue` 24, `batch::observability` 19, `serve_tests` 15, 모두 통과. `batch::scheduler` 349 통과, 37 ignored.
- `-D warnings` 범위 clippy, `cargo fmt --all --check`, 계약 타깃(`verify-env-var-docs`, `verify-report-layout`, `verify-webui-contract` 외 7개)이 통과한다.

### 3.2 실제 모델 스케줄러 테스트

llama-3.2-1b-instruct-4bit, 예산 96으로 `#[ignore]` 테스트 `scheduler_budget`을 실행했다. 두 행이 디코드하는 중에 도착한 긴 프롬프트는 94, 94, 42, 8토큰 조각으로 forward되었고(96에서 디코드 행 둘을 뺀 값), 예산 스텝 30개 중 3개가 mixed였으며, 요청 네 개가 모두 끝나고 기존 실행과 토큰 단위로 같았다.

### 3.3 서버 greedy parity

temperature 0, `ignore_eos`, 약 1150토큰 프롬프트 둘을 포함한 요청 여섯 개, 순차 도착과 엇갈린 도착, `main@517ede2d7`과 비교:

| 모델 / 조건 | parity | 예산 카운터 |
|---|---|---|
| llama-1b, 브랜치 미설정 | 6/6, 두 모드 | 예산 스텝 0 |
| llama-1b, N=4096 / N=256 | 6/6, 두 모드 | 621 / 628 스텝, mixed 5 |
| llama-1b `--no-prompt-cache`, N=256 / N=4096 | 6/6, 두 모드 | mixed 12 / 5 |
| llama-1b, 빠듯한 `--kv-cache-budget`(624 블록), N=256 | 6/6, 두 모드 | 최종 빌드: 687 스텝, mixed 17, 청크 35, prefill 8145토큰, 오류 없음 |
| gemma-4-e2b-it-4bit, 브랜치 미설정 | 6/6, 두 모드 | 0 |
| gemma-4-e2b, N=4096 | 순차 6/6; 엇갈림 한 번 5/6, 반복 시 6/6 | 506 스텝 |
| gemma-4-e2b, N=256 | `--prefill-chunk-size 256`인 `main` 실행과 동일, 두 모드 6/6 | 512 스텝 |

최종 빌드로 빠듯한 KV N=256, llama N=4096, 미설정 두 조건을 다시 실행했고 모두 두 모드에서 6/6이었다. e2b N=256이 `main` 기본값과 다른 것은 청크 크기가 prefill reduction 순서를 바꾸기 때문이고, `main`에서 256 청크로 그대로 재현된다. 엇갈린 도착의 e2b N=4096 차이 한 건은 다시 나타나지 않았고 도착 시점에 따라 달라진다. 더 조사하지는 않았다. parity 게이트는 미설정 브랜치이며, 모든 곳에서 `main`과 같다.

### 3.4 참고용 서빙 수치 (결정 근거 아님)

이 수치는 참고용일 뿐이다. 호스트는 공유 상태였고(load average 5.8~8.4, 가용 메모리 92~107 GB), 조건마다 교차 실행 두 라운드였으며, 모델은 목표인 Gemma 4 31B가 아니라 llama-3.2-1b이고, nsys 추적이 아니라 서빙 메트릭이며, 표는 리뷰 수정 이전 빌드로 측정했다. 그 수정은 빠듯한 KV 이어가기 경로와 카운터만 건드리며, 벤치는 KV 압박 상태에서 돌지 않았다.

llama-3.2-1b-instruct-4bit, `--parallel 32 --ctx-size 65536`, `scripts/bench/serving_compare.py` 512x128:

| c | 조건 | 평균 TTFT ms (r1 / r2) | 평균 TPOT ms | 출력 tok/s |
|---|---|---|---|---|
| 1 | main | 47.6 / 48.1 | 5.92 / 5.78 | 159.4 / 163.0 |
| 1 | N=4096 | 47.6 / 46.6 | 5.82 / 5.76 | 162.0 / 163.8 |
| 8 | main | 312.4 / 299.0 | 13.36 / 13.01 | 508.6 / 523.7 |
| 8 | N=4096 | 283.7 / 292.6 | 12.94 / 13.14 | 524.7 / 518.1 |
| 32 | main | 970.1 / 961.0 | 51.47 / 51.79 | 545.0 / 539.4 |
| 32 | N=4096 | 623.8 / 638.8 | 54.77 / 56.30 | 529.2 / 515.1 |

c=32에서 예산은 평균 TTFT를 약 35% 줄이고, TPOT는 약 7.5% 늘며 출력 처리량은 4% 줄어든다. 더 많은 프롬프트가 더 빨리 디코드에 들어가므로 각 스텝은 더 꽉 찬 배치를 디코드하면서 prefill도 함께 싣는다. c=1과 c=8에서는 두 조건이 실행 간 편차 안에 있다. ADR 0014는 같은 실행에서 참고 값 두 개를 끌어낸다. c=32에서 `D`는 약 52 ms, C=512에서 `P`는 약 10,700 tokens/s다(후자는 HTTP와 토크나이즈 오버헤드를 포함한다). `D_lin`과 그에 따른 `saving`은 측정하지 않았다.

## 4. 이슈와 다른 점

- ADR 번호는 0014다. `main`에 0011~0013이 이미 있다.
- 디코드와 prefill은 한 틱 안의 연속된 forward이고, 합친 forward 하나가 아니다. ADR 0014가 이를 다시 검토할 규칙을 기록한다.
- 프롬프트별 상한은 경합 512가 아니라 idle 청크 크기다.
- speculative decoding, request-memory 정책, `--parallel 1`에서는 경고와 함께 예산이 적용되지 않는다.
- KV에 맞춰 줄이는 일은 planner가 아니라 executor가 한다. 디코드 스텝 뒤의 블록 상태는 executor만 보기 때문이다.
- 계획은 끝내지 못하는 첫 프롬프트에서 멈추므로 대기 중인 프롬프트는 최대 하나다. head 프롬프트가 청크 상한보다 길면 그 스텝에서 예산 일부가 쓰이지 않을 수 있다.
- `--parallel`보다 작은 예산은 거부하지 않고 경고한다.

## 5. 남은 항목

### 5.1 리뷰 후속 조치

이 PR에는 GitHub 리뷰 코멘트가 없다. 리뷰 라운드는 PR 본문과 커밋 014767efc, cd1495cda에 기록되어 있다. 적용한 것:

- 빠듯한 KV에서 대기 중인 이어가기가 더 이상 멈추지 않는다(2.5절).
- 대기 중인 예약 크기를 planner 상한으로 정한다.
- 카운터가 실행된 양을 기록한다.
- `--parallel`보다 작은 예산과 대체된 `MLXCEL_MIXED_STEP`에 대한 경고를 시작 시 알림으로 옮겼다.
- `docs/CONTINUOUS_BATCHING.md`가 `N`이 무엇을 제한하고 무엇을 제한하지 않는지 적는다.
- 대기열 스냅샷 크기를 빈 슬롯 수로 제한한다.
- 중복된 `publish_metrics` 호출을 없앴다.
- 코드 주석이 ADR 0014를 인용한다.

LOW 후속 항목으로 남긴 것:

- KV 적합 확인은 패딩하지 않은 위치를 세고 타일 패딩을 무시한다. 추가 블록 하나는 이어가기 예약이 처리한다.
- 예산 미적용 경고는 엔진 단위가 아니라 프로세스 단위로 한 번 나온다.
- `--no-batch`와 플래그를 함께 쓸 때 시작 시 알림이 없다.
- `--ctx-size` 곱하기 `--parallel` 상한은 느슨하다.

### 5.2 알려진 한계

- **`N`은 forward한 토큰이 아니라 계획한 토큰을 제한한다.** prompt cache 스냅샷 경계에서 끝나는 조각은 다음 조각과 함께 실행되고, 패딩된 청크는 패드 위치도 forward하며, batched prefill은 행을 가장 긴 행에 맞춰 패딩하고, 나눌 수 없는 프롬프트는 통째로 실행된다.
- **대기 슬롯은 하나다.** planner는 긴 프롬프트 여러 개에 예산을 동시에 쓸 수 없다.
- **높은 동시성에서의 TPOT 비용.** 참고 수치에서 c=32 TPOT가 약 7.5% 늘었다. 합친 forward가 이를 회수하는지가 B200의 질문이다.
- **CUDA 기본값이 없다.** B200 sweep 전까지 모든 곳에서 플래그는 미설정이다.

### 5.3 문서와 코드의 차이

이 보고서를 쓰면서 발견했고, PR에서 고쳐지지 않은 것들이다.

- **토큰 카운터가 세는 것.** ADR 0014(Execution, `/metrics` 문단)는 여전히 `mlxcel_batch_budgeted_prefill_tokens_total`이 "계획한 prefill 토큰"을 센다고 쓴다. 코드, `/metrics` help 문구, `docs/CONTINUOUS_BATCHING.md`는 실행된 토큰이라고 쓰며, 이것이 cd1495cda와 맞는다.
- **"실행된"의 정확도.** 끝난 이어가기는 커서로 측정하지만, 시작된 admission은 계획한 길이를 더하고 batched cohort는 가져간 행들의 계획 길이를 더한다. 그래서 카운터는 실행된 조각의 프롬프트 토큰 길이다. 측정한 forward 수가 아니며 패드와 스냅샷 경계 병합은 빠진다.
- **ADR 0014의 빠듯한 KV 순서.** Execution 2단계는 리뷰 이전 동작을 설명한다. 맞을 때까지 반으로 줄이고, 아무것도 맞지 않고 디코드 중인 행이 없을 때만 기존 이어가기를 실행한다는 것이다. 지금 코드는 먼저 선점 없이 회수하고, 다음에 반으로 줄이고, 그다음 디코드 중인 행이 있든 없든 경합 크기 조각을 이어가기 예약으로 실행한다.
- **상한.** `--ctx-size` 곱하기 `--parallel` 오류는 `--ctx-size`가 명시된 경우(`ctx_size > 0`)에만 적용된다. ADR 0014는 그렇게 쓴다. PR 본문과 `docs/CONTINUOUS_BATCHING.md`는 이 조건 없이 오류라고 쓴다.
- **호스트 부하.** ADR 0014는 GB10 load average를 6~9로, PR 본문은 같은 실행에 대해 5.8~8.4로 적는다.

### 5.4 B200 후속으로 미룬 항목 (에픽 #3671)

- B200에서 Gemma 4 31B NVFP4, c=32로 `D`, `D_lin`, `P`, `saving` 측정(재생되는 디코드 그래프의 nsys, `C` ∈ {256, 512, 1024}에서의 `P`), 그리고 합친 ragged forward에 대한 ADR 0014의 15% 규칙 적용.
- CUDA 기본값 sweep: c=8과 c=32, 512x128과 8192x128 프롬프트에서 `N` ∈ {2048, 4096, 8192}. c=32 평균 TTFT가 최선값의 10% 안에 드는 가장 작은 `N`이 기본값이 된다. 단, 그 `N`의 c=32 TPOT가 예산 미설정 TPOT의 10% 안이어야 한다. 그때까지 기본값은 미설정이다.
- vLLM 290 ms TTFT 기준과의 비교.
- 8192x128 긴 프롬프트 TPOT 칸.
- 이슈의 c=32 TTFT와 TPOT 개선 기준.

이 보고서의 어떤 내용도 B200 측정에 근거하지 않는다.

## 6. 학습 포인트

- **기본 경로는 예전 함수로 두고, 그것을 증명한다.** 미설정 경우를 `decide_scheduler_tick(state, None) == decide_tick(state)`로 보내고 전체 boolean 상태 공간을 순회하면 "Metal은 바뀌지 않는다"가 주장이 아니라 테스트가 된다.
- **디코드 스텝 전에 만든 계획은 예측일 뿐이다.** 디코드 스텝은 KV 블록을 가져가고 행을 끝내거나 버릴 수 있다. 그래서 executor는 admission마다 다시 확인하고, 이어가기를 그 순간 남은 블록에 맞춘다. 다음 틱은 낡은 계획을 들고 가지 않고 실제 상태에서 다시 계획한다.
- **fallback에는 진행 보장이 필요하다.** 첫 빠듯한 KV fallback은 맞지 않는 조각을 건너뛰었고, 그러면 배치가 비워질 때까지 프롬프트가 대기할 수 있었다. 수정은 선택지를 가장 싼 것부터 가장 방해가 큰 것 순서로 놓고(선점 없는 회수, 더 짧은 조각, 선점하는 예약을 거치는 경합 크기 조각), 마지막 선택지는 항상 실행된다.
- **계획한 양이 아니라 실행된 양을 센다.** 계획한 토큰을 세면 빠듯한 KV 조건이 약 다섯 배 부풀려졌다(41344 대 8145토큰). 실행을 귀속하는 데 쓰는 카운터는 executor에서 값을 받아야 한다.
- **parity 차이는 대조 실험을 거친 뒤에 의미가 있다.** e2b N=256 차이는 `main`에서 같은 청크 크기로 그대로 재현되었고, 그래서 예산이 아니라 reduction 순서 때문이라고 판단할 수 있었다.
