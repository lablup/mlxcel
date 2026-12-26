# PR #4462 - scheduler가 소유한 state 위에서 도는 Qwen4 DFlash burst

**날짜**: 2026-12-25
**상태**: 부분 완료 (#4421 구현. 산문 처리량 기준은 네 round 중 세 round에서 충족하며, 넘겨받은 step은 decode-graph replay가 아님)
**언어**: Rust, Markdown
**위험도**: 중간 (Qwen4-35B-A3B DFlash burst가 사용하는 state가 바뀌고, 한 요청 안에서 sequence가 burst와 classic decode batch 사이를 오갈 수 있음. Metal이 아닌 환경에만 적용되며 다른 target과 Metal은 그대로)

## 요약

Metal이 아닌 환경에서 Qwen4-35B-A3B DFlash burst는 이제 sequence의 scheduler 소유 layer state 위에서 실행됩니다. 두 번째 chat turn은 prompt-cache prefix를 채택한 뒤에도 drafting을 하고(기준 binary의 DFlash 서버는 이 turn에서 아무것도 cache하지 못했습니다), width policy가 요청하는 classic run은 scheduler의 decode tick이 처리하며 이 tick이 drafter가 읽는 hidden row도 함께 수집합니다. GB10에서 교차 실행한 네 round 동안 영어 산문 prompt는 classic decode 대비 +1.6, -4.5, +2.5, -1.1%였고 null floor는 1.0~4.5%였으며, 코드 prompt는 +12.5~+30.8%였습니다. 측정한 binary의 DFlash 응답 20개는 모두 classic과 byte 단위로 같습니다. 11절과 12절의 리뷰 수정 뒤에 최종 코드로 다시 한 실제 서버 확인(13절)에서도 byte 단위로 같습니다. 넘겨받은 step은 일반 decode tick입니다. 이 계열은 어떤 서버에서도 decode graph를 replay하지 않으므로 issue가 지목한 메커니즘은 여기에 존재하지 않습니다. Metal과 ROCm에서는 측정하지 않았습니다.

## 1. 문제

B = 1 DFlash burst는 요청마다 자기 cache를 새로 만들었습니다. scheduler는 이 cache를 읽을 수 없었고, GB10의 Qwen4-35B-A3B에서 세 가지 결과가 따랐습니다.

- prompt-cache prefix를 채택한 요청은 classic decode로 넘어갔습니다. 새 cache에는 그 prefix가 없기 때문입니다.
- burst는 prompt-cache snapshot을 저장하지 않았으므로, burst가 처리한 대화의 다음 turn에는 채택할 prefix가 없었습니다. 기준 binary에서 DFlash 서버의 두 번째 chat turn은 `cached_tokens: 0`을 보고했고, drafter가 없는 서버는 두 시험 대화에서 55와 45를 보고했습니다.
- acceptance-aware width policy(#4400)가 요청하는 classic step은 round loop 안에서 rollback capture와 drafter tap capture가 붙은 한 row짜리 verify forward로 실행됐습니다. #4438은 Qwen4 산문을 classic decode 대비 +0.5%에서 -5.9% 사이로 남겼고, 남은 원인으로 이 step을 지목했습니다.

issue는 이 step의 비용을 decode-graph replay 때문이라고 보았습니다. scheduler의 decode step에는 있고 burst의 cache로는 쓸 수 없다는 것입니다. 이 계열에서는 그 설명이 맞지 않습니다. 3절을 보십시오.

## 2. 변경 내용

| 변경 | 내용 |
|---|---|
| sequence의 layer state 위에서 도는 burst | Metal이 아닌 환경에서 `run_dflash_burst`는 `BurstContext::layer_state`, 즉 native MTP adapter와 classic decode가 쓰는 pool row 위에서 `Qwen4ExpSequenceDFlashTarget`을 구동합니다. prefill, verify, rollback은 burst 소유 target의 forward를 layer cache에 대해 generic하게 만든 것이므로, verify block은 여전히 exactness probe가 측정하는 forward입니다. Metal과 offline CLI는 `Qwen4ExpDFlashCache`를 유지합니다. |
| 채택한 prefix에서 시작 | `dflash_prefill_for_sequence`는 `prefill_start_offset` 뒤의 prompt suffix만, classic prefill이 나누는 조각대로 forward하고, 수집한 row 앞에 몇 row가 있는지 drafter에 알립니다. `dflash_burst_would_engage`와 `run_dflash_burst`는 하나의 조건(`dflash_adopted_prefix_reusable`)으로 prefix를 받아들입니다. prompt 전체를 덮는 prefix는 여전히 classic decode로 갑니다. |
| prompt-cache snapshot | burst는 MTP burst가 받는 capture를 받습니다(`legacy_burst_takes_prefill_capture`). 그래서 chat turn은 history 경계 snapshot을, 첫 turn은 prompt 끝 snapshot을 classic prefill처럼 저장합니다. 종료 시에는 #3794와 #3934의 burst donation 규칙을 따릅니다. |
| 마지막 round의 rollback | round 도중에 끝난 run은 그 round에서 거부된 row를 cache에 남겼습니다. cache를 버리는 burst에서는 드러나지 않던 문제입니다. `SpeculativeTarget::rolls_back_final_round`가 켜지면 loop는 bonus row와, 그 round가 마지막 token 전까지 낸 token마다 한 row만 남기므로 state는 classic decode가 forward한 내용과 같아집니다. loop 안의 classic run이 요청을 끝낼 때에도 이미 걸어 둔 pipelined step을 rollback합니다(11절). 기본값은 `false`이고 sequence target만 `true`입니다. |
| classic handoff | `DFlashGenerator::set_classic_handoff`가 켜져 있으면, logprobs가 없는 greedy run은 policy가 네 step 이상의 classic run을 요청할 때 `ClassicHandoff { steps, resumes }`와 함께 loop에서 돌아옵니다(step 시간을 재는 첫 run은 loop에 남습니다). probe되지 않은 width로 좁아진 꼬리와 token budget이 끝내는 run은 `resumes`가 `false`이므로, decode step이 drafter row를 수집하지 않습니다. `resume_observed`는 호출자가 만든 token과 hidden row에서 이어 가고, `abandon_suspended`는 호출자가 끝낸 run을 닫습니다. |
| scheduler handback | `begin_dflash_handback`는 sequence를 decoding row로 active batch에 넣고, 멈춘 loop와 drafter는 `DFlashHandback`에서 기다립니다. tick마다 `service_dflash_handback`이 row가 요청된 run을 다 decode했는지 보고 burst를 재개합니다. 다른 요청이 worker를 같이 쓰면 그 row는 classic으로 남습니다. 대기 요청은 batch에 자리가 있거나 row를 preempt할 수 있을 때만 셉니다(`handback_shares_worker`, 12절). finalize log의 burst 시간은 burst 자신의 segment만 세고 사이의 classic run은 세지 않습니다(`BurstHold`). batch에서 끝난 row는 `finalize_completed`가 마무리하며, 이때 session을 닫아 응답의 drafter counter와 `DFlash diagnostics` 줄을 냅니다. session이 대기 중일 때 도착한 요청은 classic으로 decode합니다. |
| 넘겨받은 step의 hidden row | session이 기다리는 동안 row의 decode step은 tap이 붙은 forward를 실행해 step마다 drafter row를 보관합니다(`Qwen4ExpModel::start_decode_taps`). 같은 forward의 곁가지입니다. burst는 넘겨받은 token마다 한 row를 가지고 재개하므로 drafter의 context는 loop의 classic step이 만들었을 context와 같습니다. |
| kill switch | `MLXCEL_DFLASH_CLASSIC_HANDOFF=0`은 모든 classic step을 round loop 안에 둡니다. burst는 여전히 pool state 위에서 돌고, 채택한 prefix에서 시작합니다. |

## 3. 넘겨받은 step은 decode-graph replay가 아니다

`Engine::graph_rows`는 모든 layer의 state가 paged pool에 있는 row만 decode-graph step으로 받아들입니다. Qwen4-35B-A3B는 `Recurrent`와 `KvWithAux` layer를 가지므로 해당하는 row가 없습니다. GB10에서 drafter가 없는 서버는 `mlxcel_batch_decode_steps_total 158`에 `mlxcel_batch_decode_graph_captures_total 0`, `mlxcel_batch_decode_graph_replays_total 0`을 보고합니다(두 turn round의 classic arm마다 1115 step에 replay 0). 따라서 issue가 `MLXCEL_DECODE_GRAPHS=0`으로 측정한 36.8 대 35.48 tok/s에는 다른 원인이 있으며, 그 원인은 찾지 않았습니다.

넘겨받은 step이 아끼는 것은 round loop 안의 classic step이 decode step보다 더 하는 일, 즉 verify 형태의 forward와 rollback capture입니다. `decode_graph_tick`의 dispatch gate는 바꾸지 않았습니다. 지금 풀면 시험할 수 없는 코드가 되고, 이 계열의 state가 pool 기반이 되면 다시 봐야 합니다.

## 4. 측정

GB10(sm_121, driver 580.196.07), `main`의 `ece3a4f27`을 merge한 branch의 `mlxcel-server`, `qwen4-35b-a3b-oq4e-mtp`와 `qwen4-35b-a3b-dflash2`, width 3, `--ctx-size` 없음, `temperature: 0`, `max_tokens: 256`, 96 token warm-up 뒤 코드 prompt와 산문 prompt, arm마다 새 서버, arm 순서는 classic A, DFlash, `MLXCEL_DFLASH_CLASSIC_HANDOFF=0`인 DFlash, classic B입니다. tok/s는 completion token 수를 요청 wall time으로 나눈 값입니다. delta는 같은 round의 두 classic arm 평균에 대한 paired 값이고, null은 (B - A)를 그 평균으로 나눈 값입니다. host는 공유 장비입니다. 이 round들 동안 1분 load average는 7~8(20 core)이었고, 각 round는 10 아래로 내려오기를 기다린 뒤 시작했습니다.

| Round | Prompt | Classic A | Classic B | Null % | DFlash | Delta % | Acceptance | Round 수 (classic, handed) | Handoff 없음 | Delta % | 동일 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | code | 34.61 | 34.25 | -1.0 | 44.51 | +29.3 | 0.75 | 111 (11, 8) | 39.95 | +16.0 | 예 |
| 1 | prose | 34.52 | 36.10 | +4.5 | 35.87 | +1.6 | 0.54 | 210 (145, 142) | 33.98 | -3.8 | 예 |
| 2 | code | 34.83 | 35.16 | +0.9 | 45.46 | +29.9 | 0.77 | 112 (11, 8) | 39.24 | +12.1 | 예 |
| 2 | prose | 35.75 | 36.65 | +2.5 | 34.56 | -4.5 | 0.46 | 229 (196, 193) | 35.42 | -2.1 | 예 |
| 3 | code | 34.13 | 34.25 | +0.3 | 38.46 | +12.5 | 0.76 | 184 (131, 128) | 37.47 | +9.6 | 예 |
| 3 | prose | 35.62 | 35.26 | -1.0 | 36.31 | +2.5 | 0.56 | 209 (151, 148) | 34.87 | -1.6 | 예 |
| 4 | code | 34.14 | 32.61 | -4.6 | 43.65 | +30.8 | 0.76 | 124 (35, 32) | 45.12 | +35.2 | 예 |
| 4 | prose | 35.90 | 34.36 | -4.4 | 34.75 | -1.1 | 0.47 | 207 (155, 152) | 33.93 | -3.4 | 예 |

handoff가 있을 때 산문은 classic 대비 평균 -0.4%, 없을 때는 -2.7%입니다. 산문에서 넘겨받은 step은 27.4~28.3 ms였습니다(handed 시간을 handed step 수로 나눈 값이며 scheduler tick 포함). classic 서버가 256 token과 49 token prompt 요청에 7149 ms를 쓴 것으로 보면 그 step은 27 ms 근처입니다.

## 5. 채택한 prefix와 byte 동일성

두 turn round(각 prompt 뒤에, 응답을 history에 넣은 후속 질문), 최종 binary, host load 30~38이므로 처리량은 싣지 않습니다.

- 두 번째 turn의 `usage.prompt_tokens_details.cached_tokens`: DFlash 서버에서 55(코드)와 45(산문)로, 두 classic 서버와 같습니다. 기준 binary의 DFlash 서버는 둘 다 0이었습니다.
- 두 번째 코드 turn에 대한 DFlash 서버 log: `DFlash diagnostics block_size=3 rounds=177 proposed_tokens=126 accepted_tokens=78 acceptance_rate=0.6190476190476191 emitted_per_verify=1.4406779661016949 zero_accept_rounds=115 partial_accept_rounds=8 full_accept_rounds=54 classic_steps=89 handed_classic_steps=86 handed_classic_ms=2688.875617`. 두 번째 산문 turn: `rounds=191 proposed_tokens=117 accepted_tokens=64 ... classic_steps=121 handed_classic_steps=118`.
- 최종 binary의 DFlash 응답 20개 중 20개에서 `choices[0].message`가 classic 서버와 같습니다. 표의 16개(두 DFlash arm)와 두 turn round의 4개이며, prefix를 채택한 turn을 포함합니다. 이 branch의 이전 단계에서 얻은 응답 28개(두 turn round와 timing round)도 모두 같았습니다.

## 6. 테스트와 revert run

- `mlxcel-core`, `round_loop_handoff_tests`(6개): state가 "입력받은 token 목록"인 token-chain target에서, 긴 classic run이 넘어갔다가 호출자의 row와 함께 재개되고, drafter의 context는 row를 하나도 잃지 않으며, 모든 handoff 시점과 종료 시점의 state는 마지막 token을 뺀 모든 확정 token이고, probe되지 않은 꼬리는 재개 없이 넘어가며, 맞지 않는 hidden row는 거부되고 run은 멈춘 채 남으며, 마지막 round는 state를 유지하는 target에서만 rollback됩니다.
- `qwen4_exp_dflash_sequence_tests`(4개), 작은 `qwen4_exp` fixture의 dense와 packed: sequence target의 prefill, verify, rollback, step이 burst 소유 target과 같은 byte를 냅니다. 채택한 prefix에서 시작한 prefill은 suffix만 forward하고 cold prefill의 logits, tap, state에 도달합니다. snapshot capture는 제 위치에서 수집됩니다. 대기 중인 sequence의 classic decode step은 logits를 바꾸지 않으면서 loop의 classic step이 수집하는 row를 수집합니다.
- `scheduler_dflash_handback_tests`(5개), 같은 fixture를 scripted drafter와 함께 scheduler 뒤에 두고, 각각 drafter 없는 scheduler와 token 단위로 비교: burst의 classic 꼬리가 scheduler batch에서 decode됩니다. classic prefix를 채택한 turn도 drafting을 합니다. burst는 다음 burst가 이어받는 history snapshot을 저장합니다. 항상 맞는 drafter와 항상 틀리는 drafter 모두에서 모든 경로가 classic decode를 재현합니다. handback 중에 도착한 요청은 그 옆에서 decode됩니다.
- `dflash_pooled_tests`(4개): 어떤 target이 pooled burst를 쓰는지, kill switch, routing 조건.

Revert run: scheduler 테스트 다섯 개를 `main`의 root crate 구현(자기 cache 위에서 도는 burst. `speculative_burst.rs`, scheduler 파일들, `qwen4_exp*.rs`를 `origin/main`에서 checkout했고, 서버가 요청하지 않으면 handoff가 꺼져 있는 새 `mlxcel-core`는 그대로 둠)에 대해 build했습니다. 네 개가 실패하고 하나가 통과합니다. `the_classic_tail_of_a_burst_decodes_in_the_scheduler_batch`(`the burst hands its sequence to the decode batch`, left 0, right 1), `a_turn_that_adopts_a_classic_prefix_still_drafts`(`the turn with an adopted prefix drafts`), `a_burst_stores_the_history_snapshot_the_next_burst_resumes_from`(`the burst stores the history snapshot`, left 0, right 1), `a_request_arriving_during_a_handback_decodes_beside_it`(`the first request is handed back`, left 0, right 1)가 실패합니다. `every_path_of_a_pooled_burst_reproduces_classic_decode`는 거기서도 통과하며, 그래야 맞습니다. 이전 burst도 exact했기 때문입니다. branch에서는 다섯 개 모두 통과합니다. 나머지 새 테스트는 `main`에 없는 함수를 호출합니다.

## 7. 채택하지 않은 방법

| 방법 | 이유 |
|---|---|
| 넘겨받은 step만큼 drafter context에 구멍을 두고, 재시도 전에 loop의 classic step 두 개를 실행 | 부하가 있는 host에서 세 round: loop의 classic step으로 0.84, 0.75, 0.45였던 acceptance가 0.67, 0.60, 0.36으로 떨어졌고, 약한 재시도마다 policy가 더 물러났으며, handoff arm은 여섯 cell 중 다섯에서 handoff 없는 arm보다 느렸습니다. 대신 decode step이 row를 수집합니다. |
| row를 lazy하게 두었다가 burst가 재개될 때 평가 | 긴 run의 row가 작은 kernel 수천 개짜리 commit 하나로, policy가 시간을 재는 첫 drafted round 안에서 device에 올라갑니다. 각 row는 자기 step과 함께 제출합니다. |
| 넘겨받은 row에 decode graph 적용 | 이 계열에서는 불가능합니다(3절). |
| 넘겨받은 row에 output thread 적용 | output thread는 요청의 detokenizer를 가져가며, burst가 재개될 때 돌려줄 방법이 없습니다. 그래서 DFlash 서버는 전처럼 inline으로 stream합니다. |
| Metal에서 pooled burst | 측정하지 않았습니다. Metal은 burst 소유 cache를 유지하고 채택한 prefix를 거부합니다. |

## 8. 기준

| 기준 | 결과 |
|---|---|
| temperature 0 출력이 classic과 byte 단위로 동일 | 충족: 20개 중 20개. |
| prefix를 채택한 두 번째 chat turn이 `DFlash diagnostics`를 기록 | 충족(5절). |
| 산문이 classic의 null-arm floor 안 | 네 round 중 세 round. round 2는 floor 2.5%에 대해 -4.5%이며, 그 round에서 policy는 acceptance 0.46으로 33 round를 drafting했습니다. 변경 전에는 같은 비교가 네 round 중 두 round에서 실패했습니다(#4438). |
| 테스트가 handback과 채택한 prefix를 다루고 현재 코드에서 실패 | 6절. |
| 넘겨받은 step이 decode graph를 replay | 이 계열에는 해당하지 않습니다(3절). |

## 9. 검증

GB10, release test binary, `--test-threads=1`, `MLX_ENABLE_TF32=0`, `gpu-lock` 아래, merge한 tree에서: root filter `dflash_handback` 5, `dflash_pooled` 4, `qwen4_exp` 333, `dflash` 101, `speculative` 254, `mtp_policy` 72, `scheduler_burst` 39, `scheduler_mtp_known_slower` 3, `scheduler_startup_probe` 5, `scheduler_token_only` 4, `scheduler_prompt_cache` 53, `scheduler_model_owned` 32, `scheduler_dflash` 15가 모두 통과했습니다(`--skip honest`). `mlxcel-core` filter `drafter::`는 461개 통과, 2개 ignored입니다. `cargo clippy --release --features cuda --lib --tests -- -D warnings`는 깨끗합니다. clippy가 `dflash_handback.rs`에서 `matches!`로 바꾸라고 한 곳 하나는 위 테스트 실행 뒤에 고쳤고, 그 clippy 실행이 compile했습니다. `cargo fmt`, `make verify-used-by`, `verify-env-var-docs`, `verify-report-layout`, `verify-reports-index`, `scripts/ci/check_cross_repo_refs.py`가 통과합니다. 실행하지 않은 것: Metal, ROCm, 전체 `make verify-test-cuda` suite.

## 10. 후속 작업

- Metal에서 측정한 뒤 pooled burst 적용.
- policy가 손익분기 수준의 acceptance로 계속 drafting하는 곳(round 2)에서는 산문이 여전히 손해를 봅니다. 이는 classic step이 아니라 width policy의 결정입니다.
- burst가 넘긴 row는 output thread를 쓸 수 없습니다. 넘겨받은 step은 classic 서버의 step과 길이가 비슷하므로 얻을 것은 작습니다.
- `speculative_burst.rs`는 handback 진입점만큼 커졌고, 이미 넘어 있던 파일 크기 지침을 더 넘었습니다.

## 11. 리뷰 수정

구현 리뷰에서 `main`의 `e232bee4c`를 branch에 병합했습니다. 여기에는 #4458이 들어 있습니다. #4458은 thinking budget이 바꿔 넣은 첫 token을 기록하고, burst가 그 token까지 닿는 prompt-cache 항목을 donate하지 못하게 합니다. branch의 B = 1 종료 helper는 이 값을 전달하고, burst가 decode batch에 넘긴 row는 바뀐 token이 없는 것으로 donate합니다. handoff는 thinking budget과 reasoning control이 없는 row에만 일어나기 때문입니다. 리뷰는 다음 세 가지도 고쳤습니다.

| 발견 사항 | 수정 |
|---|---|
| token budget이 중간에 끊는 policy classic run이 `resumes: true`로 넘겨져, decode tick이 남은 step마다 drafter row를 수집하고 평가한 뒤 읽지 않고 버렸음 | unprobed tail처럼 `resumes: false`로 넘김 |
| 새 `run_observed`가 suspend된 run의 `LoopState`를 그대로 두어, 이후 `resume_observed`가 서로 관계없는 두 run을 이어 붙일 수 있었음 | `reset_run_state`가 suspend 상태를 끝냄 |
| round loop 안의 classic run이 EOS나 stop으로 끝날 때 이미 다음 pipelined step을 걸어 두었고, 그 step이 마지막 token을 scheduler 소유 state에 forward했음. 그 결과 생성 종료 donation이 state offset 불일치로 거절됐음 | state를 유지하는 target에서는 걸어 둔 step을 rollback해 그 row를 하나도 남기지 않음(한 row block의 `accepted == -1`). 자기 cache를 쓰는 target은 그대로 |

새 테스트: `round_loop_handoff_tests`의 `a_classic_run_the_budget_ends_is_handed_without_a_resume`, `a_fresh_run_ends_a_suspended_one`, `a_classic_run_that_ends_on_eos_leaves_the_state_classic_decode_leaves`, 그리고 작은 `qwen4_exp` fixture 위의 `a_one_row_step_rolls_back_to_the_state_before_it`. 세 handoff 테스트는 각각 해당 수정을 되돌리면 실패하고(`drafter::dflash`: 232 통과, 3 실패), 수정이 있으면 통과합니다.

병합한 tree는 GB10에서 `a_replaced_token_ends_the_stored_kv_before_it`(#4458)도 실패했습니다. 이 테스트의 synthetic Gemma 4 model은 CUDA에서 block-vs-chain exactness probe가 거절되므로, 요청이 classic decode로 처리되어 테스트가 확인하려는 donation에 닿지 못했습니다. 테스트를 바꾸지 않고 `MLXCEL_MTP_ALLOW_INEXACT=1`로 돌리면 통과했고, 이제 테스트는 paged slab budget 테스트처럼 그 model과 width의 판정을 미리 넣습니다. handoff 테스트의 assertion 하나도 `-p mlxcel-core --tests`에서 `clippy::int_plus_one`에 걸리지 않게 고쳤습니다.

리뷰 후 검증은 GB10에서 release test binary, `--test-threads=1`, `MLX_ENABLE_TF32=0`, `gpu-lock` 아래에서 했습니다. core `drafter::` 464 통과. root `dflash_handback` 5, `dflash_pooled` 4, `scheduler_dflash` 15, `qwen4_exp` 334, `dflash` 102, `speculative` 256, `scheduler_burst` 44, `finish_step` 13, `scheduler_prompt_cache` 53, `mtp_policy` 72, `scheduler_model_owned` 32, `scheduler_paged_slab` 16, `scheduler_paged_sliding` 10 통과, 실패 없음. `cargo clippy --release --features cuda --lib --tests -- -D warnings`는 root package와 `-p mlxcel-core` 모두 통과합니다. Metal, ROCm, 전체 `make verify-test-cuda`와 실제 서버 실행은 이 수정 뒤에 다시 하지 않았습니다.

## 12. 보안 및 성능 리뷰

보안·성능 리뷰는 요청 사이의 누출을 찾지 못했습니다. park된 세션은 sequence id로 찾고, preemption은 그 id를 새로 바꿉니다. drafter는 worker의 slot으로 돌아갈 때 reset되고, run이 시작될 때마다 다시 bind와 reset을 거칩니다. 수집한 drafter row는 세션이 끝나는 모든 경로에서, 그리고 sequence 상태와 함께 버려집니다. burst의 prefill은 snapshot을 classic과 같은 insert 경로로, 요청 자신의 prompt-cache context 아래에 저장하고, decode batch에서 끝난 row는 state offset이 뒷받침하는 key로만 donate합니다. burst가 저장한 history snapshot을 채택한 Mirostat turn은 classic server의 snapshot에서 decode하는 것과 같은 token을 냅니다. park된 세션이 없으면 decode tick이 더하는 일은 tick마다, 그리고 끝난 row마다 `Option` 검사 하나와, 이 family에서 row step마다 tap map이 비었는지 보는 검사 하나입니다. 리뷰는 다음 작은 문제 넷을 고쳤습니다.

| 발견 사항 | 수정 |
|---|---|
| batch에 들어올 수 없는 대기 요청(`--enable-preemption` 없는 단일 slot)도 park된 row를 classic decode에 묶어 두어, row는 남은 생성 동안 drafting을 잃었고 대기 요청은 어차피 그 row를 기다렸음 (MEDIUM) | `handback_shares_worker`는 batch에 자리가 있거나 row를 preempt할 수 있는 대기 요청만 셈 |
| 재개된 burst의 finalize log에서 `burst_wall_ms`, `burst_active_ms`, `slices`가 다른 row를 막지 않는 decode batch의 classic run까지 burst 시간으로 셈 (LOW) | `BurstHold`가 burst의 segment마다 기록하고, 종료 시 가장 긴 segment, 합, 개수를 보고함 |
| sequence의 layer state를 찾지 못한 재개가 세션의 drafter를 돌려주지 않고 요청을 실패시켜, 다음 요청이 drafter를 디스크에서 다시 읽게 됨 (LOW, 방어 경로) | 세션을 먼저 닫음 |
| `pooled_dflash_target`의 `Used by:`가 존재하지 않는 decode-graph gate를 적고 handback 호출자를 빠뜨림 (LOW) | 바로잡음 |

`scheduler_dflash_handback_tests`에 새 테스트 `a_classic_turn_resumes_from_the_snapshot_a_burst_stored`, `a_handed_back_row_the_client_leaves_returns_the_drafter_and_its_slot`, `a_handed_back_row_preempted_from_the_batch_closes_its_session`, `a_resume_without_the_sequence_state_returns_the_drafter`, `a_waiter_that_cannot_join_the_batch_does_not_keep_the_row_classic`를, `speculative_burst_tests`에 `a_handed_back_burst_reports_the_worker_time_of_its_segments`를 더했습니다.

고치지 않은 것: 넘겨진 run 도중 다른 요청이 worker를 함께 쓰다가 run이 끝나기 전에 떠나면, 재개가 보고하는 classic 시간에 그 요청의 작업이 들어가 width policy가 부풀려진 classic step 비용을 한 번 받습니다(가중치 0.3의 지수 평균이며, 다음 classic run이 다시 잽니다). 이런 run의 시간을 어떻게 잴지(표본을 버릴지, row가 혼자 decode한 tick에서 외삽할지, row를 classic에 둘지)는 따로 정할 일이라 후속으로 남깁니다.

검증은 GB10(CUDA, sm_121)에서 release lib test binary로 `MLX_ENABLE_TF32=0 --test-threads=1 --skip honest`를 붙여 했습니다. `dflash_handback` 10 통과, `dflash_pooled` 4, `scheduler_dflash` 20, `qwen4_exp` 334(무시 5), `dflash` 107(무시 11), `speculative` 257(무시 8), `scheduler_burst` 44, `scheduler_prompt_cache` 53, `mtp_policy` 72, `scheduler_model_owned` 32, 실패 없음. sharing 규칙과 drafter 반환을 되돌리면 `a_waiter_that_cannot_join_the_batch_does_not_keep_the_row_classic`와 `a_resume_without_the_sequence_state_returns_the_drafter`가 실패합니다. `cargo clippy --release --features cuda --lib --tests -- -D warnings`는 root package에서 통과합니다(이 수정은 `mlxcel-core`를 바꾸지 않음). Metal, ROCm, 전체 `make verify-test-cuda`와 실제 checkpoint 서버 실행은 이 수정 뒤에 다시 하지 않았습니다.

## 13. 최종 코드의 실제 서버 확인

11절과 12절의 수정이 park된 row가 재개되는 조건을 바꿨으므로, `945fb9ecf`로 `mlxcel-server`를 다시 build해(이 절을 더하는 commit은 테스트와 문서만 바꿉니다) GB10에서 한 번 확인했습니다. `gpu-lock`을 한 번 잡고 classic 서버, 그다음 DFlash 서버를 각각 새로 띄웠으며, checkpoint, flag, prompt는 4절과 같고 `--ctx-size` 없음, `temperature: 0`, 256 token, prompt마다 두 turn입니다. 정확성 확인이며, host가 compile 중이었으므로 처리량은 비교하지 않습니다.

| Prompt | Turn | `choices[0].message`가 classic과 동일 | `cached_tokens` classic / DFlash | DFlash `rounds` / `handed_classic_steps` |
|---|---|---|---|---|
| code | 1 | 예 | 0 / 0 | 133 / 48 |
| code | 2 | 예 | 55 / 55 | 155 / 16 |
| prose | 1 | 예 | 0 / 0 | 218 / 159 |
| prose | 2 | 예 | 45 / 45 | 175 / 64 |

round 수와 handed step 수는 각 요청의 `DFlash diagnostics` 줄에서 읽었습니다. 두 번째 turn 모두 prefix를 채택하고 drafting을 했으며 classic run을 decode batch에 넘겼습니다.

같은 작업에서 pooled burst의 prompt 끝 capture를 다루는 `a_burst_stores_the_prompt_end_of_a_request_without_a_history_boundary`(`scheduler_dflash_handback_tests`)를 더했습니다. release lib test binary, `MLX_ENABLE_TF32=0 --test-threads=1 --skip honest`, `gpu-lock` 아래에서 `dflash_handback` 11 통과, `dflash_pooled` 4, `scheduler_dflash` 21, `qwen4_exp` 334(무시 5), `speculative` 257(무시 8), `scheduler_burst` 44이며 실패는 없습니다. `cargo clippy --release --features cuda --lib --tests -- -D warnings`는 root package와 `-p mlxcel-core` 모두 통과합니다. Metal, ROCm, 전체 `make verify-test-cuda` suite는 실행하지 않았습니다.
