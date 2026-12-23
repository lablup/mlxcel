# PR #4295 - CUDA에서 Qwen4 (qwen4_exp) MTP 드래프팅 실행

**날짜**: 2026-12-23
**상태**: 완료 (#4228 종료, CUDA의 Qwen4 DFlash는 #4291에서 다룹니다)
**언어**: Rust (모델, 서버 스케줄러, CLI, 벤치, 테스트), Markdown
**위험도**: 중간 (`qwen4_exp`의 verify, rollback, 서버 MTP prefill이 모든 백엔드에서 바뀝니다. classic decode와 prefill은 기존 호출을 그대로 쓰고, Metal은 precise 커널과 단일 호출 projection을 유지합니다)

## 요약

Qwen3.8-Flash-Next와 Qwen4-35B-A3B (`qwen4_exp`)의 MTP 드래프팅과 prompt lookup은 Metal에서만 동작했습니다. 이제 CUDA에서도 Metal과 같은 계약으로 동작합니다. temperature 0에서 응답이 classic decode와 바이트 단위로 같고, block-vs-chain exactness probe가 모든 블록 폭을 판정합니다. 리뷰에서 서버의 MTP prefill이 classic 서빙과 다른 지점에서 잘려 GB10에서 temperature 0 응답이 달라지는 문제와, legacy MTP burst가 probe를 한 번도 확인하지 않는 문제를 찾았고, 둘 다 이 PR에서 고쳤습니다. 두 번째 리뷰에서 같은 서버의 후속 chat 턴이 여전히 다르다는 점을 찾았습니다. MTP 턴이 classic 턴과 다른 snapshot 구성을 prompt cache에 남겼기 때문이며, 이제 MTP prefill이 classic 서빙이 저장하는 snapshot을 capture합니다. 이어진 보안 및 성능 리뷰에서 심각도 낮은 비용 두 가지(분할 조각을 쌍마다 이어 붙이던 것, 쓰지 않는 대상에도 legacy burst가 prompt prefix를 복사하던 것)를 찾았고 둘 다 고쳤습니다.

## 1. 문제 정의

- Metal 전제 조건 다섯 곳이 Qwen4 MTP를 CUDA에서 막고 있었습니다: `mtp_exactness_allows`, CLI의 `--draft-model`과 `--prompt-lookup` 거부, 서버 burst decline, 벤치.
- Metal이 아닌 백엔드에서는 verify 블록이 GatedDeltaNet 재귀를 chunked scan으로 실행했고, 그 float32 상태는 T번의 단일 decode step과 반올림이 다릅니다. 그래서 블록 결과가 chain과 바이트 단위로 같지 않았습니다.
- GB10 (sm_121)의 CUDA quantized matmul은 `M * B < 8`일 때만 행별로 정확한 multirow `qmv`를 쓰고, 그보다 넓으면 `qmm_sm80`으로 넘어갑니다. dense projection은 K개 행을 `gemm` 한 번으로 처리하지만 decode는 `gemv`를 씁니다.
- 리뷰에서 찾은 문제: classic 스케줄러는 chat 프롬프트를 prompt-cache snapshot 경계(system root, history boundary, checkpoint)에서 자르지만, Qwen4 MTP adapter는 suffix를 한 조각으로 prefill했습니다. Metal이 아닌 백엔드에서는 조각마다 별도의 chunked scan이므로 두 프롬프트 상태가 달라졌습니다.

## 2. 기술적 선택과 그 이유

| 주제 | 결정 | 이유 |
|------|------|------|
| verify와 rollback의 재귀 | forward가 decode-equivalent(`capture.is_some()`)일 때 `preserve_precision`과 함께 `gated_delta_update_chain_parity_with_options` 사용 | ops fallback에서 32행 이하 블록은 decode와 같은 fused 단일 step으로 실행됩니다. Metal에서는 precise 커널이 먼저 선택되고 이 플래그를 읽지 않습니다. prefill은 `gated_delta_update_precise`를 유지합니다. |
| 32보다 넓은 폭 | Metal이 아닌 백엔드에서 probe가 `NotRun` 반환 | 순차 경로는 32행까지이고 더 넓은 블록은 chunked scan을 타므로 dispatch가 거절합니다. |
| quantized verify projection | Metal이 아닌 백엔드에서 최대 7행 묶음(`verify_rows_projection`) | sm_121에서 측정한 값입니다. 다른 CUDA GPU는 dispatch가 다르므로(9.x는 2행부터 `qmm_sm90`, 10.x는 `affine_qmv_tc`) 그곳에서는 probe가 판정합니다. |
| dense verify projection | Metal이 아닌 백엔드에서 행마다 한 번씩 호출, dense tied LM head 포함 | decode의 `gemv`와 맞춥니다. NVFP4 팩은 routed expert를 뺀 모든 projection이 dense입니다. |
| 서버 MTP prefill | tick-slice 시작과 legacy burst에서 `with_prefill_boundary(snapshot_splits)`를 넘기고 `PrefillPlan::with_prefix`로 계획 | Qwen 3.5, Nemotron-H, Mellum, Gemma 4 adapter가 따르는 규칙과 같습니다(#2160, #3922). |
| legacy burst | `run_mtp_burst`가 모든 family에 대해 `mtp_capable_target`을 확인하고 classic decode로 decline | slice 시작은 이미 확인하고 있었고, legacy 경로는 probe를 warm-up만 하고 결과를 무시했습니다. |
| Qwen4의 DFlash | `metal_is_available() && mtp_exactness_allows(..)` | CUDA의 DFlash는 #4291에서 다룹니다. 명시적 확인으로 Metal이 아닌 백엔드에서 계속 거절합니다. |
| MTP 턴의 prompt-cache snapshot | prefill이 history boundary에서 `PrefillCapture`를 받고(#3922), boundary가 없는 요청이면 prompt end에서 받습니다. prompt-end capture는 classic의 `Completion` 항목으로 저장하고 종료 시 end-of-generation 항목을 donate하지 않습니다. prompt end는 Qwen4에만 적용하며 tick slice와 legacy burst 모두에 적용합니다 | classic 서빙은 그런 요청의 prompt end를 저장하고 end-of-generation 항목은 저장하지 않습니다(#3040). verify와 rollback이 쓴 end-of-generation 항목이 #1144 warm-up이 찾는 가장 긴 prefix가 되어 다음 턴이 다른 상태에서 이어졌습니다. 다른 capture 계열은 #3934 동작을 유지합니다. |
| 분할 조각 결합 | verify 행 묶음, MoE shared-expert verify 루프, 분할 MTP prefill이 조각을 모아 `concatenate_many`를 한 번 호출 (`5ee03250c`) | 쌍마다 이어 붙이면 K-1개의 op가 매번 그때까지 모은 것을 전부 복사했습니다. 결합 결과의 바이트는 같습니다. |
| legacy burst capture | `legacy_burst_takes_prefill_capture`가 성립할 때만 생성: MTP dispatch의 Qwen4 대상 (`3ddf5661e`) | 다른 legacy 분기는 capture를 adapter에 넘기지 않으므로 요청마다 prompt prefix를 복사하고도 채워지지 않았고, history boundary가 없는 DFlash 요청은 prompt end가 저장된 것으로 기록됐습니다. tick slice는 바뀌지 않았습니다. |

## 3. 리뷰 결과

| 항목 | 심각도 | 상태 |
|------|--------|------|
| 서버 MTP prefill이 classic snapshot 경계에서 잘리지 않아 GB10에서 두 dispatch 모두 temperature 0 코드 재작성 응답이 classic과 달랐음 | High | 수정 (`79e5d93a1`) |
| legacy burst(`MLXCEL_MTP_TICK_SLICE=0`)가 exactness gate를 확인하지 않았음 | High | 수정 (`cb5f8725f`) |
| 테스트가 sm_121 측정값을 모든 CUDA GPU에서 assert했음 | Medium | 수정 (`cb5f8725f`, `verify_row_groups_measured_exact`) |
| NVFP4 섹션이 여전히 MTP 드래프팅을 Metal 전용으로 적고 있었음 | Medium | 수정 (`cb5f8725f`) |
| fused GDN 분기에서 classic s = 1 decode가 verify-row 헬퍼를 거쳤음 | Low | 수정 (`cb5f8725f`) |
| dense tied LM head가 Metal이 아닌 백엔드에서 한 번의 호출로 실행됐음 (Codex 리뷰도 지적) | Low | 수정 (`cb5f8725f`) |
| 7행 주장, `MLXCEL_GDN_CHAIN_PARITY`, legacy burst, `Used by` 주석의 문서 범위 | Low | 수정 (`cb5f8725f`, `79e5d93a1`) |
| tied head 행, DFlash 전제 조건, 분할 prefill 테스트 부재 | Low | 수정 (`cb5f8725f`, `79e5d93a1`) |
| 같은 서버에서 이전 MTP 턴이 저장한 prompt-cache 항목으로 이어지는 후속 chat 턴이 classic 서버의 후속 턴과 다름 | High | 수정 (`ecc29432f`) |
| verify 행 묶음, shared-expert verify 루프, 분할 MTP prefill이 조각을 쌍마다 이어 붙였음 (K-1개 op, O(K^2) 행 복사) | Low | 수정 (`5ee03250c`) |
| Qwen4 MTP 분기만 쓰는 prefill capture를 legacy burst가 모든 capture 계열에 생성했음 | Low | 수정 (`3ddf5661e`) |
| legacy burst gate의 단위 테스트 부재 | Low | 수정 (`legacy_mtp_burst_declines_a_failing_exactness_verdict_before_drafter_io`) |
| Metal이 아닌 백엔드에서 `MLXCEL_GDN_CHAIN_PARITY=0`이면 Qwen4 verify 블록이 chunked scan을 타지만 probe는 32행 초과만 dispatch로 거절 | Low | 변경 안 함: 문서화된 진단용 escape hatch (#4228과 `docs/environment-variables.md`에 `0`은 exactness를 포기한다고 명시) |
| `Qwen4ExpModel::forward_layer_state`가 여러 행 batch logits를 쌍마다 이어 붙임 | Low | 변경 안 함: 이 PR 이전부터 있던 classic batched decode 경로이며 별도 A/B가 필요 |

## 4. 검증

모두 GB10 (sm_121), release 프로파일, `MLX_CUDA_ARCHITECTURES=121`에서 실행했습니다.

- `qwen4_exp`, `gated_delta`, `speculative_burst`, `dflash_target`, `speculative_exactness`로 거른 lib 테스트, `--test-threads=1`, `MLX_ENABLE_TF32=0`: 458개 통과, 0개 실패, 15개 무시. 후속 턴 수정 뒤에는 `qwen4_exp`(313개 통과), `gated_delta`, `dflash_target`, `speculative_exactness`, `speculative_burst`, `speculative_slice`, `mtp_prefill_capture`, `scheduler_burst_chat_turn`, `scheduler_burst_snapshot`, `prompt_end`, `burst_donation`이 실패 0개로 통과합니다.
- 최종 상태(`5ee03250c`, `3ddf5661e`, legacy burst gate 테스트 반영): `qwen4_exp`, `gated_delta`, `speculative_burst`, `speculative_slice`, `mtp_prefill_capture`, `scheduler_burst`, `burst_prefill_capture`, `dflash_target`, `speculative_exactness`, `prompt_end`, `burst_donation`으로 거른 lib 테스트 508개 통과, 0개 실패, 15개 무시. `run_mtp_burst`의 gate를 끄면 `legacy_mtp_burst_declines_a_failing_exactness_verdict_before_drafter_io`가 실패합니다. 아래 서버 실행은 `5ee03250c`와 `3ddf5661e` 이후에 다시 하지 않았습니다.
- `mtp_prefill_splits_at_the_classic_snapshot_boundaries`: 10토큰 adopted prefix 뒤에 위치 23에서 자른 suffix는 2조각으로 실행되고, 마지막 logits가 classic 조각들과 바이트 단위로 같습니다. 이 fixture에서는 자르지 않은 prefill이 CUDA에서 다른 logits를 냅니다(출력만 하고 assert하지 않음).
- 서버, prompt cache 켬(기본값), 영어 프롬프트와 코드 재작성 프롬프트(73토큰):

| 실행 | 영어 | 코드 재작성 |
|------|------|-------------|
| oQ4e tick-slice MTP, 분할 수정 전 | 동일 | 다름 |
| oQ4e legacy burst MTP, 분할 수정 전 | 동일 | 다름 |
| oQ4e `--no-cache-prompt` classic과 `--no-cache-prompt` MTP | 동일 | 동일 |
| oQ4e tick-slice MTP, 수정 후 (코드 프롬프트에서 53라운드, acceptance 0.477) | 동일 | 동일 |
| oQ4e legacy burst MTP, 수정 후 | 동일 | 동일 |
| NVFP4 tick-slice MTP, 수정 후 (44라운드, acceptance 0.651) | 동일 | 동일 |
| oQ4e legacy burst, `--draft-block-size 33` | 동일 (decline, 로그 기록) | 동일 (decline) |
| oQ4e `--draft-kind prompt-lookup` (block 8에서 probe 통과) | 동일 | 동일 |

- 후속 턴. 수정 전에는 oQ4e 두 턴 대화(1턴은 영어 프롬프트, 2턴은 그 응답과 코드 재작성 프롬프트 추가)가 prompt cache를 켠 상태에서 2턴이 달랐고, 양쪽 서버 모두 142토큰 중 85토큰을 adopt했습니다. `--no-cache-prompt`나 새 서버에 2턴만 보낸 경우는 같았습니다. debug 로그로 원인을 분리했습니다. classic 1턴은 34토큰 prompt end를 저장했고(`origin=Completion`), #1144 warm-up이 이를 복원해 85토큰 history까지 51토큰 delta를 prefill했습니다(`restored=34 delta=51`). MTP 1턴은 verify와 rollback이 쓴 80토큰 end-of-generation 항목을 저장했고, warm-up은 그것을 복원했습니다(`restored=80 delta=5`). 두 85토큰 항목의 상태가 달랐습니다.
- 수정(`ecc29432f`) 뒤, 여러 턴 chat, MTP 대 classic, prompt cache 켬, `max_tokens` 128:

| 실행 | 턴 수 | 턴별 cached 토큰(양쪽 동일) | 응답 |
|------|-------|-----------------------------|------|
| oQ4e tick-slice, 대화 A | 3 | 0, 85, 138 | 모든 턴 동일 |
| oQ4e tick-slice, 대화 B(같은 서버) | 3 | 0, 32, 181 | 모든 턴 동일 |
| oQ4e tick-slice, 양쪽 모두 warm-up 끔(`MLXCEL_DISABLE_CACHE_WARMUP=1`) | 3 | 0, 34, 138 | 모든 턴 동일 |
| NVFP4 tick-slice, 대화 A | 3 | 0, 62, 115 | 모든 턴 동일 |
| oQ4e legacy burst 대 warm-up을 끈 classic | 3 | 0, 34, 138 | 모든 턴 동일(2회 실행) |
| 턴 사이 3초 대기 클라이언트, oQ4e tick-slice, 대화 A와 B | 3 + 3 | A: 0, 85, 275, B: 0, 32, 273 | 모든 턴 동일 |
| 턴 사이 3초 대기 클라이언트, oQ4e legacy burst, 대화 A와 B | 3 + 3 | A: 0, 85, 275, B: 0, 32, 273 | 모든 턴 동일 |

  모든 MTP 서버가 턴마다 `Speculative burst completed`를 기록했고, debug 로그의 snapshot 구성은 classic 서버와 같습니다(34에서 prompt end, warm-up `restored=34 delta=51`, 138에서 boundary). 대기 클라이언트에서는 세 서버 모두 모든 warm-up이 다음 턴보다 먼저 실행됐고, 3턴은 MTP prefill이 capture한 boundary snapshot 위에 만든 275토큰 warm-up 항목에서 이어졌습니다. 대기 없이 보내면 legacy burst의 2턴은 85토큰 warm-up 항목 대신 34토큰 prompt end에서 이어졌습니다(warm-up이 2턴 admit보다 2ms 먼저 제출됐지만 서버가 idle일 때만 실행됨). 그래서 warm-up이 실행된 classic 2턴과 응답이 달랐고, warm-up을 끈 classic 서버와는 같습니다.
- 새 테스트: `qwen4_exp_prefill_capture_reads_the_boundary_state`, `qwen4_exp_prefill_capture_reads_the_prompt_end_state`(복사본이 capture한 prefix 직후의 상태와 같고, chunk 여부와 관계없이 capture가 prefill 결과를 바꾸지 않음), `prompt_end_capture_burst_stores_the_prompt_end_and_no_end_of_generation_entry`(prompt-end 규칙의 scheduler burst가 prompt end를 저장하고 prompt와 응답을 합친 항목은 저장하지 않음).
- CLI `mlxcel generate --draft-model`은 수정 전에도 코드 재작성 프롬프트에서 classic CLI 실행과 같았습니다. CLI의 classic prefill에는 prompt cache도 snapshot 경계도 없기 때문입니다. 후속 턴 수정 뒤에도 oQ4e의 CLI MTP와 `--prompt-lookup` 텍스트는 세 프롬프트에서 classic과 바이트 단위로 같습니다(첫 프롬프트 `[MTP acceptance: rounds=46 proposed=138 accepted=73 ...]`).
- `cargo clippy --release --features cuda --lib --tests --bin speculative_bench -- -D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`가 통과합니다.

**병합 게이트(오케스트레이터, main 병합 후).** main이 새 `prefill_capture` 필드 없이 배치 DFlash 행 컨텍스트(`dflash_rows.rs`, #4322)를 추가했기에, 모든 배치 burst처럼 `None`을 넘기도록 고쳤습니다. 그 head에서 계약 검사 네 개, fmt, clippy(`--lib --tests --bin speculative_bench -D warnings`)가 통과했습니다. 128 토큰 코드 프롬프트는 MTP에서 oQ4e(35 rounds, acceptance 0.876)와 NVFP4(39 rounds, 0.761), prompt lookup에서 oQ4e(drafted 17 rounds) 모두 classic과 바이트 단위로 같았습니다. lib 필터 `qwen4_exp gated_delta speculative mtp_prefill_capture scheduler_burst burst_prefill_capture dflash`를 ignored 테스트까지 포함해 실행하면 684개 중 681개가 통과합니다. 실패 세 개는 opt-in 테스트입니다. 두 개는 자체 체크포인트 변수가 필요하며(NVFP4 팩 테스트는 변수를 주면 통과), Muse Glimmer 배치 검증 조사 테스트(#4322)는 이 PR이 바꾸지 않는 코드를 다룹니다.

## 5. 알려진 한계

- 후속 턴이 어느 cached prefix에서 이어지는지는 그 턴의 #1144 warm-up이 턴 도착 전에 실행됐는지에 달려 있고, classic 서버도 마찬가지입니다(대기 없이 보낸 classic 대화 B의 2턴은 prompt end에서, 모든 3턴은 자기 boundary에서 이어짐). 양쪽 서버가 같은 prefix에서 이어지면 응답은 항상 classic과 같았습니다. 대기 없이 보낸 경우 2턴에서 legacy burst는 이 경쟁에서 졌고 classic 서버는 이겨서 응답이 달랐습니다.
- Metal: 두 capture 조건 모두 모든 백엔드에서 `qwen4_exp`를 받으므로, Metal의 Qwen4 MTP 턴도 이제 classic과 같은 snapshot 구성을 저장합니다. 코드로 판단했고 실행하지 않았습니다. `insert_prompt_end_snapshot`과 burst donation에는 백엔드 조건이 없고, warm-up은 origin과 관계없이 가장 긴 저장 prefix를 복원하며, #3040은 M3 Ultra의 `Qwen3.8-Flash-Next-OptiQ-2bit`에서 decode가 쓴 행이 cold 실행과 갈라지는 것을 측정했습니다(`qwen4_exp_decode_tail_tests::a_decode_written_tail_differs_from_a_prefill_of_the_same_tokens`가 고정). 따라서 end-of-generation 항목의 차이는 Metal에도 있습니다.
- 다른 prefill-capture 계열(Mellum, Nemotron-H, Qwen 3.5)은 history boundary가 없는 요청의 end-of-generation 항목을 여전히 저장하므로(#3934), 첫 chat 턴 뒤 warm-up이 그곳에서는 verify가 쓴 행을 복원합니다. 코드에서 읽은 내용이며 측정하지 않았습니다. 여기서 Qwen4에 대해 고친 것과 같은 메커니즘입니다.
- Metal에서는 아무것도 실행하지 않았습니다. Metal 경로는 precise 커널과 단일 호출 projection을 유지하지만, 넓힌 rollback 테스트, 벤치의 새 probe, 서버 prefill 분할(이제 classic 서빙의 분할과 같음), MTP 턴의 prompt-cache snapshot 구성은 Apple Silicon에서 확인이 필요합니다.
- 7행 묶음은 sm_121에서만 측정했습니다. 다른 CUDA GPU에서는 probe가 폭마다 판정합니다.
- Metal이 아닌 백엔드에서 `MLXCEL_GDN_CHAIN_PARITY=0`은 Qwen4 verify의 exactness를 포기합니다. probe는 32행 초과만 dispatch로 거절합니다. 진단용 escape hatch입니다.
- prompt lookup 서버 실행은 응답 일치와 probe 통과를 보여 줄 뿐, 두 프롬프트에서 verify 라운드가 실제로 실행됐다는 로그는 없습니다.
