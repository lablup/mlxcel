# PR #4295 - CUDA에서 Qwen4 (qwen4_exp) MTP 드래프팅 실행

**날짜**: 2026-12-23
**상태**: 후속 조치 필요 (#4228 종료. 이전 MTP 턴이 저장한 prompt-cache 항목에서 이어지는 후속 chat 턴은 GB10에서 아직 바이트 단위로 같지 않습니다. CUDA의 Qwen4 DFlash는 #4291에서 다룹니다)
**언어**: Rust (모델, 서버 스케줄러, CLI, 벤치, 테스트), Markdown
**위험도**: 중간 (`qwen4_exp`의 verify, rollback, 서버 MTP prefill이 모든 백엔드에서 바뀝니다. classic decode와 prefill은 기존 호출을 그대로 쓰고, Metal은 precise 커널과 단일 호출 projection을 유지합니다)

## 요약

Qwen3.8-Flash-Next와 Qwen4-35B-A3B (`qwen4_exp`)의 MTP 드래프팅과 prompt lookup은 Metal에서만 동작했습니다. 이제 CUDA에서도 Metal과 같은 계약으로 동작합니다. temperature 0에서 응답이 classic decode와 바이트 단위로 같고, block-vs-chain exactness probe가 모든 블록 폭을 판정합니다. 리뷰에서 서버의 MTP prefill이 classic 서빙과 다른 지점에서 잘려 GB10에서 temperature 0 응답이 달라지는 문제와, legacy MTP burst가 probe를 한 번도 확인하지 않는 문제를 찾았고, 둘 다 이 PR에서 고쳤습니다. 이전 MTP 턴이 저장한 prompt-cache 항목에서 이어지는 후속 chat 턴은 GB10에서 여전히 classic과 달라 미해결로 남깁니다.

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
| 같은 서버에서 이전 MTP 턴이 저장한 prompt-cache 항목으로 이어지는 후속 chat 턴이 classic 서버의 후속 턴과 다름 | High | 미해결 (Qwen4 MTP 턴의 prompt-cache donation과 capture, 이 PR의 변경 범위 밖) |

## 4. 검증

모두 GB10 (sm_121), release 프로파일, `MLX_CUDA_ARCHITECTURES=121`에서 실행했습니다.

- `qwen4_exp`, `gated_delta`, `speculative_burst`, `dflash_target`, `speculative_exactness`로 거른 lib 테스트, `--test-threads=1`, `MLX_ENABLE_TF32=0`: 458개 통과, 0개 실패, 15개 무시.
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

- oQ4e 두 턴 대화(1턴은 영어 프롬프트, 2턴은 그 응답과 코드 재작성 프롬프트 추가), tick-slice MTP 대 classic:

| 실행 | 2턴 프롬프트 | 2턴 응답 |
|------|--------------|----------|
| 두 턴 모두 같은 서버, prompt cache 켬 | 142토큰, 양쪽 모두 85토큰 adopt | 다름 |
| 두 턴 모두 같은 서버, `--no-cache-prompt` | 127토큰, cold | 동일 |
| 새 서버에 2턴만 전송, prompt cache 켬 | 127토큰, cold, history boundary에서 분할 | 동일 |

  cache를 끈 cold classic 응답은 cache를 켠 cold classic 응답과 다르고(history boundary 분할 때문), MTP는 각 설정에서 classic과 같습니다. 1턴은 모든 실행에서 동일합니다.
- CLI `mlxcel generate --draft-model`은 수정 전에도 코드 재작성 프롬프트에서 classic CLI 실행과 같았습니다. CLI의 classic prefill에는 prompt cache도 snapshot 경계도 없기 때문입니다.
- `cargo clippy --release --features cuda --lib --tests --bin speculative_bench -- -D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`가 통과합니다.

## 5. 알려진 한계

- 이전 MTP 턴이 저장한 prompt-cache 항목에서 이어지는 후속 chat 턴은 GB10에서 classic과 바이트 단위로 같지 않습니다(위 표). MTP 턴은 classic 턴과 다른 snapshot을 남깁니다. prefill에서 prompt-end나 history-boundary snapshot을 capture하지 않고(Qwen 3.5 adapter는 `with_prefill_capture`로 처리, #3922), verify와 rollback이 쓴 end-of-generation 항목을 donate합니다. 차이가 snapshot 구성에서 오는지, verify가 쓴 상태의 바이트에서 오는지는 분리하지 못했습니다.
- Metal에서는 아무것도 실행하지 않았습니다. Metal 경로는 precise 커널과 단일 호출 projection을 유지하지만, 넓힌 rollback 테스트, 벤치의 새 probe, 서버 prefill 분할(이제 classic 서빙의 분할과 같음)은 Apple Silicon에서 확인이 필요합니다.
- 7행 묶음은 sm_121에서만 측정했습니다. 다른 CUDA GPU에서는 probe가 폭마다 판정합니다.
- legacy burst gate는 실제 모델의 폭 33 실행으로만 확인했고 단위 테스트는 없습니다.
- prompt lookup 서버 실행은 응답 일치와 probe 통과를 보여 줄 뿐, 두 프롬프트에서 verify 라운드가 실제로 실행됐다는 로그는 없습니다.
