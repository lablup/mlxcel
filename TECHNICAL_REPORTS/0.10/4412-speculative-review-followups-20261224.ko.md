# PR #4412 - #4388~#4395 리뷰에서 나온 speculative serving 후속 항목 정리

**날짜**: 2026-12-24
**상태**: 완료 (#4401 종료)
**언어**: Rust, Markdown
**위험도**: 낮음 (정책 분류 하나, cache key 하나, 로그 동작, 파일 분리. kernel과 decode 경로는 바뀌지 않음)

## 요약

#4388, #4389, #4395 리뷰에서 나온 사소한 지적 여섯 건을 PR 하나로 처리했습니다. draft block policy가 ModelOpt NVFP4 팩을 NVFP4로 분류하고, speculative exactness cache key에 모델 family가 들어갑니다. 잘못 출력되던 history-boundary 알림과 반복되던 Qwen 3.5 WARN을 없앴고, DFlash의 end-of-generation 규칙은 실제 동작대로 문서화했으며, `mtp_policy.rs`는 디렉터리 모듈로 나눴습니다. 항목 5는 동작 변경이 아니라 문서 정정입니다.

## 1. 여섯 항목

| # | 문제 | 변경 | 테스트 |
|---|---|---|---|
| 1 | 시작 로그가 `Qwen4-35B-A3B-NVFP4`를 "a target quantized neither affine nor NVFP4"로 표시했습니다. 이 ModelOpt export의 config group에는 `format`이 없습니다. | `classify_one_scope`가 `quantization_config.quant_algo`, 그다음 `quantized_layers.*.quant_algo`를 읽습니다. NVFP4 layer가 하나라도 있으면 NVFP4로 분류하며, 문자열 매핑은 계속 `mode_name_to_quantization` 하나가 담당합니다. | `a_modelopt_mixed_precision_export_with_nvfp4_layers_classifies_as_nvfp4`, `a_modelopt_root_quant_algo_is_read_when_no_layers_are_listed` |
| 2 | `ProbeKey`에 block 폭, hidden size, layer 수만 있어, 차원이 같은 서로 다른 아키텍처가 memoize된 판정을 공유했습니다. | `ProbeFamily` 필드를 추가하고 생성 지점 15곳을 모두 채웠습니다(dense target은 `DenseSpeculativeBackbone::PROBE_FAMILY` 사용). | `targets_of_different_families_with_equal_dimensions_do_not_share_a_verdict` |
| 3 | 프로세스당 한 번 출력하는 "stores no history-boundary snapshot" 알림이, #1144 warm-up 항목을 이어받은 turn에서도 나왔습니다. | admission이 이어받은 prefix가 boundary를 덮는 turn을 기록하고(`prompt_cache_boundary_adopted`, release 때 삭제), `burst_misses_history_boundary`는 그런 turn에 false를 반환합니다. | `burst_misses_history_boundary_only_for_snapshot_chat_turns`의 새 case, `a_turn_whose_adopted_prefix_covers_its_boundary_is_recorded` |
| 4 | Metal이 아닌 환경에서 legacy burst의 Qwen 3.5 요청마다 WARN이 찍혔고, fallback 거부 메시지에 Mellum과 Nemotron-H가 빠져 있었습니다. | WARN은 프로세스당 한 번, 이후는 DEBUG입니다. 허용 family 목록은 `MTP_BURST_TARGETS`에 둡니다. | `qwen35_off_metal_decline_warns_once_for_consecutive_requests`, `mtp_burst_fallback_decline_names_every_accepted_family` |
| 5 | 이슈는 DFlash burst도 MTP burst처럼 prompt end를 저장하기를 요구했습니다. | 구현하지 않고 문서화했습니다(2절). | 기존 Glimmer donation 테스트 |
| 6 | `mtp_policy.rs`가 1,539줄로 `docs/code-guidelines.md`의 1,500줄 기준을 넘었습니다. | `mtp_policy/mod.rs`(1,014줄), `hint.rs`(318줄), `status.rs`(250줄)로 옮기기만 했고, glob re-export로 모든 경로를 유지했습니다. | `mtp_policy` 테스트는 변경 없음 |

## 2. DFlash가 prompt end를 저장하지 않는 이유

`run_dflash_on_target`은 sequence의 pool state가 아니라 burst용으로 새로 만든 cache에서 prefill과 verify를 수행하며, target의 `prefill_burst`로 prefill할 때 `PrefillCaptureSink`를 넘기지 않습니다. 종료 시점에 pool 항목의 offset은 0이므로 donation은 `state_offset_mismatch`로 거부됩니다. 따라서 history boundary가 없는 요청은 prompt cache에 아무것도 남기지 않습니다(classic serving은 prompt end를 남깁니다). 저장하려면 모든 DFlash target의 `prefill_burst`에 sink를 연결하고, target마다 다른 cache 타입을 classic snapshot 구조로 변환해야 합니다. 이 PR에 넣기에는 크고, #4400이 고치고 있는 DFlash 파일과도 겹칩니다. 이유는 `docs/CONTINUOUS_BATCHING.md`에 적었습니다.

## 3. 항목 1의 실제 체크포인트 확인

GB10에서 `mlxcel-server -m models/Qwen4-35B-A3B-NVFP4 --model-draft models/Qwen4-35B-A3B-NVFP4`를 실행하면 `block_size=4, block_size_from=per-kind default, no measurement for sm_121 with an NVFP4 target`이 기록됩니다. DFlash2 drafter를 쓰면 폭이 drafter의 측정된 verify 폭에서 나오므로 이 로그 줄은 나오지 않습니다. 측정값이 있는 표 항목은 `(sm_121, Affine)`뿐이라, 재분류로 바뀌는 것은 로그 문구이고 결정되는 폭은 바뀌지 않습니다.

## 4. 리뷰에서 고친 사항

구현 리뷰([코멘트](https://github.com/lablup/mlxcel/pull/4412#issuecomment-8029845892)):

- 항목 5 문단의 첫 버전과 `donate_finished_burst_cache` doc comment는, boundary가 없는 요청에 대해 B=1 DFlash burst가 end-of-generation 항목을 남긴다고 적었습니다. 실제로는 아무것도 저장하지 않습니다. 두 곳 모두 정정했습니다(2절).
- 항목 3의 admission 연결에는 테스트가 없었습니다. `a_turn_whose_adopted_prefix_covers_its_boundary_is_recorded`가 cold turn, 이어받은 prefix가 boundary 앞에서 끝나는 turn, boundary snapshot을 이어받는 재생성 turn, release 때의 삭제를 확인합니다.
- `decline_reason` 문서가 항목 2로 사라진 `ProbeKey` 전제를 인용하고 있었습니다.

보안 및 성능 리뷰([코멘트](https://github.com/lablup/mlxcel/pull/4412#issuecomment-8030847864)), critical/high 없음:

- compressed-tensors `mixed-precision` export는 첫 group의 format만 읽어서, FP8 group이 NVFP4 group보다 앞에 정렬되면 `Other`가 나왔습니다. 이제 ModelOpt 규칙과 같이 NVFP4 group이 하나라도 있으면 NVFP4입니다. 테스트는 `a_compressed_tensors_mixed_export_with_an_nvfp4_group_classifies_as_nvfp4`입니다.
- `ProbeKey`와 `decline_reason` 주석은 서버 프로세스가 target 하나만 serve한다고 적고 있었습니다. router mode는 여러 개를 load하므로, 주석에 한계를 명시했습니다.

## 5. 검증

GB10(sm_121), CUDA release build, `MLX_ENABLE_TF32=0`, `--test-threads=1`, `gpu-lock` 사용. `cargo clippy --release --features cuda --lib --tests`는 경고 없음. 필터를 건 lib test는 구현 시점에 129개와 153개, 구현 리뷰 이후에 157개 통과, 1개 ignore(`survey_block_vs_chain`, 체크포인트 필요)였고 실패는 없습니다. `cargo fmt --check`, `make verify-used-by`, `check_cross_repo_refs.py`도 통과했습니다. Full CUDA gate: see PR body.

실행하지 않음: Apple Silicon.

## 6. 남은 후속 항목

- `ProbeKey`는 weight를 식별하지 않습니다. family와 차원이 같고 양자화만 다른 체크포인트(예: `Qwen4-35B-A3B-NVFP4`와 `qwen4-35b-a3b-oq4e-mtp`)는, 판정이 quantized kernel에 좌우되는데도 판정을 공유합니다. `--model-draft`가 모든 routed model에 적용되므로 router mode에서 실제로 일어날 수 있습니다. weight identity 필드는 모든 생성 지점에서 채워야 하며, 그중 두 곳은 #4400이 고치는 파일에 있습니다.
- `decline_reason`은 block 폭으로만 조회하므로, router mode에서는 `/v1/internal/mtp-policy`가 다른 target의 사유를 보여줄 수 있습니다. 이 PR 이전부터 있던 동작입니다.
- external prefix를 attach한 turn은 boundary를 이어받은 것으로 기록되지 않으므로, 항목 3의 알림이 여전히 나올 수 있습니다.
- DFlash burst는 이어받은 prefix가 있으면(`prefill_start_offset > 0`) 모두 classic decode로 넘어갑니다.
- `src/server/batch/mtp_policy_tests.rs`는 1,535줄입니다. 항목 6은 테스트를 그대로 두도록 요구했고, 나누면 테스트 경로 이름이 바뀝니다.
