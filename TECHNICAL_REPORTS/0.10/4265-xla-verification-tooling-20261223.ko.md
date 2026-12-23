# PR #4265 - OpenXLA 검증 도구: oracle gate가 divergence에서 무엇을 결론 내릴 수 있는가

**날짜**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4248을 닫음, epic #4242의 일부)
**언어**: Rust (`mlxcel-xla`, oracle과 trajectory example, tokenizer), Python (HF oracle, near-tie 판정기), shell (`validate_arch.sh`, `setup-oracle.sh`), C (IREE shim), CI
**위험도**: 중간 (OpenXLA oracle gate의 pass/fail 규칙이 바뀌고, IREE 도구 실행과 KV readback이 바뀜)

## 요약

OpenXLA gate는 자기 자신과의 비교를 oracle 통과로 보고할 수 있었고, token이 다르면 logit margin을 보여주지 않고 모두 실패로 처리했습니다. 이 PR은 gate가 어떤 oracle을 썼는지 밝히고, 각 divergence를 양쪽의 logit으로 판정하며, Hugging Face(HF)를 그 자체로 틀릴 수 있는 reference로 다룹니다. 또한 parent가 kill된 뒤 IREE 도구가 GPU lock을 쥔 채 남는 문제를 막고, test readback이 KV-shared layer를 볼 수 있게 합니다. 성능은 측정하지 않았습니다.

## 1. 문제 정의

### 1.1 배경

`scripts/xla/validate_arch.sh`의 gate 1은 single-sequence OpenXLA greedy stream을 기록된 reference와 비교합니다. #4248은 #4202와 #4240 작업 중에 드러난, gate 결과를 보이는 것보다 약하게 만들거나 GPU lock을 붙잡아 두는 빈틈을 모은 이슈입니다.

### 1.2 기존 문제점

- oracle venv가 없으면 스크립트가 로그 한 줄만 남기고 XLA f32 continuation으로 fallback하여, gate 1이 XLA를 XLA와 비교했고 잘못된 graph를 잡을 수 없었습니다.
- mismatch가 margin 없이 보고되었습니다. 스크립트가 `--top2`를 넘기지 않아 margin이 gate에 전달된 적이 없습니다.
- gate prompt가 serving이 붙이는 BOS 없이 tokenize되어, Gemma 4에서 양쪽 모두 한 단어를 반복했습니다.
- `oracle_continuation.py`는 Gemma 4 MLX checkpoint를 load하지 못했고, HF load가 실패하면 dequantize한 사본이 남았습니다(E2B는 20 GB).
- orphan이 된 `iree-compile`이 상속받은 `gpu-lock` flock을 계속 쥐었습니다.
- selected-KV readback은 KV-shared layer가 있는 bundle을 거부했습니다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| 잘못된 graph가 gate를 통과 (자기 비교, 반복하는 reference, 약한 near-tie 규칙) | 높음 | 중간 |
| 두 logit의 순서가 바뀐 것만으로 올바른 graph가 결함으로 보고됨 | 중간 (조사 낭비) | 낮은 precision에서 높음 |
| kill된 gate가 GPU lock을 쥔 채 남음 | 중간 (이후 실행이 대기) | 중간 |

## 2. Near-tie 규칙

### 2.1 규칙

규칙은 `src/lib/mlxcel-xla/src/divergence.rs`(`judge_divergence`)에 있고, `spike/openxla/near_tie_check.py`가 같은 규칙을 따릅니다.

- **Near-tie**: 양쪽의 상위 token 두 개가 같고, 실제로 선택된 두 token이 바로 그 둘이며, 양쪽의 top-1 minus top-2 margin이 모두 `--near-tie-margin`보다 작아야 합니다. 기본값은 0.05 logit으로, 16에서 32 사이 logit에서 f16 rounding step 약 세 개입니다. candidate set 규칙은 epic #566에서 왔습니다.
- **Final-logit cap**: Gemma 4는 final logit에 cap 30의 `cap * tanh(x / cap)`을 적용하며, 이는 margin을 줄입니다. margin을 비교하기 전에 양쪽 모두 cap을 되돌립니다(`cap * atanh(x / cap)`). logit이 cap에 너무 가까워 rounding step 하나가 margin을 넘으면 tie로 인정하지 않습니다.
- **Not judged**: 어느 한쪽이 그 step의 쓸 수 있는 logit을 기록하지 않은 경우입니다. gate는 실패합니다.
- **Needs analysis**: NaN을 포함한 나머지 전부입니다. gate는 실패하지만, 어느 쪽이 틀렸다는 판단은 아닙니다. 먼저 양쪽 candidate 목록, checkpoint 자체의 modeling code, MLX 경로를 비교해야 합니다.

`xla_oracle_check`의 종료 코드: 0은 token-exact, 3은 near-tie에서만 갈라짐(통과), 1은 needs analysis 또는 not judged, 4는 reference가 반복됨(WEAK 표시와 함께 통과, `--require-hf-oracle`이면 실패).

### 2.2 첫 번째 규칙이 안전하지 않았던 이유

머지 전에 독립 리뷰가 두 가지 문제를 찾았고, commit `8f3fcf18f`가 둘 다 고쳤습니다.

1. **OpenXLA 쪽 margin만 판정했습니다.** 두 token이 OpenXLA의 top two이고 OpenXLA margin이 threshold보다 작으면 near-tie였습니다. reference의 candidate와 margin은 출력만 되고 판정에 반영되지 않았습니다. 한참 뒤에 있던 token을 정답 token과 같은 높이로 끌어올리는 결함은 결함이 있는 쪽에서 정확히 그런 모습이 되므로 통과했습니다. 이제 규칙은 양쪽의 같은 top-2 집합과 작은 margin을 모두 요구합니다.
2. **첫 near-tie 이후 single-sequence engine이 더는 검사되지 않았습니다.** gate는 single-sequence engine의 stream을 reference와 비교합니다. 첫 mismatch 뒤의 step들은 logit을 돌려주는 graph(server의 engine)로 replay하여, 그 engine 자신의 argmax로 판정했습니다. 이후 step에서 single-sequence engine에 결함이 있어도 보이지 않았고, 실행은 near-tie 통과 상태로 끝날 수 있었습니다. 이제 `follow_reference`가 divergence마다 reference의 token 뒤에서 single-sequence engine을 다시 시작하므로 모든 step이 비교됩니다.

일반화하면, 허용 규칙은 양쪽의 증거를 요구해야 하고, mismatch 하나를 용인하는 일이 비교를 끝내서는 안 됩니다.

### 2.3 한계

`spike/openxla/README.md`에 적힌 내용입니다.

- 판정에 쓰는 logit은 server의 engine에서 나오며, 비교 대상인 single-sequence engine의 f16 값과 마지막 bit가 다를 수 있습니다. single-sequence engine 자신의 margin은 보이지 않으므로, HF와 server engine이 모두 tie인 step은 single-sequence engine이 더 벗어나 있어도 통과할 수 있습니다.
- 다시 시작하면 다음 step을 prefill로 검사하므로 연속 decode가 짧아집니다. gate는 끊기지 않은 가장 긴 decode 구간을 출력합니다(divergence 없는 40 step이면 39). 판정은 이 값에 의존하지 않습니다.
- Linux가 아닌 platform에서는 IREE compiler가 여전히 kill된 gate보다 오래 남습니다.
- Linux에서도 `iree-compile`이 Debian `dist-packages` layout에서 오거나, `IREE_TOOL_PATH`로 지정되거나, `iree_dump_wrapper.sh` 같은 wrapper이면 남을 수 있습니다. 이 경우 GPU lock은 해제됩니다. `native_qmv.rs`(hipcc)와 `examples/xla_gemma3n_sscp_conv_oracle.rs`가 일반 `Command`로 띄우는 도구도 남을 수 있고, 이들은 종료할 때까지 lock을 쥡니다.
- SIGHUP(터미널 닫힘)은 `oracle_continuation.py`를 정리 없이 중단시켜, dequantize한 f32 사본이 임시 디렉터리에 남습니다.

## 3. 그 밖의 변경

| 영역 | 변경 |
|---|---|
| `validate_arch.sh` | summary가 oracle(`hf`, `xla-f32 self-comparison`, 또는 재사용 파일)을 밝힙니다. `--require-hf-oracle`(또는 `MLXCEL_REQUIRE_HF_ORACLE=1`)은 HF를 쓸 수 없으면 build 전에 exit 2입니다. checkpoint에 chat template이 있으면 기본 prompt는 그 template의 질문입니다. |
| 재사용 oracle | 다른 model 이름이나 token 수를 기록한 파일은 거부합니다. `--require-hf-oracle`이면 둘 다 기록하지 않은 파일도 거부합니다. `ReferenceStream`은 stream 길이와 다른 `token_count`를 거부합니다. |
| Prompt ids | 모든 쪽에서 serving이 쓰는 BOS 규칙 하나를 씁니다. mlxcel과 transformers가 같은 chat template을 다르게 render할 수 있으므로, trajectory dump의 prompt id가 다르면 `near_tie_check.py`는 exit 2입니다. |
| `oracle_continuation.py` | Gemma 4 MLX checkpoint를 load하고(text tensor 대응, 26B-A4B expert 재결합), HF가 text weight를 받지 못하면 중단하며, 실패 시 임시 사본을 지우고, top five logit을 항상 기록합니다. |
| `setup-oracle.sh` | lock된 uv 환경을 만들거나 기존 환경을 알려줍니다. |
| IREE 도구 | `tool_process::tool_command`로 실행합니다. Linux에서는 parent와 함께 종료하고 `gpu-lock` flock 같은 descriptor를 상속하지 않습니다. wheel의 `iree-compile`은 compiler를 child로 실행하는 Python script이고 그 fork에서 parent-death signal이 지워지므로, binary를 직접 실행합니다. |
| KV readback | KV-shared layer는 donor의 cache row를 돌려주고, `read_slot_kv`는 prefill된 어느 slot이든 읽습니다. |
| CI | `spike/openxla`의 Python suite 두 개를 실행합니다. PR 본문에 따르면 Rust 판정과 `tool_process` test는 #4267이 추가하는 `iree` lib test step에서 실행됩니다. |

## 4. 검증

PR 본문에 기록된 내용이며 spark-102(GB10, CUDA)에서 실행했습니다. 성능은 측정하지 않았습니다.

- `--single-only --require-hf-oracle`로 실행한 `gemma-4-e2b-it-4bit`는 `oracle: hf`를 출력하고 40 step을 모두 비교합니다. 한 step이 다르며 near-tie입니다. OpenXLA margin 0.0236, HF margin 0.0074, candidate 두 개가 같습니다. `near_tie_check.py`도 `xla_traj_dump` stream에 같은 판정을 냅니다.
- Unit test는 near-tie token을 바꾼 fixture oracle, 임의 token, near-tie 뒤에 숨은 결함을 다룹니다.
- 12B(6 layer)와 26B-A4B(2 layer)로 자른 모델은 24 token에서 token-exact이며, 포화된 final-logit cap은 제거했습니다. 모든 Gemma 4 크기는 전체 깊이에서 HF의 tensor 이름, shape와 일치합니다.
- E2B의 layer 20은 layer 13의 K/V row를 돌려줍니다.
- `gpu-lock run` 아래의 compile 중에 `kill -9`를 하면 0.5초 안에 lock이 풀리고 compiler가 사라졌습니다.
- `mlxcel-xla` IREE library test: 858 통과.

full-size 12B와 26B-A4B는 f32 사본이 disk에 들어가지 않아 HF와 비교하지 않았습니다.

### 4.1 변경된 test 기대값

- `near_tie_check.py` 판정 test는 이전 규칙(oracle margin만, 0.01 미만)을 확인하던 것이어서 바뀌었습니다.
- `tests/test_validate_arch.py`의 `test_the_summary_names_the_oracle`은 `oracle_kind`만 있는 재사용 파일을 `--require-hf-oracle`이 받아들인다고 확인하던 것입니다. 이제 그런 파일은 exit 2이므로 test 파일이 model 이름과 길이를 기록합니다.

## 5. 학습 포인트

- reference 구현은 증거이지 정답이 아닙니다. near-tie가 아닌 mismatch는 분석 대상이며, 그러려면 보고에 양쪽 candidate 목록이 있어야 합니다.
- 포화하는 출력 함수를 거친 뒤에 잰 margin은 그 함수를 되돌리기 전에는 고정 threshold와 비교할 수 없습니다.
- reference가 한 단어를 반복하면 token 일치 검사를 통과해도 증명되는 것이 거의 없으므로, gate는 reference도 판정해야 합니다.
- `PR_SET_PDEATHSIG`는 fork를 넘어 전달되지 않으므로, 도구 앞의 script wrapper가 이를 무력화합니다.

## 6. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 48 |
| 추가 줄 | +2,971 |
| 삭제 줄 | -343 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `060dfd304` | chore | close the OpenXLA verification tooling gaps |
| `344be9dc3` | fix | start the wheel's IREE compiler binary directly |
| `bbec27ccc` | test | rename the tool-process helper variable |
| `8f3fcf18f` | fix | judge gate divergences from the logits of both sides |
| `b3c2487c7` | fix | refuse a near-tie check across different prompts |
| `70b6ed741` | fix | remove the arch check's temp copy and document the limits |
| `41e4026f5` | fix | require model and length on a required oracle |

branch에는 `origin/main` merge 두 건(`1f7ec4fd0`, `095d45e83`)도 있습니다.

## 7. 후속 조치와 주의 사항

- f32 사본을 담을 disk와 memory가 충분한 host에서 full-size 12B와 26B-A4B를 HF와 비교해야 합니다.
- 2.3절의 한계는 남아 있습니다.
