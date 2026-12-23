# PR #4299 - InternLM2와 InternLM3 채팅을 `<|im_end|>`에서 멈추기

**날짜**: 2026-12-23

**상태**: 완료, 머지 전에 작성한 보고서 (#4293 종료, epic #4242의 일부)

**언어**: Rust (stop token 표, InternLM2 override, 테스트), Markdown (supported-models 문서)

**위험도**: 낮음 (`internlm2`와 `internlm3`의 stop 집합만 바뀜)

## 요약

InternLM3와 InternLM2.5 채팅 checkpoint는 올바르게 답한 뒤 token 한도까지 `<|im_end|>`를 계속 출력했습니다. 이제 공유 stop 표가 두 계열에 `</s>`와 `<|im_end|>`를 주며, `<|im_end|>`는 checkpoint의 tokenizer로 해석합니다. 실제 checkpoint 실행은 모두 스스로 멈춥니다. 성능은 측정하지 않았습니다.

## 1. 문제

두 chat template은 모든 turn을 `<|im_end|>`로 끝냅니다(InternLM3는 128131, InternLM2.5는 92542). base repository는 `generation_config.json`에 이 id를 선언하지만, MLX 변환본은 그 파일을 배포하지 않고 `config.json`에는 `eos_token_id: 2`만 있습니다. 계열 표는 `internlm3`에 `</s>`만 두었고 `internlm2` 항목이 없었으며, InternLM2 MLX override는 `vec![2]`를 하드코딩했습니다. 이 결함은 PR #4292 이전부터 있었습니다.

## 2. 기술 결정

| 선택지 | 평가 |
|---|---|
| tokenizer에 `<\|im_end\|>`가 있는 모든 계열에 추가 | 기각: 무관한 계열이 바뀌며, `llama`는 기존 테스트가 반대를 고정함 |
| id 하드코딩 | 기각: 두 vocabulary의 id가 다름 |
| **선택: 두 계열이 공유하는 `lookup_only` 항목** | `generation_config.json`이 필요 없고 `ERNIE4_5`와 같은 방식 |

`canonical_stop_ids`는 두 계열 모두 계속 `[2]`를 반환하므로 MLX `eos_token_ids` override의 값은 그대로입니다. turn 종료 token은 MLX CLI, server, OpenXLA 병합이 모두 읽는 `read_eos_token_ids`를 통해 들어옵니다.

## 3. 구현

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-model-spec/src/stop_tokens.rs` | `internlm2`와 `internlm3`용 `INTERNLM` 항목 |
| `src/models/internlm2.rs` | `eos_token_ids`가 공유 표를 읽음 |
| `src/backend/xla.rs` | 문서 주석: lookup 전용 token은 sidecar 읽기에서 옴 |
| `stop_tokens_tests.rs` (spec crate와 `src/loading`) | 두 vocabulary, token이 없는 경우, 이미 선언된 id |
| `docs/supported-models.md` | InternLM turn 종료 |

## 4. 검증

GB10 CUDA, main을 머지한 branch에서 greedy, `--max-tokens 120`, 프랑스의 수도를 한 문장으로 묻는 질문입니다. model 파일은 바꾸지 않았습니다.

| Checkpoint | 경로 | 이전 token 수 | 현재 token 수 |
|---|---|---|---|
| `internlm3-8b-instruct-4bit` | MLX CLI | 120 (한도) | 35 |
| `internlm3-8b-instruct-4bit` | MLX server | 실행 안 함 | 35, `finish_reason: "stop"` |
| `internlm3-8b-instruct-4bit` | OpenXLA CUDA CLI | 120 (한도) | 35 |
| `internlm3-8b-instruct-4bit` | OpenXLA CUDA server | 실행 안 함 | 35, `finish_reason: "stop"` |
| `internlm2_5-7b-chat-4bit` | MLX CLI | 120 (한도) | 7 |

"이전" 값은 issue에 기록된 것입니다. 새 해석 테스트는 변경 전에 실패했습니다. `mlxcel-model-spec` 테스트, `loading::stop_tokens` 테스트, 영향받는 세 crate의 clippy, `cargo fmt --check`가 통과합니다. 기존 기대값은 바꾸지 않았습니다.

main 머지 전 CUDA `loading::`은 테스트 하나를 건너뛰고 515개 통과, 9개 무시였습니다. `muse_glimmer_video_markers_expand_to_timestamped_pair_blocks`는 단독 실행해도 CUDA illegal memory access로 abort하며, 이 변경이 없는 다른 branch의 테스트 binary에서도 같습니다.

## 5. 주의 사항과 후속 작업

- tokenizer에 `<|im_end|>`가 있는 base InternLM checkpoint도 이제 그 token에서 멈춥니다.
- draft model은 자신의 `eos_token_ids()`에서만 제안을 멈추므로, InternLM draft는 마지막 round에서 `<|im_end|>` 뒤의 token을 제안할 수 있습니다. target은 올바르게 멈춥니다. 이 동작은 변경 전부터 있었고 turn 종료 token을 lookup으로만 얻는 모든 계열에 해당합니다.
- `muse_glimmer` video 테스트의 abort는 이 변경과 무관하며 원인은 아직 밝히지 않았습니다.
