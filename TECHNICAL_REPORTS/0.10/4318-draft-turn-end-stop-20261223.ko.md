# 기술 보고서: PR #4318 - target의 stop token에서 full-model draft block 끝내기

**작성일**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4301을 닫음, 테스트만 고친 #4300도 함께 닫음)
**언어**: Rust (full-model drafter, 테스트)
**위험도**: 낮음 (stop 뒤의 제안은 원래 출력되지 않았으므로 draft 길이만 바뀜)

## 요약

turn 종료 token을 target만 알고 있으면 full-model drafter는 target의 turn이 끝난 뒤에도 token을 계속 제안했다. 이제 `FullModelDrafter::draft_block`은 sampler의 `stop_token_ids`에서도 block을 끝낸다. 실제 checkpoint에서 text는 그대로이고 응답당 draft forward가 최대 9회 줄었다. 속도는 측정하지 않았다.

## 1. 문제 정의

drafter는 draft model의 `eos_token_ids()`에서만 block을 끝냈다. 이 override에는 tokenizer가 없어서, target 쪽에서 `read_eos_token_ids`가 찾아내는 turn 종료 token이 빠져 있다. StableLM 2와 InternLM 2/3의 `<|im_end|>`, ERNIE 4.5의 `<|end_of_sentence|>`가 그렇다. `generation_config.json` 같은 부속 파일에만 선언된 id도 마찬가지로 빠진다.

`Engine::verify_round`는 응답을 끝내는 첫 위치에서 멈추므로 출력은 올바르다. 다만 보통 응답당 한 번, 최대 `block_size - 1`회의 draft forward와 같은 수의 verify 위치가 낭비됐다.

## 2. 기술 결정

| 선택지 | 평가 |
|---|---|
| draft checkpoint에 `read_eos_token_ids` 호출 | 기각: `mlxcel-core`에 경로가 필요하고, 응답을 끝내는 id는 target의 것임 |
| **선택: `draft_block`에서 `sampler.stop_token_ids` 읽기** | CLI와 server가 이미 target의 stop id를 여기에 합침. signature, loader, CLI 변경 없음 |

stop token 자체는 block에 남고, 목록이 비어 있으면 이전과 같이 동작한다. target이 제안된 stop을 거부하면 round는 그 위치에서 끝나므로, 그 뒤의 제안은 어차피 버려졌을 것이다.

다른 drafter는 #4301의 범위 밖이다.

| Drafter | stop 뒤의 낭비 | 그대로 둔 이유 |
|---|---|---|
| Prompt lookup | verify 위치만 | 줄일 draft forward가 없음 |
| DFlash | verify 위치만 | masked forward 한 번으로 block 전체를 만듦 |
| MTP | draft forward와 verify 위치 | block이 짧아지면 block 크기 조절, batch 행, `block_size - 1`개의 제안을 기대하는 테스트에 영향을 줌 |

## 3. 구현

| 파일 | 변경 |
|---|---|
| `speculative/full_model_drafter.rs` | loop 조건이 `sampler.stop_token_ids`도 검사 |
| `speculative/full_model_drafter_tests.rs` | sampler에만 있는 stop이 block을 끝내고, 빈 목록은 끝내지 않음 |
| `engine/speculative_full_model_tests.rs` | target이 제안된 stop을 확정하거나 거부할 때 모두 출력이 일반 decode와 같음 |

파일은 모두 `src/lib/mlxcel-core/src/`에 있다.

## 4. 검증

GB10, CUDA, temperature 0에서 각 checkpoint를 자기 자신의 drafter로 썼다. "이전" binary는 main `c5762edf1`에 PR #4299를 더한 것이다. 모든 행에서 이전, 이후, 일반 decode의 text가 같다.

| Checkpoint | Block 크기 | 이전 draft forward | 이후 |
|---|---|---|---|
| `stablelm-2-1_6b-chat-4bit`, issue의 명령 | 8 | 40 | 38 |
| `stablelm-2-1_6b-chat-4bit` | 6 / 11 | 30 / 33 | 27 / 29 |
| `internlm2_5-7b-chat-4bit` | 6 / 11 | 24 / 33 | 23 / 24 |
| `internlm3-8b-instruct-4bit` | 6 / 11 | 24 / 33 | 24 / 25 |
| `ernie-4.5-21b-a3b-pt-4bit` | 6 / 11 | 24 / 25 | 24 / 25 |
| `ernie-4.5-0.3b-4bit` | 6 / 11 | 14 / 15 | 14 / 15 |

- ERNIE의 횟수가 그대로인 것은 이 응답들이 이미 ERNIE 자신의 EOS인 `</s>`로 끝나기 때문이다. `<|end_of_sentence|>`로 끝나는 ERNIE 응답은 관찰하지 못했다.
- StableLM 2를 쓴 `mlxcel serve`에서 "Say hello."의 제안 수는 같은 text로 36에서 33으로 줄었다. 동시 요청 두 개도 이전과 같은 text를 반환한다.
- 수정이 없으면 새 drafter 테스트는 제안을 2개가 아니라 4개 반환한다. 기존 assertion은 바꾸지 않았다.

## 5. 주의 사항과 후속 작업

- **ERNIE 4.5 0.3B는 일부 prompt에서 drafter 유무에 따라 text가 다르다.** 이 변경 전부터 있던 동작이며 `MLXCEL_SDPA_DETERMINISTIC=1`로도 없어지지 않는다. "Say hello."에서는 출력 token 10(0부터 셈)이 처음 다르다. token 하나씩 decode하면 " friendly" 17.75, " wonderful" 17.75이고, 9-token verify block에서는 " wonderful" 17.75, " friendly" 17.625이다. 차이는 bf16 한 단계이므로, 잘못된 수락 판정이 아니라 block 폭에 따라 동점이 갈린 것이다.
- **Muse Glimmer 1.0은 문서와 주석의 설명과 달리 video processor를 선언한다.** 로컬 `processor_config.json`은 `meta-models/Muse-Glimmer-30B`의 파일과 동일하다. 이 파일에는 `video_compression_ratio`가 없고 mlxcel은 그 기본값을 4로 두므로, 코드는 원본 1.0 checkpoint에서도 1.5의 pooling으로 video를 받는다. Transformers의 해당 processor는 그 pooling 없이 28-pixel cell을 쓴다. 코드를 읽어 확인한 것이며 실행하지 않았고, 여기서 고치지 않았다.
