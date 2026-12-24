# 기술 보고서: PR #4368 - MLX의 라우팅, norm, MoE 레이어 설정 해석 정리

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4302를 닫음)
**언어**: Rust, 문서
**위험도**: 중간 (전체 크기 DeepSeek-V2의 expert 라우팅과 LongCat의 계산이 바뀜)

## 요약

MLX 모델이 설정값 세 개를 체크포인트의 모델링 코드와 다르게 읽고 있었다. 이제 전체 크기 DeepSeek-V2 체크포인트는 자체 gate가 고르는 것과 같은 expert로 라우팅한다. LongCat-Flash와 Mistral 4의 latent norm은 참조 구현의 고정 epsilon을 쓴다. Llama 4는 `moe_layers`를 따르며, interleave step이 0이어도 panic이 나지 않는다. 이 값들을 쓰지 않는 체크포인트는 이전과 같은 토큰을 출력한다.

## 1. 문제 정의

PR #4297이 설정 해석 여덟 가지를 정리하면서 다음 세 가지를 남겨 두었다.

| 설정값 | 기존 MLX | 참조 구현 |
|---|---|---|
| DeepSeek-V2 `topk_method: group_limited_greedy` | 무시하고 항상 전체 top-k | 함께 배포된 `MoEGate.forward`는 최고 점수가 높은 `topk_group`개 그룹 안에서만 고름 |
| LongCat-Flash와 Mistral 4의 latent norm epsilon | `rms_norm_eps` (공개된 LongCat은 1e-5) | `modeling_longcat_flash.py`와 transformers의 `Mistral4RMSNorm` 모두 1e-6 고정 |
| Llama 4 `moe_layers`, `interleave_moe_layer_step` | 목록은 무시, step 0이면 panic | 목록이 step보다 우선 (transformers), step 0이면 MoE 레이어 없음 (vLLM) |

## 2. 기술적 결정

| 결정 | 이유 |
|---|---|
| V2 규칙을 `mlxcel-model-spec`의 `ExpertSelection::deepseek_v2`에 둠 | 두 백엔드가 같은 코드로 방식을 해석한다. OpenXLA 라우터에는 그룹 마스크가 없으므로, 그룹을 제외하는 설정은 계속 거부한다 |
| `group_mask_scores_by`가 그룹 순위 기준을 인자로 받음 | DeepSeek-V3는 그룹의 상위 두 점수 합으로, V2는 최댓값으로 순위를 매긴다. 마스킹 루틴 하나로 둘 다 처리하고, 기존 호출부는 합을 그대로 쓴다 |
| 그룹 제한 gate는 f32로 점수를 계산 | 배포된 gate도 f32를 쓴다. 반정밀도에서는 가까운 점수가 같은 값으로 반올림되어 그룹 하나가 통째로 빠질 수 있다. 가중치는 activation dtype으로 돌려주므로 residual이 f32로 승격되지 않는다 |
| `noaux_tc`는 일반 top-k를 유지 | DeepSeek-VL2 27B에는 sigmoid gate가 필요하며, #4303에서 추가한다 |
| partition profile은 목록이 잘못되면 step 기준으로 되돌아감 | 크기를 추정하는 용도일 뿐이고, 오류는 로더가 보고한다 |

## 3. 구현

| 파일 | 변경 |
|---|---|
| `mlxcel-model-spec/src/moe_router.rs` | `ExpertSelection`과 오류 처리 |
| `src/models/switch_layers.rs` | `GroupScore`와 `group_mask_scores_by` |
| `src/models/deepseek_v2.rs` | 설정 필드 세 개, f32로 계산하는 마스크 gate, 범위를 벗어난 선택 개수에 대한 로드 오류 |
| `src/models/longcat_flash_ngram.rs`, `mistral4.rs` | latent norm 네 곳에 `LATENT_NORM_EPS` 적용 |
| `src/models/llama4.rs` | `moe_layers`, step 기본값 1, `TextArgs::is_moe_layer`, dense 레이어를 `feed_forward`에서 로드 |
| `partition_profile_heuristics.rs` | 로더와 같은 MoE 마스크 사용 |

기존 Llama 4 로더는 dense 레이어를 `mlp`에서 찾았다. Maverick 4-bit 변환본은 dense 레이어를 `feed_forward`에 저장하므로 로드할 수 없었다.

## 4. 검증

GB10, CUDA, greedy. 변경 전후 빌드를 비교했다.

| 체크포인트 (4-bit) | 결과 |
|---|---|
| deepseek-v2-lite, mistral-small-4-119b-2603, llama-4-scout | 이슈의 프롬프트(1~8토큰에서 끝남)와 더 긴 프롬프트의 128토큰 모두 동일 |
| deepseek-vl2-small | 48토큰 동일 |
| longcat-flash-lite | 문장이 자연스러움. 토큰 2와 토큰 48에서 갈라지며, 두 빌드 모두 같은 두 후보가 앞서고 차이는 0.25 이하 |

LongCat을 4,096개 위치에서 teacher-forced 방식으로 추적한 결과:

| 항목 | 값 |
|---|---|
| 결정이 뚜렷한 위치(1, 2위 차이 2 이상)의 top-1 불일치 | 1,569개 중 0개 |
| 나머지 위치의 top-1 불일치 | 2,527개 중 140개, 가장 큰 차이 0.75 |
| perplexity, 변경 전과 후 | 24.94, 24.91 |

V2 규칙은 V2.5-1210에 들어 있는 `MoEGate` 클래스를 PyTorch로 실행해 확인했다. 공개된 라우팅 설정(expert 160개, 그룹 8개 중 3개 유지, 6개 선택)에 합성 가중치를 넣었다. 단위 테스트는 MLX gate가 같은 expert를 고르는지 검사하며, 일반 top-k와 상위 두 점수 합이 모두 다른 결과를 내는 입력을 쓴다.

세 항목의 테스트는 기존 코드에서 실패하고 새 코드에서 통과한다. CUDA에서 `models::` (4,403개), `distributed::pipeline` (454개), `loading::` (519개)이 통과했다.

## 5. 한계와 후속 작업

- `group_limited_greedy`를 쓰는 체크포인트는 실행하지 않았다. 4-bit V2.5-1210은 132.7 GB여서 GB10에 올라가지 않는다. Maverick도 실행하지 않았다.
- CUDA에서 `models::`를 돌리면 가끔 `muse_glimmer::prefill` 테스트가 잘못된 메모리 접근으로 중단된다. 기존 코드는 4번 중 1번, 새 코드는 6번 중 2번이었다.
- Llama 4의 tensor-parallel 계획은 아직 dense 레이어를 `mlp`로 적고 있다. 이 계획을 쓰는 런타임은 아직 없다.
- Metal에서는 실행하지 않았다.
