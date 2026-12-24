# 기술 보고서: PR #4153 - seed와 위치로 키를 정한 Gumbel noise

**작성일**: 2026-12-20
**상태**: 완료 (closes #4135, MTP와 Metal/ROCm 검증은 #4154에서 후속)
**언어**: Rust, C++ (FFI op 하나), Markdown
**위험도**: 중간 (모든 sampling decode 경로를 건드린다. seed가 없거나 필터가 있는 행은 기존 경로를 유지하지만, seed가 있고 필터가 없는 출력은 이전 릴리스와 달라진다)

## 요약

seed가 있는 요청은 MLX의 프로세스 전역 key 수열에서 sampling noise를 뽑았다. 그래서 logit이 같아도 어떤 행과 step을 공유하는지, speculative round가 draft token을 몇 개 제안했는지에 따라 이어지는 출력이 달라졌다. 이제 truncation 필터가 없는 seed 행은 (seed, 절대 위치, token id)로 키를 정한 Gumbel noise를 뽑는다. 따라서 logit이 고정되면 같은 seed는 단독일 때, batch 안에서, pipeline submit을 거칠 때, draft 수가 달라도 같은 token을 낸다. op 기반 구현 하나가 모든 backend를 담당하며, 빌드와 테스트는 CUDA에서만 했다.

## 1. 문제 정의

scheduler는 행의 첫 sample 전에 전역 RNG를 행마다 다시 seed했고 (#347), fused batch kernel (#900)은 step마다 noise tensor 하나를 뽑았다. batch 구성이나 verify 위치 수가 바뀌면 seed 행 아래의 key 수열이 밀렸다.

## 2. 기술적 결정

- **noise 원천.** (seed, 위치)를 host에서 splitmix64로 섞어 행마다 Threefry key 하나를 만든다. 새 FFI op `random_bits_row_keys`는 MLX의 기존 `RandomBits` primitive를 `[B, 2]` key 배열로 만든다. 리뷰에서 MLX pin의 CPU, Metal, CUDA, ROCm 구현을 확인했다. 각 구현은 key마다 출력의 연속된 몫을 주므로 행 r은 key r에만 의존한다. token은 `argmax(logits / T - log(-log(u)))`이고, `u`는 23 bit와 반 단계로 만들어 0이나 1에 닿지 않는다. backend kernel은 새로 쓰지 않았다.
- **범위.** seed가 있고, temperature가 0보다 크고, top-k, top-p, min-p 등 truncation이나 adaptive sampler가 없는 행이다. bias, penalty, grammar mask는 먼저 적용된다. seed가 없거나 필터가 있는 행은 전역 경로를 유지한다. `mlxcel-server`의 기본 필터 (`--top-k 40 --top-p 0.95 --min-p 0.05`) 때문에 `seed`와 `temperature`만 지정한 요청은 범위 밖이며, 문서에 이를 적었다.
- **위치**는 모든 경로에서 `prompt_len + generated.len()`이다. per-row chain, fused batch (키 행과 비키 행을 행마다 선택), decode graph step (key와 mask를 step마다 staging하므로 replay가 새 key를 받는다), lookahead submit (token이 진행 중이면 +1), prompt-lookup verify와 DFlash sampled verify (제안이 키 draw와 같을 때만 수락), DFlash 첫 bonus가 해당된다.
- **MTP는 전부 비키 상태로 둔다.** batch Gemma 4 MTP target은 `sample_seed_rows`를 부르며, 리뷰에서 이 함수를 main 동작으로 되돌렸다. 키를 쓰는 `sample_seed_rows_keyed`는 batch DFlash burst만 쓴다. 한 요청 안에서 키 draw와 전역 draw가 섞이지 않는다. MTP에 키를 적용하려면 MTP target trait에 위치 인자가 필요하다 (#4154).
- **전역 key 소비.** graph step은 모든 행이 키 행이어도 main처럼 host key counter를 진행시킨다. graph 밖에서는 키 행이 전역 key를 소비하지 않으므로, 같은 per-row step을 공유하는 비키 행은 main과 다른 key를 본다. 그런 행은 원래부터 batch에 의존했다.

## 3. 검증 (CUDA, GB10, `MLX_ENABLE_TF32=0`)

- `sampling_keyed_tests` (9개)와 `engine::keyed_draw_tests` (3개): key 유일성, 행별 key 독립성, seed와 위치에 걸친 tempered softmax 대비 chi-square, 인접 위치 독립성, seed 행이 단독, 혼합 batch, 진행 중인 step, draft 수 0~4에서 동일함을 확인한다.
- `decode_graphs_tests::a_keyed_step_replays_with_each_steps_own_keys`: 전부 키 행인 batch와 혼합 batch에서 replay가 eager 평가와 같고, 다음 host key가 비키 실행과 같다.
- mlxcel-core `decode_graphs|sampling|engine::|drafter::dflash`: 520개 통과. root `server::batch::|gemma4_mtp_target|commands::`: 834개 통과. mlxcel-core의 `-D warnings` clippy, `cargo fmt --check`, `make verify-used-by` 통과.
- seed가 있고 필터가 없는 요청의 token 출력을 그대로 고정한 테스트나 fixture는 없으므로, Metal이나 ROCm 기대값이 보이지 않게 바뀌는 일은 없다.

## 4. 알려진 한계

- Metal과 ROCm은 빌드하거나 돌리지 않았다 (#4154).
- seed가 있는 MTP 출력은 여전히 batch와 draft 수에 의존한다 (#4154).
- 불변성은 logit 수치 범위 안에서만 성립한다. batch-invariant kernel이 없으면 batch logit은 B = 1과 여전히 다르다.
- drafter score 결합은 #4133으로 남긴다.
