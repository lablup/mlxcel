# PR #4447 - 거부된 drafter가 서버를 classic 상태로 남기도록 수정

**날짜**: 2026-12-25
**상태**: 완료 (#4420 구현)
**언어**: Rust, Markdown
**위험도**: 낮음 (drafter와 함께 시작한 서버에서만, worker 시작 시 allocator cache를 한 번 비움)

## 요약

GB10에서 block-versus-chain exactness probe가 drafter를 거부한 Muse Glimmer 서버는 target, prompt, drafter 조합 12개 중 3개에서 drafter 없이 시작한 서버와 다른 temperature-0 텍스트를 반환했습니다. 원인은 시작 시 probe가 MLX allocator cache에 반납한 buffer입니다. 캐시된 위치가 256개 이상일 때 1-row decode attention을 처리하는 cuDNN engine의 결과가 그 cache 상태에 따라 달라졌습니다. 이제 worker는 요청을 받기 전에 이 buffer를 해제합니다. 세 target과 두 drafter로 서버를 새로 띄운 다섯 round에서, 거부된 drafter 서버의 응답 60개가 모두 classic 서버의 응답과 같았습니다. Inkling 2 Mini는 null arm을 둔 측정에서, 거부된 서버의 throughput이 이 변경 전후 모두 두 classic 서버 사이의 편차 안에 있었고 byte도 classic과 같았습니다.

## 1. 문제

#4438 이후로는 probe가 DFlash pairing을 거부하면 worker가 시작할 때 dispatch를 제거하므로, decode tick은 drafter 없는 서버와 같습니다. 그런데 GB10의 Muse Glimmer 1.0 target은 12개 조합 중 3개에서 여전히 classic과 달랐고, 매 실행마다 같은 방식으로 달랐습니다. `muse-glimmer-30b-4bit`의 산문 prompt(두 drafter 모두)와 `muse-glimmer-30b-optiq-4bit`의 코드 prompt(assistant)였고, 약 1150자 중 800~1100자 이후에 갈라졌습니다. 이슈는 두 서버 사이에 남은 차이로 시작 시 exactness warm을 지목했습니다.

## 2. 원인

### 2.1 Bisect

GB10, `muse-glimmer-30b-4bit`, assistant drafter(`muse-glimmer-30b-assistant`, block 16으로 서빙), #4438 측정과 같은 prompt와 요청 순서(24 token warm-up 뒤에 코드 prompt와 산문 prompt, `temperature: 0`, `max_tokens: 256`), arm마다 새 서버. 3~5행의 knob은 이 bisect에만 쓴 로컬 patch이며 PR에는 들어 있지 않습니다.

| Arm | 산문 응답 (`choices[0].message`의 MD5) | 코드 응답 |
|---|---|---|
| Classic (drafter 없음), main | `9e29b88b` | `c8a574fd` |
| 거부된 drafter, main | `7baa87d3` | `c8a574fd` |
| 거부된 drafter, 시작 시 probe 생략 | `9e29b88b` | `c8a574fd` |
| 거부된 drafter, probe 뒤에 probe chain 해제와 allocator cache 비우기 | `9e29b88b` | `c8a574fd` |
| Classic, 시작 시 같은 probe(폭 8) 실행 | `7baa87d3` | `c8a574fd` |
| Classic, `MLXCEL_SDPA_DETERMINISTIC=1` | `35e9a4ce` | `c8a574fd` |
| 거부된 drafter, `MLXCEL_SDPA_DETERMINISTIC=1` | `35e9a4ce` | `c8a574fd` |
| Classic (drafter 없음), main, session의 마지막 arm | `9e29b88b` | `c8a574fd` |

main의 두 hash는 #4438이 이 칸에서 매 실행 기록한 값과 같으므로 실패가 그대로 재현됩니다. 각 행이 말해 주는 것은 다음과 같습니다.

- probe가 없으면 거부된 서버는 classic과 같고, classic 서버가 probe를 실행하면 거부된 서버와 같아집니다. 차이는 전부 probe에서 오며 tick 경로와는 관계가 없습니다.
- probe의 판정과 model 상태를 그대로 둔 채 probe 뒤에 allocator cache만 비워도 classic byte가 돌아옵니다. 영향을 주는 것은 allocator 상태입니다.
- 결정적 decode attention(1-row step에서 cuDNN 대신 `sdpa_vector`)을 쓰면 두 서버가 서로 같아집니다. 민감한 kernel은 cuDNN decode attention입니다.

### 2.2 메커니즘

CUDA에서 캐시된 위치가 256개 이상이면 1-row decode attention은 cuDNN에서 실행됩니다. `MLXCEL_SDPA_PLAN_DEBUG=1`로 보면 512 위치 extent의 plan은 두 서버 모두 `eng8_k40=0_k41=2_k24=2_k38=1_k27=0`이고, knob 38이 stream-K입니다. #2128은 stream-K decode가 bitwise 재현되지 않는다고 지적했고, #3928 기록(`docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`)은 GB10의 stream-K decode engine이 같은 호출 300회에서 서로 다른 출력 2개를 내는 것을 측정했습니다(head_dim 64, Muse의 shape는 측정하지 않음). 이 engine의 결과가 입력 외에 무엇에 의존하는지는 여기서 분리하지 않았고, bisect가 보여 주는 것은 allocator 상태만으로 결과가 움직인다는 사실입니다. 새로 띄운 서버는 매번 같은 allocator 상태로 이 engine에 도달하므로 텍스트가 반복됩니다. 시작 시 probe가 해제된 buffer 약 1 GB를 allocator cache에 남긴 서버(4-bit target에서 assistant warm 뒤 측정, DFlash2 warm 뒤에는 120 MB)는 다른 상태로 도달하고, 텍스트도 다른 방식으로 반복됩니다. 갈라지는 지점은 응답 후반(1129자 reasoning 텍스트의 814번째 문자)으로, 캐시된 위치가 256개를 넘어 decode가 cuDNN으로 옮겨 가는 지점과 맞습니다.

plan cache 자체가 원인을 옮기는 것은 아닙니다. extent 256과 512의 decode plan은 두 서버 모두 probe가 아니라 첫 요청 중에 만들어집니다.

## 3. 수정

exactness probe를 실행하는 마지막 시작 단계인 `BatchScheduler::with_mtp_policy`는 이제 speculative dispatch가 붙어 있었으면 마지막에 `release_startup_probe_buffers`를 호출합니다. 이 함수는 row-window target이 보관하는 probe chain을 해제하고(`release_probe_chains`) allocator cache를 비웁니다. `with_speculative_dispatch`도 token-only dispatch(prompt lookup 또는 full-model drafter)를 거부할 때 이를 호출합니다. 그 경우 `with_mtp_policy`에는 dispatch가 보이지 않기 때문입니다. drafter 없는 서버는 probe를 실행하지 않았으므로 allocator 상태를 유지하고, byte도 바뀌지 않습니다. cache 비우기는 모든 backend에서 실행되며, 캐시된 buffer를 반납할 뿐입니다. 측정은 GB10에서만 했습니다.

## 4. Byte 일치

수정된 binary, GB10, #4438 protocol, 다섯 round. 각 round에서 target마다 classic 서버, assistant 서버, DFlash2 서버를 차례로 띄웁니다. 모든 drafter 서버가 `DFlash speculative dispatch disabled for this worker`를 기록했습니다. 각 칸은 그 round의 drafter 응답과 그 round의 classic 응답을 비교한 결과입니다.

| Target | Prompt | Drafter | r1 | r2 | r3 | r4 | r5 | 일치 |
|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | code | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-4bit | code | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-4bit | prose | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-4bit | prose | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-optiq-4bit | code | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-optiq-4bit | code | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-optiq-4bit | prose | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b-optiq-4bit | prose | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b | code | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b | code | dflash2 | same | same | same | same | same | 5/5 |
| muse-glimmer-30b | prose | assistant | same | same | same | same | same | 5/5 |
| muse-glimmer-30b | prose | dflash2 | same | same | same | same | same | 5/5 |

classic 응답은 다섯 round 모두 같았습니다.

## 5. Inkling 2 Mini

GB10, 번들된 DSpark drafter(`--model-draft`를 target 디렉터리로 지정, probe가 거부하고 #4438이 제거), 같은 세 요청, 세 round. 각 round에서 target마다 arm별로 새 서버를 띄워 classic A, 이 변경 전 binary와 이 변경의 거부된 drafter(둘의 순서는 round 2에서 바꿈), classic B 순으로 실행합니다. tok/s는 completion token 수를 요청 wall time으로 나눈 값입니다. delta는 그 round의 classic 두 arm 평균과 비교한 값이고, null은 (B - A)를 그 평균으로 나눈 값입니다.

### 5.1 `inkling-2-mini`

| Round | Prompt | Classic A | Classic B | Null (B-A)/평균 | 거부, 변경 전 | Delta | 거부, 이 변경 | Delta |
|---|---|---|---|---|---|---|---|---|
| 1 | code | 11.66 | 12.04 | +3.2% | 11.40 | -3.8% | 12.14 | +2.4% |
| 1 | prose | 12.10 | 12.22 | +1.0% | 11.73 | -3.5% | 11.90 | -2.1% |
| 2 | code | 11.81 | 11.62 | -1.6% | 11.69 | -0.2% | 11.88 | +1.4% |
| 2 | prose | 11.88 | 12.19 | +2.6% | 11.12 | -7.6% | 12.68 | +5.4% |
| 3 | code | 12.45 | 11.84 | -5.0% | 12.25 | +0.9% | 11.36 | -6.5% |
| 3 | prose | 12.75 | 11.90 | -6.9% | 12.74 | +3.4% | 11.97 | -2.9% |

- Null, classic A 대비 classic B: 평균 -1.13%, 범위 [-6.9, +3.2], n=6
- 거부된 drafter, 변경 전: 평균 -1.82%, 범위 [-7.6, +3.4], n=6
- 거부된 drafter, 이 변경: 평균 -0.38%, 범위 [-6.5, +5.4], n=6
- Byte: 거부된 서버의 응답이 그 round의 classic A와 같음 12/12.

### 5.2 `inkling-2-mini-4bit`

| Round | Prompt | Classic A | Classic B | Null (B-A)/평균 | 거부, 변경 전 | Delta | 거부, 이 변경 | Delta |
|---|---|---|---|---|---|---|---|---|
| 1 | code | 12.71 | 14.77 | +15.0% | 13.59 | -1.1% | 12.84 | -6.6% |
| 1 | prose | 14.20 | 14.48 | +2.0% | 15.59 | +8.7% | 13.92 | -2.9% |
| 2 | code | 14.73 | 14.74 | +0.1% | 15.79 | +7.2% | 14.06 | -4.6% |
| 2 | prose | 15.21 | 14.24 | -6.6% | 14.30 | -2.9% | 14.40 | -2.2% |
| 3 | code | 14.07 | 13.11 | -7.1% | 13.28 | -2.3% | 14.01 | +3.1% |
| 3 | prose | 13.35 | 14.42 | +7.7% | 13.98 | +0.7% | 15.25 | +9.8% |

- Null, classic A 대비 classic B: 평균 +1.84%, 범위 [-7.1, +15.0], n=6
- 거부된 drafter, 변경 전: 평균 +1.72%, 범위 [-2.9, +8.7], n=6
- 거부된 drafter, 이 변경: 평균 -0.56%, 범위 [-6.6, +9.8], n=6
- Byte: 거부된 서버의 응답이 그 round의 classic A와 같음 12/12.

이슈가 기록한 느려짐(Mini가 네 round 모두 classic보다 1~8% 느림, 같은 round의 두 classic 서버 차이는 최대 12%)은 여기서 재현되지 않았습니다. 이 변경 전에도 거부된 서버의 delta는 두 target 모두 0을 사이에 두고 흩어져 있고(평균 -1.8%, +1.7%), 같은 round의 두 classic 서버 차이(Mini 최대 7%, Mini 4-bit 최대 15%)와 크기가 같습니다. 이 변경 뒤에도 마찬가지입니다. lock을 잡지 않은 사이에는 다른 agent의 GPU 작업과 host를 공유했고, null arm이 그 영향을 흡수하지만 null 폭도 넓어집니다. 이 protocol에서 거부 자체의 비용은 측정되지 않으므로 따로 고칠 원인이 남아 있지 않으며, null은 이 모델에서 세네 round로는 1~8% 차이를 원인에 귀속할 수 없는 이유를 보여 줍니다. 변경 전 binary는 probe 뒤 allocator cache에 1.19 GB(Mini)와 220 MB(Mini 4-bit)를 남겼고, 이 변경은 그것을 해제합니다.

## 6. 테스트

- `scheduler_startup_probe_release_tests::a_declined_dflash_worker_releases_the_probe_buffers`: gate가 거부하는 DFlash pairing을 가진 Qwen4 fixture worker가 allocator cache를 해제한 상태로 요청을 받기 시작하고, 계속 들고 있는 array는 내용을 유지합니다. 수정을 되돌리면 실패합니다(`declined DFlash: the worker serves its first request with 16788000 bytes left in the allocator cache`).
- `scheduler_startup_probe_release_tests::an_admitted_dflash_worker_releases_the_probe_buffers_and_keeps_its_dispatch`: 허용된 pairing은 dispatch를 유지하고, cache는 해제되며, 들고 있는 array는 내용을 유지합니다. 수정을 되돌리면 실패합니다.
- `scheduler_startup_probe_release_tests::declined_prompt_lookup_releases_the_probe_buffers`: Qwen4-Exp gate가 거부한 prompt lookup은 `with_speculative_dispatch`에서 꺼지고 그 자리에서 cache를 해제합니다. 수정을 되돌리면 실패합니다.
- `scheduler_startup_probe_release_tests::a_declined_full_model_drafter_releases_the_probe_buffers`: 같은 gate가 거부한 full-model drafter는 같은 자리에서 cache를 해제합니다.
- `scheduler_startup_probe_release_tests::a_worker_without_a_drafter_keeps_its_allocator_cache`: drafter 없는 worker는 cache를 유지합니다.

byte 수준의 실패는 실제 checkpoint와 CUDA가 필요하므로 unit test로 두지 않았습니다. 재현 방법: GB10에서 `--features cuda`로 `mlxcel-server`를 빌드하고, `-m models/muse-glimmer-30b-4bit` 서버와 여기에 `--model-draft models/muse-glimmer-30b-assistant`를 더한 서버를 띄웁니다(`--ctx-size` 없음). 각각에 warm-up `Say hello in one short sentence.`(`max_tokens` 24)를 보낸 뒤 `Write a Python class implementing an LRU cache with get and put methods, with type hints and docstrings, followed by a few unit tests.`와 `Describe the history of the city of Rome from its founding to the fall of the western empire, in a few paragraphs.`를 이 순서로 보내고(`temperature` 0, `max_tokens` 256, `model`은 디렉터리 이름), `choices[0].message`를 비교합니다. 이 변경 전에는 산문 응답이 `reasoning`의 814번째 문자에서 달라지고, 변경 후에는 같습니다.

## 7. 검증

하드웨어: NVIDIA GB10(sm_121, `MLX_CUDA_ARCHITECTURES=121`), driver 580.196.07, kernel 7.0.0-1028-nvidia. 빌드는 `cargo build --release --features cuda`이며, GPU를 쓰는 모든 process는 host의 GPU lock 아래에서 실행했습니다. Checkpoint: `muse-glimmer-30b-4bit`, `muse-glimmer-30b-optiq-4bit`, `muse-glimmer-30b`, `muse-glimmer-30b-assistant`, `muse-glimmer-30b-dflash2`, `inkling-2-mini`, `inkling-2-mini-4bit`.

| 검사 | 결과 |
|---|---|
| Release lib test binary, `scheduler_startup_probe_release` (`MLX_ENABLE_TF32=0`, `--test-threads=1`) | 5 통과 (main merge 후). merge 전에 `config.rs`를 base commit으로 되돌렸을 때는 당시 검증하던 probe 실행 세 경로가 실패하고 drafter 없는 경우는 통과 |
| Release lib test binary, filter `server::batch`, `dflash`, `speculative`, `mtp_policy` (`--skip honest`, `--test-threads=1`, `MLX_ENABLE_TF32=0`) | 1073 통과, 0 실패, 68 ignored (main merge 후 재실행) |
| `cargo clippy --release --features cuda --lib --tests -- -D warnings` (main merge 후) | 통과 |
| `cuda_qmm_determinism`, `--include-ignored` (`verify-test-cuda-qmm-determinism`의 test를 release profile로 빌드해 lock 아래에서 실행, `MLXCEL_REQUIRE_MODELS=1`, `MLX_ENABLE_TF32=0`) | 5 통과 |
| Byte 일치, 새 서버 다섯 round (4절) | 60/60 |
| Inkling 2 Mini null arm 측정 (5절) | 응답 24/24가 classic과 같음 |
| 변경한 Rust 파일의 `cargo fmt --check`, `make verify-used-by`, `make verify-env-var-docs`, `scripts/ci/check_cross_repo_refs.py`, `check_technical_reports_layout.py`, `gen_reports_index.py --check` | 통과 |

`cuda_qmm_determinism`, byte 일치, Inkling 2 Mini 행은 main을 branch에 merge하기 전에 측정했으며 다시 실행하지 않았습니다. 실행하지 않은 것: workspace 전체 all-targets clippy, 전체 CUDA suite(`make verify-test-cuda`), Metal과 ROCm의 모든 검사. Metal에서 이 변경은 시작 probe 뒤에 allocator cache를 비우는 것뿐이며, 그곳의 byte는 측정하지 않았습니다.

## 8. 후속 작업

- stream-K decode engine은 CUDA 기본값으로 남습니다(#3928은 `MLXCEL_SDPA_DETERMINISTIC`을 opt-in으로 유지). probe뿐 아니라 첫 요청 전에 allocator 상태를 바꾸는 다른 변경도 GB10 서버의 temperature-0 텍스트를 256 위치 이후에서 바꿀 수 있습니다. 이 PR은 거부된 drafter가 일으킨 경우를 없앱니다.
- PR #4433(이 PR보다 먼저 main에 merge됨)은 `with_speculative_dispatch`의 Qwen4-Exp prompt-lookup 거부를 full-model drafter까지 포함하는 token-only 거부로 바꿨고, 거부된 target은 그 drafter의 가중치를 더 이상 load하지 않습니다. `release_startup_probe_buffers` 호출은 그 블록에 그대로 있으며, 이 호출이 빠지면 `declined_prompt_lookup_releases_the_probe_buffers`와 `a_declined_full_model_drafter_releases_the_probe_buffers`가 실패합니다.
- #4419(진행 중)는 Muse Glimmer와 Inkling 2의 CUDA verify를 정확하게 만드는 작업입니다. 그 작업이 허용하는 pairing은 dispatch를 유지하며, 이 해제는 그 probe 뒤에도 그대로 실행됩니다.
