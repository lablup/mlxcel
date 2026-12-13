# PR #3924 - MTP 블록 verify에서 dense projection을 배치로 실행

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 열려 있음; #3912를 닫음; GB10 sm_121에서만 측정했고 `mlxcel-server --model-draft`는 다시 돌리지 않음)
**언어**: Rust, C++ (MLX `fast::cuda_kernel`을 통한 CUDA custom kernel), Python과 shell (CI 검사 하나)
**위험도**: 중간 (새 CUDA 커널이 Mellum과 Nemotron-H의 모든 블록 verify logit을 만든다; 시작 시 바이트 동일성 probe가 여전히 체크포인트마다 판정하고 `MLXCEL_GEMV_ROWS=0`으로 이전 plan을 복원할 수 있음)

## 요약

이슈 #3912는 MLX의 NVFP4 `fp_qmv`가 행 불변(row-invariant)이 아니라고 보고, Nemotron-H MTP 블록 verify가 projection을 배치할 수 있도록 행 불변 overlay를 요구했다. 이 PR은 그 전제가 틀렸음을 확인했다. Nemotron 3.5 Super NVFP4 팩은 Mamba, attention, latent, router, LM head projection을 BF16으로 저장하고(NVFP4는 expert뿐이다), 새 `fp_qmv_multirow_matches_per_row_bitwise`는 수정하지 않은 커널에서 통과한다. 두 체크포인트 모두에서 실제로 갈라지는 곳은 dense `matmul`이다. `M == 1`은 MLX의 `gemv_single`로, `M > 1`은 cuBLASLt로 간다. 그래서 PR은 `fp_qmv` overlay 대신 `mlxcel_core::gemv_rows`를 추가한다. 이 CUDA custom kernel은 입력 행 최대 16개에 대해 각 weight 행을 한 번만 읽고 행마다 `gemv_single`의 연산을 그대로 재현하며, Nemotron-H와 Mellum verify forward의 dense projection, router gate 곱, LM head가 이 커널을 거친다. GB10에서 게이트는 이제 두 체크포인트 모두에 완전 배치 plan을 제공하고, Nemotron-H의 4행 verify는 classic decode step 1.61개 비용이며(이전 3.43, 체인 4.00), Nemotron-H drafter는 블록 4에서 코드 프롬프트 기준 classic의 1.64~1.71배, 산문 프롬프트 기준 1.30~1.39배로 디코딩한다. Mellum 블록 2는 classic과 같은 수준이며(null arm의 편차 안), 개선이 아니다.

---

## 1. 문제 정의

### 1.1 배경

PR #3911(#3878)은 Mellum과 Nemotron-H 번들 MTP 헤드에 블록 verify를 추가했고, classic decode와 바이트 단위로 같은 plan만 제공하는 폭별 probe로 보호했다(#1201). GB10에서는 norm과 routed expert gather만 정확하게 배치되어 게이트가 `ROW_PROJECTIONS`를 제공했고, 두 drafter 모두 classic보다 느렸다(Nemotron-H 블록 4: classic 13.3~13.7 tok/s 대비 11.4~11.7). 완전 배치이지만 부정확한 verify는 블록 4에서 1.68 step으로, 정확한 plan의 3.42보다 훨씬 싸서 drafter를 classic의 약 1.5배로 올릴 수 있었다. #3911 리포트는 Nemotron-H의 불일치를 NVFP4 `fp_qmv` 커널 탓으로 돌렸고, #3912는 그 커널을 대상으로 작성되었다.

### 1.2 기존 문제점

- **원인 지목이 틀렸다.** Nemotron 3.5 Super NVFP4 팩의 safetensors 헤더는 모든 Mamba `in_proj` / `out_proj`, attention q/k/v/o, latent projection, router gate, LM head를 BF16 `[N, K]`로 저장한다. packed 텐서는 `switch_mlp.fc1` / `fc2`와 `shared_experts.up_proj` / `down_proj`뿐이며, 이는 #3878이 이미 같다고 측정한 행이다. 로드된 모델에서 survey의 `KIND` 줄도 projection을 `dense`로 보고한다.
- **`fp_qmv`는 행 단위로 같다.** 한 launch 안에서 각 행에 offset을 주고 `n_per_thread`를 `K`와 base pointer로 고르므로 모든 행이 같은 reduction 순서를 쓴다. 새 테스트가 shared expert의 shape에서 이를 확인한다.
- **dense 곱은 같지 않다.** `Matmul::eval_gpu`는 `M == 1`을 `gemv_single`로, `M > 1`을 cuBLASLt로 보내고 두 경로의 합산 순서가 다르다. Nemotron-H `in_proj` 블록에서 80~115바이트, LM head에서 220~454바이트, Mellum LM head에서 81~168바이트가 다르다.
- **행별 projection은 weight 트래픽을 늘린다.** projection을 행마다 실행하면 verify가 모든 dense weight를 행마다 한 번씩 읽는데, Nemotron-H step 트래픽의 대부분이 dense weight다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|-------------|
| 테스트가 다루지 않은 shape, dtype, alignment에서 새 커널의 행이 `gemv_single`과 달라짐 | 높음 | 낮음 (시작 probe가 로드된 체크포인트에서 plan을 classic decode step과 비교하고 차이가 있으면 다음 단계로 내려감) |
| MLX pin 갱신이 `gemv_single`의 lane 폭, 순회, reduction을 바꿈 | 중간 | 현재는 낮음 (커널은 pin `6371f1ce`의 `mlx/backend/cuda/gemms/gemv.cu`를 복제함; 변경되면 probe가 배치 plan을 거절하므로 손해는 속도이지 정확성이 아님) |
| 사용자가 Mellum이 빨라졌다고 오해 | 낮음 | 중간 (기록, PR 본문, 이 리포트 모두 classic과 같은 수준이라고 명시) |
| `mlxcel-server`에서 빠른 경로에 도달하지 못함 | 중간 | 중간 (이 호스트에서 서버는 `MLXCEL_ENABLE_MTP_B1=1` 없이는 B = 1 MTP burst를 거절함; 8 참고) |

---

## 2. 기술적 검토 사항

### 2.1 불일치 위치 찾기

이슈의 1단계 가설을 다음 세 가지 확인이 대체했다.

| 확인 | 결과 |
|---|---|
| Nemotron 3.5 Super NVFP4 팩의 safetensors 헤더 | projection, router gate, LM head는 BF16; NVFP4는 routed expert와 shared expert뿐 |
| `fp_qmv_multirow_matches_per_row_bitwise` (`ffi_tests.rs`), 4096→5376과 5376→4096의 무작위 NVFP4 weight, group 16, BF16 activation, 2~4행, per-tensor scale 유무 | 수정하지 않은 커널에서 행이 bit 단위로 같음 |
| `in_proj` shape에서 `block_matmul_differs_from_single_row_matmul` (`gemv_rows_tests.rs`) | 블록과 단일 행 `matmul`이 다름, 원인을 고정함 |

`qmm/fp_qmv.cu` overlay는 작성하지 않았다. 수정은 dense 쪽으로 옮겨졌다.

### 2.2 커널

`gemv_rows.cpp`는 `gemv_single`처럼 weight 행 하나에 warp 하나, `blockDim = (32, 8)`로 실행하고 입력 행마다 fp32 accumulator 하나를 둔다. 바이트를 결정하는 각 요소는 pin된 MLX의 `gemv_single`에서 가져왔다.

- lane step당 원소 수: `K % 128 == 0`이고 두 pointer가 4원소 정렬이면 4, 아니고 `K % 64 == 0`이고 2원소 정렬이면 2, 그 외 1. MLX는 host에서 고르지만 custom kernel의 launcher는 입력의 device pointer가 생기기 전에 실행되므로 커널 본문이 alignment를 검사한다. `x`의 행 `m`은 행 0에서 `m * K` 원소 뒤에서 시작하고 `n > 1`이면 `K % 64 == 0`이므로 모든 행이 첫 행과 같은 정렬을 가진다.
- 합산 순서: lane `l`이 열 `n * l + 32 * n * i + j`를 오름차순으로 `acc += (float)w * (float)x`로 순회하며, NVRTC는 MLX에서 nvcc가 하듯 이를 FMA로 축약한다.
- reduction: 16에서 1로 내려가는 `__shfl_xor_sync` butterfly로, float에 대한 `cg::reduce`와 같다.
- fp32 합계를 출력 dtype으로 한 번 cast한다.

본문은 MLX custom kernel port를 통해 dtype과 행 수마다 JIT 컴파일되므로 각 폭의 첫 호출은 컴파일 비용을 낸다.

실제 체크포인트에서의 하위 연산 survey, 블록 대 행, K = 2, 3, 4, `MLXCEL_SDPA_DETERMINISTIC=1`:

| 하위 연산 | Mellum | Nemotron-H |
|---|---|---|
| `gemv_rows`를 거친 attention q/k/v/o | 같음 | 같음 |
| `matmul`을 거친 attention `q_proj` | 다름 (5~15바이트) | 다름 (8~24) |
| `gemv_rows`를 거친 Mamba `in_proj` / `out_proj` | 해당 없음 | 같음 |
| `gemv_rows`를 거친 MoE latent projection | 해당 없음 | 같음 |
| `gemv_rows`를 거친 router gate | 같음 | index와 score 같음 |
| `gemv_rows`를 거친 LM head | 같음 | 같음 |
| `matmul`을 거친 LM head | 다름 (81~168) | 다름 (220~454) |
| routed expert와 나머지 모든 하위 연산 | 같음 | 같음 |

### 2.3 성능

같은 곱에서 cuBLASLt 대비 커널 시간(Nemotron-H, 4행): LM head 5.11 ms 대 5.26 ms, Mamba `in_proj` 1.01 대 1.05. 단일 행 곱 4번은 20.2 ms와 4.10 ms다.

`MLXCEL_SDPA_DETERMINISTIC=1`에서의 probe 판정: 모든 단계(완전 배치, router 제외 배치, 새로 추가한 RoPE와 router 제외 배치, norm과 routed expert만)가 두 체크포인트의 K = 2, 3, 4에서 같으므로 게이트는 완전 배치를 제공한다.

verify 비용, 64토큰 프롬프트 뒤 verify forward 하나를 classic decode step 단위로 표시(9회 중앙값, arm 교차 실행, `MLXCEL_SDPA_DETERMINISTIC=1`):

| Plan | Mellum K=2 | K=3 | K=4 | Nemotron-H K=2 | K=3 | K=4 |
|---|---|---|---|---|---|---|
| Decode-step 체인 | 1.65 | 2.35 | 3.30 | 2.00 | 2.99 | 4.00 |
| norm과 routed expert만 (이 PR 이전) | 1.62 | 2.16 | 2.81 | 1.82 | 2.63 | 3.43 |
| 완전 배치 (바이트 동일) | 1.43 | 1.85 | 2.29 | 1.22 | 1.43 | 1.61 |

`speculative_bench`, B = 1, temperature 0, 기본 attention(deterministic 스위치 없음), 5개 arm을 교차 실행한 3라운드, arm마다 프로세스 하나, sweep 전체를 `gpu-lock` 하나로, 라운드별 tok/s. Nemotron 3.5 Super, 블록 4:

| Arm | `Write a quicksort in Python.` (152토큰) | 기본 bench 프롬프트 (101토큰) |
|---|---|---|
| Classic | 13.5, 13.7, 13.5 | 13.5, 13.5, 13.3 |
| Classic 재실행 (null arm) | 13.5, 13.5, 13.8 | 13.7, 13.2, 13.7 |
| Drafter, decode-step 체인 (`MLXCEL_MTP_VERIFY_BLOCK=0`) | 10.3, 10.2, 10.2 | 8.1, 8.2, 7.8 |
| Drafter, 이 PR 이전 plan (`MLXCEL_GEMV_ROWS=0`) | 11.7, 11.6, 11.6 | 8.8, 9.3, 8.8 |
| Drafter, 배치 verify | 23.1, 22.4, 22.5 | 18.0, 17.5, 18.5 |

코드 프롬프트는 #3878의 결과를 재현하며(수락률 79.3%, 라운드당 수락 draft 2.38개) 배치 verify는 라운드마다 classic의 1.64~1.71배다. 산문 프롬프트는 수락률 57.0%(라운드당 1.71개)이고 비율은 1.30~1.39다. null arm의 변동은 최대 0.4 tok/s이고, 한 프롬프트의 모든 drafter 실행에서 수락률이 같다.

Mellum 2.1 12B, 블록 2, quicksort 프롬프트, 256토큰, 수락률 88.9%:

| Arm | tok/s |
|---|---|
| Classic | 44.8, 46.6, 45.8 |
| Classic 재실행 (null arm) | 46.2, 45.0, 46.4 |
| Drafter, decode-step 체인 | 42.0, 41.3, 41.5 |
| Drafter, 이 PR 이전 plan | 43.9, 43.0, 43.0 |
| Drafter, 배치 verify | 46.5, 45.8, 46.6 |

배치 verify는 모든 라운드에서 이전 plan보다 2.6~3.6 tok/s 앞서며, 이것이 확인된 Mellum 결과다. classic과의 차이는 null arm의 1.6 tok/s 편차 안에 있어 같은 수준이지 더 빠르지 않다. 블록 2는 verify 1.43 step과 헤드 step, 라운드 루프 비용으로 약 1.9토큰을 내고, 두 토큰이 따로 라우팅되는 routed expert가 Mellum step을 지배한다.

주의 사항: 수치는 main을 들여온 merge commit `91cbcea53` 이전, `53da2a7ec` 위의 브랜치에서 측정했다. 다른 빌드 작업이 호스트를 함께 썼다(null arm이 이를 측정한다). GB10 단일 실행 decode는 bimodal이므로 표는 방향과 라운드별 비율을 보여줄 뿐 고정된 속도 향상이 아니다.

### 2.4 출력 동일성

`MLXCEL_SDPA_DETERMINISTIC=1`에서 `mlxcel generate --temp 0 --show-reasoning`, 생성 텍스트를 바이트 단위로 비교:

- Nemotron-H, `-n 200`, `Write a quicksort in Python.`: classic, 블록 4 배치 verify(63라운드에서 draft 187개 중 137개 수락, 거절된 draft 50개 롤백), 블록 4 체인이 동일하다.
- Nemotron-H, 3,360자 프롬프트: classic 2회와 블록 4 배치 2회가 동일하다(60라운드에서 179개 중 140개 수락).
- Mellum, `-n 256`: 짧은 프롬프트에서 classic과 블록 2(137개 중 119개), 블록 4(299개 중 155개) 배치 verify, 긴 프롬프트에서 classic과 블록 2(147개 중 108개)가 동일하다.

### 2.5 호환성/의존성 관점

- **Breaking Changes**: 없음. decode는 계속 `matmul`을 호출하고 MLX overlay는 바뀌지 않았다.
- **새 의존성**: 없음. 커널은 CUDA port만 있는 `mlxcelverse` custom kernel이다(`.metal`과 `.rocm`은 null).
- **커널 계약**: `gemv_rows::product`는 2~16행(C++ 진입점은 1~16), `x`와 `w`는 bf16, f16, f32 중 같은 dtype, 입력 행은 자체 버퍼처럼 연속 배치(`gemv_rows.h`의 alignment 조건). 계약을 벗어나면 `product`는 `None`을 반환하고 호출자는 `matmul`이나 레이어 자체 forward를 쓴다.
- **대체 경로**: 양자화 레이어, LoRA 항이 활성화된 dense 레이어(`Linear::has_active_lora`, 신규), runtime LoRA가 활성화된 tied embedding은 자체 forward를 유지한다. `gemv_rows_available()`은 기본 장치가 CUDA GPU가 아니거나 재현 대상 gemv를 없애는 `MLXCEL_CUDA_DISABLE_GEMV=1`이 설정되면 false다.
- **Kill switch**: `MLXCEL_GEMV_ROWS=0`(`false`, `no`, `off`도 가능), 프로세스당 한 번 읽음; `docs/environment-variables.md`에 문서화. 끄면 forward가 블록 dense 곱을 `matmul`로 만들고 probe는 행별 plan으로 내려간다.
- **실행하지 않음**: Metal과 ROCm 빌드, CPU, sm_121 이외의 CUDA 장치(그곳에서는 probe가 체크포인트마다 판정), `mlxcel-server --model-draft`.

### 2.6 코드 품질 관점

- **테스트 커버리지**: `gemv_rows_tests.rs`(233줄)는 두 체크포인트의 모든 dense projection shape에서 BF16 2~16행(131072행 head 포함), 그리고 각 lane step을 다루는 폭에서 bf16, f16, f32로 블록의 모든 행을 단일 행 `matmul`과 bit 단위로 비교하는 테스트, `matmul` 불일치를 고정하는 테스트, 계약 테스트(`product_declines_outside_its_contract`), `linear_matches_the_layer_row_by_row`를 추가한다. 이 6개는 `cuda` feature 뒤에 있고(`172c97dd8`), `unavailable_off_cuda`는 다른 빌드에서 돈다. LoRA 대체 경로에는 전용 테스트가 없다. `mtp_block_verify_tests.rs`는 기존 inline 테스트를 옮기고 `the_ladder_runs_from_most_to_least_batched`를 추가한다. survey 모듈에 `gemv_rows` 행이 추가되었다.
- **기술 부채**: MLX pin을 따라가야 하는 `gemv_single` 연산의 수작업 복제본. CI dtype-key 검사가 이를 집계한다(대상 커널 11개에서 12개).

---

## 3. 기술적 선택과 그 이유

### 3.1 `fp_qmv`가 아니라 dense 곱을 고친다

**컨텍스트:** 이슈는 `fp_qmv` overlay를 지시했다. 1단계에서 `fp_qmv`는 이미 행 단위로 같고 불일치하는 곱은 dense임이 드러났다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| 이슈가 요구한 `qmm/fp_qmv.cu` overlay | 이슈 문구와 일치 | 이미 올바른 커널을 고침; 불일치는 남음 |
| `M == 1`도 cuBLASLt로 보내거나, decode와 verify 모두를 위한 행 불변 커널(Metal `mlxcel_core::row_invariant` 계약) | 두 경로에 커널 하나 | 모든 모델의 classic decode 바이트와 속도가 바뀜 |
| **선택: 행마다 `gemv_single`을 재현하는 블록 커널** | decode는 그대로; verify는 weight를 한 번만 읽음 | MLX 커널 연산의 수작업 복제본 |

**선택 이유:** 바이트 동일성 계약은 classic decode에 상대적이므로, 이미 실행 중인 decode 커널에 블록을 맞추는 것이 가장 싼 정확한 경로다. PR은 이슈와의 차이를 PR 본문과 이슈 코멘트에 기록하고 벤치마크 기록의 원인 지목을 정정한다.

**트레이드오프:** pin된 MLX 커널에 묶인다. probe가 drift를 잘못된 출력이 아닌 속도 저하로 바꾼다.

### 3.2 본문에서 alignment를 검사하는 JIT custom kernel

**컨텍스트:** `gemv_single`은 host에서 pointer alignment로 lane 폭을 고른다. MLX custom kernel의 launcher는 device pointer가 생기기 전에 실행된다.

**선택 이유:** 커널은 본문에서 `K`와 alignment를 검사하고 dtype과 행 수(`T`, `Rows` template 인자)마다 인스턴스화하므로 accumulator가 register에 남고 순회가 일치한다. 연속 행이므로 `n > 1`일 때 모든 행이 행 0의 정렬을 가진다.

**트레이드오프:** 첫 사용 시 dtype과 폭마다 NVRTC 컴파일 한 번; 최대 16행.

### 3.3 ladder에 `ROW_ROPE` 단계 추가

**컨텍스트:** MLX의 CUDA RoPE는 행 하나와 여러 행에 서로 다른 커널을 쓰므로(#2191), RoPE가 부정확하게 배치되는 호스트에서는 배치 projection 전부를 잃을 수 있었다.

**선택 이유:** `ROW_ROPE`는 RoPE와 router를 제외한 모든 것을 배치하며 `ROW_ROUTER`와 `ROW_PROJECTIONS` 사이에 놓인다. GB10에서는 probe가 같다고 판정하지만 실제로 실행되는 것은 아니다. 게이트는 `BATCHED`를 제공한다. Nemotron-H에는 RoPE가 없으므로 이 단계는 다른 호스트의 Mellum에 의미가 있다.

**트레이드오프:** 상위 단계가 실패하면 시작 시 probe 순회가 하나 늘어난다.

### 3.4 router gate 곱을 `NemotronHMoEGate::forward` 밖에서 만든다

**컨텍스트:** Nemotron-H gate는 한 메서드 안에서 `matmul(x, w_t)`를 계산한 뒤 라우팅한다.

**선택 이유:** `forward`를 곱과 새 `select(&gates)`로 나눠, verify는 `block_dense`로 곱을 만들고 패밀리 자체의 라우팅을 재사용한다. decode 경로는 여전히 `forward`를 호출하고 `forward`가 `select`를 호출한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
verify block, plan ROW_PROJECTIONS on GB10:
  norms, expert gathers over [1, K, ..]
  dense projections, router gate, LM head: K x one-row matmul (gemv_single), K weight reads

[After]
verify block, plan BATCHED on GB10:
  block_projection / block_dense / block_tied_head
    -> gemv_rows::linear / product / tied_head
         CUDA, dense, 2..16 rows, bf16/f16/f32 -> gemv_rows kernel: one weight read, gemv_single bytes per row
         otherwise (quantized, LoRA, MLXCEL_GEMV_ROWS=0, non-CUDA) -> layer forward / matmul
  cache writes, attention, Mamba conv/SSM: per position (unchanged)
decode step: matmul (unchanged)
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/lib/mlxcelverse/kernels/gemv_rows.cpp`, `gemv_rows.h`, `CMakeLists.txt`, `README.md` | CUDA custom kernel과 launcher, 계약, `gemv_rows_available()` |
| `src/lib/mlxcel-core/cpp/mlx_cxx_bridge.{h,cpp}`, `src/lib/mlxcel-core/src/lib.rs`, `build.rs` | FFI `gemv_rows`, `gemv_rows_available`; 빌드와 rerun 줄 |
| `src/lib/mlxcel-core/src/gemv_rows.rs` | kill switch를 포함한 `available()`, `product`, `linear`, `tied_head`, `MAX_ROWS = 16` |
| `src/lib/mlxcel-core/src/layers.rs` | `Linear::has_active_lora` |
| `src/models/mtp_block_verify.rs` | `ROW_ROPE` 단계, `block_projection`, `block_dense`, `block_tied_head`; 모듈 문서 정정 |
| `src/models/nemotron_h_mtp_block_verify.rs`, `nemotron_h.rs` | projection, gate 곱, LM head를 새 helper로; `NemotronHMoEGate::select` |
| `src/models/mellum_mtp_block_verify.rs` | projection, router gate, LM head(dense 또는 tied)를 새 helper로 |
| `src/lib/mlxcel-core/src/ffi_tests.rs`, `gemv_rows_tests.rs`, `src/models/mtp_block_verify_tests.rs`, survey 모듈 | 테스트와 survey 행 |
| `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`, `docs/environment-variables.md`, `docs/supported-models.md` | 원인 지목 정정, "After issue #3912" 절, `MLXCEL_GEMV_ROWS`, 패밀리 행 갱신 |
| `scripts/ci/check_kernel_dtype_keys.py`, `_test.sh` | 새 커널 등록 (대상 12개) |

### 4.3 데이터 모델 변경

없음.

---

## 5. 학습 포인트

### 5.1 커널을 탓하기 전에 weight를 확인한다

**개념:** 양자화 체크포인트가 모든 곳에서 양자화된 경우는 드물다. 레이어가 어떤 커널을 타는지는 텐서의 저장 dtype이 정한다.

**이 PR에서의 적용:** "NVFP4 팩"이라는 이름 때문에 #3911과 #3912는 `fp_qmv`를 지목했다. safetensors 헤더와 로드된 레이어의 `KIND`를 읽어 불일치 레이어가 BF16임을 확인했고, 그 결과 커널 overlay가 다른 수정으로 바뀌었다. 이는 #3911 리포트(2.1 표, 5.1, `fp_qmv` 핵심 용어)도 정정하지만 이 PR은 그 파일을 수정하지 않는다.

### 5.2 기준 커널을 교체하지 말고 재현한다

**개념:** 바이트 동일성은 상대적이다. 기준 경로(decode)를 바꿀 수 없다면 새 경로가 기준의 연산을 복제할 수 있다: lane 폭, 순회 순서, FMA 축약, reduction tree, 마지막 cast.

**이 PR에서의 적용:** `gemv_rows`는 weight 읽기를 공유하면서 블록의 모든 행에 `gemv_single`의 바이트를 준다. decode와 블록이 모두 새 커널로 옮겨가는 Metal `row_invariant` 모듈과 반대 계약이다.

### 5.3 probe가 깨지기 쉬운 복제본을 안전하게 만든다

**개념:** 다른 라이브러리 커널의 수작업 복제본은 어긋날 수 있다.

**이 PR에서의 적용:** 폭별 시작 probe가 로드된 체크포인트에서 제공 plan을 classic decode와 비교하므로, drift(MLX pin 갱신, 다른 GPU)는 다른 텍스트가 아니라 더 느린 단계로의 후퇴로 나타난다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| `gemv_single` | 단일 행 dense 곱을 위한 MLX CUDA 커널 | 새 커널이 재현하는 decode 기준 |
| cuBLASLt | MLX가 `M > 1`에 쓰는 NVIDIA GEMM 라이브러리 | 합산 순서가 달라 불일치의 원인 |
| `gemv_rows` | 새 다중 행 커널과 Rust wrapper | verify가 dense projection을 정확하게 배치하게 함 |
| `BlockVerifyPlan::ROW_ROPE` | 새 단계: RoPE와 router를 제외하고 모두 배치 | RoPE가 부정확하게 배치되는 호스트의 대체 경로 |
| `MLXCEL_GEMV_ROWS=0` | Kill switch | A/B 측정과 행별 plan으로의 롤백 |
| `MLXCEL_SDPA_DETERMINISTIC=1` | CUDA의 결정적 decode SDPA | 긴 프롬프트 바이트 비교에 필요 (#3898) |

### 관련 PR/이슈
- 이슈 #3912: 이 작업; PR이 닫으며 1단계 결과는 이슈 코멘트에 기록됨.
- 이슈 #3878, PR #3911: 이 PR이 기반으로 삼는 블록 verify, plan ladder, probe, 그리고 이 PR이 정정하는 `fp_qmv` 원인 지목.
- 이슈 #1201: MTP 바이트 동일성 계약.
- 이슈 #725: 이슈가 모델로 인용한 affine `qmv` 다중 행 overlay.
- 이슈 #1289: Metal affine 대응 작업.
- 이슈 #2191: CUDA RoPE 단일 행 대 다중 행 반올림.
- 이슈 #3898, PR #3908: cuDNN decode SDPA 비결정성.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 25 |
| 추가 줄 | +1205 |
| 삭제 줄 | -109 |
| 추가 테스트 | `gemv_rows_tests.rs` (233줄: CUDA 테스트 6개, 비 CUDA 테스트 1개), `ffi_tests.rs`의 `fp_qmv_multirow_matches_per_row_bitwise`, `the_ladder_runs_from_most_to_least_batched`, 새 survey 행 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 기능 | 1 | `mlxcel_core::gemv_rows` 커널, wrapper, kill switch |
| 성능 | 1 | 두 체크포인트 모두 배치 verify; Nemotron-H drafter는 classic의 1.3~1.7배 |
| 정확성 기록 | 1 | 벤치마크 기록, 환경 변수 문서, 모듈 문서의 `fp_qmv` 원인 지목 정정 |
| 테스트 | 1 | bit 단위 커널 테스트, `fp_qmv` 다중 행 테스트, ladder 테스트, survey 행 |
| 문서 | 3 | 벤치마크 기록 절, `MLXCEL_GEMV_ROWS`, supported-models 행 |

### 관련 커밋
| 해시 | 타입 | 메시지 |
|------|------|--------|
| `dea879817` | update | batch dense projections in the MTP block verify |
| `afad5aa40` | docs | record the batched MTP verify result on GB10 |
| `172c97dd8` | test | gate the gemv_rows comparisons behind the cuda feature |
| `91cbcea53` | merge | origin/main into the branch |

---

## 8. 후속 조치

### 완료 필요
- [ ] 두 패밀리에 대해 `mlxcel-server --model-draft` 재실행: drafter 없는 서버와의 바이트 동일성, 처리량.
- [ ] 서버의 `MLXCEL_ENABLE_MTP_B1` 기본값 재측정. 이 호스트에서 adaptive policy는 이 값이 없으면 B = 1 burst를 거절하는데(#3878 기록), drafter가 classic보다 느릴 때는 맞는 선택이었지만 이제 Nemotron-H drafting은 classic보다 빠르다.

### 모니터링 필요
- MLX pin 갱신 시 `gemv_rows_matches_single_row_matmul_bitwise`와 probe를 다시 실행한다. `gemv_single`이 바뀌면 게이트가 `BATCHED`를 거절하는 것으로 드러난다.
- Mellum drafting을 속도 목적으로 권하기 전에 n >= 3 교차 라운드와 null arm으로 classic 대비 drafter tok/s를 측정한다.

### 향후 개선 사항
- 실행하지 않음: Metal과 ROCm 빌드, CPU, sm_121 이외의 CUDA 장치.
- Mellum의 한계는 projection이 아니라 토큰당 expert 트래픽이다. 더 얻으려면 블록 전체에서 expert 읽기를 공유해야 한다.

---

## 부록

### A. 테스트 결과
- PR 본문 기준, GB10: `fp_qmv_multirow`와 `gemv_rows` 7개 통과; `nemotron_h`, `mellum`, `mtp_block_verify`, `speculative_exactness` 필터 181개 통과, 8개 ignored, `gpu-lock` 하에서; clippy `-D warnings`(cuda), `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py`, kernel dtype-key와 port-dispatch 검사 통과.
- CLI 바이트 동일성은 2.4와 같다.
- main을 병합한 head의 최종 게이트: 91cbcea53에서 통과 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): 커널 dtype-key, port-dispatch, NVRTC 헤더 검사 통과, clippy `-D warnings` (mlxcel과 mlxcel-core, lib와 tests) 경고 없음, mlxcel-core `fp_qmv_multirow gemv_rows qmv_multirow row_invariant` 15 통과와 mlxcel 1 통과, mlxcel 필터 nemotron_h, mellum, mtp_block_verify, speculative_exactness, mtp_prefill_capture, scheduler_burst_snapshot_tests, speculative_burst 274 통과, 0 실패, 8 무시 (`mtp_verify_subop` 필터는 lib 테스트와 일치하지 않음), contract 검사와 `cargo fmt --check` 통과
- 병합 시 CI: 브랜치 실행은 의도적으로 취소; 병합은 로컬 실행 결과를 근거로 한다.

### B. 성능 벤치마크
2.3과 `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`("After issue #3912") 참고. 공유 호스트 하나; 방향과 라운드별 비율.

### C. 참고 자료
- 이슈 #3912와 그 코멘트, #3924의 PR 본문, 위 벤치마크 기록, #3911 리포트(`TECHNICAL_REPORTS/0.10/3911-mtp-block-verify-gate-20261213.ko.md`).
