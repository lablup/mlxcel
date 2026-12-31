# 기술 보고서: PR #4617 - MIR 디코딩 속도

**작성일**: 2026-12-29
**상태**: 완료, 머지 전 보고서 기록 (#4616을 닫음)
**언어**: Rust, C++ (Metal), Python, 문서
**위험도**: 중간 (퓨즈드 커널이 DeepSeek-V4와 GLM5-Next도 실행하는 코드를 대체함)

## 요약

MIR-11B가 Apple GPU에서 같은 토큰을 내면서 더 빨라졌다. hyper-connection은 Metal 커널 두 개로 실행되고, 라우팅되는 expert가 하나인 레이어는 가중치를 바로 곱한다. 자기추론(self-speculation)의 초안은 CPU 대기 없이 검증으로 넘어가며, Metal에서 `linear_speculative`의 기본 블록은 16에서 8토큰이 되었다. 서버에서 `ar`는 `main`의 약 1.7배, 자기추론은 1.8배에서 2.6배 빠르다.

## 1. 문제 정의

M3 Ultra에서 `main`의 디코딩 속도는 `ar` 14.1 tok/s, `linear_speculative` 18.9 tok/s였다(코드 프롬프트, 128토큰, 명령줄). 원인은 네 가지였다.

- hyper-connection마다 게이트, Sinkhorn 20회, collapse를 수십 개의 그래프 연산으로 만들었고, 토큰당 72번 반복했다.
- 라우팅되는 expert가 정확히 하나인 레이어도 gather와 라우팅을 수행했다.
- 자기추론이 검증을 만들기 전에 CPU에서 초안을 읽었고, 라운드마다 쓰지 않는 버퍼를 해제했다.
- 블록 16은 라운드당 약 135ms, 블록 8은 약 111ms가 걸리는데 채택되는 토큰 수는 거의 같았다.

## 2. 기술적 결정

| 선택지 | 판단 |
|---|---|
| **채택: collapse와 expand를 퓨즈드 Metal 커널 두 개로 실행** | 다른 백엔드와 폭이 4가 아닌 경우는 그래프 연산을 유지한다 |
| CUDA와 HIP 커널도 함께 이식 | 보류: 해당 환경에서 측정한 것이 없다 |
| **채택: expert가 하나면 바로 곱함** | 모든 백엔드에 적용하며, expert 가중치가 1로 정규화될 때만 적용한다 |
| 그 가중치를 계산하지 않고 1로 간주 | 유지: `sqrtsoftplus` 게이트 logit이 -57보다 작을 때만 1과 다른데, MIR의 가중치로는 logit의 절댓값이 29를 넘지 않는다 |
| **채택: Apple GPU의 `linear_speculative`는 블록 8** | 모든 토큰을 검증이 결정하므로 길이는 속도만 바꾼다. 코드, 영어, 한국어에서 8, 16, 32 중 가장 빨랐다 |
| 모든 곳에서 블록 8 | 기각: 블록 디퓨전, CUDA, ROCm은 16을 유지한다 |
| 초안과 검증을 forward 한 번으로 합침 | 미적용: 이 하드웨어에서 예상 이득이 작고 측정하지 않았다 |

## 3. 구현

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcelverse/kernels/hyper_connection.{cpp,h}` | collapse와 expand 커널. collapse는 mlx-vlm에서 가져와 수정 (`NOTICE` 참조) |
| `src/models/deepseek_v4_hyper.rs` | 커널과 그래프 연산 중 선택. 이 값을 쓰는 모든 계열에서 `hc_sinkhorn_iters`를 10,000으로 제한 |
| `src/models/deepseek_v4_moe.rs` | 라우팅 expert가 하나일 때의 직접 경로 |
| `src/models/mir/generate.rs`, `mir/mod.rs` | 초안을 GPU에 유지, 공용 캐시 정리 주기, 모드와 장치별 기본 블록 길이 |
| `src/commands/generate_mir.rs`, `src/server/diffusion_worker_mir.rs` | 명령줄과 서버에서 이 기본값 사용 |
| `scripts/bench_mir_modes.py` | 어느 백엔드에서나 `ar`, 자기추론, 블록 디퓨전을 블록 길이별로 측정 |

## 4. 측정

모두 Mac Studio(M3 Ultra, 512GB)에서 `lablup/MIR-11B-preview` bf16을 f16으로 로드해 greedy로 측정했다.

### 서버, `main`과 이 PR 비교

`/v1/chat/completions`로 한 번에 한 요청씩, thinking 끔, 새 토큰 최대 192개, 워밍업 요청 1회, 순서를 뒤집어 두 번 실행했다. 값은 토큰 수를 전체 요청 시간으로 나눈 것이므로 프롬프트를 읽는 시간이 포함되며, 두 번의 평균이다. `main`은 release 빌드, PR은 검토 수정 전의 `test-fast` 빌드(최적화 수준은 같고 LTO 없음)였다. `main`에는 블록 16, PR에는 블록 8이 적용되었다.

| 프롬프트 | `ar` `main` | `ar` PR | `linear_speculative` `main` | `linear_speculative` PR | PR 블록 디퓨전 |
|---|---:|---:|---:|---:|---:|
| 코드 1 | 12.8 | 22.1 | 26.3 | 48.9 | 24.6 |
| 코드 2 | 12.8 | 22.1 | 22.8 | 46.5 | 23.5 |
| 영어 1 | 12.9 | 22.2 | 8.8 | 22.9 | 25.5 |
| 영어 2 | 12.9 | 22.3 | 11.0 | 28.5 | 14.5 |
| 한국어 1 | 12.8 | 22.2 | 12.0 | 28.4 | 15.2 |
| 한국어 2 | 12.9 | 22.3 | 11.2 | 27.2 | 14.6 |
| 3,417토큰 문서 | 7.6 | 12.9 | 10.8 | 19.3 | 9.6 |

- `ar`와 `linear_speculative`의 답변은 두 빌드에서 동일했고, 일곱 프롬프트 모두에서 `linear_speculative`는 `ar`와 같은 텍스트를 냈다.
- 긴 프롬프트의 첫 토큰까지의 시간은 `ar`에서 9.9초에서 5.8초로, `linear_speculative`에서 9.8초에서 5.7초로 줄었다.
- 블록 디퓨전은 PR에서만 한 번 측정했다. 자체 답변을 생성하므로 텍스트를 읽지 않고 다른 열과 속도를 비교할 수 없다. 첫 토큰까지의 시간은 짧은 프롬프트에서 약 1.1초, 문서에서 6.9초였다.

### 명령줄, 블록 길이별

`docs/block-diffusion.md`의 표(128토큰, 칸마다 1회)에서 블록 8의 `linear_speculative`는 코드 42.6, 영어 29.7, 한국어 26.8 tok/s이고, `ar`는 각각 23.5, 22.3, 23.4 tok/s이다. 모든 칸에서 토큰 id가 `ar`와 같다. 블록 디퓨전은 pass당 약 한 토큰을 확정해 세 프롬프트 모두에서 `ar`보다 느렸다.

### 기타

- GLM-5.3-Flash 4-bit의 forward 1회는 약 230ms에서 188ms가 되었다.
- 최대 메모리는 늘지 않았다. 2,000토큰 답변에서 28.3GB 대 28.4GB, 7,145토큰 프롬프트에서 56.9GB 대 57.7GB이다.

## 5. 검증

- `main`과의 teacher-forced logit 비교: MIR 폭 1, 8, 256과 GLM-5.3-Flash 폭 1, 8에서 판정이 확실한 위치의 top-1 불일치는 없다. MIR 폭 1의 불일치 1건은 동점이다.
- DeepSeek-V4-Flash는 로드와 생성이 되며, 한 빌드에서 퓨즈드 커널과 그래프 연산을 비교하면 3,472개 위치 중 판정이 확실한 1,627개에서 불일치가 없다.
- 검토에서 찾아 수정한 것(재현 가능한 결함에는 테스트 추가): `hc_eps`가 0일 때 collapse 커널의 NaN, 상한 없이 Metal 루프 횟수가 되던 `hc_sinkhorn_iters`, launch 크기의 32비트 오버플로 가능성, hidden size 4에서 컴파일되지 않던 커널, 중앙값 0.07ms만 화면에 남던 초안 미리보기(수정 후 57ms).

## 6. 한계와 남은 점

- 측정하지 않은 것: CUDA, ROCm, M3 Ultra 이외의 Apple GPU. 다른 장치는 `scripts/bench_mir_modes.py`로 측정한다.
- DeepSeek-V4-Flash는 `main` 바이너리와 비교하지 않았다.
- 자기추론의 속도 향상은 초안이 얼마나 채택되는지에 달려 있어 텍스트에 따라 다르다.

## 7. 배운 점

- CPU에서 배열을 읽으면 같은 스트림에 뒤이어 대기 중인 작업까지 기다릴 수 있으므로, 그 작업은 읽은 뒤에 예약해야 한다. 그러지 않아 초안 미리보기가 누구도 보기 전에 사라졌다.
- 체크포인트 필드가 GPU 루프 횟수가 되면 상한이 필요하다. 실행 중인 launch는 취소할 수 없다.
