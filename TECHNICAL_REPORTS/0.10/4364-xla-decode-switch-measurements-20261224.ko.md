# 기술 보고서: PR #4364 - OpenXLA decode 설정 세 가지를 측정으로 확정

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4255를 닫음)
**언어**: Rust (OpenXLA crate, 주석만 변경), Markdown
**위험도**: 낮음 (실행 동작과 기본값은 그대로)

## 요약

#4202와 #4234에서 보수적으로 정해 둔 OpenXLA decode 설정 세 가지를 GB10에서 측정했고, 세 가지 모두 그대로 유지한다. IREE의 aggressive fusion을 켜면 GLM-4.5-Air는 600초 안에 컴파일되지 않고, Gemma 3n과 Gemma 4 E2B / E4B decode는 컴파일에 실패한다. layer별 attention 표를 지원하는 lockstep decode 그래프는 ragged 그래프와 token도 속도도 같다.

## 1. 문제 정의

| 설정 | 이렇게 정한 이유 | 확인할 점 |
|---|---|---|
| MoE top-k가 6보다 큰 multi-row decode는 IREE 기본 flag를 사용 | aggressive fusion을 켜면 layer 수를 줄인 GLM 그래프도 170초 안에 컴파일되지 않았다 | 600초 안에 끝나는가, 더 빠른가 |
| layer별 입력 embedding이 있는 decode는 기본 flag를 사용 | aggressive fusion에서 컴파일이 실패했다 (#3363, #4234) | 현재 고정된 IREE 3.14.0에서도 그런가 |
| uniform batched decode는 layer별 attention 표를 거부 | 모든 layer가 같은 head 형태를 쓴다고 가정한다 | lockstep 그래프가 ragged보다 빠른가 |

## 2. 기술 결정

대안의 출력이 올바르고, 속도 차이가 실행 간 편차보다 클 때만 설정을 바꾸기로 했다.

| 설정 | 결정 | 이유 |
|---|---|---|
| top-k 6 초과 | 유지 | 대안이 batch 4와 8 모두에서 컴파일되지 않는다 |
| layer별 입력 embedding | 유지 | 대안이 single-row와 ragged 모두에서 컴파일되지 않는다 |
| uniform decode의 거부 | 유지 | 차이가 0.6% 이하로 편차 안에 있고, 이 그래프는 길이가 같은 row만 처리할 수 있다 |

바뀐 기본값이 없으므로 환경 변수도 추가하지 않았다. flag 전환, lockstep 시제품, 측정용 프로그램은 임시로만 썼으며 PR에는 없다.

## 3. 구현

| 파일 | 변경 |
|---|---|
| `README.md` | 설정, 결과, 속도를 정리한 절 추가 |
| `src/iree.rs` | flag 주석에 IREE 3.14.0 재확인 결과와 600초 제한 결과를 기록 |
| `src/emitter/model.rs` | 거부 이유 주석에 측정 결과를 연결 |

파일은 `src/lib/mlxcel-xla/`에 있다. 시제품은 ragged emitter를 약 45줄 고친 것이다. 모든 row가 0번 row의 위치와 key mask 하나를 함께 쓰고, KV는 row마다 따로 쓰지 않고 layer마다 한 번에 쓴다.

## 4. 검증

GB10, IREE 3.14.0, CUDA에서 512 token prompt와 greedy로 측정했다. 실행마다 `gpu-lock`을 따로 잡았고 GPU를 쓰는 다른 프로세스는 없었다. 컴파일 시간은 모두 한 번 측정한 값이다.

### top-k 6 초과: GLM-4.5-Air 4-bit, ragged

| Batch | Flag | Decode 컴파일 | Decode tok/s (16 token, 1회) |
|---|---|---|---|
| 4 | 기본 | 40초 | 1.069 |
| 4 | aggressive fusion | 600초 안에 끝나지 않음 | 없음 |
| 8 | 기본 | 50초 | 1.116 |
| 8 | aggressive fusion | 600초 안에 끝나지 않음 | 없음 |

### layer별 입력 embedding: ragged, batch 4

| Checkpoint | Flag | Decode 컴파일 | Decode tok/s (16 token, 1회) |
|---|---|---|---|
| gemma-4-e2b-it-4bit | 기본 | 11초 | 28.95 |
| gemma-4-e2b-it-4bit | aggressive fusion | `'func.func' op failed to distribute` | 없음 |
| gemma-4-e4b-it-4bit | 기본 | 20초 | 11.63 |
| gemma-4-e4b-it-4bit | aggressive fusion | 같은 오류로 실패 | 없음 |

E2B의 single-row decode와 Gemma 3n E2B decode도 같은 오류로 실패한다.

### layer별 attention 표

두 그래프를 번갈아 세 번씩 실행했다. 각 칸은 중앙값이고, 괄호 안은 실행 순서대로 적은 값이다.

| Checkpoint | Batch | Ragged tok/s | Lockstep tok/s | Decode 컴파일, ragged / lockstep |
|---|---|---|---|---|
| gemma-4-31b-it-4bit | 4 | 2.473 (2.463, 2.473, 2.484) | 2.458 (2.454, 2.458, 2.497) | 19초 / 15초 |
| gemma-4-31b-it-4bit | 8 | 5.051 (5.021, 5.186, 5.051) | 5.031 (5.031, 5.196, 5.024) | 31초 / 18초 |
| llama-4-scout-17b-16e-instruct-4bit | 4 | 1.004 (1.004, 1.002, 1.004) | 1.008 (0.998, 1.008, 1.037) | 20초 / 19초 |
| llama-4-scout-17b-16e-instruct-4bit | 8 | 1.151 (1.162, 1.151, 1.139) | 1.150 (1.146, 1.152, 1.150) | 39초 / 22초 |

- 모든 실행에서 lockstep과 ragged의 token이 같아 near-tie를 따질 일이 없었다.
- Gemma 4 31B는 128 token을 생성했다. Scout는 한 step에 4~7초가 걸려 이슈에서 요구한 128 대신 48 token을 생성했다.
- context capacity는 640이며, E2B와 E4B만 1024다.
- `iree`를 켠 `mlxcel-xla` clippy와 `decode_flags` 테스트 8개가 통과했다. 바꾼 테스트 기대값은 없다.

## 5. 주의 사항과 후속 작업

- aggressive fusion 그래프가 컴파일되지 않으므로, top-8 모델과 layer별 입력 embedding 모델이 기본 flag 때문에 얼마나 느려지는지는 알 수 없다.
- GLM의 top-k를 6으로 낮추면 두 flag 설정이 모두 컴파일된다. 이때 batch 4에서 aggressive fusion은 1.473, 기본 flag는 1.381 tok/s였고 token은 같았다(16 token씩 세 번 실행한 중앙값). expert마다 argmax와 mask 단계를 펼치지 않는 top-k 선택을 만들면 top-8 모델도 이 7%를 얻을 가능성이 있다. 시도하지는 않았고 이슈도 만들지 않았다.
- prefill이 느리다. 512 token prompt 하나에 GLM은 약 71초, Scout는 86초, Gemma 4 31B는 21초가 걸렸다. 이번 이슈의 범위는 아니다.
- 수치는 GB10에만 해당한다. Metal과 HIP에서는 실행하지 않았다.
