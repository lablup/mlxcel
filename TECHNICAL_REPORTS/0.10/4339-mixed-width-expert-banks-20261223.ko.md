# 기술 보고서: PR #4339 - OpenXLA에서 bit 폭이 섞인 expert bank를 압축 상태로 유지

**작성일**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4298을 닫음)
**언어**: Rust (OpenXLA crate)
**위험도**: 중간 (압축된 모든 MoE bank의 bit 폭이 이제 tensor별 표에서 나옴)

## 요약

tensor마다 affine bit 폭이 다른 MoE expert bank도 이제 OpenXLA에서 압축된 상태로 유지된다. 이전에는 4-bit 변환본에 8-bit tensor가 하나만 있어도 bank 전체를 f32로 풀었다. 최대 device 메모리가 GraniteMoE 1B에서 5380 MiB에서 1804 MiB로, LFM2.5 8B-A1B에서 33668 MiB에서 9108 MiB로 줄었다. 이득은 속도가 아니라 메모리에 있다.

## 1. 문제 정의

| 변환본 | 최상위 4-bit 설정과 다른 부분 |
|---|---|
| mlx-lm 기본 GraniteMoE 변환 | 모든 layer의 `down_proj`가 8-bit |
| `LFM2.5-8B-A1B-OptiQ-4bit` | 두 layer의 expert와 일부 conv projection이 8-bit |

압축 경로는 bank 전체에 최상위 bit 폭과 group 크기 하나만 썼다. LFM2.5는 그보다 먼저 실패했다. 설정을 읽을 때 실행되는 header 검사가 `conv.in_proj`를 최상위 bit 폭과 비교해 checkpoint를 거부했다.

## 2. 기술 결정

| 선택지 | 평가 |
|---|---|
| emitter가 `config.json`의 module별 설정을 직접 읽음 | 기각: loader는 header를 기준으로 역양자화하며, module별 설정은 빠져 있을 수 있다 |
| **채택: loader가 tensor마다 해석해 표로 기록** | `Config::packed_expert_specs`가 layer와 projection별 spec을 담고, emitter, weight 목록, 업로드가 모두 이 표를 읽는다 |
| 모든 tensor를 한 bit 폭으로 다시 압축 | 기각: 폭을 줄이면 정밀도를 잃고, 늘리면 메모리 이득이 줄어든다 |
| 한 bank에 affine과 mxfp4를 섞음 | 지원하지 않음: 압축된 모든 부분이 scale dtype 하나를 공유하므로 이런 bank는 f32로 푼다 |

1, 2, 4, 8-bit는 `u32` word를 나누어떨어뜨리므로 섞을 수 있다. 3, 5, 6-bit tensor가 있으면 여전히 기존 메모리 보호 장치 아래에서 bank를 f32로 푼다.

bank의 형식은 최상위 설정이 아니라 tensor를 따른다. 그래서 최상위가 affine이어도 전부 mxfp4인 bank는 압축을 유지한다. 이슈에서 요구한 동작은 아니다.

## 3. 구현

| 파일 | 변경 |
|---|---|
| `emitter/config.rs`, `emitter/moe_packed.rs` | layer와 `ExpertSlot`을 key로 쓰는 spec 표 |
| `emitter/model.rs` | projection마다 자신의 bit 폭과 group 크기로 선언 |
| `weights.rs` | `moe_projection_names`가 업로드와 해석에 함께 쓰는 유일한 expert tensor 목록 |
| `iree_quant_load.rs` | `resolve_packed_specs`가 공용 `HeaderProbe`(#4332)로 header를 읽음 |
| `emitter/recurrent_checkpoint.rs`, `emitter/short_conv_checkpoint.rs` | 설정을 읽을 때의 검사가 module마다 선언된 bit 폭을 사용 |

파일은 `src/lib/mlxcel-xla/src/`에 있다. tensor의 너비가 `config.json`에서 나온 값과 다르면 컴파일러까지 가지 않고 loader가 tensor 이름을 알려준다.

## 4. 검증

GB10, OpenXLA CUDA에서 greedy로 확인했다.

| Checkpoint | Bank | 최대 device 메모리 | 최대 host RSS | Decode tok/s |
|---|---|---|---|---|
| granite-3.1-1b-a400m 4-bit | 역양자화 | 5380 MiB | 1465 MiB | 14.96 |
| granite-3.1-1b-a400m 4-bit | 압축 | 1804 MiB | 1383 MiB | 15.58 |
| LFM2.5-8B-A1B-OptiQ-4bit | 역양자화 | 33668 MiB | 6639 MiB | 6.71 |
| LFM2.5-8B-A1B-OptiQ-4bit | 압축 | 9108 MiB | 5983 MiB | 6.27 |

- decode 속도는 다른 작업과 함께 쓰는 host에서 세 번 실행한 평균이므로 참고용이다. 압축된 LFM2.5는 약 6% 느리게 측정됐다.
- Granite의 역양자화 메모리는 main에서 측정했으며, main은 f32로 푼다는 경고를 출력한다. main은 LFM2.5를 거부하므로 LFM2.5의 역양자화 값은 이 branch에서 `MLXCEL_XLA_QUANT_EXPERTS=dequant`로 측정했다. 역양자화 decode 속도는 두 모델 모두 이 설정으로 측정했다.
- prompt 2개를 chat template 유무로 나누어 `mlxcel generate`와 `mlxcel-server`에서 실행했을 때, 압축과 역양자화의 출력이 모두 같다. 이 측정은 #4332를 병합하기 전에 했다.
- 병합 후 다시 실행했을 때 압축된 LFM2.5의 최대 device 메모리는 그대로 9108 MiB였고, `gpt-oss-20b-mxfp4`는 15294 MiB였다. 두 모델 모두 f32로 푼다는 경고 없이 자연스러운 chat 답변을 냈다.
- `mlxcel-xla` lib 테스트: `iree` 포함 958개, 미포함 889개 통과. clippy, fmt, 환경 변수 문서 검사도 통과했다.

`an_unfittable_dequantized_bank_is_refused_by_name`은 압축할 수 있는 bit 폭을 알려주는 새 메시지를 기대한다.

## 5. 주의 사항과 후속 작업

- LFM2.5는 prompt 4개 중 3개에서 MLX 백엔드와 출력이 같다. 나머지 하나는 문장 부호 token 하나가 다르며, 압축과 역양자화의 결과는 서로 같다. OpenXLA에서는 logit을 읽을 수 없어 logit 차이는 측정하지 않았다.
- bit 폭이 섞인 Nemotron-H와 Qwen3.5 변환본은 단위 테스트로만 확인했다.
- Metal과 HIP에서는 실행하지 않았다. Metal에서는 압축된 bank를 쓰지 않는다.
