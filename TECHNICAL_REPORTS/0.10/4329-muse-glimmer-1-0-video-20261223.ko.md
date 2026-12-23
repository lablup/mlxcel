# PR #4329 - Muse Glimmer 1.0 비디오를 압축 없이 처리하기

**날짜**: 2026-12-23

**상태**: 완료, 머지 전에 작성한 보고서 (#4323 종료)

**언어**: Rust (video processor, pair encoder, CLI 거부 메시지, 테스트), Markdown (문서)

**위험도**: 중간 (원본 1.0 릴리스에 보내는 모든 비디오의 token과 pixel이 바뀜, 1.5 경로는 그대로)

## 요약

원본 Muse Glimmer 1.0 릴리스는 `video_compression_ratio` 없이 video processor를 선언합니다. mlxcel은 빠진 비율을 4로 읽어 Glimmer 1.5 방식(56 pixel cell과 2x2 평균)을 적용했습니다. 이제 1.0 비디오는 참조 구현인 transformers `fe275240`을 따라 28 pixel cell을 쓰고 평균을 내지 않습니다. prompt 길이, sampling, encoder feature가 transformers와 일치합니다. 성능은 측정하지 않았습니다.

## 1. 문제

| 원본 | 참조 (28 px) | 이전 mlxcel (56 px) |
|---|---|---|
| 640x360 | 448x252, pair당 144 token | 616x336, 66 token |
| 1280x720 | 448x252, 144 token | 896x504, 144 token |
| 224x224 | 224x224, 64 token | 224x224, 16 token |

문서와 여러 주석은 1.0에 video processor가 없다고 했지만, 이는 해당 block을 뺀 MLX 변환본에만 맞는 말입니다.

## 2. 기술 결정

| 선택지 | 평가 |
|---|---|
| 빠진 비율을 항상 1로 읽기 | 기각: 비율을 잃은 1.5 checkpoint가 조용히 1.0 방식을 받음 |
| `video_processor_type`으로 판단 | 불충분: 1.0과 1.5의 class 이름이 같음 |
| **선택: 비율이 방식을 정하고, 비율이 없으면 `config.json`으로 판단 (1.0은 1, 1.5는 4)** | 1.5는 `fractional_q4` weight나 `use_ij_pos_encoding`으로 식별하며, 다시 양자화한 1.5에도 후자가 남음 |

잘못되었거나 지원하지 않는 비율은 이름을 밝히며 load를 거부합니다. 지원하지 않는 비율은 이전에도 그랬습니다. 비율이 없고 processor class도 알 수 없는 경우 역시 거부합니다. 비율이 없는 1.5 config는 1.5 방식을 그대로 씁니다.

## 3. 구현

| 영역 | 변경 |
|---|---|
| `muse_glimmer_video.rs` (processor) | 비율 1 또는 4, cell 크기 `patch * merge * sqrt(ratio)`, 릴리스별 기본값, 거부 사유 |
| `muse_glimmer_vlm_video.rs` | 비율 1이면 2x2 평균을 건너뜀 |
| `generate.rs` | `--video` 거부 시 실제 사유를 출력 |
| Fixture `muse_glimmer/video_reference.json` | 합성 clip에 대한 transformers pixel 값과 FP32 feature |

## 4. 검증

GB10 CUDA에서 실제 checkpoint `muse-glimmer-30b`(bf16)를 greedy로 실행했습니다.

| 확인 항목 | 결과 |
|---|---|
| 1280x720과 640x360의 6초 clip, CLI와 server | 6 pair, video token 864개(pair당 144), server prompt 976 token으로 transformers와 같음 |
| 두 clip의 frame 크기, sampling index, label | transformers와 같음 |
| transformers 대비 resize된 pixel | 평균 0.05~0.07 단계, 뚜렷한 경계에서 최대 7 |
| Encoder feature, FP32 weight | projection 오차 1.9e-6 |
| Encoder feature, load된 그대로의 bf16 weight | projection 오차 8.5e-3, cosine 0.9996 |
| 정지 이미지, CLI와 server | 올바르게 설명 |
| `-4bit`, `-optiq-4bit` 변환본 | 비디오 거부 |

pixel 차이는 resize 구현에서 옵니다. PIL은 두 pass 사이에 8 bit로 자르지만 `image` crate는 자르지 않습니다. 같은 방식으로 자른 numpy 구현은 transformers와 2단계 이내로 일치합니다.

장면, 색, 순서, 가로 움직임, 삼각형이 커지는 것은 올바르게 설명했습니다. 두 가지는 틀렸습니다.

- 빠르게 움직이는 빨간 원 하나를 분홍색 원 두 개로 설명했습니다. 같은 clip을 준 transformers도 "first two pink/red circles on white background moving to right"로 시작했습니다. patch kernel의 두 시간 축 절반이 거의 같아서(cosine 0.99), pair 하나는 0.5초 떨어진 두 frame의 평균에 가깝습니다.
- 천천히 내려가는 사각형을 거의 정지한 것으로 설명했습니다. 이 경우는 transformers와 비교하지 않았습니다.

## 5. 주의 사항과 후속 작업

- ffmpeg는 약 0.23 Mpx를 넘는 원본을 decode하면서 축소합니다. 직접 resize한 것과 비교하면 테스트 clip에서 평균 0.22~0.25 단계, 경계에서 최대 42 단계 차이가 납니다.
- transformers는 float32 `linspace`로 sampling하므로 clip 길이의 약 1%에서 한 frame 앞을 고릅니다. mlxcel은 정확한 정수 규칙을 유지합니다.
- 원본 1.0 릴리스는 video processor가 있으므로 1.5와 함께 도입된 이미지 전용 한도(이미지 8개, 16 Mi pixel)도 적용받습니다. 이 동작은 변경 전부터 있었고 그대로입니다.
