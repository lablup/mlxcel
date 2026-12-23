# 기술 보고서: PR #3533 - LiquidAI d1-omni-600M 결정 모델 지원 (이슈 #2368)

**작성일**: 2026-11-29
**상태**: 스쿼시 머지 전에 작성되어 머지에 포함됨. 커밋 6개, 파일 35개. GB10(CUDA) 호스트에서 양쪽 모두 `MLX_ENABLE_TF32=0`으로 `mlx-cuda-13` 위의 mlx-vlm 0.8.1과 비교해 검증. Metal과 `-MLX-fp16` export는 실행하지 않음.
**언어**: Rust
**위험도**: 중간 (새 결정 계열이지만 공유 LFM2 코드와 Nemotron-H Nano Omni 오디오 코드에 opt-in 경로를 추가함. 공유 코드 변경은 모두 추가만 하거나 기본값이 꺼져 있음)

## 요약

`model_type: d1_omni`(`LiquidAI/d1-omni-600M`, `-MLX-8bit` export 포함)가 이제 텍스트, 이미지, 음성을 받는 결정 모델로 로드되어 `mlxcel decide`와 `POST /v1/decisions`를 지원한다. 양방향 LFM2 trunk가 텍스트 앞에 선택적 미디어 prefix(SigLIP2 이미지 특징 또는 FastConformer 음성 특징)를 읽고, Laya 포트(#3514)의 결정 헤드가 선택지 마커를 채점한다. f32 체크포인트에서 모든 픽스처 확률이 mlx-vlm과 2.1e-6 이내(README 텍스트, 혼합 텍스트, 고양이 이미지, 음성)이고, 8-bit export는 모든 argmax를 유지한다.

## 1. 문제 정의

- **로더 분기 없음.** 결정 로더와 `mlxcel generate` 모두 `d1_omni`를 몰랐다.
- **LFM2 스택에 없던 trunk 규칙.** 미디어 prefix의 query는 텍스트 key를 보면 안 되고, 중앙 정렬 conv의 마지막 미디어 위치 오른쪽 탭이 첫 텍스트 위치를 읽으면 안 된다.
- **음성이 업스트림과 불일치.** 첫 포트는 업스트림이 0.9999라고 답하는 곳에서 0.019를 냈다. mlxcel의 Nemotron 오디오 전처리는 periodic Hann 창과 다른 프레임 수를 쓰고, subsampling conv의 bias를 버린다. 현재 mlx-vlm과 두 체크포인트는 symmetric 창과 bias를 쓴다.
- **헤드는 공유해야 했음.** 체인이 #2363을 먼저 실행한 이유는 이 이슈가 두 번째 헤드를 쓰지 않고 Laya 헤드를 재사용하게 하기 위해서다.

## 2. 기술적 선택과 그 이유

### 2.1 Laya 헤드를 그대로 재사용

`src/decision/marker_head.rs`의 `DecisionHead`, `MarkerScorer`, `MarkerBatch`, `add_type_embedding`, `option_bucket`, `sanitize_marker_head`를 trunk 출력의 텍스트 구간에 그대로 쓴다. 업스트림 d1-omni에 없는 Laya 동작은 일부러 뺐다. temperature를 clamp하지 않고, `confidence`는 Laya의 엔트로피 지표가 아니라 argmax 확률이며, 이미지와 오디오 행은 보정하지 않는다. 8-bit export는 `head.head.*`를 양자화하므로 로드 시 `UnifiedLinear`로 한 번 dequantize하며, 이때 shape도 검사한다.

### 2.2 LFM2는 추가만, 오디오는 opt-in

| 영역 | 변경 | 기존 사용자 영향 |
|---|---|---|
| `src/models/lfm2_media_prefix.rs` | 새 `Lfm2Model` 메서드: prefix 블록 마스크, 막힌 conv 탭, `media_prefix_state`, `forward_embeds_after_media_prefix` | 없음. d1-omni만 호출하므로 LFM2 logit trace는 필요 없었음 |
| Nemotron feature extractor | `with_mlx_audio_stft()`: symmetric 창, `1 + len / hop` 프레임 | 기본값 꺼짐 |
| Nemotron 오디오 설정 | `subsampling_conv_bias` | 기본값 false |
| Nemotron subsampling linear | 하드코딩된 64/4 대신 인코더의 양자화 설정을 읽음 | 공개된 4-bit export에서 동일 |

Nemotron 모델 자체는 예전 창과 bias 누락을 유지한다. 이는 이제 알려진 업스트림과의 차이이며 별도 이슈로 다룰 대상으로 기록했다.

### 2.3 공유 미디어 prefix는 한 번만 인코딩

첫 구현은 질문마다 미디어 prefix를 다시 돌렸다. 이미지 prefix는 텍스트 예산 896 위치에 비해 약 2800 위치일 수 있어, 질문이 여러 개인 이미지 요청은 trunk 작업을 몇 배로 했다. 리뷰에서 업스트림의 `prefix_state` / `after`를 포팅했다. prefix를 한 번 돌려 attention key와 value, conv 탭 입력을 보관하고, 각 배치는 그 상태를 tile한 뒤 자기 텍스트만 돌린다. 업스트림도 같은 방식으로 prefix를 공유하므로 고양이 parity 차이가 5.5e-6에서 1.5e-6으로 줄었다.

### 2.4 tower 실행 전에 미디어 제한

보안 리뷰에서 요청 검사를 vision과 audio tower 앞으로 옮겼다(`media_plan`): 배타성, 이미지 shape, 길이, 그다음 행과 `MAX_REQUEST_TOKENS`. 아주 가는 띠 이미지(약 256:1 초과)는 짧은 변이 32 px로 고정된 채 긴 변이 커져, 작은 PNG 하나가 패치 약 40000개짜리 crop 하나가 될 수 있었다. 이런 이미지는 이제 400이다. 유한하지 않은 오디오는 500으로 드러나던 NaN 답변 대신 400이 된다.

### 2.5 이슈 본문 대신 업스트림을 따른 부분

배치 예산은 16384 위치이며 어떤 행도 자기 길이의 두 배를 넘게 패딩하지 않는다(본문은 65536). 메모리 상의 이미지는 EXIF 회전을 하지 않고, 경로와 URL은 업스트림 `load_image`처럼 회전한다.

## 3. 변경 요약

- `src/decision/d1_omni/`(`mod.rs`, `trunk.rs`, `prompt.rs`, `vision.rs`, `audio.rs`, `rows.rs`, 각각 옆에 테스트): 스코어러.
- `src/decision/loader.rs`, `src/models/detection.rs`: 로더 분기와 `generate` 거부.
- `src/models/lfm2_media_prefix.rs`, `src/audio/nemotron_h_nano_omni/`: 위의 공유 코드 추가.
- `src/test_support/checkpoint_serial.rs`: d1-omni와 Laya 체크포인트 테스트가 잡는 lock. 둘이 병렬 스레드에서 돌면 CUDA 바이너리가 중단된다(`cudaStreamEndCapture`).
- 픽스처: `tests/fixtures/decision/d1_omni_parity.json`과 생성 스크립트, LibriSpeech CC BY 4.0 출처를 담은 README와 함께 `tests/fixtures/audio/speech.flac`.
- 문서: `docs/decisions.md`(새 400 제한 포함), `docs/supported-models.md`.

## 4. 검증

- Parity(f32, 반올림 전 확률의 최대 절대 차이): README 텍스트 9.2e-7, 혼합 텍스트 2.1e-6, 고양이 1.5e-6, 음성 7.0e-10, 기준 1e-4. 음성 log-mel 1.2e-5. 11개 케이스에서 프롬프트 id와 마커가 정확히 일치하고, 이미지 레이아웃과 resize가 비트 단위로 일치.
- 8-bit: argmax 동일, f32 답변과 4.2e-3 차이.
- 최종 릴리스 빌드 end to end: 텍스트, 이미지만, 오디오만 요청이 `mlxcel decide`와 `POST /v1/decisions`에서 성공하고, 이미지와 오디오를 함께 보내면 배타성 메시지와 함께 400. `MLX_ENABLE_TF32=0`에서 CLI가 픽스처의 고양이 답변을 정확히 재현한다. CUDA 기본 TF32 GEMM에서는 약 4e-3 움직이며, 이는 포트가 아니라 런타임의 GEMM 정밀도에서 온다.
- prefix 블록, 막힌 탭, subsampling bias, 로더 분기, escape, 공유 prefix 탭을 되돌리면 각 테스트가 실패.
- `decision::`, `models::lfm2`, Nemotron 오디오, detection, `modernbert`: `--test-threads=1`로 332개 통과.

## 5. 검증하지 않은 부분 / 후속 작업

- Metal과 `-MLX-fp16` export.
- mlxcel의 기본 Nemotron-H Nano Omni 오디오 경로는 여전히 현재 mlx-vlm과 다르다(창과 subsampling bias). 별도 parity 이슈가 필요하다.
- trunk, vision, audio 텐서의 shape이 잘못되면 공유 로더가 shape을 검사하지 않아 여전히 첫 forward에서 중단된다.
- 넓은 범위의 병렬 GPU 테스트는 여전히 CUDA capture 중단에 걸릴 수 있다. 체크포인트 테스트는 `--test-threads=1`로 실행한다.

## 6. 학습 포인트

- 포화된 parity 픽스처는 실제 전처리 버그를 가릴 수 있다. 창을 되돌려도 음성 parity 테스트가 통과했기 때문에 log-mel을 직접 검사하는 테스트를 추가했다.
- CUDA 수치가 픽스처와 몇 1e-3 차이 나면 모델 코드를 의심하기 전에 `MLX_ENABLE_TF32`를 확인한다.
