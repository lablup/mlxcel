# PR #3948: ACE-Music 스펙트럼 오디오 디코더 포팅

**작성일**: 2026-12-14

**리뷰어**: -

**상태**: 완료 (Closes #3941. #3942 전까지는 CLI나 서버 진입점이 없는 라이브러리 API이며, 출력을 들어 본 사람은 아직 없음)

**언어**: Rust, C++, Python (픽스처 생성기와 CI 용량 한도)

**위험도**: 중간 (디코더는 새 코드이고 CLI와 서버에서 도달할 수 없지만, Kokoro, Nemotron 코덱, LFM3-Audio, Qwen3-Omni가 쓰는 코드가 공용 모듈로 옮겨짐. 이 이동은 단위 테스트의 바이트 비교로 확인했고 해당 체크포인트의 음성 실행으로는 확인하지 않음)

## 요약

이 PR은 ACE-Music 오디오 디코더를 추가한다. 25 Hz latent `[frames, 128]`을 채널당 정확히 `frames * 1920` 샘플의 48 kHz 스테레오 f32 PCM으로 바꾸며, 전체를 한 번에 또는 임의의 시작 샘플부터 조각 단위로 디코드한다. 실제 가중치와 합성 latent로 비교했을 때 FP16 출력은 upstream의 FP16 출력과 53.86 dB(Gaussian), 52.47 dB(AR(1))로 일치하며, 이는 upstream 자신의 FP16과 FP32 실행 사이의 차이와 비슷한 수준이다. 역 STFT, Snake 활성화, 청크 계획, Winograd를 피하는 합성곱은 공용 모듈로 만들었고, Nemotron, LFM3-Audio, Kokoro, Qwen3-Omni는 출력이 바이트 단위로 같은 부분만 공용 모듈로 옮겼다.

**실행하지 않은 것:** 실제 음악 latent, 실제 Kokoro, Nemotron, LFM3-Audio, Qwen3-Omni 체크포인트의 음성 합성, CUDA, ROCm, CPU 백엔드, 전체 테스트 스위트. 출력을 들어 본 사람은 아무도 없다. 이 문서의 품질 관련 서술은 모두 수치에 근거한다.

---

## 1. 문제 정의

### 1.1 배경
이슈 #3941은 ACE-Music 에픽 #3937의 일부다. 음악 생성의 마지막 단계, 즉 latent를 PCM으로 바꾸는 네트워크를 PCM을 점진적으로도 내보낼 수 있는 함수로 요구한다. #3942가 이를 CLI와 서버에 연결하고, #3943은 시작 샘플과 조각 iterator를 필요로 한다.

### 1.2 기존 문제점
- **디코더 부재**: mlxcel은 ACE-Music latent를 오디오로 바꿀 수 없었다.
- **중복된 신호 처리 코드**: Nemotron 코덱에 역 STFT 함수가 두 개 있었고(두 번째는 LFM3-Audio가 호출), Kokoro에는 호스트에서 도는 세 번째가 있었다. Snake는 Kokoro와 Qwen3-Omni에 따로 있었다.
- **hop 제약**: Nemotron 함수는 hop이 FFT 크기를 나누지 못하면 에러를 반환했다. ACE-Music은 FFT 크기 4096과 hop 480을 쓰며, 480은 4096을 나누지 못한다.
- **Winograd**: upstream은 `MLX_CONV_WINOGRAD=0`을 설정한다. mlxcel은 설정하지 않으며, 이 변수는 프로세스 전체에 적용된다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 음성 모델을 공용 코드로 옮기면서 오디오가 바뀜 | 높음 | 낮음 (기존 코드를 그대로 옮긴 사본과 raw 바이트 비교. 체크포인트 음성 실행은 없음) |
| 실제 음악 latent에서 드러날 오류가 합성 latent에 가려짐 | 중간 | 알 수 없음 (테스트하지 않음. 블록 단위 픽스처와 FP32 실행은 upstream과 일치) |
| 곡 길이에 따라 메모리가 늘어남 | 높음 | 낮음 (30초와 600초에서 측정) |
| 청크 경계에서 샘플이 빠지거나 반복됨 | 높음 | 낮음 (계획을 upstream 루프와 비교하고, 디코드 경로에서 뒷부분의 바이트 일치를 확인) |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점
리뷰에서 CRITICAL, HIGH, MEDIUM 이슈는 나오지 않았다. 잘린 파일, 빈 파일, 헤더가 과도하게 큰 파일, 래핑된 오프셋, 매우 큰 shape와 음수 shape, F64 텐서, `width` 65,536을 릴리스 예제로 실행했고 abort는 없었다. 래핑된 오프셋을 뺀 나머지는 모두 로드 에러였고, 래핑된 오프셋은 같은 파일의 다른 바이트를 가중치로 읽었다.

| 이슈 | 심각도 | 상태 |
|------|--------|------|
| `hop_size`가 `fft_size`의 절반보다 크면 로드되고 청크 하나를 평가한 뒤에야 모든 디코드가 실패함 | 낮음 | 수정: 로드 시 거부 (2,049와 4,096은 거부, 2,048은 디코드됨) |
| 출력 버퍼를 할당할 수 없으면 `decode`가 프로세스를 abort함 | 낮음 | `try_reserve_exact`로 수정. 할당 실패 자체를 다루는 테스트는 없음 |
| f32 readback이 한 바이트씩 복사함 (96프레임 조각당 5.7 ms, 600초 디코드의 약 2%) | 낮음 | 미해결, 이 PR 이전부터 있던 동작 |
| 가중치에 NaN이 있으면 에러 없이 유한하지 않은 PCM이 나옴 | 낮음 | 미해결, #3942에서 결정 |
| 디코드 뒤 남는 MLX 캐시가 `chunk_frames`에 비례함 | 낮음 | 미해결, #3942에서 결정 |

### 2.2 성능 관점

**upstream과의 일치도.** latent 750프레임(30초), 실제 가중치, M3 Ultra, 릴리스 빌드. 기준은 PyPI MLX 0.32.5에서 `MLX_CONV_WINOGRAD=0`으로 실행한 d51f48d9 시점의 upstream이다. latent는 합성 데이터로, 시드를 고정한 단위 Gaussian 노이즈와 시간 방향 계수 0.95의 AR(1) 수열이다.

| 비교 대상 | Latent | 최대 절대 오차 | RMS 오차 | SNR |
|-----------|--------|----------------|----------|-----|
| mlxcel FP16 vs upstream FP16 | Gaussian | 3.73e-3 | 2.20e-4 | 53.86 dB |
| mlxcel FP16 vs upstream FP32 | Gaussian | 5.76e-3 | 2.81e-4 | 51.76 dB |
| upstream FP16 vs upstream FP32 (비교 기준) | Gaussian | 3.99e-3 | 2.77e-4 | 51.86 dB |
| mlxcel FP16 vs upstream FP16 | AR(1) | 5.67e-3 | 4.64e-4 | 52.47 dB |
| mlxcel FP16 vs upstream FP32 | AR(1) | 6.44e-3 | 5.62e-4 | 50.81 dB |
| upstream FP16 vs upstream FP32 (비교 기준) | AR(1) | 6.61e-3 | 5.68e-4 | 50.72 dB |
| mlxcel FP32 vs upstream FP32 (실험 빌드) | AR(1) | 1.32e-5 | 1.10e-6 | 104.95 dB |

FP32 행은 FP16 차이의 원인이 포팅이나 MLX 버전 차이가 아니라 half precision 반올림임을 보여준다. 600초에서는 upstream FP16 대비 FP16이 51.58 dB다.

**시간과 메모리.**

| 항목 | 30초 (750프레임) | 600초 (15,000프레임) |
|------|------------------|-----------------------|
| 소요 시간 | 2.18 s | 42.1 s (upstream: 38.0 s) |
| 가중치 (FP16) | 362 MB | 362 MB |
| MLX 최대치, 가중치 포함 | 2,517 ~ 2,785 MB | 2,528 ~ 2,796 MB |
| 디코드 후 MLX 캐시 | 3,518 MB | 3,527 MB |
| 출력 버퍼 | 11.5 MB | 230.4 MB |
| 프로세스 최대 RSS | 741 MB | 748 MB |
| 프로세스 최대 footprint | 4,631 MB | 4,641 MB |

MLX 최대치는 곡 길이를 따라가지 않는다. 같은 입력이라도 실행마다 값이 달라진다. 최대 RSS는 로드 중 매핑되는 724 MB 가중치 파일이 대부분을 차지해 출력 버퍼가 드러나지 않는다. 600초 입력에서 mlxcel은 upstream보다 느리다(42.1 s 대 38.0 s).

최대 메모리와 캐시는 대신 `chunk_frames`를 따라간다. 600초에서 `chunk_frames` 256, 512, 1,023, 1,024는 128과 같은 51.58 dB를 내고, 최대 메모리는 각각 4.7, 9.0, 17.6, 19.8 GB다. 디코드 후 캐시는 128에서 3.5 GB, config 검사가 허용하는 최댓값인 1,024에서 28 GB다.

### 2.3 호환성/의존성 관점
- **Breaking Changes**: 없음. 제거된 Nemotron 역 STFT 함수 두 개는 크레이트 내부 전용이었다.
- **새 의존성**: 없음. `mlxcel-core`에 브리지 함수 `compiled_snake` 하나가 추가되었다.
- **호환성**: Metal(M3 Ultra)에서만 측정했다. CUDA, ROCm, CPU 백엔드는 실행하지 않았다.
- **라이선스**: `NOTICE`에 ACE-Music-V1-Flash와 EAR_VAE2를 표기했다. 둘 다 Apache-2.0이다.

### 2.4 코드 품질 관점
- **테스트 커버리지**: 신규 테스트 31개. 픽스처는 upstream 클래스로 생성했다(width 1의 무작위 디코더 하나, 135 KB).
- **기술 부채**: 역 STFT, Snake, periodic Hann window, f32 readback의 중복이 줄었다. 예외는 3.1에 정리했다.

---

## 3. 기술적 선택과 그 이유

### 3.1 공용 모듈로 옮긴 모델과 남은 모델

**컨텍스트:** 에픽의 규칙은 재사용 가능한 부분을 공용 모듈로 만들고, 기존 모델은 출력이 동일하고 테스트가 이를 증명할 때만 옮기는 것이다.

| 공용 부분 | 옮긴 모델 | 남은 모델과 이유 |
|-----------|-----------|------------------|
| `src/audio/istft.rs` | Nemotron 코덱과 LFM3-Audio. 기존 함수 두 개는 제거됨. 각각 프레임 수 7가지와 배치 크기 2가지에서 기존 코드의 사본과 raw 바이트가 같음 | Kokoro, 아래 참조 |
| `src/audio/snake.rs`의 `snake` | Kokoro(f32, FP16)와 Qwen3-Omni(f32, FP16, BF16). 둘 다 기존 코드와 바이트가 같음 | 없음 |
| `whisper_mel::periodic_hann` | Nemotron 코덱. 크기 1 ~ 64, 1280, 4096에서 비트가 같음 | Kokoro(f32 연산). Inkling과 USM 프런트엔드의 인라인 window는 건드리지 않음 |
| `utils::try_array_to_vec_f32` | Kokoro와 Qwen3-Omni | LFM3-Audio: `read_f32`가 readback 실패를 빈 오디오로 바꾸므로 옮기면 에러 동작이 달라짐 |
| `src/audio/overlap_chunks.rs` | ACE-Music만 사용 | Qwen3-Omni `decode_chunked`: 왼쪽 컨텍스트만 쓰고, 첫 단계가 점점 커지며, 마지막 청크가 짧음 |
| `src/audio/direct_conv.rs` | ACE-Music만 사용 | 다른 `conv2d` 호출부는 경로가 바뀌면 출력이 달라지므로 MLX 기본값을 유지 |
| `weights::take_float_tensor` | ACE-Music만 사용 | LLaDA-Image, Ideogram 4, decision head의 내부 헬퍼는 텐서를 꺼내지 않고 빌리며, 에러에 모델 이름을 넣음 |

**Kokoro의 역 STFT가 남은 이유.** Kokoro는 FFT 크기 20, hop 5로 호스트에서 실행된다. DFT를 직접 계산하고 window를 f32로 만드는 반면, 공용 버전은 MLX의 `irfft`를 쓰고 f64로 계산해 f32로 저장한 window를 받는다. 같은 240프레임 입력에서 1,195개 샘플 중 1,185개가 다르며, 차이는 최대 5.8e-7이고 이때 피크는 0.28이다. 작은 차이지만 동일하지는 않으므로 규칙에 따라 Kokoro는 자체 코드를 유지한다. 이유는 `src/models/kokoro/stft.rs`에도 기록했다.

**공용 역 STFT의 두 기존 사용자가 다른 점.** Nemotron은 각 프레임을 window 범위로 clamp하고 overlap-add 전체를 유지한다. LFM3-Audio는 코덱에 포함된 window를 넘기고, clamp하지 않으며, 양 끝을 잘라낸다. 그래서 window, clamp 여부, 출력 범위를 인자로 받는다.

**Snake가 gain을 enum으로 받는 이유.** Kokoro는 역수를 곱하고 Qwen3-Omni는 나눈다. 두 방식은 반올림이 다르므로, `SnakeGain::Multiply`와 `SnakeGain::Divide`로 각 모델의 바이트를 유지한다.

**트레이드오프:** 바이트 비교는 교체한 함수가 테스트 입력에서 동등함을 보여줄 뿐, 음성 실행을 대신하지 않는다. 체크포인트가 필요한 Kokoro 테스트 세 개는 이 머신에 체크포인트가 없어 건너뛰었고, Nemotron, LFM3-Audio, Qwen3-Omni는 단위 테스트로만 확인했다. 반올림 순서를 일부러 바꾸자 코덱, Kokoro, Qwen3-Omni 테스트가 실패했지만, 코덱 테스트는 첫 번째인 Nemotron 비교에서 멈췄으므로 LFM3 부분이 따로 실패하는지는 확인되지 않았다.

### 3.2 3x3 합성곱에서 Winograd 피하기

**컨텍스트:** 고정된 MLX 버전은 이 합성곱에 실제로 Winograd를 쓴다. 아래 변형들은 30초 AR(1) 입력으로, 모든 행에 약 215 MB의 추가 가중치 사본을 가진 하나의 실험 빌드에서 측정했다. SNR은 upstream FP32 기준이다.

| 변형 | 시간 | MLX 최대치 | SNR |
|------|------|------------|-----|
| **선택: 직접 3x3, `conv_transpose2d`, 융합 Snake** | 2.18 s | 2,731 MB | 50.81 dB |
| Winograd 3x3 (MLX 기본값) | 1.89 s | 4,726 MB | 42.39 dB |
| 위상별 전치 합성곱 | 2.08 s | 3,808 MB | 50.80 dB |
| 위상별, 단계마다 평가 | 2.16 s | 3,002 MB | 50.80 dB |
| Snake를 개별 FP16 연산으로 실행 | 2.38 s | 3,268 MB | 48.96 dB |

**선택 이유:** upstream 주석과 달리 이 머신에서는 Winograd가 더 빠르지만, 8.4 dB와 2 GB를 잃는다. upstream도 Winograd를 켜면 같은 손실을 보인다(42.37 dB). `DirectConv2d`는 이 레이어를 커널을 뒤집은 stride 1 전치 합성곱으로 실행한다. 수학적으로 같은 합성곱이고 MLX가 Winograd로 보내지 않는다. 프로세스 전체 변수를 설정하지 않으므로 다른 모델은 바뀌지 않는다.

**트레이드오프:** 30초 오디오에 1.89초 대신 2.18초가 걸린다.

### 3.3 upstream의 위상별 분할 대신 전치 합성곱 하나

**컨텍스트:** upstream은 속도를 위해 각 전치 합성곱을 출력 위상별 일반 합성곱으로 나눈다. 이슈는 측정 근거가 있을 때만 최적화하라고 했다.

**선택 이유:** 분할하면 전체 디코드가 5% 빨라지지만 메모리가 0.3 ~ 1.1 GB 더 필요해 추가하지 않았다.

### 3.4 하나의 융합 커널로 실행하는 Snake

**컨텍스트:** 개별 FP16 연산은 단계마다 반올림한다.

**선택 이유:** `snake_fused`는 f32로 계산하고 한 번만 반올림한다. 위 표에서 개별 연산보다 빠르고, 메모리를 덜 쓰며, FP32에 1.85 dB 더 가깝다. Kokoro와 Qwen3-Omni는 융합하면 출력이 바뀌므로 개별 연산 형태를 유지한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
latent [frames, 128]
  -> overlap_chunks: 96프레임마다 128프레임 청크, 마지막 청크는 끝에 정렬
  -> 청크마다: bottleneck -> pre-split 블록 -> 좌/우를 배치 축으로
              -> 공유 업샘플링 블록 7개 -> 출력 합성곱 (FP16)
  -> Nyquist bin을 0으로 추가, istft (f32, FFT 4096, hop 480, centred)
  -> 계획된 샘플 범위만 유지 -> PcmPiece (인터리브 스테레오 f32)
```

마지막을 제외한 각 청크 뒤에서 겹침의 절반(16프레임)을 버리고, 다음 청크는 마지막으로 기록한 샘플부터 이어 간다. 샘플은 잘라 붙일 뿐 crossfade하지 않는다. 청크 격자는 시작 샘플에 따라 움직이지 않으므로, 어디서 디코드를 시작했든 같은 샘플은 같은 값을 가진다.

### 4.2 주요 코드 변경

**파일: `src/musicgen/ace_music/decoder/`**: `config.rs`는 `config.json`을 고정된 네트워크 구조에 맞춰 검증하고, `network.rs`는 텐서 이름과 연결을, `mod.rs`는 공개 API인 `AceMusicDecoder::{load, pieces, decode}`와 getter를 담는다. 각 블록은 다음 블록을 만들기 전에 평가해 중간 결과를 해제한다. `next()` 한 번에 네트워크 평가가 한 번이므로 iterator를 drop하면 나머지가 취소된다.

**파일: `src/audio/istft.rs`**: hop이 FFT 크기를 나누지 못하면 overlap-add 전에 windowed 프레임을 hop의 정수배 길이로 zero-padding한다.

```rust
// Segments of one hop per frame. When the hop does not divide n_fft the
// windowed frame is zero-padded to whole segments.
let segments = dim(config.n_fft.div_ceil(config.hop))?;
let padded_len = dim(segments as usize * config.hop)?;
```

**변경 이유:** 4096은 480의 배수가 아니다. hop이 FFT 크기를 나누면 padding이 없으므로 Nemotron과 LFM3-Audio의 바이트는 그대로다.

**파일: `src/audio/direct_conv.rs`**: 생성 시 커널을 한 번 뒤집고, padding `kernel - 1 - padding`으로 `conv_transpose2d`를 호출한다.

**명시적 출력 길이:** `frames * 1920`은 centred 역 STFT가 기본으로 반환하는 길이보다 480샘플 많으므로, 디코더가 샘플 범위를 `istft`에 직접 넘긴다.

---

## 5. 학습 포인트

### 5.1 half precision 오차는 비교 기준과 함께 측정한다

**개념:** FP16 포팅은 FP32와 정확히 일치할 수 없으므로, SNR 하나만으로는 포팅이 맞는지 알 수 없다.

**이 PR에서의 적용:** AR(1) latent에서 upstream FP16과 upstream FP32 사이는 50.72 dB이고, 같은 기준에 대한 mlxcel FP16은 50.81 dB다. 포팅을 FP32로 실행하면 104.95 dB다. 이 세 값을 함께 보면 반올림 오차와 포팅 오류를 구분할 수 있다.

### 5.2 수식이 같아도 바이트는 다를 수 있다

**개념:** `1 / a`를 곱하는 것과 `a`로 나누는 것, 직접 계산한 DFT와 `irfft`는 수학적으로 같지만 마지막 비트가 다르다.

**이 PR에서의 적용:** Snake는 두 가지 gain 형태를 모두 유지하고, Kokoro는 자체 역 STFT를 유지한다.

**일반적인 사용 사례:**
- 배포된 모델의 출력을 바꾸지 않고 중복된 수치 코드 통합
- 기존 코드의 사본과 raw 바이트를 비교한 뒤, 새 코드를 일부러 망가뜨려 테스트가 실패할 수 있는지 확인

### 5.3 합성곱 알고리즘도 수치 정확도의 일부다

**개념:** Winograd는 변환된 값에 대한 덧셈을 늘려 곱셈을 줄이며, half precision에서는 정확도를 잃는다.

**이 PR에서의 적용:** 이 디코더에서 기본 경로는 8.4 dB를 잃는다. 커널을 뒤집은 전치 합성곱으로 전역 스위치 없이 한 종류의 레이어에서만 이를 피했다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| 역 STFT | 역 FFT 프레임에 window를 곱해 overlap-add하고 window 제곱합으로 나눔 | 예측한 스펙트럼을 샘플로 변환 |
| Snake | `x + gain * sin(alpha * x)^2` | 모든 블록의 활성화 함수 |
| Winograd 합성곱 | 작은 stride 1 커널을 위한 빠른 알고리즘 | 여기서 MLX의 기본값이며 정확도와 메모리 때문에 피함 |
| SNR | 신호 전력 대 오차 전력의 비, dB 단위 | 일치도 표의 지표 |

### 관련 PR/이슈
- 이슈 #3941: 이 PR이 닫는 이슈.
- 이슈 #3937: ACE-Music 에픽.
- 이슈 #3942: CLI와 서버 진입점. 이 작업이 선행 조건이다.
- 이슈 #3943: 시작 샘플과 조각 iterator를 필요로 한다.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|----|
| 변경된 파일 | 이 리포트 전 42개, 포함 시 44개 |
| 추가된 줄 | +2,856 (이 리포트 제외) |
| 삭제된 줄 | -226 (이 리포트 제외) |
| 추가된 테스트 | 31 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 기능 | 1 | 전체 및 조각 단위 디코드를 지원하는 ACE-Music 오디오 디코더 |
| 코드 품질 | 4 | Nemotron과 LFM3-Audio를 공용 역 STFT로, Kokoro와 Qwen3-Omni를 공용 Snake로 이동. f64 periodic Hann 함수와 실패를 반환하는 f32 readback을 각각 하나로 통합 |
| 보안 | 2 | 출력을 덮을 수 없는 hop을 로드 시 거부, 출력 버퍼 할당 실패를 에러로 반환 |
| 문서 | 2 | `docs/audio-api.md` 모듈 목록, `NOTICE` 표기 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `649b2997b` | refactor | share inverse STFT, Snake and chunk planning |
| `272656009` | feat | port the ACE-Music spectral audio decoder |
| `c34292e24` | test | list the chunk plan tests as CPU only |
| `09ac58af1` | test | size the decoder example's output buffer once |
| `dacc5fb37` | refactor | reuse shared window, readback, tensor and conv helpers |
| `9950248fc` | fix | reject uncoverable hops at load, reserve PCM fallibly |

---

## 8. 후속 조치

### 완료 필요
- [ ] 앞 단계가 실제 음악 latent를 만들 수 있게 되면 디코드하고 결과를 직접 듣는다.
- [ ] 실제 Kokoro, Nemotron, LFM3-Audio, Qwen3-Omni 체크포인트로 음성을 합성한다.
- [ ] CUDA와 ROCm에서 디코더를 실행한다.
- [ ] #3942에서 MLX 캐시 해제 시점, 요청 latent 길이의 상한, 유한하지 않은 PCM의 보고 여부를 정한다.

### 모니터링 필요
- #3942가 디코더를 노출하기 전까지는 없음.

### 향후 개선 사항
- 여러 호출부가 공유하는 `mlxcel-core`의 바이트 단위 readback 루프를 교체한다.
- LFM3-Audio `read_f32`가 빈 오디오 대신 에러를 반환하게 한다.
- 비트가 같다면 Inkling과 USM 프런트엔드에도 공용 Hann window를 쓴다.

---

## 부록

### A. 테스트 결과
- **픽스처 기준 upstream 일치 (FP32)**: bottleneck, 각 stride 유형, 출력 합성곱, 전체 경로는 허용 오차 1e-5, 역 STFT는 1e-7. FP16 전체 경로의 허용 오차는 5e-3이다.
- **청크 계획**: 10 미만의 모든 청크 크기, 0과 홀수를 포함한 모든 겹침, 모든 시작 샘플에서 upstream 루프를 그대로 옮긴 eager 버전과 같다.
- **디코드 경로**: 1, 127, 128, 129, 224, 500프레임에서 출력 길이가 정확하고, 경계 부근의 시작 샘플에서 뒷부분의 바이트가 같다. margin이 receptive field보다 넓으면 청크 디코드는 모든 샘플에서 1e-5 이내로 비청크 디코드와 같다.
- **리뷰 시 실행**: 오디오, 음악, Kokoro 모듈의 라이브러리 테스트 329개, core 단위 테스트 2개, contract 검사, clippy, fmt가 로컬에서 통과했다. 전체 테스트 스위트는 실행하지 않았다.

### B. 성능 벤치마크
2.2와 3.2 참조. 일치도 표와 시간 및 메모리 표의 mlxcel 수치는 `examples/ace_music_decoder.rs`로 얻었다.

### C. 참고 자료
- Upstream 소스: https://github.com/ACE-Music/ACE-Music-V1-Flash 의 d51f48d9 시점 `acemusic/backend/mlx/audio_decoder.py`와 `istft.py`.
- upstream이 디코더의 원본으로 밝힌 EAR_VAE2: https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE2
