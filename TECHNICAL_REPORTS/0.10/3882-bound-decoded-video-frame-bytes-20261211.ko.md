# PR #3882: 모든 서버 비디오 경로에서 디코딩된 frame 바이트 제한

**작성일**: 2026-12-11
**리뷰어**: -
**상태**: 완료 (#3879를 닫음)
**언어**: Rust
**위험도**: Medium (모든 서버 비디오 계열의 요청 경로 변경. downscale된 frame은 pixel 값이 약간 다름)

## 요약

이제 모든 서버 비디오 경로는 `mlxcel serve`와 `mlxcel-server`에서 요청당 하나의 디코딩 frame 바이트 예산 `--max-video-decode-bytes`(env `MLXCEL_VIDEO_MAX_DECODE_BYTES`, 기본 4 GiB) 아래에서 디코딩한다. 이전에는 GLM-5.3-Flash 요청 하나가 4K frame 2048장, 약 68 GB를 요구할 수 있었다. 각 클립은 ffmpeg가 시작되기 전에 `frames * w * h * 4` 바이트를 예약한다. 다섯 계열은 큰 frame을 ffmpeg 안에서 downscale하되, processor layout이 바뀌지 않는 크기로만 줄인다. ffmpeg 출력은 계획한 stream, frame 수, frame 크기, bit depth에 묶인다. 거절은 HTTP 400, code `video_decode_budget_exceeded`이다.

---

## 1. 문제 정의

### 1.1 배경

#3867(GLM-5 Next)의 보안 리뷰에서, 서버 비디오 경로가 sampling한 frame을 원본 해상도로 디코딩하고 전체 디코딩 바이트에 제한이 없다는 점(`max_decoded_bytes = None`)이 드러났다. probe cap인 `MLXCEL_VIDEO_MAX_PIXELS`와 `MLXCEL_VIDEO_MAX_DURATION_SEC`은 frame 하나의 크기와 클립 하나의 길이를 제한할 뿐 그 곱은 제한하지 않는다. 체크포인트 `max_frames`가 2048이고 `fps`를 요청이 정하므로, 요청 하나로 서버가 수십 GB의 RGBA frame을 들고 있게 만들 수 있었다. 이 문제는 모든 비디오 계열에 있던 기존 문제로 #3879에 등록되었다.

### 1.2 기존 문제점

- **곱에 대한 제한이 없음.** 요청당 frame 수 곱하기 frame 크기에 상한이 없었고, 한 요청의 여러 클립이 합산되었다.
- **필요보다 훨씬 크게 디코딩.** Qwen-VL, Kimi-VL 같은 계열은 어차피 모든 frame을 pixel 상한 아래로 resize하므로, 4K 원본을 원래 크기로 디코딩하면 processor가 버릴 메모리를 낭비한다.
- **probe가 ffmpeg가 실제로 디코딩하는 것과 다름.** 리뷰 중 발견: ffmpeg의 기본 stream 선택, stream 중간의 해상도 변경, 높은 bit depth 출력이 각각 디코딩 바이트를 probe 측정값보다 크게 만들 수 있다.
- **계열별 디코딩이 `model_worker.rs` 안에 있어서** weight를 불러오지 않고는 테스트할 수 없었다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 요청 하나가 host 메모리를 고갈 | High | 이 PR 이전에는 비디오 모델을 띄운 모든 서버에서 High |
| downscale이 processor grid를 바꿔 모델 입력이 달라짐 | High | 리뷰 중 수정 (`f8bc179ec`) |
| downscale이 회전된(세로) 클립을 찌그러뜨림 | Medium | 리뷰 중 수정 (`f8bc179ec`) |
| ffmpeg가 청구한 것보다 큰 stream, 추가 frame, 16-bit pixel을 디코딩 | High | 리뷰 중 수정 (`90cba6011`) |
| 기본값에서 정당한 긴 클립이 거절됨 | Medium | downscale 계열은 Low. 4 GiB 기본값은 flag나 env로 올릴 수 있음 |

---

## 2. 기술 검토

### 2.1 보안

| 이슈 | 심각도 | 상태 |
|------|--------|------|
| 요청당 디코딩 frame 바이트 무제한 (#3879) | High | `ed6929cb1`에서 수정 |
| probe한 첫 비디오 stream은 작고 default disposition을 가진 더 큰 stream이 있는 컨테이너: probe와 예산은 작은 크기로 통과하고 ffmpeg는 큰 stream을 디코딩 (재현: 32x32 probe, 1024x1024 디코딩). 원본 크기 경로에도 해당 | High | `90cba6011`에서 수정 (`-map 0:v:0`) |
| stream 중간의 해상도 변경이 filter graph를 다시 초기화하고 `select` 카운터를 재시작해서 계획한 인덱스가 다시 출력됨 (재현: 2장 계획에 3장) | High | `90cba6011`에서 수정 (PNG reader가 초과 frame과 큰 frame을 디코딩 전에 거절하고 ffmpeg를 종료 후 회수) |
| 10-bit 소스에서 ffmpeg가 16-bit PNG를 출력해 청구한 4 바이트 대비 pixel당 6 또는 8 바이트 | Medium | `90cba6011`에서 수정 (8-bit로 축소) |
| sampled 경로가 ffmpeg에는 `indices.len()`을 넘기면서 `nframes`를 예약 | Low | `90cba6011`에서 수정 |

변경 없이 검토한 항목: 모든 경로에서 예약이 ffmpeg 시작 전에 일어난다. 산술 overflow는 거절한다. geometry fallback은 원본 크기로 청구한다. `scale`과 `select` filter는 정수만 보간하므로 filter injection 표면이 없다. reader가 계획을 강제하므로 probe와 디코딩 사이의 TOCTOU는 메모리 측면에서 더 이상 문제가 아니다. 거절 메시지는 worker의 서버 측 경로 prefix를 제거한다.

### 2.2 성능

- 448x448 processor target 아래의 1920x1080 클립은 이제 597x336으로 디코딩되고 그 크기로 청구되므로, frame당 메모리와 PNG 전송량이 그만큼 줄어든다.
- geometry 탐색은 클립당 최대 61개의 상수 시간 layout 쌍을 시도한다.
- 처리량 벤치마크는 돌리지 않았다. 600초 4K GLM-5.3-Flash 수동 요청도 돌리지 않았다.

### 2.3 호환성 및 의존성

- **Breaking Changes**: downscale 후 디코딩 frame이 4 GiB를 넘는 요청은 이제 400으로 거절된다. `VideoFrameKnobs::load_source`는 `DecodeControl`을 요구한다(내부 API).
- **동작 변경**: downscale된 frame은 원본 크기 디코딩 후 processor resize를 거친 것과 pixel 값이 약간 다르다(ffmpeg `area` scaling이 먼저 적용됨). grid는 보존되며, reference와의 수치 일치는 target보다 작은 frame에서만 성립한다.
- **변경 없음**: frame sampling, probe cap, CLI(`mlxcel generate` / `predict`). Inkling은 기존 512 MiB pair 예산을 유지한다.
- **새 의존성**: 없음.

### 2.4 코드 품질

- **테스트 커버리지**: synthetic 클립으로 계열별 거절, 예산 산술, 1080p downscale, 모든 계열과 방향에 대한 layout sweep, Kimi-VL 1080p grid, 회전된 클립 디코딩, reader와 stream mapping guard 테스트 6개(ffmpeg fixture 2개는 guard를 제거하면 실패), 400으로의 route 분류, 두 바이너리의 flag 파싱. `MLXCEL_TEST_VIDEO=1`과 `--include-ignored`로 범위를 좁힌 실행에서 1136개가 통과했다.
- **구조**: 계열별 디코딩을 `model_worker.rs`(-311 라인)에서 `server/video_decode.rs`로 옮겨 weight 없이 계열별 경로를 테스트할 수 있다.

---

## 3. 기술적 선택과 그 이유

### 3.1 ffmpeg 시작 전에 예약하는 요청 단위 바이트 예산 하나

**맥락:** 제한은 blocking pool에서 디코딩하는 chat video-to-frames fallback까지 포함해 요청의 모든 클립을 덮어야 한다.

**검토한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| probe cap(pixel 또는 길이)을 낮춤 | 새 메커니즘 없음 | 여전히 곱에 대한 제한이 없고, 어느 쪽이든 정당한 클립에 불리 |
| frame 수 상한 | 단순 | 해상도와 여러 클립을 반영하지 못함 |
| frame이 도착할 때 바이트를 셈 | 정확 | 검사 시점에는 이미 메모리가 할당됨 |
| **선택: sampling 계획 후 클립마다 `frames * w * h * 4`를 예약하는 `VideoDecodeBudget`** | 디코딩 전에 거절. 클립과 스레드를 넘어 카운터 하나 | RGBA 최악의 경우로 청구 |

**근거:** 예산을 clone하면 카운터를 공유하므로 blocking pool로 넘어가도 합계 하나로 청구된다. 거절된 클립은 아무것도 예약하지 않는다. worker가 오류를 문자열로 보고하므로, 거절 텍스트는 HTTP 계층이 400으로 분류할 때 기준으로 삼는 고정 문구로 시작한다.

### 3.2 ffmpeg에서 downscale하되 processor layout이 바뀌지 않을 때만

**맥락:** GLM-5 Next, Qwen-VL, Kimi-VL, LFM3-VL, LFM3-Omni는 어차피 frame을 pixel 상한 아래로 resize한다. 더 작게 디코딩하면 메모리가 줄지만, 면적 target만으로는 같은 모델 입력을 보장할 수 없다.

**근거:** target은 processor pixel 상한의 두 배라서 processor는 여전히 원본 비율의 frame에서 resize한다. 첫 버전은 여기까지였는데, 리뷰에서 grid가 흔들리는 것을 발견했다. Kimi-VL은 patch 수를 내림하므로 1920x1080이 42x24 merged grid에서 43x24로 바뀌었고(downscale 크기의 약 11%), Qwen-VL, GLM-5 Next, LFM3도 비율이 어긋난 크기의 0.2~1.7%에서 바뀌었다. `DecodeControl`은 이제 계열 고유의 layout 함수(MoonViT crop, Qwen `smart_resize`, GLM-5 Next geometry, LFM3 비디오 target 크기)인 선택적 `FrameGeometry`를 받는다. decoder는 두 방향 모두에서 원본과 layout이 같을 때만 downscale 크기를 받아들이고, target에서 위쪽으로 더 큰 크기를 시도하며, 맞는 것이 없으면 여전히 예산 아래에서 원본 크기로 디코딩한다.

**트레이드오프:** downscale된 frame의 pixel 값은 원본 크기 디코딩과 약간 다르다. pixel 상한이 없는 계열(Gemma 4, Gemma 4 Unified, LLaVA OneVision, chat fallback)은 예산 아래에서 원본 크기로 디코딩한다.

### 3.3 probe 크기가 아니라 ffmpeg가 넘기는 frame 기준으로 scale

**맥락:** ffprobe는 coded 크기를 보고하고, ffmpeg는 `-vf` 이전에 컨테이너 회전을 적용한다. 고정된 `scale=W:H`는 1080x1920 세로 frame을 597x336으로 밀어 넣었다.

**근거:** scale filter는 받은 frame에서 더 긴 축에 긴 변을 두므로, frame은 같은 청구 면적으로 표시 방향을 유지한다.

### 3.4 probe만이 아니라 reader에서 계획을 강제

**근거:** 예산은 probe로 계산되므로, ffmpeg가 probe보다 많이 출력하게 만드는 요소는 모두 예산을 무력화한다. 세 가지 수정이 이를 막는다. `-map 0:v:0`은 `ffprobe -select_streams v:0`이 측정한 stream을 고른다. PNG reader는 디코딩 전에 각 frame의 IHDR을 확인해 `indices.len()`을 넘는 frame이나 계획보다 큰 frame을 거절한다. 채널당 8 bit를 넘는 frame은 축소해서 보유 바이트가 청구한 4 바이트와 맞게 한다. 이로써 probe와 디코딩 사이의 TOCTOU도 메모리 측면에서 무의미해진다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
요청 -> VideoDecodeBudget (요청당 하나, clone끼리 공유)
  클립마다:
    probe (v:0) -> sampling 인덱스 계획
    FramePixelTarget (계열별) + FrameGeometry -> 디코딩 크기 (layout 보존, 아니면 원본)
    budget.reserve(frames, w, h)  -- 거절 -> 400 video_decode_budget_exceeded
    ffmpeg -map 0:v:0 -vf select,...,scale(긴 변을 더 긴 축에)
    PNG reader: 계획한 개수 이하, 계획한 pixel 이하, 8-bit 초과는 축소
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/multimodal/video_budget.rs` | `VideoDecodeBudget`, `FramePixelTarget`, `FrameGeometry`, 축소 크기 계산 |
| `src/multimodal/video.rs` | `DecodeControl`, `-map 0:v:0`, scale filter, reader guard, bit depth 축소 |
| `src/server/video_decode.rs` | worker에서 옮긴 계열별 디코딩, `decode_kimi_vl_videos` |
| `src/server/model_worker.rs` | `video_decode.rs` 호출 (-311 라인) |
| `src/server/chat_request.rs`, `src/server/routes/mod.rs` | chat fallback 예산, 400 분류 |
| `src/vision/processors/kimi_vl.rs`, `lfm3_vl.rs` | rescale과 비디오 target 크기를 geometry가 재사용하는 메서드로 분리 |
| `src/bin/mlx_server.rs`, `src/main.rs`, `src/commands/serve.rs`, `src/server/startup.rs` | flag, env, startup 전달 |
| `docs/environment-variables.md`, `docs/server-features.md`, `docs/llama-server-compat.md` | flag와 env 문서 |

### 4.3 데이터 모델 변경

없음. OpenAI 형식 오류 본문에 새 오류 코드 `video_decode_budget_exceeded`가 추가되었다.

---

## 5. 학습 포인트

### 5.1 인자가 아니라 곱을 제한하라

**개념:** frame 크기와 클립 길이에 각각 상한을 두어도 그 곱과 클립 간 합계는 제한되지 않는다.

**이 PR에서의 적용:** 예산은 바이트 단위이고 요청 전체에 걸친다. 실제로 메모리를 고갈시키는 양이 바로 이것이다.

### 5.2 downscale은 소비자가 계산하는 결과를 보존해야 한다

**개념:** patch 수를 내림하거나 반올림하는 processor는 grid 해상도에서 비율을 읽으므로, 비율이 같은 더 작은 입력이 다른 grid를 낼 수 있다.

**이 PR에서의 적용:** 계열 고유의 layout 함수가 디코딩 크기의 합격 기준이고, 어긋남을 받아들이는 대신 원본 크기로 fallback한다.

### 5.3 출력을 계획에 대조하라

**개념:** metadata로 계산한 예산은 생산자가 metadata에 맞추도록 강제될 때만 유지된다.

**이 PR에서의 적용:** stream mapping, frame 수와 IHDR 검사, bit depth 축소가 ffmpeg 출력을 청구한 내용에 맞추고, ffmpeg fixture 두 개는 guard를 제거하면 실패한다.

---

## 6. 추가 학습 자료

### 핵심 용어
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| 디코딩 frame 예산 | 요청 하나가 보유하는 frame의 바이트 상한 | 핵심 메커니즘 |
| IHDR | 너비, 높이, bit depth를 담은 PNG 헤더 chunk | 각 frame 디코딩 전에 검사 |
| Display matrix 회전 | ffmpeg가 filter 전에 frame을 회전시키게 하는 컨테이너 태그 | 세로 클립이 찌그러진 버그의 원인 |

### 관련 PR/이슈
- Issue #3879: 이 작업. 이 PR이 닫음.
- PR #3867: GLM-5 Next. 그 리뷰에서 이 문제가 드러났다.
- PR #3875: `VideoSource`를 `Arc<VideoSource>`로 바꿨고, `ea3fc1aba`가 main merge 후 새 테스트를 맞췄다.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 27 |
| 추가 라인 | +2279 |
| 삭제 라인 | -356 |
| 추가 테스트 | `video_budget_tests.rs`(449 라인), `video_decode_tests.rs`(373 라인), route, chat, CLI, 바이너리 flag 테스트 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 보안 | 3 | 요청 예산, layout과 회전을 보존하는 downscale, 계획에 묶인 출력 |
| 리팩터링 | 1 | 계열별 디코딩을 `server/video_decode.rs`로 이동 |
| 빌드 수정 | 1 | main merge 후 `Arc<VideoSource>`에 맞춘 테스트 |
| 문서 | 3 | 환경 변수, 서버 기능, llama-server 호환성 |

### 관련 커밋
| 해시 | 타입 | 메시지 |
|------|------|--------|
| `ed6929cb1` | fix | bound decoded video frame bytes on every server video path |
| `f8bc179ec` | fix | keep processor grids and rotation when downscaling video |
| `90cba6011` | fix | hold ffmpeg output to the planned frames and stream |
| `8b2da8b44` | merge | origin/main |
| `ea3fc1aba` | fix | wrap the video decode test source in `Arc` after merging main |

---

## 8. 후속 조치

### 필수
- [ ] #3879의 수동 검사가 무엇을 기대해야 하는지 결정. 이슈는 600초 4K GLM 요청이 거절된다고 쓰지만, 4 GiB 기본값에서 GLM 경로는 이런 클립을 약 3 GB로 downscale해서 받아들인다. 코드가 아니라 이슈 문구를 고쳐야 한다.

### 모니터링 필요
- 배포 환경의 `video_decode_budget_exceeded` 거절 빈도. 4 GiB가 적절한 기본값인지 판단하는 근거.

### 향후 개선
- `bench_single_pass_768_frames`가 ffmpeg 9.0.2에서 select 표현식 파싱 오류로 실패한다. 이 PR 이전부터 실패하던 테스트다.
- CLI 경로(`mlxcel generate` / `predict`)는 예산 없는 기존 동작을 유지한다. 이 PR은 예산을 서버로 한정했다.

---

## 부록

### A. 테스트 결과
- `cargo fmt --all -- --check`, `cargo clippy --features metal,accelerate --lib --tests --bins -- -D warnings`: 통과.
- `video_decode`, `multimodal::video`, `chat_request`, `routes`, `cli_input` 대상 `MLXCEL_TEST_VIDEO=1 cargo test --lib -- --include-ignored`: 1136개 통과. 회귀: `server::model_worker`, `server::chat_request`, `glm5_next`, `server::local_media`, `native_route_tests`: 234개 통과.
- `check_env_var_docs.py`, `check_used_by.py`, `check_binary_assets.py`: 통과.
- 실행하지 않음: 600초 4K GLM-5.3-Flash 수동 요청.

### B. 성능 벤치마크
측정하지 않음. 2.2절 참고.

### C. 참고 자료
- Issue #3879와 #3882의 PR 본문 및 리뷰 코멘트.
