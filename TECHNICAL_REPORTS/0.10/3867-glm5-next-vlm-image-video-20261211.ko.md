# PR #3867: 이미지와 비디오 입력을 지원하는 GLM-5 Next VLM 추가

**작성일**: 2026-12-11
**리뷰어**: -
**상태**: 완료 (#2403을 닫음. 후속 작업은 #3879, #3880으로 분리)
**언어**: Rust, Python(fixture 생성기와 oracle 스크립트), Jinja
**위험도**: Medium (새 모델 계열. 공용 코드 변경은 Kimi K3의 `KdaSpec` 추출, chat template 분기 하나, `Used by:` 주석에 한정)

## 요약

GLM-5 Next(`model_type: glm5_next`, `Glm5NextForConditionalGeneration`, GLM-5.3-Flash로 공개)를 `mlxcel generate`와 `mlxcel-server`에서 이미지 입력과 native 비디오 입력을 받는 VLM으로 불러올 수 있게 되었다. 텍스트 스택은 Kimi K3에서 빌려온 KDA linear layer, pooled top-k indexer를 쓰는 NoPE sparse MLA, 4-stream HyperConnection, sigmoid routing MoE로 구성된다. `mlx-community/GLM-5.3-Flash-4bit`(M3 Ultra)에서 3,072 토큰 teacher-forced trace는 결정된 위치 1,345개 중 0개에서 mlx-vlm과 다르고, perplexity는 6.3814 대 6.4017이다. decode는 행마다 B = 1로 약 4.4 tok/s이며, tensor parallelism과 prompt-cache snapshot 재사용은 없다.

---

## 1. 문제 정의

### 1.1 배경

#2403은 GLM-5 Next 지원을 요청한다. 이 아키텍처는 mlxcel이 이미 실행하는 세 계열과 부품을 공유한다. Kimi K3의 Kimi Delta Attention(KDA), DeepSeek V4의 HyperConnection과 limited SwiGLU MoE, Kimi Linear의 MLA latent 분해다. 새로운 부분은 sparse attention이다. pooled indexer가 각 sparse layer가 attend할 과거 토큰을 고르고, 일부 sparse layer(`shared`)는 자체 indexer를 돌리지 않고 이전 layer의 선택을 재사용한다. 비전 쪽도 새롭다. 2x2 downsample을 하는 자체 tower, resize-then-pad canvas와 temporal patching을 하는 processor, 프롬프트에 들어가는 초 단위 비디오 timestamp가 있다.

### 1.2 기존 문제점

- **`glm5_next`용 로더, config 검증, sanitize 경로가 없었다.** block-FP8 소스, 결합된 q/k/v와 conv layout, 공개 변환본의 경로별 양자화 폭(5-bit dense down projection, 6-bit shared expert)을 모두 처리해야 한다.
- **공개된 chat template이 미디어를 렌더링하지 못한다.** mlx-community 변환본은 이미지나 비디오 part를 모두 "처리할 수 없다"는 안내로 바꾸는 텍스트 전용 template을 담고 있다.
- **mlx-vlm도 공개 변환본을 불러오지 못한다.** 결합된 `gate_up_proj`가 4-bit로 fallback되므로, reference trace를 만드는 것부터 우회가 필요하다.
- **요청 텍스트에 special token이 들어올 수 있다.** 프롬프트 확장은 주입된 `<|begin_of_video|>` marker 때문에 model worker에서 범위 밖 인덱싱이 일어나지 않도록 버텨야 한다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| dense 구간 이후 sparse 선택이 reference와 어긋남 | High | Low (indexer가 실제로 선택하는 2,048 이후 464개 위치에서 불일치 0) |
| KDA gate lower bound 누락 또는 오류 | High | Low (negative arm이 802개 중 213개에서 불일치하므로 trace가 잡아낸다) |
| 주입된 미디어 marker로 worker panic | High | 리뷰 중 수정 (`fe22f7031`) |
| 서버의 디코딩된 비디오 바이트 무제한 | High | merge 시점에 미해결, 모델 공통. 이후 #3882에서 수정 |
| sparse cache가 `concatenate`로 커지고 KV accounting에 보이지 않음 | Medium | merge 시점에 미해결. 이후 #3883에서 수정 |

---

## 2. 기술 검토

### 2.1 보안

| 이슈 | 심각도 | 상태 |
|------|--------|------|
| 미디어 확장이 이미지 marker는 프롬프트 전체에서 세면서 확장은 마지막 `<|user|>` 이후 tail에서만 하고, 거기서 video-span depth를 초기화했다. 앞쪽의 닫히지 않은 `<|begin_of_video|>`가 tail을 공급된 이미지 수 너머로 인덱싱하게 만들어 worker가 panic했다 | High | `fe22f7031`에서 수정 |
| `index_topk = 0`이 `kth = -1`로 `argpartition`에 도달. `i32`를 넘는 `index_topk` / `index_kpool` | Low | `fe22f7031`에서 수정 (load에서 거절) |
| timestamp tokenizer 오류를 `unwrap_or_default`로 삼켜 토큰이 조용히 빠짐 | Low | `fe22f7031`에서 수정 (요청 실패) |
| 서버 비디오 경로가 원본 해상도로 디코딩하고 바이트 예산이 없음. `max_frames = 2048`과 요청이 정하는 `fps`로 600초 4K 클립은 수십 GB를 디코딩할 수 있다 | High | 여기서는 수정하지 않음 (기존 문제, 모든 모델). #3879, #3882에서 수정 |
| `refuse_sequence_id`와 batched-decode closure가 오용 시 `panic!` | Low | 수용: 내부 불변식이며 요청으로 도달할 수 없음 |

config 검증은 upstream `__post_init__`을 따르고 모든 오류에서 필드 이름을 밝힌다. KV head, 리스트 길이, RoPE attention, `mla_use_nope`, `index_kpool` / `index_topk`, 알 수 없는 layer 종류, 맨 앞의 `shared` layer(재사용할 선택이 없다), grouped routing, `num_experts_per_tok`, `scoring_func`, `hc_mult`, 0인 차원이 대상이다.

### 2.2 성능

실제 체크포인트 `mlx-community/GLM-5.3-Flash-4bit`, M3 Ultra: 상주 메모리 184.66 GB, load 약 14초, decode 약 4.4 tok/s. decode 속도는 튜닝하지 않았다. merge 시점에 알려진 비용은 두 가지다.

- sparse layer의 latent와 pooled index key cache가 decode step마다 `concatenate`로 커져서 토큰마다 O(S) 복사가 생긴다. #3883이 step 단위로 키우는 버퍼로 바꿨다.
- 비디오 전처리는 처음에 디코딩된 클립을 모두 clone했다. `fe22f7031`은 temporal group 하나씩 patchify하고 frame을 빌려 써서 긴 클립의 host 메모리 peak를 줄였다.

### 2.3 호환성 및 의존성

- **Breaking Changes**: 없음. `KimiK3DeltaAttention::from_weights`는 이제 `KimiK3TextConfig`에서 `KdaSpec`을 만들어 `from_spec`에 넘긴다. Kimi K3 동작은 같다.
- **새 의존성**: 없음. 릴리스 chat template(MIT, Z.ai)을 `src/server/glm5_next_chat_template.jinja`로 번들했다.
- **바이너리 자산**: safetensors fixture 두 개(합계 996,492 바이트)를 `scripts/ci/check_binary_assets.py`에 정확한 상한으로 선언했다(`3b9409613`).

### 2.4 코드 품질

- **테스트 커버리지**: `cargo test --lib glm5_next` 41개 통과. fixture는 고정된 mlx-vlm으로 생성한다(`tests/fixtures/generate_glm5_next_fixture.py`). 핵심 메커니즘마다 positive 테스트가 있고, 필요한 곳에는 테스트가 실패할 수 있음을 보이는 negative arm이 있다.
- **재사용**: KDA, `HyperConnection`, `hc_expand`, `limited_swiglu`, `LimitedSwitchGlu`, `MultiLinear`, `decompose_kv_b_proj`, gated-delta lower bound를 빌려 쓰고, 각 `Used by:` 주석에 Glm5Next를 추가했다.

---

## 3. 기술적 선택과 그 이유

### 3.1 `KdaSpec`을 통해 Kimi K3의 KDA layer를 빌려 쓰기

**맥락:** GLM-5 Next의 linear layer는 Kimi K3와 같은 KDA지만, 생성자가 `KimiK3TextConfig`를 받았다.

**검토한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| KDA layer를 `glm5_next.rs`로 복사 | Kimi K3 변경 없음 | 수치적으로 민감한 layer(gate lower bound, fused conv)가 두 벌이 됨 |
| GLM config로 가짜 `KimiK3TextConfig` 생성 | 새 타입 없음 | 다른 계열 config의 모든 필드에 GLM이 묶임 |
| **선택: `KdaSpec`(geometry, gate 옵션, 양자화)과 `from_spec` 추출** | 구현이 하나. 빌려 쓰는 쪽이 layer에 필요한 것만 정확히 명시 | 이미 출시된 계열의 작은 리팩터링 |

**근거:** KDA gate lower bound가 가장 민감한 부분이다. 이 값이 없는 negative arm은 단위 테스트에서 2e-3 허용치 대비 0.69 차이로 어긋나고, 실제 체크포인트에서는 결정된 위치 802개 중 213개가 다르다. 구현을 하나로 두면 두 계열이 이 부분에서 갈라지지 않는다.

### 3.2 pool을 계속 누적하는 dense shortcut이 있는 pooled indexer

**맥락:** 자체 indexer가 있는 sparse layer는 key를 `index_kpool`개씩 pool로 묶고, query 이전에 끝나는 완전한 pool에 점수를 매겨 상위 `index_topk / index_kpool`개를 시간 순서로 남긴 뒤, query의 미완성 tail pool을 항상 덧붙인다.

**근거:** 모든 완전한 pool이 예산 안에 들어가는 동안 선택은 정확히 causal prefix이므로, layer는 `TopkSelection::Dense`를 보고하고 gather 없이 dense하게 attend한다. 이 구간에도 pool은 계속 누적되므로, context가 예산을 넘어 sparse 선택으로 바뀌는 순간 upstream과 같은 pool을 본다. `shared` layer는 이전 sparse layer의 선택을 재사용한다. 모델 수준 테스트에서 dense-shared arm은 reference와 1.36 차이가 난다. attention은 흡수된 latent 형태(`MultiLinear`를 통한 `embed_q` / `unembed_out`)로 돌기 때문에 layer는 `[1, S, R]` latent만 저장한다.

**트레이드오프:** merge 시점에는 latent와 pool 버퍼가 concatenation으로 커졌고, 그 증가가 scheduler의 KV accounting에 보이지 않았다. #3883이 둘 다 해결한다.

### 3.3 HyperConnection stream의 평균 collapse

**맥락:** DeepSeek V4는 4개 residual stream을 학습된 `HyperHead`로 합친 뒤 final norm을 적용한다.

**근거:** GLM 체크포인트에는 `hc_head` key가 없다. `final_collapse_is_the_mean_over_the_streams`는 세 가지를 고정한다. key가 없고, `HyperHead::from_weights`가 실패하며, 첫 stream만 쓰는 collapse는 reference와 어긋난다. 그래서 collapse는 stream 평균이다.

### 3.4 공용 sampler 대신 upstream의 초 단위 비디오 frame picker

**맥락:** 첫 버전은 클립 전체에 linspace로 frame을 펼치는 공용 `smart_nframes`를 썼다.

**근거:** reference는 loader에서 `1/fps` 간격마다 frame 하나를 고르고, 순회가 짧거나 길 때만 다시 펼치거나 교체한다. linspace를 쓰면 mlxcel은 다른 frame과 다른 timestamp 텍스트(4초 클립에서 0/1/2/3초가 아니라 0.0/1.1/2.2/3.3초)를 모델에 넣었다. `Glm5NextProcessor::sample_video_frame_indices`가 이 picker를 옮겼고 reference 출력 7개로 고정했다. `--video-num-frames`는 정확한 개수 경로를 유지한다. `temporal_patch_size`개의 하한 덕분에 reference가 아무 frame도 고르지 않는 1초 미만 클립도 쓸 수 있다.

### 3.5 체크포인트 template이 미디어를 렌더링하지 못할 때만 릴리스 template 사용

**근거:** `ChatTemplateProcessor`는 `Glm5NextVLM` 계열에서 체크포인트 template에 `<|begin_of_image|>`가 없으면 `GLM5_NEXT_CHAT_TEMPLATE`로 바꾼다. 미디어를 렌더링하는 template을 가진 체크포인트는 자기 것을 유지한다. CLI도 native `<|video|>` part를 렌더링하므로 CLI와 서버의 비디오 프롬프트 digest가 같다.

### 3.6 미디어 확장을 하나의 span-depth 순회로

**근거:** worker panic 수정은 프롬프트 전체를 카운트와 같은 depth 로직으로 한 번 순회하고, 프롬프트에 marker가 없는 종류에 대해서만 블록을 삽입하며(`[gMASK]` 앞이 아니라 마지막 `<|user|>` 바로 뒤), 모든 조회에 범위 검사를 한다. 같은 변경으로 앞선 user turn의 이미지가 확장되지 않던 문제도 고쳐졌다. wrapper의 scatter는 이미지나 비디오 행 수가 맞지 않으면 두 숫자를 밝히며 거절한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
config.json (glm5_next) --detection--> Glm5NextVLM, native video
        |
loading/vlm_glm5_next.rs: 필드별 config 검증, sanitize (rename, MTP 제거,
        |                 block-FP8 dequant, q/k/v 및 conv fusion, kv_b_proj 분해)
        v
Glm5Next 텍스트 스택, layer마다:
  KDA (KimiK3DeltaAttention::from_spec)  |  sparse NoPE MLA
                                         |    indexer (full) 또는 이전 선택 (shared)
  HyperConnection 4 stream, dense 또는 sigmoid routing MoE MLP (limited SwiGLU)
  stream 평균 -> final norm -> lm_head
Vision: processor (smart_resize, bicubic resize-then-pad, patch 14 / merge 2 / temporal 2)
        -> tower (2x2 downsample, limited-SwiGLU merger) -> image/video span에 scatter
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/models/glm5_next.rs` | 텍스트 스택, config와 검증, layer state (`forward_layer_state`, 전부 recurrent, scheduler 소유) |
| `src/models/glm5_next_attention.rs` | sparse NoPE MLA와 pooled indexer |
| `src/models/glm5_next_sanitize.rs` | weight rename, FP8 dequant, fusion, `kv_b_proj` 분해 |
| `src/models/kimi_k3.rs` | `KdaSpec`과 `KimiK3DeltaAttention::from_spec` |
| `src/vision/encoders/glm5_next.rs`, `src/vision/glm5_next.rs`, `src/vision/processors/glm5_next.rs` | vision tower, VLM wrapper와 scatter, processor와 frame picker |
| `src/multimodal/glm5_next_prompt.rs` | group별 timestamp를 포함한 이미지와 비디오 프롬프트 확장 |
| `src/loading/vlm_glm5_next.rs`, `src/models/detection.rs`, `registry.rs`, `src/model_metadata.rs`, `src/multimodal/vlm_runtime.rs` | 로더, detection, registry, runtime 연결 |
| `src/server/model_worker.rs`, `src/server/chat_template.rs`, `src/server/glm5_next_chat_template.jinja` | 서버 비디오 embedding과 번들 template |
| `scripts/glm5_next_oracle_trace.py` | `examples/logit_trace`용 mlx-vlm reference arm, `--no-gate-lower-bound` 포함 |

### 4.3 데이터 모델 변경

없음.

---

## 5. 학습 포인트

### 5.1 negative arm은 parity 테스트가 실패할 수 있음을 증명한다

**개념:** 통과하는 parity 테스트는, 검사하는 성질을 제거했을 때 같은 harness가 실패한다는 것을 보이지 않으면 큰 의미가 없다.

**이 PR에서의 적용:** KDA 테스트는 gate lower bound 없이도 돌고(차이 0.69), 모델 테스트는 shared 대신 dense 선택으로도 돌며(차이 1.36), collapse 테스트는 첫 stream을 시도하고, 실제 체크포인트 trace에는 `--no-gate-lower-bound` arm이 있다(perplexity 54.08 대 6.38). 각각이 검사가 실제로 잡아낸다는 것을 보여준다.

### 5.2 teacher-forced trace는 결정된 위치만 센다

**개념:** 모든 위치에서 argmax를 비교하면 잡음에 불과한 동점을 잡는다. 상위 두 logit 차이가 2 이상인 위치만 세면 실제 불일치와 근소한 동점을 구분할 수 있다.

**이 PR에서의 적용:** 전체 1,345개 결정 위치 중 0개, indexer가 dense 대신 실제로 선택하는 2,048 이후 구간의 464개 중 0개가 다르다.

### 5.3 비디오에서는 sampling 정책도 모델 계약의 일부다

**개념:** 어떤 frame을 고르고 어떤 timestamp를 출력하는지가 프롬프트를 바꾼다. 그럴듯한 frame을 내는 범용 sampler도 모델 출력을 바꾼다.

**이 PR에서의 적용:** reference picker를 옮긴 뒤 4초 클립은 mlx-vlm과 같이 `[0.0, 1.0, 2.0, 3.0]`으로 읽힌다.

---

## 6. 추가 학습 자료

### 핵심 용어
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| KDA | Kimi Delta Attention, gated delta-rule linear attention | 스택의 linear layer |
| Pooled indexer | 압축된 key pool에 점수를 매기고 상위 pool과 tail을 남김 | sparse attention 선택 |
| NoPE MLA | rotary position encoding이 없는 multi-head latent attention | sparse layer |
| HyperConnection | sublayer마다 섞이는 여러 residual stream | residual 구조 |

### 관련 PR/이슈
- Issue #2403: 이 작업. 이 PR이 닫음.
- Issue #3879 / PR #3882: 여기서 언급한 모델 공통 문제인 요청당 디코딩 비디오 바이트 예산.
- Issue #3880 / PR #3883: step 단위로 커지는 sparse cache와 GLM-5 Next용 `kv_arch` arm.
- PR #3884: decode 커버리지 목록에 GLM-5 Next를 고정.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 47 |
| 추가 라인 | +8887 |
| 삭제 라인 | -25 |
| 추가 테스트 | `glm5_next_tests.rs`, `vision/glm5_next_tests.rs`, `processors/glm5_next_tests.rs`, detection과 CLI 테스트. `glm5_next` lib 테스트 41개 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 기능 | 1 | 텍스트 스택, vision tower, processor, 프롬프트 확장, 로더와 연결 |
| 수정 | 2 | 공개 변환본에서 reference 일치, reference frame picker |
| 보안 | 1 | 미디어 확장 강화와 config 거절 |
| 테스트와 도구 | 2 | mlx-vlm parity fixture, oracle trace 스크립트 |
| 문서 | 2 | `docs/supported-models.md`, `--video` 도움말 |

### 관련 커밋
| 해시 | 타입 | 메시지 |
|------|------|--------|
| `e77e6f8e3` | test | add mlx-vlm parity fixture for GLM-5 Next |
| `203406a8a` | feat | add GLM-5 Next text stack, vision tower and video input |
| `71441f355` | fix | match the reference on the published GLM-5.3-Flash conversion |
| `721b2fdf6` | fix | sample video frames with the reference picker |
| `fe22f7031` | fix | harden media prompt expansion and config validation |
| `9311e2f82` | docs | list GLM-5 Next among native-video families in `--video` help |
| `3b9409613` | chore | declare the GLM-5 Next parity fixtures as binary assets |

---

## 8. 후속 조치

### 필수
- [x] 모든 서버 비디오 경로의 디코딩 비디오 바이트 예산 (#3879, #3882에서 완료).
- [x] step 단위로 커지는 sparse cache와 KV accounting (#3880, #3883에서 완료).

### 모니터링 필요
- indexer가 dense에서 sparse 선택으로 바뀌는 긴 context에서의 decode 처리량.

### 향후 개선
- tensor parallelism과 prompt-cache snapshot 재사용. 현재는 행마다 B = 1로 돈다.
- mlx-vlm의 결합 `gate_up_proj` 양자화 버그는 upstream 문제이며 보고하지 않았다. oracle 스크립트는 `gate_proj` 양자화 항목을 복제한 symlink view로 우회한다.

---

## 부록

### A. 테스트 결과
- `cargo test --lib glm5_next`: 41개 통과. KDA prefill과 decode(및 제한 없는 gate arm), prefill과 cache 경로에서 정확한 인덱스로 본 indexer 선택, dense 보고, shared 선택 모델 테스트, prefill, decode, chunked prefill, layer-state forward의 4-layer logits, 2-frame과 4-frame 클립의 vision tower, processor geometry, 평균 collapse, 필드마다 하나씩인 config 검증 오류, native video를 포함한 공개 config detection, CLI 미디어 블록 렌더링(bin)을 다룬다.
- 실제 체크포인트: `generate -p "Hello" -n 32` 일관된 출력, 도형 이미지 정확히 설명, ffmpeg `testsrc` 클립에서 group timestamp `[0.0, 1.0, 2.0, 3.0]`이 mlx-vlm과 일치, 서버의 텍스트, 이미지, 비디오 chat completion이 CLI와 같음.

### B. 성능 벤치마크
2.2절 참고. 단일 호스트, 튜닝하지 않음.

### C. 참고 자료
- Issue #2403과 #3867의 PR 본문 및 리뷰 코멘트.
