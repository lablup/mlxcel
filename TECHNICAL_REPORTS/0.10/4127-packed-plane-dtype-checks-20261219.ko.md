# PR #4127 - MLX가 실행할 수 없는 packed 평면을 모든 양자화 로더에서 로드 시 거부

**날짜**: 2026-12-19
**상태**: 완료 (#4119 해결; 실제 체크포인트 26회 로드, 거부된 것 없음)
**언어**: Rust, Markdown
**위험도**: 중간 (모든 모델의 양자화 linear, 임베딩, MoE expert가 이 검사를 거침; 검사가 틀리면 실제 체크포인트를 거부함)

## 요약

MLX는 weight가 `uint32`가 아닌 packed 양자화 평면과, scales가 `uint8`이 아닌 block-float 평면(`.biases` 없음)을 거부합니다. 이 거부는 `quantized_matmul`, `gather_qmm`, `dequantize` 안에서 일어나고, 예외가 cxx 경계를 넘으며 첫 순전파에서 프로세스를 종료시킵니다. PR #4108, #4112, #4116은 MLA와 임베딩 로더에 이 검사를 넣었습니다. 이 PR은 공용 linear 로더, fused QKV 경로, 모든 MoE expert 로더, DeepSeek V4.1 engram 테이블, 로드 시점의 `kv_b_proj` dequantize 지점에 같은 검사를 공용 헬퍼 두 개로 넣습니다.

## 1. 문제

PR #4116 보안 검토에서 나와 #4119로 등록했습니다. `UnifiedLinear::from_weights`는 packed dtype을 검사하지 않았고, bias 없는 평면의 scales가 float이면 선언된 양자화 설정으로 그냥 진행했습니다(`infer_plane_block_float_layout`이 `uint8`이 아닌 scales에 `None`을 돌려주기 때문). 이슈의 구체적 경로는 DeepSeek V2의 float으로 packed된 `kv_b_proj`였습니다. 어느 경우도 범위 밖 읽기는 아닙니다. MLX가 커널 실행 전에 검사합니다. 잘못된 체크포인트가 로드 실패 대신 프로세스를 종료시키는 문제입니다.

## 2. 기술적 결정

| 항목 | 결정 |
|---|---|
| 헬퍼 | `layers_plane_dtype.rs`의 `check_packed_weight_dtype`, `check_block_float_scales_dtype`(public). MLA 전용 헬퍼와 임베딩 로더 안의 사본을 대체합니다 |
| 적용 위치 | `UnifiedLinear`, `QuantizedEmbedding`, `FusedQKVLinear`(`UnifiedLinear`를 거치지 않고 평면을 만듦), `QuantizedMultiLinear`, `mla/absorb`, `SwitchLinear::from_stacked_parts`, `gather_qmm`을 직접 부르는 계열별 expert 로더 14개(DeepSeek v1~v3.2, ERNIE 4.5 텍스트·VL, EXAONE MoE, GLM-4 MoE, GLM-4 MoE Lite, gpt-oss, Hunyuan MoE, Llama 4, Qwen3-Next, Step 3.5), V4.1 engram 테이블, sanitize 시점의 `kv_b_proj` dequantize 지점 7곳 |
| 순서 | 기존의 앞 축, bias 짝, 1비트 검사 뒤에 실행해 더 구체적인 오류가 먼저 나옵니다 |
| 거부하지 않는 것 | float16, bfloat16, float32 scales·biases를 쓰는 affine 평면. `uint8` scales는 bias 없는 평면에만 요구합니다 |

## 3. 검증

**실제 체크포인트:** 리뷰어가 expert 검사 확장 전에 15개를 로드했습니다(affine 4·8비트, 2비트, mxfp4, MLX nvfp4와 로드 시 재포장되는 ModelOpt nvfp4, mxfp8, per-path OptiQ 혼합, 양자화 임베딩, 양자화 VLM 3개, ColBERT 임베딩 모델). 확장 후에는 오케스트레이터가 최종 브랜치로 MoE 체크포인트 11개를 로드해 생성까지 확인했습니다. OLMoE, DeepSeek V2 Lite, Moonlight, GigaChat3 8비트, GLM-4.7 Flash, Kimi-VL A3B, Kimi Linear 48B, LongCat Flash Lite, Xing4.0 OptiQ, DeepSeek V4.1 Flash 2비트(engram 테이블), DeepSeek V3.2입니다. 거부된 것은 없습니다.

**런타임 생성 경로:** 로드나 실행 중에 평면을 만드는 모든 코드는 MLX `quantize`를 거치거나 `uint32`·`uint8`을 직접 씁니다(NVFP4 변환, laguna block scales, solar_open GPTQ 재포장).

**테스트:** 로더 계열마다 거부·수용 테스트를 추가했고, 저장소 곳곳의 float packed 테스트 데이터를 실제 `uint32` 평면으로 바꿨습니다. 검사를 강제로 panic시키는 진단 실행으로, 기존 테스트 중 이 검사 덕분에만 통과하는 것은 없음을 확인했습니다. 메인 크레이트 `models::`, `loading::`, `distributed::`, `audio::` 6,733개, core `mla::`·plane dtype·block-float 테스트, fmt, 두 크레이트의 clippy, `mlx_test_guard_coverage`가 통과했습니다.

실행하지 않은 것: CUDA, Linux, 워크스페이스 전체 테스트.

## 4. 알려진 한계

- 이 PR은 dtype만 검사합니다. MLA 평면의 shape·config 차원 검사는 #4116에서 했고, 다른 계열은 각자의 shape 검사에 의존합니다.
- 개발 중 `downloader::tests::fetch_into_hub_cache_rejects_unverified_answers`가 한 번 멈췄습니다(이 PR과 무관). 이후 실행에서는 제외했습니다.
