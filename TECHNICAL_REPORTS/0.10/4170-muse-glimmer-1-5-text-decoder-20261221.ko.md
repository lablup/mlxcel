# 기술 보고서: PR #4170 - Muse Glimmer 1.5 텍스트 디코더

**작성일**: 2026-12-21
**상태**: 완료 (#4129 해결, 에픽 #4136의 일부)
**언어**: Rust, Markdown
**위험도**: 중간 (1.5용 로드 경로와 수치 연산이 새로 생긴다. Glimmer 1.0은 새 분기를 하나도 타지 않으며, 출력이 바이트 단위로 같은 것을 확인했다)

## 요약

`meta-models/Muse-Glimmer-1.5-30B-INT4`를 이제 패킹된 INT4 배포 파일에서 바로 로드하고, ExecuTorch 레퍼런스와 같은 수치 연산으로 디코딩한다. 교사 강제 256개 위치에서 레퍼런스의 eager 디코더와 비교했다. 레퍼런스의 1·2위 차이가 2 이상인 위치에서는 1위 토큰이 모두 같았고, 레퍼런스가 고른 토큰의 logit 차이는 중앙값 0.149였다. Glimmer 1.0 출력은 main과 바이트 단위로 같다. M3 Ultra에서 디코딩 속도는 약 24 tok/s로, 1.0 4비트의 37 tok/s보다 느리다.

## 1. 문제

Glimmer 1.5는 양자화 인식 학습(QAT)으로 만든 INT4 가중치로 배포된다. 여기에 INT8 activation fake quant, FP32 norm·SwiGLU 연산, 글로벌 레이어 K/V의 4비트 왕복 변환이 함께 들어간다. mlx-vlm이 BF16에서 변환한 체크포인트를 그렇게 하듯 1.0으로 로드하면 이것들이 모두 빠져서, 학습된 모델과 결과가 어긋난다.

## 2. 기술적 결정

- **판별.** `quantization_config.quant_method`가 `fractional_q4`이고 `qat_quantization_spec.json`이 있으면 1.5로 본다. 확인 방식은 레퍼런스 변환기와 같다. 텍스트 전용 `MuseGlimmer` 타입으로 판별하며, 비전 인코더(#4130)가 들어오기 전까지 VLM 로더는 1.5를 이름을 밝혀 거부한다.
- **직접 로드.** 패킹된 uint8 코드를 uint32로 보면 MLX의 affine 4비트 배치와 같다. 256폭 FP16 scale·offset 하나를 FP32 scale과 `bias = offset * scale`을 가진 128폭 그룹 두 개로 바꾼다. 그래서 가중치가 학습된 값으로 비트 단위까지 똑같이 역양자화된다. 별도 변환 단계는 없다.
- **수치 연산**(`MuseNumerics`): 토큰별 INT8 activation fake quant와 BF16 투영 출력, FP32 norm 게인 `bf16(bf16(w) + 1)`(반올림 한 번), FP32 SwiGLU(반올림 한 번), RoPE 전 query 스케일, FP32 softcap을 거친 BF16 logits. residual 스트림은 레퍼런스처럼 기본 BF16이다.
- **글로벌 레이어 K/V.** `fractional_q4_qdq`(그룹 32)는 글로벌 레이어 13개에서만 돈다. attention 경로에서 부르는 일반 함수라서, #4134가 실제 4비트 저장으로 바꿔 끼울 수 있다. K는 레퍼런스의 interleave된 Q/K 행 배치에 맞춰 rotary 절반 단위로 차원을 묶는다.
- **드래프터.** 1.5 assistant는 DFlash2 드래프터다. 서버 시작 시 Glimmer에 DFlash2 드래프터를 주면 이름을 밝혀 거부하고 #4133을 안내한다. v1 assistant 경로에는 이 드래프터가 들어가지 않는다.
- **reasoning_effort xhigh**는 기존 kwargs 경로로 1.5 채팅 템플릿에 전달된다. 고정한 템플릿 픽스처로 확인한다.

## 3. 리뷰 결과

- **정확성, HIGH, 수정함.** 글로벌 레이어 K 왕복 변환이 레퍼런스의 interleave 배치와 다른 순서로 차원을 묶고 있었다.
- **정확성, MEDIUM, 수정함.** `residual_fp32`를 켜면 이제 임베딩을 먼저 BF16으로 반올림한다. 레퍼런스와 같은 동작이다.
- **보안, HIGH, 수정함.** QAT 명세의 K/V 그룹 크기가 홀수면 첫 순전파에서 프로세스가 종료됐다. 이제 로드 단계에서 거부한다. 폭이 0인 패킹 코드와 0차원 norm 가중치도 거부한다.

## 4. 검증 (M3 Ultra, Metal)

- 레퍼런스: ExecuTorch 3c0b0e2a0c eager 디코더를 배포 가중치로 CPU torch에서 돌렸다. 1·2위 차이가 분명한 80개 위치 중 1위가 다른 곳은 0개다. 전체 256개 중에서는 17개가 달랐는데, 모두 레퍼런스의 1·2위 차이가 1.011 이내였다. perplexity는 레퍼런스 8.13, mlxcel 8.52. 같은 빌드의 prefill 경로와 decode 경로끼리도 비슷한 정도로 차이 나므로, 이 차이는 반올림 오차 수준이다.
- greedy 16토큰: 프롬프트 3개 중 2개가 레퍼런스와 같다. 나머지 하나는 레퍼런스의 1·2위 차이가 0.058인 토큰에서 갈라진다.
- Glimmer 1.0: 교사 강제 logit 추적(256개 위치, top-8과 NLL)이 main과 브랜치에서 바이트 단위로 같고, greedy CLI 출력도 같다.
- 테스트: `muse_glimmer` 142개, `detection` 322개, `batched_decode_coverage_tests` 14개, `mlx_test_guard_coverage` 6개, `check_used_by.py`, fmt, clippy `-D warnings`. #4171이 들어온 main을 병합한 뒤 머지 전에 다시 돌렸다.

## 5. 알려진 한계

- BF16 가중치에서 만든 1.5 변환본(예: QAT 명세 없는 affine 그룹 64 MLX 변환본)에는 1.5 표지가 없어서 1.0 수치 연산으로 로드된다.
- fake quant와 FP32 연산을 위한 elementwise 커널 실행이 늘어서 1.0보다 디코딩이 느리다. 이를 융합하는 것은 후속 작업이다.
- NVFP4는 범위 밖이다(레퍼런스가 CUDA용으로만 내보낸다). CUDA와 Linux는 돌리지 않았다.
