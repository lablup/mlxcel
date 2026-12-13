# PR #3949: 결정적 decode SDPA에서 KV 행을 한 번만 읽기

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점 기준 open; Refs #3928이며, 수용 기준 1을 충족하지 못해 이슈는 열린 상태로 유지: Qwen3-4B 3K 키에서 기본값보다 1.8퍼센트 느림; 기본값은 바꾸지 않음; GB10 sm_121에서만 측정했고 기준 커밋은 `85a9a7f0e`에 변경을 더한 것이며 현재 base `eeeadb5bf`에서 다시 측정하지 않음; Metal 미실행)
**언어**: CUDA C++, C++, Rust (테스트), Python (도구)
**위험도**: 낮음 (새 커널은 upstream pass와 같은 비트를 내므로 어떤 호출자에서도 출력이 바뀌지 않음; KV head당 query head가 2, 4, 8개로 그룹이 딱 나누어지는 `sdpa_vector`의 one-row two-pass 호출자 모두에서 처리량이 바뀌며, kill switch는 `MLXCEL_SDPA_VECTOR_GQA=0`)

## 요약

`MLXCEL_SDPA_DETERMINISTIC=1`은 one-row decode SDPA를 cuDNN의 stream-K 엔진에서 MLX의 `sdpa_vector`로 옮겨 CUDA temperature-0 decode를 재현 가능하게 만든다. 키가 1024개를 넘으면 이 경로는 two-pass 커널을 쓰는데, 첫 pass가 query head마다 block set 하나를 띄우기 때문에 KV head당 query head가 4개인 모델은 모든 key/value 행을 네 번 읽는다. null arm을 둔 decode 루프 측정에서 이 스위치는 Qwen3-4B와 Llama-3.2-1B의 7K~16K 키 구간에서 기본값보다 3~9퍼센트 느렸다. 이 PR은 CUDA SDPA overlay에 `kernel_sdpav_2pass_1_gqa`를 추가한다. KV head마다 block set 하나가 한 번 읽은 데이터로 query 그룹 전체를 처리하고, key 행 4개를 미리 요청하며, head별 연산 순서는 그대로이므로 출력은 upstream pass와 비트 단위로 같다. GB10에서 5라운드 interleaved 측정 결과 스위치는 12개 셀 중 10개에서 null arm 범위 안에 들어왔다. Qwen3-4B 3K 키는 여전히 1.8퍼센트 느리고(null arm -0.2), 그래서 기본값은 바꾸지 않았으며 `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`의 권고는 스위치를 opt-in으로 유지하는 것이다. 이 PR은 cuDNN 측정 보조 변수 두 개, 환경 변수 A/B 드라이버, ignore된 op 수준 벤치도 추가하고, stream-K를 끈 cuDNN 엔진 중 긴 컨텍스트에서 경쟁력 있는 것이 없다는 사실을 기록한다.

---

## 1. 문제 정의

### 1.1 배경
CUDA에서 one-row decode SDPA는 KV 캐시가 256 위치에 도달하면 cuDNN으로 간다(`src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cpp`의 `use_cudnn_for_decoding`). GB10에서 decode graph에 대해 heuristics가 처음 고르는 엔진은 stream-K 엔진(`_k38=1`)이고, 이 엔진은 warp 사이의 softmax 축약을 순서 없이 하므로 temperature-0 출력이 실행마다 달라진다(#3898에서 Mellum 응답이 10번 중 7가지). #2128은 `MLXCEL_SDPA_DETERMINISTIC=1`을 추가해 이 decode를 `sdpa_vector`(32개 key block에 대한 고정 순서 분할)로 보내고 나머지 forward cuDNN graph에서는 stream-K 엔진을 막았다. 처리량 비용 때문에 메인테이너는 이를 opt-in으로 두었고, #3928은 그 비용 없이 결정적인 경로와 기본값에 대한 결정을 요구했다.

### 1.2 기존 문제점
- **KV 반복 읽기**: `kernel_sdpav_2pass_1`은 query head마다 block set을 띄우고 K와 V를 `head_idx / gqa_factor`에서 읽는다. grouped-query attention에서는 각 KV 행을 `gqa_factor`번 읽는다. one-row decode에서는 key 축이 일의 전부이므로 긴 컨텍스트에서는 캐시 읽기가 곧 비용이다.
- **측정된 스위치 비용**: 이 PR의 첫 5라운드 시리즈(read-ahead 이전 빌드, 데이터의 `before-read-ahead`)에서 upstream pass를 쓰는 스위치는 Qwen3-4B 7K와 16K 키에서 -2.0, -6.4퍼센트, Llama-3.2-1B에서 -4.5, -8.9퍼센트였고 모두 좁은 null arm 바깥이었다. Qwen3-1.7B(KV head당 query head 2개)에서는 느린 적이 없었다.
- **기존 수치는 다른 것을 쟀음**: `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md`의 표는 MLX pin `5a48f9cc` 이전 것이고 prefill을 포함한 전체 생성 시간을 쟀다.
- **cuDNN 대안의 엔진별 검토 불가**: stream-K를 끈 cuDNN 엔진을 다시 빌드하지 않고 하나씩 고르거나 시간을 잴 방법이 없었다.

### 1.3 위험성
| 위험 | 영향 | 가능성 |
|------|------|--------|
| 어떤 shape에서 grouped pass가 출력 비트를 바꿈 | 높음 (스위치만이 아니라 모든 one-row two-pass 호출자에 영향) | 낮음: 그룹 크기 2, 4, 8, head_dim 64/96/128, 시퀀스 1개와 2개, sinks 유무에 대해 per-head 커널과의 비트 일치를 테스트로 확인하고, end-to-end 모든 셀에서 두 스위치 arm이 같은 텍스트를 출력함 |
| 기본 경로에서 two-pass vector 커널을 쓰는 호출자의 처리량 저하 | 낮음 | 낮음: 측정한 모든 셀에서 grouped pass가 upstream pass보다 빠르거나 같음; kill switch 있음 |
| "noise 안"을 "기본값을 바꿔도 된다"로 오해 | 중간 | 중간: 기록에 해소된 격차 하나와 측정하지 않은 그룹 8 shape를 명시함 |
| 측정 보조 변수를 배포 모드로 사용 | 낮음 | 낮음: 측정 arm으로 문서화했고 스위치가 켜져 있을 때만 동작함 |

---

## 2. 기술적 검토 사항

### 2.1 시간이 어디에 쓰였나
`nsys`, `MLX_USE_CUDA_GRAPHS=0` (nsys는 graph로 캡처된 커널을 귀속하지 못하고 cuDNN decode 엔진을 아예 나열하지 않음), 15.3K~15.9K 토큰 프롬프트, 60 토큰 생성, 행마다 1회 실행:

| 모델 | 첫 pass | 호출당 평균 |
|------|---------|-------------|
| Llama-3.2-1B (32/8, head_dim 64) | upstream `kernel_sdpav_2pass_1` | 196.9 us |
| Llama-3.2-1B | grouped, read-ahead 없음 | 170.4 us (두 번째 세션 172.7 us) |
| Llama-3.2-1B | grouped, 4행 read-ahead | 154.7 us |
| Qwen3-4B (32/8, head_dim 128) | upstream | 332.3 us |
| Qwen3-4B | grouped, read-ahead 없음 | 295.3 us (두 번째 세션 296.8 us) |
| Qwen3-4B | grouped, 4행 read-ahead | 301.1 us |

두 번째 pass는 호출당 2~3 us다. 15.5K 키에서 decode 한 스텝은 레이어당 K와 V를 Llama-3.2-1B에서 32 MB, Qwen3-4B에서 65 MB 읽으므로, grouped pass는 GB10 명목 대역폭 273 GB/s 중 약 205 GB/s(Llama, read-ahead 포함)와 220 GB/s(Qwen3-4B)를 쓴다. 경로가 캐시 읽기에 묶여 있다는 사실이 세 가지를 설명한다. 읽기 횟수로 보면 4배여야 할 이득이 11~14퍼센트에 그친다(upstream pass의 반복 읽기는 대부분 캐시에 맞음). read-ahead는 head_dim 64(행이 128바이트라 warp가 읽기 사이에 보내는 시간이 김)에서 효과가 있고 head_dim 128에서는 없다. 그리고 어떤 커널로도 더 얻을 여지가 적다.

### 2.2 end-to-end decode (final 시리즈)
`mlxcel generate --profile --temp 0 --no-chat-template -n 200`, decode 루프 속도, 실행마다 새 프로세스, 5라운드. 라운드마다 모든 arm을 한 번씩, 그리고 기본값을 한 번 더(null arm) 돌리며 순서는 라운드마다 회전하고, 한 라운드의 12개 셀은 `gpu-lock` 한 번 안에서 돌았다. 셀은 라운드별 paired delta 5개의 중앙값(퍼센트)과 범위다:

| 모델 | 키 | null arm | 스위치, upstream pass | 스위치, grouped pass | grouped 대 upstream |
|------|----|----------|-----------------------|----------------------|---------------------|
| Qwen3-1.7B | 262 to 462 | +0.2 (-2.6 to +0.6) | +1.0 (-2.8 to +1.5) | +0.9 (-6.7 to +1.7) | -0.5 (-4.0 to +0.4) |
| Qwen3-1.7B | 3090 to 3290 | -0.7 (-1.4 to +0.2) | +0.9 (-1.2 to +5.4) | +0.5 (-1.4 to +1.5) | -0.2 (-6.5 to +1.8) |
| Qwen3-1.7B | 7794 to 7994 | -0.3 (-0.9 to +0.8) | +1.3 (-0.1 to +5.4) | +0.9 (-2.2 to +5.0) | -0.4 (-3.4 to +2.4) |
| Qwen3-1.7B | 15877 to 16077 | +0.0 (-0.6 to +2.3) | -0.3 (-0.6 to +2.8) | +0.4 (-1.2 to +2.4) | -0.4 (-0.6 to +1.8) |
| Qwen3-4B | 262 to 462 | -0.1 (-0.5 to +10.1) | +0.4 (-4.4 to +11.7) | -0.0 (-4.8 to +10.4) | -0.4 (-5.2 to +2.9) |
| Qwen3-4B | 3090 to 3290 | -0.2 (-1.6 to +0.6) | -2.0 (-3.1 to -0.2) | -1.8 (-3.0 to -1.7) | +0.1 (-1.5 to +0.6) |
| Qwen3-4B | 7794 to 7994 | -0.2 (-0.9 to +4.9) | -3.1 (-3.5 to +1.7) | -1.7 (-3.0 to +5.3) | +1.9 (+0.2 to +3.6) |
| Qwen3-4B | 15877 to 16077 | -1.1 (-6.8 to +2.5) | -6.0 (-10.1 to -5.2) | -1.1 (-6.6 to +2.3) | +6.2 (-0.2 to +10.0) |
| Llama-3.2-1B | 251 to 451 | -0.6 (-13.4 to +0.9) | +4.5 (+0.6 to +13.5) | +4.2 (+2.0 to +9.7) | -0.0 (-3.4 to +1.4) |
| Llama-3.2-1B | 3041 to 3241 | -0.1 (-5.4 to +7.7) | +0.6 (-1.9 to +10.7) | +3.6 (+2.4 to +22.5) | +3.0 (+2.0 to +19.6) |
| Llama-3.2-1B | 7548 to 7748 | -0.5 (-4.1 to +0.3) | -4.9 (-7.7 to -0.6) | +0.7 (-11.7 to +2.3) | +5.7 (-4.3 to +7.0) |
| Llama-3.2-1B | 15333 to 15533 | -0.3 (-2.5 to +8.2) | -9.4 (-9.8 to -4.8) | -0.7 (-1.2 to +6.8) | +9.6 (+7.9 to +12.2) |

읽는 법:
- grouped pass는 12개 셀 중 10개에서 null arm 범위와 겹치고, 중앙값이 기본값보다 1.8퍼센트 넘게 느린 셀은 없다.
- Qwen3-4B 3K 키는 느리고 해소된 셀이다: null arm -0.2 (-1.6 to +0.6)에 대해 -1.8 (-3.0 to -1.7). upstream pass도 거기서 -2.0이므로 이 격차는 첫 pass 커널 시간이 아니다. 기록의 가설은 vector 경로의 고정 비용(cuDNN graph 하나에 대해 커널 launch 두 번과 임시 버퍼 세 개)이고, 분리 측정하지는 않았다.
- Llama-3.2-1B 수백 키에서는 어느 pass든 빠르다(grouped +4.2, upstream +4.5). 1024 키 미만에서 `sdpa_vector_fallback`은 one-pass 커널을 쓰므로 이 PR의 이득이 아니다.
- 이 시리즈에서 null arm에 대해 해소된 upstream pass 손실은 Llama 16K(-9.4) 하나뿐이고, 나머지 셋(-3.1, -6.0, -4.9)은 이번 실행의 넓은 null 범위와 겹친다. null arm이 더 좁았던 before-read-ahead 시리즈에서는 넷 모두 해소된다(1.2 참고). 두 시리즈는 서로 다른 빌드에서 돌았으므로 서로 빼서 비교하면 안 된다.
- 직접 짝지으면 grouped pass는 upstream pass 대비 Llama-3.2-1B 16K 키에서 +9.6 (+7.9 to +12.2), Qwen3-4B에서 +6.2 (-0.2 to +10.0)이고 후자의 범위는 0에 닿는다. Qwen3-1.7B에서는 둘이 같다.
- lock을 잡지 않은 사이에 호스트가 다른 작업을 빌드하고 있었으므로(null 범위가 -13.4 to +0.9인 셀도 있음) 각 셀은 자기 null arm과 함께 읽어야 한다.

### 2.3 stream-K를 끈 cuDNN 엔진
`MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1`, `MLXCEL_SDPA_PLAN_SKIP=N`, `MLXCEL_SDPA_PLAN_DEBUG=1`로 2826과 15653 키의 decode graph를 보면:

| Shape (query heads / KV heads / head_dim) | heuristics 순서의 후보 |
|-------------------------------------------|------------------------|
| 16/8/128, 32/4/128 | stream-K `eng8_k40=0_k41=2_k24=2_k38=1_k27=0`, 그다음 stream-K-off 엔진 하나 |
| 32/8/64 | 같은 stream-K 엔진이 먼저, 그다음 stream-K-off 엔진 셋 |

op 수준 호출당 시간(`tests/cuda_sdpa_decode_bench.rs`, cold 캐시 16개, arm당 프로세스 2개에서 7개 배치 중 최솟값): 15653 키에서 vector 경로보다 빠른 stream-K-off 엔진은 없었고, 각각 stream-K 엔진 시간의 1.0~2.4배였다. 2826 키에서는 차이가 벤치 노이즈 안이었으나 32/4/128(Mellum의 shape)만은 예외로, stream-K-off 엔진 하나가 vector 경로보다 빨랐다(100 대 148 us). 이 셀은 end-to-end로 후속 측정하지 않았다. 따라서 shape별 엔진 선택은 비용이 있던 긴 컨텍스트에서 고를 것이 없다.

부수 발견: head_dim 64 decode graph도 stream-K 엔진으로 시작하며, 이를 측정한 각 프로세스에서 2826 키 호출 하나를 300번 반복했을 때 출력이 2가지였다. 이는 #2174가 원인 없이 기록한 Llama-3.2-1B 변동의 후보 원인이다. `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md`에 기록했다.

### 2.4 재현성
arm마다 새 `mlxcel generate --temp 0` 프로세스 5개, 생성 텍스트의 SHA-256 비교:

| 픽스처 | 키 | 스위치 켬 | 기본값 |
|--------|----|-----------|--------|
| Llama-3.2-1B 4-bit, #2174 프롬프트, 800 토큰 | 67 to 867 | 출력 1가지 (`MLX_USE_CUDA_GRAPHS=0`에서도) | 3가지 (graph 끔도 3가지) |
| Llama-3.2-1B 4-bit, 3K 토큰 raw 프롬프트 | 3041 to 3441 | 1가지 (graph 끔도) | 1가지 |
| Qwen3-1.7B 4-bit, 3K 토큰 raw 프롬프트 | 3090 to 3490 | 1가지 | 2가지 |
| Qwen3-4B 4-bit, 3K 토큰 raw 프롬프트 | 3090 to 3490 | 1가지 | 3가지 |
| Mellum2.1-12B-A2.5B-Thinking-MTP bf16, 2505 토큰 chat 프롬프트, reasoning 표시 600 토큰 | 2505 to 3105 | 1가지 | 4가지 |

한계: 5회 실행은 제한된 관찰이지 증명이 아니다. Mellum 프롬프트는 기록되지 않은 #3898의 2,336 토큰 프롬프트를 대신한 것이다. #2174 픽스처는 1024 키 아래에 머물러 grouped pass가 아니라 one-pass 커널을 탄다. Llama-3.2-1B 3K에서는 기본값이 변하지 않았으므로 그 행은 기본값에 대해 아무것도 말하지 않는다. A/B 라운드는 셀마다 스위치 프로세스 10개(첫 pass마다 5개)를 더하며 12개 셀 모두 출력 1가지였고, 기본값과 null 반복은 10개 프로세스에서 최대 7가지를 냈다.

### 2.5 호환성과 범위
- **grouped pass를 타는 경우**: `sdpa_vector_2pass_fallback`에서 `qL == 1`, `kL > 1024`, query head 수가 정확히 `kv_heads * gqa_factor`, head_dim이 64, 96, 128 중 하나, 그룹 크기가 2, 4, 8 중 하나이고 `MLXCEL_SDPA_VECTOR_GQA`가 `0`이 아닐 때. 스위치만이 아니라 two-pass vector 커널의 모든 호출자가 해당한다. 기본 경로에서도 1024 키를 넘는 one-row 호출 중 K와 V가 평가된 캐시 버퍼 slice가 아니면 `use_cudnn_for_decoding`이 거절하므로 이 pass를 탄다(array mask가 있는 호출은 `supports_sdpa_vector`가 제외하므로 vector 커널에 오지 않음). 출력 비트는 upstream pass와 같으므로 이들에게는 처리량만 바뀐다.
- **영향 없음**: query 행 2개와 3개(causal 변형이 있는 per-head pass), head_dim 256/288(dispatch 변경 없음; thread당 상태에 그룹 크기를 곱하면 레지스터에 잘 맞지 않음), 다른 그룹 크기, 1024 키 미만의 one-pass 커널, Metal, mlxcel 자체 paged-attention 커널을 쓰는 서버의 pool 기반 paged decode.
- **측정 보조 변수**: `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1`과 `MLXCEL_SDPA_PLAN_SKIP=N`은 `MLXCEL_SDPA_DETERMINISTIC=1`일 때만 동작한다. 모든 후보를 막는 skip 값은 일회성 stream-K 경고와 함께 기본 선택으로 돌아가며, 경고는 이제 원인으로 `MLXCEL_SDPA_PLAN_SKIP`을 명시한다. `MLXCEL_SDPA_PLAN_DEBUG=1`은 이제 후보 태그 각각과 graph가 빌드된 태그도 출력한다. 이 확장은 코드에 있고 `MLXCEL_SDPA_PLAN_SKIP` 행에서 설명하며, `MLXCEL_SDPA_PLAN_DEBUG` 행 자체는 바뀌지 않았다.
- **head_dim 96**: 인스턴스화되어 있고 op 수준 비트 일치 및 CPU 기준 테스트(query head 8개, KV head 2개)로 덮이지만 end-to-end로는 측정하지 않았다.
- 새 의존성 없음, API 변경 없음.

### 2.6 코드 품질 관점
- 커널은 `kernel_sdpav_2pass_1`을 복사해 head별 상태를 `[G][v_per_thread]`로 넓히고, 축약을 같은 shared tile로 그룹에 대해 반복한다. 중간 결과의 레이아웃이 같으므로 `kernel_sdpav_2pass_2`를 그대로 공유한다.
- 그룹 커널은 기존 `dispatch_headdim` 안에 더 좁은 head_dim dispatch(`dispatch_gqa_headdim`)를 따로 가지므로 head_dim 256/288은 그룹 변형을 인스턴스화하지 않는다.
- 비트 일치 테스트는 각 KV head를 query head 수만큼 반복해 기준 호출을 만든다. 이렇게 하면 그룹 크기가 1이 되어 교체 대상 커널이 기준이 된다. CPU 기준 테스트는 host에서 f64로 계산하므로 어떤 device 경로와도 반올림을 공유하지 않는다.

---

## 3. 기술적 선택과 그 이유

### 3.1 더 빠른 순서 대신 upstream 합산 순서 유지
**컨텍스트:** 스위치의 존재 이유는 비트 단위 재현성이고, 이 PR은 누구의 출력도 바꾸지 않으면서 grouped pass를 모든 호출자에게 켜고자 한다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| tiled pass (score는 키당 thread 하나, softmax 가중치는 256키 tile마다, value는 키당 warp 하나) | 키당 명령어가 훨씬 적음 | 더 느림: 호출당 225.7 us(Llama), 430.4 us(Qwen3-4B); 한 라운드에서 7K~16K 키 end-to-end로 기본값보다 6~19퍼센트 느림. thread 하나가 key 행 하나를 읽으면 warp load마다 32개 행이 걸리고, 병목은 읽기임 |
| 연속 key 구간을 도는 grouped pass | 주소 계산이 단순 | 합산 순서가 바뀌어 비트 일치를 잃음; 한 end-to-end 라운드에서 이득 없음 |
| **선택: grouped pass, strided key 순서, read-ahead 4** | upstream과 같은 비트이므로 kill switch와 함께 모든 호출자에 켤 수 있음; KV 행을 KV head당 한 번 읽음 | 이득이 메모리 대역폭에 묶임(커널 수준 11~14퍼센트); read-ahead는 head_dim 64에서만 효과 |

**선택 이유:** 비트 일치는 커널 변경을 처리량만의 변경으로 바꾼다. 테스트는 교체 대상 커널과의 정확한 동일성을 단언할 수 있고, end-to-end 실행은 arm 사이 출력 해시를 비교할 수 있으며, 기존 스위치 사용자는 이전과 같은 출력을 본다.

### 3.2 shape별 cuDNN 엔진 선택을 하지 않음
**컨텍스트:** #3928은 shape별로 고른 결정적 cuDNN 엔진을 후보로 들었다.

**선택 이유:** head_dim 128에는 stream-K-off 엔진이 정확히 하나, head_dim 64에는 셋이 있고, 비용이 있던 15.6K 키에서 vector 경로를 이긴 것은 없다. 이를 측정한 보조 변수는 환경 변수로 남겨, 이후 cuDNN에서 다시 빌드하지 않고 재확인할 수 있게 했다.

**트레이드오프:** op 수준에서 stream-K-off 엔진이 더 빨랐던 2.8K 키의 32/4/128 shape는 탐색하지 않은 채로 남는다.

### 3.3 기본값을 바꾸지 않음
**컨텍스트:** 메인테이너의 기준은 "나열한 모든 컨텍스트 길이에서 null arm noise 안"이었다.

**선택 이유:** Qwen3-4B 3K 키가 이를 충족하지 못한다(-1.8 해소). KV head당 query head 8개(Mellum)는 null arm을 둔 end-to-end A/B가 없다. 재현성 실행에서는 2.5K 키에서 스위치가 1.9퍼센트 느렸고(범위 -4.9 to +5.2, null arm 없음), op 수준 벤치는 그 shape에서 1000 키를 넘으면 vector 경로가 stream-K 엔진보다 느리다고 본다. 또 기본값을 바꾸면 256 키를 넘는 모든 head_dim 64~128 CUDA 모델의 temperature-0 출력이 바뀌므로, `MLXCEL_SDPA_DETERMINISTIC=0`을 kill switch로 두고 릴리스 노트를 갖춘 별도 변경이 맞다.

**트레이드오프:** 기본값은 당분간 비결정적이다. 다만 KV head당 4개 모델의 7K~16K 키에서 스위치 사용자는 더 이상 해소 가능한 비용을 내지 않는다.

### 3.4 환경 arm을 새 프로세스와 null arm으로 측정
**컨텍스트:** MLX는 `MLXCEL_SDPA_DETERMINISTIC`, `MLXCEL_SDPA_VECTOR_GQA`, `MLX_USE_CUDA_GRAPHS`를 처음 사용할 때 static에 고정하므로 arm은 새 프로세스에서만 바꿀 수 있고, GB10의 단일 실행 decode는 노이즈가 크다.

**선택 이유:** `scripts/generate_env_ab_rounds.py`는 라운드마다 각 arm과 첫 arm의 반복을 회전 순서로 `gpu-lock` 아래에서 돌리고, decode 루프 속도와 출력 SHA-256을 기록하므로 같은 실행이 재현성 표본도 된다. null arm 범위 안의 delta는 미해소로 보고한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]  one-row decode, kL > 1024, 스위치 켬
  grid (H_q, 1, B*32)  kernel_sdpav_2pass_1: query head마다 block set,
                       K/V[head/G] 읽기  -> 모든 KV 행을 G번 읽음
  kernel_sdpav_2pass_2

[After]
  use_gqa = qL == 1 && H_q == H_kv*G && D in {64,96,128} && G in {2,4,8}
            && MLXCEL_SDPA_VECTOR_GQA != 0
  grid (H_kv, 1, B*32) kernel_sdpav_2pass_1_gqa<T, D, G>: KV head마다 block set,
                       읽기 한 번에 query head G개, warp당 key 행 4개 in flight
  kernel_sdpav_2pass_2 (변경 없음, 같은 중간 레이아웃)
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cu` | `kernel_sdpav_2pass_1_gqa<T, D, G>`와 `SDPAV_GQA_READ_AHEAD`(4); `MLXCEL_SDPA_VECTOR_GQA` kill switch를 가진 `sdpa_vector_gqa_supported`; `dispatch_gqa_headdim`, `dispatch_gqa_factor`; `sdpa_vector_2pass_fallback`의 라우팅 |
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cpp` | `sdpa_deterministic_keeps_cudnn_decode()`가 `use_cudnn_for_decoding`을 제어; `deselect_stream_k_engines`의 `sdpa_plan_skip()`; 후보와 빌드된 plan의 debug 출력; 주석 갱신 |
| `tests/cuda_sdpa_determinism.rs` | 새 테스트 4개(총 7개): 그룹 크기 4와 8의 2000회 반복성; 그룹 크기 1~8, head_dim 64/96/128, 시퀀스 1개와 2개, 300/1025/1100/4001 키에서 vector 커널 대 f64 CPU 기준; sinks 유무에 따른 grouped pass와 per-head pass의 비트 일치 |
| `tests/cuda_sdpa_decode_bench.rs` (신규, ignore) | decode 호출의 호출당 시간과 출력 해시, 프로세스당 arm 하나 |
| `scripts/generate_env_ab_rounds.py` (신규) | arm별 환경과 null arm을 둔 interleaved `mlxcel generate` 라운드 |
| `docs/environment-variables.md` | `MLXCEL_SDPA_VECTOR_GQA`, `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE`, `MLXCEL_SDPA_PLAN_SKIP` 행 |
| `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md` | 재측정 절 |
| `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`와 데이터 디렉터리 | 기록, 원본 CSV, 후보 태그 |

### 4.3 데이터 모델 변경
없음.

---

## 5. 학습 포인트

### 5.1 비트 일치는 커널 교체를 모든 곳에 켜도 안전하게 만든다
**개념:** 원래 커널의 부동소수점 연산 순서를 그대로 지키는 대체 커널은 관찰상 동일하므로, 정확성을 완전 일치로 단언할 수 있다.

**이 PR에서의 적용:** grouped pass는 key 분할(warp 8개짜리 block 32개, 256번째 키마다 같은 warp), running max와 rescale, warp partial의 고정 순서 축약을 유지한다. K와 V를 한 번 읽고 그룹에 대해 반복해도 head별 합의 순서는 바뀌지 않는다. 테스트는 KV head를 확장해 옛 커널을 기준으로 삼고, end-to-end arm은 텍스트 해시를 비교한다.

### 5.2 대역폭에 묶인 커널은 읽기 횟수에 비례해 빨라지지 않는다
**개념:** 중복 읽기를 없애는 효과는 그 읽기가 캐시를 놓친 만큼만 나타난다.

**이 PR에서의 적용:** 명목 읽기를 4분의 1로 줄였지만 이득은 11~14퍼센트였다. 반복 읽기는 대부분 L2에 맞았고, 커널은 이미 273 중 190~220 GB/s를 쓰고 있었다. read-ahead(warp당 in-flight load 증가)는 행이 좁은 head_dim 64에서만 효과가 있었다.

### 5.3 null arm은 측정의 일부다
**개념:** 공유되는 launch-bound 호스트에서는 같은 바이너리와 환경도 실행마다 몇 퍼센트씩 다르다. delta는 그 범위가 null arm 범위를 벗어날 때만 해소된 것이다.

**이 PR에서의 적용:** 커 보이던 upstream pass 손실 몇 개(-3.1, -6.0, -4.9)는 final 시리즈의 null 범위가 넓어서 미해소이고, null arm이 더 좁았던 이전 시리즈에서는 해소된다. 이 보고서는 두 시리즈를 분리해 다룬다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| Stream-K | 축약 축을 CTA들에 나누고 partial을 순서 없이 합치는 cuDNN 작업 분해 | 비결정성의 원인 |
| `sdpa_vector` two-pass | key 축을 32 block으로 나누고 pass 2가 partial을 고정 순서로 축약; 1024 키 초과에서 사용 | 이 PR이 빠르게 만든 결정적 경로 |
| GQA factor | KV head당 query head 수 | Qwen3-1.7B 2, Qwen3-4B와 Llama-3.2-1B 4, Mellum 8 |
| Null arm | 라운드마다 기준 arm을 한 번 더 돌린 것 | 모든 delta의 노이즈 하한 |
| `MLXCEL_SDPA_VECTOR_GQA` | grouped pass의 kill switch, 기본 켬 | 다시 빌드하지 않고 upstream pass로 복귀 |

### 관련 PR/이슈
- Issue #3928: 이 작업 (열린 상태 유지).
- Issue #2128: `MLXCEL_SDPA_DETERMINISTIC` 도입.
- Issue #3898: Mellum temperature-0 응답이 실행마다 달라짐.
- Issue #2174: 원인이 기록되지 않은 Llama-3.2-1B 변동; head_dim 64 stream-K 엔진이 이제 후보 원인.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|----|
| 변경 파일 | 16 |
| 추가 라인 | +2226 |
| 삭제 라인 | -9 |
| 추가 테스트 | `tests/cuda_sdpa_determinism.rs`에 4개, 그리고 ignore된 벤치 `tests/cuda_sdpa_decode_bench.rs` |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 성능 | 1 | two-pass vector decode 커널의 read-ahead를 갖춘 grouped-query 첫 pass |
| 진단 | 3 | `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE`, `MLXCEL_SDPA_PLAN_SKIP`, 확장된 `MLXCEL_SDPA_PLAN_DEBUG` 출력 |
| 테스트와 도구 | 3 | 결정성/기준 테스트 4개, op 수준 벤치, A/B 라운드 드라이버 |
| 문서 | 3 | 환경 변수, upstream 노트, 데이터를 포함한 벤치마크 기록 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `448991500` | perf | read each KV row once in the deterministic decode SDPA |

---

## 8. 후속 조치

### 완료 필요 (#3928)
- [ ] Qwen3-4B 3K 키 격차를 없애거나 설명: 조용한 호스트에서 1K~4K 키에 대해 null arm을 둔 decode 루프 A/B. 비용이 두 번째 커널 launch와 임시 버퍼라면 중간 결과를 할당 하나로 합치거나 grouped 커널의 one-pass 임계값을 올린다.
- [ ] KV head당 query head 8개 모델(Mellum)을 3K~16K 키에서 null arm과 함께 end-to-end로 측정.
- [ ] 둘 다 null 범위 안이면 별도 변경으로 기본값을 바꾼다(`sdpa_deterministic()`). kill switch는 `MLXCEL_SDPA_DETERMINISTIC=0`, temperature-0 출력 변화에 대한 릴리스 노트를 함께 둔다.

### 이 PR에서 검증하지 않은 것
- 정확한 #3898 Mellum 프롬프트(기록 없음); 같은 길이의 프롬프트를 사용.
- interleaved end-to-end 실행에서의 read-ahead(프로파일 근거만 있음, 빌드당 1회).
- 시퀀스 2개의 end-to-end(op 수준 테스트만).
- #2174 픽스처에서의 grouped pass(1024 키 아래에 머묾).
- Metal, lib 스위트, head_dim 256 모델(dispatch 변경 없음), head_dim 96 end-to-end.
- op 수준에서 stream-K-off cuDNN 엔진이 더 빨랐던 2.8K 키의 32/4/128 shape. `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE` 행과 `.cpp` 주석은 그 경로가 "측정한 모든 곳에서" 느렸다고 쓰는데, 이 셀과 맞지 않으므로 긴 컨텍스트로 범위를 좁혀 쓰는 편이 정확하다.

### 모니터링 필요
- two-pass vector 커널에 도달하는 기본 경로 호출자의 처리량; 저하가 의심되면 `MLXCEL_SDPA_VECTOR_GQA=0`으로 grouped pass를 분리할 수 있다.

---

## 부록

### A. 테스트 결과
- PR 본문 기준, GB10에서 `--test-threads=1`: `tests/cuda_sdpa_determinism.rs` 7개 통과, `MLXCEL_SDPA_VECTOR_GQA=0`에서도 7개 통과. `MLXCEL_SDPA_DETERMINISTIC=0`에서는 Qwen3-1.7B shape 반복성 테스트 두 개가 예상대로 실패한다(변하는 것은 기본 경로).
- 스위치를 켠 상태에서 픽스처마다 새 프로세스 5개가 다섯 픽스처 모두에서 출력 1가지를 냈다(2.4의 표).
- A/B 12개 셀과 5라운드 모두에서 grouped pass와 upstream pass가 float16과 bfloat16 체크포인트에서 같은 텍스트를 출력했다.
- 두 테스트 타깃에 대한 Clippy `-D warnings`, `cargo fmt --check`, `scripts/ci` 검사 세 개, 벤치마크 데이터 검사 두 개 통과.
- Orchestrator gate: passed on 448991500 code (base eeeadb5bf; GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` (lib and tests) clean; `cuda_sdpa_determinism` 7 passed with the grouped pass and 7 passed with `MLXCEL_SDPA_VECTOR_GQA=0`; lib filters sdpa 5, attention_mask 11, mellum 34, qwen3:: 13 passed, 0 failed, 6 ignored; contract checks (incl. kernel dtype-key, port-dispatch, NVRTC headers, benchmark raw-log and CSV schema) and `cargo fmt --check` green

### B. 성능 벤치마크
설정: mlxcel `85a9a7f0e`에 변경을 더함, `--profile test-fast --features cuda`, MLX pin `5a48f9cc`, NVIDIA GB10 (sm_121, `MLX_CUDA_ARCHITECTURES=121`), kernel 7.0.0-1019-nvidia, driver 580.178.04, CUDA 13.0, cuDNN 9.27.0, 공유 호스트, 모든 GPU 실행은 `gpu-lock` 아래. 전체 표는 2절과 기록에 있다.

### C. 참고 자료
- `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`와 `docs/benchmark_results/data/cuda-sdpa-deterministic-decode-gb10-2026-12-13/`
- `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md`
- `docs/environment-variables.md` (`MLXCEL_SDPA_DETERMINISTIC`, `MLXCEL_SDPA_VECTOR_GQA`, `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE`, `MLXCEL_SDPA_PLAN_SKIP`)
- Issue #3928과 #3949의 PR 본문
