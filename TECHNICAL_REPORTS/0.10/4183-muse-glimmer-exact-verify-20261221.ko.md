# PR #4183 - Metal에서 Muse Glimmer 추측 검증을 정확하게

**날짜**: 2026-12-21
**상태**: 완료 (#4172 종료, 에픽 #4136의 일부)
**언어**: Rust, Markdown
**위험도**: 중간 (Glimmer 검증 attention 경로 변경, Gemma 4의 행 단위 검증 attention을 공용 모듈로 이동, 시작 시 정확성 측정 추가, M3 Ultra에서 Glimmer 드래프터가 기본으로 켜짐)

## 요약

Metal에서 Glimmer의 초안-검증 출력이 이제 `MLXCEL_MTP_ALLOW_INEXACT` 없이도 일반 디코딩과 비트 단위로 같습니다. 블록 대 체인 정확성 검사가 Glimmer 1.0과 Q4 KV를 쓰는 1.5에서 너비 2~16, 2048토큰 슬라이딩 윈도우를 넘는 구간까지 통과합니다. v1 assistant, 배치 윈도우, DFlash2 모두 해당합니다. M3 Ultra에서 검사가 통과하므로 드래프터가 기본으로 켜집니다. 이 기본 동작은 B = 1(0.93배)과 B = 4(0.83배)에서 일반 디코딩보다 느리고, `--parallel 4`에서 시작 시 측정에 318초가 더 걸립니다. 사용자가 이 비용을 감수하고 머지하기로 했고, 속도 개선은 #4185에서 다룹니다.

## 1. 문제

이 PR 이전에는 M3 Ultra에서 너비 3·4와 윈도우를 넘는 구간에서 검사가 실패했습니다. 그래서 #4171의 배치 윈도우와 #4178의 DFlash2는 `MLXCEL_MTP_ALLOW_INEXACT=1`일 때만 동작했습니다.

## 2. 원인

- **GQA-16 융합 attention.** `qmv_wide`를 끈 상태에서 레이어 0의 K·V는 검증 블록과 디코딩 체인에서 바이트 단위로 같았지만, 레이어 출력은 융합 attention에서 달랐고 행 단위 attention에서는 같았습니다. Glimmer의 GQA 배수 16에 검증 행 수를 곱하면 블록이 `sdpa_vector`를 벗어납니다.
- **prefill 전에 고정된 링 커서.** 슬라이딩 캐시가 prompt prefill 전에 준비되기 때문에, 커서는 prompt를 한 행씩 디코딩했다고 가정했습니다. 윈도우보다 긴 prefill 뒤 실제 링의 다음 쓰기 위치는 0번입니다.
- **8행을 넘는 블록은 `qmv`를 벗어남.** M3 Ultra에서 Glimmer 곱셈의 `get_qmv_batch_limit`이 12라서, 16행 블록(너비 4의 4행)은 `qmm`으로 가고 한 행씩 계산한 결과와 달라졌습니다.

## 3. 변경 사항

- `attend_verify_rows`와 보조 함수를 Gemma 4에서 `src/models/speculative_verify_attention.rs`로 옮겼습니다. Gemma 4는 그대로 다시 내보냅니다.
- `forward_speculative`에 `verify` 플래그를 추가했습니다. `fetch_and_attend`는 검증 블록과, 준비된 슬라이딩 캐시 위의 한 행 단계에서 1~32행에 행 단위 attention을 씁니다. `MuseLayerCache::speculative_ring_cursor`와 `RotatingKVCache::reanchor_speculative_ring_after_prefill`로 커서를 바로잡습니다.
- 검증 투영은 최대 8행씩 나눠 실행합니다(`src/models/muse_glimmer_verify_products.rs`). 1.5의 Q4 global 레이어는 #4175의 Q4 attention을 그대로 씁니다.
- 서버는 시작할 때 B = 1 검사와, 2부터 `max_batch_size`까지 모든 윈도우 크기의 배치 검사를 미리 돌립니다(`src/server/batch/dflash_batched_width.rs`). 요청 처리 중에는 저장된 판정만 읽고(`cached_exactness_verdict`), 측정하지 않은 크기는 일반 디코딩으로 돌립니다.
- greedy 초안 한 라운드에 평가를 한 번만 합니다. 유한하지 않은 초안이 나오면 윈도우를 실패시키지 않고 그 윈도우의 남은 초안만 멈춥니다(`DrafterError::NonFiniteDraft`). 윈도우는 그보다 좁은 너비가 모두 통과한 가장 넓은 너비로 돌고, B = 1 루프는 남은 토큰 수 때문에 측정하지 않은 너비로 줄어들면 일반 단계로 진행합니다.

## 4. 측정 (M3 Ultra)

| 서버, 1.0 + v1 assistant, 합산 tok/s | B = 1 | B = 2 | B = 4 |
|---|---|---|---|
| 일반 디코딩 | 36.43 | 42.75 | 46.93 |
| 드래프터, 기본 | 33.84 | 45.64 | 38.89 |

CLI, 256토큰: 1.0은 일반 37.4, DFlash2 너비 4 46.5~47.2, 너비 8(기본) 34.2~40.8입니다. 1.5는 일반 24.5, 너비 4 34.6~36.3, 너비 8 27.7~30.4입니다. 모든 실행에서 텍스트가 일반 디코딩과 같았습니다. 느려지는 원인은 `qmv_wide`를 끄고 `qmv`를 쓰는 데 있고, 검증 행이 하나 늘 때마다 약 6~8 ms가 듭니다. 정확한 검증은 1x2~2x4(행 x 너비)에서 이전 융합 검증과 4% 이내이고, 4x4와 1x16에서는 37~52% 느립니다. 여러 행을 처리하는 `qmv_fast` 커널을 시도했는데, 비트는 일치했지만 빠르지 않아 되돌렸습니다.

## 5. 검증

새 테스트: 윈도우를 넘는 GQA-16 너비 4 합성 검증(이전 검증에서는 실패), 링 재고정, 저장된 판정이 검사를 다시 돌리지 않음, 판정에 따른 너비 선택, 초안 라운드당 평가 1회, 유한하지 않은 초안과 측정하지 않은 너비의 대체 경로. 통과한 테스트: muse_glimmer 187, speculative_exactness 28, dflash 55, speculative_burst 77, scheduler_muse_glimmer 7, scheduler_dflash 4, gemma4_mtp 46, gemma4::verify_attention 6, dflash_batched_width 4, mlxcel-core drafter::dflash 179와 cache:: 758. fmt, clippy 두 종류, `check_used_by.py`, `check_env_var_docs.py`, `mlx_test_guard_coverage`, batched-decode coverage도 통과했습니다. 리뷰어가 높음 등급 1건(링이 한 바퀴 돈 뒤 일반 단계 대체 경로가 부정확)을 고쳤고, 보안 검사에서 높음·치명 등급 문제는 없었습니다. CUDA, Linux, 전체 테스트는 돌리지 않았습니다.

## 6. 후속 작업

- #4185: 정확한 검증을 B = 1·2·4에서 일반 디코딩보다 빠르게 하거나 느린 곳에서는 드래프터를 끄고, 시작 시 측정 시간을 줄입니다.
- DFlash2 기본 너비는 8로 남겼습니다. 정확성을 지킬 때는 너비 4가 더 빠릅니다.
- 행 단위 링 단계가 윈도우 전체를 복사합니다. 유한하지 않은 초안 뒤에도 윈도우가 전체 너비로 검증을 계속합니다. 설정된 깊이가 4보다 작은 Muse assistant는 조용히 일반 단계로 돌아갑니다.
