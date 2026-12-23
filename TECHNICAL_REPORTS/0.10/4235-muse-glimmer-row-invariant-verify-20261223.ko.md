# 기술 보고서: PR #4235 - Muse Glimmer 드래프터의 정확한 검증 행을 싸게

**작성일**: 2026-12-23
**상태**: 완료 (#4185 종료, 에픽 #4136의 일부)
**언어**: Rust, C++ (Metal overlay), Metal, Markdown
**위험도**: 중간 (Glimmer 1.0 추측 forward에 새 행 불변 양자화 곱 적용, 드래프터의 greedy 텍스트가 드래프터 없는 서버가 아니라 armed 타깃의 일반 디코딩과 같아짐, 새 튜닝 노브)

## 요약

#4172로 Metal에서 Glimmer 검증이 정확해진 뒤, 검증 행 하나가 28 ms 단계에 약 7 ms를 더해 드래프터가 B = 1과 B = 4에서 일반 디코딩보다 느렸다. 원인은 attention이 아니라 양자화 곱이었다. MLX의 1행 `qmv`는 행마다 가중치를 다시 읽는다. 이제 Glimmer 1.0의 추측 forward는 `qmv_mma`의 8행 MMA 타일로 만든 행 불변 곱을 쓴다. 최대 16행까지 가중치를 한 번 읽고, 각 행은 1행 곱과 같은 비트를 낸다. 같은 길이 프롬프트에서 서버는 B = 1, 2, 4에서 일반 디코딩의 1.20배, 1.42배, 1.44배가 되었고 시작 warm은 318 s에서 187 s로 줄었다. `MLXCEL_GLIMMER_ROW_INVARIANT`는 드래프터가 어떤 텍스트와 일치할지 정하며, 매뉴얼 절로 문서화하고 오토튜닝 노브로 등록했다.

## 1. 문제

정확성을 위해 `qmv_wide`를 끄면 검증 비용이 행 수에 비례해 늘었다(1x8 82.2 ms, 4x8 292.1 ms, 일반 27.9 ms). 그래서 드래프터가 B = 1(0.93배)과 B = 4(0.83배)에서 졌다.

## 2. 원인

구성 요소별 프로파일에서 attention과 링 재정렬은 작은 비중이었고 곱이 대부분이었다(lm_head 1/2/4행 1.29/2.32/4.38 ms). `qmv`는 행마다 threadgroup 패스를 돌고, 가중치 읽기를 나누는 다행 커널(`qmv_wide`, `qmm`)은 반올림이 다르다.

## 3. 변경

- `RowInvariantQmv`(`mlxcelverse/kernels/row_invariant_qmv.*`, overlay `mlxcel_row_invariant_qmv`, Rust `mlxcel_core::row_invariant`): 가중치만 보고 `qmv_mma`를 고르고, 안 되면 새 `qmv_wide` `nv_1` 인스턴스로 대체, 16행 단위로 나눔. 1~33행에서 1행 곱과 바이트 동일.
- Glimmer 1.0은 드래프터가 정확성 게이트를 요청하면 이를 켠다: 검증 블록, burst의 1행 단계, probe chain. probe chain은 한 번 계산해 너비와 윈도 크기 사이에서 공유한다. Glimmer 1.5의 group-256 FP32 scale 가중치는 #4172 경로를 유지한다.
- `MLXCEL_GLIMMER_ROW_INVARIANT`: 기본(추측 forward만), `always`(일반 디코딩도), `0`(#4172 경로). `docs/speculative-acceptance.md`에 값, 비용, 선택 기준을 담은 절을 추가했고, 튜닝 카탈로그에 등록해(Metal 범위, `muse_glimmer`만, 수치 변경 노브) 드래프터를 붙인 `mlxcel tune --serving --include-numeric`이 고를 수 있게 했다.
- 리뷰 수정: 재사용 버퍼를 읽던 테스트가 캐시를 비우고, CLI가 probe chain을 해제하며, rank 0과 빈 축 입력을 거부하고, 행 수 계산에 overflow 검사를 넣었다.

## 4. 측정 (M3 Ultra, Glimmer 1.0 4비트)

| | B = 1 | B = 2 | B = 4 |
|---|---|---|---|
| 일반 디코딩 | 34.71 | 41.04 | 46.35 |
| 드래프터 이전 | 31.36 | 30.69 | 27.34 |
| 드래프터 이후 | 41.52 | 58.26 | 66.82 |

CLI DFlash2: 너비 4에서 50.6~53.0 tok/s, 너비 8에서 59.0~72.2, 일반 37.6. `always`는 일반 디코딩을 B = 1에서 12~14%, B = 4에서 24% 느리게 한다.

## 5. 검증

정확성 조사는 1.0의 너비 2~16과 1.5 Q4 KV에서 바이트 동일, batched 조사는 2행과 4행에서 동일. 드래프터의 greedy 텍스트는 CLI 4/4, 서버 15/15 행에서 `always` 일반 디코딩과 같다. 합친 트리에서 fmt, workspace clippy(metal), test-guard와 batched-decode coverage, `muse_glimmer`, `row_invariant`, autotune, `tune_serving` 테스트, env 문서·used-by·바이너리 자산 검사를 통과했다.

## 6. 후속

- #4260: 샘플링 B = 1(0.96배)과 길이가 다른 B = 4(1.03배)는 이득이 작다. B = 1 일반 폴백이 느린 1행 행 불변 경로를 타고, batched window는 같은 길이에서만 생기며, batched 루프에는 수락률 기반 너비 정책이 없다.
- Glimmer 1.5는 느린 경로에 남아 있다(FP32 scale, group 256).
