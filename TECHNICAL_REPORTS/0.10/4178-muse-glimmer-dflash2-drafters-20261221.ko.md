# 기술 보고서: PR #4178 - Muse Glimmer용 DFlash2 드래프터

**작성일**: 2026-12-21
**상태**: 완료 (#4133 해결, 에픽 #4136의 일부)
**언어**: Rust, Markdown
**위험도**: 중간 (Glimmer에 새 드래프터 계열이 붙고, 서버·CLI 경로가 새로 생기며, 시작 시 거부 규칙이 수락 규칙으로 바뀐다. 드래프터는 정확성 검사를 통과하는 경우에만 동작한다)

## 요약

Muse Glimmer 1.0과 1.5가 이제 SafeTensors로 된 `DFlash2DraftModel` 드래프터를 쓴다. z-lab의 1.0 드래프터(bf16), Meta의 1.5 INT4 assistant(`fractional_q4`), MLX affine 변환본을 모두 지원한다. M3 Ultra에서 `MLXCEL_MTP_ALLOW_INEXACT=1`을 켜면 1.0은 76~83 tok/s로 디코딩하고 라운드당 드래프트 토큰을 3.3~3.6개 수락한다. 일반 디코딩은 37 tok/s, v1 assistant는 46~51 tok/s다. 1.5는 42~58 tok/s로, 일반 디코딩 24.5 tok/s보다 빠르다. 다만 이 장비에서는 블록과 체인을 비교하는 정확성 검사가 모든 폭에서 거부되므로, 기본 설정에서는 드래프터가 동작하지 않는다.

## 1. 문제

Meta의 1.5 assistant는 DFlash2 드래프터다(타깃 탭마다 한 행, 비인과 블록). mlxcel이 이미 돌리던 v1 assistant와 구조가 달라서, 1.5에는 투기적 디코딩이 없었고 #4170은 시작 단계에서 이 드래프터를 거부했다.

## 2. 기술적 결정

- **`raon_dflash2` 위에 구현했다.** 별도 구현은 만들지 않았다. `output_multiplier`와 `final_logit_softcapping`은 타깃과 같은 순서(`cap * tanh(x * m / cap)`)로 적용하고, MLX affine `quantization` 블록을 읽어 `DFlash2WeightQuant`를 모든 linear에 전달한다.
- **`fractional_q4` 드래프터**(`src/loading/muse_glimmer_dflash2.rs`)는 #4170의 변환기를 재사용해 1.5 assistant를 affine 그룹 128로 로드한다.
- **타깃 훅.** 두 Glimmer 래퍼 모두 `LanguageModel::feeds_dflash2_layer_outputs()`가 true다. 호환성 검사는 탭 깊이, hidden 크기, 어휘를 확인한다. 드래프터는 학습된 16행 블록을 그대로 돌리고 앞쪽 n-1개 제안을 쓴다. ExecuTorch 레퍼런스와 같은 방식이다. 기본 검증 폭은 측정상 가장 빠른 8이다.
- **B = 1 전용.** DFlash2는 `Drafter::drafts_batched()`가 false라서, #4171의 배치 윈도에 들어가지 않는다.
- **시작 규칙.** main의 일괄 거부를 수락 규칙으로 바꿨다. VLM 경로와 텍스트 전용 경로 모두에서 v1 assistant나 DFlash2 드래프터를 받는다. 거부는 하나만 남겼다. 1.5 타깃에 1.0 v1 assistant를 붙이는 경우다.
- **1.5는 VLM 경로로 돈다**(#4177). 글로벌 레이어 KV는 Q4이고(#4175), 검증·롤백 캐시도 같은 레이어별 KV 표로 만든다.

## 3. 리뷰 결과

- **보안, HIGH, 수정함.** MLX 안에서 예외가 나 프로세스가 종료될 체크포인트를 이제 sanitize 단계에서 거부한다. 양자화 가중치, scale, bias, norm, codebook의 자료형이 잘못된 경우, 엉뚱한 `.bias`나 `.global_scale`이 있는 경우다.
- **보안, MEDIUM, 수정함.** packed 폭 계산을 i64로 바꿨다. 서버가 대기열의 요청마다 `config.json`을 다시 읽던 것을 드래프터 슬롯마다 한 번만 읽도록 바꿨다. DFlash2 설정 파일은 모두 16 MiB 이하의 일반 파일로 읽기를 제한했다.
- **리뷰, LOW, 수정함.** 정확성 검사가 모든 타깃 계열에 대해 드래프터 설정을 읽던 문제.

## 4. 검증 (M3 Ultra, Metal)

- 정확성 검사: 폭 4·8(logit 404096바이트 중 215958바이트가 다름), 폭 12·16(130173바이트), 1.5의 폭 8에서 모두 거부된다. override 없이 실행하면 서버는 일반 디코딩으로 돌아가고, `mlxcel generate`는 검사 결과를 출력하고 종료한다.
- override를 켰을 때 greedy 출력: 1.0은 폭 12·16에서 일반 디코딩과 같고, 폭 3~8에서는 1·2위가 거의 같은 지점에서 갈라진다. 1.5는 모든 폭에서 갈라진다. 출력 토큰은 언제나 타깃의 검증 argmax이므로, 이 차이는 드래프터가 아니라 검증 수치 문제다(#4172).
- 처리량, 256토큰, 프롬프트 2개: 1.0 폭 8에서 CLI 76.0 / 80.6 tok/s, 서버 77.2 / 82.7 tok/s. 1.5(VLM 경로, Q4 KV)는 CLI 58.3 / 42.2 tok/s, 서버 59.4 / 42.9 tok/s(수락 3.05 / 1.91). 기록: `docs/benchmark_results/muse-glimmer-dflash2-m3ultra-2026-12-21.md`.
- 최종 병합 트리에서의 테스트: `server::batch` 790개, `muse_glimmer` 182개, `server::startup` 128개, `loading::muse_glimmer` 13개, `models::drafter_loader` 5개, core `drafter::raon_dflash2` 31개, `muse_glimmer_cli` 3개, `mlx_test_guard_coverage` 6개, `check_used_by.py`, fmt, 두 크레이트의 clippy `-D warnings`.

## 5. 알려진 한계

- M3 Ultra에서는 검증 수치가 정확해지기 전까지(#4172) 기본 설정으로 드래프터가 동작하지 않는다.
- prefill은 탭 5개에서 프롬프트의 모든 행을 담지만, 드래프터는 최근 2048행만 쓴다(v1 경로도 같다).
- 1.5 드래프터는 INT8 activation fake quant 없이 타깃의 `lm_head`를 그대로 쓴다. 드래프트 품질에만 영향을 준다.
- GGUF나 ExecuTorch 드래프터와의 수치 교차 확인은 하지 않았다. CUDA와 Linux도 돌리지 않았다.
