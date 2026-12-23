# 기술 보고서: PR #3778 - qwen4_exp 타깃에서 Qwen4-35B-A3B DFlash2 drafter 서빙

**작성일**: 2026-12-04
**상태**: 오픈 드래프트 (#3771 종료 대상. 리뷰 지적 사항은 수정했고, 수락 기준 하나는 미충족으로 보고함)
**언어**: Rust (`mlxcel-core`의 DFlash2 drafter 설정과 attention, `qwen4_exp` DFlash 타깃, 서버 DFlash 디스패치), Markdown (`docs/supported-models.md`)
**위험도**: 중간. 모든 draft를 검증하므로 출력은 classic decode와 바이트 단위로 같다. capture나 pairing이 틀리면 텍스트가 아니라 수락률과 속도가 떨어진다. 위험은 에러 없이 바인딩된 잘못된 drafter 때문에 조용히 느려지는 경우다.

## 요약

`RadixArk/Qwen4-35B-A3B-Dflash2`(리비전 `cb9d9b2`)는 SpecForge가 sglang용으로 내보낸 DFlash2 drafter다. 텐서는 Raon-1 mini DFlash2 포트와 같지만 `config.json` 레이아웃이 다르다. 또 `fc`가 tap layer마다 Raon처럼 mixer 이전 stream 네 개를 읽지 않고, mix를 거친 `hidden_size` 행 하나를 읽는다. 이 PR은 DFlash2 설정 파서를 두 레이아웃 모두 받도록 일반화하고, `MixedHiddenDFlash2` drafter family를 추가한다. 또 `Qwen4ExpVLModel`에 `SpeculativeTarget`과 `DFlashTargetModel`을 구현해 서버 DFlash burst에 연결한다. `mlxcel-server -m <Qwen4-35B-A3B> --model-draft <drafter>`로 실행하면 drafter가 자동으로 감지되고, B = 1에서 기본 verify width 3으로 동작한다.

## 1. 문제 정의

이 PR 전에는 모든 `DFlash2DraftModel` 체크포인트를 Raon 로더가 맡았고, 이 설정은 파싱에 실패했다. `swa_window_size`, `target_feature_size`, `target_streams_per_layer`가 없고, 최상위에 `is_causal: true`와 `sliding_window`가 있기 때문이다. `qwen4_exp`에는 DFlash 타깃도 없었다. 투기적 디코딩 경로는 네이티브 MTP와 prompt lookup뿐이었다.

이 drafter를 v1 DFlash 루프로 돌리는 방법은 쓸 수 없다. Neywa-Labs/mlx-vlm#2581에 따르면 그 경우 수락률이 약 13%로, DFlash2 구현의 83%보다 크게 낮다.

## 2. 기술적 검토 사항

| 지적 사항 | 심각도 | 상태 |
|---|---|---|
| 깊이, 폭, 어휘가 같은 plain-residual 타깃(Qwen3.5-35B-A3B: 40층, hidden 2048, 어휘 248320)이 drafter를 받아들였다. mixed 레이아웃 게이트가 이 세 숫자만 확인했고, Qwen3.5에는 family 요구가 없기 때문이다 | HIGH | 수정: mixed 레이아웃이면 `validate_target`이 residual stream 2개 이상을 요구 |
| `use_sliding_window: false`, 그리고 `rope_scaling` 별칭에 들어 있는 기본값이 아닌 `rope_type`, `partial_rotary_factor`, `use_fope`가 조용히 무시되었다 | MEDIUM | 수정: 로드 시 이름을 밝혀 거부 |
| `mtp_exactness_allows`와 `text_positions`의 `// Used by:`에 새 호출자와 루프가 빠져 있었다 | MEDIUM | 수정 |
| 비교 도우미 `rel_diff`가 NaN을 무시했다. `f32::max`가 NaN을 버리기 때문이다 | LOW | 수정: 양쪽 값이 모두 유한해야 함 |
| snapshot 재사용 family에서 DFlash burst가 끝날 때마다 prompt-cache donation을 건너뛰었다는 WARN이 남는다. burst가 자체 캐시를 쓰기 때문이다. 가드는 올바르고, 후속 요청 출력도 classic과 같았다 | LOW | 미해결 (다른 model-owned DFlash 타깃과 같은 기존 패턴) |
| 이슈는 각 tap id를 -1, +1 옮기면 수락률이 눈에 띄게 떨어져야 한다고 요구한다. 측정 결과는 2~4% 감소로 프롬프트 간 잡음 범위다. 엉뚱한 층(2.6배 감소)과 ±4(15~20% 감소)는 확실히 구분되고, 곡선은 실제 id에서 최고점이다 | 기준 | PR 본문에 보고함. 코드 결함은 아님 |

capture는 upstream mlx-vlm `Qwen4ExpModel.__call__`과 같다. layer `index` 다음에 `hyper_connection_mixer(hidden_states)`를 적용하며, mixer는 `hc_norm` 뒤에 mix를 하고 최종 norm은 없다. logits가 쓰는 `collapse`와 같은 연산이다.

## 3. 기술적 선택과 그 이유

### 3.1 파서 하나, 레이아웃 둘

레이아웃은 vendor 필드로 정한다. `target_feature_size`나 `target_streams_per_layer`가 있으면 mixer 이전 stream 레이아웃이고, 그 밖의 설정은 mixed 레이아웃이다. Raon 릴리스 설정은 이전과 같은 값으로 파싱된다. 새로 생긴 필드는 `layout`, `causal`, `num_target_layers` 셋뿐이고, `num_target_layers`는 tap과 교차 검증한다.

### 3.2 `is_causal: true`이면 draft 블록을 causal로 실행

upstream mlx-vlm은 이 키를 거부한다. 아티팩트 커밋 시점의 sglang은 이를 causal decoder attention으로 매핑한다. A/B 수락률로는 causal과 non-causal을 구분할 수 없었다(width 3에서 draft 345개 대 343개). 그래서 결정은 sglang 소스에 근거한다.

### 3.3 pairing 게이트는 drafter 쪽에

HIGH 지적의 수정은 서버의 family 표가 아니라 drafter의 `validate_target`에 넣었다. Qwen 3.5의 허용적인 family 기본값은 그대로 두고, `validate_target_compat`를 실행하는 모든 타깃에서 바인딩 전에 이름 있는 에러로 거부된다.

## 4. 구현 상세

- `src/models/qwen4_exp_dflash.rs`:
  - burst 캐시, classic의 chunk와 boundary 계획을 따르는 prefill, decode-equivalent 형태의 verify 블록을 둔다.
  - `LayerTaps`는 모든 경로가 같이 쓰는 하나의 layer 루프에서 tap layer마다 mixer 출력을 기록한다.
  - rollback은 verify 출력에 담긴 `SpeculativeCapture`로 하므로, 한 round가 캐시 트랜잭션 하나다.
- `src/server/batch/dflash_target.rs`와 `speculative_burst.rs`: `Qwen4ExpVLModel` 타깃, `MixedHiddenDFlash2` family, 디스패치 분기를 추가한다. verify 블록은 MTP verify forward에 side-branch capture를 더한 것이므로, exactness 게이트는 `mtp_exactness_allows`를 재사용한다.
- `raon_dflash2/attention.rs`: causal 레이아웃용 sliding causal mask를 추가한다.

## 5. 변경 요약

| 항목 | 값 |
|---|---|
| 커밋 | `1db814d8b` (기능), `cfa1f3c63` (리뷰 수정) |
| 실행한 테스트 | `drafter::raon_dflash2`(18), `qwen4_exp::dflash`(3), `qwen4_exp::rollback`(10), `dflash_target`(10), `speculative_args`(46): 모두 통과 |
| 린트 | `cargo clippy -p mlxcel-core -p mlxcel --lib --tests -D warnings`, `cargo fmt --check`: 깨끗함 |

## 6. 후속 조치

- 수락률이 모델 카드보다 낮다. width 8에서 영어 2.08, 코드 3.61이고, 카드는 NVFP4 타깃의 sglang에서 잰 3.0과 4.9다. 서빙용 sglang 빌드가 쓰는 capture 축약 방식은 확인되지 않았다.
- burst가 자체 캐시를 쓰는 타깃에서는 DFlash burst 뒤 prompt-cache donation WARN을 debug로 낮출 수 있다.
- 오프라인 `mlxcel generate`는 이 drafter를 실행하지 않는다.

## 부록: prompt-cache 점검

prompt cache를 켠 서버(기본값)에 completion 요청 세 개를 보냈다.

1. A: 프롬프트 하나.
2. B: A의 프롬프트에 A의 출력과 접미사를 붙인 것.
3. C: B를 한 번 더.

drafter arm의 A, B, C 출력은 `--no-cache-prompt` classic decode와 같았다. burst는 매번 attention-offset 가드로 donation을 건너뛰었다. cache를 켠 classic은 B에서 결과가 달랐다. 복원된 prefix 때문에 prefill이 다른 지점에서 나뉘기 때문이며, 문서에 이미 near-tie 뒤집힘 가능성으로 설명되어 있다.
