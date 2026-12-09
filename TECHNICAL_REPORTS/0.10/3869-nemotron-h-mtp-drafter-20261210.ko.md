# PR #3869: Nemotron-H 번들 MTP head를 speculative drafter로 실행

**작성일**: 2026-12-10
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 open draft, #3260 종료 예정)
**언어**: Rust
**위험도**: 중간 (새 speculative 경로, 그리고 plain target도 쓰는 NVFP4 weight 로딩 변경)

## 요약

Nemotron 3.5 Super VL 체크포인트에는 2개 블록짜리 MTP head(`mtp.*`, 텐서 26개)가 들어 있다. 이 PR은 그 head를 speculative drafter로 실행한다. 같은 체크포인트를 `--draft-model`(`mlxcel generate`) 또는 `--model-draft`(`mlxcel-server`)로 한 번 더 지정하면 된다. 실제 `nativ-community` NVFP4 120B pack에서 temperature 0 출력은 drafter 유무와 관계없이 CLI와 서버 모두 바이트 단위로 동일하고, block size 4에서 draft 토큰의 75.5~77.5%가 채택된다. 다만 속도는 빨라지지 않는다. drafter를 켜면 decode가 더 느리다(8.6~9.0 tok/s 대 12.9 tok/s). verify forward가 block 위치마다 decode step을 한 번씩 돌리기 때문이다. 또한 MLX 레이아웃 NVFP4 pack에서 텐서 단위 scale인 `weight_scale_2`가 조용히 무시되던 target 로딩 버그도 함께 고친다.

---

## 1. 문제 정의

### 1.1 배경

#3260은 번들 head를 drafter로 쓰되 target과 draft에 같은 체크포인트를 넘기도록 요구한다. mlxcel에는 Nemotron-H용 MTP draft 모델도, 이 계열의 `MtpTarget` adapter도, Mamba-2 conv/SSM 상태를 채택된 prefix까지 되돌리는 verify forward도 없었다. `NemotronHModel::sanitize_weights`는 `mtp.*` 텐서를 모두 버렸고, Nemotron-H 계열은 `mtp_target_family_supported`에 없었다.

### 1.2 기존 문제점

- **순환 상태는 잘라낼 수 없다.** attention KV는 행을 버리면 되돌릴 수 있다. Mamba layer의 conv window와 SSM state는 누적 요약이라서, draft를 거절하려면 마지막으로 채택된 위치 직후의 상태가 필요하다.
- **바이트 동일성이 계약이다.** mlxcel의 speculative decoding은 classic decode와 같은 바이트를 내야 한다(#1201). Nemotron-H Mamba mixer는 T = 1에서 fused 단일 step 커널을, T > 1에서 chunked SSD scan을 쓰는데 둘은 비트 단위로 일치하지 않는다.
- **NVFP4 pack이 잘못 로드되고 있었다.** MLX 레이아웃 pack은 NVFP4 plane의 텐서 단위 배율을 `weight_scale_2`로 저장한다. 로더는 `global_scale`(dense) 또는 `inv_global_scale`(expert별)을 읽으므로 배율이 버려지고 해당 layer가 모두 그 배율만큼 어긋나게 실행됐다. rename을 끄면 target 단독으로도 관련 없는 토큰("2 inferang2 h t1 T natural Polish2 ...")을 생성한다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| drafter가 출력 바이트를 바꿈 | 높음 | 낮음 (측정 probe로 gate, 실제 pack에서 확인) |
| 신뢰할 수 없는 head 텐서(잘못된 `eh_proj` shape, scale 개수, 과대한 block size)가 크래시나 오염을 유발 | 중간 | 중간 (로드 시 필드별 오류로 거부) |
| NVFP4 rename이 다른 pack의 로딩을 바꿈 | 중간 | 낮음 (uint8 `scales`가 있고 `weight_scale`이 없는 plane만 대상, ModelOpt 레이아웃은 그대로) |
| 속도 향상을 기대하고 drafter를 켬 | 중간 | 높음 (PR 본문과 이 문서에 명시) |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

head 텐서는 사용자가 지정한 체크포인트 디렉터리에서 오므로 신뢰하지 않고 로드 시 shape와 개수를 검증한다.

- `eh_proj`는 `[hidden, 2*hidden]`이어야 한다(양자화된 경우 출력 차원만 확인).
- dense NVFP4 `weight_scale_2`는 원소가 정확히 1개여야 한다.
- `block_size`는 2..=16으로 제한한다(`raon_dflash2`의 상한).
- 잘못된 `num_nextn_predict_layers`, `*`와 `E` 이외 문자가 있는 layer pattern, target과 다른 `hidden_size` 또는 `vocab_size`는 필드 이름을 넣어 거부한다.

| 문제 | 심각도 | 상태 |
|------|--------|------|
| `eh_proj` shape, scale 개수, block size 미검증 | 중간 | `b7272b7c5`에서 수정 |

### 2.2 성능 관점

GB10, nativ-community NVFP4 120B pack, `Write a quicksort in Python.`, 256 토큰, temperature 0에서 측정했다.

| 항목 | Classic | drafter 사용 |
|------|---------|--------------|
| Decode 처리량 | 12.9 tok/s | 8.6~9.0 tok/s |
| block size 4 채택률 (CLI) | - | 178/233 (0.764), 179/231 (0.775) |
| block size 4 채택률 (서버) | - | 176/233 (0.755) |
| 로드 후 상주 메모리 | 71.82 GiB | head가 +1.65 GiB |

채택률은 양호하다. 느려지는 이유는 구조적이다. 매 round가 `[bonus] ++ draft`의 각 위치마다 decode step을 한 번씩 돌리므로(`forward_speculative`, classic decode와 같은 그래프가 되도록 step마다 `eval`) block 4는 target step 약 4번과 draft 비용이 들고, step을 건너뛰어 얻는 이득이 그 비용보다 작다. 메모리는 호스트에서 다른 빌드가 도는 상태로 측정했고, CLI 실행 중 호스트 가용 메모리 최저값은 9.3 GB였다.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 없음. head 텐서가 없는 Nemotron-H 변환본은 기존 drafter 해석을 유지한다.
- **새 의존성**: 없음.
- **호환성**: CUDA(GB10)에서만 실행했다. Metal, drafter를 설정한 이미지 요청, native `nvidia/...-NVFP4` pack은 실행하지 않았다.

### 2.4 코드 품질 관점

- **테스트**: `nemotron_h` lib 테스트 112개, `drafter_loader` 4개, `speculative_burst` 74개, `mlxcel-core drafter::` 358개가 GB10에서 모두 통과했다.
- **기술 부채**: 한 항목 늘었다. 위치별 verify 루프이며 가장 큰 후속 과제다.

---

## 3. 기술적 선택과 그 이유

### 3.1 block 한 번에 verify하지 않고 decode step 체인으로 verify

**컨텍스트:** 이슈(Neywa-Labs/mlx-vlm#2145 기준)는 L개 토큰 block을 모든 layer에 한 번만 통과시키고 토큰별 Mamba 상태를 기록하는 verify를 설명한다. mlxcel에서는 fused T = 1 커널과 T > 1 chunked SSD scan의 결과 비트가 달라서, batched block은 decode 체인과 바이트 동일할 수 없다.

**고려한 대안:**

| 옵션 | 장점 | 단점 |
|------|------|------|
| 이슈 설명대로 batched block verify | round당 weight read 감소, 실제 속도 향상 | classic decode와 바이트 불일치, #1201 계약 위반 |
| `MLXCEL_MTP_ALLOW_INEXACT` 뒤의 batched block | 빠름 | opt-in뿐이라 기본값은 여전히 쓸 수 없음 |
| **선택: 위치마다 T = 1 step, 매번 상태 snapshot** | 구성상 바이트 동일, rollback은 상태 복원과 KV trim | classic decode보다 느림 |

**선택 이유:** 정확성이 우선이다. 정확성 probe(`probe_block_chain_exactness`)는 무작위 prompt에서 verify logit을 단일 토큰 체인과 비교하고, 한 block 건너 하나씩 거절 후 rollback하며, 결과를 (모델, block 폭) 단위로 `mtp_exactness_gate`에 캐시한다. verify를 체인으로 정의했으므로 이 체크포인트에서는 자명하게 통과하고, 실제 체크포인트 비교에서도 텍스트가 동일했다.

**트레이드오프:** drafter는 동작하고 정확하지만 verify를 batch하기 전까지는 처리량이 순손실이다. T에 걸쳐 비트 동일한 하위 연산만 probe 뒤에서 batch하는 것이 분명한 후속 작업이다.

### 3.2 head가 target의 block을 재사용

**컨텍스트:** head는 attention block 하나와 LatentMoE block 하나로, target이 만드는 것과 같은 block 종류다.

**선택 이유:** `NemotronHModel::from_weights`에서 block builder를 추출해 head가 target의 block 생성, expert stacking, NVFP4 로딩을 복사 없이 재사용한다. head는 safetensors index로 `mtp.*` / `language_model.mtp.*` 텐서만 읽으므로 target shard를 통째로 읽지 않는다.

**트레이드오프:** 새 파일 중심의 PR에서 `nemotron_h.rs`가 601줄 규모의 리팩터링을 받는다.

### 3.3 NVFP4 scale rename을 공용 `sanitize_weights`에 배치

**컨텍스트:** head의 NVFP4 plane도 target과 같은 rename이 필요하다.

**선택 이유:** `adopt_mlx_nvfp4_tensor_scales`는 텍스트 모델, Omni wrapper, drafter가 모두 거치는 `NemotronHModel::sanitize_weights` 안에서 실행된다. `weight_scale_2`를 float32로 바꿔 `{plane}.global_scale`(dense) 또는 평탄화한 `{plane}.inv_global_scale`(3차원 weight인 stacked expert)로 저장하고, 한 plane에 두 이름이 모두 있으면 오류를 낸다. ModelOpt 레이아웃 plane(`weight_scale`과 `weight_scale_2`가 함께 있음)은 NVFP4 repack에 맡긴다.

**트레이드오프:** 이 수정은 이 pack의 plain target에도 영향을 주므로 drafter 경로 밖의 동작 변경이다. target이 일관된 답을 내는 것도 이 수정 덕분이다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[이전]
Nemotron-H target  (mtp.* 제거, MTP target 아님)

[이후]
Nemotron-H target <-> NemotronHMtpTargetAdapter (텍스트 모델과 Omni wrapper)
   |  norm_f 이후 hidden을 보존하는 prefill
   |  verify: 위치마다 T=1 step, 위치별 Mamba 상태 snapshot
   |  rollback: 유지 길이의 conv+SSM 상태 복원, attention KV trim
   v
NemotronHMtpDraftModel (eh_proj, enorm/hnorm, attention block, LatentMoE block, final_layernorm)
   embeddings와 lm_head는 target과 공유
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/models/nemotron_h_mtp_hooks.rs` | target hook: hidden을 보존하는 prefill, `forward_speculative`, rollback, block 대 체인 정확성 probe |
| `src/models/nemotron_h_mtp_drafter.rs`, `nemotron_h_mtp_config.rs` | drafter와 config. split `nemotron_h_mtp` 디렉터리 또는 `nemotron_h_omni` / `nemotron_h_nano_omni` / `nemotron_h` 체크포인트 |
| `src/models/nemotron_h_mtp_target.rs` | `MtpTarget` adapter. B = 1, tree round는 이름을 넣어 거부 |
| `src/models/nemotron_h.rs` | block builder 추출, `sanitize_weights`에 `adopt_mlx_nvfp4_tensor_scales` 추가 |
| `src/lib/mlxcel-core/src/drafter/mod.rs` | `nemotron_h_mtp`와 head 텐서가 있는 Nemotron-H 체크포인트는 `Mtp`로 해석, core에서는 `BinaryCrateDrafter`로 거부 |
| `src/server/batch/speculative_burst.rs`, `scheduler.rs`, `src/commands/generate.rs`, `src/bin/speculative_bench.rs`, `src/models/drafter_loader.rs` | burst gate, scheduler slice 경로, `run_offline_mtp`, bench, drafter factory 연결 |

rename 이유 한 줄 요약: 로더는 `global_scale` 또는 `inv_global_scale`을 읽고 pack은 `weight_scale_2`를 담고 있으며 의미는 같다(`y = (x @ W^T) * s2`).

### 4.3 데이터 모델 변경

없음. weight map 키를 로드 시 메모리에서 바꿀 뿐 파일에는 쓰지 않는다.

---

## 5. 학습 포인트

### 5.1 Mamba rollback에 위치별 상태가 필요한 이유

**개념:** SSM layer는 과거 모든 토큰을 고정 크기 상태에 접어 넣는다. KV cache와 달리 줄일 수 없으므로, speculative verifier는 되돌아갈 수 있는 모든 위치 직후의 상태를 보관해야 한다.

**이 PR의 적용:** `forward_speculative`는 block 이전과 각 위치 이후에 Mamba layer별 conv window와 SSM state를 snapshot한다. `rollback_speculative(keep)`은 `keep`의 snapshot을 복원하고 attention cache를 `block_len - keep`행만큼 줄인다. toy 모델 테스트 `mamba_rollback_matches_shorter_forward`는 `n = 0..=4` 모든 경우의 rollback이 앞 `n`개 토큰에 대한 plain forward와 같음(1e-5)을 확인한다.

### 5.2 커널 둘, 답 둘

**개념:** 수학적으로 같은 커널(fused 단일 step 점화식, chunked 병렬 scan)도 부동소수점 결합 순서가 다르다. greedy decoding에서는 두 후보가 가까우면 작은 logit 차이가 다른 토큰으로 이어진다.

**이 PR의 적용:** verify가 체인인 이유다. 이후 batch화는 같은 정확성 probe로 하위 연산별로 검증해야 한다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 이 PR과의 관련 |
|--------|------|----------------|
| MTP head | 체크포인트에 번들된 multi-token-prediction block | 실행 대상 drafter |
| `weight_scale_2` / `global_scale` / `inv_global_scale` | NVFP4 텐서 단위 matmul 후 배율의 세 가지 이름 | 로딩 수정 |
| SSD scan | Mamba-2가 T > 1에서 쓰는 chunked state-space-duality scan | T = 1 커널과 비트가 다른 원인 |

### 관련 PR/이슈
- 이슈 #3260: 이 작업, PR로 종료.
- 이슈 #3258: `nemotron_h_omni` 로딩, 실제 pack의 선행 조건.
- 이슈 #2917: 따라간 target 체크포인트 MTP 패턴(Qwen4Exp).
- 이슈 #1201: MTP 바이트 동일성 계약.
- 이슈 #3201: native `nvidia/...-NVFP4` pack 로딩, 이 PR 범위 밖.
- 업스트림: Neywa-Labs/mlx-vlm#2528(drafter), #2145(target verify와 Mamba replay).

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|----|
| 변경 파일 | 23 |
| 추가 줄 | +3736 |
| 삭제 줄 | -253 |
| 테스트 | `nemotron_h` lib 테스트 112개 통과. 신규 `nemotron_h_mtp_drafter_tests.rs`(605줄), `nemotron_h_mtp_target_tests.rs`(220줄), 기존 `nemotron_h_tests.rs`(365줄)와 `speculative_burst_tests.rs`에 추가 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 기능 | 6 | drafter, config, hook, target adapter, core 감지, 연결 |
| 보안 | 1 | head 텐서 로드 시 검증 |
| 정확성 | 1 | NVFP4 `weight_scale_2` rename |
| 문서 | 2 | `docs/supported-models.md`, `docs/mtp-policy-api.md` |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `a730684e7` | feat | run the Nemotron-H bundled MTP head as a drafter |
| `b7272b7c5` | fix | validate MTP head shape, scale count and block size |
| `244ad2ec6` | merge | origin/main을 브랜치에 병합 |

---

## 8. 후속 조치

### 완료 필요
- [ ] batched verify: T에 걸쳐 비트 동일한 하위 연산은 block 단위로 한 번에 실행하고 나머지는 위치별로 유지하며, `probe_block_chain_exactness`로 gate한다. 이것이 없으면 drafter는 순수 감속이다.

### 모니터링 필요
- drafter를 켜는 체크포인트에서 켠 경우와 끈 경우의 decode tok/s. batched verify가 들어오기 전에는 drafter를 권장하지 않는다.

### 향후 개선 사항
- drafter prefill이 chunk 단위가 아니라서 긴 prompt는 head를 한 번에 prefill한다.
- MTP burst 이후 prompt-cache 재사용은 실제 체크포인트에서 검증하지 못했다. 연결된 raw completion 두 건의 텍스트는 classic 서버와 같았지만, 어느 서버도 2번째 turn에서 cached token을 재사용하지 않았다(`cached_tokens` 0, snapshot hit 0). 채택된 prefix 경로는 toy 모델 단위 테스트에서만 실행됐다.
- 미실행: Metal, drafter를 설정한 이미지 요청, native `nvidia/...-NVFP4` pack(#3201).

---

## 부록

### A. 테스트 결과
- `cargo test --profile test-fast --features cuda -p mlxcel --lib nemotron_h`: 112 통과. `mamba_rollback_matches_shorter_forward`, `mtp_head_loads_only_mtp_tensors`, `native_layout_drops_kv_scales_and_stacks_experts`, `refuses_wrong_pattern_and_depth`, `refuses_an_eh_proj_of_the_wrong_shape`, `dense_nvfp4_tensor_scale_must_hold_one_element`, `block_size_is_capped` 포함.
- `drafter_loader` 4 통과, `speculative_burst` 74 통과, `-p mlxcel-core drafter::` 358 통과.
- clippy `-D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_cross_repo_refs.py` 이상 없음.
- CLI, 실제 pack: `--draft-model` 유무와 무관하게 텍스트 동일(기본, `--show-reasoning` 모두).
- 서버, 실제 pack: temperature 0 `/v1/chat/completions` 요청 1건, `reasoning_content`(1057자) 동일, `content`는 비어 있음. 요청은 scheduler slice 경로에서 실행됐다.

### B. 성능 벤치마크
2.2절 참조. 단일 prompt, 단일 호스트, 다른 빌드가 동시에 실행 중이었다. tok/s는 방향(drafter가 더 느림)을 보여주는 값이지 정밀한 비율이 아니다.

### C. 참고 자료
- 이슈 #3260과 #3869의 PR 본문.
- Neywa-Labs/mlx-vlm#2528, #2145.
