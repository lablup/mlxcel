# PR #3868: Mellum 내장 MTP head를 speculative drafter로 실행

**작성일**: 2026-12-10
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에는 open draft, #3263을 닫음)
**언어**: Rust
**위험도**: Medium (새 speculative 경로. 타깃 로더 변경은 `mtp.*` 텐서를 버리는 것에 한정)

## 요약

`JetBrains/Mellum2.1-12B-A2.5B-Thinking-MTP` 체크포인트는 `mtp.*` 아래에 1-layer next-token-prediction head를 담고 있다. 같은 체크포인트를 `--draft-model`(`mlxcel generate`) 또는 `--model-draft`(`mlxcel-server`)로 다시 넘기면 이 head로 draft한다. temperature 0 출력은 drafter 유무와 관계없이 CLI에서 byte-identical이고, 1024 토큰 sliding window를 넘는 1,828 토큰 프롬프트에서도 같으며, 서버에서도 짧은 프롬프트는 같다. 속도는 오르지 않는다. block 2는 짧은 프롬프트에서 classic 42 tok/s 대비 31~40 tok/s, 긴 프롬프트에서 32 대비 31~33 tok/s이다. verify가 블록을 한 행씩 replay하기 때문이다. batched verify가 후속 과제다.

---

## 1. 문제 정의

### 1.1 배경

#3263은 Mellum 2.1의 내장 head를 drafter로 쓰도록 요청한다. #3869(Nemotron-H)와 이전의 GLM, Qwen 3.5 작업과 같은 방식이다. mlxcel에는 Mellum MTP draft model도 `MtpTarget` adapter도 없었고, Mellum 타깃은 sliding-window layer(rotating KV cache, window 1024)와 full-attention layer를 섞어 쓰므로, draft를 거절할 때 단순히 행을 잘라내는 것으로는 부족하다.

### 1.2 기존 문제점

- **rotating cache는 행을 자유롭게 버릴 수 없다.** sliding layer가 한 바퀴 돈 뒤에는 거절된 행이 오래된 토큰이 있던 슬롯을 덮어쓴다. 길이를 줄이는 것만이 아니라 덮어쓰인 내용을 되돌려야 한다.
- **byte identity가 계약이다.** speculative decoding은 rotating cache가 개입하는 window 이후 구간까지 포함해 classic decode와 같은 바이트를 내야 한다(#1201).
- **prompt-cache prefix를 계속 재사용할 수 있어야 한다.** drafter가 스케줄러가 pool로 관리하고 snapshot하는 layer 상태를 가로채면 안 된다.
- **신뢰할 수 없는 head 텐서.** head는 사용자가 지정한 체크포인트 디렉터리에서 오므로, 잘못된 `fc.weight` shape나 큰 block size는 load가 아니라 첫 MTP 요청에서 crash를 일으킬 수 있다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| window 이후 구간에서 drafter가 출력 바이트를 바꿈 | High | Low (1,828 토큰 프롬프트에서 3회 중 3회 byte-identical) |
| 일부 실패 후 rollback이 layer 상태를 불일치로 남김 | High | Low (sliding layer가 FP16이 아니면 MTP가 decline하므로 도달 불가) |
| 잘못된 head가 첫 MTP 요청에서 crash | Medium | 이 PR 이전에는 Medium, 이제는 load 시 텐서 이름과 함께 거절 |
| 사용자가 속도 향상을 기대하고 drafter를 켬 | Medium | High (PR 본문, 문서, 이 보고서에 명시) |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

head의 shape와 크기는 load 시 검증한다.

- `fc.weight`는 `[hidden, 2*hidden]`이어야 한다. `fc`가 quantized이면 이 검사는 건너뛴다.
- 세 norm은 각각 `hidden`개의 값을 가져야 한다.
- block size는 split config의 `block_size`, 서버/CLI gate(`mtp_exactness_allows`), `draft_block`에서 모두 16으로 제한하며, 모두 `Vec` 할당 이전에 검사한다.
- `num_nextn_predict_layers != 1`, 타깃과 다른 hidden 또는 vocabulary는 필드 이름과 함께 거절한다.

| 이슈 | 심각도 | 상태 |
|------|--------|------|
| head 텐서 shape와 block size 미검증 | Medium | `bdf1a8888`에서 수정 |
| rollback이 layer 간 atomic하지 않음 | Medium | 열림, 도달 불가 (3.3 참조) |

### 2.2 성능 관점

GB10(CUDA), BF16 체크포인트, temperature 0, 256 토큰 기준.

| 프롬프트 | Classic | drafter, block 2 | Acceptance |
|----------|---------|------------------|------------|
| 18 토큰, CLI | 42 tok/s | 31~40 tok/s | 0.861 (최종 head에서 137개 중 118개) |
| 1,828 토큰, CLI | 32 tok/s | 31~33 tok/s | 0.72~0.77 |
| 18 토큰, CLI, block 4 | - | 더 느림 (기본값 변경 전 18~24 tok/s) | 약 0.50 |
| 18 토큰, 서버 | - | MTP 동작: 136 round, 117 accept | - |
| 1,828 토큰, 서버 | - | MTP 동작: 145 round, 109 accept | - |

acceptance는 양호하다. 느려지는 것은 구조적이다. verify가 `[bonus] ++ draft`의 행마다 decode step을 한 번씩 실행하므로 B 크기 블록은 타깃 step B번에 draft 비용이 더해지고, step을 건너뛰는 이득이 상쇄된다. 그래서 기본 block은 일괄 MTP 기본값 4가 아니라 head가 설정한 폭(2)이다. block 4는 classic 42 대비 18~24 tok/s였다. 수치는 단일 호스트의 적은 실행 횟수에서 얻은 것이므로 비율이 아니라 방향으로 읽어야 한다.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 없음. 타깃 로더가 `mtp.*`를 명시적으로 버리므로 체크포인트는 여전히 일반 타깃으로 로드된다.
- **New Dependencies**: 없음.
- **호환성**: GB10 CUDA와 BF16 체크포인트만 실행했다. Metal과 quantized sliding layer는 실행하지 않았다(후자는 설계상 decline).

### 2.4 코드 품질 관점

- **테스트 커버리지**: GB10에서 `mellum` lib 27개, `drafter_loader` 4개, `speculative_args` 24개, `speculative_burst_tests::mtp_` 8개, `mlxcel-core drafter::` 357개 통과. clippy `-D warnings`와 `cargo fmt --check`도 통과.
- **기술 부채**: row 단위 verify 루프(주요 후속 과제)와 atomic하지 않은 rollback(문서화됨)으로 늘었다.

---

## 3. 기술적 선택과 그 이유

### 3.1 verify를 단일 토큰 decode step의 replay로 구현

**컨텍스트:** head의 verify는 sliding layer가 한 바퀴 돈 뒤에도 classic decode와 정확히 같은 logits를 돌려줘야 한다.

**고려한 대안:**

| 옵션 | 장점 | 단점 |
|------|------|------|
| batched block verify | round당 weight read 1회, 실제 속도 향상 | decode chain과 byte-identical임이 확인되지 않았고, 블록의 rotating cache 쓰기에 별도 undo 설계가 필요 |
| `MLXCEL_MTP_ALLOW_INEXACT` 뒤의 batched verify | 빠름 | opt-in뿐이라 기본값은 여전히 쓸 수 없음 |
| **선택: 각 행을 단일 토큰 decode step으로 replay** | 구성상 byte-identical, decode 경로 재사용 | classic decode보다 느림 |

**선택 이유:** 정확성이 우선이다. replay verify에는 `MLXCEL_MTP_ALLOW_INEXACT`가 적용되지 않으므로 스케줄러의 Mellum decline 메시지는 더 이상 이를 권하지 않는다.

**트레이드오프:** drafter는 정확하지만 verify가 batched되기 전까지는 처리량이 순손실이다.

### 3.2 스케줄러 pool 소유 layer 상태를 빌려 쓰고 rotating cache의 decode-write undo log로 되돌림

**컨텍스트:** 거절된 행은 cache 전체를 복사하지 않고 되돌려야 하며, prompt-cache snapshot은 유효해야 한다.

**선택 이유:** adapter는 시퀀스의 pool 소유 layer 상태를 빌린다(CLI에서는 wrapper의 fallback slot). prefill은 classic chunk와 snapshot 분할을 따르므로 prefix를 재사용할 수 있다(prompt-cache 확인에서 MTP가 동작하는 상태로 2번째 턴에 139 토큰이 cached). verify는 step마다 sliding cache의 undo 행을 flush하고, 거절된 꼬리는 rotating cache의 기존 decode-write undo log로 되돌린다. 테스트 `sliding_rollback_after_verify_matches_shorter_forward`는 window 4에서 0..=3 행 유지로 rollback한다. 기준 chain이 `mlxcel generate`가 쓰는 classic 경로인 `LanguageModel::forward`를 거치므로 verify와 rollback이 공유하는 결함도 실패시킬 수 있다(`90c7f49c6`은 기준이 verify hook 자체였던 이전 버전의 테스트를 고쳤다).

**트레이드오프:** rollback은 layer 단위로 적용되며 layer 간 atomic하지 않다.

### 3.3 sliding layer가 FP16이 아니면 decline

**컨텍스트:** undo log는 덮어쓰인 rotating-cache 행을 복원하며, FP16 저장소만 지원한다.

**선택 이유:** MTP는 FP16 또는 block 범위 사유를 밝히며 사전에 decline한다. 그래서 atomic하지 않은 rollback은 실제로 도달할 수 없다. rotating cache가 core에서 검증과 적용을 섞어 수행하므로 사전 검사에는 core 리팩터링이 필요하고, 이는 범위 밖으로 두고 doc comment에 적었다.

**트레이드오프:** quantized KV sliding layer에는 MTP가 없다.

### 3.4 기본 block 2, 최대 16

**선택 이유:** `resolve_draft_block_size`가 GLM, Qwen 3.5와 마찬가지로 head가 설정한 폭(`mellum` 체크포인트는 `num_nextn_predict_layers + 1`, split `mellum_mtp` 디렉터리는 `block_size`)을 읽는다. `--draft-block-size`로 여전히 덮어쓸 수 있다. 상한 16은 다른 drafter와 같고 할당을 제한한다.

### 3.5 타깃 로더는 `mtp.*`를 버리고, head는 자신의 shard만 로드

**선택 이유:** `sanitize_weights`가 `mtp.*`를 버려 일반 타깃은 head를 무시한다. drafter는 체크포인트 전체가 아니라 head의 shard(0.80 GiB)만 열며, split `mellum_mtp` 디렉터리도 로드된다. drafter는 Mellum의 `DecoderLayer`, `stack_experts`, 타깃의 embedding table과 `lm_head`를 재사용하고, shift 없는 norm과 일반 trim 가능한 KV cache를 쓴다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
Mellum target  (MTP 타깃 아님)

[After]
Mellum target <-> MellumMtpTargetAdapter (pool 소유 layer 상태를 빌림)
   |  prefill: classic chunk와 snapshot 분할, hidden 유지
   |  verify: 행마다 T=1 decode step, step마다 undo 행 flush
   |  rollback: rotating-cache decode-write undo log, KV trim
   v
MellumMtpDraftModel (fc over [enorm(embed), hnorm(hidden)], sliding decoder layer 1개, final norm)
   타깃과 embedding, lm_head 공유
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/models/mellum_mtp_drafter.rs`, `mellum_mtp_config.rs` | drafter와 config, head shape 검증, block size 상한 |
| `src/models/mellum_mtp_hooks.rs`, `mellum_mtp_target.rs` | 타깃 hook과 `MtpTarget` adapter, B = 1만 지원, tree round는 이름과 함께 거절 |
| `src/models/mellum.rs` | 타깃 로딩에서 `mtp.*` 제거, head와 공유하는 helper |
| `src/lib/mlxcel-core/src/drafter/mod.rs` | Mellum 체크포인트를 `Mtp`로 해석, block size 결정, core의 거절 |
| `src/server/batch/speculative_burst.rs`, `scheduler.rs`, `src/commands/generate.rs`, `src/bin/speculative_bench.rs`, `src/models/drafter_loader.rs`, `src/cli/speculative_args.rs`, `src/bin/mlx_server.rs` | burst gate, scheduler slice 경로, offline generate, bench, drafter factory, CLI help 연결 |

### 4.3 데이터 모델 변경

없음. 디스크에 쓰는 것은 없다.

---

## 5. 학습 포인트

### 5.1 rotating cache에 undo log가 필요한 이유

**개념:** sliding-window cache는 가득 차면 가장 오래된 슬롯을 덮어쓴다. 따라서 최신 행을 버리는 것만으로는 이전 상태로 돌아갈 수 없고, 덮어쓰인 옛 내용을 복원해야 한다.

**이 PR에서의 적용:** verify는 일반 decode 경로로 블록 행을 쓰며, 각 덮어쓰기는 cache의 decode-write undo log에 기록된다. 거절된 꼬리는 이 log를 거꾸로 재생한다. 1,828 토큰 프롬프트에서 1024 토큰 window 이후 출력이 byte-identical이다.

### 5.2 기준이 시험 대상과 같은 코드를 공유하는 테스트는 증명력이 약하다

**개념:** 첫 rollback 테스트는 기준 chain을 검증 대상과 같은 MTP verify hook으로 만들었다.

**이 PR에서의 적용:** `90c7f49c6`은 기준을 classic 경로인 `LanguageModel::forward`로 바꿨고, 모든 유지 개수에서 logits가 여전히 정확히 일치한다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| MTP head | 체크포인트에 포함된 multi-token-prediction 블록 | 실행하는 drafter |
| Rotating KV cache | 오래된 슬롯을 덮어쓰는 고정 크기 sliding-window cache | rollback 요구의 원인 |
| Decode-write undo log | 덮어쓰인 rotating-cache 내용의 쓰기별 기록 | 행 거절 메커니즘 |

### 관련 PR/이슈
- Issue #3263: 이 작업, PR이 닫음.
- PR #3869: Nemotron-H 내장 MTP head. merge commit `86060ab14`가 이와의 additive 충돌(family 목록, dispatch 지점, 문서)을 해결했다.
- Issue #1201: MTP byte-identity 계약.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|----|
| 변경 파일 | 20 |
| 추가된 줄 | +2316 |
| 삭제된 줄 | -16 |
| 추가된 테스트 | 신규 `mellum_mtp_drafter_tests.rs`(약 390줄), `mellum_tests.rs`, `speculative_args_tests.rs`, `speculative_burst_tests.rs`에 추가 |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|----|------|
| Feature | 1 | drafter, config, hook, adapter, core dispatch, 연결 |
| Security | 1 | head 텐서와 block size의 load 시 검증 |
| Tests | 1 | classic 경로와 대조하는 rollback 검사 |
| Documentation | 2 | `docs/supported-models.md`, `docs/mtp-policy-api.md` |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `55ae0f2db` | feat | Mellum 내장 MTP head를 drafter로 실행 |
| `a19f8f6a9` | update | Mellum MTP head 기본값을 2-row block으로 |
| `90c7f49c6` | test | Mellum MTP rollback을 plain decode와 대조 |
| `bdf1a8888` | fix | Mellum MTP head load와 block size 강화 |
| `86060ab14` | merge | origin/main (#3869와의 additive 충돌) |

---

## 8. 후속 조치

### 완료 필요
- [ ] batched verify. byte-identity 검사로 검증하되 sliding window 이후 구간도 포함한다. 이것이 없으면 drafter는 classic decode보다 빠르지 않다.

### 모니터링 필요
- drafter 유무에 따른 decode tok/s. verify가 batched되기 전에는 속도 목적으로 drafter를 권장하지 않는다.

### 향후 개선 사항
- rollback이 layer 간 atomic하지 않아 중간에 실패하면 일부 layer만 되돌려진다. sliding layer가 FP16이 아니면 MTP가 decline하므로 도달할 수 없다. rotating cache의 검증과 적용 분리를 core에서 리팩터링하면 이 의존을 없앨 수 있다.
- drafter prefill이 chunk되지 않아 긴 프롬프트는 head를 한 번에 prefill한다.
- `speculative_bench`는 FP16 decline 검사를 건너뛴다.
- 긴 프롬프트의 서버 identity는 판정할 수 없다. 1,828 토큰 프롬프트에서 classic 서버 두 번의 실행이 서로 달랐고, main에 대해서는 확인하지 않았다. prompt-cache hit 이후 출력은 cold classic 실행과 바이트 비교하지 않았다.
- 실행하지 않음: Metal, quantized sliding layer, drafter가 설정된 이미지 요청.

---

## 부록

### A. 테스트 결과
- `mellum` 27, `drafter_loader` 4, `speculative_args` 24, `speculative_burst_tests::mtp_` 8, `-p mlxcel-core drafter::` 357 통과. clippy `-D warnings`, `cargo fmt --check` 통과. head shape와 block size 거절, expert stacking, shift 없는 norm, depth와 vocabulary 거절, split 디렉터리 라우팅, `sanitize_drops_mtp_tensors`, `sliding_rollback_after_verify_matches_shorter_forward` 테스트를 포함한다.
- CLI, `generate --temp 0 -n 256`, drafter 유무 비교: 18 토큰 프롬프트 block 2에서 3회 중 3회 byte-identical(acceptance 0.861), 1,828 토큰 프롬프트 3회 중 3회(0.72~0.77), block 4(acceptance 약 0.50)에서도 동일. 최종 head `bdf1a8888`에서 짧은 프롬프트 재실행: 동일.
- 서버, `--model-draft` 대 draft 없음: 짧은 프롬프트(chat과 completions) 동일. MTP 상태의 prompt-cache 재사용 정상(2번째 턴 139 cached 토큰).

### B. 성능 벤치마크
2.2절 참조. 적은 실행 횟수, 단일 호스트이므로 방향만 나타낸다.

### C. 참고 자료
- Issue #3263과 #3868의 PR 본문.
