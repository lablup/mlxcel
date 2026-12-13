# PR #3905: Mellum과 Nemotron-H MTP drafter prefill 청크 분할, speculative_bench에 Mellum decline 적용

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 open draft, #3900 종료 예정)
**언어**: Rust
**위험도**: 낮음 (drafter prefill만 변경, verify 경로는 건드리지 않음)

## 요약

Mellum과 Nemotron-H의 MTP drafter head는 두 target이 이미 자체 prefill을 청크로 나누는데도 prompt 전체를 `forward_hidden_stack`에 한 번에 넣었다. 이제 `prefill_from_target_hidden`이 shift된 토큰과 hidden을 `mtp_prefill_ranges`와 `PrefillChunk::process_default`로 나누고, range마다 head를 한 번씩 실행하며, 마지막 range의 출력으로만 seed를 만든다. 한 청크에 들어가는 prompt나 청크 크기 0은 예전처럼 단일 패스를 탄다. 또한 `speculative_bench`가 drafter를 로드하기 전에 Mellum의 exactness decline을 적용하며 메시지는 CLI와 같다. 실제 Mellum 체크포인트에서 chunk 512의 출력은 chunk 0 및 classic decode와 바이트 단위로 동일하다. 메모리 이득은 측정하지 못했고, Nemotron-H 실제 체크포인트는 실행하지 못했다.

---

## 1. 문제 정의

### 1.1 배경

#3868(Mellum)과 #3869(Nemotron-H)가 번들 head drafter를 추가하면서 두 리포트의 후속 항목에 drafter prefill이 청크로 나뉘지 않는다는 점과 `speculative_bench`가 FP16 decline 검사를 건너뛴다는 점을 적었다. #3900이 둘을 함께 다룬다. batched verify는 #3878에서 따로 추적하며 이 PR 범위가 아니다.

### 1.2 기존 문제점

- **prompt 전체에 대한 head forward.** target은 activation 메모리를 제한하려고 `PREFILL_CHUNK` 단위로 prefill한다. 그런데 head는 `p`개 위치 전체를 한 번에 forward해서, 긴 prompt에서 target과 달리 head의 activation이 prompt 길이에 비례했다.
- **bench가 production이 거부하는 구성을 측정.** CLI와 서버는 `MellumWrapper::mtp_exactness_allows`를 호출한다. `speculative_bench`의 `run_mtp`는 호출하지 않아, production이 decline하는 조합(FP16이 아닌 sliding layer, 범위를 벗어난 block size)도 측정할 수 있었다.
- **decline 문구 중복.** 거부 메시지가 `generate.rs`에 인라인으로 있어 두 번째 호출처가 생기면 복사해야 했다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 청크 prefill이 draft 제안, 즉 acceptance를 바꿈 | 낮음 (출력은 verify가 결정) | 중간 (분할이 다르면 KV 마지막 비트가 달라짐) |
| 청크 분할이 출력 바이트를 바꿈 | 높음 | 낮음 (실제 체크포인트로 확인, 2.2 참조) |
| 사용자가 실행할 수 없는 구성의 bench 수치 보고 | 중간 | 이 PR 이전에는 중간 |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

새로운 입력 경로는 없다. 기존 hidden shape 검사(`[B, p, hidden]`, `p`는 prompt 길이)가 slice 전에 그대로 실행되므로, 맞지 않는 hidden 텐서는 `slice` 호출 전에 거부된다. 두 head의 로드 시점 shape 및 block size 검증(#3868, #3869)은 그대로다.

### 2.2 성능 관점

실제 체크포인트 `Mellum2.1-12B-A2.5B-Thinking-MTP`, 3,000 토큰 넘는 prompt, 새 토큰 64개, greedy, seed 1. 다른 작업이 쓰고 있는 GPU에서 측정했다.

| 실행 | 생성 텍스트 | 속도 | MTP 라운드 |
|------|-------------|------|------------|
| Classic (drafter 없음) | 기준 | 16.35 tok/s | - |
| Drafter, `MLXCEL_PREFILL_CHUNK=512` | classic과 바이트 동일 | 5.56 tok/s | rounds=27 proposed=80 accepted=36 |
| Drafter, chunk 0 | classic과 바이트 동일 | 18.21 tok/s | rounds=27 proposed=80 accepted=36 |

- 두 drafter 실행의 round, proposed, accepted 수가 같으므로 이 prompt에서는 분할 방식이 head의 제안을 바꾸지 않았다.
- 속도는 GPU가 경합 중일 때 한 번씩 잰 값이라 어느 방향의 속도 주장도 하지 않는다. chunk 512의 5.56 tok/s는 이 변경으로 설명되지 않으며 재측정하지 않았다.
- **peak 메모리는 측정하지 못했다.** 세 실행 모두 로드 시점 수치(22.63 GB)만 기록되었다. 변경의 동기였던 메모리 이득에 대한 전후 비교 근거가 없다 (후속 조치).

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 없음. `Drafter` trait 시그니처는 그대로이며 `prefill_from_target_hidden`이 process default 청크로 새 `prefill_chunked`에 위임한다.
- **새 의존성**: 없음.
- **호환성**: GB10의 CUDA만 실행했다. Metal은 실행하지 않았다.

### 2.4 코드 품질 관점

- **테스트**: 테스트 5개를 추가했다. head마다 하나의 청크에 들어가는 prompt의 seed가 독립적인 단일 패스 기준(#3900 이전 동작을 테스트 안에 그대로 구현)과 비트 단위로 같은지, 청크 prefill의 seed가 단일 패스와 1e-4 이내인지를 확인한다. Mellum 파일에는 공용 decline helper가 `MAX_BLOCK_SIZE + 1`을 거부하는지 확인하는 테스트가 하나 더 있다. gpu-lock 아래 `--test-threads=1`로 실행: `mellum` 30 통과, `nemotron_h` 114 통과 및 3 ignored.
- **기술 부채**: 감소. decline 문구의 정의가 하나가 되었다. 두 head의 prefill 본문은 구조가 같다(공통 helper 추출은 하지 않음, 3.3 참조).
- **Lint**: main을 병합한 브랜치에서 `cargo clippy --profile test-fast --features cuda -p mlxcel --lib --tests -- -D warnings` 통과 (orchestrator gate).

---

## 3. 기술적 선택과 그 이유

### 3.1 target의 range planner 재사용

**컨텍스트:** head가 target과 같은 방식으로 prompt를 순회하도록 같은 분할 규칙이 필요하다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| drafter 안에 고정 청크 상수 | 단순 | target의 `MLXCEL_PREFILL_CHUNK` 처리와 어긋남 |
| drafter 전용 planner | 자체 완결 | 동기화할 분할 규칙이 하나 더 생김 |
| **선택: `mtp_prefill_ranges(0, p, PrefillChunk::process_default(), None)`** | target 및 Gemma 4 MTP와 같은 규칙, chunk 0과 짧은 prompt는 range 하나로 수렴 | drafter가 `gemma4_mtp_target.rs`의 함수에 의존 |

**선택 이유:** head의 accept 경로가 비어 있지 않은 cache에서 multi-token forward를 이미 실행하므로, cache offset이 RoPE 위치와 mask를 range 사이에 그대로 전달한다. `set_seed`에는 마지막 range의 출력만 들어간다.

**트레이드오프:** 분할이 다르면 KV의 마지막 비트가 달라지므로(`mtp_prefill_ranges` 위 주석의 주의 사항), 청크 seed는 단일 패스 seed와 같지 않고 가깝기만 하다. 그래서 청크 경우의 기준은 1e-4 허용 오차이고 비트 동일 기준은 range가 하나인 경우에만 적용한다.

### 3.2 decline 메시지를 하나의 helper로 이동

**컨텍스트:** 두 호출처(CLI, bench)가 같은 거부 메시지를 출력해야 한다.

**선택 이유:** `check_mellum_mtp_allowed(target, block_size) -> Result<(), String>`가 `mtp_exactness_allows`를 감싸고 메시지를 소유한다. CLI는 오류를 `anyhow!`로, bench는 `MTP bench: {reason}`으로 바꾼다. bench는 drafter 로드 전에 호출하므로 decline된 조합은 drafter IO를 쓰지 않는다. 서버는 자체 호출의 reason을 계속 로그로 남긴다.

**트레이드오프:** 서버 경로는 helper를 쓰지 않으므로 서버 문구가 CLI와 달라질 수 있다.

### 3.3 거의 같은 `prefill_chunked` 본문 두 개 유지

**선택 이유:** Mellum과 Nemotron-H head는 오류 문구와 `clear_runtime_state`가 shape 검사보다 앞이냐 뒤냐가 다르다. 합치려면 `forward_hidden_stack`과 `set_seed`에 대한 trait이 필요해 변경 대비 표면이 커진다. 비용은 range 루프를 고칠 때 두 곳을 고쳐야 한다는 점이다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
prefill_from_target_hidden: forward_hidden_stack(p개 위치 전체) -> set_seed

[After]
prefill_from_target_hidden -> prefill_chunked(chunk = process_default)
   ranges = mtp_prefill_ranges(0, p, chunk, None)
   range마다: hidden slice, forward_hidden_stack(shifted[range], piece)
   set_seed(마지막 range의 출력)
```

range가 하나(`range.len() == p`)이면 slice를 건너뛰고 원래 hidden 배열을 넘기며, 이것이 해당 경우를 예전 경로와 비트 단위로 같게 유지한다.

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/models/mellum_mtp_drafter.rs` | `prefill_chunked`, `check_mellum_mtp_allowed` |
| `src/models/nemotron_h_mtp_drafter.rs` | `prefill_chunked` |
| `src/commands/generate.rs` | CLI가 공용 decline helper 사용 (인라인 12줄 제거) |
| `src/bin/speculative_bench.rs` | `run_mtp`가 drafter 로드 전에 decline 적용 |
| `src/models/mellum_mtp_drafter_tests.rs`, `nemotron_h_mtp_drafter_tests.rs` | 단일 range 비트 동일, 청크 허용 오차, 과대 block size |

### 4.3 데이터 모델 변경

없음.

---

## 5. 학습 포인트

### 5.1 테스트 안에 이전 동작을 고정

**개념:** 비트 동일 주장은 독립된 기준과 비교할 때만 의미가 있다.

**이 PR에서의 적용:** 각 테스트 파일의 `prefill_single_pass`가 #3900 이전 본문(prompt 전체에 대한 `forward_hidden_stack` 한 번, 그 뒤 seed)을 다시 구현한다. 단일 range 테스트는 인자만 바꾼 `prefill_chunked`가 아니라 이 기준과 비교하므로, 새 경로의 버그가 스스로 상쇄되지 않는다.

### 5.2 같은 입력에서 같다는 것이 분할이 달라도 같다는 뜻은 아니다

**개념:** matmul 위주의 forward를 나누면 누적 순서가 바뀌어 KV의 낮은 비트가 달라진다.

**이 PR에서의 적용:** range가 하나인 경우는 비트 동일, 여러 개인 경우는 1e-4 이내로 검증한다. 실제 체크포인트 실행은 이 차이가 출력 텍스트를 바꾸지 않는다는 종단 확인을 더한다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| `mtp_prefill_ranges` | 시작 위치, 길이, `PrefillChunk`로 prefill range를 계획 | 공유하는 분할 규칙 |
| `PrefillChunk::process_default()` | `MLXCEL_PREFILL_CHUNK` 또는 기본값의 청크 크기, 0이면 분할 안 함 | head의 분할 방식을 결정 |
| `forward_hidden_stack` | 토큰과 hidden 쌍에 대한 head의 forward | range마다 한 번 호출 |

### 관련 PR/이슈
- 이슈 #3900: 이 작업, PR로 종료
- PR #3868, PR #3869: 후속 항목을 이 PR이 닫는 drafter
- 이슈 #3878: batched verify, 이 PR 범위 아님
- 이슈 #3260, #3263: Nemotron-H와 Mellum MTP 원 요청

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 6 |
| 추가 줄 | +305 |
| 삭제 줄 | -48 |
| 추가 테스트 | 5 (Mellum 3, Nemotron-H 2) |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 성능 | 2 | head 두 개의 drafter prefill 청크 분할 |
| 코드 품질 | 2 | 공용 decline helper, bench gate |
| 테스트 | 2 | 두 drafter 테스트 파일에 새 테스트 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `fab61fdbe` | update | chunk MTP drafter prefill and gate the bench on Mellum's decline |
| `ae1d95b88` | merge | origin/main (로컬 merge 커밋) |

---

## 8. 후속 조치

### 완료 필요
- [ ] 긴 prompt에서 변경 전후 peak 메모리를 측정한다 (이슈의 세 번째 체크박스). 로드 시점 수치 22.63 GB만 기록되었다.
- [ ] GPU lock이 비면 Nemotron-H 실제 체크포인트(약 70 GB pack)를 실행하고 청크 분할 유무에 따른 텍스트를 비교한다.

### 모니터링 필요
- 긴 prompt에서 chunk 512 대 chunk 0의 drafter decode tok/s를, 유휴 GPU에서 3회 이상 반복해 측정한다. 이번의 경합 중 단일 실행(16.35 / 5.56 / 18.21 tok/s)은 차이에 대해 아무것도 말해 주지 않는다.

### 향후 개선 사항
- 세 번째 head가 필요해지면 range 루프를 하나로 공유한다.
- 서버 경로도 `check_mellum_mtp_allowed`를 호출해 세 곳이 문구를 공유하게 한다.
- 미실행: Metal.

---

## 부록

### A. 테스트 결과
- gpu-lock 아래 `--test-threads=1`: `mellum` 30 통과, `nemotron_h` 114 통과 및 3 ignored.
- 새 테스트: 단일 range seed가 독립 단일 패스 기준과 비트 동일, 청크 seed가 단일 패스와 1e-4 이내, decline helper가 `MAX_BLOCK_SIZE + 1` 거부.
- Clippy `-D warnings`: 통과 (main을 병합한 브랜치에서 orchestrator gate). 같은 게이트에서 `mellum` 30, `nemotron_h` 114 (3 ignored), `drafter_loader` 5, `speculative_burst` 75 모두 통과.

### B. 성능 벤치마크
2.2 참조. 경합 중 GPU의 단일 실행이며 속도 주장은 하지 않는다.

### C. 참고 자료
- 이슈 #3900과 #3905의 PR 본문
- `TECHNICAL_REPORTS/0.10/3868-mellum-mtp-drafter-20261210.en.md`, `3869-nemotron-h-mtp-drafter-20261210.en.md`
