# PR #3883: GLM-5 Next sparse layer cache 사전 할당과 kv_arch 크기 산정

**작성일**: 2026-12-11
**리뷰어**: -
**상태**: 완료 (#3880을 닫음)
**언어**: Rust
**위험도**: Low (in-place 쓰기는 검증된 `KVCache` 방식을 재사용. `mlxcel-core`의 공용 변경은 기존 증가 코드의 이동)

## 요약

GLM-5 Next sparse layer는 decode 토큰마다 latent 기록 전체와 pooled indexer key를 concatenate했다. 이제 둘 다 256행씩 커지는 버퍼에 보관하고, layer 자신의 마지막 쓰기가 그 버퍼를 만들었을 때는 새 행을 in-place로 쓴다. 증가 코드는 기존 `KVCache` 방식을 `mlxcel_core::cache::step_rows`로 옮긴 것이며, 양자화된 MLA latent도 이제 이를 쓴다. `kv_arch`에 `glm5_next` arm이 생겨, 메모리 추정이 45개 layer 전부를 DeepSeek-V2 per-head K/V로 계산하지 않게 되었다. GLM-5.3-Flash-4bit(M3 Ultra)에서 16k context decode가 1.3% 빨라지고 decode 후 allocator cache가 17.8 GB에서 14.6 GB로 줄었다. 2k에서는 두 빌드가 같다.

---

## 1. 문제 정의

### 1.1 배경

#3867이 추가한 GLM-5 Next의 sparse NoPE MLA layer는 `[1, S, kv_lora_rank]` latent를, 자체 indexer를 돌리는 layer는 `[1, S / index_kpool, index_head_dim]` pooled key를 추가로 보관한다. 둘 다 layer의 recurrent slot에 있었고 step마다 `concatenate`로 커졌다. #3867의 보안 및 성능 리뷰가 두 가지 결과를 기록했고, #3880으로 등록되었다.

### 1.2 기존 문제점

- **decode 토큰마다 O(S) 복사.** concatenation은 매 step 기록 전체를 복사한다. GLM-5.3-Flash 16k context에서 11 layer x 16384 x 512 x 2 바이트, 토큰당 176 MiB이며, step마다 대체된 버퍼가 allocator cache에 남는다.
- **잘못된 메모리 추정.** `kv_arch`는 config의 `kv_lora_rank`를 보고 GLM-5 Next를 DeepSeek-V2 decompressed 분기로 보내 45개 layer 전부를 토큰당 per-head K/V 64행으로 계산했다. 실제로는 34개 KDA layer는 고정 크기 상태이고 11개 sparse layer만 커진다.
- **세 번째 증가 방식이 생길 참이었다.** `KVCache`와 양자화 MLA latent가 각자 다른 방식으로 버퍼를 키웠고, GLM 전용 구현이 세 번째가 될 뻔했다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| in-place 쓰기가 prompt-cache snapshot과 공유하는 버퍼를 오염 | High | Low (#1959와 같은 증명. snapshot과 restore가 복사하므로 복원된 slot은 새 array id를 가진다) |
| offset이 버퍼를 넘는 복원 상태가 서버 forward에서 panic | Medium | `21cb0ba3b`에서 수정 (오류로 거절) |
| 오래된 in-place marker가 교체된 버퍼를 `nbytes` 밖에서 붙잡음 | Low | `21cb0ba3b`에서 수정 |
| 정렬되지 않은 chunk tail만큼 `kv_arch`가 과소 추정 | Low | 수용 (sparse layer당 최대 `step - 1`행, 11개 layer 합계 약 3 MB. `KVCache`도 같다) |

---

## 2. 기술 검토

### 2.1 보안

| 이슈 | 심각도 | 상태 |
|------|--------|------|
| `StepRows::append`는 `prev <= capacity`를 assert한다. offset이 slot보다 많은 행을 주장하는 recurrent 상태(토큰 수와 맞지 않는 snapshot)가 서버 forward 안에서 panic했다 | Medium | `21cb0ba3b`에서 수정: `LayerCache::take`가 tensor를 꺼내기 전에 step 단위 slot마다 offset과 비교하고 오류를 반환하며, 상태는 그대로 둔다 |
| `RecurrentState::put`이 restore로 slot이 교체된 뒤에도 marker를 유지 | Low | `21cb0ba3b`에서 수정: `put`이 marker를 버린다 |

리뷰에서 CRITICAL이나 HIGH 이슈는 없었다. in-place 쓰기는 `KVCache::inplace_marker`와 같은 이유로 안전하다. 버퍼가 owner의 마지막 쓰기가 만든 array이고 행이 정확히 그 쓰기의 길이 위치에 놓일 때만 in-place로 쓴다. 버퍼를 함께 가진 다른 holder의 유효 길이는 marker 길이 이하이므로 in-place로 쓰는 행은 그 holder에게 여분이다. recurrent layer는 rewind를 지원하지 않으므로 살아 있는 marker 아래에서 offset을 낮추는 경로가 없다.

### 2.2 성능

GLM-5.3-Flash-4bit, M3 Ultra, `mlxcel-bench-decode -n 64 --ignore-eos`, 이전(`dd7e845e5`)과 이후(`4f42606ee`)를 하나의 GPU lock 구간에서 교대로 실행(`docs/benchmark_results/glm5-next-sparse-cache-m3ultra-2026-12-11.md`):

| 프롬프트 토큰 | 이전 (tok/s) | 이후 (tok/s) |
|---|---|---|
| 2048, 한가한 호스트 (round 2) | 4.54, 4.53 | 4.53, 4.54 |
| 16384 | 4.45, 4.50 | 4.53, 4.54 |

16k에서 이후 두 번이 모두 이전 두 번보다 빠르다(평균 4.535 대 4.475 tok/s). 제거된 복사는 약 0.2 ms의 메모리 대역폭으로, 288-expert MoE와 34개 KDA layer가 지배하는 220 ms step에 비해 작으므로 이득도 작다. 이 복사는 context에 비례해 커진다. step마다 대체된 기록 버퍼가 남지 않으므로 16k에서 decode 후 allocator cache가 17.8 GB에서 14.6 GB로 떨어졌다. phase peak는 거의 같다(211.83에서 211.76 GB). 2k 이후 실행 중 하나(4.36)는 `cargo` 빌드 두 개와 겹쳐서 판단에서 제외했다. prefill은 변하지 않았다.

### 2.3 호환성 및 의존성

- **Breaking Changes**: 없음. layer 상태는 같은 이름의 recurrent slot을 유지하고, 버퍼가 유효 길이 뒤에 여분의 행을 가질 뿐이다.
- **설정**: `docs/environment-variables.md`에 GLM-5 Next sparse 버퍼가 `MLXCEL_KV_INPLACE_WRITE`에 설명된 것과 같은 검증된 in-place 쓰기를 쓴다는 내용을 추가했다.
- **새 의존성**: 없음.
- **공용 코드**: `latent_quant.rs`가 이제 `grow_rows` / `write_rows`로 커지며(-25 / +7 라인), 회귀 테스트가 있다.

### 2.4 코드 품질

- **테스트 커버리지**: `glm5_next` parity 테스트는 그대로 통과. 새 step 증가, step 경계의 decode 대 prefill, layer-state 테스트(`glm5_next_cache_tests.rs`). snapshot 공유 안전성을 포함한 `step_rows_tests.rs`. 공개 GLM-5.3-Flash `config.json`으로 2048과 16384 토큰에서 검사하는 `kv_arch_glm5_next_tests.rs`.
- **검증 메모**: 후속 커밋 `21cb0ba3b`은 benchmark가 GPU lock을 잡고 있어 커밋 시점에 새 테스트를 컴파일만 하고 실행하지 못했다고 기록한다. PR test plan은 merge 전에 `glm5_next`와 `cache::` 실행이 통과했다고 적는다.

---

## 3. 기술적 선택과 그 이유

### 3.1 GLM 전용 구현 대신 `KVCache` 증가 방식을 `step_rows`로 이동

**맥락:** sparse 버퍼는 `KVCache`가 아니라 recurrent slot에 있으므로 `KVCache`를 그대로 쓸 수 없다.

**검토한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| `concatenate` 유지 | 변경 없음 | 토큰마다 O(S) 복사와 allocator 부담 |
| latent를 `KVCache`에 저장 | cache 타입 재사용 | GLM의 layer 상태는 전부 recurrent이고 scheduler 소유. pooled key는 토큰 속도의 1/`index_kpool`로 커진다 |
| GLM 내부 사전 할당 | 범위가 좁음 | `KVCache`, `latent_quant` 옆에 세 번째 증가 방식 |
| **선택: `mlxcel_core::cache::step_rows` (`grow_rows`, `write_rows`, `StepRows`)** | 세 사용처에 방식 하나 | `mlxcel-core`를 건드림 |

**근거:** `grow_rows`는 추가분을 `step` 행 단위로 올림해 버퍼를 늘리고, `write_rows`는 여분 행에 쓰며, `StepRows`는 step 사이에 버퍼와 in-place 증명을 함께 들고 간다. 양자화 MLA latent도 같은 helper로 옮겼으므로 앞으로 증가 로직을 고칠 때 한 곳만 고치면 된다.

### 3.2 in-place 증명을 snapshot 상태와 `nbytes` 밖, `RecurrentState`에 보관

**맥락:** #1959의 in-place 쓰기는 owner의 마지막 쓰기가 만든 array에 대한 handle이 필요하다. 이 handle이 snapshot 상태에 들어가면 snapshot이 그것을 들고 다니고 메모리 accounting이 버퍼를 두 번 센다.

**근거:** `StepRows`는 step 사이 보관을 위해 `(buffer, marker)`로 나뉘고, marker는 slot 옆 `RecurrentState`에 있다. prompt-cache snapshot에서 복원된 상태는 새 array id를 가지므로 증명에 실패하고, 복사하는 `slice_update`를 한 번 거친 뒤 다음 토큰부터 다시 in-place로 쓴다. slot이 교체되면 `put`이 marker를 버리므로 오래된 marker가 대체된 버퍼를 붙잡지 못한다.

### 3.3 assert 대신 불일치하는 복원 상태를 거절

**근거:** `StepRows::append`는 호출자의 유효 길이가 버퍼에 맞는다고 assert한다. layer가 직접 만든 상태에서는 성립하지만 토큰 수와 맞지 않는 복원 snapshot에서는 성립하지 않는다. tensor를 꺼내기 전에 `LayerCache::take`에서 step 단위 slot을 모두 검사하면 서버 스레드 panic이 오류로 바뀌고 상태는 그대로 남는다.

### 3.4 `kv_arch`에서는 커지는 것만 토큰 단위로 계산

**근거:** `glm5_next` arm은 토큰마다 모든 sparse layer의 `kv_lora_rank` latent와, 자체 indexer가 있는 layer마다 `index_head_dim / index_kpool`의 pooled key를 청구하고, `sum_groups`를 통해 `KV_CACHE_ALLOC_STEP`으로 올림한다. 고정 상태는 sequence당 한 번 청구한다. 각 KDA layer의 float32 `[H, D, D]` 상태와 `[K - 1, 3 * H * D]` conv window, indexer layer의 대기 pool 행(최대 `index_kpool - 1`)이다. Raon-1의 RDA 상태를 계산하는 방식과 같다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[이전]
decode 토큰 -> latent = concatenate(latent, row)          O(S) 복사, 이전 버퍼는 allocator cache로
            -> pooled = concatenate(pooled, new_pool)

[이후]
decode 토큰 -> StepRows::append(row, prev = offset)
                 공간 있음, marker가 자기 쓰기 증명 -> in-place 행 쓰기
                 공간 있음, 증명 없음 (복원, 공유)  -> 복사하는 slice_update 한 번
                 공간 없음                          -> grow_rows로 256행 증가
            marker는 RecurrentState에 보관 (snapshot 안 됨, nbytes에 없음)
kv_arch: glm5_next arm = 토큰당 (latent + pooled/kpool) x sparse layer
                       + sequence당 (KDA 상태 + conv window + 대기 pool 행)
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/lib/mlxcel-core/src/cache/step_rows.rs` | `grow_rows`, `write_rows`, `StepRows`, in-place marker |
| `src/lib/mlxcel-core/src/cache/latent_quant.rs` | 공용 helper 사용 |
| `src/lib/mlxcel-core/src/cache/layer_state.rs` | `RecurrentState`의 marker 보관, `put`에서 제거 |
| `src/models/glm5_next_sparse_cache.rs`, `glm5_next_attention.rs`, `glm5_next.rs` | sparse latent와 pooled key를 `StepRows`로, `LayerCache::take`의 offset 검사 |
| `src/execution/kv_arch_glm5_next.rs`, `kv_arch.rs` | `glm5_next` 크기 산정 arm |
| `docs/benchmark_results/glm5-next-sparse-cache-m3ultra-2026-12-11.md` | 이전과 이후 측정 |

### 4.3 데이터 모델 변경

없음. snapshot 내용의 의미는 같고, 버퍼가 유효 길이 뒤에 여분 행을 가질 수 있다.

---

## 5. 학습 포인트

### 5.1 증명이 있으면 functional update와 in-place 쓰기가 공존할 수 있다

**개념:** MLX의 `slice_update`는 functional이라 다른 holder가 버퍼를 공유하면 복사한다. in-place 쓰기는 대상 행을 유효하다고 보는 holder가 없음을 쓰는 쪽이 증명할 수 있을 때만 안전하다.

**이 PR에서의 적용:** 증명은 owner의 마지막 쓰기가 만든 array에 대한 두 번째 handle과 그 직후의 길이다. 버퍼가 아직 그 array이고 행이 그 길이 위치에 놓이면, 그 행은 다른 누구에게도 유효한 적이 없었다.

### 5.2 step당 작은 절약도 메모리에는 의미가 있다

**개념:** 복사 제거로 얻는 처리량은 그 복사가 step에서 차지하는 비중에 비례하고, allocator 부담은 각 step이 남기는 것에 비례한다.

**이 PR에서의 적용:** 복사는 220 ms step 중 0.2 ms라 16k에서 tok/s는 1.3% 움직였지만 allocator cache는 3.2 GB 줄었다. 두 효과 모두 context에 따라 커진다.

---

## 6. 추가 학습 자료

### 핵심 용어
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| Step 증가 | 버퍼를 고정 행 단위로 늘리고 여분 행을 채움 | 토큰당 concatenation을 대체 |
| In-place marker (#1959) | 단일 행 쓰기가 MLX 복사를 건너뛰어도 된다는 증명 | decode 쓰기를 O(1)로 |
| `kv_arch` | 아키텍처별 KV와 상태 메모리 추정기 | scheduler와 admission 크기 산정 |

### 관련 PR/이슈
- Issue #3880: 이 작업. 이 PR이 닫음.
- PR #3867: GLM-5 Next. 그 리뷰가 concatenation 비용과 accounting 공백을 기록했다.
- Issue #1959: 여기서 재사용한 in-place 쓰기 증명.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 16 |
| 추가 라인 | +1338 |
| 삭제 라인 | -107 |
| 추가 테스트 | `step_rows_tests.rs`, `glm5_next_cache_tests.rs`, `kv_arch_glm5_next_tests.rs`, `glm5_next_tests.rs` 수정 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 성능 | 1 | in-place 행 쓰기를 하는 step 단위 sparse 버퍼 |
| 리팩터링 | 1 | 공용 `step_rows` helper, `latent_quant`를 그 위로 이동 |
| 기능 | 1 | GLM-5 Next용 `kv_arch` arm |
| 수정 | 1 | 불일치 복원 상태 거절, 오래된 marker 제거 |
| 문서 | 2 | 벤치마크 기록, `MLXCEL_KV_INPLACE_WRITE` 항목에 GLM-5 Next sparse 버퍼 명시 |

### 관련 커밋
| 해시 | 타입 | 메시지 |
|------|------|--------|
| `4f42606ee` | perf | preallocate sparse-layer caches and size them in kv_arch |
| `21cb0ba3b` | fix | refuse sparse states whose offset outruns their buffer |
| `53b7cc262` | docs | add GLM-5 Next sparse-cache decode benchmark for #3880 |
| `e39b3a03b` | merge | origin/main |

---

## 8. 후속 조치

### 필수
없음.

### 모니터링 필요
- 제거된 복사가 커지는 16k 이상 context에서의 decode tok/s와 allocator cache.

### 향후 개선
- indexer의 `astype(pooled, FLOAT32)`가 여전히 decode step마다 모든 pooled 행을 복사한다. 16k에서 indexer layer당 약 2 MiB이며 기존부터 있던 비용이다. pooled key를 float32로 저장하거나 activation dtype으로 점수를 계산하면 없앨 수 있다.
- `act_bytes`는 config에서 dtype을 읽는다. config에 float32를 선언하지 않은 float32 체크포인트는 실제 크기의 절반으로 추정된다.

---

## 부록

### A. 테스트 결과
- `cargo test --lib glm5_next`: parity 테스트와 새 step 증가, step 경계, layer-state 테스트 통과.
- `cargo test --lib execution::kv_arch`: GLM-5.3-Flash config fixture로 2048과 16384 토큰.
- `cargo test -p mlxcel-core --lib cache::`: snapshot 공유 안전성을 포함한 `step_rows` 테스트와 `latent_quant` 회귀 테스트.
- 두 crate에 clippy `--lib --tests -D warnings`, `cargo fmt --check`: 통과.

### B. 성능 벤치마크
2.2절과 `docs/benchmark_results/glm5-next-sparse-cache-m3ultra-2026-12-11.md` 참고. 단일 호스트에서 적은 횟수.

### C. 참고 자료
- Issue #3880과 #3883의 PR 본문 및 리뷰 코멘트.
