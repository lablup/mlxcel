# 기술 보고서: PR #3870 - 비동기 외부 prefix 복원, donation, 제한된 SSD 오프로드

**작성일**: 2026-12-10
**상태**: 후속 조치 필요 (작성 시점에 open draft, #3699 종료 예정, 수용 기준 체크박스 하나는 메인테이너 판단 대기)
**언어**: Rust
**위험도**: 중간 (스케줄러의 새 admission/donation 경로, 새 디스크 신뢰 표면, `--external-prefix-dir`을 주지 않으면 비활성)

## 요약

이 PR은 ADR 0011 외부 prefix 계약을 서빙 스케줄러에 연결한다. `--external-prefix-dir DIR`을 주면 프롬프트 prefix가 로컬 eviction과 프로세스 재시작 후에도 살아남는다. donation 시점에 전체 chunk를 비공개 디렉터리에 쓰고, admission 시점에 저장소가 확장할 수 있는 요청은 parking한 뒤 워커가 빠진 chunk를 읽고 스케줄러 경계 한 곳에서 attach한다. Qwen2.5-0.5B bf16, C = 256, N = 526 토큰(512 공유)에서 두 번째 프로세스는 526 대신 14 토큰만 prefill했고 greedy 토큰은 16개 모두 동일했다. 실행 전에 선언한 로그확률 허용치(0.5)는 단일 패스 cold 실행 대비 충족하지 못했다(최대 차이 0.875). 그러나 512 + 14로 분할한 cold 실행 및 로컬 prompt-cache hit 대비 차이는 정확히 0.0이므로, 원인은 복원이 아니라 prefill 분할이다. 수용 기준 체크박스는 메인테이너가 판단하도록 비워 두었다.

---

## 1. 문제 정의

### 1.1 배경

#3698이 외부 prefix 계약(ADR 0011)을 정의했다: identity, key chain, shard 레이아웃, adapter trait. #3699는 서빙 쪽을 요구한다: admission 시 복원, donation 시 게시, 그리고 스케줄러가 저장소를 기다리지 않는 구체적 tier(로컬 SSD) 하나.

### 1.2 기존 문제점

- **prefix가 로컬 eviction과 함께 사라진다.** 프롬프트 캐시와 block pool은 prefix를 디바이스 메모리에만 둔다. eviction이나 재시작이 일어나면 이미 계산한 프롬프트를 전부 다시 prefill해야 한다.
- **저장소 지연이 decode에 닿으면 안 된다.** 읽기와 쓰기는 수 ms에서 수 초가 걸린다. 스케줄러 스레드의 동기 조회는 실행 중인 모든 시퀀스를 멈춘다.
- **공유 디렉터리는 공격 표면이다.** shard 파일은 KV 상태가 되는 바이트다. 다른 계정이 쓰거나 교체하거나 링크로 디렉터리 밖을 가리킬 수 있으면, 서버에 임의의 캐시 내용을 주입하거나 정리 작업이 다른 곳의 파일을 지우게 만들 수 있다.
- **identity가 정확해야 한다.** prefix는 가중치, 토크나이저, 템플릿, 어댑터, namespace, KV 원소 타입이 모두 같을 때만 재사용할 수 있다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 복원된 KV가 계산된 KV와 다름 | 높음 | 낮음 (chunk별 체크섬, 키에 geometry와 identity 결합, cold 실행과 체크포인트 비교) |
| 복원이 지연되거나 decode를 굶김 | 높음 | 낮음 (제한된 staging, deadline, 큐 adoption을 버리기 전에 reservation 반납) |
| tier를 켜면 admit된 요청이 queue-full 오류가 됨 | 중간 | 낮음 (parking된 요청도 prefill 큐 한도에 포함되고 용량 검사 없이 복귀) |
| 디렉터리 교체 또는 링크 추적 | 높음 | 하드닝 후 낮음 (소유자, 상위 디렉터리 권한, no-follow 검사, 2.1 참고) |
| 디스크 증가 | 중간 | 낮음 (LRU quota, TTL, 재시작 시 정리) |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

저장소 디렉터리는 운영자 입력이며, 내용은 검증 후에만 신뢰한다.

- 디렉터리는 0700, 파일은 0600. 디렉터리는 서버 사용자 소유여야 하고, 디렉터리와 모든 상위 디렉터리가 group 또는 other 쓰기 가능이면 안 된다. `/tmp` 같은 root 소유 sticky 상위 디렉터리는 허용한다. 상위 디렉터리 검사에 `hf_cache_trust::component_refusal`을 재사용한다(`pub(crate)`로 변경, 동작은 그대로).
- 저장소의 하위 디렉터리는 실제 0700 디렉터리여야 하며, 정리 작업은 링크를 따라가지 않는다.
- 읽기는 기대하는 shard 객체 크기로 제한한다(`MAX_CHUNK_BYTES`는 256 MiB). 거대한 파일로 바꿔치기해도 메모리를 고갈시킬 수 없다.
- writer는 자기가 만든 shard만 삭제하고, shard가 없는 manifest는 commit을 거부한다.
- 검사는 저장소를 열 때 실행된다. open 이후의 교체는 읽을 때마다 다시 검사하지 않고, 대신 읽기를 체크섬 검증과 크기 제한으로 막는다.

| 이슈 | 심각도 | 상태 |
|------|--------|------|
| 코드 리뷰 라운드의 HIGH 2건: 복귀한 parked 요청이 queue-full로 거절되는 문제, 취소된 writer가 동시 writer가 만든 shard를 지우는 문제 | 높음 | 수정 (`keep a parked request's queue slot for its return`, `harden the filesystem tier against concurrent writers`) |
| 보안 라운드의 HIGH 2건: 정리 작업이 저장소 밖으로 링크를 따라가고 다른 계정 소유 디렉터리를 받아들이던 문제, 스케줄러 스레드의 체인 해싱이 64k 토큰에서 약 156 ms 걸리던 문제(현재 약 20 ms) | 높음 | 수정 (`stop the SSD tier from following links out of its dir`, `cut per-token hashing from external prefix chain derivation`) |
| 다른 계정이 교체할 수 있는 상위 디렉터리 | 높음 | 수정 (`refuse SSD tier paths another account could swap`) |
| prompt-cache digest 재작성의 `unsafe` | 중간 | 제거 (`hash tokens through a stack buffer, not unsafe`) |
| shard 파일의 무제한 읽기 | 중간 | 수정 (기대 객체 크기로 읽기 제한) |

### 2.2 성능 관점

GB10, `mlxcel-server`, Qwen2.5-0.5B-Instruct-bf16, C = 256, pool block 32, greedy, 새 토큰 16개, writer 프롬프트와 512 토큰을 공유하는 reader 프롬프트 N = 526. 전체 근거는 https://github.com/lablup/mlxcel/issues/3699#issuecomment-7566798198 에 있다.

| 항목 | Cold | 프로세스 B (디스크에서 복원) |
|------|------|------------------------------|
| 실행한 prefill 토큰 | 526 | 14 |
| 채택한 외부 토큰 | 해당 없음 | 512 |
| 로컬 hit 토큰 | 0 | 0 |
| 저장소에서 읽은 바이트 | 해당 없음 | 6,291,456 |

같은 실행의 다른 결과:

- 정확히 같은 프롬프트(N = 512): 480 attach(`whole_prompt_reuse_cap`이 마지막 토큰을 남기고 32 토큰 block으로 내림), 512 대신 32 prefill, 로그확률 최대 차이 0.375.
- 같은 디렉터리에 다른 namespace: 조회 miss, 526 토큰 prefill, cold와 같은 토큰.
- 두 프로세스에 걸친 chat 경로(프롬프트 487 토큰): 256 attach, 231 prefill, 동일한 내용.

남아 있는 스케줄러 쪽 비용: chain 유도는 여전히 스케줄러 스레드에서 실행되고(한 패스로 재작성한 뒤 64k 토큰에서 약 20 ms), donation은 레이어마다 sync한다. `PromptCacheKey::digest`는 이제 4 KiB 스택 버퍼로 해시하며 토큰별 해시와 바이트 단위로 동일하다(테스트로 확인). 모든 요청의 키에서 토큰마다 `update`를 호출하던 비용이 사라진다.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 없음. 플래그를 주지 않으면 모든 hook은 실행되지 않는 분기 하나다.
- **새 의존성**: 없음.
- **호환성**: shard는 pool 자체의 16비트 word를 담으므로 layout fingerprint가 pool 원소 타입을 결합하고, float16 pool과 bfloat16 pool은 키를 공유하지 않는다(ADR 0011에 기록). 양자화 KV, dense backend, 캐시 비활성, block의 배수가 아닌 chunk 크기는 CLI 오류다. 모델 family, 런타임 LoRA, 노드 역할은 로드 후에야 알 수 있으므로 load 실패 관례를 따른다: 로그를 남기고, 프로세스는 살아 있는 채 추론은 501로 응답한다.
- GB10 CUDA만 실행했다. Metal과 Qwen2.5 bf16 및 작은 float16 Llama fixture 외의 family는 실행하지 않았다.

### 2.4 코드 품질 관점

- **테스트 커버리지**: `distributed::external_prefix` 53개, `scheduler::external_prefix` 17개, 그리고 `scheduler::block_reclaim`, `batch::queue`, `prompt_cache::key`, `hf_cache_trust`와 인접한 스케줄러, CLI, route 테스트가 GB10에서 모두 통과했다. clippy `-D warnings`와 `cargo fmt --check`도 통과했다. 전체 lib 테스트는 실행하지 않았다.
- **기술 부채**: 8절의 제한 사항만큼 증가했다.

---

## 3. 기술적 선택과 그 이유

### 3.1 요청을 parking하고, 워커에서 복원하고, 한 경계에서 attach

**컨텍스트:** 스케줄러 스레드는 저장소를 기다리면 안 되고, 복원은 여러 방식으로 실패할 수 있다.

| 옵션 | 장점 | 단점 |
|------|------|------|
| admission에서 동기 읽기 | 단순 | 실행 중인 모든 시퀀스를 멈춤 |
| 워커가 pool block에 직접 읽기 | staging 복사 없음 | 워커가 스케줄러 소유의 디바이스 상태를 건드림 |
| **선택: generation, deadline, reservation으로 parking, 워커는 제한된 호스트 staging을 채움, 스케줄러 스레드에서 attach** | 스케줄러가 막히지 않음, 상태 변경 지점이 하나 | 호스트 복사 추가, parking된 요청 회계 필요 |

**선택 이유:** admission은 로컬 hit를 유지하고, 저장소가 최소 한 block 확장할 수 있을 때만 요청을 parking한다. 워커는 로컬 경계 이후의 chunk만 읽는다. 검증된 바이트는 스케줄러 경계 한 곳에서 로컬 hit 뒤에 이어 붙여 evaluate한 다음 offset을 옮긴다. 취소, timeout, 손상, 용량 상실이 생기면 요청은 admission이 만든 그대로 큐에 들어가므로 모든 실패는 일반 prefill로 귀결된다. generation은 이미 다른 상태로 넘어간 요청에 대한 늦은 완료를 막는다.

**트레이드오프:** parking된 요청은 prefill 큐 한도에 포함되고 용량 검사 없이 복귀한다. tier는 요청을 최대 restore timeout(기본 1000 ms)만큼 지연시킬 수 있지만 queue-full 오류로 바꾸지는 않는다.

### 3.2 큐 adoption보다 reservation을 먼저 반납

**컨텍스트:** 임시 block reservation이 복원을 보호하지만, 메모리 압박 시 decode가 우선권을 가져야 한다.

**선택 이유:** reservation은 reclaimer의 reserved block에 포함되며, 큐에 있는 adoption을 버리기 전에 반납된다. 차가운 로컬 항목은 전과 같이 해제되고, 게시된 사본은 계속 조회할 수 있다. 이것이 tier의 목적이다.

### 3.3 파일시스템 레이아웃: temp, fsync, rename, manifest 마지막

**컨텍스트:** 여러 프로세스가 한 디렉터리를 공유하고 어느 시점에서든 죽을 수 있다.

**선택 이유:** 각 shard는 temp 파일에 쓰고 fsync한 뒤 rename한다. manifest는 마지막에 hard link하고 절대 교체하지 않으므로, manifest를 본 reader는 완전한 shard를 본다. 같은 chain의 두 writer는 수렴하거나 기존 항목을 덮어쓰지 않고 충돌한다. open 시 temp 파일과 manifest 없는 generation을 수거하고 손상된 chunk를 복구한다. 제거는 바이트 quota에 대한 LRU와 TTL로 한다.

**트레이드오프:** 가장 오래된 manifest부터 제거하므로, 한 chain보다 작은 quota는 쓰는 중인 chain의 루트를 제거할 수 있고, 저장소를 공유하는 프로세스는 각각 chunk 하나 정도 quota를 넘을 수 있다.

### 3.4 선언한 허용치를 바꾸지 않는다

**컨텍스트:** 0.5 nat 허용치는 체크포인트 서버를 띄우기 전에 정했다. 첫 실행은 이를 넘겼다.

**선택 이유:** PR은 허용치를 선언한 그대로 두고 미충족을 보고한다. 실행 전에 선언한 두 대조군이 원인을 가른다. 512 + 14로 분할한 cold 실행(`--prefill-chunk-size 512`)과 tier 없는 서버의 로컬 prompt-cache hit은 모두 복원 실행과의 차이가 0.0이고, 로컬 hit과 단일 패스 cold의 차이는 같은 0.875다. 기준을 분할을 맞춘 대조군에 대해 다시 써야 하는지는 메인테이너가 결정한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[이전]
admission -> 로컬 prompt cache / block pool -> prefill -> decode

[이후]
admission -> 로컬 hit
          -> 저장소가 1 block 이상 확장 가능?
               예: parking (generation, deadline, reservation)
                      -> PrefixWorker가 chunk를 읽음 -> 제한된 staging
                      -> 스케줄러 경계: attach + evaluate + offset 이동
                      -> 아니면 (취소, timeout, 손상, 용량): 일반 prefill
               아니오: prefill
donation -> 전체 chunk pin, eval, staging에 복사, unpin -> PrefixWorker
            (체크섬, 인코딩, 파일 I/O) -> 파일시스템 adapter
```

### 4.2 주요 코드 변경

- `src/distributed/external_prefix/`: `adapter.rs`(`PrefixAdapter` 경계), `fs_adapter.rs`, `fs_io.rs`, `fs_gc.rs`(SSD tier), `codec.rs`(shard 인코딩, 체크섬, 읽기 제한), `identity.rs`(가중치, 토크나이저, 템플릿, 어댑터 파일, namespace의 SHA-256), `worker.rs`와 `worker_jobs.rs`(읽기/쓰기 워커), `metrics.rs`.
- `src/server/batch/scheduler/external_prefix*.rs`: parking, 복원, attach, 게시 경로. `admission.rs`, `block_reclaim.rs`, `run_loop.rs`, `batch/queue.rs`에 hook이 있다.
- `src/server/prompt_cache/key.rs`: `PromptCacheKey::digest`가 4 KiB 스택 버퍼로 토큰을 해시하며 토큰별 해시와 바이트 단위로 동일하다.
- 표면: `--external-prefix-*` 플래그(`dir`, `namespace`, `chunk-tokens`, `quota-bytes`, `ttl-seconds`, `staging-bytes`, `restore-timeout-ms`, `max-pending-reads`, `max-pending-writes`, `weights-revision`), `mlxcel_external_prefix_*` 메트릭, `/v1/cache/stats`의 `external_prefix` 객체, `docs/server-features.md`.

### 4.3 데이터 모델 변경

디스크: 0700 디렉터리 아래에 chunk별 shard 객체와 generation별 manifest. v1 shard는 pool 자체의 16비트 word를 담고, 원소 타입은 layout fingerprint에 결합된다(ADR 0011).

---

## 5. 학습 포인트

### 5.1 계약 우선 tiering

**개념:** tier는 파일시스템이 아니라 adapter trait와 key chain으로 정의된다. `PrefixWorker::spawn`에 넘기는 `PrefixAdapter`가 #3700, #3701, #3703의 경계이며, 이 PR은 그중 어느 것도 구현하지 않는다.

**이 PR에서의 적용:** 스케줄러는 제한된 큐와 staging을 가진 워커만 본다. 저장소의 모든 실패 양상은 하나의 결과, 일반 prefill로 매핑된다.

### 5.2 manifest 마지막 게시

**개념:** 데이터를 쓰고 내구성을 확보한 뒤, 이를 보이게 하는 작은 레코드를 게시한다. manifest를 보지 못한 reader는 부분 쓰기도 보지 못한다.

**이 PR에서의 적용:** shard는 temp, fsync, rename. manifest는 마지막에 hard link하고 교체하지 않으며, shard가 없는 manifest는 commit을 거부한다.

### 5.3 미충족을 분리하는 대조군

**개념:** 허용치 미충족은 후보 원인을 가르는 대조군이 있어야 의미가 있다.

**이 PR에서의 적용:** 분할을 맞춘 cold 실행과 로컬 hit과의 비교로 차이가 복원이 아니라 prefill 분할을 따른다는 것을 보였다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| `whole_prompt_reuse_cap` | 마지막 프롬프트 토큰을 계산하도록 남기고 block으로 내림하는 한도 | 정확히 512 토큰 프롬프트가 480만 attach되는 이유 |
| manifest 마지막 commit | 데이터 뒤에 쓰는 가시성 레코드 | 크래시와 동시 writer 안전성 |
| Reservation | parking된 복원을 위한 임시 block 확보 | decode 우선권 유지 |

### 관련 PR/이슈
- 이슈 #3699: 이 작업. 이슈 #3698: 계약(ADR 0011).
- 이슈 #3700, #3701, #3703: `PrefixAdapter` 뒤의 추가 adapter, 여기서는 미구현.
- PR #3869: 이 폴더의 직전 리포트, 코드는 무관.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|----|
| 변경 파일 | 52 |
| 추가 라인 | +7172 |
| 삭제 라인 | -19 |
| 추가 테스트 | 70 (external_prefix 53, scheduler::external_prefix 17) 및 key, queue, CLI 테스트 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 기능 | 1 | 복원, 게시, SSD tier, 플래그, 메트릭, stats |
| 보안 | 5 | 소유자, 상위 디렉터리, no-follow, 동시 writer, 읽기 제한 |
| 성능 | 1 | 스택 버퍼 기반 chain 및 키 해시 |
| 문서 | 3 | ADR 0011, `docs/server-features.md`, `docs/environment-variables.md` |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| (14개 커밋) | feat/fix/refactor/docs/test | `feat(prefix): add external prefix restore, publication and SSD tier` 부터 `test(prefix): parse every documented --external-prefix flag through clap` 까지 |

---

## 8. 후속 조치

### 완료 필요
- [ ] 수용 기준에 대한 메인테이너 판단: 복원 대 단일 패스 cold의 로그확률이 선언한 0.5를 넘는다(최대 0.875, 31,312개 값 중 254개). 반면 분할을 맞춘 cold 실행 및 로컬 hit과는 정확히 같다.

### 알려진 제한
- `tokens_adopted_total`은 `drop_queued_adoption`이 나중에 버리는 attach도 센다. 로컬 prompt-cache hit 카운터와 같다.
- quota 제거는 가장 오래된 manifest부터 하므로, 한 chain보다 작은 quota는 쓰는 중인 chain의 루트를 제거할 수 있다. 저장소를 공유하는 프로세스는 각각 chunk 하나 정도 quota를 넘을 수 있다.
- chain 유도는 여전히 스케줄러 스레드에서 실행되고, donation은 레이어마다 sync한다.
- group 쓰기 가능한 상위 디렉터리 아래의 운영자 디렉터리(umask 002 환경)는 `chmod go-w` 안내와 함께 시작 시 거부된다.
- 미실행: 전체 lib 테스트, macOS/Metal, Qwen2.5-0.5B bf16과 float16 Llama fixture 외의 모델 family.

### 향후 개선 사항
- `PrefixAdapter` 뒤에 #3700, #3701, #3703의 adapter 추가.

---

## 부록

### A. 테스트 결과
2.4 참고. 체크포인트 실행은 2.2에 링크한 이슈 코멘트에서 재현할 수 있다.

### C. 참고 자료
- ADR 0011: `docs/adr/0011-external-prefix-kv.md`
- 서버 문서: `docs/server-features.md`
