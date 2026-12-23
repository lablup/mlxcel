# 기술 보고서: PR #4149 - 요청별 cache_salt로 tenant 간 prompt prefix 재사용 격리

**작성일**: 2026-12-20
**상태**: 완료 (closes #4106, vision feature cache와 중첩 salt의 Debug 가림은 #4155에서 후속)
**언어**: Rust, Markdown
**위험도**: 중간 (보안 경계다. 모든 prompt cache key와 APC chain seed에 salt 차원이 추가되며, salt가 없는 key는 바이트 단위로 그대로다)

## 요약

엔진에 도달하는 모든 요청이 prompt prefix cache 하나를 공유했다. 그래서 호출자가 추측한 프롬프트의 첫 token 시간을 재면 다른 tenant가 같은 prefix를 보냈는지 알 수 있었다. 통제 수단은 모두를 위해 cache를 끄는 것뿐이었다. 이제 요청은 vLLM 호환 `cache_salt`를 실을 수 있다. 캐시된 prefix는 같은 salt에서만 재사용되고, salt 없는 트래픽은 이전과 같으며 salt가 있는 prefix에는 절대 닿지 않는다. router는 이미 tenant별 salt를 보내므로, 이제 격리가 엔진 안까지 이어진다.

## 1. 요청 표면

- `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`와 native `/completion`, `/infill`에서 root 필드 또는 `extra_body` 안의 중첩 필드로 받는다. 규칙은 어디서나 같다. 비어 있지 않은 root가 이기고, root의 `""`나 `null`은 중첩 값에 양보하며, `""`/`null`만 있으면 salt가 없는 것이다.
- 문자열이 아니거나 256 바이트를 넘는 값은 값을 인용하지 않는 400 `invalid_request_error`가 된다. native route는 root 필드를 지연 값으로 보관해서 extractor의 422 대신 이 400을 돌려준다.

## 2. 기술적 결정

- **route 계층을 넘는 것은 salt가 아니라 seed다.** `seed = SHA-256("mlxcel:prompt-cache:cache-salt-seed:v1" || u64 len || salt)`. 길이 접두와 domain tag로 유도가 모호하지 않으며, 어떤 salt도 `ApcBlockHash::ZERO`를 만들 수 없다.
- **확실한 bucket 차원.** seed는 `PromptCacheKey`, `BucketKey`, `SessionlessBucketKey`의 일부이므로 APC를 켜든 끄든 격리가 유지된다. 또한 첫 APC block의 parent로 `ZERO`를 대신하며, partial-tail 검사도 포함한다. salt가 있을 때만 salt 구간을 덧붙이므로, salt 없는 digest, chain, 외부 shard 이름은 main과 바이트 단위로 같다.
- **점검한 재사용 경로:** dense와 paged KV adoption, trie와 cross-session fallback, snapshot, state checkpoint, warm-up, 외부 prefix 계층 (filesystem과 LMCache, seed가 salt에만 의존하므로 replica가 일치하고 #3698과 호환된다), reasoning echo, Anthropic, Responses, chat compaction translator. admission coalescing에는 프롬프트 중복 제거가 없고, slot save/restore는 token만 저장한다.
- **기밀성.** `CacheSalt`와 `CacheSaltSeed`는 `Debug`를 가려서 출력한다. trace에는 sequence id와 길이만 남고, 오류 메시지는 고정 문자열이다.

## 3. 리뷰 중 변경

보안 리뷰에서 중첩 `extra_body.cache_salt`를 Chat에서만 읽는다는 것을 찾았다. 그래서 세 endpoint에서 중첩 표기를 쓰는 tenant가 공유된 salt 없는 pool로 떨어졌다. 이제 모든 endpoint가 Chat의 규칙을 공유하고, salt를 아예 받지 않던 native route도 같은 규칙 아래로 들어왔다.

## 4. 검증

- hash chain (같은 salt, 다른 salt, salt 없음; 첫 block, partial block, multimodal 경로), metric으로 본 store (APC 켜고 끔), snapshot, 외부 shard key, translator, endpoint별 중첩과 root 해석, 가림을 다루는 CPU 단위 테스트 36개. scheduler key와 `SessionlessBucketKey`에서 seed를 빼자 그중 6개가 실패했다.
- prompt cache, scheduler, reasoning echo, 외부 prefix, 영향받는 모든 route에 대한 회귀 필터: gpu-lock 아래 1017개 통과.
- qwen3-0.6b-4bit (GB10)에서 `tests/prompt_cache_salt_e2e.rs`: 3개 통과. `cached_tokens`와 `/v1/cache/stats`로 본 hit와 miss, 모든 endpoint의 중첩과 root salt, 400, `--no-prompt-cache`, debug 로깅과 `MLXCEL_APC_TRACE=1`을 켠 로그에서 salt가 보이지 않는지까지 확인한다.
- `cargo clippy --features cuda --lib --tests -- -D warnings`, `cargo fmt --check`, `make verify-used-by`, `make verify-env-var-docs` 통과.

## 5. 알려진 한계

- vision feature cache는 여전히 salt 간에 공유되므로, 첫 token 시간으로 반복된 이미지가 드러날 수 있다 (#4155).
- 원시 요청 struct의 Debug 출력에서 중첩 salt는 가공되지 않은 JSON 값으로 남는다. 도달 가능한 출력 지점은 없다 (#4155).
- `/v1/cache/stats`와 `/metrics`는 엔진 전체 집계를 노출하며, 운영자 전용으로 문서화했다.
