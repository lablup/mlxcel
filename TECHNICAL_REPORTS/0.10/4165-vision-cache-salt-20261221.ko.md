# 기술 보고서: PR #4165 - cache_salt로 비전 특징 캐시 분할

**작성일**: 2026-12-21
**상태**: 완료 (#4155 종료, #4149의 후속)
**언어**: Rust, Markdown
**위험도**: 중간 (테넌트 격리 경계. 솔트가 없는 비전 캐시 키는 바이트 단위로 동일)

## 요약

#4149는 요청마다 프롬프트 프리픽스 재사용을 격리하는 `cache_salt`를 도입했지만 비전 특징 캐시는 여전히 공유되어, 첫 토큰 시간으로 다른 테넌트가 같은 이미지를 보냈는지 알 수 있었다. 이제 솔트가 있는 요청은 자기 파티션에서만 비전 특징을 조회하고 저장한다. 또한 중첩된 `extra_body.cache_salt`가 원시 요청 구조체의 `Debug` 출력에 나타나지 않게 했다.

## 1. 기술적 결정

- **키 유도.** `CacheKey::salted(Option<CacheSaltSeed>)`는 시드가 없으면 키를 그대로 돌려주고, 있으면 시드와 키를 도메인 분리한 SHA-256으로 만든다. 경로 키와 픽셀 해시 키 모두 적용된다. 시드는 프롬프트 캐시용으로 이미 계산하는 `resolve_cache_salt()` 결과이므로 두 캐시가 루트 우선 규칙과 빈 문자열 규칙을 똑같이 따른다.
- **전달 경로.** 시드는 `PromptCacheRequestContext`가 아니라 새 필드 `ServerGenerateOptions.cache_salt_seed`로 전달한다. 그 컨텍스트는 프롬프트 캐시가 꺼져 있거나 `cache_prompt: false`일 때 없지만 비전 캐시는 그때도 조회되므로, 컨텍스트에 묶었다면 그런 요청이 공유 파티션에 남았을 것이다.
- **단일 설치 지점.** `PreparedChatRequest::install_media_options`가 chat, Responses(컴팩션 포함), Anthropic, 프롬프트 검사에 흩어진 옵션 대입 8곳을 대체하므로 새 라우트가 시드를 빠뜨릴 수 없다.
- **키가 적용된 지점.** Qwen-VL 요청 키(명시 키와 픽셀 해시 폴백), Gemma 4와 LFM2-VL 이미지별 키, 픽셀을 직접 해시하는 Granite Docling 페이지 캐시. 다른 계열은 캐시를 쓰지 않고, CLI와 Qwen 비디오 경로는 캐시를 넘기지 않는다.
- **정규화 대신 마스킹.** `RedactCacheSalt<T>`는 `Deref`를 갖는 투명한 serde 래퍼로, `Debug`에서 깊이와 관계없이(객체, 배열 포함) 모든 `cache_salt` 키를 `<redacted>`로 출력한다. chat, completion, native completion의 `extra_body`와 Responses, Anthropic의 `extra`를 감싼다. 파싱 시점 정규화는 기존의 값을 되풀이하지 않는 400 동작을 유지하려면 요청 타입마다 중복 와이어 구조체가 필요했다.

## 2. 리뷰 중 변경

보안 리뷰에서 솔트가 빠지는 경로는 발견되지 않았다. 이미지를 받는 프로바이더 메서드의 모든 호출자를 서버가 만드는 컴팩션과 MCP 라운드까지 `install_media_options`로 추적했고, 스케줄러 입장 지점 두 곳 모두 시드를 넘기는 것을 확인했다. 빌드 깨짐 하나를 고쳤다. `examples/logit_trace/video.rs`가 `compute_qwen_vl_media_embeddings`를 이전 인자 수로 호출하고 있어 CI의 `--examples` clippy 단계에서 실패했을 것이다.

## 3. 검증

- 새 테스트: 솔트가 없으면 키 불변, 솔트마다 다른 키, 실제 `VisionFeatureCache`가 같은 솔트 안에서만 적중, Granite Docling 페이지와 이미지별 키 분할, 영향받는 모든 요청과 변환 요청의 `{:?}`에 솔트 값 없음.
- GB10에서 gpu-lock 하에 필터 실행: 구현 중 서버와 비전 캐시 테스트 411개, VLM 런타임 테스트 136개, 리뷰 후 `salt`, `cache_salt`, `vision::feature_cache`, `granite_docling`, `server::types` 재실행, 모두 통과.
- `RUST_LOG=mlxcel::vision_cache=debug`로 띄운 실제 `mlxcel-server -m lfm2-vl-1.6b-4bit`에 같은 이미지를 7번 전송: 솔트 A 미스 후 적중, 솔트 B 미스, 중첩 솔트 A 적중, 솔트 없음 미스 후 적중, `cache_prompt: false`인 솔트 A 적중. 항목 3개(A, B, 솔트 없음)가 남았다.
- `cargo clippy --features cuda --lib --tests --examples -- -D warnings`, `cargo fmt --check`, `make verify-used-by` 통과.

## 4. 알려진 한계

- 모든 솔트가 하나의 LRU(기본 20개)를 공유하므로 한 테넌트가 다른 테넌트의 특징을 밀어낼 수 있다. 내용은 새지 않지만 미스로 관찰될 수 있다.
- 공개 요청 필드 5개의 타입이 `RedactCacheSalt<...>`로 바뀌었다. 읽기는 `Deref`로 그대로지만 저장소 밖에서 이 구조체를 직접 만드는 코드는 `.into()`가 필요하다.
- `prepare_kimi_k3_chat_request`가 `.ok().flatten()`으로 솔트를 다시 해석한다. 유일한 호출자가 이미 솔트를 검증했으므로 안전하며, 해석된 시드를 넘기면 이 패턴을 없앨 수 있다.
