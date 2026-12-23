# 기술 보고서: PR #4224 - Rust·웹 의존성 갱신, pnpm 12.30.1, ui-common 0.3

**작성일**: 2026-12-22
**상태**: 완료, 머지 전 보고서 기록 (CI 팜이 점검 중이라 원격 실행은 취소하고 로컬에서 검증)
**언어**: Rust (lockfile과 주석 하나), TypeScript·React (WebUI 테스트와 테마 입력), Python (번들 빌더의 버전 고정), YAML·Makefile (툴체인 고정값)
**위험도**: 중간 (Rust 쪽은 API 변화 없이 lockfile만 바뀌었다. WebUI는 Astryx의 새 마이너 버전으로 올라갔는데 그 동작 변화가 테스트 실패로만 드러났고, 원격 CI는 돌지 않았다)

## 요약

매니페스트가 있는 세 프로젝트(메인 Rust 워크스페이스, `webui/`, `webpage/site/`)의 정기 의존성 갱신이다. Rust는 기존 버전 요구 범위 안에서만 움직였고, WebUI는 지금 받아들일 만한 유일한 호환성 깨짐 업그레이드인 `@lablup/ui-common` 0.2.2→0.3.0(Astryx 0.7.17→0.7.26)을 반영했다. pnpm은 고정된 모든 곳에서 12.29.0에서 12.30.1로 올렸다.

`tokenizers` 1.0과 TypeScript 7은 일부러 보류했다. 둘 다 막힌 이유가 분명하고, 다음 갱신 때 같은 조사를 되풀이하지 않도록 그 이유를 이 보고서에 남긴다.

## 1. 문제 정의

`cargo update --verbose`가 최신보다 뒤처진 선언 패키지로 `tokenizers` 하나(0.23.2, 최신 1.0.0)를 보고했고, 전이 의존성으로는 `generic-array` 0.14.7(sha1·axum 경유)과 `matchit` 0.8.4(axum 경유)가 남았다. `pnpm outdated`는 `webui/`에서 ui-common 0.3.0과 TypeScript 7.1.2, 그리고 여러 패치 릴리스를 보고했고, `webpage/site/`에서는 Next 16.5.3과 같은 TypeScript 메이저를 보고했다.

기준선은 `main`의 마지막 CI 실행이다. 실패는 자체 호스팅 러너에서 취소된 XLA lint 단계 하나뿐이었으니, 이 변경 전에 코드 때문에 실패하던 게이트는 없었다.

## 2. 변경 요약

### 2.1 Rust

lockfile만 바뀌었다. tokio 1.55, tracing 0.1.45, tracing-subscriber 0.3.24, llguidance와 toktrie 1.11, hyper-rustls 0.27.11, cc 1.15, libc 0.2.192, smallvec 1.16.7, zune-jpeg 0.5.17과 작은 패치들이다. llguidance 쪽 갱신에는 알아둘 부수 효과가 있는데, `toktrie_hf_tokenizers` 1.9는 `tokenizers` 0.21에 의존해서 그래프에 크레이트 사본이 하나 더 있었다. 1.11은 `^0.23.2`를 요구하므로 두 사본이 하나로 합쳐진다.

합쳐졌다는 것은 toktrie가 켜는 `fancy-regex`와 `unstable_wasm` 기능이 이제 mlxcel이 직접 쓰는 `tokenizers`에도 적용된다는 뜻이다. 모든 모델의 토큰화가 이 크레이트를 거치기 때문에 변경을 받아들이기 전에 정규식 백엔드부터 확인했다. `tokenizers/src/utils/mod.rs`는 `all(feature = "fancy-regex", not(feature = "onig"))`일 때만 `fancy`를 고르고 그 밖에는 `onig`를 쓰며, mlxcel은 `onig`를 켜므로 사전 토큰화에 쓰는 정규식 엔진은 그대로다. `unstable_wasm`이 켜는 것은 `fancy-regex`와 `getrandom/wasm_js`뿐이다. `src/server/structured.rs`에는 `ByteTokenizer::from_json_bytes`로 JSON을 한 번 거쳐 넘기는 이유를 설명하는 주석이 있는데, 아직 0.21/0.22 분리를 이유로 들고 있었다. 이제는 이 우회를 유지하는 이유를 적는다. 두 요구 범위가 다시 다른 메이저로 갈리더라도 계속 동작하기 때문이다.

### 2.2 pnpm과 툴체인 고정값

pnpm 12.30.1이 들어간 곳은 `webui/package.json`(`packageManager`와 `engines`), `ci.yml`의 두 잡, `release.yml`, `scripts/webui/build_bundle.py`(`REQUIRED_PNPM_VERSION`과 매니페스트를 쓰는 두 함수), Makefile 도움말, 국문·영문 번들링 및 기여 문서, `src/server/webui/assets_tests.rs`, 커밋된 플레이스홀더 페이지와 매니페스트다. 번들러만 바꾸고 플레이스홀더를 그대로 두면 `build_bundle.py --verify`가 실패하고, Rust 테스트를 그대로 두면 assets 테스트가 실패하므로 이 값들은 함께 움직여야 한다. `webpage/site`는 pnpm 버전을 고정하지 않는다.

### 2.3 ui-common 0.3과 Astryx 0.7.26

`ui-common upgrade --from 0.2 --to 0.3`이 유일한 코드모드(`migrate-tablist-full-bleed-to-edge`)를 돌렸지만 바뀐 파일은 없었다. WebUI는 `isFullBleed`도, lab도, `Tour`도 쓰지 않는다. 이어서 프로젝트의 버전 상향 절차에 따라 슬라이드 규칙(변화 없음), 빌드된 테마 두 개, AGENTS 블록을 다시 생성했다.

0.7.26의 테마 빌더는 타입 스케일이 없으면 `typography.heading.weight`로 아무것도 만들지 않는다고 경고한다. `palette.ts`가 이미 `--text-heading-N-weight` 토큰 여섯 개를 모두 semibold로 정하고 있어서 typography 항목은 중복이었고, 그래서 지웠다. 빌드된 CSS의 제목 굵기는 바뀌지 않는다.

라이브러리 동작 변화 세 가지가 테스트 실패로 드러났다.

| Astryx 0.7.26의 변화 | 테스트에 나타난 영향 | 처리 |
|---|---|---|
| 모든 Button이 로딩 안내용으로 빈 `role="status"` polite 영역을 렌더링한다 | 스켈레톤 테스트가 모델 테이블에서 라이브 영역을 하나가 아니라 다섯 개 셌다 | 빈 영역은 아무것도 읽어 주지 않으므로 텍스트가 있는 영역만 센다 |
| 좁은 화면의 내비게이션 시트(MobileNav)가 처음 열릴 때 내용을 마운트하고, 닫은 뒤에도 마운트된 채로 둔다 | 로그인 픽스처가 좁은 화면에서 연결 푸터를 읽으려다 찾지 못했고, 이 픽스처를 거치는 Chromium 테스트 20개가 실패했다 | 메뉴 버튼이 보이면 픽스처가 시트를 열어 푸터를 읽고 닫은 뒤 포커스를 main 영역으로 옮긴다 |
| 일부 화면 갱신이 마이크로태스크 하나 동안 서스펜드된다 | 동기 `act` 안에서 탭을 누른 설정 테스트가 이전 탭을 봤다 | 설정 테스트가 비동기 `act`를 await한다 |

같은 원인에서 후속 조정이 두 가지 더 나왔다. 인스펙터 드로어가 닫히는 애니메이션 동안 DOM에 남아 있고 그 사이에 누른 Enter는 무시되므로, 모델 테스트 하나는 드로어가 사라진 것을 확인한 뒤 Tab을 이어 누른다. WebKit에서는 `blur()`만 호출하면 순차 포커스의 시작점이 초기화되어 다음 Tab이 아무 요소에도 포커스를 주지 않았고, 그래서 픽스처는 `#astryx-app-shell-main`에 포커스를 둔다.

라이선스 고지는 Astryx 0.7.26, ui-common 0.3.0, lucide-react 1.94.0으로 올렸다. intl-messageformat은 이제 두 줄을 적는데, core가 11.2.15를, ui-common 0.3이 12.2.2를 가져오므로 번들에 둘 다 들어간다. 새 버전의 라이선스 본문은 이전 버전과 비교했고 같았다.

### 2.4 그 밖의 웹 갱신

`webui/`에서는 lucide-react 1.94.0, vite 8.4.4, @playwright/test 1.66.1, typescript-eslint 8.76.0, @types/react 19.3.4를 올렸고, `webpage/site/`에서는 next와 eslint-config-next 16.5.3, framer-motion 15.0.3, lucide-react 1.94.0, @types/react 19.3.4를 올렸다. Next 16.5.3이 `next-env.d.ts`를 다시 생성하면서 `root-params.d.ts` import가 추가됐다.

## 3. 기술적 선택과 그 이유

### 3.1 tokenizers 1.0은 별도 PR로

1.0 마이그레이션 가이드가 설명하는 것은 버전 상향이 아니라 재작성이다. `Tokenizer`는 로드한 뒤 바꿀 수 없고 자유 함수 로더로 만든다. mlxcel이 코드에서 직접 만드는 `ByteLevel` 사전 토큰화기와 처리기 변형들이 없어졌고, 오프셋과 `onig` 엔진도 빠져서 남은 정규식 기능은 `fancy-regex` 하나다. `tokenizers::`를 참조하는 소스 파일은 48개쯤이고, 그중에는 BPE 파이프라인과 템플릿 처리기를 손으로 조립하는 코드도 있다. 정규식 엔진이 바뀌면 토큰 경계가 달라질 수 있으니 실제 체크포인트에서 토큰 단위로 비교해야 한다. 그 일은 자체 PR에서 하는 편이 맞고, 이 PR의 영향 범위도 그만큼 작아진다.

### 3.2 TypeScript는 6.0.3 유지

typescript-eslint 8.76은 `typescript >=4.8.4 <6.1.0`을 요구하는데, 두 웹 프로젝트 모두 이 패키지로 린트한다(eslint-config-next에도 들어 있다). typescript-eslint를 빼면 TS 파서와 strict 규칙 세트, Astryx import 경계를 강제하는 `TSImportType` 셀렉터까지 함께 사라지므로 대안이 되지 않는다. ui-common 0.3도 같은 이유로 TypeScript 7을 보류했다.

### 3.3 spike는 범위 밖

`spike/` 아래 Cargo 루트 네 개는 특정 의존성 리비전을 기준으로 결과를 기록한 독립 검증용 워크스페이스다(둘은 cuda-rust의 git 리비전에 고정돼 있다). 갱신하면 기록된 결과를 재현할 수 없게 된다.

## 4. 검증

CI 팜이 점검 중이라 Apple Silicon에서 로컬로 돌렸다. `cargo check --workspace --all-targets --profile test-fast --features metal,accelerate`, `cargo fmt --check`, 대상 라이브러리 테스트 394개(구조화 출력, GBNF, 문법, WebUI 자산, 이미지 라우트, 이미지 방향, 토크나이저), 릴리스 `mlxcel-server` 빌드를 거쳤다. WebUI 쪽은 모든 게이트(typecheck, lint, 토큰, 테마 셀렉터, 테마, agents, 단위 테스트 860개, Chromium 테스트 143개, Chromium·Firefox·WebKit 교차 엔진 테스트 21개), 릴리스 서버를 대상으로 한 두 색 구성표의 CSP 스펙, `build_bundle.py --verify`를 통과했고, `webpage/site`의 lint와 build도 통과했다. engines 스위트에서 나온 WebKit 회귀 하나는 고치기 전에 이전 WebUI에서는 나타나지 않는다는 것을 먼저 확인했다.

다루지 못한 것은 Rust 전체 게이트(`cargo test --workspace`), 워크스페이스 전체 clippy, Linux/CUDA와 XLA 잡이다. Rust 변경은 lockfile과 주석 하나뿐이라 위험은 semver 호환 릴리스 안의 동작 변화로 한정된다.

## 5. 학습 포인트

- Cargo의 기능 통합은 매니페스트를 건드리지 않고도 크레이트의 빌드를 바꾼다. lock 갱신으로 들어온 의존자가 mlxcel이 직접 쓰는 크레이트에 기능을 켠다면, 컴파일 여부만 볼 게 아니라 그 크레이트가 기능 사이에서 무엇을 고르는지 확인해야 한다.
- UI 라이브러리가 지연 마운트로 바뀌면 숨은 내용을 읽는 테스트가 깨진다. 사용자가 아직 볼 수 없는 요소를 읽는 테스트는 라이브러리의 마운트 정책에 묶여 있으니, 사용자가 하듯 해당 화면을 열고 읽으면 그 정책과 무관해진다.
- WebKit에서 `blur()`는 중립적인 초기화가 아니다. 정해진 랜드마크에 포커스를 두면 어느 엔진에서든 다음 Tab의 출발점이 같아진다.
