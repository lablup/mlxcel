# PR #3532: WebUI 디자인 계약, 토큰, mlxcel 팔레트 재작성

**날짜**: 2026-11-29
**상태**: Draft PR, 열림 (#3519를 닫음, 에픽 #3526의 첫 번째 하위 이슈). PR 본문에 적힌 게이트 모두 통과, 실제 `mlxcel-server --webui` 바이너리로 390, 1024, 1440 px에서 검증

## 요약

에픽 #3526은 번들 WebUI의 macOS 스타일 문법(글래스 툴바, 넓은 사이드바, 인스펙터 열, 사이드 드로어)을 더 조밀하고 작업 중심적인 문법으로 교체합니다. 이 PR은 나머지 하위 이슈가 모두 인용하는 기반입니다. `docs/webui/design-system.md`와 `docs/webui/ux-contract.md`를 새 문법의 모든 수치로 다시 쓰고, 루트 글꼴 크기를 `0.875rem`으로 정하고, 기존 픽셀 토큰 사다리를 rem 기반 `--mx-padding-*` / `--mx-gap-*` 사다리와 radius, motion, 컨트롤 높이, 그림자, 아이콘 선 굵기 토큰으로 바꾸며, 기본 `mlxcel` 테마 패밀리에 보라색 accent의 중립 팔레트를 적용합니다. 화면은 토큰 교체가 바꾸는 만큼만 달라지고, 셸과 프리미티브는 #3520에서 옮겨집니다.

팔레트는 명세 그대로 들어가지 않았습니다. 대비를 측정해 보니 명목 accent `#8b5cf6`은 두 색 구성표 모두에서 라벨을 얹을 수 없었고, 다크 구성표의 오류 빨강은 텍스트로 쓰면 기준에 못 미쳤습니다. 그래서 팔레트는 "테두리나 링으로서의 accent"와 "텍스트 아래 채움으로서의 accent", "채움으로서의 오류색"과 "텍스트로서의 오류색"을 분리합니다. PR 본문에 두 패밀리, 두 구성표의 모든 조합에 대한 WCAG 대비 측정값이 기록되어 있습니다.

## 1. 문제 정의

### 1.1 수치를 담는 이슈는 하나뿐

#3526은 일곱 개 하위 이슈로 나뉩니다. 이 이슈(#3519), 셸과 프리미티브(#3520), 네 개 화면(#3521~#3524), 린트와 정리(#3525)입니다. 에픽의 규칙은 문법의 값을 #3519만 적고 나머지는 재작성된 문서를 인용한다는 것입니다. 따라서 이 PR은 에픽 나머지 전체의 선행 조건이고, 이슈 본문이 아니라 문서가 기준이 됩니다.

### 1.2 기존 토큰으로는 새 문법을 표현할 수 없음

기존 `tokens.css`에는 픽셀 간격 사다리 하나(`--mx-space-1`~`--mx-space-8`, 4~32 px), 최대 28 px까지의 픽셀 radius 사다리, 세 가지 motion 길이(120 / 160 / 180 ms)가 있었습니다. 새 문법은 서로 별칭으로 묶이지 않는 두 사다리(박스 안쪽 padding과 박스 사이 gap 또는 margin), 0.75 rem까지의 rem radius 사다리와 pill, 두 가지 길이(100 / 200 ms), 브라우저 기본값의 7/8인 루트를 요구합니다. 이름만 바꾸는 것으로는 부족해서, 토큰을 읽는 모든 선언을 padding인지 gap/margin인지 하나씩 분류해야 했습니다.

### 1.3 명세된 팔레트가 그대로는 WCAG를 통과하지 못함

에픽은 보라색 accent로 `#8b5cf6`을 지정합니다. 측정하면 흰색 라벨 아래에서 4.23:1, `#141414` 아래에서 4.35:1로, axe가 primary 버튼에 요구하는 4.5:1에 못 미칩니다. 다크 구성표의 오류 빨강 `#dc4446`은 텍스트로 4.36:1, 흰색 라벨 아래에서 4.24:1입니다. 그대로 적용했다면 #3526 결정 3이 유지하기로 한 접근성 하한선을 깼을 것입니다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| `docs/webui/design-system.md` | 전면 재작성. #3526을 가리키는 날짜가 붙은 결정 노트, macOS 포지셔닝과 기존 고정 기준선 제거, 루트, 타입 스케일, 두 간격 사다리, 컨트롤 높이, radius, elevation, motion, focus, 아이콘, 화면 종류, 팔레트, 문구 규칙의 모든 값. Shell과 Dialogs 섹션은 **target**으로 표시(#3520에서 구현), motion 크로스페이드, rise-in, 유한 애니메이션, 텍스트 필드 테두리 focus는 이후 하위 이슈의 target으로 표시. |
| `docs/webui/ux-contract.md` | 새 구조로 재작성, 접근성 하한선은 그대로 유지. |
| `webui/src/design-system/tokens.css` | `:root { font-size: 0.875rem }`. `--mx-padding-{0-5,1,2,3,4,6,8}`와 `--mx-gap-{1,2,3,4,6}`는 둘 다 컴포넌트 라이브러리의 `--spacing-*` 스케일을 가리키지만 서로를 가리키지는 않음. `--mx-control-height` 2.25 rem, `-sm` 2 rem. radius `xs`~`xl`(0.125~0.75 rem)와 `pill`. `--mx-shadow-resting` / `-raised`. `--mx-motion-fast` 100 ms, `-mid` 200 ms, `-theme` 250 ms, `-rise` 10 px. `--mx-icon-stroke` 1.25 px. focus ring은 `--mx-color-accent` 2 px로 변경. reduced-motion 재정의도 새 이름을 포함. 기존 이름은 별칭 없이 제거. |
| `webui/src/design-system/themes/palette.ts` | `ProductPalette`를 계약의 역할 이름으로 변경(`layout` / `container` / `elevated` 계층, 텍스트 3단계, 테두리 2종, 채움 3종, `accent` / `accentSolid` / `accentText`, `onAccent`, `info`, `errorText`, `onStatus`). 라이브러리 크기 토큰 위의 새 `TYPE_SCALE`(제목 600), `productAdaptations`로 중립 테마의 coarse-pointer 적응 규칙에도 다시 적용. 라이브러리의 low / medium 그림자 토큰에 두 그림자를 지정하며, `light-dark()`가 색만 받기 때문에 `layer()` 헬퍼로 구성표별 알파를 만듦. 라이브러리에 토큰이 없는 역할은 테마 로컬 `--mx-color-*`로 제공. |
| `themes/mlxcel.theme.ts`, `themes/glass.theme.ts` | 새 mlxcel 팔레트. glass 팔레트는 새 역할 이름으로 옮기고 새 역할을 추가. 둘 다 `productAdaptations` 전달. `built/`는 `build:themes`로 재생성. |
| `themes/mlxcel.css`, `themes/glass.css` | 콘텐츠와 컨트롤 소재가 불투명 container 및 fill 계층을 읽음. 카드와 크롬 그림자는 `none`(캔버스 위 카드는 그림자가 아니라 hairline 사용). primary 단색 채움은 하드코딩된 hex 대신 `--color-accent`를 읽음. |
| 컴포넌트와 기능 스타일시트 | 모든 `--mx-space-*` 사용을 선언 단위로 padding 또는 gap 토큰으로 이전. 상태와 오류 텍스트는 `--color-error`에서 `--color-text-error`로. `.ds-button-primary` 라벨은 `white` 대신 `--color-on-accent`. 툴바 칩 상한은 `14rem`에서 `16rem`으로, select 트리거에 `min-height: 24px` 추가. 둘 다 작아진 루트에서 기존 계산 크기를 유지하기 위함. |
| `webui/tests/theme.spec.ts` | 팔레트 단언을 새 값으로 재작성(focus 색, primary 라벨 색, 오류 텍스트 포함). 새 테스트는 계산된 루트가 14 px이고 body, supporting, heading 1, padding 한 단계, gap 한 단계, 컨트롤 높이가 두 패밀리 모두에서 14, 12.25, 28, 14, 21, 31.5 px임을 확인. fast motion은 100 ms. |
| `NOTICE`, `README.md`, 파일별 파생 표기 | 기존 WebUI 테마 항목을 glass 테마에서 mlxcel 팔레트, 역할 매핑, 타입 스케일, 그림자, 공유 토큰 값까지 넓힘. `mlxcel.theme.ts`, `palette.ts`, `tokens.css`에 파생 표기 추가. 출처는 NOTICE 참조. |
| `src/webui/assets/` | 번들 재생성. 초기 JS gzip 305,530에서 306,196 바이트(+666). |

두 번째 커밋(`191ecfa`)은 첫 커밋 이후 발견된 빈틈을 메웁니다. `--color-on-warning`이 중립 기본값 `#111111`로 남아 있어 라이트 경고 채움 위에서 3.54:1이었습니다. 이제 `onStatus`에 매핑되어 5.33 / 7.70(mlxcel 라이트 / 다크), 6.56 / 10.59(glass 라이트 / 다크)가 됩니다. 같은 커밋이 코드가 아직 구현하지 않은 계약 규칙을 target으로 표시합니다.

## 3. 기술적 선택과 그 이유

### 3.1 위에 무엇이 얹히는지에 따라 accent와 상태 역할을 분리

팔레트는 accent 역할을 셋으로 나눕니다. `accent`(라이트 `#8b5cf6`, 다크 `#a78bfa`)는 위에 아무것도 그려지지 않는 곳, 즉 focus ring과 테두리에만 쓰이며, 이때 WCAG 요구는 배경 대비 3:1입니다(최악 mlxcel 라이트 4.10:1). `accentSolid`는 라벨 아래 채움입니다. 라이트에서는 `#7c3aed`(흰색 라벨 5.70:1), 다크에서는 `#a78bfa`이고, 다크에서 흰색은 2.72:1밖에 안 되므로 라벨이 `#141414`(6.77:1)로 바뀝니다. `accentText`는 텍스트로서의 accent입니다. 오류도 같은 방식입니다. `error`는 채움, 아이콘, 테두리용이고 `errorText`(다크 `#e46d6f`)는 텍스트용이며, danger 버튼은 두 구성표 모두 `#c82333`이라 흰색 라벨이 항상 5.61:1입니다.

대안은 `#8b5cf6`을 흰색 라벨이 올라갈 만큼 어둡게 하는 것이었지만, 그러면 focus ring과 테두리까지 바뀌고 에픽이 고른 색조에서 더 멀어집니다. 역할을 나누면 지정된 보라색은 색으로 보이는 곳에 그대로 남고, 텍스트가 올라가야 하는 곳에만 가까운 보라색을 씁니다.

### 3.2 같은 스케일을 쓰되 서로 별칭이 아닌 두 사다리

`--mx-padding-*`와 `--mx-gap-*`는 둘 다 컴포넌트 라이브러리의 `--spacing-*` 토큰으로 해석되므로 라이브러리 컴포넌트와 단계가 맞습니다. 그러나 일부러 서로를 기준으로 정의하지 않습니다. gap이 `var(--mx-padding-N)`이라면 나중에 padding 밀도를 바꿀 때 모든 gap이 소리 없이 함께 움직입니다. 그래서 이전 작업은 선언마다 분류해야 했고(`padding`은 padding 토큰, `gap`과 `margin`은 gap 토큰), 스타일시트 diff가 루트 스케일링 외에는 값 변화 없이 한 줄씩 이름만 바뀐 형태인 이유가 이것입니다.

### 3.3 루트는 줄이고, 계약이 픽셀로 정한 기하는 픽셀로 유지

`:root`에 `font-size: 0.875rem`을 주면 모든 rem 토큰이 명목값의 7/8로 계산되고, 문법은 토큰을 하나하나 다시 쓰지 않고도 밀도를 얻습니다. 계약이 픽셀로 정한 값은 픽셀로 남습니다. 셸 크기, 아이콘 크기, 24 px와 44 px 히트 타깃 하한, hairline이 그렇습니다. 작아진 루트 때문에 하한 아래로 내려가거나 레이아웃 폭이 바뀌는 곳은 명시적으로 보정했습니다. select 트리거는 한 줄 텍스트가 이제 21 px이므로 24 px 최소 높이를 유지하고, 툴바 칩 상한은 `16rem`이 되어 여전히 224 px로 계산됩니다.

### 3.4 텍스트 확대 테스트는 브라우저 기본값의 200% 유지

`:root[data-test-text-scale="200"]`은 `font-size: 200%`를 유지합니다. 이는 32 px, 새 14 px 루트의 2.29배입니다. 제품 루트를 두 배로 하면(28 px) 기존 200% 확대 단언이 약해집니다. 브라우저 기본값을 기준으로 두면 이 케이스가 하한이 요구하는 것보다 더 엄격해집니다.

### 3.5 중립 테마의 적응 규칙 아래에도 타입 스케일을 다시 적용

패밀리들이 확장하는 중립 테마는 좁은 coarse-pointer 화면에서 타입 스케일을 키웁니다. 계약의 스케일은 하나이므로 `productAdaptations`가 같은 `TYPE_SCALE`을 그 적응 규칙 아래에 다시 씁니다. 나중에 일치하는 규칙이 이기므로 터치 기기에서도 계약 스케일이 유지됩니다.

### 3.6 헬퍼로 구성표별 그림자 알파 처리

`light-dark()`는 색만 받기 때문에, 구성표마다 불투명도가 다른 그림자를 그림자 문자열 두 개의 `light-dark()` 하나로 쓸 수 없습니다. `layer()` 헬퍼는 각 레이어의 색에만 `light-dark()`를 씌우고 기하는 공유해서, `color-scheme`을 따르는 단일 선언을 만듭니다.

## 4. 검증

PR 본문 기록: `typecheck`, `lint`, `check:theme-selectors`, `check:themes`, `check:agents`, `unit`(777 통과), `browser`(129 통과, 195 / 320 / 390 / 1024 / 1440 px 레이아웃, 텍스트 확대, 히트 타깃 케이스 포함), `browser:all`(21 통과), `build_bundle.py --verify`, `make verify-webui-contract`, `make verify-webui-rust`, `make verify-webui-integration-fake`, 실제 서버 대상 served-CSP 스펙(2 통과).

실제 바이너리 검증: `mlxcel-server --webui` 릴리스 빌드에 작은 Qwen3 체크포인트를 올리고, 로그인 후 Models 경로를 headless Chromium으로 캡처했습니다. 24개 케이스(폭 3개, 구성표 2개, 패밀리 2개, 로케일 2개) 모두에서 계산된 루트 글꼴 크기는 14 px이고 페이지 가로 넘침이 없습니다. 측정한 body, surface, accent, focus, 텍스트 색은 팔레트와 일치하고, 셸 기하(1024와 1440 px에서 툴바 58 px, 사이드바 224 px)는 #3520 전이므로 예상대로 그대로입니다.

## 5. 남은 작업과 알려진 빈틈

- **아직 구현되지 않은 계약 target.** 테마 크로스페이드(`--mx-motion-theme`)와 rise-in(`--mx-motion-rise`) 토큰은 정의만 되어 있고 읽는 곳이 없습니다. 상태 pulse와 indeterminate 진행 slide는 여전히 무한 반복되어 유한 애니메이션 규칙과 어긋납니다. 텍스트 필드는 테두리 색 변화 대신 여전히 focus ring을 그립니다. 모두 `design-system.md`에 target으로 표시되어 있습니다.
- **프리미티브는 아직 제품 크기.** 페이지 헤더 h1은 24.5 px, 굵기 700으로 렌더링되고, 아이콘은 2 px 선으로 그려지며, `--mx-control-height`는 아직 Button이나 Field에 연결되지 않았습니다. #3520이 연결합니다.
- **rem으로 쓴 제품 CSS는 루트와 함께 줄어듦.** 토큰 집합 밖에서 rem으로 쓴 선언(예: `0.82rem`인 `.ds-status`)은 이제 7/8로 작게 계산됩니다. 보정한 것은 칩 상한과 select 트리거뿐입니다. 나머지는 밀도 변화의 일부로 받아들였고 레이아웃과 히트 타깃 스펙이 덮지만, 계약과 하나씩 대조하지는 않았습니다.
- **radius 단계는 보존이 아니라 재매핑.** 기존 `--mx-radius-xs`(8 px)와 `--mx-radius-sm`(12 px) 사용처는 이제 `--mx-radius-md`(5.25 px)와 `--mx-radius-lg`(7 px)를 읽으므로, 말풍선, 필드, focus 외곽선이 눈에 띄게 각집니다. 새 사다리를 따르는 의도된 변화입니다.
- **계약 문서의 중복 문장.** `docs/webui/design-system.md`의 Focus 섹션에 "The text-field border-color focus is a target, built by later sub-issues of #3526: `components.css` still draws the ring on text fields."가 연달아 두 번 들어가 있습니다. 두 번째 커밋에서 생긴 텍스트 결함이며 머지 전에 지우는 것이 좋습니다.
- **스크린샷이 PR에 없음.** 실제 바이너리 케이스는 로컬에서 캡처했지만 첨부하지 않아서, 리뷰어가 PR에서 직접 확인할 수 없습니다.

## 6. 학습 포인트

- 지정된 색이 대비를 통과하지 못하면, 모든 용도에서 한 값을 어둡게 하기보다 위에 무엇이 얹히는지(링이나 테두리는 3:1, 라벨 아래 채움은 4.5:1, 텍스트는 4.5:1)에 따라 역할을 나눕니다.
- 하나의 스케일을 공유하되 서로를 기준으로 정의하지 않는 두 토큰 사다리는, 한쪽 밀도 변경이 다른 쪽으로 새어 나가지 않게 합니다.
- 루트 글꼴 크기 변경은 전역 재조정입니다. 측정 테스트는 절대 기준(여기서는 200% 케이스의 브라우저 기본값)에 고정해야 재조정 때문에 조용히 약해지지 않습니다.
- `--color-on-*` 라벨 토큰은 패밀리마다 명시적으로 매핑해야 합니다. 매핑하지 않으면 기반 테마의 기본값으로 떨어지고, 후속 커밋 전의 `--color-on-warning`이 그렇게 3.54:1이 되었습니다.
