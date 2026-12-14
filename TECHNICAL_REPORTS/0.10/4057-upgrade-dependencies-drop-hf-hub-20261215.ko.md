# PR #4057 - Rust 및 웹 의존성 업그레이드와 hf-hub 제거

**작성일**: 2026-12-15
**상태**: 완료
**언어**: Rust, TypeScript, YAML, Markdown
**위험도**: Medium (TLS 제공자, 다운로드 클라이언트, YAML 파서가 바뀜)

## 요약

모든 Rust 및 웹 의존성을 최신 릴리스로 올려 upstream의 버그 수정과 보안 수정을 반영했습니다. 버전 변경을 넘어서는 변화는 두 가지입니다. `hf-hub`를 다운로더에 이미 있던 reqwest 클라이언트로 대체했고, rustls가 `ring` 대신 `aws-lc-rs`를 씁니다. 비교한 모든 모델에서 생성 결과는 0.9.0 바이너리와 같습니다.

## 1. 기술적 결정

- **`hf-hub`는 올리지 않고 제거.** 저장소 매니페스트와 토크나이저 파일 하나를 받는 데만 쓰였는데, ureq, native-tls, openssl과 두 번째 reqwest를 함께 끌어왔습니다. 클라이언트가 하나가 되면서 `MLXCEL_EXTRA_CA_CERTS`와 평문 HTTP로 토큰을 보내지 않는 보호 장치가 매니페스트 요청에도 적용됩니다.
- **지원 중단 경고를 허용하지 않고 `aws-lc-rs`로 전환.** rustls가 포스트 양자 키 교환이 없는 ring 제공자를 지원 중단 처리했고, 이 경고로 clippy가 실패했습니다. `ring` crate 자체는 지원 중단이 아니므로 클러스터 인증, 프레임 보호, 연결 풀은 계속 씁니다.
- **더 엄격한 YAML 타입 처리를 수용.** `serde-saphyr` 3은 따옴표로 감싼 값을 문자열로 읽습니다. surgery 설정의 따옴표 친 숫자는 이제 조용히 변환되지 않고 오류가 됩니다. 이 동작과, language-bias 값이 문자열을 받는 동작을 모두 테스트로 고정했습니다.
- **비활성 상태는 두 형태를 모두 확인.** ui-common 0.2.2는 비활성 버튼에 포커스를 허용하고 `aria-disabled`로 표시하므로 `element.disabled`가 false입니다. `design-system/disabled.ts`가 두 형태를 모두 처리합니다.

## 2. 동작 변화

| 영역 | 이전 | 이후 |
|---|---|---|
| surgery YAML의 따옴표 친 숫자와 불리언 | 변환 | 거부 |
| `$HF_HOME/token`에 저장된 토큰 | 매니페스트 요청에 전송 | 읽지 않음. `--token` 또는 `HF_TOKEN` 사용 |
| HTTPS 키 교환 | X25519와 NIST 곡선 | X25519MLKEM768 추가 |
| HTTPS 서버 키 | P-521, RSA-8192 거부 | 허용 |
| WebUI 초기 JS(gzip) | 메인 청크 314 kB | 메인 청크 367 kB, 예산 이내 |

곡선을 명시적 매개변수로 기록한 EC 키는 두 제공자 모두 거부합니다. macOS LibreSSL의 `openssl req`가 기본으로 만드는 형식입니다. 오류 메시지만 파싱 실패에서 키 불일치로 바뀌었습니다. 키를 만들 때 `-pkeyopt ec_param_enc:named_curve`를 지정하면 됩니다.

## 3. 검증

- **게이트:** main 965ba17a4를 병합한 브랜치에서 `make verify`는 20,593건 통과, 5건 실패였고 실패는 모두 main에도 있습니다. 4건은 이 호스트에서 항상 실패합니다. `a_batched_causal_prefill_matches_each_row_alone`은 시드 없는 난수를 입력으로 써서 무작위로 실패합니다. main 바이너리로는 40번 중 30번, 이 브랜치로는 25번 실패했습니다.
- **WebUI:** 계약, 번들, 단위, Chromium 게이트가 통과했습니다. 화면을 띄운 WebKit의 시간 예산(150 ms) 검사 1건은 main에서도 실패합니다. 호스트에서 다른 작업이 함께 돌고 있었습니다.
- **모델:** Gemma 3, Granite 3.3, Granite 4.0 H, Falcon-H1, EXAONE 3.5, Qwen 2.5, Qwen4와 Phi-3 small(fancy-regex를 쓰는 tiktoken), Florence-2, moondream2의 greedy 출력을 비교했습니다.
- **다운로드:** 공개된 해시와 일치하고, 이전 바이너리로 받은 파일과 같습니다.
- **TLS:** 인증서와 키 15쌍을 두 제공자로 로드했습니다. `ring`이 받은 쌍은 `aws-lc-rs`도 모두 받습니다.
- **공급망:** `aws-lc-rs`와 함께 들어온 crate 4개를 upstream 커밋과 파일 단위로 비교했고 일치했습니다.

실행하지 않은 것: 실제 체크포인트를 쓴 ACE-Music YAML 경로.

## 4. 보류 항목과 알려진 한계

- TypeScript 7은 typescript-eslint와 eslint-config-next의 peer 범위 밖입니다. `matchit`과 `generic-array`는 상위 패키지가 버전을 고정합니다.
- Windows ARM64 CUDA 빌드는 main의 `qmv.cu`에서 실패합니다. #3650의 `__attribute__((weak))`가 MSVC를 호스트 컴파일러로 쓸 때 컴파일되지 않습니다. 같은 작업에서 `aws-lc-sys`는 이미 빌드된 뒤였습니다.
- 문서에 따르면 Windows ARM64에서 `aws-lc-sys`를 빌드하려면 clang-cl이 필요합니다. 호스티드 러너에서는 추가 설정 없이 빌드됐습니다.
