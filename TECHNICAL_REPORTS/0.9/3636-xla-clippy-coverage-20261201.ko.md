# PR #3636 · OpenXLA Clippy 검사 범위 확대

2026-12-01 · [이슈 #3394](https://github.com/lablup/mlxcel/issues/3394) · [풀 리퀘스트 #3636](https://github.com/lablup/mlxcel/pull/3636)

## 요약

OpenXLA CI 작업에서 단독 백엔드와 테스트 유틸리티를 활성화한 CUDA IREE 백엔드에 대해 Clippy를 실행한다. 개발자는 Make로 해당 기능 조합을 검사할 수 있다.

## 문제 정의

IREE 호출부가 비활성화된 빌드에도 워커 시작 실패 처리 함수와 일부 Molmo 동등성 테스트 보조 코드가 포함되었다. 테스트 지원 기능을 활성화하면 크레이트 내부 타입을 인자로 받는 세 개의 ragged prefill 메서드가 외부에 공개되었다. 기존 CI의 컴파일 검사는 두 기능 조합을 다루지 않았다.

## 변경 요약

실패 처리 함수와 테스트 보조 코드에 호출부와 같은 기능 조건을 적용했다. prefill 메서드는 배치 엔진이 호출하는 XLA 크레이트 내부로 가시성을 제한했다. 전체 타깃 검사에서 발견한 LFM3 Omni 스케줄 검증의 0 검색도 슬라이스의 포함 여부 검사로 바꿨다.

같은 검사에서 Mamba2와 Nemotron-H 슬롯 테스트의 불필요한 인덱싱, Gemma 3 마진 테스트의 수동 범위 검사, Kimi Linear 오라클의 불필요한 바인딩도 발견했다. 각 테스트에서 사용하는 프롬프트, 임계값, 생성 값은 유지했다.

단독 백엔드는 `make verify-clippy-xla`로 검사한다. `make verify-clippy-xla-iree`를 실행하려면 플랫폼에 맞는 IREE 환경을 먼저 설정한다. CI의 IREE 검사에는 자체 호스팅 러너 구성에 맞춰 CUDA 기능도 포함한다.
