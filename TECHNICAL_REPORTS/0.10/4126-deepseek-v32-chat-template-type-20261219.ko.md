# PR #4126 - `chat_template_type`을 따르고 DeepSeek V3.2를 네이티브로 렌더링

**날짜**: 2026-12-19
**상태**: 완료 (#4123 해결; 실제 DeepSeek V3.2 4비트 체크포인트가 올바르게 답함)
**언어**: Rust, Markdown
**위험도**: 중간 (`chat_template_type`을 지정한 체크포인트에 새 프롬프트 경로; 공용 DSML 도구 호출 파서와 스트림 필터 변경)

## 요약

mlx-community DeepSeek V3.2 체크포인트에는 Jinja 채팅 템플릿이 없습니다. 대신 `tokenizer_config.json`에 `"chat_template_type": "deepseek_v32"`가 있고, mlx-lm은 이 값으로 내장 Python 템플릿을 고릅니다. mlxcel은 이 키를 무시해서 모델이 프롬프트를 날것으로 받았습니다. "What is the capital of France?"에는 관련 없는 XML 텍스트가, "Hello"에는 "Hello"가 16번 반복돼 나왔습니다. 이제 mlxcel은 이 키를 읽고, mlx-lm 템플릿을 Rust로 옮긴 네이티브 렌더러로 V3.2 프롬프트를 만들며, V3.2 DSML 도구 호출 블록을 구조화된 `tool_calls`로 파싱합니다. 수정 후 같은 프롬프트에 짧게 추론한 뒤 "The capital of France is Paris."라고 답합니다.

## 1. 문제

PR #4116의 로드 테스트 결과를 확인하다가 발견해 #4123으로 등록했습니다. CLI(`generate`)와 서버는 모두 `ChatTemplateProcessor::from_model_path`로 프롬프트를 만드는데, 이 함수는 `chat_template_type`을 보지 않았습니다. 리뷰에서 두 번째 빈틈도 나왔습니다. 템플릿이 도구 지원을 알린 뒤에도 모델이 내는 `<｜DSML｜function_calls>` 출력이 클라이언트에 날 텍스트로 전달됐습니다.

## 2. 기술적 결정

| 항목 | 결정 |
|---|---|
| 우선순위 | mlx-lm 규칙(`tokenizer_utils.py:748-756`)을 따릅니다. tokenizer config의 type이 체크포인트 템플릿을 대체하고, `--chat-template`·`--chat-template-file`이 여전히 가장 우선이며, 모르는 type은 경고 후 기본값으로 돌아갑니다 |
| 허용 목록 | `NativeChatTemplate::from_type_name`은 `deepseek_v32`만 받는 고정 match입니다. 값으로 경로나 모듈을 고르지 않습니다 |
| 렌더러 | `deepseek_v32_chat.rs`가 Python 템플릿을 옮기고 V4 DSML 헬퍼를 재사용합니다. 레퍼런스로 만든 기대 문자열과 바이트 단위로 일치합니다(thinking 켜짐·꺼짐, 여러 도구 호출 이력 포함) |
| thinking 기본값 | 켜짐. mlx-lm의 `enable_thinking=has_thinking`과 같습니다 |
| 도구 호출 | 기존 DSML 파서와 스트리밍 필터가 두 블록 이름(V4 `tool_calls`, V3.2 `function_calls`)을 모두 받습니다. 각 블록은 자기 닫는 태그에서만 끝나고, 상한은 공유합니다. `deepseek_v32`는 DSML 도구 호출 형식에 연결됩니다 |
| 렌더링 비용 | 마지막 user 위치와 호출한 assistant를 메시지마다가 아니라 렌더링당 한 번 찾아, 긴 대화 이력도 선형 시간에 렌더링됩니다 |

## 3. 검증

- 실제 체크포인트(352 GB, release 빌드): 수정 전에는 관련 없는 XML 텍스트, 수정 후에는 세 줄 추론 뒤 80토큰 안에 "The capital of France is Paris."
- 리뷰어가 Python 레퍼런스를 실행해 모든 기대 문자열과 추가한 여러 도구 호출 사례 4개를 확인했습니다. BOS는 한 번만 들어갑니다(`add_bos_token: false`, post-processor가 특수 토큰을 추가하지 않음).
- 보안 검사: 두 블록 이름을 섞은 적대적 응답 3,000개를 모든 경계에서 나눠 넣어도 panic이 없었고, 스트리밍 결과가 최종 파싱과 같았습니다. 2 MB 입력은 약 0.5초에 파싱됐고 필터 버퍼는 16바이트를 넘지 않았습니다.
- 오케스트레이터, main과 병합한 브랜치: 서버 채팅·템플릿·도구 호출·라우트 테스트, CLI `commands::generate` 테스트, clippy, fmt, `check_used_by.py`, `mlx_test_guard_coverage`가 통과했습니다. 도구 호출 속도 테스트 3개는 한가한 상태에서 main(35초)과 브랜치(34초) 모두 통과했습니다.

실행하지 않은 것: CUDA, Linux, 워크스페이스 전체 테스트, 352 GB 모델로 실제 도구 호출 세션.

## 4. 알려진 한계

- 메시지 내용 안의 특수 토큰 텍스트는 이스케이프하지 않습니다. mlx-lm 레퍼런스와 기존 V4 인코더도 같습니다. 이스케이프는 모든 계열에 걸친 결정이 필요합니다.
- 레퍼런스처럼 도구 스키마는 system 또는 developer 메시지에만 렌더링됩니다. 둘 다 없이 `tools`만 보내면 스키마가 프롬프트에 들어가지 않습니다.
- 스트림 필터에서 V4 블록도 이제 아무 도구 호출 종료 표시가 아니라 자기 닫는 태그에서만 끝납니다. V4 테스트는 모두 통과합니다.
