# 기술 보고서: PR #3539 - Llama SDPA fixture와 Qwen3 cold/warm 캐시 사례 기록

**작성일**: 2026-11-29
**상태**: PR 열림, 드래프트 (#2174, #2175 종료 예정). 문서 변경만 포함. 재실행이나 재빌드는 없었으며 모든 수치는 제보자의 것
**언어**: Rust
**위험도**: 낮음

## 요약

#2128 후속으로 들어온 기여자 제보 두 건을 코드 변경 없이 mlxcel이 이미 문서화한 동작에 맞춰 기록한다. #2174의 Llama-3.2-1B 4-bit fixture는 `MLXCEL_SDPA_DETERMINISTIC` opt-in이 다루는 사례로, #2175의 Qwen3-1.7B cold 대비 prompt-cache hit 차이는 이미 문서화된 split-prefill 반올림 한계로 분류한다. 이 스위치는 후자를 해결하지 않는다. 기본 실행은 성능 우선으로 유지하며 두 건 모두 버그로 취급하지 않는다.

## 1. 문제 정의

처분이 기록되지 않은 제보가 두 건 있었다.

- **#2174.** `mlx-community/Llama-3.2-1B-Instruct-4bit`(head_dim 64)가 기본 경로에서 새 프로세스마다 다른 출력을 냈다. 기존 upstream 문서는 다른 실행에서 Llama 변동이 보고되었고 원인은 확인되지 않았다고만 적고 있었다.
- **#2175.** `mlxcel-server`로 서빙한 `mlx-community/Qwen3-1.7B-4bit`에서 prompt-prefix 캐시로 처리한 요청이 cold 요청과 다른 텍스트를 반환했다. 환경 변수 행에 한 절로만 언급되어 있었고 재현 정보와 링크가 없었다.

기록이 없으면 두 건 모두 opt-in의 결정성 버그나 캐시 손상으로 다시 열릴 수 있다.

## 2. 변경 요약

| 파일 | 변경 |
|---|---|
| `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md` | "Llama-3.2-1B fixture" 절 신설: 모델 revision, mlxcel 커밋, GB10 런타임(cuDNN 9.13.0), 명령, arm별 새 프로세스 5회 결과 표. CUDA graph를 끈 기본 경로는 출력이 두 종류(4회, 1회, 첫 차이는 생성 토큰 546)였고, 스위치를 켠 모든 arm과 cuDNN SDPA를 끈 arm은 출력이 하나였다. 관찰 효과 문단이 이 절을 가리킨다. |
| `docs/environment-variables.md` | `MLXCEL_SDPA_DETERMINISTIC` 행에 fixture가 이 스위치로 다뤄진다는 문장과 캐시 hit 차이에 대한 llama-server-compat 링크를 추가. |
| `docs/llama-server-compat.md` | "Reproducible greedy output" 아래에 Qwen3-1.7B 구체 사례 추가: cold 요청은 347토큰 응답, 실제 prefix-cache hit(캐시 32토큰)는 447토큰의 다른 응답, `cache_prompt: false`와 `--no-prompt-cache`는 모두 cold 응답, 스위치 0과 1에서 분기가 동일. |

3개 파일, +18 / -2.

## 3. 기술적 선택과 그 이유

- **수정이 아닌 분류.** #2174는 기본 경로만 변동하고 opt-in은 변동하지 않았으므로 의도한 계약 그대로다. #2175는 스위치 유무와 무관하게 분기가 같았고, 측정된 decode 경로는 fused_v2와 cascade 카운터가 0인 paged gather fallback이므로 cuDNN stream-K 리덕션은 관여하지 않는다. 캐시 hit은 split prefill이며 one-shot prefill과 반올림이 다르다. 해당 페이지가 이미 이를 문서화하고 있다.
- **증명이 아닌 정합성으로 서술.** 제보자는 `--prefill-chunk-size 1` 대조 실험과 첫 분기 토큰 특정을 하지 않았다. 문서는 증거가 split-prefill 설명과 일치한다고만 쓴다.
- **한계를 데이터 옆에 유지.** 동일한 5회 실행은 제한된 관찰이며 4 대 1은 빈도 추정이 아니고, Llama에서 분기를 일으키는 연산은 특정되지 않았다. 런타임이 cuDNN 9.13.0이고 커밋이 #2162 이후 스냅샷이라 페이지의 나머지(9.27)와 다르므로 둘 다 명시했다.
- **우회 방법.** 캐시와 무관한 출력이 필요하면 `cache_prompt: false`(또는 `--no-cache-prompt`).

## 4. 미검증 사항

- 로컬에서 재현한 수치는 없다. 모두 기여자의 증거 번들에서 왔다(두 페이지에 링크).
- Llama 기본 경로 분기의 원인과 Qwen3의 첫 분기 토큰은 미해결이다. Qwen3 사례에 `--prefill-chunk-size 1`을 실행하면 split-prefill 해석을 확인하거나 반박할 수 있다.
- 계약 검사(`check_used_by`, `check_cross_repo_refs`, `check_env_var_docs`, `check_technical_reports_layout`)와 `cargo fmt --check`는 PR 본문에 통과로 기록되어 있다.
