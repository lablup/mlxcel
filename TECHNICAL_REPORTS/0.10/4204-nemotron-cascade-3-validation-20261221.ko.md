# PR #4204 - nemotron_h 경로의 Nemotron-Labs-Cascade-3-30B-A3B 검증과 로드 시점 expert 스태킹

**날짜**: 2026-12-21
**상태**: 완료 (#4161 종료)
**언어**: Rust, Markdown
**위험도**: 중간 (스태킹되지 않은 모든 Nemotron-H 체크포인트의 로드 시 expert 스태킹 방식이 바뀜. 미리 스태킹된 팩은 그대로)

## 요약

Cascade-3는 Nemotron-3-Nano-30B-A3B 베이스를 후속 학습한 모델이라 기존 `nemotron_h` 경로에서 코드 변경 없이 돌 것으로 예상했습니다. 4비트 팩은 그대로 동작했습니다. 업스트림 bf16 체크포인트는 그렇지 않았습니다. 58.8 GB 상주로 로드된 뒤 첫 토큰에서 121 GB GB10 호스트의 메모리를 소진했습니다. 원인은 지연(lazy) expert 스태킹이었습니다. CUDA에서는 스태킹이 첫 forward 안에서 실행되었고, MLX 버퍼 캐시에 expert 가중치의 두 번째 사본이 남았습니다. 이제 스태킹은 로드 시점에 plane 단위로 평가됩니다. 이 PR은 게이트가 걸린 실제 체크포인트 테스트, config와 템플릿 fixture 테스트, 문서 항목도 추가합니다.

## 1. 기술적 결정

- **검증 우선, 실패한 항목에만 코드 변경.** 4비트의 모든 항목(thinking/instruct 모드 CLI greedy, 스트리밍과 비스트리밍의 서버 reasoning 분리, 두 개 호출의 tool 왕복, 32K needle 프롬프트, EOS `[2, 11]`, `time_step_limit` 기본값, float32 SSM 상태)이 기존 코드로 통과했으므로 이들에 대해서는 런타임 변경이 없습니다.
- **서드파티 4비트 팩.** mlxcel에는 변환 도구가 없어 `dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`의 `5f78366d` 리비전(일반 affine 4비트, group 64)을 사용했고 문서에 출처를 기록했습니다.
- **plane 단위의 즉시 스태킹.** `NemotronHModel::sanitize_weights`는 이제 `drain_numbered_expert_planes`가 만든 각 `switch_mlp.fc1/fc2` plane을 그 자리에서 평가하고, 마지막에 MLX 캐시를 한 번 비웁니다. 한 plane의 expert별 원본 128개가 다음 plane을 읽기 전에 해제되어 그 버퍼가 재사용되므로, 피크는 가중치보다 plane 하나만큼만 큽니다. 기존의 지연 방식은 Metal에서만 실행되는 로드 시점 eval에 기대고 있었습니다.
- **배제한 가설.** config의 `"dtype": "float32"` 키는 아무 곳에서도 읽지 않고, bf16 `A_log`는 residual stream을 승격시키지 않습니다. residual stream은 Mamba, MoE, attention 전반에서 bf16으로 유지됩니다.

## 2. 리뷰 중 변경 사항

첫 핸드백은 4비트 팩만 다뤘습니다. 이후 오케스트레이터의 bf16 대 4비트 비교 실행이 호스트를 두 번 OOM으로 종료시켜 유닛을 다시 열었습니다. 개발자는 실제 차원의 프로브로 메모리 중복을 재현했고(MoE 레이어 4개에서 첫 forward 후 캐시 10.22 GB, 수정 후 0.17 GB), 수정과 지연 방식 대조군을 포함한 CUDA 회귀 테스트를 추가한 뒤 메모리 가드 아래에서 bf16 비교를 실행했습니다. `pr-reviewer`는 CRITICAL과 HIGH 이슈를 찾지 않았고, MEDIUM 두 건(실제 chat route 함수를 통한 패리티 검사, 메모리 수치의 출처 명시)은 수정되었습니다.

## 3. 검증

- GB10의 4비트: 상주 16.56 GB, greedy 디코드 약 87 tok/s, 32,822 토큰 needle 프롬프트를 146초에 정답 처리했고 프로세스 피크는 18,986 MiB였습니다(Nano도 같은 146초).
- 수정 후 bf16: 로드 73.9초, 상주 58.82 GB, 프로세스 피크 약 70 GB(가용 메모리 최저점은 로드 중), 생성 결과 일관성 있음. bf16과 4비트는 첫 greedy 토큰이 같고 그 뒤로 갈라지며, 이는 양자화 드리프트로 기록했습니다.
- 테스트: `cascade3`(16)와 `nemotron_h`(125) 필터, `sanitize_weights`를 쓰는 다른 모델들(`nemotron_h_mtp`, `nano_omni`, `nemotron_voicechat`), `switch_layers`, `MLXCEL_REQUIRE_MODELS=1` 아래의 `tests/cascade3_real.rs`가 모두 CUDA에서 통과했습니다. main과 병합한 브랜치에서 `-D warnings` clippy, `cargo fmt --check`, report/used-by/env-var 계약 검사가 통과합니다.

## 4. 알려진 한계

- 32K 프롬프트만 실행했고, 1M `max_position_embeddings`는 검증하지 않았습니다. 이 값은 요청당 기본 토큰 예산만 정하고 어떤 할당 크기도 정하지 않습니다.
- 두 체크포인트 모두 MTP 헤드가 없습니다.
- expert를 지연 스태킹하는 다른 모델군도 CUDA에서 스태킹되지 않은 bf16 체크포인트로 같은 중복을 겪을 수 있습니다. 공통 수정과 `weight_materialize.rs` 문서 주석 정정은 #4211에서 다룹니다.
- Nano 4비트 팩의 `config.json`에 있는 bare `Infinity` 때문에 서버가 기본 컨텍스트 4096 토큰으로 떨어집니다. 이는 #4207이며 Cascade-3에는 영향이 없습니다.
