# 기술 보고서: PR #3432 - 파이프라인 classic step이 디코드 겹침을 유지하도록 수정 (이슈 #3430)

**작성일**: 2026-11-25
**상태**: Draft PR 열림 (#3430을 닫음). M3 Ultra(512 GB)에서 검증함.
**언어**: Rust
**위험도**: 낮음

## 요약

PR #3426은 한 가지 차이를 남겼다. Inkling-Small MTP 세션 안에서 실행한 classic decode step은 약 22.3 ms가 걸렸고, 엔진 자체의 decode step은 21.7 ms였다. 세션 안에서 순수 classic decode만 돌리면 약 41 tok/s로, 엔진의 46 tok/s보다 느렸다. 그때 시도한 열한 가지 조정은 모두 효과가 없었다.

원인은 토큰을 읽는 방식이다. 세션의 classic step은 파이프라인으로 돌기 때문에, step `i`의 토큰을 읽기 전에 step `i + 1`이 먼저 큐에 들어간다. 그런데 읽기는 `array_to_raw_bytes`를 거쳤고, 이 함수는 토큰의 `contiguous()` 복사를 큐에 넣고 평가한다. 이 복사는 같은 스트림에서 step `i + 1` 뒤에 놓인다. 그래서 읽기가 다음 forward 전체를 기다렸고, 파이프라인이 동기 디코드처럼 동작했다.

수정 후에는 `array_evaluated_bytes`로 읽는다. 이 함수는 토큰 자신의 완료 이벤트만 기다리고 아무것도 큐에 넣지 않는다. 엔진은 #632부터 이 방식으로 토큰을 읽어 왔다. 수정 후 결과는 다음과 같다.

- 세션 안의 순수 classic: 엔진의 0.97배에서 0.99배
- MTP 기본 폭: classic 대비 0.81배에서 0.87배로
- 폭 2: 0.89배에서 0.95배로

모든 비교 군에서 출력은 classic decode와 같다.

## 1. 원인을 찾은 과정

먼저 두 경로를 호출 단위로 비교했다. 그래프는 같았다. 두 경로 모두 같은 Inkling forward, 같은 row-invariant scope, 한 행짜리 argmax를 실행한다. 차이는 시간 분포에 있었다. 임시 `Instant` 계측으로 측정한 step당 수치는 아래와 같다(128 토큰, 산문 프롬프트).

| 경로 | 그래프 구성 | `async_eval` | 토큰 읽기 대기 | tok/s |
|---|---|---|---|---|
| 엔진 classic decode | 1.5 ms | 20.0 ms | 거의 0 | 46.3 |
| 엔진, 매 step 뒤 강제 동기화 | 1.1 ms | 16.3 ms | 6.7 ms | 41.6 |
| 세션 classic step, 수정 전 | 1.1 ms | 18.5 ms | 4.1 ms | 41.6 |
| 세션 classic step, 수정 후 | 1.1 ms | 20.6 ms | 0.27 ms | 45.0 |

엔진에서는 `async_eval`이 step 시간 대부분 동안 블록된다. 진행 중인 command buffer가 10개를 넘으면 MLX가 인코딩을 멈추기 때문이다. 그래서 다음 step의 인코딩이 GPU 실행과 겹치고, 토큰 읽기에는 시간이 거의 들지 않는다. 세션의 classic step은 강제로 동기화한 엔진과 정확히 같은 속도로 돌았다. 이것은 원인이 그래프가 아니라 읽기라는 뜻이다.

다음 변형은 모두 세션 속도를 41.4~41.9 tok/s 그대로 두었기 때문에 원인에서 제외했다.

- 엔진 자체의 forward를 speculative append scope 안에서 실행
- 토큰만 평가
- `MLXCEL_KV_INPLACE_WRITE=0`
- 호출당 16 step 또는 무제한 step

엔진은 `try_tokens_to_host`로 읽고, 이 함수는 `array_evaluated_bytes`를 호출한다. 세션은 `materialize_argmax_i32_vec`로 읽었고, 이 함수는 `array_to_raw_bytes`를 호출한다. 후자는 `contiguous()` 복사를 큐에 넣고 평가한다. MLX는 그 평가의 이벤트를 스트림 큐의 끝, 즉 step `i + 1` 뒤에서 signal한다. 아무 일도 하지 않는 `reshape`도 같은 효과를 낸다. DFlash classic step(#3417)은 `reshape(token)`을 읽었고, 같은 식으로 기다렸다.

## 2. 변경 내용

- `drafter::dflash::materialize_argmax_i32_vec`가 `array_evaluated_bytes`로 읽는다.
  - 행 연속이 아닌 배열은 여전히 `contiguous()` 복사를 거친다.
  - 다른 호출자(drafter 제안, verify argmax, 엔진 verify round)에서는 argmax가 아직 스케줄되지 않은 상태다. 따라서 읽기는 예전처럼 argmax를 평가하되, 복사만 빠진다.
- `drafter::dflash::classic_steps`는 `reshape(token, [1])` 대신 토큰 자체를 넘긴다.
- `drafter/dflash/readback_tests.rs`에 Metal 테스트를 추가했다.
  - 테스트는 토큰을 스케줄하고, 그 뒤에 약 76 ms 분량의 matmul을 큐에 넣는다.
  - 그 작업 대부분이 아직 실행 중일 때 읽기가 돌아와야 통과한다.
  - 예전 읽기 방식으로는 3번 중 3번 실패했다(읽기 76 ms, 뒤의 작업 1 us 미만). 수정 후에는 3번 중 3번 통과했다.

## 3. 측정

조건: M3 Ultra, greedy, `--show-reasoning`, chat template, 표마다 하나의 잠금 블록 안에서 ABAB 순서. "수정 전"과 "수정 후"는 한 빌드에서 측정했고, 예전 읽기 방식은 임시 스위치로 켰다.

세션 안의 순수 classic이다. drafting은 임시 스위치로 껐고, load average는 7.5~12.5였다.

| 토큰 | 프롬프트 | 엔진 classic | 예전 읽기 | 새 읽기 | 새 읽기, 16 step 제한 없음 |
|---|---|---|---|---|---|
| 128 | 산문 | 46.48, 45.38 | 40.41, 41.58 | 44.49, 45.18 | 45.52, 45.69 |
| 128 | 코드 | 46.53, 46.15 | 41.59, 41.84 | 45.37, 44.95 | 44.85, 45.34 |
| 256 | 산문 | 45.26, 45.65 | 41.38, 41.25 | 44.56, 44.63 | 45.00, 44.89 |
| 256 | 코드 | 45.57, 45.46 | 41.23, 41.31 | 44.59, 44.82 | 44.89, 44.86 |

남은 차이는 round loop 호출마다 첫 step에서 생긴다. 첫 step 앞에는 큐에 들어간 step이 없기 때문이다. 128 토큰 기준으로 16 step 제한이 있으면 읽기 대기가 34 ms, 제한이 없으면 4 ms다. 서버 tick이 drafted round만큼 자주 돌아오도록 제한은 그대로 둔다.

fallback을 켠 MTP, 128 토큰이다. load average는 6.2~8.4였다.

| 프롬프트 | Classic | 폭 10, 수정 전 | 폭 10, 수정 후 | 폭 2, 수정 전 | 폭 2, 수정 후 |
|---|---|---|---|---|---|
| 산문 | 46.12, 46.05 | 37.01, 37.71 | 40.30, 40.44 | 41.04, 41.04 | 43.95, 44.11 |
| 코드 | 45.86, 45.81 | 37.06, 37.28 | 39.66, 39.76 | 40.95, 41.16 | 43.77, 43.86 |

Inkling 2 Mini DSpark, `MLXCEL_DFLASH_ADAPTIVE_WIDTH=1`, 128 토큰이다.

- 산문: 51.7에서 52.8과 53.1 tok/s로 올랐다. 예전 읽기의 첫 실행(38.9 tok/s)은 워밍업으로 보고 제외했다.
- 코드: 49.8과 50.0에서 51.8 tok/s로 올랐다.
- 모든 실행에서 출력이 같았다.

## 4. 위험 요소

- 이제 읽기는 스트림 끝이 아니라 배열 자신의 이벤트를 기다린다. 아직 스케줄되지 않은 배열이라면 `array::eval`이 평가하므로, 복사가 빠진 것만 빼고 예전과 동작이 같다.
- 읽기가 실패하면 이제 bridge 오류 메시지와 함께 panic이 난다. 예전에는 C++ 예외 때문에 프로세스가 abort되었다.
- Inkling-Small MTP는 여전히 classic decode보다 느리다. #3426에서 확인한 대로 한계는 acceptance다.
