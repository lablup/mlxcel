# 기술 보고서: PR #4449 - OpenXLA prefill을 청크 단위로 처리

**작성일**: 2026-12-25
**상태**: 완료, 머지 전 보고서 기록 (#4417을 닫음)
**언어**: Rust, C, 문서
**위험도**: 중간 (capacity가 1024보다 큰 대부분의 OpenXLA 모델에서 prefill 그래프와 KV 기록 방식이 바뀜. decode 그래프와 작은 capacity는 그대로임)

## 요약

OpenXLA prefill은 프롬프트 길이와 상관없이 컨텍스트 capacity 전체를 한 번에 계산했다. Ministral 3 3B에서 512토큰 프롬프트가 capacity 4096일 때 2.54초 걸렸고, 32768에서는 그래프가 194 GiB 버퍼 하나를 요구해 실행할 수 없었다. 이제 prefill은 KV 캐시를 읽으며 1024토큰씩 처리한다. 같은 짧은 프롬프트가 0.68초로 줄었고, 16384토큰이 넘는 프롬프트도 capacity 32768에서 `mlxcel generate`와 `mlxcel-server` 모두 끝까지 처리한다.

## 1. 문제 정의

한 번에 처리하는 prefill은 어텐션 점수가 `[heads, capacity, capacity]`이고 모든 프롬프트를 capacity까지 채운다. 그래서 시간은 capacity에 비례해, 임시 메모리는 그 제곱에 비례해 늘었다. 서버용 그래프는 prefill마다 출력 헤드의 전치 복사본도 만들었다.

## 2. 측정 결과

서버 엔진, GB10, 다른 작업이 함께 돌던 호스트에서 잰 중앙값. 범위, CLI, decode, 청크 크기 비교는 `docs/benchmark_results/xla-chunked-prefill-gb10-2026-12-25.md`에 있다.

| 체크포인트, capacity | 프롬프트 토큰 | 변경 전 | 변경 후 | 변경 전 최대 메모리 | 변경 후 최대 메모리 |
|---|---|---|---|---|---|
| ministral-3-3b-instruct-2512-4bit, 1024 | 512 | 0.46초 | 0.46초 | 9.1 GiB | 9.1 GiB |
| ministral-3-3b-instruct-2512-4bit, 2048 | 512 | 1.00초 | 0.49초 | 10.2 GiB | 9.6 GiB |
| ministral-3-3b-instruct-2512-4bit, 4096 | 512 | 2.54초 | 0.68초 | 14.6 GiB | 11.6 GiB |
| ministral-3-3b-instruct-2512-4bit, 4096 | 4079 | 2.55초 | 2.69초 | 14.7 GiB | 11.7 GiB |
| ministral-3-3b-instruct-2512-4bit, 16896 | 16748 | 36.0초 | 36.3초 | 62.7 GiB | 24.4 GiB |
| gemma-4-e4b-it-4bit, 4096 | 512 | 2.56초 | 0.67초 | 16.8 GiB | 15.3 GiB |
| llama-3.2-1b-instruct-4bit, 4096 | 512 | 1.29초 | 0.36초 | 7.3 GiB | 4.8 GiB |

16896 행은 프로세스의 첫 prefill이다. 같은 프로세스의 이후 prefill과 `mlxcel generate`에서는 변경 후가 약 15% 느리다.

## 3. 기술적 결정

| 선택지 | 평가 |
|---|---|
| 청크 256 | 기각: 짧은 프롬프트와 긴 프롬프트 모두 512보다 느리다 |
| 청크 512 | 기각: 512토큰 프롬프트는 capacity 2048과 4096에서 0.2초 빠르지만, capacity 4096을 꽉 채운 프롬프트는 한 번에 처리할 때보다 22~28% 느리다 |
| **채택: 청크 1024** | 같은 꽉 찬 프롬프트에서 1~11% 느리고, 짧은 프롬프트는 4배 빠르다 |
| 마스크를 `[chunk, keys]` 텐서로 전달 | 기각: IREE가 마스크 덧셈을 층마다 점수 전체를 다시 훑는 별도 단계로 실행한다(4095토큰 프롬프트당 GPU 시간 0.55초) |
| 어텐션 헤드별로 점수 블록 분리 | 마스크가 `[chunk, keys]` 텐서로 남는 경우(윈도우 층과 임베딩 엔트리)에만 적용: 덧셈은 융합되지만 matmul이 느려진다 |
| **채택: 인덱스 마스크와 키 방향 벡터** | 두 부분 모두 점수 matmul에 융합된다 |
| 마지막 청크 뒤에 슬롯 전체를 덮어쓰기 | 기각: 뒤 청크가 앞 청크의 결과를 슬롯에서 읽는다 |
| **채택: 재사용 슬롯을 먼저 0으로 채우기** | NaN은 마스크를 더해도 NaN이므로 이전 행이 유한해야 한다 |
| 압축된 expert 뱅크도 청크로 처리 | 기각: 호출마다 뱅크 전체를 역양자화한다(#4418, #3591) |

## 4. 구현

| 파일 | 변경 |
|---|---|
| `emitter/prefill_plan.rs` | `Config::prefill_plan`: 청크 길이 또는 한 번에 처리하는 이유 |
| `emitter/model_prefill_chunk.rs` | 청크 그래프(`prefill.main`, `prefill_embeddings.main`)와 `prefill.head` |
| `emitter/model.rs` | 층 코드가 청크 자신의 행 앞에 캐시 행을 읽음 |
| `csrc/xla_prefill_chunk.h` | 청크를 실행하고, 결과 행을 장치에서 캐시에 쓰고, logits를 한 번 읽음 |
| `iree.rs` | 엔트리 포인트를 불러오고, 처리 방식을 번들 식별자에 넣고, 청크 밖을 보는 bias를 거부 |

경로는 `src/lib/mlxcel-xla/` 기준이다. 슬롯은 첫 청크 직전부터 마지막 청크, 헤드, 결과 읽기가 모두 성공할 때까지 무효 상태다.

## 5. 검증

- 평가기 테스트가 청크 처리와 일괄 처리의 K/V와 logits를 오차 2e-5 이내로 비교한다. 길이 1, 청크-1, 청크, 청크+1, capacity 전체를 모델 형태 아홉 가지에서, 캐시에 이전 행이 남은 상태로 확인한다. 청크 그래프의 어떤 텐서에도 capacity 크기의 축이 두 개 없다는 테스트도 있다.
- `cuda`와 `local-task` 장치 테스트: 재사용 슬롯에서의 청크 경계, 두 번째 청크 실패, 단일 시퀀스 엔진, 슬롯에 NaN을 남긴 프롬프트 다음의 정상 프롬프트. 마지막 테스트는 슬롯을 비우지 않으면 실패한다. 임베딩 프롬프트는 `local-task` 테스트로 확인한다.
- greedy 48토큰은 Llama 3.2 1B, Gemma 3 1B, Gemma 4 E2B와 E4B에서 같고, 이미지를 넣은 Qwen2-VL 2B와 Gemma 3 4B에서도 같다. Ministral 3 3B는 근소한 차이로 갈린 토큰이 하나 있다(logit 차이 0.002 미만).
- `local_task_gemma3_vlm_prefill_matches_mlx_mask`는 이 호스트에서 실패하며, main에서도 같은 값으로 실패한다(한계 1e-3에 1.075e-3).

## 6. 주의 사항과 후속 작업

- capacity를 꽉 채우는 프롬프트는 이전보다 느리다. 2048에서 17%, 16896에서 약 15%이다. IREE가 호출마다 임시 버퍼를 드라이버에 돌려주는 것이 원인 중 하나다.
- crate README에 적은 모델 계열은 여전히 한 번에 처리하며, 헤드 전치 복사본도 남아 있다.
- 임베딩 프롬프트는 여전히 호스트에서 `[capacity, capacity]` 어텐션 bias를 만든다.
- prefill에서 projection 가중치를 압축된 채로 쓰는 작업은 #4418이다.
- Metal과 ROCm에서는 실행하지 않았다.
