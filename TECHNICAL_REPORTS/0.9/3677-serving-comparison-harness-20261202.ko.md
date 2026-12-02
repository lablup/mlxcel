# PR #3677: vLLM, SGLang 대비 서빙 비교 하네스 추가

**날짜**: 2026-12-02
**상태**: 리뷰 중 (PR 열림, draft; #3663 종료, 에픽 #3671의 일부)
**언어**: Python, Markdown
**위험도**: 낮음 (새 벤치마크 도구만 추가; 서버 및 라이브러리 코드 변경 없음)

## 요약

PR #3677은 CUDA 서빙 에픽(#3671)이 작업을 평가하는 엔진 간 서빙 표를 명령 하나로 재현하는 `scripts/bench/serving_compare.py`를 추가합니다. mlxcel-server, vLLM, SGLang 각각에 대해 고정된 템플릿으로 서버를 띄우고, health를 기다린 뒤, 모든 (shape, concurrency) 셀을 같은 `vllm bench serve` 클라이언트로 측정하고 서버를 종료합니다. 셀마다 클라이언트의 원본 JSON을 보관하며, 주장과 다른 실행(실패한 요청, 이른 EOS, `/metrics`에 디코드 스텝이 없는 mlxcel 실행)은 `NOT COMPARABLE`로 출력되고 CSV에 들어가지 않습니다. 드라이버는 GB10에서 작은 Gemma 4 체크포인트로 mlxcel에 대해 끝까지 동작함이 확인되었습니다. B200에서 기준 표를 재현하는 것(인수 조건 1)과 vLLM, SGLang 서버 실행은 아직 검증되지 않았습니다.

## 1. 문제 정의

에픽 #3671의 목표치는 B200 한 대에서 `nvidia/Gemma-4-31B-IT-NVFP4`로 수동 실행한 비교에서 나왔습니다. SGLang 1.0.0은 c=1 TPOT 6.90 ms, c=32 출력 2390 tok/s, vLLM 0.34.0은 8.18 ms와 2532 tok/s, mlxcel-server는 17.89 ms와 159 tok/s에 c=32 TPOT 190.5 ms였습니다. 에픽의 다른 모든 하위 이슈는 변경 전후로 이 표를 보고해야 합니다. 명령이 하나로 정해져 있지 않으면 PR마다 클라이언트, 프롬프트 shape, 워밍업, 프롬프트 수가 조금씩 달라지고, 전후 수치를 서로 또는 기준과 비교할 수 없게 됩니다.

기존 도구로는 이를 다룰 수 없었습니다. `scripts/bench_serving_concurrency.py`는 mlxcel-server만 구동하고, `vllm bench serve` 정의의 TPOT/ITL 백분위가 없으며, CSV를 쓰지 않습니다. `scripts/bench_mixed_step_admission.py`는 디코드 중 admission만 다룹니다. `scripts/bench/`에는 둘 이상의 엔진을 구동하는 도구가 없었습니다.

## 2. 기술적 선택과 그 이유

### 2.1 모든 엔진에 하나의 서드파티 클라이언트

세 엔진 모두 vLLM venv의 `vllm bench serve`로 측정하며, mlxcel-server도 마찬가지입니다. mlxcel 자체 클라이언트를 작성하는 안은 이슈에서 기각되었습니다. 어느 엔진의 소유도 아닌 클라이언트가 모두를 측정해야 비교가 신뢰할 만하고, 목표 수치를 만든 것도 이 클라이언트이기 때문입니다. 드라이버 자체는 표준 라이브러리만 쓰고 클라이언트와 서버를 하위 프로세스로 호출하므로, 클라이언트 venv만 있는 호스트에서도 동작합니다. 클라이언트가 없으면 셀마다 실패하는 대신 설치 안내와 함께 종료 코드 2로 끝납니다.

### 2.2 어떤 결과가 CSV에 들어갈지는 attribution guard가 정함

`comparability_reason`은 클라이언트 결과와 CSV 행 사이의 유일한 관문이며, `examples/sparse_paged_decode_bench.rs`와 `scripts/bench_mixed_step_admission.py`의 `NOT COMPARABLE` 관례를 따릅니다. 다음 경우 셀을 거부합니다.

- 실패한 요청이 하나라도 있거나, 클라이언트가 `failed`를 생략했을 때 `completed < num_prompts`인 경우
- 클라이언트가 오류 문자열을 하나라도 보고한 경우
- `total_output_tokens < num_prompts * output_len`인 경우. `--ignore-eos`에도 불구하고 EOS가 요청을 일찍 끝냈다는 뜻입니다.
- mlxcel에 한해, 측정 구간 동안 `mlxcel_batch_decode_steps_total`이 변하지 않았거나 `/metrics`에 접근할 수 없는 경우

마지막 규칙은 빠른 mlxcel 수치가 에픽이 바꾸려는 배치 디코드 경로가 아닌 다른 경로에서 나올 수 있기 때문에 둡니다. 별도 스크레이퍼를 만들지 않고 `scripts/bench_serving_metrics.py`의 `parse_metrics`와 `batch_delta`를 재사용합니다. 그 결과 mlxcel 템플릿은 항상 `--metrics`를 붙이며(mlxcel-server는 이 플래그가 있어야 `/metrics`를 제공), 이 플래그 없이 띄운 `--external` mlxcel 서버는 모든 셀이 `NOT COMPARABLE`이 됩니다. 클라이언트가 0이 아닌 코드로 끝나면 별도 상태인 `FAILED`가 되고 역시 행을 쓰지 않습니다.

### 2.3 워밍업은 다른 시드를 사용

각 셀은 측정 전에 `c`개 프롬프트로 버려지는 워밍업을 실행합니다. 클라이언트의 random 데이터셋은 시드로부터 프롬프트 오프셋을 순서대로 뽑으므로, 측정 시드로 워밍업하면 측정 프롬프트의 첫 `c`개를 미리 보내게 되고, 각 엔진의 prefix cache가 측정 구간에서 그 요청을 처리하게 됩니다(c=8과 c=32에서 요청의 25%). 그래서 워밍업은 `--seed + 1`을 쓰고, 측정 시드는 엔진 간에 동일하게 유지합니다. vLLM 0.34.0 클라이언트와 Gemma 4 토크나이저로 확인한 결과 `seed + 1` 워밍업 프롬프트는 측정 집합과 겹치는 것이 없었습니다.

### 2.4 컨텍스트 윈도우는 요청된 shape에 맞춤

이슈의 템플릿(`vllm serve --max-model-len 8192`, `mlxcel-server --parallel 32 --ctx-size 65536`)은 기본 장문 shape인 `8192x128`을 담지 못합니다. `--parallel 32`를 명시하면 mlxcel은 `--ctx-size`를 2048 토큰 슬롯으로 나눕니다. `mlxcel_ctx_size`와 `vllm_max_model_len`은 모든 shape가 템플릿 여유분 256 토큰을 포함해 들어가면 에픽의 값을 그대로 쓰고(인수 조건 명령인 `--shapes 512x128`이 여기에 해당), 그렇지 않으면 다음 2의 거듭제곱으로 올립니다. vLLM은 16384, mlxcel은 524288(슬롯당 16384)입니다. 따라서 기준을 측정한 shape에서는 설정이 바뀌지 않고, 장문 shape는 admission에서 실패하지 않고 처리됩니다.

### 2.5 운영자 인자가 템플릿 플래그를 대체

`--mlxcel-args`, `--vllm-args`, `--sglang-args`는 뒤에 덧붙지만, 추가 인자가 다시 지정한 long 플래그는 템플릿에서 먼저 제거합니다. mlxcel-server의 clap 파서가 반복된 값 플래그를 거부하기 때문입니다. `--host`와 `--port`는 드라이버가 직접 확인하므로 추가 인자 안에서는 거부됩니다. 대체는 long 플래그 이름으로만 일치시키므로, short 별칭(예: `--model`에 대한 `-m`)은 감지되지 않고 중복으로 남습니다.

### 2.6 서버 수명 주기는 프로세스 그룹 전체를 관리

각 서버는 자체 세션에서 시작하므로 pid가 곧 프로세스 그룹 id입니다. 종료 시 그룹에 SIGTERM을 보내고, 리더가 아니라 그룹을 폴링하며(vLLM과 SGLang은 리더보다 오래 살 수 있는 GPU 점유 자식 프로세스를 가짐), 30초 뒤 SIGKILL을 보냅니다. 종료 중에는 SIGINT와 SIGTERM을 무시하므로, 두 번째 Ctrl-C나 상위 관리자의 SIGTERM이 SIGKILL 단계를 건너뛰어 GPU를 쥔 프로세스를 남기는 일이 없습니다. 드라이버 자신의 SIGTERM 핸들러도 Ctrl-C와 같은 정리 경로로 들어갑니다. 이미 사용 중인 포트는 실행 전에 거부합니다. 셀 도중 서버가 종료되면 닫힌 포트에 남은 셀을 돌리지 않고 로그 끝부분과 함께 해당 엔진을 중단하며, 이 동작은 3절의 31B 실패 실행에서 나왔습니다. 보고되지 않은 셀이나 중단된 엔진이 있으면 종료 코드는 1이고, 인터럽트는 130을 반환합니다.

### 2.7 출력과 저장 위치

원본 클라이언트 JSON은 `bench_results/serving/<UTC 타임스탬프>/`에 저장되며(새로 gitignore에 추가, 기존 `/bench-results/` 항목과는 별개), 엔진별 서버와 클라이언트 로그가 함께 놓입니다. shape마다 에픽의 열 구성대로 Markdown 표를 출력합니다. CSV 행은 이슈의 19개 열로 `docs/benchmark_results/serving_compare.csv`에 셀 단위로 추가되므로, 중간에 끊긴 실행도 끝난 셀은 남습니다. `server_args`는 저장소 상대 경로와 `~` 경로로 기록되어 호스트마다 홈 디렉터리가 행에 박히지 않습니다. 이 PR은 CSV를 커밋하지 않으며, 파일은 누군가 커밋하기로 한 첫 실행에서 생성됩니다.

## 3. 검증

이 보고서를 위해 spark-101에서 `2b3c5f4ad` 기준으로 다시 실행한 결과입니다.

| 검사 | 결과 |
|---|---|
| `python3 -m py_compile scripts/bench/serving_compare.py` | OK |
| `python3 -m unittest scripts/bench/serving_compare_test.py` | 테스트 19개 OK |
| `python3 -m unittest discover -s tests -p 'test_bench_serving_compare.py'` | OK |

단위 테스트는 합성 결과 JSON에 대한 guard, 서버와 클라이언트 명령 빌더, 플래그 대체, 리더보다 오래 사는 자식이 있는 프로세스 그룹 종료, CSV 열, 표 구성, `--dry-run`, 클라이언트 누락 오류를 다룹니다. `tests/test_bench_serving_compare.py`가 이를 다시 export하므로 CI의 `unittest discover -s tests` 실행에 포함됩니다.

PR 본문의 결과(여기서 다시 실행하지 않음): GB10에서 `cargo build --release --features cuda --bin mlxcel-server` 후 `--engine mlxcel --model models/gemma-4-e2b-it-4bit --concurrency 1,8 --shapes 512x128,8192x128`로 실제 실행한 결과 종료 코드 0, CSV 행 4개였고 모든 셀이 guard를 통과했습니다(c=1 512x128: 16개 완료, 0개 실패, 출력 토큰 2048). vLLM 0.34.0 클라이언트는 aarch64 호스트에 `uv pip install vllm`으로 설치되었고 mlxcel-server를 구동했습니다.

| 엔진 | Shape | TPOT c=1 | TTFT c=1 | 출력 tok/s c=8 | TPOT c=8 |
|---|---|---|---|---|---|
| mlxcel 0.9.0 | 512x128 | 12.64 ms | 53.4 ms | 166.0 | 46.50 ms |
| mlxcel 0.9.0 | 8192x128 | 14.28 ms | 1182.8 ms | 58.0 | 44.05 ms |

공유 호스트에서의 단일 실행이며 드라이버가 동작한다는 증거입니다. 기준선이 아닙니다.

Gemma 4 31B NVFP4의 c=1,8,32 실행은 GB10에서 표를 만들지 못했습니다. 첫 시도에서는 `NV_ERR_NO_MEMORY` 커널 로그가 나타난 뒤 c=1 도중 호스트 OOM killer가 mlxcel-server를 종료했고, guard는 CSV 행 없이 `NOT COMPARABLE: 3 of 16 requests failed`를 보고했습니다. 이 실행 때문에 드라이버는 이제 서버가 죽은 엔진을 중단합니다. 재시도에서 그 경로가 실행되었습니다(`exited with code -9 before it became healthy`, 종료 코드 1). 원인이 다른 작업에 의한 호스트 메모리 압박인지, `--parallel 32 --ctx-size 65536`이 GB10에서 31B에 맞지 않는 것인지는 밝혀지지 않았습니다. 반복된 NVRM 메모리 부족 이벤트는 GB10 멈춤의 전조이므로 세 번째 시도는 하지 않았습니다.

## 4. 남은 발견 사항과 미검증 부분

### 4.1 측정 프롬프트 집합이 concurrency 단계 간에 중첩됨

워밍업 시드 수정(2.3절)은 워밍업을 자기 셀에서 분리하지만, 한 shape의 셀은 모두 측정 시드를 쓰고 서버는 셀 사이에 계속 떠 있습니다. random 데이터셋은 오프셋을 순서대로 뽑고 프롬프트 `i`를 `offset_i + i`로 만들기 때문에, 프롬프트 수가 더 많은 집합은 더 작은 집합을 앞부분으로 그대로 포함합니다. vLLM 0.34.0 `RandomDataset`과 Gemma 4 토크나이저로 확인한 결과는 다음과 같습니다.

- c=1의 측정 프롬프트 16개는 c=8의 32개 중 앞 16개와 같습니다.
- c=8의 32개는 c=32의 128개 중 앞 32개와 같습니다.
- 8192 토큰 프롬프트는 같은 인덱스의 512 토큰 프롬프트와 첫 500 토큰을 공유합니다.

기본 단계에서는 c=8 요청의 절반, c=32 요청의 4분의 1이 같은 서버가 이미 처리한 프롬프트를 반복하고, 모든 8192 요청은 512 shape의 prefix로 시작합니다. vLLM의 automatic prefix caching, SGLang의 radix cache, mlxcel의 prompt cache가 이 prefix를 처리할 수 있으며, 그러면 이를 유지하는 엔진의 TTFT는 낮아지고 처리량은 올라갑니다. 이 내용은 클라이언트 소스에서 도출한 것이고, 어느 엔진의 수치에 미치는 영향도 측정하지 않았습니다. 가능한 수정은 엔진 간에는 동일하되 셀마다 다른 시드 오프셋을 쓰거나, 셀마다 서버를 재시작하는 것입니다. B200 기준 표도 실행 방식에 따라 같은 영향을 받았을 수 있습니다.

### 4.2 검증되지 않은 부분

- 드라이버로 vLLM이나 SGLang 서버를 실행한 적이 없습니다. 두 템플릿, SGLang의 `/v1/models` health 경로, 실제 vLLM 및 SGLang 자식 프로세스에 대한 프로세스 그룹 종료는 `--dry-run`과 단위 테스트로만 확인되었습니다.
- 인수 조건 1(세 엔진 모두 B200 표의 10% 이내)은 B200 측정 후속 작업으로 미뤄졌습니다.
- 31B NVFP4 mlxcel 설정은 GB10에서 끝까지 실행된 적이 없습니다.

## 5. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 이 보고서 이전 6개 |
| 추가 줄 | +1411 |
| 삭제 줄 | 0 |
| 새 드라이버 | `scripts/bench/serving_compare.py` (표준 라이브러리, `scripts/bench_serving_metrics.py` 재사용) |
| 운영 문서 | `scripts/bench/serving_compare.md` (venv 구성, 템플릿, 셀, 출력, guard 규칙, `gpu-lock` 사용) |
| 통합 | `docs/benchmarks.md`의 "Serving claims in CUDA performance PRs" 절이 이 스크립트를 측정 방법으로 지정 |
| 테스트 | `scripts/bench/serving_compare_test.py` (19개), `tests/test_bench_serving_compare.py`가 다시 export |
| 기타 | `/bench_results/`에 대한 `.gitignore` 항목 |
| mlxcel 런타임 코드 | 없음 |

## 6. 학습 포인트

- 클라이언트를 공유하는 것은 비교 가능성의 필요조건이지 충분조건이 아닙니다. 시드, 워밍업 내용, 셀 사이의 캐시 상태가 두 엔진이 같은 일을 했는지를 결정하며, 시드 기반 합성 데이터셋은 출력에 아무 흔적 없이 셀 간에 프롬프트를 반복할 수 있습니다.
- attribution guard는 결과가 행이 되는 지점에 두는 것이 가장 저렴합니다. 하나의 순수 함수로 두어 합성 JSON으로 테스트할 수 있었고, 31B 실패에서는 그럴듯해 보이는 c=1 수치를 만들었을 부분 실행을 걸러냈습니다.
- Python 추론 엔진의 서버 프로세스는 단일 프로세스가 아니라 트리입니다. 프로세스 그룹에 신호를 보내고 그룹을 폴링하며, 종료 중 추가 신호를 무시해야 벤치마크가 GPU를 쥔 자식 프로세스를 남기지 않습니다.

## 7. 후속 조치

- B200에서 세 엔진 기준 실행을 하고 에픽의 표와 비교합니다(인수 조건 1).
- 에픽의 하위 이슈들이 이 하네스로 전후 표를 보고하기 시작하기 전에, 셀마다 프롬프트가 겹치지 않도록 할지(4.1절) 결정합니다.
- 유휴 상태이고 새로 부팅한 GB10에서 31B NVFP4 mlxcel 설정을 다시 실행해 `--parallel 32 --ctx-size 65536`이 맞는지 확인합니다.
