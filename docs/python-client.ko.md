# Python 클라이언트

[English](python-client.md) | [설치](installation.md)

`mlxcel`은 OpenAI 호환 서버(`mlxcel serve`)를 Python에서 구동하는 순수 Python 클라이언트를 제공합니다. 로컬 서버 프로세스를 직접 띄우고 관리하거나(managed 모드), 이미 실행 중인 서버에 접속합니다(connect 모드). 서비스 중인 모델 id를 자동으로 찾아내고, 전체 API 표면(tools, `response_format`, logprobs, 멀티모달)을 쓰기 위한 원본 `openai` 클라이언트도 그대로 노출합니다.

이 문서는 Python 통합의 Phase 1에 해당합니다. 기존 HTTP 서버 위에만 올라가며 네이티브 확장도, Rust 추론 코어 변경도 없습니다. 패키지는 [`python/`](../python)에 있고 import 이름은 `mlxcel`입니다.

## 설치

```bash
pip install ./python          # 저장소 체크아웃에서
pip install "./python[dev]"     # pytest, ruff, mypy 추가
```

Python 3.11 이상이 필요합니다. 런타임 의존성은 `openai>=1.40`, `httpx>=0.27`, `platformdirs>=4.0`입니다. managed 모드에는 `mlxcel` 엔진 바이너리가 추가로 필요합니다. 휠에는 바이너리가 들어 있지 않고(Linux CUDA 빌드는 수백 MB라 PyPI 파일당 한도를 넘습니다), 클라이언트가 필요할 때 내려받습니다. [엔진 바이너리 확보하기](#엔진-바이너리-확보하기)를 보십시오.

## 엔진 바이너리 확보하기

managed 모드에는 `mlxcel` 실행 파일이 필요합니다. 클라이언트는 아래 순서로 찾고, 처음 발견한 것에서 멈춥니다.

1. `LLM` / `AsyncLLM`에 넘긴 `binary=` 인자.
2. `MLXCEL_BIN` 환경 변수.
3. `PATH` 위의 `mlxcel` (예: Homebrew 설치).
4. 이전에 내려받아 캐시에 있는 바이너리 — 단, 고정된 릴리스의 캐시 항목만 해당합니다
   (다른 버전의 캐시는 그 버전을 직접 지정할 때만 사용됩니다).
5. 고정된 릴리스의 온디맨드 다운로드 — 위 어디에도 없을 때만.

즉 직접 설치한 엔진이 항상 우선이고, 다운로드는 아무것도 없을 때의 폴백입니다.

### 온디맨드 프로비저닝

macOS arm64 또는 Linux에서, 설치된 바이너리 없이 managed 모드를 처음 쓰면 해당 플랫폼의 릴리스 자산을 내려받고, 공개된 `.sha256`과 대조해 검증하고, 실행 파일을 버전별 캐시에 풀어 실행합니다.

```python
import mlxcel

# PATH에 mlxcel이 없으면 다운로드 로그를 찍고 실행합니다.
with mlxcel.LLM("mlx-community/gemma-4-E2B-it-qat-4bit") as llm:
    print(llm.generate("hello"))
```

모델을 로드하지 않고 미리 받아 두려면(CI, 에어갭 스테이징, 배포 첫 실행):

```bash
python -m mlxcel install              # 고정 릴리스
python -m mlxcel install --version 0.8.1
python -m mlxcel install --force      # 캐시가 있어도 다시 받기
python -m mlxcel install -v           # 프로비저닝 단계 출력 (캐시 적중은 DEBUG)
```

Python 형태는 `mlxcel.download_binary(version=None, force=False) -> str`이고, 해석된 경로를 반환합니다. `mlxcel.find_cached_binary()`와 `mlxcel.clear_cache()`로 캐시를 조회하고 초기화합니다.

캐시는 플랫폼의 사용자 캐시 디렉터리 아래에 버전별로 나뉘어 여러 릴리스가 공존합니다.

| 플랫폼 | 경로 |
|---|---|
| macOS | `~/Library/Caches/mlxcel/bin/<version>/bin/mlxcel` |
| Linux | `~/.cache/mlxcel/bin/<version>/bin/mlxcel` |

설치 단위는 실행 파일 하나가 아니라 **버전 디렉터리 전체**이고, 엔진이 런타임 파일을
자기 위치 기준으로 찾기 때문에 런타임 파일들이 엔진이 있는 디렉터리에 그대로 남도록
배치합니다.

| 경로 | 내용 |
|---|---|
| `<version>/bin/mlxcel` | 엔진 본체 |
| `<version>/bin/mlx.metallib` | macOS 전용: Metal 커널. 엔진과 같은 디렉터리에서 탐색됩니다 |
| `<version>/bin/mlxcel-server` | macOS 전용: 동반 서버 바이너리. Linux 자산에는 서버가 없고, 클라이언트도 내려받지 않습니다 |
| `<version>/include/...` | Linux 전용: 런타임 JIT가 컴파일할 때 쓰는 CCCL / CUTLASS 헤더 |

macOS에서 `mlxcel`만 두어도 `--version` 같은 일반 하위 명령은 정상 동작합니다. 다만 Metal
커널을 로드하는 경로(추론, `tune`)는 `SIGTRAP`으로 죽고 아무것도 출력하지 않습니다. MLX의
Metal 디바이스 로더가 실행 파일이 있는 디렉터리만 탐색하기 때문이며, Homebrew 공식도 같은
세 파일을 함께 설치합니다. Linux에서는 JIT가 `<exe-dir>/../include`를 찾으므로 헤더 트리를
그 위치에 둡니다.

플랫폼과 자산 대응:

| OS / arch | 릴리스 자산 |
|---|---|
| macOS arm64 | `mlxcel-macos-aarch64.zip` |
| Linux x86_64 | `mlxcel-linux-x86_64-cuda13.zip` |
| Linux aarch64 | `mlxcel-linux-aarch64-cuda13.zip` |

그 밖의 플랫폼(Windows, macOS Intel)은 공개된 바이너리가 없습니다. managed 모드는 connect 모드와 수동 설치 경로를 안내하는 `MlxcelServerError`를 발생시킵니다.

### 다운로드 끄기

자동 다운로드를 금지하려면 `MLXCEL_NO_DOWNLOAD=1`을 설정하거나 `auto_download=False`를 넘깁니다. 직접 설치한 바이너리는 여전히 찾아서 쓰고, 5번 단계만 건너뜁니다. 네트워크로 무엇도 받아오면 안 되는 호스트를 위한 설정입니다. `python -m mlxcel install`을 직접 실행하는 것은 명시적 요청이므로 이 변수로 막히지 않습니다.

### 버전 고정

클라이언트는 자신이 프로비저닝할 엔진 릴리스를 고정합니다(현재 `0.8.1`). 그래야 클라이언트 릴리스가 조용히 "최신"을 따라가 호환되지 않는 엔진을 집어오는 일이 없습니다. 고급 사용자는 `MLXCEL_RELEASE`로, 한 번의 설치에 한해서는 `--version`으로 덮어쓸 수 있습니다. 직접 설치한 바이너리는 버전이 무엇이든 그대로 사용합니다. 단, `PATH`에 있거나 `binary=` / `MLXCEL_BIN`으로 넘긴 경우이고, 프로비저닝 캐시는 버전별로 키가 잡히므로 다른 릴리스의 캐시 엔진은 그 버전을 직접 지정할 때(핀, `MLXCEL_RELEASE`, `--version`)만 사용됩니다.

### Linux와 CUDA 13

Linux 자산은 CUDA 13 기준으로 빌드됩니다. 호스트 CUDA가 다르면 내려받은 바이너리가 실행되지 않을 수 있습니다. 그때는 해당 툴킷에 맞는 서버로 connect 모드를 쓰거나, 맞는 엔진을 직접 설치해 `binary=` / `MLXCEL_BIN`으로 넘기십시오.

### 무결성

내려받은 바이너리는 공개된 `.sha256`과 일치할 때만 실행됩니다. 헤더 레이아웃 두 가지는 설치 대신 거부합니다. `bin/` 옆에 `include/` 헤더 트리가 없는
Linux 아카이브와, 엔진이 있는 디렉터리부터 아카이브 루트까지 사이에 `include` 항목을 두었지만
설치 시 `<설치>/include`로 옮겨지는 단 하나의 트리도 아닌 아카이브입니다(엔진의 형제이거나,
패키지 디렉터리 이름이 `bin/`이 아니어서 더 위에 놓인 경우). 어느 쪽이든 설치를 마치지 않고 지금 거부합니다. 만약 Linux 엔진이 헤더 트리를 잃은 채 설치되었다면
나중에 첫 커널 컴파일에서 실패했을 것이고, 그게 깔끔한 프로비저닝 오류보다 나쁩니다. 불일치이거나 체크섬 파일이 비었거나 형식이 깨졌으면 `MlxcelServerError`를 발생시키고 실행 가능한 것을 남기지 않습니다. HTTP 실패(오프라인, 없는 릴리스)도 같은 오류로 수동 설치 안내를 주며, 멈춰서 기다리는 일은 없습니다.

### 대안

프로비저닝 대신 엔진을 직접 설치해도 클라이언트가 찾아 씁니다.

```bash
brew install lablup/tap/mlxcel          # macOS arm64
# 또는 소스에서 빌드해 target/release를 PATH에 추가
```

그 뒤 `binary=/path/to/mlxcel`을 넘기거나 `MLXCEL_BIN`을 설정하거나 `PATH`에 두십시오. 빌드는 [설치](installation.md)를 보십시오.

connect 모드는 로컬 엔진이 전혀 필요 없습니다. `base_url=` 또는 `socket=`으로 실행 중인 서버에 접속하십시오.

지원 플랫폼이지만 가속기 조합이 다른 경우 등 수동 설치가 필요하면, [릴리스 페이지](https://github.com/lablup/mlxcel/releases)에서 OS/arch에 맞는 자산을 골라 함께 공개된 `.sha256`으로 검증하고, 풀어낸 바이너리를 `binary=`로 넘기십시오.

## Managed 모드

모델을 넘기면 클라이언트가 `mlxcel serve`를 띄우고, 서버가 준비되었다고 보고할 때까지 기다렸다가, 종료 시 정리합니다. 모델은 리스너를 바인딩하기 전에 로드되고 워밍업되므로, 가중치를 처음 내려받는 실행은 오래 걸릴 수 있습니다. 클라이언트는 넉넉한 `startup_timeout`(기본 600초)으로 `/health`를 폴링하면서 자식 프로세스의 조기 종료를 감시합니다.

```python
import mlxcel

with mlxcel.LLM("mlx-community/gemma-4-E2B-it-qat-4bit") as llm:
    text = llm.generate("def fib(n):", max_tokens=128, temperature=0.7)
    print(text)

    reply = llm.chat([{"role": "user", "content": "Hello"}], max_tokens=64)
    print(reply)

    print(llm.model)       # /v1/models에서 자동으로 찾은 모델 id
    print(llm.models())    # ["<id>"]
    ids = llm.tokenize("hello world")
    print(llm.detokenize(ids))
```

컨텍스트 매니저(`with`) 형태를 권장합니다. 종료가 보장됩니다. 클라이언트는 `atexit` 정리와 최선 노력 finalizer도 등록하므로 핸들이 새더라도 서버는 멈춥니다.

managed 모드 주요 인자: `binary=`, `auto_download=`, `host=`/`port=`(TCP를 강제하고 그곳에 바인딩), `socket=`(명시적 Unix 소켓 경로), `api_key=`, `ctx_size=`, `n_predict=`, `alias=`, `warmup=`, `extra_args=[...]`(`mlxcel serve`로 그대로 전달), `startup_timeout=`.

마지막 묶음(`ctx_size=`, `n_predict=`, `alias=`, `warmup=`, `extra_args=`)은 `**server_kwargs`로 전달됩니다. 즉 추가 키워드 인자는 클라이언트가 아니라 띄운 `mlxcel serve` 프로세스를 설정합니다.

```python
with mlxcel.LLM(
    "mlx-community/gemma-4-E2B-it-qat-4bit",
    ctx_size=8192,
    warmup=False,
    extra_args=["--parallel", "1"],
) as llm:
    print(llm.generate("hello", max_tokens=32))
```

## Connect 모드

모델 없이 `base_url=` 또는 `socket=`을 넘기면 직접 띄운 서버와 통신합니다. 하위 프로세스를 만들지도 관리하지도 않습니다.

```python
# TCP
llm = mlxcel.LLM(base_url="http://localhost:8080/v1")

# Unix 도메인 소켓
llm = mlxcel.LLM(socket="/tmp/mlxcel.sock")

print(llm.generate("Hello"))
llm.close()
```

맞는 서버는 CLI로 띄웁니다.

```bash
# TCP
mlxcel serve -m mlx-community/gemma-4-E2B-it-qat-4bit --host 127.0.0.1 --port 8080

# Unix 도메인 소켓: --host가 .sock으로 끝나면 소켓 모드
mlxcel serve -m mlx-community/gemma-4-E2B-it-qat-4bit --host /tmp/mlxcel.sock
```

모델과 `base_url=` 또는 `transport=`를 함께 넘기면 모드가 모호해지므로 `MlxcelError`가 납니다. `socket=`은 예외입니다. 모델과 함께 쓰면 띄울 서버의 바인딩 경로이고, 모델 없이 쓰면 접속 대상입니다.

## 보안: 다중 사용자 호스트

공용 장비에서 `/tmp` 아래 기본 소켓 경로는 전 세계에서 읽을 수 있습니다. 같은 장비의 다른 사용자가 당신이 띄운 서버에 접속해 요청을 보낼 수 있습니다. 이게 문제가 되는 배포라면, 본인만 읽을 수 있는 디렉터리 아래 경로를 `socket=`으로 지정하십시오. 예를 들어 `$XDG_RUNTIME_DIR`(모드 `0700`, 소유자 본인 uid) 아래입니다.

```python
import os, pathlib, mlxcel

runtime_dir = pathlib.Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

with mlxcel.LLM("mlx-community/gemma-4-E2B-it-qat-4bit", socket=str(runtime_dir / "mlxcel.sock")) as llm:
    print(llm.generate("hello"))
```

CLI로는 `mlxcel serve --host "$XDG_RUNTIME_DIR/mlxcel.sock"`입니다.

macOS에서도 기본값은 같은 짧은 이름의 `/tmp` 아래 경로입니다. macOS의 `$TMPDIR`은 `/var/folders/...`라는 긴 경로로 펼쳐져 `sun_path` 한도를 넘기므로 클라이언트가 그것을 쓰지 않습니다. 따라서 위의 `/tmp` 주의 사항은 macOS에도 그대로 적용되며, 공용 macOS 호스트에서 소켓을 사적으로 유지하려면 위에서 설명한 명시적 `socket=`을 쓰십시오. Linux에서 로그인 세션이 없으면 `$XDG_RUNTIME_DIR`이 없을 수 있습니다. 그때는 홈 디렉터리 아래 `0700` 하위 디렉터리를 쓰십시오.

## 스트리밍

`stream`과 `chat_stream`은 도착하는 대로 텍스트 델타를 내놓습니다.

```python
with mlxcel.LLM("mlx-community/gemma-4-E2B-it-qat-4bit") as llm:
    for delta in llm.stream("Write a haiku about autumn"):
        print(delta, end="", flush=True)

    for delta in llm.chat_stream([{"role": "user", "content": "List three uses for a Pi."}]):
        print(delta, end="", flush=True)
```

실행 가능한 예제는 [`python/examples/streaming.py`](../python/examples/streaming.py)에 있습니다.

## 채팅

`chat`은 어시스턴트 메시지 내용을 문자열로 반환합니다.

```python
messages = [
    {"role": "system", "content": "You are concise."},
    {"role": "user", "content": "What is MLX?"},
]
print(llm.chat(messages, max_tokens=128, temperature=0.3))
```

## 샘플링 파라미터

`generate`와 `chat`은 OpenAI 샘플링 필드(`max_tokens`, `temperature`, `top_p`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `response_format`)를 그대로 받습니다. 어떤 키워드를 OpenAI 최상위 필드로 보낼지는 설치된 `openai` SDK의 해당 엔드포인트 `create` 시그니처에서 읽으므로, SDK가 chat에서만 받는 필드(`response_format`, `top_logprobs`)는 `generate` / `stream`에서 `TypeError` 없이 요청 본문으로 전달됩니다. 이 completions 호출에서는 chat 형식의 `logprobs=True, top_logprobs=k` 조합을 `/v1/completions`가 받는 정수 `logprobs=k`로 바꿉니다. `model`, `prompt`, `messages`, `stream`은 클라이언트가 직접 정하므로 넘기면 `TypeError`가 납니다. OpenAI 스키마에 없는 서버 전용 노브(`top_k`, `min_p`, `top_n_sigma`, `typical_p`, `repetition_penalty`, DRY 설정, `xtc_probability` / `xtc_threshold`, vLLM 호환 루프 감지 필드 `max_pattern_size` / `min_pattern_size` / `min_count`)도 **`extra_body=`로 감쌀 필요 없이** 이름 그대로 넘기면 클라이언트가 요청 본문으로 전달합니다. `top_k`가 모델 어휘 크기 이상이면 llama-server와 동일하게 모든 토큰을 유지합니다(`0`과 같은 비활성 처리).

```python
llm.generate("Once upon a time", max_tokens=200, top_p=0.9, top_k=40, min_p=0.05)
llm.generate("...", repetition_penalty=1.1, xtc_probability=0.1)
llm.generate("...", extra_body={"some_future_knob": 1})  # 명시적으로 감싸는 형태도 동작합니다
```

## 구조화 출력

서버의 llguidance 기반 제약 디코딩이 `response_format`을 존중하므로 스키마에 맞는 JSON을 강제할 수 있습니다.

```python
import json

schema = {
    "type": "json_schema",
    "json_schema": {
        "name": "person",
        "schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
            },
            "required": ["name", "age"],
            "additionalProperties": False,
        },
    },
}

reply = llm.chat(
    [{"role": "user", "content": "Invent a person as JSON."}],
    response_format=schema,
    max_tokens=128,
)
person = json.loads(reply)
```

실행 가능한 예제는 [`python/examples/structured_output.py`](../python/examples/structured_output.py)에 있고, 같은 요청을 원본 `openai_client`로 보내는 예도 포함합니다.

## `openai_client` 탈출구

편의 메서드가 다루지 않는 것(tools, logprobs, 비전·오디오 입력, Responses API)에는 설정된 OpenAI 클라이언트를 직접 쓰십시오. 같은 트랜스포트에 연결되어 있으므로 TCP와 Unix 소켓 구성 모두에서 동작합니다.

```python
oai = llm.openai_client   # openai.OpenAI (AsyncLLM이면 openai.AsyncOpenAI)
oai.chat.completions.create(
    model=llm.model,
    messages=[{"role": "user", "content": "Weather in SF?"}],
    tools=[...],
)
```

## 비동기 사용

`mlxcel.AsyncLLM`은 동기 API를 `async`/`await`와 비동기 이터레이터로 그대로 미러링합니다. 바탕은 `openai.AsyncOpenAI`와 `httpx.AsyncClient`입니다.

```python
import asyncio
import mlxcel

async def main():
    async with mlxcel.AsyncLLM("mlx-community/gemma-4-E2B-it-qat-4bit") as llm:
        print(await llm.generate("def fib(n):", max_tokens=128))
        async for delta in llm.stream("Write a haiku"):
            print(delta, end="", flush=True)

asyncio.run(main())
```

managed 서버 생명주기(스폰과 준비 폴링)는 한 번뿐인 블로킹 설정이라 생성자 안에서 동기로 돌아갑니다. 생성 호출은 모두 비동기입니다. 모델 id는 첫 생성 호출에서 지연 해석되므로, `llm.model`은 `generate`·`stream`·`chat`·`chat_stream`이 한 번 돈 뒤에 읽으십시오. 그전에 읽으면 `MlxcelError`가 납니다. `models()`는 서버가 공개하는 목록을 돌려줄 뿐 모델 id를 해석하지는 않습니다. 생성자의 첫 인자가 모드를 고릅니다. `model=`만 넘기면 managed 모드(서버 스폰)이고, `base_url=`이나 `transport=`와 함께 넘기면 이미 연결된 서버의 id를 덮어쓰는 대신 `MlxcelError`가 납니다.

## 오류

| 예외 | 발생 조건 |
|-----------|-------------|
| `MlxcelError` | 모든 클라이언트 오류의 기반 클래스(모호한 인자에도 사용) |
| `MlxcelServerError` | managed 서버가 뜨지 못하거나, 준비되지 않거나, 살아 있지 못할 때(수집한 stderr 꼬리를 함께 전달). 그리고 모든 프로비저닝 실패 — 설치된 바이너리를 찾지도 프로비저닝하지도 못했을 때, 해당 플랫폼에 공개된 자산이 없을 때, 요청한 릴리스가 존재하지 않을 때, 내려받은 압축 파일이 체크섬이나 레이아웃 검사를 통과하지 못했을 때 |
| `MlxcelTimeoutError` | managed 서버가 `startup_timeout` 안에 준비되지 않을 때 |

서버의 HTTP·API 오류는 원본 `openai` SDK 예외로 전파되므로(예: `openai.APIStatusError`) 상태 코드와 응답 본문이 그대로 보입니다. 이는 OpenAI 형태의 경로(`/v1/*`)에 해당합니다. 네이티브 `tokenize`·`detokenize`는 순수 `httpx` 클라이언트로 `/tokenize`·`/detokenize`에 요청하므로, 그쪽에서 서버 오류가 나면 `httpx.HTTPStatusError`가(전송 단계 실패라면 `httpx.RequestError`가) 발생합니다. `openai` 타입이 아닙니다. `Mlxcel*` 타입이 감싸는 것은 두 가지입니다. managed 서버의 생명주기, 그리고 클라이언트 쪽 설정과 프로비저닝 — 엔진 바이너리를 찾거나 내려받는 과정입니다. 실행 중인 서버가 실제로 만들어 낸 응답을 감싸지는 않습니다.

## 문제 해결

- **서버가 준비되지 않음.** 첫 실행은 리스너를 바인딩하기 전에 가중치를 내려받습니다. `startup_timeout`을 늘리고, 로깅을 켜서 진행을 보십시오: `logging.getLogger("mlxcel.server").setLevel(logging.INFO)`. 서버 stderr(다운로드·로드 진행 포함)가 그 로거로 전달됩니다.
- **엔진 프로비저닝 진행 상황.** 클라이언트는 수백 MB 규모의 엔진 다운로드를 `mlxcel.provision` 로거의 `WARNING`으로 알리므로, 별도 로깅 설정 없이도 그 줄이 보입니다. 캐시 적중과 일시적 재시도까지 보려면 그 로거를 `DEBUG`로 두십시오: `logging.getLogger("mlxcel.provision").setLevel(logging.DEBUG)`.
- **시작 시 stderr 꼬리가 붙은 `MlxcelServerError`.** 자식 프로세스가 준비 전에 종료되었습니다. 붙은 stderr가 보통 원인(모델 없음, 메모리 부족, 잘못된 플래그)을 알려줍니다.
- **바이너리를 찾을 수 없음.** 엔진을 설치하거나(`brew install lablup/tap/mlxcel` 또는 직접 빌드), `binary="/path/to/mlxcel"`을 넘기거나, `MLXCEL_BIN`을 설정하거나, `PATH`에 `mlxcel`을 두십시오. 어느 것도 없으면 managed 모드가 고정 릴리스를 내려받습니다. 단 `MLXCEL_NO_DOWNLOAD=1`이나 `auto_download=False`가 금지하면 설치된 바이너리 탐색만 수행하고, 그 오류가 위 경로들을 안내합니다.
- **프로비저닝 실패.** `python -m mlxcel`의 오류가 원인을 알려줍니다. `HTTP 404`는 대개 `.sha256` 형제 파일을 먼저 받다가 난 것이고, 해당 OS/arch와 릴리스에 공개된 자산이 없다는 뜻입니다. 거의 항상 존재하지 않는 `MLXCEL_RELEASE` / `--version`이 원인입니다. 미지원 플랫폼은 여기까지 오지 않습니다. 요청을 보내기 전에 `No prebuilt mlxcel binary is published for …` 오류를 냅니다. `Checksum mismatch`는 다운로드가 손상되었거나 변조되었다는 뜻이고 아무것도 실행되지 않았습니다. 다시 시도하고, 반복되면 자산을 직접 내려받아 `binary=`로 넘기십시오.
- **Unix 소켓 경로가 너무 김.** `sun_path`는 macOS에서 약 104바이트, Linux에서 108바이트입니다. macOS에서 `$TMPDIR`은 긴 `/var/folders/...` 경로로 확장되므로 클라이언트는 소켓을 `/tmp` 아래 짧은 이름으로 기본 설정합니다. 명시한 `socket=` 경로가 한도를 넘으면 명확한 오류를 내므로 더 짧은 경로를 넘기십시오.
- **포트가 이미 사용 중(TCP).** `port=`를 명시하지 않은 managed 모드에서 클라이언트가 빈 임시 포트를 고릅니다. 고정 포트가 필요할 때만 `port=`를 넘기십시오.
