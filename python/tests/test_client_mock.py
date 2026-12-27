"""Unit tests for LLM / AsyncLLM using httpx.MockTransport (no real server)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List

import anyio
import httpx
import pytest

import mlxcel
from mlxcel._common import (
    DEFAULT_TIMEOUT,
    UDS_BASE,
    connect_base_url,
    native_base_url,
    normalize_base_url,
)
from mlxcel._sampling import build_params

MODEL_ID = "mock-model"

# Captured request bodies, keyed by path, so tests can assert sampling mapping.
_LAST_BODY: Dict[str, Dict[str, Any]] = {}

# Captured request headers, keyed by path, so tests can assert auth behavior.
_LAST_HEADERS: Dict[str, Dict[str, str]] = {}


def _models_response(model_id: str = MODEL_ID) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "list",
            "data": [{"id": model_id, "object": "model", "created": 1, "owned_by": "user"}],
        },
    )


def _completion_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "model": MODEL_ID,
            "choices": [{"index": 0, "text": "generated text", "finish_reason": "stop"}],
        },
    )


def _chat_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": MODEL_ID,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "chat reply"},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def _sse(chunks: List[Dict[str, Any]]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(
        200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"}
    )


def _handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    body: Dict[str, Any] = {}
    if request.content:
        try:
            body = json.loads(request.content)
        except json.JSONDecodeError:
            body = {}
    _LAST_BODY[path] = body
    _LAST_HEADERS[path] = dict(request.headers)
    stream = bool(body.get("stream"))

    if path == "/v1/models":
        return _models_response()
    if path == "/v1/completions":
        if stream:
            return _sse(
                [
                    {"choices": [{"index": 0, "text": "gen ", "finish_reason": None}]},
                    {"choices": [{"index": 0, "text": "text", "finish_reason": "stop"}]},
                ]
            )
        return _completion_response()
    if path == "/v1/chat/completions":
        if stream:
            return _sse(
                [
                    {"choices": [{"index": 0, "delta": {"content": "chat "}}]},
                    {
                        "choices": [
                            {"index": 0, "delta": {"content": "reply"}, "finish_reason": "stop"}
                        ]
                    },
                ]
            )
        return _chat_response()
    if path == "/tokenize":
        return httpx.Response(200, json={"tokens": [1, 2, 3]})
    if path == "/detokenize":
        return httpx.Response(200, json={"content": "decoded"})
    return httpx.Response(404, json={"error": "not found"})


def _error_handler(request: httpx.Request) -> httpx.Response:
    """Like ``_handler`` but returns HTTP 500 on chat completions."""
    if request.url.path == "/v1/models":
        return _models_response()
    if request.url.path == "/v1/chat/completions":
        return httpx.Response(500, json={"error": {"message": "boom"}})
    return httpx.Response(404, json={"error": "not found"})


@pytest.fixture()
def llm() -> Any:
    _LAST_BODY.clear()
    _LAST_HEADERS.clear()
    transport = httpx.MockTransport(_handler)
    client = mlxcel.LLM(transport=transport)
    yield client
    client.close()


def test_model_auto_discovery(llm: Any) -> None:
    assert llm.model == MODEL_ID


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "timeout",
    [httpx.Timeout(5.0), 5.0, httpx.Timeout(7.0, read=None, pool=2.0), None],
    ids=["httpx-default", "scalar", "per-phase", "mlxcel-default"],
)
def test_request_timeouts(asynchronous: bool, timeout: Any) -> None:
    seen: List[tuple[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.extensions["timeout"]))
        return _handler(request)

    transport = httpx.MockTransport(handle)
    override = httpx.Timeout(3.0)

    async def go() -> None:
        async with mlxcel.AsyncLLM(transport=transport, timeout=timeout) as client:
            await client.generate("hi", timeout=override)
            await client.generate("hi")
            await client.tokenize("hi")

    if asynchronous:
        _run(go())
    else:
        with mlxcel.LLM(transport=transport, timeout=timeout) as client:
            client.generate("hi", timeout=override)
            client.generate("hi")
            client.tokenize("hi")

    expected = DEFAULT_TIMEOUT if timeout is None else httpx.Timeout(timeout)
    assert seen == [
        ("/v1/models", expected.as_dict()),
        ("/v1/completions", override.as_dict()),
        ("/v1/completions", expected.as_dict()),
        ("/tokenize", expected.as_dict()),
    ]


def test_explicit_model_id_skips_discovery() -> None:
    _LAST_BODY.clear()
    with mlxcel.LLM(transport=httpx.MockTransport(_handler), model_id="second") as client:
        assert client.model == "second"
        client.generate("hello")
    assert "/v1/models" not in _LAST_BODY
    assert _LAST_BODY["/v1/completions"]["model"] == "second"


def test_async_explicit_model_id_skips_discovery() -> None:
    _LAST_BODY.clear()

    async def go() -> None:
        transport = httpx.MockTransport(_handler)
        async with mlxcel.AsyncLLM(transport=transport, model_id="second") as client:
            assert client.model == "second"
            await client.chat([{"role": "user", "content": "hello"}])

    _run(go())
    assert "/v1/models" not in _LAST_BODY
    assert _LAST_BODY["/v1/chat/completions"]["model"] == "second"


def test_generate(llm: Any) -> None:
    assert llm.generate("hello") == "generated text"


def test_generate_passes_sampling(llm: Any) -> None:
    llm.generate("hello", max_tokens=42, temperature=0.5)
    body = _LAST_BODY["/v1/completions"]
    assert body["max_tokens"] == 42
    assert body["temperature"] == 0.5
    assert body["model"] == MODEL_ID


def test_generate_extra_body_passthrough(llm: Any) -> None:
    llm.generate("hello", top_k=20, min_p=0.05, repetition_penalty=1.1)
    body = _LAST_BODY["/v1/completions"]
    # Server-specific knobs land in the request body (extra_body merged in).
    assert body["top_k"] == 20
    assert body["min_p"] == 0.05
    assert body["repetition_penalty"] == 1.1


def test_stream(llm: Any) -> None:
    assert "".join(llm.stream("hello")) == "gen text"


def test_chat(llm: Any) -> None:
    assert llm.chat([{"role": "user", "content": "hi"}]) == "chat reply"


def test_chat_stream(llm: Any) -> None:
    out = "".join(llm.chat_stream([{"role": "user", "content": "hi"}]))
    assert out == "chat reply"


def test_models(llm: Any) -> None:
    assert llm.models() == [MODEL_ID]


def test_tokenize(llm: Any) -> None:
    assert llm.tokenize("hi", add_special=True) == [1, 2, 3]
    assert _LAST_BODY["/tokenize"] == {"content": "hi", "add_special": True}


def test_detokenize(llm: Any) -> None:
    assert llm.detokenize([1, 2, 3]) == "decoded"
    assert _LAST_BODY["/detokenize"] == {"tokens": [1, 2, 3]}


def test_response_format_passthrough(llm: Any) -> None:
    schema = {"type": "json_object"}
    llm.chat([{"role": "user", "content": "hi"}], response_format=schema)
    body = _LAST_BODY["/v1/chat/completions"]
    assert body["response_format"] == schema


def test_response_format_on_generate_uses_extra_body(llm: Any) -> None:
    # response_format is chat-only for the OpenAI SDK; on the completions
    # endpoint it must be routed through extra_body (no TypeError) and still
    # reach the server inside the request body.
    schema = {"type": "json_object"}
    assert llm.generate("hi", response_format=schema) == "generated text"
    body = _LAST_BODY["/v1/completions"]
    assert body["response_format"] == schema


def test_top_logprobs_on_generate_folds_into_integer_logprobs(llm: Any) -> None:
    # Regression: completions.create has no top_logprobs parameter, so passing
    # it raised TypeError in the SDK. /v1/completions takes the top-k count as
    # the integer logprobs field instead.
    assert llm.generate("hi", top_logprobs=5) == "generated text"
    body = _LAST_BODY["/v1/completions"]
    assert body["logprobs"] == 5
    assert "top_logprobs" not in body


def test_chat_style_logprobs_on_stream_is_sent_as_integer(llm: Any) -> None:
    # A JSON boolean would fail the server's integer logprobs field.
    assert "".join(llm.stream("hi", logprobs=True, top_logprobs=3)) == "gen text"
    body = _LAST_BODY["/v1/completions"]
    assert body["logprobs"] == 3
    assert "top_logprobs" not in body


def test_top_logprobs_on_chat_stays_top_level(llm: Any) -> None:
    llm.chat([{"role": "user", "content": "hi"}], logprobs=True, top_logprobs=5)
    body = _LAST_BODY["/v1/chat/completions"]
    assert body["logprobs"] is True
    assert body["top_logprobs"] == 5


def test_reserved_kwarg_is_rejected(llm: Any) -> None:
    with pytest.raises(TypeError, match="stream"):
        llm.generate("hi", stream=True)
    with pytest.raises(TypeError, match="model"):
        llm.chat([{"role": "user", "content": "hi"}], model="other")


def test_extra_body_cannot_override_stream(llm: Any) -> None:
    with pytest.raises(TypeError, match="stream"):
        list(llm.stream("hi", extra_body={"stream": False}))
    with pytest.raises(TypeError, match="stream"):
        llm.generate("hi", extra_body={"stream": True})
    assert "/v1/completions" not in _LAST_BODY


@pytest.mark.parametrize("key", ["model", "prompt", "messages"])
def test_chat_rejects_reserved_extra_body_keys(llm: Any, key: str) -> None:
    with pytest.raises(TypeError, match=key):
        llm.chat([{"role": "user", "content": "hi"}], extra_body={key: None})
    assert "/v1/chat/completions" not in _LAST_BODY


# -- native-route authorization (regression: missing Bearer on /tokenize) ----


def test_native_routes_carry_bearer_when_api_key_set() -> None:
    _LAST_BODY.clear()
    _LAST_HEADERS.clear()
    transport = httpx.MockTransport(_handler)
    client = mlxcel.LLM(transport=transport, api_key="secret")
    try:
        client.tokenize("hi")
        client.detokenize([1, 2, 3])
    finally:
        client.close()
    assert _LAST_HEADERS["/tokenize"].get("authorization") == "Bearer secret"
    assert _LAST_HEADERS["/detokenize"].get("authorization") == "Bearer secret"


def test_native_routes_omit_auth_without_api_key(llm: Any) -> None:
    # The default fixture client has no api_key; the no-auth path must stay
    # intact so servers started without --api-key keep working.
    llm.tokenize("hi")
    llm.detokenize([1, 2, 3])
    assert "authorization" not in _LAST_HEADERS["/tokenize"]
    assert "authorization" not in _LAST_HEADERS["/detokenize"]


def test_openai_client_escape_hatch(llm: Any) -> None:
    from openai import OpenAI

    assert isinstance(llm.openai_client, OpenAI)
    resp = llm.openai_client.completions.create(model=llm.model, prompt="x")
    assert resp.choices[0].text == "generated text"


def test_http_error_propagates_as_openai_exception() -> None:
    import openai

    transport = httpx.MockTransport(_error_handler)
    client = mlxcel.LLM(transport=transport)
    try:
        with pytest.raises(openai.APIStatusError):
            client.chat([{"role": "user", "content": "hi"}])
    finally:
        client.close()


# -- mode-selection / validation --------------------------------------------


def test_both_model_and_connect_target_is_error() -> None:
    with pytest.raises(mlxcel.MlxcelError):
        mlxcel.LLM("some-model", base_url="http://localhost:8080/v1")


def test_no_args_is_error() -> None:
    with pytest.raises(mlxcel.MlxcelError):
        mlxcel.LLM()


def test_base_url_and_socket_is_error() -> None:
    with pytest.raises(mlxcel.MlxcelError):
        mlxcel.LLM(base_url="http://x/v1", socket="/tmp/x.sock")


# -- URL normalization -------------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://localhost:8080", "http://localhost:8080/v1"),
        ("http://localhost:8080/", "http://localhost:8080/v1"),
        ("http://localhost:8080/v1", "http://localhost:8080/v1"),
        ("http://localhost:8080/v1/", "http://localhost:8080/v1"),
    ],
)
def test_normalize_base_url(base_url: str, expected: str) -> None:
    assert normalize_base_url(base_url) == expected


@pytest.mark.parametrize(
    ("openai_base_url", "expected"),
    [
        ("http://localhost:8080/v1", "http://localhost:8080"),
        ("http://localhost:8080", "http://localhost:8080"),
    ],
)
def test_native_base_url(openai_base_url: str, expected: str) -> None:
    assert native_base_url(openai_base_url) == expected


def test_connect_base_url_normalizes_given_base_url() -> None:
    assert connect_base_url("http://localhost:8080") == "http://localhost:8080/v1"


def test_connect_base_url_defaults_to_socket_base() -> None:
    assert connect_base_url(None) == f"{UDS_BASE}/v1"


# -- sampling unit ----------------------------------------------------------


def test_build_params_splits_extra_body() -> None:
    params = build_params({"max_tokens": 10, "top_k": 5, "unknown_knob": "v"})
    assert params["max_tokens"] == 10
    assert params["extra_body"]["top_k"] == 5
    assert params["extra_body"]["unknown_knob"] == "v"


def test_build_params_caller_extra_body_wins() -> None:
    params = build_params(
        {"top_k": 5, "min_p": 0.05, "extra_body": {"top_k": 99, "meta": {"stream": True}}}
    )
    assert params["extra_body"] == {"top_k": 99, "min_p": 0.05, "meta": {"stream": True}}


def test_build_params_drops_none() -> None:
    params = build_params({"max_tokens": None, "temperature": 0.0})
    assert "max_tokens" not in params
    assert params["temperature"] == 0.0


def test_build_params_response_format_routing() -> None:
    schema = {"type": "json_object"}
    # Chat: top-level field.
    chat_params = build_params({"response_format": schema}, chat=True)
    assert chat_params["response_format"] == schema
    assert "extra_body" not in chat_params
    # Completions: routed through extra_body so completions.create won't raise.
    cmpl_params = build_params({"response_format": schema}, chat=False)
    assert "response_format" not in cmpl_params
    assert cmpl_params["extra_body"]["response_format"] == schema


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"top_logprobs": 4}, 4),
        ({"logprobs": True}, 0),
        ({"logprobs": True, "top_logprobs": 2}, 2),
        ({"logprobs": 3, "top_logprobs": 5}, 3),
        ({"logprobs": 0}, 0),
        ({"logprobs": False, "top_logprobs": 2}, None),
    ],
)
def test_build_params_completions_logprobs_shape(kwargs: Dict[str, Any], expected: Any) -> None:
    params = build_params(kwargs, chat=False)
    assert params.get("logprobs") == expected
    assert "top_logprobs" not in params
    assert "extra_body" not in params


def test_build_params_chat_keeps_logprobs_pair() -> None:
    params = build_params({"logprobs": True, "top_logprobs": 5}, chat=True)
    assert params == {"logprobs": True, "top_logprobs": 5}


def test_build_params_does_not_mutate_input_kwargs() -> None:
    raw: Dict[str, Any] = {"top_k": 5, "top_logprobs": 2, "extra_body": {"min_p": 0.05}}
    snapshot = {k: (dict(v) if isinstance(v, dict) else v) for k, v in raw.items()}
    build_params(raw, chat=False)
    assert raw == snapshot


def test_build_params_routes_by_sdk_signature() -> None:
    # The split follows the installed SDK, so every top-level key is one the
    # target create() accepts and the SDK cannot raise TypeError on it.
    import inspect

    from openai.resources.chat.completions import Completions as ChatCompletions
    from openai.resources.completions import Completions

    kwargs = {
        "max_tokens": 8,
        "logit_bias": {"1": 1},
        "user": "u",
        "response_format": {"type": "json_object"},
        "top_k": 5,
    }
    for chat, create in ((False, Completions.create), (True, ChatCompletions.create)):
        params = build_params(kwargs, chat=chat)
        accepted = set(inspect.signature(create).parameters)
        assert set(params) - {"extra_body"} <= accepted
        assert set(params.get("extra_body", {})).isdisjoint(accepted)
        assert params["extra_body"]["top_k"] == 5
    assert "response_format" in build_params(kwargs, chat=True)
    assert "response_format" in build_params(kwargs, chat=False)["extra_body"]


def test_build_params_rejects_non_mapping_extra_body() -> None:
    with pytest.raises(TypeError, match="extra_body"):
        build_params({"extra_body": [1]})


def test_async_generate_top_logprobs() -> None:
    _LAST_BODY.clear()

    async def go() -> str:
        async with mlxcel.AsyncLLM(transport=httpx.MockTransport(_handler)) as client:
            return await client.generate("hi", top_logprobs=2)

    assert _run(go()) == "generated text"
    assert _LAST_BODY["/v1/completions"]["logprobs"] == 2


# -- async ------------------------------------------------------------------


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_async_generate_and_discovery() -> None:
    _LAST_BODY.clear()
    transport = httpx.MockTransport(_handler)

    async def go() -> tuple[str, str, str]:
        client = mlxcel.AsyncLLM(transport=transport)
        try:
            text = await client.generate("hello", max_tokens=7)
            chat = await client.chat([{"role": "user", "content": "hi"}])
            return text, chat, client.model
        finally:
            await client.close()

    text, chat, model = _run(go())
    assert text == "generated text"
    assert chat == "chat reply"
    assert model == MODEL_ID
    assert _LAST_BODY["/v1/completions"]["max_tokens"] == 7


@pytest.mark.parametrize("backend", ["asyncio", "trio"])
def test_async_concurrent_generation_discovers_model_once(backend: str) -> None:
    if backend == "trio":
        pytest.importorskip("trio")

    async def go() -> None:
        started = 0
        all_started = anyio.Event()
        lookups = 0
        sent_models: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal lookups
            if request.url.path == "/v1/models":
                lookups += 1
                model_id = f"model-{lookups}"
                await all_started.wait()
                return _models_response(model_id)
            sent_models.append(json.loads(request.content)["model"])
            return _handler(request)

        async with mlxcel.AsyncLLM(transport=httpx.MockTransport(handler)) as client:
            # Hold discovery until all callers have entered generation, not
            # until they have all reached the transport (only one should).
            async def generate(i: int) -> None:
                nonlocal started
                started += 1
                if started == 8:
                    all_started.set()
                assert await client.generate(str(i)) == "generated text"

            with anyio.fail_after(10):
                async with anyio.create_task_group() as group:
                    for i in range(8):
                        group.start_soon(generate, i)
            assert lookups == 1
            assert sent_models == ["model-1"] * 8
            assert await client.models() == ["model-2"]
            assert await client.models() == ["model-3"]
            assert client.model == "model-1"

    anyio.run(go, backend=backend)


@pytest.mark.parametrize("cancel", [False, True])
def test_async_model_discovery_retries_after_failure(cancel: bool) -> None:
    async def go() -> None:
        discovering = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models" and not discovering.is_set():
                discovering.set()
                if cancel:
                    await asyncio.Event().wait()
                return httpx.Response(200, json={"object": "list", "data": []})
            return _handler(request)

        async with mlxcel.AsyncLLM(transport=httpx.MockTransport(handler)) as client:
            async with asyncio.timeout(5):
                first = asyncio.create_task(client.generate("first"))
                await discovering.wait()
                if cancel:
                    first.cancel()
                with pytest.raises(asyncio.CancelledError if cancel else mlxcel.MlxcelError):
                    await first
                assert await client.generate("retry") == "generated text"
                assert client.model == MODEL_ID

    _run(go())


def test_async_extra_body_cannot_override_stream() -> None:
    _LAST_BODY.clear()

    async def go() -> None:
        async with mlxcel.AsyncLLM(transport=httpx.MockTransport(_handler)) as client:
            with pytest.raises(TypeError, match="stream"):
                await anext(client.stream("hi", extra_body={"stream": False}))

    _run(go())
    assert "/v1/completions" not in _LAST_BODY


def test_async_stream_and_tokenize() -> None:
    _LAST_BODY.clear()
    transport = httpx.MockTransport(_handler)

    async def go() -> tuple[str, list[int], str]:
        client = mlxcel.AsyncLLM(transport=transport)
        try:
            deltas = [d async for d in client.stream("hi")]
            tokens = await client.tokenize("hi")
            decoded = await client.detokenize([1, 2, 3])
            return "".join(deltas), tokens, decoded
        finally:
            await client.close()

    streamed, tokens, decoded = _run(go())
    assert streamed == "gen text"
    assert tokens == [1, 2, 3]
    assert decoded == "decoded"


def test_async_native_routes_carry_bearer_when_api_key_set() -> None:
    _LAST_BODY.clear()
    _LAST_HEADERS.clear()
    transport = httpx.MockTransport(_handler)

    async def go() -> None:
        client = mlxcel.AsyncLLM(transport=transport, api_key="secret")
        try:
            await client.tokenize("hi")
            await client.detokenize([1, 2, 3])
        finally:
            await client.close()

    _run(go())
    assert _LAST_HEADERS["/tokenize"].get("authorization") == "Bearer secret"
    assert _LAST_HEADERS["/detokenize"].get("authorization") == "Bearer secret"


def test_async_native_routes_omit_auth_without_api_key() -> None:
    _LAST_BODY.clear()
    _LAST_HEADERS.clear()
    transport = httpx.MockTransport(_handler)

    async def go() -> None:
        client = mlxcel.AsyncLLM(transport=transport)
        try:
            await client.tokenize("hi")
            await client.detokenize([1, 2, 3])
        finally:
            await client.close()

    _run(go())
    assert "authorization" not in _LAST_HEADERS["/tokenize"]
    assert "authorization" not in _LAST_HEADERS["/detokenize"]


def test_async_chat_stream() -> None:
    transport = httpx.MockTransport(_handler)

    async def go() -> str:
        client = mlxcel.AsyncLLM(transport=transport)
        try:
            chunks = [d async for d in client.chat_stream([{"role": "user", "content": "hi"}])]
            return "".join(chunks)
        finally:
            await client.close()

    assert _run(go()) == "chat reply"


def test_async_models() -> None:
    transport = httpx.MockTransport(_handler)

    async def go() -> list[str]:
        client = mlxcel.AsyncLLM(transport=transport)
        try:
            return await client.models()
        finally:
            await client.close()

    assert _run(go()) == [MODEL_ID]


def test_async_openai_client_escape_hatch() -> None:
    from openai import AsyncOpenAI

    transport = httpx.MockTransport(_handler)

    async def go() -> bool:
        client = mlxcel.AsyncLLM(transport=transport)
        try:
            return isinstance(client.openai_client, AsyncOpenAI)
        finally:
            await client.close()

    assert _run(go())


def test_async_model_property_raises_before_resolution() -> None:
    transport = httpx.MockTransport(_handler)

    async def go() -> None:
        client = mlxcel.AsyncLLM(transport=transport)
        try:
            # model property raises before any request has resolved the id
            with pytest.raises(mlxcel.MlxcelError):
                _ = client.model
        finally:
            await client.close()

    _run(go())


def test_async_ambiguous_args_is_error() -> None:
    async def go() -> None:
        with pytest.raises(mlxcel.MlxcelError):
            mlxcel.AsyncLLM("some-model", base_url="http://localhost:8080/v1")

    _run(go())


def test_async_no_args_is_error() -> None:
    async def go() -> None:
        with pytest.raises(mlxcel.MlxcelError):
            mlxcel.AsyncLLM()

    _run(go())
