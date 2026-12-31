"""Asynchronous client (:class:`AsyncLLM`) for an mlxcel server.

``AsyncLLM`` mirrors :class:`mlxcel.LLM` with ``async``/``await`` and async
iterators, backed by ``openai.AsyncOpenAI`` and ``httpx.AsyncClient``. The
managed-server lifecycle (spawn, readiness polling) runs synchronously inside
``__init__`` because it is a one-time blocking setup; every generation method is
async. The model id resolves lazily on the first generation call.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, Iterable, List, Optional, cast

import anyio
import httpx
from openai import AsyncOpenAI, Timeout

from ._common import (
    DEFAULT_TIMEOUT,
    UDS_BASE,
    ChatMessages,
    as_messages,
    connect_base_url,
    is_managed,
    native_base_url,
    normalize_base_url,
)
from ._sampling import build_params
from ._server import ManagedServer
from .errors import MlxcelError

if TYPE_CHECKING:
    from openai import AsyncStream
    from openai.types.chat import ChatCompletionChunk
    from openai.types.completion import Completion


class AsyncLLM:
    """Asynchronous mlxcel client mirroring :class:`mlxcel.LLM`.

    Use ``async with`` or call :meth:`close` (awaitable).
    """

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        model_id: Optional[str] = None,
        base_url: Optional[str] = None,
        socket: Optional[str] = None,
        api_key: Optional[str] = None,
        binary: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        timeout: Optional[httpx.Timeout] = None,
        startup_timeout: float = 600.0,
        auto_download: bool = True,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        **server_kwargs: Any,
    ) -> None:
        """Create an async client in managed or connect mode.

        The arguments mirror :class:`mlxcel.LLM`. Passing ``model`` selects managed
        mode: a local ``mlxcel serve`` process is spawned and supervised, and the
        spawn plus readiness wait runs *synchronously* inside ``__init__`` (it is a
        one-time blocking setup). Passing ``base_url``, ``socket`` without a model, or
        ``transport`` selects connect mode: no subprocess. Combining a model with
        ``base_url`` or ``transport`` raises :class:`~mlxcel.errors.MlxcelError`.
        Unlike the sync client, the model id resolves lazily on the first generation
        call; ``models()`` lists ids without resolving this one.

        Args:
            model: Model to serve in managed mode (passed to ``mlxcel serve -m``): a
                HuggingFace repo id or a local checkpoint path.
            model_id: Model id sent in inference requests. When supplied, skip model
                discovery; this does not change whether the client spawns a server.
            base_url: Base URL of a running server for connect mode, e.g.
                ``"http://localhost:8080/v1"`` (a missing ``/v1`` suffix is added).
            socket: Unix domain socket path. With ``model`` it is the bind path for the
                spawned server (default: a short unique path under ``/tmp``); without
                one it is the connect target.
            api_key: API key sent as the bearer token on every request. In managed mode
                it is also handed to the spawned server via the ``LLAMA_API_KEY``
                environment variable (never argv).
            binary: Path to (or name of) the ``mlxcel`` executable. Falls back to the
                ``MLXCEL_BIN`` environment variable, then ``mlxcel`` on ``PATH``,
                then a previously provisioned download, then an on-demand
                download (see ``auto_download``). Managed mode only.
            auto_download: Provision the engine binary on demand when no installed
                ``mlxcel`` is found. An installed binary (``binary=``,
                ``MLXCEL_BIN`` or ``PATH``) always wins over the download, and
                ``MLXCEL_NO_DOWNLOAD=1`` forbids fetching one entirely. Managed
                mode only.
            host: TCP host for the spawned server. Setting it (or ``port``) forces TCP
                instead of the default Unix socket. Managed mode only.
            port: TCP port for the spawned server; defaults to a free ephemeral port
                when TCP is in use. Managed mode only.
            timeout: httpx timeout for requests. Defaults to
                :data:`~mlxcel._common.DEFAULT_TIMEOUT` (generous 600-second read so a
                slow first token does not abort a long generation).
            startup_timeout: Seconds to wait for the spawned server's ``/health`` to
                report ready before raising
                :class:`~mlxcel.errors.MlxcelTimeoutError`. Managed mode only.
            transport: Injected async httpx transport (e.g. ``httpx.MockTransport`` in
                tests); implies connect mode.
            **server_kwargs: Extra options for the spawned ``mlxcel serve`` process:
                ``ctx_size``, ``n_predict``, ``alias``, ``warmup`` (map to the
                matching CLI flags), ``extra_args`` (a list of raw CLI arguments
                appended verbatim), and ``shutdown_grace``. Managed mode only.
        """
        # Set _closed before any call that can raise so __del__ never sees a
        # missing attribute even when __init__ fails early (e.g. bad arg combo).
        self._closed = False
        self._server: Optional[ManagedServer] = None
        self._http_client: Optional[httpx.AsyncClient] = None
        self._model = model_id
        self._model_lock: Optional[anyio.Lock] = None
        # Resolved API key, used to authorize native (/tokenize, /detokenize)
        # routes that bypass the OpenAI SDK's own Authorization injection. The
        # empty-or-None case stays unauthenticated to preserve the no-auth path.
        self._api_key = api_key
        timeout = DEFAULT_TIMEOUT if timeout is None else httpx.Timeout(timeout)

        managed = is_managed(model, base_url, socket, transport)

        try:
            if not managed:
                resolved_base = self._connect(base_url, socket, transport, timeout)
            else:
                assert model is not None
                resolved_base = self._spawn(
                    model,
                    binary,
                    host,
                    port,
                    socket,
                    api_key,
                    startup_timeout,
                    auto_download,
                    timeout,
                    server_kwargs,
                )

            self._client = AsyncOpenAI(
                base_url=resolved_base,
                api_key=api_key or "-",
                http_client=self._http_client,
                # The SDK treats httpx's 5s default as unset and may use httpx2.
                timeout=Timeout(**timeout.as_dict()),
            )
            self._base_url = resolved_base
        except BaseException:
            # close() is a coroutine and cannot be awaited from __init__, so
            # perform synchronous cleanup directly. The managed subprocess is
            # the critical resource; stopping it here ensures deterministic
            # reaping even when the caller never awaits close().
            if self._server is not None:
                self._server.close()
            # Drop the async http client reference. It has never been used so
            # no active connections exist; the pool will be released when the
            # object is collected.
            self._http_client = None
            raise

    # -- setup -------------------------------------------------------------

    def _connect(
        self,
        base_url: Optional[str],
        socket: Optional[str],
        transport: Optional[httpx.AsyncBaseTransport],
        timeout: httpx.Timeout,
    ) -> str:
        """Build the connect-mode async http client and return the base URL."""
        if transport is not None:
            resolved_base = connect_base_url(base_url)
            self._http_client = httpx.AsyncClient(
                transport=transport, base_url=resolved_base, timeout=timeout
            )
        elif socket is not None:
            uds_transport = httpx.AsyncHTTPTransport(uds=socket)
            self._http_client = httpx.AsyncClient(
                transport=uds_transport, base_url=UDS_BASE, timeout=timeout
            )
            resolved_base = f"{UDS_BASE}/v1"
        else:
            assert base_url is not None
            resolved_base = normalize_base_url(base_url)
            self._http_client = httpx.AsyncClient(base_url=resolved_base, timeout=timeout)
        return resolved_base

    def _spawn(
        self,
        model: str,
        binary: Optional[str],
        host: Optional[str],
        port: Optional[int],
        socket: Optional[str],
        api_key: Optional[str],
        startup_timeout: float,
        auto_download: bool,
        timeout: httpx.Timeout,
        server_kwargs: Dict[str, Any],
    ) -> str:
        """Spawn and wait for a managed server, build its async http client, return the base URL."""
        self._server = ManagedServer(
            model,
            binary=binary,
            auto_download=auto_download,
            host=host,
            port=port,
            socket_path=socket,
            api_key=api_key,
            startup_timeout=startup_timeout,
            **server_kwargs,
        )
        self._server.start()
        resolved_base = self._server.base_url
        if self._server.uds_path is not None:
            uds_transport = httpx.AsyncHTTPTransport(uds=self._server.uds_path)
            self._http_client = httpx.AsyncClient(
                transport=uds_transport, base_url=UDS_BASE, timeout=timeout
            )
        else:
            self._http_client = httpx.AsyncClient(
                base_url=resolved_base, timeout=timeout, trust_env=False
            )
        return resolved_base

    async def _resolve_model(self) -> str:
        if self._model is not None:
            return self._model
        # Create the lock inside the active HTTPX backend (asyncio or Trio).
        if self._model_lock is None:
            self._model_lock = anyio.Lock()
        async with self._model_lock:
            # Another caller may have resolved the model while we waited.
            if self._model is None:
                data = await self._client.models.list()
                items = list(data.data)
                if not items:
                    raise MlxcelError("Server reported no models from /v1/models.")
                self._model = items[0].id
            return self._model

    # -- properties --------------------------------------------------------

    @property
    def model(self) -> str:
        """The resolved model id.

        Raises:
            MlxcelError: if accessed before any request has resolved it. Await a
                generation call first, or pass ``model_id=`` when constructing the client.
        """
        if self._model is None:
            raise MlxcelError(
                "Model id not resolved yet. Await a generation call first, or pass model_id=."
            )
        return self._model

    @property
    def openai_client(self) -> AsyncOpenAI:
        """The configured ``openai.AsyncOpenAI`` instance."""
        return self._client

    # -- generation --------------------------------------------------------

    async def generate(self, prompt: str, **sampling: Any) -> str:
        """Generate a completion for ``prompt`` and return the text."""
        self._ensure_alive()
        model = await self._resolve_model()
        params = build_params(sampling, chat=False)
        resp = await self._client.completions.create(model=model, prompt=prompt, **params)
        return resp.choices[0].text or ""

    async def stream(self, prompt: str, **sampling: Any) -> AsyncIterator[str]:
        """Stream completion deltas; await generator.aclose() when stopping early."""
        self._ensure_alive()
        model = await self._resolve_model()
        params = build_params(sampling, chat=False)
        stream = cast(
            "AsyncStream[Completion]",
            await self._client.completions.create(
                model=model, prompt=prompt, stream=True, **params
            ),
        )
        async with stream:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].text:
                    yield chunk.choices[0].text

    async def chat(self, messages: ChatMessages, **sampling: Any) -> str:
        """Run a chat completion and return the assistant message content."""
        self._ensure_alive()
        model = await self._resolve_model()
        params = build_params(sampling, chat=True)
        resp = await self._client.chat.completions.create(
            model=model, messages=as_messages(messages), **params
        )
        return resp.choices[0].message.content or ""

    async def chat_stream(self, messages: ChatMessages, **sampling: Any) -> AsyncIterator[str]:
        """Stream chat content deltas; await generator.aclose() when stopping early."""
        self._ensure_alive()
        model = await self._resolve_model()
        params = build_params(sampling, chat=True)
        stream = cast(
            "AsyncStream[ChatCompletionChunk]",
            await self._client.chat.completions.create(
                model=model, messages=as_messages(messages), stream=True, **params
            ),
        )
        async with stream:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

    # -- model / tokenizer helpers ----------------------------------------

    async def models(self) -> List[str]:
        """List model ids advertised by the server."""
        self._ensure_alive()
        data = await self._client.models.list()
        return [m.id for m in data.data]

    async def tokenize(self, text: str, add_special: bool = False) -> List[int]:
        """Tokenize ``text`` via the server's native ``/tokenize`` route."""
        self._ensure_alive()
        resp = await self._raw_post("/tokenize", {"content": text, "add_special": add_special})
        return list(resp["tokens"])

    async def detokenize(self, tokens: Iterable[int]) -> str:
        """Decode token ids back to text via the native ``/detokenize`` route."""
        self._ensure_alive()
        resp = await self._raw_post("/detokenize", {"tokens": list(tokens)})
        return str(resp["content"])

    async def _raw_post(self, path: str, json: Dict[str, Any]) -> Dict[str, Any]:
        assert self._http_client is not None
        url = native_base_url(self._base_url) + path
        # The OpenAI SDK injects Authorization on /v1/* routes, but these native
        # routes go through the bare httpx client, so add the bearer token here
        # when a key was supplied. With no key, omit the header to keep the
        # no-auth path working against servers started without --api-key.
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
        response = await self._http_client.post(url, json=json, headers=headers)
        response.raise_for_status()
        result: Dict[str, Any] = response.json()
        return result

    # -- lifecycle ---------------------------------------------------------

    def _ensure_alive(self) -> None:
        if self._server is not None:
            self._server.ensure_alive()

    async def close(self) -> None:
        """Close HTTP and stop the managed server, yielding on asyncio.

        Cancellation during managed shutdown is propagated after that shutdown
        finishes, so the child cleanup is not left running in the background.
        Other async backends, and a loop whose executor no longer accepts
        work, retain the previous synchronous managed cleanup.
        """
        if self._closed:
            return
        self._closed = True
        try:
            if self._http_client is not None:
                await self._http_client.aclose()
        finally:
            # HTTP cleanup can raise (or be cancelled). Still reap our child.
            if self._server is not None:
                # Process waits and log-thread joins must not block the loop.
                # Keep the one worker alive across cancellation, including a
                # second cancel(), and finish reaping before propagating it.
                try:
                    loop = asyncio.get_running_loop()
                    cleanup = loop.run_in_executor(None, self._server.close)
                except RuntimeError:
                    # Either there is no asyncio loop (HTTPX also supports
                    # other backends, e.g. Trio), or the loop's executor no
                    # longer takes work: it was shut down, or the interpreter
                    # is exiting. Reap synchronously, as before, instead of
                    # leaving the child running behind a client that is already
                    # marked closed. Do not return from this finally block: an
                    # HTTP-close error must propagate.
                    self._server.close()
                else:
                    cancelled = None
                    while not cleanup.done():
                        try:
                            # wait() never cancels the worker and never raises
                            # its error, so the outcome is read once below.
                            await asyncio.wait((cleanup,))
                        except asyncio.CancelledError as exc:
                            cancelled = exc
                    # Retrieve the worker's outcome first so a failure is never
                    # reported as unretrieved, but let a cancellation that
                    # arrived meanwhile win: swallowing it would break the
                    # caller's cancel() and timeout contracts.
                    error = cleanup.exception()
                    if cancelled is not None:
                        raise cancelled
                    if error is not None:
                        raise error

    async def __aenter__(self) -> "AsyncLLM":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    def __del__(self) -> None:
        # Best-effort synchronous cleanup at GC time. The async connection pool
        # is released by dropping the reference; the managed subprocess is reaped
        # via ManagedServer.close() which is synchronous. Do NOT attempt to run
        # the event loop or await close() here: the loop may already be gone at
        # interpreter shutdown. The correct API remains `await close()` or
        # `async with`.
        if self._closed:
            return
        try:
            if self._server is not None:
                self._server.close()
            self._http_client = None
        except Exception:
            pass


__all__ = ["AsyncLLM"]
