"""Map Python keyword arguments to OpenAI request fields.

The OpenAI Python SDK accepts a fixed set of keyword arguments on
``completions.create`` and ``chat.completions.create`` and raises ``TypeError``
on anything else. The two sets differ (``response_format`` and
``top_logprobs`` exist only on chat) and they change between SDK releases, so
the split is read from the installed SDK's ``create`` signatures instead of a
hand-kept list. Everything the SDK method does not accept, such as mlxcel's
extra sampling knobs (``top_k``, ``min_p``, ``repetition_penalty``, DRY
sampling), goes through the SDK's ``extra_body`` escape hatch so the server
still receives it in the JSON request body.
"""

from __future__ import annotations

import inspect
from functools import cache
from typing import Any, Callable, Dict, FrozenSet, Tuple

# Server-specific sampling knobs. None of them is in the OpenAI schema, so they
# always travel in ``extra_body``; the list documents what the server reads.
_EXTRA_BODY_FIELDS: Tuple[str, ...] = (
    "top_k",
    "min_p",
    "repetition_penalty",
    "repeat_penalty",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
)

# ``create`` parameters the client sets itself. A caller passing one would
# either clash with the client's own argument or, through ``extra_body``,
# silently override it in the request body (``stream`` would desynchronize the
# SDK's response parsing), so they are rejected up front.
_RESERVED: FrozenSet[str] = frozenset({"model", "prompt", "messages", "stream"})


def _reject_reserved(fields: Dict[str, Any], source: str) -> None:
    reserved = _RESERVED.intersection(fields)
    if reserved:
        names = ", ".join(sorted(reserved))
        raise TypeError(f"{names} is set by the mlxcel client and cannot be passed {source}")


def _keyword_params(create: Callable[..., Any]) -> FrozenSet[str]:
    params = inspect.signature(create).parameters
    return frozenset(name for name in params if name != "self") - _RESERVED - {"extra_body"}


@cache
def _sdk_params(chat: bool) -> FrozenSet[str]:
    """Keyword arguments the installed SDK accepts on the target ``create``."""
    if chat:
        from openai.resources.chat.completions import Completions as ChatCompletions

        return _keyword_params(ChatCompletions.create)
    from openai.resources.completions import Completions

    return _keyword_params(Completions.create)


def _to_completions_logprobs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Rewrite chat-style logprob arguments into the legacy completions shape.

    Chat takes ``logprobs: bool`` plus ``top_logprobs: int``; completions takes
    a single integer ``logprobs`` (the top-k count, 0-5) and has no
    ``top_logprobs``. A chat-style call on ``generate``/``stream`` would send a
    JSON boolean the server's integer field rejects, so it is folded into the
    integer form here. An integer ``logprobs`` is already in completions form
    and wins over ``top_logprobs``.
    """
    if "logprobs" not in kwargs and "top_logprobs" not in kwargs:
        return kwargs
    out = dict(kwargs)
    logprobs = out.pop("logprobs", None)
    top_logprobs = out.pop("top_logprobs", None)
    if isinstance(logprobs, bool):
        if logprobs:
            out["logprobs"] = top_logprobs if top_logprobs is not None else 0
    elif logprobs is not None:
        out["logprobs"] = logprobs
    elif top_logprobs is not None:
        out["logprobs"] = top_logprobs
    return out


def build_params(kwargs: Dict[str, Any], *, chat: bool = True) -> Dict[str, Any]:
    """Split caller kwargs into OpenAI request fields plus an ``extra_body`` payload.

    Keyword arguments the installed SDK's ``create`` accepts for the target
    endpoint are passed through as top-level parameters. Everything else
    (recognized server knobs and unknown keys alike) is collected into
    ``extra_body`` rather than dropped, since the SDK rejects unexpected
    top-level keys. An explicit ``extra_body=`` mapping supplied by the caller
    is merged in last and takes precedence, so advanced users can send
    arbitrary server fields.

    For the completions endpoint, chat-style ``logprobs=True`` /
    ``top_logprobs=k`` are converted to the integer ``logprobs=k`` that
    endpoint takes.

    Args:
        kwargs: Raw keyword arguments from a generate/chat call. Not modified.
        chat: True when building params for ``chat.completions.create``; False
            when building for the plain ``completions.create`` endpoint.

    Returns:
        A new dict suitable for splatting into the OpenAI ``create`` call.

    Raises:
        TypeError: A reserved argument (``model``, ``prompt``, ``messages``,
            ``stream``) was passed, or ``extra_body`` is not a mapping.
    """
    _reject_reserved(kwargs, "as a kwarg")

    caller_extra_body = kwargs.get("extra_body")
    if caller_extra_body is not None:
        if not isinstance(caller_extra_body, dict):
            raise TypeError("extra_body must be a mapping")
        _reject_reserved(caller_extra_body, "in extra_body")

    fields = {k: v for k, v in kwargs.items() if k != "extra_body" and v is not None}
    if not chat:
        fields = _to_completions_logprobs(fields)

    accepted = _sdk_params(chat)
    params: Dict[str, Any] = {}
    extra_body: Dict[str, Any] = {}
    for key, value in fields.items():
        if key in accepted:
            params[key] = value
        else:
            extra_body[key] = value

    if caller_extra_body:
        extra_body.update(caller_extra_body)

    if extra_body:
        params["extra_body"] = extra_body

    return params


__all__ = ["build_params"]
