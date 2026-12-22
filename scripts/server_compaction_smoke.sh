#!/usr/bin/env bash
# Request-local compaction smoke check against a running mlxcel-server.
#
# It boots nothing: point it at a server you started (a small window such as
# `--ctx-size 2048` keeps it quick), and it fails on the first check that does
# not hold. It reads the model id from `/v1/models` and the window from
# `/props` (`--ctx-size` overrides the latter), then builds a history of about
# 1.5x that window from repeated filler turns, with one planted fact in the
# first user turn, and checks:
#
#   1. `POST /v1/chat/completions`, JSON and `"stream": true`: 200, generated
#      text in `content` or `reasoning_content`, and the stream ends with
#      `[DONE]`. Compaction folds the overflowing history before generation.
#   2. `POST /v1/messages`, JSON and `"stream": true`: 200, and the stream
#      carries a `message_stop` event.
#   3. The same four requests with `"context_management": []` (compaction
#      disabled): 400 from the route's normal prompt admission, whose message
#      reads "exceeds the available context size". The error type follows
#      each route's envelope: `exceed_context_size_error` on Chat and
#      Anthropic's `invalid_request_error` on Messages (confirmed on GB10;
#      `--chat-overflow-type` and `--messages-overflow-type` override them).
#
# Whether the reply recalls the planted fact is printed but not required: a
# 1B model often loses it in the handoff.
#
# Response text is printed with repr, and each response body is capped at 16 MiB.
# `--timeout` bounds each socket operation, so `--deadline` (default 12 times
# `--timeout`, in seconds) bounds the whole run against a server that dribbles
# bytes.
#
# Usage:
#   ./scripts/server_compaction_smoke.sh --port 8099
#   ./scripts/server_compaction_smoke.sh --base-url http://127.0.0.1:8099 --ctx-size 2048
set -uo pipefail

base=""
port=8080
host=127.0.0.1
ctx_size=0
max_tokens=64
timeout=600
deadline=0
chat_overflow_type=exceed_context_size_error
messages_overflow_type=invalid_request_error

while [ $# -gt 0 ]; do
  case "$1" in
    --base-url) base=$2; shift 2 ;;
    --port) port=$2; shift 2 ;;
    --host) host=$2; shift 2 ;;
    --ctx-size) ctx_size=$2; shift 2 ;;
    --max-tokens) max_tokens=$2; shift 2 ;;
    --timeout) timeout=$2; shift 2 ;;
    --deadline) deadline=$2; shift 2 ;;
    --chat-overflow-type) chat_overflow_type=$2; shift 2 ;;
    --messages-overflow-type) messages_overflow_type=$2; shift 2 ;;
    -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$base" ] || base="http://${host}:${port}"

python3 - "$base" "$ctx_size" "$max_tokens" "$timeout" "$deadline" "$chat_overflow_type" "$messages_overflow_type" <<'PY'
import json
import signal
import sys
import urllib.error
import urllib.request

base, ctx_size, max_tokens, timeout, deadline, chat_overflow_type, messages_overflow_type = sys.argv[1:]
OVERFLOW_MESSAGE = "exceeds the available context size"
ctx_size, max_tokens, timeout = int(ctx_size), int(max_tokens), int(timeout)
deadline = int(deadline) or 12 * timeout
MAX_BODY = 16 * 1024 * 1024
FACT = "The vault code is 4817."
QUESTION = "What is the vault code I mentioned at the very start? Answer in one short sentence."


def fail(message):
    print(f"FAIL: {message}", file=sys.stderr)
    sys.exit(1)


def on_deadline(signum, frame):
    fail(f"the run did not finish within {deadline}s (--deadline)")


signal.signal(signal.SIGALRM, on_deadline)
signal.alarm(max(1, deadline))


def read_capped(source):
    data = source.read(MAX_BODY + 1)
    if len(data) > MAX_BODY:
        fail(f"a response body exceeded {MAX_BODY} bytes")
    return data.decode("utf-8", "replace")


def call(method, path, body=None):
    """Return (status, raw body text)."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, read_capped(response)
    except urllib.error.HTTPError as err:
        return err.code, read_capped(err)
    except (urllib.error.URLError, OSError) as err:
        fail(f"{method} {path} failed: {err!r}")


status, text = call("GET", "/health")
if status != 200:
    fail(f"GET /health returned {status}")
print(f"health              200 {text.strip()[:60]!r}")

status, text = call("GET", "/v1/models")
if status != 200:
    fail(f"GET /v1/models returned {status}")
try:
    model = json.loads(text)["data"][0]["id"]
except (ValueError, KeyError, IndexError):
    fail("GET /v1/models returned no model id")
print(f"models              200 {model!r}")

if ctx_size <= 0:
    status, text = call("GET", "/props")
    try:
        ctx_size = int(json.loads(text)["default_generation_settings"]["n_ctx"])
    except (ValueError, KeyError, TypeError):
        fail(f"GET /props returned {status} with no n_ctx; pass --ctx-size")
print(f"window              {ctx_size} tokens")


def count_tokens(content):
    status, text = call("POST", "/tokenize", {"content": content})
    if status == 200:
        try:
            return len(json.loads(text)["tokens"])
        except (ValueError, KeyError):
            pass
    return len(content) // 4 + 1


# Each filler turn stays near 1/16 of the window, so any one turn fits one
# summary pass, and the turns together reach about 1.5x the window.
sentence = "The quick brown fox jumps over the lazy dog near the quiet river bank. "
per_sentence = max(1, count_tokens(sentence))
turn_text = sentence * max(1, ctx_size // 16 // per_sentence)
per_turn = count_tokens(turn_text) + 8
pairs = max(2, (ctx_size * 3 // 2) // (2 * per_turn) + 1)
history = []
for index in range(pairs):
    lead = f"{FACT} Please remember it. " if index == 0 else ""
    history.append({"role": "user", "content": f"{lead}Note {index}: {turn_text}"})
    history.append({"role": "assistant", "content": f"Noted {index}. {turn_text}"})
history.append({"role": "user", "content": QUESTION})
print(f"history             {len(history)} messages, about {2 * pairs * per_turn} tokens")


def body(route, stream, disabled):
    request = {"model": model, "max_tokens": max_tokens, "temperature": 0, "stream": stream}
    if route == "/v1/chat/completions":
        request["messages"] = [{"role": "system", "content": "You are a helpful assistant."}]
        request["messages"] += history
    else:
        request["system"] = "You are a helpful assistant."
        request["messages"] = history
    if disabled:
        request["context_management"] = []
    return request


def sse_events(text):
    """Yield (event name, data payload) pairs of an SSE body."""
    event = None
    for line in text.splitlines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            yield event, line[5:].strip()
            event = None


def recall(text):
    return "recalled" if "4817" in text else "not recalled"


def check_chat(stream):
    label = "chat stream" if stream else "chat"
    status, text = call("POST", "/v1/chat/completions", body("/v1/chat/completions", stream, False))
    if status != 200:
        fail(f"{label} returned {status}: {text[:300]!r}")
    content, reasoning, done = "", "", not stream
    if stream:
        for _, payload in sse_events(text):
            if payload == "[DONE]":
                done = True
                continue
            for choice in json.loads(payload).get("choices", []):
                delta = choice.get("delta", {})
                content += delta.get("content") or ""
                reasoning += delta.get("reasoning_content") or ""
    else:
        message = json.loads(text)["choices"][0]["message"]
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
    generated = content.strip() or reasoning.strip()
    channel = "content" if content.strip() else ("reasoning only" if reasoning.strip() else "none")
    print(f"{label:<19} 200 done={done} channel={channel} fact={recall(content + reasoning)} text={(content or reasoning)[:60]!r}")
    if not generated:
        fail(f"{label} carried no generated text in either channel")
    if not done:
        fail(f"{label} did not end with [DONE]")


def check_messages(stream):
    label = "messages stream" if stream else "messages"
    status, text = call("POST", "/v1/messages", body("/v1/messages", stream, False))
    if status != 200:
        fail(f"{label} returned {status}: {text[:300]!r}")
    reply = ""
    if stream:
        events = list(sse_events(text))
        names = [event for event, _ in events]
        for _, payload in events:
            try:
                delta = json.loads(payload).get("delta", {})
            except ValueError:
                continue
            reply += delta.get("text") or delta.get("thinking") or ""
        print(f"{label:<19} 200 events={len(events)} message_stop={'message_stop' in names} fact={recall(reply)} text={reply[:60]!r}")
        if "message_stop" not in names:
            fail(f"{label} carried no message_stop event")
    else:
        message = json.loads(text)
        reply = "".join(block.get("text") or block.get("thinking") or "" for block in message.get("content", []))
        print(f"{label:<19} 200 stop_reason={message.get('stop_reason')} fact={recall(reply)} text={reply[:60]!r}")


def check_disabled(route, stream):
    chat = route == "/v1/chat/completions"
    label = ("chat" if chat else "messages") + (" stream" if stream else "")
    overflow_type = chat_overflow_type if chat else messages_overflow_type
    status, text = call("POST", route, body(route, stream, True))
    try:
        error = json.loads(text)["error"]
    except (ValueError, KeyError, TypeError):
        error = {}
    kind = error.get("type")
    print(f"{label + ' off':<19} {status} type={kind!r} message={str(error.get('message'))[:80]!r}")
    if status != 400:
        fail(f"{label} with compaction disabled returned {status}, expected 400: {text[:300]!r}")
    if kind != overflow_type:
        fail(f"{label} with compaction disabled returned error type {kind!r}, expected {overflow_type!r}")
    if OVERFLOW_MESSAGE not in str(error.get("message")):
        fail(f"{label} with compaction disabled did not fail prompt admission: {text[:300]!r}")


try:
    for stream in (False, True):
        check_chat(stream)
    for stream in (False, True):
        check_messages(stream)
    for route in ("/v1/chat/completions", "/v1/messages"):
        for stream in (False, True):
            check_disabled(route, stream)
except (ValueError, KeyError, IndexError, TypeError, AttributeError) as err:
    # A 200 whose body or SSE frame is not the expected shape is a failed check.
    fail(f"unexpected response shape: {err!r}")
print("OK")
PY
