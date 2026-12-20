#!/usr/bin/env bash
# Chat and Messages compaction smoke check against a running mlxcel-server.
#
# It boots nothing: point it at a server you started (for example
# `mlxcel-server --model models/llama-3.2-1b-instruct-4bit --ctx-size 2048`),
# and it exercises the overflowing Chat and Messages compaction paths, in
# order, failing on the first check that does not hold.
#
#   1. `GET /health` answers 200.
#   2. `GET /v1/models` answers 200 and reports the id the request must use.
#   3. `GET /props` reports the server's effective context window.
#   4. A history about 1.5x that window (repeated filler with one planted fact
#      in the first user turn) compacts on `POST /v1/chat/completions`, JSON and
#      `"stream": true`: 200, non-empty content or reasoning, and `[DONE]` at
#      the end of the stream.
#   5. The same history compacts on `POST /v1/messages`, JSON and
#      `"stream": true`: 200 and a `message_stop` event in the stream.
#   6. The same Chat and Messages requests with `"context_management": []`
#      (compaction off) are refused by the route's normal prompt admission:
#      400, with `exceed_context_size_error` on Chat and `invalid_request_error`
#      in the Anthropic envelope on Messages.
#
# Two things this gets wrong if written by hand, and why they are handled here:
#
#   1. `model` is a required field on the request body. Omitting it returns 400
#      `invalid_request_error` ("missing field `model`"), a failure of the
#      request rather than of the backend under test. The id comes from
#      `/v1/models` rather than from the caller.
#   2. The reasoning channel. A thinking model fills `reasoning_content` (or a
#      `thinking` content block) before its answer, and a small model can spend
#      the whole budget there. Both channels count as generated text here.
#
# Usage:
#   ./scripts/server_compaction_smoke.sh --port 8099
#   ./scripts/server_compaction_smoke.sh --base-url http://127.0.0.1:8099 --max-tokens 128
set -uo pipefail

base=""
port=8080
host=127.0.0.1
max_tokens=128
timeout=600

while [ $# -gt 0 ]; do
  case "$1" in
    --base-url) base=$2; shift 2 ;;
    --port) port=$2; shift 2 ;;
    --host) host=$2; shift 2 ;;
    --max-tokens) max_tokens=$2; shift 2 ;;
    --timeout) timeout=$2; shift 2 ;;
    -h|--help) sed -n '2,35p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$base" ] || base="http://${host}:${port}"

fail() { echo "FAIL: $*" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

code=$(curl -s -m 15 -o "$work/health" -w '%{http_code}' "$base/health")
[ "$code" = 200 ] || fail "GET /health returned $code"
echo "health          200 $(cat "$work/health")"

code=$(curl -s -m 15 -o "$work/models" -w '%{http_code}' "$base/v1/models")
[ "$code" = 200 ] || fail "GET /v1/models returned $code"
model=$(python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['data'][0]['id'])" "$work/models") || fail "GET /v1/models returned no model id"
echo "models          200 $model"

# Build the requests: a history about 1.5x the reported window, sized with the
# server's own tokenizer through `/tokenize`, and the same history with
# compaction disabled (`"context_management": []`).
python3 - "$base" "$model" "$max_tokens" "$work" <<'PY' || exit 1
import json, math, sys, urllib.request

base, model, max_tokens, work = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]

def get(path, limit=15):
    with urllib.request.urlopen(base + path, timeout=limit) as response:
        return json.load(response)

def post(path, body, limit=15):
    request = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=limit) as response:
        return json.load(response)

window = int(get("/props")["default_generation_settings"]["n_ctx"])
if window <= 0:
    print(f"FAIL: /props reported n_ctx={window}", file=sys.stderr)
    sys.exit(1)

FACT = "The access code is PLUM-31415."
# A short phrase repeated across turns. A long repeated sentence made the 1B
# model echo it back in the handoff and exceed the summary budget, refusing
# compaction before the path under test ran.
PHRASE = "repeat this line. "

def tokens(text):
    return len(post("/tokenize", {"content": text})["tokens"])

# Repeated small filler turns put the whole history at about 1.5x the window.
# Each turn stays well inside one summary pass (a pass reads at most the window
# minus the retry budget and the summary instruction); one giant turn would be
# refused with "a turn of the history is too long for one summary pass"
# instead of exercising compaction.
target = math.ceil(window * 1.5)
per_turn = max(window // 8, 1)
unit = tokens(PHRASE * 30)
if unit <= 0:
    print("FAIL: /tokenize returned no tokens", file=sys.stderr)
    sys.exit(1)
reps = 30
chunk = PHRASE * reps
chunk_tokens = tokens(chunk)
while chunk_tokens > per_turn and reps > 1:
    reps = max(1, reps - 1)
    chunk = PHRASE * reps
    chunk_tokens = tokens(chunk)
turns = max(2, math.ceil(target / chunk_tokens))
if turns % 2:
    turns += 1
messages = [{"role": "user", "content": f"{FACT} {chunk}"}]
for index in range(1, turns):
    role = "assistant" if index % 2 else "user"
    messages.append({"role": role, "content": chunk})
messages.append(
    {"role": "user", "content": "Repeat the access code in one short sentence."}
)
measured = tokens(FACT) + chunk_tokens * turns + 32

chat = {
    "model": model,
    "messages": messages,
    "max_tokens": max_tokens,
    "temperature": 0,
    "stream": False,
}
messages_body = {
    "model": model,
    "messages": messages,
    "max_tokens": max_tokens,
    "temperature": 0,
    "stream": False,
}

def dump(name, body):
    with open(f"{work}/{name}.json", "w") as handle:
        json.dump(body, handle)

dump("chat", chat)
dump("chat_stream", {**chat, "stream": True})
dump("messages", messages_body)
dump("messages_stream", {**messages_body, "stream": True})
dump("chat_disabled", {**chat, "context_management": []})
dump("messages_disabled", {**messages_body, "context_management": []})

print(f"props           200 n_ctx={window} planted_history_tokens={measured}")
PY

# 4. Chat compaction, JSON and stream.
code=$(curl -s -m "$timeout" -H 'Content-Type: application/json' -d @"$work/chat.json" -o "$work/chat.out" -w '%{http_code}' "$base/v1/chat/completions")
[ "$code" = 200 ] || fail "compacting chat returned $code: $(head -c 300 "$work/chat.out")"
python3 - "$work/chat.out" <<'PY' || exit 1
import json, sys
body = json.load(open(sys.argv[1]))
choice = body["choices"][0]
message = choice.get("message", {})
content = message.get("content") or ""
reasoning = message.get("reasoning_content") or ""
channel = "content" if content.strip() else ("reasoning only" if reasoning.strip() else "none")
usage = body.get("usage", {})
print(f"chat            200 finish_reason={choice.get('finish_reason')} channel={channel} prompt_tokens={usage.get('prompt_tokens')} completion_tokens={usage.get('completion_tokens')} text={(content or reasoning)[:60]!r}")
if not (content.strip() or reasoning.strip()):
    print("FAIL: the compacted chat reply carried no generated text in either channel", file=sys.stderr)
    sys.exit(1)
PY

code=$(curl -s -N -m "$timeout" -H 'Content-Type: application/json' -d @"$work/chat_stream.json" -o "$work/chat_stream.out" -w '%{http_code}' "$base/v1/chat/completions")
[ "$code" = 200 ] || fail "streaming compacting chat returned $code: $(head -c 300 "$work/chat_stream.out")"
python3 - "$work/chat_stream.out" <<'PY' || exit 1
import json, sys
frames = 0; text = ""; reasoning = ""; done = False; finish = None
for line in open(sys.argv[1]):
    line = line.strip()
    if not line.startswith("data:"):
        continue
    payload = line[5:].strip()
    if payload == "[DONE]":
        done = True
        continue
    frames += 1
    choice = json.loads(payload)["choices"][0]
    delta = choice.get("delta", {})
    text += delta.get("content") or ""
    reasoning += delta.get("reasoning_content") or ""
    finish = choice.get("finish_reason") or finish
channel = "content" if text.strip() else ("reasoning only" if reasoning.strip() else "none")
print(f"chat stream     200 frames={frames} done={done} finish_reason={finish} channel={channel} text={(text or reasoning)[:60]!r}")
if not (frames and done and (text.strip() or reasoning.strip())):
    print("FAIL: streaming produced no frames, no [DONE], or no generated text", file=sys.stderr)
    sys.exit(1)
PY

# 5. Messages compaction, JSON and stream.
code=$(curl -s -m "$timeout" -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d @"$work/messages.json" -o "$work/messages.out" -w '%{http_code}' "$base/v1/messages")
[ "$code" = 200 ] || fail "compacting messages returned $code: $(head -c 300 "$work/messages.out")"
python3 - "$work/messages.out" <<'PY' || exit 1
import json, sys
body = json.load(open(sys.argv[1]))
text = "".join(block.get("text", "") for block in body.get("content", []) if block.get("type") == "text")
thinking = "".join(block.get("thinking", "") for block in body.get("content", []) if block.get("type") == "thinking")
channel = "text" if text.strip() else ("thinking only" if thinking.strip() else "none")
usage = body.get("usage", {})
print(f"messages        200 stop_reason={body.get('stop_reason')} channel={channel} input_tokens={usage.get('input_tokens')} output_tokens={usage.get('output_tokens')} text={(text or thinking)[:60]!r}")
if body.get("type") != "message" or not (text.strip() or thinking.strip()):
    print("FAIL: the compacted messages reply carried no generated content", file=sys.stderr)
    sys.exit(1)
PY

code=$(curl -s -N -m "$timeout" -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d @"$work/messages_stream.json" -o "$work/messages_stream.out" -w '%{http_code}' "$base/v1/messages")
[ "$code" = 200 ] || fail "streaming compacting messages returned $code: $(head -c 300 "$work/messages_stream.out")"
python3 - "$work/messages_stream.out" <<'PY' || exit 1
import json, sys
stopped = False; text = ""; thinking = ""; events = 0
for line in open(sys.argv[1]):
    line = line.strip()
    if line.startswith("event:"):
        events += 1
        if line[6:].strip() == "message_stop":
            stopped = True
        continue
    if not line.startswith("data:"):
        continue
    try:
        payload = json.loads(line[5:].strip())
    except ValueError:
        continue
    delta = payload.get("delta", {})
    if payload.get("type") == "content_block_delta":
        text += delta.get("text") or ""
        thinking += delta.get("thinking") or ""
channel = "text" if text.strip() else ("thinking only" if thinking.strip() else "none")
print(f"messages stream 200 events={events} message_stop={stopped} channel={channel} text={(text or thinking)[:60]!r}")
if not stopped:
    print("FAIL: the messages stream carried no message_stop event", file=sys.stderr)
    sys.exit(1)
PY

# 6. Compaction off: the route's normal prompt admission refuses the overflow.
code=$(curl -s -m "$timeout" -H 'Content-Type: application/json' -d @"$work/chat_disabled.json" -o "$work/chat_disabled.out" -w '%{http_code}' "$base/v1/chat/completions")
[ "$code" = 400 ] || fail "chat with context_management=[] returned $code, expected 400: $(head -c 300 "$work/chat_disabled.out")"
python3 - "$work/chat_disabled.out" <<'PY' || exit 1
import json, sys
body = json.load(open(sys.argv[1]))
error = body.get("error", {})
print(f"chat disabled   400 type={error.get('type')} code={error.get('code')} message={error.get('message', '')[:80]!r}")
if error.get("type") != "exceed_context_size_error" or error.get("code") != "context_length_exceeded":
    print("FAIL: chat without compaction did not report exceed_context_size_error / context_length_exceeded", file=sys.stderr)
    sys.exit(1)
PY

code=$(curl -s -m "$timeout" -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d @"$work/messages_disabled.json" -o "$work/messages_disabled.out" -w '%{http_code}' "$base/v1/messages")
[ "$code" = 400 ] || fail "messages with context_management=[] returned $code, expected 400: $(head -c 300 "$work/messages_disabled.out")"
python3 - "$work/messages_disabled.out" <<'PY' || exit 1
import json, sys
body = json.load(open(sys.argv[1]))
error = body.get("error", {})
print(f"messages disabled 400 type={body.get('type')} error.type={error.get('type')} message={error.get('message', '')[:80]!r}")
if body.get("type") != "error" or error.get("type") != "invalid_request_error":
    print("FAIL: messages without compaction did not report an Anthropic invalid_request_error", file=sys.stderr)
    sys.exit(1)
PY

echo "OK"
