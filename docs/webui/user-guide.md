# Using the bundled WebUI

[한국어](user-guide.ko.md) | [WebUI documentation index](README.md)

`mlxcel-server --webui` and `mlxcel serve --webui` serve a browser interface from the server binary itself: a model library (Models), a local chat client (Chat), runtime observations (Activity), and scoped settings (Settings). The interface is compiled into the binary, so it needs no Node.js, no CDN, and no network access beyond the server you started. It is opt-in and still marked experimental: without `--webui` the server exposes only its HTTP APIs, exactly as before.

The WebUI is an administrator surface. Anyone holding its key can run, stop, download, and delete models on that server, so treat the key like a root password for the model server.

## Quickstart

All examples below bind the default loopback address (`127.0.0.1:8080`) unless they say otherwise. `mlxcel serve` accepts the same flags as `mlxcel-server`; every `mlxcel-server --webui ...` line works unchanged as `mlxcel serve --webui ...`.

### Local session with a generated key

Run the server from an interactive terminal:

```bash
mlxcel-server --webui --models-dir ~/models/mlx
```

Because no API key is configured, the server generates a restart-local session key and prints it once to the controlling terminal:

```text
mlxcel WebUI session key (shown once): mlxcel_webui_<generated>
```

Open `http://127.0.0.1:8080/webui/`, paste the key into **Session key**, and press **Connect**. The **Show key** button in the field reveals what you pasted. The key changes on every restart. It is never written to a file, a log line, or a URL.

### Key file (services, scripts, and non-interactive shells)

A server started without a terminal (a service manager, a container, a CI job) cannot show a generated key, so it needs an explicit one:

```bash
mkdir -p ~/.config/mlxcel
(umask 077 && openssl rand -hex 32 > ~/.config/mlxcel/webui.key)
mlxcel-server --webui --api-key-file ~/.config/mlxcel/webui.key --models-dir ~/models/mlx
```

The file holds one key per line; lines starting with `#` are comments. Paste the key from the file into the login form. The same key also authorizes ordinary API clients, so keep the file readable only by you. `--api-key <KEY>` works too, but it puts the key on the command line, where other local users can read it from the process list.

### Choosing what the library shows

The library lists checkpoints from three sources, in increasing precedence when two of them use the same name: the managed model store, the `--models-dir` directory, and sections of a `--models-preset` INI file.

| Command | Library contents |
|---|---|
| `mlxcel-server --webui --models-dir ~/models/mlx` | Every direct subdirectory of `~/models/mlx` that holds a `config.json`, plus the managed store. |
| `mlxcel-server --webui` | Only the managed store, `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/models`. A store that does not exist yet is an empty library, not an error. |
| `mlxcel-server --webui --model-store-root /data/mlxcel-models` | The managed store at an explicit root. **Add model** downloads land here. An explicit root that cannot be read stops startup (see [Troubleshooting](#troubleshooting)). |
| `mlxcel-server --webui -m ~/models/mlx/gemma-4-E2B-it-qat-4bit` | Single-model mode: that one checkpoint, running from startup. Run, Stop, Add model, and Delete are read-only; the Advanced tab of the model's detail dialog lists the server's reason ("single-model mode does not own the router lifecycle pool" or "... the router managed cache") and the instruction to restart without `-m`/`--model`. |

With `--models-dir` or the managed store, the server starts with no model running and never runs one implicitly: browsing, filtering, selecting a model, opening Activity, and sending a chat request to a model that is not running all leave it stopped. A model runs only when you press **Run**. The two exceptions are explicit: single-model mode runs its `-m` checkpoint at startup, and a preset section with `load-on-startup = true` starts preparing its model before the server begins serving.

### Offline use

```bash
mlxcel-server --webui --api-key-file ~/.config/mlxcel/webui.key --models-dir ~/models/mlx --offline
```

`--offline` (or `LLAMA_ARG_OFFLINE`) keeps the server off the network. Local checkpoints run and chat as usual; **Add model** is disabled with the reason "offline mode is enabled". The WebUI itself never needs the network: all of its scripts, styles, and license text are embedded in the binary.

### Live settings, metrics, and slots

The WebUI does not switch on any optional server endpoint. Start the server with the ones you want to see:

```bash
mlxcel-server --webui --api-key-file ~/.config/mlxcel/webui.key --models-dir ~/models/mlx --settings --props --metrics
```

`--settings` enables live sampling changes on the Settings **Model** tab, `--props` the observed context on the **Server** tab, and `--metrics` the request counters on Activity. Slot occupancy follows the existing `--slots` default (on). Without these flags the matching panels say that the endpoint is disabled or the value is unavailable; they never show zeros in its place.

### Remote access

A WebUI that is reachable from another machine must use an explicit key and TLS. There are two supported shapes.

**TLS on the server itself.** Bind the address the browser will use, since the WebUI only accepts requests whose `Host` matches the bound address:

```bash
mlxcel-server --webui --host 192.0.2.10 --port 8443 \
  --ssl-cert-file /etc/mlxcel/tls/cert.pem --ssl-key-file /etc/mlxcel/tls/key.pem \
  --api-key-file /etc/mlxcel/webui.key --models-dir /srv/models
```

Browse to `https://192.0.2.10:8443/webui/`. Binding `0.0.0.0` or another address the browser does not use makes every UI request fail its host check.

**Loopback backend behind a TLS reverse proxy.** Keep the server on loopback and let the proxy terminate TLS:

```bash
mlxcel-server --webui --host 127.0.0.1 --port 8080 --api-prefix /lab \
  --api-key-file /etc/mlxcel/webui.key --models-dir /srv/models
```

The proxy must forward `/lab/` to `http://127.0.0.1:8080/lab/`, send `Host: 127.0.0.1:8080` upstream, replace a browser `Origin` header with `http://127.0.0.1:8080` (and add none when the browser sent none), pass `Authorization` through unchanged, not buffer `text/event-stream` responses, and validate the public host and origin itself, because the server can only check the values the proxy sends. The WebUI is then at `https://<public host>/lab/webui/`. `scripts/webui/verify_reverse_proxy.py` (`make verify-webui-reverse-proxy`) is the tested reference for exactly this header contract.

`--api-prefix` moves the API and the WebUI under that path (`/lab/webui/`, `/lab/ui-api/v1/...`), while the health check at `/` stays at the root and needs no key.

## Finding your way around

- **Sidebar.** Chat, with **New conversation** and your conversations under it, then Models, Activity and Settings. A conversation opens with one click from any screen; the menu on its row (the three dots) renames or deletes it. The arrow collapses the sidebar to a strip of icons and expands it again; the choice is remembered in this browser. On a narrow window the sidebar becomes a menu behind the button at the top left.
- **Top right.** **Command** (search for a page or a model, choose with the arrow keys and press Enter), **Keyboard help** and **Clear key**, the same on every page. A page's own actions stand beside its title. When the window is too narrow for them, they move into one **More actions** menu (the three dots).
- **Status bar.** Along the bottom: the models the server is running (select one to open it in Models), the tokens per second of the last answer of the observed model (the running model you have open, or the first running model when you have not chosen one), and whether the server is reachable. Select **Server reachable** for the server's version and the connection details. When the server stops answering, the bar says so and offers **Retry**. Tokens per second needs the metrics endpoint (`--metrics`) and the slots endpoint (on unless the server was started with `--no-slots`); without one of them the bar says **tokens/s unavailable**, and pointing at the words says which is off. On a narrow window the bar shows the running models, which scroll sideways, and whether the server is reachable; on a very narrow one the latter is only a dot. It still opens the connection details.
- **Activity.** A dashboard: the observed model (pick one, or leave the picker on **Automatic** to follow the first running model), one row of figures led by the same tokens per second as the status bar, the request slots, and the operations of this server session. The figures are rounded; **All measurements and sources** lists the exact values and where each one comes from.
- A model that is starting shows as **Preparing** in the status bar and as one notice at the bottom right, which then tells you that it is running or that it did not start.

## Signing in and keys

- The key you paste is held in the page's memory only. It is not stored in cookies, local storage, IndexedDB, or the URL, so a reload or a new tab asks for it again, and **Clear key** forgets it immediately.
- Every UI API request sends the key as an `Authorization: Bearer` header. A request without it gets `401 Unauthorized`; the shell page and its static files are public, the data behind them is not.
- When a session you were signed in to ends, the sign-in screen says so: "Your session ended. Enter the key again." On a first visit it says nothing. As with **Clear key**, the next session starts with the default Models search and filters.
- A key the server rejects shows "The session key was rejected. Copy the latest key printed by the local server terminal." A generated key stops working when the server restarts, so copy the new one.
- Never put the key in a link, a screenshot, or a bug report. No example in this documentation contains a real key.

## Models: supported, downloaded, and running

Models is a list page. Beside its title are **Add model**, **Rescan local roots** and **Refresh server state**, and under it one search field and the filters: buttons that show how many models each one keeps, by state, source and task. On a wide, tall enough window they stay in place while the list scrolls under them. The number of models and their size on disk stand under the list. While the library is empty, its empty state holds **Add model** and the configured roots instead.

Each row shows the model's name with its path below, its state, its format and tasks, and its size. It has one pill, **Run**, **Preparing** or **Stop**, an information button that opens the model's details, and a **More actions** menu (the three dots) with the rest of what the row can do: **Use in Chat**, **Run with eviction** after a capacity failure, and **Delete** for a managed-store entry. Selecting a row, or its information button, opens the model's detail dialog. Its tabs are **Overview** (source, architecture, size, quantization, context, support), **Capabilities**, and **Advanced**, where a closed **Details** disclosure keeps the internal IDs, the server's raw reasons and the configured roots. The dialog's footer holds Use in Chat, Delete and the same Run / Stop pill.

Models keeps separate facts that are easy to conflate:

- **Downloaded / complete** describes files on disk. A complete checkpoint has the expected file layout; that is not proof that it runs.
- **Supported** means mlxcel's architecture registry recognizes the checkpoint, and **runnable** means that architecture is supported on this server's GPU backend (Metal, CUDA, or ROCm). Neither is a measured inference result.
- **Running / Ready** is the live state of the server's model worker. Only a running model can answer chat requests.

Selecting a model in Models or Chat only selects it. When exactly one chat model is running, Chat opens with it, so you can type and press Enter, even if you last looked at a stopped model in Models. A model you choose in Chat stays chosen until you change it or leave Chat. The **Model** and **Server** tabs of Settings start with the only running model too, unless you have chosen another. **Run** starts a server operation: the button returning means the request was accepted, not that the model is running. The pill reads **Preparing** while the server starts the model, and the state badge moves on to Running (or Failed with a reason). When `--models-max` is reached, Run asks which running model to stop to make room and stops only the one you confirmed.

**Stop** stops new requests to the model, waits for the active ones to finish (draining), and only then releases the worker. Its memory counts as in use until the server observes the worker exit. Closing a browser tab never stops a model.

**Delete** removes a checkpoint's files from the managed store. It is a different action from Stop: Stop keeps the files, Delete removes them. Only managed-store entries can be deleted, never `--models-dir` directories or preset paths, never a model that is starting, running, downloading, or draining, and only after you type the model's opaque ID (shown in the dialog, starting with `mdl_`), not its name, in the confirmation.

**Add model** downloads a public Hugging Face repository by its `owner/name` id into the managed store. URLs and local paths are refused before any request is made. Downloads are anonymous: the server sends no Hugging Face token, even when `HF_TOKEN` is set, so a private or gated repository fails at its metadata check, before any file is written. Private Hub authentication is not part of this release. A download can be cancelled; the cancellation finishes only once the downloader has stopped, and a partial download is never shown as complete. Run and Stop cannot be cancelled once accepted.

An action that fails shows an inline error banner above the list with **Refresh server state**; the server's own message is inside the banner's **Details** disclosure.

Capabilities gate actions. The chat picker lists only chat-capable models, image attachment appears only after a running model confirms vision input, and other tasks (embeddings, reranking, audio, image generation) are listed as capabilities with API examples rather than as chat buttons.

## Chat, settings, and privacy

Settings separates values by how long they live and who they affect:

| Where | Scope | Lifetime |
|---|---|---|
| Settings, **Appearance** | This browser | Browser preferences (theme, glass, motion, contrast). Never sent to the server. |
| Settings, **Requests**, and Chat's **Parameters for next turn** | Your future requests | Memory only. Sent with each request; they never change the running model or other users. |
| Settings, **Model**, live values | The selected running model, for everyone | Applied on the server through `/settings` (needs `--settings`). Affects newly admitted requests. A partial apply reports which fields were rejected. |
| Settings, **Model**, next-run profile | The next Run of that model | Saved in this browser. Only `ctx_size`, `n_parallel`, and the KV cache mode. Explicit server command-line flags win over it. |
| Settings, **Server** | The running server | Read-only startup values; changing them needs a restart. |

Each setting is one row. Browser-local values (Appearance, Requests and the next-run profile) are saved as soon as you choose them; there is no Save button, and a value outside its range says it was not saved. Live values on the **Model** tab work differently, because they change the server for everyone: edits stay a draft until **Apply live draft**, and if another client changed the settings in the meantime, Settings shows the new values and asks you to apply again. Less common settings (glass material, advanced sampling, the DRY, Diffusion, Template and Other live groups, and the server details) sit one level in: open the row, and use **Back** to return. **Search settings**, above the tabs, finds any setting by its English or Korean name, or by an internal name such as `top_k`; press Enter or choose a result to jump to it.

### Watching a diffusion model work

Diffusion models such as DiffusionGemma, and MIR started with `--generation-mode diffusion` or `linear_speculative`, refine a whole block of text at once instead of writing one word after another. Chat shows this while it happens: the answer keeps changing in place, the characters that just changed are highlighted and underlined, and the finished answer replaces the draft. To see only finished text, turn off **Show denoising** in **Conversation parameters** (the sliders button in Chat's header). The option appears only while the selected model supports it, and returns to on after a reload.

If you press **Stop** early, the last draft stays on screen marked as not final. It cannot be copied with the copy button, is not saved or exported, and is not sent with your next message. If your system or the **Appearance** settings ask for reduced motion, the draft is redrawn at most twice a second.

### When an answer fails

The error stands under the part of the answer that arrived, and **Retry response** under it sends the same message again in place of the failed answer. Nothing is retried on its own.

### Conversation history

A new conversation joins the sidebar once you write something in it: a first message, or a system prompt. There is room for 50. Conversations are kept in memory by default and disappear on reload or sign-out. **Save conversations on this device (IndexedDB)**, in the **Local history and privacy** dialog (the shield button in Chat's header), is an opt-in that saves conversations in this browser's IndexedDB for this origin; it has to be re-enabled after a reload before saved data is read. Turning saving off stops new writes but keeps old data; **Clear All** deletes saved and in-memory conversations. **Export JSON** writes a file you choose to save; import takes a chosen or dropped file, validates it and asks before replacing current history. Images are saved only with separate consent. Keys and system prompts are never written by Settings.

The WebUI sends no telemetry and contacts no third-party server: the only requests it makes go to the server that served it. Model output is rendered as untrusted text (no raw HTML, no remote images). A very long or malformed answer is cut on screen with the note "Display truncated"; copying still takes all of it. Tool calls a model emits are displayed and marked as not executed; neither the WebUI nor the server runs them. **Stop** ends the stream and keeps the partial answer; it is not a guarantee that generation already stopped on the server.

## Not in this release

These are documented limits, not hidden buttons: private Hugging Face authentication, native desktop packaging, tool or MCP execution, and dedicated pages for non-chat tasks. A VoiceOver screen-reader pass on the installed artifact has not been run; keyboard, zoom, and visual review in Safari has. The [integration matrix](../webui-integration-matrix.md) records each open item with its scope.

## Troubleshooting

Each message below is printed verbatim by the server, prefixed with `Error: `, when startup is refused.

| Symptom | Message | Fix |
|---|---|---|
| No API key, and no interactive terminal or a non-loopback address | `--webui without --api-key is only allowed on an interactive loopback terminal so the generated session key can be shown once` | Pass `--api-key-file` (always required off loopback), or start a loopback server from a terminal. |
| Listening on a Unix socket | `--webui requires a TCP listener; use a loopback TCP listener behind a reverse proxy instead of a Unix socket` | Use `--host 127.0.0.1` and a reverse proxy. |
| Non-loopback address with a key but without TLS | `non-loopback --webui requires an explicit API key and TLS; alternatively bind the WebUI backend to loopback behind a TLS reverse proxy` | Add `--ssl-cert-file`/`--ssl-key-file`, or bind loopback behind a proxy. |
| `--models-dir` does not exist or cannot be read | `--models-dir /srv/missing: cannot open models directory: No such file or directory (os error 2)` | Point `--models-dir` at an existing directory. |
| Explicit store root does not exist or cannot be read | `--model-store-root /srv/missing: explicit WebUI/router cache root must be a readable directory: No such file or directory (os error 2)` | Create the directory or fix the path; `MLXCEL_MODELS_DIR` gets the same check. |
| Binary built without the WebUI | `` --webui requires a binary built with the Cargo `webui` feature; rebuild mlxcel with bundled WebUI support `` | Use an official build or a build without `--no-default-features`. |
| A llama-server UI flag | `--ui-config is not supported: it configures llama-server's web UI; mlxcel's bundled WebUI does not consume upstream UI JSON.` | Remove the flag. `--path`, `--tools`, `--tools-runtime`, `--ui-mcp-proxy`, and `--agent` are refused the same way. `--mcp-servers-config` and `--mcp-servers-json` are refused unless `--mcp-tools` is also given; that enables the server-side MCP tool loop on `/v1/responses` (see [responses-api.md](../responses-api.md#mcp-tools-server-side-tool-loop)), which needs a single-model, single-node server and is not available together with the router mode `--webui` starts without a model or with a distributed launch (`--tp-size`, `--pp-*`, `--node-role`). |

In the browser:

| What you see | Meaning |
|---|---|
| "Authentication required" on every page | The page has no key in memory. Paste the key again. |
| "The session key was rejected. ..." | Wrong key, or a generated key from before a restart. |
| "Could not reach the local WebUI API. Check that mlxcel-server is still running with --webui." | The server stopped or cannot be reached. |
| "The key authenticated, but this UI endpoint is forbidden for the current server session." | The server refused the request's `Host`, `Origin`, or fetch metadata: the page was opened through an address the server did not bind, or a reverse proxy did not rewrite `Host` and `Origin` as described above. |
| A metric reads "unknown" or "not yet measured" | The value is not available (missing `--metrics`, no running model, no sample yet). It is never shown as zero. |

A request to a UI endpoint without a key returns HTTP 401 with this body:

```json
{"error":{"code":"unauthorized","message":"authentication is required","retryable":false},"request_id":"req_<id>"}
```

A UI request that reaches the server under a host name or address it did not bind (for example a server bound to `0.0.0.0` and opened as `https://192.0.2.10:8443/webui/`) returns HTTP 403:

```json
{"error":{"code":"forbidden","message":"Host header is not allowed","retryable":false},"request_id":"req_<id>"}
```

## Release evidence

The [integration requirement matrix](../webui-integration-matrix.md) is the canonical record of what was verified for the bundled WebUI and how. Do not copy its numbers into other documents; link the row instead.

- **Bundle source hash and size:** `mlxcel-webui-manifest.json` (generated into `src/webui/assets/` and attached to each release) records the source digest, per-file SHA-256, and gzip sizes against the budgets in [Developing the bundled WebUI](bundling.md); the matrix row "Bundle budgets and deterministic assets" records the CI reproducibility run, its digest, and the measured sizes for this release.
- **Offline moved-binary check:** the matrix row "Installed artifact, not Vite-only" holds the relocated-binary and outbound-network-denial evidence (`integration-1848/offline-52103-pass`).
- **Release feature inclusion:** the `webui` Cargo feature is on by default, so `--features metal,accelerate` and `--features cuda` release builds embed the bundle; the same row covers the installed artifact with the feature on and off.
- **Runtime dependencies:** embedding the WebUI does not make the binary self-contained. The platform GPU runtime is still required: the `mlx.metallib` artifact the macOS release packages, or the CUDA and cuDNN runtime libraries on Linux, as [installation.md](../installation.md) describes.
