# ADR 0013 — Native and llm-d orchestration for disaggregated serving

**Status** Proposed · **Baseline** main at d4fd7f04d · **Tracking** [epic #3697](https://github.com/lablup/mlxcel/issues/3697) · **Companions** [External storage](0011-external-prefix-kv.md), [Rank and stage ownership](0012-local-multigpu-placement.md)

## Context and decision

mlxcel already runs a router, prefill worker and decode worker as separate processes. The serving loop extracts a paged sequence, sends a control message and KV payload, and restores into the receiver's local pool. It currently qualifies a subset of text-only pool-backed families. The role startup binds TCP; the synchronous HandoffProtocol and the independent adaptive transfer library are insufficient integration points. Extend the async role loop and retain a runnable native deployment with no Kubernetes, llm-d or external cache manager. [Coordinator](../../src/distributed/disaggregated/coordinator.rs) · [Handoff codec](../../src/distributed/disaggregated/handoff_impl.rs) · [Router E2E](../../tests/disaggregated_router_e2e.rs)

Choose exactly one routing authority per request. Native mode uses mlxcel's router and peer pool. Managed mode uses llm-d's Endpoint Picker and routing sidecar to select the workers. Both call the same worker-side prepare/export/import/decode lifecycle. Both may use local APC, external prefix reuse or neither. Optional cache availability hints may influence placement, but only the worker can confirm reusable tokens.

## Roles and request lifecycle

| Step | Native orchestration | llm-d orchestration |
|---|---|---|
| Route | Router selects healthy compatible P and D replicas and assigns a request attempt. | Gateway/EPP selects endpoints in an InferencePool. Decode-side proxy orchestrates the selected pair or routes directly to D. |
| Prepare | P tokenizes, may restore a prefix, and computes the missing suffix. | P worker adapter accepts the pinned sidecar's prefill request, captures its metadata and normalizes it to the same internal operation. |
| Transfer | Native authenticated control protocol offers a handoff. The default data path sends the existing byte payload. | The worker returns sidecar-compatible transfer parameters carrying an opaque, expiring capability. D redeems it against the selected P. |
| Decode | D validates, reserves, restores, acknowledges and continues sampling. Router returns the result stream. | D validates and restores before forwarding its OpenAI-compatible response through the sidecar. Decoder-only requests prefill locally. |
| Finish | Complete or cancel exactly one attempt, release sender pins and receiver reservations. | Same lifecycle, including when the sidecar times out, retries or loses the client. |

Bind the transfer ticket to protocol version, authenticated peer identities, model and shard-layout digests, request ID, attempt/epoch, prompt boundary, payload digest, expiry and tenant. Treat incoming orchestration metadata as untrusted. Resolve peer endpoints from an allowlisted registry, constrain allocation sizes, and reject stale, misdirected or cross-tenant tickets. Preserve existing cluster authentication for native control; independently negotiate data-plane authentication and confidentiality for any registered transfer. Restrict managed worker endpoints to their authorized sidecar/peers.

The prefill/decode boundary must identify who sampled the first output token, the effective prompt length, token history and sampling state. Carry the existing handoff semantics into the versioned envelope. In managed mode account for the sidecar's prefill max_tokens override separately from the client's output budget. The client observes one first token, one usage total and one terminal stream event. A retry before response bytes may choose another compatible pair or ordinary local prefill. After the first output byte, propagate a stream failure and release resources. Never replay visible output. Duplicate import of an attempt is idempotent; cancellation and expiry fence late completions.

### Native TCP v1 worker contract

The router, P and D run without a manager. Use matching builds and a shared
cluster secret. The native trust domain is **one router listener**, not an
HTTP user or API key. Do not share a listener between isolated tenants.
The router epoch changes on restart. P checks the return listener against
the transport sender. D keys an operation by listener digest, router epoch
and request ID; a second P or a different attempt cannot take it over.

* **Prepare.** P owns sequence zero. If prefill terminates there, it reports
  the actual generated count and never requests a ticket. Otherwise it
  returns the first piece and probes the selected D over authenticated TCP.
  The v1 capability identifies the decoder epoch, checkpoint and pool layout,
  and maximum KV bytes after the tensor header. The digest covers weights,
  config, tokenizer, stop IDs, applied adapters and the pool geometry.
  It is computed at role startup, not per request.
* **Reserve and transfer.** P offers a fresh attempt, the prompt length,
  exact metadata and payload digests, byte count and expiry. D caps the
  lifetime at 60 seconds, uses a monotonic deadline locally and issues a
  random grant. P offers 58 seconds and waits up to 55 seconds; keep clocks
  within 2 seconds. At most 64 transfers share the cache ingest byte budget.
  Up to 4096 request records, including replay
  fences, are retained; saturation rejects new work rather than evicting
  an unexpired fence. The tensor ID carries D's epoch and nonce. Its body
  uses the existing paged KV encoding, not a second serialization format.
* **Import and activate.** D checks the sender, grant, shape, lengths and
  digests before restoring. Token history must end at the offered prompt
  boundary with exactly one generated token. D rebuilds history-dependent
  penalties and reasoning state using that history and the original budget.
  The ticket covers P's accepted Mirostat target or adaptive-p EMA in the
  metadata digest. D validates it against the policy before allocating KV.
  This preserves feedback, not the process-global random generator: matching
  stochastic continuations across independently scheduled workers are not
  guaranteed. D starts decoding only after sending the import acknowledgement.
  Duplicate data returns the stored status without another restore.
  Continuations begin at sequence one; the router sums worker counts once, even
  when the first token did not produce a text fragment.
* **Release.** A failed restore or acknowledgement does not start decoding.
  Incomplete reservations expire without a payload. Completion, cancellation
  or a broken return path releases the active row. Each small result or
  control reply has a three-second send deadline so a stalled listener
  cannot block the scheduler indefinitely. A terminal record fences
  late packets until expiry. On HTTP cancellation the router drops the
  pending result channel and sends a best-effort cancellation to the selected
  D, which can arrive before P's offer. When P selects its static target,
  the router notifies its configured decode peers (up to eight sends at a
  time). P's target must be listed there for both results and cancellation.
  D retains at most 4096 separate pre-reservation cancellation records for
  60 seconds. A full cancellation table never blocks release of an existing
  row, and duplicate cancellations do not extend the deadline.

Only the initial prefill dispatch can fail over to another healthy P on
send failure. Once dispatched, assume output may already be visible. Never
retry an incompatible grant, partial transfer or lost acknowledgement by
replaying the prompt or downgrading to unversioned KV. Fail the request;
a new request can select a healthy pair. This version does not negotiate
a second data plane or support mixed-version rolling upgrades.

## Transfer options and capability negotiation

Keep native framed TCP as the parity oracle and default. Put an async bulk-transfer interface behind the real coordinator with offer, accept/reserve, start, completion, cancel and release operations. Carry control and error messages on the authenticated control channel. Senders hold source buffers until transfer completion and receivers fence device copies before activating a sequence. Bound concurrent transfers and bytes separately from prefix-store I/O. Negotiate data-plane version, codec, trust policy, transfer sizes, memory kind, P/D layout and deadline. A failure before transfer can renegotiate TCP when policy allows. A partial transfer must discard provisional state before retry.

Qualify an optional NIXL path with pinned library/plugin versions, registered buffers and completion checks on both endpoints. Record the effective memory and network path. A TCP plugin run proves protocol compatibility; claiming RDMA or direct GPU transfer requires counters or traces on the target hardware. Mooncake Store serves persistent prefixes independently; a direct Mooncake Transfer Engine provider may implement this same bulk interface after its own qualification. Do not require cache publication or an external directory on the native baseline. [Mooncake Transfer Engine](https://kvcache-ai.github.io/Mooncake/design/transfer-engine/index.html)

## Managed integration target

Pin a released llm-d chart, sidecar image digest, routing profile and request schema together. Target its sequential vLLM-style two-phase profile with two mlxcel workers. Capture fixtures from the actual pinned sidecar, including its routing header, prefill response, decode request with transfer parameters, no-prefiller path and prefill errors. Header names differ across llm-d releases. Validate whether the sidecar transparently relays the ticket; if a shim is needed, ship it as a versioned mlxcel deployment component and test it with the stock EPP and sidecar. No dependency on vLLM as a serving process. Mixed-engine P/D requires independent tensor-layout and token/sampling parity evidence. [llm-d P/D contract](https://llm-d.ai/docs/architecture/disaggregation/pd-disaggregation) · [Versioned 0.9 contract](https://llm-d.ai/docs/0.9/architecture/advanced/disaggregation)

Extend the existing [Helm chart](../../charts/mlxcel/Chart.yaml) with an opt-in example for prefill/decode groups, role labels, readiness, service accounts, sidecar endpoints, network restrictions, device requests and replica placement. Document pinned prerequisites and a rollback to native serving. Expose aggregate per-role queue depth, eligible/rejected handoffs, transfer bytes/duration, cancelled attempts, first-token latency and validated prefix tokens. Advertise cache events only with an explicit versioned event schema; managed routing must work with hints disabled.

## Release gates

- Native: reproduce streaming and non-streaming output and token usage with three real processes and no external services. Exercise both direct transfer and cold fallback, incompatible peers, expired tickets and disconnect during transfer. Prove all leases expire or release.
- Managed: submit requests through an actual gateway, EPP and pinned sidecar to two mlxcel workers. Prove P and D both ran, D imported real bytes, and the client received the reference tokens. Also exercise decoder-only routing, rejected client input, worker restart, cancellation and a retry before the first streamed token.
- Sharded roles: run P and D as matching TP groups or PP groups once ADR 0012 qualifies them. Transfer all shards at a common token frontier. Include a missing shard, lost worker and incompatible topology case. Check per-device peak memory, placement and cleanup.
- Publish a supported matrix and benchmark standalone, native P/D and llm-d P/D under the same prompt/output lengths, load and hardware. Separate scheduling time, queue time, prefix restoration, prefill, transfer and decode. Attach the effective transport, cache tier and topology to deployment diagnostics. Retain native TCP, single-node serving and local APC as independent operator choices.
