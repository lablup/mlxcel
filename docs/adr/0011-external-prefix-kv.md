# ADR 0011 — External prefix KV storage and tiered reuse

**Status** Proposed · **Baseline** main at d4fd7f04d · **Tracking** [epic #3697](https://github.com/lablup/mlxcel/issues/3697) · **Companions** [Physical placement](0012-local-multigpu-placement.md), [P/D serving](0013-disaggregated-serving.md)

## Context and decision

A repeated prefix can survive LRU eviction or a serving-process restart if a second process can recover its KV and prefill only the suffix. The unit of success is the number of prompt tokens that the second process actually skips. A lookup counter alone cannot demonstrate reuse. Start with text-only full-attention Qwen3 or Llama, pool-backed Fp16 cache mode, matching actual runtime dtype and layout. Qualify each supported combination independently.

Keep local APC as the first lookup. Add an optional asynchronous external prefix store, initially using host staging. The engine owns array evaluation and pool mutations. The scheduler owns admission, reservations and the decision to use a completed load. The adapter owns external I/O. Slot files continue to carry tokens and identity. The handoff serializer demonstrates how to validate geometry and reconstruct local blocks, but its whole-sequence envelope carries request-specific history and sampling state that do not belong in a reusable prefix. See [scheduler adoption and donation](../../src/server/batch/scheduler/prompt_cache.rs), [reclaim](../../src/server/batch/scheduler/block_reclaim.rs), [block hashes](../../src/server/prompt_cache/block_hash.rs), [handoff](../../src/distributed/disaggregated/handoff_impl.rs) and [slot persistence](../../src/server/slot_persist.rs).

## Identity and format

1. Derive the security namespace from authenticated deployment or tenant policy. Use a stable, length-delimited, domain-separated digest of the immutable weights revision/content, tokenizer and template identity, effective adapter weights, position/RoPE regime, token prefix and any other model input affecting KV. Use the existing prompt key and APC chain as inputs. A display name alone is insufficient. Unknown identity disables external reuse. Default to deployment-private sharing. Explicit sharing across replicas requires the same namespace and key material.
2. Encode full chunks of an agreed token count, an integer multiple of the pool block size. Chain each chunk to its predecessor. Retain the partial tail locally. Publish token count, global layer and KV-head ranges, dtype, byte order, shape, packing/quantization revision, block size, shard layout fingerprint, encoding version and content digest. Describe lengths and offsets with bounded integers. Define golden vectors for key encoding and byte order. KV bytes must exclude padding outside the valid range, allocator IDs, pointers, unused slab slots, token history beyond the prefix and sampling state.
3. A committed chunk manifest references immutable, checksummed shard objects. Write objects first, publish the manifest last under its deterministic key. Identical concurrent writers may converge on the same content. Conflicting content cannot replace a committed entry silently. Use a conditional publish or an adapter-side serialized publisher with immutable generation IDs. Collect abandoned generations after a lease expires. Readers verify all references even when lookup succeeds. Select the longest contiguous complete chain starting at token zero; never skip a hole.
4. Before allocating, cap manifest bytes, layers, chunks, shard count and decoded bytes against model geometry and request limits. Check products for overflow, verify digests and namespace, and allocate fresh receiver block IDs. Reject incompatible versions as misses. An untrusted backend requires authenticated manifests rooted in deployment credentials. Encrypt traffic and restrict storage access wherever KV crosses the deployment trust boundary. Rotate namespaces on incompatible configuration or credentials changes.

## Read, write and reclaim

| Event | Owner and action | Completion or recovery |
|---|---|---|
| Admission | Scheduler probes APC and asks the store whether it can extend the local hit. A pending lookup has a request generation and a deadline. | Retain the local hit. Adopt external blocks only when they save additional usable tokens. On a full prompt hit preserve the existing final-token/logits recomputation rule. |
| Restore | Reserve tokens and pool capacity before transfer. Worker reads into bounded staging; the engine validates, copies and fences device work. | Attach the complete verified prefix at one scheduler boundary. On cancellation, corruption or capacity loss, unwind provisional pins and reservations and prefill from the best verified local boundary. |
| Publication | At a completed prompt boundary, pin immutable full blocks, evaluate pending device writes, and copy into staging. Queue publication after the staging copy is safe. | Release pool pins as soon as staging owns the bytes. Track I/O completion independently. Drop optional writes on backpressure. |
| Memory pressure | The ordinary reclaim loop releases cold local entries immediately when possible. Completed external copies remain discoverable. | Never wait for network or SSD in the decode tick. Bound staging, pins, pending operations and time spent waiting; prioritize decode reservations. |
| Shutdown or restart | Stop admission to the adapter, cancel reads, drain or abandon bounded writes, expire leases. | Late completions cannot attach to recycled sequence IDs. Active inference continues through the existing path when a store is unavailable. |

The first offload policy covers reusable, immutable prompt blocks. A live sequence evicted mid-generation still uses existing preemption/re-prefill. Resuming arbitrary live sequences would additionally require RNG, stopping state, attention windows and any recurrent state. On unified memory, copying to another host allocation can increase total resident bytes; report device-pool blocks returned, process RSS and SSD bytes separately. Account staging against host memory headroom.

## Adapter contract and implementation order

| Operation | Result and responsibility |
|---|---|
| Open / capabilities | Negotiate codec versions, chunk alignment, dtype, maximum object and batch size, staging modes, tier availability and tenant isolation. Fail startup for explicitly requested unsupported configurations. |
| Lookup / fetch | Return available contiguous coverage and an opaque generation handle. Fetch may miss after a hit due to eviction. Verify before adoption. |
| Store / commit | Accept bounded immutable buffers with completion handles. Make a manifest visible only after all required buffers are readable. Support safe duplicate submission. |
| Cancel / release / health | Release handles idempotently, fence outstanding buffer users and report bounded failures. A manager outage degrades subsequent requests to local serving. |

Ship a deterministic memory/test adapter and a private bounded filesystem reference tier first. Use temporary files, atomic rename, a quota, expiry and restart recovery. Add two independent optional adapters:

- **LMCache.** Pin a service/client pair and demonstrate lookup, store and retrieve via its supported data interface. Implement the MLX-to-chunk mapping in an optional bridge process if the client needs Python or tensor registration. Record token ordering, chunk alignment, layout, staging copies and service restart behavior. Start with host memory and qualify its disk tier separately. Its documented multiprocess deployment has separate management and data endpoints. [Upstream quickstart](https://docs.lmcache.ai/getting_started/quickstart.html)
- **Mooncake Store.** Start from a pinned real master and store client over TCP with host buffers. Map immutable shard keys to objects and check each operation result. Bound segment registration, deregister after completion and exercise eviction between lookup and get. Qualify direct registered transfers separately. Mooncake Transfer Engine is also available independently for point-to-point movement under ADR 0013. [Store quickstart](https://kvcache-ai.github.io/Mooncake/getting_started/quick-start.html) · [Architecture](https://kvcache-ai.github.io/Mooncake/design/architecture.html)

Native vLLM/SGLang-produced KV interoperability requires golden layout and key vectors from both producers. The initial contract promises mlxcel-to-mlxcel reuse through real managers. Avoid dependencies on a manager in default builds. A configurable local sidecar is acceptable when it can authenticate its caller, enforce memory limits and report its upstream version.

## First SSD restore checkpoint (#3698 → #3699)

Run this checkpoint in #3699 as soon as the #3698 codec first serves a prefix from the filesystem tier. #3698 supplies a two-chunk fixture and its expected token frontier. The downstream run belongs to #3699 so the producer issue can close independently.

1. For chunk size C, use tokenized prompts sharing exactly 2C tokens, with distinct non-empty suffixes. Process A publishes both chunks to SSD and exits after commit. Start process B with empty local APC, the same SSD directory and identical model, namespace and layout. Run the reader prompt cold in a separate control with external reuse disabled.
2. Record the manifest frontier, the verified and attached frontier, and the actual prefill tokens executed for this request. For a reader prompt of length N, expect 2C published, verified and adopted tokens, zero local-hit tokens, and N − 2C prefill tokens versus N in the cold control. Compare greedy tokens and per-step logits at a tolerance declared before the run. Exercise exact-prompt final-token recomputation separately.
3. Attach token IDs or a reproducible fixture, revision, chunk size, commands, counters and parity results to #3699 and link the evidence from #3708. If the manifest or decoded geometry disagrees with the fixture, revisit the #3698 contract and update this ADR if its semantics change. If verified bytes match but adoption, prefill counts or outputs differ, investigate the #3699 restore and scheduler path. Record the first failing boundary before enabling manager adapters.

## Qualification and consequences

With local cache empty, restore in a fresh process, compare cold and restored greedy output and per-step logits under a declared dtype tolerance, and count prefilled suffix tokens. Cover simultaneous readers, missing middle chunks, duplicate writes, wrong revision/tenant, corrupted lengths, disconnects, quota exhaustion, cancellation and a restart between object write and manifest commit. Verify pin and byte counts return to baseline. Exercise expiry during fetch and full-prompt hits.

Measure cold, local-hit, DRAM-hit, SSD-hit and remote-hit requests at identical context, batch and hardware. Record p50/p95 TTFT and inter-token latency, bytes copied per tier, lookup/restore latency, usable external tokens and fallback reasons with bounded-cardinality labels. Compare disabled mode with the baseline. Keep external reuse opt-in until a target deployment shows lower TTFT than recomputation within its decode latency budget. Registered-device transfer is a later optimization; host staging provides a parity reference and has a measurable copy cost.
