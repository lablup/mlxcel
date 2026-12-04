# ADR 0012 — Same-node physical GPU placement and distributed KV ownership

**Status** Proposed · **Baseline** main at d4fd7f04d · **Tracking** [epic #3697](https://github.com/lablup/mlxcel/issues/3697) · **Companions** [Prefix storage](0011-external-prefix-kv.md), [P/D serving](0013-disaggregated-serving.md)

## Context and decision

TP partitions work inside each layer and requires collective synchronization. PP assigns contiguous layer ranges to stages and transfers activations at stage boundaries. Logical ranks, CPU loopback stages and a CLI that accepts a parallel size are insufficient evidence of physical placement. Existing work owns device-index bindings and TP runtime/collectives. Keep those issues under their existing epic. Build physical PP serving and cache integration against the actual serving entry points. [Distributed serving](../distributed.md) · [TP epic](https://github.com/lablup/mlxcel/issues/486) · [Device bindings](https://github.com/lablup/mlxcel/issues/487) · [Physical TP runtime](https://github.com/lablup/mlxcel/issues/488)

A serving replica advertises one placement plan, including backend, model revision, stage ranges, TP groups, rank-to-device mapping and KV geometry. The coordinator exposes one inference endpoint and owns request lifecycle. Each rank or stage owns its local weights, compute stream and KV buffers. Start with standalone TP=2 and PP=2 on two independently addressable GPUs on one Linux CUDA host. A single Apple unified GPU can qualify single-device behavior; emulated ranks are explicitly identified in diagnostics.

## Startup and execution

- Discover visible physical devices, resolve runtime ordinal to device identity, validate distinct assignments, rank count, memory headroom, layer coverage and compatible shard dimensions. Log the resolved map and measured per-device residency after loading. Fail before accepting traffic when explicit placement cannot be honored.
- For TP, use the placement and collective mechanism established by #488, including its one-process-per-device fallback if required. Load each rank's weight slice without a transient full checkpoint on GPU 0. Keep per-rank KV heads and replicated GQA/MQA heads explicit. All ranks take the same request order and sequence lengths. The designated sampling owner broadcasts the chosen token or termination.
- For PP, reuse the stage executor and partial loader. Start one device-bound worker per stage using the existing stage protocol on loopback where appropriate. Assign non-overlapping layer intervals covering the entire model, embeddings to the first stage and output head to the last, respecting tied weights. Load only the parameters needed by the stage. Size each stage for its weight, activation and KV peak. The coordinator propagates request IDs, batch reorder, cancellation and completion to every stage.
- Advertise capabilities only after every required participant is ready. A worker loss invalidates the replica epoch, drains the cohort and releases leases. Rejoin after a fresh plan handshake. A restarted worker must never complete an old collective. Fail just the affected requests where the runtime can safely isolate them.

## Cache ownership and atomic restore

| Layout | Persisted shard identity | Restore invariant |
|---|---|---|
| Single GPU | All layers and KV heads for one full token chunk | Existing local geometry and token-boundary checks apply. |
| TP | Stage, global layer, global KV-head slice or explicit replica group, rank layout and token interval | Each owner receives its own slice. Replicated heads follow a declared canonical copy/replication rule. |
| PP | Global layer interval, stage-local layer mapping, all local KV heads and token interval | Every KV-bearing stage reports the same committed token frontier. |
| TP × PP | Both coordinates in the schema | Reserved for future execution qualification. Reject a requested combination at startup until supported. |

Use logical shard coordinates in persistent keys. Device UUIDs, hostnames and local block IDs belong to a live placement and must not prevent reuse after compatible device replacement. A topology fingerprint covers dimensions, partition boundaries, replication and codec. The initial restore requires an identical logical layout. Different TP degree, PP partition or head packing yields an explicit incompatibility and ordinary prefill. Cross-layout reshaping requires a separate decision with measured communication cost.

For each chunk, owners acknowledge their immutable shard writes before the coordinator publishes the manifest. On read, each owner verifies and reserves its destination, loads privately and reports its highest contiguous frontier. The coordinator chooses the common complete boundary and issues a commit tagged with request generation and group epoch. Decode may start only after every owner acknowledges that boundary. A timeout releases provisional allocations on every rank, including late responders. Concurrent generations cannot share provisional handles. Apply the same barrier to a sharded P/D handoff.

## Evidence for enablement

1. Exercise the normal HTTP server with concurrent mixed-length requests, cancellation, batch reordering and worker restart. Compare greedy outputs and bounded logit differences against the single-device reference on a small real checkpoint. Record backend, model revision and tolerances.
2. For both TP and PP, capture distinct physical device identities, per-GPU resident/peak bytes during loading and serving, shard ownership and end-to-end tokens. Demonstrate an aggregate model configuration that exceeds one device's usable capacity. Account for replicated embeddings or heads and staging separately.
3. Populate the external cache in one serving replica, restore in another with the same logical topology and empty local APC, and prove fewer prefilled tokens. Remove or corrupt one rank/stage shard and prove all owners resume at a consistent frontier with no leaked blocks.
4. Report cold/warm TTFT, inter-token latency, throughput, interconnect traffic, collectives or pipeline bubbles, and host staging. List unqualified model/backend/topology cells explicitly. Combined TP × PP, cross-topology repartition and recurrent-state export require subsequent qualification.
