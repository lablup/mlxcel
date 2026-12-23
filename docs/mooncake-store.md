# Sharing prompt prefixes with Mooncake Store

This optional [ADR 0011](adr/0011-external-prefix-kv.md) adapter shares
immutable, full 16-bit KV chunks between local server processes with independent
prompt caches. It uses **Mooncake Store over TCP and registered host buffers**,
not a direct Transfer Engine prefill/decode handoff. There is no Python
dependency in the server. Leave both flags unset to disable external caching.
With just `--external-prefix-dir`, the filesystem tier remains the default.

## One trusted Linux host

Use a private, isolated deployment: the SDK and the v1 digests do not
authenticate peers. Keep both endpoints, the segment and the socket private.
A namespace separates keys, not access. Use the same Python 3.12 environment
for the master, the long-lived memory owner and the bridge:

```bash
python3.12 -m venv .venv-mooncake
source .venv-mooncake/bin/activate
python -m pip install mooncake-transfer-engine==0.3.14 nvidia-cuda-runtime-cu12==12.9.79
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
umask 077
bridge_dir=$(mktemp -d)
```

Start these commands separately, in order, in that environment. Pass the same
absolute `bridge_dir` to every client. Use unused ports. Wait for the master
to listen, then for `segment ready` and `registered host staging ready`.

```bash
mooncake_master --rpc_address=127.0.0.1 --rpc_port=50051 \
  --metrics_host=127.0.0.1 --metrics_port=9003 --rpc_thread_num=2
python scripts/mooncake_bridge.py --port 50051 --owner-mib 256
python scripts/mooncake_bridge.py --port 50051 --directory "$bridge_dir"
mlxcel-server -m "$MODEL" --host 127.0.0.1 --port 8080 --metrics \
  --decode-storage-backend paged --external-prefix-dir "$bridge_dir" \
  --external-prefix-mooncake --external-prefix-namespace demo-v1 \
  --external-prefix-restore-timeout-ms 2000
```

Use a text-only full-attention model with the prompt cache enabled. Run the
second server on a different port or stop the first after publication. Keep
the owner alive: only it contributes global segment memory. Other SDK clients
use zero global bytes, TCP and P2PHANDSHAKE. The master manages eviction;
filesystem quota and TTL options are rejected. On shutdown stop the servers,
bridge, owner and master in that order. After losing the master, restart
the master and segment owner and expect a cold cache. The bridge replaces
failed clients; requests can fall back during reconnection.

## Publication and retrieval

Use **one bridge per store**. All replicas submit through its private Unix
socket. A file lock excludes a second bridge in that directory, not an
independent writer in a different directory. The single SDK worker processes
one whole operation at a time. No cross-bridge transaction is assumed.

- `mlxcel:xpm1:<hex>` names a manifest by the [v1 chunk key](../src/distributed/external_prefix/codec.rs):
  identity scope (including namespace and model revisions), prompt digest and
  APC tip at the boundary, parent, start, layout and tokens. Later tokens
  cannot affect it. `mlxcel:xps1:<hex>` names a shard by SHA-256 of its entire
  XPS1 object, including the layer and chunk identity. Both hex strings are
  lowercase.
- The local header is `!4s32sII`: operation, raw chunk key, layer count and
  encoded bytes per shard, in network order. The inner codec stays little
  endian. With L layers a manifest is 128 + 32L bytes. Each shard is 136
  bytes plus four bytes per token per KV head per head dimension (K and V).
  The server derives sizes locally. A normal response begins with `OKAY` or `MISS`;
  a publication conflict returns `CONF` so the worker remembers the key;
  a disconnect or timeout is a store error, never a partial success.
- `MCP1` carries the manifest and all shards in layer order. Verify every
  digest, submit each batch, then read it back. Only then put the manifest
  and verify its exact bytes. Duplicate puts may return zero without
  replacing data. A conflicting manifest fails publication. Incomplete
  writes can leave unreferenced objects for Store eviction. No delete or
  overwrite of a competing writer's data is required.
- `MCL1` returns the manifest only if all referenced objects exist. `MCG1`
  carries that same manifest and returns all encoded shards or none. Lookup
  does not pin remote memory. A missing or invalid batch stops reuse at the
  last contiguous complete chunk. Rust verifies the manifest, layer, length
  and digest before admitting any payload to the pool. A stale immutable
  object can continue to miss until eviction; use a fresh namespace if
  administrative invalidation is needed.

## Limits and accounting

The pinned SDK must return one completion per item: 1 for existence, 0 for
a successful put, and exactly the requested byte count for a get. A 0
existence result or a missing object (observed -704) is a miss. Short vectors,
negative existence status and master RPC failure (-900) retire the client.
Other failed items invalidate the batch. No subsequent batch uses an
allocation whose unregister failed.

At most 16 objects and 16 MiB share one registration. Each synchronous SDK
batch is a completion fence: register, submit, check results, copy verified
bytes out, unregister even on failure. Disconnecting the caller cannot unmap
a pending transfer. The supervisor bounds a native operation to five seconds
plus up to three seconds to reap a stuck worker, then replaces it. This is
separate from the serving deadline. An expired restore prefills locally.

Allow for separate memory costs: the owner segment, SDK local memory (16 MiB
per client), one registered host batch, Python socket and assembly copies,
the Rust adapter and the serving worker's staging. One encoded chunk must
fit in the smaller of 128 MiB and the configured staging limit. The adapter
retains manifest references and at most one fetched chunk within that byte
budget; this is not an RSS bound. No device buffers are registered.

Check `external_prefix` in `/v1/cache/stats` and the
`mlxcel_external_prefix_*` metrics. Server `bytes_read` counts verified
payload, `bytes_written` committed encoded objects. Per SDK worker,
`read_bytes` counts positive object lengths including verification reads and
successful items of incomplete batches. `submitted_bytes` counts attempted
puts with full result vectors, not unique bytes resident in the segment.
Neither counter measures TCP overhead. Check `active_leases=0` after requests.

## Reproduction

```bash
python -m unittest discover -s tests -p 'test_mooncake_store.py' -v
python scripts/qualify_mooncake.py /path/to/mlxcel-server "$MODEL" evidence
```

The latter needs a local Llama 3.2 1B Instruct checkpoint. It creates a
disposable master, not the manual deployment above. It writes response bodies,
metrics, cache statistics, process logs and exit statuses to a new directory.
Use `--control` with the unmodified binary and another directory for the
disabled control. Keep prefill chunk size fixed at 256 across cold, writer,
reader and fault runs. The fixture also checks an independent 768-token
split without external caching. Different prefill shapes can change greedy
decoding even without this adapter: with the default prefill setting instead
of 256, the unmodified server diverged at generated token 15 on this prompt.
This is a correctness test, not a speedup or arbitrary-shape parity claim.

### TCP qualification on CUDA

With Llama 3.2 1B Instruct, a 783-token prompt and a different final
question in the reader, the writer published three chunks (25,174,272
encoded bytes). Each request used a fresh server with zero local cache hits.
The writer and its bridge exited before the reader started.

| Scenario | Tokens restored | Tokens prefilled | Verified KV bytes read |
| --- | ---: | ---: | ---: |
| Cold, different namespace or master down | 0 | 783 | 0 |
| Reader or reader after repair | 768 | 15 | 25,165,824 |
| Partial batch, eviction or subsequent gap | 256 | 527 | 8,388,608 |

One failed item out of 16 in the second batch and actual deletion of
the same shard after lookup both stopped reuse at the first chunk. The
bridge counted 16,259,064 bytes each time including headers and successful
items, with zero outstanding leases. The next request republished the last
two chunks. Killing the master caused local recomputation; the supervisor
had to reap the stuck segment client. All reader scenarios matched the
256-token cold control exactly in text, 16 greedy tokens and their selected
log probabilities.
