# Muse Glimmer CUDA verify cache layout

[PR #4657](https://github.com/lablup/mlxcel/pull/4657) · [Issue #4471](https://github.com/lablup/mlxcel/issues/4471) · Draft, 2026-12-31

## Why equal key counts can select different attention kernels

From 256 keys onward, CUDA one-row attention inspects the head stride and buffer extent. A strict leading slice can run padded cuDNN attention. A full allocation goes to the vector kernel. Even when both arms take cuDNN, a different allocation size can select a different graph.

Classic sliding decode grows the buffer left by prefill in 256-row steps, capped by the window. A 74-token prefill therefore grows to 330 slots. At 330 keys the buffer is full and at 331 it has spare capacity again, provided the window allows growth. A speculative block has rollback space throughout. A growing global cache can also allocate early when the block straddles a growth boundary.

## Implementation

Glimmer records the capacity before arming the sliding ring and the physical size of the full layer after prefill. The default CUDA verify path uses this reference after every rollback. It shares one view per group of rows with the same decode capacity, repacking the prefix only where the capacity differs. The existing ring-order routine handles wrapped rows. The exactness gate includes its past-window draw even with the deterministic switch unset.

## Evidence and limits

Both isolated Rust tests passed on the ROCm host under the device guard using cached mlxcel-core. They exercise allocation arithmetic and compare the prefix strides and contents with a real rotating cache on the CPU default device. The sandbox alone could not initialize the ROCm allocator. The tests do not run the CUDA kernel.

GB10 checkpoint validation remains open. The ignored checkpoint probe checks widths 4 and 8 at 300 tokens and past the window. Repeat with the deterministic switch unset on the 4-bit target, compare teacher-forced traces with the base, then measure interleaved classic and drafted servers with prefix reuse disabled. Extra copies may cost throughput. The same stream-K engine may still round differently across calls.
