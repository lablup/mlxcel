// Copyright 2025 mlx-lm-rs authors
// Direct C++ bridge for MLX via cxx

#pragma once

#include <memory>
#include <cstdint>
#include <optional>
#include <vector>
#include "rust/cxx.h"
#include "mlx/mlx.h"

namespace mlxcel::step_inputs {
class State;
} // namespace mlxcel::step_inputs

namespace mlxcel::step_graph {
class Graph;
struct Walk;
} // namespace mlxcel::step_graph

namespace mlx_cxx {

// A copy of the pinned MLX KeySequence retains only its lazy key array.
// Its public copy/assignment operations let failed fused submits restore the
// calling thread's RNG without evaluating a graph or adding a GPU schedule.
struct MlxRngSnapshot {
    mlx::core::random::KeySequence inner;
    MlxRngSnapshot() : inner(mlx::core::random::KeySequence::default_()) {}
};
std::unique_ptr<MlxRngSnapshot> rng_snapshot();
void restore_rng_snapshot(const MlxRngSnapshot& snapshot);

// Opaque wrapper struct to hold mlx::core::array
// This allows cxx to manage the lifetime without exposing the complex internals
struct MlxArray {
    mlx::core::array inner;

    explicit MlxArray(mlx::core::array&& arr) : inner(std::move(arr)) {}
    explicit MlxArray(const mlx::core::array& arr) : inner(arr) {}
};

// Persistent decode step-input buffers (lablup/mlxcel#3667); see
// `src/lib/mlxcelverse/kernels/step_inputs.h`.
struct MlxStepInputs {
    std::shared_ptr<::mlxcel::step_inputs::State> state;

    explicit MlxStepInputs(std::shared_ptr<::mlxcel::step_inputs::State> s)
        : state(std::move(s)) {}
};

// A captured decode step and the walk of a step's lazy graph
// (lablup/mlxcel#3668); see `src/lib/mlxcelverse/kernels/step_graph.h`.
struct MlxStepGraph {
    std::shared_ptr<::mlxcel::step_graph::Graph> graph;

    explicit MlxStepGraph(std::shared_ptr<::mlxcel::step_graph::Graph> g)
        : graph(std::move(g)) {}
};

// An asynchronous readback of a launched step graph (lablup/mlxcel#3669).
// Holds the graph, so its pinned slot outlives an eviction of the graph.
struct MlxStepGraphRead {
    std::shared_ptr<::mlxcel::step_graph::Graph> graph;
    int slot;
    uint64_t seq;

    MlxStepGraphRead(
        std::shared_ptr<::mlxcel::step_graph::Graph> g,
        int s,
        uint64_t q)
        : graph(std::move(g)), slot(s), seq(q) {}
};

struct MlxStepWalk {
    std::shared_ptr<::mlxcel::step_graph::Walk> walk;

    explicit MlxStepWalk(std::shared_ptr<::mlxcel::step_graph::Walk> w)
        : walk(std::move(w)) {}
};

struct MlxQuantizedWeights {
    mlx::core::array weight;
    mlx::core::array scales;
    std::optional<mlx::core::array> biases;

    explicit MlxQuantizedWeights(std::vector<mlx::core::array>&& arrays)
        : weight(std::move(arrays.at(0))),
          scales(std::move(arrays.at(1))) {
        if (arrays.size() > 2) {
            biases.emplace(std::move(arrays.at(2)));
        }
    }
};

// Opaque wrapper for mlx::core::Stream
struct MlxStream {
    mlx::core::Stream inner;

    explicit MlxStream(mlx::core::Stream s) : inner(s) {}
};

// Opaque wrapper for mlx::core::ThreadLocalStream.
//
// A `ThreadLocalStream` is a stream-like handle whose physical
// `mlx::core::Stream` is resolved per-thread on demand via
// `mlx::core::stream_from_thread_local_stream`. Holding the same handle
// across threads gives every thread its own dedicated MLX stream
// without any explicit coordination between them. Used by
// `mlxcel-core` to back the generation stream of `BatchScheduler`
// and the engine's raw-completion client (upstream MLX commit `728fab1` in mlx-vlm PR #1050).
struct MlxThreadLocalStream {
    mlx::core::ThreadLocalStream inner;

    explicit MlxThreadLocalStream(mlx::core::ThreadLocalStream s) : inner(s) {}
};

// Stream functions.
std::unique_ptr<MlxStream> default_stream();
std::unique_ptr<MlxStream> new_stream_on_device(bool gpu);
void synchronize_stream(const MlxStream& stream);

// Thread-local stream factory bound to the GPU device.
//
// The returned handle is safe to share across threads: each calling
// thread sees its own per-thread MLX stream when it calls
// `stream_from_thread_local_stream`, so decoding and synchronization
// always happen on the same per-thread stream even if the owner is
// later moved between threads. A thread keeps the stream of every handle
// it resolves until it exits, so an owner that is rebuilt on a long-lived
// thread must use `shared_thread_local_stream_gpu` instead.
std::unique_ptr<MlxThreadLocalStream> new_thread_local_stream_gpu();

// Process-wide thread-local stream handle on the GPU, created once and
// shared by every generator. Each thread still resolves it to its own
// stream, but repeated generators on one thread reuse that stream instead
// of registering a new handle (and a new command queue) per generator.
std::unique_ptr<MlxThreadLocalStream> shared_thread_local_stream_gpu();

// Index of the MLX stream behind `stream` (stable identity for tests).
int32_t stream_index(const MlxStream& stream);

// Resolve the calling thread's `MlxStream` from a thread-local handle.
//
// Each calling thread receives its own `mlx::core::Stream` for the
// device the handle was created on. The same handle returns the same
// per-thread stream across calls on that thread.
std::unique_ptr<MlxStream> stream_from_thread_local_stream(const MlxThreadLocalStream& tls);

// Synchronize the calling thread's stream associated with this handle.
//
// Equivalent to resolving the handle and calling `synchronize_stream`,
// but goes through MLX's `synchronize(ThreadLocalStream)` overload so
// that synchronization is bound to the same per-thread stream that
// dispatched the work.
void synchronize_thread_local_stream(const MlxThreadLocalStream& tls);

// --- Multi-GPU device-index surface (epic #486, sub-issue #487) ---
//
// The boolean device API (`new_stream_on_device(bool)`,
// `set_default_device(bool)`) can only target GPU index 0. These
// index-aware entry points are the foundation for single-node tensor
// parallelism, where each rank's weights and compute live on their own
// physical GPU. They use MLX's portable device API
// (`mlx::core::device_count`, the `Device(DeviceType, index)`
// constructor) so the same code compiles on Metal (one GPU), a CUDA
// multi-GPU host, and a CPU-only build; no CUDA headers are required.

// Number of usable GPUs for the active backend, via
// `mlx::core::device_count(Device::gpu)`. Metal reports 1 (single
// unified-memory GPU), a CUDA build reports the real adapter count, and a
// CPU-only build clamps to 1. Always returns >= 1.
int32_t gpu_device_count();

// CUDA compute capability of GPU `index`, packed as `major * 1000 + minor`
// (7000 for a V100's 7.0, 12001 for GB10's 12.1), or -1 when the value is
// unknown.
//
// Backend-agnostic: it reads MLX's own `device_info` map, whose CUDA backend
// fills `compute_capability_major` / `compute_capability_minor` from the
// `cudaDeviceGetAttribute` values it already caches per device. No second CUDA
// call is issued and no CUDA header is required, so the same symbol links on
// Metal and CPU-only builds, where those keys are absent and -1 comes back.
// Reading device properties does not load a cubin, so this stays callable on a
// binary whose compiled architecture list does not cover the running device,
// which is exactly the case the mismatch check (#1537) has to report.
int32_t gpu_compute_capability(int32_t index);

// Free-form device strings MLX publishes per device, as `device_info()` spells
// them: `device_name` ("AMD Radeon 8060S Graphics", "NVIDIA GB10", "Apple M3
// Max") and `architecture`. Every backend publishes an architecture, each in
// its own vocabulary: `gfx1151` on ROCm, `sm_89` on CUDA, an Apple GPU family
// string on Metal. They are not comparable across backends, so a caller that
// means "the HIP gfx target" must check the backend first rather than assume
// this string is one. Empty when no device sits at `index`; the caller reads
// empty as "not reported" rather than as a failure.
//
// Cached per index after the first call, since none of the three can change
// for the life of a device.
rust::String gpu_device_name(int32_t index);
rust::String gpu_architecture(int32_t index);

// Total device memory in bytes from `device_info()["total_memory"]`, or 0 when
// the backend does not publish it (Metal, which publishes `memory_size` and
// `max_recommended_working_set_size` instead). Distinct from
// `gpu_max_memory_size()`, which prefers Metal's recommended working-set size
// and falls back to this.
size_t gpu_total_memory(int32_t index);

// Live free device memory in bytes from `device_info()["free_memory"]`, read
// fresh on every call (issue #3664), or 0 when the backend does not publish it
// (Metal, CPU-only) or the read fails. On a unified-memory CUDA device (GB10)
// the driver reports free system RAM here.
size_t gpu_free_memory(int32_t index);

// New stream pinned to GPU `index` (0-based). `index` must be in
// `[0, gpu_device_count())`; the Rust wrapper validates this before
// calling, so an out-of-range index here is undefined per MLX.
std::unique_ptr<MlxStream> new_stream_on_gpu_index(int32_t index);

// Make GPU `index` the default device for subsequent ops. Mirrors
// `set_default_device(bool)` but targets a specific GPU.
void set_default_device_index(int32_t index);

// Thread-local stream pinned to GPU `index`. Index-aware sibling of
// `new_thread_local_stream_gpu`; each calling thread resolves its own
// per-thread stream on that GPU.
std::unique_ptr<MlxThreadLocalStream> new_thread_local_stream_gpu_index(int32_t index);

// Materialize `a` on the device backing `stream` via `mlx::core::copy`.
// On a multi-GPU CUDA host this is a genuine cross-device copy (used by
// sub-issue 2 to move shards between GPUs); on a single-GPU backend it is
// a same-device copy.
std::unique_ptr<MlxArray> copy_array_to_stream(const MlxArray& a, const MlxStream& stream);

// Array factory functions.
// Create array filled with zeros
std::unique_ptr<MlxArray> zeros(rust::Slice<const int32_t> shape, int32_t dtype);
std::unique_ptr<MlxArray> zeros_stream(rust::Slice<const int32_t> shape, int32_t dtype, const MlxStream& stream);

// Create array filled with ones
std::unique_ptr<MlxArray> ones(rust::Slice<const int32_t> shape, int32_t dtype);
std::unique_ptr<MlxArray> ones_stream(rust::Slice<const int32_t> shape, int32_t dtype, const MlxStream& stream);

// Create array with specific value
std::unique_ptr<MlxArray> full_f32(rust::Slice<const int32_t> shape, float value, int32_t dtype);

// Create identity/eye matrix
std::unique_ptr<MlxArray> eye(int32_t n, int32_t m, int32_t k, int32_t dtype);

// Create linearly spaced values
std::unique_ptr<MlxArray> linspace(float start, float stop, int32_t num, int32_t dtype);

// Create arrays with same shape as input
std::unique_ptr<MlxArray> zeros_like(const MlxArray& a);
std::unique_ptr<MlxArray> ones_like(const MlxArray& a);
std::unique_ptr<MlxArray> full_like(const MlxArray& a, float value);

// Create array from data
std::unique_ptr<MlxArray> from_slice_f32(rust::Slice<const float> data, rust::Slice<const int32_t> shape);
std::unique_ptr<MlxArray> from_slice_i32(rust::Slice<const int32_t> data, rust::Slice<const int32_t> shape);
std::unique_ptr<MlxArray> from_slice_u32(rust::Slice<const uint32_t> data, rust::Slice<const int32_t> shape);
std::unique_ptr<MlxArray> from_slice_i64(rust::Slice<const int64_t> data, rust::Slice<const int32_t> shape);

// Create array from raw bytes with specified dtype
std::unique_ptr<MlxArray> from_bytes(rust::Slice<const uint8_t> data, rust::Slice<const int32_t> shape, int32_t dtype);
std::unique_ptr<MlxArray> from_bytes_nocopy(rust::Slice<const uint8_t> data, rust::Slice<const int32_t> shape, int32_t dtype);

// Create half-precision array from raw bytes
std::unique_ptr<MlxArray> from_bytes_f16(rust::Slice<const uint8_t> data, rust::Slice<const int32_t> shape, bool bfloat16);

// Array property accessors.
rust::Vec<int32_t> array_shape(const MlxArray& arr);
rust::Vec<int64_t> array_strides(const MlxArray& arr);
int32_t array_dtype(const MlxArray& arr);
size_t array_size(const MlxArray& arr);
size_t array_ndim(const MlxArray& arr);
size_t array_itemsize(const MlxArray& arr);
size_t array_nbytes(const MlxArray& arr);
size_t array_data_address(const MlxArray& arr);

// Array data access (scalar extraction).
float item_f32(const MlxArray& arr);
int32_t item_i32(const MlxArray& arr);
int64_t item_i64(const MlxArray& arr);
bool item_bool(const MlxArray& arr);

// Copy evaluated array data to a byte buffer.
// Used by: KV cache serialization for disaggregated inference
rust::Vec<uint8_t> array_to_raw_bytes(const MlxArray& arr);
// Fallible counterpart of `array_to_raw_bytes`; declared `-> Result` in the
// bridge so cxx catches a throw from the contiguous copy or eval and surfaces it
// as a Rust `Err` instead of aborting.
rust::Vec<uint8_t> try_array_to_raw_bytes(const MlxArray& arr);

// Copy an ALREADY-CONTIGUOUS array's data to host, evaluating it with the
// surgical per-array `array::eval()` (waits on the array's own completion
// event) rather than `array_to_raw_bytes`' `contiguous()` + `eval()`. The
// `contiguous()` call enqueues a fresh op onto the stream; when the caller has
// just scheduled a later forward on the same stream (the #632 lookahead
// pipeline), evaluating that fresh op would block on the later forward and
// destroy the overlap. This reader adds no op, so it waits only for `arr`.
// Intended for an already-row-contiguous `arr` (e.g. a `fused_sample` output);
// if the array is not row-contiguous it falls back to the safe
// `array_to_raw_bytes` contiguous copy rather than reading past the allocation.
rust::Vec<uint8_t> array_evaluated_bytes(const MlxArray& arr);
// Same read, as one `memcpy` into `out`, whose length must be `arr.nbytes()`.
void array_copy_bytes(const MlxArray& arr, rust::Slice<uint8_t> out);

// Test-only. Return an evaluated uint32 array whose signalled event carries a
// synthetic backend error. The error outlives the returned event.
std::unique_ptr<MlxArray> array_with_failed_event_for_test();

// Test-only (issues #1792, #2333), in mlx_cxx_compile_probe.cpp. Run fixed
// graph `graph` on (a, b) eagerly (mode 0), compiled (1) or compiled
// shapeless (2), and return the evaluated output. Graphs 0-6 cover
// comparisons, isnan / isinf, the min-p filter and mixed bf16/f32
// arithmetic; graphs 7-10 take real / imag of the complex64 a + i*b, built
// in the graph (7, 8) or passed in as an eagerly built input (9, 10).
std::unique_ptr<MlxArray> compile_dtype_probe_for_test(
    int32_t graph,
    const MlxArray& a,
    const MlxArray& b,
    int32_t mode);

// Evaluation.
void eval(const MlxArray& arr);
// Fallible counterpart of `eval`; declared `-> Result<()>` in the bridge so cxx
// catches any thrown MLX exception at the FFI boundary instead of aborting.
void try_eval(const MlxArray& arr);
void eval_all(rust::Slice<const MlxArray* const> arrays);
// Same body as `eval_all`, declared `-> Result<()>` in the bridge so cxx
// converts a thrown MLX exception into a Rust `Err`.
void try_eval_all(rust::Slice<const MlxArray* const> arrays);

// Element-wise binary operations.
std::unique_ptr<MlxArray> add(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> subtract(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> remainder(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> multiply(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> divide(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> maximum(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> minimum(const MlxArray& a, const MlxArray& b);

// Element-wise unary operations.
std::unique_ptr<MlxArray> negative(const MlxArray& a);
std::unique_ptr<MlxArray> abs(const MlxArray& a);
std::unique_ptr<MlxArray> exp(const MlxArray& a);
std::unique_ptr<MlxArray> log(const MlxArray& a);
std::unique_ptr<MlxArray> sqrt(const MlxArray& a);
std::unique_ptr<MlxArray> rsqrt(const MlxArray& a);
std::unique_ptr<MlxArray> square(const MlxArray& a);
std::unique_ptr<MlxArray> sin(const MlxArray& a);
std::unique_ptr<MlxArray> cos(const MlxArray& a);
std::unique_ptr<MlxArray> tanh(const MlxArray& a);
std::unique_ptr<MlxArray> sigmoid(const MlxArray& a);
std::unique_ptr<MlxArray> floor(const MlxArray& a);
std::unique_ptr<MlxArray> ceil(const MlxArray& a);
std::unique_ptr<MlxArray> round(const MlxArray& a);
std::unique_ptr<MlxArray> sign(const MlxArray& a);
std::unique_ptr<MlxArray> reciprocal(const MlxArray& a);

// Trigonometric functions
std::unique_ptr<MlxArray> tan(const MlxArray& a);
std::unique_ptr<MlxArray> sinh(const MlxArray& a);
std::unique_ptr<MlxArray> cosh(const MlxArray& a);
std::unique_ptr<MlxArray> arcsin(const MlxArray& a);
std::unique_ptr<MlxArray> arccos(const MlxArray& a);
std::unique_ptr<MlxArray> arctan(const MlxArray& a);
std::unique_ptr<MlxArray> arctan2(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> arcsinh(const MlxArray& a);
std::unique_ptr<MlxArray> arccosh(const MlxArray& a);
std::unique_ptr<MlxArray> arctanh(const MlxArray& a);
std::unique_ptr<MlxArray> degrees(const MlxArray& a);
std::unique_ptr<MlxArray> radians(const MlxArray& a);

// Mathematical/Special functions
std::unique_ptr<MlxArray> erf(const MlxArray& a);
std::unique_ptr<MlxArray> erfinv(const MlxArray& a);
std::unique_ptr<MlxArray> expm1(const MlxArray& a);
std::unique_ptr<MlxArray> log2(const MlxArray& a);
std::unique_ptr<MlxArray> log10(const MlxArray& a);
std::unique_ptr<MlxArray> logaddexp(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> power(const MlxArray& a, const MlxArray& b);

// Checks
std::unique_ptr<MlxArray> isnan(const MlxArray& a);
std::unique_ptr<MlxArray> isinf(const MlxArray& a);
std::unique_ptr<MlxArray> isfinite(const MlxArray& a);
std::unique_ptr<MlxArray> isneginf(const MlxArray& a);
std::unique_ptr<MlxArray> isposinf(const MlxArray& a);

// Reduction operations.
std::unique_ptr<MlxArray> sum_all(const MlxArray& a);
std::unique_ptr<MlxArray> sum_axis(const MlxArray& a, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> mean_all(const MlxArray& a);
std::unique_ptr<MlxArray> mean_axis(const MlxArray& a, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> mean_axis_native_dtype(const MlxArray& a, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> sum_axis_native_dtype(const MlxArray& a, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> max_all(const MlxArray& a);
std::unique_ptr<MlxArray> max_axis(const MlxArray& a, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> min_all(const MlxArray& a);
std::unique_ptr<MlxArray> min_axis(const MlxArray& a, int32_t axis, bool keepdims);

// Product reduction
std::unique_ptr<MlxArray> prod_all(const MlxArray& a);
std::unique_ptr<MlxArray> prod_axis(const MlxArray& a, int32_t axis, bool keepdims);

// Variance and standard deviation
std::unique_ptr<MlxArray> var_all(const MlxArray& a);
std::unique_ptr<MlxArray> var_axis(const MlxArray& a, int32_t axis, bool keepdims, int32_t ddof);
std::unique_ptr<MlxArray> std_all(const MlxArray& a);
std::unique_ptr<MlxArray> std_axis(const MlxArray& a, int32_t axis, bool keepdims, int32_t ddof);

// Logsumexp
std::unique_ptr<MlxArray> logsumexp_all(const MlxArray& a);
std::unique_ptr<MlxArray> logsumexp_axis(const MlxArray& a, int32_t axis, bool keepdims);

// All/any reductions
std::unique_ptr<MlxArray> all_all(const MlxArray& a);
std::unique_ptr<MlxArray> any_all(const MlxArray& a);

// Matrix operations.
std::unique_ptr<MlxArray> matmul(const MlxArray& a, const MlxArray& b);
// Fallible counterpart of `matmul`; declared `-> Result` in the bridge so cxx
// catches MLX's eager shape-mismatch exception (and any other throw) and
// surfaces it as a Rust `Err` instead of aborting.
std::unique_ptr<MlxArray> try_matmul(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> transpose(const MlxArray& a);
std::unique_ptr<MlxArray> transpose_axes(const MlxArray& a, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> reshape(const MlxArray& a, rust::Slice<const int32_t> shape);

// Shape operations.
std::unique_ptr<MlxArray> expand_dims(const MlxArray& a, int32_t axis);
std::unique_ptr<MlxArray> expand_dims_multi(
    const MlxArray& a,
    rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> squeeze(const MlxArray& a);
std::unique_ptr<MlxArray> squeeze_axis(const MlxArray& a, int32_t axis);
std::unique_ptr<MlxArray> broadcast_to(const MlxArray& a, rust::Slice<const int32_t> shape);

// Flatten array
std::unique_ptr<MlxArray> flatten(const MlxArray& a);
std::unique_ptr<MlxArray> flatten_range(const MlxArray& a, int32_t start_axis, int32_t end_axis);

// Move axis
std::unique_ptr<MlxArray> moveaxis(const MlxArray& a, int32_t source, int32_t destination);

// Pad array
std::unique_ptr<MlxArray> pad(const MlxArray& a, rust::Slice<const int32_t> pad_width, float pad_value);

// Split array at indices
std::unique_ptr<MlxArray> split_at_indices(const MlxArray& a, rust::Slice<const int32_t> indices, int32_t axis);

// Diagonal operations
std::unique_ptr<MlxArray> diag(const MlxArray& a, int32_t k);
std::unique_ptr<MlxArray> diagonal(const MlxArray& a, int32_t offset, int32_t axis1, int32_t axis2);

// Type conversion.
std::unique_ptr<MlxArray> astype(const MlxArray& a, int32_t dtype);
std::unique_ptr<MlxArray> to_fp8(const MlxArray& a);
std::unique_ptr<MlxArray> from_fp8(const MlxArray& a, int32_t dtype);

// Copy.
std::unique_ptr<MlxArray> copy(const MlxArray& a);

// High-level operations for LLM inference.
// Softmax along axis
std::unique_ptr<MlxArray> softmax(const MlxArray& a, int32_t axis);

// Softmax along axis with precise=true (f32 accumulation for f16 inputs)
std::unique_ptr<MlxArray> softmax_precise(const MlxArray& a, int32_t axis);

// Log-softmax along axis (numerically stable)
std::unique_ptr<MlxArray> log_softmax(const MlxArray& a, int32_t axis);

// RMS normalization
std::unique_ptr<MlxArray> rms_norm(const MlxArray& x, const MlxArray& weight, float eps);

// Layer normalization
std::unique_ptr<MlxArray> layer_norm(const MlxArray& x, const MlxArray& weight,
                                     const MlxArray& bias, float eps);

// Concatenate arrays along axis
std::unique_ptr<MlxArray> concatenate(rust::Slice<const MlxArray* const> arrays, int32_t axis);

// Slice array with start, stop, step
std::unique_ptr<MlxArray> slice(const MlxArray& a,
                                rust::Slice<const int32_t> starts,
                                rust::Slice<const int32_t> stops);

// Slice update: src[starts:stops] = update (for in-place KV cache updates)
// Returns a new array with the update applied
std::unique_ptr<MlxArray> slice_update(const MlxArray& src,
                                        const MlxArray& update,
                                        rust::Slice<const int32_t> starts,
                                        rust::Slice<const int32_t> stops);

// Reduce slice update: src[starts:stops] = op(src[starts:stops], update) with
// reduce 0 = Sum, 1 = Prod, 2 = Max, 3 = Min. Throws std::invalid_argument
// (a Rust Err) for any other reduce value. Test-only entry point.
std::unique_ptr<MlxArray> slice_update_reduce(const MlxArray& src,
                                              const MlxArray& update,
                                              rust::Slice<const int32_t> starts,
                                              rust::Slice<const int32_t> stops,
                                              int32_t reduce);

// Dynamic-start slice update: src with update written at the offsets in the
// int array start, along axes (the DynamicSliceUpdate primitive). MLX's
// validation errors surface as a Rust Err. Test-only entry point.
std::unique_ptr<MlxArray> slice_update_dynamic(const MlxArray& src,
                                               const MlxArray& update,
                                               const MlxArray& start,
                                               rust::Slice<const int32_t> axes);

// Dynamic-start slice: the slice_size block of a at the offsets in the int
// array start, along axes (the DynamicSlice primitive). Offsets are clamped to
// where the block fits. Test-only entry point.
std::unique_ptr<MlxArray> slice_dynamic(const MlxArray& a,
                                        const MlxArray& start,
                                        rust::Slice<const int32_t> axes,
                                        rust::Slice<const int32_t> slice_size);

// Argmax along axis
std::unique_ptr<MlxArray> argmax(const MlxArray& a, int32_t axis, bool keepdims);

// Where (conditional select)
std::unique_ptr<MlxArray> where_cond(const MlxArray& condition, const MlxArray& x, const MlxArray& y);

// Comparison operations
std::unique_ptr<MlxArray> greater(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> less(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> equal(const MlxArray& a, const MlxArray& b);

// Seed the global MLX random number generator
void random_seed(uint64_t seed);
uint64_t next_sample_key();
void set_sample_key_override(const MlxArray& key);
void clear_sample_key_override();

// The qmv_wide off-switch carried by the mlx/backend/metal/quantized.cpp
// overlay (issue #1187). Disabling it forces every quantized matmul with
// M >= 2 onto plain qmv, the kernel M == 1 already takes, which is what makes
// a speculative verify block bitwise equal to the single-token chain on GPU
// generation 15 and later. Costs about 17 to 20 percent on that forward.
//
// No-ops and reports true on a build without the Metal backend, where the
// overlay is not compiled and the distinction does not exist.
void set_qmv_wide(bool enabled);
bool qmv_wide_enabled();

// Override MLX's per-command-buffer input budget (MLX_MAX_MB_PER_BUFFER) for
// work encoded from now on; 0 restores the device default. Lives in the
// mlx/backend/metal/device.cpp overlay. mlxcel raises it around decode steps
// only, because the same budget during prefill multiplies peak memory. Inert,
// and reads back 0, on a build without the Metal backend.
void set_metal_mb_per_buffer_override(int32_t mb);
int32_t metal_mb_per_buffer_override();

// Random categorical sampling
std::unique_ptr<MlxArray> random_categorical(const MlxArray& logits, int32_t axis);

// Transformer-specific high-level operations (reduces FFI calls).
// Rotary position embedding (RoPE)
// Returns (cos, sin) for position embedding
std::unique_ptr<MlxArray> rope_forward(
    const MlxArray& x,
    int32_t head_dim,
    float theta,
    int32_t offset,
    bool traditional
);

// Apply rotary embedding to query/key
std::unique_ptr<MlxArray> apply_rope(
    const MlxArray& x,
    const MlxArray& cos,
    const MlxArray& sin
);

// Scaled dot-product attention (entire attention computation in one call)
// q: [batch, n_heads, seq_len, head_dim]
// k: [batch, n_kv_heads, seq_len, head_dim]
// v: [batch, n_kv_heads, seq_len, head_dim]
// mask: optional attention mask
// scale: attention scale factor
std::unique_ptr<MlxArray> scaled_dot_product_attention(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray* mask  // nullable
);

// Linear layer forward (with optional bias)
std::unique_ptr<MlxArray> linear_forward(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray* bias  // nullable
);

// Quantized linear layer forward
// biases: nullable for mxfp4/nvfp4/mxfp8 modes (no per-group bias)
std::unique_ptr<MlxArray> quantized_linear_forward(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray* biases,       // nullable for mxfp4/nvfp4/mxfp8
    const MlxArray* linear_bias,  // nullable
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Quantized linear layer forward with an optional post-qmm global scale.
// Applies `global_scale` before the optional dense linear bias, matching the
// ModelOpt NVFP4 sidecar semantics in QuantizedWeight::apply_global_scale.
std::unique_ptr<MlxArray> quantized_linear_forward_global_scale(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray* biases,        // nullable for mxfp4/nvfp4/mxfp8
    const MlxArray* global_scale,  // nullable
    const MlxArray* linear_bias,   // nullable
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// SwiGLU MLP forward (common in LLMs like Llama)
// output = down_proj(silu(gate_proj(x)) * up_proj(x))
std::unique_ptr<MlxArray> swiglu_mlp_forward(
    const MlxArray& x,
    const MlxArray& gate_proj,
    const MlxArray& up_proj,
    const MlxArray& down_proj
);

// One-shot report for MLXCEL_SHAPELESS_COMPILE_AUDIT=1. Each audited compile
// site is compared against its eager graph on first-use and warmed calls.
rust::String shapeless_compile_audit_report();
bool native_env_read(rust::Str name, rust::Vec<uint8_t>& value);
int32_t mlx_env_get_var_int(rust::Str name, int32_t default_value);

// Compiled relu_squared: square(maximum(x, 0)) — single fused kernel
std::unique_ptr<MlxArray> compiled_relu_squared(const MlxArray& x);

// Compiled silu: x * sigmoid(x) — single fused kernel
// Qwen4-Exp hyper-connection pointwise graphs, matching mlx-vlm compilation.
std::unique_ptr<MlxArray> qwen4_hyper_activate(const MlxArray& x, int32_t count);
std::unique_ptr<MlxArray> qwen4_hyper_gate(const MlxArray& x, int32_t count);
std::unique_ptr<MlxArray> qwen4_hyper_mix(const MlxArray& projected, const MlxArray& normed);
std::unique_ptr<MlxArray> qwen4_hyper_inject(const MlxArray& branch, const MlxArray& weights, const MlxArray& hyper);
std::unique_ptr<MlxArray> compiled_scaled_rms_norm(const MlxArray& x, const MlxArray& scale, float eps);
// Raon_mHC decode-step site graphs (issue #3458): the eager ops of
// `models/raon_mhc.rs` replayed from one compiled tape each, bit for bit.
void raon_mhc_route_aggregate(
    const MlxArray& streams, const MlxArray& proj, const MlxArray& alpha, const MlxArray& bias,
    const MlxArray& eps, const MlxArray& post_factor, const MlxArray& basis,
    const MlxArray& basis_t, const MlxArray& chart0, const MlxArray& identity,
    const MlxArray& gamma, std::unique_ptr<MlxArray>& x_out,
    std::unique_ptr<MlxArray>& h_post_out, std::unique_ptr<MlxArray>& h_res_out);
std::unique_ptr<MlxArray> raon_mhc_mix(
    const MlxArray& streams, const MlxArray& branch, const MlxArray& h_post,
    const MlxArray& h_res);
std::unique_ptr<MlxArray> compiled_silu(const MlxArray& x);

// Compiled gelu_approx: despite the name, exact erf GELU
// (x * 0.5 * (1 + erf(x / sqrt(2)))), MLX `nn.gelu`, not MLX's tanh
// `nn.gelu_approx`; use `gelu_tanh` for that (#2423).
// Used by: tests only
std::unique_ptr<MlxArray> compiled_gelu_approx(const MlxArray& x);

// Compiled tanh GELU evaluated in f32 and cast back, one fused kernel; may
// differ from the eager `gelu_tanh_f32` by f32 rounding (FMA contraction).
// Used by: Rust `GeluActivation::TanhF32Compiled` (#2423)
std::unique_ptr<MlxArray> compiled_gelu_tanh_f32(const MlxArray& x);

// Whether the fused tanh-GELU kernel runs on this backend (Metal #2857,
// CUDA #2780): a GPU default device with a port for it in the table. False
// with MLXCEL_DEVICE=cpu and on ROCm, where callers take the compiled chain.
// Read from the same table the launcher dispatches through.
bool fused_gelu_tanh_f32_available();

// Whether that kernel returns the bits the eager `gelu_tanh_f32` chain
// returns on this backend (#2780): true for the CUDA port, whose body rounds
// each operation on its own, false for the Metal port and wherever
// `fused_gelu_tanh_f32_available()` is false.
// Used by: Rust `GeluActivation::TanhF32`, which is pinned to the eager chain
// and may take the kernel only where this holds.
bool fused_gelu_tanh_f32_matches_eager_bits();

// Custom kernel for `fused_gelu_tanh_f32` (Metal #2857, CUDA #2780): the
// tanh-GELU as one 1-D elementwise JIT kernel. Rust-side callers gate on
// `fused_gelu_tanh_f32_available()` first or route to the compiled chain.
std::unique_ptr<MlxArray> fused_gelu_tanh_f32(const MlxArray& x);

// Fused absorbed-MLA single-query decode attention (#3121), Metal only.
bool mla_absorbed_decode_fused_available();
std::unique_ptr<MlxArray> mla_absorbed_decode_fused(
    const MlxArray& q_abs,
    const MlxArray& q_pe,
    const MlxArray& ckv,
    const MlxArray& kpe,
    float scale);

// The fused decode kernel over an affine-quantized latent window (#3156).
bool mla_absorbed_decode_fused_quantized_available();
bool mla_absorbed_decode_fused_supported(int32_t dtype, int32_t rank, int32_t rope);
bool mla_absorbed_decode_fused_quantized_supported(
    int32_t dtype,
    int32_t kpe_dtype,
    int32_t scales_dtype,
    int32_t rank,
    int32_t rope,
    int32_t group_size,
    int32_t bits);
std::unique_ptr<MlxArray> mla_absorbed_decode_fused_quantized(
    const MlxArray& q_abs,
    const MlxArray& q_pe,
    const MlxArray& ckv_q,
    const MlxArray& scales,
    const MlxArray& biases,
    const MlxArray& kpe,
    float scale,
    int32_t group_size,
    int32_t bits);

// Inkling 2 Mini Metal kernels (#3359), Metal only. Each throws off-Metal or
// outside its contract; the Rust declarations are `-> Result`.
bool inkling2_kernels_available();
void inkling2_short_convolution(
    const MlxArray& history,
    const MlxArray& weight,
    const MlxArray& x,
    const MlxArray* residual,
    int32_t output_dtype,
    int32_t margin,
    std::unique_ptr<MlxArray>& out,
    std::unique_ptr<MlxArray>& next_history);
void inkling2_prepare_attention_heads(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& r,
    const MlxArray& q_scale,
    const MlxArray& r_scale,
    float clip,
    float rel_clip,
    float eps,
    std::unique_ptr<MlxArray>& q_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out,
    std::unique_ptr<MlxArray>& r_out);
std::unique_ptr<MlxArray> inkling2_grouped_expert_qmv(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray* global_scale,
    const MlxArray& experts,
    const MlxArray& source,
    const MlxArray& destination,
    int32_t bits,
    int32_t group_size);
bool row_invariant_matvec_available();
std::unique_ptr<MlxArray> row_invariant_matvec(
    const MlxArray& x,
    const MlxArray& w,
    int32_t output_dtype);
bool row_invariant_qmv_available();
std::unique_ptr<MlxArray> row_invariant_qmv(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    int32_t group_size,
    int32_t bits);
bool gemv_rows_available();
std::unique_ptr<MlxArray> gemv_rows(const MlxArray& x, const MlxArray& w);

// Compiled gelu_topk: sparse GELU with dynamic threshold — single fused kernel
// gelu_tanh(max(0, x - (mean + std * multiplier))) in the input dtype (#2548)
// Used by: Gemma3n MLP layers with activation_sparsity > 0
std::unique_ptr<MlxArray> compiled_gelu_topk(
    const MlxArray& x,
    float std_multiplier
);

// SwiGLU activation only - compiled with kernel fusion (shapeless=true)
// output = silu(gate) * x
// Uses mlx::core::compile for kernel fusion (like Python's @mx.compile)
std::unique_ptr<MlxArray> compiled_swiglu_activation(
    const MlxArray& gate,
    const MlxArray& x
);

// Residual add fused with the next LayerNorm, one kernel launch:
// x_out = (a + b) + x, h_out = layer_norm(x_out, weight, bias). Byte-identical to
// compiled_add3 followed by fast::layer_norm on the same backend. Metal and
// ROCm (lablup/mlxcel#2069), D <= 6656; the Rust wrapper
// (layers::residual_add3_layer_norm) checks both, the backend through
// fused_add3_layer_norm_available(), which reads the kernel's port table and
// is false off the GPU stream (MLXCEL_DEVICE=cpu).
// Used by: Cohere2
bool fused_add3_layer_norm_available();
void fused_add3_layer_norm(
    const MlxArray& a,
    const MlxArray& b,
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray* bias,
    float eps,
    std::unique_ptr<MlxArray>& x_out,
    std::unique_ptr<MlxArray>& h_out
);

// Three-way add (a + b) + c compiled into one fused kernel (shapeless=true).
// Byte-identical to two chained adds. Used by: Cohere2
std::unique_ptr<MlxArray> compiled_add3(
    const MlxArray& a,
    const MlxArray& b,
    const MlxArray& c
);

// GptOss SwiGLU activation only - compiled with kernel fusion (shapeless=true)
// output = clipped_gate * sigmoid(1.702 * clipped_gate) * (clipped_up + 1)
// Used by: GptOss
std::unique_ptr<MlxArray> compiled_gpt_oss_swiglu_activation(
    const MlxArray& x_linear,
    const MlxArray& x_glu
);

// GeGLU activation - compiled with kernel fusion (shapeless=true)
// output = gelu(gate) * x
// Used by: legacy/tests for precise GeGLU
std::unique_ptr<MlxArray> compiled_geglu_activation(
    const MlxArray& gate,
    const MlxArray& x
);

// GeGLU activation with Python MLX tanh-approx GELU.
// output = gelu_approx(gate) * x
// Used by: Gemma4 MLP and SwitchGeGLU layers
std::unique_ptr<MlxArray> compiled_geglu_approx_activation(
    const MlxArray& gate,
    const MlxArray& x
);

// Compiled softcap attention scores: tanh(scores * inv_cap) * cap.
// Used by: Gemma2 attention with logit softcapping
std::unique_ptr<MlxArray> compiled_softcap(
    const MlxArray& scores,
    float cap
);

// Compiled clip_residual for float16 overflow prevention
// When float16: cast to f32, add, clip to f16 range, cast back
// When other dtype: simple addition
// Used by: Gemma3 residual connections
std::unique_ptr<MlxArray> compiled_clip_residual(
    const MlxArray& x,
    const MlxArray& y
);

// Compiled Snake activation: x + gain * sin(alpha * x)^2, computed in f32 and
// returned in x's dtype; alpha and gain broadcast against x.
// Used by: ACE-Music decoder (src/audio/snake.rs)
std::unique_ptr<MlxArray> compiled_snake(
    const MlxArray& x,
    const MlxArray& alpha,
    const MlxArray& gain
);

// Compiled softcap SDPA: Q@K^T * scale -> softcap -> mask -> softmax -> @V
// Used by: Gemma2 attention with logit softcapping
std::unique_ptr<MlxArray> compiled_softcap_sdpa(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    float softcap,
    const MlxArray* mask
);

// Compiled softcap SDPA with GQA: handles repeat_kv + attention
// Used by: Gemma2 attention (GQA + softcap)
std::unique_ptr<MlxArray> compiled_softcap_sdpa_gqa(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    float softcap,
    int32_t n_rep,
    const MlxArray* mask
);

// Compiled GELU MLP forward: down_proj(gelu(gate_proj(x)) * up_proj(x))
// Fuses gate_proj + gelu + up_proj + multiply + down_proj into compiled graph
// Used by: legacy/tests for precise GELU-gated MLP models
std::unique_ptr<MlxArray> compiled_gelu_mlp_forward(
    const MlxArray& x,
    const MlxArray& gate_proj,
    const MlxArray& gate_scales,
    const MlxArray* gate_biases,
    const MlxArray& up_proj,
    const MlxArray& up_scales,
    const MlxArray* up_biases,
    const MlxArray& down_proj,
    const MlxArray& down_scales,
    const MlxArray* down_biases,
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Compiled GELU-approx MLP forward: down_proj(gelu_approx(gate_proj(x)) * up_proj(x))
// Fuses the quantized projections and Python MLX tanh-approx GeGLU.
// Used by: Gemma2, Gemma3, Gemma4 dense MLP
std::unique_ptr<MlxArray> compiled_gelu_approx_mlp_forward(
    const MlxArray& x,
    const MlxArray& gate_proj,
    const MlxArray& gate_scales,
    const MlxArray* gate_biases,
    const MlxArray& up_proj,
    const MlxArray& up_scales,
    const MlxArray* up_biases,
    const MlxArray& down_proj,
    const MlxArray& down_scales,
    const MlxArray* down_biases,
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Exact architecture-specific FP4 target images and linked kernel families.
// The bit ABI is documented by mlxcel-core::fp4_capability.
uint64_t fp4_compiled_target_mask();
uint64_t fp4_kernel_symbol_mask();
// Version of the cuBLASLt library loaded at run time, 0 without CUDA.
uint64_t cublaslt_version();
uint64_t fp4_trace_execution_mask();
void fp4_trace_reset_execution_mask();

// Opt-in W4A4 NVFP4 GeGLU MLP for decode on CUDA compute capability 10.x
// (gate and up stacked into one plane). Used by: Gemma 4 dense MLP.
std::unique_ptr<MlxArray> nvfp4_w4a4_gelu_mlp(
    const MlxArray& x,
    const MlxArray& gate_up_w,
    const MlxArray& gate_up_scales,
    const MlxArray& down_w,
    const MlxArray& down_scales,
    const MlxArray& input_scale_gate_up,
    const MlxArray& input_scale_down,
    const MlxArray& alpha_gate_up,
    const MlxArray& alpha_down);
// Fused NVFP4 MoE experts on CUDA compute capability 12.x: route map,
// static-scale FP4 activations, gate/up and down grouped GEMMs with per-expert
// alpha, GeGLU (0) or SwiGLU (1), and the f32 top-k weighted sum. Throws on a
// build without the CUDA backend. Used by: Gemma 4 experts (opt-in).
std::unique_ptr<MlxArray> fused_moe_nvfp4(
    const MlxArray& x,
    const MlxArray& topk_ids,
    const MlxArray& topk_weights,
    const MlxArray& w_gate,
    const MlxArray& w_gate_scales,
    const MlxArray& w_up,
    const MlxArray& w_up_scales,
    const MlxArray& w_down,
    const MlxArray& w_down_scales,
    const MlxArray& gs_gate,
    const MlxArray& gs_up,
    const MlxArray& gs_down,
    const MlxArray& in13,
    const MlxArray& in2,
    int32_t activation);
// True when this build carries the fused MoE kernels and the default GPU is
// compute capability 12.x; false on every other build or device.
bool fused_moe_nvfp4_available();
// Sorted grouped MXFP4 projection: dynamic group-32 E8M0 activation packing
// and native block-scaled grouped GEMM. Used by: GPT-OSS experts (explicit
// W4A4 only). Throws on unsupported inputs before constructing a lazy op.
std::unique_ptr<MlxArray> precision_qmm(
    const MlxArray& x, const MlxArray& weight, const MlxArray& scales,
    bool mx, bool enabled, rust::Str phase);

std::unique_ptr<MlxArray> grouped_mxfp4_qmm(
    const MlxArray& x,
    const MlxArray& sorted_ids,
    const MlxArray& weight,
    const MlxArray& scales);
// True only when the build and default GPU carry the exact MX kernel image.
bool grouped_mxfp4_qmm_available();
// Compiled GELU-approx MLP forward with per-projection NVFP4 global-scale
// sidecars folded in (issues #698/#705). The gate scale is applied before the
// GeGLU activation, the up scale on the up product, and the down scale on the
// fused output, each reproducing `apply_global_scale` byte-for-byte. Null scale
// pointers mean no multiply for that projection. Native NVFP4 prefill uses a
// shape-specific compiled graph so MLX can select the prefill qmm kernel while
// still fusing the sidecar folds. NVFP4 carries no quant biases, so this
// signature omits the bias operands. Used by: Gemma 4 dense MLP.
std::unique_ptr<MlxArray> compiled_gelu_approx_mlp_forward_global_scale(
    const MlxArray& x,
    const MlxArray& gate_proj,
    const MlxArray& gate_scales,
    const MlxArray& up_proj,
    const MlxArray& up_scales,
    const MlxArray& down_proj,
    const MlxArray& down_scales,
    const MlxArray* gate_global_scale,
    const MlxArray* up_global_scale,
    const MlxArray* down_global_scale,
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Compiled GeGLU SwitchGLU MLP forward for quantized MoE experts.
// Wraps three `gather_qmm` calls (gate/up/down) plus a tanh-approx
// GeGLU activation into a single `mx::core::compile` window so MLX
// can schedule gate/up in parallel and fuse the intermediate
// element-wise ops. Only the no-sort path is fused; callers should
// fall back to separate `gather_qmm` calls when `sorted_indices` is
// true (prefill). Used by: Gemma 4 26B-a4b SwitchGeGLU experts.
std::unique_ptr<MlxArray> compiled_switch_qgeglu_forward(
    const MlxArray& x,
    const MlxArray& gate_w,
    const MlxArray& gate_s,
    const MlxArray* gate_b,
    const MlxArray& up_w,
    const MlxArray& up_s,
    const MlxArray* up_b,
    const MlxArray& down_w,
    const MlxArray& down_s,
    const MlxArray* down_b,
    const MlxArray& rhs_indices,
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Compiled SwiGLU MLP forward for non-quantized (FP16/BF16) weights:
//   down_proj(silu(gate_proj(x)) * up_proj(x))
// Fuses gate_proj + silu + up_proj + multiply + down_proj into compiled graph.
// Used by: Llama, Qwen2, Qwen3, Mistral and other SwiGLU FP models
std::unique_ptr<MlxArray> compiled_swiglu_mlp_forward_fp16(
    const MlxArray& x,
    const MlxArray& gate_weight,
    const MlxArray& up_weight,
    const MlxArray& down_weight,
    const MlxArray* gate_bias,
    const MlxArray* up_bias,
    const MlxArray* down_bias
);

// Compiled GELU MLP forward for non-quantized (FP16/BF16) weights:
//   down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))
// Runs the matmuls eagerly and the tanh GeGLU as one compiled kernel (#2548).
// Used by: Gemma v1, Gemma4 dense MLP and the Gemma4 assistant drafter
std::unique_ptr<MlxArray> compiled_gelu_mlp_forward_fp16(
    const MlxArray& x,
    const MlxArray& gate_weight,
    const MlxArray& up_weight,
    const MlxArray& down_weight,
    const MlxArray* gate_bias,
    const MlxArray* up_bias,
    const MlxArray* down_bias
);

// Gemma3n dense MLP forward for non-quantized bf16 language MLP weights:
//   cast input to bf16 -> gate/up -> gelu_approx or gelu_topk -> down -> bf16.
// Keeps the same bf16 semantics as the Rust op-at-a-time path while collapsing
// the decode-hot MLP graph construction into one C++ bridge call.
std::unique_ptr<MlxArray> gemma3n_mlp_forward(
    const MlxArray& x,
    const MlxArray& gate_weight,
    const MlxArray& up_weight,
    const MlxArray& down_weight,
    const MlxArray* gate_bias,
    const MlxArray* up_bias,
    const MlxArray* down_bias,
    float activation_sparsity,
    float std_multiplier
);

// Full transformer layer forward (maximum FFI reduction)
// Combines: attention + MLP + residuals + norms
std::unique_ptr<MlxArray> transformer_layer_forward(
    const MlxArray& x,
    const MlxArray& attn_norm_weight,
    const MlxArray& q_proj,
    const MlxArray& k_proj,
    const MlxArray& v_proj,
    const MlxArray& o_proj,
    const MlxArray& ffn_norm_weight,
    const MlxArray& gate_proj,
    const MlxArray& up_proj,
    const MlxArray& down_proj,
    const MlxArray* kv_cache_k,  // nullable for first token
    const MlxArray* kv_cache_v,  // nullable for first token
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float rope_theta,
    int32_t rope_offset,
    float norm_eps
);

// Advanced indexing operations.
// Take elements along an axis using indices
std::unique_ptr<MlxArray> take(const MlxArray& a, const MlxArray& indices, int32_t axis);

// Gather elements using indices (multi-dimensional indexing)
// indices can be a vector of index arrays for each dimension. Throws on
// invalid axes, slice sizes or indices; the Rust binding returns Result, so
// cxx turns the exception into an Err.
std::unique_ptr<MlxArray> gather(
    const MlxArray& a,
    rust::Slice<const MlxArray* const> indices,
    rust::Slice<const int32_t> axes,
    rust::Slice<const int32_t> slice_sizes
);

// Take along axis (like numpy.take_along_axis)
std::unique_ptr<MlxArray> take_along_axis(const MlxArray& a, const MlxArray& indices, int32_t axis);

// Put along axis (scatter update)
std::unique_ptr<MlxArray> put_along_axis(const MlxArray& a, const MlxArray& indices,
                                          const MlxArray& values, int32_t axis);

// Stack arrays along new axis
std::unique_ptr<MlxArray> stack(rust::Slice<const MlxArray* const> arrays, int32_t axis);

// Tile/repeat array
std::unique_ptr<MlxArray> tile(const MlxArray& a, rust::Slice<const int32_t> reps);
std::unique_ptr<MlxArray> repeat(const MlxArray& a, int32_t repeats, int32_t axis);

// Arange
std::unique_ptr<MlxArray> arange_f32(float start, float stop, float step);
std::unique_ptr<MlxArray> arange_i32(int32_t start, int32_t stop, int32_t step);
std::unique_ptr<MlxArray> arange_u32(int32_t stop);

// Logical operations.
std::unique_ptr<MlxArray> logical_not(const MlxArray& a);
std::unique_ptr<MlxArray> logical_and(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> logical_or(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> all_axis(const MlxArray& a, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> any_axis(const MlxArray& a, int32_t axis, bool keepdims);
// Test-only: one reduction (0 sum, 1 prod, 2 any, 3 all) over several axes.
std::unique_ptr<MlxArray> reduce_axes_probe_for_test(
    const MlxArray& a,
    int32_t op,
    rust::Slice<const int32_t> axes,
    bool keepdims
);
std::unique_ptr<MlxArray> greater_equal(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> less_equal(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> not_equal(const MlxArray& a, const MlxArray& b);

// Activation functions.
std::unique_ptr<MlxArray> silu(const MlxArray& a);
std::unique_ptr<MlxArray> gelu(const MlxArray& a);
std::unique_ptr<MlxArray> gelu_approx(const MlxArray& a);
std::unique_ptr<MlxArray> gelu_tanh(const MlxArray& a);
std::unique_ptr<MlxArray> gelu_tanh_f32(const MlxArray& a);
std::unique_ptr<MlxArray> relu(const MlxArray& a);
std::unique_ptr<MlxArray> leaky_relu(const MlxArray& a, float negative_slope);

// Sorting and searching.
std::unique_ptr<MlxArray> searchsorted(
    const MlxArray& sorted_sequence,
    const MlxArray& values,
    bool right);
std::unique_ptr<MlxArray> argsort(const MlxArray& a, int32_t axis);
std::unique_ptr<MlxArray> argpartition(const MlxArray& a, int32_t kth, int32_t axis);
std::unique_ptr<MlxArray> argmin(const MlxArray& a, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> topk(const MlxArray& a, int32_t k, int32_t axis);

// Sort and partition
std::unique_ptr<MlxArray> sort(const MlxArray& a, int32_t axis);
std::unique_ptr<MlxArray> partition(const MlxArray& a, int32_t kth, int32_t axis);

// Cumulative operations
std::unique_ptr<MlxArray> cummax(const MlxArray& a, int32_t axis, bool reverse, bool inclusive);
std::unique_ptr<MlxArray> cummin(const MlxArray& a, int32_t axis, bool reverse, bool inclusive);
std::unique_ptr<MlxArray> cumprod(const MlxArray& a, int32_t axis, bool reverse, bool inclusive);

// Scatter operations
// Assigning scatter with one index array per entry of axes (MLX's
// scatter(a, indices, updates, axes)). Test-only entry point.
std::unique_ptr<MlxArray> scatter_indices(const MlxArray& a,
                                          rust::Slice<const MlxArray* const> indices,
                                          const MlxArray& updates,
                                          rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> scatter(const MlxArray& a, const MlxArray& indices, const MlxArray& updates, int32_t axis);
std::unique_ptr<MlxArray> scatter_add(const MlxArray& a, const MlxArray& indices, const MlxArray& updates, int32_t axis);
std::unique_ptr<MlxArray> scatter_max(const MlxArray& a, const MlxArray& indices, const MlxArray& updates, int32_t axis);
std::unique_ptr<MlxArray> scatter_min(const MlxArray& a, const MlxArray& indices, const MlxArray& updates, int32_t axis);
std::unique_ptr<MlxArray> scatter_prod(const MlxArray& a, const MlxArray& indices, const MlxArray& updates, int32_t axis);

// Bitwise operations
std::unique_ptr<MlxArray> bitwise_and(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> bitwise_or(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> bitwise_xor(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> left_shift(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> right_shift(const MlxArray& a, const MlxArray& b);

// Linear algebra
std::unique_ptr<MlxArray> tensordot(const MlxArray& a, const MlxArray& b, int32_t axes);
std::unique_ptr<MlxArray> inner(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> outer(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> trace(const MlxArray& a, int32_t offset, int32_t axis1, int32_t axis2);

// Roll (circular shift)
std::unique_ptr<MlxArray> roll(const MlxArray& a, int32_t shift, int32_t axis);

// Nan handling
std::unique_ptr<MlxArray> nan_to_num(const MlxArray& a, float nan_val, float posinf_val, float neginf_val);

// Stop gradient
std::unique_ptr<MlxArray> stop_gradient(const MlxArray& a);

// 2D convolution
std::unique_ptr<MlxArray> conv2d(
    const MlxArray& input,
    const MlxArray& weight,
    int32_t stride_h, int32_t stride_w,
    int32_t padding_h, int32_t padding_w,
    int32_t dilation_h, int32_t dilation_w,
    int32_t groups
);
// Fallible counterpart of `conv2d`; declared `-> Result` in the bridge so cxx
// catches MLX's eager shape-mismatch exception (and any other throw) and
// surfaces it as a Rust `Err` instead of aborting.
std::unique_ptr<MlxArray> try_conv2d(
    const MlxArray& input,
    const MlxArray& weight,
    int32_t stride_h, int32_t stride_w,
    int32_t padding_h, int32_t padding_w,
    int32_t dilation_h, int32_t dilation_w,
    int32_t groups
);

// 2D average pooling
// Used by: VisionModule (Gemma3 AvgPool projector)
std::unique_ptr<MlxArray> avg_pool2d(
    const MlxArray& input,
    int32_t kernel_h, int32_t kernel_w,
    int32_t stride_h, int32_t stride_w,
    int32_t padding_h, int32_t padding_w
);

// MoE (Mixture of Experts) operations.
// Gather matrix multiply for MoE
// sorted_indices: if true, lhs_indices are pre-sorted for better memory access
std::unique_ptr<MlxArray> gather_mm(
    const MlxArray& a,
    const MlxArray& b,
    const MlxArray* lhs_indices,    // nullable
    const MlxArray* rhs_indices,    // nullable
    bool sorted_indices
);

// Gather quantized matrix multiply for MoE
// sorted_indices: if true, lhs_indices are pre-sorted for better memory access
std::unique_ptr<MlxArray> gather_qmm(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray* biases,         // nullable for no-bias quantization
    const MlxArray* lhs_indices,    // nullable
    const MlxArray* rhs_indices,    // nullable
    bool transpose,
    int32_t group_size,
    int32_t bits,
    bool sorted_indices,
    rust::Str mode,
    const MlxArray* global_scale    // nullable; nvfp4 per-expert tensor scale
);

// Direct quantized matrix multiplication
// y = x @ dequantize(w, scales, biases).T if transpose else x @ dequantize(w, scales, biases)
std::unique_ptr<MlxArray> quantized_matmul(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray* biases,         // nullable for no-bias quantization
    bool transpose,
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Dequantize quantized weights
// Returns full-precision weights from quantized representation
std::unique_ptr<MlxArray> dequantize(
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray* biases,     // nullable for mxfp4/nvfp4/mxfp8
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Embedding.
std::unique_ptr<MlxArray> embedding(const MlxArray& weight, const MlxArray& indices);

// Quantized embedding lookup with dequantization
std::unique_ptr<MlxArray> quantized_embedding(
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray* biases,     // nullable for mxfp4/nvfp4/mxfp8
    const MlxArray& indices,
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Fast operations (using MLX fast kernels).
// Fast RoPE using MLX fast kernel
std::unique_ptr<MlxArray> fast_rope(
    const MlxArray& x,
    int32_t dims,
    bool traditional,
    float base,
    float scale,
    int32_t offset
);

// Fast RoPE with custom frequencies (for Yarn RoPE)
std::unique_ptr<MlxArray> fast_rope_with_freqs(
    const MlxArray& x,
    int32_t dims,
    bool traditional,
    float scale,
    int32_t offset,
    const MlxArray& freqs
);

// RoPE with one position offset per batch row (issue #3665): MLX's
// array-offset `fast::rope` overload, `offsets` an int32 `[B]` array matching
// `x`'s leading axis. One launch rotates the whole batch.
std::unique_ptr<MlxArray> fast_rope_offsets(
    const MlxArray& x,
    int32_t dims,
    bool traditional,
    float base,
    float scale,
    const MlxArray& offsets
);

// `fast_rope_offsets` against a frequency table (no base).
std::unique_ptr<MlxArray> fast_rope_offsets_with_freqs(
    const MlxArray& x,
    int32_t dims,
    bool traditional,
    float scale,
    const MlxArray& offsets,
    const MlxArray& freqs
);

// Compiled ProportionalRoPE (Gemma 4 full-attention layers). Wraps the
// mlx-lm full-head `fast::rope` call with an `inf` frequency tail in one
// `mx::core::compile` window. Requires `rotated_dims > 0` and
// `last_dim == head_dim`; the rare `last_dim > head_dim` tail case must
// stay on the op-at-a-time path. `offset` flows through as a scalar array
// input so the same compiled graph serves every decode step.
std::unique_ptr<MlxArray> compiled_proportional_rope(
    const MlxArray& x,
    const MlxArray& freqs,
    int32_t head_dim,
    int32_t rotated_dims,
    int32_t offset
);

// Compiled packed 2D RoPE used by Sapiens2. This mirrors the model's
// shape-specialized Python `@mx.compile` window, including float32 rotation
// and the reversed pair-axis view.
std::unique_ptr<MlxArray> compiled_sapiens2_rope(
    const MlxArray& x,
    const MlxArray& sin,
    const MlxArray& cos
);

// SAM 3D Objects compile boundaries, with checked floating dtype/shape contracts.
std::unique_ptr<MlxArray> compiled_objects_modulate(
    const MlxArray& x, const MlxArray& scale, const MlxArray& shift);
std::unique_ptr<MlxArray> compiled_objects_gated_residual(
    const MlxArray& x, const MlxArray& h, const MlxArray& gate);
std::unique_ptr<MlxArray> compiled_objects_gelu(const MlxArray& x);
std::unique_ptr<MlxArray> compiled_objects_gelu_tanh(const MlxArray& x);
std::unique_ptr<MlxArray> compiled_objects_focal_shift(const MlxArray& uv, const MlxArray& xyz);
std::unique_ptr<MlxArray> objects_focal_shift_states_for_test(const MlxArray& uv, const MlxArray& xyz);
std::unique_ptr<MlxArray> compiled_objects_head_norm(
    const MlxArray& x, const MlxArray& gamma);

// Compiled Gemma 4 Q-path with proportional RoPE. Folds
// `reshape → fast::rms_norm → transpose → full-head ProportionalRoPE`
// into one compile window so MLX sees a single fused subgraph instead of
// four cxx-bridge calls. Used on Gemma 4 full-attention layers only.
std::unique_ptr<MlxArray> compiled_q_path_proportional(
    const MlxArray& q_proj_out,
    const MlxArray& q_norm_weight,
    const MlxArray& freqs,
    float rms_eps,
    int32_t n_heads,
    int32_t head_dim,
    int32_t rotated_dims,
    int32_t offset
);

// Compiled Gemma 4 per-layer-input-gate chain (e2b / e4b variants).
// Fuses `gate_proj → gelu_approx → multiply(per_layer) → proj →
// post_norm → add(after_ffn)` into one compile window. Requires
// affine / gs=64 / bits=4 with biases present; other modes fall
// through to an op-at-a-time fallback.
std::unique_ptr<MlxArray> compiled_per_layer_input_gate(
    const MlxArray& after_ffn,
    const MlxArray& per_layer_input,
    const MlxArray& gate_w,
    const MlxArray& gate_s,
    const MlxArray* gate_b,
    const MlxArray& proj_w,
    const MlxArray& proj_s,
    const MlxArray* proj_b,
    const MlxArray& post_norm_w,
    const MlxArray* gate_global_scale,
    const MlxArray* proj_global_scale,
    float post_norm_eps,
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Fast RMS norm using MLX fast kernel
std::unique_ptr<MlxArray> fast_rms_norm(
    const MlxArray& x,
    const MlxArray& weight,
    float eps
);

// Fast RMS norm without a learnable scale
std::unique_ptr<MlxArray> fast_rms_norm_no_weight(
    const MlxArray& x,
    float eps
);

// Fast layer norm using MLX fast kernel
std::unique_ptr<MlxArray> fast_layer_norm(
    const MlxArray& x,
    const MlxArray* weight,  // nullable
    const MlxArray* bias,    // nullable
    float eps
);

// Test-only (issue #2619): the gradient of `fast::rms_norm(x, weight, eps)`
// with respect to input `wrt` (0 = x, 1 = weight) under cotangent `cotan`,
// through `mlx::core::vjp`, so the backend's RMSNormVJP primitive runs.
std::unique_ptr<MlxArray> fast_rms_norm_vjp_for_test(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& cotan,
    float eps,
    int32_t wrt
);

// Test-only (issue #2619): the gradient of `fast::layer_norm(x, weight, bias,
// eps)` with respect to input `wrt` (0 = x, 1 = weight, 2 = bias) under
// cotangent `cotan`, through `mlx::core::vjp` (the LayerNormVJP primitive).
// A null `weight` (issue #2632) normalizes without one; `wrt` 1 is then an
// error.
std::unique_ptr<MlxArray> fast_layer_norm_vjp_for_test(
    const MlxArray& x,
    const MlxArray* weight,  // nullable
    const MlxArray& bias,
    const MlxArray& cotan,
    float eps,
    int32_t wrt
);

// Dtype code of the dtype SDPA over q, k and v attends in, `result_type(q, k, v)`
// under this backend's promotion table (see `sdpa_attention_dtype_for_inputs`).
int32_t sdpa_attention_dtype(const MlxArray& q, const MlxArray& k, const MlxArray& v);

// Fast scaled dot product attention using MLX fast kernel
std::unique_ptr<MlxArray> fast_scaled_dot_product_attention(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray* mask  // nullable
);

// Fast SDPA with optional attention sinks: an extra per-head logit added to the softmax denominator, with no value row
// Used by: GptOss, Laguna, DeepSeekV4, FalconOcr, MiMoV2Flash, OpenAIPrivacyFilter
std::unique_ptr<MlxArray> fast_scaled_dot_product_attention_with_sinks(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray* mask,
    const MlxArray* sinks
);

// SDPA with explicit causal masking for prefill (no mask array needed)
std::unique_ptr<MlxArray> fast_scaled_dot_product_attention_causal(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale
);

std::unique_ptr<MlxArray> try_cuda_causal_row_products(
    const MlxArray& q, const MlxArray& k, const MlxArray& v, float scale);

// Upstream MLX SDPA capability helpers for Metal/NAX instrumentation.
bool sdpa_supports_fast_path(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal
);

bool sdpa_supports_nax(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal
);

// Fused QKV projection + reshape + transpose + RoPE
// Reduces FFI overhead for the projection chain
std::unique_ptr<MlxArray> fused_qkv_project_and_rope(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray* biases,     // nullable for mxfp4/nvfp4/mxfp8
    int32_t num_heads,
    int32_t head_dim,
    int32_t rope_dims,
    float rope_base,
    int32_t cache_offset,
    int32_t group_size,
    int32_t bits,
    bool apply_rope,
    rust::Str mode
);

// Fused concatenated QKV projection + split + reshape + transpose + RoPE.
// Used by: Llama3-family and Gemma2 fused attention preparation paths.
void fused_qkv_project_split_rope(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray* biases,     // nullable for mxfp4/nvfp4/mxfp8
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rope_dims,
    float rope_base,
    int32_t cache_offset,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& q_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out
);

// Fused concatenated QKV projection + split + reshape + transpose +
// RMSNorm(Q/K) + RoPE.
// `rope_scale` multiplies the position, matching mx.fast.rope's `scale`
// argument: 1.0 for an unscaled layer, 1 / factor for a `linear` rope_scaling
// block.
// Used by: Gemma3 dense attention preparation path (1 / rope_scaling.factor on
// the global-attention layers, 1.0 on the sliding ones), Qwen3 and Qwen3-MoE
// decode attention preparation paths (1.0).
void fused_qkv_project_split_norm_rope(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray* biases,     // nullable for mxfp4/nvfp4/mxfp8
    const MlxArray& q_norm_weight,
    const MlxArray& k_norm_weight,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rope_dims,
    float rope_base,
    float rope_scale,
    float rms_eps,
    int32_t cache_offset,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& q_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out
);

// Fused concatenated QKV projection + split + reshape + transpose +
// SuScaledRoPE. Mirrors mlx-lm/mlx-vlm SuScaledRoPE by scaling only the
// rotary prefix before applying custom frequency RoPE.
// Used by: Phi3/Phi3V longrope-su attention path.
void fused_qkv_project_split_su_scaled_rope(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray* biases,     // nullable for mxfp4/nvfp4/mxfp8
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rope_dims,
    const MlxArray& rope_freqs,
    float rope_input_scale,
    int32_t cache_offset,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& q_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out
);

// Experimental dense causal prefill attention path:
// qkv projection + split + rope + native causal SDPA + output projection.
// Returns output plus K/V tensors so Rust can populate the KV cache.
void fused_causal_prefill_attention(
    const MlxArray& x,
    const MlxArray& qkv_weight,
    const MlxArray& qkv_scales,
    const MlxArray* qkv_biases,
    const MlxArray& o_weight,
    const MlxArray& o_scales,
    const MlxArray* o_biases,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rope_dims,
    float rope_base,
    float scale,
    int32_t group_size,
    int32_t bits,
    rust::Str mode,
    std::unique_ptr<MlxArray>& output_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out
);

// Compiled operations (with kernel fusion).
// Compiled full MoE expert forward
// Compiles: silu(gate_proj(x)) * up_proj(x), then down_proj
// Note: compiled path only supports affine mode; non-affine modes fall back to non-compiled
std::unique_ptr<MlxArray> compiled_moe_expert_forward(
    const MlxArray& x,
    const MlxArray& gate_proj,
    const MlxArray& gate_scales,
    const MlxArray* gate_biases,    // nullable for mxfp4/nvfp4/mxfp8
    const MlxArray& up_proj,
    const MlxArray& up_scales,
    const MlxArray* up_biases,      // nullable for mxfp4/nvfp4/mxfp8
    const MlxArray& down_proj,
    const MlxArray& down_scales,
    const MlxArray* down_biases,    // nullable for mxfp4/nvfp4/mxfp8
    int32_t group_size,
    int32_t bits,
    rust::Str mode
);

// Memory and stream management.
void clear_memory_cache();
void try_clear_memory_cache();

// Async evaluation
void async_eval(const MlxArray& arr);
// Fallible counterpart of `async_eval`; declared `-> Result<()>` in the bridge
// so cxx catches any thrown MLX exception at the FFI boundary instead of
// aborting. Body is identical to `async_eval`.
void try_async_eval(const MlxArray& arr);
void async_eval_all(rust::Slice<const MlxArray* const> arrays);
void try_async_eval_all(rust::Slice<const MlxArray* const> arrays);
void detach_all(rust::Slice<const MlxArray* const> arrays);

// Synchronize stream
void synchronize_default();
// Same body, declared `-> Result<()>` in the bridge so cxx converts a thrown MLX
// exception (an earlier command buffer failed) into a Rust `Err`.
void try_synchronize_default();

// Set the calling thread's default device for subsequent operations
void set_default_device(bool gpu);

// Set the default device of every thread that has not set its own
void set_process_default_device(bool gpu);

// Memory limits
size_t set_wired_limit(size_t limit);
size_t get_wired_limit();

// MLX runtime memory accounting (issue #55).
//
// These wrap `mlx::core::get_active_memory()` / `get_peak_memory()` /
// `get_cache_memory()` / `set_memory_limit()` / `get_memory_limit()` /
// `set_cache_limit()` / `reset_peak_memory()` from `mlx/memory.h`. The
// numbers are populated by whichever allocator is active (Metal, CUDA, or
// the no-gpu common allocator) — see the per-backend implementations in
// `mlx/backend/<metal|cuda|no_gpu>/allocator.cpp`. On the no-gpu CPU
// allocator `get_cache_memory()` / `set_cache_limit()` are inert no-ops
// and return 0 by design; this matches MLX upstream semantics and lets
// the same Rust wrapper compile and run on Linux without panicking.
size_t get_active_memory();
size_t get_peak_memory();
size_t get_cache_memory();
size_t set_memory_limit(size_t limit);
size_t get_memory_limit();
size_t set_cache_limit(size_t limit);
void reset_peak_memory();

// GPU memory info (works across Metal and CUDA backends)
size_t gpu_max_memory_size();

// Create new stream on GPU
std::unique_ptr<MlxStream> new_gpu_stream();

// Optimized generation functions.
// Extract last token logits: logits[:, -1, :] -> [batch, vocab]
// Optimized for sampling during generation
std::unique_ptr<MlxArray> slice_last_logits(const MlxArray& logits);

// Slice on the last dimension only: a[..., start:end]
// Useful for fused QKV/gate_up projections
std::unique_ptr<MlxArray> slice_last_dim(const MlxArray& a, int32_t start, int32_t end);

// Argmax on last axis for greedy sampling
std::unique_ptr<MlxArray> argmax_last_axis(const MlxArray& a);

// Reshape token for next forward pass: [] or [batch] -> [batch, 1]
std::unique_ptr<MlxArray> reshape_token_for_forward(const MlxArray& token);

// Async eval two arrays at once (for lookahead pipelining)
void async_eval_pair(const MlxArray& a, const MlxArray& b);

// Export a pair of unevaluated arrays as a DOT graph for profiling.
void export_to_dot_pair(rust::Str path, const MlxArray& a, const MlxArray& b);

// Count AsType (dtype-conversion) nodes in the unevaluated graph for a pair.
uint64_t count_astype_nodes_pair(const MlxArray& a, const MlxArray& b);

// Human-readable AsType breakdown (counts + per src->dst dtype pair) for a pair.
rust::String astype_breakdown_pair(const MlxArray& a, const MlxArray& b);

// Sorted flags of every GatherMM / GatherQMM node below `out`, three bytes per
// node in depth-first discovery order: quantized, left_sorted, right_sorted.
rust::Vec<uint8_t> gather_sorted_flags_raw(const MlxArray& out);

// Set default stream for subsequent operations
void set_default_stream(const MlxStream& stream);

// Check whether the current default device is GPU. Renamed from
// `is_gpu_available` (issue #1421): the old name read as a hardware query, but
// the answer flips to false the moment any caller runs
// `set_default_device(false)`, on a machine that has a GPU.
bool default_device_is_gpu();

// GPU index of the current thread's default device, or -1 when the default is
// CPU. This reads MLX's device value only; it does not query CUDA attributes.
int32_t default_gpu_device_index();

// True when the active MLX backend exposes at least one usable GPU: the
// unclamped `device_count(Device::gpu) > 0` (compare `gpu_device_count`, which
// clamps to >= 1). False on a CPU-only build and on a CUDA build without a
// driver; true on Metal and on a CUDA build with a device. Independent of the
// default device; never moves it or creates a stream. Issue #1421.
bool gpu_backend_available();

// True when the resolved GPU backend has mlxcel's fused kernel ports, that is
// Metal or CUDA (issue #1803). Narrower than `gpu_backend_available`, which
// only says a GPU exists.
bool custom_kernels_available();

// The resolved GPU backend as a small integer, matching
// `mlxcel::GpuKernelBackend`: 0 none, 1 Metal, 2 CUDA, 3 ROCm (issue #1803).
// `custom_kernels_available()` collapses this to "has fused kernel ports";
// callers that need to know *which* backend, such as vendor reporting and the
// compute-capability probe, read the kind instead of inferring it from which
// `device_info()` keys happen to be present.
int32_t gpu_backend_kind();

// Wavefront-width hold on ROCm ports (lablup/mlxcel#2147); see
// `src/lib/mlxcelverse/kernels/gpu_backend.h`. `rocm_port_allowed` is the pure rule
// `port_for` applies, `rocm_device_warp_size` the hardware width of the
// current HIP device (0 off ROCm or when the query fails, never the
// `MLX_ROCM_FORCE_WARP_SIZE` override), and
// `set_rocm_port_warp_size_for_tests` the test-only seam that replaces the
// width `port_for` sees (0 restores the hardware value).
bool rocm_port_allowed(bool any_wave_size, int32_t warp_size);
int32_t rocm_device_warp_size();

// Counters of the ROCm QuantizedMatmul dequantized-weight cache
// (lablup/mlxcel#2151), as `mlx::core::rocm::dequant_cache_stats()` returns
// them: hits, misses, inserts, evictions, bypasses, entries, bytes, in that
// order. Seven zeros off ROCm.
rust::Vec<uint64_t> rocm_dequant_cache_stats();

// Counters of the Windows ROCm host shadows (lablup/mlxcel#2643), as
// `mlx::core::rocm::host_shadow_stats()` returns them: pinned bytes the live
// shadows hold, device-to-host copies into a shadow, host-to-device flushes
// of a dirty shadow, in that order. Three zeros off ROCm; on Linux ROCm only
// stream-ordered pool buffers are counted.
rust::Vec<uint64_t> rocm_host_shadow_stats();

// Counters of the hipBLASLt matmul handles (lablup/mlxcel#4117), as
// `mlx::core::rocm::hipblaslt_handle_stats()` returns them: handles created,
// handles destroyed, stream seats assigned, creates that failed, GEMMs whose
// hipblasLtMatmul failed, seats per handle, in that order. Six zeros off
// ROCm.
rust::Vec<uint64_t> rocm_hipblaslt_handle_stats();

// `mlx::core::rocm::hipblaslt_cache_stats()` (lablup/mlxcel#4481): algorithm
// selections, entries, evictions and limit, then the calling thread's pipeline
// entries, all pipeline evictions and the per-thread limit. Seven zeros off
// ROCm.
rust::Vec<uint64_t> rocm_hipblaslt_cache_stats();

// Test-only (lablup/mlxcel#4481):
// `mlx::core::rocm::hipblaslt_guarded_gemm_for_test()`. Throws off ROCm.
rust::Vec<uint16_t> rocm_hipblaslt_guarded_gemm_for_test(
    int32_t m,
    int32_t n,
    int32_t k,
    bool bf16,
    rust::Slice<const uint16_t> a,
    rust::Slice<const uint16_t> b,
    size_t guard,
    bool at_start);

// Counters of the ROCm command encoders (lablup/mlxcel#4256), as
// `mlx::core::rocm::encoder_stats()` returns them: created, destroyed,
// reused, idle, in that order. Four zeros off ROCm.
rust::Vec<uint64_t> rocm_encoder_stats();

// Test-only (lablup/mlxcel#4117): `mlx::core::clear_streams()`, which on ROCm
// destroys every CommandEncoder and so releases each stream's hipBLASLt seat.
// Later ops on any stream get a new encoder.
void clear_streams_for_test();

// Test-only (lablup/mlxcel#2643): element `index` of an evaluated,
// row-contiguous float32 array through the bridge's read-only host path (the
// one `item_*` and the byte readers use), and a write of one element through
// `array::data<T>()`, the mutable path every CPU writer in MLX takes. Both
// throw for another dtype, a non-contiguous array or an index past the end.
float host_read_f32_for_test(const MlxArray& arr, size_t index);
void host_write_f32_for_test(const MlxArray& arr, size_t index, float value);

void set_rocm_port_warp_size_for_tests(int32_t warp_size);

// Test-only (lablup/mlxcel#1804): a lazy array whose evaluation fails on the
// GPU in a chosen way, built through the same custom-kernel path the fused
// ports use, so a test can check that a ROCm failure reaches Rust as an `Err`
// from `try_eval` rather than a hang or an unwritten buffer. No production
// path calls it. `kind` 0 launches a kernel with a 2048-thread block, which
// HIP rejects synchronously and the device survives; `kind` 1 launches a
// kernel that writes far outside its buffer, an asynchronous queue fault after
// which the HIP device context is unusable for the rest of the process. Throws
// on backends other than ROCm.
std::unique_ptr<MlxArray> rocm_fault_probe_array(int32_t kind);

// Test-only (lablup/mlxcel#2149): launches one `fast::hip_kernel` under a fixed
// name with no template args and returns an array of `input.size() + 1`
// elements, f16 when `f16_output` and f32 otherwise: element 0 is
// `inp_shape[0]` (-1 for a 0-d input, which has no `inp_shape` parameter) and
// element `1 + i` is `(float)input[i]`. Calls that differ only in the input's
// dtype, the output's dtype or the input's 0-d-ness must not share a compiled
// module; with a name-keyed JIT cache they did. Takes a float32, float16 or
// bfloat16 input that is 0-d or 1-d with 1 to 1024 elements. Throws on
// backends other than ROCm.
std::unique_ptr<MlxArray> rocm_jit_key_probe(const MlxArray& input, bool f16_output);

// Test-only (lablup/mlxcel#2183): launches one `fast::hip_kernel` named
// `mlxcel_jit_race_probe_v<variant>` in one block of `input.size()` threads and
// returns a float32 array of that size whose element `i` is
// `input[i] * 2 + 1`. The first launch of a variant in a process compiles and
// inserts a JIT module, later launches find it, so threads launching the same
// or different variants at once exercise the JIT module cache's locking.
// Takes a 1-d float32 input of 1 to 1024 elements and a non-negative variant.
// Throws on backends other than ROCm.
std::unique_ptr<MlxArray> rocm_jit_race_probe_array(const MlxArray& input, int32_t variant);

// True when this backend has a BitLinear kernel port: Metal, CUDA or ROCm
// (issues #1803, #1862). Read from the kernel's port table, so on a wave64
// ROCm device, where that port is held back (#2147), it is false.
bool bitlinear_kernel_available();

// Fused decode-MoE port predicates (lablup/mlxcel#2065), read from the
// kernels' own `KernelPorts` tables through `has_kernel_port`: the gate-up and
// down pair that `fused_moe_expert_kernel` and `fused_moe_geglu_kernel`
// launch, and the down kernel alone, which Nemotron-H's `fused_moe_forward`
// reuses. Metal, CUDA and ROCm.
bool fused_moe_kernels_available();
bool moe_down_kernel_available();
// Both kernels of `fused_moe_forward`'s opt-in `MLXCEL_FUSED_MOE_RELU2` branch:
// the fc1 squared-ReLU kernel and the down kernel. Metal and ROCm
// (lablup/mlxcel#2069), on the GPU stream only.
bool fused_moe_relu2_kernels_available();

// Whether `quantized_matmul(x, weight, scales, biases)` with a transposed
// affine weight runs the same dense GEMM that `dequantize` + `matmul` runs, so
// the two return the same bytes (lablup/mlxcel#2081). On ROCm this reads the
// QuantizedMatmul route (the fused WMMA kernel, the fp8 path and qmv differ;
// dequantize + hipBLASLt matches), and x with a batch axis above 1 answers
// false. Every other backend, and a ROCm build running on the CPU, answers
// true: their eligibility rule is the output-tile count on the Rust side.
bool quantized_matmul_matches_dense_gemm(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray* biases,
    int32_t group_size,
    int32_t bits
);

// Fused sampling: top-k + top-p + min-p on the untempered distribution, then
// one temperature scaling, then the categorical draw, in a single function
// call to minimize FFI round-trips (chain order per issue #1379).
// Input: 2D logits [batch, vocab] (already sliced, penalties already applied)
// Returns sampled token
std::unique_ptr<MlxArray> fused_sample(
    const MlxArray& logits,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p
);

// `fused_sample` with the in-chain XTC filter active (issue #1379): XTC runs
// after min-p, on the softmax of the filtered row, gated on
// `xtc_gate < xtc_probability` where `xtc_gate` is a lazy `[1]` f32 uniform
// draw the Rust caller made (one per sampling step, so `fused_sample_xtc` and
// `fused_sample_probs_xtc` can share it). `xtc_special_tokens` are token ids
// XTC never removes. XTC-active configurations always take the stock chain.
std::unique_ptr<MlxArray> fused_sample_xtc(
    const MlxArray& logits,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    float xtc_threshold,
    float xtc_probability,
    rust::Slice<const int32_t> xtc_special_tokens,
    const MlxArray& xtc_gate
);

// Pre-#900 reference sampler: identical to `fused_sample` except that the
// no-filter stochastic path always uses `random::categorical` instead of the
// Gumbel-max kernel. Kept for the A/B microbenchmark and the parity tests.
std::unique_ptr<MlxArray> fused_sample_categorical(
    const MlxArray& logits,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p
);

// The exact categorical distribution `fused_sample` draws from (#902), as a
// float32 [batch, vocab] row-normalized probability tensor. Shares the filter
// chain with `fused_sample` so support and masses cannot drift: the filters
// are evaluated on the untempered row and the returned distribution is
// `softmax(x_filtered / T)` (issue #1379). A greedy configuration
// (temperature == 0 or top_k == 1) returns the one-hot argmax indicator.
std::unique_ptr<MlxArray> fused_sample_probs(
    const MlxArray& logits,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p
);

// `fused_sample_probs` for an XTC-active configuration: the distribution
// `fused_sample_xtc` draws from when handed the same `xtc_gate` array.
std::unique_ptr<MlxArray> fused_sample_probs_xtc(
    const MlxArray& logits,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    float xtc_threshold,
    float xtc_probability,
    rust::Slice<const int32_t> xtc_special_tokens,
    const MlxArray& xtc_gate
);

// Softmax-free Gumbel-max categorical sampling (#900), called directly.
// `logits` is 2D [batch, vocab]; returns [batch] uint32 token ids.
std::unique_ptr<MlxArray> gumbel_max_sample(
    const MlxArray& logits,
    float temperature
);

// True when `fused_sample`'s no-filter path takes the Gumbel-max kernel:
// backend support plus a non-falsy `MLXCEL_SAMPLING_GUMBEL`.
bool sampling_gumbel_available();
bool sampling_gumbel_backend_supported();

// Threadgroups the Gumbel-max kernel puts on one row for this launch shape.
// Exposed so tests can pin that the sampled id does not depend on it.
int32_t gumbel_sample_num_splits(int32_t batch, int32_t vocab);

// Dual-pivot rejection sampling for top-k / top-p / min-p (#901), forced.
// Bypasses the `MLXCEL_SAMPLING_REJECTION` gate and takes an explicit round cap
// so a test can drive the cap-overflow fallback. Falls back to the
// `argpartition` chain exactly as the production path does when a row fails to
// converge, and counts the event.
std::unique_ptr<MlxArray> fused_sample_rejection(
    const MlxArray& logits,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    int32_t max_rounds
);

// The production rejection launch with an explicit round cap, landed and
// checked in place. Shares `count_and_report_overflow` with the deferred drain,
// so a test can pin the overflow counting rule and its report without depending
// on the best-effort ring that delivers flags in production.
std::unique_ptr<MlxArray> fused_sample_rejection_deferred(
    const MlxArray& logits,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    int32_t max_rounds
);

// Raw rejection kernel outputs, stacked as `[3, batch]` uint32:
// row 0 sampled ids, row 1 the per-row converged flag, row 2 rounds consumed.
// No host readback and no fallback, so a test can observe the kernel's own
// verdict rather than the caller's reaction to it.
std::unique_ptr<MlxArray> sampling_rejection_probe(
    const MlxArray& logits,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    int32_t max_rounds
);

// True when `fused_sample`'s filtered path takes the rejection kernel: backend
// support plus a non-falsy `MLXCEL_SAMPLING_REJECTION`.
bool sampling_rejection_available();
bool sampling_rejection_backend_supported();

// Pure routing policy: would this configuration go to the rejection kernel,
// ignoring backend support and the env switch? The kernel replaces a sort, so
// it is routed only where the stock chain sorts (top-p active), and the
// top-k + top-p combination is capped at the vocabulary where it measured a
// win. See the measurement table above the definition.
bool sampling_rejection_routes(
    int32_t vocab,
    int32_t top_k,
    float top_p,
    float min_p
);

// The vocabulary ceiling `sampling_rejection_routes` applies to top-k and
// top-p together on this build (`REJECTION_JOINT_VOCAB_MAX`, #2157).
int32_t sampling_rejection_joint_vocab_max();

// Threads per threadgroup the rejection kernel launches with.
int32_t sampling_rejection_threadgroup_size();

// Rejection rounds the production path allows before falling back.
int32_t sampling_rejection_max_rounds();

// Rows that exhausted the rejection round cap, cumulative.
uint64_t sampling_rejection_cap_overflow_rows();

// Launches in which at least one row exhausted the cap.
uint64_t sampling_rejection_cap_overflow_launches();

// Bitmask of sampling dispatch outcome kinds recorded but not yet drained.
uint32_t sampling_dispatch_pending_kinds();

// Pop one pending dispatch outcome description, or "" when none is pending.
rust::String sampling_dispatch_drain_report();

// Every dispatch outcome description recorded since the last reset,
// newline-joined. Non-destructive, unlike the drain above.
rust::String sampling_dispatch_recorded_report();

// Inspect every deferred rejection launch that has landed, now. Non-blocking:
// a launch still in flight is left for later. For tests.
void sampling_dispatch_drain_pending();

// Clear every recorded dispatch outcome and both cap-overflow counters.
void sampling_dispatch_reset();

// Test-only. Stash a launch into slot 0 of the pending-verification ring
// whose event is valid, signalled, and carries an error, the shape a failed
// command buffer produces at MLX 81ba1c6a (ml-explore/mlx#3742).
void sampling_dispatch_stash_failed_launch_for_test();

// Test-only. True while the error the stash above attached has not been
// consumed.
bool sampling_dispatch_stashed_test_error_is_valid();

// Test-only. True once slot 0 no longer holds a stashed launch.
bool sampling_dispatch_stashed_test_slot_is_empty();

// SSM (State Space Model) primitives for Mamba/Jamba/Nemotron-H.
// Cumulative sum along axis
std::unique_ptr<MlxArray> cumsum(const MlxArray& a, int32_t axis, bool reverse, bool inclusive);

// Lower triangular matrix (keeps elements on and below k-th diagonal)
std::unique_ptr<MlxArray> tril(const MlxArray& a, int32_t k);

// Upper triangular matrix (keeps elements on and above k-th diagonal)
std::unique_ptr<MlxArray> triu(const MlxArray& a, int32_t k);

// Clip values to range [a_min, a_max]
std::unique_ptr<MlxArray> clip(const MlxArray& a, const MlxArray& a_min, const MlxArray& a_max);

// log(1 + x) - numerically stable for small x, used for softplus
std::unique_ptr<MlxArray> log1p(const MlxArray& a);

// Softplus activation: log(1 + exp(x))
std::unique_ptr<MlxArray> softplus(const MlxArray& a);

// 1D convolution with groups support (for depthwise conv when groups=channels)
std::unique_ptr<MlxArray> conv1d(
    const MlxArray& input,
    const MlxArray& weight,
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    int32_t groups
);
// Fallible counterpart of `conv1d`; declared `-> Result` in the bridge so cxx
// catches MLX's eager shape-mismatch exception (and any other throw) and
// surfaces it as a Rust `Err` instead of aborting.
std::unique_ptr<MlxArray> try_conv1d(
    const MlxArray& input,
    const MlxArray& weight,
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    int32_t groups
);

// Swap axes (convenient for SSM attention)
std::unique_ptr<MlxArray> swap_axes(const MlxArray& a, int32_t axis1, int32_t axis2);

// Core ops additions.
// Array creation
std::unique_ptr<MlxArray> identity(int32_t n, int32_t dtype);
std::unique_ptr<MlxArray> tri(int32_t n, int32_t m, int32_t k, int32_t dtype);

// Shape manipulation
std::unique_ptr<MlxArray> unflatten(const MlxArray& a, int32_t axis, rust::Slice<const int32_t> shape);
std::unique_ptr<MlxArray> as_strided(const MlxArray& a, rust::Slice<const int32_t> shape, rust::Slice<const int64_t> strides, size_t offset);
std::unique_ptr<MlxArray> contiguous(const MlxArray& a, bool allow_col_major);
std::unique_ptr<MlxArray> broadcast_arrays_get(rust::Slice<const MlxArray* const> arrays, size_t index);
size_t broadcast_arrays_count(rust::Slice<const MlxArray* const> arrays);

// Arithmetic
std::unique_ptr<MlxArray> floor_divide(const MlxArray& a, const MlxArray& b);

// Comparison & Boolean
std::unique_ptr<MlxArray> array_equal(const MlxArray& a, const MlxArray& b, bool equal_nan);
std::unique_ptr<MlxArray> allclose(const MlxArray& a, const MlxArray& b, double rtol, double atol);
std::unique_ptr<MlxArray> isclose(const MlxArray& a, const MlxArray& b, double rtol, double atol);

// Reductions
std::unique_ptr<MlxArray> median_all(const MlxArray& a);
std::unique_ptr<MlxArray> median_axis(const MlxArray& a, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> logcumsumexp(const MlxArray& a, int32_t axis, bool reverse, bool inclusive);

// Bitwise
std::unique_ptr<MlxArray> bitwise_invert(const MlxArray& a);

// Complex number ops
std::unique_ptr<MlxArray> real_part(const MlxArray& a);
std::unique_ptr<MlxArray> imag_part(const MlxArray& a);
std::unique_ptr<MlxArray> conjugate(const MlxArray& a);

// View/reinterpret
std::unique_ptr<MlxArray> view(const MlxArray& a, int32_t dtype);

// Kronecker product
std::unique_ptr<MlxArray> kron(const MlxArray& a, const MlxArray& b);

// Matrix operations
std::unique_ptr<MlxArray> addmm(const MlxArray& c, const MlxArray& a, const MlxArray& b, float alpha, float beta);
std::unique_ptr<MlxArray> block_masked_mm(
    const MlxArray& a,
    const MlxArray& b,
    int32_t block_size,
    const MlxArray* mask_out,   // nullable
    const MlxArray* mask_lhs,   // nullable
    const MlxArray* mask_rhs    // nullable
);
std::unique_ptr<MlxArray> segmented_mm(const MlxArray& a, const MlxArray& b, const MlxArray& segments);

// Hadamard
std::unique_ptr<MlxArray> hadamard_transform(const MlxArray& a);
std::unique_ptr<MlxArray> hadamard_transform_scaled(const MlxArray& a, float scale);

// Number of elements
std::unique_ptr<MlxArray> number_of_elements(const MlxArray& a, rust::Slice<const int32_t> axes, bool inverted, int32_t dtype);

// Convolution additions.
std::unique_ptr<MlxArray> conv3d(
    const MlxArray& input,
    const MlxArray& weight,
    int32_t stride_d, int32_t stride_h, int32_t stride_w,
    int32_t padding_d, int32_t padding_h, int32_t padding_w,
    int32_t dilation_d, int32_t dilation_h, int32_t dilation_w,
    int32_t groups
);

std::unique_ptr<MlxArray> conv_transpose1d(
    const MlxArray& input,
    const MlxArray& weight,
    int32_t stride,
    int32_t padding,
    int32_t dilation,
    int32_t output_padding,
    int32_t groups
);

std::unique_ptr<MlxArray> conv_transpose2d(
    const MlxArray& input,
    const MlxArray& weight,
    int32_t stride_h, int32_t stride_w,
    int32_t padding_h, int32_t padding_w,
    int32_t dilation_h, int32_t dilation_w,
    int32_t output_padding_h, int32_t output_padding_w,
    int32_t groups
);

std::unique_ptr<MlxArray> conv_transpose3d(
    const MlxArray& input,
    const MlxArray& weight,
    int32_t stride_d, int32_t stride_h, int32_t stride_w,
    int32_t padding_d, int32_t padding_h, int32_t padding_w,
    int32_t dilation_d, int32_t dilation_h, int32_t dilation_w,
    int32_t output_padding_d, int32_t output_padding_h, int32_t output_padding_w,
    int32_t groups
);

// Einsum.
std::unique_ptr<MlxArray> einsum(rust::Str subscripts, rust::Slice<const MlxArray* const> operands);

// Linear algebra (mlx/linalg.h).
std::unique_ptr<MlxArray> linalg_norm(const MlxArray& a, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> linalg_norm_ord(const MlxArray& a, double ord, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> linalg_norm_str(const MlxArray& a, rust::Str ord, int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> linalg_qr_q(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_qr_r(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_svd_u(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_svd_s(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_svd_vt(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_inv(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_pinv(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_cholesky(const MlxArray& a, bool upper);
std::unique_ptr<MlxArray> linalg_solve(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> linalg_solve_triangular(const MlxArray& a, const MlxArray& b, bool upper);
std::unique_ptr<MlxArray> linalg_lu_p(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_lu_l(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_lu_u(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_lu_factor_lu(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_lu_factor_pivots(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_eig_values(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_eig_vectors(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_eigvals(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_eigh_values(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_eigh_vectors(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_eigvalsh(const MlxArray& a);
std::unique_ptr<MlxArray> linalg_cross(const MlxArray& a, const MlxArray& b, int32_t axis);
std::unique_ptr<MlxArray> linalg_tri_inv(const MlxArray& a, bool upper);
std::unique_ptr<MlxArray> linalg_cholesky_inv(const MlxArray& a, bool upper);

// FFT (mlx/fft.h).
std::unique_ptr<MlxArray> fft(const MlxArray& a, int32_t n, int32_t axis);
std::unique_ptr<MlxArray> ifft(const MlxArray& a, int32_t n, int32_t axis);
std::unique_ptr<MlxArray> rfft(const MlxArray& a, int32_t n, int32_t axis);
std::unique_ptr<MlxArray> irfft(const MlxArray& a, int32_t n, int32_t axis);
std::unique_ptr<MlxArray> fft2(const MlxArray& a, rust::Slice<const int32_t> n, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> ifft2(const MlxArray& a, rust::Slice<const int32_t> n, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> rfft2(const MlxArray& a, rust::Slice<const int32_t> n, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> irfft2(const MlxArray& a, rust::Slice<const int32_t> n, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> fftn_axes(const MlxArray& a, rust::Slice<const int32_t> n, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> ifftn_axes(const MlxArray& a, rust::Slice<const int32_t> n, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> rfftn_axes(const MlxArray& a, rust::Slice<const int32_t> n, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> irfftn_axes(const MlxArray& a, rust::Slice<const int32_t> n, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> fftshift(const MlxArray& a, rust::Slice<const int32_t> axes);
std::unique_ptr<MlxArray> ifftshift(const MlxArray& a, rust::Slice<const int32_t> axes);

// Random (mlx/random.h).
std::unique_ptr<MlxArray> random_key(uint64_t seed);
std::unique_ptr<MlxArray> random_split_key(const MlxArray& key, int32_t num);
std::unique_ptr<MlxArray> random_uniform(float low, float high, rust::Slice<const int32_t> shape, int32_t dtype, const MlxArray* key);
std::unique_ptr<MlxArray> random_normal(rust::Slice<const int32_t> shape, int32_t dtype, const MlxArray* key);
std::unique_ptr<MlxArray> random_bernoulli_p(float p, rust::Slice<const int32_t> shape, const MlxArray* key);
std::unique_ptr<MlxArray> random_randint(int32_t low, int32_t high, rust::Slice<const int32_t> shape, int32_t dtype, const MlxArray* key);
std::unique_ptr<MlxArray> random_truncated_normal(float lower, float upper, rust::Slice<const int32_t> shape, int32_t dtype, const MlxArray* key);
std::unique_ptr<MlxArray> random_gumbel(rust::Slice<const int32_t> shape, int32_t dtype, const MlxArray* key);
std::unique_ptr<MlxArray> random_bits(rust::Slice<const int32_t> shape, int32_t width, const MlxArray* key);
std::unique_ptr<MlxArray> random_bits_row_keys(const MlxArray& keys, int32_t cols);
std::unique_ptr<MlxArray> random_laplace(rust::Slice<const int32_t> shape, int32_t dtype, const MlxArray* key);
std::unique_ptr<MlxArray> random_permutation(int32_t x, const MlxArray* key);
std::unique_ptr<MlxArray> random_permutation_array(const MlxArray& a, int32_t axis, const MlxArray* key);
std::unique_ptr<MlxArray> random_multivariate_normal(
    const MlxArray& mean,
    const MlxArray& cov,
    rust::Slice<const int32_t> shape,
    int32_t dtype,
    const MlxArray* key
);

// Quantization additions.
std::unique_ptr<MlxQuantizedWeights> quantize_weights(const MlxArray& w, int32_t group_size, int32_t bits);
std::unique_ptr<MlxQuantizedWeights> quantize_weights_with_mode(const MlxArray& w, int32_t group_size, int32_t bits, rust::Str mode);
std::unique_ptr<MlxQuantizedWeights> quantize_weights_with_global_scale(const MlxArray& w, int32_t group_size, int32_t bits, rust::Str mode, const MlxArray& global_scale);
std::unique_ptr<MlxArray> quantized_weights_w(const MlxQuantizedWeights& weights);
std::unique_ptr<MlxArray> quantized_weights_scales(const MlxQuantizedWeights& weights);
bool quantized_weights_has_biases(const MlxQuantizedWeights& weights);
std::unique_ptr<MlxArray> quantized_weights_biases(const MlxQuantizedWeights& weights);
std::unique_ptr<MlxArray> quantize_weights_w(const MlxArray& w, int32_t group_size, int32_t bits);
std::unique_ptr<MlxArray> quantize_weights_scales(const MlxArray& w, int32_t group_size, int32_t bits);
std::unique_ptr<MlxArray> quantize_weights_biases(const MlxArray& w, int32_t group_size, int32_t bits);

// SSM (Mamba2) fused Metal kernel for single-token decode.
// Replaces ~55 individual ops with a single Metal kernel call.
// Used by: NemotronH, NemotronNAS, Mamba2
// Returns (output, next_state) packed as a pair via output pointers.
// output: [batch, 1, num_heads, head_dim]
// next_state: same shape as state_in
void ssm_update_kernel(
    const MlxArray& hidden_states,   // [batch, 1, num_heads, head_dim]
    const MlxArray& A_log,           // [num_heads]
    const MlxArray& B,               // [batch, 1, n_groups, state_dim]
    const MlxArray& C,               // [batch, 1, n_groups, state_dim]
    const MlxArray& D,               // [num_heads]
    const MlxArray& dt,              // [batch, 1, num_heads]
    const MlxArray& dt_bias,         // [num_heads]
    const MlxArray& state_in,        // [batch, n_groups, n_heads/n_groups, head_dim, state_dim]
    float time_step_min,
    float time_step_max,
    std::unique_ptr<MlxArray>& output,
    std::unique_ptr<MlxArray>& next_state
);

// Fused MoE expert kernel for single-token decode (power-of-2 bits, affine).
std::unique_ptr<MlxArray> fused_moe_expert_kernel(
    const MlxArray& x,            // [Din] activation
    const MlxArray& indices,      // [K] selected expert ids
    const MlxArray& gate_w, const MlxArray& gate_s, const MlxArray& gate_b,
    const MlxArray& up_w,   const MlxArray& up_s,   const MlxArray& up_b,
    const MlxArray& down_w, const MlxArray& down_s, const MlxArray& down_b,
    const MlxArray& scores,       // [K] combine weights
    int32_t din, int32_t dff, int32_t k,
    int32_t gu_bits, int32_t d_bits, int32_t group_size
);

// Same as fused_moe_expert_kernel but with GeGLU (gelu tanh approx) instead of
// SwiGLU for the gate/up activation (gemma4 experts).
std::unique_ptr<MlxArray> fused_moe_geglu_kernel(
    const MlxArray& x,
    const MlxArray& indices,
    const MlxArray& gate_w, const MlxArray& gate_s, const MlxArray& gate_b,
    const MlxArray& up_w,   const MlxArray& up_s,   const MlxArray& up_b,
    const MlxArray& down_w, const MlxArray& down_s, const MlxArray& down_b,
    const MlxArray& scores,
    int32_t din, int32_t dff, int32_t k,
    int32_t gu_bits, int32_t d_bits, int32_t group_size
);

// Fused xIELU activation (Apertus). Collapses the ~11 elementwise ops in
// apertus_xielu into one launch over the MLP intermediate buffer. Falls back to
// an equivalent elementwise graph on a backend with no port in `xielu_ports()`
// (CUDA, CPU); `fused_xielu_kernel_available` answers which (Metal, ROCm since
// lablup/mlxcel#2069, and false off the GPU stream under MLXCEL_DEVICE=cpu).
bool fused_xielu_kernel_available();
std::unique_ptr<MlxArray> fused_xielu(
    const MlxArray& x,
    float alpha_p,
    float alpha_n,
    float beta,
    float eps
);

// BitLinear ternary matmul (BitNet b1.58): multiply on 2-bit-packed ternary
// weights [out_features/4, in_features] uint8 scaled by weight_scale[0].
std::unique_ptr<MlxArray> bitlinear_matmul(
    const MlxArray& x,
    const MlxArray& packed_weights,
    const MlxArray& weight_scale,
    int32_t in_features,
    int32_t out_features,
    bool invert_weight_scales
);

// Affine 1-bit quantized matmul `x @ dequant(W)^T` (issue #1370). Runs the
// fused Metal qmv / qmm kernels, or the dequantize graph when
// `force_fallback` is set, `MLXCEL_ONE_BIT_KERNEL=0`, or the backend has no
// port. Throws on an inconsistent packed triple.
std::unique_ptr<MlxArray> one_bit_quantized_matmul(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray& biases,
    int32_t group_size,
    bool force_fallback
);

// Dense `[..., N, K]` weight of an affine 1-bit packed triple, in the dtype of
// `scales`.
std::unique_ptr<MlxArray> one_bit_dequantize(
    const MlxArray& weight,
    const MlxArray& scales,
    const MlxArray& biases,
    int32_t group_size
);

// True when this backend has a fused 1-bit kernel port (Metal today).
bool one_bit_kernel_available();

// Fused MoE forward: gate + switch_mlp + score weighting + optional shared expert
// Combines ~25 FFI calls into a single C++ function
// Used by: NemotronH, NemotronNAS
std::unique_ptr<MlxArray> fused_moe_forward(
    const MlxArray& x,                  // [tokens, hidden]
    const MlxArray& gate_weight,         // [num_experts, hidden]
    const MlxArray& correction_bias,     // [num_experts]
    const MlxArray& fc1_weight,          // [num_experts, intermediate, packed_hidden]
    const MlxArray& fc1_scales,
    const MlxArray& fc1_biases,
    const MlxArray& fc2_weight,          // [num_experts, hidden, packed_intermediate]
    const MlxArray& fc2_scales,
    const MlxArray& fc2_biases,
    const MlxArray* shared_up_weight,    // nullable: [intermediate, hidden]
    const MlxArray* shared_up_scales,
    const MlxArray* shared_up_biases,
    const MlxArray* shared_down_weight,  // nullable: [hidden, intermediate]
    const MlxArray* shared_down_scales,
    const MlxArray* shared_down_biases,
    int32_t top_k,
    float scaling_factor,
    bool norm_topk_prob,
    int32_t group_size,
    int32_t bits
);

// Whether the fused single-token SSM update kernel can run: the GPU backend
// has a port in ssm_ports() (Metal, CUDA, ROCm), the default device is the
// GPU, and MLXCEL_SSM_KERNEL=0 (or its older alias MLXCEL_SSM_CUDA_KERNEL=0)
// is not set.
bool ssm_kernel_available();

// Mamba1 selective scan fused over the sequence (Jamba, issue #2005).
// x, delta: [batch, seq, d]; b, c: [batch, seq, n]; a: [d, n] (= -exp(A_log));
// d: [d]; state_in: [batch, d, n]. y: [batch, seq, d] in x's dtype. On Metal
// and ROCm (issue #2069) the state is carried and returned in float32. On CUDA
// (issue #1981) every intermediate is rounded to x's dtype exactly as the
// per-step graph scan rounds it, and state_out is in x's dtype.
bool mamba1_scan_kernel_available();
// Whether the available variant is the float32-state one (Metal, ROCm), the
// variant Mamba / Falcon-Mamba take; CUDA's graph-exact variant answers false,
// as does any backend off the GPU stream (MLXCEL_DEVICE=cpu).
bool mamba1_scan_float_state_kernel_available();
// Whether the fused scan can serve these inputs: the kernel is available, the
// default device is the GPU, the state width fits one warp or simdgroup
// (n <= 32), and on CUDA all six inputs share one floating dtype, or the
// inputs are f16 with a float32 a (issue #3125): the conditions under which
// the CUDA kernel is bit-identical to the graph scan it replaces.
bool mamba1_scan_kernel_accepts(
    const MlxArray& x,
    const MlxArray& delta,
    const MlxArray& b,
    const MlxArray& c,
    const MlxArray& a,
    const MlxArray& d
);
// The dtype half of the CUDA graph-exact check in mamba1_scan_kernel_accepts,
// on dtype codes, so the rule is testable on every backend.
bool mamba1_graph_exact_scan_accepts_dtypes(
    int32_t x,
    int32_t delta,
    int32_t b,
    int32_t c,
    int32_t a,
    int32_t d
);
void mamba1_selective_scan(
    const MlxArray& x,
    const MlxArray& delta,
    const MlxArray& b,
    const MlxArray& c,
    const MlxArray& a,
    const MlxArray& d,
    const MlxArray& state_in,
    std::unique_ptr<MlxArray>& y,
    std::unique_ptr<MlxArray>& state_out
);

// Compiled MoE gate: sigmoid scoring + bias + topk + normalize + scale
// Matches Python @mx.compile group_expert_select()
// Returns (topk_indices, topk_scores) via output pointers
void compiled_moe_gate(
    const MlxArray& gates,           // [tokens, num_experts] - already matmul'd
    const MlxArray& correction_bias, // [num_experts]
    int32_t top_k,
    float scaling_factor,
    bool norm_topk_prob,
    std::unique_ptr<MlxArray>& indices_out,
    std::unique_ptr<MlxArray>& scores_out
);

// Whole post-matmul Inkling MoE routing chain as one Metal kernel (issue
// #2479): sigmoid + correction bias + top-k + logsigmoid/logsumexp softmax +
// scaling, emitting the shared-expert weights pre-broadcast over the
// expert-major dense intermediate. Matches mlx-vlm inkling_moe_route.
// Declared `-> Result<()>` in the bridge so cxx catches the launcher's
// no-port refusal (issues #1885, #1801) and any thrown MLX exception at the
// FFI boundary instead of aborting.
void inkling_moe_route_kernel(
    const MlxArray& logits,        // [tokens, n_routed + n_shared]
    const MlxArray& corr,          // [n_routed] float32
    const MlxArray& wscale,        // [1] float32 = route_scale * global_scale
    int32_t n_routed,
    int32_t n_shared,
    int32_t top_k,
    int32_t intermediate,
    std::unique_ptr<MlxArray>& indices_out,  // [tokens, top_k] uint32
    std::unique_ptr<MlxArray>& weights_out,  // [tokens, top_k]
    std::unique_ptr<MlxArray>& gamma_out     // [tokens, n_shared * intermediate]
);

// Weighted routed-expert down-projection for decode as one Metal kernel
// (issue #2479): in-kernel q4/g64 row dequant with the top-k weighted expert
// sum folded in, so the [N, K, out] intermediate never exists. The caller's
// gate pins bits=4, group_size=64, affine with biases, and in_dims 2048.
// Matches mlx-vlm inkling_moe_down_combine.
// Declared `-> Result<()>` in the bridge so cxx catches the launcher's
// no-port refusal (issues #1885, #1801) and any thrown MLX exception at the
// FFI boundary instead of aborting.
void inkling_moe_down_combine_kernel(
    const MlxArray& act,           // [tokens * top_k, in_dims] contiguous
    const MlxArray& wq,            // [experts, out_dims, in_dims/8] uint32
    const MlxArray& sc,            // [experts, out_dims, groups]
    const MlxArray& bi,            // [experts, out_dims, groups]
    const MlxArray& idx,           // [tokens, top_k] uint32
    const MlxArray& wk,            // [tokens, top_k]
    int32_t top_k,
    std::unique_ptr<MlxArray>& out  // [tokens, out_dims]
);

// Selected gate/up projection for affine q4 switch experts as one Metal
// kernel: in-kernel q4/g64 dequant over both planes' packed weights, so the
// two indexed gather_qmm dispatches never run. The caller's gate pins
// bits=4, affine with biases, equal plane shapes, scales/biases in the
// activation dtype, and k_size % 512 == 0 / n_size % 8 == 0. Matches
// mlx-vlm short_block_affine4_switch_gate_up.
void moe_switch_gate_up_kernel(
    const MlxArray& x,             // [tokens, k_size] contiguous
    const MlxArray& idx,           // [tokens, top_k] uint32 contiguous
    const MlxArray& up_w,          // [experts, n_size, k_size/8] uint32
    const MlxArray& up_scales,     // [experts, n_size, groups] x dtype
    const MlxArray& up_biases,     // [experts, n_size, groups] x dtype
    const MlxArray& gate_w,        // same shape as up_w
    const MlxArray& gate_scales,
    const MlxArray& gate_biases,
    int32_t top_k,
    int32_t group_size,
    std::unique_ptr<MlxArray>& up_out,   // [tokens, top_k, n_size]
    std::unique_ptr<MlxArray>& gate_out  // [tokens, top_k, n_size]
);

// Fused Mamba2 mixer forward for single-token decode.
// Replaces ~23 FFI calls with a single C++ function call.
// Used by: NemotronH (and any other model with quantized Mamba2Mixer).
// Assumes seq_len == 1 (decode step with existing conv/SSM state).
//
// hidden_states:   [batch, 1, hidden_size]
// conv_state_in:   [batch, conv_kernel_size-1, conv_dim]
// ssm_state_in:    [batch, n_groups, num_heads/n_groups, head_dim, ssm_state_size]
//
// output:          [batch, 1, hidden_size]
// conv_state_out:  [batch, conv_kernel_size-1, conv_dim]
// ssm_state_out:   same shape as ssm_state_in
//
// Fused gated-delta single-token decode step.
// Combines: decay → kv_mem → delta → state_update → output into one call.
// Used by: Qwen3.5, Qwen3Next, KimiLinear (GatedDeltaNet T=1 decode)
void fused_gated_delta_decode_step(
    const MlxArray& q,       // [B, H, D]
    const MlxArray& k,       // [B, H, D]
    const MlxArray& v,       // [B, H, Dv]
    const MlxArray& g,       // [B, H] or [B, H, Dk]
    const MlxArray& beta,    // [B, H]
    const MlxArray& state,   // [B, H, Dv, Dk]
    int32_t q_dtype,
    std::unique_ptr<MlxArray>& output,
    std::unique_ptr<MlxArray>& new_state_out
);

// Check if GatedDeltaNet Metal kernel is available (Metal GPU only)
bool gated_delta_kernel_available();

// True when the MLX Metal backend is available at runtime (macOS Apple
// Silicon); false on CUDA-only and CPU-only builds. Mirrors the
// metal::is_available() gate used to pick the Metal vs CUDA kernel port. #626.
bool metal_is_available();

// True when the MLX CUDA backend is available at runtime; false on Metal-only
// and CPU-only builds. Backend-agnostic (`no_cuda` stub off CUDA). Used by the
// paged-attention decode gate to allow the fused native kernel on CUDA. #634.
bool cuda_is_available();

// Start/stop Metal GPU capture. Requires the process to run under
// `MTL_CAPTURE_ENABLED=1`; otherwise Metal drops the capture silently.
void metal_start_capture(rust::Str path);
void metal_stop_capture();

// GatedDeltaNet custom Metal kernel forward.
// Handles both T=1 (decode) and T>1 (prefill) in a single GPU dispatch.
// Replaces ops-based gated_delta_step with a fused Metal shader using SIMD reductions.
// Used by: Qwen3.5, Qwen3Next, KimiLinear
void metal_gated_delta_forward(
    const MlxArray& q,       // [B, T, Hk, Dk]
    const MlxArray& k,       // [B, T, Hk, Dk]
    const MlxArray& v,       // [B, T, Hv, Dv]
    const MlxArray& g,       // [B, T, Hv] or [B, T, Hv, Dk]
    const MlxArray& beta,    // [B, T, Hv]
    const MlxArray& state,   // [B, Hv, Dv, Dk]
    const MlxArray* mask,    // nullable: [B, T]
    std::unique_ptr<MlxArray>& output,      // [B, T, Hv, Dv]
    std::unique_ptr<MlxArray>& new_state    // [B, Hv, Dv, Dk]
);

std::unique_ptr<MlxArray> qwen4_mrope_apply(
    const MlxArray& x, const MlxArray& positions, const MlxArray& frequencies, const MlxArray& selector);

std::unique_ptr<MlxArray> qwen4_qsa_attention(
    const MlxArray& q, const MlxArray& k, const MlxArray& v,
    const MlxArray& blocks, const MlxArray& ends, float scale, int32_t block_size);

// Unmasked prefill. Returns true when the packed variant ran.
bool metal_gated_delta_forward_prefill(
    const MlxArray& q, const MlxArray& k, const MlxArray& v,
    const MlxArray& g, const MlxArray& beta, const MlxArray& state,
    bool preserve_precision,
    std::unique_ptr<MlxArray>& output,
    std::unique_ptr<MlxArray>& new_state
);

void metal_gated_delta_forward_precise(
    const MlxArray& q,       // [B, T, Hk, Dk]
    const MlxArray& k,       // [B, T, Hk, Dk]
    const MlxArray& v,       // [B, T, Hv, Dv]
    const MlxArray& g,       // [B, T, Hv] or [B, T, Hv, Dk]
    const MlxArray& beta,    // [B, T, Hv]
    const MlxArray& state,   // [B, Hv, Dv, Dk]
    const MlxArray* mask,    // nullable: [B, T]
    std::unique_ptr<MlxArray>& output,      // [B, T, Hv, Dv]
    std::unique_ptr<MlxArray>& new_state    // [B, Hv, Dv, Dk]
);

// Chain-parity variant for the speculative verify / rollback replay paths
// (issue #1165): rounds the recurrent state through the storage dtype after
// every in-block step so a T=K block is bit-identical to K consecutive T=1
// decode calls. Identical to metal_gated_delta_forward at T=1. Only the
// scalar-gate / no-mask shape gets the parity kernel; other shapes fall back
// to the standard kernels.
// Used by: Qwen3.5 forward_speculative + rollback replay.
void metal_gated_delta_forward_chain_parity(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& state,
    const MlxArray* mask,    // nullable: [B, T]
    std::unique_ptr<MlxArray>& output,
    std::unique_ptr<MlxArray>& new_state
);

// Quantization mode is "affine" (standard mlx-community models).
void fused_mamba2_forward(
    // Input
    const MlxArray& hidden_states,
    // in_proj weights (quantized, affine mode)
    const MlxArray& in_proj_weight,
    const MlxArray& in_proj_scales,
    const MlxArray* in_proj_biases,      // nullable for no-bias quantization
    // conv1d weights
    const MlxArray& conv_weight,
    const MlxArray* conv_bias,           // nullable
    // SSM parameters
    const MlxArray& A_log,               // [num_heads]
    const MlxArray& D,                   // [num_heads]
    const MlxArray& dt_bias,             // [num_heads]
    // Norm weight for MambaRMSNormGated
    const MlxArray& norm_weight,         // [intermediate_size]
    // out_proj weights (quantized, affine mode)
    const MlxArray& out_proj_weight,
    const MlxArray& out_proj_scales,
    const MlxArray* out_proj_biases,     // nullable for no-bias quantization
    // Cache state inputs
    const MlxArray& conv_state_in,       // [batch, conv_kernel_size-1, conv_dim]
    const MlxArray& ssm_state_in,        // [batch, n_groups, heads/groups, head_dim, state_dim]
    // Mamba2 config
    int32_t intermediate_size,
    int32_t conv_dim,
    int32_t conv_kernel_size,
    int32_t num_heads,
    int32_t head_dim,
    int32_t n_groups,
    int32_t ssm_state_size,
    float time_step_min,
    float time_step_max,
    float norm_eps,
    // Quantization config
    int32_t group_size,
    int32_t bits,
    // Outputs
    std::unique_ptr<MlxArray>& output,
    std::unique_ptr<MlxArray>& conv_state_out,
    std::unique_ptr<MlxArray>& ssm_state_out
);

// NemotronH opaque model handle for C++-side full forward decode.
// Weights are registered once, then nemotron_decode_step builds the full
// computation graph within C++ (zero Rust↔C++ round-trips during layer loop).
//
// Register: pass all weight pointers as flat arrays per block type.
// Returns an opaque handle (uint64_t) used for subsequent decode calls.
uint64_t nemotron_register_model(
    // Embedding (quantized)
    const MlxArray& embed_w, const MlxArray& embed_s, const MlxArray& embed_b,
    // Final norm + lm_head
    const MlxArray& final_norm_w,
    const MlxArray& lm_head_w, const MlxArray& lm_head_s, const MlxArray* lm_head_b,
    // Per-layer norm weights
    rust::Slice<const MlxArray* const> norm_weights,
    // Block types per layer: 0=Mamba, 1=Attention, 3=MoE
    rust::Slice<const int32_t> block_types,
    // Mamba layer weights (indexed by mamba_layer_idx, not global)
    rust::Slice<const MlxArray* const> mamba_weights,   // 13 ptrs per layer: in(w,s,b), conv(w,b), a_log, d, dt_bias, norm, out(w,s,b)
    // MoE layer weights (indexed by moe_layer_idx)
    rust::Slice<const MlxArray* const> moe_weights,     // 14 ptrs per layer: gate_w, bias, fc1(w,s,b), fc2(w,s,b), shared_up(w,s,b), shared_down(w,s,b)
    // Attention layer weights (indexed by attn_layer_idx)
    rust::Slice<const MlxArray* const> attn_weights,    // 12 ptrs per layer: q(w,s,b), k(w,s,b), v(w,s,b), o(w,s,b)
    // Config
    float norm_eps, int32_t group_size, int32_t bits,
    // Mamba config
    int32_t m_inter, int32_t m_conv_dim, int32_t m_conv_k,
    int32_t m_heads, int32_t m_head_dim, int32_t m_groups, int32_t m_state_size,
    float m_ts_min, float m_ts_max, float m_norm_eps,
    // MoE config
    int32_t moe_top_k, float moe_scale, bool moe_norm,
    // Attention config
    int32_t a_heads, int32_t a_kv_heads, int32_t a_head_dim,
    float a_rope_theta, float a_scale
);

// Single decode step using registered model handle.
// Builds full graph in C++ — one FFI call per token.
void nemotron_decode_step(
    uint64_t handle,
    const MlxArray& input_ids,
    // Mamba cache states (in): conv[num_mamba], ssm[num_mamba]
    rust::Slice<const MlxArray* const> mamba_conv_in,
    rust::Slice<const MlxArray* const> mamba_ssm_in,
    // Attention KV cache pointers (managed by Rust KVCache, just pass current state)
    rust::Slice<const MlxArray* const> attn_kv_keys,
    rust::Slice<const MlxArray* const> attn_kv_values,
    rust::Slice<const int32_t> attn_kv_offsets,
    // Outputs
    std::unique_ptr<MlxArray>& logits,
    // Updated Mamba cache states
    rust::Slice<std::unique_ptr<MlxArray>> mamba_conv_out,
    rust::Slice<std::unique_ptr<MlxArray>> mamba_ssm_out
);

// Free registered model
void nemotron_free_model(uint64_t handle);

#if 0
void nemotron_full_forward(
    // Input
    const MlxArray& input_ids,           // [batch, 1]
    // Embedding (quantized)
    const MlxArray& embed_weight, const MlxArray& embed_scales, const MlxArray& embed_biases,
    // Per-layer weights: arrays of pointers indexed by layer
    // RMSNorm weight per layer
    rust::Slice<const MlxArray* const> norm_weights,    // [num_layers]
    float norm_eps,
    // Block type per layer
    rust::Slice<const int32_t> block_type_codes,        // [num_layers]
    // Final norm + lm_head
    const MlxArray& final_norm_weight,
    const MlxArray& lm_head_weight, const MlxArray& lm_head_scales, const MlxArray* lm_head_biases,
    // Per-layer Mamba weights (indexed by mamba_layer_index, not global index)
    rust::Slice<const MlxArray* const> mamba_in_proj_w,
    rust::Slice<const MlxArray* const> mamba_in_proj_s,
    rust::Slice<const MlxArray* const> mamba_in_proj_b,
    rust::Slice<const MlxArray* const> mamba_conv_w,
    rust::Slice<const MlxArray* const> mamba_conv_b,
    rust::Slice<const MlxArray* const> mamba_a_log,
    rust::Slice<const MlxArray* const> mamba_d,
    rust::Slice<const MlxArray* const> mamba_dt_bias,
    rust::Slice<const MlxArray* const> mamba_norm_w,
    rust::Slice<const MlxArray* const> mamba_out_proj_w,
    rust::Slice<const MlxArray* const> mamba_out_proj_s,
    rust::Slice<const MlxArray* const> mamba_out_proj_b,
    // Mamba cache states (in/out)
    rust::Slice<const MlxArray* const> mamba_conv_state_in,
    rust::Slice<const MlxArray* const> mamba_ssm_state_in,
    // Mamba config
    int32_t mamba_intermediate_size, int32_t mamba_conv_dim, int32_t mamba_conv_kernel_size,
    int32_t mamba_num_heads, int32_t mamba_head_dim, int32_t mamba_n_groups, int32_t mamba_ssm_state_size,
    float mamba_ts_min, float mamba_ts_max, float mamba_norm_eps,
    // Per-layer MoE weights (indexed by moe_layer_index)
    rust::Slice<const MlxArray* const> moe_gate_w,
    rust::Slice<const MlxArray* const> moe_correction_bias,
    rust::Slice<const MlxArray* const> moe_fc1_w,
    rust::Slice<const MlxArray* const> moe_fc1_s,
    rust::Slice<const MlxArray* const> moe_fc1_b,
    rust::Slice<const MlxArray* const> moe_fc2_w,
    rust::Slice<const MlxArray* const> moe_fc2_s,
    rust::Slice<const MlxArray* const> moe_fc2_b,
    rust::Slice<const MlxArray* const> moe_shared_up_w,
    rust::Slice<const MlxArray* const> moe_shared_up_s,
    rust::Slice<const MlxArray* const> moe_shared_up_b,
    rust::Slice<const MlxArray* const> moe_shared_down_w,
    rust::Slice<const MlxArray* const> moe_shared_down_s,
    rust::Slice<const MlxArray* const> moe_shared_down_b,
    int32_t moe_top_k, float moe_scaling_factor, bool moe_norm_topk_prob,
    // Per-layer Attention weights (indexed by attn_layer_index)
    rust::Slice<const MlxArray* const> attn_q_w,
    rust::Slice<const MlxArray* const> attn_q_s,
    rust::Slice<const MlxArray* const> attn_q_b,
    rust::Slice<const MlxArray* const> attn_k_w,
    rust::Slice<const MlxArray* const> attn_k_s,
    rust::Slice<const MlxArray* const> attn_k_b,
    rust::Slice<const MlxArray* const> attn_v_w,
    rust::Slice<const MlxArray* const> attn_v_s,
    rust::Slice<const MlxArray* const> attn_v_b,
    rust::Slice<const MlxArray* const> attn_o_w,
    rust::Slice<const MlxArray* const> attn_o_s,
    rust::Slice<const MlxArray* const> attn_o_b,
    int32_t attn_num_heads, int32_t attn_num_kv_heads, int32_t attn_head_dim,
    float attn_rope_theta, float attn_scale,
    // Quantization config
    int32_t group_size, int32_t bits,
    // KV cache (updated in-place via slice_update, managed externally)
    // We pass cache offsets and let the function update internally
    // ... (KV cache management is complex, simplified for now)
    // Output
    std::unique_ptr<MlxArray>& logits,
    // Updated cache states
    rust::Slice<std::unique_ptr<MlxArray>> mamba_conv_state_out,
    rust::Slice<std::unique_ptr<MlxArray>> mamba_ssm_state_out
);
#endif

// Metal 4 attention dispatch.
//
// With upstream MLX main, `fast::scaled_dot_product_attention()` already
// selects the M5 NAX-backed SDPA implementation when the hardware and shape
// constraints match. This bridge preserves the Rust-side `softcap` and
// `window_size` plumbing while delegating the actual kernel body to MLX.
//
// Supported attention patterns (via MLX SDPA fallback, and future kernel):
//   - Standard MHA: n_heads == n_kv_heads
//   - GQA: n_heads > n_kv_heads (e.g., Llama 3.1: 32 Q / 8 KV)
//   - MQA: n_kv_heads == 1
//
// Mask handling: boolean/integer masks are passed through unchanged. Float
// masks are cast to the attention dtype, `result_type(q, k, v)`. See
// fast_scaled_dot_product_attention() for the reference implementation.
//
// Use `mlxcel_core::layers::metal4_attention()` from Rust, which queries
// `hardware::get_hardware()` to set `use_metal4` automatically.
//
// See docs/metal4-fused-attention-research.md for design notes.
std::unique_ptr<MlxArray> fused_metal4_attention(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray* mask,  // nullable; supports boolean, integer, and float masks
    float softcap,
    int32_t window_size,
    bool use_metal4
);

// Native sliding-window causal SDPA (issue #2621): upstream MLX's
// `window_size` argument with `mask_mode = "causal"`, so a multi-query
// prefill over a sliding window needs no explicit mask array. Queries are the
// suffix of the keys; query row `r` sees key `c` iff `c <= r && r - c < W`.
// `window_size` must be positive. Implementation in
// `cpp/mlx_cxx_window_sdpa.cpp`; the only caller is `src/window_sdpa.rs`.
std::unique_ptr<MlxArray> fast_scaled_dot_product_attention_causal_window(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    int32_t window_size
);

// MLX's own verdict (`ScaledDotProductAttention::use_fallback`) on whether an
// SDPA over these `[B, H, L, D]` shapes and dtypes runs a fused kernel or the
// graph fallback. Probed over lazily built arrays, so nothing is evaluated;
// `window_sdpa.rs` memoizes the verdict because building them is not free.
// Never throws: a probe failure answers false. Metal only; false on every
// other backend.
bool sdpa_uses_fused_kernel(
    rust::Slice<const int32_t> q_shape,
    rust::Slice<const int32_t> k_shape,
    rust::Slice<const int32_t> v_shape,
    int32_t q_dtype,
    int32_t k_dtype,
    int32_t v_dtype,
    bool has_arr_mask,
    bool do_causal,
    int32_t window_size,
    bool has_sinks
);

// Causal SDPA with attention sinks and no mask array (issue #3098):
// `mask_mode = "causal"` plus `window_size` (positive, or -1 for none).
// Throws on any other window and on MLX validation errors. Implementation in
// `cpp/mlx_cxx_window_sdpa.cpp`; the caller is `src/prefill_sdpa.rs`.
std::unique_ptr<MlxArray> fast_scaled_dot_product_attention_with_sinks_causal(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    int32_t window_size,
    const MlxArray& sinks
);

// MLX's own `metal::is_nax_available()`: whether this process runs the Neural
// Accelerator (NAX) kernels, which `ScaledDotProductAttention::use_fallback`
// and the GEMM dispatch read. It folds in the GPU architecture generation,
// the running macOS version and the `MLX_METAL_GPU_ARCH` override, so it can
// disagree with a sysctl brand-string view of the chip. Tests that pin MLX's
// dispatch rules gate on this rather than on `hardware::get_hardware()`.
// Metal only; false on every other backend.
bool metal_nax_available();

// Fused Sparse-V SDPA Metal kernel launcher.
// Wraps `mlxcel::turbo::sparse_v_weighted_sum` so the cxx bridge can expose it
// via the `turbo_sparse_v_weighted_sum` FFI symbol. Implementation lives in
// `src/lib/mlxcelverse/kernels/sparse_v_sdpa.cpp`.
//
// `v_rescale` (4th argument) carries the precomputed per-token rescale
// `norm[t] / |y_hat[t]|` introduced. The previous kernel
// computed this scalar per token via a threadgroup tree reduction; the
// precompute moves that work to quantize time and removes the per-token
// threadgroup barrier chain that dominated decode latency on M5 Max.
std::unique_ptr<MlxArray> turbo_sparse_v_weighted_sum(
    const MlxArray& attn_weights,
    const MlxArray& v_packed,
    const MlxArray& v_rescale,
    const MlxArray& codebook,
    int32_t dim,
    int32_t n_rep,
    float threshold);

// Fused Turbo4Delegated cold-V weighted-sum kernel launcher.
// Wraps `mlxcel::turbo::turbo4_delegated_cold_weighted_sum` so the cxx bridge
// can expose it via the `turbo4_delegated_cold_weighted_sum` FFI symbol.
// Implementation lives in `src/lib/mlxcelverse/kernels/turbo4_delegated_sdpa.cpp`.
//
// The kernel returns the unrotated weighted sum of the cold V tokens. The
// host caller applies the inverse Turbo4 rotation to that result and adds
// the hot-V matmul contribution to produce the final FP16 SDPA output. The
// dequantised cold V never materialises in global memory — that property is
// the reason this kernel exists (vs. the earlier path which built an FP16 `cold_v_dequant` memo plus a per-step concat with hot V).
std::unique_ptr<MlxArray> turbo4_delegated_cold_weighted_sum(
    const MlxArray& attn_weights_cold,
    const MlxArray& v_packed_cold,
    const MlxArray& v_rescale_cold,
    const MlxArray& codebook,
    int32_t dim,
    int32_t n_rep,
    float threshold);

// Bulk rotated dequant launcher for the Swift-LM-style dequant-first SDPA
// route. One Metal dispatch converts `[B,H,T,D/2]` packed Turbo4 V plus
// `[B,H,T,1]` rescale into `[B,H,T,D]` FP16 in rotated codec space.
std::unique_ptr<MlxArray> turbo4_delegated_bulk_dequant_rotated(
    const MlxArray& v_packed,
    const MlxArray& v_rescale,
    const MlxArray& codebook,
    int32_t dim);

// Steel-attention-envelope fused Turbo4Delegated SDPA launcher.
// Wraps `mlxcel::turbo::turbo4_delegated_steel_sdpa`. Returns a pair of MLX
// arrays (`out_cold_pre`, `out_hot`) that the host sums after applying the
// linear inverse Turbo4 rotation to the cold output. The pair is exposed
// through cxx as a struct so the FFI surface stays inside the cxx-supported
// type set (cxx does not directly model multiple return values).
//
// `cold_packed` and `cold_rescale` may be 1-token zero placeholders when
// `cold_offset == 0` (MLX's `metal_kernel` rejects buffers with any zero-shape
// axis). Same for `hot_v` when `hot_offset == 0`. The host launcher in
// `mlxcel-core/src/cache/turbo/sparse_v.rs::attention_turbo4_delegated_steel`
// substitutes these placeholders and the kernel takes the empty-range
// early-out via the explicit `cold_offset` / `hot_offset` scalar inputs.
struct Turbo4DelegatedSteelOutputs {
    std::unique_ptr<MlxArray> out_cold_pre;  // [B*Hq, Tq, D] f32, unrotated
    std::unique_ptr<MlxArray> out_hot;       // [B*Hq, Tq, D] f32, hot weighted sum
};

std::unique_ptr<Turbo4DelegatedSteelOutputs> turbo4_delegated_steel_sdpa(
    const MlxArray& scores,         // [B*Hq, Tq, T_total]   f32
    const MlxArray& cold_packed,    // [B*Hkv, T_cold, D/2]  u8
    const MlxArray& cold_rescale,   // [B*Hkv, T_cold]       f16
    const MlxArray& hot_v,          // [B*Hkv, T_hot, D]     f16
    const MlxArray& codebook,       // [16]                  f32
    int32_t dim,
    int32_t n_rep,
    int32_t cold_offset,
    int32_t hot_offset,
    float threshold);

// Move out the cold/hot tensors from a steel-SDPA outputs struct. The cxx
// bridge does not directly model "destructure a struct returned by FFI", so we
// expose two takers that the Rust side calls before dropping the struct.
// After both are taken, the struct is empty.
std::unique_ptr<MlxArray> steel_outputs_take_cold(Turbo4DelegatedSteelOutputs& o);
std::unique_ptr<MlxArray> steel_outputs_take_hot(Turbo4DelegatedSteelOutputs& o);

// Fused paged-attention decode kernel launcher (epic #116 Phase 6, #123).
std::unique_ptr<MlxArray> turbo_packed_attention(
    const MlxArray& q, const MlxArray& k, const MlxArray& kn,
    const MlxArray& vp, const MlxArray& vr, const MlxArray& hot,
    const MlxArray& cb, float scale, bool packed_k);
bool turbo_packed_attention_available();

// Wraps `mlxcel::turbo::paged_attention_decode`. Reads scattered KV blocks out
// of the global pool via the block table with no separate gather copy. `q` is
// `[B, Hq, 1, D]` f32; `k_pool` / `v_pool` are `[num_blocks, block_size, Hkv,
// D]` f16; `rows` / `row_offsets` / `logical_starts` / `visible_lens` are i32
// block-table metadata. Returns `[B, Hq, 1, D]` f32.
//
// `num_splits_override` selects the `NumSplits` launch shape (issue #906
// autotuner); `0` keeps the memory-budget ceiling, which is the pre-#906
// behavior. Out-of-range values fall back to the ceiling.
std::unique_ptr<MlxArray> paged_attention_decode(
    const MlxArray& q,
    const MlxArray& k_pool,
    const MlxArray& v_pool,
    const MlxArray& rows,
    const MlxArray& row_offsets,
    const MlxArray& logical_starts,
    const MlxArray& visible_lens,
    float scale,
    int32_t num_splits_override);

// Largest feasible `NumSplits` for a head dimension, forwarded from
// `mlxcel::turbo::paged_attention_num_splits_cap`. The autotuner enumerates its
// candidate set from this so the launcher stays the single source of truth for
// the threadgroup-memory budget (issue #906).
int32_t paged_attention_num_splits_cap(int32_t dim);

// Paged-attention decode v2 partial kernel (issue #898). Wraps
// `mlxcel::turbo::paged_attention_decode_v2_partial`: cross-CTA split-KV over a
// CSR page table, one CTA per `(chunk, kv head, q-head group)`. `q` is
// `[B, Hq, 1, D]` f32; `k_pool` / `v_pool` are `[num_blocks, page_size, Hkv,
// D]` f16; `indices` / `indptr` / `last_page_len` / `first_page_offset` are the
// CSR view; `request_indices` / `kv_tile_indices` / `params` come from the
// host-side plan. Both outputs come back through out-params because cxx cannot
// return a tuple of `unique_ptr`: `partial_v_out` is
// `[num_chunks, Hq, D]` f32 and `lse_out` is `[num_chunks, Hq]` f32 in log2
// units.
void paged_attention_decode_v2_partial(
    const MlxArray& q,
    const MlxArray& k_pool,
    const MlxArray& v_pool,
    const MlxArray& indices,
    const MlxArray& indptr,
    const MlxArray& last_page_len,
    const MlxArray& first_page_offset,
    const MlxArray& request_indices,
    const MlxArray& kv_tile_indices,
    const MlxArray& params,
    float scale,
    std::unique_ptr<MlxArray>& partial_v_out,
    std::unique_ptr<MlxArray>& lse_out);

// Variable-length attention-state merge kernel (issue #898). Wraps
// `mlxcel::turbo::paged_attention_merge_states`. `v_in` is `[N, H, D]` f32
// (each partial already softmax-normalized), `lse_in` is `[N, H]` f32 in log2
// units, and `o_indptr` is `[M + 1]` i32 grouping partial rows into output
// rows. Returns `[M, H, D]` f32 and `[M, H]` f32 through the out-params. The
// cascade-attention issue #903 reuses this kernel unchanged.
void paged_attention_merge_states(
    const MlxArray& v_in,
    const MlxArray& lse_in,
    const MlxArray& o_indptr,
    std::unique_ptr<MlxArray>& v_out,
    std::unique_ptr<MlxArray>& lse_out);

// Single-query paged decode on CUDA (`mlxcel::turbo::paged_decode_split`):
// `q` `[B, Hq, 1, D]`, pools `[blocks, page_size, Hkv, D]` in q's dtype or
// FP8 E4M3 bytes, the v2 CSR page table; returns `[B, Hq, 1, D]` in q's
// dtype. `paged_decode_split_eligible` says whether this build and geometry
// take it.
bool paged_decode_split_eligible(
    const MlxArray& q,
    const MlxArray& k_pool,
    const MlxArray& v_pool);
std::unique_ptr<MlxArray> paged_decode_split(
    const MlxArray& q,
    const MlxArray& k_pool,
    const MlxArray& v_pool,
    const MlxArray& indices,
    const MlxArray& indptr,
    const MlxArray& last_page_len,
    const MlxArray& first_page_offset,
    float scale);

// Paged-attention port predicates, read from the kernels' own `KernelPorts`
// tables through `has_kernel_port`, so a predicate cannot disagree with the
// dispatch: all three kernels (v1 decode, v2 partial, merge); the merge kernel
// alone; the v1 decode kernel alone; and the v2 pair (partial and merge).
// True on Metal, CUDA and ROCm (the HIP ports, lablup/mlxcel#2068).
bool paged_attention_kernels_available();
bool paged_attention_merge_available();
bool paged_attention_decode_available();
bool paged_attention_v2_available();

// Query heads one v2 CTA processes together, forwarded from
// `mlxcel::turbo::paged_attention_v2_q_heads_per_cta` (issue #898). Always
// divides `n_rep`. The Rust plan derives its CTA count from this so the plan
// and the launcher cannot drift.
int32_t paged_attention_v2_q_heads_per_cta(int32_t dim, int32_t n_rep);

// SIMD groups per v2 CTA, forwarded from
// `mlxcel::turbo::paged_attention_v2_num_warps` (issue #898).
int32_t paged_attention_v2_num_warps(int32_t dim, int32_t q_heads_per_cta);

// Fused residual-add + RMSNorm kernel launcher (issue #905).
//
// Wraps `mlxcel::turbo::fused_add_rms_norm`. Computes `new_residual = x +
// residual` and `normed = rms_norm(new_residual) * (weight_bias + weight)` in a
// single dispatch. `weight_bias` is `0.0` for a standard RMSNorm and `1.0` for
// the Gemma `(1 + w)` convention. `x` and `residual` must share shape and
// dtype; `weight` is `[D]` where `D` is the trailing dim.
//
// MLX arrays are immutable from the graph's perspective, so the in-place
// residual update is expressed as two outputs rather than a mutation: both
// come back through out-params because cxx cannot return a tuple of
// `unique_ptr`.
void fused_add_rms_norm(
    const MlxArray& x,
    const MlxArray& residual,
    const MlxArray& weight,
    float eps,
    float weight_bias,
    std::unique_ptr<MlxArray>& normed_out,
    std::unique_ptr<MlxArray>& new_residual_out);

// Whether the fused-add-RMSNorm kernel can run (issue #905): a port for this
// backend (Metal, CUDA, ROCm since #2063) and the GPU as the default device.
// The Rust helper consults this before committing to the fused path.
bool fused_add_rms_norm_available();

// Fused DeepSeek-V4 HyperConnection kernels (Metal), see
// `src/lib/mlxcelverse/kernels/hyper_connection.h` for shapes and dtypes.
bool hc_kernels_available();
void hc_collapse_fused(
    const MlxArray& x,
    const MlxArray& mixes,
    const MlxArray& scale,
    const MlxArray& base,
    int32_t sinkhorn_iters,
    float eps,
    std::unique_ptr<MlxArray>& collapsed_out,
    std::unique_ptr<MlxArray>& post_out,
    std::unique_ptr<MlxArray>& comb_out);
std::unique_ptr<MlxArray> hc_expand_fused(
    const MlxArray& x,
    const MlxArray& residual,
    const MlxArray& post,
    const MlxArray& comb);

// Fused Gemma sandwich norms (CUDA only), see
// `src/lib/mlxcelverse/kernels/gemma_norm.cpp`. Each returns false, leaving
// the outputs untouched, when the inputs are not eligible; the caller then
// runs the unfused ops.
bool gemma_norm_add_norm(
    const MlxArray& h,
    const MlxArray& residual,
    const MlxArray& w1,
    float eps1,
    const MlxArray& w2,
    float eps2,
    std::unique_ptr<MlxArray>& new_residual_out,
    std::unique_ptr<MlxArray>& normed_out);
bool gemma_norm_add_scale(
    const MlxArray& h,
    const MlxArray& residual,
    const MlxArray& w,
    float eps,
    const MlxArray& scale,
    std::unique_ptr<MlxArray>& out);
bool gemma_norm_add_scale_norm(
    const MlxArray& h,
    const MlxArray& residual,
    const MlxArray& w,
    float eps,
    const MlxArray& scale,
    const MlxArray& w2,
    float eps2,
    std::unique_ptr<MlxArray>& out,
    std::unique_ptr<MlxArray>& normed_out);
bool gemma_norm_fused_available();

bool head_norm_rope_available();

// Per-row-bucket kernel launch tactics, see
// `src/lib/mlxcelverse/kernels/kernel_tactics.h`.
uint64_t rocm_qmm_caps();
bool rocm_qmm_set(int32_t m, int32_t n, int32_t k, int32_t group, int32_t route);
bool kernel_tactic_set(int32_t op, int32_t geometry, int64_t rows, int32_t value);
int32_t kernel_tactic_get(int32_t op, int32_t geometry, int64_t rows);
void kernel_tactic_clear();
int32_t paged_split_sm_count();
bool affine_qmv_tc_layouts(uint32_t n, uint32_t k, rust::Slice<int32_t> out);
bool paged_ring_plan(int32_t n_rep, int32_t hq, int32_t d, int32_t b, rust::Slice<int32_t> out);

// Per-head RMSNorm plus RoPE for batched decode (CUDA only), see
// `src/lib/mlxcelverse/kernels/head_norm_rope.cpp`. Returns false, leaving the
// outputs untouched, when the inputs are not eligible.
bool head_norm_rope_batched(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& q_w,
    const MlxArray& k_w,
    float eps,
    float eps_v,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t rope_dims,
    float base,
    float scale,
    const MlxArray& offsets,
    const MlxArray& freqs,
    bool use_freqs,
    bool v_norm,
    std::unique_ptr<MlxArray>& q_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out);

// Fused q/k RoPE + KV-append-layout kernel launcher (issue #905).
//
// Wraps `mlxcel::turbo::fused_rope_qk_append`. Reads the row-contiguous fused
// QKV projection output `[B, L, (Hq + 2*Hkv) * D]` whole, applies rotary
// embedding to the q and k blocks, and emits all three already laid out for the
// consumer that follows: `q_out` in attention order `[B, Hq, L, D]`, and
// `k_out` / `v_out` in the layout selected by `dest_layout` (`0` = dense
// `KVCache` slab order `[B, Hkv, L, D]`, `1` = paged pool block row order
// `[B, L, Hkv, D]`). V is relayout-only, not rotated.
//
// Taking the whole `qkv` rather than three trailing-axis slices is deliberate:
// a slice of the last axis is not row-contiguous, and the custom kernel's
// `ensure_row_contiguous` would insert exactly the materializing copies this
// kernel exists to remove.
//
// `positions_base` is the absolute position of the first token in the window,
// which is what `KVCache::offset` and `RingSlidingKVCache`'s absolute positions
// both provide.
void fused_rope_qk_append(
    const MlxArray& qkv,
    int32_t num_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rope_dims,
    float rope_base,
    float rope_scale,
    bool traditional,
    int32_t positions_base,
    int32_t dest_layout,
    std::unique_ptr<MlxArray>& q_out,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out);

// Whether the fused RoPE + KV-append kernel can run (issue #905): a port for
// this backend (Metal, CUDA, ROCm since #2063) and the GPU as the default
// device.
bool fused_rope_qk_append_available();

// Wraps `mlxcel::turbo::inplace_slice_write` (#1959): `dst` with `rows` written
// at `start`, sharing `dst`'s buffer instead of copying it. See
// `src/lib/mlxcelverse/kernels/kv_inplace_write.h` for when that is sound.
// A second handle to the same MLX array node (same id, same buffer; no copy).
std::unique_ptr<MlxArray> array_handle_clone(const MlxArray& a);

// Whether two handles refer to the same MLX array node.
bool array_same_handle(const MlxArray& a, const MlxArray& b);

// A weak reference to an MLX array node (#1564): it does not keep the node or
// its buffer alive. The pointee is `mlx::core::array::ArrayDesc`, private to
// MLX, so it is held type-erased.
struct MlxWeakArray {
    std::weak_ptr<void> desc;
};

// A weak reference to `a`'s node.
std::unique_ptr<MlxWeakArray> array_weak_ref(const MlxArray& a);

// A handle to the node if something still holds it, null otherwise.
std::unique_ptr<MlxArray> array_weak_upgrade(const MlxWeakArray& w);

// CUDA weight-upload counters of `Load::eval_gpu` (#1564); false without CUDA.
bool weight_load_transfer_stats(rust::Slice<uint64_t> out);

// CUDA graphs launched so far and the default device's two per-graph budgets
// (lablup/mlxcel#3387); false without CUDA.
bool cuda_graph_commit_stats(rust::Slice<uint64_t> out);
// Persistent decode step-input buffers (lablup/mlxcel#3667). `create` and
// `begin_step` throw with the CUDA error string; a `stage_*` call returns null
// when the buffer has no room, and the caller builds a host array instead.
bool step_inputs_available();
std::unique_ptr<MlxStepInputs> step_inputs_create(size_t capacity_bytes);
void step_inputs_begin_step(const MlxStepInputs& s);
std::unique_ptr<MlxArray> step_inputs_stage_i32(
    const MlxStepInputs& s,
    rust::Slice<const int32_t> values,
    rust::Slice<const int32_t> shape,
    bool tail,
    size_t reserve_elems);
std::unique_ptr<MlxArray> step_inputs_stage_f32(
    const MlxStepInputs& s,
    rust::Slice<const float> values,
    rust::Slice<const int32_t> shape);
void step_inputs_stats(const MlxStepInputs& s, rust::Slice<uint64_t> out);
size_t step_inputs_device_address(const MlxStepInputs& s);
size_t step_inputs_capacity(const MlxStepInputs& s);
// Decode-graph support (lablup/mlxcel#3668): upload the staged bytes now,
// mark the step's views consumed by a replayed graph, the hash of the step's
// staging layout, and an address-stable layout for the current step.
void step_inputs_flush(const MlxStepInputs& s);
void step_inputs_mark_consumed(const MlxStepInputs& s);
uint64_t step_inputs_layout_hash(const MlxStepInputs& s);
void step_inputs_pin_layout(const MlxStepInputs& s);

// Whole-step CUDA graph capture and replay (lablup/mlxcel#3668). `capture`,
// `launch`, `read` and `adopt` throw with the CUDA error string.
bool step_graph_available();
std::unique_ptr<MlxStepWalk> step_graph_walk(const MlxArray& output);
// The walk as text, one line per leaf and node (a diagnostic).
rust::String step_graph_describe(const MlxArray& output);
uint64_t step_graph_walk_signature(const MlxStepWalk& walk);
size_t step_graph_walk_arrays(const MlxStepWalk& walk);
// Overwrite a walk's signature (a test of the checks behind the signature).
void step_graph_walk_set_signature(const MlxStepWalk& walk, uint64_t signature);
std::unique_ptr<MlxStepGraph> step_graph_capture(
    const MlxArray& output,
    const MlxStepWalk& walk);
// Empty when every primitive of the walked step has the captured step's
// parameters, else the name of the first one that differs.
rust::String step_graph_mismatch(const MlxStepGraph& graph, const MlxStepWalk& walk);
void step_graph_launch(const MlxStepGraph& graph);
void step_graph_read(const MlxStepGraph& graph, rust::Slice<uint8_t> out);
std::unique_ptr<MlxStepGraphRead> step_graph_launch_async(
    const MlxStepGraph& graph, bool fail_record_for_test);
void step_graph_read_wait(const MlxStepGraphRead& read, size_t bytes, rust::Slice<int32_t> out);
std::unique_ptr<MlxArray> step_inputs_stage_i32_from_device(
    const MlxStepInputs& s,
    const MlxArray& src,
    rust::Slice<const int32_t> shape);
void step_graph_adopt(const MlxStepGraph& graph, const MlxStepWalk& walk);
// signature, CUDA graph nodes, lazy arrays, held bytes, output address,
// output bytes.
void step_graph_info(const MlxStepGraph& graph, rust::Slice<uint64_t> out);
// Device address of an evaluated array's data, read without moving it.
size_t step_graph_array_address(const MlxArray& array);

// Unified buffer counters of the CUDA allocator overlay (lablup/mlxcel#3667):
// `out` receives the unified buffer requests, the moves to unified memory and
// the driver allocations behind them. False off CUDA.
bool cuda_unified_alloc_stats(rust::Slice<uint64_t> out);

// What the CUDA encoder counts toward the byte budget for a `data_size`
// element input of which a kernel reads `rows_read` of `rows` leading rows
// (lablup/mlxcel#3387); `data_size` without CUDA.
uint64_t cuda_graph_counted_input_elements(
    uint64_t data_size, uint64_t rows_read, uint64_t rows);

// Hand the PTX disk cache the gid whose write access on a cache path
// component counts as the user's own, or a negative value for none (#3503).
// A no-op without the CUDA backend and on Windows.
void set_ptx_cache_trusted_group(int64_t gid);

// The same for the ROCm overlay's hsaco disk cache (#3527). A no-op without
// the ROCm backend and on Windows.
void set_hsaco_cache_trusted_group(int64_t gid);

std::unique_ptr<MlxArray> inplace_slice_write(
    const MlxArray& dst,
    const MlxArray& rows,
    rust::Slice<const int32_t> start);

// Wraps `mlxcel::turbo::inplace_scatter_rows` (#3665): `dst` with row
// `pairs[j, 0]` of `src` written at row `pairs[j, 1]` for every `j`, sharing
// `dst`'s buffer. See `src/lib/mlxcelverse/kernels/kv_inplace_scatter.h`.
bool inplace_scatter_rows_available();
std::unique_ptr<MlxArray> inplace_scatter_rows(
    const MlxArray& dst,
    const MlxArray& src,
    const MlxArray& pairs);
// The functional form, `mlxcel::turbo::scatter_rows`: shares `dst`'s buffer
// only when MLX may donate it, copies `dst` otherwise.
std::unique_ptr<MlxArray> scatter_rows(
    const MlxArray& dst,
    const MlxArray& src,
    const MlxArray& pairs);
// Both sides of a decode step's in-place KV write: the fused key/value norm,
// RoPE and FP8 write (`mlxcel::turbo::kv_norm_rope_scatter`) when the rows
// come from that launch, two `inplace_scatter_rows` otherwise.
void inplace_scatter_rows_pair(
    const MlxArray& dst_k,
    const MlxArray& dst_v,
    const MlxArray& k_rows,
    const MlxArray& v_rows,
    const MlxArray& pairs,
    std::unique_ptr<MlxArray>& k_out,
    std::unique_ptr<MlxArray>& v_out);

// Opaque holder for weights loaded via MLX's native load_safetensors().
// Arrays are lazy — MLX manages the mmap internally, no eager copy needed.
struct MlxLoadedWeights {
    std::vector<std::string> names;
    std::vector<std::unique_ptr<MlxArray>> arrays;
};

// Load safetensors file using MLX's native loader (lazy arrays, MLX-managed mmap)
std::unique_ptr<MlxLoadedWeights> mlx_load_safetensors(rust::Str path);

// Access loaded weights
size_t loaded_weights_len(const MlxLoadedWeights& w);
rust::String loaded_weights_name(const MlxLoadedWeights& w, size_t index);
std::unique_ptr<MlxArray> loaded_weights_take(MlxLoadedWeights& w, size_t index);

} // namespace mlx_cxx
