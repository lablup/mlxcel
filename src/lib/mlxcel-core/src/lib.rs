// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Direct C++ bindings to MLX via cxx
//!
//! This crate provides direct bindings to MLX C++ API, bypassing the mlx-c wrapper
//! for improved performance.

// Compile build-policy tests in the workspace gate without invoking build.rs.
#[cfg(test)]
#[path = "../build_support/metal_backend.rs"]
mod metal_backend_build_policy;

#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
#[cxx::bridge(namespace = "mlx_cxx")]
mod raw_ffi {
    extern "Rust" {
        fn fp4_trial_phase() -> &'static str;
    }

    // Opaque types - these are defined in C++ and we just hold pointers to them
    unsafe extern "C++" {
        include!("mlx_cxx_bridge.h");

        /// Opaque wrapper for mlx::core::array
        type MlxArray;
        type MlxRngSnapshot;
        fn rng_snapshot() -> Result<UniquePtr<MlxRngSnapshot>>;
        fn restore_rng_snapshot(snapshot: &MlxRngSnapshot);

        /// Opaque wrapper for one MLX quantize() result triple.
        type MlxQuantizedWeights;

        /// Opaque wrapper for mlx::core::Stream
        type MlxStream;

        /// Opaque wrapper for mlx::core::ThreadLocalStream.
        ///
        /// Holds a TLS handle that resolves to a per-thread `MlxStream`
        /// on demand. Used by the generation stream owners so dispatch and synchronization stay on the same
        /// per-thread stream.
        type MlxThreadLocalStream;

        // Stream functions.
        /// Get the default stream
        fn default_stream() -> UniquePtr<MlxStream>;

        /// Create a new stream on the specified device
        fn new_stream_on_device(gpu: bool) -> UniquePtr<MlxStream>;

        /// Synchronize a stream
        fn synchronize_stream(stream: &MlxStream);

        /// Create a new thread-local stream bound to the GPU device.
        ///
        /// The returned handle is safe to share across threads — each
        /// thread gets its own `MlxStream` on first resolution.
        fn new_thread_local_stream_gpu() -> UniquePtr<MlxThreadLocalStream>;

        /// Process-wide GPU thread-local stream handle, created once and
        /// shared by every caller; each thread still resolves its own stream.
        fn shared_thread_local_stream_gpu() -> UniquePtr<MlxThreadLocalStream>;

        /// Index of the MLX stream behind `stream`.
        fn stream_index(stream: &MlxStream) -> i32;

        /// Resolve the calling thread's `MlxStream` from a TLS handle.
        fn stream_from_thread_local_stream(tls: &MlxThreadLocalStream) -> UniquePtr<MlxStream>;

        /// Synchronize the calling thread's stream for this TLS handle.
        fn synchronize_thread_local_stream(tls: &MlxThreadLocalStream);

        // Multi-GPU device-index surface (epic #486, sub-issue #487).
        //
        // Index-aware counterparts of the boolean device API. Raw,
        // unvalidated entry points: prefer the safe wrappers in
        // [`crate::streams`] (`new_stream_on_gpu`, `set_default_gpu_device`,
        // `new_thread_local_stream_on_gpu`), which validate the index
        // against `gpu_device_count`.

        /// Number of usable GPUs for the active backend (always >= 1).
        fn gpu_device_count() -> i32;

        /// CUDA compute capability of GPU `index`, packed as
        /// `major * 1000 + minor`, or `-1` when unknown (Metal, CPU-only,
        /// or no device at that index). Prefer the safe wrapper
        /// [`crate::hardware::cuda_compute_capability`], which caches the
        /// value and unpacks it into `(major, minor)`.
        fn gpu_compute_capability(index: i32) -> i32;

        /// Device name MLX publishes for GPU `index` ("AMD Radeon Graphics",
        /// "NVIDIA GB10"), or "" when the backend does not publish one.
        fn gpu_device_name(index: i32) -> String;

        /// ROCm `gfx` target of GPU `index` ("gfx1151"), or "" on a backend
        /// that publishes no architecture string (Metal, CUDA, CPU-only).
        fn gpu_architecture(index: i32) -> String;

        /// Total device memory of GPU `index` in bytes, or 0 when the backend
        /// does not publish it.
        fn gpu_total_memory(index: i32) -> usize;

        /// Live free device memory of GPU `index` in bytes, or 0 when the
        /// backend does not publish it (issue #3664).
        fn gpu_free_memory(index: i32) -> usize;

        /// Create a new stream pinned to GPU `index` (0-based, unvalidated).
        fn new_stream_on_gpu_index(index: i32) -> UniquePtr<MlxStream>;

        /// Make GPU `index` the default device for subsequent ops (unvalidated).
        fn set_default_device_index(index: i32);

        /// Create a thread-local stream pinned to GPU `index` (unvalidated).
        fn new_thread_local_stream_gpu_index(index: i32) -> UniquePtr<MlxThreadLocalStream>;

        /// Materialize `a` on the device backing `stream` (cross-device copy).
        fn copy_array_to_stream(a: &MlxArray, stream: &MlxStream) -> UniquePtr<MlxArray>;

        // Array factory functions.
        /// Create array filled with zeros
        fn zeros(shape: &[i32], dtype: i32) -> UniquePtr<MlxArray>;

        /// Create array filled with zeros on specific stream
        fn zeros_stream(shape: &[i32], dtype: i32, stream: &MlxStream) -> UniquePtr<MlxArray>;

        /// Create array filled with ones
        fn ones(shape: &[i32], dtype: i32) -> UniquePtr<MlxArray>;

        /// Create array filled with ones on specific stream
        fn ones_stream(shape: &[i32], dtype: i32, stream: &MlxStream) -> UniquePtr<MlxArray>;

        /// Create array with specific f32 value
        fn full_f32(shape: &[i32], value: f32, dtype: i32) -> UniquePtr<MlxArray>;

        /// Create identity/eye matrix (n rows, m cols, k diagonal offset)
        fn eye(n: i32, m: i32, k: i32, dtype: i32) -> UniquePtr<MlxArray>;

        /// Create linearly spaced values
        fn linspace(start: f32, stop: f32, num: i32, dtype: i32) -> UniquePtr<MlxArray>;

        /// Create zeros with same shape as input
        fn zeros_like(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Create ones with same shape as input
        fn ones_like(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Create array filled with value, same shape as input
        fn full_like(a: &MlxArray, value: f32) -> UniquePtr<MlxArray>;

        /// Create array from f32 slice
        fn from_slice_f32(data: &[f32], shape: &[i32]) -> UniquePtr<MlxArray>;

        /// Create array from i32 slice
        fn from_slice_i32(data: &[i32], shape: &[i32]) -> UniquePtr<MlxArray>;

        /// Create array from u32 slice (for quantized weights)
        fn from_slice_u32(data: &[u32], shape: &[i32]) -> UniquePtr<MlxArray>;

        /// Create array from i64 slice
        fn from_slice_i64(data: &[i64], shape: &[i32]) -> UniquePtr<MlxArray>;

        /// Create array from raw bytes with specified dtype
        fn from_bytes(data: &[u8], shape: &[i32], dtype: i32) -> UniquePtr<MlxArray>;

        /// Create array from raw bytes without copying.
        ///
        /// The caller must keep the backing buffer alive for the full lifetime
        /// of the returned array.
        fn from_bytes_nocopy(data: &[u8], shape: &[i32], dtype: i32) -> UniquePtr<MlxArray>;

        /// Create half-precision array from raw bytes
        fn from_bytes_f16(data: &[u8], shape: &[i32], bfloat16: bool) -> UniquePtr<MlxArray>;

        // Array property accessors.
        /// Get the shape of an array
        fn array_shape(arr: &MlxArray) -> Vec<i32>;

        /// Get the strides of an array, in elements. MLX ignores the stride
        /// of a size-1 axis when it classifies an array as row-contiguous,
        /// so that stride can be anything; kernels that read it as a leading
        /// dimension must not (issue #2462).
        fn array_strides(arr: &MlxArray) -> Vec<i64>;

        /// Get the dtype of an array (as integer code)
        fn array_dtype(arr: &MlxArray) -> i32;

        /// Get the number of elements in an array
        fn array_size(arr: &MlxArray) -> usize;

        /// Get the number of dimensions of an array
        fn array_ndim(arr: &MlxArray) -> usize;

        /// Get the size of each element in bytes
        fn array_itemsize(arr: &MlxArray) -> usize;

        /// Get the total size in bytes
        fn array_nbytes(arr: &MlxArray) -> usize;

        /// Host address of an evaluated array's bytes, or 0 before evaluation
        /// and for a strided view, whose bytes the address and `array_nbytes`
        /// do not describe. For address-only uses such as `mlock`; never read
        /// through it.
        fn array_data_address(arr: &MlxArray) -> usize;

        // Scalar extraction.
        /// Extract f32 scalar value
        fn item_f32(arr: &MlxArray) -> f32;

        /// Extract i32 scalar value
        fn item_i32(arr: &MlxArray) -> i32;

        /// Extract i64 scalar value
        fn item_i64(arr: &MlxArray) -> i64;

        /// Extract bool scalar value
        fn item_bool(arr: &MlxArray) -> bool;

        /// Copy evaluated array data to a raw byte buffer.
        /// Used by: KV cache serialization for disaggregated inference
        fn array_to_raw_bytes(arr: &MlxArray) -> Vec<u8>;

        /// Copy an ALREADY-CONTIGUOUS array's bytes to host using the surgical
        /// per-array `array::eval()` (waits on the array's own event, enqueues
        /// no op). Unlike [`array_to_raw_bytes`] it does not call `contiguous()`,
        /// so a forward already scheduled on the same stream keeps running on the
        /// GPU. Intended for an already-row-contiguous `arr` (e.g. a
        /// `fused_sample` output); a non-contiguous array falls back to the safe
        /// `array_to_raw_bytes` copy rather than reading past the allocation.
        /// Used by: the #632 lookahead decode pipeline, and MIR block decoding
        /// (`src/models/mir/generate.rs`).
        fn array_evaluated_bytes(arr: &MlxArray) -> Result<Vec<u8>>;

        /// [`array_evaluated_bytes`] as one `memcpy` into `out`, for large
        /// arrays. `out` must hold exactly `array_nbytes(arr)` bytes.
        /// Used by: KV cache serialization for disaggregated inference
        fn array_copy_bytes(arr: &MlxArray, out: &mut [u8]) -> Result<()>;

        /// Test-only. Build an evaluated uint32 array whose real, signalled
        /// event carries a synthetic backend error. Each call owns an
        /// independent error so tests can exercise consuming read boundaries.
        fn array_with_failed_event_for_test() -> UniquePtr<MlxArray>;

        /// Test-only (issues #1792, #2333). Run fixed graph `graph` on
        /// `(a, b)` eagerly (`mode` 0), through `mlx::core::compile` (1), or
        /// through a shapeless compile (2), and return the evaluated output.
        /// The graphs (comparisons, `isnan` / `isinf`, the min-p filter,
        /// mixed bf16/f32 arithmetic, and `real` / `imag` of a complex64
        /// `a + i*b` built in the graph or passed in as a complex64 input)
        /// are listed in `compiled_dtype_cast_tests.rs`. Errors on an unknown
        /// graph or mode.
        fn compile_dtype_probe_for_test(
            graph: i32,
            a: &MlxArray,
            b: &MlxArray,
            mode: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Fallible counterpart of [`array_to_raw_bytes`].
        ///
        /// Makes the array contiguous, evaluates it, and copies the bytes out,
        /// all inside the cxx try/catch boundary (declared `-> Result`), so an
        /// MLX C++ exception during the contiguous copy or the eval (for example
        /// an allocation failure on a large data-dependent tensor) surfaces as a
        /// Rust `Err` instead of an uncaught exception that aborts the process.
        /// Used by the audio synthesis readback so a fault on a pool/worker
        /// thread becomes a structured per-request error.
        fn try_array_to_raw_bytes(arr: &MlxArray) -> Result<Vec<u8>>;

        // Evaluation.
        /// Evaluate an array
        fn eval(arr: &MlxArray);

        /// Evaluate an array, returning an error instead of throwing.
        ///
        /// Same effect as [`eval`], but any MLX C++ exception (missing stream,
        /// shape mismatch, allocation failure) is caught at the FFI boundary and
        /// surfaced as a Rust `Err` rather than an uncaught exception that
        /// aborts the process. Off-worker callers that evaluate a graph on a
        /// pool thread (the audio providers) use this so a failure becomes a
        /// structured error.
        fn try_eval(arr: &MlxArray) -> Result<()>;

        /// Evaluate multiple arrays at once
        unsafe fn eval_all(arrays: &[*const MlxArray]);

        /// Fallible counterpart of [`eval_all`]; use [`crate::try_eval_all`].
        unsafe fn try_eval_all(arrays: &[*const MlxArray]) -> Result<()>;

        // Element-wise binary operations.
        /// Element-wise addition
        fn add(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise subtraction
        fn subtract(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise multiplication
        fn multiply(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise division
        fn divide(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise remainder (modulo)
        fn remainder(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise maximum
        fn maximum(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise minimum
        fn minimum(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        // Element-wise unary operations.
        /// Element-wise negation
        fn negative(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise absolute value
        fn abs(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise exponential
        fn exp(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise natural logarithm
        fn log(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise square root
        fn sqrt(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise reciprocal square root
        fn rsqrt(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise square
        fn square(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise sine
        fn sin(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise cosine
        fn cos(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise hyperbolic tangent
        fn tanh(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise sigmoid
        fn sigmoid(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise floor
        fn floor(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise ceiling
        fn ceil(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise round
        fn round(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise sign
        fn sign(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise reciprocal (1/x)
        fn reciprocal(a: &MlxArray) -> UniquePtr<MlxArray>;

        // Trigonometric functions
        /// Element-wise tangent
        fn tan(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise hyperbolic sine
        fn sinh(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise hyperbolic cosine
        fn cosh(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise arc sine
        fn arcsin(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise arc cosine
        fn arccos(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise arc tangent
        fn arctan(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise arc tangent of a/b
        fn arctan2(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise hyperbolic arc sine
        fn arcsinh(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise hyperbolic arc cosine
        fn arccosh(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise hyperbolic arc tangent
        fn arctanh(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Convert radians to degrees
        fn degrees(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Convert degrees to radians
        fn radians(a: &MlxArray) -> UniquePtr<MlxArray>;

        // Mathematical/Special functions
        /// Error function
        fn erf(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Inverse error function
        fn erfinv(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// exp(x) - 1, numerically stable for small x
        fn expm1(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Base-2 logarithm
        fn log2(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Base-10 logarithm
        fn log10(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// log(exp(a) + exp(b)), numerically stable
        fn logaddexp(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise power a^b
        fn power(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        // Checks
        /// Check if elements are NaN
        fn isnan(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Check if elements are infinite
        fn isinf(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Check if elements are finite
        fn isfinite(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Check if elements are negative infinity
        fn isneginf(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Check if elements are positive infinity
        fn isposinf(a: &MlxArray) -> UniquePtr<MlxArray>;

        // Reduction operations.
        /// Sum all elements
        fn sum_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Sum along axis
        fn sum_axis(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Mean of all elements
        fn mean_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Mean along axis
        fn mean_axis(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Reduce with MLX's native dtype semantics, without float32 promotion.
        /// Used by Qwen4-Exp hyper-connections to match bf16 reference rounding.
        fn mean_axis_native_dtype(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;
        /// Sum with native MLX rounding for reference-sensitive model paths.
        fn sum_axis_native_dtype(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Max of all elements
        fn max_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Max along axis
        fn max_axis(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Min of all elements
        fn min_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Min along axis
        fn min_axis(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Product of all elements
        fn prod_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Product along axis
        fn prod_axis(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Variance of all elements
        fn var_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Variance along axis (ddof = degrees of freedom correction)
        fn var_axis(a: &MlxArray, axis: i32, keepdims: bool, ddof: i32) -> UniquePtr<MlxArray>;

        /// Standard deviation of all elements
        fn std_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Standard deviation along axis
        fn std_axis(a: &MlxArray, axis: i32, keepdims: bool, ddof: i32) -> UniquePtr<MlxArray>;

        /// Logsumexp of all elements
        fn logsumexp_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Logsumexp along axis
        fn logsumexp_axis(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// All elements are true
        fn all_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Any element is true
        fn any_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        // Matrix operations.
        /// Matrix multiplication
        fn matmul(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Fallible matrix multiplication.
        ///
        /// Same effect as [`matmul`], but declared `-> Result` so cxx catches
        /// any MLX C++ exception at the FFI boundary and returns it as a Rust
        /// `Err` instead of letting it cross uncaught and abort the process.
        /// MLX validates matmul shapes eagerly at graph-build time, so a shape
        /// mismatch throws at construction (not only at eval); this variant
        /// catches that. Used on the audio synthesis forward path for the
        /// data-dependent alignment-expansion matmuls, whose inner dimension is
        /// derived from the runtime duration prediction.
        fn try_matmul(a: &MlxArray, b: &MlxArray) -> Result<UniquePtr<MlxArray>>;

        /// Transpose (swap last two dimensions)
        fn transpose(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Transpose with specified axes
        fn transpose_axes(a: &MlxArray, axes: &[i32]) -> UniquePtr<MlxArray>;

        /// Reshape array
        fn reshape(a: &MlxArray, shape: &[i32]) -> UniquePtr<MlxArray>;

        // Shape operations.
        /// Expand dimensions at axis
        fn expand_dims(a: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// Expand dimensions at multiple axes in a single call. Equivalent to
        /// `mx.expand_dims(a, tuple(axes))`. Cheaper than calling
        /// `expand_dims(a, axis)` back-to-back because there is only one FFI
        /// boundary crossing and one MLX graph node added.
        fn expand_dims_multi(a: &MlxArray, axes: &[i32]) -> UniquePtr<MlxArray>;

        /// Remove all singleton dimensions
        fn squeeze(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Remove singleton dimension at axis
        fn squeeze_axis(a: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// Broadcast to shape
        fn broadcast_to(a: &MlxArray, shape: &[i32]) -> UniquePtr<MlxArray>;

        /// Flatten array to 1D
        fn flatten(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Flatten array between start_axis and end_axis
        fn flatten_range(a: &MlxArray, start_axis: i32, end_axis: i32) -> UniquePtr<MlxArray>;

        /// Move axis from source to destination
        fn moveaxis(a: &MlxArray, source: i32, destination: i32) -> UniquePtr<MlxArray>;

        /// Pad array (pad_width is pairs of [before, after] for each dim)
        fn pad(a: &MlxArray, pad_width: &[i32], pad_value: f32) -> UniquePtr<MlxArray>;

        /// Extract or construct diagonal
        fn diag(a: &MlxArray, k: i32) -> UniquePtr<MlxArray>;

        /// Extract diagonal from matrix
        fn diagonal(a: &MlxArray, offset: i32, axis1: i32, axis2: i32) -> UniquePtr<MlxArray>;

        // Type conversion.
        /// Convert array to specified dtype
        fn astype(a: &MlxArray, dtype: i32) -> UniquePtr<MlxArray>;
        /// Float array to FP8 E4M3 bytes (`uint8`, saturating at +-448;
        /// issue #3666).
        fn to_fp8(a: &MlxArray) -> UniquePtr<MlxArray>;
        /// FP8 E4M3 bytes (`uint8`) to the float `dtype` (issue #3666).
        fn from_fp8(a: &MlxArray, dtype: i32) -> UniquePtr<MlxArray>;

        // Copy.
        /// Copy array
        fn copy(a: &MlxArray) -> UniquePtr<MlxArray>;

        // High-level operations for LLM inference.
        /// Softmax along axis
        fn softmax(a: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// Softmax along axis with precise=true (f32 accumulation for f16 inputs)
        fn softmax_precise(a: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// Log-softmax along axis (numerically stable)
        fn log_softmax(a: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// RMS normalization
        fn rms_norm(x: &MlxArray, weight: &MlxArray, eps: f32) -> UniquePtr<MlxArray>;

        /// Layer normalization
        fn layer_norm(
            x: &MlxArray,
            weight: &MlxArray,
            bias: &MlxArray,
            eps: f32,
        ) -> UniquePtr<MlxArray>;

        /// Slice array with start, stop
        fn slice(a: &MlxArray, starts: &[i32], stops: &[i32]) -> UniquePtr<MlxArray>;

        /// Slice update: src[starts:stops] = update
        fn slice_update(
            src: &MlxArray,
            update: &MlxArray,
            starts: &[i32],
            stops: &[i32],
        ) -> UniquePtr<MlxArray>;

        /// Reduce slice update: `src[starts:stops] = op(src[starts:stops], update)`
        /// with `reduce` 0 = Sum, 1 = Prod, 2 = Max, 3 = Min (MLX's
        /// `slice_update_add`, `slice_update_prod`, `slice_update_max`,
        /// `slice_update_min`). Any other `reduce` value is an `Err` naming the
        /// valid range. Test-only entry point: no model path uses the reduce
        /// variants; `tests/rocm_slice_update_reduce.rs` drives the ROCm
        /// `SliceUpdate` reduce kernel through it.
        fn slice_update_reduce(
            src: &MlxArray,
            update: &MlxArray,
            starts: &[i32],
            stops: &[i32],
            reduce: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Dynamic-start slice update: `src` with `update` written at the
        /// offsets held in the int array `start`, one per entry of `axes`
        /// (MLX's `slice_update(src, update, start, axes)`, which builds the
        /// `DynamicSliceUpdate` primitive). Each offset is clamped to where
        /// the update fits, since the GPU writes at it unchecked; an in-range
        /// `start` reaches the primitive in its own layout. An axis out of
        /// range or a `start` length other than `axes.len()` is an `Err`.
        /// Test-only entry point: no model
        /// path uses it; `tests/rocm_slice_update_source.rs` drives the ROCm
        /// `DynamicSliceUpdate::eval_gpu` through it.
        fn slice_update_dynamic(
            src: &MlxArray,
            update: &MlxArray,
            start: &MlxArray,
            axes: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        /// Dynamic-start slice: the `slice_size` block of `a` at the offsets
        /// held in the int array `start`, one per entry of `axes` (MLX's
        /// `slice(a, start, axes, slice_size)`, which builds the
        /// `DynamicSlice` primitive). Each offset is clamped to where the
        /// block fits, since the GPU reads at it unchecked; an in-range
        /// `start` reaches the primitive in its own layout. An axis out of
        /// range, a `start` length other than `axes.len()`, a negative
        /// `slice_size` extent, or a `slice_size` length other than `a`'s
        /// rank is an `Err`. Test-only entry point:
        /// no model path uses it; `dynamic_slice_start_layout_tests.rs`
        /// drives `DynamicSlice::eval_gpu` through it.
        fn slice_dynamic(
            a: &MlxArray,
            start: &MlxArray,
            axes: &[i32],
            slice_size: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        /// Argmax along axis
        fn argmax(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Where (conditional select)
        fn where_cond(condition: &MlxArray, x: &MlxArray, y: &MlxArray) -> UniquePtr<MlxArray>;

        /// Greater than comparison
        fn greater(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Less than comparison
        fn less(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Equal comparison
        fn equal(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Seed the global MLX random number generator (and the host key
        /// stream of [`next_sample_key`]).
        fn random_seed(seed: u64);

        /// The next word of this thread's host key stream: splitmix64,
        /// reseeded by [`random_seed`]. A decode-graph step stages it as
        /// its sampler key.
        fn next_sample_key() -> u64;

        /// Make every sampler on this thread draw from `key` (a `[2]` int32
        /// array, reinterpreted as the uint32 Philox key) instead of MLX's
        /// default key sequence, until [`clear_sample_key_override`].
        fn set_sample_key_override(key: &MlxArray);

        /// Restore the default key sequence for this thread's samplers.
        fn clear_sample_key_override();

        /// Force every quantized matmul with `M >= 2` onto plain `qmv`
        /// instead of `qmv_wide`, which is what restores block-vs-chain
        /// bitwise equality on Apple GPU generation 15 and later (#1187).
        /// Process-wide and immediate. A build without the Metal backend
        /// ignores it.
        fn set_qmv_wide(enabled: bool);

        /// Whether `qmv_wide` is currently enabled. `true` on a build
        /// without the Metal backend.
        fn qmv_wide_enabled() -> bool;

        /// Override MLX's per-command-buffer input budget
        /// (`MLX_MAX_MB_PER_BUFFER`, an element count >> 20) for work encoded
        /// from now on; `0` restores the device default. Process-wide and
        /// immediate. Use [`crate::DecodeCommandBufferBudget`] rather than
        /// calling this directly. Inert on a build without the Metal backend.
        fn set_metal_mb_per_buffer_override(mb: i32);

        /// Current override set by [`set_metal_mb_per_buffer_override`], `0`
        /// when none is active (always `0` without the Metal backend).
        fn metal_mb_per_buffer_override() -> i32;

        /// Random categorical sampling
        fn random_categorical(logits: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        // Transformer-specific high-level operations.
        /// Apply rotary embedding to input
        fn apply_rope(x: &MlxArray, cos: &MlxArray, sin: &MlxArray) -> UniquePtr<MlxArray>;

        /// RoPE forward (compute cos, sin for position embedding)
        fn rope_forward(
            x: &MlxArray,
            head_dim: i32,
            theta: f32,
            offset: i32,
            traditional: bool,
        ) -> UniquePtr<MlxArray>;

        /// Scaled dot-product attention
        unsafe fn scaled_dot_product_attention(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            mask: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Linear layer forward (with optional bias)
        unsafe fn linear_forward(
            x: &MlxArray,
            weight: &MlxArray,
            bias: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Quantized linear layer forward
        /// biases: nullable for mxfp4/nvfp4/mxfp8 modes
        unsafe fn quantized_linear_forward(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            linear_bias: *const MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        /// Quantized linear forward with an optional post-qmm global scale.
        /// Used by: UnifiedLinear native-NVFP4 sidecar path.
        unsafe fn quantized_linear_forward_global_scale(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            global_scale: *const MlxArray,
            linear_bias: *const MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        /// SwiGLU MLP forward
        fn swiglu_mlp_forward(
            x: &MlxArray,
            gate_proj: &MlxArray,
            up_proj: &MlxArray,
            down_proj: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Report collected by the opt-in shapeless compile hardware audit.
        fn shapeless_compile_audit_report() -> String;

        /// `std::getenv(name)` in the bridge. Fills `value` and returns true
        /// when set (#2803).
        fn native_env_read(name: &str, value: &mut Vec<u8>) -> bool;

        /// `mlx::core::env::get_var(name, default_value)`, inside MLX (#2803).
        fn mlx_env_get_var_int(name: &str, default_value: i32) -> i32;

        /// Compiled SwiGLU activation with kernel fusion
        /// Uses mlx::core::compile(shapeless=true) like Python's @mx.compile
        /// output = silu(gate) * x
        fn compiled_swiglu_activation(gate: &MlxArray, x: &MlxArray) -> UniquePtr<MlxArray>;

        /// True when this backend has a port of [`fused_add3_layer_norm`],
        /// that is Metal or ROCm (issue #2069). Read from the kernel's port
        /// table, the one the launcher dispatches through.
        fn fused_add3_layer_norm_available() -> bool;

        /// Residual add fused with the next LayerNorm in one kernel launch:
        /// `x_out = (a + b) + x`, `h_out = layer_norm(x_out, weight, bias)`.
        /// Byte-identical to `compiled_add3` + `fast_layer_norm` on the same
        /// backend. Metal and ROCm, last dimension <= 6656; call it through
        /// [`crate::layers::residual_add3_layer_norm`], which checks both.
        /// Used by: Cohere2
        unsafe fn fused_add3_layer_norm(
            a: &MlxArray,
            b: &MlxArray,
            x: &MlxArray,
            weight: &MlxArray,
            bias: *const MlxArray,
            eps: f32,
            x_out: &mut UniquePtr<MlxArray>,
            h_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// Compiled three-way add `(a + b) + c` as one fused kernel.
        /// Byte-identical to two chained `add` calls (same association order);
        /// saves one dispatch and one barrier level per call.
        /// Used by: Cohere2
        fn compiled_add3(a: &MlxArray, b: &MlxArray, c: &MlxArray) -> UniquePtr<MlxArray>;

        /// Compiled GptOss SwiGLU activation with kernel fusion
        /// Matches mlx-lm gpt_oss.swiglu: clipped gate/up + sigmoid(1.702*gate).
        /// Used by: GptOss
        fn compiled_gpt_oss_swiglu_activation(
            x_linear: &MlxArray,
            x_glu: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Compiled relu_squared: square(maximum(x, 0)) — single fused kernel
        fn compiled_relu_squared(x: &MlxArray) -> UniquePtr<MlxArray>;

        /// Compiled silu: x * sigmoid(x) — single fused kernel
        fn compiled_silu(x: &MlxArray) -> UniquePtr<MlxArray>;

        /// Qwen4-Exp compiled hyper-connection graphs; preserve activation dtype.
        fn qwen4_hyper_activate(x: &MlxArray, count: i32) -> UniquePtr<MlxArray>;
        fn qwen4_hyper_gate(x: &MlxArray, count: i32) -> UniquePtr<MlxArray>;
        fn qwen4_hyper_mix(projected: &MlxArray, normed: &MlxArray) -> UniquePtr<MlxArray>;
        fn qwen4_hyper_inject(
            branch: &MlxArray,
            weights: &MlxArray,
            hyper: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// One Raon_mHC site of a decode step up to the branch input, as one
        /// compiled graph (issue #3458): the selector scaling, `h_pre`,
        /// `h_post`, the Helmert-chart residual mix `h_res`, and the
        /// aggregated branch input rounded once to the stream dtype. Same ops
        /// in the same order as the eager `models::raon_mhc` path, so the
        /// outputs are bit-identical. Fixed-shape compile: call it for
        /// single-position steps only.
        /// Used by: Raon1Mini, Raon1Nano (`RaonMhc::enter`)
        #[allow(clippy::too_many_arguments)]
        fn raon_mhc_route_aggregate(
            streams: &MlxArray,
            proj: &MlxArray,
            alpha: &MlxArray,
            bias: &MlxArray,
            eps: &MlxArray,
            post_factor: &MlxArray,
            basis: &MlxArray,
            basis_t: &MlxArray,
            chart0: &MlxArray,
            identity: &MlxArray,
            gamma: &MlxArray,
            x_out: &mut UniquePtr<MlxArray>,
            h_post_out: &mut UniquePtr<MlxArray>,
            h_res_out: &mut UniquePtr<MlxArray>,
        );

        /// The Raon_mHC write-back `h_res @ streams + h_post * branch` in
        /// float32, rounded once to the stream dtype, as one compiled graph
        /// (issue #3458). Bit-identical to the eager `raon_mhc::mix`.
        /// Used by: Raon1Mini, Raon1Nano (`RaonMhc::leave`)
        fn raon_mhc_mix(
            streams: &MlxArray,
            branch: &MlxArray,
            h_post: &MlxArray,
            h_res: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Explicit float32 RMS normalization and scale, rounded once to the input dtype.
        /// Matches Qwen4-Exp's compiled zero-centered normalization graph.
        fn compiled_scaled_rms_norm(
            x: &MlxArray,
            scale: &MlxArray,
            eps: f32,
        ) -> UniquePtr<MlxArray>;

        /// Compiled `gelu_approx`: despite the name, the exact erf GELU
        /// `x * 0.5 * (1 + erf(x / sqrt(2)))` (MLX `nn.gelu`), not MLX's tanh
        /// `nn.gelu_approx`. For the tanh form use `gelu_tanh` (#2423).
        /// Used by: tests only.
        fn compiled_gelu_approx(x: &MlxArray) -> UniquePtr<MlxArray>;

        /// Compiled tanh GELU evaluated in f32 and cast back: one fused kernel
        /// for the eager `gelu_tanh_f32` chain. Can differ from it by f32
        /// rounding (FMA contraction inside the fused kernel).
        /// Used by: `GeluActivation::TanhF32Compiled` (#2423).
        fn compiled_gelu_tanh_f32(x: &MlxArray) -> UniquePtr<MlxArray>;

        /// Whether the fused tanh-GELU kernel can run on this backend (Metal
        /// port #2857, CUDA port #2780): the default device is the GPU and the
        /// kernel has a port for it. Read from the kernel's port table, the one
        /// the dispatch reads. False on the CPU device and on ROCm, where the
        /// `compiled_gelu_tanh_f32` chain runs instead.
        fn fused_gelu_tanh_f32_available() -> bool;

        /// Whether the fused tanh-GELU kernel on this backend returns the bits
        /// the eager `gelu_tanh_f32` chain returns (#2780): true for the CUDA
        /// port with a GPU default device, whose body rounds each multiply and
        /// add on its own; false for the Metal port, which may contract a
        /// multiply-add, and wherever `fused_gelu_tanh_f32_available` is false.
        /// Used by: `GeluActivation::TanhF32`.
        fn fused_gelu_tanh_f32_matches_eager_bits() -> bool;

        /// tanh-approximate GELU as one 1-D elementwise JIT kernel (Metal or
        /// CUDA); throws when there is no port on this backend, so declare
        /// `-> Result` so cxx catches the throw at the FFI boundary (#2857).
        /// Used by: `GeluActivation::TanhF32Compiled`, and
        /// `GeluActivation::TanhF32` on CUDA.
        fn fused_gelu_tanh_f32(x: &MlxArray) -> Result<UniquePtr<MlxArray>>;

        /// Whether the fused absorbed-MLA decode kernel runs here (#3121): a
        /// GPU default device with a Metal port.
        fn mla_absorbed_decode_fused_available() -> bool;

        /// Absorbed single-query MLA attention in one partial pass plus a
        /// merge (#3121). `q_abs [B, H, 1, R]`, `q_pe [B, H, 1, P]`,
        /// `ckv [B, 1, S, R]`, `kpe [B, 1, S, P]`; returns `[B, H, 1, R]`.
        /// Throws off-Metal or outside the shape contract, so `-> Result`.
        /// Used by: `mla::decode::absorbed_attention`.
        fn mla_absorbed_decode_fused(
            q_abs: &MlxArray,
            q_pe: &MlxArray,
            ckv: &MlxArray,
            kpe: &MlxArray,
            scale: f32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Whether the quantized-latent variant of the fused absorbed-MLA
        /// decode kernel runs here (#3156): same rule as the dense one.
        fn mla_absorbed_decode_fused_quantized_available() -> bool;

        /// Whether the fused absorbed-MLA partial pass evaluates at this
        /// `(dtype, rank, rope)` on this device. A Metal pipeline's thread
        /// limit is fixed per chip when it compiles, and the partial pass
        /// always launches 1024 threads (an M1 Ultra caps it at 768 at rank
        /// 512), so the launcher runs it once on a one-key window and caches
        /// the answer per geometry. False wherever the kernel has no port.
        /// Used by: `mla::decode::fused_absorbed_decode`, `mla::default_absorbs`.
        fn mla_absorbed_decode_fused_supported(dtype: i32, rank: i32, rope: i32) -> bool;

        /// `mla_absorbed_decode_fused_supported` for the quantized variant,
        /// whose pipeline also depends on the rope window's and the scales'
        /// dtypes, the group size and the bit width.
        /// Used by: `mla::decode::fused_absorbed_decode_quantized`.
        fn mla_absorbed_decode_fused_quantized_supported(
            dtype: i32,
            kpe_dtype: i32,
            scales_dtype: i32,
            rank: i32,
            rope: i32,
            group_size: i32,
            bits: i32,
        ) -> bool;

        /// `mla_absorbed_decode_fused` over an affine-quantized latent window
        /// (#3156). `ckv_q [B, 1, S, R * bits / 32]` uint32, `scales` and
        /// `biases` `[B, 1, S, R / group_size]`, `kpe [B, 1, S, P]`; returns
        /// `[B, H, 1, R]` in the queries' dtype. Throws off-Metal, at a bit
        /// width other than 8 or outside the shape contract, so `-> Result`.
        /// Used by: `mla::decode::fused_absorbed_decode_quantized`.
        #[allow(clippy::too_many_arguments)]
        fn mla_absorbed_decode_fused_quantized(
            q_abs: &MlxArray,
            q_pe: &MlxArray,
            ckv_q: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            kpe: &MlxArray,
            scale: f32,
            group_size: i32,
            bits: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Whether the Inkling 2 Mini Metal kernels run here (#3359): a GPU
        /// default device with a Metal port.
        /// Used by: `inkling2_kernels::available`.
        fn inkling2_kernels_available() -> bool;

        /// Inkling 2 static short convolution in one kernel (#3359): see
        /// `inkling2_kernels::short_convolution`. `residual` may be null.
        /// Throws off-Metal or outside the shape contract, so `-> Result`.
        /// Used by: `inkling2_kernels::short_convolution`.
        #[allow(clippy::too_many_arguments)]
        unsafe fn inkling2_short_convolution(
            history: &MlxArray,
            weight: &MlxArray,
            x: &MlxArray,
            residual: *const MlxArray,
            output_dtype: i32,
            margin: i32,
            out: &mut UniquePtr<MlxArray>,
            next_history: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// Inkling 2 attention head preparation in one kernel (#3359): see
        /// `inkling2_kernels::prepare_attention_heads`. `-> Result` as above.
        /// Used by: `inkling2_kernels::prepare_attention_heads`.
        #[allow(clippy::too_many_arguments)]
        fn inkling2_prepare_attention_heads(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            r: &MlxArray,
            q_scale: &MlxArray,
            r_scale: &MlxArray,
            clip: f32,
            rel_clip: f32,
            eps: f32,
            q_out: &mut UniquePtr<MlxArray>,
            k_out: &mut UniquePtr<MlxArray>,
            v_out: &mut UniquePtr<MlxArray>,
            r_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// One grouped native-quantized expert projection over sorted routes
        /// (#3359): see `inkling2_kernels::grouped_expert_qmv`. `global_scale`
        /// may be null. `-> Result` as above.
        /// Used by: `inkling2_kernels::grouped_expert_qmv`.
        #[allow(clippy::too_many_arguments)]
        unsafe fn inkling2_grouped_expert_qmv(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            global_scale: *const MlxArray,
            experts: &MlxArray,
            source: &MlxArray,
            destination: &MlxArray,
            bits: i32,
            group_size: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Whether the row-invariant matvec can run (Metal default device).
        /// Used by: `row_invariant::available`.
        fn row_invariant_matvec_available() -> bool;

        /// Row-invariant dense `x [M, K] @ w [N, K]^T`, `M <= 16` (#3280):
        /// see `row_invariant::matvec`. `-> Result` as above.
        /// Used by: `row_invariant::matvec`.
        fn row_invariant_matvec(
            x: &MlxArray,
            w: &MlxArray,
            output_dtype: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Whether the row-invariant affine quantized product can run (Metal,
        /// GPU generation 15 and later). Used by: `row_invariant::quantized_available`.
        fn row_invariant_qmv_available() -> bool;

        /// Row-invariant affine quantized `x [.., K] @ w^T` (#4185): see
        /// `row_invariant::quantized`. `-> Result` as above.
        /// Used by: `row_invariant::quantized`.
        fn row_invariant_qmv(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            group_size: i32,
            bits: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Whether the multi-row CUDA gemv can run (CUDA default device, MLX's
        /// one-row gemv dispatch in place).
        /// Used by: `gemv_rows::available`.
        fn gemv_rows_available() -> bool;

        /// Dense `x [M, K] @ w [N, K]^T`, `M <= 16`, each row with the bytes
        /// of the one-row `matmul` (#3912): see `gemv_rows::product`.
        /// `-> Result` as above.
        /// Used by: `gemv_rows::product`.
        fn gemv_rows(x: &MlxArray, w: &MlxArray) -> Result<UniquePtr<MlxArray>>;

        /// Compiled GeGLU activation: gelu(gate) * x — single fused kernel
        /// Used by: legacy/tests for precise GeGLU
        fn compiled_geglu_activation(gate: &MlxArray, x: &MlxArray) -> UniquePtr<MlxArray>;

        /// Compiled GeGLU activation using Python MLX tanh-approx GELU.
        /// Used by: Gemma2, Gemma3, Gemma4 MLP and SwitchGeGLU layers
        fn compiled_geglu_approx_activation(gate: &MlxArray, x: &MlxArray) -> UniquePtr<MlxArray>;

        /// Compiled gelu_topk: sparse GELU with dynamic threshold — single fused kernel
        /// gelu_tanh(max(0, x - (mean + std * multiplier))) in the input dtype,
        /// matching mlx-lm's `gelu_topk` and Hugging Face (#2548).
        /// Used by: Gemma3n MLP layers with activation_sparsity > 0
        fn compiled_gelu_topk(x: &MlxArray, std_multiplier: f32) -> UniquePtr<MlxArray>;

        /// Compiled softcap: tanh(scores / cap) * cap.
        /// Used by: Gemma2 attention with logit softcapping
        fn compiled_softcap(scores: &MlxArray, cap: f32) -> UniquePtr<MlxArray>;

        /// Compiled clip_residual for float16 overflow prevention
        /// Used by: Gemma3 residual connections
        fn compiled_clip_residual(x: &MlxArray, y: &MlxArray) -> UniquePtr<MlxArray>;

        /// Compiled Snake activation `x + gain * sin(alpha * x)^2`, computed in
        /// f32 and returned in the dtype of `x`. `alpha` and `gain` broadcast
        /// against `x` and must not enlarge it.
        /// Used by: ACE-Music decoder (src/audio/snake.rs)
        fn compiled_snake(x: &MlxArray, alpha: &MlxArray, gain: &MlxArray) -> UniquePtr<MlxArray>;

        /// Compiled softcap SDPA: Q@K^T * scale -> softcap -> mask -> softmax -> @V
        /// Used by: Gemma2 attention with logit softcapping
        unsafe fn compiled_softcap_sdpa(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            softcap: f32,
            mask: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Compiled softcap SDPA with GQA: repeat_kv + attention
        /// Used by: Gemma2 attention (GQA + softcap)
        unsafe fn compiled_softcap_sdpa_gqa(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            softcap: f32,
            n_rep: i32,
            mask: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Compiled GELU MLP forward: down_proj(gelu(gate_proj(x)) * up_proj(x))
        /// Fuses entire MLP into a single compiled graph
        /// Used by: legacy/tests for precise GELU-gated MLP models
        unsafe fn compiled_gelu_mlp_forward(
            x: &MlxArray,
            gate_proj: &MlxArray,
            gate_scales: &MlxArray,
            gate_biases: *const MlxArray,
            up_proj: &MlxArray,
            up_scales: &MlxArray,
            up_biases: *const MlxArray,
            down_proj: &MlxArray,
            down_scales: &MlxArray,
            down_biases: *const MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        /// Compiled GELU-approx MLP forward:
        /// down_proj(gelu_approx(gate_proj(x)) * up_proj(x)).
        /// Used by: Gemma2, Gemma3, Gemma4 dense MLP
        unsafe fn compiled_gelu_approx_mlp_forward(
            x: &MlxArray,
            gate_proj: &MlxArray,
            gate_scales: &MlxArray,
            gate_biases: *const MlxArray,
            up_proj: &MlxArray,
            up_scales: &MlxArray,
            up_biases: *const MlxArray,
            down_proj: &MlxArray,
            down_scales: &MlxArray,
            down_biases: *const MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        /// Compiled GELU-approx MLP forward with per-projection NVFP4
        /// global-scale sidecars folded into the fused graph (issues
        /// #698/#705).
        /// The gate scale is applied to the gate product before the GeGLU
        /// activation, the up scale on the up product, and the down scale on
        /// the fused output, each reproducing `apply_global_scale`
        /// (`astype(multiply(out, s), out.dtype())`) so the result is
        /// bit-identical to the op-at-a-time sidecar path. Native NVFP4
        /// prefill uses a shape-specific compiled graph so MLX can keep the
        /// prefill qmm kernel while fusing the sidecar folds. A null scale
        /// pointer means no multiply for that projection. NVFP4 carries no
        /// quant biases, so no bias operands are passed.
        /// Used by: Gemma4 dense MLP loaded from ModelOpt NVFP4 triplets
        #[allow(clippy::too_many_arguments)]
        unsafe fn compiled_gelu_approx_mlp_forward_global_scale(
            x: &MlxArray,
            gate_proj: &MlxArray,
            gate_scales: &MlxArray,
            up_proj: &MlxArray,
            up_scales: &MlxArray,
            down_proj: &MlxArray,
            down_scales: &MlxArray,
            gate_global_scale: *const MlxArray,
            up_global_scale: *const MlxArray,
            down_global_scale: *const MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        /// Exact architecture-specific FP4 target images carried by this
        /// binary. Kept separate from linked kernel-family symbols so reduced
        /// builds and missing optional entry points have different reasons.
        fn fp4_compiled_target_mask() -> u64;
        fn fp4_kernel_symbol_mask() -> u64;
        /// Version of the cuBLASLt library loaded at run time, 0 without CUDA.
        fn cublaslt_version() -> u64;
        fn fp4_trace_execution_mask() -> u64;
        fn fp4_trace_reset_execution_mask();

        /// Opt-in W4A4 NVFP4 GeGLU MLP for decode on CUDA compute capability
        /// 10.x (on by default there; `MLXCEL_NVFP4_W4A4_MLP=0` turns it off): static-scale FP4 activations, gate
        /// and up stacked into one plane (gate rows first) as one block-scaled
        /// FP4 GEMM, GELU x up fused into the down
        /// projection's quantization, and `alpha` (input_scale x
        /// weight_scale_2) in each GEMM's epilogue. Errors on a build without
        /// the CUDA backend or on a shape the kernels do not take.
        fn nvfp4_w4a4_gelu_mlp(
            x: &MlxArray,
            gate_up_w: &MlxArray,
            gate_up_scales: &MlxArray,
            down_w: &MlxArray,
            down_scales: &MlxArray,
            input_scale_gate_up: &MlxArray,
            input_scale_down: &MlxArray,
            alpha_gate_up: &MlxArray,
            alpha_down: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Fused NVFP4 MoE experts on CUDA compute capability 12.x
        /// (lablup/mlxcel#4390): `x` [T, H] bf16|f16, `topk_ids` and
        /// `topk_weights` [T, K], per-expert gate/up [E, I, H/8] and down
        /// [E, H, I/8] uint32 weights with e4m3 block scales, per-expert global
        /// scales `gs_*` [E] f32, per-layer static input scales `in13`/`in2`
        /// [1] f32, `activation` 0 = GeGLU-tanh, 1 = SwiGLU. Returns [T, H]
        /// with the top-k weighted sum done in f32. Errors on a build without
        /// the CUDA backend, on a device that is not 12.x, or on a shape,
        /// dtype or range the op does not take; callers fall back to the
        /// unfused path. Reads no environment variable.
        fn fused_moe_nvfp4(
            x: &MlxArray,
            topk_ids: &MlxArray,
            topk_weights: &MlxArray,
            w_gate: &MlxArray,
            w_gate_scales: &MlxArray,
            w_up: &MlxArray,
            w_up_scales: &MlxArray,
            w_down: &MlxArray,
            w_down_scales: &MlxArray,
            gs_gate: &MlxArray,
            gs_up: &MlxArray,
            gs_down: &MlxArray,
            in13: &MlxArray,
            in2: &MlxArray,
            activation: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// True when this build carries the fused MoE kernels and the
        /// default GPU is compute capability 12.x. Always false off CUDA.
        fn fused_moe_nvfp4_available() -> bool;

        fn precision_qmm(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            mx: bool,
            enabled: bool,
            phase: &str,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Sorted MXFP4 expert projection with group-32 dynamic activation
        /// quantization and native block-scaled grouped GEMM. `x` is `[P, K]`,
        /// `sorted_ids` is `[P]`, and weight/scales are `[E, N, K/8]` /
        /// `[E, N, K/32]`. Returns `[P, N]` in the same sorted order. The op
        /// does not read routing metadata on the host and does not apply the
        /// model's per-expert linear bias.
        /// Used by: the shared SwitchLinear routed adapter and GPT-OSS's
        /// custom bias-carrying expert adapter.
        fn grouped_mxfp4_qmm(
            x: &MlxArray,
            sorted_ids: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// True when the build and default GPU carry an exact grouped MXFP4
        /// kernel image.
        fn grouped_mxfp4_qmm_available() -> bool;

        /// Compiled GeGLU SwitchGLU MLP forward for quantized MoE experts.
        /// Wraps three `gather_qmm` calls (gate/up/down) plus a tanh-approx
        /// GeGLU activation into a single `mx::core::compile` window so
        /// MLX can schedule gate/up in parallel and fuse the intermediate
        /// element-wise ops. Only the no-sort path is fused; callers
        /// should fall back to separate `gather_qmm` calls when
        /// `sorted_indices == true` (prefill).
        /// Used by: Gemma 4 26B-a4b SwitchGeGLU experts (decode)
        unsafe fn compiled_switch_qgeglu_forward(
            x: &MlxArray,
            gate_w: &MlxArray,
            gate_s: &MlxArray,
            gate_b: *const MlxArray,
            up_w: &MlxArray,
            up_s: &MlxArray,
            up_b: *const MlxArray,
            down_w: &MlxArray,
            down_s: &MlxArray,
            down_b: *const MlxArray,
            rhs_indices: &MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        /// Compiled SwiGLU MLP forward for non-quantized (FP16/BF16) weights
        /// Fuses gate_proj + silu + up_proj + multiply + down_proj into compiled graph
        /// Used by: Llama, Qwen2, Qwen3, Mistral and other SwiGLU FP models
        unsafe fn compiled_swiglu_mlp_forward_fp16(
            x: &MlxArray,
            gate_weight: &MlxArray,
            up_weight: &MlxArray,
            down_weight: &MlxArray,
            gate_bias: *const MlxArray,
            up_bias: *const MlxArray,
            down_bias: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Compiled GELU MLP forward for non-quantized (FP16/BF16) weights:
        /// `down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))`, the tanh GeGLU
        /// compiled, the matmuls eager (#2548; erf before).
        /// Used by: Gemma v1, Gemma4 dense MLP and the Gemma4 assistant drafter
        unsafe fn compiled_gelu_mlp_forward_fp16(
            x: &MlxArray,
            gate_weight: &MlxArray,
            up_weight: &MlxArray,
            down_weight: &MlxArray,
            gate_bias: *const MlxArray,
            up_bias: *const MlxArray,
            down_bias: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Gemma3n dense MLP forward for non-quantized bf16 language MLP weights:
        /// cast input to bf16, run gate/up + gelu_approx or gelu_topk + down,
        /// then cast back to bf16. Preserves the Gemma3n precision policy
        /// while avoiding several Rust↔C++ bridge round-trips per layer.
        /// Used by: Gemma3n bf16 language MLP decode path
        unsafe fn gemma3n_mlp_forward(
            x: &MlxArray,
            gate_weight: &MlxArray,
            up_weight: &MlxArray,
            down_weight: &MlxArray,
            gate_bias: *const MlxArray,
            up_bias: *const MlxArray,
            down_bias: *const MlxArray,
            activation_sparsity: f32,
            std_multiplier: f32,
        ) -> UniquePtr<MlxArray>;

        /// Full transformer layer forward (maximum FFI reduction)
        unsafe fn transformer_layer_forward(
            x: &MlxArray,
            attn_norm_weight: &MlxArray,
            q_proj: &MlxArray,
            k_proj: &MlxArray,
            v_proj: &MlxArray,
            o_proj: &MlxArray,
            ffn_norm_weight: &MlxArray,
            gate_proj: &MlxArray,
            up_proj: &MlxArray,
            down_proj: &MlxArray,
            kv_cache_k: *const MlxArray,
            kv_cache_v: *const MlxArray,
            n_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            rope_theta: f32,
            rope_offset: i32,
            norm_eps: f32,
        ) -> UniquePtr<MlxArray>;

        // Advanced indexing operations.
        /// Take elements along axis using indices
        fn take(a: &MlxArray, indices: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// Gather elements using multi-dimensional indexing (MLX's
        /// `gather(a, indices, axes, slice_sizes)`). The op layer's checks
        /// on the axes, the slice sizes and the index arrays surface as an
        /// `Err` instead of aborting across the FFI boundary.
        ///
        /// # Safety
        ///
        /// Every pointer in `indices` must point to a live `MlxArray`.
        unsafe fn gather(
            a: &MlxArray,
            indices: &[*const MlxArray],
            axes: &[i32],
            slice_sizes: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        /// Take along axis (like numpy.take_along_axis)
        fn take_along_axis(a: &MlxArray, indices: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// Put along axis (scatter update)
        fn put_along_axis(
            a: &MlxArray,
            indices: &MlxArray,
            values: &MlxArray,
            axis: i32,
        ) -> UniquePtr<MlxArray>;

        /// Tile/repeat array
        fn tile(a: &MlxArray, reps: &[i32]) -> UniquePtr<MlxArray>;

        /// Repeat array along axis
        fn repeat(a: &MlxArray, repeats: i32, axis: i32) -> UniquePtr<MlxArray>;

        /// Stack arrays along new axis
        unsafe fn stack(arrays: &[*const MlxArray], axis: i32) -> UniquePtr<MlxArray>;

        /// Concatenate arrays along existing axis
        unsafe fn concatenate(arrays: &[*const MlxArray], axis: i32) -> UniquePtr<MlxArray>;

        /// Create range of f32 values
        fn arange_f32(start: f32, stop: f32, step: f32) -> UniquePtr<MlxArray>;

        /// Create range of i32 values
        fn arange_i32(start: i32, stop: i32, step: i32) -> UniquePtr<MlxArray>;

        /// `[0, stop)` as uint32 in one node, the dtype MLX's gather ops use
        /// for indices (so passing it adds no cast node).
        fn arange_u32(stop: i32) -> UniquePtr<MlxArray>;

        // Logical operations.
        /// Element-wise logical NOT
        fn logical_not(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise logical AND
        fn logical_and(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise logical OR
        fn logical_or(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// All along axis
        fn all_axis(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Any along axis
        fn any_axis(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Test-only. One reduction over several axes at once, in MLX's native
        /// dtype: `op` 0 sum, 1 prod, 2 any, 3 all. The per-axis functions
        /// take one axis, which never reaches a backend's multi-axis row
        /// reduction (`reduce_output_dtype_tests.rs`). Errors on another `op`.
        fn reduce_axes_probe_for_test(
            a: &MlxArray,
            op: i32,
            axes: &[i32],
            keepdims: bool,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Greater than or equal comparison
        fn greater_equal(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Less than or equal comparison
        fn less_equal(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Not equal comparison
        fn not_equal(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        // Activation functions.
        /// SiLU (Swish) activation: x * sigmoid(x)
        fn silu(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// GELU activation
        fn gelu(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Exact erf GELU despite the name: `x * 0.5 * (1 + erf(x / sqrt(2)))`,
        /// MLX `nn.gelu`. NOT MLX `nn.gelu_approx` / `nn.GELU(approx="precise")`,
        /// which are the tanh form (`gelu_tanh`). See
        /// `mlxcel_core::utils::GeluActivation` for an explicit selector (#2423).
        fn gelu_approx(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// tanh-approximate GELU in the input dtype: MLX `nn.gelu_approx` /
        /// `nn.GELU(approx="precise" | "tanh")`, built on the C++
        /// `gelu_tanh_approx` helper the fused GeGLU kernels use.
        fn gelu_tanh(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// tanh-approximate GELU evaluated in f32 and cast back to the input
        /// dtype (Hugging Face `gelu_pytorch_tanh` as the SigLIP, Molmo2 and
        /// Qwen3-VL encoders compute it).
        fn gelu_tanh_f32(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// ReLU activation
        fn relu(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Leaky ReLU activation
        fn leaky_relu(a: &MlxArray, negative_slope: f32) -> UniquePtr<MlxArray>;

        // Sorting and searching.
        /// Find insertion indices in a sorted one-dimensional sequence.
        ///
        /// Returns uint32 indices with the same shape as `values`. When
        /// `right` is false, equal values are inserted before existing
        /// entries; when true, they are inserted after existing entries.
        fn searchsorted(
            sorted_sequence: &MlxArray,
            values: &MlxArray,
            right: bool,
        ) -> UniquePtr<MlxArray>;

        /// Argsort along axis
        fn argsort(a: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// Argpartition along axis
        fn argpartition(a: &MlxArray, kth: i32, axis: i32) -> UniquePtr<MlxArray>;

        /// Argmin along axis
        fn argmin(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Top-k elements along axis
        fn topk(a: &MlxArray, k: i32, axis: i32) -> UniquePtr<MlxArray>;

        /// Sort along axis
        fn sort(a: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// Partition along axis
        fn partition(a: &MlxArray, kth: i32, axis: i32) -> UniquePtr<MlxArray>;

        // Cumulative operations
        /// Cumulative max along axis
        fn cummax(a: &MlxArray, axis: i32, reverse: bool, inclusive: bool) -> UniquePtr<MlxArray>;

        /// Cumulative min along axis
        fn cummin(a: &MlxArray, axis: i32, reverse: bool, inclusive: bool) -> UniquePtr<MlxArray>;

        /// Cumulative product along axis
        fn cumprod(a: &MlxArray, axis: i32, reverse: bool, inclusive: bool) -> UniquePtr<MlxArray>;

        // Scatter operations
        /// Assigning scatter with one index array per entry of `axes` (MLX's
        /// `scatter(a, indices, updates, axes)`, the general `Scatter`
        /// primitive). The op layer's shape, axis and dtype checks surface as
        /// an `Err`. Test-only entry point: no model path uses it;
        /// `index_bounds_tests.rs` drives `Scatter::eval_gpu` with five to
        /// eight index arrays through it.
        ///
        /// # Safety
        ///
        /// Every pointer in `indices` must point to a live `MlxArray`.
        unsafe fn scatter_indices(
            a: &MlxArray,
            indices: &[*const MlxArray],
            updates: &MlxArray,
            axes: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        /// Scatter updates into array at indices
        fn scatter(
            a: &MlxArray,
            indices: &MlxArray,
            updates: &MlxArray,
            axis: i32,
        ) -> UniquePtr<MlxArray>;

        /// Scatter add updates into array at indices
        fn scatter_add(
            a: &MlxArray,
            indices: &MlxArray,
            updates: &MlxArray,
            axis: i32,
        ) -> UniquePtr<MlxArray>;

        /// Scatter max updates into array at indices
        fn scatter_max(
            a: &MlxArray,
            indices: &MlxArray,
            updates: &MlxArray,
            axis: i32,
        ) -> UniquePtr<MlxArray>;

        /// Scatter min updates into array at indices
        fn scatter_min(
            a: &MlxArray,
            indices: &MlxArray,
            updates: &MlxArray,
            axis: i32,
        ) -> UniquePtr<MlxArray>;

        /// Scatter multiply updates into array at indices
        fn scatter_prod(
            a: &MlxArray,
            indices: &MlxArray,
            updates: &MlxArray,
            axis: i32,
        ) -> UniquePtr<MlxArray>;

        // Bitwise operations
        /// Bitwise AND
        fn bitwise_and(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Bitwise OR
        fn bitwise_or(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Bitwise XOR
        fn bitwise_xor(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Left shift
        fn left_shift(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Right shift
        fn right_shift(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        // Linear algebra
        /// Tensor dot product
        fn tensordot(a: &MlxArray, b: &MlxArray, axes: i32) -> UniquePtr<MlxArray>;

        /// Inner product
        fn inner(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Outer product
        fn outer(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Matrix trace
        fn trace(a: &MlxArray, offset: i32, axis1: i32, axis2: i32) -> UniquePtr<MlxArray>;

        /// Roll (circular shift) along axis
        fn roll(a: &MlxArray, shift: i32, axis: i32) -> UniquePtr<MlxArray>;

        /// Replace NaN/Inf with specified values
        fn nan_to_num(
            a: &MlxArray,
            nan_val: f32,
            posinf_val: f32,
            neginf_val: f32,
        ) -> UniquePtr<MlxArray>;

        /// Stop gradient (for autograd)
        fn stop_gradient(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// 2D convolution
        fn conv2d(
            input: &MlxArray,
            weight: &MlxArray,
            stride_h: i32,
            stride_w: i32,
            padding_h: i32,
            padding_w: i32,
            dilation_h: i32,
            dilation_w: i32,
            groups: i32,
        ) -> UniquePtr<MlxArray>;

        /// Fallible 2D convolution.
        ///
        /// Same effect as [`conv2d`], but declared `-> Result` so cxx catches
        /// any MLX C++ exception at the FFI boundary and returns it as a Rust
        /// `Err` instead of letting it cross uncaught and abort the process.
        /// MLX validates conv shapes eagerly at graph-build time, so a shape
        /// mismatch (e.g. input/weight channel mismatch) throws at op
        /// construction (not only at eval); this variant catches that. Used on
        /// the audio-encoder conv path whose input shapes derive from the
        /// runtime audio length.
        fn try_conv2d(
            input: &MlxArray,
            weight: &MlxArray,
            stride_h: i32,
            stride_w: i32,
            padding_h: i32,
            padding_w: i32,
            dilation_h: i32,
            dilation_w: i32,
            groups: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// 2D average pooling
        /// Used by: VisionModule (Gemma3 AvgPool projector)
        fn avg_pool2d(
            input: &MlxArray,
            kernel_h: i32,
            kernel_w: i32,
            stride_h: i32,
            stride_w: i32,
            padding_h: i32,
            padding_w: i32,
        ) -> UniquePtr<MlxArray>;

        // MoE (Mixture of Experts) operations.
        /// Gather matrix multiply for MoE
        /// sorted_indices: if true, lhs_indices are pre-sorted for better memory access
        unsafe fn gather_mm(
            a: &MlxArray,
            b: &MlxArray,
            lhs_indices: *const MlxArray,
            rhs_indices: *const MlxArray,
            sorted_indices: bool,
        ) -> UniquePtr<MlxArray>;

        /// Gather quantized matrix multiply for MoE
        /// sorted_indices: if true, lhs_indices are pre-sorted for better memory access
        ///
        /// `global_scale` (nullable) is MLX's per-expert NVFP4 tensor scale:
        /// an f32 array shaped like `w.shape[:-2]` that the kernels fold into
        /// the dequantization as `global_scale / (448 * 6)`. MLX accepts it
        /// only for `nvfp4`, with `rhs_indices` present, on a GPU stream, and
        /// throws otherwise, so a caller that passes one validates all three
        /// at load (`SwitchLinear::from_stacked_parts`, issue #2351). Every
        /// other caller passes null.
        unsafe fn gather_qmm(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            lhs_indices: *const MlxArray,
            rhs_indices: *const MlxArray,
            transpose: bool,
            group_size: i32,
            bits: i32,
            sorted_indices: bool,
            mode: &str,
            global_scale: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Direct quantized matrix multiplication
        /// y = x @ dequantize(w, scales, biases).T if transpose else x @ dequantize(w, scales, biases)
        unsafe fn quantized_matmul(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            transpose: bool,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        /// Dequantize quantized weights to full precision
        /// biases: nullable for mxfp4/nvfp4/mxfp8 modes
        ///
        /// `biases` is normalized to row-contiguous before the call. MLX's
        /// Metal dequantize path miscomputes silently on a strided `biases`,
        /// so callers may pass a sliced or otherwise strided view safely; see
        /// the comment on the `dequantize` shim in `cpp/mlx_cxx_bridge.cpp`.
        unsafe fn dequantize(
            w: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        // Embedding.
        /// Embedding lookup (same as take along axis 0)
        fn embedding(weight: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray>;

        /// Quantized embedding lookup with dequantization
        /// biases: nullable for mxfp4/nvfp4/mxfp8 modes
        unsafe fn quantized_embedding(
            weight: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            indices: &MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        // Fast operations (using MLX fast kernels).
        /// Fast RoPE using MLX fast kernel
        fn fast_rope(
            x: &MlxArray,
            dims: i32,
            traditional: bool,
            base: f32,
            scale: f32,
            offset: i32,
        ) -> UniquePtr<MlxArray>;

        /// Fast RoPE with custom frequencies (for Yarn RoPE)
        fn fast_rope_with_freqs(
            x: &MlxArray,
            dims: i32,
            traditional: bool,
            scale: f32,
            offset: i32,
            freqs: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// RoPE with one offset per batch row: MLX's array-offset
        /// `fast::rope`, `offsets` an int32 `[B]` array (issue #3665).
        fn fast_rope_offsets(
            x: &MlxArray,
            dims: i32,
            traditional: bool,
            base: f32,
            scale: f32,
            offsets: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// [`fast_rope_offsets`] against a frequency table (no base).
        fn fast_rope_offsets_with_freqs(
            x: &MlxArray,
            dims: i32,
            traditional: bool,
            scale: f32,
            offsets: &MlxArray,
            freqs: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Compiled ProportionalRoPE: mirrors mlx-lm's full-head RoPE call
        /// with an `inf` frequency tail inside one `mx::core::compile`
        /// graph. Only valid when `rotated_dims > 0` and the input's last
        /// dim equals `head_dim`; callers must short-circuit the trivial /
        /// tail cases. Offset flows through as a scalar array inside the
        /// compile so per-step recompilation is avoided.
        fn compiled_proportional_rope(
            x: &MlxArray,
            freqs: &MlxArray,
            head_dim: i32,
            rotated_dims: i32,
            offset: i32,
        ) -> UniquePtr<MlxArray>;

        /// Compiled Sapiens2 packed 2D RoPE.
        ///
        /// # Safety
        ///
        /// `x` must be floating point rank-4 `[B, heads, tokens, head_dim]`
        /// with a nonzero even `head_dim`. `sin` and `cos` must be float32
        /// arrays shaped `[1, 1, tokens, 2, head_dim / 2]` and
        /// `[1, 1, tokens, 1, head_dim / 2]`, respectively.
        unsafe fn compiled_sapiens2_rope(
            x: &MlxArray,
            sin: &MlxArray,
            cos: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// SAM Objects x * (1 + scale) + shift, with checked broadcasting/dtypes.
        fn compiled_objects_modulate(
            x: &MlxArray,
            scale: &MlxArray,
            shift: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// SAM Objects x + h * gate; checks broadcasting into x and matching dtypes.
        fn compiled_objects_gated_residual(
            x: &MlxArray,
            h: &MlxArray,
            gate: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// SAM Objects/DINO exact erf GELU with weak scalars in input dtype.
        /// Used by: SAM 3D Objects / DINOv2 policy encoder, LLaDA-Image
        /// (SigVQ `nn.gelu`).
        fn compiled_objects_gelu(x: &MlxArray) -> Result<UniquePtr<MlxArray>>;

        /// SAM Objects tanh GELU with the upstream Power(x, 3) primitive.
        /// Used by: SAM 3D Objects, LLaDA-Image (QueryFormer and text
        /// projection `nn.gelu_approx`), IDOL (every transformer MLP).
        fn compiled_objects_gelu_tanh(x: &MlxArray) -> Result<UniquePtr<MlxArray>>;

        /// Objects-only bundled MoGe focal solver, eager initialization plus 30
        /// compiled steps. Checks F32 UV[B,N,2]/XYZ[B,N,3]; returns F32[B,2]
        /// columns focal, shift. Mask/degenerate fallback belongs to the caller.
        fn compiled_objects_focal_shift(
            uv: &MlxArray,
            xyz: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Diagnostic initial plus 30 states from the identical solver graph.
        /// F32[31,B,7]: shift, lambda, done, cost, gradient, Hessian, focal.
        /// Bool done is cast only for this diagnostic output.
        fn objects_focal_shift_states_for_test(
            uv: &MlxArray,
            xyz: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// SAM Objects F32 head normalization with a cast back to input dtype.
        /// Expects BNHW x and HW gamma of the same floating dtype.
        fn compiled_objects_head_norm(
            x: &MlxArray,
            gamma: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Compiled Gemma 4 Q-path with proportional RoPE:
        /// `reshape → fast::rms_norm → transpose → full-head ProportionalRoPE`
        /// folded into one compile window. `q_proj_out` is shaped
        /// `[B, L, n_heads * head_dim]` (output of `q_proj`). Applies only to
        /// Gemma 4 full-attention layers.
        fn compiled_q_path_proportional(
            q_proj_out: &MlxArray,
            q_norm_weight: &MlxArray,
            freqs: &MlxArray,
            rms_eps: f32,
            n_heads: i32,
            head_dim: i32,
            rotated_dims: i32,
            offset: i32,
        ) -> UniquePtr<MlxArray>;

        /// Compiled Gemma 4 per-layer-input-gate chain (e2b / e4b
        /// variants): `gate_proj → gelu_approx → mul(per_layer) →
        /// proj → post_norm → add(after_ffn)` in one compile window.
        /// Falls back to op-at-a-time inside C++ when the quantized
        /// config is not affine / gs=64 / bits=4 with biases. The optional
        /// `gate_global_scale` / `proj_global_scale` sidecars (issue #698,
        /// NVFP4) are folded into that fallback: the gate scale before the
        /// GeGLU activation and the proj scale on the projected output. A
        /// null scale pointer means no multiply for that projection.
        #[allow(clippy::too_many_arguments)]
        unsafe fn compiled_per_layer_input_gate(
            after_ffn: &MlxArray,
            per_layer_input: &MlxArray,
            gate_w: &MlxArray,
            gate_s: &MlxArray,
            gate_b: *const MlxArray,
            proj_w: &MlxArray,
            proj_s: &MlxArray,
            proj_b: *const MlxArray,
            post_norm_w: &MlxArray,
            gate_global_scale: *const MlxArray,
            proj_global_scale: *const MlxArray,
            post_norm_eps: f32,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        /// Fast RMS norm using MLX fast kernel
        fn fast_rms_norm(x: &MlxArray, weight: &MlxArray, eps: f32) -> UniquePtr<MlxArray>;

        /// Fast RMS norm without a learnable scale
        fn fast_rms_norm_no_weight(x: &MlxArray, eps: f32) -> UniquePtr<MlxArray>;

        /// Fast layer norm using MLX fast kernel
        unsafe fn fast_layer_norm(
            x: &MlxArray,
            weight: *const MlxArray,
            bias: *const MlxArray,
            eps: f32,
        ) -> UniquePtr<MlxArray>;

        /// Test-only (issue #2619): the gradient of `fast_rms_norm(x,
        /// weight, eps)` with respect to input `wrt` (0 = x, 1 = weight)
        /// under cotangent `cotan`, through MLX's `vjp`, so the backend's
        /// `RMSNormVJP` primitive runs. Any other `wrt` is an `Err`. No model
        /// path uses it; `tests/rocm_hip_grid_clamp.rs` drives the ROCm VJP
        /// launch through it.
        fn fast_rms_norm_vjp_for_test(
            x: &MlxArray,
            weight: &MlxArray,
            cotan: &MlxArray,
            eps: f32,
            wrt: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Test-only (issue #2619): the gradient of `fast_layer_norm(x,
        /// weight, bias, eps)` with respect to input `wrt` (0 = x, 1 =
        /// weight, 2 = bias) under cotangent `cotan`, through MLX's `vjp`
        /// (the `LayerNormVJP` primitive). Any other `wrt` is an `Err`.
        /// A null `weight` (issue #2632) normalizes without one, and `wrt`
        /// 1 is then an `Err`.
        ///
        /// # Safety
        ///
        /// `weight` is null or points to a live `MlxArray` for the call.
        unsafe fn fast_layer_norm_vjp_for_test(
            x: &MlxArray,
            weight: *const MlxArray,
            bias: &MlxArray,
            cotan: &MlxArray,
            eps: f32,
            wrt: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Dtype code SDPA over `q`, `k` and `v` attends in: `result_type(q,
        /// k, v)` under this backend's promotion table, which is the dtype
        /// MLX casts the three to before it picks a kernel. A bf16 query over
        /// fp16 K/V gives float32 (issue #2422).
        fn sdpa_attention_dtype(q: &MlxArray, k: &MlxArray, v: &MlxArray) -> i32;

        /// Fast scaled dot product attention using MLX fast kernel
        unsafe fn fast_scaled_dot_product_attention(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            mask: *const MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Fast SDPA with optional attention sinks: an extra per-head logit added to the softmax denominator, with no value row
        /// Used by: GptOss, Laguna, DeepSeekV4, FalconOcr, MiMoV2Flash, OpenAIPrivacyFilter, HyV4
        #[allow(clippy::too_many_arguments)]
        unsafe fn fast_scaled_dot_product_attention_with_sinks(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            mask: *const MlxArray,
            sinks: *const MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        fn try_cuda_causal_row_products(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// SDPA with explicit causal masking for prefill
        #[rust_name = "ffi_fast_scaled_dot_product_attention_causal"]
        fn fast_scaled_dot_product_attention_causal(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Fused paged-attention decode Metal kernel (epic #116 Phase 6, #123).
        ///
        /// Reads scattered KV blocks directly out of the global pool via the
        /// block table, with no separate gather copy. `q` is `[B, Hq, 1, D]`
        /// f32; `k_pool` / `v_pool` are the layer's pool tensors
        /// `[num_blocks, block_size, Hkv, D]` f16. The metadata are i32 arrays:
        /// `rows` is every sequence's physical pool rows concatenated in
        /// block-table order, `row_offsets` (`[B + 1]`) the start of each
        /// sequence's rows, and `logical_starts` / `visible_lens` (`[B]`) bound
        /// each sequence's visible window. Returns `[B, Hq, 1, D]` f32.
        ///
        /// `num_splits_override` selects the `NumSplits` launch shape chosen by
        /// the autotuner (issue #906). `0` keeps the threadgroup-memory budget
        /// ceiling, which is exactly the pre-#906 behavior; out-of-range values
        /// clamp back to the ceiling, so a stale cached tactic can never
        /// produce an infeasible launch.
        /// Paged-attention decode launcher.
        ///
        /// Returns `Err` instead of ending the process when the GPU backend has
        /// no custom kernel port (issue #1803): the C++ launcher throws and cxx
        /// turns that into an `Err` here, which a `noexcept` extern could not
        /// do. mlxcel's own callers gate on
        /// [`paged_attention_decode_available`] (or the all-kernels
        /// [`paged_attention_kernels_available`]) and never reach it.
        fn paged_attention_decode(
            q: &MlxArray,
            k_pool: &MlxArray,
            v_pool: &MlxArray,
            rows: &MlxArray,
            row_offsets: &MlxArray,
            logical_starts: &MlxArray,
            visible_lens: &MlxArray,
            scale: f32,
            num_splits_override: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Largest feasible `NumSplits` for a head dimension (issue #906).
        ///
        /// The autotuner enumerates its candidate set from this so the C++
        /// launcher stays the single source of truth for the threadgroup-memory
        /// and thread-count budgets.
        fn paged_attention_num_splits_cap(dim: i32) -> i32;

        /// Paged-attention decode v2 partial kernel (issue #898).
        ///
        /// Cross-CTA split-KV over a CSR page table: one CTA per `(chunk, kv
        /// head, q-head group)` computes an online-softmax partial over its
        /// chunk. `q` is `[B, Hq, 1, D]` f32 and the pools are `[num_blocks,
        /// page_size, Hkv, D]` f16, as in v1. `indices` / `indptr` /
        /// `last_page_len` / `first_page_offset` are the CSR view of the batch;
        /// `request_indices` / `kv_tile_indices` / `params` (`params[0] =
        /// pages_per_chunk`) come from [`crate::paged_v2::PagedDecodePlan`].
        ///
        /// Writes `partial_v_out` `[num_chunks, Hq, D]` f32 and `lse_out`
        /// `[num_chunks, Hq]` f32. The LSE is in **log2 units**. When the plan
        /// emitted one chunk per request, `partial_v_out` is already the final
        /// answer and reshapes to `[B, Hq, 1, D]`.
        fn paged_attention_decode_v2_partial(
            q: &MlxArray,
            k_pool: &MlxArray,
            v_pool: &MlxArray,
            indices: &MlxArray,
            indptr: &MlxArray,
            last_page_len: &MlxArray,
            first_page_offset: &MlxArray,
            request_indices: &MlxArray,
            kv_tile_indices: &MlxArray,
            params: &MlxArray,
            scale: f32,
            partial_v_out: &mut UniquePtr<MlxArray>,
            lse_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// Variable-length attention-state merge kernel (issue #898).
        ///
        /// Merges `v_in` `[N, H, D]` f32 (each partial already normalized by
        /// its own softmax denominator) and `lse_in` `[N, H]` f32 (log2 units)
        /// into `[M, H, D]` / `[M, H]`, where output row `o` covers partial
        /// rows `[o_indptr[o], o_indptr[o + 1])`. Deliberately paging-agnostic:
        /// the cascade-attention issue #903 reuses it unchanged.
        /// Merge partial paged-attention states.
        ///
        /// Returns `Err` instead of ending the process when the GPU backend has
        /// no custom kernel port (issue #1803): the C++ launcher throws and cxx
        /// turns that into an `Err` here, which a `noexcept` extern could not
        /// do. mlxcel's own callers gate on [`paged_attention_merge_available`]
        /// or [`paged_attention_kernels_available`] and never reach it.
        fn paged_attention_merge_states(
            v_in: &MlxArray,
            lse_in: &MlxArray,
            o_indptr: &MlxArray,
            v_out: &mut UniquePtr<MlxArray>,
            lse_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// Whether [`paged_decode_split`] takes this query and pool pair:
        /// CUDA, head dim 256 or 512, whole GQA groups, a bf16, f16 or f32
        /// query and a pool of the same dtype, a 16-bit pool under an f32
        /// query, or FP8 E4M3 bytes.
        fn paged_decode_split_eligible(q: &MlxArray, k_pool: &MlxArray, v_pool: &MlxArray) -> bool;

        /// Single-query paged decode attention on CUDA, the paged
        /// counterpart of the dense SDPA overlay's split/combine kernels.
        /// Reads the v2 CSR page table and returns `[B, Hq, 1, D]` in `q`'s
        /// dtype. `scale` carries an FP8 pool's K scale as for v2; its V
        /// scale stays with the caller.
        #[allow(clippy::too_many_arguments)]
        fn paged_decode_split(
            q: &MlxArray,
            k_pool: &MlxArray,
            v_pool: &MlxArray,
            indices: &MlxArray,
            indptr: &MlxArray,
            last_page_len: &MlxArray,
            first_page_offset: &MlxArray,
            scale: f32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// True when the resolved GPU backend has ports of all three
        /// paged-attention kernels: the v1 decode kernel, the v2 partial kernel
        /// and the merge kernel. Answered from the kernels' own `KernelPorts`
        /// tables (`has_kernel_port`), the ones their launchers dispatch
        /// through, so this cannot say yes to a launch that would refuse.
        /// True on Metal, CUDA and ROCm (the HIP ports, #2068).
        fn paged_attention_kernels_available() -> bool;

        /// True when the resolved GPU backend has a port of the merge kernel
        /// ([`paged_attention_merge_states`]), which MLA split-KV uses on its
        /// own. Same source of truth as [`paged_attention_kernels_available`].
        fn paged_attention_merge_available() -> bool;

        /// True when the resolved GPU backend has a port of the v1 paged
        /// decode kernel ([`paged_attention_decode`]). Same source of truth as
        /// [`paged_attention_kernels_available`].
        fn paged_attention_decode_available() -> bool;

        fn turbo_packed_attention_available() -> bool;
        fn turbo_packed_attention(
            q: &MlxArray,
            k: &MlxArray,
            kn: &MlxArray,
            vp: &MlxArray,
            vr: &MlxArray,
            hot: &MlxArray,
            cb: &MlxArray,
            scale: f32,
            packed_k: bool,
        ) -> Result<UniquePtr<MlxArray>>;

        /// True when the resolved GPU backend has ports of both v2 kernels,
        /// the partial kernel ([`paged_attention_decode_v2_partial`]) and the
        /// merge kernel, which the flat, cascade and sparse v2 launches use
        /// together. Same source of truth as
        /// [`paged_attention_kernels_available`].
        fn paged_attention_v2_available() -> bool;

        /// Query heads one v2 CTA processes together (issue #898). Always
        /// divides `n_rep`, so the plan's CTA count and the launcher's grid
        /// cannot drift.
        fn paged_attention_v2_q_heads_per_cta(dim: i32, n_rep: i32) -> i32;

        /// SIMD groups per v2 CTA (issue #898).
        fn paged_attention_v2_num_warps(dim: i32, q_heads_per_cta: i32) -> i32;

        /// Fused residual-add + RMSNorm kernel (issue #905).
        ///
        /// Computes `new_residual = x + residual` and
        /// `normed = rms_norm(new_residual) * (weight_bias + weight)` in one
        /// dispatch, replacing the elementwise `add` plus `fast_rms_norm` pair
        /// that a pre-norm block pays at every residual join.
        ///
        /// `weight_bias` is `0.0` for a standard RMSNorm and `1.0` for the
        /// Gemma `(1 + w)` convention; the bias is folded in the weight's own
        /// dtype, so `1.0` reproduces `GemmaRMSNorm`'s precomputed `(1 + w)`
        /// tensor rather than approximating it.
        ///
        /// `x` and `residual` must share shape and dtype, and `weight` must be
        /// `[D]` where `D` is their trailing dimension; the launcher throws
        /// otherwise. Two out-params because MLX arrays are immutable from the
        /// graph's perspective, so the residual update is a value, not a
        /// mutation.
        fn fused_add_rms_norm(
            x: &MlxArray,
            residual: &MlxArray,
            weight: &MlxArray,
            eps: f32,
            weight_bias: f32,
            normed_out: &mut UniquePtr<MlxArray>,
            new_residual_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// Whether the fused-add-RMSNorm kernel can run (issue #905): the
        /// backend has a port in `fused_norm_ports()` (Metal, CUDA, and ROCm
        /// since #2063) and the default device is the GPU. False on a CPU-only
        /// build and on the CPU device of a GPU build, where a custom kernel
        /// throws.
        fn fused_add_rms_norm_available() -> bool;

        /// Whether [`hc_collapse_fused`] and [`hc_expand_fused`] run here: a
        /// Metal build with the GPU as the default device.
        fn hc_kernels_available() -> bool;

        /// DeepSeek-V4 HyperConnection gate and collapse in one kernel:
        /// `x` `[B, L, 4, D]` (`D` divisible by 4), f32 `mixes` `[B, L, 24]`,
        /// `scale` `[3]` and `base` `[24]` give `collapsed` `[B, L, D]` in
        /// `x`'s dtype, f32 `post` `[B, L, 4]` and f32 `comb` `[B, L, 4, 4]`.
        #[allow(clippy::too_many_arguments)]
        fn hc_collapse_fused(
            x: &MlxArray,
            mixes: &MlxArray,
            scale: &MlxArray,
            base: &MlxArray,
            sinkhorn_iters: i32,
            eps: f32,
            collapsed_out: &mut UniquePtr<MlxArray>,
            post_out: &mut UniquePtr<MlxArray>,
            comb_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// `post * x + comb^T @ residual` in one kernel, computed in f32 and
        /// returned as `[B, L, 4, D]` in `x`'s dtype, which `residual` shares.
        /// `D` is at least 8.
        fn hc_expand_fused(
            x: &MlxArray,
            residual: &MlxArray,
            post: &MlxArray,
            comb: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Fused Gemma sandwich norms, CUDA only (`gemma_norm.cpp`):
        /// `new_residual = residual + rms_norm(h, w1)` and
        /// `normed = rms_norm(new_residual, w2)` in one kernel. Returns false,
        /// leaving the outputs alone, when the inputs are not eligible.
        #[allow(clippy::too_many_arguments)]
        fn gemma_norm_add_norm(
            h: &MlxArray,
            residual: &MlxArray,
            w1: &MlxArray,
            eps1: f32,
            w2: &MlxArray,
            eps2: f32,
            new_residual_out: &mut UniquePtr<MlxArray>,
            normed_out: &mut UniquePtr<MlxArray>,
        ) -> Result<bool>;

        /// `out = (residual + rms_norm(h, w)) * scale` in one kernel, CUDA
        /// only. Returns false when the inputs are not eligible.
        fn gemma_norm_add_scale(
            h: &MlxArray,
            residual: &MlxArray,
            w: &MlxArray,
            eps: f32,
            scale: &MlxArray,
            out: &mut UniquePtr<MlxArray>,
        ) -> Result<bool>;

        /// `gemma_norm_add_scale` plus `normed = rms_norm(out, w2)`, the next
        /// decoder layer's input norm, in the same kernel. CUDA only.
        #[allow(clippy::too_many_arguments)]
        fn gemma_norm_add_scale_norm(
            h: &MlxArray,
            residual: &MlxArray,
            w: &MlxArray,
            eps: f32,
            scale: &MlxArray,
            w2: &MlxArray,
            eps2: f32,
            out: &mut UniquePtr<MlxArray>,
            normed_out: &mut UniquePtr<MlxArray>,
        ) -> Result<bool>;

        /// Whether the fused Gemma sandwich-norm kernels can run.
        fn gemma_norm_fused_available() -> bool;
        fn head_norm_rope_available() -> bool;

        fn rocm_qmm_caps() -> u64;
        fn rocm_qmm_set(m: i32, n: i32, k: i32, group: i32, route: i32) -> bool;

        /// Set the launch tactic for (op, geometry, row bucket of `rows`) in the
        /// in-tree kernels' table (`kernel_tactics.h`); false when the op is
        /// unknown or its geometry slots are full.
        fn kernel_tactic_set(op: i32, geometry: i32, rows: i64, value: i32) -> bool;
        /// The table's value for (op, geometry, row bucket), or -1.
        fn kernel_tactic_get(op: i32, geometry: i32, rows: i64) -> i32;
        /// Clear the kernel tactic table.
        fn kernel_tactic_clear();
        /// SM count the paged split decode sizes its grid by (132 when unknown).
        fn paged_split_sm_count() -> i32;
        /// The affine 4-bit tensor-core kernel's block layout for an N x K
        /// weight (CUDA overlay `qmm/qmv.cu`): its built-in rule, the layout a
        /// launch takes now (after the override and the tactic table), the
        /// shape's table geometry (-1 when it does not fit) and the row
        /// ceiling (0 when disabled). False on other backends or when `out`
        /// is shorter than 4.
        fn affine_qmv_tc_layouts(n: u32, k: u32, out: &mut [i32]) -> bool;
        /// The FP8 ring launch a paged split decode of `b` rows would take
        /// (after env overrides and the tactic table): heads per CTA, splits,
        /// narrow, three warps, quad. False when `out` is shorter than 5.
        fn paged_ring_plan(n_rep: i32, hq: i32, d: i32, b: i32, out: &mut [i32]) -> bool;

        /// Per-head RMSNorm plus RoPE for batched decode on CUDA
        /// and wave32 HIP (`head_norm_rope.cpp`). Returns false, leaving the outputs
        /// alone, when the inputs are not eligible.
        #[allow(clippy::too_many_arguments)]
        fn head_norm_rope_batched(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            q_w: &MlxArray,
            k_w: &MlxArray,
            eps: f32,
            eps_v: f32,
            n_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            rope_dims: i32,
            base: f32,
            scale: f32,
            offsets: &MlxArray,
            freqs: &MlxArray,
            use_freqs: bool,
            v_norm: bool,
            q_out: &mut UniquePtr<MlxArray>,
            k_out: &mut UniquePtr<MlxArray>,
            v_out: &mut UniquePtr<MlxArray>,
        ) -> Result<bool>;

        /// Fused q/k RoPE + KV-append-layout kernel (issue #905).
        ///
        /// Takes the whole row-contiguous fused-QKV projection output
        /// `[B, L, (Hq + 2*Hkv) * D]`, applies rotary embedding to the q and k
        /// blocks, and writes q, k and v out already in their consumers'
        /// layouts: `q_out` is `[B, Hq, L, D]`, and `k_out` / `v_out` follow
        /// `dest_layout` (`0` = dense `KVCache` slab order `[B, Hkv, L, D]`,
        /// `1` = paged pool row order `[B, L, Hkv, D]`). V is relayout-only.
        ///
        /// `positions_base` is the absolute position of the first token in the
        /// window: token `t` rotates with position `positions_base + t`.
        #[allow(clippy::too_many_arguments)]
        fn fused_rope_qk_append(
            qkv: &MlxArray,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            rope_dims: i32,
            rope_base: f32,
            rope_scale: f32,
            traditional: bool,
            positions_base: i32,
            dest_layout: i32,
            q_out: &mut UniquePtr<MlxArray>,
            k_out: &mut UniquePtr<MlxArray>,
            v_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// Whether the fused RoPE + append kernel can run (issue #905): the
        /// backend has a port in `fused_rope_ports()` (Metal, CUDA, and ROCm
        /// since #2063) and the default device is the GPU. False on a CPU-only
        /// build and on the CPU device of a GPU build.
        fn fused_rope_qk_append_available() -> bool;

        /// A second handle to the same MLX array node: same id, same
        /// buffer, nothing copied or evaluated.
        fn array_handle_clone(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Whether two handles refer to the same MLX array node.
        fn array_same_handle(a: &MlxArray, b: &MlxArray) -> bool;

        /// Opaque weak reference to an MLX array node (#1564).
        type MlxWeakArray;

        /// A weak reference to `a`'s node, which keeps neither the node nor
        /// its buffer alive. The weight materialization scope (#1564) holds
        /// these, so a checkpoint tensor a loader evaluated and dropped during
        /// the load is freed at once.
        fn array_weak_ref(a: &MlxArray) -> UniquePtr<MlxWeakArray>;

        /// A handle to the node if any handle, or the input list of any lazy
        /// array, still holds it; null otherwise.
        fn array_weak_upgrade(w: &MlxWeakArray) -> UniquePtr<MlxArray>;

        /// Fill `out` with the CUDA weight-upload counters of
        /// `Load::eval_gpu` (#1564), in the field order of
        /// `mlx::core::cu::LoadTransferStats`. Returns false, leaving `out`
        /// untouched, on a build without the CUDA backend.
        fn weight_load_transfer_stats(out: &mut [u64]) -> bool;

        /// Fill `out` with the CUDA graphs this process has launched so far,
        /// then the op budget and the byte budget (in MLX's unit, input
        /// elements `>> 20`) that cut a graph on the default GPU device
        /// (lablup/mlxcel#3387). Returns false, leaving `out` untouched, on a
        /// build without the CUDA backend or with no CUDA device.
        fn cuda_graph_commit_stats(out: &mut [u64]) -> bool;

        /// Fill `out` with the CUDA allocator's unified (host-visible) buffer
        /// counters (lablup/mlxcel#3667): requests for a unified buffer above
        /// the scalar pool's block size, device buffers moved to unified
        /// memory for a host read, and the driver allocations behind both.
        /// Returns false, leaving `out` untouched, on a build without the
        /// CUDA backend or with no CUDA device.
        fn cuda_unified_alloc_stats(out: &mut [u64]) -> bool;

        /// Persistent decode step-input buffers (lablup/mlxcel#3667): one
        /// device buffer with a fixed address plus two pinned staging slots.
        /// See `mlxcelverse/kernels/step_inputs.h` for the contract and
        /// [`crate::step_inputs`] for the safe wrapper.
        type MlxStepInputs;

        /// Whether this build has the CUDA port and the GPU is the default
        /// device.
        fn step_inputs_available() -> bool;

        /// Allocate the buffers; throws with the CUDA error string.
        fn step_inputs_create(capacity_bytes: usize) -> Result<UniquePtr<MlxStepInputs>>;

        /// Start a step in the other staging slot, waiting for the copy last
        /// issued from it.
        fn step_inputs_begin_step(s: &MlxStepInputs) -> Result<()>;

        /// Stage int32 `values` as an array of `shape`: a lazy view of the
        /// device buffer whose evaluation uploads the step's staged bytes.
        /// `tail` stages from the end of the buffer. Null when it does not
        /// fit.
        /// `reserve_elems`, when larger than `values`, is the space kept for
        /// the array, so the offsets of what is staged after it do not move
        /// with its length (lablup/mlxcel#3668).
        fn step_inputs_stage_i32(
            s: &MlxStepInputs,
            values: &[i32],
            shape: &[i32],
            tail: bool,
            reserve_elems: usize,
        ) -> Result<UniquePtr<MlxArray>>;

        /// [`step_inputs_stage_i32`] whose bytes are copied on the device
        /// from the leading elements of `src` (lablup/mlxcel#3669). Null
        /// when nothing was staged.
        fn step_inputs_stage_i32_from_device(
            s: &MlxStepInputs,
            src: &MlxArray,
            shape: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        /// [`step_inputs_stage_i32`] for float32 values, head region.
        fn step_inputs_stage_f32(
            s: &MlxStepInputs,
            values: &[f32],
            shape: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        /// Fill `out` with steps, uploads, upload copies, upload bytes,
        /// staged arrays, rejected arrays, slot waits, unevaluated views.
        fn step_inputs_stats(s: &MlxStepInputs, out: &mut [u64]);

        /// Device address of the buffer.
        fn step_inputs_device_address(s: &MlxStepInputs) -> usize;

        /// Size of the buffer in bytes.
        fn step_inputs_capacity(s: &MlxStepInputs) -> usize;

        /// Upload the step's staged bytes now (lablup/mlxcel#3668); the
        /// upload node then evaluates without another copy.
        fn step_inputs_flush(s: &MlxStepInputs) -> Result<()>;

        /// Mark the step's staged views as consumed by a replayed graph.
        fn step_inputs_mark_consumed(s: &MlxStepInputs);

        /// Hash of the step's staging layout so far.
        fn step_inputs_layout_hash(s: &MlxStepInputs) -> u64;

        /// Place this step's tail requests in the head region, so offsets
        /// depend on the call sequence alone.
        fn step_inputs_pin_layout(s: &MlxStepInputs);

        /// A decode step captured as one CUDA graph, and the walk of a
        /// step's lazy graph (lablup/mlxcel#3668). See
        /// `mlxcelverse/kernels/step_graph.h` for the contract and
        /// [`crate::step_graph`] for the safe wrapper.
        type MlxStepGraph;
        type MlxStepWalk;

        /// Whether this build can capture a step: CUDA with the GPU as the
        /// default device.
        fn step_graph_available() -> bool;

        /// Walk the lazy graph under `output` and hash it.
        fn step_graph_walk(output: &MlxArray) -> Result<UniquePtr<MlxStepWalk>>;
        /// The walk as text, one line per leaf and node (a diagnostic).
        fn step_graph_describe(output: &MlxArray) -> Result<String>;
        fn step_graph_walk_signature(walk: &MlxStepWalk) -> u64;
        fn step_graph_walk_arrays(walk: &MlxStepWalk) -> usize;
        /// Overwrite a walk's signature (a test of the checks behind it).
        fn step_graph_walk_set_signature(walk: &MlxStepWalk, signature: u64);

        /// Evaluate `output` as one captured graph, not yet launched. Takes
        /// the walk's arrays; throws when the step cannot be captured.
        fn step_graph_capture(
            output: &MlxArray,
            walk: &MlxStepWalk,
        ) -> Result<UniquePtr<MlxStepGraph>>;

        /// Empty when every primitive of the walked step has the captured
        /// step's parameters, else the name of the first that differs.
        fn step_graph_mismatch(graph: &MlxStepGraph, walk: &MlxStepWalk) -> Result<String>;

        /// Launch the captured graph behind anything already encoded.
        fn step_graph_launch(graph: &MlxStepGraph) -> Result<()>;

        /// Copy the output of the last launch into `out` and wait for it.
        fn step_graph_read(graph: &MlxStepGraph, out: &mut [u8]) -> Result<()>;

        /// An asynchronous readback of a launched graph (lablup/mlxcel#3669).
        type MlxStepGraphRead;

        /// Launch the captured graph and queue a copy of its output into a
        /// pinned slot behind it, without waiting.
        fn step_graph_launch_async(
            graph: &MlxStepGraph,
            fail_record_for_test: bool,
        ) -> Result<UniquePtr<MlxStepGraphRead>>;

        /// Wait for that copy and move the leading `out.len()` tokens into
        /// `out`. Throws when a later launch reused the slot.
        fn step_graph_read_wait(
            read: &MlxStepGraphRead,
            bytes: usize,
            out: &mut [i32],
        ) -> Result<()>;

        /// Give the walked step's lazy arrays the captured step's buffers.
        fn step_graph_adopt(graph: &MlxStepGraph, walk: &MlxStepWalk) -> Result<()>;

        /// signature, CUDA graph nodes, lazy arrays, held bytes, output
        /// address, output bytes.
        fn step_graph_info(graph: &MlxStepGraph, out: &mut [u64]);

        /// Device address of an evaluated array's data, read without moving
        /// the buffer; 0 without data or without CUDA.
        fn step_graph_array_address(array: &MlxArray) -> usize;

        /// What the CUDA encoder counts toward a graph's byte budget for an
        /// input of `data_size` elements of which a kernel reads `rows_read`
        /// of its `rows` leading rows (lablup/mlxcel#3387): the encoder's own
        /// function, bridged so its boundaries can be tested without a GPU
        /// launch. Returns `data_size` on a build without the CUDA backend.
        fn cuda_graph_counted_input_elements(data_size: u64, rows_read: u64, rows: u64) -> u64;

        /// Hand the CUDA overlay's PTX disk cache the gid whose write access
        /// on a cache path component counts as the user's own, or a negative
        /// value for none, which is also the state when this is never called
        /// (#3503). Read when the cache directory is first resolved. A no-op
        /// on a build without the CUDA backend and on Windows.
        fn set_ptx_cache_trusted_group(gid: i64);

        /// Hand the ROCm overlay's hsaco disk cache the gid whose write
        /// access on a cache path component counts as the user's own, or a
        /// negative value for none, which is also the state when this is
        /// never called (#3527). Read when an architecture's cache directory
        /// is first resolved. A no-op on a build without the ROCm backend and
        /// on Windows.
        fn set_hsaco_cache_trusted_group(gid: i64);

        /// `dst` with `rows` written at `start`, sharing `dst`'s buffer
        /// instead of copying it (#1959). Sound only when no reader of `dst`
        /// needs the written region's old contents and the caller owns the
        /// buffer alone; see `src/lib/mlxcelverse/kernels/kv_inplace_write.h`. GPU
        /// only.
        fn inplace_slice_write(
            dst: &MlxArray,
            rows: &MlxArray,
            start: &[i32],
        ) -> UniquePtr<MlxArray>;

        /// Whether the in-place indexed KV row write has a port here: a
        /// CUDA build with the GPU as the default device (issue #3665).
        fn inplace_scatter_rows_available() -> bool;

        /// `dst` with row `pairs[j, 0]` of `src` written at row `pairs[j, 1]`
        /// for every `j`, sharing `dst`'s buffer (issue #3665). Rows are the
        /// leading axis of each; `pairs` is int32 `[n, 2]`. Sound only for
        /// rows no other reader depends on, as for `inplace_slice_write`.
        fn inplace_scatter_rows(
            dst: &MlxArray,
            src: &MlxArray,
            pairs: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// [`inplace_scatter_rows`] as a functional op: the result shares
        /// `dst`'s buffer only when MLX may donate it (no other array holds
        /// `dst`), as `slice_update` does, and is a copy of `dst` with the
        /// rows written otherwise. Safe for fresh or recycled rows.
        fn scatter_rows(dst: &MlxArray, src: &MlxArray, pairs: &MlxArray) -> UniquePtr<MlxArray>;

        /// [`inplace_scatter_rows`] for both sides of a decode step's KV
        /// write. When `k_rows` and `v_rows` are the `[B, 1, Hk, D]`
        /// transposes of a single-token `head_norm_rope_batched` key/value
        /// launch and the slabs are FP8, one kernel runs that launch's
        /// arithmetic and writes the encoded rows into the slabs (Gemma 4
        /// sm_100 report, Step 97); otherwise two scatters.
        fn inplace_scatter_rows_pair(
            dst_k: &MlxArray,
            dst_v: &MlxArray,
            k_rows: &MlxArray,
            v_rows: &MlxArray,
            pairs: &MlxArray,
            k_out: &mut UniquePtr<MlxArray>,
            v_out: &mut UniquePtr<MlxArray>,
        );

        fn sdpa_supports_fast_path(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            has_mask: bool,
            has_arr_mask: bool,
            do_causal: bool,
        ) -> bool;

        fn sdpa_supports_nax(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            has_mask: bool,
            has_arr_mask: bool,
            do_causal: bool,
        ) -> bool;

        /// Metal 4 attention dispatch via upstream MLX main SDPA.
        ///
        /// When `use_metal4` is true on supported M5 hardware, upstream MLX
        /// main may route `fast::scaled_dot_product_attention()` to its NAX
        /// kernel internally. This bridge preserves Rust-side softcap/window
        /// plumbing while delegating the kernel body to MLX.
        ///
        /// Prefer calling `layers::metal4_attention()` from model code — it
        /// queries `hardware::get_hardware()` and sets `use_metal4` automatically
        /// based on the chip generation and macOS version at runtime.
        unsafe fn fused_metal4_attention(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            mask: *const MlxArray,
            softcap: f32,
            window_size: i32,
            use_metal4: bool,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Native sliding-window causal SDPA (issue #2621): upstream MLX's
        /// `window_size` with `mask_mode = "causal"`, no mask array. The
        /// queries are the suffix of the keys; row `r` sees key `c` iff
        /// `c <= r && r - c < window_size`. `window_size` must be positive.
        /// Only `window_sdpa` calls this; every other SDPA entry keeps
        /// `window_size = -1`.
        #[rust_name = "ffi_fast_scaled_dot_product_attention_causal_window"]
        fn fast_scaled_dot_product_attention_causal_window(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            window_size: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// MLX's own verdict on whether an SDPA over these shapes and dtypes
        /// runs a fused kernel (`true`) or the graph fallback (`false`).
        /// Probed over lazily built zero arrays, so nothing is evaluated, but
        /// each call builds graph nodes; call it through
        /// `window_sdpa::native_arm_is_fused`, which memoizes. Never throws:
        /// any MLX error answers `false`. Metal only: `false` on every other
        /// backend.
        #[allow(clippy::too_many_arguments)]
        fn sdpa_uses_fused_kernel(
            q_shape: &[i32],
            k_shape: &[i32],
            v_shape: &[i32],
            q_dtype: i32,
            k_dtype: i32,
            v_dtype: i32,
            has_arr_mask: bool,
            do_causal: bool,
            window_size: i32,
            has_sinks: bool,
        ) -> bool;

        /// MLX's own `metal::is_nax_available()`: whether this process runs
        /// the Neural Accelerator kernels that `use_fallback` and the GEMM
        /// dispatch read. It folds in the GPU generation, the macOS version
        /// and `MLX_METAL_GPU_ARCH`, so it can disagree with the sysctl view
        /// in `hardware::get_hardware()`; tests that pin MLX's dispatch rules
        /// gate on this one. `false` off Metal.
        fn metal_nax_available() -> bool;

        /// Causal SDPA with attention sinks and no mask array (issue #3098):
        /// MLX's `mask_mode = "causal"` over queries aligned to the suffix of
        /// the keys, with `window_size` when positive (`-1` is no window).
        /// Masks the same keys as `create_causal_mask_with_window_full(q_len,
        /// k_len - q_len, window)` on the array sink entry. Any other window
        /// and any MLX validation error is an `Err`. Call it through
        /// `prefill_sdpa::causal_prefill_attention`, which picks the route.
        #[rust_name = "ffi_fast_scaled_dot_product_attention_with_sinks_causal"]
        fn fast_scaled_dot_product_attention_with_sinks_causal(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            window_size: i32,
            sinks: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Fused QKV projection + reshape + transpose + RoPE
        /// Reduces ~5 FFI calls (projection, reshape, transpose, rope) to 1
        #[allow(clippy::too_many_arguments)]
        unsafe fn fused_qkv_project_and_rope(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            num_heads: i32,
            head_dim: i32,
            rope_dims: i32,
            rope_base: f32,
            cache_offset: i32,
            group_size: i32,
            bits: i32,
            apply_rope: bool,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        /// Fused concatenated QKV projection + split + reshape + transpose + RoPE.
        /// Used by: Llama3-family and Gemma2 fused attention preparation paths.
        unsafe fn fused_qkv_project_split_rope(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            rope_dims: i32,
            rope_base: f32,
            cache_offset: i32,
            group_size: i32,
            bits: i32,
            mode: &str,
            q_out: &mut UniquePtr<MlxArray>,
            k_out: &mut UniquePtr<MlxArray>,
            v_out: &mut UniquePtr<MlxArray>,
        );

        /// Fused concatenated QKV projection + split + reshape + transpose +
        /// RMSNorm(Q/K) + RoPE. Applies the plain
        /// `x * weight * rsqrt(mean(x^2) + eps)` form; the caller passes the raw
        /// weight for a standard RMSNorm or `(1 + weight)` for Gemma.
        ///
        /// `rope_scale` multiplies the position, the same way `mx.fast.rope`'s
        /// `scale` argument does: `1.0` for an unscaled layer, `1 / factor` for
        /// a `linear` `rope_scaling` block.
        ///
        /// Used by: Gemma3 attention preparation path (`1 /
        /// rope_scaling.factor` on the global-attention layers, `1.0` on the
        /// sliding ones), Qwen3 and Qwen3-MoE decode attention preparation paths
        /// (`1.0`).
        unsafe fn fused_qkv_project_split_norm_rope(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            q_norm_weight: &MlxArray,
            k_norm_weight: &MlxArray,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            rope_dims: i32,
            rope_base: f32,
            rope_scale: f32,
            rms_eps: f32,
            cache_offset: i32,
            group_size: i32,
            bits: i32,
            mode: &str,
            q_out: &mut UniquePtr<MlxArray>,
            k_out: &mut UniquePtr<MlxArray>,
            v_out: &mut UniquePtr<MlxArray>,
        );

        /// Fused concatenated QKV projection + split + reshape + transpose +
        /// SuScaledRoPE.
        /// Used by: Phi3/Phi3V longrope-su attention path.
        unsafe fn fused_qkv_project_split_su_scaled_rope(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            rope_dims: i32,
            rope_freqs: &MlxArray,
            rope_input_scale: f32,
            cache_offset: i32,
            group_size: i32,
            bits: i32,
            mode: &str,
            q_out: &mut UniquePtr<MlxArray>,
            k_out: &mut UniquePtr<MlxArray>,
            v_out: &mut UniquePtr<MlxArray>,
        );

        /// Experimental dense causal prefill attention path:
        /// qkv projection + split + rope + native causal SDPA + output projection.
        unsafe fn fused_causal_prefill_attention(
            x: &MlxArray,
            qkv_weight: &MlxArray,
            qkv_scales: &MlxArray,
            qkv_biases: *const MlxArray,
            o_weight: &MlxArray,
            o_scales: &MlxArray,
            o_biases: *const MlxArray,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            rope_dims: i32,
            rope_base: f32,
            scale: f32,
            group_size: i32,
            bits: i32,
            mode: &str,
            output_out: &mut UniquePtr<MlxArray>,
            k_out: &mut UniquePtr<MlxArray>,
            v_out: &mut UniquePtr<MlxArray>,
        );

        // Compiled operations (with kernel fusion).
        /// Compiled MoE expert forward with quantized weights
        /// Falls back to non-compiled for non-affine modes (mxfp4/nvfp4/mxfp8)
        unsafe fn compiled_moe_expert_forward(
            x: &MlxArray,
            gate_proj: &MlxArray,
            gate_scales: &MlxArray,
            gate_biases: *const MlxArray,
            up_proj: &MlxArray,
            up_scales: &MlxArray,
            up_biases: *const MlxArray,
            down_proj: &MlxArray,
            down_scales: &MlxArray,
            down_biases: *const MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxArray>;

        // Compiled MoE gate (sigmoid + topk + normalize + scale in one graph)
        /// Matches Python @mx.compile group_expert_select()
        fn compiled_moe_gate(
            gates: &MlxArray,
            correction_bias: &MlxArray,
            top_k: i32,
            scaling_factor: f32,
            norm_topk_prob: bool,
            indices_out: &mut UniquePtr<MlxArray>,
            scores_out: &mut UniquePtr<MlxArray>,
        );

        // Whole post-matmul Inkling MoE routing chain as one Metal kernel
        // (issue #2479): sigmoid + correction bias + top-k + logsigmoid
        // softmax + scaling, emitting the shared-expert weights
        // pre-broadcast. Matches mlx-vlm inkling_moe_route.
        ///
        /// `Result` because the launcher refuses on a backend with no kernel
        /// port rather than falling into the Metal arm and aborting the
        /// process on a C++ throw across a `noexcept` extern (issues #1885,
        /// #1801). Production gates on `inkling_moe_kernels_available` and
        /// falls back to the graph routing chain on `Err`, so a truthful
        /// gate never sees the refusal except through a direct call.
        fn inkling_moe_route_kernel(
            logits: &MlxArray,
            corr: &MlxArray,
            wscale: &MlxArray,
            n_routed: i32,
            n_shared: i32,
            top_k: i32,
            intermediate: i32,
            indices_out: &mut UniquePtr<MlxArray>,
            weights_out: &mut UniquePtr<MlxArray>,
            gamma_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        // Weighted routed-expert down-projection for decode as one Metal
        // kernel (issue #2479): in-kernel q4/g64 row dequant with the top-k
        // weighted expert sum folded in. The caller's gate pins bits=4,
        // group_size=64, affine with biases, and in_dims 2048. Matches
        // mlx-vlm inkling_moe_down_combine.
        ///
        /// `Result` because the launcher refuses on a backend with no kernel
        /// port rather than falling into the Metal arm and aborting the
        /// process on a C++ throw across a `noexcept` extern (issues #1885,
        /// #1801). Production gates on `inkling_moe_kernels_available` and
        /// falls back to the gather path on `Err`, so a truthful gate never
        /// sees the refusal except through a direct call.
        unsafe fn inkling_moe_down_combine_kernel(
            act: &MlxArray,
            wq: &MlxArray,
            sc: &MlxArray,
            bi: &MlxArray,
            idx: &MlxArray,
            wk: &MlxArray,
            top_k: i32,
            out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        // Selected gate/up projection for affine q4 switch experts as one
        // Metal kernel: in-kernel q4/g64 dequant over both planes' packed
        // weights. The caller's gate pins bits=4, affine with biases, equal
        // plane shapes, scales/biases in the activation dtype, and
        // k_size % 512 == 0 / n_size % 8 == 0. Matches mlx-vlm
        // short_block_affine4_switch_gate_up.
        fn moe_switch_gate_up_kernel(
            x: &MlxArray,
            idx: &MlxArray,
            up_w: &MlxArray,
            up_scales: &MlxArray,
            up_biases: &MlxArray,
            gate_w: &MlxArray,
            gate_scales: &MlxArray,
            gate_biases: &MlxArray,
            top_k: i32,
            group_size: i32,
            up_out: &mut UniquePtr<MlxArray>,
            gate_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        // Fused MoE forward: gate + switch_mlp + score weighting + shared expert
        /// Combines ~25 FFI calls into a single C++ function
        #[allow(clippy::too_many_arguments)]
        unsafe fn fused_moe_forward(
            x: &MlxArray,
            gate_weight: &MlxArray,
            correction_bias: &MlxArray,
            fc1_weight: &MlxArray,
            fc1_scales: &MlxArray,
            fc1_biases: &MlxArray,
            fc2_weight: &MlxArray,
            fc2_scales: &MlxArray,
            fc2_biases: &MlxArray,
            shared_up_weight: *const MlxArray,
            shared_up_scales: *const MlxArray,
            shared_up_biases: *const MlxArray,
            shared_down_weight: *const MlxArray,
            shared_down_scales: *const MlxArray,
            shared_down_biases: *const MlxArray,
            top_k: i32,
            scaling_factor: f32,
            norm_topk_prob: bool,
            group_size: i32,
            bits: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        // SSM (Mamba2) fused kernel.
        /// Whether the fused single-token SSM update kernel can run: the
        /// resolved GPU backend has a port in `ssm_ports()` (Metal, CUDA,
        /// ROCm), the default device is the GPU, and neither
        /// `MLXCEL_SSM_KERNEL=0` nor its older alias
        /// `MLXCEL_SSM_CUDA_KERNEL=0` is set.
        fn ssm_kernel_available() -> bool;

        /// Fused SSM update kernel for single-token decode
        /// Replaces ~55 individual ops with a single kernel launch
        /// Used by: GraniteMoeHybrid, Falcon-H1, PLaMo 2, NemotronH
        fn ssm_update_kernel(
            hidden_states: &MlxArray,
            a_log: &MlxArray,
            b: &MlxArray,
            c: &MlxArray,
            d: &MlxArray,
            dt: &MlxArray,
            dt_bias: &MlxArray,
            state_in: &MlxArray,
            time_step_min: f32,
            time_step_max: f32,
            output: &mut UniquePtr<MlxArray>,
            next_state: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// Whether the fused Mamba1 selective-scan kernel can run (Metal,
        /// CUDA and ROCm; `MLXCEL_MAMBA1_SCAN_KERNEL=0` forces the graph
        /// scan).
        fn mamba1_scan_kernel_available() -> bool;

        /// Whether the kernel that can run is the float32-state variant
        /// (Metal, and ROCm since issue #2069) rather than CUDA's graph-exact
        /// one (#1981). Mamba / Falcon-Mamba take only this variant.
        fn mamba1_scan_float_state_kernel_available() -> bool;

        /// Whether the fused scan can serve these inputs: it is available, the
        /// default device is the GPU, `N <= 32`, and on CUDA the dtypes pass
        /// [`mamba1_graph_exact_scan_accepts_dtypes`] (the condition under
        /// which the CUDA kernel is bit-identical to the graph scan, issues
        /// #1981, #3125). Callers take the graph scan when this is false.
        fn mamba1_scan_kernel_accepts(
            x: &MlxArray,
            delta: &MlxArray,
            b: &MlxArray,
            c: &MlxArray,
            a: &MlxArray,
            d: &MlxArray,
        ) -> bool;

        /// The dtype rule of CUDA's graph-exact Mamba1 scan, on dtype codes so
        /// it is testable on every backend: every input in `x`'s floating
        /// dtype, except that f16 `x` may bring a float32 `a` (issue #3125),
        /// because f16 cannot hold `-exp(A_log)`. No other mix is admitted.
        fn mamba1_graph_exact_scan_accepts_dtypes(
            x: i32,
            delta: i32,
            b: i32,
            c: i32,
            a: i32,
            d: i32,
        ) -> bool;

        /// Mamba1 selective scan fused over the sequence (issues #2005, #1981).
        /// x, delta `[B, L, D]`, b, c `[B, L, N]`, a `[D, N]` (= -exp(A_log)),
        /// d `[D]`, state_in `[B, D, N]`. Writes y `[B, L, D]` in x's dtype and
        /// the final state `[B, D, N]`: float32 on Metal, x's dtype on CUDA,
        /// where every step rounds like the graph scan.
        /// Used by: Jamba, Mamba, Falcon-Mamba
        ///
        /// `Result` because the launcher refuses through `select_kernel_port`
        /// where the backend has no usable port (for example a wave64 ROCm
        /// device, #2147); a throw across a non-`Result` extern would end the
        /// process. Callers gate on `mamba1_scan_kernel_accepts`, which reads
        /// the same tables, and `expect` the launch.
        #[allow(clippy::too_many_arguments)]
        fn mamba1_selective_scan(
            x: &MlxArray,
            delta: &MlxArray,
            b: &MlxArray,
            c: &MlxArray,
            a: &MlxArray,
            d: &MlxArray,
            state_in: &MlxArray,
            y: &mut UniquePtr<MlxArray>,
            state_out: &mut UniquePtr<MlxArray>,
        ) -> Result<()>;

        /// Fused MoE expert kernel for single-token decode. gate/up use
        /// `gu_bits` (power-of-2: 4/8), down uses `d_bits` (4/8/6); group_size
        /// is shared. Mixed widths support e.g. dots.llm1 (gate/up 4, down 6).
        #[allow(clippy::too_many_arguments)]
        ///
        /// `Result` because the launcher refuses on a backend with no kernel
        /// port rather than falling into the Metal arm and aborting the process
        /// on a C++ throw across a `noexcept` extern (issue #1885). Production
        /// gates on the support predicate and takes the graph fallback, so the
        /// `Err` is reachable only from a direct call.
        fn fused_moe_expert_kernel(
            x: &MlxArray,
            indices: &MlxArray,
            gate_w: &MlxArray,
            gate_s: &MlxArray,
            gate_b: &MlxArray,
            up_w: &MlxArray,
            up_s: &MlxArray,
            up_b: &MlxArray,
            down_w: &MlxArray,
            down_s: &MlxArray,
            down_b: &MlxArray,
            scores: &MlxArray,
            din: i32,
            dff: i32,
            k: i32,
            gu_bits: i32,
            d_bits: i32,
            group_size: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Like `fused_moe_expert_kernel` but GeGLU (gelu tanh approx) instead
        /// of SwiGLU for the gate/up activation (gemma4 experts).
        #[allow(clippy::too_many_arguments)]
        ///
        /// `Result` because the launcher refuses on a backend with no kernel
        /// port rather than falling into the Metal arm and aborting the process
        /// on a C++ throw across a `noexcept` extern (issue #1885). Production
        /// gates on the support predicate and takes the graph fallback, so the
        /// `Err` is reachable only from a direct call.
        fn fused_moe_geglu_kernel(
            x: &MlxArray,
            indices: &MlxArray,
            gate_w: &MlxArray,
            gate_s: &MlxArray,
            gate_b: &MlxArray,
            up_w: &MlxArray,
            up_s: &MlxArray,
            up_b: &MlxArray,
            down_w: &MlxArray,
            down_s: &MlxArray,
            down_b: &MlxArray,
            scores: &MlxArray,
            din: i32,
            dff: i32,
            k: i32,
            gu_bits: i32,
            d_bits: i32,
            group_size: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// True when [`fused_xielu`] runs its fused kernel on this backend,
        /// that is Metal or ROCm (issue #2069), rather than the elementwise
        /// fallback. Read from the kernel's port table, the one the dispatch
        /// reads.
        fn fused_xielu_kernel_available() -> bool;

        /// Fused xIELU activation (Apertus): one kernel launch (Metal, ROCm)
        /// covering the `apertus_xielu` elementwise graph
        /// (square/min/expm1/where/...). The per-layer scalars `alpha_p` /
        /// `alpha_n` (post-softplus) and `beta` / `eps` are passed by value.
        /// Byte-identical to the elementwise path where tested: Metal in bf16,
        /// ROCm (gfx1151) in f32, f16 and bf16; Metal f32 and f16 are held to
        /// a tolerance only. Falls back to an equivalent elementwise graph where
        /// [`fused_xielu_kernel_available`] is false (CUDA, CPU). Gated by
        /// `MLXCEL_FUSED_XIELU`.
        fn fused_xielu(
            x: &MlxArray,
            alpha_p: f32,
            alpha_n: f32,
            beta: f32,
            eps: f32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// BitLinear ternary matmul (BitNet b1.58). `packed_weights` is
        /// [out_features/4, in_features] uint8 (2-bit ternary, 4 rows/byte),
        /// scaled by `weight_scale[0]` (inverted unless linear_class is
        /// autobitlinear).
        /// BitLinear ternary matmul, with Metal, CUDA and ROCm kernel ports.
        ///
        /// Returns `Err` on a backend with none of them, which today means a
        /// CPU-only build, instead of ending the process: the op has no graph
        /// fallback, so before issue #1803 the `fast::*_kernel` throw crossed a
        /// `noexcept` extern and terminated. Callers that want to refuse early
        /// should ask [`bitlinear_kernel_available`].
        fn bitlinear_matmul(
            x: &MlxArray,
            packed_weights: &MlxArray,
            weight_scale: &MlxArray,
            in_features: i32,
            out_features: i32,
            invert_weight_scales: bool,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Affine 1-bit quantized linear `x @ dequant(weight)^T` (issue
        /// #1370). `weight` is `uint32 [N, K / 32]` (bit `j` of word `c` is
        /// column `32c + j`), `scales` / `biases` are `[N, K / group_size]`,
        /// `group_size` is 32, 64 or 128. Dispatches the fused Metal qmv
        /// (fewer than 16 rows) or qmm kernel, or the dequantize graph when
        /// `force_fallback` is set, `MLXCEL_ONE_BIT_KERNEL=0`, or the backend
        /// has no port. `Err` on an inconsistent triple.
        ///
        /// The load path does not call this directly: the `quantized_matmul`,
        /// `quantized_linear_forward` and `dequantize` bridge primitives
        /// route an affine `bits == 1` triple to the same implementation.
        fn one_bit_quantized_matmul(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            group_size: i32,
            force_fallback: bool,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Dense `[..., N, K]` weight of an affine 1-bit packed triple, in
        /// the dtype of `scales` (issue #1370). The reference the kernels are
        /// tested against. `Err` on an inconsistent triple.
        fn one_bit_dequantize(
            weight: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            group_size: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Fused gated-delta single-token decode step.
        /// Combines: decay → kv_mem → delta → state_update → output into one C++ call.
        /// Replaces ~26 FFI round-trips with 1.
        /// Used by: Qwen3.5, Qwen3Next, KimiLinear (GatedDeltaNet T=1 decode)
        #[allow(clippy::too_many_arguments)]
        unsafe fn fused_gated_delta_decode_step(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            state: &MlxArray,
            q_dtype: i32,
            output: &mut UniquePtr<MlxArray>,
            new_state_out: &mut UniquePtr<MlxArray>,
        );

        // GatedDeltaNet custom Metal kernel.
        /// Check if GatedDeltaNet Metal kernel is available
        fn gated_delta_kernel_available() -> bool;

        /// Start a Metal GPU trace capture. `path` must be an absolute
        /// path ending in `.gputrace` and must not already exist. The
        /// process must have been launched with `MTL_CAPTURE_ENABLED=1`;
        /// otherwise Metal drops the capture silently. Mirrors Python's
        /// `mx.metal.start_capture` so mlxcel traces can be compared
        /// side-by-side with mlx-lm traces in Xcode's Metal Debugger.
        fn metal_start_capture(path: &str);

        /// Stop an active Metal GPU trace capture.
        fn metal_stop_capture();

        /// GatedDeltaNet custom Metal kernel forward.
        /// Handles both T=1 (decode) and T>1 (prefill) in a single GPU dispatch.
        /// Used by: Qwen3.5, Qwen3Next, KimiLinear
        #[allow(clippy::too_many_arguments)]
        unsafe fn metal_gated_delta_forward(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            state: &MlxArray,
            mask: *const MlxArray, // nullable
            output: &mut UniquePtr<MlxArray>,
            new_state: &mut UniquePtr<MlxArray>,
        );

        /// Native half-split MRoPE for rank-4 activations and [3, B, L] positions.
        /// Used by Qwen4-Exp after checking Metal/GPU availability.
        fn qwen4_mrope_apply(
            x: &MlxArray,
            positions: &MlxArray,
            frequencies: &MlxArray,
            selector: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Qwen4-Exp indexed causal prefill. Caller validates Metal availability,
        /// matching half dtypes, head widths divisible by 32, and selection shapes.
        fn qwen4_qsa_attention(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            blocks: &MlxArray,
            ends: &MlxArray,
            scale: f32,
            block_size: i32,
        ) -> UniquePtr<MlxArray>;

        /// Unmasked prefill. Returns whether the packed kernel was selected.
        /// Used by: gated_delta_ops_with_parity for non-parity blocks.
        #[allow(clippy::too_many_arguments)]
        unsafe fn metal_gated_delta_forward_prefill(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            state: &MlxArray,
            preserve_precision: bool,
            output: &mut UniquePtr<MlxArray>,
            new_state: &mut UniquePtr<MlxArray>,
        ) -> bool;

        /// Preserve the float32 gate and recurrent state used by Qwen4-Exp.
        #[allow(clippy::too_many_arguments)]
        unsafe fn metal_gated_delta_forward_precise(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            state: &MlxArray,
            mask: *const MlxArray, // nullable
            output: &mut UniquePtr<MlxArray>,
            new_state: &mut UniquePtr<MlxArray>,
        );

        /// Chain-parity GatedDeltaNet forward for the speculative verify /
        /// rollback replay paths (issue #1165): rounds the recurrent state
        /// through the storage dtype after every in-block step so a T=K
        /// block is bit-identical to K consecutive T=1 decode calls (the
        /// classic greedy chain the exactness gate compares against).
        /// Identical to `metal_gated_delta_forward` at T=1.
        /// Used by: Qwen3.5 `forward_speculative` and rollback replay.
        #[allow(clippy::too_many_arguments)]
        unsafe fn metal_gated_delta_forward_chain_parity(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            state: &MlxArray,
            mask: *const MlxArray, // nullable
            output: &mut UniquePtr<MlxArray>,
            new_state: &mut UniquePtr<MlxArray>,
        );

        // Fused Mamba2 mixer forward for single-token decode.
        /// Combines in_proj + conv1d + SSM kernel + MambaRMSNormGated + out_proj into one C++ call.
        /// Replaces ~23 FFI round-trips for the hot decode path.
        /// Used by: NemotronH
        #[allow(clippy::too_many_arguments)]
        unsafe fn fused_mamba2_forward(
            hidden_states: &MlxArray,
            // in_proj (quantized)
            in_proj_weight: &MlxArray,
            in_proj_scales: &MlxArray,
            in_proj_biases: *const MlxArray, // nullable
            // conv1d
            conv_weight: &MlxArray,
            conv_bias: *const MlxArray, // nullable
            // SSM parameters
            a_log: &MlxArray,
            d: &MlxArray,
            dt_bias: &MlxArray,
            // norm weight
            norm_weight: &MlxArray,
            // out_proj (quantized)
            out_proj_weight: &MlxArray,
            out_proj_scales: &MlxArray,
            out_proj_biases: *const MlxArray, // nullable
            // cache state inputs
            conv_state_in: &MlxArray,
            ssm_state_in: &MlxArray,
            // mamba2 config
            intermediate_size: i32,
            conv_dim: i32,
            conv_kernel_size: i32,
            num_heads: i32,
            head_dim: i32,
            n_groups: i32,
            ssm_state_size: i32,
            time_step_min: f32,
            time_step_max: f32,
            norm_eps: f32,
            // quantization config
            group_size: i32,
            bits: i32,
            // outputs
            output: &mut UniquePtr<MlxArray>,
            conv_state_out: &mut UniquePtr<MlxArray>,
            ssm_state_out: &mut UniquePtr<MlxArray>,
        );

        // NemotronH full-forward decode (opaque handle pattern).
        #[allow(clippy::too_many_arguments)]
        unsafe fn nemotron_register_model(
            embed_w: &MlxArray,
            embed_s: &MlxArray,
            embed_b: &MlxArray,
            final_norm_w: &MlxArray,
            lm_head_w: &MlxArray,
            lm_head_s: &MlxArray,
            lm_head_b: *const MlxArray,
            norm_weights: &[*const MlxArray],
            block_types: &[i32],
            mamba_weights: &[*const MlxArray],
            moe_weights: &[*const MlxArray],
            attn_weights: &[*const MlxArray],
            norm_eps: f32,
            group_size: i32,
            bits: i32,
            m_inter: i32,
            m_cdim: i32,
            m_ck: i32,
            m_heads: i32,
            m_hdim: i32,
            m_groups: i32,
            m_state: i32,
            m_ts_min: f32,
            m_ts_max: f32,
            m_neps: f32,
            moe_tk: i32,
            moe_sc: f32,
            moe_norm: bool,
            a_heads: i32,
            a_kvh: i32,
            a_hdim: i32,
            a_rope: f32,
            a_scale: f32,
        ) -> u64;

        fn nemotron_free_model(handle: u64);

        #[allow(clippy::too_many_arguments)]
        unsafe fn nemotron_decode_step(
            handle: u64,
            input_ids: &MlxArray,
            mamba_conv_in: &[*const MlxArray],
            mamba_ssm_in: &[*const MlxArray],
            attn_kv_keys: &[*const MlxArray],
            attn_kv_values: &[*const MlxArray],
            attn_kv_offsets: &[i32],
            logits: &mut UniquePtr<MlxArray>,
            mamba_conv_out: &mut [UniquePtr<MlxArray>],
            mamba_ssm_out: &mut [UniquePtr<MlxArray>],
        );

        // Memory management.
        /// Clear memory cache
        fn clear_memory_cache();

        /// Report allocator exceptions when cleaning up after a failed load.
        fn try_clear_memory_cache() -> Result<()>;

        /// Async eval single array
        fn async_eval(arr: &MlxArray);

        /// Async-eval an array, returning an error instead of throwing.
        ///
        /// Same effect as [`async_eval`], but any MLX C++ exception (missing
        /// stream, shape mismatch, allocation failure, graph-cache abort) is
        /// caught at the FFI boundary and surfaced as a Rust `Err` rather than
        /// an uncaught exception that aborts the process. The batch scheduler's
        /// decode-loop lookahead pipeline uses this so a backend throw fails the
        /// affected request(s) instead of the whole worker (issue #822).
        fn try_async_eval(arr: &MlxArray) -> Result<()>;

        /// Async eval multiple arrays at once
        unsafe fn async_eval_all(arrays: &[*const MlxArray]);
        /// Fallible counterpart of [`async_eval_all`]; use
        /// [`crate::async_eval_all_or_defer`].
        unsafe fn try_async_eval_all(arrays: &[*const MlxArray]) -> Result<()>;

        /// Detach evaluated arrays from their construction graphs.
        unsafe fn detach_all(arrays: &[*const MlxArray]);

        /// Synchronize default stream
        fn synchronize_default();

        /// Fallible counterpart of [`synchronize_default`]: an evaluation that
        /// failed earlier on the stream is an error instead of an abort.
        fn try_synchronize_default() -> Result<()>;

        /// Set the calling thread's default device for subsequent operations.
        /// The default device is per thread (core overlay `mlx/device.cpp`).
        fn set_default_device(gpu: bool);

        /// Set the default device of every thread that has not set its own,
        /// and clear the calling thread's override.
        fn set_process_default_device(gpu: bool);

        /// Set wired memory limit, returns previous limit
        fn set_wired_limit(limit: usize) -> usize;

        /// Get current wired memory limit
        fn get_wired_limit() -> usize;

        // MLX runtime memory accounting (issue #55).
        //
        // These are raw bridge entry points wired to `mlx::core::get_*_memory`
        // and friends in `mlx/memory.h`. The active allocator (Metal /
        // CUDA / no-gpu CommonAllocator) decides what each value means.
        // Prefer the typed wrappers in `crate::memory` over calling these
        // directly — they return `u64` for cross-platform clarity and
        // bundle the four most useful counters into a single snapshot.

        /// Bytes actively allocated by the MLX allocator (excludes cache).
        fn get_active_memory() -> usize;

        /// Peak active bytes seen since process start or last reset.
        fn get_peak_memory() -> usize;

        /// Bytes held in the allocator's free-buffer cache (0 on CPU-only backend).
        fn get_cache_memory() -> usize;

        /// Set the soft allocator memory limit in bytes. Returns previous limit.
        fn set_memory_limit(limit: usize) -> usize;

        /// Get the current soft allocator memory limit in bytes.
        fn get_memory_limit() -> usize;

        /// Set the allocator cache limit in bytes. Returns previous limit.
        /// On the no-gpu CPU backend this is a no-op that returns 0.
        fn set_cache_limit(limit: usize) -> usize;

        /// Reset the recorded peak memory counter to 0.
        fn reset_peak_memory();

        /// Get max GPU memory size (works across Metal and CUDA backends)
        fn gpu_max_memory_size() -> usize;

        /// Create new GPU stream
        fn new_gpu_stream() -> UniquePtr<MlxStream>;

        // Optimized generation functions.
        /// Extract last token logits: logits[:, -1, :] -> [batch, vocab]
        /// Optimized for sampling during generation
        fn slice_last_logits(logits: &MlxArray) -> UniquePtr<MlxArray>;

        /// Slice on the last dimension only: a[..., start:end]
        /// Useful for fused QKV/gate_up projections
        fn slice_last_dim(a: &MlxArray, start: i32, end: i32) -> UniquePtr<MlxArray>;

        /// Argmax on last axis for greedy sampling
        fn argmax_last_axis(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Reshape token for next forward pass: [] or [batch] -> [batch, 1]
        /// Allows passing token array directly without extracting scalar
        fn reshape_token_for_forward(token: &MlxArray) -> UniquePtr<MlxArray>;

        /// Async eval two arrays at once (for lookahead pipelining)
        fn async_eval_pair(a: &MlxArray, b: &MlxArray);

        /// Export two unevaluated arrays as a DOT graph for profiling.
        fn export_to_dot_pair(path: &str, a: &MlxArray, b: &MlxArray);

        /// Count AsType (dtype-conversion) nodes in the unevaluated graph that
        /// produces the given pair of arrays. Metric for the single-dtype
        /// decode graph work (issue #636); traversal only, no eval.
        fn count_astype_nodes_pair(a: &MlxArray, b: &MlxArray) -> u64;

        /// Human-readable AsType breakdown (counts plus per src->dst dtype pair)
        /// for the graph that produces the given pair of arrays.
        fn astype_breakdown_pair(a: &MlxArray, b: &MlxArray) -> String;

        /// Sorted flags of every `GatherMM` / `GatherQMM` node in the
        /// unevaluated graph that produces `out`, three bytes per node in
        /// depth-first discovery order: `[quantized, left_sorted,
        /// right_sorted]` as 0 or 1. Traversal only, no eval; the typed form
        /// is [`gather_sorted_flags`].
        fn gather_sorted_flags_raw(out: &MlxArray) -> Vec<u8>;

        /// Set default stream for subsequent operations
        fn set_default_stream(stream: &MlxStream);

        /// Check whether the current default device is GPU
        fn default_device_is_gpu() -> bool;

        /// Index of the current thread's default GPU, or -1 on CPU. This reads
        /// MLX device state only and performs no CUDA attribute query.
        fn default_gpu_device_index() -> i32;

        /// True when the active MLX backend exposes at least one usable GPU
        /// (issue #1421): the unclamped `device_count(Device::gpu) > 0`, so
        /// a CPU-only build and a CUDA build on a host without a driver both
        /// answer `false`, while Metal and a CUDA build with a device answer
        /// `true`. Independent of the default device, which
        /// `default_device_is_gpu` reports and `set_default_device` moves.
        /// Never moves the default device or creates a stream, so it is safe
        /// before `initialize_runtime` finishes.
        fn gpu_backend_available() -> bool;

        /// True when the resolved GPU backend has mlxcel's fused kernel ports,
        /// that is Metal or CUDA (issue #1803). ROCm has a GPU and HIP ports
        /// for some kernels only (#1814), so it answers `false`; a ported
        /// kernel's own predicate (for example `bitlinear_kernel_available`,
        /// `fused_moe_kernels_available`) reads its port table and is what
        /// gates it there. This is deliberately narrower than
        /// `gpu_backend_available`, which only says a GPU exists: conflating
        /// the two is what sent ROCm into `fast::cuda_kernel` and aborted the
        /// process.
        fn custom_kernels_available() -> bool;

        /// The resolved GPU backend as a small integer: 0 none, 1 Metal,
        /// 2 CUDA, 3 ROCm. Prefer the safe wrapper
        /// [`crate::hardware::gpu_backend_kind`], which maps it to an enum.
        fn gpu_backend_kind() -> i32;

        /// Whether a ROCm kernel port may run on a device whose wavefront
        /// is `warp_size` lanes wide (issue #2147): true when the port is
        /// marked correct at any width, or the width is 32. A width of 0
        /// (the query failed) counts as "not 32". The pure rule that every
        /// port table lookup applies on ROCm, exposed so it is tested on
        /// every backend.
        fn rocm_port_allowed(any_wave_size: bool, warp_size: i32) -> bool;

        /// The hardware wavefront width of the current HIP device: 32 on
        /// RDNA, 64 on CDNA, 0 off ROCm or when the query fails. Never the
        /// `MLX_ROCM_FORCE_WARP_SIZE` launch-width override (issue #2147).
        fn rocm_device_warp_size() -> i32;

        /// Raw counters of the ROCm QuantizedMatmul dequantized-weight
        /// cache (issue #2151): hits, misses, inserts, evictions, bypasses,
        /// entries, bytes. Seven zeros off ROCm. Prefer
        /// [`crate::rocm_qmm_cache::dequant_cache_stats`].
        fn rocm_dequant_cache_stats() -> Vec<u64>;

        /// Raw counters of the ROCm host shadows (issue #2643): pinned bytes
        /// held, device-to-host copies, host-to-device flushes. Three zeros
        /// off ROCm; on Linux ROCm they count only stream-ordered pool
        /// buffers. Prefer
        /// [`crate::rocm_host_shadow::host_shadow_stats`].
        fn rocm_host_shadow_stats() -> Vec<u64>;

        /// Raw counters of the ROCm hipBLASLt matmul handles (issue
        /// #4117): handles created, handles destroyed, stream seats
        /// assigned, failed creates, failed GEMMs, seats per handle. Six
        /// zeros off ROCm.
        /// Prefer [`crate::rocm_hipblaslt_handles::handle_stats`].
        fn rocm_hipblaslt_handle_stats() -> Vec<u64>;

        /// Raw counters of the ROCm hipBLASLt GEMM caches (issue #4481).
        /// Seven zeros off ROCm. Prefer
        /// [`crate::rocm_hipblaslt_handles::cache_stats`].
        fn rocm_hipblaslt_cache_stats() -> Vec<u64>;

        /// Test-only (issue #4481): one guarded hipBLASLt product. Errors
        /// off ROCm. Prefer
        /// [`crate::rocm_hipblaslt_handles::guarded_gemm_for_test`].
        fn rocm_hipblaslt_guarded_gemm_for_test(
            m: i32,
            n: i32,
            k: i32,
            bf16: bool,
            a: &[u16],
            b: &[u16],
            guard: usize,
            at_start: bool,
        ) -> Result<Vec<u16>>;

        /// Raw counters of the ROCm command encoders (issue #4256): created,
        /// destroyed, reused, idle. Four zeros off ROCm. Prefer
        /// [`crate::rocm_encoders::encoder_stats`].
        fn rocm_encoder_stats() -> Vec<u64>;

        /// Test-only (issue #4117): `mlx::core::clear_streams()`. On ROCm it
        /// destroys every command encoder, releasing each stream's hipBLASLt
        /// handle seat; later ops get new encoders. Prefer
        /// [`crate::rocm_hipblaslt_handles::clear_streams_for_test`].
        fn clear_streams_for_test();

        /// Test-only (issue #2643): one element of an evaluated,
        /// row-contiguous float32 array through the bridge's read-only host
        /// path. Errors for another dtype, a non-contiguous array or an
        /// index past the end. Prefer the wrapper
        /// [`crate::rocm_host_shadow::host_read_f32_for_test`].
        fn host_read_f32_for_test(arr: &MlxArray, index: usize) -> Result<f32>;

        /// Test-only (issue #2643): writes one element of an evaluated,
        /// row-contiguous float32 array through `array::data<T>()`, the
        /// mutable host path. Errors as `host_read_f32_for_test` does. Prefer
        /// the wrapper [`crate::rocm_host_shadow::host_write_f32_for_test`].
        fn host_write_f32_for_test(arr: &MlxArray, index: usize, value: f32) -> Result<()>;

        /// Test-only seam (issue #2147): replaces the wavefront width the
        /// ROCm port tables are checked against for the rest of the process
        /// (0 restores the hardware value), so the wave64 refusal can be
        /// exercised on a wave32 host. `make verify-kernel-port-dispatch`
        /// fails on a call outside test code. The port predicates' Rust
        /// gates cache a `true` answer, so set it before the first
        /// predicate call, in a test binary of its own.
        fn set_rocm_port_warp_size_for_tests(warp_size: i32);

        /// Test-only (issue #1804): a lazy array whose evaluation fails on
        /// the GPU. `kind` 0 launches a kernel with a 2048-thread block, which
        /// HIP rejects synchronously; `kind` 1 launches a kernel that writes
        /// far outside its buffer, an asynchronous queue fault after which the
        /// device context is unusable for the rest of the process. Built
        /// through the same custom-kernel path the fused ports use, so
        /// [`try_eval`] on the result exercises the real launch, wait and
        /// error path. Errors on backends other than ROCm. Prefer the typed
        /// wrapper [`crate::rocm_faults::fault_probe_array`].
        fn rocm_fault_probe_array(kind: i32) -> Result<UniquePtr<MlxArray>>;

        /// Test-only (issue #2149): one `fast::hip_kernel` launch under a
        /// fixed name with no template args, returning an array of
        /// `input.size() + 1` elements (f16 when `f16_output`, else f32):
        /// `inp_shape[0]` (-1 for a 0-d input) followed by the input's
        /// values. Two calls that differ only in the input's dtype, the
        /// output's dtype or the input's 0-d-ness must not share a compiled
        /// module.
        /// Errors on backends other than ROCm and for an input that is not a
        /// float32, float16 or bfloat16 array, 0-d or 1-d with 1 to 1024
        /// elements. Prefer the wrapper
        /// [`crate::rocm_faults::jit_key_probe_array`].
        fn rocm_jit_key_probe(input: &MlxArray, f16_output: bool) -> Result<UniquePtr<MlxArray>>;

        /// Test-only (issue #2183): one `fast::hip_kernel` launch named
        /// `mlxcel_jit_race_probe_v<variant>` returning a float32 array whose
        /// element `i` is `input[i] * 2 + 1`. The first launch of a variant
        /// in a process misses the JIT module cache and compiles; later
        /// launches hit it. Errors on backends other than ROCm, for an input
        /// that is not a 1-d float32 array of 1 to 1024 elements, and for a
        /// negative variant. Prefer the wrapper
        /// [`crate::rocm_faults::jit_race_probe_array`].
        fn rocm_jit_race_probe_array(input: &MlxArray, variant: i32)
        -> Result<UniquePtr<MlxArray>>;

        /// True when this backend has a BitLinear kernel port, that is Metal,
        /// CUDA or ROCm (issues #1803, #1862), read from the kernel's port
        /// table, so false on a wave64 ROCm device (#2147). Separate from
        /// `custom_kernels_available` on purpose: kernels are ported one at a
        /// time, so "this backend has fused kernels" and "this backend has
        /// *this* kernel" stopped being the same question the moment ROCm got
        /// its first port.
        fn bitlinear_kernel_available() -> bool;

        /// True when this backend has both fused decode-MoE kernel ports
        /// (gate-up and down), that is Metal, CUDA or ROCm (issues #1803,
        /// #2065). Read from the kernels' own port tables, so the
        /// `MLXCEL_FUSED_MOE` gate and the launchers behind it
        /// ([`fused_moe_expert_kernel`], [`fused_moe_geglu_kernel`]) cannot
        /// disagree. False while the default device is the CPU
        /// (`MLXCEL_DEVICE=cpu`), where a custom kernel cannot run.
        fn fused_moe_kernels_available() -> bool;

        /// True when this backend has the fused decode-MoE down kernel port
        /// alone, which Nemotron-H's [`fused_moe_forward`] reuses for its fc2
        /// (issue #2065). Its opt-in `MLXCEL_FUSED_MOE_RELU2` branch also needs
        /// the fc1 squared-ReLU port and declines to `gather_qmm` without it.
        /// False while the default device is the CPU.
        fn moe_down_kernel_available() -> bool;

        /// True when this backend has both kernels of [`fused_moe_forward`]'s
        /// opt-in `MLXCEL_FUSED_MOE_RELU2` branch (the fc1 squared-ReLU kernel
        /// and the down kernel), that is Metal or ROCm (issue #2069). The
        /// branch reads this same predicate, so where it is false the flag
        /// leaves the `gather_qmm` routed path in place.
        fn fused_moe_relu2_kernels_available() -> bool;

        /// Whether `quantized_matmul` for this transposed affine projection
        /// runs the same dense GEMM as `dequantize` + `matmul`, so the two
        /// return the same bytes (lablup/mlxcel#2081). Reads the
        /// QuantizedMatmul route on ROCm; true on every other backend, whose
        /// rule is the output-tile count in
        /// [`crate::layers::prefill_dense_gemm_eligible`]. `biases` may be
        /// null.
        unsafe fn quantized_matmul_matches_dense_gemm(
            x: &MlxArray,
            weight: &MlxArray,
            scales: &MlxArray,
            biases: *const MlxArray,
            group_size: i32,
            bits: i32,
        ) -> bool;

        /// True when this backend has a fused affine 1-bit kernel port
        /// (Metal). Other backends run 1-bit weights through the dequantize
        /// graph (issue #1370).
        fn one_bit_kernel_available() -> bool;

        /// True when the MLX Metal backend is available at runtime (macOS
        /// Apple Silicon). False on CUDA-only and CPU-only builds. Mirrors the
        /// `mlx::core::metal::is_available()` gate that picks the Metal vs CUDA
        /// kernel port, so Rust callers can choose a backend-specific default
        /// without a compile-time cfg. See issue #626.
        fn metal_is_available() -> bool;

        /// True when the MLX CUDA backend is available at runtime. False on
        /// Metal-only and CPU-only builds. Backend-agnostic (`no_cuda` stub off
        /// CUDA), so Rust callers can choose a backend-specific default without
        /// a compile-time cfg. Used by the paged-attention decode gate to allow
        /// the fused native kernel on CUDA. See issue #634.
        fn cuda_is_available() -> bool;

        /// Fused sampling: top-k + top-p + min-p on the untempered
        /// distribution, then one temperature scaling, then the categorical
        /// draw, in a single C++ call to minimize FFI round-trips (chain
        /// order per issue #1379, matching the llama-server sampler chain).
        /// Input: 2D logits [batch, vocab] (already sliced, penalties applied)
        /// Returns sampled token
        fn fused_sample(
            logits: &MlxArray,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            min_p: f32,
        ) -> UniquePtr<MlxArray>;

        /// [`fused_sample`] with the in-chain XTC filter active (#1379): XTC
        /// runs after min-p, on the softmax of the filtered row, gated on
        /// `xtc_gate < xtc_probability` where `xtc_gate` is a lazy `[1]` f32
        /// uniform draw the caller made (one per sampling step, shared with
        /// [`fused_sample_probs_xtc`] so the token and the reported
        /// distribution see the same gate outcome). `xtc_special_tokens` are
        /// token ids XTC never removes. XTC-active configurations always take
        /// the stock chain, never the Gumbel-max or rejection kernels.
        fn fused_sample_xtc(
            logits: &MlxArray,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            min_p: f32,
            xtc_threshold: f32,
            xtc_probability: f32,
            xtc_special_tokens: &[i32],
            xtc_gate: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Pre-#900 reference sampler: identical to [`fused_sample`] except
        /// that the no-filter stochastic path always uses
        /// `random::categorical` instead of the Gumbel-max kernel. Kept so the
        /// A/B microbenchmark and the parity tests can exercise both arms in
        /// one process without restarting under a different env.
        fn fused_sample_categorical(
            logits: &MlxArray,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            min_p: f32,
        ) -> UniquePtr<MlxArray>;

        /// The exact categorical distribution [`fused_sample`] draws from
        /// (#902), as a float32 `[batch, vocab]` row-normalized probability
        /// tensor. Shares the filter chain with [`fused_sample`] in C++, so
        /// its support and relative masses cannot drift from the sampler.
        ///
        /// A greedy configuration (`temperature == 0.0` or `top_k == 1`)
        /// returns the one-hot indicator at the argmax, which is the
        /// degenerate proposal distribution of a greedily-proposing drafter.
        ///
        /// The softmax runs in float32 regardless of the logit dtype: entries
        /// are read back to the host and compared against a uniform draw,
        /// where an f16 probability would underflow below ~6e-8 and turn a
        /// legitimately small acceptance ratio into an unconditional accept.
        fn fused_sample_probs(
            logits: &MlxArray,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            min_p: f32,
        ) -> UniquePtr<MlxArray>;

        /// [`fused_sample_probs`] for an XTC-active configuration: the
        /// distribution [`fused_sample_xtc`] draws from when handed the same
        /// `xtc_gate` array.
        fn fused_sample_probs_xtc(
            logits: &MlxArray,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            min_p: f32,
            xtc_threshold: f32,
            xtc_probability: f32,
            xtc_special_tokens: &[i32],
            xtc_gate: &MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Softmax-free Gumbel-max categorical sampling (#900), called
        /// directly. `logits` is 2-D `[batch, vocab]`; returns a `[batch]`
        /// uint32 token-id array drawn from `softmax(logits / temperature)`.
        /// Requires `temperature > 0` and a backend for which
        /// [`sampling_gumbel_available`] reports support.
        ///
        /// `Result` because the launcher refuses on a backend with no kernel
        /// port rather than falling into the Metal arm and aborting the process
        /// on a C++ throw across a `noexcept` extern (issue #1885). Production
        /// never sees that `Err`: it gates on the support predicate above and
        /// takes the graph fallback. A direct caller gets a named error.
        fn gumbel_max_sample(logits: &MlxArray, temperature: f32) -> Result<UniquePtr<MlxArray>>;

        /// True when [`fused_sample`]'s no-filter stochastic path takes the
        /// Gumbel-max kernel: the default device is the GPU, its backend has a
        /// Gumbel-max port (Metal, CUDA or ROCm) and `MLXCEL_SAMPLING_GUMBEL`
        /// is not falsy.
        /// The env value is read once per process.
        fn sampling_gumbel_available() -> bool;

        /// The backend half of [`sampling_gumbel_available`], ignoring
        /// `MLXCEL_SAMPLING_GUMBEL`: true when the default device is the GPU
        /// and its backend has a Gumbel-max port.
        fn sampling_gumbel_backend_supported() -> bool;

        /// Threadgroups the Gumbel-max kernel cooperates on one row with, for a
        /// `[batch, vocab]` launch. Always a power of two in `[1, 64]`. Exposed
        /// so tests can pin that the sampled id does not depend on it.
        fn gumbel_sample_num_splits(batch: i32, vocab: i32) -> i32;

        /// Dual-pivot rejection sampling for top-k / top-p / min-p (#901),
        /// forced. Bypasses the `MLXCEL_SAMPLING_REJECTION` gate and takes an
        /// explicit round cap so a test can drive the cap-overflow fallback.
        /// Returns `[batch]` uint32 token ids.
        ///
        /// `Result` because the launcher refuses on a backend with no kernel
        /// port rather than falling into the Metal arm and aborting the process
        /// on a C++ throw across a `noexcept` extern (issue #1885). Production
        /// never sees that `Err`: it gates on the support predicate above and
        /// takes the graph fallback. A direct caller gets a named error.
        fn fused_sample_rejection(
            logits: &MlxArray,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            min_p: f32,
            max_rounds: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// The production rejection launch with an explicit round cap (#901),
        /// landed and checked in place. Shares the overflow counting rule with
        /// the deferred drain, so a test can pin that rule and its report
        /// without depending on the best-effort ring that delivers the flags in
        /// production. Shares the guarded launcher with
        /// [`fused_sample_rejection`], so it is `Result` for the same reason.
        fn fused_sample_rejection_deferred(
            logits: &MlxArray,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            min_p: f32,
            max_rounds: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Raw rejection kernel outputs stacked as `[3, batch]` uint32: row 0
        /// sampled ids, row 1 the per-row converged flag, row 2 rounds
        /// consumed. No host readback and no fallback, so a test observes the
        /// kernel's own verdict.
        fn sampling_rejection_probe(
            logits: &MlxArray,
            temperature: f32,
            top_k: i32,
            top_p: f32,
            min_p: f32,
            max_rounds: i32,
        ) -> UniquePtr<MlxArray>;

        /// True when [`fused_sample`]'s filtered path (any of top-k, top-p,
        /// min-p active) takes the rejection kernel: the backend supports it
        /// and `MLXCEL_SAMPLING_REJECTION` is not falsy. Read once per process.
        fn sampling_rejection_available() -> bool;

        /// The backend half of [`sampling_rejection_available`], ignoring
        /// `MLXCEL_SAMPLING_REJECTION`: true when the default device is the GPU
        /// and its backend has a rejection-sampling port.
        fn sampling_rejection_backend_supported() -> bool;

        /// Pure routing policy (#901): would `fused_sample` send this
        /// configuration to the rejection kernel, ignoring backend support and
        /// the env switch? The kernel replaces a sort, so it is routed only
        /// where the stock chain sorts (top-p active), and the top-k + top-p
        /// combination is capped at the vocabulary where it measured a win.
        /// Pure host arithmetic, so it answers on a CPU-only build too.
        fn sampling_rejection_routes(vocab: i32, top_k: i32, top_p: f32, min_p: f32) -> bool;

        /// The vocabulary ceiling [`sampling_rejection_routes`] applies to
        /// top-k and top-p together on this build: the compile-time
        /// `REJECTION_JOINT_VOCAB_MAX` in `mlx_cxx_bridge.cpp`, 152064 on a
        /// ROCm build (gfx1151, #2157) and 32768 on every other build (M1
        /// Ultra, #901). It is chosen by build flag, never by a runtime
        /// backend check.
        fn sampling_rejection_joint_vocab_max() -> i32;

        /// Threads per threadgroup the rejection kernel launches with. The
        /// determinism argument rests on this being fixed, so it is exposed.
        fn sampling_rejection_threadgroup_size() -> i32;

        /// Rejection rounds the production path allows before falling back to
        /// the `argpartition` chain.
        fn sampling_rejection_max_rounds() -> i32;

        /// Rows that exhausted the rejection round cap since process start (or
        /// since the last [`sampling_dispatch_reset`]).
        fn sampling_rejection_cap_overflow_rows() -> u64;

        /// Launches in which at least one row exhausted the cap and the whole
        /// launch therefore fell back.
        fn sampling_rejection_cap_overflow_launches() -> u64;

        /// Bitmask of sampling dispatch outcome kinds recorded but not yet
        /// drained. Zero on nearly every sampling step, so the hot-path check
        /// costs one load.
        fn sampling_dispatch_pending_kinds() -> u32;

        /// Pop one pending dispatch outcome description, or `""` when nothing
        /// is pending.
        fn sampling_dispatch_drain_report() -> String;

        /// Every dispatch outcome description recorded since the last reset,
        /// newline-joined, in kind order. NON-DESTRUCTIVE, unlike
        /// [`sampling_dispatch_drain_report`], which the INFO logger consumes.
        /// A test or a benchmark sharing a process with other samplers must use
        /// this one: whichever caller drains first consumes the record.
        fn sampling_dispatch_recorded_report() -> String;

        /// Inspect every deferred rejection launch that has landed, now.
        /// Still non-blocking: a launch that has not landed is left for later.
        /// For tests, which would otherwise depend on a subsequent sampler call
        /// to trigger the deferred check.
        fn sampling_dispatch_drain_pending();

        /// Clear every recorded dispatch outcome and both cap-overflow
        /// counters. The state is process-wide; tests need a clean slate.
        fn sampling_dispatch_reset();

        /// Test-only. Stash a launch into slot 0 of the pending-verification
        /// ring whose event is valid, signalled, and carries an error, the
        /// shape a genuinely failed command buffer produces at MLX 81ba1c6a
        /// (ml-explore/mlx#3742). Exercises the Failed branch of the deferred
        /// drain without needing a real command-buffer failure.
        fn sampling_dispatch_stash_failed_launch_for_test();

        /// Test-only. True while the error the stash above attached has not
        /// been consumed by `Error::check()` (which `array::is_available()`
        /// would have done through `Event::check_error()`).
        fn sampling_dispatch_stashed_test_error_is_valid() -> bool;

        /// Test-only. True once slot 0 no longer holds a stashed launch.
        fn sampling_dispatch_stashed_test_slot_is_empty() -> bool;

        // SSM (State Space Model) primitives for Mamba/Jamba/Nemotron-H.
        /// Cumulative sum along axis
        fn cumsum(a: &MlxArray, axis: i32, reverse: bool, inclusive: bool) -> UniquePtr<MlxArray>;

        /// Lower triangular matrix (keeps elements on and below k-th diagonal)
        fn tril(a: &MlxArray, k: i32) -> UniquePtr<MlxArray>;

        /// Upper triangular matrix (keeps elements on and above k-th diagonal)
        fn triu(a: &MlxArray, k: i32) -> UniquePtr<MlxArray>;

        /// Clip values to range [a_min, a_max]
        fn clip(a: &MlxArray, a_min: &MlxArray, a_max: &MlxArray) -> UniquePtr<MlxArray>;

        /// log(1 + x) - numerically stable for small x
        fn log1p(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Softplus activation: log(1 + exp(x))
        fn softplus(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// 1D convolution with groups support (for depthwise conv when groups=channels)
        fn conv1d(
            input: &MlxArray,
            weight: &MlxArray,
            stride: i32,
            padding: i32,
            dilation: i32,
            groups: i32,
        ) -> UniquePtr<MlxArray>;

        /// Fallible 1D convolution.
        ///
        /// Same effect as [`conv1d`], but declared `-> Result` so cxx catches
        /// any MLX C++ exception at the FFI boundary and returns it as a Rust
        /// `Err` instead of letting it cross uncaught and abort the process.
        /// MLX validates conv shapes eagerly at graph-build time, so a shape
        /// mismatch (e.g. input/weight channel mismatch) throws at op
        /// construction (not only at eval); this variant catches that. Used on
        /// the audio-encoder depthwise-conv path whose input shapes derive from
        /// the runtime audio length.
        fn try_conv1d(
            input: &MlxArray,
            weight: &MlxArray,
            stride: i32,
            padding: i32,
            dilation: i32,
            groups: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Swap axes (convenient for SSM attention)
        fn swap_axes(a: &MlxArray, axis1: i32, axis2: i32) -> UniquePtr<MlxArray>;

        // Core ops additions.
        /// Create identity matrix of size n x n
        fn identity(n: i32, dtype: i32) -> UniquePtr<MlxArray>;

        /// Create lower triangular matrix of ones
        fn tri(n: i32, m: i32, k: i32, dtype: i32) -> UniquePtr<MlxArray>;

        /// Unflatten axis into given shape
        fn unflatten(a: &MlxArray, axis: i32, shape: &[i32]) -> UniquePtr<MlxArray>;

        /// View array with given shape and strides
        fn as_strided(
            a: &MlxArray,
            shape: &[i32],
            strides: &[i64],
            offset: usize,
        ) -> UniquePtr<MlxArray>;

        /// Ensure the array memory is contiguous
        fn contiguous(a: &MlxArray, allow_col_major: bool) -> UniquePtr<MlxArray>;

        /// Broadcast a list of arrays against one another (returns i-th result)
        unsafe fn broadcast_arrays_get(
            arrays: &[*const MlxArray],
            index: usize,
        ) -> UniquePtr<MlxArray>;

        /// Number of results from broadcast_arrays
        unsafe fn broadcast_arrays_count(arrays: &[*const MlxArray]) -> usize;

        /// Floor division element-wise
        fn floor_divide(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Element-wise equality check (with nan handling option)
        fn array_equal(a: &MlxArray, b: &MlxArray, equal_nan: bool) -> UniquePtr<MlxArray>;

        /// Check if arrays are close within tolerances (returns scalar bool array)
        fn allclose(a: &MlxArray, b: &MlxArray, rtol: f64, atol: f64) -> UniquePtr<MlxArray>;

        /// Element-wise close check within tolerances
        fn isclose(a: &MlxArray, b: &MlxArray, rtol: f64, atol: f64) -> UniquePtr<MlxArray>;

        /// Compute median over all elements
        fn median_all(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Compute median along axis
        fn median_axis(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Cumulative log-sum-exp along axis
        fn logcumsumexp(
            a: &MlxArray,
            axis: i32,
            reverse: bool,
            inclusive: bool,
        ) -> UniquePtr<MlxArray>;

        /// Bitwise invert
        fn bitwise_invert(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Real part of complex array
        fn real_part(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Imaginary part of complex array
        fn imag_part(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Complex conjugate
        fn conjugate(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Reinterpret array as given dtype (bitwise view)
        fn view(a: &MlxArray, dtype: i32) -> UniquePtr<MlxArray>;

        /// Kronecker product of two arrays
        fn kron(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// addmm: beta * c + alpha * (a @ b)
        fn addmm(
            c: &MlxArray,
            a: &MlxArray,
            b: &MlxArray,
            alpha: f32,
            beta: f32,
        ) -> UniquePtr<MlxArray>;

        /// Block-sparse masked matrix multiply
        unsafe fn block_masked_mm(
            a: &MlxArray,
            b: &MlxArray,
            block_size: i32,
            mask_out: *const MlxArray,
            mask_lhs: *const MlxArray,
            mask_rhs: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Segmented matrix multiply
        fn segmented_mm(a: &MlxArray, b: &MlxArray, segments: &MlxArray) -> UniquePtr<MlxArray>;

        /// Hadamard transform, orthonormal: MLX scales by 1/sqrt(N)
        fn hadamard_transform(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Hadamard transform with an explicit scale instead of MLX's default
        fn hadamard_transform_scaled(a: &MlxArray, scale: f32) -> UniquePtr<MlxArray>;

        /// Number of elements along axes as scalar array
        fn number_of_elements(
            a: &MlxArray,
            axes: &[i32],
            inverted: bool,
            dtype: i32,
        ) -> UniquePtr<MlxArray>;

        // Convolution additions.
        /// 3D convolution
        fn conv3d(
            input: &MlxArray,
            weight: &MlxArray,
            stride_d: i32,
            stride_h: i32,
            stride_w: i32,
            padding_d: i32,
            padding_h: i32,
            padding_w: i32,
            dilation_d: i32,
            dilation_h: i32,
            dilation_w: i32,
            groups: i32,
        ) -> UniquePtr<MlxArray>;

        /// 1D transposed convolution
        fn conv_transpose1d(
            input: &MlxArray,
            weight: &MlxArray,
            stride: i32,
            padding: i32,
            dilation: i32,
            output_padding: i32,
            groups: i32,
        ) -> UniquePtr<MlxArray>;

        /// 2D transposed convolution
        fn conv_transpose2d(
            input: &MlxArray,
            weight: &MlxArray,
            stride_h: i32,
            stride_w: i32,
            padding_h: i32,
            padding_w: i32,
            dilation_h: i32,
            dilation_w: i32,
            output_padding_h: i32,
            output_padding_w: i32,
            groups: i32,
        ) -> UniquePtr<MlxArray>;

        /// 3D transposed convolution
        fn conv_transpose3d(
            input: &MlxArray,
            weight: &MlxArray,
            stride_d: i32,
            stride_h: i32,
            stride_w: i32,
            padding_d: i32,
            padding_h: i32,
            padding_w: i32,
            dilation_d: i32,
            dilation_h: i32,
            dilation_w: i32,
            output_padding_d: i32,
            output_padding_h: i32,
            output_padding_w: i32,
            groups: i32,
        ) -> UniquePtr<MlxArray>;

        // Einsum.
        /// Einsum contraction
        unsafe fn einsum(subscripts: &str, operands: &[*const MlxArray]) -> UniquePtr<MlxArray>;

        // Linear algebra (linalg).
        /// Vector/matrix norm along axis
        fn linalg_norm(a: &MlxArray, axis: i32, keepdims: bool) -> UniquePtr<MlxArray>;

        /// Vector/matrix norm with numeric ord along axis
        fn linalg_norm_ord(
            a: &MlxArray,
            ord: f64,
            axis: i32,
            keepdims: bool,
        ) -> UniquePtr<MlxArray>;

        /// Vector/matrix norm with string ord (e.g. "fro", "nuc") along axis
        fn linalg_norm_str(
            a: &MlxArray,
            ord: &str,
            axis: i32,
            keepdims: bool,
        ) -> UniquePtr<MlxArray>;

        /// QR decomposition — Q matrix
        fn linalg_qr_q(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// QR decomposition — R matrix
        fn linalg_qr_r(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// SVD — U matrix
        fn linalg_svd_u(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// SVD — singular values S
        fn linalg_svd_s(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// SVD — Vt matrix
        fn linalg_svd_vt(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Matrix inverse
        fn linalg_inv(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Moore-Penrose pseudoinverse
        fn linalg_pinv(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Cholesky decomposition
        fn linalg_cholesky(a: &MlxArray, upper: bool) -> UniquePtr<MlxArray>;

        /// Solve linear system a @ x = b
        fn linalg_solve(a: &MlxArray, b: &MlxArray) -> UniquePtr<MlxArray>;

        /// Solve triangular linear system
        fn linalg_solve_triangular(a: &MlxArray, b: &MlxArray, upper: bool) -> UniquePtr<MlxArray>;

        /// LU decomposition — P permutation
        fn linalg_lu_p(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// LU decomposition — L lower triangular
        fn linalg_lu_l(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// LU decomposition — U upper triangular
        fn linalg_lu_u(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// LU factorization — LU combined matrix
        fn linalg_lu_factor_lu(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// LU factorization — pivots
        fn linalg_lu_factor_pivots(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Eigen decomposition — eigenvalues
        fn linalg_eig_values(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Eigen decomposition — eigenvectors
        fn linalg_eig_vectors(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Eigenvalues only
        fn linalg_eigvals(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Symmetric eigen decomposition — eigenvalues (default UPLO="L")
        fn linalg_eigh_values(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Symmetric eigen decomposition — eigenvectors (default UPLO="L")
        fn linalg_eigh_vectors(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Symmetric eigenvalues only
        fn linalg_eigvalsh(a: &MlxArray) -> UniquePtr<MlxArray>;

        /// Cross product along axis
        fn linalg_cross(a: &MlxArray, b: &MlxArray, axis: i32) -> UniquePtr<MlxArray>;

        /// Triangular matrix inverse
        fn linalg_tri_inv(a: &MlxArray, upper: bool) -> UniquePtr<MlxArray>;

        /// Cholesky factor inverse
        fn linalg_cholesky_inv(a: &MlxArray, upper: bool) -> UniquePtr<MlxArray>;

        // FFT.
        /// 1D FFT with explicit n and axis
        fn fft(a: &MlxArray, n: i32, axis: i32) -> UniquePtr<MlxArray>;

        /// 1D inverse FFT
        fn ifft(a: &MlxArray, n: i32, axis: i32) -> UniquePtr<MlxArray>;

        /// 1D real FFT
        fn rfft(a: &MlxArray, n: i32, axis: i32) -> UniquePtr<MlxArray>;

        /// 1D inverse real FFT
        fn irfft(a: &MlxArray, n: i32, axis: i32) -> UniquePtr<MlxArray>;

        /// 2D FFT
        fn fft2(a: &MlxArray, n: &[i32], axes: &[i32]) -> UniquePtr<MlxArray>;

        /// 2D inverse FFT
        fn ifft2(a: &MlxArray, n: &[i32], axes: &[i32]) -> UniquePtr<MlxArray>;

        /// 2D real FFT
        fn rfft2(a: &MlxArray, n: &[i32], axes: &[i32]) -> UniquePtr<MlxArray>;

        /// 2D inverse real FFT
        fn irfft2(a: &MlxArray, n: &[i32], axes: &[i32]) -> UniquePtr<MlxArray>;

        /// N-dimensional FFT with explicit axes
        fn fftn_axes(a: &MlxArray, n: &[i32], axes: &[i32]) -> UniquePtr<MlxArray>;

        /// N-dimensional inverse FFT with explicit axes
        fn ifftn_axes(a: &MlxArray, n: &[i32], axes: &[i32]) -> UniquePtr<MlxArray>;

        /// N-dimensional real FFT with explicit axes
        fn rfftn_axes(a: &MlxArray, n: &[i32], axes: &[i32]) -> UniquePtr<MlxArray>;

        /// N-dimensional inverse real FFT with explicit axes
        fn irfftn_axes(a: &MlxArray, n: &[i32], axes: &[i32]) -> UniquePtr<MlxArray>;

        /// FFT shift along axes
        fn fftshift(a: &MlxArray, axes: &[i32]) -> UniquePtr<MlxArray>;

        /// Inverse FFT shift along axes
        fn ifftshift(a: &MlxArray, axes: &[i32]) -> UniquePtr<MlxArray>;

        // Random.
        /// Create a random key from seed
        fn random_key(seed: u64) -> UniquePtr<MlxArray>;

        /// Split key into num subkeys (returns array of shape [num, 2])
        fn random_split_key(key: &MlxArray, num: i32) -> UniquePtr<MlxArray>;

        /// Uniform random in [low, high)
        unsafe fn random_uniform(
            low: f32,
            high: f32,
            shape: &[i32],
            dtype: i32,
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Standard normal random samples
        unsafe fn random_normal(
            shape: &[i32],
            dtype: i32,
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Bernoulli random samples with probability p
        unsafe fn random_bernoulli_p(
            p: f32,
            shape: &[i32],
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Random integers in [low, high)
        unsafe fn random_randint(
            low: i32,
            high: i32,
            shape: &[i32],
            dtype: i32,
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Truncated normal random samples
        unsafe fn random_truncated_normal(
            lower: f32,
            upper: f32,
            shape: &[i32],
            dtype: i32,
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Raw random words (`random::bits`): `width` bytes per element,
        /// returned as uint32 / uint16 / uint8. A null `key` draws from the
        /// default key sequence, which is how the fused samplers draw their
        /// Philox key, so a test can recover the key a launch will use.
        unsafe fn random_bits(
            shape: &[i32],
            width: i32,
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Raw uint32 words `[rows, cols]` with one key per row: `keys` is
        /// `[rows, 2]` uint32, row `r` is drawn from key `r` alone with the
        /// column as its counter, independent of `rows` (issue #4135).
        fn random_bits_row_keys(keys: &MlxArray, cols: i32) -> UniquePtr<MlxArray>;

        /// Gumbel random samples
        unsafe fn random_gumbel(
            shape: &[i32],
            dtype: i32,
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Laplace random samples
        unsafe fn random_laplace(
            shape: &[i32],
            dtype: i32,
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Random permutation of integers 0..x
        unsafe fn random_permutation(x: i32, key: *const MlxArray) -> UniquePtr<MlxArray>;

        /// Random permutation of array along axis
        unsafe fn random_permutation_array(
            a: &MlxArray,
            axis: i32,
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        /// Multivariate normal random samples
        unsafe fn random_multivariate_normal(
            mean: &MlxArray,
            cov: &MlxArray,
            shape: &[i32],
            dtype: i32,
            key: *const MlxArray,
        ) -> UniquePtr<MlxArray>;

        // Quantization additions.
        /// Quantize weights once and retain the result triple.
        fn quantize_weights(
            w: &MlxArray,
            group_size: i32,
            bits: i32,
        ) -> UniquePtr<MlxQuantizedWeights>;

        /// Quantize weights once with an explicit MLX quantization mode.
        fn quantize_weights_with_mode(
            w: &MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> UniquePtr<MlxQuantizedWeights>;

        /// `quantize_weights_with_mode` with MLX's NVFP4 tensor scale: the
        /// block scales are encoded relative to `global_scale` (a one-element
        /// f32 array), as mlx-lm's `quantize_model(..., global_scale=True)`
        /// does per expert. MLX accepts it for `nvfp4` only.
        /// Used by: the per-expert global-scale tests in `switch_layers`
        fn quantize_weights_with_global_scale(
            w: &MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
            global_scale: &MlxArray,
        ) -> UniquePtr<MlxQuantizedWeights>;

        /// Quantize result — quantized weights
        fn quantized_weights_w(weights: &MlxQuantizedWeights) -> UniquePtr<MlxArray>;

        /// Quantize result — scales
        fn quantized_weights_scales(weights: &MlxQuantizedWeights) -> UniquePtr<MlxArray>;

        /// Whether the quantize result contains affine biases.
        fn quantized_weights_has_biases(weights: &MlxQuantizedWeights) -> bool;

        /// Quantize result — biases
        fn quantized_weights_biases(weights: &MlxQuantizedWeights) -> UniquePtr<MlxArray>;

        /// Quantize weights — quantized weights
        fn quantize_weights_w(w: &MlxArray, group_size: i32, bits: i32) -> UniquePtr<MlxArray>;

        /// Quantize weights — scales
        fn quantize_weights_scales(w: &MlxArray, group_size: i32, bits: i32)
        -> UniquePtr<MlxArray>;

        /// Quantize weights — biases
        fn quantize_weights_biases(w: &MlxArray, group_size: i32, bits: i32)
        -> UniquePtr<MlxArray>;

        // -------------------------------------------------------------------
        // Fused Sparse-V SDPA Metal kernel.
        // -------------------------------------------------------------------
        /// Fused-skip Sparse-V weighted sum (Turbo4Asym KV cache, optimized).
        ///
        /// Runs a Metal kernel that computes
        ///   `out[b, h, q, d] = Σ_t attn_weights[b, h, q, t] * V_dq[b, h, t, d]`
        /// while *skipping per-thread* the inner-loop work for tokens whose
        /// attention weight ≤ `threshold`. The output is *unrotated* — the
        /// caller must apply the inverse `signs1 · WHT · signs2` Turbo4
        /// rotation to produce the final FP16 attention output.
        ///
        /// Inputs (caller must pre-flatten):
        /// - `attn_weights`: `[B*Hq, Tq, Tk]` FP32 — post-softmax weights.
        /// - `v_packed`:     `[B*Hkv, Tk, D/2]` UINT8 — nibble-packed indices.
        /// - `v_rescale`:    `[B*Hkv, Tk]` FP16 — precomputed per-token
        ///   rescale `norm[t] / max(|y_hat[t]|, 1e-10)`. The
        ///   previous kernel implementation re-derived this on-GPU per token
        ///   via a `log2(Dim) + 2`-barrier threadgroup tree reduction; that
        ///   reduction dominated decode latency on M5 Max at 4 K context
        ///   for `turbo4-asym` (A/B). Precomputing eliminates the
        ///   threadgroup barriers from the kernel hot path.
        /// - `codebook`:     `[16]` FP32 — Lloyd-Max centroids.
        /// - `dim`: head dimension `D`.
        /// - `n_rep`: `Hq / Hkv` (1 for non-grouped attention).
        /// - `threshold`: alive cutoff. `0.0` disables skipping.
        ///
        /// Output: `[B*Hq, Tq, D]` FP32.
        ///
        /// Metal-only — fails to link on non-macOS targets. Callers are
        /// expected to gate via `KVCache::sparse_v_attention`, which only
        /// dispatches when on macOS + Turbo4Asym + threshold > 0.
        fn turbo_sparse_v_weighted_sum(
            attn_weights: &MlxArray,
            v_packed: &MlxArray,
            v_rescale: &MlxArray,
            codebook: &MlxArray,
            dim: i32,
            n_rep: i32,
            threshold: f32,
        ) -> Result<UniquePtr<MlxArray>>;

        // -------------------------------------------------------------------
        // Fused Turbo4Delegated cold-V weighted-sum kernel.
        // -------------------------------------------------------------------
        /// Fused Turbo4Delegated cold-V weighted sum.
        ///
        /// Runs a Metal kernel that computes
        ///   `out_cold[b, h, q, d] = Σ_t attn_cold[b, h, q, t] * V_dq[b, h, t, d]`
        /// over the cold token range, reading the packed Turbo4 V indices
        /// directly. The dequantised cold V never materialises in global
        /// memory; that is the point (replaces the earlier
        /// `cold_v_dequant_cache` memo + per-step `concat(cold_v, hot_v)`).
        ///
        /// The output is unrotated — the caller must apply the inverse
        /// `signs1 · WHT · signs2` Turbo4 rotation to produce the rotated
        /// cold contribution, then add the hot-V matmul `attn_hot @ hot_v`
        /// to get the final FP16 SDPA output.
        ///
        /// Inputs (caller must pre-flatten):
        /// - `attn_weights_cold`: `[B*Hq, Tq, T_cold]` FP32 — post-softmax
        ///   weights restricted to the cold range. The caller slices the
        ///   full softmax output to the first `T_cold` columns.
        /// - `v_packed_cold`:     `[B*Hkv, T_cold, D/2]` UINT8 — nibble-
        ///   packed Turbo4 indices for the cold body.
        /// - `v_rescale_cold`:    `[B*Hkv, T_cold]` FP16 — precomputed
        ///   per-token rescale `norm[t] / max(|y_hat[t]|, 1e-10)` (same semantic content as the Sparse-V kernel rescale).
        /// - `codebook`:          `[16]` FP32 — Lloyd-Max centroids.
        /// - `dim`: head dimension `D`.
        /// - `n_rep`: `Hq / Hkv` (1 for non-grouped attention).
        /// - `threshold`: alive cutoff for sparse-V skipping. `0.0` runs the
        ///   full cold sweep without skipping (default for the
        ///   Turbo4Delegated decode path; gated on
        ///   `--turbo-sparse-v-threshold`).
        ///
        /// Output: `[B*Hq, Tq, D]` FP32 — unrotated cold weighted sum.
        ///
        /// Metal-only — fails to link on non-macOS targets. Callers are
        /// expected to gate via `KVCache::update_and_turbo4_delegated_attention`,
        /// which only dispatches when on macOS + Turbo4Delegated.
        fn turbo4_delegated_cold_weighted_sum(
            attn_weights_cold: &MlxArray,
            v_packed_cold: &MlxArray,
            v_rescale_cold: &MlxArray,
            codebook: &MlxArray,
            dim: i32,
            n_rep: i32,
            threshold: f32,
        ) -> Result<UniquePtr<MlxArray>>;

        /// Fused bulk rotated dequant for the Swift-LM-style
        /// Turbo4Delegated dequant-first SDPA path.
        ///
        /// Inputs:
        /// - `v_packed`:  `[B, H, T, D/2]` UINT8 packed Turbo4 V indices.
        /// - `v_rescale`: `[B, H, T, 1]` FP16 precomputed `norm/|y_hat|`.
        /// - `codebook`:  `[16]` FP32 Lloyd-Max centroids.
        /// - `dim`:       head dimension `D`.
        ///
        /// Output: `[B, H, T, D]` FP16 in rotated value basis.
        fn turbo4_delegated_bulk_dequant_rotated(
            v_packed: &MlxArray,
            v_rescale: &MlxArray,
            codebook: &MlxArray,
            dim: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        // Steel-attention-envelope fused Turbo4Delegated SDPA
        // kernel launcher. One Metal dispatch performs the entire post-Q·K
        // SDPA inline (numerically stable softmax over T_total + cold-V
        // dequant + hot-V accumulation), returning two FP32 outputs that
        // share the same softmax denominator:
        //
        // - `out_cold_pre`: `[B*Hq, Tq, D]` unrotated cold weighted sum. The
        //   host applies `signs1·WHT(signs2·)` to produce the rotated cold
        //   contribution.
        // - `out_hot`:      `[B*Hq, Tq, D]` hot weighted sum (unrotated; hot V
        //   is plain FP16 without a quantize-time rotation).
        //
        // The host sums the rotated cold contribution and the hot
        // contribution and casts to FP16. Bit-equivalent (within FP16
        // round-off) to the reference path
        // `softmax(Q·K^T·scale + mask) @ V_full` because the rotation is
        // linear and the kernel uses one shared softmax denominator.
        //
        // Inputs:
        // - `scores`:        `[B*Hq, Tq, T_total]` FP32 — pre-computed
        //   `Q·K^T * scale` with the additive mask already added (causal
        //   positions carry `-inf` so they contribute zero post-softmax).
        // - `cold_packed`:   `[B*Hkv, T_cold, D/2]` UINT8 — nibble-packed
        //   cold V indices, or a 1-token zero placeholder when `T_cold == 0`
        //   (MLX `metal_kernel` rejects zero-shape buffers).
        // - `cold_rescale`:  `[B*Hkv, T_cold]` FP16 — precomputed per-token
        //   cold-V rescale `norm[t] / max(|y_hat[t]|, 1e-10)`.
        // - `hot_v`:         `[B*Hkv, T_hot, D]` FP16 — plain FP16 hot V, or
        //   a 1-token zero placeholder when `T_hot == 0`.
        // - `codebook`:      `[16]` FP32 — Lloyd-Max centroids.
        // - `dim`:           head dimension `D` (must be a power of 2).
        // - `n_rep`:         `Hq / Hkv` (1 for non-grouped attention).
        // - `cold_offset`:   `T_cold` — number of cold tokens to sweep.
        //   Pass `0` to skip the cold loop entirely; the kernel reads no
        //   data from `cold_packed` / `cold_rescale` in that case (the
        //   placeholder buffers above are never dereferenced).
        // - `hot_offset`:    `T_hot` — number of hot tokens to sweep. Pass
        //   `0` to skip the hot loop.
        // - `threshold`:     alive cutoff for cold-V skipping. The kernel
        //   compares `exp(score - max) > threshold * sum_exp` (equivalent to
        //   `attn > threshold`). Hot tokens are never skipped.
        //
        // Metal-only — fails to link on non-macOS targets. Callers gate via
        // [`KVCache::update_and_turbo4_delegated_attention`] which only
        // dispatches the kernel on macOS + Turbo4Delegated + power-of-2 D.
        type Turbo4DelegatedSteelOutputs;

        fn turbo4_delegated_steel_sdpa(
            scores: &MlxArray,
            cold_packed: &MlxArray,
            cold_rescale: &MlxArray,
            hot_v: &MlxArray,
            codebook: &MlxArray,
            dim: i32,
            n_rep: i32,
            cold_offset: i32,
            hot_offset: i32,
            threshold: f32,
        ) -> Result<UniquePtr<Turbo4DelegatedSteelOutputs>>;

        /// Take (move out) the unrotated cold weighted sum from a steel SDPA
        /// outputs struct. After this call the struct's `out_cold_pre` slot
        /// is empty; calling again returns a null UniquePtr.
        fn steel_outputs_take_cold(o: Pin<&mut Turbo4DelegatedSteelOutputs>)
        -> UniquePtr<MlxArray>;

        /// Take (move out) the hot weighted sum from a steel SDPA outputs
        /// struct. After this call the struct's `out_hot` slot is empty.
        fn steel_outputs_take_hot(o: Pin<&mut Turbo4DelegatedSteelOutputs>) -> UniquePtr<MlxArray>;

        // Native safetensors loading (MLX-managed mmap, lazy arrays).
        /// Opaque holder for weights loaded via MLX's native load_safetensors()
        type MlxLoadedWeights;

        /// Load safetensors file using MLX's native loader (lazy arrays, MLX-managed mmap).
        /// Returns Result so C++ exceptions (bad path, corrupt file) become recoverable errors.
        fn mlx_load_safetensors(path: &str) -> Result<UniquePtr<MlxLoadedWeights>>;

        /// Number of weight entries in the loaded weights
        fn loaded_weights_len(w: &MlxLoadedWeights) -> usize;

        /// Get the name of the i-th weight entry
        fn loaded_weights_name(w: &MlxLoadedWeights, index: usize) -> String;

        /// Take (move out) the i-th weight array, leaving the slot empty
        fn loaded_weights_take(w: Pin<&mut MlxLoadedWeights>, index: usize) -> UniquePtr<MlxArray>;
    }
}

// When the CUDA vector gate rejects mismatched K/V lengths, MLX's fallback
// validates the score × V product during graph construction. Let cxx catch
// the exception before it crosses the FFI boundary. Keep the infallible API
// for callers, including those inside this crate, with a catchable Rust
// panic instead of C++ terminating the process.
mod ffi {
    pub use super::raw_ffi::*;
    use super::{UniquePtr, raw_ffi};

    /// Fast SDPA with an optional array mask.
    ///
    /// # Safety
    /// `mask` must be null or point to a live array for the duration of the call.
    pub unsafe fn fast_scaled_dot_product_attention(
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        scale: f32,
        mask: *const MlxArray,
    ) -> UniquePtr<MlxArray> {
        // SAFETY: the caller provides a null or live mask.
        unsafe { raw_ffi::fast_scaled_dot_product_attention(q, k, v, scale, mask) }
            .expect("invalid SDPA")
    }

    /// Fast SDPA with an optional array mask and per-head sinks.
    ///
    /// # Safety
    /// `mask` and `sinks` must each be null or point to a live array during the call.
    pub unsafe fn fast_scaled_dot_product_attention_with_sinks(
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        scale: f32,
        mask: *const MlxArray,
        sinks: *const MlxArray,
    ) -> UniquePtr<MlxArray> {
        // SAFETY: the caller provides null or live mask and sink pointers.
        unsafe {
            raw_ffi::fast_scaled_dot_product_attention_with_sinks(q, k, v, scale, mask, sinks)
        }
        .expect("invalid SDPA with sinks")
    }

    // The Metal 4 bridge also calls ordinary fast SDPA on non-Apple GPUs.
    /// # Safety
    /// `mask` must be null or point to a live array for the duration of the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_metal4_attention(
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        scale: f32,
        mask: *const MlxArray,
        softcap: f32,
        window_size: i32,
        use_metal4: bool,
    ) -> UniquePtr<MlxArray> {
        // SAFETY: the caller provides a null or live mask.
        unsafe {
            raw_ffi::fused_metal4_attention(q, k, v, scale, mask, softcap, window_size, use_metal4)
        }
        .expect("invalid SDPA on the Metal 4 bridge")
    }

    pub fn try_cuda_causal_row_products(
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        scale: f32,
    ) -> UniquePtr<MlxArray> {
        raw_ffi::try_cuda_causal_row_products(q, k, v, scale)
            .expect("invalid causal SDPA row products")
    }

    pub fn ffi_fast_scaled_dot_product_attention_causal(
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        scale: f32,
    ) -> UniquePtr<MlxArray> {
        raw_ffi::ffi_fast_scaled_dot_product_attention_causal(q, k, v, scale)
            .expect("invalid causal SDPA")
    }

    pub fn ffi_fast_scaled_dot_product_attention_causal_window(
        q: &MlxArray,
        k: &MlxArray,
        v: &MlxArray,
        scale: f32,
        window_size: i32,
    ) -> UniquePtr<MlxArray> {
        raw_ffi::ffi_fast_scaled_dot_product_attention_causal_window(q, k, v, scale, window_size)
            .expect("invalid windowed SDPA")
    }
}

// Re-export the FFI types and functions
pub use ffi::*;

mod deferred_eval;
// Shadows the glob-exported FFI `try_eval`: see `deferred_eval`.
pub use deferred_eval::{
    EvalError, async_eval_all_or_defer, eval_all_or_defer, take_deferred_eval_error, try_eval,
    try_eval_all,
};

/// The sorted flags of one `GatherMM` or `GatherQMM` node, as the primitive
/// carries them (issue #2241).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GatherSortedFlags {
    /// `GatherQMM` (true) or `GatherMM` (false).
    pub quantized: bool,
    /// Upstream sets this to `sorted_indices && !rhs_indices`.
    pub left_sorted: bool,
    /// Upstream sets this to `sorted_indices && !lhs_indices`; every
    /// backend's sorted MoE prefill kernel keys on it.
    pub right_sorted: bool,
}

/// Sorted flags of every `GatherMM` / `GatherQMM` node in the unevaluated
/// graph that produces `out`, in depth-first discovery order. Traversal only,
/// no eval; an evaluated array has no graph left to walk and gives an empty
/// list.
///
/// Used by: the `SwitchGLU` sorted-path regression tests (issue #2241)
#[must_use]
pub fn gather_sorted_flags(out: &MlxArray) -> Vec<GatherSortedFlags> {
    ffi::gather_sorted_flags_raw(out)
        .chunks_exact(3)
        .map(|node| GatherSortedFlags {
            quantized: node[0] != 0,
            left_sorted: node[1] != 0,
            right_sorted: node[2] != 0,
        })
        .collect()
}

/// Deprecated name for [`default_device_is_gpu`] (issue #1421).
///
/// The old name read as a hardware query, but the answer is whether the
/// process-wide MLX default device is currently the GPU: it flips to `false`
/// the moment any caller runs `set_default_device(false)`, on a machine that
/// has a GPU. Callers that want to know whether a GPU backend exists at all
/// should use [`gpu_backend_available`]; callers that want the default-device
/// answer should say so with [`default_device_is_gpu`]. Kept for one release
/// so out-of-tree callers get a compile warning instead of a break.
#[deprecated(note = "use default_device_is_gpu or gpu_backend_available")]
pub fn is_gpu_available() -> bool {
    ffi::default_device_is_gpu()
}

// Re-export cxx::UniquePtr for consumers of this crate
pub use cxx::UniquePtr;
pub use ops::{
    concatenate, concatenate_many, divide_scalar, multiply_scalar, stack, stack_owned, wht,
    wht_scaled,
};

// Re-export sampling primitives needed by generation-loop wiring (B8) and server layers.
pub use sampling::TokenBiasMap;
// Re-export the inference-session contract (issue #448, ADR 0004) so the root
// crate's compute-backend seam can construct and dispatch MLX sessions.
pub use multimodal::{
    OwnedTensor, PreparedAdapterMode, PreparedAttentionBias, PreparedModality, PreparedPositions,
    PreparedPrefill, PreparedPrefillError, PreparedTensorDType,
};
pub use session::{InferenceSession, MlxInferenceSession, SessionCapabilities};
// Re-export N-gram loop-detection so the server control plane and CLI decode
// loops can configure and run early-stop on degenerate token-repetition.
pub use loop_detection::{LoopDetectionConfig, detect_repetition_loop};
// Re-export the shared post-sample finish step (#2168) so the server batch
// scheduler and the CLI decode loops run one finish decision.
pub use decode_finish::{FinishCause, FinishHooks, FinishInput, NoStopHooks, finish_step};
// Re-export B9 observability counter accessors so the server `/metrics` handler
// can read process-wide lang-bias counters without a struct dependency.
// Includes the byte-fragment suppression counter added.
pub use sampling::{
    lang_bias_applied_total, lang_bias_byte_fragment_suppressions_total,
    lang_bias_tokens_suppressed_total,
};
// Re-export the sampling dispatch reporter and the rejection cap-overflow
// counters (#901) so callers outside this crate can prove which sampling path
// a run took without reaching into the module path.
pub use sampling_dispatch::{
    rejection_cap_overflow_launches, rejection_cap_overflow_rows, report_sampling_dispatch,
    reset_sampling_dispatch,
};

// Re-export Axis B language-steering types so downstream consumers (CLI, server, B6–B8)
// can use them without referencing the internal module path.
pub use lang_analyzer::{
    ExceptionConfig, InclusionPolicy, LangAnalyzerError, LangBiasConfig, LangBiasSet, LanguageCode,
};

// Re-export the shared mlxcel cache-root resolver (`${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}`)
// so downstream crates (e.g. the `mlxcel` CLI downloader's global model store, issue #93)
// derive their on-disk locations from the exact same root and env-var semantics the
// tokenizer language-analysis disk cache already uses.
pub use lang_analyzer::cache_root;

/// Default the CUDA NVRTC PTX cache to a persistent, MLX-pin-scoped directory
/// under the mlxcel cache root, unless `MLX_PTX_CACHE_DIR` is already set.
///
/// MLX's own default places the JIT cache in the system temp dir (the
/// overlay's per-user `$TMPDIR/mlx-<euid>/<version>/ptx`, #2539), which is
/// cleared on reboot, so the first-run kernel compilation is paid again every
/// boot. A persistent location pays it once per machine. The directory is
/// scoped by the pinned MLX commit because built-in kernels are keyed by
/// kernel name alone and are not validated against the kernel source, so those
/// entries must not survive an MLX upgrade. Custom kernels
/// (`mx.fast.cuda_kernel`) are keyed by name, template arguments and a hash of
/// the full source. No-op on non-CUDA builds, when `MLX_PTX_CACHE_DIR` is
/// already set, and when the cache root cannot be resolved or is relative
/// (the overlay then refuses `MLXCEL_CACHE_DIR` with its notice, #2797). Call
/// once at startup before the first inference.
pub fn ensure_persistent_ptx_cache() {
    if !cfg!(feature = "cuda") {
        return;
    }
    // Rule 1 of #3503: tell the overlay which group's write access on a cache
    // path component is the user's own. That is the effective gid, and only
    // when private_group proves no other account is in it; otherwise nothing
    // is handed over and the overlay refuses every group-writable component,
    // as it does when this function is never called. Done before the
    // MLX_PTX_CACHE_DIR check below so an explicit directory gets the rule too.
    #[cfg(target_os = "linux")]
    {
        // SAFETY: getegid has no preconditions and cannot fail.
        let egid = unsafe { libc::getegid() };
        let trusted =
            ptx_cache_dirs::ptx_cache_trusted_gid(private_group::own_group_is_private(), egid);
        ffi::set_ptx_cache_trusted_group(trusted.map_or(-1, i64::from));
    }
    // An empty value counts as unset, as in the overlay (#2797).
    if std::env::var_os("MLX_PTX_CACHE_DIR").is_some_and(|value| !value.is_empty()) {
        return;
    }
    let Some(root) = cache_root() else {
        return;
    };
    let commit = env!("MLXCEL_MLX_COMMIT");
    let scope = &commit[..commit.len().min(12)];
    let Some(dir) = ptx_cache_dirs::persistent_ptx_cache_dir(&root, scope) else {
        return;
    };
    // The jit_module.cpp overlay refuses a cache directory with a group- or
    // other-writable component (#2539), and a umask of 002 (user private
    // groups) would make create_dir_all produce a group-writable one, so every
    // directory created here is private. Group write left that way by earlier
    // releases is repaired: on the directories mlxcel manages, plus the root
    // when it is the default (an explicit MLXCEL_CACHE_DIR is left as the user
    // set it). On Windows the overlay checks ACLs and nothing is repaired.
    //
    // With MLXCEL_CACHE_TRUSTED_ROOT set (#3503) nothing is created or
    // repaired here. The overlay then creates each missing directory below
    // the trusted root itself, with mode 0700 and without following a
    // symlink, and refuses rather than repairs one that is not private.
    // Creating them here by path first would follow a symlink that someone
    // who can write the root put at `cuda-ptx`.
    let overlay_creates = cfg!(target_os = "linux")
        && std::env::var_os("MLXCEL_CACHE_TRUSTED_ROOT").is_some_and(|value| !value.is_empty());
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    if overlay_creates {
        // SAFETY: as for the call below.
        unsafe { native_env::set_native_var("MLX_PTX_CACHE_DIR", &dir) };
    } else if builder.create(&dir).is_ok() {
        #[cfg(unix)]
        ptx_cache_dirs::tighten_persistent_ptx_dirs(
            &root,
            &dir,
            std::env::var_os("MLXCEL_CACHE_DIR").is_none_or(|value| value.is_empty()),
        );
        // SAFETY: set_var mutates the process-global environment and is unsound
        // only under a concurrent getenv/setenv on another thread. Per this
        // function's documented contract, all in-tree callers invoke it once at
        // startup right after CLI parsing (src/main.rs, src/bin/mlx_server.rs),
        // before the first CUDA NVRTC JIT compile, any model load, or any worker
        // thread touches the environment, so no other thread is accessing it here.
        unsafe { native_env::set_native_var("MLX_PTX_CACHE_DIR", &dir) };
    }
}

/// Hand the ROCm overlay's hsaco kernel disk cache the group whose write
/// access on a cache path component counts as the user's own (Rule 1 of
/// #3527, the rule [`ensure_persistent_ptx_cache`] applies for CUDA): the
/// effective gid, and only when `private_group` proves no other account is in
/// it; otherwise nothing is handed over and the overlay refuses every
/// group-writable component. The overlay resolves the cache directory itself,
/// so this is all mlxcel's binaries do for it; `MLXCEL_CACHE_TRUSTED_ROOT` is
/// read by the overlay. No-op on non-ROCm builds and off Linux. Call once at
/// startup before the first kernel is compiled or loaded.
pub fn ensure_hsaco_cache_trust() {
    // The feature check sits inside the Linux block: off Linux a lone
    // `if ... { return; }` would be the whole body, which clippy's
    // needless_return rejects under `-D warnings`.
    #[cfg(target_os = "linux")]
    {
        if !cfg!(feature = "rocm") {
            return;
        }
        // SAFETY: getegid has no preconditions and cannot fail.
        let egid = unsafe { libc::getegid() };
        let trusted =
            ptx_cache_dirs::ptx_cache_trusted_gid(private_group::own_group_is_private(), egid);
        ffi::set_hsaco_cache_trusted_group(trusted.map_or(-1, i64::from));
    }
}

fn use_single_query_maskless_path() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("MLXCEL_DISABLE_SINGLE_QUERY_MASKLESS")
                .ok()
                .as_deref(),
            Some("1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON")
        )
    })
}

fn use_bool_causal_mask_path() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        // Explicit opt-in only: kept experimental until repeated A/B shows stable wins.
        matches!(
            std::env::var("MLXCEL_EXPERIMENTAL_BOOL_CAUSAL_MASK")
                .ok()
                .as_deref(),
            Some("1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON")
        )
    })
}

/// The int32 `[B]` offsets array MLX's array-offset `fast::rope` takes.
///
/// Inside a decode step with persistent step-input buffers (CUDA, issue
/// #3667) this is a view of that buffer; everywhere else it is a host-built
/// array, as before.
pub fn rope_offsets_array(offsets: &[i32]) -> UniquePtr<MlxArray> {
    step_inputs::stage_i32(offsets, &[offsets.len() as i32])
}

/// Apply RoPE to a batched tensor using independent per-sequence offsets.
///
/// Slices the batch dimension and applies MLX's scalar-offset `fast_rope`
/// kernel to each `[1, n_heads, T, D]` slice independently, then
/// concatenates the results back together.  For `batch == 1` the slice /
/// concat overhead is skipped via an early return.  Where
/// [`crate::memory::batched_decode_launches`] holds (CUDA by default) the
/// batch instead takes one array-offset `fast::rope` call on a row-contiguous
/// copy of `x` (issue #3665); CUDA's rope kernel indexes every axis by its
/// own stride, so the confusion described below is Metal's alone.
///
/// **Why there is no uniform-batch fast path**: when every offset in
/// `offsets` is the same value one might expect to call `fast_rope(x, ...,
/// offsets[0])` directly on the full `[B, n_heads, T, D]` tensor.  In
/// practice the attention key/value tensors arrive here after a
/// `transpose_axes([0,2,1,3])` from `[B, T, n_heads, D]`, which produces a
/// non-contiguous tensor whose batch stride equals the sequence stride when
/// `T == 1` (decode step).  MLX's `fast::rope` Metal kernel confuses these
/// equal strides and assigns position `offset + b` to batch-element `b`
/// instead of `offset` for all `b`, producing asymmetric K/V rotations and
/// causing divergence between batch rows even for identical input tokens.
/// The per-row path calls `fast_rope` with `B == 1`, where a single batch
/// element cannot encounter inter-batch confusion regardless of strides.
/// See `ffi_tests::test_fast_rope_batched_non_contiguous_t1_symmetric` and
/// the paged batched B=2 parity regression.
///
/// Used by: Llama3 batched decode (unscaled `rope_scaling` only; a scaled table
/// goes through [`fast_rope_batched_with_freqs`]), Qwen3 batched decode, Gemma3
/// batched decode, Llama4 batched decode, Gemma 4 batched decode (sliding
/// layers, `Attention::rotate_batched_decode`)
pub fn fast_rope_batched(
    x: &MlxArray,
    dims: i32,
    traditional: bool,
    base: f32,
    scale: f32,
    offsets: &[i32],
) -> UniquePtr<MlxArray> {
    let shape = ffi::array_shape(x);
    let batch = shape.first().copied().unwrap_or(0).max(0) as usize;
    assert_eq!(
        batch,
        offsets.len(),
        "fast_rope_batched expected {} offsets, got {}",
        batch,
        offsets.len()
    );

    if batch == 0 {
        return ffi::copy(x);
    }
    // A decode-graph step (issue #3668) takes the array-offset launch for a
    // single row too: the scalar route hands the offset over as a host
    // constant, which a captured graph would freeze.
    if batch == 1 && !step_graph::structure_active() {
        return ffi::fast_rope(x, dims, traditional, base, scale, offsets[0]);
    }
    if crate::memory::batched_decode_launches() {
        // One launch for the batch (issue #3665). `x` is made row-contiguous
        // first so its batch stride differs from its sequence stride, the
        // layout the per-row path below exists to avoid on Metal.
        let offsets = rope_offsets_array(offsets);
        return ffi::fast_rope_offsets(
            &ffi::contiguous(x, false),
            dims,
            traditional,
            base,
            scale,
            &offsets,
        );
    }

    // NOTE: The uniform-batch fast path (calling fast_rope on the full
    // [B, n_heads, T, D] tensor in one shot) is intentionally DISABLED.
    //
    // Root cause: in the batched decode path the Q/K/V tensors arrive here
    // already transposed from [B, T, n_heads, D] → [B, n_heads, T, D].
    // When T == 1 (single decode token), the transpose produces a
    // non-contiguous tensor whose strides satisfy
    //   stride[batch_dim] == stride[sequence_dim]   (= n_heads * D)
    // because swapping a size-1 dimension does not change the physical
    // memory layout.  MLX's fast::rope Metal kernel distinguishes
    // sequence position from batch position using the stride ratio; when
    // these two strides are equal the kernel confuses the batch offset for
    // an intra-sequence offset, assigning position `offset + b` to
    // batch-element `b` instead of `offset` for all `b`.  The result is
    // asymmetric K/V rotations across the batch even when every sequence
    // receives the same input token at the same cache position.
    //
    // The existing unit test (`test_fast_rope_batched_uniform_offsets_match_per_row_path`)
    // uses a directly-constructed contiguous [3, 1, 2, 4] tensor where all
    // strides are distinct, so the bug does not manifest there.
    //
    // The per-row path below slices to [1, n_heads, T, D] for each batch
    // element and calls fast_rope with B == 1.  With only one batch row the
    // kernel can never confuse a batch offset for a sequence offset, so the
    // non-contiguous strides are harmless.  See the paged batched B=2 parity
    // regression: row 1 diverged from the dense reference when the uniform
    // path was in effect.

    let rank = shape.len();
    let mut begin = vec![0; rank];
    let mut end = vec![i32::MAX; rank];
    end[0] = 1;

    let first = ffi::slice(x, &begin, &end);
    let mut result = ffi::fast_rope(&first, dims, traditional, base, scale, offsets[0]);

    for (batch_idx, &offset) in offsets.iter().enumerate().skip(1) {
        begin[0] = batch_idx as i32;
        end[0] = batch_idx as i32 + 1;
        let chunk = ffi::slice(x, &begin, &end);
        let chunk = ffi::fast_rope(&chunk, dims, traditional, base, scale, offset);
        result = crate::concatenate(&result, &chunk, 0);
    }

    result
}

/// [`fast_rope_batched`] against a precomputed frequency table.
///
/// Same per-row slicing structure, the same reason for it and the same
/// one-call CUDA form (issue #3665): MLX's
/// `fast::rope` kernel confuses the batch stride for the sequence stride on the
/// `[B, n_heads, 1, D]` tensors the decode path hands it, so every row is
/// rotated on its own with `B == 1`. Read [`fast_rope_batched`]'s comment for
/// the full argument; it applies verbatim here, because the two differ only in
/// where the frequencies come from.
///
/// MLX takes a base or a table, never both, so there is no `base` parameter:
/// `freqs` fully determines the frequencies. `freqs` must be a float32
/// `[dims / 2]` array, which is what
/// `crate::models::rope_utils::llama3_rope_freqs` produces on the caller side.
///
/// Used by: Llama3 batched decode with a `rope_scaling` table (#1355), and
/// through it Qwen2 / Qwen2.5 and every VLM whose text backbone is the shared
/// Llama decoder; Ministral3 batched decode with YaRN frequencies; Qwen 3.5
/// batched decode with a YaRN `rope_parameters` table (#3215).
pub fn fast_rope_batched_with_freqs(
    x: &MlxArray,
    dims: i32,
    traditional: bool,
    scale: f32,
    offsets: &[i32],
    freqs: &MlxArray,
) -> UniquePtr<MlxArray> {
    let shape = ffi::array_shape(x);
    let batch = shape.first().copied().unwrap_or(0).max(0) as usize;
    assert_eq!(
        batch,
        offsets.len(),
        "fast_rope_batched_with_freqs expected {} offsets, got {}",
        batch,
        offsets.len()
    );

    if batch == 0 {
        return ffi::copy(x);
    }
    if batch == 1 && !step_graph::structure_active() {
        return ffi::fast_rope_with_freqs(x, dims, traditional, scale, offsets[0], freqs);
    }
    if crate::memory::batched_decode_launches() {
        // One launch for the batch, as in [`fast_rope_batched`] (issue #3665).
        let offsets = rope_offsets_array(offsets);
        return ffi::fast_rope_offsets_with_freqs(
            &ffi::contiguous(x, false),
            dims,
            traditional,
            scale,
            &offsets,
            freqs,
        );
    }

    let rank = shape.len();
    let mut begin = vec![0; rank];
    let mut end = vec![i32::MAX; rank];
    end[0] = 1;

    let first = ffi::slice(x, &begin, &end);
    let mut result = ffi::fast_rope_with_freqs(&first, dims, traditional, scale, offsets[0], freqs);

    for (batch_idx, &offset) in offsets.iter().enumerate().skip(1) {
        begin[0] = batch_idx as i32;
        end[0] = batch_idx as i32 + 1;
        let chunk = ffi::slice(x, &begin, &end);
        let chunk = ffi::fast_rope_with_freqs(&chunk, dims, traditional, scale, offset, freqs);
        result = crate::concatenate(&result, &chunk, 0);
    }

    result
}

/// Causal SDPA wrapper with transparent M5 Neural Accelerator routing.
///
/// On M5-class hardware (`has_neural_accelerator && macos_supports_na`), the
/// plain causal case preserves MLX's native `"causal"` mask mode so upstream
/// Metal/NAX SDPA can select the dedicated causal kernel. Sliding-window and
/// softcap variants still route through the shared attention dispatcher with an
/// explicit mask array. Other hardware keeps using MLX's native causal SDPA
/// entry point.
///
/// Sliding-window handling splits by query length: a single-query decode
/// (`q_len == 1`) slices K/V to the trailing `window_size` keys and uses the
/// clamped `(1, window_size)` mask, while a multi-token prefill that exceeds
/// the window (`q_len > 1 && k_len > window_size`) keeps all keys. Slicing
/// K/V for a multi-token prefill would strand the earliest query rows with an
/// all-`-inf` row -> NaN (issue #401/#408); the windowed correctness comes
/// from the window band instead, which [`window_sdpa::causal_window_attention`]
/// hands to MLX's native `window_size` entry on eligible Metal shapes and
/// otherwise builds as a full-width windowed-causal mask over every key
/// (issue #2621). A softcapped over-window prefill always takes the mask.
///
/// Used by: Llama, Qwen, Mixtral, Gemma, Gemma 2, Cohere, Phi, OLMo, Exaone,
/// GLM4, MiniCPM, DeepSeek, Hunyuan, InternLM3, StarCoder2 and other causal
/// prefill call sites; `RotatingKVCache::attend` (Gemma 3), Gemma 4 and
/// Ministral 3 reach the over-window prefill branch
pub fn causal_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    softcap: f32,
    window_size: i32,
) -> UniquePtr<MlxArray> {
    let q_len = ffi::array_shape(q)[2];
    let k_len = ffi::array_shape(k)[2];

    // Decode single-query fast path:
    // - Causal masking is unnecessary when q_len == 1 (no future positions).
    // - Sliding-window masking is only needed if cached KV exceeds window.
    // This avoids per-token mask materialization for common decode cases.
    let needs_window_mask = window_size > 0 && k_len > window_size;
    if q_len == 1 && !needs_window_mask && use_single_query_maskless_path() {
        return layers::attention(q, k, v, scale, None, softcap, window_size);
    }
    // A verify block that must reproduce the decode steps (#4324) takes the
    // path above once per row.
    if q_len > 1
        && !needs_window_mask
        && use_single_query_maskless_path()
        && let Some(out) = row_invariant::attention_rows(q, k, v, |q, k, v| {
            layers::attention(q, k, v, scale, None, softcap, window_size)
        })
    {
        return out;
    }

    if softcap > 0.0 || window_size > 0 {
        // A multi-token prefill that exceeds the window must NOT slice K/V to
        // the trailing `window_size` keys: a fresh `RotatingKVCache` (and a
        // dense `KVCache`) keep every prefill key, and a trailing slice strands
        // the earliest query rows (logical position `< k_len - window_size`)
        // with no visible key, producing an all-`-inf` softmax row -> NaN /
        // `<pad>` (issue #401/#408). For that case build a full-width
        // windowed-causal mask over ALL keys instead; windowed correctness
        // comes from the mask, mirroring mlx-lm's `RotatingKVCache`. The
        // single-query decode path (`q_len == 1`) keeps the trailing-window K/V
        // slice fast path, byte-for-byte unchanged.
        let over_window_prefill = needs_window_mask && q_len > 1;

        // Causal plus window and nothing else: `window_sdpa` picks MLX's
        // native `window_size` entry on Metal where it is eligible and
        // otherwise builds the same full-width mask this branch always built
        // (issue #2621). A softcapped over-window prefill keeps the mask
        // route below, since the softcap composite needs the scores.
        if over_window_prefill && softcap == 0.0 {
            return window_sdpa::causal_window_attention(q, k, v, scale, window_size);
        }

        let (k_used, v_used, effective_k_len) = if needs_window_mask && !over_window_prefill {
            // Decode (`q_len == 1`) beyond the window: slice K/V to the last
            // `window_size` keys so they line up with the (1, window_size) mask
            // produced by `create_causal_mask_with_window`. Production callers
            // backed by `RotatingKVCache` already deliver K/V truncated to
            // `max_size = window_size`; this keeps the wrapper self-consistent
            // for any other single-query caller.
            let k_shape = ffi::array_shape(k);
            let v_shape = ffi::array_shape(v);
            let start = k_len - window_size;
            let k_sliced = ffi::slice(
                k,
                &[0, 0, start, 0],
                &[k_shape[0], k_shape[1], k_len, k_shape[3]],
            );
            let v_sliced = ffi::slice(
                v,
                &[0, 0, start, 0],
                &[v_shape[0], v_shape[1], k_len, v_shape[3]],
            );
            (Some(k_sliced), Some(v_sliced), window_size)
        } else {
            (None, None, k_len)
        };
        let k_ref: &MlxArray = k_used.as_deref().unwrap_or(k);
        let v_ref: &MlxArray = v_used.as_deref().unwrap_or(v);

        let offset = (effective_k_len - q_len).max(0);
        let mask = if over_window_prefill {
            // Full-width windowed-causal mask over all `k_len` keys (same
            // builder as the gemma3/gemma4 `sliding_prefill_mask`, issue #401).
            // Only reached for the previously-degenerate `q_len > 1`,
            // `k_len > window` case, so there is no decode bit-exactness
            // constraint here; the experimental bool-mask path is intentionally
            // bypassed (this case has no all-`-inf` rows left to reproduce).
            utils::create_causal_mask_with_window_full(q_len, offset, Some(window_size))
        } else if softcap == 0.0 && use_bool_causal_mask_path() {
            if window_size > 0 {
                utils::create_causal_bool_mask_with_window(q_len, offset, Some(window_size))
            } else {
                utils::create_causal_bool_mask(q_len, offset)
            }
        } else if window_size > 0 {
            utils::create_causal_mask_with_window(q_len, offset, Some(window_size))
        } else {
            utils::create_causal_mask(q_len, offset)
        };
        return layers::attention(
            q,
            k_ref,
            v_ref,
            scale,
            Some(mask.as_ref().unwrap()),
            softcap,
            window_size,
        );
    }

    // Maskless causal prefill with no fused SDPA kernel would materialize the
    // full [heads, L, L] score matrix in MLX's fallback; chunk the query axis
    // instead. On CUDA that is a config such as head_dim > 128 (issue #672);
    // on Metal it is whatever MLX's own verdict for the causal mode says
    // falls back, for example head_dim 256 over `q_len != k_len` (a later
    // prefill chunk) or head_dim 512 before M5 (issue #3033). It runs ahead
    // of the M5 route, which issues the same causal SDPA, and fires only on
    // a fallback. `k_len >= q_len` guards the bottom-right causal alignment
    // the chunked path reproduces. This call is maskless and causal, so it
    // passes `arr_masked = false, do_causal = true`: #1820's bucketing needs
    // an array mask to widen and declines here, which leaves #1799's ops
    // fallback running and the chunking it needs still switched on.
    if k_len >= q_len
        && let Some(chunk) = layers::materializing_sdpa_query_chunk(q, k, v, 0.0, false, true)
    {
        return layers::chunked_causal_attention(q, k, v, scale, chunk);
    }

    // Shared predicate rather than a second copy of the hardware test:
    // this site and `layers::should_use_metal4_attention` had drifted apart
    // to the extent that `MLXCEL_METAL4_ATTENTION=0` would have disabled
    // the route in one place and not the other, which is worse than no
    // switch at all for a diagnostic whose whole job is a clean A/B.
    if layers::should_use_metal4_attention() {
        return layers::metal4_causal_attention(q, k, v, scale);
    }

    if let Some(out) = batch_folded_causal_attention(q, k, v, scale) {
        return out;
    }

    ffi::ffi_fast_scaled_dot_product_attention_causal(q, k, v, scale)
}

/// A multi-row causal prefill on CUDA normally runs as one row whose heads are the
/// rows' heads side by side: `[B, H, L, D]` becomes `[1, B*H, L, D]`, and the
/// keys and values `[1, B*Hkv, L, D]`. Query head `b*H + h` then reads key head
/// `b*Hkv + h/(H/Hkv)`, the same GQA pairing each row had. In the wide
/// single-KV fallback, folding can change the reduction order despite that
/// pairing. Keep QK and PV row-sized there, sharing the mask and softmax
/// only for small score matrices.
///
/// cuDNN's SDPA took 5 to 12x longer at `B = 4` than one row
/// over the same total work (a 526-token Gemma 4 cohort: 388 against 71 us at
/// head_dim 256, 540 against 245 us at head_dim 512, Gemma 4 sm_100 report
/// Step 71). `None` off CUDA, for one row, and for a single query.
///
/// Used by: [`causal_attention`] (batched prefill of every family that takes
/// the maskless causal route, such as the Gemma 4 cohort prefill)
fn batch_folded_causal_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
) -> Option<UniquePtr<MlxArray>> {
    let (qs, ks, vs) = (
        ffi::array_shape(q),
        ffi::array_shape(k),
        ffi::array_shape(v),
    );
    if qs.len() != 4 || qs[0] <= 1 || qs[2] <= 1 || batch_fold_disabled() {
        return None;
    }
    if hardware::gpu_backend_kind() != hardware::GpuBackendKind::Cuda {
        return None;
    }
    // The wide CUDA fallback uses FP32 products whose reduction order
    // can depend on the batch size. Keep each row's GEMM shape for both products.
    let row_products = ks.len() == 4
        && vs.len() == 4
        && ks[0] == qs[0]
        && vs[0] == qs[0]
        && ks[1] == 1
        && vs[1] == 1
        && qs[3] > 128
        && matches!(ffi::array_dtype(q), dtype::BFLOAT16 | dtype::FLOAT16)
        && ffi::array_dtype(q) == ffi::array_dtype(k)
        && ffi::array_dtype(q) == ffi::array_dtype(v);
    let fold = |a: &MlxArray, s: &[i32]| reshape(a, &[1, s[0] * s[1], s[2], s[3]]);
    let folded = |q: &MlxArray, k: &MlxArray, v: &MlxArray, rows: i32| {
        if row_products && rows > 1 {
            let out = ffi::try_cuda_causal_row_products(q, k, v, scale);
            if !out.is_null() {
                return out;
            }
        }
        let out = ffi::ffi_fast_scaled_dot_product_attention_causal(
            &fold(q, &[rows, qs[1], qs[2], qs[3]]),
            &fold(k, &[rows, ks[1], ks[2], ks[3]]),
            &fold(v, &[rows, vs[1], vs[2], vs[3]]),
            scale,
        );
        reshape(&out, &[rows, qs[1], qs[2], vs[3]])
    };
    let rows = qs[0];
    if (rows as u32).is_power_of_two() || fold_pow2_disabled() {
        return Some(folded(q, k, v, rows));
    }
    // cuDNN plans one SDPA graph per shape, and the folded head count carries
    // the row count, so every new cohort size cost a plan build on the host
    // (about 22 ms each, one per head dim) in the middle of a prefill. Runs of
    // power-of-two rows (31 = 16 + 8 + 4 + 2 + 1) limit the shapes to seven
    // row counts per length. The pieces are joined in `[B, L, H, D]` order and
    // handed back as a transposed view, so the copy the join makes is the
    // one the caller's transpose to `[B, L, H * D]` would have made (Gemma 4
    // sm_100 report, Step 101).
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut bit = 1 << (31 - (rows as u32).leading_zeros());
    while start < rows {
        if rows - start >= bit {
            let take = |a: &MlxArray| {
                ffi::slice(
                    a,
                    &[start, 0, 0, 0],
                    &[start + bit, i32::MAX, i32::MAX, i32::MAX],
                )
            };
            let out = folded(&take(q), &take(k), &take(v), bit);
            pieces.push(ffi::transpose_axes(&out, &[0, 2, 1, 3]));
            start += bit;
        }
        bit >>= 1;
    }
    let refs: Vec<&MlxArray> = pieces.iter().map(|p| p.as_ref().unwrap()).collect();
    Some(ffi::transpose_axes(
        &concatenate_many(&refs, 0),
        &[0, 2, 1, 3],
    ))
}

/// `MLXCEL_SDPA_FOLD_POW2=0` runs a folded prefill of any row count as one
/// call (one cuDNN plan per row count), for A/B runs of
/// [`batch_folded_causal_attention`]'s power-of-two pieces.
fn fold_pow2_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("MLXCEL_SDPA_FOLD_POW2").as_deref() == Ok("0"))
}

/// `MLXCEL_SDPA_BATCH_FOLD=0` bypasses both folding and row-wise products
/// to run the original batched SDPA, for A/B traces of
/// [`batch_folded_causal_attention`].
fn batch_fold_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("MLXCEL_SDPA_BATCH_FOLD").as_deref() == Ok("0"))
}

#[cfg(test)]
#[path = "causal_attention_batch_fold_tests.rs"]
mod causal_attention_batch_fold_tests;
#[cfg(test)]
#[path = "cpu_parity_tests.rs"]
mod cpu_parity_tests;
#[cfg(test)]
#[path = "strided_copy_tests.rs"]
mod strided_copy_tests;

/// Causal SDPA wrapper with transparent M5 Neural Accelerator routing.
///
/// This is the zero-softcap, full-window shorthand used by existing model code.
pub fn fast_scaled_dot_product_attention_causal(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
) -> UniquePtr<MlxArray> {
    causal_attention(q, k, v, scale, 0.0, 0)
}

/// The attention a layer runs for a multi-token forward whose model left
/// its prefill mask to MLX ([`utils::prefill_causal_mask`] or
/// [`utils::prefill_sliding_window_mask`] returned `None`, #3072): MLX's
/// causal mode while every key `k` returned is inside `window`, MLX's native
/// `window_size` entry once they outgrow it (through [`causal_attention`]'s
/// over-window branch, which keeps a window mask only where MLX would not
/// fuse the native entry). A non-positive `window` is plain causal.
///
/// Passing the window only when the keys outgrow it matters: within the
/// window, [`causal_attention`] with `window_size > 0` would build a
/// windowed mask in every layer instead of asking for causal mode.
///
/// Used by: the hybrid, full-attention, GLM4V-family and sliding-window
/// decoders that build their prefill mask through `prefill_causal_mask` or
/// `prefill_sliding_window_mask` (#3072).
pub fn maskless_prefill_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    window: i32,
) -> UniquePtr<MlxArray> {
    let k_len = ffi::array_shape(k)[2];
    let window = if window > 0 && k_len > window {
        window
    } else {
        0
    };
    causal_attention(q, k, v, scale, 0.0, window)
}

// High-level layer abstractions
pub mod native_env;

#[cfg(test)]
#[path = "native_env_tests.rs"]
mod native_env_tests;

#[cfg(test)]
#[path = "dense_row_limit_tests.rs"]
mod dense_row_limit_tests;

#[cfg(test)]
#[path = "affine_qmv_tc_tests.rs"]
mod affine_qmv_tc_tests;

#[cfg(test)]
#[path = "fused_moe_nvfp4_tests.rs"]
mod fused_moe_nvfp4_tests;

pub mod attention_budget;
/// Signed blockwise Hadamard rotation for Prism `prism_hadamard_qwen35` packs.
pub mod hadamard;
pub mod layers;

// Cache state machines shared by attention families.
// Public so that `server` and `CachePool` consumers can import directly.
pub mod batched_decode;
pub mod cache;
pub mod gemv_rows;
pub mod row_invariant;

// Pure-Rust wrappers around frequently used FFI entry points.
mod ops;

// Common utility functions
pub mod utils;

// Native sliding-window SDPA route for Metal prefill (issue #2621): the one
// place that decides between MLX's `window_size` entry and the explicit
// window mask, with its A/B switch and dispatch evidence.
pub mod window_sdpa;
#[cfg(test)]
#[path = "window_sdpa_tests.rs"]
mod window_sdpa_tests;

// Causal and sliding-window prefill attention for layers that may carry
// attention sinks (issue #3098): MLX's causal mode and `window_size` with
// sinks where they fuse, the explicit band elsewhere.
pub mod prefill_sdpa;
pub use prefill_sdpa::causal_prefill_attention;
#[cfg(test)]
#[path = "prefill_sdpa_tests.rs"]
mod prefill_sdpa_tests;

// Weight loading utilities
pub mod weights;

// When checkpoint weights are read and uploaded: at model load or at the first
// token (#1564).
pub mod weight_materialize;
#[cfg(test)]
#[path = "weight_materialize_tests.rs"]
mod weight_materialize_tests;

// Token generation
pub mod generate;
// `LanguageModel` for `&M`, so a raw-completion client can open an
// `Engine<&M>` over a model its caller keeps (#2176).
mod language_model_ref;

// Inference-session contract (issue #448, ADR 0004). The engine-neutral
// `InferenceSession` trait plus the MLX `MlxInferenceSession`, a one-sequence
// client of the batch-native engine (`engine::DirectEngine`, ADR 0007).
pub mod session;

// Backend-neutral owned tensors produced by host-side multimodal preprocessing.
// Kept beside the session contract so compiler backends can consume prepared
// prefills without depending on MLX array handles or server request types.
pub mod multimodal;

// Decode-loop setup helpers shared by standard and speculative generation.
// Public so that the server batch scheduler can reuse seed/EOS/history helpers.
pub mod generation_policy;

// N-gram repetition / loop detection over the raw generated token stream.
// Public so the server batch scheduler and CLI decode loops can end a
// degenerate generation early (e.g. Gemma 4 token-repetition collapse).
pub mod loop_detection;

// The one post-sample finish step (EOS, stop strings, bounds, budget, context
// bound, loop detection, cache-clear cadence) shared by every CLI and server
// decode site (#2168).
pub mod decode_finish;

// Shared sampling and token-penalty policy helpers.
// Public so that the server batch scheduler can perform step-level sampling.
pub mod sampling;

// The one per-row sampling step and its sampler-state lifecycle, shared by the
// CLI decode loops and the server scheduler (#2169, ADR 0007).
pub mod sampling_row_step;

// Seed-and-position keyed Gumbel noise for batch-invariant seeded sampling
// (#4135): a seeded, unfiltered row draws noise keyed by (seed, position,
// token id) instead of the global key sequence.
pub mod sampling_keyed;

// The one token-bias composition (request bias, language bias, output
// suppression) the CLI and the server both call once per request (#2169).
pub mod sampling_token_bias;

// Sampling rules the fused sampler does not have: a windowed penalty scaled by
// occurrence count, and exact top-k followed by renormalized top-p (#3939).
pub mod sampling_exact_truncation;
pub mod sampling_window_penalty;

// The tied output head over part of the vocabulary (#3939).
pub mod vocab_subset;

// The opt-in gate for the B9 pre-bias suppression counters, read once from
// `MLXCEL_LANG_BIAS_COUNTERS`, plus the per-thread scoped override tests use
// instead of mutating the environment (#2187).
pub mod lang_bias_counters;

// Which sampling path a decode step actually took, announced at INFO (#901).
// Public so every `fused_sample` call site can drain the report, and so the
// microbenchmark and the server can read the cap-overflow counters.
pub mod sampling_dispatch;

// Speculative decoding
pub mod speculative;

// Drafter trait + DrafterKind enum + model_type auto-detection. Foundational scaffolding for the Gemma 4 MTP and Qwen 3.5
// DFlash drafter ports. Concrete drafter impls land.
pub mod drafter;
/// Inkling 2 Mini Metal kernels (issue #3359).
pub mod inkling2_kernels;
/// Shared Inkling decoder-layer primitives used by the target and native MTP drafter.
pub mod inkling_layer;

// Generation-time stream selection and installation wrappers.
// Public so that the server batch scheduler can install its own generation stream.
pub mod streams;

pub mod dtype;

// CUDA compute capability: the compiled architecture list, the running
// device's capability, and the coverage predicate over the two (#1537).
// Re-exported through `hardware` so callers have one place to ask about the
// machine, whichever backend they are on.
pub mod cuda_arch;
pub mod rocm_arch;

// Unified NVFP4 and MXFP4 activation-precision policy (#4535). The environment
// parser is process-wide; checkpoint, layer and backend facts stay per call.
pub mod fp4_policy;
pub mod fp4_runtime;

fn fp4_trial_phase() -> &'static str {
    if fp4_runtime::active() {
        fp4_runtime::phase().as_str()
    } else {
        ""
    }
}

// Per-device FP4 kernel capability registry and exact target dispatch (#4537).
pub mod fp4_capability;
#[cfg(test)]
#[path = "fp4_capability_tests.rs"]
mod fp4_capability_tests;
#[cfg(all(test, feature = "cuda"))]
#[path = "mxfp4_w4a4_tests.rs"]
mod mxfp4_w4a4_tests;

// Counters of the ROCm QuantizedMatmul dequantized-weight cache (#2151), for
// tests and memory diagnostics.
pub mod rocm_qmm_cache;

// Counters of the ROCm hipBLASLt matmul handles, shared by up to 64 streams
// each (issue #4117).
pub mod rocm_hipblaslt_handles;

// Counters of the ROCm command encoders, which an exiting thread leaves for
// the next stream (issue #4256).
pub mod rocm_encoders;

// Counters of the Windows ROCm host shadows (#2643): the pinned bytes they
// hold, read into `memory::snapshot`, and the copy counts
// `tests/rocm_host_shadow.rs` checks, with that test's two host accessors.
pub mod rocm_host_shadow;

// Deliberate ROCm GPU failures for tests (#1804): a typed wrapper over the
// bridge's fault-probe fixture, so `tests/rocm_gpu_faults.rs` can provoke a
// rejected launch and a queue fault without knowing the bridge's integers.
// It also wraps the custom-kernel JIT-key probe (#2149) used by
// `tests/rocm_custom_kernel_jit_key.rs`.
// Test support only: a queue fault kills the device for the rest of the
// process, so this is hidden from the public docs.
#[doc(hidden)]
pub mod rocm_faults;

// The CUDA graph capture budget applied on GB10 (#1798): a pure policy over
// the compute capability plus the env-wins applier, re-exported through
// `hardware` beside its graph-cache and SDPA-cache siblings.
pub mod cuda_graph_budget;

// Runtime Apple Silicon generation detection.
// Public so that mlxcel (the main crate) can log hardware info at startup.
pub mod hardware;

// Decode-only raise of MLX's per-command-buffer input budget; prefill keeps
// the device default so long prompts do not hold their activations longer.
pub mod command_buffer_budget;
pub use command_buffer_budget::DecodeCommandBufferBudget;

// Typed wrappers around MLX's runtime memory accounting APIs (issue #55).
// Public so that the CLI generate path can surface post-load resident
// memory and the preflight (#56) can call `set_memory_limit` to fail fast.
pub mod memory;

// Persistent per-step input buffers for the CUDA decode step (issue #3667).
pub mod step_graph;
pub mod step_inputs;

// What macOS can give right now, the reserve left for it, and the process
// footprint (issue #2883).
pub mod host_memory;

// Optional mlock of evaluated weight buffers (issue #2883).
pub mod weight_wiring;

// RoPE variants that are not exposed directly by `mlx::core::fast::rope`.
// Currently: proportional RoPE used by Gemma 4 full-attention layers.
pub mod rope_proportional;

// YaRN attention-factor scaling of the rotated lanes only, shared by the
// Qwen 3.5 target attention and its MTP drafter layer (#3479).
pub mod rope_lanes;

// transformers 5 `rope_parameters` lift shared by every config struct that
// reads the flat `rope_theta` / `rope_scaling` keys (#2443).
pub mod rope_parameters;

// Backend-neutral YaRN / LongRoPE table arithmetic shared by the MLX model
// crate and the OpenXLA emitter (#4195).
pub mod rope_scaling_math;

// Gemma 4 `per_layer_config` (transformers 5.15+), resolved once for the
// target config in the model crate and the MTP drafter config here (#3215).
// The rule and the per-layer attention facts live in the spec crate, which
// the OpenXLA emitter reads too (#4199).
pub use mlxcel_model_spec::{gemma4_layout, gemma4_per_layer};

// Falcon-H1 checkpoint layout (raw Hugging Face vs mlx-lm conversion), read
// from the conv1d shapes by the MLX loader and the OpenXLA emitter (#3806).
pub use mlxcel_model_spec::falcon_h1_layout;

// Tolerant HF `config.json` reader: rewrites Python's bare `Infinity` / `NaN`
// so strict JSON accepts the document (#4207). Re-exported so crates that
// depend on `mlxcel-core` (e.g. `mlxcel-surgery`) share the one sanitizer.
pub use mlxcel_model_spec::config::{sanitize_config_json, sanitize_config_json_bytes};

// How many positions the sequence currently being prefilled will span, so a
// model whose RoPE table is chosen from the whole prompt length can still make
// that choice from inside a chunked prefill (Phi-3 / Phi-4 LongRoPE, #1358).
pub mod prefill_lookahead;
pub mod prefill_span;

// One description of how a prompt is prefilled: adopted prefix, history
// boundary, chunking, tile padding and the trim that undoes it, shared by the
// CLI generator and the server scheduler (ADR 0007, #2170).
pub mod prefill_plan;

// The batch-native decode engine: owns the model and the KV pool and runs
// every forward through `open` / `prefill` / `step` / `close`; a single
// sequence is a batch of one (ADR 0007, #2172).
pub mod engine;
mod eval_faults;

pub mod runtime_lora;

// Unicode-script classifier and language-steering index for Axis B.
// Public so that mlxcel (the main crate) and downstream sub-issues (B3–B8)
// can consume it without further structural changes.
pub mod lang_analyzer;

// Path and mode rules for the persistent PTX cache directories (#2539, #2797).
mod ptx_cache_dirs;

// Owner-private cache directories and files for artifacts loaded as code
// (the OpenXLA/IREE caches, #3248). Shares the PTX cache's group-write repair.
pub mod private_dir;

// SHA-256 of files and atomic replacement of small files, shared by the
// tuning profiles, the tactic cache and the external prefix cache (#4588).
mod atomic_file;
pub mod content_digest;

// Plain-text check that the user's own group is private (#3248).
mod private_group;

// Shape-bucketed kernel autotuner (issue #906): the TunableOp contract, the
// median-of-N profiling harness, the persistent tactic cache, and the first
// consumers. Default off; see the module docs for the precedence chain.
// Public so that the `mlxcel tune` CLI subcommand can drive it offline.
pub mod autotune;

// Last-level-cache-aware rotating buffers for microbenchmarks (issue #906).
// Public so that the harnesses under `examples/` can defeat cache warming.
pub mod bench_rotation;

// Paged-attention decode v2: CSR page table, cross-CTA split-KV, and the
// variable-length merge kernel (issue #898). Default off; selected by
// `MLXCEL_PAGED_ATTENTION_V2=1` inside `PagedBlockPool::paged_decode_fused`.
// Public so that the correctness harness under `examples/` and the follow-up
// production wiring (#899) can drive the plan and the launch directly.
pub mod paged_v2;

// Matrix-absorbed MLA decode over a compressed-latent KV cache (issue #907).
// DeepSeek V2's default where the fused kernel runs since #3131;
// `MLXCEL_MLA_ABSORBED` forces either layout, read at family load time. Public
// so the DeepSeek-family model code in the `mlxcel` crate and the benchmark
// harness under `examples/` can build the fold, wrap the latent cache, and
// drive both decode paths directly. Stage 2 reuses issue #898's merge kernel
// unchanged; see `mla::split_kv`.
pub mod mla;

// Crate-wide helpers for `#[cfg(test)]` paths. Provides the single shared
// `ENV_LOCK` that every env-mutating test in this crate must acquire; see `test_support::env_lock` for the rationale. `pub(crate)` so
// that test modules at any depth (e.g. `crate::lang_analyzer::cache::tests`)
// can name it as `crate::test_support::env_lock`.
#[cfg(test)]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "ffi_tests.rs"]
mod ffi_tests;

// Bit-exact bf16 carrier of the Gemma3n sparse `compiled_gelu_topk` (#2795).
#[cfg(test)]
#[path = "ffi_gelu_topk_tests.rs"]
mod ffi_gelu_topk_tests;

#[cfg(test)]
#[path = "array_evaluated_bytes_tests.rs"]
mod array_evaluated_bytes_tests;

// The NemotronH decode-handle registry under concurrent register/free (#3124).
#[cfg(test)]
#[path = "nemotron_registry_tests.rs"]
mod nemotron_registry_tests;

// Affine 1-bit quantization (issue #1370): fused Metal qmv / qmm parity against
// a host f64 oracle, the dequantize reference, load validation and layer
// routing.
#[cfg(test)]
#[path = "one_bit_tests.rs"]
mod one_bit_tests;

// Compiled kernels must agree with eager evaluation on comparisons, isnan /
// isinf, the min-p filter and mixed bf16/f32 arithmetic (issue #1792: the Metal
// compiled-kernel overlay cast comparison operands to bool). Runs on every GPU
// backend.
#[cfg(test)]
#[path = "compiled_dtype_cast_tests.rs"]
mod compiled_dtype_cast_tests;

// A convolution cuDNN has no execution plan for falls back to the gemm
// convolution on CUDA instead of throwing at eval (issue #2739).
#[cfg(test)]
#[path = "conv_no_plan_tests.rs"]
mod conv_no_plan_tests;

// A quantized plane with one group per row takes a CUDA kernel instead of
// throwing "No implementation" at eval (issue #4173).
#[cfg(test)]
#[path = "one_group_plane_tests.rs"]
mod one_group_plane_tests;

// Reductions whose output dtype differs from the input's (a mask sum, `any`
// and `all` over a non-bool input) return the same values as on the CPU.
#[cfg(test)]
#[path = "reduce_output_dtype_tests.rs"]
mod reduce_output_dtype_tests;

// `fast_rope` over broadcast and strided inputs returns what a dense buffer of
// the same values rotates to (the CUDA RoPE kernel gave every index along a
// broadcast axis one shared output element). Runs on every backend.
#[cfg(test)]
#[path = "rope_input_layout_tests.rs"]
mod rope_input_layout_tests;

// CPU quantized matmul accumulates in f32 for bf16 and f16 activations (issue
// #2248): affine transposed and plain, 3/4/6/8-bit, and MXFP4, each against a
// host f64 reference on the CPU stream. Runs on every backend.
#[cfg(test)]
#[path = "cpu_qmm_accum_tests.rs"]
mod cpu_qmm_accum_tests;

// CUDA architecture-list parsing and the coverage/mismatch predicate. Pure
// functions over strings and tuples, so these run on every host including
// ones with no GPU at all.
#[cfg(test)]
#[path = "cuda_arch_tests.rs"]
mod cuda_arch_tests;

// The `qmm_naive` CTA tile selector (#1541), swept through the C shim in
// `cpp/qmm_naive_tile_probe.cpp`. The selector is host code and a pure function
// of (itemsize, m, group_size, shared-memory budget), so its sm_80-and-later
// non-regression claim is settled by enumeration here rather than deferred to
// an Ampere-or-later host. No GPU and no CUDA toolkit needed.
#[cfg(test)]
#[path = "qmm_naive_tile_tests.rs"]
mod qmm_naive_tile_tests;

// The CUDA QuantizedMatmul batch fold (#2690): a [B, 1, K] activation against
// a shared 2D weight agrees bit for bit with the same rows as [B, K], and both
// stay within a dequantized reference. Needs a GPU default device; skips
// otherwise.
#[cfg(all(test, feature = "cuda"))]
#[path = "qmm_fold_batch_tests.rs"]
mod qmm_fold_batch_tests;

// One-row affine MoE gathers on CUDA keep the per-pair `gather_qmv` from eight
// pairs on (#2784): every pair agrees bit for bit with the same pair gathered
// alone, sorted or not, and every gather stays within a dequantized reference.
// Needs a GPU default device; skips otherwise.
#[cfg(all(test, feature = "cuda"))]
#[path = "gather_qmm_one_row_tests.rs"]
mod gather_qmm_one_row_tests;

// One-row affine products over a batched weight on CUDA keep `qmv` from eight
// batch entries on (#4394): every entry agrees bit for bit with itself computed
// alone, transposed or not, and stays within a dequantized reference. Needs a
// GPU default device; skips otherwise.
#[cfg(all(test, feature = "cuda"))]
#[path = "qmm_one_row_batched_tests.rs"]
mod qmm_one_row_batched_tests;

// The pre-first-token phase breakdown (#1545) reported by
// `MLXCEL_PROFILE_TTFT`. The phases are timed around GPU work, but whether
// they account for the reported prefill is pure arithmetic, so it is pinned
// here rather than left to a Volta host. No GPU and no CUDA toolkit needed.
#[cfg(test)]
#[path = "ttft_profile_tests.rs"]
mod ttft_profile_tests;

// The grouped GEMM CUTLASS architecture tag decision (#1544), enumerated
// through the C shim in `cpp/grouped_gemm_arch_probe.cpp`. Host code and a pure
// function of the compute capability major version, so its "sm_80 and later are
// untouched" claim is settled by enumeration here rather than deferred to an
// Ampere-or-later host. No GPU and no CUDA toolkit needed.
#[cfg(test)]
#[path = "grouped_gemm_arch_tests.rs"]
mod grouped_gemm_arch_tests;

// Numeric verification of the CUDA grouped GEMM against a dense per-expert
// reference computed in f64 (#1544), on the expert shapes the MoE checkpoint
// actually uses and across both of the dispatch's entry points. GPU-only
// (Metal or CUDA); they skip on CPU-only builds.
#[cfg(test)]
#[path = "grouped_gemm_numeric_tests.rs"]
mod grouped_gemm_numeric_tests;

// Where CUDA affine sorted GatherQMM leaves the per-pair kernels for the #629
// dequantize + grouped GEMM path (`MLXCEL_GATHER_QMM_GROUPED_MIN_ROWS`, default
// 22 pairs per expert): below it a sorted gather has the unsorted gather's
// bits, from it the float grouped GEMM's. Needs a CUDA default device; skips
// otherwise.
#[cfg(all(test, feature = "cuda"))]
#[path = "gather_qmm_grouped_threshold_tests.rs"]
mod gather_qmm_grouped_threshold_tests;

// [#1820] The bucketed cuDNN SDPA plan-cache path points the kernel at the
// whole KV cache buffer instead of the live prefix, so these check that the
// columns past `k_len` stay out of the result. CUDA-only: the patched file
// compiles into the CUDA backend and nowhere else.
#[cfg(all(test, feature = "cuda"))]
#[path = "sdpa_plan_bucket_tests.rs"]
mod sdpa_plan_bucket_tests;

// Numeric-parity, determinism, and SGY-invariance tests for the fused
// single-token decode-MoE GeGLU kernel (#886). GPU-only (Metal or CUDA);
// they skip on CPU-only builds.
#[cfg(test)]
#[path = "fused_moe_parity_tests.rs"]
mod fused_moe_parity_tests;

// Parity for `fused_moe_forward`'s opt-in squared-ReLU kernel branch
// (`MLXCEL_FUSED_MOE_RELU2`, ROCm port in #2069) against a dense f32 reference
// and the `gather_qmm` branch. Metal and ROCm; skips elsewhere.
#[cfg(test)]
#[path = "fused_moe_relu2_parity_tests.rs"]
mod fused_moe_relu2_parity_tests;

// Which fused decode-MoE launches cut the CUDA graph they are encoded into
// (issue #3387), and the builtin `take` and `gather_qmm` launches over a pool
// slab or an expert stack (issue #3495): the byte-budget charge for a partly
// read input at its boundaries, and the encoder's graph count around launches
// over the budget.
// CUDA-only: the counter lives in the CUDA `device.cpp` overlay. The launch
// tests skip on a device whose byte budget the test stacks do not exceed.
#[cfg(all(test, feature = "cuda"))]
#[path = "cuda_graph_commit_tests.rs"]
mod cuda_graph_commit_tests;

// Statistical-correctness, determinism, and routing tests for the Gumbel-max
// sampling kernel (#900). The kernel replaces `random::categorical` with a
// distributionally equivalent draw, so correctness is a goodness-of-fit
// property rather than a bitwise one. GPU-only; they skip on CPU-only builds.
#[cfg(test)]
#[path = "sampling_gumbel_tests.rs"]
mod sampling_gumbel_tests;

// Support-equality, chi-square goodness-of-fit, determinism, subnormal
// hardening, cap-overflow and routing tests for the dual-pivot rejection
// sampling kernels (#901). GPU-only; they skip on CPU-only builds.
#[cfg(test)]
#[path = "sampling_rejection_tests.rs"]
mod sampling_rejection_tests;

// Support and chi-square tests for the small-top-k sampling kernel (CUDA).
#[cfg(test)]
#[path = "sampling_topk_tests.rs"]
mod sampling_topk_tests;

// Axis-0 row gathers with a broadcast or column-major index (#4118): the
// rows come back in logical order on every backend.
#[cfg(test)]
#[path = "gather_index_layout_tests.rs"]
mod gather_index_layout_tests;

// Dynamic-slice start offsets held in a broadcast or strided view (#4157):
// DynamicSlice and DynamicSliceUpdate use the logical offsets on every backend.
#[cfg(test)]
#[path = "dynamic_slice_start_layout_tests.rs"]
mod dynamic_slice_start_layout_tests;

// Out-of-range gather and scatter indices on ROCm (#4157): gathers clamp the
// index into the source and scatters drop the write.
#[cfg(all(test, feature = "rocm"))]
#[path = "index_bounds_tests.rs"]
mod index_bounds_tests;

// [#4184] `ffi::gather` surfaces MLX's op-layer validation as an `Err`
// instead of aborting across the FFI boundary.
#[cfg(test)]
#[path = "gather_binding_tests.rs"]
mod gather_binding_tests;

// Fixed-key and graph-parity tests shared by every port of the two sampler
// kernels (#2064): the kernel's draw recomputed from the key it consumed, and a
// two-sample test against the graph sampler. GPU-only; they skip without a port.
#[cfg(test)]
#[path = "sampling_fixed_key_tests.rs"]
mod sampling_fixed_key_tests;

// A `top_k` at or above the vocabulary is "no top-k" on every fused sampler
// entry point instead of aborting the process in `argpartition` (#2247).
#[cfg(test)]
#[path = "sampling_top_k_vocab_tests.rs"]
mod sampling_top_k_vocab_tests;

// Numeric-parity, Gemma `(1 + w)` convention, kill-switch and greedy-argmax
// tests for the fused residual-add RMSNorm kernel (#905). GPU-only; they skip
// on CPU-only builds.
// Guard against a second `mlxcel-core` test binary sharing the GPU (issue
// #1008). Concurrent suites on one Metal device abort or, worse, complete while
// reporting failures that do not exist.
#[cfg(test)]
#[path = "gpu_exclusivity_tests.rs"]
mod gpu_exclusivity_tests;

// Guard against running this suite multi-threaded on the CUDA backend (issue
// #1048). The libtest default of one thread per core drives MLX concurrently and
// takes the process down with SIGABRT partway through, at a different test and
// with a different CUDA error each run, so the abort reads as "whichever test
// was running is broken". Disabling graph capture does not help; only
// serializing does. CUDA-only: the Metal hazard is the cross-process one in
// #1008, which `gpu_exclusivity_tests` above covers.
#[cfg(all(test, feature = "cuda"))]
#[path = "cuda_test_serialization_tests.rs"]
mod cuda_test_serialization_tests;

#[cfg(test)]
#[path = "fused_norm_parity_tests.rs"]
mod fused_norm_parity_tests;
#[cfg(test)]
#[path = "gemma_norm_tests.rs"]
mod gemma_norm_tests;
#[cfg(test)]
#[path = "head_norm_rope_tests.rs"]
mod head_norm_rope_tests;

// Experimental cuda-oxide route behind the fused residual-add RMSNorm kernel
// (#2833). Present only in a build made with
// MLXCEL_BUILD_CUDA_OXIDE_FUSED_NORM=1 (Linux, `cuda`), which is when the
// build script sets this cfg and stages the artifact; every other build
// compiles none of it.
#[cfg(mlxcel_cuda_oxide_fused_norm)]
pub mod cuda_oxide_abi;
#[cfg(mlxcel_cuda_oxide_fused_norm)]
pub mod cuda_oxide_artifact;
#[cfg(mlxcel_cuda_oxide_fused_norm)]
pub mod cuda_oxide_fused_norm;

// Route marker of the fused residual-add RMSNorm kernel that any build can
// read (#2834): `None` without the adapter above, its counters with it.
pub mod fused_norm_route;

// Manifest, schema and digest validation of the cuda-oxide artifact. No GPU.
#[cfg(all(test, mlxcel_cuda_oxide_fused_norm))]
#[path = "cuda_oxide_artifact_tests.rs"]
mod cuda_oxide_artifact_tests;

// The #2832 case matrix and input generator, ported from the standalone
// harness, plus the route guard the GPU tests below share.
#[cfg(all(test, mlxcel_cuda_oxide_fused_norm))]
#[path = "cuda_oxide_fused_norm_fixtures.rs"]
mod cuda_oxide_fused_norm_fixtures;

// The #2832 numerical matrix (130 cases) through the MLX adapter, against the
// existing fused CUDA kernel and the graph path, with the route marker
// asserted for every case. GB10 only: the artifact targets sm_121.
#[cfg(all(test, mlxcel_cuda_oxide_fused_norm))]
#[path = "cuda_oxide_fused_norm_matrix_tests.rs"]
mod cuda_oxide_fused_norm_matrix_tests;

// Scheduling and lifetime of the cuda-oxide node inside MLX lazy evaluation:
// lazy chains, graph replay, captured child graphs, allocator reuse, threads.
#[cfg(all(test, mlxcel_cuda_oxide_fused_norm))]
#[path = "cuda_oxide_fused_norm_exec_tests.rs"]
mod cuda_oxide_fused_norm_exec_tests;

// What the cuda-oxide route refuses and how: fallback before enqueue, a warm
// PTX cache that must not mask a bad artifact, and evaluation-time failures.
#[cfg(all(test, mlxcel_cuda_oxide_fused_norm))]
#[path = "cuda_oxide_fused_norm_fallback_tests.rs"]
mod cuda_oxide_fused_norm_fallback_tests;

// `RMSNorm::from_offset` (one f32 add, one final rounding) and
// `Linear::forward_fused_bias` against the separate bias add.
#[cfg(test)]
#[path = "layers_offset_norm_tests.rs"]
mod layers_offset_norm_tests;

#[cfg(test)]
#[path = "mamba1_scan_parity_tests.rs"]
mod mamba1_scan_parity_tests;

// Kernel-against-graph parity for the fused single-token Mamba2 SSM update
// (#2067) at the granite-4.0-h-tiny and Nemotron-H shapes, f32 and bf16, plus
// the `MLXCEL_SSM_KERNEL` kill switch. GPU-only; they skip on CPU-only builds.
#[cfg(test)]
#[path = "ssm_update_parity_tests.rs"]
mod ssm_update_parity_tests;

// Numeric regression tests for `fast::rms_norm` on the small-axis CUDA dispatch
// band (#830/#831): the deleted pre-#3792 overlay read past its shared scratch
// for 16-bit axes in (256, 512] (f32: (128, 256]), which is exactly the
// DeepSeek-V2 `kv_a_layernorm` axis and was misattributed as a graph-capture
// hazard. GPU-only; they skip on CPU-only builds.
#[cfg(test)]
#[path = "rms_norm_small_axis_tests.rs"]
mod rms_norm_small_axis_tests;

// `fast::rms_norm` over a broadcast input (#4118): the ROCm packed path
// counts the stored rows, not the logical ones. GPU-only.
#[cfg(test)]
#[path = "rms_norm_broadcast_input_tests.rs"]
mod rms_norm_broadcast_input_tests;

// The wavefront rule every ROCm port table lookup applies (#2147). Pure, so
// it runs on every backend; the device-level tests are in the root crate's
// `tests/rocm_wave_size.rs` and `tests/rocm_wave64_port_refusal.rs`.
#[cfg(test)]
#[path = "kernel_port_tests.rs"]
mod kernel_port_tests;

// RoPE-parity tests for the fused q/k RoPE + KV-append-layout kernel (#905):
// position offsets including the absolute positions rotated/ring caches use,
// both rotation conventions, partial rope dims, and both destination layouts.
// GPU-only; they skip on CPU-only builds.
#[cfg(test)]
#[path = "fused_rope_parity_tests.rs"]
mod fused_rope_parity_tests;

/// Pin f32 GEMMs to full precision for this test process (issues #1065,
/// #1088, #1259).
///
/// `MLX_ENABLE_TF32` defaults to 1 in `mlx/utils.h`, and MLX then runs an
/// f32 GEMM at TF32-class precision (10-bit mantissa inputs) on two
/// backends: CUDA Ampere and later through cuBLAS
/// `CUBLAS_COMPUTE_32F_FAST_TF32`, and Apple GPU generation 17 through the
/// NAX kernel (`is_nax_available() && (enable_tf32() || dtype != float32)`).
/// The suite's algorithm-equivalence tests (chunked vs sequential, prefill
/// vs the single-token chain, absorbed vs decompressed) assert full-f32
/// agreement and break under that default; which ones break depends on
/// whether a fixture's shapes reach the GEMM rather than MLX's gemv or SDPA
/// kernels, so the set differs per backend. `tf32_pin_tests` fails on both
/// backends if this pin stops taking effect. Shipped numerics
/// stay on MLX defaults and are covered by the runtime exactness probes
/// instead. This runs before `main`, before MLX latches the value into its
/// process-wide static; an explicit operator setting wins.
// Sentinel for the pin below: an f32 GEMM checked against an f64 reference.
#[cfg(test)]
#[path = "tf32_pin_tests.rs"]
mod tf32_pin_tests;
// cuBLASLt row bucketing (MLXCEL_CUBLAS_M_BUCKET) against an f64 reference.
#[cfg(test)]
#[path = "cublas_m_bucket_tests.rs"]
mod cublas_m_bucket_tests;

#[cfg(test)]
#[ctor::ctor(unsafe)]
fn pin_full_precision_f32_matmuls_for_tests() {
    if std::env::var_os("MLX_ENABLE_TF32").is_none() {
        // SAFETY: ctor runs before main, on one thread, before anything
        // else can read the environment.
        unsafe { std::env::set_var("MLX_ENABLE_TF32", "0") };
    }
}

/// Pin quantized-matmul activations to the full input dtype for this test
/// process (#3877).
///
/// With `MLX_ENABLE_INT8_QMM=1`, or unset with 4-bit weights (upstream
/// ml-explore/mlx#4802; the unset case is mlxcel's), on a NAX Apple GPU
/// (`metal::is_nax_available()`, generation 17 and later on macOS 26.2+) an
/// affine 4-, 6- or 8-bit `quantized_matmul` with at least 32 rows, group size
/// 64 or more and a large enough output first quantizes each activation group
/// to signed 8 bits. That adds an error as large as 8-bit
/// weights, so a test comparing `quantized_matmul` against an f32 dequantized
/// weight on a NAX host measures the activation quantization instead of the
/// kernel it was written for; `affine_qmv_tc_tests` is one such test and red
/// on `lablup-macmini14`, a NAX host, in the 2026-12-21 nightly. Upstream's
/// own pytest conftest pins the same variable to 0 for its test session.
/// `int8_qmm_pin_tests` fails if this pin stops taking effect. Shipped
/// numerics are not pinned and an explicit operator setting wins; this
/// runs before `main`, before MLX latches the value into its process-wide
/// static.
#[cfg(test)]
#[path = "int8_qmm_pin_tests.rs"]
mod int8_qmm_pin_tests;
#[cfg(test)]
#[ctor::ctor(unsafe)]
fn pin_full_precision_quantized_matmul_activations_for_tests() {
    if std::env::var_os("MLX_ENABLE_INT8_QMM").is_none() {
        // SAFETY: ctor runs before main, on one thread, before anything
        // else can read the environment.
        unsafe { std::env::set_var("MLX_ENABLE_INT8_QMM", "0") };
    }
}

#[cfg(test)]
#[path = "objects_focal_tests.rs"]
mod objects_focal_tests;
