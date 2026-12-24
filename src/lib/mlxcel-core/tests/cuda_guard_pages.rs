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

//! CUDA quantized products must not read past their buffers (issue #4369).
//!
//! `qmm_sm80` loaded K tiles that do not exist when the product had only one
//! or two of them. A buffer normally has mapped memory after it, so the load
//! went unnoticed until a buffer ended a mapped region, and then the process
//! aborted with "an illegal memory access was encountered".
//!
//! This binary makes such a read fault every time. It defines
//! `cudaMallocAsync` and `cudaFreeAsync`, which the statically linked MLX then
//! calls in place of the CUDA runtime's, and backs every device buffer with
//! host pages that end at an inaccessible page. That needs a GPU that reads
//! pageable memory through the host's page tables (DGX Spark, Grace Hopper);
//! elsewhere the calls are forwarded and the test reports that it was skipped.
//! A failure aborts the process, because MLX throws during `eval`.
//!
//! ```sh
//! cargo test -p mlxcel-core --profile test-fast --features cuda --test cuda_guard_pages -- --test-threads=1
//! ```

#![cfg(all(feature = "cuda", target_os = "linux"))]

use std::collections::HashMap;
use std::ffi::{CStr, c_int, c_void};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use mlxcel_core::{MlxArray, UniquePtr, dtype};

const CUDA_SUCCESS: c_int = 0;
const CUDA_ERROR_MEMORY_ALLOCATION: c_int = 2;
/// `cudaDevAttrPageableMemoryAccessUsesHostPageTables`.
const USES_HOST_PAGE_TABLES: c_int = 100;

unsafe extern "C" {
    fn cudaDeviceGetAttribute(value: *mut c_int, attribute: c_int, device: c_int) -> c_int;
    fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
}

/// Live guarded buffers: address to (mapping, mapping length).
static GUARDED: Mutex<Option<HashMap<usize, (usize, usize)>>> = Mutex::new(None);
static GUARDED_COUNT: AtomicUsize = AtomicUsize::new(0);

fn host_page_tables() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let mut value = 0;
        // SAFETY: `value` outlives the call.
        let status = unsafe { cudaDeviceGetAttribute(&mut value, USES_HOST_PAGE_TABLES, 0) };
        status == CUDA_SUCCESS && value == 1
    })
}

/// The CUDA runtime's own function behind one this binary replaces.
fn runtime_symbol(name: &CStr) -> *mut c_void {
    // SAFETY: `name` is NUL-terminated.
    let symbol = unsafe { libc::dlsym(libc::RTLD_NEXT, name.as_ptr()) };
    assert!(!symbol.is_null(), "{name:?} is not in the CUDA runtime");
    symbol
}

/// Replaces the runtime's function: the buffer ends where an inaccessible page
/// begins. MLX rounds a request up to a power of two or to 16 KiB, so only
/// requests of such a size are checked to the byte.
#[unsafe(no_mangle)]
extern "C" fn cudaMallocAsync(out: *mut *mut c_void, size: usize, stream: *mut c_void) -> c_int {
    if !host_page_tables() {
        type Malloc = extern "C" fn(*mut *mut c_void, usize, *mut c_void) -> c_int;
        // SAFETY: the runtime declares the function with this signature.
        let real: Malloc = unsafe { std::mem::transmute(runtime_symbol(c"cudaMallocAsync")) };
        return real(out, size, stream);
    }
    // SAFETY: a fresh anonymous mapping, of which only the pages before the
    // guard page are made accessible; `out` is the caller's result slot.
    unsafe {
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let body = size.next_multiple_of(page);
        let length = body + page;
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        let base = libc::mmap(std::ptr::null_mut(), length, libc::PROT_NONE, flags, -1, 0);
        if base == libc::MAP_FAILED
            || libc::mprotect(base, body, libc::PROT_READ | libc::PROT_WRITE) != 0
        {
            return CUDA_ERROR_MEMORY_ALLOCATION;
        }
        let buffer = base.add(body - size);
        GUARDED
            .lock()
            .unwrap()
            .get_or_insert_default()
            .insert(buffer as usize, (base as usize, length));
        GUARDED_COUNT.fetch_add(1, Ordering::Relaxed);
        *out = buffer;
    }
    CUDA_SUCCESS
}

/// Replaces the runtime's function: the buffer is unmapped once the work
/// already on `stream` is done.
#[unsafe(no_mangle)]
extern "C" fn cudaFreeAsync(buffer: *mut c_void, stream: *mut c_void) -> c_int {
    let guarded = GUARDED
        .lock()
        .unwrap()
        .as_mut()
        .and_then(|live| live.remove(&(buffer as usize)));
    let Some((base, length)) = guarded else {
        type Free = extern "C" fn(*mut c_void, *mut c_void) -> c_int;
        // SAFETY: the runtime declares the function with this signature.
        let real: Free = unsafe { std::mem::transmute(runtime_symbol(c"cudaFreeAsync")) };
        return real(buffer, stream);
    };
    // SAFETY: `base` and `length` are the mapping made for this buffer, which
    // MLX no longer uses after the free.
    unsafe {
        let status = cudaStreamSynchronize(stream);
        libc::munmap(base as *mut c_void, length);
        status
    }
}

/// A dense array computed on the GPU, so it lives in a guarded device buffer.
fn wave(shape: &[i32], dtype: i32) -> UniquePtr<MlxArray> {
    let count: i32 = shape.iter().product();
    let values: Vec<f32> = (0..count).map(|i| (i as f32 * 0.37).sin()).collect();
    let array = mlxcel_core::astype(&mlxcel_core::from_slice_f32(&values, shape), dtype);
    mlxcel_core::eval(&array);
    array
}

struct Plane {
    weight: UniquePtr<MlxArray>,
    scales: UniquePtr<MlxArray>,
    biases: UniquePtr<MlxArray>,
    group_size: i32,
    bits: i32,
    mode: &'static str,
}

impl Plane {
    fn new(shape: &[i32], group_size: i32, bits: i32, mode: &'static str, dtype: i32) -> Self {
        let packed =
            mlxcel_core::quantize_weights_with_mode(&wave(shape, dtype), group_size, bits, mode);
        Self {
            weight: mlxcel_core::quantized_weights_w(&packed),
            scales: mlxcel_core::quantized_weights_scales(&packed),
            biases: mlxcel_core::quantized_weights_biases(&packed),
            group_size,
            bits,
            mode,
        }
    }

    /// Null for the modes without biases.
    fn biases(&self) -> *const MlxArray {
        self.biases
            .as_ref()
            .map_or(std::ptr::null(), |biases| biases as *const _)
    }

    fn transposed(&self) -> UniquePtr<MlxArray> {
        // SAFETY: the biases are null or owned by `self`.
        let dense = unsafe {
            mlxcel_core::dequantize(
                &self.weight,
                &self.scales,
                self.biases(),
                self.group_size,
                self.bits,
                self.mode,
            )
        };
        mlxcel_core::swap_axes(&dense, -1, -2)
    }
}

fn assert_close(got: &MlxArray, want: &MlxArray, case: &str) {
    let [got, want] = [got, want].map(|array| {
        let array = mlxcel_core::astype(array, dtype::FLOAT32);
        mlxcel_core::utils::array_to_vec_f32(&mlxcel_core::contiguous(&array, false))
    });
    assert_eq!(got.len(), want.len(), "{case}");
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // Rows of 256 half-precision products of magnitude up to 1.
    assert!(worst <= 0.5, "{case}: off by {worst}");
}

/// Whether the PTX cache under `dir` holds a module named `prefix*`.
fn compiled(dir: &Path, prefix: &str) -> bool {
    std::fs::read_dir(dir)
        .expect("a readable PTX cache")
        .map(|entry| entry.expect("a readable PTX cache entry"))
        .any(|entry| {
            entry.path().is_dir() && compiled(&entry.path(), prefix)
                || entry.file_name().to_string_lossy().starts_with(prefix)
        })
}

/// Products of one, two and four K tiles at row counts that select the 16-,
/// 32- and 64-row tiles of `qmm_sm80`, and the sorted gather that shares its
/// main loop. All buffers have a size MLX does not round up.
#[test]
fn quantized_products_stay_inside_their_buffers() {
    if !mlxcel_core::gpu_backend_available() || !host_page_tables() {
        eprintln!("skipped: device 0 does not read host memory through the host's page tables");
        return;
    }
    // The PTX cache is keyed by module name only, so a warm one could hide a
    // change of the kernel source. An empty one compiles the current source.
    // MLX refuses a directory that the group or others can write.
    let ptx = tempfile::Builder::new()
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir()
        .expect("a temporary directory");
    // SAFETY: the only test of this binary, before its first MLX call that
    // compiles a kernel.
    unsafe { mlxcel_core::native_env::set_native_var("MLX_PTX_CACHE_DIR", ptx.path()) };
    // A cached buffer may be a unified one, which is not guarded.
    mlxcel_core::memory::set_cache_limit(0);

    const OUT: i32 = 128;
    const DTYPE: i32 = dtype::BFLOAT16;
    for (cols, bits, row_counts) in [
        (64, 4, &[8, 32, 64][..]),
        (128, 4, &[8, 32, 64]),
        (256, 4, &[8]),
        (64, 8, &[8]),
        (128, 8, &[8]),
    ] {
        let plane = Plane::new(&[OUT, cols], 64, bits, "affine", DTYPE);
        for &rows in row_counts {
            let x = wave(&[rows, cols], DTYPE);
            // SAFETY: the biases are owned by `plane`.
            let out = unsafe {
                mlxcel_core::quantized_matmul(
                    &x,
                    &plane.weight,
                    &plane.scales,
                    plane.biases(),
                    true,
                    plane.group_size,
                    plane.bits,
                    plane.mode,
                )
            };
            let want = mlxcel_core::matmul(&x, &plane.transposed());
            assert_close(&out, &want, &format!("{rows}x{cols}, {bits}-bit"));
        }
    }
    for cols in [64, 128] {
        const EXPERTS: i32 = 2;
        const PAIRS: i32 = 16;
        let plane = Plane::new(&[EXPERTS, OUT, cols], 32, 4, "mxfp4", DTYPE);
        let x = wave(&[PAIRS, 1, cols], DTYPE);
        let experts: Vec<i32> = (0..PAIRS).map(|i| i * EXPERTS / PAIRS).collect();
        let experts = mlxcel_core::from_slice_i32(&experts, &[PAIRS]);
        // SAFETY: every pointer is null or owned by this scope.
        let out = unsafe {
            mlxcel_core::gather_qmm(
                &x,
                &plane.weight,
                &plane.scales,
                plane.biases(),
                std::ptr::null(),
                &*experts,
                true,
                plane.group_size,
                plane.bits,
                true,
                plane.mode,
                std::ptr::null(),
            )
        };
        let picked = mlxcel_core::take(&plane.transposed(), &experts, 0);
        let want = mlxcel_core::matmul(&x, &picked);
        assert_close(&out, &want, &format!("sorted gather, {cols} columns"));
    }
    assert!(
        GUARDED_COUNT.load(Ordering::Relaxed) > 0,
        "MLX did not allocate through this binary's cudaMallocAsync"
    );
    for module in ["qmm_sm80_", "gather_qmm_rhs_sm80_"] {
        assert!(
            compiled(ptx.path(), module),
            "no {module} kernel ran: the products above took another one"
        );
    }
}
