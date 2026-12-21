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

//! The declarations of `include/mlxcel_rngd.h`, field for field.
//!
//! The header is the contract; this module mirrors it by hand so the crate
//! needs no bindgen. `tests/loader.rs` builds a plugin from the header with a
//! C compiler and drives it through these types, and that plugin refuses any
//! struct whose `struct_size` differs from its own `sizeof`, so a mirror that
//! drifts from the header fails the tests.

#![allow(missing_docs)]

use std::ffi::{c_char, c_void};

pub const ABI_VERSION: u32 = 1;
pub const ENTRY_SYMBOL: &std::ffi::CStr = c"mlxr_plugin_entry";

pub type Status = i32;
pub const OK: Status = 0;
pub const INVALID: Status = 1;
pub const UNSUPPORTED: Status = 2;
pub const DEVICE: Status = 3;
pub const INTERNAL: Status = 4;

pub const OUTPUT_DEFAULT: u32 = 0;
pub const OUTPUT_TOKENS: u32 = 1;
pub const OUTPUT_SCORES: u32 = 2;
pub const OUTPUT_HIDDEN: u32 = 3;

pub const DTYPE_I32: u32 = 1;
pub const DTYPE_F32: u32 = 2;
pub const DTYPE_BF16: u32 = 3;
pub const DTYPE_F16: u32 = 4;
pub const DTYPE_F8E4M3: u32 = 5;

pub const KEEP_NONE: u32 = 0;
pub const KEEP_LAST: u32 = 1;
pub const KEEP_ALL: u32 = 2;
pub const KEEP_RANGE: u32 = 3;

pub const GROUP_PAGED: u32 = 1;
pub const GROUP_STATE: u32 = 2;
pub const GROUP_CROSS: u32 = 3;

pub const CAP_ADAPTERS: u64 = 1 << 0;
pub const CAP_CACHE_EXPORT: u64 = 1 << 1;
pub const CAP_DEVICE_TOKENS: u64 = 1 << 2;
pub const CAP_MULTI_CHIP: u64 = 1 << 3;
pub const CAP_CACHE_IMPORT: u64 = 1 << 4;

pub const LOAD_BATCH_INVARIANT: u32 = 1 << 0;
pub const LOAD_ADAPTERS: u32 = 1 << 1;

#[repr(C)]
pub struct Device {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct Model {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct Cache {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct Call {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct Adapter {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct Placement {
    pub struct_size: u32,
    pub core_begin: u32,
    pub core_end: u32,
    pub chip_count: u32,
    pub chips: *const u32,
}

#[repr(C)]
pub struct LoadOptions {
    pub struct_size: u32,
    pub flags: u32,
    pub checkpoint: *const c_char,
    pub config_json: *const c_char,
    pub architecture: *const c_char,
    pub quantization: *const c_char,
    pub output: u32,
    pub cache_dtype: u32,
    pub chips: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ModelSummary {
    pub struct_size: u32,
    pub chips: u32,
    pub output: u32,
    pub cache_dtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Limits {
    pub struct_size: u32,
    pub chips: u32,
    pub window: u64,
    pub rows: u64,
    pub prompt_slots: u64,
    pub output: u32,
    pub output_dtype: u32,
    pub output_width: u64,
    pub vocabulary: u64,
    pub adapter_slots: u32,
    pub adapter_rank: u32,
    pub pools: u32,
    pub groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CachePool {
    pub struct_size: u32,
    pub reserved: u32,
    pub block_tokens: u64,
    pub block_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CacheGroup {
    pub struct_size: u32,
    pub pool: u32,
    pub kind: u32,
    pub dtype: u32,
    pub layer_begin: u64,
    pub layer_end: u64,
    pub window: u64,
    pub cross_length: u64,
}

#[repr(C)]
pub struct Request {
    pub struct_size: u32,
    pub keep: u32,
    pub blocks: *const *const u32,
    pub block_counts: *const u64,
    pub cached: u64,
    pub rows: u64,
    pub tokens: *const i32,
    pub token_source: *const Call,
    pub token_offset: u64,
    pub keep_begin: u64,
    pub keep_end: u64,
    pub adapter: i32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CallInfo {
    pub struct_size: u32,
    pub output: u32,
    pub dtype: u32,
    pub reserved: u32,
    pub rows: u64,
    pub width: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CacheRegion {
    pub struct_size: u32,
    pub dmabuf: i32,
    pub offset: u64,
    pub length: u64,
    pub layer_bytes: u64,
    pub layers: u64,
}

#[repr(C)]
pub struct CacheRows {
    pub struct_size: u32,
    pub group: u32,
    pub layer: u64,
    pub blocks: *const u32,
    pub block_count: u64,
    pub positions: u64,
    pub dtype: u32,
    pub reserved: u32,
    pub width: u64,
    pub keys: *mut c_void,
    pub values: *mut c_void,
}

#[repr(C)]
pub struct Api {
    pub abi_version: u32,
    pub struct_size: u32,
    pub name: *const c_char,
    pub version: *const c_char,
    pub capabilities: u64,

    pub last_error: Option<unsafe extern "C" fn() -> *const c_char>,

    pub device_open: Option<unsafe extern "C" fn(*const Placement, *mut *mut Device) -> Status>,
    pub device_close: Option<unsafe extern "C" fn(*mut Device)>,
    pub device_synchronize: Option<unsafe extern "C" fn(*mut Device) -> Status>,

    pub model_inspect:
        Option<unsafe extern "C" fn(*const LoadOptions, *mut ModelSummary) -> Status>,
    pub model_load:
        Option<unsafe extern "C" fn(*mut Device, *const LoadOptions, *mut *mut Model) -> Status>,
    pub model_free: Option<unsafe extern "C" fn(*mut Model)>,
    pub model_limits: Option<unsafe extern "C" fn(*const Model, *mut Limits) -> Status>,
    pub cache_pool: Option<unsafe extern "C" fn(*const Model, u32, *mut CachePool) -> Status>,
    pub cache_group: Option<unsafe extern "C" fn(*const Model, u32, *mut CacheGroup) -> Status>,

    pub cache_capacity: Option<unsafe extern "C" fn(*const Model, *mut u64) -> Status>,
    pub cache_new: Option<unsafe extern "C" fn(*const Model, u64, *mut *mut Cache) -> Status>,
    pub cache_free: Option<unsafe extern "C" fn(*mut Cache)>,
    pub cache_export:
        Option<unsafe extern "C" fn(*const Cache, u32, u32, *mut CacheRegion) -> Status>,
    pub cache_import: Option<unsafe extern "C" fn(*mut Cache, *const CacheRows, usize) -> Status>,
    pub cache_read: Option<unsafe extern "C" fn(*mut Cache, *const CacheRows, usize) -> Status>,

    pub adapter_load:
        Option<unsafe extern "C" fn(*const Model, *const c_char, *mut *mut Adapter) -> Status>,
    pub adapter_free: Option<unsafe extern "C" fn(*mut Adapter)>,

    pub forward: Option<
        unsafe extern "C" fn(
            *mut Model,
            *mut Cache,
            *const Request,
            usize,
            *const *const Adapter,
            usize,
            *mut *mut Call,
        ) -> Status,
    >,
    pub call_info: Option<unsafe extern "C" fn(*const Call, *mut CallInfo) -> Status>,
    pub call_wait: Option<unsafe extern "C" fn(*mut Call) -> Status>,
    pub call_read: Option<unsafe extern "C" fn(*mut Call, u64, u64, *mut c_void, usize) -> Status>,
    pub call_free: Option<unsafe extern "C" fn(*mut Call)>,
}

pub type PluginEntry = unsafe extern "C" fn(u32) -> *const Api;
