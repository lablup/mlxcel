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

//! Loader for the RNGD plugin: a shared library that runs models on
//! FuriosaAI RNGD chips.
//!
//! `include/mlxcel_rngd.h` is the whole contract between mlxcel and the
//! plugin. This crate loads a library that implements it and wraps its
//! handles in safe types; it links no plugin and nothing of the vendor's.
//! The plugin in turn links nothing of mlxcel: it is built from the header
//! alone, with its own toolchain.
//!
//! - [`Plugin::load`] opens the library, checks its interface version and
//!   that every function its capabilities announce is present.
//! - [`Plugin::open`] opens a [`Device`]; [`Device::load`] loads a [`Model`];
//!   [`Model::cache`] allocates a [`Cache`]; [`Model::forward`] submits a call
//!   and returns a [`Call`] once the device accepted it.
//! - The host owns scheduling, block assignment and sampling. Nothing here
//!   chooses a block or a token.
//! - [`Cache::import`] writes keys and values computed elsewhere, such as by
//!   a GPU prefill, into a sequence's blocks; [`Cache::read`] reads them
//!   back, and [`Cache::export`] hands the storage to a peer device.
//!
//! Handles keep what they were made from alive, so they may be dropped in any
//! order. Every call into a plugin that touches a device runs under that
//! device's lock, which gives the plugin the one-thread-at-a-time use the
//! header promises it. After a device failure the handles of that device
//! refuse every call and only free themselves.
//!
//! The crate depends on no other part of mlxcel, so it builds and tests
//! without MLX. Wiring it into `crate::backend` is the root crate's part.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod ffi;

use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Why a plugin could not be loaded or a call into it failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The library could not be opened or exports no plugin entry.
    Load { path: PathBuf, reason: String },
    /// The library is a plugin of an interface this host does not speak, or
    /// its table lacks a function it announces.
    Abi(String),
    /// The input is malformed or breaks a rule of the call.
    Invalid(String),
    /// The input is well formed, and the plugin or model does not serve it.
    Unsupported(String),
    /// The device failed; its handles are unusable from now on.
    Device(String),
    /// The plugin failed in a way it could not classify.
    Internal(String),
    /// The plugin answered outside the contract.
    Protocol(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Load { path, reason } => {
                write!(f, "RNGD plugin {}: {reason}", path.display())
            }
            Self::Abi(reason) => write!(f, "RNGD plugin interface: {reason}"),
            Self::Invalid(reason) => write!(f, "invalid backend call: {reason}"),
            Self::Unsupported(reason) => write!(f, "unsupported by the backend: {reason}"),
            Self::Device(reason) => write!(f, "backend device failure: {reason}"),
            Self::Internal(reason) => write!(f, "RNGD plugin failure: {reason}"),
            Self::Protocol(reason) => write!(f, "RNGD plugin broke its contract: {reason}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// What a call returns of each row it keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    /// The row's greedy token ID.
    Tokens,
    /// The row's score of every token.
    Scores,
    /// The row's hidden values.
    Hidden,
}

impl Output {
    fn from_raw(raw: u32) -> Result<Self> {
        match raw {
            ffi::OUTPUT_TOKENS => Ok(Self::Tokens),
            ffi::OUTPUT_SCORES => Ok(Self::Scores),
            ffi::OUTPUT_HIDDEN => Ok(Self::Hidden),
            other => Err(Error::Protocol(format!("output kind {other}"))),
        }
    }

    fn raw(self) -> u32 {
        match self {
            Self::Tokens => ffi::OUTPUT_TOKENS,
            Self::Scores => ffi::OUTPUT_SCORES,
            Self::Hidden => ffi::OUTPUT_HIDDEN,
        }
    }
}

/// An element type of a call's rows or of a cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    I32,
    F32,
    Bf16,
    F16,
    F8E4M3,
}

impl Dtype {
    fn from_raw(raw: u32) -> Result<Self> {
        match raw {
            ffi::DTYPE_I32 => Ok(Self::I32),
            ffi::DTYPE_F32 => Ok(Self::F32),
            ffi::DTYPE_BF16 => Ok(Self::Bf16),
            ffi::DTYPE_F16 => Ok(Self::F16),
            ffi::DTYPE_F8E4M3 => Ok(Self::F8E4M3),
            other => Err(Error::Protocol(format!("dtype {other}"))),
        }
    }

    fn raw(self) -> u32 {
        match self {
            Self::I32 => ffi::DTYPE_I32,
            Self::F32 => ffi::DTYPE_F32,
            Self::Bf16 => ffi::DTYPE_BF16,
            Self::F16 => ffi::DTYPE_F16,
            Self::F8E4M3 => ffi::DTYPE_F8E4M3,
        }
    }

    /// Bytes of one element.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::I32 | Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::F8E4M3 => 1,
        }
    }
}

/// What a plugin can do beyond the required functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities(u64);

impl Capabilities {
    /// Calls may run with adapters ([`Model::adapter`]).
    #[must_use]
    pub const fn adapters(self) -> bool {
        self.0 & ffi::CAP_ADAPTERS != 0
    }

    /// A cache's storage can be exported to a peer device ([`Cache::export`]).
    #[must_use]
    pub const fn cache_export(self) -> bool {
        self.0 & ffi::CAP_CACHE_EXPORT != 0
    }

    /// Keys and values move between host arrays and a cache
    /// ([`Cache::import`], [`Cache::read`]).
    #[must_use]
    pub const fn cache_import(self) -> bool {
        self.0 & ffi::CAP_CACHE_IMPORT != 0
    }

    /// A request may take its tokens from an earlier call ([`Tokens::Call`]).
    #[must_use]
    pub const fn device_tokens(self) -> bool {
        self.0 & ffi::CAP_DEVICE_TOKENS != 0
    }

    /// A device may open several chips, for a model split over them.
    #[must_use]
    pub const fn multi_chip(self) -> bool {
        self.0 & ffi::CAP_MULTI_CHIP != 0
    }
}

/// The chips a device opens, in the order a model's shards take them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    /// Chip indices, as the plugin numbers its devices.
    pub chips: Vec<u32>,
    /// The cores of each chip to use, or the plugin's default.
    pub cores: Option<Range<u32>>,
}

impl Placement {
    /// `chips` with the plugin's default cores.
    #[must_use]
    pub fn chips(chips: impl Into<Vec<u32>>) -> Self {
        Self {
            chips: chips.into(),
            cores: None,
        }
    }
}

/// The choices of one load.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LoadOptions {
    /// The checkpoint directory.
    pub checkpoint: PathBuf,
    /// JSON that replaces the directory's `config.json`.
    pub config_json: Option<String>,
    /// An architecture name that replaces the config's.
    pub architecture: Option<String>,
    /// A quantization to apply while loading.
    pub quantization: Option<String>,
    /// What each kept row returns, or the model's own.
    pub output: Option<Output>,
    /// The dtype the cache stores, or the model's own.
    pub cache_dtype: Option<Dtype>,
    /// The chips to split the model over, or the model's own count.
    pub chips: Option<u32>,
    /// A row's values do not depend on the other rows of its calls.
    pub batch_invariant: bool,
    /// Load a model whose calls take adapters.
    pub adapters: bool,
}

impl LoadOptions {
    /// A load of `checkpoint` with the model's own choices.
    #[must_use]
    pub fn new(checkpoint: impl Into<PathBuf>) -> Self {
        Self {
            checkpoint: checkpoint.into(),
            ..Self::default()
        }
    }
}

/// `LoadOptions` as the plugin reads it, with the strings it points into.
struct RawLoadOptions {
    raw: ffi::LoadOptions,
    _strings: Vec<CString>,
}

impl RawLoadOptions {
    fn new(options: &LoadOptions) -> Result<Self> {
        let mut strings = Vec::new();
        let mut keep = |text: &str, what: &str| -> Result<*const c_char> {
            let text = CString::new(text)
                .map_err(|_| Error::Invalid(format!("{what} holds a NUL byte")))?;
            // A CString's buffer does not move when the CString does.
            let pointer = text.as_ptr();
            strings.push(text);
            Ok(pointer)
        };
        let optional = |text: &Option<String>,
                        what: &str,
                        keep: &mut dyn FnMut(&str, &str) -> Result<*const c_char>|
         -> Result<*const c_char> {
            text.as_deref()
                .map_or(Ok(ptr::null()), |text| keep(text, what))
        };
        let checkpoint = options
            .checkpoint
            .to_str()
            .ok_or_else(|| Error::Invalid("the checkpoint path is not UTF-8".into()))?;
        let checkpoint = keep(checkpoint, "the checkpoint path")?;
        let config_json = optional(&options.config_json, "the config", &mut keep)?;
        let architecture = optional(&options.architecture, "the architecture", &mut keep)?;
        let quantization = optional(&options.quantization, "the quantization", &mut keep)?;
        let mut flags = 0;
        if options.batch_invariant {
            flags |= ffi::LOAD_BATCH_INVARIANT;
        }
        if options.adapters {
            flags |= ffi::LOAD_ADAPTERS;
        }
        Ok(Self {
            raw: ffi::LoadOptions {
                struct_size: size_of::<ffi::LoadOptions>() as u32,
                flags,
                checkpoint,
                config_json,
                architecture,
                quantization,
                output: options.output.map_or(ffi::OUTPUT_DEFAULT, Output::raw),
                cache_dtype: options.cache_dtype.map_or(0, Dtype::raw),
                chips: options.chips.unwrap_or(0),
                reserved: 0,
            },
            _strings: strings,
        })
    }
}

/// What a load would serve, as far as the checkpoint's config tells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Summary {
    /// Chips the device must open for the load.
    pub chips: u32,
    /// What each kept row returns, when the config tells.
    pub output: Option<Output>,
    /// The dtype the cache stores, when the config tells.
    pub cache_dtype: Option<Dtype>,
}

/// What a loaded model's calls hold and return.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// Chips the model runs on.
    pub chips: u32,
    /// Positions a sequence reaches at most.
    pub window: u64,
    /// Rows one call takes at most, across its requests.
    pub rows: u64,
    /// The most requests of more than one row one call takes, if bounded.
    pub prompt_slots: Option<u64>,
    /// What each kept row returns.
    pub output: Output,
    /// The element type of a kept row.
    pub output_dtype: Dtype,
    /// Elements of a kept row.
    pub output_width: u64,
    /// Token IDs are below this; zero when the model takes no tokens.
    pub vocabulary: u64,
    /// Adapters one call takes at most.
    pub adapter_slots: u32,
    /// The highest adapter rank the model takes.
    pub adapter_rank: u32,
    /// Cache block formats.
    pub pools: u32,
    /// Cache groups; a request names a list of blocks for each.
    pub groups: u32,
}

impl Limits {
    fn from_raw(raw: &ffi::Limits) -> Result<Self> {
        if raw.rows == 0 || raw.window == 0 || raw.output_width == 0 || raw.chips == 0 {
            return Err(Error::Protocol("a model's limits are positive".into()));
        }
        Ok(Self {
            chips: raw.chips,
            window: raw.window,
            rows: raw.rows,
            prompt_slots: (raw.prompt_slots != 0).then_some(raw.prompt_slots),
            output: Output::from_raw(raw.output)?,
            output_dtype: Dtype::from_raw(raw.output_dtype)?,
            output_width: raw.output_width,
            vocabulary: raw.vocabulary,
            adapter_slots: raw.adapter_slots,
            adapter_rank: raw.adapter_rank,
            pools: raw.pools,
            groups: raw.groups,
        })
    }
}

/// A cache block format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pool {
    /// Positions one block holds.
    pub block_tokens: u64,
    /// Bytes one block of one layer spans.
    pub block_bytes: u64,
}

/// What the blocks of a cache group hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupKind {
    /// Keys and values of positions, a block of positions each.
    Paged,
    /// A recurrent state a block.
    State,
    /// Keys and values of `length` encoder positions.
    Cross { length: u64 },
}

/// Layers whose cache has one kind and takes its blocks from one pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    /// Index of the group's pool in [`Model::pools`].
    pub pool: u32,
    pub kind: GroupKind,
    /// The dtype the group stores.
    pub dtype: Dtype,
    /// The model layers the group caches.
    pub layers: Range<u64>,
    /// Positions a row attends back to; `None` attends the whole history.
    pub window: Option<u64>,
}

/// The appended rows of a request whose outputs a call returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Keep {
    /// None: the request only writes its keys and values.
    None,
    /// The last appended row.
    Last,
    /// Every appended row, in position order.
    All,
    /// Appended rows `begin..end`, in position order.
    Range(u64, u64),
}

/// The token IDs of a request's appended rows.
#[derive(Clone, Copy)]
pub enum Tokens<'a> {
    /// IDs on the host, one a row.
    Host(&'a [i32]),
    /// Kept rows `offset..offset + rows` of a call that returned tokens, which
    /// stay on the device; the call may still be running.
    Call {
        source: &'a Call,
        offset: u64,
        rows: u64,
    },
}

/// One sequence chunk of a call: tokens appended after the `cached` positions
/// its blocks already hold.
#[derive(Clone, Copy)]
pub struct Request<'a> {
    /// The sequence's block IDs, a list for each cache group.
    pub blocks: &'a [&'a [u32]],
    /// Positions the sequence's blocks already hold.
    pub cached: u64,
    pub tokens: Tokens<'a>,
    pub keep: Keep,
    /// The index, in the call's adapters, of the one the rows run with.
    pub adapter: Option<u32>,
}

/// One chip's storage of a paged cache group, for a peer device to read and
/// write directly. Block `j` of layer `l` is at
/// `offset + l * layer_bytes + j * block_bytes` of the dma-buf.
#[derive(Debug)]
pub struct CacheRegion {
    /// A dma-buf of the storage, if the plugin exports one; the holder closes
    /// it.
    pub dmabuf: Option<i32>,
    pub offset: u64,
    pub length: u64,
    pub layer_bytes: u64,
    pub layers: u64,
}

/// Where positions of one layer of a paged cache group lie: the first
/// `positions` positions that `blocks` hold, a sequence's blocks of the group
/// in position order.
#[derive(Debug, Clone, Copy)]
pub struct CacheRows<'a> {
    /// The paged group, by index.
    pub group: u32,
    /// The layer, counted from the group's first.
    pub layer: u64,
    pub blocks: &'a [u32],
    pub positions: u64,
    /// Elements of one position's key, and of its value: KV heads by head
    /// dimension.
    pub width: u64,
}

impl CacheRows<'_> {
    /// Bytes of the keys, and of the values, as `dtype` elements.
    fn bytes(&self, dtype: Dtype) -> Option<usize> {
        usize::try_from(self.positions)
            .ok()?
            .checked_mul(usize::try_from(self.width).ok()?)?
            .checked_mul(dtype.bytes())
    }

    fn raw(&self, dtype: Dtype, keys: *mut c_void, values: *mut c_void) -> ffi::CacheRows {
        ffi::CacheRows {
            struct_size: size_of::<ffi::CacheRows>() as u32,
            group: self.group,
            layer: self.layer,
            blocks: self.blocks.as_ptr(),
            block_count: self.blocks.len() as u64,
            positions: self.positions,
            dtype: dtype.raw(),
            reserved: 0,
            width: self.width,
            keys,
            values,
        }
    }
}

/// The functions of a plugin, each known to be present.
struct Functions {
    last_error: unsafe extern "C" fn() -> *const c_char,
    device_open: unsafe extern "C" fn(*const ffi::Placement, *mut *mut ffi::Device) -> i32,
    device_close: unsafe extern "C" fn(*mut ffi::Device),
    device_synchronize: unsafe extern "C" fn(*mut ffi::Device) -> i32,
    model_inspect: unsafe extern "C" fn(*const ffi::LoadOptions, *mut ffi::ModelSummary) -> i32,
    model_load: unsafe extern "C" fn(
        *mut ffi::Device,
        *const ffi::LoadOptions,
        *mut *mut ffi::Model,
    ) -> i32,
    model_free: unsafe extern "C" fn(*mut ffi::Model),
    model_limits: unsafe extern "C" fn(*const ffi::Model, *mut ffi::Limits) -> i32,
    cache_pool: unsafe extern "C" fn(*const ffi::Model, u32, *mut ffi::CachePool) -> i32,
    cache_group: unsafe extern "C" fn(*const ffi::Model, u32, *mut ffi::CacheGroup) -> i32,
    cache_capacity: unsafe extern "C" fn(*const ffi::Model, *mut u64) -> i32,
    cache_new: unsafe extern "C" fn(*const ffi::Model, u64, *mut *mut ffi::Cache) -> i32,
    cache_free: unsafe extern "C" fn(*mut ffi::Cache),
    cache_export:
        Option<unsafe extern "C" fn(*const ffi::Cache, u32, u32, *mut ffi::CacheRegion) -> i32>,
    cache_import:
        Option<unsafe extern "C" fn(*mut ffi::Cache, *const ffi::CacheRows, usize) -> i32>,
    cache_read: Option<unsafe extern "C" fn(*mut ffi::Cache, *const ffi::CacheRows, usize) -> i32>,
    adapter_load: Option<
        unsafe extern "C" fn(*const ffi::Model, *const c_char, *mut *mut ffi::Adapter) -> i32,
    >,
    adapter_free: Option<unsafe extern "C" fn(*mut ffi::Adapter)>,
    forward: unsafe extern "C" fn(
        *mut ffi::Model,
        *mut ffi::Cache,
        *const ffi::Request,
        usize,
        *const *const ffi::Adapter,
        usize,
        *mut *mut ffi::Call,
    ) -> i32,
    call_info: unsafe extern "C" fn(*const ffi::Call, *mut ffi::CallInfo) -> i32,
    call_wait: unsafe extern "C" fn(*mut ffi::Call) -> i32,
    call_read: unsafe extern "C" fn(*mut ffi::Call, u64, u64, *mut c_void, usize) -> i32,
    call_free: unsafe extern "C" fn(*mut ffi::Call),
}

struct Shared {
    functions: Functions,
    name: String,
    version: String,
    capabilities: Capabilities,
}

impl Shared {
    /// `Ok` for `MLXR_OK`, else the plugin's message for this thread as the
    /// error its status names.
    fn check(&self, status: i32) -> Result<()> {
        if status == ffi::OK {
            return Ok(());
        }
        // SAFETY: `last_error` takes no argument and returns NULL or a string
        // that stays valid until this thread's next call into the plugin.
        let message = unsafe { (self.functions.last_error)() };
        let message = if message.is_null() {
            "the plugin gave no reason".to_owned()
        } else {
            // SAFETY: non-null and NUL-terminated by the contract; copied
            // before any further call.
            unsafe { CStr::from_ptr(message) }
                .to_string_lossy()
                .into_owned()
        };
        Err(match status {
            ffi::INVALID => Error::Invalid(message),
            ffi::UNSUPPORTED => Error::Unsupported(message),
            ffi::DEVICE => Error::Device(message),
            ffi::INTERNAL => Error::Internal(message),
            other => Error::Protocol(format!("status {other}: {message}")),
        })
    }
}

/// A loaded RNGD plugin. Cloning shares the library.
#[derive(Clone)]
pub struct Plugin(Arc<Shared>);

impl fmt::Debug for Plugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plugin")
            .field("name", &self.0.name)
            .field("version", &self.0.version)
            .field("capabilities", &self.0.capabilities)
            .finish()
    }
}

impl Plugin {
    /// Loads the plugin at `path`.
    ///
    /// The library stays loaded for the life of the process: a plugin may
    /// have started threads or registered device state that outlives its
    /// handles, so it is never unloaded.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] when the library does not open or exports no entry, and
    /// [`Error::Abi`] when it is a plugin of another interface version or
    /// lacks a function it announces.
    #[cfg(unix)]
    pub fn load(path: &Path) -> Result<Self> {
        use std::os::unix::ffi::OsStrExt;

        let fail = |reason: String| Error::Load {
            path: path.to_owned(),
            reason,
        };
        let name = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| fail("the path holds a NUL byte".into()))?;
        // SAFETY: `name` is a NUL-terminated path. Loading a library runs its
        // initializers; the caller chose to trust this library by naming it.
        let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if library.is_null() {
            return Err(fail(dl_error()));
        }
        // SAFETY: `library` is an open handle and the symbol is a C string.
        let entry = unsafe { libc::dlsym(library, ffi::ENTRY_SYMBOL.as_ptr()) };
        if entry.is_null() {
            return Err(fail(format!(
                "exports no {}; it is not an mlxcel RNGD plugin",
                ffi::ENTRY_SYMBOL.to_string_lossy()
            )));
        }
        // SAFETY: the header declares this symbol as an `mlxr_plugin_entry_fn`.
        let entry: ffi::PluginEntry = unsafe { std::mem::transmute(entry) };
        // SAFETY: `entry` is the plugin's entry, and the library is never
        // unloaded, so its table lives as long as the process.
        unsafe { Self::from_entry(entry) }
    }

    /// Loads the plugin at `path`.
    ///
    /// # Errors
    ///
    /// Always [`Error::Unsupported`]: plugins load on Unix hosts only.
    #[cfg(not(unix))]
    pub fn load(path: &Path) -> Result<Self> {
        let _ = path;
        Err(Error::Unsupported(
            "RNGD plugins load on Unix hosts only".into(),
        ))
    }

    /// The plugin whose entry is `entry`.
    ///
    /// # Safety
    ///
    /// `entry` must follow the contract of `mlxr_plugin_entry`, and the table
    /// it returns, with every function in it, must stay valid for the life of
    /// the process.
    ///
    /// # Errors
    ///
    /// [`Error::Abi`] when the plugin does not serve this interface version or
    /// lacks a function it announces.
    pub unsafe fn from_entry(entry: ffi::PluginEntry) -> Result<Self> {
        // SAFETY: the caller vouches for `entry`.
        let api = unsafe { entry(ffi::ABI_VERSION) };
        if api.is_null() {
            return Err(Error::Abi(format!(
                "the plugin does not serve interface version {}",
                ffi::ABI_VERSION
            )));
        }
        // SAFETY: non-null, and the first two fields are common to every
        // version of the table, so they are read before the rest is trusted.
        let (version, size) = unsafe { ((*api).abi_version, (*api).struct_size) };
        if version != ffi::ABI_VERSION {
            return Err(Error::Abi(format!(
                "the plugin speaks interface version {version}, this host {}",
                ffi::ABI_VERSION
            )));
        }
        if (size as usize) < size_of::<ffi::Api>() {
            return Err(Error::Abi(format!(
                "the plugin's table holds {size} bytes, this host reads {}",
                size_of::<ffi::Api>()
            )));
        }
        // SAFETY: the table is at least as long as `ffi::Api` and valid for
        // the life of the process by the caller's promise.
        let api = unsafe { &*api };
        let capabilities = Capabilities(api.capabilities);
        macro_rules! required {
            ($field:ident) => {
                api.$field.ok_or_else(|| {
                    Error::Abi(concat!("the plugin has no ", stringify!($field)).into())
                })?
            };
        }
        macro_rules! announced {
            ($field:ident, $capability:expr) => {
                match (api.$field, $capability) {
                    (None, true) => {
                        return Err(Error::Abi(
                            concat!("the plugin announces but has no ", stringify!($field)).into(),
                        ));
                    }
                    (function, true) => function,
                    (_, false) => None,
                }
            };
        }
        let functions = Functions {
            last_error: required!(last_error),
            device_open: required!(device_open),
            device_close: required!(device_close),
            device_synchronize: required!(device_synchronize),
            model_inspect: required!(model_inspect),
            model_load: required!(model_load),
            model_free: required!(model_free),
            model_limits: required!(model_limits),
            cache_pool: required!(cache_pool),
            cache_group: required!(cache_group),
            cache_capacity: required!(cache_capacity),
            cache_new: required!(cache_new),
            cache_free: required!(cache_free),
            cache_export: announced!(cache_export, capabilities.cache_export()),
            cache_import: announced!(cache_import, capabilities.cache_import()),
            cache_read: announced!(cache_read, capabilities.cache_import()),
            adapter_load: announced!(adapter_load, capabilities.adapters()),
            adapter_free: announced!(adapter_free, capabilities.adapters()),
            forward: required!(forward),
            call_info: required!(call_info),
            call_wait: required!(call_wait),
            call_read: required!(call_read),
            call_free: required!(call_free),
        };
        let text = |pointer: *const c_char| {
            if pointer.is_null() {
                String::new()
            } else {
                // SAFETY: non-null and NUL-terminated by the contract.
                unsafe { CStr::from_ptr(pointer) }
                    .to_string_lossy()
                    .into_owned()
            }
        };
        Ok(Self(Arc::new(Shared {
            functions,
            name: text(api.name),
            version: text(api.version),
            capabilities,
        })))
    }

    /// The plugin's name, for logs.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// The plugin's version, for logs.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.0.version
    }

    #[must_use]
    pub fn capabilities(&self) -> Capabilities {
        self.0.capabilities
    }

    /// What a load of `options` would serve, as far as the checkpoint's config
    /// tells, reading no weight and opening no device: the chips to open.
    ///
    /// # Errors
    ///
    /// What [`Device::load`] would refuse for the same options from the
    /// config alone.
    pub fn inspect(&self, options: &LoadOptions) -> Result<Summary> {
        let options = RawLoadOptions::new(options)?;
        let mut summary = ffi::ModelSummary {
            struct_size: size_of::<ffi::ModelSummary>() as u32,
            ..ffi::ModelSummary::default()
        };
        // SAFETY: both structs are live, sized as the header declares them.
        let status = unsafe { (self.0.functions.model_inspect)(&options.raw, &mut summary) };
        self.0.check(status)?;
        if summary.chips == 0 {
            return Err(Error::Protocol(
                "a model loads onto at least one chip".into(),
            ));
        }
        Ok(Summary {
            chips: summary.chips,
            output: match summary.output {
                ffi::OUTPUT_DEFAULT => None,
                output => Some(Output::from_raw(output)?),
            },
            cache_dtype: match summary.cache_dtype {
                0 => None,
                dtype => Some(Dtype::from_raw(dtype)?),
            },
        })
    }

    /// Opens the chips of `placement`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for no chips, [`Error::Unsupported`] for several
    /// chips on a plugin without that capability, and the plugin's refusal.
    pub fn open(&self, placement: &Placement) -> Result<Device> {
        if placement.chips.is_empty() {
            return Err(Error::Invalid("a placement names at least one chip".into()));
        }
        if placement.chips.len() > 1 && !self.0.capabilities.multi_chip() {
            return Err(Error::Unsupported(format!(
                "{} opens one chip a device",
                self.0.name
            )));
        }
        let cores = placement.cores.clone().unwrap_or(0..0);
        let raw = ffi::Placement {
            struct_size: size_of::<ffi::Placement>() as u32,
            core_begin: cores.start,
            core_end: cores.end,
            chip_count: placement.chips.len() as u32,
            chips: placement.chips.as_ptr(),
        };
        let mut device = ptr::null_mut();
        // SAFETY: `raw` and the chips it points to live across the call.
        let status = unsafe { (self.0.functions.device_open)(&raw, &mut device) };
        self.0.check(status)?;
        if device.is_null() {
            return Err(Error::Protocol("device_open returned no device".into()));
        }
        Ok(Device(Arc::new(DeviceShared {
            plugin: Arc::clone(&self.0),
            raw: device,
            gate: Mutex::new(()),
            failed: AtomicBool::new(false),
        })))
    }
}

#[cfg(unix)]
fn dl_error() -> String {
    // SAFETY: `dlerror` returns NULL or a string valid until the next dl call
    // on this thread; it is copied at once.
    let message = unsafe { libc::dlerror() };
    if message.is_null() {
        "the dynamic loader gave no reason".into()
    } else {
        // SAFETY: non-null and NUL-terminated.
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned()
    }
}

struct DeviceShared {
    plugin: Arc<Shared>,
    raw: *mut ffi::Device,
    /// Held across every call that touches the device or a handle made from
    /// it: the plugin is promised one thread at a time.
    gate: Mutex<()>,
    /// Set by the first `MLXR_DEVICE`; later calls are refused here.
    failed: AtomicBool,
}

// SAFETY: the raw handle is only passed to the plugin under `gate`, which
// gives the plugin the exclusive use its contract asks for.
unsafe impl Send for DeviceShared {}
// SAFETY: as above; shared references only reach the handle through `gate`.
unsafe impl Sync for DeviceShared {}

impl DeviceShared {
    /// Runs `call` under the device's lock and maps its status; refuses once
    /// the device failed.
    fn run(&self, call: impl FnOnce(&Functions) -> i32) -> Result<()> {
        let _gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        if self.failed.load(Ordering::Relaxed) {
            return Err(Error::Device(
                "the device failed in an earlier call; restart the backend".into(),
            ));
        }
        let result = self.plugin.check(call(&self.plugin.functions));
        if matches!(result, Err(Error::Device(_))) {
            self.failed.store(true, Ordering::Relaxed);
        }
        result
    }

    /// Runs `free` under the device's lock, also after a failure.
    fn free(&self, free: impl FnOnce(&Functions)) {
        let _gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
        free(&self.plugin.functions);
    }
}

impl Drop for DeviceShared {
    fn drop(&mut self) {
        // Every handle made from the device holds this `Arc`, so they are all
        // freed by now.
        // SAFETY: `raw` came from `device_open` and is closed once.
        unsafe { (self.plugin.functions.device_close)(self.raw) };
    }
}

/// Opened chips. Cloning shares the device.
#[derive(Clone)]
pub struct Device(Arc<DeviceShared>);

impl Device {
    /// Waits for every call submitted on the device.
    ///
    /// # Errors
    ///
    /// [`Error::Device`] when a submitted call failed on the device.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: the handle is live and used under the device's lock.
        self.0
            .run(|f| unsafe { (f.device_synchronize)(self.0.raw) })
    }

    /// Whether a call on this device failed, after which its handles refuse
    /// every call.
    #[must_use]
    pub fn failed(&self) -> bool {
        self.0.failed.load(Ordering::Relaxed)
    }

    /// Loads the checkpoint of `options` onto the device.
    ///
    /// # Errors
    ///
    /// The plugin's refusal of the options or the checkpoint, and
    /// [`Error::Protocol`] for limits or a cache layout outside the contract.
    pub fn load(&self, options: &LoadOptions) -> Result<Model> {
        let options = RawLoadOptions::new(options)?;
        let mut raw = ptr::null_mut();
        // SAFETY: the device handle is live; `options` lives across the call.
        self.0
            .run(|f| unsafe { (f.model_load)(self.0.raw, &options.raw, &mut raw) })?;
        if raw.is_null() {
            return Err(Error::Protocol("model_load returned no model".into()));
        }
        // From here the handle is owned, so an early return frees it.
        let shared = Arc::new(ModelShared {
            device: Arc::clone(&self.0),
            raw,
        });
        let mut limits = ffi::Limits {
            struct_size: size_of::<ffi::Limits>() as u32,
            ..ffi::Limits::default()
        };
        // SAFETY: the model handle is live; `limits` is sized as declared.
        self.0
            .run(|f| unsafe { (f.model_limits)(raw, &mut limits) })?;
        let limits = Limits::from_raw(&limits)?;
        let mut pools = Vec::new();
        for index in 0..limits.pools {
            let mut pool = ffi::CachePool {
                struct_size: size_of::<ffi::CachePool>() as u32,
                ..ffi::CachePool::default()
            };
            // SAFETY: as above.
            self.0
                .run(|f| unsafe { (f.cache_pool)(raw, index, &mut pool) })?;
            if pool.block_tokens == 0 || pool.block_bytes == 0 {
                return Err(Error::Protocol(format!(
                    "cache pool {index} has empty blocks"
                )));
            }
            pools.push(Pool {
                block_tokens: pool.block_tokens,
                block_bytes: pool.block_bytes,
            });
        }
        let mut groups = Vec::new();
        for index in 0..limits.groups {
            let mut group = ffi::CacheGroup {
                struct_size: size_of::<ffi::CacheGroup>() as u32,
                ..ffi::CacheGroup::default()
            };
            // SAFETY: as above.
            self.0
                .run(|f| unsafe { (f.cache_group)(raw, index, &mut group) })?;
            if group.pool >= limits.pools || group.layer_begin > group.layer_end {
                return Err(Error::Protocol(format!(
                    "cache group {index} names no pool or no layers"
                )));
            }
            groups.push(Group {
                pool: group.pool,
                kind: match group.kind {
                    ffi::GROUP_PAGED => GroupKind::Paged,
                    ffi::GROUP_STATE => GroupKind::State,
                    ffi::GROUP_CROSS => GroupKind::Cross {
                        length: group.cross_length,
                    },
                    other => return Err(Error::Protocol(format!("cache group kind {other}"))),
                },
                dtype: Dtype::from_raw(group.dtype)?,
                layers: group.layer_begin..group.layer_end,
                window: (group.window != 0).then_some(group.window),
            });
        }
        Ok(Model {
            shared,
            limits,
            pools,
            groups,
        })
    }
}

struct ModelShared {
    device: Arc<DeviceShared>,
    raw: *mut ffi::Model,
}

// SAFETY: the handle is only passed to the plugin under the device's lock.
unsafe impl Send for ModelShared {}
// SAFETY: as above.
unsafe impl Sync for ModelShared {}

impl Drop for ModelShared {
    fn drop(&mut self) {
        // SAFETY: `raw` came from `model_load` and is freed once, after every
        // cache, adapter and call made from it, which each hold this `Arc`.
        self.device.free(|f| unsafe { (f.model_free)(self.raw) });
    }
}

/// A model loaded onto a device.
pub struct Model {
    shared: Arc<ModelShared>,
    limits: Limits,
    pools: Vec<Pool>,
    groups: Vec<Group>,
}

impl Model {
    /// What the model's calls hold and return.
    #[must_use]
    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    /// The cache's block formats.
    #[must_use]
    pub fn pools(&self) -> &[Pool] {
        &self.pools
    }

    /// The cache's groups; a request names a list of blocks for each.
    #[must_use]
    pub fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// The most blocks a cache of the model can hold in the device memory
    /// that is free now.
    ///
    /// # Errors
    ///
    /// The plugin's failure.
    pub fn cache_capacity(&self) -> Result<u64> {
        let mut blocks = 0;
        let device = &self.shared.device;
        // SAFETY: the model handle is live and used under the device's lock.
        device.run(|f| unsafe { (f.cache_capacity)(self.shared.raw, &mut blocks) })?;
        Ok(blocks)
    }

    /// Allocates `blocks` blocks of every layer the model caches.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for no blocks, and the plugin's refusal, such as
    /// more blocks than the device holds.
    pub fn cache(&self, blocks: u64) -> Result<Cache> {
        if blocks == 0 {
            return Err(Error::Invalid("a cache holds at least one block".into()));
        }
        let mut raw = ptr::null_mut();
        let device = &self.shared.device;
        // SAFETY: the model handle is live and used under the device's lock.
        device.run(|f| unsafe { (f.cache_new)(self.shared.raw, blocks, &mut raw) })?;
        if raw.is_null() {
            return Err(Error::Protocol("cache_new returned no cache".into()));
        }
        Ok(Cache(Arc::new(CacheShared {
            model: Arc::clone(&self.shared),
            raw,
            blocks,
        })))
    }

    /// Loads the adapter checkpoint in `directory` for this model.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] on a plugin without adapters, and the plugin's
    /// refusal of the checkpoint.
    pub fn adapter(&self, directory: &Path) -> Result<Adapter> {
        let device = &self.shared.device;
        let Some(load) = device.plugin.functions.adapter_load else {
            return Err(Error::Unsupported(format!(
                "{} runs no adapters",
                device.plugin.name
            )));
        };
        let directory = directory
            .to_str()
            .and_then(|text| CString::new(text).ok())
            .ok_or_else(|| Error::Invalid("the adapter path is not UTF-8".into()))?;
        let mut raw = ptr::null_mut();
        // SAFETY: the model handle is live; `directory` lives across the call.
        device.run(|_| unsafe { load(self.shared.raw, directory.as_ptr(), &mut raw) })?;
        if raw.is_null() {
            return Err(Error::Protocol("adapter_load returned no adapter".into()));
        }
        Ok(Adapter(Arc::new(AdapterShared {
            model: Arc::clone(&self.shared),
            raw,
        })))
    }

    /// Appends each request's rows to `cache` and returns once the device
    /// accepted the work, before it finished. A request with an `adapter`
    /// runs with that entry of `adapters`.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a call that breaks a rule this host can check
    /// (a cache or adapter of another model, a block list for each group,
    /// rows within the model's limit, token sources that return tokens), and
    /// the plugin's refusal of anything else, before any work reaches the
    /// device.
    pub fn forward(
        &self,
        cache: &Cache,
        requests: &[Request<'_>],
        adapters: &[Option<&Adapter>],
    ) -> Result<Call> {
        let invalid = |reason: String| Err(Error::Invalid(reason));
        if !Arc::ptr_eq(&cache.0.model, &self.shared) {
            return invalid("the cache was allocated for another model".into());
        }
        if adapters
            .iter()
            .flatten()
            .any(|adapter| !Arc::ptr_eq(&adapter.0.model, &self.shared))
        {
            return invalid("an adapter was loaded for another model".into());
        }
        if adapters.len() > self.limits.adapter_slots as usize {
            return invalid(format!(
                "{} adapters exceed the model's {} slots",
                adapters.len(),
                self.limits.adapter_slots
            ));
        }
        let device = &self.shared.device;
        // Each request's block-list pointers and lengths, kept until the call
        // returns.
        let mut lists: Vec<(Vec<*const u32>, Vec<u64>)> = Vec::with_capacity(requests.len());
        let mut total = 0u64;
        for (index, request) in requests.iter().enumerate() {
            if request.blocks.len() != self.groups.len() {
                return invalid(format!(
                    "request {index} names blocks of {} groups, the model caches {}",
                    request.blocks.len(),
                    self.groups.len()
                ));
            }
            if request
                .blocks
                .iter()
                .flat_map(|list| list.iter())
                .any(|&block| u64::from(block) >= cache.0.blocks)
            {
                return invalid(format!(
                    "request {index} names a block past the cache's {}",
                    cache.0.blocks
                ));
            }
            let rows = match request.tokens {
                Tokens::Host(tokens) => tokens.len() as u64,
                Tokens::Call {
                    source,
                    offset,
                    rows,
                } => {
                    if !device.plugin.capabilities.device_tokens() {
                        return Err(Error::Unsupported(format!(
                            "{} takes tokens from the host only",
                            device.plugin.name
                        )));
                    }
                    if !Arc::ptr_eq(&source.model, &self.shared)
                        || source.info.output != Output::Tokens
                        || offset
                            .checked_add(rows)
                            .is_none_or(|end| end > source.info.rows)
                    {
                        return invalid(format!(
                            "request {index} takes tokens a call of this model did not return"
                        ));
                    }
                    rows
                }
            };
            if rows == 0 {
                return invalid(format!("request {index} appends no row"));
            }
            if let Keep::Range(begin, end) = request.keep
                && (begin > end || end > rows)
            {
                return invalid(format!("request {index} keeps rows it does not append"));
            }
            if request
                .adapter
                .is_some_and(|slot| adapters.get(slot as usize).is_none_or(Option::is_none))
            {
                return invalid(format!(
                    "request {index} names a slot that holds no adapter"
                ));
            }
            total = total.saturating_add(rows);
            lists.push((
                request.blocks.iter().map(|list| list.as_ptr()).collect(),
                request
                    .blocks
                    .iter()
                    .map(|list| list.len() as u64)
                    .collect(),
            ));
        }
        if requests.is_empty() || total > self.limits.rows {
            return invalid(format!(
                "a call holds 1 to {} rows, not {total}",
                self.limits.rows
            ));
        }
        let raw_requests: Vec<ffi::Request> = requests
            .iter()
            .zip(&lists)
            .map(|(request, (blocks, counts))| {
                let (tokens, token_source, token_offset, rows) = match request.tokens {
                    Tokens::Host(tokens) => (tokens.as_ptr(), ptr::null(), 0, tokens.len() as u64),
                    Tokens::Call {
                        source,
                        offset,
                        rows,
                    } => (ptr::null(), source.raw.cast_const(), offset, rows),
                };
                let (keep, keep_begin, keep_end) = match request.keep {
                    Keep::None => (ffi::KEEP_NONE, 0, 0),
                    Keep::Last => (ffi::KEEP_LAST, 0, 0),
                    Keep::All => (ffi::KEEP_ALL, 0, 0),
                    Keep::Range(begin, end) => (ffi::KEEP_RANGE, begin, end),
                };
                ffi::Request {
                    struct_size: size_of::<ffi::Request>() as u32,
                    keep,
                    blocks: blocks.as_ptr(),
                    block_counts: counts.as_ptr(),
                    cached: request.cached,
                    rows,
                    tokens,
                    token_source,
                    token_offset,
                    keep_begin,
                    keep_end,
                    adapter: request.adapter.map_or(-1, |slot| slot as i32),
                    reserved: 0,
                }
            })
            .collect();
        let raw_adapters: Vec<*const ffi::Adapter> = adapters
            .iter()
            .map(|adapter| adapter.map_or(ptr::null(), |adapter| adapter.0.raw.cast_const()))
            .collect();
        let mut raw = ptr::null_mut();
        // SAFETY: every handle is live and of this device, used under its
        // lock; the request and adapter arrays, and everything they point to,
        // live across the call.
        device.run(|f| unsafe {
            (f.forward)(
                self.shared.raw,
                cache.0.raw,
                raw_requests.as_ptr(),
                raw_requests.len(),
                raw_adapters.as_ptr(),
                raw_adapters.len(),
                &mut raw,
            )
        })?;
        if raw.is_null() {
            return Err(Error::Protocol("forward returned no call".into()));
        }
        // From here the handle is owned, so an early return frees it.
        let mut call = Call {
            model: Arc::clone(&self.shared),
            _cache: Arc::clone(&cache.0),
            raw,
            info: CallInfo {
                output: self.limits.output,
                dtype: self.limits.output_dtype,
                rows: 0,
                width: 0,
            },
        };
        let mut info = ffi::CallInfo {
            struct_size: size_of::<ffi::CallInfo>() as u32,
            ..ffi::CallInfo::default()
        };
        // SAFETY: the call handle is live; `info` is sized as declared.
        device.run(|f| unsafe { (f.call_info)(raw, &mut info) })?;
        call.info = CallInfo {
            output: Output::from_raw(info.output)?,
            dtype: Dtype::from_raw(info.dtype)?,
            rows: info.rows,
            width: info.width,
        };
        Ok(call)
    }
}

struct CacheShared {
    model: Arc<ModelShared>,
    raw: *mut ffi::Cache,
    blocks: u64,
}

// SAFETY: the handle is only passed to the plugin under the device's lock.
unsafe impl Send for CacheShared {}
// SAFETY: as above.
unsafe impl Sync for CacheShared {}

impl Drop for CacheShared {
    fn drop(&mut self) {
        // SAFETY: `raw` came from `cache_new` and is freed once, after every
        // call made on it, which each hold this `Arc`.
        self.model
            .device
            .free(|f| unsafe { (f.cache_free)(self.raw) });
    }
}

/// A model's KV cache on its device. Cloning shares the storage.
#[derive(Clone)]
pub struct Cache(Arc<CacheShared>);

impl Cache {
    /// Blocks of every layer the cache holds.
    #[must_use]
    pub fn blocks(&self) -> u64 {
        self.0.blocks
    }

    /// Chip `chip`'s storage of paged group `group`, for a peer device to
    /// read and write directly.
    ///
    /// The plugin cannot see a peer's writes: keep any block a peer writes
    /// out of every call until the write ended.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] on a plugin that exports no cache, and the
    /// plugin's refusal of the group or chip.
    pub fn export(&self, group: u32, chip: u32) -> Result<CacheRegion> {
        let device = &self.0.model.device;
        let Some(export) = device.plugin.functions.cache_export else {
            return Err(Error::Unsupported(format!(
                "{} exports no cache storage",
                device.plugin.name
            )));
        };
        let mut region = ffi::CacheRegion {
            struct_size: size_of::<ffi::CacheRegion>() as u32,
            dmabuf: -1,
            ..ffi::CacheRegion::default()
        };
        // SAFETY: the cache handle is live; `region` is sized as declared.
        device.run(|_| unsafe { export(self.0.raw, group, chip, &mut region) })?;
        Ok(CacheRegion {
            dmabuf: (region.dmabuf >= 0).then_some(region.dmabuf),
            offset: region.offset,
            length: region.length,
            layer_bytes: region.layer_bytes,
            layers: region.layers,
        })
    }
}

impl Cache {
    /// Writes keys and values into blocks: for each entry, `positions * width`
    /// elements of `dtype` each, position by position, as native-endian
    /// bytes. Returns once every later call reads them. The blocks' other
    /// positions stay as they were.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] on a plugin that imports no cache,
    /// [`Error::Invalid`] for arrays of another length than their entry
    /// names, and the plugin's refusal of an entry.
    pub fn import(&self, dtype: Dtype, rows: &[(CacheRows<'_>, &[u8], &[u8])]) -> Result<()> {
        let device = &self.0.model.device;
        let Some(import) = device.plugin.functions.cache_import else {
            return Err(Error::Unsupported(format!(
                "{} imports no cache",
                device.plugin.name
            )));
        };
        let mut raw = Vec::with_capacity(rows.len());
        for (entry, keys, values) in rows {
            if entry.bytes(dtype) != Some(keys.len()) || keys.len() != values.len() {
                return Err(Error::Invalid(
                    "keys and values hold other bytes than their positions".into(),
                ));
            }
            // The plugin only reads the arrays of an import.
            raw.push(entry.raw(
                dtype,
                keys.as_ptr().cast_mut().cast(),
                values.as_ptr().cast_mut().cast(),
            ));
        }
        // SAFETY: the cache handle is live, and every entry's blocks and
        // arrays outlive the call and have the lengths it names.
        device.run(|_| unsafe { import(self.0.raw, raw.as_ptr(), raw.len()) })
    }

    /// Reads keys and values out of blocks into the entries' arrays, in the
    /// format [`Cache::import`] takes, as the calls before this one left
    /// them.
    ///
    /// # Errors
    ///
    /// As [`Cache::import`].
    pub fn read(
        &self,
        dtype: Dtype,
        rows: &mut [(CacheRows<'_>, &mut [u8], &mut [u8])],
    ) -> Result<()> {
        let device = &self.0.model.device;
        let Some(read) = device.plugin.functions.cache_read else {
            return Err(Error::Unsupported(format!(
                "{} reads no cache",
                device.plugin.name
            )));
        };
        let mut raw = Vec::with_capacity(rows.len());
        for (entry, keys, values) in rows.iter_mut() {
            if entry.bytes(dtype) != Some(keys.len()) || keys.len() != values.len() {
                return Err(Error::Invalid(
                    "keys and values hold other bytes than their positions".into(),
                ));
            }
            raw.push(entry.raw(dtype, keys.as_mut_ptr().cast(), values.as_mut_ptr().cast()));
        }
        // SAFETY: as in `import`; the arrays are exclusively borrowed.
        device.run(|_| unsafe { read(self.0.raw, raw.as_ptr(), raw.len()) })
    }
}

struct AdapterShared {
    model: Arc<ModelShared>,
    raw: *mut ffi::Adapter,
}

// SAFETY: the handle is only passed to the plugin under the device's lock.
unsafe impl Send for AdapterShared {}
// SAFETY: as above.
unsafe impl Sync for AdapterShared {}

impl Drop for AdapterShared {
    fn drop(&mut self) {
        if let Some(free) = self.model.device.plugin.functions.adapter_free {
            // SAFETY: `raw` came from `adapter_load` and is freed once.
            self.model.device.free(|_| unsafe { free(self.raw) });
        }
    }
}

/// An adapter loaded for a model. Cloning shares it.
#[derive(Clone)]
pub struct Adapter(Arc<AdapterShared>);

/// What a call returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallInfo {
    pub output: Output,
    pub dtype: Dtype,
    /// Kept rows, by request and then position.
    pub rows: u64,
    /// Elements of a row.
    pub width: u64,
}

/// A submitted call: its kept rows, once the device finished it.
pub struct Call {
    model: Arc<ModelShared>,
    _cache: Arc<CacheShared>,
    raw: *mut ffi::Call,
    info: CallInfo,
}

// SAFETY: the handle is only passed to the plugin under the device's lock.
unsafe impl Send for Call {}
// SAFETY: as above.
unsafe impl Sync for Call {}

impl Drop for Call {
    fn drop(&mut self) {
        // SAFETY: `raw` came from `forward` and is freed once.
        self.model
            .device
            .free(|f| unsafe { (f.call_free)(self.raw) });
    }
}

impl Call {
    /// What the call returns.
    #[must_use]
    pub fn info(&self) -> CallInfo {
        self.info
    }

    /// Waits until the device finished the call.
    ///
    /// # Errors
    ///
    /// [`Error::Device`] when the call failed on the device.
    pub fn wait(&self) -> Result<()> {
        // SAFETY: the call handle is live and used under the device's lock.
        self.model
            .device
            .run(|f| unsafe { (f.call_wait)(self.raw) })
    }

    /// Waits, then copies kept rows `rows` into `destination`, which holds
    /// exactly their bytes.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for rows the call did not keep or a destination of
    /// another size, and [`Error::Device`] when the call failed.
    pub fn read_bytes(&self, rows: Range<u64>, destination: &mut [u8]) -> Result<()> {
        if rows.start > rows.end || rows.end > self.info.rows {
            return Err(Error::Invalid(format!(
                "rows {}..{} are not among the call's {}",
                rows.start, rows.end, self.info.rows
            )));
        }
        let bytes = (rows.end - rows.start)
            .checked_mul(self.info.width)
            .and_then(|elements| elements.checked_mul(self.info.dtype.bytes() as u64));
        if bytes != Some(destination.len() as u64) {
            return Err(Error::Invalid(format!(
                "the destination holds {} bytes, the rows {bytes:?}",
                destination.len()
            )));
        }
        // SAFETY: the call handle is live; `destination` is writable for the
        // length passed.
        self.model.device.run(|f| unsafe {
            (f.call_read)(
                self.raw,
                rows.start,
                rows.end - rows.start,
                destination.as_mut_ptr().cast(),
                destination.len(),
            )
        })
    }

    /// Waits, then returns the token ID of every kept row.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a call that returns no tokens, and
    /// [`Error::Device`] when the call failed.
    pub fn tokens(&self) -> Result<Vec<i32>> {
        if self.info.output != Output::Tokens
            || self.info.dtype != Dtype::I32
            || self.info.width != 1
        {
            return Err(Error::Invalid("the call returns no token IDs".into()));
        }
        let mut tokens = vec![0i32; self.info.rows as usize];
        self.read_bytes(0..self.info.rows, as_bytes_mut(&mut tokens))?;
        Ok(tokens)
    }

    /// Waits, then returns kept rows `rows` of an `f32` output, row after
    /// row.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a call whose rows are not `f32` or rows it did
    /// not keep, and [`Error::Device`] when the call failed.
    pub fn floats(&self, rows: Range<u64>) -> Result<Vec<f32>> {
        if self.info.dtype != Dtype::F32 {
            return Err(Error::Invalid("the call's rows are not f32".into()));
        }
        let count = rows
            .end
            .saturating_sub(rows.start)
            .saturating_mul(self.info.width);
        let mut values = vec![0f32; count as usize];
        self.read_bytes(rows, as_bytes_mut(&mut values))?;
        Ok(values)
    }
}

/// The bytes of `values`, to fill.
fn as_bytes_mut<T: Plain>(values: &mut [T]) -> &mut [u8] {
    // SAFETY: `T` is a plain number type: every bit pattern is a value and it
    // has no padding, so its storage may be viewed and filled as bytes.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), size_of_val(values)) }
}

/// Number types whose storage is plain bytes.
trait Plain {}
impl Plain for i32 {}
impl Plain for f32 {}
