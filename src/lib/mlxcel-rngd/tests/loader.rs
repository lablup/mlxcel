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

//! The loader against a plugin built from the header with a C compiler:
//! `tests/mock_plugin.c`, whose model's next token is the last plus one.
//!
//! The mock refuses any struct whose `struct_size` is not its own `sizeof`,
//! so every call here also checks `ffi.rs` against the header.

#![cfg(unix)]

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use mlxcel_rngd::{
    CacheRows, Dtype, Error, GroupKind, Keep, LoadOptions, Output, Placement, Plugin, Request,
    Tokens, ffi,
};

/// The mock counts its live handles in one global, so the tests that read it
/// run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// The mock plugin, built once with `$CC` or `cc`.
fn mock() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let output = Path::new(env!("CARGO_TARGET_TMPDIR")).join("libmlxr_mock.so");
        let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".into());
        let status = Command::new(&compiler)
            .args([
                "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-I",
            ])
            .arg(root.join("include"))
            .arg(root.join("tests/mock_plugin.c"))
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap_or_else(|error| panic!("the tests build a plugin with {compiler}: {error}"));
        assert!(status.success(), "{compiler} did not build the mock plugin");
        output
    })
}

/// Handles the mock has not freed yet.
fn live() -> i32 {
    let path = CString::new(mock().as_os_str().as_bytes()).unwrap();
    // SAFETY: the library is already loaded; this takes another reference to
    // it and reads a symbol the mock exports with this signature.
    unsafe {
        let library = libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        let symbol = libc::dlsym(library, c"mlxr_mock_live".as_ptr());
        assert!(!symbol.is_null());
        let live: unsafe extern "C" fn() -> i32 = std::mem::transmute(symbol);
        live()
    }
}

fn plugin() -> Plugin {
    Plugin::load(mock()).unwrap()
}

#[test]
fn loads_a_plugin_and_reads_its_model() {
    let _serial = SERIAL.lock().unwrap();
    let plugin = plugin();
    assert_eq!((plugin.name(), plugin.version()), ("mock", "0.1"));
    let capabilities = plugin.capabilities();
    assert!(capabilities.cache_export() && capabilities.device_tokens());
    assert!(capabilities.cache_import());
    assert!(!capabilities.adapters() && !capabilities.multi_chip());

    let options = LoadOptions::new("/checkpoints/tiny");
    let inspected = plugin.inspect(&options).unwrap();
    assert_eq!(
        (inspected.chips, inspected.output, inspected.cache_dtype),
        (1, Some(Output::Tokens), None)
    );
    let device = plugin.open(&Placement::chips([0])).unwrap();
    let model = device.load(&options).unwrap();
    let limits = model.limits();
    assert_eq!(
        (limits.window, limits.rows, limits.prompt_slots),
        (64, 8, None)
    );
    assert_eq!(
        (limits.output, limits.output_dtype, limits.output_width),
        (Output::Tokens, Dtype::I32, 1)
    );

    assert_eq!(model.pools().len(), 1);
    assert_eq!(
        (model.pools()[0].block_tokens, model.pools()[0].block_bytes),
        (16, 64)
    );
    let [group] = model.groups() else {
        panic!("one group")
    };
    assert_eq!(
        (group.kind, group.dtype, group.layers.clone(), group.window),
        (GroupKind::Paged, Dtype::Bf16, 0..2, None)
    );
    assert_eq!(model.cache_capacity().unwrap(), 1024);
    device.synchronize().unwrap();
}

#[test]
fn runs_calls_and_chains_tokens_on_the_device() {
    let _serial = SERIAL.lock().unwrap();
    let plugin = plugin();
    let device = plugin.open(&Placement::chips([0])).unwrap();
    let model = device.load(&LoadOptions::new("/checkpoints/tiny")).unwrap();
    let cache = model.cache(4).unwrap();
    assert_eq!(cache.blocks(), 4);

    // Two sequences in one call: a three-token prompt keeping its last row, and a
    // two-token prompt keeping both.
    let (first, second) = ([0u32], [2u32, 3]);
    let prompt = model
        .forward(
            &cache,
            &[
                Request {
                    blocks: &[&first],
                    cached: 0,
                    tokens: Tokens::Host(&[10, 11, 12]),
                    keep: Keep::Last,
                    adapter: None,
                },
                Request {
                    blocks: &[&second],
                    cached: 0,
                    tokens: Tokens::Host(&[40, 99]),
                    keep: Keep::All,
                    adapter: None,
                },
            ],
            &[],
        )
        .unwrap();
    assert_eq!((prompt.info().rows, prompt.info().width), (3, 1));
    prompt.wait().unwrap();
    assert_eq!(prompt.tokens().unwrap(), [13, 41, 0]);

    // The next step takes the first sequence's token from the call itself.
    let step = model
        .forward(
            &cache,
            &[Request {
                blocks: &[&first],
                cached: 3,
                tokens: Tokens::Call {
                    source: &prompt,
                    offset: 0,
                    rows: 1,
                },
                keep: Keep::Last,
                adapter: None,
            }],
            &[],
        )
        .unwrap();
    assert_eq!(step.tokens().unwrap(), [14]);

    let region = cache.export(0, 0).unwrap();
    assert_eq!(
        (
            region.dmabuf,
            region.offset,
            region.layer_bytes,
            region.layers
        ),
        (None, 4096, 256, 2)
    );
    assert_eq!(region.length, 4096 + 2 * 256);
}

/// Imported keys and values land in the blocks an entry names, in position
/// order, and read back from them; other positions stay as they were.
#[test]
fn imports_keys_and_values_into_blocks_and_reads_them_back() {
    let _serial = SERIAL.lock().unwrap();
    let device = plugin().open(&Placement::chips([0])).unwrap();
    let model = device.load(&LoadOptions::new("/checkpoints/tiny")).unwrap();
    let cache = model.cache(8).unwrap();
    let bytes =
        |values: std::ops::Range<u16>| -> Vec<u8> { values.flat_map(u16::to_ne_bytes).collect() };
    // 20 positions over blocks 5 and 2, then 3 positions over block 5 alone.
    let rows = |blocks, positions, layer| CacheRows {
        group: 0,
        layer,
        blocks,
        positions,
        width: 1,
    };
    let (keys, values) = (bytes(100..120), bytes(200..220));
    cache
        .import(
            Dtype::Bf16,
            &[
                (rows(&[5, 2], 20, 0), &keys, &values),
                (rows(&[7], 20 - 16, 1), &keys[..8], &values[..8]),
            ],
        )
        .unwrap();
    cache
        .import(
            Dtype::Bf16,
            &[(rows(&[5], 3, 0), &bytes(1..4), &bytes(4..7))],
        )
        .unwrap();

    let (mut read_keys, mut read_values) = (vec![0; 40], vec![0; 40]);
    cache
        .read(
            Dtype::Bf16,
            &mut [(rows(&[5, 2], 20, 0), &mut read_keys, &mut read_values)],
        )
        .unwrap();
    assert_eq!(read_keys[..6], bytes(1..4));
    assert_eq!(read_keys[6..], keys[6..]);
    assert_eq!(read_values[..6], bytes(4..7));
    assert_eq!(read_values[6..], values[6..]);
    // Block 2 alone holds positions 16..20 of the first import.
    let (mut tail_keys, mut tail_values) = (vec![0; 8], vec![0; 8]);
    cache
        .read(
            Dtype::Bf16,
            &mut [(rows(&[2], 4, 0), &mut tail_keys, &mut tail_values)],
        )
        .unwrap();
    assert_eq!((tail_keys, tail_values), (bytes(116..120), bytes(216..220)));

    // Arrays of another length than the entry names never reach the plugin.
    let short = cache.import(Dtype::Bf16, &[(rows(&[5], 3, 0), &keys[..4], &values[..4])]);
    assert!(matches!(short, Err(Error::Invalid(_))), "{short:?}");
    let refused = cache.import(Dtype::Bf16, &[(rows(&[9], 3, 0), &keys[..6], &values[..6])]);
    assert!(matches!(refused, Err(Error::Invalid(_))), "{refused:?}");
    let unconverted = cache.import(Dtype::F32, &[(rows(&[5], 1, 0), &[0; 4], &[0; 4])]);
    assert!(
        matches!(unconverted, Err(Error::Unsupported(_))),
        "{unconverted:?}"
    );
}

#[test]
fn returns_scores_when_a_load_asks_for_them() {
    let _serial = SERIAL.lock().unwrap();
    let plugin = plugin();
    let device = plugin.open(&Placement::chips([0])).unwrap();
    let options = LoadOptions {
        output: Some(Output::Scores),
        ..LoadOptions::new("/checkpoints/tiny")
    };
    let model = device.load(&options).unwrap();
    assert_eq!(
        (
            model.limits().output,
            model.limits().output_dtype,
            model.limits().output_width
        ),
        (Output::Scores, Dtype::F32, 100)
    );
    let cache = model.cache(1).unwrap();
    let blocks = [0u32];
    let call = model
        .forward(
            &cache,
            &[Request {
                blocks: &[&blocks],
                cached: 0,
                tokens: Tokens::Host(&[5, 6]),
                keep: Keep::All,
                adapter: None,
            }],
            &[],
        )
        .unwrap();
    assert!(matches!(call.tokens(), Err(Error::Invalid(_))));
    let scores = call.floats(1..2).unwrap();
    assert_eq!(scores.len(), 100);
    assert_eq!(scores.iter().position(|&score| score == 1.0), Some(7));
    assert_eq!(scores.iter().filter(|&&score| score != 0.0).count(), 1);
}

#[test]
fn refuses_calls_that_break_a_rule_before_the_plugin() {
    let _serial = SERIAL.lock().unwrap();
    let plugin = plugin();
    let device = plugin.open(&Placement::chips([0])).unwrap();
    let model = device.load(&LoadOptions::new("/checkpoints/tiny")).unwrap();
    let other = device
        .load(&LoadOptions::new("/checkpoints/other"))
        .unwrap();
    let cache = model.cache(2).unwrap();
    let blocks = [0u32];
    let lists: [&[u32]; 1] = [&blocks];
    let request = |tokens, keep| Request {
        blocks: &lists,
        cached: 0,
        tokens,
        keep,
        adapter: None,
    };
    fn refused<T>(result: Result<T, Error>) -> String {
        match result {
            Err(Error::Invalid(reason)) => reason,
            Err(other) => panic!("refused as {other}"),
            Ok(_) => panic!("accepted"),
        }
    }
    let ok = Tokens::Host(&[1]);

    assert!(refused(model.forward(&cache, &[], &[])).contains("1 to 8 rows"));
    assert!(
        refused(model.forward(&cache, &[request(Tokens::Host(&[1; 9]), Keep::Last)], &[]))
            .contains("1 to 8 rows")
    );
    assert!(
        refused(model.forward(&cache, &[request(Tokens::Host(&[]), Keep::Last)], &[]))
            .contains("appends no row")
    );
    assert!(
        refused(model.forward(&cache, &[request(ok, Keep::Range(0, 2))], &[]))
            .contains("does not append")
    );
    assert!(
        refused(other.forward(&cache, &[request(ok, Keep::Last)], &[])).contains("another model")
    );
    let none: [&[u32]; 0] = [];
    let groupless = Request {
        blocks: &none,
        ..request(ok, Keep::Last)
    };
    assert!(refused(model.forward(&cache, &[groupless], &[])).contains("0 groups"));
    let far = [2u32];
    let far: [&[u32]; 1] = [&far];
    let past = Request {
        blocks: &far,
        ..request(ok, Keep::Last)
    };
    assert!(refused(model.forward(&cache, &[past], &[])).contains("past the cache"));
    let adapted = Request {
        adapter: Some(0),
        ..request(ok, Keep::Last)
    };
    assert!(refused(model.forward(&cache, &[adapted], &[])).contains("no adapter"));
    assert!(refused(model.cache(0)).contains("at least one block"));

    // The plugin's own refusals arrive with its message and status.
    assert_eq!(
        model.cache(2000).map(|_| ()),
        Err(Error::Invalid("the device holds 1024 blocks".into()))
    );
    assert_eq!(
        plugin.inspect(&LoadOptions::new("/checkpoints/missing")),
        Err(Error::Invalid("no such checkpoint".into()))
    );
    let hidden = LoadOptions {
        output: Some(Output::Hidden),
        ..LoadOptions::new("/c")
    };
    assert_eq!(
        plugin.inspect(&hidden),
        Err(Error::Unsupported("no hidden rows".into()))
    );
    assert!(matches!(
        model.adapter(Path::new("/adapters/a")),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        plugin.open(&Placement::chips([0, 1])),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        plugin.open(&Placement::chips([])),
        Err(Error::Invalid(_))
    ));
    assert_eq!(
        plugin.open(&Placement::chips([99])).map(|_| ()),
        Err(Error::Unsupported("no chip 99".into()))
    );
}

#[test]
fn a_failed_device_refuses_every_later_call_and_still_frees() {
    let _serial = SERIAL.lock().unwrap();
    let before = live();
    {
        let plugin = plugin();
        let device = plugin.open(&Placement::chips([0])).unwrap();
        let model = device.load(&LoadOptions::new("/checkpoints/tiny")).unwrap();
        let cache = model.cache(1).unwrap();
        let blocks = [0u32];
        let lists: [&[u32]; 1] = [&blocks];
        let request = |token: &'static [i32]| Request {
            blocks: &lists,
            cached: 0,
            tokens: Tokens::Host(token),
            keep: Keep::Last,
            adapter: None,
        };
        let call = model.forward(&cache, &[request(&[1])], &[]).unwrap();
        assert_eq!(live(), before + 4);
        assert_eq!(
            model.forward(&cache, &[request(&[-7])], &[]).map(|_| ()),
            Err(Error::Device("the device stopped".into()))
        );
        assert!(device.failed());
        // The mock would serve these; the host refuses them without asking.
        assert!(matches!(
            model.forward(&cache, &[request(&[1])], &[]),
            Err(Error::Device(_))
        ));
        assert!(matches!(call.tokens(), Err(Error::Device(_))));
        assert!(matches!(device.synchronize(), Err(Error::Device(_))));
        // Handles drop in an order the plugin could not take: the device first.
        drop(device);
        drop(model);
        drop(cache);
        drop(call);
    }
    assert_eq!(live(), before);
}

#[test]
fn refuses_what_is_not_a_plugin_of_this_interface() {
    let missing = Plugin::load(Path::new("/nonexistent/libplugin.so")).unwrap_err();
    assert!(matches!(missing, Error::Load { .. }), "{missing}");

    // A library that is no plugin: the C library itself.
    for candidate in ["libc.so.6", "libSystem.B.dylib"] {
        if let Err(Error::Load { reason, .. }) = Plugin::load(Path::new(candidate))
            && reason.contains("mlxr_plugin_entry")
        {
            return refuses_other_versions();
        }
    }
    panic!("no C library to load on this host");
}

fn refuses_other_versions() {
    unsafe extern "C" fn none(_: u32) -> *const ffi::Api {
        std::ptr::null()
    }
    // SAFETY: an entry that serves no version returns NULL, as the contract allows.
    let error = unsafe { Plugin::from_entry(none) }.unwrap_err();
    assert_eq!(
        error,
        Error::Abi("the plugin does not serve interface version 1".into())
    );

    /// A table of a later interface version, with nothing else set.
    struct Table(ffi::Api);
    // SAFETY: the table holds no pointer that is ever followed.
    unsafe impl Sync for Table {}
    const fn table(abi_version: u32, struct_size: u32, capabilities: u64) -> Table {
        Table(ffi::Api {
            abi_version,
            struct_size,
            name: std::ptr::null(),
            version: std::ptr::null(),
            capabilities,
            last_error: None,
            device_open: None,
            device_close: None,
            device_synchronize: None,
            model_inspect: None,
            model_load: None,
            model_free: None,
            model_limits: None,
            cache_pool: None,
            cache_group: None,
            cache_capacity: None,
            cache_new: None,
            cache_free: None,
            cache_export: None,
            cache_import: None,
            cache_read: None,
            adapter_load: None,
            adapter_free: None,
            forward: None,
            call_info: None,
            call_wait: None,
            call_read: None,
            call_free: None,
        })
    }
    static NEWER: Table = table(2, size_of::<ffi::Api>() as u32, 0);
    static SHORT: Table = table(1, 16, 0);
    static EMPTY: Table = table(1, size_of::<ffi::Api>() as u32, 0);
    unsafe extern "C" fn newer(_: u32) -> *const ffi::Api {
        &NEWER.0
    }
    unsafe extern "C" fn short(_: u32) -> *const ffi::Api {
        &SHORT.0
    }
    unsafe extern "C" fn empty(_: u32) -> *const ffi::Api {
        &EMPTY.0
    }
    // SAFETY: each entry returns a static table, which the loader refuses
    // before it calls anything in it.
    let (newer, short, empty) = unsafe {
        (
            Plugin::from_entry(newer).unwrap_err(),
            Plugin::from_entry(short).unwrap_err(),
            Plugin::from_entry(empty).unwrap_err(),
        )
    };
    assert_eq!(
        newer,
        Error::Abi("the plugin speaks interface version 2, this host 1".into())
    );
    assert!(
        matches!(&short, Error::Abi(reason) if reason.contains("16 bytes")),
        "{short}"
    );
    assert_eq!(empty, Error::Abi("the plugin has no last_error".into()));
}
