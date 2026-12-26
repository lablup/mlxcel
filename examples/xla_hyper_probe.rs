// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Run Qwen4's norm and hyper-connection fixtures through the IREE shim.
//! cargo run --release --features xla-iree --example xla_hyper_probe -- --device local-task

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let device = match args.as_slice() {
        [] => "local-task",
        [flag, device] if flag == "--device" => device.as_str(),
        _ => return Err("usage: xla_hyper_probe [--device local-task|cuda]".into()),
    };
    for (name, error) in mlxcel_xla::run_hyper_probe(device)? {
        println!("{device} {name}: max absolute error / max |MLX| = {error:e}");
    }
    Ok(())
}
