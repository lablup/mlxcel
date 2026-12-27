// Copyright 2026 Lablup Inc.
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

//! The fused NVFP4 MoE experts op (`fused_moe_nvfp4`, CUDA overlay
//! `quantized/fused_moe.cpp`). Contracts checked here:
//!
//! - It is reported available only on exact SM100/103/110/120/121 targets, and
//!   everywhere else it returns an error instead of running, so a caller can
//!   always fall back to the unfused path.
//! - On any CUDA build it checks shapes, dtypes and sizes before anything
//!   else and names the bad input.
//! - Where it runs, it tracks a host reference that manually decodes the
//!   actual packed weight/scale planes and quantizes activations independently
//!   with FP32 accumulation (G1, normalized RMS at most 2e-3),
//!   gives the same bits twice (G2), gives a row the same bits alone and
//!   inside a batch (G3), and drops a pair whose expert id is out of range.

use super::*;

/// A well-formed Gemma 4-shaped call: T token rows, E experts, K top-k,
/// H hidden, I expert width. Values are zero; only shapes and dtypes matter
/// to the paths these tests take.
struct MoeArgs {
    x: UniquePtr<MlxArray>,
    ids: UniquePtr<MlxArray>,
    weights: UniquePtr<MlxArray>,
    w_gate: UniquePtr<MlxArray>,
    s_gate: UniquePtr<MlxArray>,
    w_up: UniquePtr<MlxArray>,
    s_up: UniquePtr<MlxArray>,
    w_down: UniquePtr<MlxArray>,
    s_down: UniquePtr<MlxArray>,
    gs_gate: UniquePtr<MlxArray>,
    gs_up: UniquePtr<MlxArray>,
    gs_down: UniquePtr<MlxArray>,
    in13: UniquePtr<MlxArray>,
    in2: UniquePtr<MlxArray>,
}

fn moe_args(t: i32, e: i32, k: i32, h: i32, i: i32) -> MoeArgs {
    let ids: Vec<i32> = (0..t * k).map(|p| p % e).collect();
    MoeArgs {
        x: zeros(&[t, h], dtype::BFLOAT16),
        ids: from_slice_i32(&ids, &[t, k]),
        weights: zeros(&[t, k], dtype::BFLOAT16),
        w_gate: zeros(&[e, i, h / 8], dtype::UINT32),
        s_gate: zeros(&[e, i, h / 16], dtype::UINT8),
        w_up: zeros(&[e, i, h / 8], dtype::UINT32),
        s_up: zeros(&[e, i, h / 16], dtype::UINT8),
        w_down: zeros(&[e, h, i / 8], dtype::UINT32),
        s_down: zeros(&[e, h, i / 16], dtype::UINT8),
        gs_gate: zeros(&[e], dtype::FLOAT32),
        gs_up: zeros(&[e], dtype::FLOAT32),
        gs_down: zeros(&[e], dtype::FLOAT32),
        in13: from_slice_f32(&[1.0], &[1]),
        in2: from_slice_f32(&[1.0], &[1]),
    }
}

fn moe_call(a: &MoeArgs, activation: i32) -> Result<UniquePtr<MlxArray>, cxx::Exception> {
    fused_moe_nvfp4(
        &a.x, &a.ids, &a.weights, &a.w_gate, &a.s_gate, &a.w_up, &a.s_up, &a.w_down, &a.s_down,
        &a.gs_gate, &a.gs_up, &a.gs_down, &a.in13, &a.in2, activation,
    )
}

/// `call` with other token rows and the same weights.
fn moe_call_rows(
    a: &MoeArgs,
    x: &MlxArray,
    ids: &MlxArray,
    weights: &MlxArray,
) -> Result<UniquePtr<MlxArray>, cxx::Exception> {
    fused_moe_nvfp4(
        x, ids, weights, &a.w_gate, &a.s_gate, &a.w_up, &a.s_up, &a.w_down, &a.s_down, &a.gs_gate,
        &a.gs_up, &a.gs_down, &a.in13, &a.in2, 0,
    )
}

#[test]
fn fused_moe_nvfp4_is_available_only_on_registered_exact_targets() {
    let cc = crate::cuda_arch::cuda_compute_capability();
    if !matches!(cc, Some((10, 0 | 3) | (11, 0) | (12, 0 | 1))) {
        assert!(
            !fused_moe_nvfp4_available(),
            "reported available on compute capability {cc:?}"
        );
    }
}

#[test]
fn fused_moe_nvfp4_errors_when_not_available() {
    if fused_moe_nvfp4_available() {
        eprintln!("skipping fused_moe_nvfp4_errors_when_not_available: the op is available here");
        return;
    }
    let a = moe_args(2, 8, 2, 256, 128);
    for activation in [0, 1] {
        assert!(
            moe_call(&a, activation).is_err(),
            "activation {activation} did not error"
        );
    }
}

fn f32_scalar(v: f32) -> UniquePtr<MlxArray> {
    from_slice_f32(&[v], &[1])
}

fn err_text(r: Result<UniquePtr<MlxArray>, cxx::Exception>) -> String {
    match r {
        Ok(_) => String::from("<no error>"),
        Err(e) => e.what().to_string(),
    }
}

#[test]
fn fused_moe_nvfp4_rejects_bad_inputs_before_device_checks() {
    if crate::cuda_arch::cuda_compute_capability().is_none() {
        eprintln!(
            "skipping fused_moe_nvfp4_rejects_bad_inputs_before_device_checks: needs a CUDA build"
        );
        return;
    }
    let (t, e, k, h, i) = (3, 8, 2, 256, 128);
    let cases: Vec<(&str, ArgMutation<'_>)> = vec![
        ("x f32", Box::new(|a| a.x = zeros(&[t, h], dtype::FLOAT32))),
        (
            "x 3-D",
            Box::new(|a| a.x = zeros(&[1, t, h], dtype::BFLOAT16)),
        ),
        (
            "ids f32",
            Box::new(|a| a.ids = zeros(&[t, k], dtype::FLOAT32)),
        ),
        (
            "ids rows",
            Box::new(|a| a.ids = zeros(&[t + 1, k], dtype::INT32)),
        ),
        (
            "weights shape",
            Box::new(|a| a.weights = zeros(&[t, k + 1], dtype::BFLOAT16)),
        ),
        (
            "weights f16",
            Box::new(|a| a.weights = zeros(&[t, k], dtype::FLOAT16)),
        ),
        (
            "w_up width",
            Box::new(|a| a.w_up = zeros(&[e, i + 16, h / 8], dtype::UINT32)),
        ),
        (
            "w_down scales",
            Box::new(|a| a.s_down = zeros(&[e, h, i / 8], dtype::UINT8)),
        ),
        (
            "w_gate dtype",
            Box::new(|a| a.w_gate = zeros(&[e, i, h / 8], dtype::INT32)),
        ),
        (
            "gs_up length",
            Box::new(|a| a.gs_up = zeros(&[e - 1], dtype::FLOAT32)),
        ),
        (
            "in2 length",
            Box::new(|a| a.in2 = zeros(&[2], dtype::FLOAT32)),
        ),
    ];
    for (name, mutate) in cases {
        let mut a = moe_args(t, e, k, h, i);
        mutate(&mut a);
        let msg = err_text(moe_call(&a, 0));
        assert!(msg.contains("invalid input"), "{name}: {msg}");
    }
    let a = moe_args(t, e, k, h, i);
    assert!(
        err_text(moe_call(&a, 2)).contains("invalid input"),
        "activation 2"
    );
    let a = moe_args(1, 1025, 1, 64, 64);
    assert!(
        err_text(moe_call(&a, 0)).contains("invalid input"),
        "E = 1025"
    );
    // Multiples of 16 that the kernels refuse must fail here, where the caller
    // can still fall back, and not when the graph is evaluated.
    for (h, i) in [(h, 24), (h, 80), (80, i)] {
        let a = moe_args(t, e, k, h, i);
        assert!(
            err_text(moe_call(&a, 0)).contains("invalid input"),
            "H = {h}, I = {i}"
        );
    }
}

/// Quantize [E, N, Kd] f32 weights to NVFP4 per expert; returns the packed
/// weights, the block scales and the dequantized f32 weights.
fn quant_experts(
    w: &MlxArray,
    e: i32,
    n: i32,
    kd: i32,
) -> (
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
) {
    let flat = reshape(w, &[e * n, kd]);
    let q = quantize_weights_with_mode(&flat, 16, 4, "nvfp4");
    let (wq, sq) = (quantized_weights_w(&q), quantized_weights_scales(&q));
    let deq = unsafe { dequantize(&wq, &sq, std::ptr::null(), 16, 4, "nvfp4") };
    (
        reshape(&wq, &[e, n, kd / 8]),
        reshape(&sq, &[e, n, kd / 16]),
        reshape(&astype(&deq, dtype::FLOAT32), &[e, n, kd]),
    )
}

struct Fixture {
    args: MoeArgs,
    want: Vec<f32>,
    t: i32,
    h: i32,
    e: i32,
    k: i32,
    i: i32,
    ids: Vec<i32>,
    wts: Vec<f32>,
}

/// T tokens routed by `route(t, k)`, E = 8, K = 2, H = 256, I = 128, GeGLU,
/// global scales 1, static input scales from the activations' amax.
fn fixture(t: i32, route: impl Fn(i32, i32) -> i32) -> Fixture {
    fixture_with(t, 8, 2, 256, 128, route)
}

/// `fixture` with the expert count, top-k, hidden and expert widths given.
fn fixture_with(
    t: i32,
    e: i32,
    k: i32,
    h: i32,
    i: i32,
    route: impl Fn(i32, i32) -> i32,
) -> Fixture {
    fixture_with_row0_gain(t, e, k, h, i, route, 1.0)
}

/// `fixture_with` whose row 0 input is multiplied by `row0_gain`. With a gain
/// other than 1 the static `in2` is calibrated on rows 1.. only, the way a
/// checkpoint's calibration can miss a prompt's first rows (#4390).
fn fixture_with_row0_gain(
    t: i32,
    e: i32,
    k: i32,
    h: i32,
    i: i32,
    route: impl Fn(i32, i32) -> i32,
    row0_gain: f32,
) -> Fixture {
    random_seed(4390);
    let normal = |shape: &[i32]| unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    let small = |a: &MlxArray| multiply(a, &f32_scalar(0.05));
    let (wg, sg, dg) = quant_experts(&small(&normal(&[e, i, h])), e, i, h);
    let (wu, su, du) = quant_experts(&small(&normal(&[e, i, h])), e, i, h);
    let (wd, sd, dd) = quant_experts(&small(&normal(&[e, h, i])), e, h, i);
    let gains: Vec<f32> = (0..t)
        .map(|r| if r == 0 { row0_gain } else { 1.0 })
        .collect();
    let x = astype(
        &multiply(&normal(&[t, h]), &from_slice_f32(&gains, &[t, 1])),
        dtype::BFLOAT16,
    );
    let xf = astype(&x, dtype::FLOAT32);
    // [E, T, I] = x [T, H] @ W[e]^T [H, I], all experts.
    let per_expert = |w: &MlxArray| matmul(&xf, &transpose_axes(w, &[0, 2, 1]));
    let hid = multiply(&gelu_approx(&per_expert(&dg)), &per_expert(&du));
    let y = matmul(&hid, &transpose_axes(&dd, &[0, 2, 1])); // [E, T, H]
    let enc = |a: &MlxArray| multiply(&max_all(&abs(a)), &f32_scalar(1.0 / (448.0 * 6.0)));
    let in2 = if row0_gain == 1.0 {
        enc(&hid)
    } else {
        enc(&slice(&hid, &[0, 1, 0], &[e, t, i]))
    };
    let in13 = enc(&xf);
    let ids: Vec<i32> = (0..t)
        .flat_map(|r| (0..k).map(move |c| (r, c)))
        .map(|(r, c)| route(r, c))
        .collect();
    let wts: Vec<f32> = (0..t * k)
        .map(|p| if p % 2 == 0 { 0.7 } else { 0.3 })
        .collect();
    eval(&y);
    let yv = crate::utils::array_to_vec_f32(&y);
    let (tu, hu) = (t as usize, h as usize);
    let mut want = vec![0.0f32; tu * hu];
    for r in 0..tu {
        for c in 0..k as usize {
            let id = ids[r * k as usize + c];
            if !(0..e).contains(&id) {
                continue;
            }
            let wt = wts[r * k as usize + c];
            let base = (id as usize * tu + r) * hu;
            for j in 0..hu {
                want[r * hu + j] += wt * yv[base + j];
            }
        }
    }
    let ones = from_slice_f32(&vec![1.0; e as usize], &[e]);
    let args = MoeArgs {
        x,
        ids: from_slice_i32(&ids, &[t, k]),
        weights: from_slice_f32(&wts, &[t, k]),
        w_gate: wg,
        s_gate: sg,
        w_up: wu,
        s_up: su,
        w_down: wd,
        s_down: sd,
        gs_gate: astype(&ones, dtype::FLOAT32),
        gs_up: astype(&ones, dtype::FLOAT32),
        gs_down: astype(&ones, dtype::FLOAT32),
        in13,
        in2,
    };
    Fixture {
        args,
        want,
        t,
        h,
        e,
        k,
        i,
        ids,
        wts,
    }
}

fn host(a: &MlxArray) -> Vec<f32> {
    let a = astype(a, dtype::FLOAT32);
    eval(&a);
    crate::utils::array_to_vec_f32(&a)
}

fn round_bf16(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits((b.wrapping_add(0x7fff + ((b >> 16) & 1))) & 0xffff_0000)
}

/// Nearest E4M3 value, ties to even, for 0 <= v <= 448.
fn round_e4m3(v: f32) -> f32 {
    if v <= 0.0 {
        return 0.0;
    }
    let step = if v < 2f32.powi(-6) {
        2f32.powi(-9)
    } else {
        2f32.powi(v.log2().floor() as i32 - 3)
    };
    ((v / step).round_ties_even() * step).min(448.0)
}

/// Nearest E2M1 value, ties to even, saturating at 6.
fn round_e2m1(v: f32) -> f32 {
    let a = v.abs();
    let q = if a >= 6.0 {
        6.0
    } else {
        let step = if a < 2.0 {
            0.5
        } else if a < 4.0 {
            1.0
        } else {
            2.0
        };
        (a / step).round_ties_even() * step
    };
    q.copysign(v)
}

/// Decode the actual packed planes produced by MLX without calling mlxcel's
/// production E2M1/E4M3 decoder or `dequantize`. The strict fused-op oracle
/// uses this path, so a shared decoder defect cannot make both sides agree.
fn decode_nvfp4_planes(w: &MlxArray, scales: &MlxArray, rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(cols % 16, 0, "NVFP4 rows require complete scale blocks");
    eval(w);
    eval(scales);
    let packed = array_to_raw_bytes(w);
    let scale_bytes = array_to_raw_bytes(scales);
    assert_eq!(packed.len(), rows * cols / 2);
    assert_eq!(scale_bytes.len(), rows * cols / 16);
    let e2m1 = |code: u8| {
        let sign = if code & 8 == 0 { 1.0 } else { -1.0 };
        let exponent = (code >> 1) & 3;
        let mantissa = code & 1;
        let magnitude = if exponent == 0 {
            f32::from(mantissa) * 0.5
        } else {
            2.0f32.powi(i32::from(exponent) - 1) * (1.0 + f32::from(mantissa) * 0.5)
        };
        sign * magnitude
    };
    let e4m3 = |code: u8| {
        let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
        let exponent = (code >> 3) & 0x0f;
        let mantissa = code & 7;
        assert!(!(exponent == 0x0f && mantissa == 7), "NaN block scale");
        let magnitude = if exponent == 0 {
            f32::from(mantissa) * 2.0f32.powi(-9)
        } else {
            2.0f32.powi(i32::from(exponent) - 7) * (1.0 + f32::from(mantissa) / 8.0)
        };
        sign * magnitude
    };
    let packed_per_row = cols / 2;
    let scales_per_row = cols / 16;
    let mut decoded = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let byte = packed[row * packed_per_row + col / 2];
            let code = (byte >> (4 * (col & 1))) & 0x0f;
            let scale = scale_bytes[row * scales_per_row + col / 16];
            decoded.push(e2m1(code) * e4m3(scale));
        }
    }
    decoded
}

/// The kernels' static-scale FP4 quantization of one row, returned as the
/// values the GEMM multiplies (`e2m1 * e4m3`, before the alpha that carries
/// the input scale).
fn quant_row(v: &[f32], input_scale: f32) -> Vec<f32> {
    let enc_s = 1.0 / input_scale;
    v.chunks(16)
        .flat_map(|g| {
            let bmax = g.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let sc = round_e4m3((bmax / 6.0 * enc_s).min(448.0));
            let enc = if sc > 0.0 { enc_s / sc } else { 0.0 };
            g.iter().map(move |x| round_e2m1(x * enc) * sc)
        })
        .collect()
}

/// G1 reference: the same quantization of the activations as the kernels
/// (static scale, E4M3 block scale, E2M1 round to nearest even), the same
/// bf16 rounding of gate, up, act(gate) * up and the output, FP32 sums.
fn strict_reference(f: &Fixture, activation: i32) -> Vec<f32> {
    let (e, k, h, i) = (f.e as usize, f.k as usize, f.h as usize, f.i as usize);
    let wg = decode_nvfp4_planes(&f.args.w_gate, &f.args.s_gate, e * i, h);
    let wu = decode_nvfp4_planes(&f.args.w_up, &f.args.s_up, e * i, h);
    let wd = decode_nvfp4_planes(&f.args.w_down, &f.args.s_down, e * h, i);
    let x = host(&f.args.x);
    let in13 = host(&f.args.in13)[0];
    let in2 = host(&f.args.in2)[0];
    let gs_gate = host(&f.args.gs_gate);
    let gs_up = host(&f.args.gs_up);
    let gs_down = host(&f.args.gs_down);
    let dot = |a: &[f32], w: &[f32]| a.iter().zip(w).fold(0.0f32, |sum, (p, q)| sum + p * q);
    let mut out = vec![0.0f32; f.t as usize * h];
    for r in 0..f.t as usize {
        let qx = quant_row(&x[r * h..(r + 1) * h], in13);
        let mut acc = vec![0.0f32; h];
        for c in 0..k {
            let id = f.ids[r * k + c];
            if !(0..f.e).contains(&id) {
                continue;
            }
            let id = id as usize;
            debug_assert!(id < e);
            let hid: Vec<f32> = (0..i)
                .map(|j| {
                    let row = (id * i + j) * h;
                    let g = round_bf16(dot(&qx, &wg[row..row + h]) * in13 * gs_gate[id]);
                    let u = round_bf16(dot(&qx, &wu[row..row + h]) * in13 * gs_up[id]);
                    let activated = if activation == 1 {
                        g / (1.0 + (-g).exp())
                    } else {
                        let inner = 0.797_884_6_f32 * (g + 0.044715 * g * g * g);
                        0.5 * g * (1.0 + inner.tanh())
                    };
                    round_bf16(activated * u)
                })
                .collect();
            let qh = quant_row(&hid, in2);
            for (j, slot) in acc.iter_mut().enumerate() {
                let row = (id * h + j) * i;
                let y = dot(&qh, &wd[row..row + i]) * in2 * gs_down[id];
                *slot += f.wts[r * k + c] * y;
            }
        }
        for (o, a) in out[r * h..(r + 1) * h].iter_mut().zip(&acc) {
            *o = round_bf16(*a);
        }
    }
    out
}

/// G1: normalized RMS against `strict_reference` at most 2e-3.
#[test]
fn fused_moe_nvfp4_matches_a_reference_that_quantizes_like_the_kernels() {
    if !fused_moe_nvfp4_available() {
        eprintln!(
            "skipping fused_moe_nvfp4_matches_a_reference_that_quantizes_like_the_kernels: op not available"
        );
        return;
    }
    let routes: [(&str, RouteFn); 2] = [
        ("uniform", |r, c| (r * 2 + c) % 8),
        ("sparse", |r, c| if c == 0 { 0 } else { 7 - (r % 2) }),
    ];
    for t in [1, 8, 64] {
        for (name, route) in routes {
            let f = fixture(t, route);
            let got = moe_run(&f.args);
            let want = strict_reference(&f, 0);
            let (num, den) = got
                .iter()
                .zip(&want)
                .fold((0.0f64, 0.0f64), |(a, b), (g, w)| {
                    (a + f64::from(g - w).powi(2), b + f64::from(*w).powi(2))
                });
            let nrms = (num / den.max(1e-30)).sqrt();
            assert!(nrms <= 2e-3, "{name} T={t}: normalized RMS {nrms}");
        }
    }
}

fn moe_run(a: &MoeArgs) -> Vec<f32> {
    moe_run_activation(a, 0)
}

fn moe_run_activation(a: &MoeArgs, activation: i32) -> Vec<f32> {
    let out =
        moe_call(a, activation).expect("the fused MoE op takes this shape where it is available");
    eval(&out);
    crate::utils::array_to_vec_f32(&astype(&out, dtype::FLOAT32))
}

#[test]
fn fused_moe_nvfp4_covers_route_boundaries_topk_and_both_activations() {
    if !fused_moe_nvfp4_available() {
        eprintln!(
            "skipping fused_moe_nvfp4_covers_route_boundaries_topk_and_both_activations: op not available"
        );
        return;
    }
    let cases: [(i32, i32, RouteFn); 4] = [
        (63, 1, |r, _| r % 3),
        (64, 1, |r, _| r % 3),
        (65, 1, |r, _| r % 3),
        // Duplicate ids within a token, uneven loads, and three empty experts.
        (8, 8, |r, c| (r + c * c) % 5),
    ];
    for (tokens, top_k, route) in cases {
        let mut f = fixture_with(tokens, 8, top_k, 256, 128, route);
        f.args.gs_gate = from_slice_f32(&[0.8, 0.9, 1.0, 1.1, 1.2, 0.7, 1.3, 0.6], &[8]);
        f.args.gs_up = from_slice_f32(&[1.3, 1.1, 0.9, 0.7, 0.5, 1.2, 0.8, 1.0], &[8]);
        f.args.gs_down = from_slice_f32(&[0.6, 0.8, 1.0, 1.2, 1.4, 0.7, 0.9, 1.1], &[8]);
        for activation in [0, 1] {
            let got = moe_run_activation(&f.args, activation);
            let want = strict_reference(&f, activation);
            let (num, den) = got
                .iter()
                .zip(&want)
                .fold((0.0f64, 0.0f64), |(a, b), (g, w)| {
                    (a + f64::from(g - w).powi(2), b + f64::from(*w).powi(2))
                });
            let nrms = (num / den.max(1e-30)).sqrt();
            assert!(
                nrms <= 2e-3,
                "tokens={tokens} top_k={top_k} activation={activation}: normalized RMS {nrms}"
            );
        }
    }
}

fn row_rel_err(got: &[f32], want: &[f32], row: usize, h: usize) -> f64 {
    let r = row * h..(row + 1) * h;
    let (num, den) = got[r.clone()]
        .iter()
        .zip(&want[r])
        .fold((0.0f64, 0.0f64), |(a, b), (g, w)| {
            (a + f64::from(g - w).powi(2), b + f64::from(*w).powi(2))
        });
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn fused_moe_nvfp4_tracks_the_reference_and_is_row_independent() {
    if !fused_moe_nvfp4_available() {
        eprintln!(
            "skipping fused_moe_nvfp4_tracks_the_reference_and_is_row_independent: op not available"
        );
        return;
    }
    // Uniform, all on one expert, and most experts empty.
    let routes: [(&str, RouteFn); 3] = [
        ("uniform", |r, c| (r * 2 + c) % 8),
        ("one expert", |_, c| if c == 0 { 3 } else { 5 }),
        ("sparse", |r, c| if c == 0 { 0 } else { 7 - (r % 2) }),
    ];
    for t in [1, 8, 64] {
        for (name, route) in routes {
            let f = fixture(t, route);
            let got = moe_run(&f.args);
            for row in 0..f.t as usize {
                let e = row_rel_err(&got, &f.want, row, f.h as usize);
                assert!(e < 0.25, "{name} T={t} row {row}: relative L2 error {e}");
                assert!(
                    got[row * f.h as usize..(row + 1) * f.h as usize]
                        .iter()
                        .all(|v| v.is_finite())
                );
            }
            assert_eq!(got, moe_run(&f.args), "{name} T={t}: two runs differ");
            if t > 1 {
                // G3: the last row alone gives the bits it gives in the batch.
                let last = f.t - 1;
                let x = slice(&f.args.x, &[last, 0], &[f.t, f.h]);
                let ids = slice(&f.args.ids, &[last, 0], &[f.t, 2]);
                let w = slice(&f.args.weights, &[last, 0], &[f.t, 2]);
                let out = moe_call_rows(&f.args, &x, &ids, &w).expect("one row runs");
                eval(&out);
                let alone = crate::utils::array_to_vec_f32(&astype(&out, dtype::FLOAT32));
                let hu = f.h as usize;
                assert_eq!(
                    alone[..],
                    got[last as usize * hu..],
                    "{name} T={t}: last row differs alone and in the batch"
                );
            }
        }
    }
}

/// Gemma 4 26B-A4B's expert shape: E = 128, K = 8, H = 2816, I = 704.
/// I is 5.5 tiles of 128, so the gate/up GEMM ends on a partial output tile
/// and the down GEMM on a partial K tile. At T = 1 only 8 of the 128 groups
/// per weight set have rows; the other groups are empty (M = 0).
#[test]
fn fused_moe_nvfp4_handles_the_gemma4_expert_shape() {
    if !fused_moe_nvfp4_available() {
        eprintln!("skipping fused_moe_nvfp4_handles_the_gemma4_expert_shape: op not available");
        return;
    }
    for t in [1, 8] {
        let f = fixture_with(t, 128, 8, 2816, 704, |r, c| (r * 8 + c * 13) % 128);
        let got = moe_run(&f.args);
        for row in 0..f.t as usize {
            let e = row_rel_err(&got, &f.want, row, f.h as usize);
            assert!(e < 0.25, "T={t} row {row}: relative L2 error {e}");
            assert!(
                got[row * f.h as usize..(row + 1) * f.h as usize]
                    .iter()
                    .all(|v| v.is_finite()),
                "T={t} row {row}: NaN or Inf"
            );
        }
        assert_eq!(got, moe_run(&f.args), "T={t}: two runs differ");
    }
}

/// The route map sorts pairs in blocks of 256. A batch of 1,200 pairs, with
/// skewed routing and dropped pairs in several blocks, must give each token
/// exactly what a batch small enough for one block gives it.
#[test]
fn fused_moe_nvfp4_routes_a_batch_of_several_blocks_like_small_batches() {
    if !fused_moe_nvfp4_available() {
        eprintln!(
            "skipping fused_moe_nvfp4_routes_a_batch_of_several_blocks_like_small_batches: op not available"
        );
        return;
    }
    let (t, step) = (600, 100);
    let f = fixture(t, |r, c| match (r % 97, c) {
        (0, 1) => 8,
        (_, 0) => (r * r) % 3,
        _ => 3 + (r / 7) % 5,
    });
    let whole = moe_run(&f.args);
    for lo in (0..t).step_by(step as usize) {
        let hi = lo + step;
        let rows = |a: &MlxArray, w: i32| slice(a, &[lo, 0], &[hi, w]);
        let part = moe_call_rows(
            &f.args,
            &rows(&f.args.x, f.h),
            &rows(&f.args.ids, f.k),
            &rows(&f.args.weights, f.k),
        )
        .expect("runs");
        let at = |r: i32| (r * f.h) as usize;
        assert!(
            host(&part) == whole[at(lo)..at(hi)],
            "tokens {lo}..{hi} differ from the whole batch"
        );
    }
}

#[test]
fn fused_moe_nvfp4_drops_pairs_with_an_out_of_range_expert() {
    if !fused_moe_nvfp4_available() {
        eprintln!(
            "skipping fused_moe_nvfp4_drops_pairs_with_an_out_of_range_expert: op not available"
        );
        return;
    }
    // Row 0's second pair goes to expert 8 of 8 (and, as uint32, 2^32 - 1);
    // the result must equal routing it to a real expert with weight 0.
    let f = fixture(4, |r, c| (r + c) % 8);
    let mut ids: Vec<i32> = vec![0, 8, 1, 2, 2, 3, 3, 4];
    let ids_bad = from_slice_i32(&ids, &[4, 2]);
    ids[1] = 1;
    let ids_ok = from_slice_i32(&ids, &[4, 2]);
    let zero_w = from_slice_f32(&[0.7, 0.0, 0.7, 0.3, 0.7, 0.3, 0.7, 0.3], &[4, 2]);
    let bad_w = from_slice_f32(&[0.7, 0.3, 0.7, 0.3, 0.7, 0.3, 0.7, 0.3], &[4, 2]);
    let get = |ids: &MlxArray, w: &MlxArray| {
        let out = moe_call_rows(&f.args, &f.args.x, ids, w).expect("runs");
        eval(&out);
        crate::utils::array_to_vec_f32(&astype(&out, dtype::FLOAT32))
    };
    let want = get(&ids_ok, &zero_w);
    assert_eq!(get(&ids_bad, &bad_w), want, "id 8 was not dropped");
    let neg = from_slice_i32(&[0, -1, 1, 2, 2, 3, 3, 4], &[4, 2]);
    assert_eq!(
        get(&astype(&neg, dtype::UINT32), &bad_w),
        want,
        "id 2^32 - 1 was not dropped"
    );
}

/// Edits one field of a valid argument set to make it invalid.
type ArgMutation<'a> = Box<dyn Fn(&mut MoeArgs) + 'a>;

/// Maps (token, slot) to an expert id.
/// #4390: a row whose down-projection input is about 10x past the range the
/// static `in2` was calibrated on (Gemma 4's BOS-side prompt rows) stays
/// within the usual FP4 error once the caller multiplies `in2` by
/// Gemma 4's model-local 32x down-scale headroom; with the calibrated scale as is
/// its block scales clamp at 448 and the row saturates.
#[test]
fn fused_moe_nvfp4_keeps_an_out_of_range_row_with_the_down_scale_headroom() {
    if !fused_moe_nvfp4_available() {
        eprintln!(
            "skipping fused_moe_nvfp4_keeps_an_out_of_range_row_with_the_down_scale_headroom: op not available"
        );
        return;
    }
    for (name, route) in [
        ("uniform", (|r, c| (r * 2 + c) % 8) as RouteFn),
        ("one expert", |_, c| if c == 0 { 3 } else { 5 }),
    ] {
        let mut f = fixture_with_row0_gain(8, 8, 2, 256, 128, route, 3.5);
        f.args.in2 = multiply(&f.args.in2, &f32_scalar(32.0));
        let got = moe_run(&f.args);
        let errs: Vec<f64> = (0..f.t as usize)
            .map(|row| row_rel_err(&got, &f.want, row, f.h as usize))
            .collect();
        eprintln!("{name}: row relative L2 errors {errs:.3?}");
        for (row, e) in errs.iter().enumerate() {
            assert!(
                *e < 0.25,
                "{name} row {row}: relative L2 error {e} (row 0 is the out-of-range row)"
            );
        }
    }
}

type RouteFn = fn(i32, i32) -> i32;
