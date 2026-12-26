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

//! A test-only f32 evaluator for the elementwise StableHLO subset the
//! [`Builder`](super::builder::Builder) emits (issue #4198).
//!
//! It runs a builder body on host values so a shared helper (the sink
//! softmax, the clamped SwiGLU) can be checked against hand-computed numbers
//! without an IREE runtime. Values are evaluated on demand from the result
//! they feed, so ops outside the subset (the RoPE tables a `Consts` emits)
//! are never parsed unless a checked value depends on them.
//!
//! Integer and boolean values (Llama 4's position masks and query scale,
//! issue #4201) are held as f32 too: `i32` values are exact below 2^24, an
//! `i32` divide truncates, and a predicate is 1.0 or 0.0. A `convert` keeps the
//! f32 value, so an f16 or bf16 graph is evaluated without its rounding.
//! A `ui32` value (an MLX packed weight word, issue #4250) uses all 32 bits, so
//! it is held as its bit pattern ([`Tensor::from_u32`]) until a `convert` reads
//! it as a number.
//!
//! The contraction, slicing and cache-update ops (issue #4251) cover a whole
//! dense decode graph: bind its arguments, and its KV cache globals with
//! [`Eval::bind_global`], and read the logits.

use std::collections::HashMap;

/// A row-major f32 tensor.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub(crate) fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "{shape:?}");
        Self { shape, data }
    }

    /// A `ui32` tensor, each word held as its bit pattern.
    pub(crate) fn from_u32(shape: Vec<usize>, words: &[u32]) -> Self {
        Self::new(shape, words.iter().map(|&w| f32::from_bits(w)).collect())
    }
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn unravel(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut idx = vec![0; shape.len()];
    for i in (0..shape.len()).rev() {
        idx[i] = flat % shape[i];
        flat /= shape[i];
    }
    idx
}

/// The shape of the last `tensor<...>` type on a line (the result type).
fn result_shape(line: &str) -> Vec<usize> {
    let start = line.rfind("tensor<").expect("a result type") + "tensor<".len();
    let inner = &line[start..line[start..].find('>').unwrap() + start];
    let parts: Vec<&str> = inner.split('x').collect();
    parts[..parts.len() - 1]
        .iter()
        .map(|d| d.parse().expect("a static dim"))
        .collect()
}

/// The element type of the last `tensor<...>` type on a line.
fn result_elt(line: &str) -> String {
    let start = line.rfind("tensor<").expect("a result type") + "tensor<".len();
    let inner = &line[start..line[start..].find('>').unwrap() + start];
    inner.rsplit('x').next().unwrap().to_string()
}

/// The `%name` operands after the op name, in order.
fn operands(rest: &str) -> Vec<String> {
    rest.split([',', ' ', '(', ')'])
        .filter(|t| t.starts_with('%'))
        .map(str::to_string)
        .collect()
}

fn list(after: &str) -> Vec<usize> {
    let open = after.find('[').unwrap() + 1;
    let close = after[open..].find(']').unwrap() + open;
    after[open..close]
        .split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| t.trim().parse().unwrap())
        .collect()
}

/// The integer list after `key` (`contracting_dims = [1] x [2]` has two).
fn lists(rest: &str, key: &str) -> [Vec<usize>; 2] {
    let Some((_, after)) = rest.split_once(key) else {
        return [vec![], vec![]];
    };
    let (lhs, rhs) = after.split_once(" x ").expect("two dimension lists");
    [list(lhs), list(rhs)]
}

/// The row-major data of a `dense<"0x...">` f32 blob.
fn blob(hex: &str) -> Vec<f32> {
    let bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("a hex byte"))
        .collect();
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// `lhs` times `rhs` over `batch` and `contract`, with `dot_general`'s result
/// order: the batch axes, then the free axes of `lhs`, then those of `rhs`.
fn dot_general(
    lhs: &Tensor,
    rhs: &Tensor,
    batch: &[Vec<usize>; 2],
    contract: &[Vec<usize>; 2],
    shape: Vec<usize>,
) -> Tensor {
    let free = |t: &Tensor, side: usize| -> Vec<usize> {
        (0..t.shape.len())
            .filter(|d| !batch[side].contains(d) && !contract[side].contains(d))
            .collect()
    };
    let (lhs_free, rhs_free) = (free(lhs, 0), free(rhs, 1));
    let (ls, rs) = (strides(&lhs.shape), strides(&rhs.shape));
    let dims = |t: &Tensor, axes: &[usize]| axes.iter().map(|&a| t.shape[a]).collect::<Vec<_>>();
    for axes in [batch, contract] {
        assert_eq!(dims(lhs, &axes[0]), dims(rhs, &axes[1]), "paired axes");
    }
    let expected = [
        dims(lhs, &batch[0]),
        dims(lhs, &lhs_free),
        dims(rhs, &rhs_free),
    ]
    .concat();
    assert_eq!(shape, expected, "the result shape of a dot_general");
    let summed = dims(lhs, &contract[0]);
    let offset = |idx: &[usize], axes: &[usize], strides: &[usize]| -> usize {
        idx.iter().zip(axes).map(|(i, &a)| i * strides[a]).sum()
    };
    let (nb, nl) = (batch[0].len(), lhs_free.len());
    let data = (0..shape.iter().product())
        .map(|flat| {
            let idx = unravel(flat, &shape);
            let l = offset(&idx[..nb], &batch[0], &ls) + offset(&idx[nb..nb + nl], &lhs_free, &ls);
            let r = offset(&idx[..nb], &batch[1], &rs) + offset(&idx[nb + nl..], &rhs_free, &rs);
            (0..summed.iter().product())
                .map(|k| {
                    let k = unravel(k, &summed);
                    lhs.data[l + offset(&k, &contract[0], &ls)]
                        * rhs.data[r + offset(&k, &contract[1], &rs)]
                })
                .sum()
        })
        .collect();
    Tensor::new(shape, data)
}

/// Evaluates values of one builder body.
pub(crate) struct Eval {
    defs: HashMap<String, String>,
    values: HashMap<String, Tensor>,
}

impl Eval {
    /// Index the body's `%r = ...` definitions and bind the `%argN` inputs.
    pub(crate) fn new(body: &str, args: Vec<Tensor>) -> Self {
        let defs = body
            .lines()
            .filter_map(|l| {
                let l = l.trim();
                let (name, rhs) = l.split_once(" = ")?;
                name.starts_with('%')
                    .then(|| (name.to_string(), rhs.to_string()))
            })
            .collect();
        let values = args
            .into_iter()
            .enumerate()
            .map(|(i, t)| (format!("%arg{i}"), t))
            .collect();
        Self { defs, values }
    }

    /// Bind the value the body loads from the module global `global`.
    pub(crate) fn bind_global(&mut self, global: &str, value: Tensor) {
        let load = format!("util.global.load @{global} ");
        let name = self
            .defs
            .iter()
            .find(|(_, rhs)| rhs.starts_with(&load))
            .unwrap_or_else(|| panic!("no load of @{global}"))
            .0
            .clone();
        self.values.insert(name, value);
    }

    /// The scalar index operands of a dynamic slice, clamped so that `size`
    /// stays inside `shape`, as StableHLO does.
    fn starts(&mut self, indices: &[String], shape: &[usize], size: &[usize]) -> Vec<usize> {
        assert_eq!(indices.len(), shape.len(), "one start per axis");
        indices
            .iter()
            .zip(shape.iter().zip(size))
            .map(|(name, (&dim, &size))| (self.get(name).data[0].max(0.0) as usize).min(dim - size))
            .collect()
    }

    /// The value of `name`, evaluating what it depends on.
    pub(crate) fn get(&mut self, name: &str) -> Tensor {
        if let Some(t) = self.values.get(name) {
            return t.clone();
        }
        let rhs = self
            .defs
            .get(name)
            .unwrap_or_else(|| panic!("no definition of {name}"))
            .clone();
        let t = self.eval(&rhs);
        self.values.insert(name.to_string(), t.clone());
        t
    }

    fn eval(&mut self, rhs: &str) -> Tensor {
        // A bare scalar argument lifted to a rank-0 tensor.
        if let Some(rest) = rhs.strip_prefix("tensor.from_elements ") {
            return self.get(&operands(rest)[0]);
        }
        let op = rhs
            .strip_prefix("stablehlo.")
            .or_else(|| rhs.strip_prefix("\"stablehlo."))
            .unwrap_or_else(|| panic!("unsupported op {rhs}"));
        let (head, rest) = op.split_once([' ', '(']).unwrap_or((op, ""));
        let head = head.trim_end_matches('"');
        let shape = result_shape(rhs);
        let elt = result_elt(rhs);
        match head {
            "constant" if elt == "ui32" => {
                let text = rest
                    .split_once("dense<")
                    .and_then(|(_, r)| r.split_once('>'))
                    .map(|(v, _)| v.trim_matches(['[', ']']))
                    .expect("a ui32 constant");
                let words: Vec<u32> = text.split(", ").map(|v| v.parse().unwrap()).collect();
                let n = shape.iter().product();
                let words = if words.len() == 1 {
                    vec![words[0]; n]
                } else {
                    words
                };
                Tensor::from_u32(shape, &words)
            }
            "shift_right_logical" | "and" | "or" if elt == "ui32" => {
                let ops = operands(rest);
                let (a, b) = (self.get(&ops[0]), self.get(&ops[1]));
                let words: Vec<u32> = a
                    .data
                    .iter()
                    .zip(&b.data)
                    .map(|(x, y)| (x.to_bits(), y.to_bits()))
                    .map(|(x, y)| match head {
                        "and" => x & y,
                        "or" => x | y,
                        _ => x.checked_shr(y).unwrap_or(0),
                    })
                    .collect();
                Tensor::from_u32(shape, &words)
            }
            "and" | "or" => {
                let ops = operands(rest);
                let (a, b) = (self.get(&ops[0]), self.get(&ops[1]));
                let f: fn(f32, f32) -> f32 = if head == "and" { f32::min } else { f32::max };
                let data = a.data.iter().zip(&b.data).map(|(&x, &y)| f(x, y)).collect();
                Tensor::new(shape, data)
            }
            "convert" if rest.contains("ui32>) ->") => {
                let x = self.get(&operands(rest)[0]);
                Tensor::new(shape, x.data.iter().map(|v| v.to_bits() as f32).collect())
            }
            "constant" if elt == "i32" => {
                let v: i32 = rest
                    .split_once("dense<")
                    .and_then(|(_, r)| r.split_once('>'))
                    .map(|(v, _)| v.trim().parse().expect("an i32 constant"))
                    .expect("a scalar constant");
                Tensor::new(shape, vec![v as f32])
            }
            "iota" => {
                assert_eq!(shape.len(), 1, "1-D iota only: {rhs}");
                Tensor::new(shape.clone(), (0..shape[0]).map(|i| i as f32).collect())
            }
            "convert" => {
                let x = self.get(&operands(rest)[0]);
                Tensor::new(shape, x.data)
            }
            "log_plus_one" => {
                let x = self.get(&operands(rest)[0]);
                Tensor::new(shape, x.data.into_iter().map(f32::ln_1p).collect())
            }
            "compare" => {
                let ops = operands(rest);
                let (a, b) = (self.get(&ops[0]), self.get(&ops[1]));
                let dir = rest.trim_start().split(',').next().unwrap().trim();
                let f: fn(f32, f32) -> bool = match dir {
                    "LT" => |a, b| a < b,
                    "LE" => |a, b| a <= b,
                    "GT" => |a, b| a > b,
                    "GE" => |a, b| a >= b,
                    "EQ" => |a, b| a == b,
                    "NE" => |a, b| a != b,
                    other => panic!("unsupported comparison {other}"),
                };
                let data = a
                    .data
                    .iter()
                    .zip(&b.data)
                    .map(|(&x, &y)| if f(x, y) { 1.0 } else { 0.0 })
                    .collect();
                Tensor::new(shape, data)
            }
            "select" => {
                let ops = operands(rest);
                let (p, a, b) = (self.get(&ops[0]), self.get(&ops[1]), self.get(&ops[2]));
                let data = p
                    .data
                    .iter()
                    .zip(a.data.iter().zip(&b.data))
                    .map(|(&p, (&x, &y))| if p != 0.0 { x } else { y })
                    .collect();
                Tensor::new(shape, data)
            }
            "constant" => {
                let hex = rest
                    .split_once("dense<")
                    .and_then(|(_, r)| r.split_once('>'))
                    .map(|(h, _)| h)
                    .expect("a scalar constant");
                if let Some(hex) = hex.strip_prefix("\"0x") {
                    return Tensor::new(shape, blob(hex.trim_end_matches('"')));
                }
                let bits = u32::from_str_radix(hex.trim_start_matches("0x"), 16)
                    .unwrap_or_else(|_| panic!("scalar f32 constant only: {rhs}"));
                Tensor::new(shape, vec![f32::from_bits(bits)])
            }
            "broadcast_in_dim" => {
                let x = self.get(&operands(rest)[0]);
                let dims = list(rest.split_once("dims =").unwrap().1);
                let xs = strides(&x.shape);
                let n = shape.iter().product();
                let data = (0..n)
                    .map(|flat| {
                        let idx = unravel(flat, &shape);
                        let src: usize = dims
                            .iter()
                            .enumerate()
                            .map(|(i, &d)| if x.shape[i] == 1 { 0 } else { idx[d] * xs[i] })
                            .sum();
                        x.data[src]
                    })
                    .collect();
                Tensor::new(shape, data)
            }
            "reshape" => {
                let x = self.get(&operands(rest)[0]);
                Tensor::new(shape, x.data)
            }
            "reduce" => {
                let ops = operands(rest);
                let (x, init) = (self.get(&ops[0]), self.get(&ops[1]));
                let applies = rest.split_once("applies stablehlo.").unwrap().1;
                let dim = list(applies)[0];
                let n: usize = shape.iter().product();
                let mut out = vec![init.data[0]; n.max(1)];
                for flat in 0..x.data.len() {
                    let mut idx = unravel(flat, &x.shape);
                    idx.remove(dim);
                    let dst: usize = idx.iter().zip(strides(&shape)).map(|(i, s)| i * s).sum();
                    let v = x.data[flat];
                    out[dst] = if applies.starts_with("maximum") {
                        out[dst].max(v)
                    } else if applies.starts_with("add") {
                        out[dst] + v
                    } else {
                        panic!("unsupported reduction {applies}")
                    };
                }
                Tensor::new(shape, out)
            }
            "negate" | "exponential" | "tanh" | "rsqrt" | "cosine" | "sine" => {
                let x = self.get(&operands(rest)[0]);
                let f: fn(f32) -> f32 = match head {
                    "negate" => |v| -v,
                    "tanh" => f32::tanh,
                    "cosine" => f32::cos,
                    "sine" => f32::sin,
                    "rsqrt" => |v| v.sqrt().recip(),
                    _ => f32::exp,
                };
                Tensor::new(shape, x.data.into_iter().map(f).collect())
            }
            "add" | "subtract" | "multiply" | "divide" | "maximum" | "minimum" => {
                let ops = operands(rest);
                let (a, b) = (self.get(&ops[0]), self.get(&ops[1]));
                assert_eq!(a.shape, b.shape, "{rhs}");
                let f: fn(f32, f32) -> f32 = match head {
                    "add" => |a, b| a + b,
                    "subtract" => |a, b| a - b,
                    "multiply" => |a, b| a * b,
                    "divide" if elt == "i32" => |a, b| (a / b).trunc(),
                    "divide" => |a, b| a / b,
                    "maximum" => f32::max,
                    _ => f32::min,
                };
                let data = a.data.iter().zip(&b.data).map(|(&x, &y)| f(x, y)).collect();
                Tensor::new(shape, data)
            }
            "transpose" => {
                let x = self.get(&operands(rest)[0]);
                let dims = list(rest.split_once("dims =").unwrap().1);
                let xs = strides(&x.shape);
                let data = (0..x.data.len())
                    .map(|flat| {
                        let idx = unravel(flat, &shape);
                        x.data[idx
                            .iter()
                            .zip(&dims)
                            .map(|(i, &d)| i * xs[d])
                            .sum::<usize>()]
                    })
                    .collect();
                Tensor::new(shape, data)
            }
            "dot_general" => {
                let ops = operands(rest);
                let (l, r) = (self.get(&ops[0]), self.get(&ops[1]));
                let batch = lists(rest, "batching_dims = ");
                dot_general(&l, &r, &batch, &lists(rest, "contracting_dims = "), shape)
            }
            "slice" | "dynamic_slice" => {
                let ops = operands(rest);
                let x = self.get(&ops[0]);
                let starts = if head == "slice" {
                    let open = rest.find('[').unwrap() + 1;
                    let close = rest.find(']').unwrap();
                    rest[open..close]
                        .split(',')
                        .map(|range| {
                            let bounds: Vec<&str> = range.trim().split(':').collect();
                            assert_eq!(bounds.len(), 2, "unit strides only: {rhs}");
                            bounds[0].parse().unwrap()
                        })
                        .collect()
                } else {
                    self.starts(&ops[1..], &x.shape, &shape)
                };
                let xs = strides(&x.shape);
                let data = (0..shape.iter().product())
                    .map(|flat| {
                        let idx = unravel(flat, &shape);
                        let at = idx.iter().zip(&starts).zip(&xs);
                        x.data[at.map(|((i, s), stride)| (i + s) * stride).sum::<usize>()]
                    })
                    .collect();
                Tensor::new(shape, data)
            }
            "dynamic_update_slice" => {
                let ops = operands(rest);
                let (mut x, update) = (self.get(&ops[0]), self.get(&ops[1]));
                let starts = self.starts(&ops[2..], &x.shape, &update.shape);
                let xs = strides(&x.shape);
                for (flat, &v) in update.data.iter().enumerate() {
                    let idx = unravel(flat, &update.shape);
                    let at = idx.iter().zip(&starts).zip(&xs);
                    x.data[at.map(|((i, s), stride)| (i + s) * stride).sum::<usize>()] = v;
                }
                x
            }
            "concatenate" => {
                let ops = operands(rest);
                assert_eq!(ops.len(), 2, "two operands only: {rhs}");
                let (a, b) = (self.get(&ops[0]), self.get(&ops[1]));
                let dim: usize = rest
                    .split_once("dim = ")
                    .and_then(|(_, r)| r.split_once(' '))
                    .map(|(d, _)| d.parse().unwrap())
                    .expect("a concatenation axis");
                let (sa, sb) = (strides(&a.shape), strides(&b.shape));
                let data = (0..shape.iter().product())
                    .map(|flat| {
                        let mut idx = unravel(flat, &shape);
                        let (t, s) = if idx[dim] < a.shape[dim] {
                            (&a, &sa)
                        } else {
                            idx[dim] -= a.shape[dim];
                            (&b, &sb)
                        };
                        t.data[idx.iter().zip(s).map(|(i, s)| i * s).sum::<usize>()]
                    })
                    .collect();
                Tensor::new(shape, data)
            }
            // The builder's row gather: rows of a matrix by an `[N, 1]` index.
            "gather" => {
                assert!(rest.contains("offset_dims = [1], collapsed_slice_dims = [0]"));
                let ops = operands(rest);
                let (x, rows) = (self.get(&ops[0]), self.get(&ops[1]));
                let width = x.shape[1];
                let data = rows
                    .data
                    .iter()
                    .flat_map(|&row| &x.data[row as usize * width..][..width])
                    .copied()
                    .collect();
                Tensor::new(shape, data)
            }
            other => panic!("unsupported op {other}: {rhs}"),
        }
    }
}
