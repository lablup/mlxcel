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

//! The chunked prefill against the one-pass graph (issue #4417).
//!
//! Each equivalence test evaluates both modules on the same random weights and
//! drives the chunked one as the C shim does: `ceil(len / C)` calls, only the
//! real rows written back, and one head call. The shim clears a reused cache;
//! here it starts with large stale rows, to show that the mask hides them. The
//! capacity is not a multiple of the chunk, so the last
//! chunk also runs past it.

use super::config::{Config, MropeConfig, MropeLayout, NormStyle, QkNorm};
use super::hlo_eval_tests::{Eval, Tensor};
use super::prefill_plan::{
    DEFAULT_PREFILL_CHUNK, OnePassReason, PrefillEntry, PrefillPlan, past_rows,
    refuse_attention_past_chunk, set_prefill_chunk_for_thread,
};
use super::{
    Precision, ProjectionLayout, emit_prefill_embeddings_deepstack_with,
    emit_prefill_embeddings_with, emit_prefill_with,
};

const CAPACITY: usize = 14;
const CHUNK: usize = 4;
/// One token, both sides of a chunk edge, one past two chunks, full capacity.
const LENGTHS: [usize; 7] = [1, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK, 9, CAPACITY];
/// The largest accepted difference, relative to the largest value compared.
/// The two graphs add the same f32 terms in a different order.
const TOLERANCE: f32 = 2e-5;
const MASKED: f32 = -1e30;

/// Emit on `chunk` tokens per chunk and restore the default, also on a panic.
fn with_chunk<T>(chunk: usize, run: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            set_prefill_chunk_for_thread(None);
        }
    }
    let _reset = Reset;
    set_prefill_chunk_for_thread(Some(chunk));
    run()
}

fn parse(json: &str) -> Config {
    Config::from_json_str(json)
        .unwrap_or_else(|error| panic!("parses: {error}"))
        .with_context_capacity(CAPACITY)
        .unwrap()
}

fn dense() -> Config {
    Config {
        context_capacity: CAPACITY,
        hidden: 8,
        inter: 6,
        n_layers: 2,
        n_q: 4,
        n_kv: 2,
        head_dim: 4,
        vocab: 10,
        ..Config::llama_3_2_1b()
    }
}

/// Gemma 3 shaped: a sliding window shorter than a chunk plus the past, two
/// RoPE tables, q/k norms, and every layer norm.
fn sliding(window: usize) -> Config {
    Config {
        sliding_window: Some(window),
        sliding_pattern: 2,
        rope_local_base: Some(1e4),
        embed_scale: true,
        norm_one_plus: true,
        mlp_geglu: true,
        norm_style: NormStyle::GemmaFf,
        qk_norm: Some(QkNorm {
            per_head: true,
            one_plus: true,
            weightless: false,
            rope_layers_only: false,
        }),
        ..dense()
    }
}

fn mrope() -> Config {
    Config {
        hidden: 24,
        n_q: 2,
        n_kv: 1,
        head_dim: 12,
        mrope: Some(MropeConfig {
            sections: [2, 2, 2],
            layout: MropeLayout::Chunked,
        }),
        ..dense()
    }
}

/// The families whose masks, positions or cache reads differ in a chunk.
fn families() -> Vec<(&'static str, Config)> {
    let mut out = vec![
        ("dense", dense()),
        ("sliding window of 3", sliding(3)),
        ("sliding window of 6", sliding(6)),
        ("m-rope", mrope()),
        (
            "llama 4 chunked attention",
            parse(include_str!("../../assets/llama4-tiny/config.json")),
        ),
        (
            "gemma 4 kv sharing and per-layer inputs",
            parse(include_str!("../../assets/gemma4-e2b-tiny/config.json")),
        ),
    ];
    // Global and sliding layers with their own KV head counts, as on 31B, and
    // the sink logits of gpt-oss. Without their experts: the evaluator has no
    // `top_k`, and an expert reads one row at a time.
    for (name, json) in [
        (
            "gemma 4",
            include_str!("../../assets/gemma4-moe-tiny/config.json"),
        ),
        (
            "gpt-oss sinks",
            include_str!("../../assets/gpt-oss-tiny/config.json"),
        ),
    ] {
        out.push((
            name,
            Config {
                moe: None,
                ..parse(json)
            },
        ));
    }
    let untied = Config {
        projection_layout: ProjectionLayout::InOut,
        tie_word_embeddings: false,
        ..dense()
    };
    out.push(("dense, untied, in-out", untied));
    out
}

/// A xorshift stream of values in `[-1, 1)`.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    fn tensor(&mut self, shape: Vec<usize>) -> Tensor {
        let data = (0..shape.iter().product()).map(|_| self.next()).collect();
        Tensor::new(shape, data)
    }
}

/// The text of one public function of a module, `None` when it has none.
fn function<'a>(mlir: &'a str, name: &str) -> Option<&'a str> {
    let text = mlir.split_once(&format!("func.func public @{name}("))?.1;
    Some(text.split("func.func public").next().unwrap())
}

/// The `(shape, loc)` of every argument of a function.
fn arguments(function: &str) -> Vec<(Vec<usize>, String)> {
    let sig = function.split_once(") -> ").expect("a result type").0;
    sig.split("%arg")
        .skip(1)
        .map(|arg| {
            let between = |open: &str, close: &str| {
                let rest = arg.split_once(open).unwrap().1;
                rest.split_once(close).unwrap().0
            };
            let dims: Vec<&str> = between("tensor<", ">").split('x').collect();
            let shape = dims[..dims.len() - 1].iter().map(|d| d.parse().unwrap());
            (shape.collect(), between("loc(\"", "\")").to_string())
        })
        .collect()
}

/// Evaluate one function: its weights are the same random stream in every
/// module, and `input` supplies every other argument by name.
fn run(mlir: &str, name: &str, input: impl Fn(&str, Vec<usize>) -> Tensor) -> Vec<Tensor> {
    let text = function(mlir, name).unwrap_or_else(|| panic!("no @{name}"));
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let args = arguments(text)
        .into_iter()
        .map(|(shape, loc)| {
            if loc.starts_with("params") {
                random.tensor(shape)
            } else {
                input(&loc, shape)
            }
        })
        .collect();
    let mut eval = Eval::new(text, args);
    let result = text.split_once("\n    return ").unwrap().1;
    let names = result.split_once(" : ").unwrap().0;
    names.split(", ").map(|name| eval.get(name)).collect()
}

/// One padded prompt.
struct Prompt {
    len: usize,
    tokens: Vec<f32>,
    /// `Some` drives the embeddings entries.
    embeddings: Option<Tensor>,
    /// `[S, S]`, read by the embeddings entries.
    bias: Vec<f32>,
    /// `axes` rows of `S`.
    positions: Vec<f32>,
}

impl Prompt {
    fn new(c: &Config, len: usize) -> Self {
        let s = c.context_capacity;
        let tokens = (0..s)
            .map(|i| if i < len { (i * 7 + 3) % c.vocab } else { 0 } as f32)
            .collect();
        let bias = (0..s * s)
            .map(|cell| if cell % s <= cell / s { 0.0 } else { MASKED })
            .collect();
        let axes = if c.uses_mrope() { 3 } else { 1 };
        // The M-RoPE axes disagree, as they do inside an image.
        let positions = (0..axes * s)
            .map(|i| ((i % s) / (1 + i / s)) as f32)
            .collect();
        Self {
            len,
            tokens,
            embeddings: None,
            bias,
            positions,
        }
    }

    fn with_embeddings(mut self, c: &Config) -> Self {
        let shape = vec![c.context_capacity, c.hidden];
        self.embeddings = Some(Random(7).tensor(shape));
        self
    }
}

/// The logits and the `[L, S, h, d]` K/V of a prompt.
struct Prefilled {
    logits: Vec<f32>,
    kv: [Tensor; 2],
}

fn one_pass(c: &Config, prompt: &Prompt) -> Prefilled {
    let mlir = with_chunk(CAPACITY, || match prompt.embeddings {
        Some(_) => emit_prefill_embeddings_with(c, false, Precision::F32).unwrap(),
        None => emit_prefill_with(c, false, Precision::F32),
    });
    assert!(function(&mlir, "head").is_none(), "a one-pass module");
    let mut out = run(&mlir, "main", |loc, shape| match loc {
        "tokens" => Tensor::new(shape, prompt.tokens.clone()),
        "embeddings" => prompt.embeddings.clone().unwrap(),
        "positions" => Tensor::new(shape, prompt.positions.clone()),
        "real_len" => Tensor::new(shape, vec![prompt.len as f32]),
        "attention_bias" => Tensor::new(shape, prompt.bias.clone()),
        other => panic!("unexpected argument {other}"),
    })
    .into_iter();
    let mut next = || out.next().expect("logits, K and V");
    Prefilled {
        logits: next().data,
        kv: [next(), next()],
    }
}

fn chunked(c: &Config, prompt: &Prompt) -> Prefilled {
    let s = c.context_capacity;
    let (tokens_mlir, mlir) = with_chunk(CHUNK, || {
        let tokens = emit_prefill_with(c, false, Precision::F32);
        let main = match prompt.embeddings {
            Some(_) => emit_prefill_embeddings_with(c, false, Precision::F32).unwrap(),
            None => tokens.clone(),
        };
        (tokens, main)
    });
    let cache = vec![c.attn_layer_count(), s, c.cache_heads(), c.cache_dim()];
    let row = c.cache_heads() * c.cache_dim();
    // Large rows of an earlier prompt: a read of one shows at once.
    let mut stale = Random(99);
    let mut kv = [(); 2].map(|()| {
        let mut t = stale.tensor(cache.clone());
        t.data.iter_mut().for_each(|v| *v *= 50.0);
        t
    });
    let past = past_rows(s, CHUNK);
    let mut hidden = None;
    for start in (0..prompt.len).step_by(CHUNK) {
        let rows = CHUNK.min(prompt.len - start);
        let pick = |from: &[f32], i: usize, fill: f32| from.get(start + i).copied().unwrap_or(fill);
        let out = run(&mlir, "main", |loc, shape| {
            let data = match loc {
                "tokens" => (0..CHUNK).map(|i| pick(&prompt.tokens, i, 0.0)).collect(),
                "embeddings" => {
                    let from = &prompt.embeddings.as_ref().unwrap().data;
                    (0..CHUNK * c.hidden)
                        .map(|i| from.get(start * c.hidden + i).copied().unwrap_or(0.0))
                        .collect()
                }
                "positions" => prompt
                    .positions
                    .chunks(s)
                    .flat_map(|axis| (0..CHUNK).map(move |i| pick(axis, i, axis[s - 1])))
                    .collect(),
                "start" => vec![start as f32],
                "last_index" => vec![(rows - 1) as f32],
                "kcache" => kv[0].data.clone(),
                "vcache" => kv[1].data.clone(),
                "attention_bias" => (0..CHUNK * (past + CHUNK))
                    .map(|cell| {
                        let (i, key) = (cell / (past + CHUNK), cell % (past + CHUNK));
                        let query = start + i;
                        let key = match key.checked_sub(past) {
                            Some(own) => start + own,
                            None if key < start => key,
                            None => return MASKED,
                        };
                        match (query < s, key < s) {
                            (true, true) => prompt.bias[query * s + key],
                            _ if query == key => 0.0,
                            _ => MASKED,
                        }
                    })
                    .collect(),
                other => panic!("unexpected argument {other}"),
            };
            Tensor::new(shape, data)
        });
        let [last, k, v] = <[Tensor; 3]>::try_from(out).unwrap();
        for (cache, new) in kv.iter_mut().zip([k, v]) {
            assert_eq!(new.shape[1], CHUNK, "a chunk returns only its rows");
            for layer in 0..new.shape[0] {
                let to = (layer * s + start) * row;
                let from = layer * CHUNK * row;
                cache.data[to..][..rows * row].copy_from_slice(&new.data[from..][..rows * row]);
            }
        }
        hidden = Some(last);
    }
    let hidden = hidden.expect("at least one chunk");
    let mut out = run(&tokens_mlir, "head", |loc, _| {
        assert_eq!(loc, "hidden");
        hidden.clone()
    });
    Prefilled {
        logits: out.remove(0).data,
        kv,
    }
}

fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    let mut scale = 0f32;
    let mut worst = 0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        // f32::max would silently discard a NaN difference.
        assert!(
            g.is_finite() && w.is_finite(),
            "{what}[{i}]: non-finite value, got {g}, expected {w}"
        );
        scale = scale.max(w.abs());
        worst = worst.max((g - w).abs());
    }
    assert!(scale > 1e-3 && scale.is_finite(), "{what}: scale {scale}");
    assert!(
        worst <= TOLERANCE * scale,
        "{what}: difference {worst} of {scale}"
    );
}

/// The K/V rows of the prompt itself, layer by layer.
fn prompt_rows(kv: &Tensor, len: usize) -> Vec<f32> {
    let row = kv.shape[2] * kv.shape[3];
    kv.data
        .chunks(kv.shape[1] * row)
        .flat_map(|layer| layer[..len * row].to_vec())
        .collect()
}

fn assert_same(what: &str, c: &Config, prompt: &Prompt) {
    let (want, got) = (one_pass(c, prompt), chunked(c, prompt));
    for (name, got, want) in [
        ("K", &got.kv[0], &want.kv[0]),
        ("V", &got.kv[1], &want.kv[1]),
    ] {
        assert_close(
            &format!("{what}, {name}"),
            &prompt_rows(got, prompt.len),
            &prompt_rows(want, prompt.len),
        );
    }
    assert_close(&format!("{what}, logits"), &got.logits, &want.logits);
}

#[test]
fn chunks_match_the_one_pass_prefill() {
    for (name, c) in families() {
        for len in LENGTHS {
            assert_same(&format!("{name}, {len} tokens"), &c, &Prompt::new(&c, len));
        }
    }
}

#[test]
fn layer_loop_chunks_read_the_previous_chunk_of_the_same_visit() {
    let c = Config {
        layer_loop: Some(super::LayerLoop {
            start: 1,
            end: 2,
            passes: 2,
            norm_between_passes: true,
        }),
        ..dense()
    };
    let prompt = Prompt::new(&c, 2 * CHUNK + 1);
    assert_same("looped tokens", &c, &prompt);
    assert_same("looped embeddings", &c, &prompt.with_embeddings(&c));
}

#[test]
fn embeddings_chunks_match_the_one_pass_prefill() {
    for (name, c) in families() {
        if c.per_layer_input.is_some() {
            continue; // It has no embeddings entry.
        }
        for len in LENGTHS {
            let mut prompt = Prompt::new(&c, len).with_embeddings(&c);
            // Beyond causal: hide position 1 from every later row, and let
            // position 5 see 6, which is in its own chunk.
            for query in 2..CAPACITY {
                prompt.bias[query * CAPACITY + 1] = MASKED;
            }
            if len > 6 {
                prompt.bias[5 * CAPACITY + 6] = 0.0;
            }
            refuse_attention_past_chunk(&prompt.bias, CAPACITY, len, CHUNK).unwrap();
            assert_same(&format!("{name}, {len} embeddings"), &c, &prompt);
        }
    }
}

/// The dimension lists of every tensor type in `mlir`.
fn tensor_shapes(mlir: &str) -> Vec<Vec<usize>> {
    mlir.split("tensor<")
        .skip(1)
        .map(|ty| {
            let dims = ty.split_once('>').unwrap().0.split('x');
            dims.filter_map(|d| d.parse().ok()).collect()
        })
        .collect()
}

#[test]
fn a_chunked_prefill_has_no_tensor_with_two_capacity_axes() {
    // Larger than every other dimension of the fixtures.
    const S: usize = 101;
    let quadratic = |mlir: &str| {
        let mut found = tensor_shapes(mlir);
        found.retain(|shape| shape.iter().filter(|&&d| d >= S - CHUNK).count() > 1);
        found
    };
    for (name, c) in families() {
        let c = c.with_context_capacity(S).unwrap();
        let emit = || {
            let mut out = vec![emit_prefill_with(&c, false, Precision::F16)];
            if c.per_layer_input.is_none() {
                out.push(emit_prefill_embeddings_with(&c, false, Precision::F16).unwrap());
            }
            out
        };
        for mlir in with_chunk(CHUNK, emit) {
            assert_eq!(quadratic(&mlir), Vec::<Vec<usize>>::new(), "{name}");
            assert!(!mlir.contains("stablehlo.scatter"), "{name}");
        }
        // The check sees the masks and scores of the one-pass graph.
        for mlir in with_chunk(S, emit) {
            assert!(!quadratic(&mlir).is_empty(), "{name}");
        }
    }
}

#[test]
fn the_tied_head_contracts_without_a_transposed_copy() {
    let c = dense();
    // The narrow precision must not narrow the head: that is a copy as well.
    let mlir = with_chunk(CHUNK, || emit_prefill_with(&c, false, Precision::F16));
    let head = function(&mlir, "head").unwrap();
    let dot = head
        .lines()
        .find(|line| line.contains("stablehlo.dot_general"))
        .expect("the head projection");
    assert!(
        dot.contains("contracting_dims = [1] x [0] : (tensor<10x8xf32>, tensor<8xf32>)"),
        "{dot}"
    );
    let main = function(&mlir, "main").unwrap();
    assert!(
        !main.contains(&format!("-> tensor<{}xf32>\n", c.vocab)),
        "a chunk computes no logits"
    );
}

#[test]
fn the_default_chunk_applies_above_its_own_length() {
    let plan = |capacity: usize| {
        Config {
            context_capacity: capacity,
            ..dense()
        }
        .prefill_plan(PrefillEntry::Tokens)
    };
    let short = PrefillPlan::OnePass(OnePassReason::ShortCapacity);
    assert_eq!(plan(DEFAULT_PREFILL_CHUNK), short);
    assert_eq!(
        plan(DEFAULT_PREFILL_CHUNK + 1),
        PrefillPlan::Chunked {
            chunk: DEFAULT_PREFILL_CHUNK
        }
    );
    assert_eq!(plan(32768).identity(), "chunked-1024");
}

#[test]
fn every_family_plan_is_pinned() {
    use OnePassReason as R;
    use PrefillEntry::{DeepStack, Embeddings, Tokens};
    let deep = |json: &str| {
        Config::from_json_str(json)
            .unwrap_or_else(|error| panic!("{error}"))
            .with_context_capacity(4096)
            .unwrap()
    };
    let chunked = PrefillPlan::Chunked {
        chunk: DEFAULT_PREFILL_CHUNK,
    };
    for (name, c) in families() {
        let c = c.with_context_capacity(4096).unwrap();
        assert_eq!(c.prefill_plan(Tokens), chunked, "{name}");
        assert_eq!(c.prefill_plan(Embeddings), chunked, "{name}");
        assert_eq!(
            c.prefill_plan(DeepStack),
            PrefillPlan::OnePass(R::DeepStack),
            "{name}"
        );
    }
    // An unpacked expert bank is chunked; the packed one is not.
    let mut moe = deep(include_str!("../../assets/qwen3-moe-tiny/config.json"));
    assert_eq!(moe.prefill_plan(Tokens), chunked);
    moe.quantization = Some(super::config::QuantConfig::affine(4, 64));
    moe.packed_experts = true;
    assert_eq!(
        moe.prefill_plan(Tokens),
        PrefillPlan::OnePass(R::PackedExperts)
    );

    for json in [
        include_str!("../../assets/mamba-tiny/config.json"),
        include_str!("../../assets/rwkv7/config.json"),
        include_str!("../../assets/lfm2-tiny/config.json"),
        include_str!("../../assets/nemotron_h/config.json"),
        include_str!("../../assets/falcon_h1/config.json"),
        include_str!("../../assets/granitemoehybrid-tiny/config.json"),
        include_str!("../../assets/recurrent_gemma/config.json"),
        include_str!("../../assets/kimi_linear/config.json"),
    ] {
        let c = deep(json);
        assert_eq!(
            c.prefill_plan(Tokens),
            PrefillPlan::OnePass(R::RecurrentState)
        );
    }
    let mla = deep(include_str!("../../assets/deepseek-v3-tiny/config.json"));
    assert_eq!(
        mla.prefill_plan(Tokens),
        PrefillPlan::OnePass(R::LatentAttention)
    );
    // Gemma 3 VLM: text prompts are chunked, image prompts are not.
    let gemma3 = Config {
        embeddings_prefill_uses_authoritative_mask: true,
        context_capacity: 4096,
        ..sliding(6)
    };
    assert_eq!(gemma3.prefill_plan(Tokens), chunked);
    assert_eq!(
        gemma3.prefill_plan(Embeddings),
        PrefillPlan::OnePass(R::AuthoritativeMask)
    );
}

/// The crate README lists every one-pass case, in this order, and no other.
#[test]
fn the_readme_lists_every_one_pass_reason() {
    let readme = include_str!("../../README.md");
    let section = readme
        .split_once("### Chunked prefill\n")
        .expect("the README section")
        .1;
    let section = section.split("\n#").next().unwrap();
    let listed: Vec<&str> = section
        .lines()
        .filter_map(|line| line.strip_prefix("| ")?.split(" | ").next())
        .filter(|cell| *cell != "One pass")
        .collect();
    let reasons = OnePassReason::ALL.map(OnePassReason::describe);
    assert_eq!(listed, reasons);
}

#[test]
fn a_bias_past_the_chunk_is_refused_by_position() {
    let c = dense();
    let mut prompt = Prompt::new(&c, 9);
    let check = |bias: &[f32]| refuse_attention_past_chunk(bias, CAPACITY, 9, CHUNK);
    check(&prompt.bias).unwrap();
    // The end of its own chunk, then one row further.
    prompt.bias[5 * CAPACITY + 7] = 0.0;
    check(&prompt.bias).unwrap();
    prompt.bias[5 * CAPACITY + 8] = 0.0;
    let error = check(&prompt.bias).unwrap_err();
    assert!(
        error.contains("position 5 attends position 8") && error.contains("chunk ends at 8"),
        "{error}"
    );
    // A padding row is not part of the prompt.
    let mut padded = Prompt::new(&c, 9);
    padded.bias[9 * CAPACITY + 13] = 0.0;
    check(&padded.bias).unwrap();
}

#[test]
fn the_deepstack_entry_stays_one_pass() {
    let mut c = mrope();
    c.context_capacity = 32;
    c.deepstack = Some(super::config::DeepStackConfig {
        target_layer_indices: vec![0],
        max_visual_positions: 8,
    });
    let emit = || emit_prefill_embeddings_deepstack_with(&c, false, Precision::F32).unwrap();
    assert_eq!(with_chunk(CHUNK, emit), with_chunk(32, emit));
}
