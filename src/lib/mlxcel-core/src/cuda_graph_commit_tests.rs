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

//! Which fused decode-MoE and builtin gather launches cut the CUDA graph they
//! are encoded into (issues #3387 and #3495).
//!
//! MLX's CUDA encoder counts every input of a kernel at its full
//! `data_size()` and commits the graph once the count passes the device's
//! byte budget, 25 << 20 elements on DGX Spark (sm_121). The fused decode-MoE
//! kernels take a layer's whole expert stacks and read the experts their index
//! names, 8 of 128 on Qwen3-30B-A3B, so counted whole each of the two launches
//! cut the graph on its own. The `custom_kernel.cpp` CUDA overlay charges a
//! stack for the experts the index names instead. These tests hold that from
//! the encoder's side, through its graph-launch counter:
//!
//! 1. the arithmetic behind the charge, at its boundaries (no row, one row,
//!    every row, more than every row, no rows to choose from, and `u64`
//!    extremes), without a GPU launch;
//! 2. stacks over the budget with a small index: the gate/up launch and the
//!    down launch that follows it land in one graph, and the output is the
//!    bytes the same experts give from a stack under the budget;
//! 3. the other side of the rule: an index that names every expert reads the
//!    stacks whole, so the launches still cut the graph, and so does an index
//!    that names enough experts to be over the budget on its own.
//!
//! The second and third need a device whose byte budget the test stacks
//! exceed. That is DGX Spark at MLX's default; on a device with a larger
//! budget they skip, because nothing there cuts a graph for either reason.
//! Set `MLX_MAX_MB_PER_BUFFER=25` to run them on such a device.
//!
//! The launch counter is process-wide. Every count below is the minimum over
//! several repetitions, so graphs another test thread launches meanwhile can
//! only be noticed as a failure to reach the minimum, never as a false pass.
//! The CUDA gate runs single threaded.
//!
//! The same holds for two MLX builtins (issue #3495): a `take` along axis 0
//! of a pool slab, as the paged KV cache gathers its visible blocks, and a
//! `gather_qmm` over a layer's expert stacks, as MoE layers off the fused
//! decode kernel run. The CUDA overlays of `indexing.cpp` and of the GatherQMM
//! launchers charge the source for the rows or experts the index names, and
//! the tests at the end of this file hold both sides of that rule.
//!
//! Run on CUDA (GB10 etc.):
//!   cargo test -p mlxcel-core --profile test-fast --features cuda \
//!     cuda_graph_commit -- --test-threads=1

use super::*;
use crate::cuda_graph_budget::CudaGraphCommitStats;
use crate::fused_moe_parity_tests::random_quantized_expert_stack;

/// Activation width, expert width, and expert count of the stacks under test.
/// Each packed weight stack is `EXPERTS * DFF * DIN / 8` = 33.5M elements at 4
/// bits, over the 26.2M-element budget of DGX Spark on its own.
const DIN: i32 = 2048;
const DFF: i32 = 1024;
const EXPERTS: i32 = 128;
/// Distinct experts the stacks are tiled from. Expert `e` of a tiled stack is
/// expert `e % BASE_EXPERTS` of the base stack, which is what lets the output
/// of an over-budget launch be compared with an under-budget one.
const BASE_EXPERTS: i32 = 16;
const GROUP_SIZE: i32 = 64;
const BITS: i32 = 4;

/// Weight, scale and bias stacks of one projection.
struct Stack {
    w: UniquePtr<MlxArray>,
    s: UniquePtr<MlxArray>,
    b: UniquePtr<MlxArray>,
}

impl Stack {
    fn random(rows: i32, cols: i32) -> Self {
        let (w, s, b) = random_quantized_expert_stack(BASE_EXPERTS, rows, cols, GROUP_SIZE, BITS);
        Self { w, s, b }
    }

    /// The stack repeated along the expert axis until it holds `EXPERTS`.
    fn tiled(&self) -> Self {
        let reps = [EXPERTS / BASE_EXPERTS, 1, 1];
        let out = Self {
            w: tile(&self.w, &reps),
            s: tile(&self.s, &reps),
            b: tile(&self.b, &reps),
        };
        eval(&out.w);
        eval(&out.s);
        eval(&out.b);
        out
    }

    fn elements(&self) -> u64 {
        (array_size(&self.w) + array_size(&self.s) + array_size(&self.b)) as u64
    }
}

/// The three projections of one MoE layer.
struct Layer {
    gate: Stack,
    up: Stack,
    down: Stack,
}

impl Layer {
    fn random() -> Self {
        Self {
            gate: Stack::random(DFF, DIN),
            up: Stack::random(DFF, DIN),
            down: Stack::random(DIN, DFF),
        }
    }

    fn tiled(&self) -> Self {
        Self {
            gate: self.gate.tiled(),
            up: self.up.tiled(),
            down: self.down.tiled(),
        }
    }
}

type Launcher = fn(
    &MlxArray,
    &MlxArray,
    &MlxArray,
    &MlxArray,
    &MlxArray,
    &MlxArray,
    &MlxArray,
    &MlxArray,
    &MlxArray,
    &MlxArray,
    &MlxArray,
    &MlxArray,
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
) -> Result<UniquePtr<MlxArray>, cxx::Exception>;

/// One lazy fused MoE call over `layer` for the experts in `indices`.
fn fused(launch: Launcher, layer: &Layer, x: &MlxArray, indices: &[u32]) -> UniquePtr<MlxArray> {
    let k = indices.len() as i32;
    let idx = from_slice_u32(indices, &[k]);
    let scores: Vec<f32> = (0..k).map(|i| 1.0 / (2.0 + i as f32)).collect();
    let scores = astype(&from_slice_f32(&scores, &[k]), dtype::BFLOAT16);
    launch(
        x,
        &idx,
        &layer.gate.w,
        &layer.gate.s,
        &layer.gate.b,
        &layer.up.w,
        &layer.up.s,
        &layer.up.b,
        &layer.down.w,
        &layer.down.s,
        &layer.down.b,
        &scores,
        DIN,
        DFF,
        k,
        BITS,
        BITS,
        GROUP_SIZE,
    )
    .expect("the CUDA backend has both fused MoE kernel ports")
}

/// Graphs one eval of `build()` launches: the minimum over a few repetitions,
/// with the stream drained before each so nothing encoded earlier is counted.
fn graphs_launched_by(build: impl Fn() -> UniquePtr<MlxArray>) -> (u64, Vec<u8>) {
    let count = || {
        CudaGraphCommitStats::snapshot()
            .expect("the caller checked for a CUDA device")
            .graphs_launched
    };
    let mut fewest = u64::MAX;
    let mut bytes = Vec::new();
    for _ in 0..5 {
        synchronize_default();
        let before = count();
        let out = build();
        eval(&out);
        synchronize_default();
        fewest = fewest.min(count() - before);
        bytes = array_to_raw_bytes(&out);
    }
    (fewest, bytes)
}

/// The encoder's counters when the device's byte budget is one the test
/// stacks exceed, `None` (skip) otherwise.
fn stats_or_skip(layer: &Layer) -> Option<CudaGraphCommitStats> {
    let stats = CudaGraphCommitStats::snapshot()?;
    let cut = stats.elements_that_cut_a_graph();
    if layer.down.elements() < cut || layer.gate.elements() + layer.up.elements() < cut {
        eprintln!(
            "skipping: this device's graph byte budget ({} << 20 elements) is larger than the \
             test stacks; set MLX_MAX_MB_PER_BUFFER=25 to run",
            stats.max_mb
        );
        return None;
    }
    Some(stats)
}

fn cuda_or_skip() -> bool {
    if CudaGraphCommitStats::snapshot().is_none() {
        eprintln!("skipping: no CUDA device");
        return false;
    }
    true
}

fn random_x(seed: u64) -> UniquePtr<MlxArray> {
    random_seed(seed);
    let x_f32 = unsafe { random_normal(&[DIN], dtype::FLOAT32, std::ptr::null()) };
    let x = astype(&x_f32, dtype::BFLOAT16);
    eval(&x);
    x
}

/// The charge for a partly read input, at the edges of every argument. This is
/// the encoder's own function (`counted_input_elements` in the `device.cpp`
/// overlay), not a copy of it.
#[test]
fn a_partly_read_input_is_charged_for_the_rows_read() {
    if !cuda_or_skip() {
        return;
    }
    let charged = cuda_graph_counted_input_elements;
    // A 128-expert stack of 33,554,432 elements, the test stacks' own size.
    let stack = 128 * 1024 * 256u64;
    assert_eq!(charged(stack, 0, 128), 0, "no row read, nothing charged");
    assert_eq!(charged(stack, 1, 128), stack / 128, "one row");
    assert_eq!(charged(stack, 8, 128), stack / 16, "8 of 128 experts");
    assert_eq!(charged(stack, 127, 128), stack / 128 * 127, "all but one");
    assert_eq!(
        charged(stack, 128, 128),
        stack,
        "every row is the whole input"
    );
    assert_eq!(
        charged(stack, 129, 128),
        stack,
        "an index may repeat a row; the charge never exceeds the input"
    );
    assert_eq!(charged(stack, u64::MAX, 128), stack);
    // An input read whole, and one left out, as the overlay spells them.
    assert_eq!(charged(stack, 1, 1), stack);
    assert_eq!(charged(stack, 0, 1), 0);
    // No leading rows to choose from: charged whole, whatever the index says.
    for rows_read in [0, 1, u64::MAX] {
        assert_eq!(charged(stack, rows_read, 0), stack);
    }
    // An empty input costs nothing, and an input smaller than its row count
    // rounds down to nothing instead of dividing by a zero row size.
    assert_eq!(charged(0, 3, 7), 0);
    assert_eq!(charged(0, 0, 0), 0);
    assert_eq!(charged(5, 3, 7), 0);
    // Extremes: the quotient is taken before the product, so nothing wraps.
    assert_eq!(charged(u64::MAX, 1, 2), u64::MAX / 2);
    assert_eq!(charged(u64::MAX, u64::MAX - 1, u64::MAX), u64::MAX - 1);
    assert_eq!(charged(u64::MAX, u64::MAX, u64::MAX), u64::MAX);
    assert_eq!(charged(u64::MAX, 1, u64::MAX), 1);
    assert_eq!(charged(u64::MAX, 0, u64::MAX), 0);
    // Never more than the input, never decreasing in the rows read, and short
    // of the exact share by less than the rows read.
    for data_size in [1u64, 127, 128, 129, 1000, stack, stack + 77] {
        for rows in [1u64, 2, 7, 128, 4096] {
            let mut previous = 0;
            for rows_read in 0..=rows + 1 {
                let got = charged(data_size, rows_read, rows);
                assert!(got <= data_size, "{data_size} {rows_read}/{rows}");
                assert!(got >= previous, "{data_size} {rows_read}/{rows}");
                let exact = (u128::from(data_size) * u128::from(rows_read.min(rows))
                    / u128::from(rows)) as u64;
                assert!(
                    got <= exact && exact - got <= rows_read,
                    "{data_size} {rows_read}/{rows}"
                );
                previous = got;
            }
        }
    }
}

/// Stacks over the byte budget, an index naming a few experts: the gate/up
/// launch and the down launch that follows it stay in one graph. Counted
/// whole, each of them cut it (three graphs for this eval on DGX Spark before
/// the change). The output is byte-for-byte what the same experts give from
/// the 16-expert stack, which is under the budget.
#[test]
fn moe_expert_stacks_over_the_byte_budget_do_not_cut_the_graph() {
    if !cuda_or_skip() {
        return;
    }
    let base = Layer::random();
    let layer = base.tiled();
    if stats_or_skip(&layer).is_none() {
        return;
    }
    let x = random_x(0x3387);
    for (name, launch) in [
        ("swiglu", fused_moe_expert_kernel as Launcher),
        ("geglu", fused_moe_geglu_kernel as Launcher),
    ] {
        for indices in [vec![77u32], vec![3, 40, 41, 64, 90, 101, 126, 127]] {
            let (graphs, bytes) = graphs_launched_by(|| fused(launch, &layer, &x, &indices));
            assert_eq!(
                graphs,
                1,
                "{name}, {} of {EXPERTS} experts: the two launches must share one graph",
                indices.len()
            );
            let folded: Vec<u32> = indices.iter().map(|e| e % BASE_EXPERTS as u32).collect();
            let want = fused(launch, &base, &x, &folded);
            eval(&want);
            assert_eq!(
                bytes,
                array_to_raw_bytes(&want),
                "{name}, {} experts: the charge must not change the output",
                indices.len()
            );
        }
    }
}

/// The rule's other side. An index that names every expert reads the stacks
/// whole, so they are charged whole and each launch still cuts the graph, and
/// an index naming half of them is charged for more than the budget too.
#[test]
fn an_index_over_the_byte_budget_still_cuts_the_graph() {
    if !cuda_or_skip() {
        return;
    }
    let layer = Layer::random().tiled();
    let Some(stats) = stats_or_skip(&layer) else {
        return;
    };
    let x = random_x(0x3388);
    let every: Vec<u32> = (0..EXPERTS as u32).collect();
    let (graphs, _) = graphs_launched_by(|| fused(fused_moe_expert_kernel, &layer, &x, &every));
    assert!(
        graphs >= 3,
        "every expert named: both launches read their stacks whole and must cut the graph, got \
         {graphs} graph(s)"
    );
    // Half the experts: the gate and up stacks alone are charged for more than
    // the budget, so the gate/up launch cuts the graph.
    let half: Vec<u32> = (0..EXPERTS as u32).step_by(2).collect();
    let charged = cuda_graph_counted_input_elements(
        layer.gate.elements() + layer.up.elements(),
        half.len() as u64,
        EXPERTS as u64,
    );
    assert!(charged >= stats.elements_that_cut_a_graph());
    let (graphs, _) = graphs_launched_by(|| fused(fused_moe_expert_kernel, &layer, &x, &half));
    assert!(
        graphs >= 2,
        "half the experts named: the gate/up launch is over the budget, got {graphs} graph(s)"
    );
}

// ---------------------------------------------------------------------------
// The MLX builtins `Gather` (`take`) and `GatherQMM` (`gather_qmm`)
// (issue #3495). The `indexing.cpp` overlay charges the source of a take
// along axis 0 for the rows its index names, and the GatherQMM launchers in
// `qmv.cu` and `qmm_naive.cu` charge the weight, scale and bias stacks for
// the experts `rhs_indices` names. Both keep a source charged whole when the
// index has as many entries as it has rows, and when it is not row-contiguous
// (a broadcast or a strided view), since those read more than their share of
// rows. `qmm_sm80`, the batched bf16 and f16 launcher, keeps charging its
// stacks whole: charged by expert on DGX Spark, it showed no consistent decode
// gain (measured at MLX fc344c98; see `set_input_stack_rows_read` in the
// `device.cpp` overlay).
// ---------------------------------------------------------------------------

/// Rows of the pool-slab stand-in of the take tests, and the bytes in each.
/// The slab is `TAKE_ROWS * TAKE_WIDTH` = 33.6M elements, over DGX Spark's
/// 26.2M-element budget on its own, as a Qwen3-0.6B pool slab (67.1M at
/// `-c 65536 --parallel 4`) is. `TAKE_WIDTH` is one more than a multiple of
/// 256, so in an `arange` cast to `u8` row `r` starts with the byte `r % 256`
/// and the first byte of a gathered row names the row it came from.
const TAKE_ROWS: i32 = 128;
const TAKE_WIDTH: i32 = 256 * 1024 + 1;

/// Room left under the budget for what a test graph holds besides the
/// charged source: the activation, the indices, the slices the consumer reads.
const GRAPH_SLACK: u64 = 64 * 1024;

fn take_slab() -> UniquePtr<MlxArray> {
    let size = TAKE_ROWS * TAKE_WIDTH;
    let slab = reshape(
        &astype(&arange_u32(size), dtype::UINT8),
        &[TAKE_ROWS, TAKE_WIDTH],
    );
    eval(&slab);
    slab
}

/// The first element of each of `parts`, summed: a consumer that reads one
/// element of every gathered output, so the graph's charge is the gathers'.
/// It always ends in a kernel (an add of zero), so a graph a single gather
/// cut is followed by one more and the cut shows in the count.
fn first_elements_summed(parts: &[UniquePtr<MlxArray>]) -> UniquePtr<MlxArray> {
    let first = |a: &MlxArray| {
        let ndim = array_shape(a).len();
        slice(a, &vec![0; ndim], &vec![1; ndim])
    };
    let mut sum = first(&parts[0]);
    for part in &parts[1..] {
        sum = add(&sum, &first(part));
    }
    add(&sum, &zeros_like(&sum))
}

/// Graphs launched by takes of `slab` along `axis`, one per index list, and
/// the sum of the first byte of each gathered output.
fn takes(slab: &MlxArray, axis: i32, indices: &[&[u32]]) -> (u64, Vec<u8>) {
    graphs_launched_by(|| {
        let parts: Vec<_> = indices
            .iter()
            .map(|rows| take(slab, &from_slice_u32(rows, &[rows.len() as i32]), axis))
            .collect();
        first_elements_summed(&parts)
    })
}

/// The budget's edge in rows of `per_row` elements: the most rows that stay
/// under it with `GRAPH_SLACK` to spare, and the fewest that pass it.
fn rows_at_the_budget_edge(stats: &CudaGraphCommitStats, per_row: u64) -> (u32, u32) {
    let cut = stats.elements_that_cut_a_graph();
    let fit = (cut - 1 - GRAPH_SLACK) / per_row;
    let over = cut.div_ceil(per_row);
    (u32::try_from(fit).unwrap(), u32::try_from(over).unwrap())
}

/// A pool slab over the budget and an index naming a few rows: two takes and
/// the add that reads them share one graph. Counted whole, each take cut it.
/// Boundaries: one row, the last row, a repeated row, an empty index, and the
/// edge of the budget itself, where the charge has to be exactly the rows
/// named times the row size for one side to fit and the other to cut.
#[test]
fn builtin_take_charges_the_pool_slab_for_the_rows_named() {
    if !cuda_or_skip() {
        return;
    }
    let stats = CudaGraphCommitStats::snapshot().expect("checked above");
    let slab = take_slab();
    if (array_size(&slab) as u64) < stats.elements_that_cut_a_graph() {
        eprintln!("skipping: set MLX_MAX_MB_PER_BUFFER=25 for the take tests");
        return;
    }
    for (left, right) in [
        (&[0u32][..], &[0u32][..]),
        (&[127], &[3]),
        (&[3, 3, 127], &[127, 3, 3]),
        (&[5, 64, 127, 0], &[0, 127, 64, 5]),
    ] {
        let (graphs, bytes) = takes(&slab, 0, &[left, right]);
        assert_eq!(
            graphs, 1,
            "takes of rows {left:?} and {right:?} must share one graph"
        );
        assert_eq!(
            bytes,
            [(left[0] + right[0]) as u8],
            "rows {left:?} and {right:?}"
        );
    }

    // An index naming no row: an empty output, which launches nothing.
    let empty = take(&slab, &from_slice_u32(&[], &[0]), 0);
    eval(&empty);
    assert_eq!(array_shape(&empty), [0, TAKE_WIDTH]);

    // The budget's edge, one take at a time.
    let (fit, over) = rows_at_the_budget_edge(&stats, TAKE_WIDTH as u64);
    assert!(fit >= 1 && over < TAKE_ROWS as u32, "edge {fit}..{over}");
    let fit_rows: Vec<u32> = (0..fit).collect();
    let over_rows: Vec<u32> = (0..over).collect();
    assert_eq!(
        takes(&slab, 0, &[&fit_rows]).0,
        1,
        "{fit} rows stay under the budget"
    );
    assert_eq!(
        takes(&slab, 0, &[&over_rows]).0,
        2,
        "{over} rows pass the budget and cut"
    );
}

/// The rule's other side for `take`: every source a launch reads more of than
/// its rows named is still charged whole and still cuts the graph.
#[test]
fn builtin_take_still_charges_whole_reads_whole() {
    if !cuda_or_skip() {
        return;
    }
    let stats = CudaGraphCommitStats::snapshot().expect("checked above");
    let slab = take_slab();
    if (array_size(&slab) as u64) < stats.elements_that_cut_a_graph() {
        eprintln!("skipping: set MLX_MAX_MB_PER_BUFFER=25 for the take tests");
        return;
    }
    // Every row, and an index as long as the slab that repeats one row: the
    // charge is capped at the whole slab, never more, and never split.
    let every: Vec<u32> = (0..TAKE_ROWS as u32).collect();
    let (graphs, bytes) = takes(&slab, 0, &[&every, &every]);
    assert!(graphs >= 2, "two takes of every row must cut, got {graphs}");
    assert_eq!(bytes, [0]);
    for len in [TAKE_ROWS, TAKE_ROWS + 1] {
        let one_row = vec![5u32; len as usize];
        let (graphs, _) = takes(&slab, 0, &[&one_row]);
        assert_eq!(
            graphs, 2,
            "an index of {len} entries is charged the whole slab"
        );
    }
    // A take along axis 1 reads a column of every row.
    let (graphs, _) = takes(&slab, 1, &[&[7]]);
    assert_eq!(graphs, 2, "a take along axis 1 is charged whole");
    // A broadcast source: every row aliases the same data, so one row reads
    // all of it. Dividing its data by its rows would undercharge it.
    let flat = reshape(&slab, &[1, TAKE_ROWS * TAKE_WIDTH]);
    let shared = broadcast_to(&flat, &[TAKE_ROWS, TAKE_ROWS * TAKE_WIDTH]);
    let (graphs, _) = takes(&shared, 0, &[&[127]]);
    assert_eq!(graphs, 2, "a broadcast source is charged whole");
    // A strided view: row `r` of the transpose is column `r` of the slab,
    // spread over all of its data.
    let columns = transpose(&reshape(&slab, &[TAKE_WIDTH, TAKE_ROWS]));
    let (graphs, _) = takes(&columns, 0, &[&[127]]);
    assert_eq!(graphs, 2, "a strided view is charged whole");
}

/// A row-contiguous source of more than `i32::MAX` elements, which takes the
/// gather kernel's 64-bit index path: still charged by rows, so two one-row
/// takes share a graph. Each row is 8.4M elements, so the two stay under the
/// budget together. 2.1 GB of device memory.
#[test]
fn builtin_take_of_a_source_past_i32_charges_the_rows_named() {
    if !cuda_or_skip() {
        return;
    }
    let stats = CudaGraphCommitStats::snapshot().expect("checked above");
    let (rows, width) = (256, (1 << 23) + 1);
    let size = i64::from(rows) * i64::from(width);
    assert!(size > i64::from(i32::MAX));
    if (size as u64) < stats.elements_that_cut_a_graph() {
        eprintln!("skipping: set MLX_MAX_MB_PER_BUFFER=25 for the take tests");
        return;
    }
    let slab = add(
        &zeros(&[rows, width], dtype::UINT8),
        &astype(&from_slice_u32(&[1], &[1]), dtype::UINT8),
    );
    eval(&slab);
    let last = rows as u32 - 1;
    let (graphs, bytes) = takes(&slab, 0, &[&[last], &[0]]);
    assert_eq!(
        graphs, 1,
        "two one-row takes of a {size}-element slab share a graph"
    );
    assert_eq!(bytes, [2]);
}

/// `gather_qmm` of one token over the experts in `indices`, `[len, 1, DFF]`.
fn gather_qmm_of(stack: &Stack, x: &MlxArray, indices: &[u32]) -> UniquePtr<MlxArray> {
    let rhs = from_slice_u32(indices, &[indices.len() as i32]);
    unsafe {
        gather_qmm(
            x,
            &stack.w,
            &stack.s,
            &*stack.b,
            std::ptr::null(),
            &*rhs,
            true,
            GROUP_SIZE,
            BITS,
            false,
            "affine",
            std::ptr::null(),
        )
    }
}

/// `stack` with its scales and biases cast to `dtype`.
fn stack_as(stack: &Stack, dtype: i32) -> Stack {
    let out = Stack {
        w: copy(&stack.w),
        s: astype(&stack.s, dtype),
        b: astype(&stack.b, dtype),
    };
    eval(&out.w);
    eval(&out.s);
    eval(&out.b);
    out
}

/// Two GatherQMM launches over `experts` and its reverse, from `tiled` (over
/// the budget) and from `small` (the 16-expert stack it is tiled from, under
/// it): the launches and the add that reads them must share one graph, and
/// the output must be byte-for-byte the under-budget one.
fn gather_qmm_pair_shares_one_graph(
    name: &str,
    tiled: &Stack,
    small: &Stack,
    x: &MlxArray,
    experts: &[u32],
) {
    let reversed: Vec<u32> = experts.iter().rev().copied().collect();
    let (graphs, bytes) = graphs_launched_by(|| {
        add(
            &gather_qmm_of(tiled, x, experts),
            &gather_qmm_of(tiled, x, &reversed),
        )
    });
    assert_eq!(
        graphs, 1,
        "{name}: two launches over {experts:?} must share one graph"
    );
    let folded: Vec<u32> = experts.iter().map(|e| e % BASE_EXPERTS as u32).collect();
    let folded_reversed: Vec<u32> = folded.iter().rev().copied().collect();
    let want = add(
        &gather_qmm_of(small, x, &folded),
        &gather_qmm_of(small, x, &folded_reversed),
    );
    eval(&want);
    assert_eq!(
        bytes,
        array_to_raw_bytes(&want),
        "{name}: the charge must not change the output"
    );
}

/// `gather_qmv` (bf16, fewer than 8 rows) over an expert stack past the
/// budget, a few experts named: two launches share one graph and give the
/// under-budget stack's bytes. Counted whole, each launch cut it. Boundaries:
/// one expert, expert 0, the last one, repeats, and 7 experts, the most this
/// launcher takes.
#[test]
fn builtin_gather_qmv_charges_the_stacks_for_the_experts_named() {
    if !cuda_or_skip() {
        return;
    }
    let stats = CudaGraphCommitStats::snapshot().expect("checked above");
    let base = Stack::random(DFF, DIN);
    let stack = base.tiled();
    if stack.elements() < stats.elements_that_cut_a_graph() {
        eprintln!("skipping: set MLX_MAX_MB_PER_BUFFER=25 for the GatherQMM tests");
        return;
    }
    let x = reshape(&random_x(3495), &[1, 1, DIN]);
    eval(&x);
    let seven: Vec<u32> = (121..128).collect();
    for (name, experts) in [
        ("one expert", &[127u32][..]),
        ("expert 0", &[0]),
        ("repeats", &[2, 2, 3]),
        ("7 experts", &seven),
    ] {
        gather_qmm_pair_shares_one_graph(name, &stack, &base, &x, experts);
    }
}

/// `qmm_naive` (f32, 8 rows or more; `qmm_sm80` takes only bf16 and f16) over
/// an expert stack past the budget: two launches over a few experts share one
/// graph and give the under-budget stack's bytes, and at the edge of the
/// budget one launch of 82 experts stays in its graph while one of 84 cuts it,
/// so the charge is the experts named times the expert size.
#[test]
fn builtin_gather_qmm_naive_charges_the_stacks_for_the_experts_named() {
    if !cuda_or_skip() {
        return;
    }
    let stats = CudaGraphCommitStats::snapshot().expect("checked above");
    let base = Stack::random(DFF, DIN);
    let stack = stack_as(&base.tiled(), dtype::FLOAT32);
    if stack.elements() < stats.elements_that_cut_a_graph() {
        eprintln!("skipping: set MLX_MAX_MB_PER_BUFFER=25 for the GatherQMM tests");
        return;
    }
    let base = stack_as(&base, dtype::FLOAT32);
    let x = astype(&reshape(&random_x(3497), &[1, 1, DIN]), dtype::FLOAT32);
    eval(&x);
    let sixteen: Vec<u32> = (100..116).collect();
    for (name, experts) in [
        ("8 rows, repeats", &[1u32, 3, 5, 7, 1, 3, 5, 127][..]),
        ("16 experts", &sixteen),
    ] {
        gather_qmm_pair_shares_one_graph(name, &stack, &base, &x, experts);
    }

    // The budget's edge, one launch at a time.
    let per_expert = stack.elements() / EXPERTS as u64;
    let (fit, over) = rows_at_the_budget_edge(&stats, per_expert);
    assert!(fit >= 8 && over < EXPERTS as u32, "edge {fit}..{over}");
    let one = |n: u32| {
        let experts: Vec<u32> = (0..n).collect();
        graphs_launched_by(|| first_elements_summed(&[gather_qmm_of(&stack, &x, &experts)])).0
    };
    assert_eq!(one(fit), 1, "{fit} experts stay under the budget");
    assert_eq!(one(over), 2, "{over} experts pass the budget and cut");
}

/// The rule's other side for `gather_qmm`: every expert named, or an index as
/// long as the stack, reads the stacks whole (or is charged as if it did), so
/// each launch still cuts the graph. So does a `qmm_sm80` launch (sm_80 and
/// later), which keeps charging its stacks whole, and a plain quantized matmul
/// over a 2-D weight past the budget, which the change leaves alone.
#[test]
fn builtin_gather_qmm_still_charges_whole_reads_whole() {
    if !cuda_or_skip() {
        return;
    }
    let stats = CudaGraphCommitStats::snapshot().expect("checked above");
    let stack = Stack::random(DFF, DIN).tiled();
    if stack.elements() < stats.elements_that_cut_a_graph() {
        eprintln!("skipping: set MLX_MAX_MB_PER_BUFFER=25 for the GatherQMM tests");
        return;
    }
    let x = reshape(&random_x(3496), &[1, 1, DIN]);
    let x_f32 = astype(&x, dtype::FLOAT32);
    eval(&x);
    eval(&x_f32);
    let stack_f32 = stack_as(&stack, dtype::FLOAT32);
    let every: Vec<u32> = (0..EXPERTS as u32).collect();
    let one_expert = vec![9u32; EXPERTS as usize];
    for (name, experts) in [
        ("every expert", &every),
        ("one expert 128 times", &one_expert),
    ] {
        let (graphs, _) = graphs_launched_by(|| {
            first_elements_summed(&[gather_qmm_of(&stack_f32, &x_f32, experts)])
        });
        assert_eq!(
            graphs, 2,
            "qmm_naive, {name}: charged the whole stacks, the launch must cut"
        );
    }
    // bf16, 8 rows: `qmm_sm80`, still charged whole for one named expert.
    // `supports_qmm_sm80` needs compute capability 8.0 or later; on an older
    // device the same launch goes to `qmm_naive`, which is charged by expert
    // and does not cut, so the assertion holds on sm_80 and later only.
    match crate::cuda_arch::cuda_compute_capability() {
        Some((major, _)) if major >= 8 => {
            let eight = vec![1u32, 3, 5, 7, 1, 3, 5, 127];
            let (graphs, _) =
                graphs_launched_by(|| first_elements_summed(&[gather_qmm_of(&stack, &x, &eight)]));
            assert_eq!(
                graphs, 2,
                "qmm_sm80 keeps charging its stacks whole, the launch must cut"
            );
        }
        device => {
            eprintln!("skipping the qmm_sm80 case: it needs sm_80 or later, device 0 is {device:?}")
        }
    }
    // The same weights as one [EXPERTS * DFF, DIN] matrix through
    // `quantized_matmul`, which reads all of it.
    let rows = EXPERTS * DFF;
    let w = reshape(&stack.w, &[rows, -1]);
    let s = reshape(&stack.s, &[rows, -1]);
    let b = reshape(&stack.b, &[rows, -1]);
    let x8 = broadcast_to(&reshape(&x, &[1, DIN]), &[8, DIN]);
    let (graphs, _) = graphs_launched_by(|| {
        first_elements_summed(&[unsafe {
            quantized_matmul(&x8, &w, &s, &*b, true, GROUP_SIZE, BITS, "affine")
        }])
    });
    assert_eq!(
        graphs, 2,
        "a quantized matmul over the whole matrix must cut"
    );
}
