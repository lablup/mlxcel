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

#include "sampling_topk.h"
#include "gpu_backend.h"
#include "kernel_port.h"
#include "sampling.h" // sample_key_override

#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
#include <mlx/backend/rocm/rocm.h>
#endif
#include <mlx/fast.h>
#include <mlx/ops.h>
#include <mlx/random.h>

#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlxcel::turbo {

namespace {

using mlx::core::Dtype;
using mlx::core::Shape;

constexpr int TOPK_TG = 512;
// Entries per slice of the first launch, sorted in shared memory (32 KiB).
constexpr int TOPK_CHUNK = 4096;
constexpr int TOPK_MAX_VOCAB = 262144;

// A smaller slice doubles the merge's candidate count. Cap both launch
// sizes at 4096 entries so the merge never needs a full 64 KiB of LDS.
int slice_size(int vocab) {
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    static const bool small = [] {
        const char* raw = std::getenv("MLXCEL_ROCM_TOPK_CHUNK");
        return raw && std::string(raw) == "2048";
    }();
    if (small && vocab <= TOPK_MAX_VOCAB / 2) {
        return TOPK_CHUNK / 2;
    }
#endif
    return TOPK_CHUNK;
}

// Both kernels order (value descending, index ascending), so a tie at the
// k-th place keeps the lower token id and the result does not depend on the
// slicing.
constexpr const char* TOPK_BITONIC = R"(
    for (uint32_t k = 2u; k <= (uint32_t)SortSize; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = t; i < (uint32_t)SortSize; i += (uint32_t)TgSize) {
                uint32_t p = i ^ j;
                if (p > i) {
                    float av = sv[i];
                    float bv = sv[p];
                    uint32_t ai = si[i];
                    uint32_t bi = si[p];
                    bool a_first = av > bv || (av == bv && ai < bi);
                    bool descending = (i & k) == 0u;
                    if (descending != a_first) {
                        sv[i] = bv;
                        sv[p] = av;
                        si[i] = bi;
                        si[p] = ai;
                    }
                }
            }
            __syncthreads();
        }
    }
)";

// Top-K selection without sorting the slice. Each thread takes SortSize /
// TgSize consecutive entries, keyed so that unsigned order is float order.
// Four 8-bit histogram passes find the K-th largest key exactly; the entries
// above it and, in index order, the first of those equal to it fill K
// places, and one warp sorts those K. Same comparator as TOPK_BITONIC, so
// the K entries and their order are the full sort's first K. The previous
// path sorted every warp's 256 entries and merged 16 runs, a chain of
// barriers that held a 4096-entry slice at about 37 us and a 64-row batch
// at 540 us on a B200 (Report Step 87); this is ten block barriers.
constexpr const char* TOPK_RADIX_SELECT = R"(
    {
        constexpr uint32_t PT = (uint32_t)SortSize / (uint32_t)TgSize;
        constexpr uint32_t NW = (uint32_t)TgSize / 32u;
        static_assert((uint32_t)SortSize % (uint32_t)TgSize == 0u, "whole entries per thread");
        static_assert((uint32_t)TgSize >= 256u, "one histogram bin per thread to clear");
        __shared__ uint32_t hist[256];
        __shared__ uint32_t sel[2];
        __shared__ uint32_t wsum[NW];
        const uint32_t lane = t & 31u;
        const uint32_t wid = t >> 5;
        float val[PT];
        uint32_t idx[PT];
        uint32_t key[PT];
        #pragma unroll
        for (uint32_t j = 0u; j < PT; j++) {
            // Both zeros compare equal under the comparator; give them one key.
            const float v = sv[t * PT + j] == 0.0f ? 0.0f : sv[t * PT + j];
            const uint32_t u = __float_as_uint(v);
            val[j] = v;
            idx[j] = si[t * PT + j];
            key[j] = (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
        }
        if (t < 256u) {
            hist[t] = 0u;
        }
        __syncthreads();
        uint32_t prefix = 0u;
        uint32_t mask = 0u;
        uint32_t remaining = (uint32_t)K;
        #pragma unroll
        for (int shift = 24; shift >= 0; shift -= 8) {
            #pragma unroll
            for (uint32_t j = 0u; j < PT; j++) {
                if ((key[j] & mask) == prefix) {
                    atomicAdd(&hist[(key[j] >> shift) & 255u], 1u);
                }
            }
            __syncthreads();
            if (wid == 0u) {
                // Lane l owns bins 255 - 8l down to 248 - 8l, so lane order
                // is descending key order; it clears them for the next pass.
                uint32_t c[8];
                uint32_t s = 0u;
                #pragma unroll
                for (uint32_t q = 0u; q < 8u; q++) {
                    const uint32_t b = 255u - 8u * lane - q;
                    c[q] = hist[b];
                    hist[b] = 0u;
                    s += c[q];
                }
                uint32_t incl = s;
                #pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1) {
                    const uint32_t y = TOPK_UP(incl, off);
                    if (lane >= off) {
                        incl += y;
                    }
                }
                const uint32_t excl = incl - s;
                if (excl < remaining && incl >= remaining) {
                    uint32_t acc = excl;
                    #pragma unroll
                    for (uint32_t q = 0u; q < 8u; q++) {
                        if (acc + c[q] >= remaining) {
                            sel[0] = 255u - 8u * lane - q;
                            sel[1] = remaining - acc;
                            break;
                        }
                        acc += c[q];
                    }
                }
            }
            __syncthreads();
            prefix |= sel[0] << shift;
            mask |= 255u << shift;
            remaining = sel[1];
        }
        // `prefix` is the K-th key; `remaining` of the entries equal to it
        // make the cut, the lowest indices first.
        const uint32_t n_gt = (uint32_t)K - remaining;
        uint32_t gt = 0u;
        uint32_t eq = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < PT; j++) {
            gt += key[j] > prefix ? 1u : 0u;
            eq += key[j] == prefix ? 1u : 0u;
        }
        const uint32_t packed = (gt << 16) | eq;
        uint32_t incl = packed;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t y = TOPK_UP(incl, off);
            if (lane >= off) {
                incl += y;
            }
        }
        if (lane == 31u) {
            wsum[wid] = incl;
        }
        __syncthreads();
        uint32_t before = incl - packed;
        for (uint32_t w = 0u; w < wid; w++) {
            before += wsum[w];
        }
        uint32_t gpos = before >> 16;
        uint32_t epos = before & 0xffffu;
        // Every thread read its entries before the first barrier, so the
        // first K places of sv/si are free to take the selection.
        #pragma unroll
        for (uint32_t j = 0u; j < PT; j++) {
            if (key[j] > prefix) {
                sv[gpos] = val[j];
                si[gpos] = idx[j];
                gpos++;
            } else if (key[j] == prefix) {
                if (epos < remaining) {
                    sv[n_gt + epos] = val[j];
                    si[n_gt + epos] = idx[j];
                }
                epos++;
            }
        }
        __syncthreads();
        if (wid == 0u) {
            for (uint32_t k = 2u; k <= (uint32_t)K; k <<= 1) {
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    for (uint32_t i = lane; i < (uint32_t)K; i += 32u) {
                        uint32_t p = i ^ j;
                        if (p > i) {
                            float av = sv[i];
                            float bv = sv[p];
                            uint32_t ai = si[i];
                            uint32_t bi = si[p];
                            bool a_first = av > bv || (av == bv && ai < bi);
                            bool descending = (i & k) == 0u;
                            if (descending != a_first) {
                                sv[i] = bv;
                                sv[p] = av;
                                si[i] = bi;
                                si[p] = ai;
                            }
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
)";

// Merges `RunCount` sorted runs spaced `RunStride` apart (both runtime
// values named by the caller) down to the K best in sv[0..K).
constexpr const char* TOPK_MERGE_RUNS = R"(
    for (uint32_t nruns = RunCount, stride = RunStride; nruns > 1u;
         nruns >>= 1, stride <<= 1) {
        const uint32_t work = (nruns >> 1) * (uint32_t)K;
        for (uint32_t e = t; e < work; e += (uint32_t)TgSize) {
            const uint32_t q = e / (uint32_t)K;
            const uint32_t i = e % (uint32_t)K;
            const uint32_t a = 2u * q * stride + i;
            const uint32_t b = (2u * q + 1u) * stride + ((uint32_t)K - 1u - i);
            float av = sv[a];
            float bv = sv[b];
            uint32_t ai = si[a];
            uint32_t bi = si[b];
            bool a_first = av > bv || (av == bv && ai < bi);
            if (!a_first) {
                sv[a] = bv;
                si[a] = bi;
            }
        }
        __syncthreads();
        for (uint32_t j = (uint32_t)K >> 1; j > 0u; j >>= 1) {
            for (uint32_t e = t; e < work; e += (uint32_t)TgSize) {
                const uint32_t q = e / (uint32_t)K;
                const uint32_t i = e % (uint32_t)K;
                const uint32_t p = i ^ j;
                if (p > i) {
                    const uint32_t x = 2u * q * stride + i;
                    const uint32_t y = 2u * q * stride + p;
                    float av = sv[x];
                    float bv = sv[y];
                    uint32_t ai = si[x];
                    uint32_t bi = si[y];
                    bool a_first = av > bv || (av == bv && ai < bi);
                    if (!a_first) {
                        sv[x] = bv;
                        sv[y] = av;
                        si[x] = bi;
                        si[y] = ai;
                    }
                }
            }
            __syncthreads();
        }
    }
)";

std::string partial_source(bool full_sort) {
    return std::string(R"(
    uint32_t t = threadIdx.x;
    uint32_t split = blockIdx.y;
    uint32_t row = blockIdx.z;
    uint32_t vocab = (uint32_t)logits_shape[1];
    uint32_t splits = gridDim.y;
    float inv_t = 1.0f / temp[0];
    __shared__ float sv[SortSize];
    __shared__ uint32_t si[SortSize];
    __shared__ float red[TgSize / 32];
    uint32_t base = split * (uint32_t)SortSize;
    size_t row_off = (size_t)row * vocab;
    float lmax = -INFINITY;
    for (uint32_t i = t; i < (uint32_t)SortSize; i += (uint32_t)TgSize) {
        uint32_t idx = base + i;
        float v = idx < vocab ? (float)logits[row_off + idx] * inv_t : -INFINITY;
        sv[i] = v;
        si[i] = idx < vocab ? idx : 0xffffffffu;
        lmax = fmaxf(lmax, v);
    }
    for (int off = 16; off > 0; off /= 2) {
        lmax = fmaxf(lmax, TOPK_XOR(lmax, off));
    }
    if ((t & 31u) == 0u) {
        red[t >> 5] = lmax;
    }
    __syncthreads();
    float m = red[0];
    for (int w = 1; w < TgSize / 32; w++) {
        m = fmaxf(m, red[w]);
    }
    __syncthreads();
    float lsum = 0.0f;
    if (m > -INFINITY) {
        for (uint32_t i = t; i < (uint32_t)SortSize; i += (uint32_t)TgSize) {
            lsum += __expf(sv[i] - m);
        }
    }
    for (int off = 16; off > 0; off /= 2) {
        lsum += TOPK_XOR(lsum, off);
    }
    if ((t & 31u) == 0u) {
        red[t >> 5] = lsum;
    }
    __syncthreads();
)") + (full_sort ? std::string(TOPK_BITONIC)
                 : std::string(TOPK_RADIX_SELECT)) + R"(
    size_t out = ((size_t)row * splits + split) * (uint32_t)K;
    for (uint32_t i = t; i < (uint32_t)K; i += (uint32_t)TgSize) {
        cand_val[out + i] = sv[i];
        cand_idx[out + i] = si[i];
    }
    if (t == 0u) {
        float s = 0.0f;
        for (int w = 0; w < TgSize / 32; w++) {
            s += red[w];
        }
        size_t p = ((size_t)row * splits + split) * 2u;
        part[p] = m;
        part[p + 1] = s;
    }
)";
}

// The candidates arrive as `splits` runs of K, each already sorted by the
// first launch, so the merge path only merges them.
std::string finish_source(bool full_sort) {
    return std::string(R"(
    uint32_t t = threadIdx.x;
    uint32_t row = blockIdx.z;
    uint32_t n = (uint32_t)cand_val_shape[1];
    uint32_t splits = (uint32_t)part_shape[1];
    __shared__ float sv[SortSize];
    __shared__ uint32_t si[SortSize];
    for (uint32_t i = t; i < (uint32_t)SortSize; i += (uint32_t)TgSize) {
        bool live = i < n;
        sv[i] = live ? cand_val[(size_t)row * n + i] : -INFINITY;
        si[i] = live ? cand_idx[(size_t)row * n + i] : 0xffffffffu;
    }
    __syncthreads();
)") + (full_sort ? std::string(TOPK_BITONIC)
                 : std::string("    const uint32_t RunCount = (uint32_t)SortSize / (uint32_t)K;\n"
                               "    const uint32_t RunStride = (uint32_t)K;\n") +
                       TOPK_MERGE_RUNS) + R"(
    if (t == 0u) {
        // The row's normalizer from the slices' (max, sum) pairs.
        const float* pr = part + (size_t)row * splits * 2u;
        float gm = -INFINITY;
        for (uint32_t s = 0u; s < splits; s++) {
            gm = fmaxf(gm, pr[2u * s]);
        }
        float z = 0.0f;
        for (uint32_t s = 0u; s < splits; s++) {
            float ms = pr[2u * s];
            if (ms > -INFINITY) {
                z += pr[2u * s + 1u] * __expf(ms - gm);
            }
        }
        int kk = min(params_i[0], K);
        float top_p = params_f[0];
        float min_p = params_f[1];
        float inv_z = z > 0.0f ? 1.0f / z : 0.0f;
        float p0 = __expf(sv[0] - gm) * inv_z;
        float kept = 0.0f;
        int count = 0;
        for (int i = 0; i < kk; i++) {
            if (si[i] == 0xffffffffu) {
                break;
            }
            float p = __expf(sv[i] - gm) * inv_z;
            if (i > 0 && (kept >= top_p || p < min_p * p0)) {
                break;
            }
            kept += p;
            count = i + 1;
        }
        // One Philox-4x32-10 word over counter {0, 0, row, 0}.
        uint32_t c0 = 0u, c1 = 0u, c2 = row, c3 = 0u;
        uint32_t k0 = rng_key[0], k1 = rng_key[1];
        for (uint32_t r = 0u; r < 10u; r++) {
            uint32_t hi0 = __umulhi(0xD2511F53u, c0);
            uint32_t lo0 = 0xD2511F53u * c0;
            uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
            uint32_t lo1 = 0xCD9E8D57u * c2;
            uint32_t n0 = hi1 ^ c1 ^ k0;
            uint32_t n2 = hi0 ^ c3 ^ k1;
            c0 = n0;
            c1 = lo1;
            c2 = n2;
            c3 = lo0;
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
        float u = ((float)(c0 >> 9) + 0.5f) * (1.0f / 8388608.0f);
        float target = u * kept;
        uint32_t pick = si[0];
        float acc = 0.0f;
        for (int i = 0; i < count; i++) {
            acc += __expf(sv[i] - gm) * inv_z;
            pick = si[i];
            if (acc >= target) {
                break;
            }
        }
        token[row] = pick == 0xffffffffu ? 0u : pick;
    }
)";
}

// Use native wave32 shuffles on HIP. HIP's masked compatibility
// intrinsics require 64-bit masks even when the wave has 32 lanes.
[[maybe_unused]] constexpr const char* TOPK_HIP_HEADER = R"(
#ifndef INFINITY
#define INFINITY __builtin_huge_valf()
#endif
#define TOPK_UP(x, off) __shfl_up(x, off, 32)
#define TOPK_XOR(x, off) __shfl_xor(x, off, 32)
)";
[[maybe_unused]] constexpr const char* TOPK_CUDA_HEADER = R"(
#define TOPK_UP(x, off) __shfl_up_sync(0xffffffffu, x, off)
#define TOPK_XOR(x, off) __shfl_xor_sync(0xffffffffu, x, off)
)";

struct TopkKernels {
    std::optional<mlx::core::fast::CustomKernelFunction> partial;
    std::optional<mlx::core::fast::CustomKernelFunction> finish;
    std::optional<mlx::core::fast::CustomKernelFunction> partial_sort;
    std::optional<mlx::core::fast::CustomKernelFunction> finish_sort;
    std::once_flag init;

    static auto compile(
        const std::string& name,
        const std::vector<std::string>& inputs,
        const std::vector<std::string>& outputs,
        const std::string& source) {
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
        return mlx::core::fast::hip_kernel(name, inputs, outputs, source, TOPK_HIP_HEADER);
#else
        return mlx::core::fast::cuda_kernel(name, inputs, outputs, source, TOPK_CUDA_HEADER);
#endif
    }

    void build() {
        std::call_once(init, [this] {
            const std::vector<std::string> p_in = {"logits", "temp"};
            const std::vector<std::string> p_out = {"cand_val", "cand_idx", "part"};
            const std::vector<std::string> f_in = {
                "cand_val", "cand_idx", "part", "rng_key", "params_i", "params_f"};
            partial = compile(
                "mlxcel_topk_sample_partial_radix", p_in, p_out, partial_source(false));
            finish = compile(
                "mlxcel_topk_sample_finish_merge", f_in, {"token"}, finish_source(false));
            partial_sort = compile(
                "mlxcel_topk_sample_partial", p_in, p_out, partial_source(true));
            finish_sort = compile(
                "mlxcel_topk_sample_finish", f_in, {"token"}, finish_source(true));
        });
    }
};

// `MLXCEL_TOPK_FULL_SORT=1` sorts every slice and the candidate list in
// full, as before the merge path (read per call so a test can compare both).
bool topk_full_sort() {
    const char* v = std::getenv("MLXCEL_TOPK_FULL_SORT");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

TopkKernels& topk_kernels() {
    // Leaked on purpose, like the other samplers' holders: process-lifetime
    // JIT kernels kept out of the static teardown order.
    static TopkKernels* k = new TopkKernels();
    return *k;
}

const KernelPorts& topk_ports() {
    static const KernelPorts ports{
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
        .rocm = +[]() -> mlx::core::fast::CustomKernelFunction& {
#else
        .cuda = +[]() -> mlx::core::fast::CustomKernelFunction& {
#endif
            topk_kernels().build();
            return *topk_kernels().partial;
        },
    };
    return ports;
}

int next_pow2(int v) {
    int p = 1;
    while (p < v) {
        p <<= 1;
    }
    return p;
}

} // namespace

bool topk_sample_supported() {
    if (mlx::core::default_device() != mlx::core::Device::gpu) {
        return false;
    }
    if (!mlxcel::has_kernel_port(topk_ports())) {
        return false;
    }
#ifdef MLXCEL_BRIDGE_ROCM_BACKEND
    // sv + si plus the per-wave reduction, histogram, selector and scan
    // totals. Round the scratch allowance up for alignment.
    constexpr int lds_bytes = TOPK_CHUNK * 8 + 2048;
    return mlx::core::rocm::supports_kernel_block(TOPK_TG, lds_bytes);
#else
    return true;
#endif
}

bool topk_sample_accepts(const mlx::core::array& logits) {
    if (logits.ndim() != 2 || logits.shape(0) <= 0 || logits.shape(1) <= 0 ||
        logits.shape(1) > TOPK_MAX_VOCAB) {
        return false;
    }
    const auto dt = logits.dtype();
    return dt == mlx::core::float32 || dt == mlx::core::float16 ||
        dt == mlx::core::bfloat16;
}

mlx::core::array topk_sample(
    const mlx::core::array& logits,
    float temperature,
    int top_k,
    float top_p,
    float min_p) {
    using mlx::core::fast::TemplateArg;
    auto& merge_partial = mlxcel::select_kernel_port(
        "topk_sample", "rejection kernel or argpartition chain", topk_ports());
    const bool full_sort = topk_full_sort();
    auto& partial = full_sort ? *topk_kernels().partial_sort : merge_partial;
    auto& finish = full_sort ? *topk_kernels().finish_sort : *topk_kernels().finish;

    const int batch = logits.shape(0);
    const int vocab = logits.shape(1);
    const int chunk = slice_size(vocab);
    const int splits = (vocab + chunk - 1) / chunk;
    const int k = TOPK_SAMPLE_MAX_K;

    auto temp_arr = mlx::core::full(Shape{1}, temperature, mlx::core::float32);
    // `LogitsType` keys the JIT cache on the logits dtype (the CUDA cache-key
    // rule in AGENTS.md); the body does not read it.
    auto partial_out = partial(
        {logits, temp_arr},
        {Shape{batch, splits * k}, Shape{batch, splits * k}, Shape{batch, splits, 2}},
        {mlx::core::float32, mlx::core::uint32, mlx::core::float32},
        std::make_tuple(TOPK_TG, splits, batch),
        std::make_tuple(TOPK_TG, 1, 1),
        {{"TgSize", TOPK_TG},
         {"SortSize", chunk},
         {"K", k},
         {"LogitsType", logits.dtype()}},
        std::nullopt,
        false,
        mlx::core::StreamOrDevice{});

    auto rng_key = mlx::core::random::bits(Shape{2}, 4, sample_key_override());
    auto params_i = mlx::core::array({top_k}, mlx::core::int32);
    auto params_f = mlx::core::array({top_p, min_p}, mlx::core::float32);
    auto token = finish(
        {partial_out[0], partial_out[1], partial_out[2], rng_key, params_i, params_f},
        {Shape{batch}},
        {mlx::core::uint32},
        std::make_tuple(TOPK_TG, 1, batch),
        std::make_tuple(TOPK_TG, 1, 1),
        {{"TgSize", TOPK_TG},
         {"SortSize", next_pow2(splits * k)},
         {"K", k},
         {"CandType", mlx::core::float32}},
        std::nullopt,
        false,
        mlx::core::StreamOrDevice{});
    return token[0];
}

} // namespace mlxcel::turbo
