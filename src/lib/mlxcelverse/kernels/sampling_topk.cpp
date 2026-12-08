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

// Top-K selection without sorting whole slices. Every warp sorts its own
// SortSize / warps entries in shared memory with warp barriers only, then
// sorted runs are merged pairwise down to one, keeping the first K of each
// (a run's best K against the other's reversed best K gives a bitonic
// sequence that holds the K best of both; six half-cleaner stages order it).
// Same comparator as TOPK_BITONIC, so the K entries and their order are the
// full sort's first K. The full sort spent 78 block barriers on 4096 entries
// per slice; this is warp barriers plus 7 block barriers per merge level.
constexpr const char* TOPK_WARP_SORT = R"(
    {
        const uint32_t lane = t & 31u;
        const uint32_t seg = (uint32_t)SortSize / ((uint32_t)TgSize / 32u);
        float* wv = sv + (t >> 5) * seg;
        uint32_t* wi = si + (t >> 5) * seg;
        for (uint32_t k = 2u; k <= seg; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = lane; i < seg; i += 32u) {
                    uint32_t p = i ^ j;
                    if (p > i) {
                        float av = wv[i];
                        float bv = wv[p];
                        uint32_t ai = wi[i];
                        uint32_t bi = wi[p];
                        bool a_first = av > bv || (av == bv && ai < bi);
                        bool descending = (i & k) == 0u;
                        if (descending != a_first) {
                            wv[i] = bv;
                            wv[p] = av;
                            wi[i] = bi;
                            wi[p] = ai;
                        }
                    }
                }
                __syncwarp();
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
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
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
        lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    }
    if ((t & 31u) == 0u) {
        red[t >> 5] = lsum;
    }
    __syncthreads();
)") + (full_sort ? std::string(TOPK_BITONIC)
                 : std::string(TOPK_WARP_SORT) +
                       "    const uint32_t RunCount = (uint32_t)TgSize / 32u;\n"
                       "    const uint32_t RunStride = (uint32_t)SortSize / RunCount;\n" +
                       TOPK_MERGE_RUNS) + R"(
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

struct TopkKernels {
    std::optional<mlx::core::fast::CustomKernelFunction> partial;
    std::optional<mlx::core::fast::CustomKernelFunction> finish;
    std::optional<mlx::core::fast::CustomKernelFunction> partial_sort;
    std::optional<mlx::core::fast::CustomKernelFunction> finish_sort;
    std::once_flag init;

    void build() {
        std::call_once(init, [this] {
            const std::vector<std::string> p_in = {"logits", "temp"};
            const std::vector<std::string> p_out = {"cand_val", "cand_idx", "part"};
            const std::vector<std::string> f_in = {
                "cand_val", "cand_idx", "part", "rng_key", "params_i", "params_f"};
            partial = mlx::core::fast::cuda_kernel(
                "mlxcel_topk_sample_partial_merge", p_in, p_out, partial_source(false));
            finish = mlx::core::fast::cuda_kernel(
                "mlxcel_topk_sample_finish_merge", f_in, {"token"}, finish_source(false));
            partial_sort = mlx::core::fast::cuda_kernel(
                "mlxcel_topk_sample_partial", p_in, p_out, partial_source(true));
            finish_sort = mlx::core::fast::cuda_kernel(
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
        .cuda = +[]() -> mlx::core::fast::CustomKernelFunction& {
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
    return mlxcel::has_kernel_port(topk_ports());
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
    const int splits = (vocab + TOPK_CHUNK - 1) / TOPK_CHUNK;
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
         {"SortSize", TOPK_CHUNK},
         {"K", k},
         {"LogitsType", logits.dtype()}},
        std::nullopt,
        false,
        {});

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
        {});
    return token[0];
}

} // namespace mlxcel::turbo
