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

#pragma once

namespace mlxcel::turbo {

// Shares the Q/KV address calculations with CUDA. Each head uses one or two
// wave32s. Reproduce rms_norm.hip's four contiguous reads per logical lane,
// even when a physical wave must process several 128-channel groups.
inline constexpr const char* HEAD_NORM_ROPE_HIP_BODY = R"(
    constexpr unsigned threads = ThreadsPerHead;
    constexpr unsigned waves = threads / 32;
    constexpr unsigned groups_per_head = (Dim + 127) / 128;
    const unsigned group = threadIdx.x / threads;
    const unsigned lid = threadIdx.x % threads;
    const unsigned lane = lid % 32;
    __shared__ float partial[Hpb][groups_per_head];
    __shared__ float inverse[Hpb];
    __shared__ T normalized[Hpb][Dim];

    if (!VNorm && plain) {
        for (unsigned i = lid; i < Dim; i += threads) {
            dst[i] = src[i];
        }
        return;
    }

    for (unsigned g = lid / 32; g < groups_per_head; g += waves) {
        float sum = 0.0f;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned i = 128 * g + 4 * lane + j;
            if (i < Dim) {
                const float x = (float)src[i];
                sum += x * x;
            }
        }
        #pragma unroll
        for (int step = 16; step; step >>= 1) {
            sum += __shfl_xor(sum, step, 32);
        }
        if (!lane) {
            partial[group][g] = sum;
        }
    }
    __syncthreads();
    if (lid < 32) {
        float sum = lane < groups_per_head ? partial[group][lane] : 0.0f;
        #pragma unroll
        for (int step = 16; step; step >>= 1) {
            sum += __shfl_xor(sum, step, 32);
        }
        if (!lane) {
            inverse[group] = 1.0f / sqrtf(sum / (float)Dim + e);
        }
    }
    __syncthreads();
    for (unsigned i = lid; i < Dim; i += threads) {
        T x = (T)((float)src[i] * inverse[group]);
        // HIP RMSNorm rounds to T before the weight multiply.
        if (plain) {
            dst[i] = x;
        } else {
            x = w[i] * x;
            if (i < 2 * RopeHalf) {
                normalized[group][i] = x;
            } else {
                dst[i] = x;
            }
        }
    }
    if (plain) {
        return;
    }
    __syncthreads();
    // Follow fused_rope_append_hip.h's contraction order. The single-token
    // and multi-token reference kernels round different products first.
    {
    #pragma clang fp contract(off)
    for (unsigned i = lid; i < RopeHalf; i += threads) {
        float inv_freq;
        if constexpr (UseFreqs) {
            inv_freq = 1.0f / (float)freqs[i];
        } else {
            inv_freq = exp2f(-((float)i / (float)RopeHalf) * __int_as_float(Log2BaseBits));
        }
        const float theta = (__int_as_float(ScaleBits) *
            (float)(offsets[row] + (int)t)) * inv_freq;
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float a = (float)normalized[group][i];
        const float b = (float)normalized[group][i + RopeHalf];
        const bool single = gridDim.x == groups;
        const float x = single ? b : a;
        const float y = single ? cs : sn;
        const float z = single ? a * sn : b * cs;
        if constexpr (__is_same(T, __half)) {
            dst[i] = (T)((double)a * cs - (double)(b * sn));
            dst[i + RopeHalf] = (T)((double)x * y + (double)z);
        } else {
            dst[i] = (T)fmaf(a, cs, -(b * sn));
            dst[i + RopeHalf] = (T)fmaf(x, y, z);
        }
    }
    }
)";

} // namespace mlxcel::turbo
