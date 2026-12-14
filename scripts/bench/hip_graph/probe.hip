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

// Standalone, intentionally independent of the production allocator and scheduler.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { hipError_t rc = (call); if (rc != hipSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(rc)); exit(1); } } while (0)

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

constexpr int nodes = 128;
constexpr int steps = 128;
struct Input { unsigned token, pos, key; };

__global__ void step(const Input* in, unsigned* kv, int stage) {
    int r = threadIdx.x;
    auto x = in[r];
    unsigned& slot = kv[r * steps + x.pos];
    slot = stage == 0 ? (x.token ^ x.key) : slot * 33u + stage;
}

int main() {
    int count = 0;
    auto status = hipGetDeviceCount(&count);
    if (status != hipSuccess || count == 0) {
        fprintf(stderr, "no HIP device: %s\n", hipGetErrorString(status));
        return 77;
    }
    hipStream_t s;
    CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    // The default (null) stream cannot enter thread-local capture. A refused
    // begin must leave ordinary work usable. Do this before any timed calls.
    auto bad = hipStreamBeginCapture(nullptr, hipStreamCaptureModeThreadLocal);
    if (bad == hipSuccess) {
        hipGraph_t unexpected = nullptr;
        CHECK(hipStreamEndCapture(nullptr, &unexpected));
        CHECK(hipGraphDestroy(unexpected));
        fprintf(stderr, "expected the default stream to reject capture\n");
        return 1;
    }
    fprintf(stderr, "negative control: %s\n", hipGetErrorName(bad));
    (void)hipGetLastError();
    puts("batch,round,nodes,steps,capture_us,free_delta_bytes,eager_us,replay_us,break_even_steps");
    for (int batch : {1, 4}) {
        Input *host, *device;
        unsigned *kv;
        size_t bytes = sizeof(Input) * batch;
        std::vector<unsigned> out(batch * steps);
        CHECK(hipHostMalloc(&host, bytes));
        CHECK(hipMalloc(&device, bytes));
        CHECK(hipMalloc(&kv, out.size() * sizeof(unsigned)));
        auto enqueue = [&] {
            for (int i = 0; i < nodes; ++i) {
                step<<<1, batch, 0, s>>>(device, kv, i);
            }
            CHECK(hipGetLastError());
        };
        auto execute = [&](hipGraphExec_t exec, int round, int iterations) {
            auto start = Clock::now();
            for (int j = 0; j < iterations; ++j) {
                for (int r = 0; r < batch; ++r) {
                    host[r] = {unsigned(j * 41 + r), unsigned(j), unsigned(round * 257 + j)};
                }
                CHECK(hipMemcpyAsync(device, host, bytes, hipMemcpyHostToDevice, s));
                if (exec) {
                    CHECK(hipGraphLaunch(exec, s));
                } else {
                    enqueue();
                }
                // Match one completion per step. Never overwrite pinned input in flight.
                CHECK(hipStreamSynchronize(s));
            }
            double us = elapsed(start) / iterations;
            CHECK(hipMemcpy(out.data(), kv, out.size() * sizeof(unsigned), hipMemcpyDeviceToHost));
            for (int r = 0; r < batch; ++r) {
                for (int j = 0; j < iterations; ++j) {
                    unsigned expected = (j * 41 + r) ^ (round * 257 + j);
                    for (int i = 1; i < nodes; ++i) expected = expected * 33u + i;
                    if (out[r * steps + j] != expected) {
                        fprintf(stderr, "stale output row %d step %d\n", r, j);
                        exit(1);
                    }
                }
            }
            return us;
        };
        execute(nullptr, 0, 8);
        for (int round = 1; round <= 5; ++round) {
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            size_t before, after, total;
            CHECK(hipMemGetInfo(&before, &total));
            auto start = Clock::now();
            auto begin = hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal);
            if (begin == hipErrorNotSupported) return 77;
            CHECK(begin);
            enqueue();
            CHECK(hipStreamEndCapture(s, &graph));
            CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            double capture = elapsed(start);
            CHECK(hipMemGetInfo(&after, &total));
            size_t actual = 0;
            CHECK(hipGraphGetNodes(graph, nullptr, &actual));
            if (actual != nodes) return 1;
            execute(exec, 0, 8);
            double times[2];
            for (int i = 0; i < 2; ++i) {
                int replay = (round + i) % 2;
                CHECK(hipMemsetAsync(kv, 0, out.size() * sizeof(unsigned), s));
                CHECK(hipStreamSynchronize(s));
                times[replay] = execute(replay ? exec : nullptr, round, steps);
            }
            double saved = times[0] - times[1];
            printf("%d,%d,%d,%d,%.3f,%lld,%.3f,%.3f,%d\n", batch, round, nodes, steps,
                   capture, (long long)before - (long long)after, times[0], times[1],
                   saved > 0 ? int(std::ceil(capture / saved)) : -1);
            // Simulate cancellation: discard the result but wait for the queued
            // launch before destroying the graph and returning its addresses.
            CHECK(hipGraphLaunch(exec, s));
            CHECK(hipStreamSynchronize(s));
            CHECK(hipGraphExecDestroy(exec));
            CHECK(hipGraphDestroy(graph));
        }
        CHECK(hipFree(kv));
        CHECK(hipFree(device));
        CHECK(hipHostFree(host));
    }
    CHECK(hipStreamDestroy(s));
}
