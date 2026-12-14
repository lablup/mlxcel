// Copyright 2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Bf = __hip_bfloat16;
using F8 = __hip_fp8_e4m3;
constexpr int N = 21504, K = 5376, W = N * K;
constexpr uint64_t limit = 32u << 20;
constexpr float xscale = 1.f / 64, wscale = 1.f / 1024;
static_assert(sizeof(Bf) == 2 && sizeof(F8) == 1);

#define CHECK(call)                                                        \
  do {                                                                     \
    auto status_ = (call);                                                 \
    if (status_ != 0)                                                      \
      throw std::runtime_error(std::string(#call) +                        \
                               " status=" + std::to_string(int(status_))); \
  } while (0)

bool usable(int count, const hipblasLtMatmulHeuristicResult_t& result) {
  return count == 1 && result.state == HIPBLAS_STATUS_SUCCESS &&
         result.workspaceSize <= limit;
}

// Column-major [N,M] aliases the requested contiguous row-major [M,N].
struct Plan {
  hipblasLtMatmulDesc_t op{};
  hipblasLtMatrixLayout_t a{}, b{}, c{};
  hipblasLtMatmulPreference_t pref{};
  hipblasLtMatmulHeuristicResult_t result{};
  bool probe(hipblasLtHandle_t h, int m, hipDataType type) {
    CHECK(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    int32_t t = HIPBLAS_OP_T, n = HIPBLAS_OP_N;
    CHECK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &t,
                                          sizeof(t)));
    CHECK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &n,
                                          sizeof(n)));
    CHECK(hipblasLtMatrixLayoutCreate(&a, type, K, N, K));
    CHECK(hipblasLtMatrixLayoutCreate(&b, type, K, m, K));
    CHECK(hipblasLtMatrixLayoutCreate(&c, HIP_R_16BF, N, m, N));
    CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    CHECK(hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit,
        sizeof(limit)));
    int count = 0;
    CHECK(hipblasLtMatmulAlgoGetHeuristic(h, op, a, b, c, c, pref, 1, &result,
                                          &count));
    return usable(count, result);
  }
  ~Plan() {
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);
    if (c) hipblasLtMatrixLayoutDestroy(c);
    if (b) hipblasLtMatrixLayoutDestroy(b);
    if (a) hipblasLtMatrixLayoutDestroy(a);
    if (op) hipblasLtMatmulDescDestroy(op);
  }
};

struct Fixture {
  float global{};
  std::vector<F8> scales;
  std::vector<uint8_t> packed;
  explicit Fixture(const char* path) : scales(W / 16), packed(W / 2) {
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(&global), 4);
    f.read(reinterpret_cast<char*>(scales.data()), scales.size());
    f.read(reinterpret_cast<char*>(packed.data()), packed.size());
    if (!f || f.peek() != EOF || !std::isfinite(global) || global <= 0)
      throw std::runtime_error("invalid gate fixture");
    for (auto s : scales)
      if (!std::isfinite(float(s)) || float(s) < 0)
        throw std::runtime_error("invalid NVFP4 scale");
  }
};

__host__ __device__ float unpack(int i, const uint8_t* q, const F8* s,
                                 float global) {
  const float table[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  int v = (q[i / 2] >> (4 * (i & 1))) & 15;
  return (v & 8 ? -1 : 1) * table[v & 7] * float(s[i / 16]) * global;
}

std::vector<Bf> inputs(int m) {
  std::mt19937 rng(3998);
  std::normal_distribution<float> normal;
  std::vector<Bf> x(m * K);
  for (int i = 0; i < m * K; ++i) x[i] = Bf(i % 997 == 0 ? 12.f : normal(rng));
  return x;
}

struct Counts {
  int saturation{}, underflow{}, nonfinite{};
  float cast(float x, float scale) {
    if (!std::isfinite(x)) {
      ++nonfinite;
      return 0;
    }
    float y = float(F8(x / scale)) * scale;
    saturation += std::abs(x / scale) > 448;
    underflow += x != 0 && y == 0;
    nonfinite += !std::isfinite(y);
    return y;
  }
  void print(const char* name) const {
    printf("%s saturation=%d underflow=%d nonfinite=%d\n", name, saturation,
           underflow, nonfinite);
  }
};

void errors(const std::vector<Bf>& a, const std::vector<Bf>& b, int n) {
  std::vector<float> diff;
  int changed = 0;
  for (size_t r = 0; r < a.size(); r += n) {
    size_t ia = r, ib = r;
    for (size_t i = r; i < r + n; ++i) {
      const float err = std::abs(float(a[i]) - float(b[i]));
      if (!std::isfinite(err)) throw std::runtime_error("nonfinite projection");
      diff.push_back(err);
      if (float(a[i]) > float(a[ia])) ia = i;
      if (float(b[i]) > float(b[ib])) ib = i;
    }
    changed += ia != ib;
  }
  std::sort(diff.begin(), diff.end());
  printf(
      "rows=%zu columns=%d abs_p50=%g abs_p99=%g abs_max=%g "
      "changed_max_channel=%d\n",
      a.size() / n, n, diff[diff.size() / 2], diff[diff.size() * 99 / 100],
      diff.back(), changed);
}

// Host arithmetic control. This never dispatches a GPU kernel.
void control(const Fixture& f) {
  constexpr int m = 16, n = 256;
  auto x = inputs(m);
  std::vector<float> xf(m * K);
  std::vector<Bf> a(m * n), b(m * n);
  Counts cx, cw;
  for (int i = 0; i < m * K; ++i) xf[i] = cx.cast(float(x[i]), xscale);
  std::vector<float> wf(K), wb(K);
  for (int j = 0; j < n; ++j) {
    for (int k = 0; k < K; ++k) {
      float w = unpack(j * K + k, f.packed.data(), f.scales.data(), f.global);
      wb[k] = float(Bf(w));
      wf[k] = cw.cast(w, wscale);
    }
    for (int i = 0; i < m; ++i) {
      float sa = 0, sb = 0;
      for (int k = 0; k < K; ++k) {
        sa += wb[k] * float(x[i * K + k]);
        sb += wf[k] * xf[i * K + k];
      }
      a[i * n + j] = Bf(sa);
      b[i * n + j] = Bf(sb);
    }
  }
  cx.print("host_x");
  cw.print("host_w");
  errors(a, b, n);
}

bool eligible(const std::string& arch, bool bf, bool fp) {
  return (arch == "gfx1200" || arch == "gfx1201") && bf && fp;
}

void self_test() {
  hipblasLtMatmulHeuristicResult_t fake{};
  fake.state = HIPBLAS_STATUS_NOT_SUPPORTED;
  if (usable(1, fake)) throw std::runtime_error("failed heuristic accepted");
  fake.state = HIPBLAS_STATUS_SUCCESS;
  fake.workspaceSize = limit + 1;
  if (usable(1, fake)) throw std::runtime_error("oversized workspace accepted");
  fake.workspaceSize = 0;
  if (usable(0, fake) || !usable(1, fake))
    throw std::runtime_error("bad heuristic count");
  Counts c;
  if (eligible("gfx1151", true, true) || eligible("gfx1201", true, false) ||
      eligible("gfx1200", false, true) || !eligible("gfx1201", true, true) ||
      c.cast(449, 1) != 448 || c.cast(-448, 1) != -448 ||
      c.cast(1.0625f, 1) != 1 || c.cast(0x1p-10f, 1) != 0 ||
      c.cast(0x1p-9f, 1) != 0x1p-9f || c.cast(INFINITY, 1) != 0 ||
      c.saturation != 1 || c.underflow != 1 || c.nonfinite != 1)
    throw std::runtime_error("capability or rounding check failed");
  puts("host self-test passed");
}

template <class T>
struct Buffer {
  T* p{};
  explicit Buffer(size_t n) {
    if (n) CHECK(hipMalloc(&p, n * sizeof(T)));
  }
  void upload(const std::vector<T>& host) {
    CHECK(hipMemcpy(p, host.data(), host.size() * sizeof(T),
                    hipMemcpyHostToDevice));
  }
  ~Buffer() {
    if (p) (void)hipFree(p);
  }
};

template <class T>
__global__ void dequant(const uint8_t* q, const F8* s, float global, T* dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < W) {
    float w = unpack(i, q, s, global);
    if constexpr (sizeof(T) == 1) w /= wscale;
    dst[i] = T(w);
  }
}

__global__ void convert(const Bf* x, F8* out, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = F8(float(x[i]) / xscale);
}

struct Events {
  hipEvent_t start{}, end{};
  void init() {
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&end));
  }
  template <class Fn>
  float timed(Fn run) {
    CHECK(hipEventRecord(start));
    run();
    CHECK(hipGetLastError());
    CHECK(hipEventRecord(end));
    CHECK(hipEventSynchronize(end));
    float ms = 0;
    CHECK(hipEventElapsedTime(&ms, start, end));
    return ms * 1000;
  }
  ~Events() {
    if (start) (void)hipEventDestroy(start);
    if (end) (void)hipEventDestroy(end);
  }
};

struct Timing {
  float pack_and_run, reuse;
};

template <class T>
Timing trial(hipblasLtHandle_t h, Plan& plan, const Fixture& f,
             const std::vector<Bf>& x, std::vector<Bf>& y, bool report) {
  constexpr bool fp = sizeof(T) == 1;
  int count = int(x.size());
  size_t ws = plan.result.workspaceSize;
  Buffer<uint8_t> q(W / 2), scratch(ws);
  Buffer<F8> s(W / 16), xf(fp ? count : 0);
  Buffer<T> w(W);
  Buffer<Bf> xb(count), out(y.size());
  q.upload(f.packed);
  s.upload(f.scales);
  xb.upload(x);
  Events e;
  e.init();
  auto pack = [&] {
    dequant<T><<<(W + 255) / 256, 256>>>(q.p, s.p, f.global, w.p);
  };
  auto run = [&] {
    if constexpr (fp) convert<<<(count + 255) / 256, 256>>>(xb.p, xf.p, count);
    float alpha = fp ? xscale * wscale : 1.f, beta = 0;
    const void* activation = fp ? (void*)xf.p : (void*)xb.p;
    CHECK(hipblasLtMatmul(h, plan.op, &alpha, w.p, plan.a, activation, plan.b,
                          &beta, out.p, plan.c, out.p, plan.c,
                          &plan.result.algo, scratch.p, ws, nullptr));
  };
  float first = e.timed([&] {
    pack();
    run();
  });
  float warm = e.timed(run);
  CHECK(
      hipMemcpy(y.data(), out.p, y.size() * sizeof(Bf), hipMemcpyDeviceToHost));
  if (report) {
    size_t peak = W / 2 + W / 16 + W * sizeof(T) + (2 + int(fp)) * count +
                  2 * y.size() + ws;
    printf(
        "type=%s workspace=%zu buffer_bytes=%zu pack_plus_run_us=%g "
        "reuse_us=%g\n",
        fp ? "e4m3" : "bf16", ws, peak, first, warm);
  }
  return {first, warm};
}

void bench(hipblasLtHandle_t h, int m, Plan& bf, Plan& fp, const char* path) {
  Fixture f(path);
  auto x = inputs(m);
  Counts cx, cw;
  for (auto v : x) cx.cast(float(v), xscale);
  for (int i = 0; i < W; ++i)
    cw.cast(unpack(i, f.packed.data(), f.scales.data(), f.global), wscale);
  cx.print("x");
  cw.print("w");
  if (cx.nonfinite || cw.nonfinite) throw std::runtime_error("nonfinite input");
  std::vector<Bf> a(m * N), b(m * N);
  std::vector<float> packed[2], reuse[2];
  for (int pair = 0; pair <= 5; ++pair) {
    for (int side = 0; side < 2; ++side) {
      int use_fp = side ^ (pair & 1);
      Timing us = use_fp ? trial<F8>(h, fp, f, x, b, pair != 0)
                         : trial<Bf>(h, bf, f, x, a, pair != 0);
      if (pair) {
        packed[use_fp].push_back(us.pack_and_run);
        reuse[use_fp].push_back(us.reuse);
      }
    }
    if (!pair) errors(a, b, N);
  }
  for (int i : {0, 1}) {
    auto& v = reuse[i];
    auto& w = packed[i];
    std::sort(w.begin(), w.end());
    std::sort(v.begin(), v.end());
    printf("type=%s pack_plus_run_us_median=%g min=%g max=%g\n",
           i ? "e4m3" : "bf16", w[2], w.front(), w.back());
    printf("type=%s reuse_us_median=%g min=%g max=%g\n", i ? "e4m3" : "bf16",
           v[2], v.front(), v.back());
  }
}

struct Handle {
  hipblasLtHandle_t h{};
  ~Handle() {
    if (h) hipblasLtDestroy(h);
  }
};

int main(int argc, char** argv) try {
  std::string arg = argc >= 2 ? argv[1] : "";
  if (argc == 2 && arg == "--self-test") {
    self_test();
    return 0;
  }
  if (argc == 3 && arg == "--host-control") {
    control(Fixture(argv[2]));
    return 0;
  }
  bool measure = argc == 3 && arg == "--benchmark";
  if (!measure && !(argc == 2 && arg == "--probe"))
    throw std::runtime_error(
        "use --self-test, --probe, --host-control FILE or --benchmark FILE");
  hipDeviceProp_t props{};
  CHECK(hipGetDeviceProperties(&props, 0));
  std::string arch = props.gcnArchName;
  arch = arch.substr(0, arch.find(':'));
  int runtime = 0, version = 0;
  CHECK(hipRuntimeGetVersion(&runtime));
  Handle lt;
  CHECK(hipblasLtCreate(&lt.h));
  CHECK(hipblasLtGetVersion(lt.h, &version));
  printf("arch=%s hip=%d hipblaslt=%d N=%d K=%d TN BF16_output FP32_compute\n",
         arch.c_str(), runtime, version, N, K);
  for (int m : {1, 8, 64, 128, 512, 2048}) {
    Plan bf, fp;
    bool b = bf.probe(lt.h, m, HIP_R_16BF);
    bool f = fp.probe(lt.h, m, HIP_R_8F_E4M3);
    bool ok = eligible(arch, b, f);
    printf("M=%d bf16=%d e4m3=%d %s\n", m, b, f, ok ? "eligible" : "SKIP");
    if (ok && measure) bench(lt.h, m, bf, fp, argv[2]);
  }
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "probe failed: %s\n", e.what());
  return 1;
}
