// Copyright © 2025 Apple Inc.
// Modified from upstream MLX 5a48f9cc2631804ea985c4289e34f0b1e4f66c60 mlx/backend/cuda/cublas_utils.cpp
// Modified by mlxcel: thread-local cuBLASLt handle destruction takes the
// capture lifetime lock exclusively, so its context synchronization cannot
// invalidate a stream capture on another thread (lablup/mlxcel#3574).
// Modified by mlxcel: a dense GEMM with many rows takes its algorithm from a
// heuristic query at its row count rounded up to MLXCEL_CUBLAS_M_BUCKET, so
// prefill of a new prompt length reuses an already loaded kernel instead of
// paying cuBLASLt's first-shape cost (Gemma 4 sm_100 report, Step 59).

#include "mlx/backend/cuda/cublas_utils.h"
#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/utils.h"

#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace mlx::core {

namespace cublas_utils {

cublasLtMatrixLayout_t create_matrix_layout(
    cudaDataType_t type,
    uint64_t rows,
    uint64_t cols,
    bool transposed,
    int64_t ld,
    int32_t batch_count,
    int64_t batch_stride) {
  cublasLtMatrixLayout_t desc;
  if (transposed) {
    std::swap(rows, cols);
  }
  CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutCreate(&desc, type, rows, cols, ld));
  if (batch_count > 1) {
    CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutSetAttribute(
        desc,
        CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
        &batch_count,
        sizeof(int32_t)));
    CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutSetAttribute(
        desc,
        CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &batch_stride,
        sizeof(int64_t)));
  }
  return desc;
}

} // namespace cublas_utils

namespace {

auto& cublas_handles_cache() {
  struct CublasHandles {
    ~CublasHandles() {
      if (handle) {
        // cublasLtDestroy may synchronize the CUDA context and invalidate
        // another thread's stream capture, even in thread-local mode (#3574).
        std::unique_lock lock(cu::capture_lifetime_mutex());
        CHECK_CUBLAS_ERROR(cublasLtDestroy(handle));
        CHECK_CUBLAS_ERROR(cublasLtMatmulPreferenceDestroy(pref));
      }
    }
    cublasLtHandle_t handle{nullptr};
    cublasLtMatmulPreference_t pref{nullptr};
  };
  static thread_local std::vector<CublasHandles> cache(gpu::device_count());
  return cache;
}

auto get_cublas_handles(cu::Device& device) {
  auto& storage = cublas_handles_cache().at(device.cuda_device());
  if (!storage.handle) {
    // Create cublasLt handle.
    device.make_current();
    CHECK_CUBLAS_ERROR(cublasLtCreate(&storage.handle));
    // The recommended cublas workspace size is 4 MiB for pre-Hopper and 32
    // MiB for Hopper+:
    // https://docs.nvidia.com/cuda/cublas/#cublassetworkspace
    uint64_t MiB = 1024 * 1024;
    uint64_t workspace_size =
        device.compute_capability_major() >= 9 ? 32 * MiB : 4 * MiB;
    CHECK_CUBLAS_ERROR(cublasLtMatmulPreferenceCreate(&storage.pref));
    CHECK_CUBLAS_ERROR(cublasLtMatmulPreferenceSetAttribute(
        storage.pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspace_size,
        sizeof(uint64_t)));
  }
  return std::make_tuple(storage.handle, storage.pref);
}

} // namespace

namespace {

// cuBLASLt pays a one-time cost for every new problem shape it sees: the
// heuristic search, then loading the chosen kernel's module on first launch.
// On a B200 that was about 40 ms of idle GPU for each new prefill length of
// Gemma 4 31B, whose attention projections are bf16 GEMMs with M equal to
// the prompt length, and a server sees a new length on nearly every request.
//
// For M above the bucket width, query the heuristic as if M were rounded up
// to the next multiple of the bucket, keep the answer per bucket, and run the
// call at its real M with that algorithm once cublasLtMatmulAlgoCheck accepts
// it. Rows of a GEMM do not depend on each other, so the padding is only a
// planning device: nothing is padded in memory. Small M, the decode and
// batched-decode shapes, keeps its exact query, since there the algorithm
// choice (split-K, narrow tiles) changes with every row. 0 disables.
inline int64_t cublas_m_bucket() {
  static int64_t bucket = [] {
    const char* v = std::getenv("MLXCEL_CUBLAS_M_BUCKET");
    return v ? std::atoll(v) : int64_t{128};
  }();
  return bucket;
}

inline bool cublas_m_bucket_debug() {
  static bool on = [] {
    const char* v = std::getenv("MLXCEL_CUBLAS_M_BUCKET_DEBUG");
    return v && std::atoi(v) != 0;
  }();
  return on;
}

template <typename T>
T layout_attr(cublasLtMatrixLayout_t desc, cublasLtMatrixLayoutAttribute_t a) {
  T value{};
  size_t written = 0;
  CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutGetAttribute(
      desc, a, &value, sizeof(value), &written));
  return value;
}

template <typename T>
T desc_attr(cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t a) {
  T value{};
  size_t written = 0;
  CHECK_CUBLAS_ERROR(cublasLtMatmulDescGetAttribute(
      desc, a, &value, sizeof(value), &written));
  return value;
}

struct LayoutShape {
  uint32_t type;
  uint64_t rows;
  uint64_t cols;
  int64_t ld;
  int32_t order;
  int32_t batch;
};

LayoutShape layout_shape(cublasLtMatrixLayout_t desc) {
  return LayoutShape{
      layout_attr<uint32_t>(desc, CUBLASLT_MATRIX_LAYOUT_TYPE),
      layout_attr<uint64_t>(desc, CUBLASLT_MATRIX_LAYOUT_ROWS),
      layout_attr<uint64_t>(desc, CUBLASLT_MATRIX_LAYOUT_COLS),
      layout_attr<int64_t>(desc, CUBLASLT_MATRIX_LAYOUT_LD),
      layout_attr<int32_t>(desc, CUBLASLT_MATRIX_LAYOUT_ORDER),
      layout_attr<int32_t>(desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT)};
}

bool plain_dense_type(uint32_t t) {
  return t == CUDA_R_16F || t == CUDA_R_16BF || t == CUDA_R_32F;
}

template <typename T>
void append_key(std::string& key, const T& v) {
  key.append(reinterpret_cast<const char*>(&v), sizeof(v));
}

auto& cublas_bucket_cache() {
  static thread_local std::unordered_map<std::string, cublasLtMatmulHeuristicResult_t>
      cache;
  return cache;
}

// Fills |result| from the bucketed query and returns true, or returns false
// to leave the call to the exact-shape query.
bool bucketed_heuristic(
    cublasLtHandle_t handle_,
    cublasLtMatmulPreference_t pref_,
    cublasLtMatmulDesc_t matmul_desc_,
    cublasLtMatrixLayout_t a_desc_,
    cublasLtMatrixLayout_t b_desc_,
    cublasLtMatrixLayout_t c_desc_,
    cublasLtMatrixLayout_t out_desc_,
    uint64_t M_,
    uint64_t N_,
    bool has_c,
    cublasLtMatmulHeuristicResult_t& result) {
  int64_t step = cublas_m_bucket();
  if (step <= 0 || M_ <= static_cast<uint64_t>(step)) {
    return false;
  }
  // The row-major call is planned as its column-major transpose, so M is the
  // column count of the activation (b_desc_) and output layouts.
  LayoutShape act = layout_shape(b_desc_);
  LayoutShape wt = layout_shape(a_desc_);
  LayoutShape out = layout_shape(out_desc_);
  if (act.cols != M_ || out.cols != M_ || act.batch > 1 || out.batch > 1 ||
      wt.batch > 1 || act.order != CUBLASLT_ORDER_COL ||
      out.order != CUBLASLT_ORDER_COL || !plain_dense_type(act.type) ||
      !plain_dense_type(wt.type) || !plain_dense_type(out.type)) {
    return false;
  }
  LayoutShape cl{};
  if (has_c) {
    cl = layout_shape(c_desc_);
    if (cl.cols != M_ || cl.batch > 1 || cl.order != CUBLASLT_ORDER_COL ||
        !plain_dense_type(cl.type)) {
      return false;
    }
  }
  uint64_t bucket = (M_ + step - 1) / step * step;

  std::string key;
  append_key(key, handle_);
  append_key(key, desc_attr<int32_t>(matmul_desc_, CUBLASLT_MATMUL_DESC_COMPUTE_TYPE));
  append_key(key, desc_attr<int32_t>(matmul_desc_, CUBLASLT_MATMUL_DESC_SCALE_TYPE));
  append_key(key, desc_attr<int32_t>(matmul_desc_, CUBLASLT_MATMUL_DESC_TRANSA));
  append_key(key, desc_attr<int32_t>(matmul_desc_, CUBLASLT_MATMUL_DESC_TRANSB));
  append_key(key, desc_attr<uint32_t>(matmul_desc_, CUBLASLT_MATMUL_DESC_EPILOGUE));
  append_key(key, wt);
  append_key(key, act.type);
  append_key(key, act.rows);
  append_key(key, act.ld);
  append_key(key, out.type);
  append_key(key, out.rows);
  append_key(key, out.ld);
  append_key(key, has_c);
  if (has_c) {
    append_key(key, cl.type);
    append_key(key, cl.rows);
    append_key(key, cl.ld);
  }
  append_key(key, bucket);

  auto& cache = cublas_bucket_cache();
  auto it = cache.find(key);
  bool queried = it == cache.end();
  if (queried) {
    auto act_b = cublas_utils::create_matrix_layout(
        static_cast<cudaDataType_t>(act.type), act.rows, bucket, false, act.ld, 1, 0);
    auto out_b = cublas_utils::create_matrix_layout(
        static_cast<cudaDataType_t>(out.type), out.rows, bucket, false, out.ld, 1, 0);
    cublasLtMatrixLayout_t c_b = nullptr;
    if (has_c) {
      c_b = cublas_utils::create_matrix_layout(
          static_cast<cudaDataType_t>(cl.type), cl.rows, bucket, false, cl.ld, 1, 0);
    }
    cublasLtMatmulHeuristicResult_t found{};
    int ret = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        handle_,
        matmul_desc_,
        a_desc_,
        act_b,
        has_c ? c_b : out_b,
        out_b,
        pref_,
        1,
        &found,
        &ret);
    CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(act_b));
    CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(out_b));
    if (c_b) {
      CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(c_b));
    }
    if (st != CUBLAS_STATUS_SUCCESS || ret == 0) {
      found.state = CUBLAS_STATUS_NOT_SUPPORTED;
    }
    it = cache.emplace(std::move(key), found).first;
  }
  if (it->second.state != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  // The bucket's algorithm must also be valid at the real M (alignment,
  // tile constraints); a refusal falls back to the exact query.
  cublasLtMatmulHeuristicResult_t checked{};
  cublasStatus_t st = cublasLtMatmulAlgoCheck(
      handle_,
      matmul_desc_,
      a_desc_,
      b_desc_,
      has_c ? c_desc_ : out_desc_,
      out_desc_,
      &it->second.algo,
      &checked);
  if (cublas_m_bucket_debug()) {
    fprintf(
        stderr,
        "[mlxcel-cublas] M=%llu N=%llu bucket=%llu queried=%d check=%d ws=%zu\n",
        static_cast<unsigned long long>(M_),
        static_cast<unsigned long long>(N_),
        static_cast<unsigned long long>(bucket),
        static_cast<int>(queried),
        static_cast<int>(st),
        checked.workspaceSize);
  }
  if (st != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  result = checked;
  result.algo = it->second.algo;
  result.state = CUBLAS_STATUS_SUCCESS;
  return true;
}

} // namespace

void check_cublas_error(const char* name, cublasStatus_t err) {
  if (err != CUBLAS_STATUS_SUCCESS) {
    // TODO: Use cublasGetStatusString when it is widely available.
    throw std::runtime_error(
        fmt::format("{} failed with code: {}.", name, static_cast<int>(err)));
  }
}

void init_cublas_handles_cache() {
  cublas_handles_cache();
}

CublasMatmulBase::~CublasMatmulBase() {
  CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(a_desc_));
  CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(b_desc_));
  CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(c_desc_));
  CHECK_CUBLAS_ERROR(cublasLtMatrixLayoutDestroy(out_desc_));
  CHECK_CUBLAS_ERROR(cublasLtMatmulDescDestroy(matmul_desc_));
}

void CublasMatmulBase::init_base(
    cu::Device& device,
    cudaDataType_t scale_type,
    cublasComputeType_t compute_type,
    cudaDataType_t data_type,
    cudaDataType_t output_type,
    bool a_transposed,
    uint64_t a_rows,
    uint64_t a_cols,
    int64_t lda,
    bool b_transposed,
    uint64_t b_rows,
    uint64_t b_cols,
    int64_t ldb,
    int32_t batch_count,
    int64_t a_batch_stride,
    int64_t b_batch_stride) {
  M_ = a_rows;
  N_ = b_cols;
  scale_type_ = scale_type;
  std::tie(handle_, pref_) = get_cublas_handles(device);
  heuristic_.state = CUBLAS_STATUS_NOT_INITIALIZED;

  CHECK_CUBLAS_ERROR(
      cublasLtMatmulDescCreate(&matmul_desc_, compute_type, scale_type));

  // In cublasLt matrices use column-major layout, while it is possible to use
  // the CUBLASLT_ORDER_ROW option to switch to row-major layout, the bias
  // epilogue does not work with the option. So instead we swap A and B to make
  // cublasLt return the row-major result, which works because:
  // - the data of a matrix in row-major layout is identical to its transpose in
  //   column-major layout
  // - C^T = (A @ B)^T = B^T @ A^T
  cublasOperation_t a_op = b_transposed ? CUBLAS_OP_T : CUBLAS_OP_N;
  CHECK_CUBLAS_ERROR(cublasLtMatmulDescSetAttribute(
      matmul_desc_,
      CUBLASLT_MATMUL_DESC_TRANSA,
      &a_op,
      sizeof(cublasOperation_t)));
  cublasOperation_t b_op = a_transposed ? CUBLAS_OP_T : CUBLAS_OP_N;
  CHECK_CUBLAS_ERROR(cublasLtMatmulDescSetAttribute(
      matmul_desc_,
      CUBLASLT_MATMUL_DESC_TRANSB,
      &b_op,
      sizeof(cublasOperation_t)));

  a_desc_ = cublas_utils::create_matrix_layout(
      data_type,
      b_cols,
      b_rows,
      b_transposed,
      ldb,
      batch_count,
      b_batch_stride);
  b_desc_ = cublas_utils::create_matrix_layout(
      data_type,
      a_cols,
      a_rows,
      a_transposed,
      lda,
      batch_count,
      a_batch_stride);
  out_desc_ = cublas_utils::create_matrix_layout(
      output_type, b_cols, a_rows, false, b_cols, batch_count, b_cols * a_rows);
}

void CublasMatmulBase::execute_matmul(
    cu::CommandEncoder& encoder,
    void* out,
    const void* a,
    const void* b,
    const void* c,
    const void* alpha_ptr,
    const void* beta_ptr) {
  if (heuristic_.state != CUBLAS_STATUS_SUCCESS &&
      !bucketed_heuristic(
          handle_,
          pref_,
          matmul_desc_,
          a_desc_,
          b_desc_,
          c_desc_,
          out_desc_,
          M_,
          N_,
          c != nullptr,
          heuristic_)) {
    int ret = 0;
    CHECK_CUBLAS_ERROR(cublasLtMatmulAlgoGetHeuristic(
        handle_,
        matmul_desc_,
        a_desc_,
        b_desc_,
        c ? c_desc_ : out_desc_,
        out_desc_,
        pref_,
        1,
        &heuristic_,
        &ret));
    if (ret == 0) {
      throw std::runtime_error("Can not find algorithm for matmul.");
    }
  }

  void* workspace_ptr = allocate_workspace(encoder, heuristic_.workspaceSize);

  // Execute matmul
  auto capture = encoder.capture_context();
  CHECK_CUBLAS_ERROR(cublasLtMatmul(
      handle_,
      matmul_desc_,
      alpha_ptr,
      b, // a and b are swapped for row-major layout
      a_desc_,
      a,
      b_desc_,
      beta_ptr,
      c ? c : out,
      c ? c_desc_ : out_desc_,
      out,
      out_desc_,
      &heuristic_.algo,
      workspace_ptr,
      heuristic_.workspaceSize,
      encoder.stream()));
}

void CublasMatmulBase::set_bias(
    cu::CommandEncoder& encoder,
    const array& bias) {
  encoder.set_input_array(bias);
  cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
  CHECK_CUBLAS_ERROR(cublasLtMatmulDescSetAttribute(
      matmul_desc_,
      CUBLASLT_MATMUL_DESC_EPILOGUE,
      &epilogue,
      sizeof(epilogue)));
  auto* bias_ptr = gpu_ptr<void>(bias);
  CHECK_CUBLAS_ERROR(cublasLtMatmulDescSetAttribute(
      matmul_desc_,
      CUBLASLT_MATMUL_DESC_BIAS_POINTER,
      &bias_ptr,
      sizeof(bias_ptr)));
}

} // namespace mlx::core
