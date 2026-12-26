// Copyright © 2025 Apple Inc.
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/device.h
// Modified by mlxcel: CaptureContext holds capture_lifetime_mutex shared for
// the whole capture, so handle teardown that synchronizes the context waits
// until no capture is open (lablup/mlxcel#3574). Step capture: between
// `begin_step_capture` and `end_step_capture` every commit is deferred, so
// the nodes of a whole eval land in one graph that is instantiated once and
// replayed with `launch_step_graph` (lablup/mlxcel#3668).

#pragma once

#include "mlx/array.h"
#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/lru_cache.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/stream.h"

#include <memory>
#include <shared_mutex>
#include <unordered_map>

namespace mlx::core::cu {

// Exclude synchronizing cuBLASLt, cuDNN and cuSOLVER handle teardown from
// active stream captures (#3574).
std::shared_mutex& capture_lifetime_mutex();

// Compute a key and updatability flag for a CUDA graph by walking its nodes.
std::pair<std::string, bool> subgraph_to_key(cudaGraph_t graph);

class Worker;

// [mlxcel] One captured eval (lablup/mlxcel#3668): the instantiated graph and
// the buffers its step allocated, held so no such address is handed out again
// while the graph can still be launched. Inputs keyed by device address (pool
// slabs, weights, step inputs) are not held; see step_graph.h.
struct StepGraphCapture {
  CudaGraphExec exec;
  std::vector<std::shared_ptr<array::Data>> held;
  int nodes{0};
};

class MLX_API CommandEncoder {
 public:
  struct CaptureContext {
    CaptureContext(CommandEncoder& enc);
    ~CaptureContext();
    CudaGraph graph;
    CommandEncoder& enc;
    bool discard{false};

   private:
    std::shared_lock<std::shared_mutex> capture_lock_;
  };
  struct ConcurrentContext {
    ConcurrentContext(CommandEncoder& enc);
    ~ConcurrentContext();
    CommandEncoder& enc;
  };

  explicit CommandEncoder(Device& d);
  ~CommandEncoder();

  CommandEncoder(const CommandEncoder&) = delete;
  CommandEncoder& operator=(const CommandEncoder&) = delete;

  CaptureContext capture_context() {
    return CaptureContext{*this};
  }
  ConcurrentContext concurrent_context() {
    return ConcurrentContext{*this};
  }

  void set_input_array(const array& arr);
  void set_output_array(const array& arr);

  template <typename F, typename... Params>
  void
  add_kernel_node(F* func, dim3 grid_dim, dim3 block_dim, Params&&... params) {
    add_kernel_node_ex(func, grid_dim, block_dim, {}, 0, params...);
  }

  template <typename F, typename... Params>
  void add_kernel_node_ex(
      F func,
      dim3 grid_dim,
      dim3 block_dim,
      dim3 cluster_dim,
      uint32_t smem_bytes,
      Params&&... params) {
    constexpr size_t num = sizeof...(Params);
    void* ptrs[num];
    size_t i = 0;
    ([&](auto&& p) { ptrs[i++] = static_cast<void*>(&p); }(
         std::forward<Params>(params)),
     ...);
    if constexpr (std::is_same_v<F, CUfunction>) {
      add_kernel_node_raw(
          func, grid_dim, block_dim, cluster_dim, smem_bytes, ptrs);
    } else {
      add_kernel_node_raw(
          reinterpret_cast<void*>(func),
          grid_dim,
          block_dim,
          cluster_dim,
          smem_bytes,
          ptrs);
    }
  }

  void add_kernel_node_raw(
      void* func,
      dim3 grid_dim,
      dim3 block_dim,
      dim3 cluster_dim,
      uint32_t smem_bytes,
      void** params);

  void add_kernel_node_raw(
      CUfunction func,
      dim3 grid_dim,
      dim3 block_dim,
      dim3 cluster_dim,
      uint32_t smem_bytes,
      void** params);

  void add_graph_node(cudaGraph_t child);
  void add_graph_node(
      cudaGraph_t child,
      const std::string& subgraph_key,
      bool is_updatable);

  void add_temporary(const array& arr) {
    temporaries_.push_back(arr.data_shared_ptr());
  }

  void add_completed_handler(std::function<void()> task);
  bool needs_commit();
  void commit();
  void synchronize();

  // [mlxcel] Step capture (lablup/mlxcel#3668). While a capture is open,
  // `commit` launches nothing and keeps the graph state, `needs_commit` is
  // false and `synchronize` throws: the nodes of everything evaluated in
  // between accumulate in one graph, and no input or temporary is released,
  // so no buffer is reused inside the graph. With CUDA graphs on, the nodes
  // get the dependencies the tracker derives across what would have been
  // commit boundaries. With `MLX_USE_CUDA_GRAPHS=0`, where kernels are
  // otherwise launched directly in stream order, each node depends on the
  // one before it, so the graph runs them in exactly that order.
  // `end_step_capture` instantiates that graph without launching it and
  // hands over the buffers; when it throws, the capture stays open with its
  // nodes intact. `abort_step_capture` launches what was captured once, so
  // arrays already marked evaluated hold their values, hands the buffers to
  // a completion handler behind that launch, and leaves capture mode. It
  // leaves the encoder clean even when it throws, and a throw means the
  // captured nodes may not have run.
  void begin_step_capture();
  StepGraphCapture end_step_capture();
  void abort_step_capture();
  bool step_capturing() const {
    return step_capture_;
  }
  // Commits anything pending, then launches the captured graph.
  void launch_step_graph(StepGraphCapture& capture);
#ifndef NDEBUG
  void verify_graph(const char* primitive_name);
#endif

  Device& device() {
    return device_;
  }

  CudaStream& stream() {
    return stream_;
  }

 private:
  cudaGraphNode_t add_kernel_node_raw(const cudaKernelNodeParams& params);
  CUgraphNode add_kernel_node_raw(const CUDA_KERNEL_NODE_PARAMS& params);

  struct GraphNode {
    cudaGraphNode_t node;
    // K = kernel
    // E = empty
    // () = subgraph (with metadata)
    // Symbols ':', '-' are reserved as separators
    std::string node_type;
    std::string id;
  };

  void commit_impl();
  void finish_graph_edges();
  void clear_graph_state();
  void insert_graph_dependencies(GraphNode node);
  void insert_graph_dependencies(std::vector<GraphNode> nodes);

  Device& device_;
  CudaStream stream_;
  CudaGraph graph_;
  std::shared_ptr<Worker> worker_;

  bool in_concurrent_{false};
  std::vector<cudaGraphNode_t> from_nodes_;
  std::vector<cudaGraphNode_t> to_nodes_;
  std::string graph_nodes_key_;
  std::string graph_deps_key_;
  std::vector<GraphNode> concurrent_nodes_;
  std::vector<std::shared_ptr<array::Data>> temporaries_;
  LRUCache<std::string, CudaGraphExec> graph_cache_;
  std::vector<std::uintptr_t> active_deps_;
  std::vector<std::uintptr_t> active_outputs_;
  std::unordered_map<std::uintptr_t, GraphNode> node_map_;
  std::vector<cudaGraphNode_t> roots_;
#ifndef NDEBUG
  std::vector<void*> registered_data_ptrs_;
#endif
  bool is_graph_updatable_{true};

  int node_count_{0};
  size_t bytes_in_graph_{0};
  int max_ops_per_graph_;
  int max_mb_per_graph_;

  bool force_single_root_;
  bool step_capture_{false};
  // Step capture without CUDA graphs: nodes form one chain in encode order.
  bool step_chain_{false};
  cudaGraphNode_t chain_tail_{nullptr};
  // [mlxcel] How far `finish_graph_edges` got on `graph_`, reset with the
  // graph state. CUDA rejects an edge that already exists, so a graph whose
  // edges were added is instantiated as it is, and one whose edges were
  // only partly added cannot be launched in order (lablup/mlxcel#3668).
  enum class GraphEdges { none, adding, added };
  GraphEdges graph_edges_{GraphEdges::none};
};

class MLX_API Device {
 public:
  explicit Device(int device);
  ~Device();

  Device(Device&&) = default;
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  // Make this device the current cuda device, this method is thread-safe.
  void make_current();

  int cuda_device() const {
    return device_;
  }
  int compute_capability_major() const {
    return compute_capability_major_;
  }
  int compute_capability_minor() const {
    return compute_capability_minor_;
  }
  bool concurrent_managed_access() const {
    return concurrent_managed_access_ == 1;
  }
  bool host_native_atomic() const {
    return host_native_atomic_ == 1;
  }
  bool managed_memory() const {
    return managed_memory_ == 1;
  }
  bool memory_pools() const {
    return memory_pools_ == 1;
  }
  // Largest dynamic shared memory a kernel can opt in to, in bytes.
  int max_shared_memory_per_block_optin() const {
    return max_shared_memory_per_block_optin_;
  }

 private:
  int device_;
  int compute_capability_major_;
  int compute_capability_minor_;
  int concurrent_managed_access_;
  int host_native_atomic_;
  int managed_memory_;
  int memory_pools_;
  int max_shared_memory_per_block_optin_;
  std::string device_name_;
};

MLX_API Device& device(int cuda_device);
MLX_API Device& device(mlx::core::Device d);
MLX_API CommandEncoder& get_command_encoder(Stream s);

std::unordered_map<int, CommandEncoder>& get_command_encoders();
std::unordered_map<int, CommandEncoder>& get_global_command_encoders();

} // namespace mlx::core::cu
