// Copyright © 2025 Apple Inc.

#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/event.h"
#include "mlx/primitives.h"
#include "mlx/scheduler.h"

#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace mlx::core::gpu {

void init() {
  // Initialize the SELECTED default GPU's primary context — not device 0. On a
  // multi-GPU host, creating a context/queue on the other GPU (the APU) too is
  // what differs from HIP_VISIBLE_DEVICES, and that cross-device queue
  // coexistence is what wedges the discrete GPU's command queue over a TB5
  // link. Touch only the chosen device so the runtime behaves as if it were the
  // only one.
  auto d = mlx::core::default_device();
  if (d.type == mlx::core::Device::gpu) {
    (void)hipSetDevice(d.index);
    // Before the hipFree below or anything else can create a queue (#1876).
    rocm::ensure_device_flags(d.index);
  }
  hipFree(nullptr);
}

void new_stream(Stream s) {
  // Bind the stream's device FIRST (creates/selects its Device + context), then
  // warm the event pool on that device: creating the HipEvent before binding
  // would put it (and its queue interaction) on whatever device is current.
  // The encoder comes last: once it is open nothing here can throw and leave
  // it without the owner stream.cpp gives it.
  rocm::device(s.device).make_current();
  rocm::HipEvent(hipEventDefault);
  rocm::open_command_encoder(s);
}

void new_thread_unsafe_stream(Stream s) {
  new_stream(s);
}

// Ops whose kernels corrupt when batched into a multi-node HIP graph with
// neighbors (a ROCm CLR kernarg-pool interaction; found by per-op force-execute
// bisection). Isolate them: flush the graph before AND after so they run alone.
static bool is_graph_split_op(const char* name) {
  // Decode-mode keeps the whole forward in one graph, so Concatenate must be a
  // graph node (validated bit-identical via ExecUpdate), never a split point.
  if (rocm::graph_decode_mode())
    return false;
  return std::strcmp(name, "Concatenate") == 0;
}

void eval(array& arr, bool /* needs_fence */) {
  auto outputs = arr.outputs();
  auto& encoder = rocm::get_command_encoder(arr.primitive().stream());
  const bool split =
      rocm::use_hip_graphs() && is_graph_split_op(arr.primitive().name());
  if (split) {
    encoder.commit(); // flush ops accumulated before this one
  }
  // Bind the stream's device before eval_gpu so output buffers allocate on the
  // same device the kernels run on. Otherwise (multi-GPU) outputs land on
  // whatever device is current (often device 0) while kernels run on the
  // stream's device, stranding the model on the wrong GPU.
  encoder.device().make_current();
  if (rocm::use_hip_graphs()) {
    rocm::set_current_prim(arr.primitive().name());
  }
  {
    std::vector<array> inputs;
    if (arr.is_tracer()) {
      inputs = arr.inputs();
    }
    // What this primitive allocates (outputs, scratch such as the qmm
    // dequant weight) stays pinned until its batch completes; count it so the
    // eager path can bound it (lablup/mlxcel#2062).
    const size_t allocated_before = rocm::thread_allocated_bytes();
    try {
      arr.primitive().eval_gpu(arr.inputs(), outputs);
    } catch (...) {
      // A launch that threw (CHECK_HIP_ERROR) has been reported; clear the
      // thread's pending HIP error so the next primitive is not blamed for it.
      (void)hipGetLastError();
      throw;
    }
    // Kernels launched through hipLaunchKernelGGL or <<<>>> return nothing, so
    // a synchronous launch failure (bad block size, no code object for this
    // gfx) only reaches the thread's pending HIP error. Read it here, on the
    // launching thread, and throw it as this primitive's error instead of
    // letting the output be consumed unwritten (lablup/mlxcel#1804).
    encoder.check_launch(arr.primitive().name());
    encoder.add_batch_bytes(rocm::thread_allocated_bytes() - allocated_before);
  }
  // The kernel is queued, so a later failure must not run it again. MLX's
  // eval_impl leaves this to the backend since ml-explore/mlx de54280a.
  arr.set_status(array::Status::evaluated);
  for (auto& sib : arr.siblings()) {
    sib.set_status(array::Status::evaluated);
  }

  for (auto& in : arr.inputs()) {
    if (in.data_shared_ptr() != arr.data_shared_ptr()) {
      encoder.add_temporary(in);
    }
  }
  for (auto& s : arr.siblings()) {
    encoder.add_temporary(s);
  }

  if (rocm::use_hip_graphs()) {
    auto& stream = arr.primitive().stream();
    if (split || encoder.needs_commit()) {
      auto active = std::make_shared<scheduler::ActiveTask>(stream);
      encoder.add_completed_handler([active]() { active->done(); });
      encoder.commit();
    }
  } else {
    encoder.maybe_commit();
  }
}

namespace {

// Ends the calling thread's borrow of |s| on return, throw included: finalize
// and synchronize leave no open batch and are the last use of the encoder in
// an eval, so a stream whose thread has exited may give its encoder away.
// If Event::signal throws in eval's epilogue, MLX skips finalize for the streams
// after it and their borrows stay open until this thread next finalizes them or
// exits. It throws when the device has failed or an event cannot be created.
struct EndBorrow {
  Stream s;
  ~EndBorrow() {
    rocm::end_encoder_borrow(s);
  }
};

} // namespace

void finalize(Stream s) {
  EndBorrow end{s};
  rocm::get_command_encoder(s).commit_and_throttle();
}

void synchronize(Stream s) {
  EndBorrow end{s};
  rocm::get_command_encoder(s).synchronize();
}

void clear_streams() {
  rocm::clear_all_encoders();
}

} // namespace mlx::core::gpu

// --- GPU memcpy for direct KV cache writes ---
extern "C" void mlx_gpu_memcpy_async(void* dst, const void* src, size_t bytes) {
  // Use the SELECTED default device's stream, not Device::gpu (which is the
  // device TYPE = gpu index 0). On a multi-GPU box, --device 1 would otherwise
  // memcpy KV data on device 0's stream while the data lives on device 1.
  auto& enc = mlx::core::rocm::get_command_encoder(
      mlx::core::default_stream(mlx::core::default_device()));
  enc.launch_kernel([=](hipStream_t stream) {
    (void)hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
  });
}

// --- Arena + Graph wrappers (called from engine code without HIP headers) ---
namespace mlx::core {

void gpu_set_graph_decode_mode(bool v) {
  rocm::set_graph_decode_mode(v);
}

} // namespace mlx::core
