// Reduced reproducer for issue #3763: the llama-3.2-1b gate/up prefill
// projection on the batched hip path. [256, 2048] f16 activation by a
// [8192, 2048] f16 weight in checkpoint layout (contracting both last axes)
// into an f32 result.
func.func @main(%a: tensor<256x2048xf16>, %w: tensor<8192x2048xf16>) -> tensor<256x8192xf32> {
  %r = stablehlo.dot_general %a, %w, contracting_dims = [1] x [1] : (tensor<256x2048xf16>, tensor<8192x2048xf16>) -> tensor<256x8192xf32>
  return %r : tensor<256x8192xf32>
}
