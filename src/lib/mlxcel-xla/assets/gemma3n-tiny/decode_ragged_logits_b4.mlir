module @decode_step {
  func.func public @main(%arg0: tensor<12x8xf32> loc("model.language_model.embed_tokens.weight"), %arg1: tensor<10x8xf32> loc("model.language_model.embed_tokens_per_layer.weight"), %arg2: tensor<8x8xf32> loc("model.language_model.per_layer_model_projection.weight"), %arg3: tensor<2xf32> loc("model.language_model.per_layer_projection_norm.weight"), %arg4: tensor<8xf32> loc("model.language_model.norm.weight"), %arg5: tensor<8x8xf32> loc("model.language_model.altup_projections.0.weight"), %arg6: tensor<8x8xf32> loc("model.language_model.altup_unembed_projections.0.weight"), %arg7: tensor<8xf32> loc("model.language_model.layers.0.altup.correct_output_scale"), %arg8: tensor<2x2xf32> loc("model.language_model.layers.0.altup.correction_coefs.weight"), %arg9: tensor<2x8xf32> loc("model.language_model.layers.0.altup.modality_router.weight"), %arg10: tensor<8xf32> loc("model.language_model.layers.0.altup.router_norm.weight"), %arg11: tensor<4x2xf32> loc("model.language_model.layers.0.altup.prediction_coefs.weight"), %arg12: tensor<2x8xf32> loc("model.language_model.layers.0.laurel.linear_left.weight"), %arg13: tensor<8x2xf32> loc("model.language_model.layers.0.laurel.linear_right.weight"), %arg14: tensor<8xf32> loc("model.language_model.layers.0.laurel.post_laurel_norm.weight"), %arg15: tensor<8xf32> loc("model.language_model.layers.0.input_layernorm.weight"), %arg16: tensor<8xf32> loc("model.language_model.layers.0.post_attention_layernorm.weight"), %arg17: tensor<8xf32> loc("model.language_model.layers.0.pre_feedforward_layernorm.weight"), %arg18: tensor<8xf32> loc("model.language_model.layers.0.post_feedforward_layernorm.weight"), %arg19: tensor<8x8xf32> loc("model.language_model.layers.0.self_attn.q_proj.weight"), %arg20: tensor<4x8xf32> loc("model.language_model.layers.0.self_attn.k_proj.weight"), %arg21: tensor<4x8xf32> loc("model.language_model.layers.0.self_attn.v_proj.weight"), %arg22: tensor<8x8xf32> loc("model.language_model.layers.0.self_attn.o_proj.weight"), %arg23: tensor<4xf32> loc("model.language_model.layers.0.self_attn.q_norm.weight"), %arg24: tensor<4xf32> loc("model.language_model.layers.0.self_attn.k_norm.weight"), %arg25: tensor<12x8xf32> loc("model.language_model.layers.0.mlp.gate_proj.weight"), %arg26: tensor<12x8xf32> loc("model.language_model.layers.0.mlp.up_proj.weight"), %arg27: tensor<8x12xf32> loc("model.language_model.layers.0.mlp.down_proj.weight"), %arg28: tensor<2x8xf32> loc("model.language_model.layers.0.per_layer_input_gate.weight"), %arg29: tensor<8x2xf32> loc("model.language_model.layers.0.per_layer_projection.weight"), %arg30: tensor<8xf32> loc("model.language_model.layers.0.post_per_layer_input_norm.weight"), %arg31: tensor<8xf32> loc("model.language_model.layers.1.altup.correct_output_scale"), %arg32: tensor<2x2xf32> loc("model.language_model.layers.1.altup.correction_coefs.weight"), %arg33: tensor<2x8xf32> loc("model.language_model.layers.1.altup.modality_router.weight"), %arg34: tensor<8xf32> loc("model.language_model.layers.1.altup.router_norm.weight"), %arg35: tensor<4x2xf32> loc("model.language_model.layers.1.altup.prediction_coefs.weight"), %arg36: tensor<2x8xf32> loc("model.language_model.layers.1.laurel.linear_left.weight"), %arg37: tensor<8x2xf32> loc("model.language_model.layers.1.laurel.linear_right.weight"), %arg38: tensor<8xf32> loc("model.language_model.layers.1.laurel.post_laurel_norm.weight"), %arg39: tensor<8xf32> loc("model.language_model.layers.1.input_layernorm.weight"), %arg40: tensor<8xf32> loc("model.language_model.layers.1.post_attention_layernorm.weight"), %arg41: tensor<8xf32> loc("model.language_model.layers.1.pre_feedforward_layernorm.weight"), %arg42: tensor<8xf32> loc("model.language_model.layers.1.post_feedforward_layernorm.weight"), %arg43: tensor<8x8xf32> loc("model.language_model.layers.1.self_attn.q_proj.weight"), %arg44: tensor<4x8xf32> loc("model.language_model.layers.1.self_attn.k_proj.weight"), %arg45: tensor<4x8xf32> loc("model.language_model.layers.1.self_attn.v_proj.weight"), %arg46: tensor<8x8xf32> loc("model.language_model.layers.1.self_attn.o_proj.weight"), %arg47: tensor<4xf32> loc("model.language_model.layers.1.self_attn.q_norm.weight"), %arg48: tensor<4xf32> loc("model.language_model.layers.1.self_attn.k_norm.weight"), %arg49: tensor<12x8xf32> loc("model.language_model.layers.1.mlp.gate_proj.weight"), %arg50: tensor<12x8xf32> loc("model.language_model.layers.1.mlp.up_proj.weight"), %arg51: tensor<8x12xf32> loc("model.language_model.layers.1.mlp.down_proj.weight"), %arg52: tensor<2x8xf32> loc("model.language_model.layers.1.per_layer_input_gate.weight"), %arg53: tensor<8x2xf32> loc("model.language_model.layers.1.per_layer_projection.weight"), %arg54: tensor<8xf32> loc("model.language_model.layers.1.post_per_layer_input_norm.weight"), %arg55: tensor<8xf32> loc("model.language_model.layers.2.altup.correct_output_scale"), %arg56: tensor<2x2xf32> loc("model.language_model.layers.2.altup.correction_coefs.weight"), %arg57: tensor<2x8xf32> loc("model.language_model.layers.2.altup.modality_router.weight"), %arg58: tensor<8xf32> loc("model.language_model.layers.2.altup.router_norm.weight"), %arg59: tensor<4x2xf32> loc("model.language_model.layers.2.altup.prediction_coefs.weight"), %arg60: tensor<2x8xf32> loc("model.language_model.layers.2.laurel.linear_left.weight"), %arg61: tensor<8x2xf32> loc("model.language_model.layers.2.laurel.linear_right.weight"), %arg62: tensor<8xf32> loc("model.language_model.layers.2.laurel.post_laurel_norm.weight"), %arg63: tensor<8xf32> loc("model.language_model.layers.2.input_layernorm.weight"), %arg64: tensor<8xf32> loc("model.language_model.layers.2.post_attention_layernorm.weight"), %arg65: tensor<8xf32> loc("model.language_model.layers.2.pre_feedforward_layernorm.weight"), %arg66: tensor<8xf32> loc("model.language_model.layers.2.post_feedforward_layernorm.weight"), %arg67: tensor<8x8xf32> loc("model.language_model.layers.2.self_attn.q_proj.weight"), %arg68: tensor<8x8xf32> loc("model.language_model.layers.2.self_attn.o_proj.weight"), %arg69: tensor<4xf32> loc("model.language_model.layers.2.self_attn.q_norm.weight"), %arg70: tensor<12x8xf32> loc("model.language_model.layers.2.mlp.gate_proj.weight"), %arg71: tensor<12x8xf32> loc("model.language_model.layers.2.mlp.up_proj.weight"), %arg72: tensor<8x12xf32> loc("model.language_model.layers.2.mlp.down_proj.weight"), %arg73: tensor<2x8xf32> loc("model.language_model.layers.2.per_layer_input_gate.weight"), %arg74: tensor<8x2xf32> loc("model.language_model.layers.2.per_layer_projection.weight"), %arg75: tensor<8xf32> loc("model.language_model.layers.2.post_per_layer_input_norm.weight"), %arg76: tensor<8xf32> loc("model.language_model.layers.3.altup.correct_output_scale"), %arg77: tensor<2x2xf32> loc("model.language_model.layers.3.altup.correction_coefs.weight"), %arg78: tensor<2x8xf32> loc("model.language_model.layers.3.altup.modality_router.weight"), %arg79: tensor<8xf32> loc("model.language_model.layers.3.altup.router_norm.weight"), %arg80: tensor<4x2xf32> loc("model.language_model.layers.3.altup.prediction_coefs.weight"), %arg81: tensor<2x8xf32> loc("model.language_model.layers.3.laurel.linear_left.weight"), %arg82: tensor<8x2xf32> loc("model.language_model.layers.3.laurel.linear_right.weight"), %arg83: tensor<8xf32> loc("model.language_model.layers.3.laurel.post_laurel_norm.weight"), %arg84: tensor<8xf32> loc("model.language_model.layers.3.input_layernorm.weight"), %arg85: tensor<8xf32> loc("model.language_model.layers.3.post_attention_layernorm.weight"), %arg86: tensor<8xf32> loc("model.language_model.layers.3.pre_feedforward_layernorm.weight"), %arg87: tensor<8xf32> loc("model.language_model.layers.3.post_feedforward_layernorm.weight"), %arg88: tensor<8x8xf32> loc("model.language_model.layers.3.self_attn.q_proj.weight"), %arg89: tensor<8x8xf32> loc("model.language_model.layers.3.self_attn.o_proj.weight"), %arg90: tensor<4xf32> loc("model.language_model.layers.3.self_attn.q_norm.weight"), %arg91: tensor<12x8xf32> loc("model.language_model.layers.3.mlp.gate_proj.weight"), %arg92: tensor<12x8xf32> loc("model.language_model.layers.3.mlp.up_proj.weight"), %arg93: tensor<8x12xf32> loc("model.language_model.layers.3.mlp.down_proj.weight"), %arg94: tensor<2x8xf32> loc("model.language_model.layers.3.per_layer_input_gate.weight"), %arg95: tensor<8x2xf32> loc("model.language_model.layers.3.per_layer_projection.weight"), %arg96: tensor<8xf32> loc("model.language_model.layers.3.post_per_layer_input_norm.weight"), %arg97: tensor<4xi32> loc("tokens"), %arg98: tensor<4xi32> loc("positions"), %arg99: tensor<4xi32> loc("real_len"), %arg100: tensor<4x2x4x1x4xf32> loc("kcache"), %arg101: tensor<4x2x4x1x4xf32> loc("vcache")) -> (tensor<4x12xf32>, tensor<4x2x4x1x4xf32>, tensor<4x2x4x1x4xf32>) {
    %0 = stablehlo.constant dense<0x3F350000> : tensor<f32>
    %1 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %2 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %3 = stablehlo.constant dense<0x358637BD> : tensor<f32>
    %4 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %5 = stablehlo.constant dense<0xF149F2CA> : tensor<f32>
    %6 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7 = stablehlo.constant dense<"0x0000803F0000803F0000803F0000803F40510A3FF8FF7F3F40510A3FF8FF7F3F3311D5BEDEFF7F3F3311D5BEDEFF7F3F26707DBFB5FF7F3F26707DBFB5FF7F3F"> : tensor<4x4xf32>
    %8 = stablehlo.constant dense<"0x00000000000000000000000000000000A46A573F6D12833AA46A573F6D12833AB7C7683F6912033BB7C7683F6912033BC381103E939B443BC381103E939B443B"> : tensor<4x4xf32>
    %9 = stablehlo.constant dense<"0x0000803F0000803F0000803F0000803F40510A3FB9FC7F3F40510A3FB9FC7F3F3311D5BEE5F27F3F3311D5BEE5F27F3F26707DBF83E27F3F26707DBF83E27F3F"> : tensor<4x4xf32>
    %10 = stablehlo.constant dense<"0x00000000000000000000000000000000A46A573F57D6233CA46A573F57D6233CB7C7683F3ED4A33CB7C7683F3ED4A33CC381103E20B9F53CC381103E20B9F53C"> : tensor<4x4xf32>
    %11 = stablehlo.slice %arg97 [0:1] : (tensor<4xi32>) -> tensor<1xi32>
    %12 = stablehlo.reshape %11 : (tensor<1xi32>) -> tensor<i32>
    %13 = stablehlo.slice %arg98 [0:1] : (tensor<4xi32>) -> tensor<1xi32>
    %14 = stablehlo.reshape %13 : (tensor<1xi32>) -> tensor<i32>
    %15 = stablehlo.slice %arg100 [0:1, 0:2, 0:4, 0:1, 0:4] : (tensor<4x2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %16 = stablehlo.reshape %15 : (tensor<1x2x4x1x4xf32>) -> tensor<2x4x1x4xf32>
    %17 = stablehlo.slice %arg101 [0:1, 0:2, 0:4, 0:1, 0:4] : (tensor<4x2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %18 = stablehlo.reshape %17 : (tensor<1x2x4x1x4xf32>) -> tensor<2x4x1x4xf32>
    %19 = stablehlo.reshape %12 : (tensor<i32>) -> tensor<1xi32>
    %20 = stablehlo.reshape %19 : (tensor<1xi32>) -> tensor<1x1xi32>
    %21 = "stablehlo.gather"(%arg0, %20) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<12x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %22 = stablehlo.constant dense<0x40350000> : tensor<f32>
    %23 = stablehlo.broadcast_in_dim %22, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %24 = stablehlo.multiply %21, %23 : tensor<1x8xf32>
    %25 = stablehlo.convert %24 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %26 = stablehlo.convert %25 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %27 = stablehlo.constant dense<10> : tensor<i32>
    %28 = stablehlo.broadcast_in_dim %27, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %29 = stablehlo.constant dense<0> : tensor<i32>
    %30 = stablehlo.broadcast_in_dim %29, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %31 = stablehlo.compare GE, %19, %30, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %32 = stablehlo.compare LT, %19, %28, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %33 = stablehlo.select %31, %32, %31 : tensor<1xi1>, tensor<1xi1>
    %34 = stablehlo.select %33, %19, %30 : tensor<1xi1>, tensor<1xi32>
    %35 = stablehlo.reshape %34 : (tensor<1xi32>) -> tensor<1x1xi32>
    %36 = "stablehlo.gather"(%arg1, %35) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %37 = stablehlo.constant dense<0x3FB50000> : tensor<f32>
    %38 = stablehlo.broadcast_in_dim %37, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %39 = stablehlo.multiply %36, %38 : tensor<1x8xf32>
    %40 = stablehlo.convert %39 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %41 = stablehlo.convert %40 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %42 = stablehlo.convert %26 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %43 = stablehlo.convert %arg2 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %44 = stablehlo.dot_general %42, %43, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %45 = stablehlo.convert %44 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %46 = stablehlo.convert %45 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %47 = stablehlo.constant dense<0x3EB50000> : tensor<f32>
    %48 = stablehlo.broadcast_in_dim %47, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %49 = stablehlo.multiply %46, %48 : tensor<1x8xf32>
    %50 = stablehlo.convert %49 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %51 = stablehlo.convert %50 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %52 = stablehlo.reshape %51 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %53 = stablehlo.constant dense<0x40000000> : tensor<f32>
    %54 = stablehlo.broadcast_in_dim %53, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %55 = stablehlo.multiply %52, %52 : tensor<1x4x2xf32>
    %56 = stablehlo.reduce(%55 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x4x2xf32>, tensor<f32>) -> tensor<1x4xf32>
    %57 = stablehlo.divide %56, %54 : tensor<1x4xf32>
    %58 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %59 = stablehlo.add %57, %58 : tensor<1x4xf32>
    %60 = stablehlo.rsqrt %59 : tensor<1x4xf32>
    %61 = stablehlo.broadcast_in_dim %60, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<1x4x2xf32>
    %62 = stablehlo.multiply %52, %61 : tensor<1x4x2xf32>
    %63 = stablehlo.convert %62 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %64 = stablehlo.convert %63 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %65 = stablehlo.broadcast_in_dim %arg3, dims = [2] : (tensor<2xf32>) -> tensor<1x4x2xf32>
    %66 = stablehlo.multiply %64, %65 : tensor<1x4x2xf32>
    %67 = stablehlo.convert %66 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %68 = stablehlo.convert %67 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %69 = stablehlo.reshape %41 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %70 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x4x2xf32>
    %71 = stablehlo.add %68, %69 : tensor<1x4x2xf32>
    %72 = stablehlo.convert %71 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %73 = stablehlo.convert %72 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %74 = stablehlo.multiply %73, %70 : tensor<1x4x2xf32>
    %75 = stablehlo.convert %74 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %76 = stablehlo.convert %75 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %77 = stablehlo.multiply %26, %26 : tensor<1x8xf32>
    %78 = stablehlo.convert %77 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %79 = stablehlo.convert %78 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %80 = stablehlo.reduce(%79 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %81 = stablehlo.convert %80 : (tensor<1xf32>) -> tensor<1xbf16>
    %82 = stablehlo.convert %81 : (tensor<1xbf16>) -> tensor<1xf32>
    %83 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %84 = stablehlo.broadcast_in_dim %83, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %85 = stablehlo.divide %82, %84 : tensor<1xf32>
    %86 = stablehlo.convert %85 : (tensor<1xf32>) -> tensor<1xbf16>
    %87 = stablehlo.convert %86 : (tensor<1xbf16>) -> tensor<1xf32>
    %88 = stablehlo.sqrt %87 : tensor<1xf32>
    %89 = stablehlo.convert %88 : (tensor<1xf32>) -> tensor<1xbf16>
    %90 = stablehlo.convert %89 : (tensor<1xbf16>) -> tensor<1xf32>
    %91 = stablehlo.convert %26 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %92 = stablehlo.convert %arg5 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %93 = stablehlo.dot_general %91, %92, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %94 = stablehlo.convert %93 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %95 = stablehlo.convert %94 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %96 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %97 = stablehlo.broadcast_in_dim %96, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %98 = stablehlo.multiply %95, %95 : tensor<1x8xf32>
    %99 = stablehlo.convert %98 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %100 = stablehlo.convert %99 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %101 = stablehlo.reduce(%100 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %102 = stablehlo.convert %101 : (tensor<1xf32>) -> tensor<1xbf16>
    %103 = stablehlo.convert %102 : (tensor<1xbf16>) -> tensor<1xf32>
    %104 = stablehlo.divide %103, %97 : tensor<1xf32>
    %105 = stablehlo.convert %104 : (tensor<1xf32>) -> tensor<1xbf16>
    %106 = stablehlo.convert %105 : (tensor<1xbf16>) -> tensor<1xf32>
    %107 = stablehlo.sqrt %106 : tensor<1xf32>
    %108 = stablehlo.convert %107 : (tensor<1xf32>) -> tensor<1xbf16>
    %109 = stablehlo.convert %108 : (tensor<1xbf16>) -> tensor<1xf32>
    %110 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %111 = stablehlo.compare GT, %109, %110, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %112 = stablehlo.select %111, %109, %110 : tensor<1xi1>, tensor<1xf32>
    %113 = stablehlo.convert %112 : (tensor<1xf32>) -> tensor<1xbf16>
    %114 = stablehlo.convert %113 : (tensor<1xbf16>) -> tensor<1xf32>
    %115 = stablehlo.divide %90, %114 : tensor<1xf32>
    %116 = stablehlo.convert %115 : (tensor<1xf32>) -> tensor<1xbf16>
    %117 = stablehlo.convert %116 : (tensor<1xbf16>) -> tensor<1xf32>
    %118 = stablehlo.broadcast_in_dim %117, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %119 = stablehlo.multiply %95, %118 : tensor<1x8xf32>
    %120 = stablehlo.convert %119 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %121 = stablehlo.convert %120 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %122 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %123 = stablehlo.broadcast_in_dim %122, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %124 = stablehlo.multiply %26, %26 : tensor<1x8xf32>
    %125 = stablehlo.reduce(%124 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %126 = stablehlo.divide %125, %123 : tensor<1xf32>
    %127 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %128 = stablehlo.add %126, %127 : tensor<1xf32>
    %129 = stablehlo.rsqrt %128 : tensor<1xf32>
    %130 = stablehlo.broadcast_in_dim %129, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %131 = stablehlo.multiply %26, %130 : tensor<1x8xf32>
    %132 = stablehlo.convert %131 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %133 = stablehlo.convert %132 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %134 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %135 = stablehlo.multiply %133, %134 : tensor<1x8xf32>
    %136 = stablehlo.convert %135 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %137 = stablehlo.convert %136 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %138 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %139 = stablehlo.divide %137, %138 : tensor<1x8xf32>
    %140 = stablehlo.convert %139 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %141 = stablehlo.convert %140 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %142 = stablehlo.convert %141 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %143 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %144 = stablehlo.dot_general %142, %143, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %145 = stablehlo.convert %144 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %146 = stablehlo.convert %145 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %147 = stablehlo.tanh %146 : tensor<1x2xf32>
    %148 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %149 = stablehlo.broadcast_in_dim %148, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %150 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %151 = stablehlo.broadcast_in_dim %150, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %152 = stablehlo.compare GT, %arg11, %149, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %153 = stablehlo.select %152, %149, %arg11 : tensor<4x2xi1>, tensor<4x2xf32>
    %154 = stablehlo.compare LT, %153, %151, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %155 = stablehlo.select %154, %151, %153 : tensor<4x2xi1>, tensor<4x2xf32>
    %156 = stablehlo.dot_general %147, %155, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %157 = stablehlo.reshape %156 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %158 = stablehlo.transpose %157, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %159 = stablehlo.reshape %26 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %160 = stablehlo.reshape %121 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %161 = stablehlo.concatenate %159, %160, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %162 = stablehlo.transpose %161, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %163 = stablehlo.dot_general %162, %158, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %164 = stablehlo.transpose %163, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %165 = stablehlo.add %161, %164 : tensor<2x1x8xf32>
    %166 = stablehlo.convert %165 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %167 = stablehlo.convert %166 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %168 = stablehlo.slice %167 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %169 = stablehlo.reshape %168 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %170 = stablehlo.slice %167 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %171 = stablehlo.reshape %170 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %172 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %173 = stablehlo.broadcast_in_dim %172, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %174 = stablehlo.multiply %169, %169 : tensor<1x8xf32>
    %175 = stablehlo.reduce(%174 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %176 = stablehlo.divide %175, %173 : tensor<1xf32>
    %177 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %178 = stablehlo.add %176, %177 : tensor<1xf32>
    %179 = stablehlo.rsqrt %178 : tensor<1xf32>
    %180 = stablehlo.broadcast_in_dim %179, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %181 = stablehlo.multiply %169, %180 : tensor<1x8xf32>
    %182 = stablehlo.convert %181 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %183 = stablehlo.convert %182 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %184 = stablehlo.broadcast_in_dim %arg15, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %185 = stablehlo.multiply %183, %184 : tensor<1x8xf32>
    %186 = stablehlo.convert %185 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %187 = stablehlo.convert %186 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %188 = stablehlo.convert %187 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %189 = stablehlo.convert %arg12 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %190 = stablehlo.dot_general %188, %189, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %191 = stablehlo.convert %190 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %192 = stablehlo.convert %191 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %193 = stablehlo.convert %192 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %194 = stablehlo.convert %arg13 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %195 = stablehlo.dot_general %193, %194, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %196 = stablehlo.convert %195 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %197 = stablehlo.convert %196 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %198 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %199 = stablehlo.broadcast_in_dim %198, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %200 = stablehlo.multiply %197, %197 : tensor<1x8xf32>
    %201 = stablehlo.reduce(%200 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %202 = stablehlo.divide %201, %199 : tensor<1xf32>
    %203 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %204 = stablehlo.add %202, %203 : tensor<1xf32>
    %205 = stablehlo.rsqrt %204 : tensor<1xf32>
    %206 = stablehlo.broadcast_in_dim %205, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %207 = stablehlo.multiply %197, %206 : tensor<1x8xf32>
    %208 = stablehlo.convert %207 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %209 = stablehlo.convert %208 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %210 = stablehlo.broadcast_in_dim %arg14, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %211 = stablehlo.multiply %209, %210 : tensor<1x8xf32>
    %212 = stablehlo.convert %211 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %213 = stablehlo.convert %212 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %214 = stablehlo.add %187, %213 : tensor<1x8xf32>
    %215 = stablehlo.convert %214 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %216 = stablehlo.convert %215 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %217 = stablehlo.reshape %14 : (tensor<i32>) -> tensor<1xi32>
    %218 = stablehlo.convert %187 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %219 = stablehlo.convert %arg19 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %220 = stablehlo.dot_general %218, %219, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %221 = stablehlo.convert %220 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %222 = stablehlo.convert %221 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %223 = stablehlo.reshape %222 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %224 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %225 = stablehlo.broadcast_in_dim %224, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %226 = stablehlo.multiply %223, %223 : tensor<1x2x4xf32>
    %227 = stablehlo.reduce(%226 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %228 = stablehlo.divide %227, %225 : tensor<1x2xf32>
    %229 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %230 = stablehlo.add %228, %229 : tensor<1x2xf32>
    %231 = stablehlo.rsqrt %230 : tensor<1x2xf32>
    %232 = stablehlo.broadcast_in_dim %231, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %233 = stablehlo.multiply %223, %232 : tensor<1x2x4xf32>
    %234 = stablehlo.convert %233 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %235 = stablehlo.convert %234 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %236 = stablehlo.broadcast_in_dim %arg23, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %237 = stablehlo.multiply %235, %236 : tensor<1x2x4xf32>
    %238 = stablehlo.convert %237 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %239 = stablehlo.convert %238 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %240 = stablehlo.reshape %14 : (tensor<i32>) -> tensor<1xi32>
    %241 = stablehlo.reshape %240 : (tensor<1xi32>) -> tensor<1x1xi32>
    %242 = "stablehlo.gather"(%9, %241) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %243 = "stablehlo.gather"(%10, %241) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %244 = stablehlo.broadcast_in_dim %242, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %245 = stablehlo.broadcast_in_dim %243, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %246 = stablehlo.slice %239 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %247 = stablehlo.slice %239 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %248 = stablehlo.negate %247 : tensor<1x2x2xf32>
    %249 = stablehlo.concatenate %248, %246, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %250 = stablehlo.multiply %239, %244 : tensor<1x2x4xf32>
    %251 = stablehlo.multiply %249, %245 : tensor<1x2x4xf32>
    %252 = stablehlo.add %250, %251 : tensor<1x2x4xf32>
    %253 = stablehlo.convert %252 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %254 = stablehlo.convert %253 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %255 = stablehlo.convert %187 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %256 = stablehlo.convert %arg20 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %257 = stablehlo.dot_general %255, %256, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %258 = stablehlo.convert %257 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %259 = stablehlo.convert %258 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %260 = stablehlo.reshape %259 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %261 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %262 = stablehlo.broadcast_in_dim %261, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %263 = stablehlo.multiply %260, %260 : tensor<1x1x4xf32>
    %264 = stablehlo.reduce(%263 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %265 = stablehlo.divide %264, %262 : tensor<1x1xf32>
    %266 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %267 = stablehlo.add %265, %266 : tensor<1x1xf32>
    %268 = stablehlo.rsqrt %267 : tensor<1x1xf32>
    %269 = stablehlo.broadcast_in_dim %268, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %270 = stablehlo.multiply %260, %269 : tensor<1x1x4xf32>
    %271 = stablehlo.convert %270 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %272 = stablehlo.convert %271 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %273 = stablehlo.broadcast_in_dim %arg24, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %274 = stablehlo.multiply %272, %273 : tensor<1x1x4xf32>
    %275 = stablehlo.convert %274 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %276 = stablehlo.convert %275 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %277 = stablehlo.reshape %217 : (tensor<1xi32>) -> tensor<1x1xi32>
    %278 = "stablehlo.gather"(%9, %277) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %279 = "stablehlo.gather"(%10, %277) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %280 = stablehlo.broadcast_in_dim %278, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %281 = stablehlo.broadcast_in_dim %279, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %282 = stablehlo.slice %276 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %283 = stablehlo.slice %276 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %284 = stablehlo.negate %283 : tensor<1x1x2xf32>
    %285 = stablehlo.concatenate %284, %282, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %286 = stablehlo.multiply %276, %280 : tensor<1x1x4xf32>
    %287 = stablehlo.multiply %285, %281 : tensor<1x1x4xf32>
    %288 = stablehlo.add %286, %287 : tensor<1x1x4xf32>
    %289 = stablehlo.convert %288 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %290 = stablehlo.convert %289 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %291 = stablehlo.convert %187 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %292 = stablehlo.convert %arg21 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %293 = stablehlo.dot_general %291, %292, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %294 = stablehlo.convert %293 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %295 = stablehlo.convert %294 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %296 = stablehlo.reshape %295 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %297 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %298 = stablehlo.broadcast_in_dim %297, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %299 = stablehlo.multiply %296, %296 : tensor<1x1x4xf32>
    %300 = stablehlo.reduce(%299 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %301 = stablehlo.divide %300, %298 : tensor<1x1xf32>
    %302 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %303 = stablehlo.add %301, %302 : tensor<1x1xf32>
    %304 = stablehlo.rsqrt %303 : tensor<1x1xf32>
    %305 = stablehlo.broadcast_in_dim %304, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %306 = stablehlo.multiply %296, %305 : tensor<1x1x4xf32>
    %307 = stablehlo.convert %306 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %308 = stablehlo.convert %307 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %309 = stablehlo.constant dense<0> : tensor<i32>
    %310 = stablehlo.constant dense<0> : tensor<i32>
    %311 = stablehlo.reshape %290 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %312 = stablehlo.dynamic_update_slice %16, %311, %309, %14, %310, %310 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %313 = stablehlo.reshape %308 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %314 = stablehlo.dynamic_update_slice %18, %313, %309, %14, %310, %310 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %315 = stablehlo.slice %312 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %316 = stablehlo.reshape %315 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %317 = stablehlo.slice %314 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %318 = stablehlo.reshape %317 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %319 = stablehlo.reshape %254 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %320 = stablehlo.dot_general %319, %316, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %321 = stablehlo.iota dim = 0 : tensor<4xi32>
    %322 = stablehlo.broadcast_in_dim %14, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %323 = stablehlo.compare LE, %321, %322, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %324 = stablehlo.constant dense<1> : tensor<i32>
    %325 = stablehlo.subtract %14, %324 : tensor<i32>
    %326 = stablehlo.broadcast_in_dim %325, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %327 = stablehlo.compare GE, %321, %326, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %328 = stablehlo.select %323, %327, %323 : tensor<4xi1>, tensor<4xi1>
    %329 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %330 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %331 = stablehlo.select %328, %329, %330 : tensor<4xi1>, tensor<4xf32>
    %332 = stablehlo.broadcast_in_dim %331, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %333 = stablehlo.add %320, %332 : tensor<1x1x2x4xf32>
    %334 = stablehlo.reduce(%333 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %335 = stablehlo.broadcast_in_dim %334, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %336 = stablehlo.subtract %333, %335 : tensor<1x1x2x4xf32>
    %337 = stablehlo.exponential %336 : tensor<1x1x2x4xf32>
    %338 = stablehlo.reduce(%337 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %339 = stablehlo.broadcast_in_dim %338, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %340 = stablehlo.divide %337, %339 : tensor<1x1x2x4xf32>
    %341 = stablehlo.dot_general %340, %318, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %342 = stablehlo.transpose %341, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %343 = stablehlo.reshape %342 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %344 = stablehlo.convert %343 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %345 = stablehlo.convert %344 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %346 = stablehlo.convert %345 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %347 = stablehlo.convert %arg22 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %348 = stablehlo.dot_general %346, %347, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %349 = stablehlo.convert %348 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %350 = stablehlo.convert %349 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %351 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %352 = stablehlo.broadcast_in_dim %351, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %353 = stablehlo.multiply %350, %350 : tensor<1x8xf32>
    %354 = stablehlo.reduce(%353 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %355 = stablehlo.divide %354, %352 : tensor<1xf32>
    %356 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %357 = stablehlo.add %355, %356 : tensor<1xf32>
    %358 = stablehlo.rsqrt %357 : tensor<1xf32>
    %359 = stablehlo.broadcast_in_dim %358, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %360 = stablehlo.multiply %350, %359 : tensor<1x8xf32>
    %361 = stablehlo.convert %360 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %362 = stablehlo.convert %361 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %363 = stablehlo.broadcast_in_dim %arg16, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %364 = stablehlo.multiply %362, %363 : tensor<1x8xf32>
    %365 = stablehlo.convert %364 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %366 = stablehlo.convert %365 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %367 = stablehlo.add %169, %366 : tensor<1x8xf32>
    %368 = stablehlo.convert %367 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %369 = stablehlo.convert %368 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %370 = stablehlo.add %369, %216 : tensor<1x8xf32>
    %371 = stablehlo.convert %370 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %372 = stablehlo.convert %371 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %373 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %374 = stablehlo.multiply %372, %373 : tensor<1x8xf32>
    %375 = stablehlo.convert %374 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %376 = stablehlo.convert %375 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %377 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %378 = stablehlo.broadcast_in_dim %377, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %379 = stablehlo.multiply %376, %376 : tensor<1x8xf32>
    %380 = stablehlo.reduce(%379 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %381 = stablehlo.divide %380, %378 : tensor<1xf32>
    %382 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %383 = stablehlo.add %381, %382 : tensor<1xf32>
    %384 = stablehlo.rsqrt %383 : tensor<1xf32>
    %385 = stablehlo.broadcast_in_dim %384, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %386 = stablehlo.multiply %376, %385 : tensor<1x8xf32>
    %387 = stablehlo.convert %386 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %388 = stablehlo.convert %387 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %389 = stablehlo.broadcast_in_dim %arg17, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %390 = stablehlo.multiply %388, %389 : tensor<1x8xf32>
    %391 = stablehlo.convert %390 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %392 = stablehlo.convert %391 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %393 = stablehlo.convert %392 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %394 = stablehlo.convert %arg25 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %395 = stablehlo.dot_general %393, %394, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %396 = stablehlo.convert %395 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %397 = stablehlo.convert %396 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %398 = stablehlo.convert %392 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %399 = stablehlo.convert %arg26 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %400 = stablehlo.dot_general %398, %399, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %401 = stablehlo.convert %400 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %402 = stablehlo.convert %401 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %403 = stablehlo.constant dense<0x41400000> : tensor<f32>
    %404 = stablehlo.broadcast_in_dim %403, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %405 = stablehlo.reduce(%397 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %406 = stablehlo.divide %405, %404 : tensor<1xf32>
    %407 = stablehlo.convert %406 : (tensor<1xf32>) -> tensor<1xbf16>
    %408 = stablehlo.convert %407 : (tensor<1xbf16>) -> tensor<1xf32>
    %409 = stablehlo.broadcast_in_dim %408, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %410 = stablehlo.subtract %397, %409 : tensor<1x12xf32>
    %411 = stablehlo.convert %410 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %412 = stablehlo.convert %411 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %413 = stablehlo.multiply %412, %412 : tensor<1x12xf32>
    %414 = stablehlo.convert %413 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %415 = stablehlo.convert %414 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %416 = stablehlo.reduce(%415 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %417 = stablehlo.divide %416, %404 : tensor<1xf32>
    %418 = stablehlo.convert %417 : (tensor<1xf32>) -> tensor<1xbf16>
    %419 = stablehlo.convert %418 : (tensor<1xbf16>) -> tensor<1xf32>
    %420 = stablehlo.sqrt %419 : tensor<1xf32>
    %421 = stablehlo.convert %420 : (tensor<1xf32>) -> tensor<1xbf16>
    %422 = stablehlo.convert %421 : (tensor<1xbf16>) -> tensor<1xf32>
    %423 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %424 = stablehlo.broadcast_in_dim %423, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %425 = stablehlo.multiply %422, %424 : tensor<1xf32>
    %426 = stablehlo.convert %425 : (tensor<1xf32>) -> tensor<1xbf16>
    %427 = stablehlo.convert %426 : (tensor<1xbf16>) -> tensor<1xf32>
    %428 = stablehlo.add %408, %427 : tensor<1xf32>
    %429 = stablehlo.convert %428 : (tensor<1xf32>) -> tensor<1xbf16>
    %430 = stablehlo.convert %429 : (tensor<1xbf16>) -> tensor<1xf32>
    %431 = stablehlo.broadcast_in_dim %430, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %432 = stablehlo.subtract %397, %431 : tensor<1x12xf32>
    %433 = stablehlo.convert %432 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %434 = stablehlo.convert %433 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %435 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %436 = stablehlo.compare GT, %434, %435, FLOAT : (tensor<1x12xf32>, tensor<1x12xf32>) -> tensor<1x12xi1>
    %437 = stablehlo.select %436, %434, %435 : tensor<1x12xi1>, tensor<1x12xf32>
    %438 = stablehlo.convert %437 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %439 = stablehlo.convert %438 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %440 = stablehlo.constant dense<0x3F4C0000> : tensor<f32>
    %441 = stablehlo.broadcast_in_dim %440, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %442 = stablehlo.constant dense<0x3D370000> : tensor<f32>
    %443 = stablehlo.broadcast_in_dim %442, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %444 = stablehlo.multiply %439, %439 : tensor<1x12xf32>
    %445 = stablehlo.multiply %444, %439 : tensor<1x12xf32>
    %446 = stablehlo.convert %445 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %447 = stablehlo.convert %446 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %448 = stablehlo.multiply %443, %447 : tensor<1x12xf32>
    %449 = stablehlo.convert %448 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %450 = stablehlo.convert %449 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %451 = stablehlo.add %439, %450 : tensor<1x12xf32>
    %452 = stablehlo.convert %451 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %453 = stablehlo.convert %452 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %454 = stablehlo.multiply %441, %453 : tensor<1x12xf32>
    %455 = stablehlo.convert %454 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %456 = stablehlo.convert %455 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %457 = stablehlo.tanh %456 : tensor<1x12xf32>
    %458 = stablehlo.convert %457 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %459 = stablehlo.convert %458 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %460 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %461 = stablehlo.broadcast_in_dim %460, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %462 = stablehlo.multiply %461, %439 : tensor<1x12xf32>
    %463 = stablehlo.convert %462 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %464 = stablehlo.convert %463 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %465 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %466 = stablehlo.add %465, %459 : tensor<1x12xf32>
    %467 = stablehlo.convert %466 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %468 = stablehlo.convert %467 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %469 = stablehlo.multiply %464, %468 : tensor<1x12xf32>
    %470 = stablehlo.convert %469 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %471 = stablehlo.convert %470 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %472 = stablehlo.multiply %471, %402 : tensor<1x12xf32>
    %473 = stablehlo.convert %472 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %474 = stablehlo.convert %473 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %475 = stablehlo.convert %474 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %476 = stablehlo.convert %arg27 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %477 = stablehlo.dot_general %475, %476, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %478 = stablehlo.convert %477 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %479 = stablehlo.convert %478 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %480 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %481 = stablehlo.broadcast_in_dim %480, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %482 = stablehlo.multiply %479, %479 : tensor<1x8xf32>
    %483 = stablehlo.reduce(%482 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %484 = stablehlo.divide %483, %481 : tensor<1xf32>
    %485 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %486 = stablehlo.add %484, %485 : tensor<1xf32>
    %487 = stablehlo.rsqrt %486 : tensor<1xf32>
    %488 = stablehlo.broadcast_in_dim %487, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %489 = stablehlo.multiply %479, %488 : tensor<1x8xf32>
    %490 = stablehlo.convert %489 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %491 = stablehlo.convert %490 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %492 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %493 = stablehlo.multiply %491, %492 : tensor<1x8xf32>
    %494 = stablehlo.convert %493 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %495 = stablehlo.convert %494 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %496 = stablehlo.add %376, %495 : tensor<1x8xf32>
    %497 = stablehlo.convert %496 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %498 = stablehlo.convert %497 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %499 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %500 = stablehlo.broadcast_in_dim %499, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %501 = stablehlo.multiply %498, %498 : tensor<1x8xf32>
    %502 = stablehlo.reduce(%501 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %503 = stablehlo.divide %502, %500 : tensor<1xf32>
    %504 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %505 = stablehlo.add %503, %504 : tensor<1xf32>
    %506 = stablehlo.rsqrt %505 : tensor<1xf32>
    %507 = stablehlo.broadcast_in_dim %506, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %508 = stablehlo.multiply %498, %507 : tensor<1x8xf32>
    %509 = stablehlo.convert %508 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %510 = stablehlo.convert %509 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %511 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %512 = stablehlo.multiply %510, %511 : tensor<1x8xf32>
    %513 = stablehlo.convert %512 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %514 = stablehlo.convert %513 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %515 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %516 = stablehlo.divide %514, %515 : tensor<1x8xf32>
    %517 = stablehlo.convert %516 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %518 = stablehlo.convert %517 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %519 = stablehlo.convert %518 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %520 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %521 = stablehlo.dot_general %519, %520, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %522 = stablehlo.convert %521 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %523 = stablehlo.convert %522 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %524 = stablehlo.tanh %523 : tensor<1x2xf32>
    %525 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %526 = stablehlo.broadcast_in_dim %525, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %527 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %528 = stablehlo.broadcast_in_dim %527, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %529 = stablehlo.compare GT, %arg8, %526, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %530 = stablehlo.select %529, %526, %arg8 : tensor<2x2xi1>, tensor<2x2xf32>
    %531 = stablehlo.compare LT, %530, %528, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %532 = stablehlo.select %531, %528, %530 : tensor<2x2xi1>, tensor<2x2xf32>
    %533 = stablehlo.dot_general %524, %532, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %534 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %535 = stablehlo.add %533, %534 : tensor<1x2xf32>
    %536 = stablehlo.subtract %498, %169 : tensor<1x8xf32>
    %537 = stablehlo.convert %536 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %538 = stablehlo.convert %537 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %539 = stablehlo.slice %535 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %540 = stablehlo.broadcast_in_dim %539, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %541 = stablehlo.multiply %538, %540 : tensor<1x8xf32>
    %542 = stablehlo.convert %541 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %543 = stablehlo.convert %542 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %544 = stablehlo.add %169, %543 : tensor<1x8xf32>
    %545 = stablehlo.convert %544 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %546 = stablehlo.convert %545 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %547 = stablehlo.slice %535 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %548 = stablehlo.broadcast_in_dim %547, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %549 = stablehlo.multiply %538, %548 : tensor<1x8xf32>
    %550 = stablehlo.convert %549 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %551 = stablehlo.convert %550 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %552 = stablehlo.add %171, %551 : tensor<1x8xf32>
    %553 = stablehlo.convert %552 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %554 = stablehlo.convert %553 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %555 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %556 = stablehlo.multiply %546, %555 : tensor<1x8xf32>
    %557 = stablehlo.convert %556 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %558 = stablehlo.convert %557 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %559 = stablehlo.slice %76 [0:1, 0:1, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %560 = stablehlo.reshape %559 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %561 = stablehlo.convert %558 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %562 = stablehlo.convert %arg28 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %563 = stablehlo.dot_general %561, %562, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %564 = stablehlo.convert %563 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %565 = stablehlo.convert %564 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %566 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %567 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %568 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %569 = stablehlo.broadcast_in_dim %568, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %570 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %571 = stablehlo.broadcast_in_dim %570, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %572 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %573 = stablehlo.broadcast_in_dim %572, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %574 = stablehlo.multiply %565, %565 : tensor<1x2xf32>
    %575 = stablehlo.multiply %574, %565 : tensor<1x2xf32>
    %576 = stablehlo.multiply %569, %575 : tensor<1x2xf32>
    %577 = stablehlo.add %565, %576 : tensor<1x2xf32>
    %578 = stablehlo.multiply %567, %577 : tensor<1x2xf32>
    %579 = stablehlo.tanh %578 : tensor<1x2xf32>
    %580 = stablehlo.multiply %571, %565 : tensor<1x2xf32>
    %581 = stablehlo.add %573, %579 : tensor<1x2xf32>
    %582 = stablehlo.multiply %580, %581 : tensor<1x2xf32>
    %583 = stablehlo.multiply %582, %560 : tensor<1x2xf32>
    %584 = stablehlo.convert %583 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %585 = stablehlo.convert %584 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %586 = stablehlo.convert %585 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %587 = stablehlo.convert %arg29 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %588 = stablehlo.dot_general %586, %587, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %589 = stablehlo.convert %588 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %590 = stablehlo.convert %589 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %591 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %592 = stablehlo.broadcast_in_dim %591, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %593 = stablehlo.multiply %590, %590 : tensor<1x8xf32>
    %594 = stablehlo.reduce(%593 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %595 = stablehlo.divide %594, %592 : tensor<1xf32>
    %596 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %597 = stablehlo.add %595, %596 : tensor<1xf32>
    %598 = stablehlo.rsqrt %597 : tensor<1xf32>
    %599 = stablehlo.broadcast_in_dim %598, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %600 = stablehlo.multiply %590, %599 : tensor<1x8xf32>
    %601 = stablehlo.convert %600 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %602 = stablehlo.convert %601 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %603 = stablehlo.broadcast_in_dim %arg30, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %604 = stablehlo.multiply %602, %603 : tensor<1x8xf32>
    %605 = stablehlo.convert %604 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %606 = stablehlo.convert %605 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %607 = stablehlo.add %554, %606 : tensor<1x8xf32>
    %608 = stablehlo.convert %607 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %609 = stablehlo.convert %608 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %610 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %611 = stablehlo.broadcast_in_dim %610, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %612 = stablehlo.multiply %546, %546 : tensor<1x8xf32>
    %613 = stablehlo.reduce(%612 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %614 = stablehlo.divide %613, %611 : tensor<1xf32>
    %615 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %616 = stablehlo.add %614, %615 : tensor<1xf32>
    %617 = stablehlo.rsqrt %616 : tensor<1xf32>
    %618 = stablehlo.broadcast_in_dim %617, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %619 = stablehlo.multiply %546, %618 : tensor<1x8xf32>
    %620 = stablehlo.convert %619 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %621 = stablehlo.convert %620 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %622 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %623 = stablehlo.multiply %621, %622 : tensor<1x8xf32>
    %624 = stablehlo.convert %623 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %625 = stablehlo.convert %624 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %626 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %627 = stablehlo.divide %625, %626 : tensor<1x8xf32>
    %628 = stablehlo.convert %627 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %629 = stablehlo.convert %628 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %630 = stablehlo.convert %629 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %631 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %632 = stablehlo.dot_general %630, %631, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %633 = stablehlo.convert %632 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %634 = stablehlo.convert %633 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %635 = stablehlo.tanh %634 : tensor<1x2xf32>
    %636 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %637 = stablehlo.broadcast_in_dim %636, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %638 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %639 = stablehlo.broadcast_in_dim %638, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %640 = stablehlo.compare GT, %arg35, %637, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %641 = stablehlo.select %640, %637, %arg35 : tensor<4x2xi1>, tensor<4x2xf32>
    %642 = stablehlo.compare LT, %641, %639, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %643 = stablehlo.select %642, %639, %641 : tensor<4x2xi1>, tensor<4x2xf32>
    %644 = stablehlo.dot_general %635, %643, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %645 = stablehlo.reshape %644 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %646 = stablehlo.transpose %645, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %647 = stablehlo.reshape %546 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %648 = stablehlo.reshape %609 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %649 = stablehlo.concatenate %647, %648, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %650 = stablehlo.transpose %649, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %651 = stablehlo.dot_general %650, %646, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %652 = stablehlo.transpose %651, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %653 = stablehlo.add %649, %652 : tensor<2x1x8xf32>
    %654 = stablehlo.convert %653 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %655 = stablehlo.convert %654 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %656 = stablehlo.slice %655 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %657 = stablehlo.reshape %656 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %658 = stablehlo.slice %655 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %659 = stablehlo.reshape %658 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %660 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %661 = stablehlo.broadcast_in_dim %660, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %662 = stablehlo.multiply %657, %657 : tensor<1x8xf32>
    %663 = stablehlo.reduce(%662 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %664 = stablehlo.divide %663, %661 : tensor<1xf32>
    %665 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %666 = stablehlo.add %664, %665 : tensor<1xf32>
    %667 = stablehlo.rsqrt %666 : tensor<1xf32>
    %668 = stablehlo.broadcast_in_dim %667, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %669 = stablehlo.multiply %657, %668 : tensor<1x8xf32>
    %670 = stablehlo.convert %669 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %671 = stablehlo.convert %670 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %672 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %673 = stablehlo.multiply %671, %672 : tensor<1x8xf32>
    %674 = stablehlo.convert %673 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %675 = stablehlo.convert %674 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %676 = stablehlo.convert %675 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %677 = stablehlo.convert %arg36 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %678 = stablehlo.dot_general %676, %677, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %679 = stablehlo.convert %678 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %680 = stablehlo.convert %679 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %681 = stablehlo.convert %680 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %682 = stablehlo.convert %arg37 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %683 = stablehlo.dot_general %681, %682, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %684 = stablehlo.convert %683 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %685 = stablehlo.convert %684 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %686 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %687 = stablehlo.broadcast_in_dim %686, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %688 = stablehlo.multiply %685, %685 : tensor<1x8xf32>
    %689 = stablehlo.reduce(%688 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %690 = stablehlo.divide %689, %687 : tensor<1xf32>
    %691 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %692 = stablehlo.add %690, %691 : tensor<1xf32>
    %693 = stablehlo.rsqrt %692 : tensor<1xf32>
    %694 = stablehlo.broadcast_in_dim %693, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %695 = stablehlo.multiply %685, %694 : tensor<1x8xf32>
    %696 = stablehlo.convert %695 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %697 = stablehlo.convert %696 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %698 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %699 = stablehlo.multiply %697, %698 : tensor<1x8xf32>
    %700 = stablehlo.convert %699 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %701 = stablehlo.convert %700 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %702 = stablehlo.add %675, %701 : tensor<1x8xf32>
    %703 = stablehlo.convert %702 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %704 = stablehlo.convert %703 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %705 = stablehlo.reshape %14 : (tensor<i32>) -> tensor<1xi32>
    %706 = stablehlo.convert %675 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %707 = stablehlo.convert %arg43 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %708 = stablehlo.dot_general %706, %707, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %709 = stablehlo.convert %708 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %710 = stablehlo.convert %709 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %711 = stablehlo.reshape %710 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %712 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %713 = stablehlo.broadcast_in_dim %712, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %714 = stablehlo.multiply %711, %711 : tensor<1x2x4xf32>
    %715 = stablehlo.reduce(%714 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %716 = stablehlo.divide %715, %713 : tensor<1x2xf32>
    %717 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %718 = stablehlo.add %716, %717 : tensor<1x2xf32>
    %719 = stablehlo.rsqrt %718 : tensor<1x2xf32>
    %720 = stablehlo.broadcast_in_dim %719, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %721 = stablehlo.multiply %711, %720 : tensor<1x2x4xf32>
    %722 = stablehlo.convert %721 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %723 = stablehlo.convert %722 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %724 = stablehlo.broadcast_in_dim %arg47, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %725 = stablehlo.multiply %723, %724 : tensor<1x2x4xf32>
    %726 = stablehlo.convert %725 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %727 = stablehlo.convert %726 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %728 = stablehlo.reshape %14 : (tensor<i32>) -> tensor<1xi32>
    %729 = stablehlo.reshape %728 : (tensor<1xi32>) -> tensor<1x1xi32>
    %730 = "stablehlo.gather"(%7, %729) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %731 = "stablehlo.gather"(%8, %729) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %732 = stablehlo.broadcast_in_dim %730, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %733 = stablehlo.broadcast_in_dim %731, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %734 = stablehlo.slice %727 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %735 = stablehlo.slice %727 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %736 = stablehlo.negate %735 : tensor<1x2x2xf32>
    %737 = stablehlo.concatenate %736, %734, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %738 = stablehlo.multiply %727, %732 : tensor<1x2x4xf32>
    %739 = stablehlo.multiply %737, %733 : tensor<1x2x4xf32>
    %740 = stablehlo.add %738, %739 : tensor<1x2x4xf32>
    %741 = stablehlo.convert %740 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %742 = stablehlo.convert %741 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %743 = stablehlo.convert %675 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %744 = stablehlo.convert %arg44 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %745 = stablehlo.dot_general %743, %744, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %746 = stablehlo.convert %745 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %747 = stablehlo.convert %746 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %748 = stablehlo.reshape %747 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %749 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %750 = stablehlo.broadcast_in_dim %749, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %751 = stablehlo.multiply %748, %748 : tensor<1x1x4xf32>
    %752 = stablehlo.reduce(%751 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %753 = stablehlo.divide %752, %750 : tensor<1x1xf32>
    %754 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %755 = stablehlo.add %753, %754 : tensor<1x1xf32>
    %756 = stablehlo.rsqrt %755 : tensor<1x1xf32>
    %757 = stablehlo.broadcast_in_dim %756, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %758 = stablehlo.multiply %748, %757 : tensor<1x1x4xf32>
    %759 = stablehlo.convert %758 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %760 = stablehlo.convert %759 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %761 = stablehlo.broadcast_in_dim %arg48, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %762 = stablehlo.multiply %760, %761 : tensor<1x1x4xf32>
    %763 = stablehlo.convert %762 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %764 = stablehlo.convert %763 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %765 = stablehlo.reshape %705 : (tensor<1xi32>) -> tensor<1x1xi32>
    %766 = "stablehlo.gather"(%7, %765) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %767 = "stablehlo.gather"(%8, %765) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %768 = stablehlo.broadcast_in_dim %766, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %769 = stablehlo.broadcast_in_dim %767, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %770 = stablehlo.slice %764 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %771 = stablehlo.slice %764 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %772 = stablehlo.negate %771 : tensor<1x1x2xf32>
    %773 = stablehlo.concatenate %772, %770, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %774 = stablehlo.multiply %764, %768 : tensor<1x1x4xf32>
    %775 = stablehlo.multiply %773, %769 : tensor<1x1x4xf32>
    %776 = stablehlo.add %774, %775 : tensor<1x1x4xf32>
    %777 = stablehlo.convert %776 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %778 = stablehlo.convert %777 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %779 = stablehlo.convert %675 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %780 = stablehlo.convert %arg45 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %781 = stablehlo.dot_general %779, %780, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %782 = stablehlo.convert %781 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %783 = stablehlo.convert %782 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %784 = stablehlo.reshape %783 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %785 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %786 = stablehlo.broadcast_in_dim %785, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %787 = stablehlo.multiply %784, %784 : tensor<1x1x4xf32>
    %788 = stablehlo.reduce(%787 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %789 = stablehlo.divide %788, %786 : tensor<1x1xf32>
    %790 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %791 = stablehlo.add %789, %790 : tensor<1x1xf32>
    %792 = stablehlo.rsqrt %791 : tensor<1x1xf32>
    %793 = stablehlo.broadcast_in_dim %792, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %794 = stablehlo.multiply %784, %793 : tensor<1x1x4xf32>
    %795 = stablehlo.convert %794 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %796 = stablehlo.convert %795 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %797 = stablehlo.constant dense<1> : tensor<i32>
    %798 = stablehlo.constant dense<0> : tensor<i32>
    %799 = stablehlo.reshape %778 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %800 = stablehlo.dynamic_update_slice %312, %799, %797, %14, %798, %798 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %801 = stablehlo.reshape %796 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %802 = stablehlo.dynamic_update_slice %314, %801, %797, %14, %798, %798 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %803 = stablehlo.slice %800 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %804 = stablehlo.reshape %803 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %805 = stablehlo.slice %802 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %806 = stablehlo.reshape %805 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %807 = stablehlo.reshape %742 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %808 = stablehlo.dot_general %807, %804, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %809 = stablehlo.iota dim = 0 : tensor<4xi32>
    %810 = stablehlo.broadcast_in_dim %14, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %811 = stablehlo.compare LE, %809, %810, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %812 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %813 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %814 = stablehlo.select %811, %812, %813 : tensor<4xi1>, tensor<4xf32>
    %815 = stablehlo.broadcast_in_dim %814, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %816 = stablehlo.add %808, %815 : tensor<1x1x2x4xf32>
    %817 = stablehlo.reduce(%816 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %818 = stablehlo.broadcast_in_dim %817, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %819 = stablehlo.subtract %816, %818 : tensor<1x1x2x4xf32>
    %820 = stablehlo.exponential %819 : tensor<1x1x2x4xf32>
    %821 = stablehlo.reduce(%820 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %822 = stablehlo.broadcast_in_dim %821, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %823 = stablehlo.divide %820, %822 : tensor<1x1x2x4xf32>
    %824 = stablehlo.dot_general %823, %806, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %825 = stablehlo.transpose %824, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %826 = stablehlo.reshape %825 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %827 = stablehlo.convert %826 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %828 = stablehlo.convert %827 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %829 = stablehlo.convert %828 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %830 = stablehlo.convert %arg46 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %831 = stablehlo.dot_general %829, %830, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %832 = stablehlo.convert %831 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %833 = stablehlo.convert %832 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %834 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %835 = stablehlo.broadcast_in_dim %834, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %836 = stablehlo.multiply %833, %833 : tensor<1x8xf32>
    %837 = stablehlo.reduce(%836 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %838 = stablehlo.divide %837, %835 : tensor<1xf32>
    %839 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %840 = stablehlo.add %838, %839 : tensor<1xf32>
    %841 = stablehlo.rsqrt %840 : tensor<1xf32>
    %842 = stablehlo.broadcast_in_dim %841, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %843 = stablehlo.multiply %833, %842 : tensor<1x8xf32>
    %844 = stablehlo.convert %843 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %845 = stablehlo.convert %844 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %846 = stablehlo.broadcast_in_dim %arg40, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %847 = stablehlo.multiply %845, %846 : tensor<1x8xf32>
    %848 = stablehlo.convert %847 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %849 = stablehlo.convert %848 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %850 = stablehlo.add %657, %849 : tensor<1x8xf32>
    %851 = stablehlo.convert %850 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %852 = stablehlo.convert %851 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %853 = stablehlo.add %852, %704 : tensor<1x8xf32>
    %854 = stablehlo.convert %853 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %855 = stablehlo.convert %854 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %856 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %857 = stablehlo.multiply %855, %856 : tensor<1x8xf32>
    %858 = stablehlo.convert %857 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %859 = stablehlo.convert %858 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %860 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %861 = stablehlo.broadcast_in_dim %860, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %862 = stablehlo.multiply %859, %859 : tensor<1x8xf32>
    %863 = stablehlo.reduce(%862 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %864 = stablehlo.divide %863, %861 : tensor<1xf32>
    %865 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %866 = stablehlo.add %864, %865 : tensor<1xf32>
    %867 = stablehlo.rsqrt %866 : tensor<1xf32>
    %868 = stablehlo.broadcast_in_dim %867, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %869 = stablehlo.multiply %859, %868 : tensor<1x8xf32>
    %870 = stablehlo.convert %869 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %871 = stablehlo.convert %870 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %872 = stablehlo.broadcast_in_dim %arg41, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %873 = stablehlo.multiply %871, %872 : tensor<1x8xf32>
    %874 = stablehlo.convert %873 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %875 = stablehlo.convert %874 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %876 = stablehlo.convert %875 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %877 = stablehlo.convert %arg49 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %878 = stablehlo.dot_general %876, %877, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %879 = stablehlo.convert %878 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %880 = stablehlo.convert %879 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %881 = stablehlo.convert %875 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %882 = stablehlo.convert %arg50 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %883 = stablehlo.dot_general %881, %882, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %884 = stablehlo.convert %883 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %885 = stablehlo.convert %884 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %886 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %887 = stablehlo.broadcast_in_dim %886, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %888 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %889 = stablehlo.broadcast_in_dim %888, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %890 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %891 = stablehlo.broadcast_in_dim %890, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %892 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %893 = stablehlo.broadcast_in_dim %892, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %894 = stablehlo.multiply %880, %880 : tensor<1x12xf32>
    %895 = stablehlo.multiply %894, %880 : tensor<1x12xf32>
    %896 = stablehlo.multiply %889, %895 : tensor<1x12xf32>
    %897 = stablehlo.add %880, %896 : tensor<1x12xf32>
    %898 = stablehlo.multiply %887, %897 : tensor<1x12xf32>
    %899 = stablehlo.tanh %898 : tensor<1x12xf32>
    %900 = stablehlo.multiply %891, %880 : tensor<1x12xf32>
    %901 = stablehlo.add %893, %899 : tensor<1x12xf32>
    %902 = stablehlo.multiply %900, %901 : tensor<1x12xf32>
    %903 = stablehlo.multiply %902, %885 : tensor<1x12xf32>
    %904 = stablehlo.convert %903 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %905 = stablehlo.convert %904 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %906 = stablehlo.convert %905 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %907 = stablehlo.convert %arg51 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %908 = stablehlo.dot_general %906, %907, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %909 = stablehlo.convert %908 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %910 = stablehlo.convert %909 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %911 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %912 = stablehlo.broadcast_in_dim %911, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %913 = stablehlo.multiply %910, %910 : tensor<1x8xf32>
    %914 = stablehlo.reduce(%913 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %915 = stablehlo.divide %914, %912 : tensor<1xf32>
    %916 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %917 = stablehlo.add %915, %916 : tensor<1xf32>
    %918 = stablehlo.rsqrt %917 : tensor<1xf32>
    %919 = stablehlo.broadcast_in_dim %918, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %920 = stablehlo.multiply %910, %919 : tensor<1x8xf32>
    %921 = stablehlo.convert %920 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %922 = stablehlo.convert %921 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %923 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %924 = stablehlo.multiply %922, %923 : tensor<1x8xf32>
    %925 = stablehlo.convert %924 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %926 = stablehlo.convert %925 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %927 = stablehlo.add %859, %926 : tensor<1x8xf32>
    %928 = stablehlo.convert %927 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %929 = stablehlo.convert %928 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %930 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %931 = stablehlo.broadcast_in_dim %930, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %932 = stablehlo.multiply %929, %929 : tensor<1x8xf32>
    %933 = stablehlo.reduce(%932 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %934 = stablehlo.divide %933, %931 : tensor<1xf32>
    %935 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %936 = stablehlo.add %934, %935 : tensor<1xf32>
    %937 = stablehlo.rsqrt %936 : tensor<1xf32>
    %938 = stablehlo.broadcast_in_dim %937, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %939 = stablehlo.multiply %929, %938 : tensor<1x8xf32>
    %940 = stablehlo.convert %939 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %941 = stablehlo.convert %940 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %942 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %943 = stablehlo.multiply %941, %942 : tensor<1x8xf32>
    %944 = stablehlo.convert %943 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %945 = stablehlo.convert %944 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %946 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %947 = stablehlo.divide %945, %946 : tensor<1x8xf32>
    %948 = stablehlo.convert %947 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %949 = stablehlo.convert %948 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %950 = stablehlo.convert %949 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %951 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %952 = stablehlo.dot_general %950, %951, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %953 = stablehlo.convert %952 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %954 = stablehlo.convert %953 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %955 = stablehlo.tanh %954 : tensor<1x2xf32>
    %956 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %957 = stablehlo.broadcast_in_dim %956, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %958 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %959 = stablehlo.broadcast_in_dim %958, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %960 = stablehlo.compare GT, %arg32, %957, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %961 = stablehlo.select %960, %957, %arg32 : tensor<2x2xi1>, tensor<2x2xf32>
    %962 = stablehlo.compare LT, %961, %959, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %963 = stablehlo.select %962, %959, %961 : tensor<2x2xi1>, tensor<2x2xf32>
    %964 = stablehlo.dot_general %955, %963, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %965 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %966 = stablehlo.add %964, %965 : tensor<1x2xf32>
    %967 = stablehlo.subtract %929, %657 : tensor<1x8xf32>
    %968 = stablehlo.convert %967 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %969 = stablehlo.convert %968 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %970 = stablehlo.slice %966 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %971 = stablehlo.broadcast_in_dim %970, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %972 = stablehlo.multiply %969, %971 : tensor<1x8xf32>
    %973 = stablehlo.convert %972 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %974 = stablehlo.convert %973 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %975 = stablehlo.add %657, %974 : tensor<1x8xf32>
    %976 = stablehlo.convert %975 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %977 = stablehlo.convert %976 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %978 = stablehlo.slice %966 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %979 = stablehlo.broadcast_in_dim %978, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %980 = stablehlo.multiply %969, %979 : tensor<1x8xf32>
    %981 = stablehlo.convert %980 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %982 = stablehlo.convert %981 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %983 = stablehlo.add %659, %982 : tensor<1x8xf32>
    %984 = stablehlo.convert %983 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %985 = stablehlo.convert %984 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %986 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %987 = stablehlo.multiply %977, %986 : tensor<1x8xf32>
    %988 = stablehlo.convert %987 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %989 = stablehlo.convert %988 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %990 = stablehlo.slice %76 [0:1, 1:2, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %991 = stablehlo.reshape %990 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %992 = stablehlo.convert %989 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %993 = stablehlo.convert %arg52 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %994 = stablehlo.dot_general %992, %993, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %995 = stablehlo.convert %994 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %996 = stablehlo.convert %995 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %997 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %998 = stablehlo.broadcast_in_dim %997, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %999 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1000 = stablehlo.broadcast_in_dim %999, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1001 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1002 = stablehlo.broadcast_in_dim %1001, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1003 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1004 = stablehlo.broadcast_in_dim %1003, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1005 = stablehlo.multiply %996, %996 : tensor<1x2xf32>
    %1006 = stablehlo.multiply %1005, %996 : tensor<1x2xf32>
    %1007 = stablehlo.multiply %1000, %1006 : tensor<1x2xf32>
    %1008 = stablehlo.add %996, %1007 : tensor<1x2xf32>
    %1009 = stablehlo.multiply %998, %1008 : tensor<1x2xf32>
    %1010 = stablehlo.tanh %1009 : tensor<1x2xf32>
    %1011 = stablehlo.multiply %1002, %996 : tensor<1x2xf32>
    %1012 = stablehlo.add %1004, %1010 : tensor<1x2xf32>
    %1013 = stablehlo.multiply %1011, %1012 : tensor<1x2xf32>
    %1014 = stablehlo.multiply %1013, %991 : tensor<1x2xf32>
    %1015 = stablehlo.convert %1014 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1016 = stablehlo.convert %1015 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1017 = stablehlo.convert %1016 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1018 = stablehlo.convert %arg53 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1019 = stablehlo.dot_general %1017, %1018, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1020 = stablehlo.convert %1019 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1021 = stablehlo.convert %1020 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1022 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1023 = stablehlo.broadcast_in_dim %1022, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1024 = stablehlo.multiply %1021, %1021 : tensor<1x8xf32>
    %1025 = stablehlo.reduce(%1024 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1026 = stablehlo.divide %1025, %1023 : tensor<1xf32>
    %1027 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1028 = stablehlo.add %1026, %1027 : tensor<1xf32>
    %1029 = stablehlo.rsqrt %1028 : tensor<1xf32>
    %1030 = stablehlo.broadcast_in_dim %1029, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1031 = stablehlo.multiply %1021, %1030 : tensor<1x8xf32>
    %1032 = stablehlo.convert %1031 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1033 = stablehlo.convert %1032 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1034 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1035 = stablehlo.multiply %1033, %1034 : tensor<1x8xf32>
    %1036 = stablehlo.convert %1035 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1037 = stablehlo.convert %1036 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1038 = stablehlo.add %985, %1037 : tensor<1x8xf32>
    %1039 = stablehlo.convert %1038 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1040 = stablehlo.convert %1039 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1041 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1042 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1043 = stablehlo.multiply %977, %977 : tensor<1x8xf32>
    %1044 = stablehlo.reduce(%1043 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1045 = stablehlo.divide %1044, %1042 : tensor<1xf32>
    %1046 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1047 = stablehlo.add %1045, %1046 : tensor<1xf32>
    %1048 = stablehlo.rsqrt %1047 : tensor<1xf32>
    %1049 = stablehlo.broadcast_in_dim %1048, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1050 = stablehlo.multiply %977, %1049 : tensor<1x8xf32>
    %1051 = stablehlo.convert %1050 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1052 = stablehlo.convert %1051 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1053 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1054 = stablehlo.multiply %1052, %1053 : tensor<1x8xf32>
    %1055 = stablehlo.convert %1054 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1056 = stablehlo.convert %1055 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1057 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1058 = stablehlo.divide %1056, %1057 : tensor<1x8xf32>
    %1059 = stablehlo.convert %1058 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1060 = stablehlo.convert %1059 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1061 = stablehlo.convert %1060 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1062 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1063 = stablehlo.dot_general %1061, %1062, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1064 = stablehlo.convert %1063 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1065 = stablehlo.convert %1064 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1066 = stablehlo.tanh %1065 : tensor<1x2xf32>
    %1067 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1068 = stablehlo.broadcast_in_dim %1067, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1069 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1070 = stablehlo.broadcast_in_dim %1069, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1071 = stablehlo.compare GT, %arg59, %1068, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1072 = stablehlo.select %1071, %1068, %arg59 : tensor<4x2xi1>, tensor<4x2xf32>
    %1073 = stablehlo.compare LT, %1072, %1070, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1074 = stablehlo.select %1073, %1070, %1072 : tensor<4x2xi1>, tensor<4x2xf32>
    %1075 = stablehlo.dot_general %1066, %1074, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %1076 = stablehlo.reshape %1075 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %1077 = stablehlo.transpose %1076, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %1078 = stablehlo.reshape %977 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1079 = stablehlo.reshape %1040 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1080 = stablehlo.concatenate %1078, %1079, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %1081 = stablehlo.transpose %1080, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %1082 = stablehlo.dot_general %1081, %1077, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %1083 = stablehlo.transpose %1082, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %1084 = stablehlo.add %1080, %1083 : tensor<2x1x8xf32>
    %1085 = stablehlo.convert %1084 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %1086 = stablehlo.convert %1085 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %1087 = stablehlo.slice %1086 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %1088 = stablehlo.reshape %1087 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %1089 = stablehlo.slice %1086 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %1090 = stablehlo.reshape %1089 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %1091 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1092 = stablehlo.broadcast_in_dim %1091, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1093 = stablehlo.multiply %1088, %1088 : tensor<1x8xf32>
    %1094 = stablehlo.reduce(%1093 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1095 = stablehlo.divide %1094, %1092 : tensor<1xf32>
    %1096 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1097 = stablehlo.add %1095, %1096 : tensor<1xf32>
    %1098 = stablehlo.rsqrt %1097 : tensor<1xf32>
    %1099 = stablehlo.broadcast_in_dim %1098, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1100 = stablehlo.multiply %1088, %1099 : tensor<1x8xf32>
    %1101 = stablehlo.convert %1100 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1102 = stablehlo.convert %1101 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1103 = stablehlo.broadcast_in_dim %arg63, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1104 = stablehlo.multiply %1102, %1103 : tensor<1x8xf32>
    %1105 = stablehlo.convert %1104 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1106 = stablehlo.convert %1105 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1107 = stablehlo.convert %1106 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1108 = stablehlo.convert %arg60 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1109 = stablehlo.dot_general %1107, %1108, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1110 = stablehlo.convert %1109 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1111 = stablehlo.convert %1110 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1112 = stablehlo.convert %1111 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1113 = stablehlo.convert %arg61 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1114 = stablehlo.dot_general %1112, %1113, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1115 = stablehlo.convert %1114 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1116 = stablehlo.convert %1115 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1117 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1118 = stablehlo.broadcast_in_dim %1117, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1119 = stablehlo.multiply %1116, %1116 : tensor<1x8xf32>
    %1120 = stablehlo.reduce(%1119 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1121 = stablehlo.divide %1120, %1118 : tensor<1xf32>
    %1122 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1123 = stablehlo.add %1121, %1122 : tensor<1xf32>
    %1124 = stablehlo.rsqrt %1123 : tensor<1xf32>
    %1125 = stablehlo.broadcast_in_dim %1124, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1126 = stablehlo.multiply %1116, %1125 : tensor<1x8xf32>
    %1127 = stablehlo.convert %1126 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1128 = stablehlo.convert %1127 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1129 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1130 = stablehlo.multiply %1128, %1129 : tensor<1x8xf32>
    %1131 = stablehlo.convert %1130 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1132 = stablehlo.convert %1131 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1133 = stablehlo.add %1106, %1132 : tensor<1x8xf32>
    %1134 = stablehlo.convert %1133 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1135 = stablehlo.convert %1134 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1136 = stablehlo.reshape %14 : (tensor<i32>) -> tensor<1xi32>
    %1137 = stablehlo.convert %1106 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1138 = stablehlo.convert %arg67 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1139 = stablehlo.dot_general %1137, %1138, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1140 = stablehlo.convert %1139 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1141 = stablehlo.convert %1140 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1142 = stablehlo.reshape %1141 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %1143 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %1144 = stablehlo.broadcast_in_dim %1143, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1145 = stablehlo.multiply %1142, %1142 : tensor<1x2x4xf32>
    %1146 = stablehlo.reduce(%1145 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %1147 = stablehlo.divide %1146, %1144 : tensor<1x2xf32>
    %1148 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1149 = stablehlo.add %1147, %1148 : tensor<1x2xf32>
    %1150 = stablehlo.rsqrt %1149 : tensor<1x2xf32>
    %1151 = stablehlo.broadcast_in_dim %1150, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %1152 = stablehlo.multiply %1142, %1151 : tensor<1x2x4xf32>
    %1153 = stablehlo.convert %1152 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1154 = stablehlo.convert %1153 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1155 = stablehlo.broadcast_in_dim %arg69, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %1156 = stablehlo.multiply %1154, %1155 : tensor<1x2x4xf32>
    %1157 = stablehlo.convert %1156 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1158 = stablehlo.convert %1157 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1159 = stablehlo.reshape %14 : (tensor<i32>) -> tensor<1xi32>
    %1160 = stablehlo.reshape %1159 : (tensor<1xi32>) -> tensor<1x1xi32>
    %1161 = "stablehlo.gather"(%9, %1160) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %1162 = "stablehlo.gather"(%10, %1160) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %1163 = stablehlo.broadcast_in_dim %1161, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %1164 = stablehlo.broadcast_in_dim %1162, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %1165 = stablehlo.slice %1158 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %1166 = stablehlo.slice %1158 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %1167 = stablehlo.negate %1166 : tensor<1x2x2xf32>
    %1168 = stablehlo.concatenate %1167, %1165, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %1169 = stablehlo.multiply %1158, %1163 : tensor<1x2x4xf32>
    %1170 = stablehlo.multiply %1168, %1164 : tensor<1x2x4xf32>
    %1171 = stablehlo.add %1169, %1170 : tensor<1x2x4xf32>
    %1172 = stablehlo.convert %1171 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1173 = stablehlo.convert %1172 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1174 = stablehlo.slice %800 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1175 = stablehlo.reshape %1174 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1176 = stablehlo.slice %802 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1177 = stablehlo.reshape %1176 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1178 = stablehlo.reshape %1173 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %1179 = stablehlo.dot_general %1178, %1175, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %1180 = stablehlo.iota dim = 0 : tensor<4xi32>
    %1181 = stablehlo.broadcast_in_dim %14, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %1182 = stablehlo.compare LE, %1180, %1181, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %1183 = stablehlo.constant dense<1> : tensor<i32>
    %1184 = stablehlo.subtract %14, %1183 : tensor<i32>
    %1185 = stablehlo.broadcast_in_dim %1184, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %1186 = stablehlo.compare GE, %1180, %1185, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %1187 = stablehlo.select %1182, %1186, %1182 : tensor<4xi1>, tensor<4xi1>
    %1188 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1189 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1190 = stablehlo.select %1187, %1188, %1189 : tensor<4xi1>, tensor<4xf32>
    %1191 = stablehlo.broadcast_in_dim %1190, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %1192 = stablehlo.add %1179, %1191 : tensor<1x1x2x4xf32>
    %1193 = stablehlo.reduce(%1192 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %1194 = stablehlo.broadcast_in_dim %1193, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %1195 = stablehlo.subtract %1192, %1194 : tensor<1x1x2x4xf32>
    %1196 = stablehlo.exponential %1195 : tensor<1x1x2x4xf32>
    %1197 = stablehlo.reduce(%1196 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %1198 = stablehlo.broadcast_in_dim %1197, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %1199 = stablehlo.divide %1196, %1198 : tensor<1x1x2x4xf32>
    %1200 = stablehlo.dot_general %1199, %1177, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %1201 = stablehlo.transpose %1200, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %1202 = stablehlo.reshape %1201 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %1203 = stablehlo.convert %1202 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1204 = stablehlo.convert %1203 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1205 = stablehlo.convert %1204 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1206 = stablehlo.convert %arg68 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1207 = stablehlo.dot_general %1205, %1206, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1208 = stablehlo.convert %1207 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1209 = stablehlo.convert %1208 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1210 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1211 = stablehlo.broadcast_in_dim %1210, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1212 = stablehlo.multiply %1209, %1209 : tensor<1x8xf32>
    %1213 = stablehlo.reduce(%1212 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1214 = stablehlo.divide %1213, %1211 : tensor<1xf32>
    %1215 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1216 = stablehlo.add %1214, %1215 : tensor<1xf32>
    %1217 = stablehlo.rsqrt %1216 : tensor<1xf32>
    %1218 = stablehlo.broadcast_in_dim %1217, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1219 = stablehlo.multiply %1209, %1218 : tensor<1x8xf32>
    %1220 = stablehlo.convert %1219 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1221 = stablehlo.convert %1220 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1222 = stablehlo.broadcast_in_dim %arg64, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1223 = stablehlo.multiply %1221, %1222 : tensor<1x8xf32>
    %1224 = stablehlo.convert %1223 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1225 = stablehlo.convert %1224 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1226 = stablehlo.add %1088, %1225 : tensor<1x8xf32>
    %1227 = stablehlo.convert %1226 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1228 = stablehlo.convert %1227 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1229 = stablehlo.add %1228, %1135 : tensor<1x8xf32>
    %1230 = stablehlo.convert %1229 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1231 = stablehlo.convert %1230 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1232 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1233 = stablehlo.multiply %1231, %1232 : tensor<1x8xf32>
    %1234 = stablehlo.convert %1233 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1235 = stablehlo.convert %1234 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1236 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1237 = stablehlo.broadcast_in_dim %1236, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1238 = stablehlo.multiply %1235, %1235 : tensor<1x8xf32>
    %1239 = stablehlo.reduce(%1238 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1240 = stablehlo.divide %1239, %1237 : tensor<1xf32>
    %1241 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1242 = stablehlo.add %1240, %1241 : tensor<1xf32>
    %1243 = stablehlo.rsqrt %1242 : tensor<1xf32>
    %1244 = stablehlo.broadcast_in_dim %1243, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1245 = stablehlo.multiply %1235, %1244 : tensor<1x8xf32>
    %1246 = stablehlo.convert %1245 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1247 = stablehlo.convert %1246 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1248 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1249 = stablehlo.multiply %1247, %1248 : tensor<1x8xf32>
    %1250 = stablehlo.convert %1249 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1251 = stablehlo.convert %1250 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1252 = stablehlo.convert %1251 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1253 = stablehlo.convert %arg70 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1254 = stablehlo.dot_general %1252, %1253, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %1255 = stablehlo.convert %1254 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1256 = stablehlo.convert %1255 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1257 = stablehlo.convert %1251 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1258 = stablehlo.convert %arg71 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1259 = stablehlo.dot_general %1257, %1258, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %1260 = stablehlo.convert %1259 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1261 = stablehlo.convert %1260 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1262 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1263 = stablehlo.broadcast_in_dim %1262, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1264 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1265 = stablehlo.broadcast_in_dim %1264, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1266 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1267 = stablehlo.broadcast_in_dim %1266, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1268 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1269 = stablehlo.broadcast_in_dim %1268, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1270 = stablehlo.multiply %1256, %1256 : tensor<1x12xf32>
    %1271 = stablehlo.multiply %1270, %1256 : tensor<1x12xf32>
    %1272 = stablehlo.multiply %1265, %1271 : tensor<1x12xf32>
    %1273 = stablehlo.add %1256, %1272 : tensor<1x12xf32>
    %1274 = stablehlo.multiply %1263, %1273 : tensor<1x12xf32>
    %1275 = stablehlo.tanh %1274 : tensor<1x12xf32>
    %1276 = stablehlo.multiply %1267, %1256 : tensor<1x12xf32>
    %1277 = stablehlo.add %1269, %1275 : tensor<1x12xf32>
    %1278 = stablehlo.multiply %1276, %1277 : tensor<1x12xf32>
    %1279 = stablehlo.multiply %1278, %1261 : tensor<1x12xf32>
    %1280 = stablehlo.convert %1279 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1281 = stablehlo.convert %1280 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1282 = stablehlo.convert %1281 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1283 = stablehlo.convert %arg72 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %1284 = stablehlo.dot_general %1282, %1283, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %1285 = stablehlo.convert %1284 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1286 = stablehlo.convert %1285 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1287 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1288 = stablehlo.broadcast_in_dim %1287, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1289 = stablehlo.multiply %1286, %1286 : tensor<1x8xf32>
    %1290 = stablehlo.reduce(%1289 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1291 = stablehlo.divide %1290, %1288 : tensor<1xf32>
    %1292 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1293 = stablehlo.add %1291, %1292 : tensor<1xf32>
    %1294 = stablehlo.rsqrt %1293 : tensor<1xf32>
    %1295 = stablehlo.broadcast_in_dim %1294, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1296 = stablehlo.multiply %1286, %1295 : tensor<1x8xf32>
    %1297 = stablehlo.convert %1296 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1298 = stablehlo.convert %1297 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1299 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1300 = stablehlo.multiply %1298, %1299 : tensor<1x8xf32>
    %1301 = stablehlo.convert %1300 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1302 = stablehlo.convert %1301 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1303 = stablehlo.add %1235, %1302 : tensor<1x8xf32>
    %1304 = stablehlo.convert %1303 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1305 = stablehlo.convert %1304 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1306 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1307 = stablehlo.broadcast_in_dim %1306, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1308 = stablehlo.multiply %1305, %1305 : tensor<1x8xf32>
    %1309 = stablehlo.reduce(%1308 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1310 = stablehlo.divide %1309, %1307 : tensor<1xf32>
    %1311 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1312 = stablehlo.add %1310, %1311 : tensor<1xf32>
    %1313 = stablehlo.rsqrt %1312 : tensor<1xf32>
    %1314 = stablehlo.broadcast_in_dim %1313, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1315 = stablehlo.multiply %1305, %1314 : tensor<1x8xf32>
    %1316 = stablehlo.convert %1315 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1317 = stablehlo.convert %1316 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1318 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1319 = stablehlo.multiply %1317, %1318 : tensor<1x8xf32>
    %1320 = stablehlo.convert %1319 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1321 = stablehlo.convert %1320 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1322 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1323 = stablehlo.divide %1321, %1322 : tensor<1x8xf32>
    %1324 = stablehlo.convert %1323 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1325 = stablehlo.convert %1324 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1326 = stablehlo.convert %1325 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1327 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1328 = stablehlo.dot_general %1326, %1327, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1329 = stablehlo.convert %1328 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1330 = stablehlo.convert %1329 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1331 = stablehlo.tanh %1330 : tensor<1x2xf32>
    %1332 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1333 = stablehlo.broadcast_in_dim %1332, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1334 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1335 = stablehlo.broadcast_in_dim %1334, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1336 = stablehlo.compare GT, %arg56, %1333, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1337 = stablehlo.select %1336, %1333, %arg56 : tensor<2x2xi1>, tensor<2x2xf32>
    %1338 = stablehlo.compare LT, %1337, %1335, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1339 = stablehlo.select %1338, %1335, %1337 : tensor<2x2xi1>, tensor<2x2xf32>
    %1340 = stablehlo.dot_general %1331, %1339, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %1341 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1342 = stablehlo.add %1340, %1341 : tensor<1x2xf32>
    %1343 = stablehlo.subtract %1305, %1088 : tensor<1x8xf32>
    %1344 = stablehlo.convert %1343 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1345 = stablehlo.convert %1344 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1346 = stablehlo.slice %1342 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %1347 = stablehlo.broadcast_in_dim %1346, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %1348 = stablehlo.multiply %1345, %1347 : tensor<1x8xf32>
    %1349 = stablehlo.convert %1348 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1350 = stablehlo.convert %1349 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1351 = stablehlo.add %1088, %1350 : tensor<1x8xf32>
    %1352 = stablehlo.convert %1351 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1353 = stablehlo.convert %1352 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1354 = stablehlo.slice %1342 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %1355 = stablehlo.broadcast_in_dim %1354, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %1356 = stablehlo.multiply %1345, %1355 : tensor<1x8xf32>
    %1357 = stablehlo.convert %1356 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1358 = stablehlo.convert %1357 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1359 = stablehlo.add %1090, %1358 : tensor<1x8xf32>
    %1360 = stablehlo.convert %1359 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1361 = stablehlo.convert %1360 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1362 = stablehlo.broadcast_in_dim %arg55, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1363 = stablehlo.multiply %1353, %1362 : tensor<1x8xf32>
    %1364 = stablehlo.convert %1363 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1365 = stablehlo.convert %1364 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1366 = stablehlo.slice %76 [0:1, 2:3, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %1367 = stablehlo.reshape %1366 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %1368 = stablehlo.convert %1365 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1369 = stablehlo.convert %arg73 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1370 = stablehlo.dot_general %1368, %1369, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1371 = stablehlo.convert %1370 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1372 = stablehlo.convert %1371 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1373 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1374 = stablehlo.broadcast_in_dim %1373, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1375 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1376 = stablehlo.broadcast_in_dim %1375, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1377 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1378 = stablehlo.broadcast_in_dim %1377, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1379 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1380 = stablehlo.broadcast_in_dim %1379, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1381 = stablehlo.multiply %1372, %1372 : tensor<1x2xf32>
    %1382 = stablehlo.multiply %1381, %1372 : tensor<1x2xf32>
    %1383 = stablehlo.multiply %1376, %1382 : tensor<1x2xf32>
    %1384 = stablehlo.add %1372, %1383 : tensor<1x2xf32>
    %1385 = stablehlo.multiply %1374, %1384 : tensor<1x2xf32>
    %1386 = stablehlo.tanh %1385 : tensor<1x2xf32>
    %1387 = stablehlo.multiply %1378, %1372 : tensor<1x2xf32>
    %1388 = stablehlo.add %1380, %1386 : tensor<1x2xf32>
    %1389 = stablehlo.multiply %1387, %1388 : tensor<1x2xf32>
    %1390 = stablehlo.multiply %1389, %1367 : tensor<1x2xf32>
    %1391 = stablehlo.convert %1390 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1392 = stablehlo.convert %1391 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1393 = stablehlo.convert %1392 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1394 = stablehlo.convert %arg74 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1395 = stablehlo.dot_general %1393, %1394, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1396 = stablehlo.convert %1395 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1397 = stablehlo.convert %1396 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1398 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1399 = stablehlo.broadcast_in_dim %1398, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1400 = stablehlo.multiply %1397, %1397 : tensor<1x8xf32>
    %1401 = stablehlo.reduce(%1400 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1402 = stablehlo.divide %1401, %1399 : tensor<1xf32>
    %1403 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1404 = stablehlo.add %1402, %1403 : tensor<1xf32>
    %1405 = stablehlo.rsqrt %1404 : tensor<1xf32>
    %1406 = stablehlo.broadcast_in_dim %1405, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1407 = stablehlo.multiply %1397, %1406 : tensor<1x8xf32>
    %1408 = stablehlo.convert %1407 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1409 = stablehlo.convert %1408 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1410 = stablehlo.broadcast_in_dim %arg75, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1411 = stablehlo.multiply %1409, %1410 : tensor<1x8xf32>
    %1412 = stablehlo.convert %1411 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1413 = stablehlo.convert %1412 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1414 = stablehlo.add %1361, %1413 : tensor<1x8xf32>
    %1415 = stablehlo.convert %1414 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1416 = stablehlo.convert %1415 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1417 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1418 = stablehlo.broadcast_in_dim %1417, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1419 = stablehlo.multiply %1353, %1353 : tensor<1x8xf32>
    %1420 = stablehlo.reduce(%1419 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1421 = stablehlo.divide %1420, %1418 : tensor<1xf32>
    %1422 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1423 = stablehlo.add %1421, %1422 : tensor<1xf32>
    %1424 = stablehlo.rsqrt %1423 : tensor<1xf32>
    %1425 = stablehlo.broadcast_in_dim %1424, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1426 = stablehlo.multiply %1353, %1425 : tensor<1x8xf32>
    %1427 = stablehlo.convert %1426 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1428 = stablehlo.convert %1427 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1429 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1430 = stablehlo.multiply %1428, %1429 : tensor<1x8xf32>
    %1431 = stablehlo.convert %1430 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1432 = stablehlo.convert %1431 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1433 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1434 = stablehlo.divide %1432, %1433 : tensor<1x8xf32>
    %1435 = stablehlo.convert %1434 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1436 = stablehlo.convert %1435 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1437 = stablehlo.convert %1436 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1438 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1439 = stablehlo.dot_general %1437, %1438, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1440 = stablehlo.convert %1439 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1441 = stablehlo.convert %1440 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1442 = stablehlo.tanh %1441 : tensor<1x2xf32>
    %1443 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1444 = stablehlo.broadcast_in_dim %1443, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1445 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1446 = stablehlo.broadcast_in_dim %1445, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1447 = stablehlo.compare GT, %arg80, %1444, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1448 = stablehlo.select %1447, %1444, %arg80 : tensor<4x2xi1>, tensor<4x2xf32>
    %1449 = stablehlo.compare LT, %1448, %1446, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1450 = stablehlo.select %1449, %1446, %1448 : tensor<4x2xi1>, tensor<4x2xf32>
    %1451 = stablehlo.dot_general %1442, %1450, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %1452 = stablehlo.reshape %1451 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %1453 = stablehlo.transpose %1452, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %1454 = stablehlo.reshape %1353 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1455 = stablehlo.reshape %1416 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1456 = stablehlo.concatenate %1454, %1455, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %1457 = stablehlo.transpose %1456, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %1458 = stablehlo.dot_general %1457, %1453, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %1459 = stablehlo.transpose %1458, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %1460 = stablehlo.add %1456, %1459 : tensor<2x1x8xf32>
    %1461 = stablehlo.convert %1460 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %1462 = stablehlo.convert %1461 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %1463 = stablehlo.slice %1462 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %1464 = stablehlo.reshape %1463 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %1465 = stablehlo.slice %1462 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %1466 = stablehlo.reshape %1465 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %1467 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1468 = stablehlo.broadcast_in_dim %1467, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1469 = stablehlo.multiply %1464, %1464 : tensor<1x8xf32>
    %1470 = stablehlo.reduce(%1469 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1471 = stablehlo.divide %1470, %1468 : tensor<1xf32>
    %1472 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1473 = stablehlo.add %1471, %1472 : tensor<1xf32>
    %1474 = stablehlo.rsqrt %1473 : tensor<1xf32>
    %1475 = stablehlo.broadcast_in_dim %1474, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1476 = stablehlo.multiply %1464, %1475 : tensor<1x8xf32>
    %1477 = stablehlo.convert %1476 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1478 = stablehlo.convert %1477 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1479 = stablehlo.broadcast_in_dim %arg84, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1480 = stablehlo.multiply %1478, %1479 : tensor<1x8xf32>
    %1481 = stablehlo.convert %1480 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1482 = stablehlo.convert %1481 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1483 = stablehlo.convert %1482 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1484 = stablehlo.convert %arg81 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1485 = stablehlo.dot_general %1483, %1484, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1486 = stablehlo.convert %1485 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1487 = stablehlo.convert %1486 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1488 = stablehlo.convert %1487 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1489 = stablehlo.convert %arg82 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1490 = stablehlo.dot_general %1488, %1489, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1491 = stablehlo.convert %1490 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1492 = stablehlo.convert %1491 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1493 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1494 = stablehlo.broadcast_in_dim %1493, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1495 = stablehlo.multiply %1492, %1492 : tensor<1x8xf32>
    %1496 = stablehlo.reduce(%1495 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1497 = stablehlo.divide %1496, %1494 : tensor<1xf32>
    %1498 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1499 = stablehlo.add %1497, %1498 : tensor<1xf32>
    %1500 = stablehlo.rsqrt %1499 : tensor<1xf32>
    %1501 = stablehlo.broadcast_in_dim %1500, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1502 = stablehlo.multiply %1492, %1501 : tensor<1x8xf32>
    %1503 = stablehlo.convert %1502 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1504 = stablehlo.convert %1503 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1505 = stablehlo.broadcast_in_dim %arg83, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1506 = stablehlo.multiply %1504, %1505 : tensor<1x8xf32>
    %1507 = stablehlo.convert %1506 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1508 = stablehlo.convert %1507 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1509 = stablehlo.add %1482, %1508 : tensor<1x8xf32>
    %1510 = stablehlo.convert %1509 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1511 = stablehlo.convert %1510 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1512 = stablehlo.reshape %14 : (tensor<i32>) -> tensor<1xi32>
    %1513 = stablehlo.convert %1482 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1514 = stablehlo.convert %arg88 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1515 = stablehlo.dot_general %1513, %1514, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1516 = stablehlo.convert %1515 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1517 = stablehlo.convert %1516 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1518 = stablehlo.reshape %1517 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %1519 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %1520 = stablehlo.broadcast_in_dim %1519, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1521 = stablehlo.multiply %1518, %1518 : tensor<1x2x4xf32>
    %1522 = stablehlo.reduce(%1521 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %1523 = stablehlo.divide %1522, %1520 : tensor<1x2xf32>
    %1524 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1525 = stablehlo.add %1523, %1524 : tensor<1x2xf32>
    %1526 = stablehlo.rsqrt %1525 : tensor<1x2xf32>
    %1527 = stablehlo.broadcast_in_dim %1526, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %1528 = stablehlo.multiply %1518, %1527 : tensor<1x2x4xf32>
    %1529 = stablehlo.convert %1528 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1530 = stablehlo.convert %1529 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1531 = stablehlo.broadcast_in_dim %arg90, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %1532 = stablehlo.multiply %1530, %1531 : tensor<1x2x4xf32>
    %1533 = stablehlo.convert %1532 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1534 = stablehlo.convert %1533 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1535 = stablehlo.reshape %14 : (tensor<i32>) -> tensor<1xi32>
    %1536 = stablehlo.reshape %1535 : (tensor<1xi32>) -> tensor<1x1xi32>
    %1537 = "stablehlo.gather"(%7, %1536) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %1538 = "stablehlo.gather"(%8, %1536) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %1539 = stablehlo.broadcast_in_dim %1537, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %1540 = stablehlo.broadcast_in_dim %1538, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %1541 = stablehlo.slice %1534 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %1542 = stablehlo.slice %1534 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %1543 = stablehlo.negate %1542 : tensor<1x2x2xf32>
    %1544 = stablehlo.concatenate %1543, %1541, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %1545 = stablehlo.multiply %1534, %1539 : tensor<1x2x4xf32>
    %1546 = stablehlo.multiply %1544, %1540 : tensor<1x2x4xf32>
    %1547 = stablehlo.add %1545, %1546 : tensor<1x2x4xf32>
    %1548 = stablehlo.convert %1547 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1549 = stablehlo.convert %1548 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1550 = stablehlo.slice %800 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1551 = stablehlo.reshape %1550 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1552 = stablehlo.slice %802 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1553 = stablehlo.reshape %1552 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1554 = stablehlo.reshape %1549 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %1555 = stablehlo.dot_general %1554, %1551, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %1556 = stablehlo.iota dim = 0 : tensor<4xi32>
    %1557 = stablehlo.broadcast_in_dim %14, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %1558 = stablehlo.compare LE, %1556, %1557, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %1559 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1560 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1561 = stablehlo.select %1558, %1559, %1560 : tensor<4xi1>, tensor<4xf32>
    %1562 = stablehlo.broadcast_in_dim %1561, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %1563 = stablehlo.add %1555, %1562 : tensor<1x1x2x4xf32>
    %1564 = stablehlo.reduce(%1563 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %1565 = stablehlo.broadcast_in_dim %1564, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %1566 = stablehlo.subtract %1563, %1565 : tensor<1x1x2x4xf32>
    %1567 = stablehlo.exponential %1566 : tensor<1x1x2x4xf32>
    %1568 = stablehlo.reduce(%1567 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %1569 = stablehlo.broadcast_in_dim %1568, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %1570 = stablehlo.divide %1567, %1569 : tensor<1x1x2x4xf32>
    %1571 = stablehlo.dot_general %1570, %1553, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %1572 = stablehlo.transpose %1571, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %1573 = stablehlo.reshape %1572 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %1574 = stablehlo.convert %1573 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1575 = stablehlo.convert %1574 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1576 = stablehlo.convert %1575 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1577 = stablehlo.convert %arg89 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1578 = stablehlo.dot_general %1576, %1577, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1579 = stablehlo.convert %1578 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1580 = stablehlo.convert %1579 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1581 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1582 = stablehlo.broadcast_in_dim %1581, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1583 = stablehlo.multiply %1580, %1580 : tensor<1x8xf32>
    %1584 = stablehlo.reduce(%1583 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1585 = stablehlo.divide %1584, %1582 : tensor<1xf32>
    %1586 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1587 = stablehlo.add %1585, %1586 : tensor<1xf32>
    %1588 = stablehlo.rsqrt %1587 : tensor<1xf32>
    %1589 = stablehlo.broadcast_in_dim %1588, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1590 = stablehlo.multiply %1580, %1589 : tensor<1x8xf32>
    %1591 = stablehlo.convert %1590 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1592 = stablehlo.convert %1591 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1593 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1594 = stablehlo.multiply %1592, %1593 : tensor<1x8xf32>
    %1595 = stablehlo.convert %1594 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1596 = stablehlo.convert %1595 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1597 = stablehlo.add %1464, %1596 : tensor<1x8xf32>
    %1598 = stablehlo.convert %1597 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1599 = stablehlo.convert %1598 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1600 = stablehlo.add %1599, %1511 : tensor<1x8xf32>
    %1601 = stablehlo.convert %1600 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1602 = stablehlo.convert %1601 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1603 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1604 = stablehlo.multiply %1602, %1603 : tensor<1x8xf32>
    %1605 = stablehlo.convert %1604 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1606 = stablehlo.convert %1605 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1607 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1608 = stablehlo.broadcast_in_dim %1607, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1609 = stablehlo.multiply %1606, %1606 : tensor<1x8xf32>
    %1610 = stablehlo.reduce(%1609 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1611 = stablehlo.divide %1610, %1608 : tensor<1xf32>
    %1612 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1613 = stablehlo.add %1611, %1612 : tensor<1xf32>
    %1614 = stablehlo.rsqrt %1613 : tensor<1xf32>
    %1615 = stablehlo.broadcast_in_dim %1614, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1616 = stablehlo.multiply %1606, %1615 : tensor<1x8xf32>
    %1617 = stablehlo.convert %1616 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1618 = stablehlo.convert %1617 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1619 = stablehlo.broadcast_in_dim %arg86, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1620 = stablehlo.multiply %1618, %1619 : tensor<1x8xf32>
    %1621 = stablehlo.convert %1620 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1622 = stablehlo.convert %1621 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1623 = stablehlo.convert %1622 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1624 = stablehlo.convert %arg91 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1625 = stablehlo.dot_general %1623, %1624, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %1626 = stablehlo.convert %1625 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1627 = stablehlo.convert %1626 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1628 = stablehlo.convert %1622 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1629 = stablehlo.convert %arg92 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1630 = stablehlo.dot_general %1628, %1629, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %1631 = stablehlo.convert %1630 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1632 = stablehlo.convert %1631 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1633 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1634 = stablehlo.broadcast_in_dim %1633, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1635 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1636 = stablehlo.broadcast_in_dim %1635, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1637 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1638 = stablehlo.broadcast_in_dim %1637, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1639 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1640 = stablehlo.broadcast_in_dim %1639, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1641 = stablehlo.multiply %1627, %1627 : tensor<1x12xf32>
    %1642 = stablehlo.multiply %1641, %1627 : tensor<1x12xf32>
    %1643 = stablehlo.multiply %1636, %1642 : tensor<1x12xf32>
    %1644 = stablehlo.add %1627, %1643 : tensor<1x12xf32>
    %1645 = stablehlo.multiply %1634, %1644 : tensor<1x12xf32>
    %1646 = stablehlo.tanh %1645 : tensor<1x12xf32>
    %1647 = stablehlo.multiply %1638, %1627 : tensor<1x12xf32>
    %1648 = stablehlo.add %1640, %1646 : tensor<1x12xf32>
    %1649 = stablehlo.multiply %1647, %1648 : tensor<1x12xf32>
    %1650 = stablehlo.multiply %1649, %1632 : tensor<1x12xf32>
    %1651 = stablehlo.convert %1650 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1652 = stablehlo.convert %1651 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1653 = stablehlo.convert %1652 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1654 = stablehlo.convert %arg93 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %1655 = stablehlo.dot_general %1653, %1654, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %1656 = stablehlo.convert %1655 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1657 = stablehlo.convert %1656 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1658 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1659 = stablehlo.broadcast_in_dim %1658, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1660 = stablehlo.multiply %1657, %1657 : tensor<1x8xf32>
    %1661 = stablehlo.reduce(%1660 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1662 = stablehlo.divide %1661, %1659 : tensor<1xf32>
    %1663 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1664 = stablehlo.add %1662, %1663 : tensor<1xf32>
    %1665 = stablehlo.rsqrt %1664 : tensor<1xf32>
    %1666 = stablehlo.broadcast_in_dim %1665, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1667 = stablehlo.multiply %1657, %1666 : tensor<1x8xf32>
    %1668 = stablehlo.convert %1667 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1669 = stablehlo.convert %1668 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1670 = stablehlo.broadcast_in_dim %arg87, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1671 = stablehlo.multiply %1669, %1670 : tensor<1x8xf32>
    %1672 = stablehlo.convert %1671 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1673 = stablehlo.convert %1672 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1674 = stablehlo.add %1606, %1673 : tensor<1x8xf32>
    %1675 = stablehlo.convert %1674 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1676 = stablehlo.convert %1675 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1677 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1678 = stablehlo.broadcast_in_dim %1677, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1679 = stablehlo.multiply %1676, %1676 : tensor<1x8xf32>
    %1680 = stablehlo.reduce(%1679 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1681 = stablehlo.divide %1680, %1678 : tensor<1xf32>
    %1682 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1683 = stablehlo.add %1681, %1682 : tensor<1xf32>
    %1684 = stablehlo.rsqrt %1683 : tensor<1xf32>
    %1685 = stablehlo.broadcast_in_dim %1684, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1686 = stablehlo.multiply %1676, %1685 : tensor<1x8xf32>
    %1687 = stablehlo.convert %1686 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1688 = stablehlo.convert %1687 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1689 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1690 = stablehlo.multiply %1688, %1689 : tensor<1x8xf32>
    %1691 = stablehlo.convert %1690 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1692 = stablehlo.convert %1691 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1693 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1694 = stablehlo.divide %1692, %1693 : tensor<1x8xf32>
    %1695 = stablehlo.convert %1694 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1696 = stablehlo.convert %1695 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1697 = stablehlo.convert %1696 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1698 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1699 = stablehlo.dot_general %1697, %1698, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1700 = stablehlo.convert %1699 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1701 = stablehlo.convert %1700 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1702 = stablehlo.tanh %1701 : tensor<1x2xf32>
    %1703 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1704 = stablehlo.broadcast_in_dim %1703, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1705 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1706 = stablehlo.broadcast_in_dim %1705, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1707 = stablehlo.compare GT, %arg77, %1704, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1708 = stablehlo.select %1707, %1704, %arg77 : tensor<2x2xi1>, tensor<2x2xf32>
    %1709 = stablehlo.compare LT, %1708, %1706, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1710 = stablehlo.select %1709, %1706, %1708 : tensor<2x2xi1>, tensor<2x2xf32>
    %1711 = stablehlo.dot_general %1702, %1710, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %1712 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1713 = stablehlo.add %1711, %1712 : tensor<1x2xf32>
    %1714 = stablehlo.subtract %1676, %1464 : tensor<1x8xf32>
    %1715 = stablehlo.convert %1714 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1716 = stablehlo.convert %1715 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1717 = stablehlo.slice %1713 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %1718 = stablehlo.broadcast_in_dim %1717, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %1719 = stablehlo.multiply %1716, %1718 : tensor<1x8xf32>
    %1720 = stablehlo.convert %1719 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1721 = stablehlo.convert %1720 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1722 = stablehlo.add %1464, %1721 : tensor<1x8xf32>
    %1723 = stablehlo.convert %1722 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1724 = stablehlo.convert %1723 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1725 = stablehlo.slice %1713 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %1726 = stablehlo.broadcast_in_dim %1725, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %1727 = stablehlo.multiply %1716, %1726 : tensor<1x8xf32>
    %1728 = stablehlo.convert %1727 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1729 = stablehlo.convert %1728 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1730 = stablehlo.add %1466, %1729 : tensor<1x8xf32>
    %1731 = stablehlo.convert %1730 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1732 = stablehlo.convert %1731 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1733 = stablehlo.broadcast_in_dim %arg76, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1734 = stablehlo.multiply %1724, %1733 : tensor<1x8xf32>
    %1735 = stablehlo.convert %1734 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1736 = stablehlo.convert %1735 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1737 = stablehlo.slice %76 [0:1, 3:4, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %1738 = stablehlo.reshape %1737 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %1739 = stablehlo.convert %1736 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1740 = stablehlo.convert %arg94 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1741 = stablehlo.dot_general %1739, %1740, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1742 = stablehlo.convert %1741 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1743 = stablehlo.convert %1742 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1744 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1745 = stablehlo.broadcast_in_dim %1744, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1746 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1747 = stablehlo.broadcast_in_dim %1746, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1748 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1749 = stablehlo.broadcast_in_dim %1748, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1750 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1751 = stablehlo.broadcast_in_dim %1750, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1752 = stablehlo.multiply %1743, %1743 : tensor<1x2xf32>
    %1753 = stablehlo.multiply %1752, %1743 : tensor<1x2xf32>
    %1754 = stablehlo.multiply %1747, %1753 : tensor<1x2xf32>
    %1755 = stablehlo.add %1743, %1754 : tensor<1x2xf32>
    %1756 = stablehlo.multiply %1745, %1755 : tensor<1x2xf32>
    %1757 = stablehlo.tanh %1756 : tensor<1x2xf32>
    %1758 = stablehlo.multiply %1749, %1743 : tensor<1x2xf32>
    %1759 = stablehlo.add %1751, %1757 : tensor<1x2xf32>
    %1760 = stablehlo.multiply %1758, %1759 : tensor<1x2xf32>
    %1761 = stablehlo.multiply %1760, %1738 : tensor<1x2xf32>
    %1762 = stablehlo.convert %1761 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1763 = stablehlo.convert %1762 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1764 = stablehlo.convert %1763 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1765 = stablehlo.convert %arg95 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1766 = stablehlo.dot_general %1764, %1765, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1767 = stablehlo.convert %1766 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1768 = stablehlo.convert %1767 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1769 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1770 = stablehlo.broadcast_in_dim %1769, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1771 = stablehlo.multiply %1768, %1768 : tensor<1x8xf32>
    %1772 = stablehlo.reduce(%1771 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1773 = stablehlo.divide %1772, %1770 : tensor<1xf32>
    %1774 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1775 = stablehlo.add %1773, %1774 : tensor<1xf32>
    %1776 = stablehlo.rsqrt %1775 : tensor<1xf32>
    %1777 = stablehlo.broadcast_in_dim %1776, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1778 = stablehlo.multiply %1768, %1777 : tensor<1x8xf32>
    %1779 = stablehlo.convert %1778 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1780 = stablehlo.convert %1779 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1781 = stablehlo.broadcast_in_dim %arg96, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1782 = stablehlo.multiply %1780, %1781 : tensor<1x8xf32>
    %1783 = stablehlo.convert %1782 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1784 = stablehlo.convert %1783 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1785 = stablehlo.add %1732, %1784 : tensor<1x8xf32>
    %1786 = stablehlo.convert %1785 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1787 = stablehlo.convert %1786 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1788 = stablehlo.multiply %1724, %1724 : tensor<1x8xf32>
    %1789 = stablehlo.convert %1788 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1790 = stablehlo.convert %1789 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1791 = stablehlo.reduce(%1790 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1792 = stablehlo.convert %1791 : (tensor<1xf32>) -> tensor<1xbf16>
    %1793 = stablehlo.convert %1792 : (tensor<1xbf16>) -> tensor<1xf32>
    %1794 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1795 = stablehlo.broadcast_in_dim %1794, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1796 = stablehlo.divide %1793, %1795 : tensor<1xf32>
    %1797 = stablehlo.convert %1796 : (tensor<1xf32>) -> tensor<1xbf16>
    %1798 = stablehlo.convert %1797 : (tensor<1xbf16>) -> tensor<1xf32>
    %1799 = stablehlo.sqrt %1798 : tensor<1xf32>
    %1800 = stablehlo.convert %1799 : (tensor<1xf32>) -> tensor<1xbf16>
    %1801 = stablehlo.convert %1800 : (tensor<1xbf16>) -> tensor<1xf32>
    %1802 = stablehlo.convert %1787 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1803 = stablehlo.convert %arg6 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1804 = stablehlo.dot_general %1802, %1803, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1805 = stablehlo.convert %1804 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1806 = stablehlo.convert %1805 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1807 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1808 = stablehlo.broadcast_in_dim %1807, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1809 = stablehlo.multiply %1806, %1806 : tensor<1x8xf32>
    %1810 = stablehlo.convert %1809 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1811 = stablehlo.convert %1810 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1812 = stablehlo.reduce(%1811 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1813 = stablehlo.convert %1812 : (tensor<1xf32>) -> tensor<1xbf16>
    %1814 = stablehlo.convert %1813 : (tensor<1xbf16>) -> tensor<1xf32>
    %1815 = stablehlo.divide %1814, %1808 : tensor<1xf32>
    %1816 = stablehlo.convert %1815 : (tensor<1xf32>) -> tensor<1xbf16>
    %1817 = stablehlo.convert %1816 : (tensor<1xbf16>) -> tensor<1xf32>
    %1818 = stablehlo.sqrt %1817 : tensor<1xf32>
    %1819 = stablehlo.convert %1818 : (tensor<1xf32>) -> tensor<1xbf16>
    %1820 = stablehlo.convert %1819 : (tensor<1xbf16>) -> tensor<1xf32>
    %1821 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1822 = stablehlo.compare GT, %1820, %1821, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %1823 = stablehlo.select %1822, %1820, %1821 : tensor<1xi1>, tensor<1xf32>
    %1824 = stablehlo.convert %1823 : (tensor<1xf32>) -> tensor<1xbf16>
    %1825 = stablehlo.convert %1824 : (tensor<1xbf16>) -> tensor<1xf32>
    %1826 = stablehlo.divide %1801, %1825 : tensor<1xf32>
    %1827 = stablehlo.convert %1826 : (tensor<1xf32>) -> tensor<1xbf16>
    %1828 = stablehlo.convert %1827 : (tensor<1xbf16>) -> tensor<1xf32>
    %1829 = stablehlo.broadcast_in_dim %1828, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1830 = stablehlo.multiply %1806, %1829 : tensor<1x8xf32>
    %1831 = stablehlo.convert %1830 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1832 = stablehlo.convert %1831 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1833 = stablehlo.reshape %1724 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1834 = stablehlo.reshape %1832 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1835 = stablehlo.concatenate %1833, %1834, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %1836 = stablehlo.reduce(%1835 init: %1) applies stablehlo.add across dimensions = [0] : (tensor<2x1x8xf32>, tensor<f32>) -> tensor<1x8xf32>
    %1837 = stablehlo.convert %1836 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1838 = stablehlo.convert %1837 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1839 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1840 = stablehlo.broadcast_in_dim %1839, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1841 = stablehlo.multiply %1838, %1840 : tensor<1x8xf32>
    %1842 = stablehlo.convert %1841 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1843 = stablehlo.convert %1842 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1844 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1845 = stablehlo.broadcast_in_dim %1844, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1846 = stablehlo.multiply %1843, %1843 : tensor<1x8xf32>
    %1847 = stablehlo.reduce(%1846 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1848 = stablehlo.divide %1847, %1845 : tensor<1xf32>
    %1849 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1850 = stablehlo.add %1848, %1849 : tensor<1xf32>
    %1851 = stablehlo.rsqrt %1850 : tensor<1xf32>
    %1852 = stablehlo.broadcast_in_dim %1851, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1853 = stablehlo.multiply %1843, %1852 : tensor<1x8xf32>
    %1854 = stablehlo.convert %1853 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1855 = stablehlo.convert %1854 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1856 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1857 = stablehlo.multiply %1855, %1856 : tensor<1x8xf32>
    %1858 = stablehlo.convert %1857 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1859 = stablehlo.convert %1858 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1860 = stablehlo.reshape %1859 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1861 = stablehlo.convert %1860 : (tensor<8xf32>) -> tensor<8xbf16>
    %1862 = stablehlo.convert %arg0 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1863 = stablehlo.dot_general %1861, %1862, contracting_dims = [0] x [1] : (tensor<8xbf16>, tensor<12x8xbf16>) -> tensor<12xf32>
    %1864 = stablehlo.convert %1863 : (tensor<12xf32>) -> tensor<12xbf16>
    %1865 = stablehlo.convert %1864 : (tensor<12xbf16>) -> tensor<12xf32>
    %1866 = stablehlo.constant dense<0x41F00000> : tensor<f32>
    %1867 = stablehlo.broadcast_in_dim %1866, dims = [] : (tensor<f32>) -> tensor<12xf32>
    %1868 = stablehlo.divide %1865, %1867 : tensor<12xf32>
    %1869 = stablehlo.convert %1868 : (tensor<12xf32>) -> tensor<12xbf16>
    %1870 = stablehlo.convert %1869 : (tensor<12xbf16>) -> tensor<12xf32>
    %1871 = stablehlo.tanh %1870 : tensor<12xf32>
    %1872 = stablehlo.convert %1871 : (tensor<12xf32>) -> tensor<12xbf16>
    %1873 = stablehlo.convert %1872 : (tensor<12xbf16>) -> tensor<12xf32>
    %1874 = stablehlo.multiply %1873, %1867 : tensor<12xf32>
    %1875 = stablehlo.convert %1874 : (tensor<12xf32>) -> tensor<12xbf16>
    %1876 = stablehlo.convert %1875 : (tensor<12xbf16>) -> tensor<12xf32>
    %1877 = stablehlo.reshape %1876 : (tensor<12xf32>) -> tensor<1x12xf32>
    %1878 = stablehlo.constant dense<0> : tensor<i32>
    %1879 = stablehlo.constant dense<0> : tensor<i32>
    %1880 = stablehlo.reshape %800 : (tensor<2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %1881 = stablehlo.dynamic_update_slice %arg100, %1880, %1879, %1878, %1878, %1878, %1878 : (tensor<4x2x4x1x4xf32>, tensor<1x2x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x4x1x4xf32>
    %1882 = stablehlo.reshape %802 : (tensor<2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %1883 = stablehlo.dynamic_update_slice %arg101, %1882, %1879, %1878, %1878, %1878, %1878 : (tensor<4x2x4x1x4xf32>, tensor<1x2x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x4x1x4xf32>
    %1884 = stablehlo.slice %arg97 [1:2] : (tensor<4xi32>) -> tensor<1xi32>
    %1885 = stablehlo.reshape %1884 : (tensor<1xi32>) -> tensor<i32>
    %1886 = stablehlo.slice %arg98 [1:2] : (tensor<4xi32>) -> tensor<1xi32>
    %1887 = stablehlo.reshape %1886 : (tensor<1xi32>) -> tensor<i32>
    %1888 = stablehlo.slice %1881 [1:2, 0:2, 0:4, 0:1, 0:4] : (tensor<4x2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %1889 = stablehlo.reshape %1888 : (tensor<1x2x4x1x4xf32>) -> tensor<2x4x1x4xf32>
    %1890 = stablehlo.slice %1883 [1:2, 0:2, 0:4, 0:1, 0:4] : (tensor<4x2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %1891 = stablehlo.reshape %1890 : (tensor<1x2x4x1x4xf32>) -> tensor<2x4x1x4xf32>
    %1892 = stablehlo.reshape %1885 : (tensor<i32>) -> tensor<1xi32>
    %1893 = stablehlo.reshape %1892 : (tensor<1xi32>) -> tensor<1x1xi32>
    %1894 = "stablehlo.gather"(%arg0, %1893) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<12x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %1895 = stablehlo.constant dense<0x40350000> : tensor<f32>
    %1896 = stablehlo.broadcast_in_dim %1895, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1897 = stablehlo.multiply %1894, %1896 : tensor<1x8xf32>
    %1898 = stablehlo.convert %1897 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1899 = stablehlo.convert %1898 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1900 = stablehlo.constant dense<10> : tensor<i32>
    %1901 = stablehlo.broadcast_in_dim %1900, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %1902 = stablehlo.constant dense<0> : tensor<i32>
    %1903 = stablehlo.broadcast_in_dim %1902, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %1904 = stablehlo.compare GE, %1892, %1903, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %1905 = stablehlo.compare LT, %1892, %1901, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %1906 = stablehlo.select %1904, %1905, %1904 : tensor<1xi1>, tensor<1xi1>
    %1907 = stablehlo.select %1906, %1892, %1903 : tensor<1xi1>, tensor<1xi32>
    %1908 = stablehlo.reshape %1907 : (tensor<1xi32>) -> tensor<1x1xi32>
    %1909 = "stablehlo.gather"(%arg1, %1908) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %1910 = stablehlo.constant dense<0x3FB50000> : tensor<f32>
    %1911 = stablehlo.broadcast_in_dim %1910, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1912 = stablehlo.multiply %1909, %1911 : tensor<1x8xf32>
    %1913 = stablehlo.convert %1912 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1914 = stablehlo.convert %1913 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1915 = stablehlo.convert %1899 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1916 = stablehlo.convert %arg2 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1917 = stablehlo.dot_general %1915, %1916, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1918 = stablehlo.convert %1917 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1919 = stablehlo.convert %1918 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1920 = stablehlo.constant dense<0x3EB50000> : tensor<f32>
    %1921 = stablehlo.broadcast_in_dim %1920, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1922 = stablehlo.multiply %1919, %1921 : tensor<1x8xf32>
    %1923 = stablehlo.convert %1922 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1924 = stablehlo.convert %1923 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1925 = stablehlo.reshape %1924 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %1926 = stablehlo.constant dense<0x40000000> : tensor<f32>
    %1927 = stablehlo.broadcast_in_dim %1926, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %1928 = stablehlo.multiply %1925, %1925 : tensor<1x4x2xf32>
    %1929 = stablehlo.reduce(%1928 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x4x2xf32>, tensor<f32>) -> tensor<1x4xf32>
    %1930 = stablehlo.divide %1929, %1927 : tensor<1x4xf32>
    %1931 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %1932 = stablehlo.add %1930, %1931 : tensor<1x4xf32>
    %1933 = stablehlo.rsqrt %1932 : tensor<1x4xf32>
    %1934 = stablehlo.broadcast_in_dim %1933, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<1x4x2xf32>
    %1935 = stablehlo.multiply %1925, %1934 : tensor<1x4x2xf32>
    %1936 = stablehlo.convert %1935 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %1937 = stablehlo.convert %1936 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %1938 = stablehlo.broadcast_in_dim %arg3, dims = [2] : (tensor<2xf32>) -> tensor<1x4x2xf32>
    %1939 = stablehlo.multiply %1937, %1938 : tensor<1x4x2xf32>
    %1940 = stablehlo.convert %1939 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %1941 = stablehlo.convert %1940 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %1942 = stablehlo.reshape %1914 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %1943 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x4x2xf32>
    %1944 = stablehlo.add %1941, %1942 : tensor<1x4x2xf32>
    %1945 = stablehlo.convert %1944 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %1946 = stablehlo.convert %1945 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %1947 = stablehlo.multiply %1946, %1943 : tensor<1x4x2xf32>
    %1948 = stablehlo.convert %1947 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %1949 = stablehlo.convert %1948 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %1950 = stablehlo.multiply %1899, %1899 : tensor<1x8xf32>
    %1951 = stablehlo.convert %1950 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1952 = stablehlo.convert %1951 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1953 = stablehlo.reduce(%1952 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1954 = stablehlo.convert %1953 : (tensor<1xf32>) -> tensor<1xbf16>
    %1955 = stablehlo.convert %1954 : (tensor<1xbf16>) -> tensor<1xf32>
    %1956 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1957 = stablehlo.broadcast_in_dim %1956, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1958 = stablehlo.divide %1955, %1957 : tensor<1xf32>
    %1959 = stablehlo.convert %1958 : (tensor<1xf32>) -> tensor<1xbf16>
    %1960 = stablehlo.convert %1959 : (tensor<1xbf16>) -> tensor<1xf32>
    %1961 = stablehlo.sqrt %1960 : tensor<1xf32>
    %1962 = stablehlo.convert %1961 : (tensor<1xf32>) -> tensor<1xbf16>
    %1963 = stablehlo.convert %1962 : (tensor<1xbf16>) -> tensor<1xf32>
    %1964 = stablehlo.convert %1899 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1965 = stablehlo.convert %arg5 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1966 = stablehlo.dot_general %1964, %1965, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1967 = stablehlo.convert %1966 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1968 = stablehlo.convert %1967 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1969 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1970 = stablehlo.broadcast_in_dim %1969, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1971 = stablehlo.multiply %1968, %1968 : tensor<1x8xf32>
    %1972 = stablehlo.convert %1971 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1973 = stablehlo.convert %1972 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1974 = stablehlo.reduce(%1973 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1975 = stablehlo.convert %1974 : (tensor<1xf32>) -> tensor<1xbf16>
    %1976 = stablehlo.convert %1975 : (tensor<1xbf16>) -> tensor<1xf32>
    %1977 = stablehlo.divide %1976, %1970 : tensor<1xf32>
    %1978 = stablehlo.convert %1977 : (tensor<1xf32>) -> tensor<1xbf16>
    %1979 = stablehlo.convert %1978 : (tensor<1xbf16>) -> tensor<1xf32>
    %1980 = stablehlo.sqrt %1979 : tensor<1xf32>
    %1981 = stablehlo.convert %1980 : (tensor<1xf32>) -> tensor<1xbf16>
    %1982 = stablehlo.convert %1981 : (tensor<1xbf16>) -> tensor<1xf32>
    %1983 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1984 = stablehlo.compare GT, %1982, %1983, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %1985 = stablehlo.select %1984, %1982, %1983 : tensor<1xi1>, tensor<1xf32>
    %1986 = stablehlo.convert %1985 : (tensor<1xf32>) -> tensor<1xbf16>
    %1987 = stablehlo.convert %1986 : (tensor<1xbf16>) -> tensor<1xf32>
    %1988 = stablehlo.divide %1963, %1987 : tensor<1xf32>
    %1989 = stablehlo.convert %1988 : (tensor<1xf32>) -> tensor<1xbf16>
    %1990 = stablehlo.convert %1989 : (tensor<1xbf16>) -> tensor<1xf32>
    %1991 = stablehlo.broadcast_in_dim %1990, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1992 = stablehlo.multiply %1968, %1991 : tensor<1x8xf32>
    %1993 = stablehlo.convert %1992 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1994 = stablehlo.convert %1993 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1995 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1996 = stablehlo.broadcast_in_dim %1995, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1997 = stablehlo.multiply %1899, %1899 : tensor<1x8xf32>
    %1998 = stablehlo.reduce(%1997 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1999 = stablehlo.divide %1998, %1996 : tensor<1xf32>
    %2000 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2001 = stablehlo.add %1999, %2000 : tensor<1xf32>
    %2002 = stablehlo.rsqrt %2001 : tensor<1xf32>
    %2003 = stablehlo.broadcast_in_dim %2002, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2004 = stablehlo.multiply %1899, %2003 : tensor<1x8xf32>
    %2005 = stablehlo.convert %2004 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2006 = stablehlo.convert %2005 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2007 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2008 = stablehlo.multiply %2006, %2007 : tensor<1x8xf32>
    %2009 = stablehlo.convert %2008 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2010 = stablehlo.convert %2009 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2011 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %2012 = stablehlo.divide %2010, %2011 : tensor<1x8xf32>
    %2013 = stablehlo.convert %2012 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2014 = stablehlo.convert %2013 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2015 = stablehlo.convert %2014 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2016 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2017 = stablehlo.dot_general %2015, %2016, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2018 = stablehlo.convert %2017 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2019 = stablehlo.convert %2018 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2020 = stablehlo.tanh %2019 : tensor<1x2xf32>
    %2021 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %2022 = stablehlo.broadcast_in_dim %2021, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %2023 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %2024 = stablehlo.broadcast_in_dim %2023, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %2025 = stablehlo.compare GT, %arg11, %2022, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %2026 = stablehlo.select %2025, %2022, %arg11 : tensor<4x2xi1>, tensor<4x2xf32>
    %2027 = stablehlo.compare LT, %2026, %2024, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %2028 = stablehlo.select %2027, %2024, %2026 : tensor<4x2xi1>, tensor<4x2xf32>
    %2029 = stablehlo.dot_general %2020, %2028, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %2030 = stablehlo.reshape %2029 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %2031 = stablehlo.transpose %2030, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %2032 = stablehlo.reshape %1899 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %2033 = stablehlo.reshape %1994 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %2034 = stablehlo.concatenate %2032, %2033, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %2035 = stablehlo.transpose %2034, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %2036 = stablehlo.dot_general %2035, %2031, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %2037 = stablehlo.transpose %2036, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %2038 = stablehlo.add %2034, %2037 : tensor<2x1x8xf32>
    %2039 = stablehlo.convert %2038 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %2040 = stablehlo.convert %2039 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %2041 = stablehlo.slice %2040 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %2042 = stablehlo.reshape %2041 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %2043 = stablehlo.slice %2040 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %2044 = stablehlo.reshape %2043 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %2045 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2046 = stablehlo.broadcast_in_dim %2045, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2047 = stablehlo.multiply %2042, %2042 : tensor<1x8xf32>
    %2048 = stablehlo.reduce(%2047 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2049 = stablehlo.divide %2048, %2046 : tensor<1xf32>
    %2050 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2051 = stablehlo.add %2049, %2050 : tensor<1xf32>
    %2052 = stablehlo.rsqrt %2051 : tensor<1xf32>
    %2053 = stablehlo.broadcast_in_dim %2052, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2054 = stablehlo.multiply %2042, %2053 : tensor<1x8xf32>
    %2055 = stablehlo.convert %2054 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2056 = stablehlo.convert %2055 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2057 = stablehlo.broadcast_in_dim %arg15, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2058 = stablehlo.multiply %2056, %2057 : tensor<1x8xf32>
    %2059 = stablehlo.convert %2058 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2060 = stablehlo.convert %2059 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2061 = stablehlo.convert %2060 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2062 = stablehlo.convert %arg12 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2063 = stablehlo.dot_general %2061, %2062, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2064 = stablehlo.convert %2063 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2065 = stablehlo.convert %2064 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2066 = stablehlo.convert %2065 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2067 = stablehlo.convert %arg13 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %2068 = stablehlo.dot_general %2066, %2067, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %2069 = stablehlo.convert %2068 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2070 = stablehlo.convert %2069 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2071 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2072 = stablehlo.broadcast_in_dim %2071, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2073 = stablehlo.multiply %2070, %2070 : tensor<1x8xf32>
    %2074 = stablehlo.reduce(%2073 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2075 = stablehlo.divide %2074, %2072 : tensor<1xf32>
    %2076 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2077 = stablehlo.add %2075, %2076 : tensor<1xf32>
    %2078 = stablehlo.rsqrt %2077 : tensor<1xf32>
    %2079 = stablehlo.broadcast_in_dim %2078, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2080 = stablehlo.multiply %2070, %2079 : tensor<1x8xf32>
    %2081 = stablehlo.convert %2080 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2082 = stablehlo.convert %2081 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2083 = stablehlo.broadcast_in_dim %arg14, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2084 = stablehlo.multiply %2082, %2083 : tensor<1x8xf32>
    %2085 = stablehlo.convert %2084 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2086 = stablehlo.convert %2085 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2087 = stablehlo.add %2060, %2086 : tensor<1x8xf32>
    %2088 = stablehlo.convert %2087 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2089 = stablehlo.convert %2088 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2090 = stablehlo.reshape %1887 : (tensor<i32>) -> tensor<1xi32>
    %2091 = stablehlo.convert %2060 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2092 = stablehlo.convert %arg19 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %2093 = stablehlo.dot_general %2091, %2092, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %2094 = stablehlo.convert %2093 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2095 = stablehlo.convert %2094 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2096 = stablehlo.reshape %2095 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %2097 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %2098 = stablehlo.broadcast_in_dim %2097, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2099 = stablehlo.multiply %2096, %2096 : tensor<1x2x4xf32>
    %2100 = stablehlo.reduce(%2099 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %2101 = stablehlo.divide %2100, %2098 : tensor<1x2xf32>
    %2102 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2103 = stablehlo.add %2101, %2102 : tensor<1x2xf32>
    %2104 = stablehlo.rsqrt %2103 : tensor<1x2xf32>
    %2105 = stablehlo.broadcast_in_dim %2104, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %2106 = stablehlo.multiply %2096, %2105 : tensor<1x2x4xf32>
    %2107 = stablehlo.convert %2106 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %2108 = stablehlo.convert %2107 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %2109 = stablehlo.broadcast_in_dim %arg23, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %2110 = stablehlo.multiply %2108, %2109 : tensor<1x2x4xf32>
    %2111 = stablehlo.convert %2110 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %2112 = stablehlo.convert %2111 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %2113 = stablehlo.reshape %1887 : (tensor<i32>) -> tensor<1xi32>
    %2114 = stablehlo.reshape %2113 : (tensor<1xi32>) -> tensor<1x1xi32>
    %2115 = "stablehlo.gather"(%9, %2114) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %2116 = "stablehlo.gather"(%10, %2114) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %2117 = stablehlo.broadcast_in_dim %2115, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %2118 = stablehlo.broadcast_in_dim %2116, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %2119 = stablehlo.slice %2112 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %2120 = stablehlo.slice %2112 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %2121 = stablehlo.negate %2120 : tensor<1x2x2xf32>
    %2122 = stablehlo.concatenate %2121, %2119, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %2123 = stablehlo.multiply %2112, %2117 : tensor<1x2x4xf32>
    %2124 = stablehlo.multiply %2122, %2118 : tensor<1x2x4xf32>
    %2125 = stablehlo.add %2123, %2124 : tensor<1x2x4xf32>
    %2126 = stablehlo.convert %2125 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %2127 = stablehlo.convert %2126 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %2128 = stablehlo.convert %2060 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2129 = stablehlo.convert %arg20 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %2130 = stablehlo.dot_general %2128, %2129, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %2131 = stablehlo.convert %2130 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %2132 = stablehlo.convert %2131 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %2133 = stablehlo.reshape %2132 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %2134 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %2135 = stablehlo.broadcast_in_dim %2134, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %2136 = stablehlo.multiply %2133, %2133 : tensor<1x1x4xf32>
    %2137 = stablehlo.reduce(%2136 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %2138 = stablehlo.divide %2137, %2135 : tensor<1x1xf32>
    %2139 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %2140 = stablehlo.add %2138, %2139 : tensor<1x1xf32>
    %2141 = stablehlo.rsqrt %2140 : tensor<1x1xf32>
    %2142 = stablehlo.broadcast_in_dim %2141, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %2143 = stablehlo.multiply %2133, %2142 : tensor<1x1x4xf32>
    %2144 = stablehlo.convert %2143 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %2145 = stablehlo.convert %2144 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %2146 = stablehlo.broadcast_in_dim %arg24, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %2147 = stablehlo.multiply %2145, %2146 : tensor<1x1x4xf32>
    %2148 = stablehlo.convert %2147 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %2149 = stablehlo.convert %2148 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %2150 = stablehlo.reshape %2090 : (tensor<1xi32>) -> tensor<1x1xi32>
    %2151 = "stablehlo.gather"(%9, %2150) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %2152 = "stablehlo.gather"(%10, %2150) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %2153 = stablehlo.broadcast_in_dim %2151, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %2154 = stablehlo.broadcast_in_dim %2152, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %2155 = stablehlo.slice %2149 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %2156 = stablehlo.slice %2149 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %2157 = stablehlo.negate %2156 : tensor<1x1x2xf32>
    %2158 = stablehlo.concatenate %2157, %2155, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %2159 = stablehlo.multiply %2149, %2153 : tensor<1x1x4xf32>
    %2160 = stablehlo.multiply %2158, %2154 : tensor<1x1x4xf32>
    %2161 = stablehlo.add %2159, %2160 : tensor<1x1x4xf32>
    %2162 = stablehlo.convert %2161 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %2163 = stablehlo.convert %2162 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %2164 = stablehlo.convert %2060 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2165 = stablehlo.convert %arg21 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %2166 = stablehlo.dot_general %2164, %2165, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %2167 = stablehlo.convert %2166 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %2168 = stablehlo.convert %2167 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %2169 = stablehlo.reshape %2168 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %2170 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %2171 = stablehlo.broadcast_in_dim %2170, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %2172 = stablehlo.multiply %2169, %2169 : tensor<1x1x4xf32>
    %2173 = stablehlo.reduce(%2172 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %2174 = stablehlo.divide %2173, %2171 : tensor<1x1xf32>
    %2175 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %2176 = stablehlo.add %2174, %2175 : tensor<1x1xf32>
    %2177 = stablehlo.rsqrt %2176 : tensor<1x1xf32>
    %2178 = stablehlo.broadcast_in_dim %2177, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %2179 = stablehlo.multiply %2169, %2178 : tensor<1x1x4xf32>
    %2180 = stablehlo.convert %2179 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %2181 = stablehlo.convert %2180 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %2182 = stablehlo.constant dense<0> : tensor<i32>
    %2183 = stablehlo.constant dense<0> : tensor<i32>
    %2184 = stablehlo.reshape %2163 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %2185 = stablehlo.dynamic_update_slice %1889, %2184, %2182, %1887, %2183, %2183 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %2186 = stablehlo.reshape %2181 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %2187 = stablehlo.dynamic_update_slice %1891, %2186, %2182, %1887, %2183, %2183 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %2188 = stablehlo.slice %2185 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %2189 = stablehlo.reshape %2188 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %2190 = stablehlo.slice %2187 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %2191 = stablehlo.reshape %2190 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %2192 = stablehlo.reshape %2127 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %2193 = stablehlo.dot_general %2192, %2189, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %2194 = stablehlo.iota dim = 0 : tensor<4xi32>
    %2195 = stablehlo.broadcast_in_dim %1887, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %2196 = stablehlo.compare LE, %2194, %2195, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %2197 = stablehlo.constant dense<1> : tensor<i32>
    %2198 = stablehlo.subtract %1887, %2197 : tensor<i32>
    %2199 = stablehlo.broadcast_in_dim %2198, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %2200 = stablehlo.compare GE, %2194, %2199, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %2201 = stablehlo.select %2196, %2200, %2196 : tensor<4xi1>, tensor<4xi1>
    %2202 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %2203 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %2204 = stablehlo.select %2201, %2202, %2203 : tensor<4xi1>, tensor<4xf32>
    %2205 = stablehlo.broadcast_in_dim %2204, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %2206 = stablehlo.add %2193, %2205 : tensor<1x1x2x4xf32>
    %2207 = stablehlo.reduce(%2206 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %2208 = stablehlo.broadcast_in_dim %2207, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %2209 = stablehlo.subtract %2206, %2208 : tensor<1x1x2x4xf32>
    %2210 = stablehlo.exponential %2209 : tensor<1x1x2x4xf32>
    %2211 = stablehlo.reduce(%2210 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %2212 = stablehlo.broadcast_in_dim %2211, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %2213 = stablehlo.divide %2210, %2212 : tensor<1x1x2x4xf32>
    %2214 = stablehlo.dot_general %2213, %2191, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %2215 = stablehlo.transpose %2214, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %2216 = stablehlo.reshape %2215 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %2217 = stablehlo.convert %2216 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2218 = stablehlo.convert %2217 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2219 = stablehlo.convert %2218 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2220 = stablehlo.convert %arg22 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %2221 = stablehlo.dot_general %2219, %2220, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %2222 = stablehlo.convert %2221 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2223 = stablehlo.convert %2222 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2224 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2225 = stablehlo.broadcast_in_dim %2224, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2226 = stablehlo.multiply %2223, %2223 : tensor<1x8xf32>
    %2227 = stablehlo.reduce(%2226 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2228 = stablehlo.divide %2227, %2225 : tensor<1xf32>
    %2229 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2230 = stablehlo.add %2228, %2229 : tensor<1xf32>
    %2231 = stablehlo.rsqrt %2230 : tensor<1xf32>
    %2232 = stablehlo.broadcast_in_dim %2231, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2233 = stablehlo.multiply %2223, %2232 : tensor<1x8xf32>
    %2234 = stablehlo.convert %2233 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2235 = stablehlo.convert %2234 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2236 = stablehlo.broadcast_in_dim %arg16, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2237 = stablehlo.multiply %2235, %2236 : tensor<1x8xf32>
    %2238 = stablehlo.convert %2237 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2239 = stablehlo.convert %2238 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2240 = stablehlo.add %2042, %2239 : tensor<1x8xf32>
    %2241 = stablehlo.convert %2240 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2242 = stablehlo.convert %2241 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2243 = stablehlo.add %2242, %2089 : tensor<1x8xf32>
    %2244 = stablehlo.convert %2243 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2245 = stablehlo.convert %2244 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2246 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %2247 = stablehlo.multiply %2245, %2246 : tensor<1x8xf32>
    %2248 = stablehlo.convert %2247 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2249 = stablehlo.convert %2248 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2250 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2251 = stablehlo.broadcast_in_dim %2250, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2252 = stablehlo.multiply %2249, %2249 : tensor<1x8xf32>
    %2253 = stablehlo.reduce(%2252 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2254 = stablehlo.divide %2253, %2251 : tensor<1xf32>
    %2255 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2256 = stablehlo.add %2254, %2255 : tensor<1xf32>
    %2257 = stablehlo.rsqrt %2256 : tensor<1xf32>
    %2258 = stablehlo.broadcast_in_dim %2257, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2259 = stablehlo.multiply %2249, %2258 : tensor<1x8xf32>
    %2260 = stablehlo.convert %2259 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2261 = stablehlo.convert %2260 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2262 = stablehlo.broadcast_in_dim %arg17, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2263 = stablehlo.multiply %2261, %2262 : tensor<1x8xf32>
    %2264 = stablehlo.convert %2263 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2265 = stablehlo.convert %2264 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2266 = stablehlo.convert %2265 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2267 = stablehlo.convert %arg25 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %2268 = stablehlo.dot_general %2266, %2267, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %2269 = stablehlo.convert %2268 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2270 = stablehlo.convert %2269 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2271 = stablehlo.convert %2265 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2272 = stablehlo.convert %arg26 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %2273 = stablehlo.dot_general %2271, %2272, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %2274 = stablehlo.convert %2273 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2275 = stablehlo.convert %2274 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2276 = stablehlo.constant dense<0x41400000> : tensor<f32>
    %2277 = stablehlo.broadcast_in_dim %2276, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2278 = stablehlo.reduce(%2270 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %2279 = stablehlo.divide %2278, %2277 : tensor<1xf32>
    %2280 = stablehlo.convert %2279 : (tensor<1xf32>) -> tensor<1xbf16>
    %2281 = stablehlo.convert %2280 : (tensor<1xbf16>) -> tensor<1xf32>
    %2282 = stablehlo.broadcast_in_dim %2281, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %2283 = stablehlo.subtract %2270, %2282 : tensor<1x12xf32>
    %2284 = stablehlo.convert %2283 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2285 = stablehlo.convert %2284 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2286 = stablehlo.multiply %2285, %2285 : tensor<1x12xf32>
    %2287 = stablehlo.convert %2286 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2288 = stablehlo.convert %2287 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2289 = stablehlo.reduce(%2288 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %2290 = stablehlo.divide %2289, %2277 : tensor<1xf32>
    %2291 = stablehlo.convert %2290 : (tensor<1xf32>) -> tensor<1xbf16>
    %2292 = stablehlo.convert %2291 : (tensor<1xbf16>) -> tensor<1xf32>
    %2293 = stablehlo.sqrt %2292 : tensor<1xf32>
    %2294 = stablehlo.convert %2293 : (tensor<1xf32>) -> tensor<1xbf16>
    %2295 = stablehlo.convert %2294 : (tensor<1xbf16>) -> tensor<1xf32>
    %2296 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %2297 = stablehlo.broadcast_in_dim %2296, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2298 = stablehlo.multiply %2295, %2297 : tensor<1xf32>
    %2299 = stablehlo.convert %2298 : (tensor<1xf32>) -> tensor<1xbf16>
    %2300 = stablehlo.convert %2299 : (tensor<1xbf16>) -> tensor<1xf32>
    %2301 = stablehlo.add %2281, %2300 : tensor<1xf32>
    %2302 = stablehlo.convert %2301 : (tensor<1xf32>) -> tensor<1xbf16>
    %2303 = stablehlo.convert %2302 : (tensor<1xbf16>) -> tensor<1xf32>
    %2304 = stablehlo.broadcast_in_dim %2303, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %2305 = stablehlo.subtract %2270, %2304 : tensor<1x12xf32>
    %2306 = stablehlo.convert %2305 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2307 = stablehlo.convert %2306 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2308 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %2309 = stablehlo.compare GT, %2307, %2308, FLOAT : (tensor<1x12xf32>, tensor<1x12xf32>) -> tensor<1x12xi1>
    %2310 = stablehlo.select %2309, %2307, %2308 : tensor<1x12xi1>, tensor<1x12xf32>
    %2311 = stablehlo.convert %2310 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2312 = stablehlo.convert %2311 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2313 = stablehlo.constant dense<0x3F4C0000> : tensor<f32>
    %2314 = stablehlo.broadcast_in_dim %2313, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %2315 = stablehlo.constant dense<0x3D370000> : tensor<f32>
    %2316 = stablehlo.broadcast_in_dim %2315, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %2317 = stablehlo.multiply %2312, %2312 : tensor<1x12xf32>
    %2318 = stablehlo.multiply %2317, %2312 : tensor<1x12xf32>
    %2319 = stablehlo.convert %2318 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2320 = stablehlo.convert %2319 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2321 = stablehlo.multiply %2316, %2320 : tensor<1x12xf32>
    %2322 = stablehlo.convert %2321 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2323 = stablehlo.convert %2322 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2324 = stablehlo.add %2312, %2323 : tensor<1x12xf32>
    %2325 = stablehlo.convert %2324 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2326 = stablehlo.convert %2325 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2327 = stablehlo.multiply %2314, %2326 : tensor<1x12xf32>
    %2328 = stablehlo.convert %2327 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2329 = stablehlo.convert %2328 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2330 = stablehlo.tanh %2329 : tensor<1x12xf32>
    %2331 = stablehlo.convert %2330 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2332 = stablehlo.convert %2331 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2333 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %2334 = stablehlo.broadcast_in_dim %2333, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %2335 = stablehlo.multiply %2334, %2312 : tensor<1x12xf32>
    %2336 = stablehlo.convert %2335 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2337 = stablehlo.convert %2336 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2338 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %2339 = stablehlo.add %2338, %2332 : tensor<1x12xf32>
    %2340 = stablehlo.convert %2339 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2341 = stablehlo.convert %2340 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2342 = stablehlo.multiply %2337, %2341 : tensor<1x12xf32>
    %2343 = stablehlo.convert %2342 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2344 = stablehlo.convert %2343 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2345 = stablehlo.multiply %2344, %2275 : tensor<1x12xf32>
    %2346 = stablehlo.convert %2345 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2347 = stablehlo.convert %2346 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2348 = stablehlo.convert %2347 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2349 = stablehlo.convert %arg27 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %2350 = stablehlo.dot_general %2348, %2349, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %2351 = stablehlo.convert %2350 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2352 = stablehlo.convert %2351 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2353 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2354 = stablehlo.broadcast_in_dim %2353, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2355 = stablehlo.multiply %2352, %2352 : tensor<1x8xf32>
    %2356 = stablehlo.reduce(%2355 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2357 = stablehlo.divide %2356, %2354 : tensor<1xf32>
    %2358 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2359 = stablehlo.add %2357, %2358 : tensor<1xf32>
    %2360 = stablehlo.rsqrt %2359 : tensor<1xf32>
    %2361 = stablehlo.broadcast_in_dim %2360, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2362 = stablehlo.multiply %2352, %2361 : tensor<1x8xf32>
    %2363 = stablehlo.convert %2362 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2364 = stablehlo.convert %2363 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2365 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2366 = stablehlo.multiply %2364, %2365 : tensor<1x8xf32>
    %2367 = stablehlo.convert %2366 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2368 = stablehlo.convert %2367 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2369 = stablehlo.add %2249, %2368 : tensor<1x8xf32>
    %2370 = stablehlo.convert %2369 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2371 = stablehlo.convert %2370 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2372 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2373 = stablehlo.broadcast_in_dim %2372, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2374 = stablehlo.multiply %2371, %2371 : tensor<1x8xf32>
    %2375 = stablehlo.reduce(%2374 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2376 = stablehlo.divide %2375, %2373 : tensor<1xf32>
    %2377 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2378 = stablehlo.add %2376, %2377 : tensor<1xf32>
    %2379 = stablehlo.rsqrt %2378 : tensor<1xf32>
    %2380 = stablehlo.broadcast_in_dim %2379, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2381 = stablehlo.multiply %2371, %2380 : tensor<1x8xf32>
    %2382 = stablehlo.convert %2381 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2383 = stablehlo.convert %2382 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2384 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2385 = stablehlo.multiply %2383, %2384 : tensor<1x8xf32>
    %2386 = stablehlo.convert %2385 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2387 = stablehlo.convert %2386 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2388 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %2389 = stablehlo.divide %2387, %2388 : tensor<1x8xf32>
    %2390 = stablehlo.convert %2389 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2391 = stablehlo.convert %2390 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2392 = stablehlo.convert %2391 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2393 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2394 = stablehlo.dot_general %2392, %2393, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2395 = stablehlo.convert %2394 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2396 = stablehlo.convert %2395 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2397 = stablehlo.tanh %2396 : tensor<1x2xf32>
    %2398 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %2399 = stablehlo.broadcast_in_dim %2398, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %2400 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %2401 = stablehlo.broadcast_in_dim %2400, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %2402 = stablehlo.compare GT, %arg8, %2399, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %2403 = stablehlo.select %2402, %2399, %arg8 : tensor<2x2xi1>, tensor<2x2xf32>
    %2404 = stablehlo.compare LT, %2403, %2401, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %2405 = stablehlo.select %2404, %2401, %2403 : tensor<2x2xi1>, tensor<2x2xf32>
    %2406 = stablehlo.dot_general %2397, %2405, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %2407 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2408 = stablehlo.add %2406, %2407 : tensor<1x2xf32>
    %2409 = stablehlo.subtract %2371, %2042 : tensor<1x8xf32>
    %2410 = stablehlo.convert %2409 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2411 = stablehlo.convert %2410 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2412 = stablehlo.slice %2408 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %2413 = stablehlo.broadcast_in_dim %2412, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %2414 = stablehlo.multiply %2411, %2413 : tensor<1x8xf32>
    %2415 = stablehlo.convert %2414 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2416 = stablehlo.convert %2415 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2417 = stablehlo.add %2042, %2416 : tensor<1x8xf32>
    %2418 = stablehlo.convert %2417 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2419 = stablehlo.convert %2418 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2420 = stablehlo.slice %2408 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %2421 = stablehlo.broadcast_in_dim %2420, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %2422 = stablehlo.multiply %2411, %2421 : tensor<1x8xf32>
    %2423 = stablehlo.convert %2422 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2424 = stablehlo.convert %2423 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2425 = stablehlo.add %2044, %2424 : tensor<1x8xf32>
    %2426 = stablehlo.convert %2425 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2427 = stablehlo.convert %2426 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2428 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2429 = stablehlo.multiply %2419, %2428 : tensor<1x8xf32>
    %2430 = stablehlo.convert %2429 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2431 = stablehlo.convert %2430 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2432 = stablehlo.slice %1949 [0:1, 0:1, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %2433 = stablehlo.reshape %2432 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %2434 = stablehlo.convert %2431 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2435 = stablehlo.convert %arg28 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2436 = stablehlo.dot_general %2434, %2435, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2437 = stablehlo.convert %2436 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2438 = stablehlo.convert %2437 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2439 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %2440 = stablehlo.broadcast_in_dim %2439, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2441 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %2442 = stablehlo.broadcast_in_dim %2441, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2443 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %2444 = stablehlo.broadcast_in_dim %2443, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2445 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %2446 = stablehlo.broadcast_in_dim %2445, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2447 = stablehlo.multiply %2438, %2438 : tensor<1x2xf32>
    %2448 = stablehlo.multiply %2447, %2438 : tensor<1x2xf32>
    %2449 = stablehlo.multiply %2442, %2448 : tensor<1x2xf32>
    %2450 = stablehlo.add %2438, %2449 : tensor<1x2xf32>
    %2451 = stablehlo.multiply %2440, %2450 : tensor<1x2xf32>
    %2452 = stablehlo.tanh %2451 : tensor<1x2xf32>
    %2453 = stablehlo.multiply %2444, %2438 : tensor<1x2xf32>
    %2454 = stablehlo.add %2446, %2452 : tensor<1x2xf32>
    %2455 = stablehlo.multiply %2453, %2454 : tensor<1x2xf32>
    %2456 = stablehlo.multiply %2455, %2433 : tensor<1x2xf32>
    %2457 = stablehlo.convert %2456 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2458 = stablehlo.convert %2457 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2459 = stablehlo.convert %2458 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2460 = stablehlo.convert %arg29 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %2461 = stablehlo.dot_general %2459, %2460, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %2462 = stablehlo.convert %2461 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2463 = stablehlo.convert %2462 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2464 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2465 = stablehlo.broadcast_in_dim %2464, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2466 = stablehlo.multiply %2463, %2463 : tensor<1x8xf32>
    %2467 = stablehlo.reduce(%2466 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2468 = stablehlo.divide %2467, %2465 : tensor<1xf32>
    %2469 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2470 = stablehlo.add %2468, %2469 : tensor<1xf32>
    %2471 = stablehlo.rsqrt %2470 : tensor<1xf32>
    %2472 = stablehlo.broadcast_in_dim %2471, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2473 = stablehlo.multiply %2463, %2472 : tensor<1x8xf32>
    %2474 = stablehlo.convert %2473 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2475 = stablehlo.convert %2474 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2476 = stablehlo.broadcast_in_dim %arg30, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2477 = stablehlo.multiply %2475, %2476 : tensor<1x8xf32>
    %2478 = stablehlo.convert %2477 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2479 = stablehlo.convert %2478 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2480 = stablehlo.add %2427, %2479 : tensor<1x8xf32>
    %2481 = stablehlo.convert %2480 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2482 = stablehlo.convert %2481 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2483 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2484 = stablehlo.broadcast_in_dim %2483, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2485 = stablehlo.multiply %2419, %2419 : tensor<1x8xf32>
    %2486 = stablehlo.reduce(%2485 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2487 = stablehlo.divide %2486, %2484 : tensor<1xf32>
    %2488 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2489 = stablehlo.add %2487, %2488 : tensor<1xf32>
    %2490 = stablehlo.rsqrt %2489 : tensor<1xf32>
    %2491 = stablehlo.broadcast_in_dim %2490, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2492 = stablehlo.multiply %2419, %2491 : tensor<1x8xf32>
    %2493 = stablehlo.convert %2492 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2494 = stablehlo.convert %2493 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2495 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2496 = stablehlo.multiply %2494, %2495 : tensor<1x8xf32>
    %2497 = stablehlo.convert %2496 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2498 = stablehlo.convert %2497 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2499 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %2500 = stablehlo.divide %2498, %2499 : tensor<1x8xf32>
    %2501 = stablehlo.convert %2500 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2502 = stablehlo.convert %2501 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2503 = stablehlo.convert %2502 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2504 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2505 = stablehlo.dot_general %2503, %2504, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2506 = stablehlo.convert %2505 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2507 = stablehlo.convert %2506 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2508 = stablehlo.tanh %2507 : tensor<1x2xf32>
    %2509 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %2510 = stablehlo.broadcast_in_dim %2509, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %2511 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %2512 = stablehlo.broadcast_in_dim %2511, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %2513 = stablehlo.compare GT, %arg35, %2510, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %2514 = stablehlo.select %2513, %2510, %arg35 : tensor<4x2xi1>, tensor<4x2xf32>
    %2515 = stablehlo.compare LT, %2514, %2512, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %2516 = stablehlo.select %2515, %2512, %2514 : tensor<4x2xi1>, tensor<4x2xf32>
    %2517 = stablehlo.dot_general %2508, %2516, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %2518 = stablehlo.reshape %2517 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %2519 = stablehlo.transpose %2518, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %2520 = stablehlo.reshape %2419 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %2521 = stablehlo.reshape %2482 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %2522 = stablehlo.concatenate %2520, %2521, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %2523 = stablehlo.transpose %2522, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %2524 = stablehlo.dot_general %2523, %2519, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %2525 = stablehlo.transpose %2524, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %2526 = stablehlo.add %2522, %2525 : tensor<2x1x8xf32>
    %2527 = stablehlo.convert %2526 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %2528 = stablehlo.convert %2527 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %2529 = stablehlo.slice %2528 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %2530 = stablehlo.reshape %2529 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %2531 = stablehlo.slice %2528 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %2532 = stablehlo.reshape %2531 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %2533 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2534 = stablehlo.broadcast_in_dim %2533, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2535 = stablehlo.multiply %2530, %2530 : tensor<1x8xf32>
    %2536 = stablehlo.reduce(%2535 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2537 = stablehlo.divide %2536, %2534 : tensor<1xf32>
    %2538 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2539 = stablehlo.add %2537, %2538 : tensor<1xf32>
    %2540 = stablehlo.rsqrt %2539 : tensor<1xf32>
    %2541 = stablehlo.broadcast_in_dim %2540, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2542 = stablehlo.multiply %2530, %2541 : tensor<1x8xf32>
    %2543 = stablehlo.convert %2542 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2544 = stablehlo.convert %2543 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2545 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2546 = stablehlo.multiply %2544, %2545 : tensor<1x8xf32>
    %2547 = stablehlo.convert %2546 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2548 = stablehlo.convert %2547 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2549 = stablehlo.convert %2548 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2550 = stablehlo.convert %arg36 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2551 = stablehlo.dot_general %2549, %2550, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2552 = stablehlo.convert %2551 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2553 = stablehlo.convert %2552 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2554 = stablehlo.convert %2553 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2555 = stablehlo.convert %arg37 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %2556 = stablehlo.dot_general %2554, %2555, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %2557 = stablehlo.convert %2556 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2558 = stablehlo.convert %2557 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2559 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2560 = stablehlo.broadcast_in_dim %2559, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2561 = stablehlo.multiply %2558, %2558 : tensor<1x8xf32>
    %2562 = stablehlo.reduce(%2561 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2563 = stablehlo.divide %2562, %2560 : tensor<1xf32>
    %2564 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2565 = stablehlo.add %2563, %2564 : tensor<1xf32>
    %2566 = stablehlo.rsqrt %2565 : tensor<1xf32>
    %2567 = stablehlo.broadcast_in_dim %2566, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2568 = stablehlo.multiply %2558, %2567 : tensor<1x8xf32>
    %2569 = stablehlo.convert %2568 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2570 = stablehlo.convert %2569 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2571 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2572 = stablehlo.multiply %2570, %2571 : tensor<1x8xf32>
    %2573 = stablehlo.convert %2572 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2574 = stablehlo.convert %2573 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2575 = stablehlo.add %2548, %2574 : tensor<1x8xf32>
    %2576 = stablehlo.convert %2575 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2577 = stablehlo.convert %2576 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2578 = stablehlo.reshape %1887 : (tensor<i32>) -> tensor<1xi32>
    %2579 = stablehlo.convert %2548 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2580 = stablehlo.convert %arg43 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %2581 = stablehlo.dot_general %2579, %2580, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %2582 = stablehlo.convert %2581 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2583 = stablehlo.convert %2582 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2584 = stablehlo.reshape %2583 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %2585 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %2586 = stablehlo.broadcast_in_dim %2585, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2587 = stablehlo.multiply %2584, %2584 : tensor<1x2x4xf32>
    %2588 = stablehlo.reduce(%2587 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %2589 = stablehlo.divide %2588, %2586 : tensor<1x2xf32>
    %2590 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2591 = stablehlo.add %2589, %2590 : tensor<1x2xf32>
    %2592 = stablehlo.rsqrt %2591 : tensor<1x2xf32>
    %2593 = stablehlo.broadcast_in_dim %2592, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %2594 = stablehlo.multiply %2584, %2593 : tensor<1x2x4xf32>
    %2595 = stablehlo.convert %2594 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %2596 = stablehlo.convert %2595 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %2597 = stablehlo.broadcast_in_dim %arg47, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %2598 = stablehlo.multiply %2596, %2597 : tensor<1x2x4xf32>
    %2599 = stablehlo.convert %2598 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %2600 = stablehlo.convert %2599 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %2601 = stablehlo.reshape %1887 : (tensor<i32>) -> tensor<1xi32>
    %2602 = stablehlo.reshape %2601 : (tensor<1xi32>) -> tensor<1x1xi32>
    %2603 = "stablehlo.gather"(%7, %2602) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %2604 = "stablehlo.gather"(%8, %2602) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %2605 = stablehlo.broadcast_in_dim %2603, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %2606 = stablehlo.broadcast_in_dim %2604, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %2607 = stablehlo.slice %2600 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %2608 = stablehlo.slice %2600 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %2609 = stablehlo.negate %2608 : tensor<1x2x2xf32>
    %2610 = stablehlo.concatenate %2609, %2607, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %2611 = stablehlo.multiply %2600, %2605 : tensor<1x2x4xf32>
    %2612 = stablehlo.multiply %2610, %2606 : tensor<1x2x4xf32>
    %2613 = stablehlo.add %2611, %2612 : tensor<1x2x4xf32>
    %2614 = stablehlo.convert %2613 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %2615 = stablehlo.convert %2614 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %2616 = stablehlo.convert %2548 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2617 = stablehlo.convert %arg44 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %2618 = stablehlo.dot_general %2616, %2617, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %2619 = stablehlo.convert %2618 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %2620 = stablehlo.convert %2619 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %2621 = stablehlo.reshape %2620 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %2622 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %2623 = stablehlo.broadcast_in_dim %2622, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %2624 = stablehlo.multiply %2621, %2621 : tensor<1x1x4xf32>
    %2625 = stablehlo.reduce(%2624 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %2626 = stablehlo.divide %2625, %2623 : tensor<1x1xf32>
    %2627 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %2628 = stablehlo.add %2626, %2627 : tensor<1x1xf32>
    %2629 = stablehlo.rsqrt %2628 : tensor<1x1xf32>
    %2630 = stablehlo.broadcast_in_dim %2629, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %2631 = stablehlo.multiply %2621, %2630 : tensor<1x1x4xf32>
    %2632 = stablehlo.convert %2631 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %2633 = stablehlo.convert %2632 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %2634 = stablehlo.broadcast_in_dim %arg48, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %2635 = stablehlo.multiply %2633, %2634 : tensor<1x1x4xf32>
    %2636 = stablehlo.convert %2635 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %2637 = stablehlo.convert %2636 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %2638 = stablehlo.reshape %2578 : (tensor<1xi32>) -> tensor<1x1xi32>
    %2639 = "stablehlo.gather"(%7, %2638) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %2640 = "stablehlo.gather"(%8, %2638) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %2641 = stablehlo.broadcast_in_dim %2639, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %2642 = stablehlo.broadcast_in_dim %2640, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %2643 = stablehlo.slice %2637 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %2644 = stablehlo.slice %2637 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %2645 = stablehlo.negate %2644 : tensor<1x1x2xf32>
    %2646 = stablehlo.concatenate %2645, %2643, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %2647 = stablehlo.multiply %2637, %2641 : tensor<1x1x4xf32>
    %2648 = stablehlo.multiply %2646, %2642 : tensor<1x1x4xf32>
    %2649 = stablehlo.add %2647, %2648 : tensor<1x1x4xf32>
    %2650 = stablehlo.convert %2649 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %2651 = stablehlo.convert %2650 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %2652 = stablehlo.convert %2548 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2653 = stablehlo.convert %arg45 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %2654 = stablehlo.dot_general %2652, %2653, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %2655 = stablehlo.convert %2654 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %2656 = stablehlo.convert %2655 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %2657 = stablehlo.reshape %2656 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %2658 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %2659 = stablehlo.broadcast_in_dim %2658, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %2660 = stablehlo.multiply %2657, %2657 : tensor<1x1x4xf32>
    %2661 = stablehlo.reduce(%2660 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %2662 = stablehlo.divide %2661, %2659 : tensor<1x1xf32>
    %2663 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %2664 = stablehlo.add %2662, %2663 : tensor<1x1xf32>
    %2665 = stablehlo.rsqrt %2664 : tensor<1x1xf32>
    %2666 = stablehlo.broadcast_in_dim %2665, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %2667 = stablehlo.multiply %2657, %2666 : tensor<1x1x4xf32>
    %2668 = stablehlo.convert %2667 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %2669 = stablehlo.convert %2668 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %2670 = stablehlo.constant dense<1> : tensor<i32>
    %2671 = stablehlo.constant dense<0> : tensor<i32>
    %2672 = stablehlo.reshape %2651 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %2673 = stablehlo.dynamic_update_slice %2185, %2672, %2670, %1887, %2671, %2671 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %2674 = stablehlo.reshape %2669 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %2675 = stablehlo.dynamic_update_slice %2187, %2674, %2670, %1887, %2671, %2671 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %2676 = stablehlo.slice %2673 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %2677 = stablehlo.reshape %2676 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %2678 = stablehlo.slice %2675 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %2679 = stablehlo.reshape %2678 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %2680 = stablehlo.reshape %2615 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %2681 = stablehlo.dot_general %2680, %2677, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %2682 = stablehlo.iota dim = 0 : tensor<4xi32>
    %2683 = stablehlo.broadcast_in_dim %1887, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %2684 = stablehlo.compare LE, %2682, %2683, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %2685 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %2686 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %2687 = stablehlo.select %2684, %2685, %2686 : tensor<4xi1>, tensor<4xf32>
    %2688 = stablehlo.broadcast_in_dim %2687, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %2689 = stablehlo.add %2681, %2688 : tensor<1x1x2x4xf32>
    %2690 = stablehlo.reduce(%2689 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %2691 = stablehlo.broadcast_in_dim %2690, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %2692 = stablehlo.subtract %2689, %2691 : tensor<1x1x2x4xf32>
    %2693 = stablehlo.exponential %2692 : tensor<1x1x2x4xf32>
    %2694 = stablehlo.reduce(%2693 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %2695 = stablehlo.broadcast_in_dim %2694, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %2696 = stablehlo.divide %2693, %2695 : tensor<1x1x2x4xf32>
    %2697 = stablehlo.dot_general %2696, %2679, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %2698 = stablehlo.transpose %2697, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %2699 = stablehlo.reshape %2698 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %2700 = stablehlo.convert %2699 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2701 = stablehlo.convert %2700 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2702 = stablehlo.convert %2701 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2703 = stablehlo.convert %arg46 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %2704 = stablehlo.dot_general %2702, %2703, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %2705 = stablehlo.convert %2704 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2706 = stablehlo.convert %2705 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2707 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2708 = stablehlo.broadcast_in_dim %2707, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2709 = stablehlo.multiply %2706, %2706 : tensor<1x8xf32>
    %2710 = stablehlo.reduce(%2709 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2711 = stablehlo.divide %2710, %2708 : tensor<1xf32>
    %2712 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2713 = stablehlo.add %2711, %2712 : tensor<1xf32>
    %2714 = stablehlo.rsqrt %2713 : tensor<1xf32>
    %2715 = stablehlo.broadcast_in_dim %2714, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2716 = stablehlo.multiply %2706, %2715 : tensor<1x8xf32>
    %2717 = stablehlo.convert %2716 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2718 = stablehlo.convert %2717 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2719 = stablehlo.broadcast_in_dim %arg40, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2720 = stablehlo.multiply %2718, %2719 : tensor<1x8xf32>
    %2721 = stablehlo.convert %2720 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2722 = stablehlo.convert %2721 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2723 = stablehlo.add %2530, %2722 : tensor<1x8xf32>
    %2724 = stablehlo.convert %2723 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2725 = stablehlo.convert %2724 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2726 = stablehlo.add %2725, %2577 : tensor<1x8xf32>
    %2727 = stablehlo.convert %2726 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2728 = stablehlo.convert %2727 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2729 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %2730 = stablehlo.multiply %2728, %2729 : tensor<1x8xf32>
    %2731 = stablehlo.convert %2730 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2732 = stablehlo.convert %2731 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2733 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2734 = stablehlo.broadcast_in_dim %2733, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2735 = stablehlo.multiply %2732, %2732 : tensor<1x8xf32>
    %2736 = stablehlo.reduce(%2735 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2737 = stablehlo.divide %2736, %2734 : tensor<1xf32>
    %2738 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2739 = stablehlo.add %2737, %2738 : tensor<1xf32>
    %2740 = stablehlo.rsqrt %2739 : tensor<1xf32>
    %2741 = stablehlo.broadcast_in_dim %2740, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2742 = stablehlo.multiply %2732, %2741 : tensor<1x8xf32>
    %2743 = stablehlo.convert %2742 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2744 = stablehlo.convert %2743 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2745 = stablehlo.broadcast_in_dim %arg41, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2746 = stablehlo.multiply %2744, %2745 : tensor<1x8xf32>
    %2747 = stablehlo.convert %2746 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2748 = stablehlo.convert %2747 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2749 = stablehlo.convert %2748 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2750 = stablehlo.convert %arg49 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %2751 = stablehlo.dot_general %2749, %2750, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %2752 = stablehlo.convert %2751 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2753 = stablehlo.convert %2752 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2754 = stablehlo.convert %2748 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2755 = stablehlo.convert %arg50 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %2756 = stablehlo.dot_general %2754, %2755, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %2757 = stablehlo.convert %2756 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2758 = stablehlo.convert %2757 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2759 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %2760 = stablehlo.broadcast_in_dim %2759, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %2761 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %2762 = stablehlo.broadcast_in_dim %2761, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %2763 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %2764 = stablehlo.broadcast_in_dim %2763, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %2765 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %2766 = stablehlo.broadcast_in_dim %2765, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %2767 = stablehlo.multiply %2753, %2753 : tensor<1x12xf32>
    %2768 = stablehlo.multiply %2767, %2753 : tensor<1x12xf32>
    %2769 = stablehlo.multiply %2762, %2768 : tensor<1x12xf32>
    %2770 = stablehlo.add %2753, %2769 : tensor<1x12xf32>
    %2771 = stablehlo.multiply %2760, %2770 : tensor<1x12xf32>
    %2772 = stablehlo.tanh %2771 : tensor<1x12xf32>
    %2773 = stablehlo.multiply %2764, %2753 : tensor<1x12xf32>
    %2774 = stablehlo.add %2766, %2772 : tensor<1x12xf32>
    %2775 = stablehlo.multiply %2773, %2774 : tensor<1x12xf32>
    %2776 = stablehlo.multiply %2775, %2758 : tensor<1x12xf32>
    %2777 = stablehlo.convert %2776 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2778 = stablehlo.convert %2777 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %2779 = stablehlo.convert %2778 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %2780 = stablehlo.convert %arg51 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %2781 = stablehlo.dot_general %2779, %2780, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %2782 = stablehlo.convert %2781 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2783 = stablehlo.convert %2782 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2784 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2785 = stablehlo.broadcast_in_dim %2784, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2786 = stablehlo.multiply %2783, %2783 : tensor<1x8xf32>
    %2787 = stablehlo.reduce(%2786 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2788 = stablehlo.divide %2787, %2785 : tensor<1xf32>
    %2789 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2790 = stablehlo.add %2788, %2789 : tensor<1xf32>
    %2791 = stablehlo.rsqrt %2790 : tensor<1xf32>
    %2792 = stablehlo.broadcast_in_dim %2791, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2793 = stablehlo.multiply %2783, %2792 : tensor<1x8xf32>
    %2794 = stablehlo.convert %2793 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2795 = stablehlo.convert %2794 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2796 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2797 = stablehlo.multiply %2795, %2796 : tensor<1x8xf32>
    %2798 = stablehlo.convert %2797 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2799 = stablehlo.convert %2798 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2800 = stablehlo.add %2732, %2799 : tensor<1x8xf32>
    %2801 = stablehlo.convert %2800 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2802 = stablehlo.convert %2801 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2803 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2804 = stablehlo.broadcast_in_dim %2803, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2805 = stablehlo.multiply %2802, %2802 : tensor<1x8xf32>
    %2806 = stablehlo.reduce(%2805 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2807 = stablehlo.divide %2806, %2804 : tensor<1xf32>
    %2808 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2809 = stablehlo.add %2807, %2808 : tensor<1xf32>
    %2810 = stablehlo.rsqrt %2809 : tensor<1xf32>
    %2811 = stablehlo.broadcast_in_dim %2810, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2812 = stablehlo.multiply %2802, %2811 : tensor<1x8xf32>
    %2813 = stablehlo.convert %2812 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2814 = stablehlo.convert %2813 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2815 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2816 = stablehlo.multiply %2814, %2815 : tensor<1x8xf32>
    %2817 = stablehlo.convert %2816 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2818 = stablehlo.convert %2817 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2819 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %2820 = stablehlo.divide %2818, %2819 : tensor<1x8xf32>
    %2821 = stablehlo.convert %2820 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2822 = stablehlo.convert %2821 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2823 = stablehlo.convert %2822 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2824 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2825 = stablehlo.dot_general %2823, %2824, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2826 = stablehlo.convert %2825 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2827 = stablehlo.convert %2826 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2828 = stablehlo.tanh %2827 : tensor<1x2xf32>
    %2829 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %2830 = stablehlo.broadcast_in_dim %2829, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %2831 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %2832 = stablehlo.broadcast_in_dim %2831, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %2833 = stablehlo.compare GT, %arg32, %2830, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %2834 = stablehlo.select %2833, %2830, %arg32 : tensor<2x2xi1>, tensor<2x2xf32>
    %2835 = stablehlo.compare LT, %2834, %2832, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %2836 = stablehlo.select %2835, %2832, %2834 : tensor<2x2xi1>, tensor<2x2xf32>
    %2837 = stablehlo.dot_general %2828, %2836, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %2838 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2839 = stablehlo.add %2837, %2838 : tensor<1x2xf32>
    %2840 = stablehlo.subtract %2802, %2530 : tensor<1x8xf32>
    %2841 = stablehlo.convert %2840 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2842 = stablehlo.convert %2841 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2843 = stablehlo.slice %2839 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %2844 = stablehlo.broadcast_in_dim %2843, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %2845 = stablehlo.multiply %2842, %2844 : tensor<1x8xf32>
    %2846 = stablehlo.convert %2845 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2847 = stablehlo.convert %2846 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2848 = stablehlo.add %2530, %2847 : tensor<1x8xf32>
    %2849 = stablehlo.convert %2848 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2850 = stablehlo.convert %2849 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2851 = stablehlo.slice %2839 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %2852 = stablehlo.broadcast_in_dim %2851, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %2853 = stablehlo.multiply %2842, %2852 : tensor<1x8xf32>
    %2854 = stablehlo.convert %2853 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2855 = stablehlo.convert %2854 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2856 = stablehlo.add %2532, %2855 : tensor<1x8xf32>
    %2857 = stablehlo.convert %2856 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2858 = stablehlo.convert %2857 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2859 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2860 = stablehlo.multiply %2850, %2859 : tensor<1x8xf32>
    %2861 = stablehlo.convert %2860 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2862 = stablehlo.convert %2861 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2863 = stablehlo.slice %1949 [0:1, 1:2, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %2864 = stablehlo.reshape %2863 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %2865 = stablehlo.convert %2862 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2866 = stablehlo.convert %arg52 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2867 = stablehlo.dot_general %2865, %2866, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2868 = stablehlo.convert %2867 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2869 = stablehlo.convert %2868 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2870 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %2871 = stablehlo.broadcast_in_dim %2870, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2872 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %2873 = stablehlo.broadcast_in_dim %2872, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2874 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %2875 = stablehlo.broadcast_in_dim %2874, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2876 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %2877 = stablehlo.broadcast_in_dim %2876, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %2878 = stablehlo.multiply %2869, %2869 : tensor<1x2xf32>
    %2879 = stablehlo.multiply %2878, %2869 : tensor<1x2xf32>
    %2880 = stablehlo.multiply %2873, %2879 : tensor<1x2xf32>
    %2881 = stablehlo.add %2869, %2880 : tensor<1x2xf32>
    %2882 = stablehlo.multiply %2871, %2881 : tensor<1x2xf32>
    %2883 = stablehlo.tanh %2882 : tensor<1x2xf32>
    %2884 = stablehlo.multiply %2875, %2869 : tensor<1x2xf32>
    %2885 = stablehlo.add %2877, %2883 : tensor<1x2xf32>
    %2886 = stablehlo.multiply %2884, %2885 : tensor<1x2xf32>
    %2887 = stablehlo.multiply %2886, %2864 : tensor<1x2xf32>
    %2888 = stablehlo.convert %2887 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2889 = stablehlo.convert %2888 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2890 = stablehlo.convert %2889 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2891 = stablehlo.convert %arg53 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %2892 = stablehlo.dot_general %2890, %2891, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %2893 = stablehlo.convert %2892 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2894 = stablehlo.convert %2893 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2895 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2896 = stablehlo.broadcast_in_dim %2895, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2897 = stablehlo.multiply %2894, %2894 : tensor<1x8xf32>
    %2898 = stablehlo.reduce(%2897 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2899 = stablehlo.divide %2898, %2896 : tensor<1xf32>
    %2900 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2901 = stablehlo.add %2899, %2900 : tensor<1xf32>
    %2902 = stablehlo.rsqrt %2901 : tensor<1xf32>
    %2903 = stablehlo.broadcast_in_dim %2902, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2904 = stablehlo.multiply %2894, %2903 : tensor<1x8xf32>
    %2905 = stablehlo.convert %2904 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2906 = stablehlo.convert %2905 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2907 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2908 = stablehlo.multiply %2906, %2907 : tensor<1x8xf32>
    %2909 = stablehlo.convert %2908 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2910 = stablehlo.convert %2909 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2911 = stablehlo.add %2858, %2910 : tensor<1x8xf32>
    %2912 = stablehlo.convert %2911 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2913 = stablehlo.convert %2912 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2914 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2915 = stablehlo.broadcast_in_dim %2914, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2916 = stablehlo.multiply %2850, %2850 : tensor<1x8xf32>
    %2917 = stablehlo.reduce(%2916 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2918 = stablehlo.divide %2917, %2915 : tensor<1xf32>
    %2919 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2920 = stablehlo.add %2918, %2919 : tensor<1xf32>
    %2921 = stablehlo.rsqrt %2920 : tensor<1xf32>
    %2922 = stablehlo.broadcast_in_dim %2921, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2923 = stablehlo.multiply %2850, %2922 : tensor<1x8xf32>
    %2924 = stablehlo.convert %2923 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2925 = stablehlo.convert %2924 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2926 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2927 = stablehlo.multiply %2925, %2926 : tensor<1x8xf32>
    %2928 = stablehlo.convert %2927 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2929 = stablehlo.convert %2928 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2930 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %2931 = stablehlo.divide %2929, %2930 : tensor<1x8xf32>
    %2932 = stablehlo.convert %2931 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2933 = stablehlo.convert %2932 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2934 = stablehlo.convert %2933 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2935 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2936 = stablehlo.dot_general %2934, %2935, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2937 = stablehlo.convert %2936 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2938 = stablehlo.convert %2937 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2939 = stablehlo.tanh %2938 : tensor<1x2xf32>
    %2940 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %2941 = stablehlo.broadcast_in_dim %2940, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %2942 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %2943 = stablehlo.broadcast_in_dim %2942, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %2944 = stablehlo.compare GT, %arg59, %2941, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %2945 = stablehlo.select %2944, %2941, %arg59 : tensor<4x2xi1>, tensor<4x2xf32>
    %2946 = stablehlo.compare LT, %2945, %2943, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %2947 = stablehlo.select %2946, %2943, %2945 : tensor<4x2xi1>, tensor<4x2xf32>
    %2948 = stablehlo.dot_general %2939, %2947, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %2949 = stablehlo.reshape %2948 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %2950 = stablehlo.transpose %2949, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %2951 = stablehlo.reshape %2850 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %2952 = stablehlo.reshape %2913 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %2953 = stablehlo.concatenate %2951, %2952, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %2954 = stablehlo.transpose %2953, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %2955 = stablehlo.dot_general %2954, %2950, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %2956 = stablehlo.transpose %2955, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %2957 = stablehlo.add %2953, %2956 : tensor<2x1x8xf32>
    %2958 = stablehlo.convert %2957 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %2959 = stablehlo.convert %2958 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %2960 = stablehlo.slice %2959 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %2961 = stablehlo.reshape %2960 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %2962 = stablehlo.slice %2959 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %2963 = stablehlo.reshape %2962 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %2964 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2965 = stablehlo.broadcast_in_dim %2964, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2966 = stablehlo.multiply %2961, %2961 : tensor<1x8xf32>
    %2967 = stablehlo.reduce(%2966 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2968 = stablehlo.divide %2967, %2965 : tensor<1xf32>
    %2969 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2970 = stablehlo.add %2968, %2969 : tensor<1xf32>
    %2971 = stablehlo.rsqrt %2970 : tensor<1xf32>
    %2972 = stablehlo.broadcast_in_dim %2971, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2973 = stablehlo.multiply %2961, %2972 : tensor<1x8xf32>
    %2974 = stablehlo.convert %2973 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2975 = stablehlo.convert %2974 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2976 = stablehlo.broadcast_in_dim %arg63, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %2977 = stablehlo.multiply %2975, %2976 : tensor<1x8xf32>
    %2978 = stablehlo.convert %2977 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2979 = stablehlo.convert %2978 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2980 = stablehlo.convert %2979 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2981 = stablehlo.convert %arg60 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %2982 = stablehlo.dot_general %2980, %2981, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %2983 = stablehlo.convert %2982 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2984 = stablehlo.convert %2983 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %2985 = stablehlo.convert %2984 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %2986 = stablehlo.convert %arg61 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %2987 = stablehlo.dot_general %2985, %2986, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %2988 = stablehlo.convert %2987 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %2989 = stablehlo.convert %2988 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %2990 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %2991 = stablehlo.broadcast_in_dim %2990, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2992 = stablehlo.multiply %2989, %2989 : tensor<1x8xf32>
    %2993 = stablehlo.reduce(%2992 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %2994 = stablehlo.divide %2993, %2991 : tensor<1xf32>
    %2995 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %2996 = stablehlo.add %2994, %2995 : tensor<1xf32>
    %2997 = stablehlo.rsqrt %2996 : tensor<1xf32>
    %2998 = stablehlo.broadcast_in_dim %2997, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %2999 = stablehlo.multiply %2989, %2998 : tensor<1x8xf32>
    %3000 = stablehlo.convert %2999 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3001 = stablehlo.convert %3000 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3002 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3003 = stablehlo.multiply %3001, %3002 : tensor<1x8xf32>
    %3004 = stablehlo.convert %3003 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3005 = stablehlo.convert %3004 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3006 = stablehlo.add %2979, %3005 : tensor<1x8xf32>
    %3007 = stablehlo.convert %3006 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3008 = stablehlo.convert %3007 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3009 = stablehlo.reshape %1887 : (tensor<i32>) -> tensor<1xi32>
    %3010 = stablehlo.convert %2979 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3011 = stablehlo.convert %arg67 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %3012 = stablehlo.dot_general %3010, %3011, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %3013 = stablehlo.convert %3012 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3014 = stablehlo.convert %3013 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3015 = stablehlo.reshape %3014 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %3016 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %3017 = stablehlo.broadcast_in_dim %3016, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3018 = stablehlo.multiply %3015, %3015 : tensor<1x2x4xf32>
    %3019 = stablehlo.reduce(%3018 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %3020 = stablehlo.divide %3019, %3017 : tensor<1x2xf32>
    %3021 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3022 = stablehlo.add %3020, %3021 : tensor<1x2xf32>
    %3023 = stablehlo.rsqrt %3022 : tensor<1x2xf32>
    %3024 = stablehlo.broadcast_in_dim %3023, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %3025 = stablehlo.multiply %3015, %3024 : tensor<1x2x4xf32>
    %3026 = stablehlo.convert %3025 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %3027 = stablehlo.convert %3026 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %3028 = stablehlo.broadcast_in_dim %arg69, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %3029 = stablehlo.multiply %3027, %3028 : tensor<1x2x4xf32>
    %3030 = stablehlo.convert %3029 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %3031 = stablehlo.convert %3030 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %3032 = stablehlo.reshape %1887 : (tensor<i32>) -> tensor<1xi32>
    %3033 = stablehlo.reshape %3032 : (tensor<1xi32>) -> tensor<1x1xi32>
    %3034 = "stablehlo.gather"(%9, %3033) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %3035 = "stablehlo.gather"(%10, %3033) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %3036 = stablehlo.broadcast_in_dim %3034, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %3037 = stablehlo.broadcast_in_dim %3035, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %3038 = stablehlo.slice %3031 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %3039 = stablehlo.slice %3031 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %3040 = stablehlo.negate %3039 : tensor<1x2x2xf32>
    %3041 = stablehlo.concatenate %3040, %3038, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %3042 = stablehlo.multiply %3031, %3036 : tensor<1x2x4xf32>
    %3043 = stablehlo.multiply %3041, %3037 : tensor<1x2x4xf32>
    %3044 = stablehlo.add %3042, %3043 : tensor<1x2x4xf32>
    %3045 = stablehlo.convert %3044 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %3046 = stablehlo.convert %3045 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %3047 = stablehlo.slice %2673 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %3048 = stablehlo.reshape %3047 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %3049 = stablehlo.slice %2675 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %3050 = stablehlo.reshape %3049 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %3051 = stablehlo.reshape %3046 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %3052 = stablehlo.dot_general %3051, %3048, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %3053 = stablehlo.iota dim = 0 : tensor<4xi32>
    %3054 = stablehlo.broadcast_in_dim %1887, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %3055 = stablehlo.compare LE, %3053, %3054, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %3056 = stablehlo.constant dense<1> : tensor<i32>
    %3057 = stablehlo.subtract %1887, %3056 : tensor<i32>
    %3058 = stablehlo.broadcast_in_dim %3057, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %3059 = stablehlo.compare GE, %3053, %3058, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %3060 = stablehlo.select %3055, %3059, %3055 : tensor<4xi1>, tensor<4xi1>
    %3061 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %3062 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %3063 = stablehlo.select %3060, %3061, %3062 : tensor<4xi1>, tensor<4xf32>
    %3064 = stablehlo.broadcast_in_dim %3063, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %3065 = stablehlo.add %3052, %3064 : tensor<1x1x2x4xf32>
    %3066 = stablehlo.reduce(%3065 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %3067 = stablehlo.broadcast_in_dim %3066, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %3068 = stablehlo.subtract %3065, %3067 : tensor<1x1x2x4xf32>
    %3069 = stablehlo.exponential %3068 : tensor<1x1x2x4xf32>
    %3070 = stablehlo.reduce(%3069 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %3071 = stablehlo.broadcast_in_dim %3070, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %3072 = stablehlo.divide %3069, %3071 : tensor<1x1x2x4xf32>
    %3073 = stablehlo.dot_general %3072, %3050, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %3074 = stablehlo.transpose %3073, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %3075 = stablehlo.reshape %3074 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %3076 = stablehlo.convert %3075 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3077 = stablehlo.convert %3076 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3078 = stablehlo.convert %3077 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3079 = stablehlo.convert %arg68 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %3080 = stablehlo.dot_general %3078, %3079, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %3081 = stablehlo.convert %3080 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3082 = stablehlo.convert %3081 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3083 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3084 = stablehlo.broadcast_in_dim %3083, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3085 = stablehlo.multiply %3082, %3082 : tensor<1x8xf32>
    %3086 = stablehlo.reduce(%3085 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3087 = stablehlo.divide %3086, %3084 : tensor<1xf32>
    %3088 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3089 = stablehlo.add %3087, %3088 : tensor<1xf32>
    %3090 = stablehlo.rsqrt %3089 : tensor<1xf32>
    %3091 = stablehlo.broadcast_in_dim %3090, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3092 = stablehlo.multiply %3082, %3091 : tensor<1x8xf32>
    %3093 = stablehlo.convert %3092 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3094 = stablehlo.convert %3093 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3095 = stablehlo.broadcast_in_dim %arg64, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3096 = stablehlo.multiply %3094, %3095 : tensor<1x8xf32>
    %3097 = stablehlo.convert %3096 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3098 = stablehlo.convert %3097 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3099 = stablehlo.add %2961, %3098 : tensor<1x8xf32>
    %3100 = stablehlo.convert %3099 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3101 = stablehlo.convert %3100 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3102 = stablehlo.add %3101, %3008 : tensor<1x8xf32>
    %3103 = stablehlo.convert %3102 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3104 = stablehlo.convert %3103 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3105 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3106 = stablehlo.multiply %3104, %3105 : tensor<1x8xf32>
    %3107 = stablehlo.convert %3106 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3108 = stablehlo.convert %3107 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3109 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3110 = stablehlo.broadcast_in_dim %3109, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3111 = stablehlo.multiply %3108, %3108 : tensor<1x8xf32>
    %3112 = stablehlo.reduce(%3111 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3113 = stablehlo.divide %3112, %3110 : tensor<1xf32>
    %3114 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3115 = stablehlo.add %3113, %3114 : tensor<1xf32>
    %3116 = stablehlo.rsqrt %3115 : tensor<1xf32>
    %3117 = stablehlo.broadcast_in_dim %3116, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3118 = stablehlo.multiply %3108, %3117 : tensor<1x8xf32>
    %3119 = stablehlo.convert %3118 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3120 = stablehlo.convert %3119 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3121 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3122 = stablehlo.multiply %3120, %3121 : tensor<1x8xf32>
    %3123 = stablehlo.convert %3122 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3124 = stablehlo.convert %3123 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3125 = stablehlo.convert %3124 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3126 = stablehlo.convert %arg70 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %3127 = stablehlo.dot_general %3125, %3126, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %3128 = stablehlo.convert %3127 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %3129 = stablehlo.convert %3128 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %3130 = stablehlo.convert %3124 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3131 = stablehlo.convert %arg71 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %3132 = stablehlo.dot_general %3130, %3131, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %3133 = stablehlo.convert %3132 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %3134 = stablehlo.convert %3133 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %3135 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %3136 = stablehlo.broadcast_in_dim %3135, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %3137 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %3138 = stablehlo.broadcast_in_dim %3137, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %3139 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %3140 = stablehlo.broadcast_in_dim %3139, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %3141 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %3142 = stablehlo.broadcast_in_dim %3141, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %3143 = stablehlo.multiply %3129, %3129 : tensor<1x12xf32>
    %3144 = stablehlo.multiply %3143, %3129 : tensor<1x12xf32>
    %3145 = stablehlo.multiply %3138, %3144 : tensor<1x12xf32>
    %3146 = stablehlo.add %3129, %3145 : tensor<1x12xf32>
    %3147 = stablehlo.multiply %3136, %3146 : tensor<1x12xf32>
    %3148 = stablehlo.tanh %3147 : tensor<1x12xf32>
    %3149 = stablehlo.multiply %3140, %3129 : tensor<1x12xf32>
    %3150 = stablehlo.add %3142, %3148 : tensor<1x12xf32>
    %3151 = stablehlo.multiply %3149, %3150 : tensor<1x12xf32>
    %3152 = stablehlo.multiply %3151, %3134 : tensor<1x12xf32>
    %3153 = stablehlo.convert %3152 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %3154 = stablehlo.convert %3153 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %3155 = stablehlo.convert %3154 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %3156 = stablehlo.convert %arg72 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %3157 = stablehlo.dot_general %3155, %3156, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %3158 = stablehlo.convert %3157 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3159 = stablehlo.convert %3158 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3160 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3161 = stablehlo.broadcast_in_dim %3160, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3162 = stablehlo.multiply %3159, %3159 : tensor<1x8xf32>
    %3163 = stablehlo.reduce(%3162 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3164 = stablehlo.divide %3163, %3161 : tensor<1xf32>
    %3165 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3166 = stablehlo.add %3164, %3165 : tensor<1xf32>
    %3167 = stablehlo.rsqrt %3166 : tensor<1xf32>
    %3168 = stablehlo.broadcast_in_dim %3167, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3169 = stablehlo.multiply %3159, %3168 : tensor<1x8xf32>
    %3170 = stablehlo.convert %3169 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3171 = stablehlo.convert %3170 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3172 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3173 = stablehlo.multiply %3171, %3172 : tensor<1x8xf32>
    %3174 = stablehlo.convert %3173 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3175 = stablehlo.convert %3174 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3176 = stablehlo.add %3108, %3175 : tensor<1x8xf32>
    %3177 = stablehlo.convert %3176 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3178 = stablehlo.convert %3177 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3179 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3180 = stablehlo.broadcast_in_dim %3179, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3181 = stablehlo.multiply %3178, %3178 : tensor<1x8xf32>
    %3182 = stablehlo.reduce(%3181 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3183 = stablehlo.divide %3182, %3180 : tensor<1xf32>
    %3184 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3185 = stablehlo.add %3183, %3184 : tensor<1xf32>
    %3186 = stablehlo.rsqrt %3185 : tensor<1xf32>
    %3187 = stablehlo.broadcast_in_dim %3186, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3188 = stablehlo.multiply %3178, %3187 : tensor<1x8xf32>
    %3189 = stablehlo.convert %3188 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3190 = stablehlo.convert %3189 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3191 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3192 = stablehlo.multiply %3190, %3191 : tensor<1x8xf32>
    %3193 = stablehlo.convert %3192 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3194 = stablehlo.convert %3193 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3195 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3196 = stablehlo.divide %3194, %3195 : tensor<1x8xf32>
    %3197 = stablehlo.convert %3196 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3198 = stablehlo.convert %3197 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3199 = stablehlo.convert %3198 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3200 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %3201 = stablehlo.dot_general %3199, %3200, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %3202 = stablehlo.convert %3201 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3203 = stablehlo.convert %3202 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3204 = stablehlo.tanh %3203 : tensor<1x2xf32>
    %3205 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %3206 = stablehlo.broadcast_in_dim %3205, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %3207 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %3208 = stablehlo.broadcast_in_dim %3207, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %3209 = stablehlo.compare GT, %arg56, %3206, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %3210 = stablehlo.select %3209, %3206, %arg56 : tensor<2x2xi1>, tensor<2x2xf32>
    %3211 = stablehlo.compare LT, %3210, %3208, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %3212 = stablehlo.select %3211, %3208, %3210 : tensor<2x2xi1>, tensor<2x2xf32>
    %3213 = stablehlo.dot_general %3204, %3212, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %3214 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3215 = stablehlo.add %3213, %3214 : tensor<1x2xf32>
    %3216 = stablehlo.subtract %3178, %2961 : tensor<1x8xf32>
    %3217 = stablehlo.convert %3216 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3218 = stablehlo.convert %3217 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3219 = stablehlo.slice %3215 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %3220 = stablehlo.broadcast_in_dim %3219, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %3221 = stablehlo.multiply %3218, %3220 : tensor<1x8xf32>
    %3222 = stablehlo.convert %3221 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3223 = stablehlo.convert %3222 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3224 = stablehlo.add %2961, %3223 : tensor<1x8xf32>
    %3225 = stablehlo.convert %3224 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3226 = stablehlo.convert %3225 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3227 = stablehlo.slice %3215 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %3228 = stablehlo.broadcast_in_dim %3227, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %3229 = stablehlo.multiply %3218, %3228 : tensor<1x8xf32>
    %3230 = stablehlo.convert %3229 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3231 = stablehlo.convert %3230 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3232 = stablehlo.add %2963, %3231 : tensor<1x8xf32>
    %3233 = stablehlo.convert %3232 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3234 = stablehlo.convert %3233 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3235 = stablehlo.broadcast_in_dim %arg55, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3236 = stablehlo.multiply %3226, %3235 : tensor<1x8xf32>
    %3237 = stablehlo.convert %3236 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3238 = stablehlo.convert %3237 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3239 = stablehlo.slice %1949 [0:1, 2:3, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %3240 = stablehlo.reshape %3239 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %3241 = stablehlo.convert %3238 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3242 = stablehlo.convert %arg73 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %3243 = stablehlo.dot_general %3241, %3242, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %3244 = stablehlo.convert %3243 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3245 = stablehlo.convert %3244 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3246 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %3247 = stablehlo.broadcast_in_dim %3246, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3248 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %3249 = stablehlo.broadcast_in_dim %3248, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3250 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %3251 = stablehlo.broadcast_in_dim %3250, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3252 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %3253 = stablehlo.broadcast_in_dim %3252, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3254 = stablehlo.multiply %3245, %3245 : tensor<1x2xf32>
    %3255 = stablehlo.multiply %3254, %3245 : tensor<1x2xf32>
    %3256 = stablehlo.multiply %3249, %3255 : tensor<1x2xf32>
    %3257 = stablehlo.add %3245, %3256 : tensor<1x2xf32>
    %3258 = stablehlo.multiply %3247, %3257 : tensor<1x2xf32>
    %3259 = stablehlo.tanh %3258 : tensor<1x2xf32>
    %3260 = stablehlo.multiply %3251, %3245 : tensor<1x2xf32>
    %3261 = stablehlo.add %3253, %3259 : tensor<1x2xf32>
    %3262 = stablehlo.multiply %3260, %3261 : tensor<1x2xf32>
    %3263 = stablehlo.multiply %3262, %3240 : tensor<1x2xf32>
    %3264 = stablehlo.convert %3263 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3265 = stablehlo.convert %3264 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3266 = stablehlo.convert %3265 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3267 = stablehlo.convert %arg74 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %3268 = stablehlo.dot_general %3266, %3267, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %3269 = stablehlo.convert %3268 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3270 = stablehlo.convert %3269 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3271 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3272 = stablehlo.broadcast_in_dim %3271, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3273 = stablehlo.multiply %3270, %3270 : tensor<1x8xf32>
    %3274 = stablehlo.reduce(%3273 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3275 = stablehlo.divide %3274, %3272 : tensor<1xf32>
    %3276 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3277 = stablehlo.add %3275, %3276 : tensor<1xf32>
    %3278 = stablehlo.rsqrt %3277 : tensor<1xf32>
    %3279 = stablehlo.broadcast_in_dim %3278, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3280 = stablehlo.multiply %3270, %3279 : tensor<1x8xf32>
    %3281 = stablehlo.convert %3280 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3282 = stablehlo.convert %3281 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3283 = stablehlo.broadcast_in_dim %arg75, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3284 = stablehlo.multiply %3282, %3283 : tensor<1x8xf32>
    %3285 = stablehlo.convert %3284 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3286 = stablehlo.convert %3285 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3287 = stablehlo.add %3234, %3286 : tensor<1x8xf32>
    %3288 = stablehlo.convert %3287 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3289 = stablehlo.convert %3288 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3290 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3291 = stablehlo.broadcast_in_dim %3290, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3292 = stablehlo.multiply %3226, %3226 : tensor<1x8xf32>
    %3293 = stablehlo.reduce(%3292 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3294 = stablehlo.divide %3293, %3291 : tensor<1xf32>
    %3295 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3296 = stablehlo.add %3294, %3295 : tensor<1xf32>
    %3297 = stablehlo.rsqrt %3296 : tensor<1xf32>
    %3298 = stablehlo.broadcast_in_dim %3297, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3299 = stablehlo.multiply %3226, %3298 : tensor<1x8xf32>
    %3300 = stablehlo.convert %3299 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3301 = stablehlo.convert %3300 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3302 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3303 = stablehlo.multiply %3301, %3302 : tensor<1x8xf32>
    %3304 = stablehlo.convert %3303 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3305 = stablehlo.convert %3304 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3306 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3307 = stablehlo.divide %3305, %3306 : tensor<1x8xf32>
    %3308 = stablehlo.convert %3307 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3309 = stablehlo.convert %3308 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3310 = stablehlo.convert %3309 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3311 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %3312 = stablehlo.dot_general %3310, %3311, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %3313 = stablehlo.convert %3312 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3314 = stablehlo.convert %3313 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3315 = stablehlo.tanh %3314 : tensor<1x2xf32>
    %3316 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %3317 = stablehlo.broadcast_in_dim %3316, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %3318 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %3319 = stablehlo.broadcast_in_dim %3318, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %3320 = stablehlo.compare GT, %arg80, %3317, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %3321 = stablehlo.select %3320, %3317, %arg80 : tensor<4x2xi1>, tensor<4x2xf32>
    %3322 = stablehlo.compare LT, %3321, %3319, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %3323 = stablehlo.select %3322, %3319, %3321 : tensor<4x2xi1>, tensor<4x2xf32>
    %3324 = stablehlo.dot_general %3315, %3323, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %3325 = stablehlo.reshape %3324 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %3326 = stablehlo.transpose %3325, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %3327 = stablehlo.reshape %3226 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %3328 = stablehlo.reshape %3289 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %3329 = stablehlo.concatenate %3327, %3328, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %3330 = stablehlo.transpose %3329, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %3331 = stablehlo.dot_general %3330, %3326, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %3332 = stablehlo.transpose %3331, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %3333 = stablehlo.add %3329, %3332 : tensor<2x1x8xf32>
    %3334 = stablehlo.convert %3333 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %3335 = stablehlo.convert %3334 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %3336 = stablehlo.slice %3335 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %3337 = stablehlo.reshape %3336 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %3338 = stablehlo.slice %3335 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %3339 = stablehlo.reshape %3338 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %3340 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3341 = stablehlo.broadcast_in_dim %3340, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3342 = stablehlo.multiply %3337, %3337 : tensor<1x8xf32>
    %3343 = stablehlo.reduce(%3342 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3344 = stablehlo.divide %3343, %3341 : tensor<1xf32>
    %3345 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3346 = stablehlo.add %3344, %3345 : tensor<1xf32>
    %3347 = stablehlo.rsqrt %3346 : tensor<1xf32>
    %3348 = stablehlo.broadcast_in_dim %3347, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3349 = stablehlo.multiply %3337, %3348 : tensor<1x8xf32>
    %3350 = stablehlo.convert %3349 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3351 = stablehlo.convert %3350 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3352 = stablehlo.broadcast_in_dim %arg84, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3353 = stablehlo.multiply %3351, %3352 : tensor<1x8xf32>
    %3354 = stablehlo.convert %3353 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3355 = stablehlo.convert %3354 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3356 = stablehlo.convert %3355 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3357 = stablehlo.convert %arg81 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %3358 = stablehlo.dot_general %3356, %3357, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %3359 = stablehlo.convert %3358 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3360 = stablehlo.convert %3359 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3361 = stablehlo.convert %3360 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3362 = stablehlo.convert %arg82 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %3363 = stablehlo.dot_general %3361, %3362, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %3364 = stablehlo.convert %3363 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3365 = stablehlo.convert %3364 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3366 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3367 = stablehlo.broadcast_in_dim %3366, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3368 = stablehlo.multiply %3365, %3365 : tensor<1x8xf32>
    %3369 = stablehlo.reduce(%3368 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3370 = stablehlo.divide %3369, %3367 : tensor<1xf32>
    %3371 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3372 = stablehlo.add %3370, %3371 : tensor<1xf32>
    %3373 = stablehlo.rsqrt %3372 : tensor<1xf32>
    %3374 = stablehlo.broadcast_in_dim %3373, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3375 = stablehlo.multiply %3365, %3374 : tensor<1x8xf32>
    %3376 = stablehlo.convert %3375 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3377 = stablehlo.convert %3376 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3378 = stablehlo.broadcast_in_dim %arg83, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3379 = stablehlo.multiply %3377, %3378 : tensor<1x8xf32>
    %3380 = stablehlo.convert %3379 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3381 = stablehlo.convert %3380 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3382 = stablehlo.add %3355, %3381 : tensor<1x8xf32>
    %3383 = stablehlo.convert %3382 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3384 = stablehlo.convert %3383 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3385 = stablehlo.reshape %1887 : (tensor<i32>) -> tensor<1xi32>
    %3386 = stablehlo.convert %3355 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3387 = stablehlo.convert %arg88 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %3388 = stablehlo.dot_general %3386, %3387, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %3389 = stablehlo.convert %3388 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3390 = stablehlo.convert %3389 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3391 = stablehlo.reshape %3390 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %3392 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %3393 = stablehlo.broadcast_in_dim %3392, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3394 = stablehlo.multiply %3391, %3391 : tensor<1x2x4xf32>
    %3395 = stablehlo.reduce(%3394 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %3396 = stablehlo.divide %3395, %3393 : tensor<1x2xf32>
    %3397 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3398 = stablehlo.add %3396, %3397 : tensor<1x2xf32>
    %3399 = stablehlo.rsqrt %3398 : tensor<1x2xf32>
    %3400 = stablehlo.broadcast_in_dim %3399, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %3401 = stablehlo.multiply %3391, %3400 : tensor<1x2x4xf32>
    %3402 = stablehlo.convert %3401 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %3403 = stablehlo.convert %3402 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %3404 = stablehlo.broadcast_in_dim %arg90, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %3405 = stablehlo.multiply %3403, %3404 : tensor<1x2x4xf32>
    %3406 = stablehlo.convert %3405 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %3407 = stablehlo.convert %3406 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %3408 = stablehlo.reshape %1887 : (tensor<i32>) -> tensor<1xi32>
    %3409 = stablehlo.reshape %3408 : (tensor<1xi32>) -> tensor<1x1xi32>
    %3410 = "stablehlo.gather"(%7, %3409) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %3411 = "stablehlo.gather"(%8, %3409) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %3412 = stablehlo.broadcast_in_dim %3410, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %3413 = stablehlo.broadcast_in_dim %3411, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %3414 = stablehlo.slice %3407 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %3415 = stablehlo.slice %3407 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %3416 = stablehlo.negate %3415 : tensor<1x2x2xf32>
    %3417 = stablehlo.concatenate %3416, %3414, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %3418 = stablehlo.multiply %3407, %3412 : tensor<1x2x4xf32>
    %3419 = stablehlo.multiply %3417, %3413 : tensor<1x2x4xf32>
    %3420 = stablehlo.add %3418, %3419 : tensor<1x2x4xf32>
    %3421 = stablehlo.convert %3420 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %3422 = stablehlo.convert %3421 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %3423 = stablehlo.slice %2673 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %3424 = stablehlo.reshape %3423 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %3425 = stablehlo.slice %2675 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %3426 = stablehlo.reshape %3425 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %3427 = stablehlo.reshape %3422 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %3428 = stablehlo.dot_general %3427, %3424, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %3429 = stablehlo.iota dim = 0 : tensor<4xi32>
    %3430 = stablehlo.broadcast_in_dim %1887, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %3431 = stablehlo.compare LE, %3429, %3430, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %3432 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %3433 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %3434 = stablehlo.select %3431, %3432, %3433 : tensor<4xi1>, tensor<4xf32>
    %3435 = stablehlo.broadcast_in_dim %3434, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %3436 = stablehlo.add %3428, %3435 : tensor<1x1x2x4xf32>
    %3437 = stablehlo.reduce(%3436 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %3438 = stablehlo.broadcast_in_dim %3437, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %3439 = stablehlo.subtract %3436, %3438 : tensor<1x1x2x4xf32>
    %3440 = stablehlo.exponential %3439 : tensor<1x1x2x4xf32>
    %3441 = stablehlo.reduce(%3440 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %3442 = stablehlo.broadcast_in_dim %3441, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %3443 = stablehlo.divide %3440, %3442 : tensor<1x1x2x4xf32>
    %3444 = stablehlo.dot_general %3443, %3426, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %3445 = stablehlo.transpose %3444, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %3446 = stablehlo.reshape %3445 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %3447 = stablehlo.convert %3446 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3448 = stablehlo.convert %3447 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3449 = stablehlo.convert %3448 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3450 = stablehlo.convert %arg89 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %3451 = stablehlo.dot_general %3449, %3450, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %3452 = stablehlo.convert %3451 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3453 = stablehlo.convert %3452 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3454 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3455 = stablehlo.broadcast_in_dim %3454, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3456 = stablehlo.multiply %3453, %3453 : tensor<1x8xf32>
    %3457 = stablehlo.reduce(%3456 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3458 = stablehlo.divide %3457, %3455 : tensor<1xf32>
    %3459 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3460 = stablehlo.add %3458, %3459 : tensor<1xf32>
    %3461 = stablehlo.rsqrt %3460 : tensor<1xf32>
    %3462 = stablehlo.broadcast_in_dim %3461, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3463 = stablehlo.multiply %3453, %3462 : tensor<1x8xf32>
    %3464 = stablehlo.convert %3463 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3465 = stablehlo.convert %3464 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3466 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3467 = stablehlo.multiply %3465, %3466 : tensor<1x8xf32>
    %3468 = stablehlo.convert %3467 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3469 = stablehlo.convert %3468 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3470 = stablehlo.add %3337, %3469 : tensor<1x8xf32>
    %3471 = stablehlo.convert %3470 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3472 = stablehlo.convert %3471 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3473 = stablehlo.add %3472, %3384 : tensor<1x8xf32>
    %3474 = stablehlo.convert %3473 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3475 = stablehlo.convert %3474 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3476 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3477 = stablehlo.multiply %3475, %3476 : tensor<1x8xf32>
    %3478 = stablehlo.convert %3477 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3479 = stablehlo.convert %3478 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3480 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3481 = stablehlo.broadcast_in_dim %3480, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3482 = stablehlo.multiply %3479, %3479 : tensor<1x8xf32>
    %3483 = stablehlo.reduce(%3482 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3484 = stablehlo.divide %3483, %3481 : tensor<1xf32>
    %3485 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3486 = stablehlo.add %3484, %3485 : tensor<1xf32>
    %3487 = stablehlo.rsqrt %3486 : tensor<1xf32>
    %3488 = stablehlo.broadcast_in_dim %3487, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3489 = stablehlo.multiply %3479, %3488 : tensor<1x8xf32>
    %3490 = stablehlo.convert %3489 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3491 = stablehlo.convert %3490 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3492 = stablehlo.broadcast_in_dim %arg86, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3493 = stablehlo.multiply %3491, %3492 : tensor<1x8xf32>
    %3494 = stablehlo.convert %3493 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3495 = stablehlo.convert %3494 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3496 = stablehlo.convert %3495 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3497 = stablehlo.convert %arg91 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %3498 = stablehlo.dot_general %3496, %3497, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %3499 = stablehlo.convert %3498 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %3500 = stablehlo.convert %3499 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %3501 = stablehlo.convert %3495 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3502 = stablehlo.convert %arg92 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %3503 = stablehlo.dot_general %3501, %3502, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %3504 = stablehlo.convert %3503 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %3505 = stablehlo.convert %3504 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %3506 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %3507 = stablehlo.broadcast_in_dim %3506, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %3508 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %3509 = stablehlo.broadcast_in_dim %3508, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %3510 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %3511 = stablehlo.broadcast_in_dim %3510, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %3512 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %3513 = stablehlo.broadcast_in_dim %3512, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %3514 = stablehlo.multiply %3500, %3500 : tensor<1x12xf32>
    %3515 = stablehlo.multiply %3514, %3500 : tensor<1x12xf32>
    %3516 = stablehlo.multiply %3509, %3515 : tensor<1x12xf32>
    %3517 = stablehlo.add %3500, %3516 : tensor<1x12xf32>
    %3518 = stablehlo.multiply %3507, %3517 : tensor<1x12xf32>
    %3519 = stablehlo.tanh %3518 : tensor<1x12xf32>
    %3520 = stablehlo.multiply %3511, %3500 : tensor<1x12xf32>
    %3521 = stablehlo.add %3513, %3519 : tensor<1x12xf32>
    %3522 = stablehlo.multiply %3520, %3521 : tensor<1x12xf32>
    %3523 = stablehlo.multiply %3522, %3505 : tensor<1x12xf32>
    %3524 = stablehlo.convert %3523 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %3525 = stablehlo.convert %3524 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %3526 = stablehlo.convert %3525 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %3527 = stablehlo.convert %arg93 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %3528 = stablehlo.dot_general %3526, %3527, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %3529 = stablehlo.convert %3528 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3530 = stablehlo.convert %3529 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3531 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3532 = stablehlo.broadcast_in_dim %3531, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3533 = stablehlo.multiply %3530, %3530 : tensor<1x8xf32>
    %3534 = stablehlo.reduce(%3533 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3535 = stablehlo.divide %3534, %3532 : tensor<1xf32>
    %3536 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3537 = stablehlo.add %3535, %3536 : tensor<1xf32>
    %3538 = stablehlo.rsqrt %3537 : tensor<1xf32>
    %3539 = stablehlo.broadcast_in_dim %3538, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3540 = stablehlo.multiply %3530, %3539 : tensor<1x8xf32>
    %3541 = stablehlo.convert %3540 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3542 = stablehlo.convert %3541 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3543 = stablehlo.broadcast_in_dim %arg87, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3544 = stablehlo.multiply %3542, %3543 : tensor<1x8xf32>
    %3545 = stablehlo.convert %3544 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3546 = stablehlo.convert %3545 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3547 = stablehlo.add %3479, %3546 : tensor<1x8xf32>
    %3548 = stablehlo.convert %3547 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3549 = stablehlo.convert %3548 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3550 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3551 = stablehlo.broadcast_in_dim %3550, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3552 = stablehlo.multiply %3549, %3549 : tensor<1x8xf32>
    %3553 = stablehlo.reduce(%3552 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3554 = stablehlo.divide %3553, %3551 : tensor<1xf32>
    %3555 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3556 = stablehlo.add %3554, %3555 : tensor<1xf32>
    %3557 = stablehlo.rsqrt %3556 : tensor<1xf32>
    %3558 = stablehlo.broadcast_in_dim %3557, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3559 = stablehlo.multiply %3549, %3558 : tensor<1x8xf32>
    %3560 = stablehlo.convert %3559 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3561 = stablehlo.convert %3560 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3562 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3563 = stablehlo.multiply %3561, %3562 : tensor<1x8xf32>
    %3564 = stablehlo.convert %3563 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3565 = stablehlo.convert %3564 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3566 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3567 = stablehlo.divide %3565, %3566 : tensor<1x8xf32>
    %3568 = stablehlo.convert %3567 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3569 = stablehlo.convert %3568 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3570 = stablehlo.convert %3569 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3571 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %3572 = stablehlo.dot_general %3570, %3571, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %3573 = stablehlo.convert %3572 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3574 = stablehlo.convert %3573 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3575 = stablehlo.tanh %3574 : tensor<1x2xf32>
    %3576 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %3577 = stablehlo.broadcast_in_dim %3576, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %3578 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %3579 = stablehlo.broadcast_in_dim %3578, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %3580 = stablehlo.compare GT, %arg77, %3577, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %3581 = stablehlo.select %3580, %3577, %arg77 : tensor<2x2xi1>, tensor<2x2xf32>
    %3582 = stablehlo.compare LT, %3581, %3579, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %3583 = stablehlo.select %3582, %3579, %3581 : tensor<2x2xi1>, tensor<2x2xf32>
    %3584 = stablehlo.dot_general %3575, %3583, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %3585 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3586 = stablehlo.add %3584, %3585 : tensor<1x2xf32>
    %3587 = stablehlo.subtract %3549, %3337 : tensor<1x8xf32>
    %3588 = stablehlo.convert %3587 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3589 = stablehlo.convert %3588 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3590 = stablehlo.slice %3586 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %3591 = stablehlo.broadcast_in_dim %3590, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %3592 = stablehlo.multiply %3589, %3591 : tensor<1x8xf32>
    %3593 = stablehlo.convert %3592 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3594 = stablehlo.convert %3593 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3595 = stablehlo.add %3337, %3594 : tensor<1x8xf32>
    %3596 = stablehlo.convert %3595 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3597 = stablehlo.convert %3596 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3598 = stablehlo.slice %3586 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %3599 = stablehlo.broadcast_in_dim %3598, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %3600 = stablehlo.multiply %3589, %3599 : tensor<1x8xf32>
    %3601 = stablehlo.convert %3600 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3602 = stablehlo.convert %3601 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3603 = stablehlo.add %3339, %3602 : tensor<1x8xf32>
    %3604 = stablehlo.convert %3603 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3605 = stablehlo.convert %3604 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3606 = stablehlo.broadcast_in_dim %arg76, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3607 = stablehlo.multiply %3597, %3606 : tensor<1x8xf32>
    %3608 = stablehlo.convert %3607 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3609 = stablehlo.convert %3608 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3610 = stablehlo.slice %1949 [0:1, 3:4, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %3611 = stablehlo.reshape %3610 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %3612 = stablehlo.convert %3609 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3613 = stablehlo.convert %arg94 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %3614 = stablehlo.dot_general %3612, %3613, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %3615 = stablehlo.convert %3614 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3616 = stablehlo.convert %3615 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3617 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %3618 = stablehlo.broadcast_in_dim %3617, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3619 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %3620 = stablehlo.broadcast_in_dim %3619, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3621 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %3622 = stablehlo.broadcast_in_dim %3621, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3623 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %3624 = stablehlo.broadcast_in_dim %3623, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3625 = stablehlo.multiply %3616, %3616 : tensor<1x2xf32>
    %3626 = stablehlo.multiply %3625, %3616 : tensor<1x2xf32>
    %3627 = stablehlo.multiply %3620, %3626 : tensor<1x2xf32>
    %3628 = stablehlo.add %3616, %3627 : tensor<1x2xf32>
    %3629 = stablehlo.multiply %3618, %3628 : tensor<1x2xf32>
    %3630 = stablehlo.tanh %3629 : tensor<1x2xf32>
    %3631 = stablehlo.multiply %3622, %3616 : tensor<1x2xf32>
    %3632 = stablehlo.add %3624, %3630 : tensor<1x2xf32>
    %3633 = stablehlo.multiply %3631, %3632 : tensor<1x2xf32>
    %3634 = stablehlo.multiply %3633, %3611 : tensor<1x2xf32>
    %3635 = stablehlo.convert %3634 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3636 = stablehlo.convert %3635 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3637 = stablehlo.convert %3636 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3638 = stablehlo.convert %arg95 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %3639 = stablehlo.dot_general %3637, %3638, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %3640 = stablehlo.convert %3639 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3641 = stablehlo.convert %3640 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3642 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3643 = stablehlo.broadcast_in_dim %3642, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3644 = stablehlo.multiply %3641, %3641 : tensor<1x8xf32>
    %3645 = stablehlo.reduce(%3644 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3646 = stablehlo.divide %3645, %3643 : tensor<1xf32>
    %3647 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3648 = stablehlo.add %3646, %3647 : tensor<1xf32>
    %3649 = stablehlo.rsqrt %3648 : tensor<1xf32>
    %3650 = stablehlo.broadcast_in_dim %3649, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3651 = stablehlo.multiply %3641, %3650 : tensor<1x8xf32>
    %3652 = stablehlo.convert %3651 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3653 = stablehlo.convert %3652 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3654 = stablehlo.broadcast_in_dim %arg96, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3655 = stablehlo.multiply %3653, %3654 : tensor<1x8xf32>
    %3656 = stablehlo.convert %3655 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3657 = stablehlo.convert %3656 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3658 = stablehlo.add %3605, %3657 : tensor<1x8xf32>
    %3659 = stablehlo.convert %3658 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3660 = stablehlo.convert %3659 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3661 = stablehlo.multiply %3597, %3597 : tensor<1x8xf32>
    %3662 = stablehlo.convert %3661 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3663 = stablehlo.convert %3662 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3664 = stablehlo.reduce(%3663 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3665 = stablehlo.convert %3664 : (tensor<1xf32>) -> tensor<1xbf16>
    %3666 = stablehlo.convert %3665 : (tensor<1xbf16>) -> tensor<1xf32>
    %3667 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3668 = stablehlo.broadcast_in_dim %3667, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3669 = stablehlo.divide %3666, %3668 : tensor<1xf32>
    %3670 = stablehlo.convert %3669 : (tensor<1xf32>) -> tensor<1xbf16>
    %3671 = stablehlo.convert %3670 : (tensor<1xbf16>) -> tensor<1xf32>
    %3672 = stablehlo.sqrt %3671 : tensor<1xf32>
    %3673 = stablehlo.convert %3672 : (tensor<1xf32>) -> tensor<1xbf16>
    %3674 = stablehlo.convert %3673 : (tensor<1xbf16>) -> tensor<1xf32>
    %3675 = stablehlo.convert %3660 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3676 = stablehlo.convert %arg6 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %3677 = stablehlo.dot_general %3675, %3676, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %3678 = stablehlo.convert %3677 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3679 = stablehlo.convert %3678 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3680 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3681 = stablehlo.broadcast_in_dim %3680, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3682 = stablehlo.multiply %3679, %3679 : tensor<1x8xf32>
    %3683 = stablehlo.convert %3682 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3684 = stablehlo.convert %3683 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3685 = stablehlo.reduce(%3684 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3686 = stablehlo.convert %3685 : (tensor<1xf32>) -> tensor<1xbf16>
    %3687 = stablehlo.convert %3686 : (tensor<1xbf16>) -> tensor<1xf32>
    %3688 = stablehlo.divide %3687, %3681 : tensor<1xf32>
    %3689 = stablehlo.convert %3688 : (tensor<1xf32>) -> tensor<1xbf16>
    %3690 = stablehlo.convert %3689 : (tensor<1xbf16>) -> tensor<1xf32>
    %3691 = stablehlo.sqrt %3690 : tensor<1xf32>
    %3692 = stablehlo.convert %3691 : (tensor<1xf32>) -> tensor<1xbf16>
    %3693 = stablehlo.convert %3692 : (tensor<1xbf16>) -> tensor<1xf32>
    %3694 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3695 = stablehlo.compare GT, %3693, %3694, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %3696 = stablehlo.select %3695, %3693, %3694 : tensor<1xi1>, tensor<1xf32>
    %3697 = stablehlo.convert %3696 : (tensor<1xf32>) -> tensor<1xbf16>
    %3698 = stablehlo.convert %3697 : (tensor<1xbf16>) -> tensor<1xf32>
    %3699 = stablehlo.divide %3674, %3698 : tensor<1xf32>
    %3700 = stablehlo.convert %3699 : (tensor<1xf32>) -> tensor<1xbf16>
    %3701 = stablehlo.convert %3700 : (tensor<1xbf16>) -> tensor<1xf32>
    %3702 = stablehlo.broadcast_in_dim %3701, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3703 = stablehlo.multiply %3679, %3702 : tensor<1x8xf32>
    %3704 = stablehlo.convert %3703 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3705 = stablehlo.convert %3704 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3706 = stablehlo.reshape %3597 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %3707 = stablehlo.reshape %3705 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %3708 = stablehlo.concatenate %3706, %3707, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %3709 = stablehlo.reduce(%3708 init: %1) applies stablehlo.add across dimensions = [0] : (tensor<2x1x8xf32>, tensor<f32>) -> tensor<1x8xf32>
    %3710 = stablehlo.convert %3709 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3711 = stablehlo.convert %3710 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3712 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %3713 = stablehlo.broadcast_in_dim %3712, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3714 = stablehlo.multiply %3711, %3713 : tensor<1x8xf32>
    %3715 = stablehlo.convert %3714 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3716 = stablehlo.convert %3715 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3717 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3718 = stablehlo.broadcast_in_dim %3717, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3719 = stablehlo.multiply %3716, %3716 : tensor<1x8xf32>
    %3720 = stablehlo.reduce(%3719 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3721 = stablehlo.divide %3720, %3718 : tensor<1xf32>
    %3722 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3723 = stablehlo.add %3721, %3722 : tensor<1xf32>
    %3724 = stablehlo.rsqrt %3723 : tensor<1xf32>
    %3725 = stablehlo.broadcast_in_dim %3724, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3726 = stablehlo.multiply %3716, %3725 : tensor<1x8xf32>
    %3727 = stablehlo.convert %3726 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3728 = stablehlo.convert %3727 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3729 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3730 = stablehlo.multiply %3728, %3729 : tensor<1x8xf32>
    %3731 = stablehlo.convert %3730 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3732 = stablehlo.convert %3731 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3733 = stablehlo.reshape %3732 : (tensor<1x8xf32>) -> tensor<8xf32>
    %3734 = stablehlo.convert %3733 : (tensor<8xf32>) -> tensor<8xbf16>
    %3735 = stablehlo.convert %arg0 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %3736 = stablehlo.dot_general %3734, %3735, contracting_dims = [0] x [1] : (tensor<8xbf16>, tensor<12x8xbf16>) -> tensor<12xf32>
    %3737 = stablehlo.convert %3736 : (tensor<12xf32>) -> tensor<12xbf16>
    %3738 = stablehlo.convert %3737 : (tensor<12xbf16>) -> tensor<12xf32>
    %3739 = stablehlo.constant dense<0x41F00000> : tensor<f32>
    %3740 = stablehlo.broadcast_in_dim %3739, dims = [] : (tensor<f32>) -> tensor<12xf32>
    %3741 = stablehlo.divide %3738, %3740 : tensor<12xf32>
    %3742 = stablehlo.convert %3741 : (tensor<12xf32>) -> tensor<12xbf16>
    %3743 = stablehlo.convert %3742 : (tensor<12xbf16>) -> tensor<12xf32>
    %3744 = stablehlo.tanh %3743 : tensor<12xf32>
    %3745 = stablehlo.convert %3744 : (tensor<12xf32>) -> tensor<12xbf16>
    %3746 = stablehlo.convert %3745 : (tensor<12xbf16>) -> tensor<12xf32>
    %3747 = stablehlo.multiply %3746, %3740 : tensor<12xf32>
    %3748 = stablehlo.convert %3747 : (tensor<12xf32>) -> tensor<12xbf16>
    %3749 = stablehlo.convert %3748 : (tensor<12xbf16>) -> tensor<12xf32>
    %3750 = stablehlo.reshape %3749 : (tensor<12xf32>) -> tensor<1x12xf32>
    %3751 = stablehlo.constant dense<0> : tensor<i32>
    %3752 = stablehlo.constant dense<1> : tensor<i32>
    %3753 = stablehlo.reshape %2673 : (tensor<2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %3754 = stablehlo.dynamic_update_slice %1881, %3753, %3752, %3751, %3751, %3751, %3751 : (tensor<4x2x4x1x4xf32>, tensor<1x2x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x4x1x4xf32>
    %3755 = stablehlo.reshape %2675 : (tensor<2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %3756 = stablehlo.dynamic_update_slice %1883, %3755, %3752, %3751, %3751, %3751, %3751 : (tensor<4x2x4x1x4xf32>, tensor<1x2x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x4x1x4xf32>
    %3757 = stablehlo.slice %arg97 [2:3] : (tensor<4xi32>) -> tensor<1xi32>
    %3758 = stablehlo.reshape %3757 : (tensor<1xi32>) -> tensor<i32>
    %3759 = stablehlo.slice %arg98 [2:3] : (tensor<4xi32>) -> tensor<1xi32>
    %3760 = stablehlo.reshape %3759 : (tensor<1xi32>) -> tensor<i32>
    %3761 = stablehlo.slice %3754 [2:3, 0:2, 0:4, 0:1, 0:4] : (tensor<4x2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %3762 = stablehlo.reshape %3761 : (tensor<1x2x4x1x4xf32>) -> tensor<2x4x1x4xf32>
    %3763 = stablehlo.slice %3756 [2:3, 0:2, 0:4, 0:1, 0:4] : (tensor<4x2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %3764 = stablehlo.reshape %3763 : (tensor<1x2x4x1x4xf32>) -> tensor<2x4x1x4xf32>
    %3765 = stablehlo.reshape %3758 : (tensor<i32>) -> tensor<1xi32>
    %3766 = stablehlo.reshape %3765 : (tensor<1xi32>) -> tensor<1x1xi32>
    %3767 = "stablehlo.gather"(%arg0, %3766) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<12x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %3768 = stablehlo.constant dense<0x40350000> : tensor<f32>
    %3769 = stablehlo.broadcast_in_dim %3768, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3770 = stablehlo.multiply %3767, %3769 : tensor<1x8xf32>
    %3771 = stablehlo.convert %3770 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3772 = stablehlo.convert %3771 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3773 = stablehlo.constant dense<10> : tensor<i32>
    %3774 = stablehlo.broadcast_in_dim %3773, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %3775 = stablehlo.constant dense<0> : tensor<i32>
    %3776 = stablehlo.broadcast_in_dim %3775, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %3777 = stablehlo.compare GE, %3765, %3776, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %3778 = stablehlo.compare LT, %3765, %3774, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %3779 = stablehlo.select %3777, %3778, %3777 : tensor<1xi1>, tensor<1xi1>
    %3780 = stablehlo.select %3779, %3765, %3776 : tensor<1xi1>, tensor<1xi32>
    %3781 = stablehlo.reshape %3780 : (tensor<1xi32>) -> tensor<1x1xi32>
    %3782 = "stablehlo.gather"(%arg1, %3781) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %3783 = stablehlo.constant dense<0x3FB50000> : tensor<f32>
    %3784 = stablehlo.broadcast_in_dim %3783, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3785 = stablehlo.multiply %3782, %3784 : tensor<1x8xf32>
    %3786 = stablehlo.convert %3785 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3787 = stablehlo.convert %3786 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3788 = stablehlo.convert %3772 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3789 = stablehlo.convert %arg2 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %3790 = stablehlo.dot_general %3788, %3789, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %3791 = stablehlo.convert %3790 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3792 = stablehlo.convert %3791 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3793 = stablehlo.constant dense<0x3EB50000> : tensor<f32>
    %3794 = stablehlo.broadcast_in_dim %3793, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3795 = stablehlo.multiply %3792, %3794 : tensor<1x8xf32>
    %3796 = stablehlo.convert %3795 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3797 = stablehlo.convert %3796 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3798 = stablehlo.reshape %3797 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %3799 = stablehlo.constant dense<0x40000000> : tensor<f32>
    %3800 = stablehlo.broadcast_in_dim %3799, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %3801 = stablehlo.multiply %3798, %3798 : tensor<1x4x2xf32>
    %3802 = stablehlo.reduce(%3801 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x4x2xf32>, tensor<f32>) -> tensor<1x4xf32>
    %3803 = stablehlo.divide %3802, %3800 : tensor<1x4xf32>
    %3804 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %3805 = stablehlo.add %3803, %3804 : tensor<1x4xf32>
    %3806 = stablehlo.rsqrt %3805 : tensor<1x4xf32>
    %3807 = stablehlo.broadcast_in_dim %3806, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<1x4x2xf32>
    %3808 = stablehlo.multiply %3798, %3807 : tensor<1x4x2xf32>
    %3809 = stablehlo.convert %3808 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %3810 = stablehlo.convert %3809 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %3811 = stablehlo.broadcast_in_dim %arg3, dims = [2] : (tensor<2xf32>) -> tensor<1x4x2xf32>
    %3812 = stablehlo.multiply %3810, %3811 : tensor<1x4x2xf32>
    %3813 = stablehlo.convert %3812 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %3814 = stablehlo.convert %3813 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %3815 = stablehlo.reshape %3787 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %3816 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x4x2xf32>
    %3817 = stablehlo.add %3814, %3815 : tensor<1x4x2xf32>
    %3818 = stablehlo.convert %3817 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %3819 = stablehlo.convert %3818 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %3820 = stablehlo.multiply %3819, %3816 : tensor<1x4x2xf32>
    %3821 = stablehlo.convert %3820 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %3822 = stablehlo.convert %3821 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %3823 = stablehlo.multiply %3772, %3772 : tensor<1x8xf32>
    %3824 = stablehlo.convert %3823 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3825 = stablehlo.convert %3824 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3826 = stablehlo.reduce(%3825 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3827 = stablehlo.convert %3826 : (tensor<1xf32>) -> tensor<1xbf16>
    %3828 = stablehlo.convert %3827 : (tensor<1xbf16>) -> tensor<1xf32>
    %3829 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3830 = stablehlo.broadcast_in_dim %3829, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3831 = stablehlo.divide %3828, %3830 : tensor<1xf32>
    %3832 = stablehlo.convert %3831 : (tensor<1xf32>) -> tensor<1xbf16>
    %3833 = stablehlo.convert %3832 : (tensor<1xbf16>) -> tensor<1xf32>
    %3834 = stablehlo.sqrt %3833 : tensor<1xf32>
    %3835 = stablehlo.convert %3834 : (tensor<1xf32>) -> tensor<1xbf16>
    %3836 = stablehlo.convert %3835 : (tensor<1xbf16>) -> tensor<1xf32>
    %3837 = stablehlo.convert %3772 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3838 = stablehlo.convert %arg5 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %3839 = stablehlo.dot_general %3837, %3838, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %3840 = stablehlo.convert %3839 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3841 = stablehlo.convert %3840 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3842 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3843 = stablehlo.broadcast_in_dim %3842, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3844 = stablehlo.multiply %3841, %3841 : tensor<1x8xf32>
    %3845 = stablehlo.convert %3844 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3846 = stablehlo.convert %3845 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3847 = stablehlo.reduce(%3846 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3848 = stablehlo.convert %3847 : (tensor<1xf32>) -> tensor<1xbf16>
    %3849 = stablehlo.convert %3848 : (tensor<1xbf16>) -> tensor<1xf32>
    %3850 = stablehlo.divide %3849, %3843 : tensor<1xf32>
    %3851 = stablehlo.convert %3850 : (tensor<1xf32>) -> tensor<1xbf16>
    %3852 = stablehlo.convert %3851 : (tensor<1xbf16>) -> tensor<1xf32>
    %3853 = stablehlo.sqrt %3852 : tensor<1xf32>
    %3854 = stablehlo.convert %3853 : (tensor<1xf32>) -> tensor<1xbf16>
    %3855 = stablehlo.convert %3854 : (tensor<1xbf16>) -> tensor<1xf32>
    %3856 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3857 = stablehlo.compare GT, %3855, %3856, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %3858 = stablehlo.select %3857, %3855, %3856 : tensor<1xi1>, tensor<1xf32>
    %3859 = stablehlo.convert %3858 : (tensor<1xf32>) -> tensor<1xbf16>
    %3860 = stablehlo.convert %3859 : (tensor<1xbf16>) -> tensor<1xf32>
    %3861 = stablehlo.divide %3836, %3860 : tensor<1xf32>
    %3862 = stablehlo.convert %3861 : (tensor<1xf32>) -> tensor<1xbf16>
    %3863 = stablehlo.convert %3862 : (tensor<1xbf16>) -> tensor<1xf32>
    %3864 = stablehlo.broadcast_in_dim %3863, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3865 = stablehlo.multiply %3841, %3864 : tensor<1x8xf32>
    %3866 = stablehlo.convert %3865 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3867 = stablehlo.convert %3866 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3868 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3869 = stablehlo.broadcast_in_dim %3868, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3870 = stablehlo.multiply %3772, %3772 : tensor<1x8xf32>
    %3871 = stablehlo.reduce(%3870 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3872 = stablehlo.divide %3871, %3869 : tensor<1xf32>
    %3873 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3874 = stablehlo.add %3872, %3873 : tensor<1xf32>
    %3875 = stablehlo.rsqrt %3874 : tensor<1xf32>
    %3876 = stablehlo.broadcast_in_dim %3875, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3877 = stablehlo.multiply %3772, %3876 : tensor<1x8xf32>
    %3878 = stablehlo.convert %3877 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3879 = stablehlo.convert %3878 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3880 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3881 = stablehlo.multiply %3879, %3880 : tensor<1x8xf32>
    %3882 = stablehlo.convert %3881 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3883 = stablehlo.convert %3882 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3884 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %3885 = stablehlo.divide %3883, %3884 : tensor<1x8xf32>
    %3886 = stablehlo.convert %3885 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3887 = stablehlo.convert %3886 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3888 = stablehlo.convert %3887 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3889 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %3890 = stablehlo.dot_general %3888, %3889, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %3891 = stablehlo.convert %3890 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3892 = stablehlo.convert %3891 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3893 = stablehlo.tanh %3892 : tensor<1x2xf32>
    %3894 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %3895 = stablehlo.broadcast_in_dim %3894, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %3896 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %3897 = stablehlo.broadcast_in_dim %3896, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %3898 = stablehlo.compare GT, %arg11, %3895, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %3899 = stablehlo.select %3898, %3895, %arg11 : tensor<4x2xi1>, tensor<4x2xf32>
    %3900 = stablehlo.compare LT, %3899, %3897, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %3901 = stablehlo.select %3900, %3897, %3899 : tensor<4x2xi1>, tensor<4x2xf32>
    %3902 = stablehlo.dot_general %3893, %3901, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %3903 = stablehlo.reshape %3902 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %3904 = stablehlo.transpose %3903, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %3905 = stablehlo.reshape %3772 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %3906 = stablehlo.reshape %3867 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %3907 = stablehlo.concatenate %3905, %3906, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %3908 = stablehlo.transpose %3907, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %3909 = stablehlo.dot_general %3908, %3904, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %3910 = stablehlo.transpose %3909, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %3911 = stablehlo.add %3907, %3910 : tensor<2x1x8xf32>
    %3912 = stablehlo.convert %3911 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %3913 = stablehlo.convert %3912 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %3914 = stablehlo.slice %3913 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %3915 = stablehlo.reshape %3914 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %3916 = stablehlo.slice %3913 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %3917 = stablehlo.reshape %3916 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %3918 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3919 = stablehlo.broadcast_in_dim %3918, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3920 = stablehlo.multiply %3915, %3915 : tensor<1x8xf32>
    %3921 = stablehlo.reduce(%3920 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3922 = stablehlo.divide %3921, %3919 : tensor<1xf32>
    %3923 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3924 = stablehlo.add %3922, %3923 : tensor<1xf32>
    %3925 = stablehlo.rsqrt %3924 : tensor<1xf32>
    %3926 = stablehlo.broadcast_in_dim %3925, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3927 = stablehlo.multiply %3915, %3926 : tensor<1x8xf32>
    %3928 = stablehlo.convert %3927 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3929 = stablehlo.convert %3928 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3930 = stablehlo.broadcast_in_dim %arg15, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3931 = stablehlo.multiply %3929, %3930 : tensor<1x8xf32>
    %3932 = stablehlo.convert %3931 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3933 = stablehlo.convert %3932 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3934 = stablehlo.convert %3933 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3935 = stablehlo.convert %arg12 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %3936 = stablehlo.dot_general %3934, %3935, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %3937 = stablehlo.convert %3936 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3938 = stablehlo.convert %3937 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %3939 = stablehlo.convert %3938 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %3940 = stablehlo.convert %arg13 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %3941 = stablehlo.dot_general %3939, %3940, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %3942 = stablehlo.convert %3941 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3943 = stablehlo.convert %3942 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3944 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %3945 = stablehlo.broadcast_in_dim %3944, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3946 = stablehlo.multiply %3943, %3943 : tensor<1x8xf32>
    %3947 = stablehlo.reduce(%3946 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %3948 = stablehlo.divide %3947, %3945 : tensor<1xf32>
    %3949 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %3950 = stablehlo.add %3948, %3949 : tensor<1xf32>
    %3951 = stablehlo.rsqrt %3950 : tensor<1xf32>
    %3952 = stablehlo.broadcast_in_dim %3951, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %3953 = stablehlo.multiply %3943, %3952 : tensor<1x8xf32>
    %3954 = stablehlo.convert %3953 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3955 = stablehlo.convert %3954 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3956 = stablehlo.broadcast_in_dim %arg14, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %3957 = stablehlo.multiply %3955, %3956 : tensor<1x8xf32>
    %3958 = stablehlo.convert %3957 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3959 = stablehlo.convert %3958 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3960 = stablehlo.add %3933, %3959 : tensor<1x8xf32>
    %3961 = stablehlo.convert %3960 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3962 = stablehlo.convert %3961 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3963 = stablehlo.reshape %3760 : (tensor<i32>) -> tensor<1xi32>
    %3964 = stablehlo.convert %3933 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3965 = stablehlo.convert %arg19 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %3966 = stablehlo.dot_general %3964, %3965, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %3967 = stablehlo.convert %3966 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %3968 = stablehlo.convert %3967 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %3969 = stablehlo.reshape %3968 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %3970 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %3971 = stablehlo.broadcast_in_dim %3970, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3972 = stablehlo.multiply %3969, %3969 : tensor<1x2x4xf32>
    %3973 = stablehlo.reduce(%3972 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %3974 = stablehlo.divide %3973, %3971 : tensor<1x2xf32>
    %3975 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %3976 = stablehlo.add %3974, %3975 : tensor<1x2xf32>
    %3977 = stablehlo.rsqrt %3976 : tensor<1x2xf32>
    %3978 = stablehlo.broadcast_in_dim %3977, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %3979 = stablehlo.multiply %3969, %3978 : tensor<1x2x4xf32>
    %3980 = stablehlo.convert %3979 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %3981 = stablehlo.convert %3980 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %3982 = stablehlo.broadcast_in_dim %arg23, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %3983 = stablehlo.multiply %3981, %3982 : tensor<1x2x4xf32>
    %3984 = stablehlo.convert %3983 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %3985 = stablehlo.convert %3984 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %3986 = stablehlo.reshape %3760 : (tensor<i32>) -> tensor<1xi32>
    %3987 = stablehlo.reshape %3986 : (tensor<1xi32>) -> tensor<1x1xi32>
    %3988 = "stablehlo.gather"(%9, %3987) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %3989 = "stablehlo.gather"(%10, %3987) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %3990 = stablehlo.broadcast_in_dim %3988, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %3991 = stablehlo.broadcast_in_dim %3989, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %3992 = stablehlo.slice %3985 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %3993 = stablehlo.slice %3985 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %3994 = stablehlo.negate %3993 : tensor<1x2x2xf32>
    %3995 = stablehlo.concatenate %3994, %3992, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %3996 = stablehlo.multiply %3985, %3990 : tensor<1x2x4xf32>
    %3997 = stablehlo.multiply %3995, %3991 : tensor<1x2x4xf32>
    %3998 = stablehlo.add %3996, %3997 : tensor<1x2x4xf32>
    %3999 = stablehlo.convert %3998 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %4000 = stablehlo.convert %3999 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %4001 = stablehlo.convert %3933 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4002 = stablehlo.convert %arg20 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %4003 = stablehlo.dot_general %4001, %4002, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %4004 = stablehlo.convert %4003 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %4005 = stablehlo.convert %4004 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %4006 = stablehlo.reshape %4005 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %4007 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %4008 = stablehlo.broadcast_in_dim %4007, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %4009 = stablehlo.multiply %4006, %4006 : tensor<1x1x4xf32>
    %4010 = stablehlo.reduce(%4009 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %4011 = stablehlo.divide %4010, %4008 : tensor<1x1xf32>
    %4012 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %4013 = stablehlo.add %4011, %4012 : tensor<1x1xf32>
    %4014 = stablehlo.rsqrt %4013 : tensor<1x1xf32>
    %4015 = stablehlo.broadcast_in_dim %4014, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %4016 = stablehlo.multiply %4006, %4015 : tensor<1x1x4xf32>
    %4017 = stablehlo.convert %4016 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %4018 = stablehlo.convert %4017 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %4019 = stablehlo.broadcast_in_dim %arg24, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %4020 = stablehlo.multiply %4018, %4019 : tensor<1x1x4xf32>
    %4021 = stablehlo.convert %4020 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %4022 = stablehlo.convert %4021 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %4023 = stablehlo.reshape %3963 : (tensor<1xi32>) -> tensor<1x1xi32>
    %4024 = "stablehlo.gather"(%9, %4023) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %4025 = "stablehlo.gather"(%10, %4023) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %4026 = stablehlo.broadcast_in_dim %4024, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %4027 = stablehlo.broadcast_in_dim %4025, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %4028 = stablehlo.slice %4022 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %4029 = stablehlo.slice %4022 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %4030 = stablehlo.negate %4029 : tensor<1x1x2xf32>
    %4031 = stablehlo.concatenate %4030, %4028, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %4032 = stablehlo.multiply %4022, %4026 : tensor<1x1x4xf32>
    %4033 = stablehlo.multiply %4031, %4027 : tensor<1x1x4xf32>
    %4034 = stablehlo.add %4032, %4033 : tensor<1x1x4xf32>
    %4035 = stablehlo.convert %4034 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %4036 = stablehlo.convert %4035 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %4037 = stablehlo.convert %3933 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4038 = stablehlo.convert %arg21 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %4039 = stablehlo.dot_general %4037, %4038, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %4040 = stablehlo.convert %4039 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %4041 = stablehlo.convert %4040 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %4042 = stablehlo.reshape %4041 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %4043 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %4044 = stablehlo.broadcast_in_dim %4043, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %4045 = stablehlo.multiply %4042, %4042 : tensor<1x1x4xf32>
    %4046 = stablehlo.reduce(%4045 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %4047 = stablehlo.divide %4046, %4044 : tensor<1x1xf32>
    %4048 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %4049 = stablehlo.add %4047, %4048 : tensor<1x1xf32>
    %4050 = stablehlo.rsqrt %4049 : tensor<1x1xf32>
    %4051 = stablehlo.broadcast_in_dim %4050, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %4052 = stablehlo.multiply %4042, %4051 : tensor<1x1x4xf32>
    %4053 = stablehlo.convert %4052 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %4054 = stablehlo.convert %4053 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %4055 = stablehlo.constant dense<0> : tensor<i32>
    %4056 = stablehlo.constant dense<0> : tensor<i32>
    %4057 = stablehlo.reshape %4036 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %4058 = stablehlo.dynamic_update_slice %3762, %4057, %4055, %3760, %4056, %4056 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %4059 = stablehlo.reshape %4054 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %4060 = stablehlo.dynamic_update_slice %3764, %4059, %4055, %3760, %4056, %4056 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %4061 = stablehlo.slice %4058 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %4062 = stablehlo.reshape %4061 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %4063 = stablehlo.slice %4060 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %4064 = stablehlo.reshape %4063 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %4065 = stablehlo.reshape %4000 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %4066 = stablehlo.dot_general %4065, %4062, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %4067 = stablehlo.iota dim = 0 : tensor<4xi32>
    %4068 = stablehlo.broadcast_in_dim %3760, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %4069 = stablehlo.compare LE, %4067, %4068, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %4070 = stablehlo.constant dense<1> : tensor<i32>
    %4071 = stablehlo.subtract %3760, %4070 : tensor<i32>
    %4072 = stablehlo.broadcast_in_dim %4071, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %4073 = stablehlo.compare GE, %4067, %4072, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %4074 = stablehlo.select %4069, %4073, %4069 : tensor<4xi1>, tensor<4xi1>
    %4075 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %4076 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %4077 = stablehlo.select %4074, %4075, %4076 : tensor<4xi1>, tensor<4xf32>
    %4078 = stablehlo.broadcast_in_dim %4077, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %4079 = stablehlo.add %4066, %4078 : tensor<1x1x2x4xf32>
    %4080 = stablehlo.reduce(%4079 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %4081 = stablehlo.broadcast_in_dim %4080, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %4082 = stablehlo.subtract %4079, %4081 : tensor<1x1x2x4xf32>
    %4083 = stablehlo.exponential %4082 : tensor<1x1x2x4xf32>
    %4084 = stablehlo.reduce(%4083 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %4085 = stablehlo.broadcast_in_dim %4084, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %4086 = stablehlo.divide %4083, %4085 : tensor<1x1x2x4xf32>
    %4087 = stablehlo.dot_general %4086, %4064, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %4088 = stablehlo.transpose %4087, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %4089 = stablehlo.reshape %4088 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %4090 = stablehlo.convert %4089 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4091 = stablehlo.convert %4090 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4092 = stablehlo.convert %4091 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4093 = stablehlo.convert %arg22 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %4094 = stablehlo.dot_general %4092, %4093, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %4095 = stablehlo.convert %4094 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4096 = stablehlo.convert %4095 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4097 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4098 = stablehlo.broadcast_in_dim %4097, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4099 = stablehlo.multiply %4096, %4096 : tensor<1x8xf32>
    %4100 = stablehlo.reduce(%4099 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4101 = stablehlo.divide %4100, %4098 : tensor<1xf32>
    %4102 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4103 = stablehlo.add %4101, %4102 : tensor<1xf32>
    %4104 = stablehlo.rsqrt %4103 : tensor<1xf32>
    %4105 = stablehlo.broadcast_in_dim %4104, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4106 = stablehlo.multiply %4096, %4105 : tensor<1x8xf32>
    %4107 = stablehlo.convert %4106 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4108 = stablehlo.convert %4107 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4109 = stablehlo.broadcast_in_dim %arg16, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4110 = stablehlo.multiply %4108, %4109 : tensor<1x8xf32>
    %4111 = stablehlo.convert %4110 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4112 = stablehlo.convert %4111 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4113 = stablehlo.add %3915, %4112 : tensor<1x8xf32>
    %4114 = stablehlo.convert %4113 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4115 = stablehlo.convert %4114 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4116 = stablehlo.add %4115, %3962 : tensor<1x8xf32>
    %4117 = stablehlo.convert %4116 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4118 = stablehlo.convert %4117 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4119 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %4120 = stablehlo.multiply %4118, %4119 : tensor<1x8xf32>
    %4121 = stablehlo.convert %4120 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4122 = stablehlo.convert %4121 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4123 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4124 = stablehlo.broadcast_in_dim %4123, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4125 = stablehlo.multiply %4122, %4122 : tensor<1x8xf32>
    %4126 = stablehlo.reduce(%4125 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4127 = stablehlo.divide %4126, %4124 : tensor<1xf32>
    %4128 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4129 = stablehlo.add %4127, %4128 : tensor<1xf32>
    %4130 = stablehlo.rsqrt %4129 : tensor<1xf32>
    %4131 = stablehlo.broadcast_in_dim %4130, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4132 = stablehlo.multiply %4122, %4131 : tensor<1x8xf32>
    %4133 = stablehlo.convert %4132 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4134 = stablehlo.convert %4133 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4135 = stablehlo.broadcast_in_dim %arg17, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4136 = stablehlo.multiply %4134, %4135 : tensor<1x8xf32>
    %4137 = stablehlo.convert %4136 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4138 = stablehlo.convert %4137 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4139 = stablehlo.convert %4138 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4140 = stablehlo.convert %arg25 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %4141 = stablehlo.dot_general %4139, %4140, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %4142 = stablehlo.convert %4141 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4143 = stablehlo.convert %4142 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4144 = stablehlo.convert %4138 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4145 = stablehlo.convert %arg26 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %4146 = stablehlo.dot_general %4144, %4145, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %4147 = stablehlo.convert %4146 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4148 = stablehlo.convert %4147 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4149 = stablehlo.constant dense<0x41400000> : tensor<f32>
    %4150 = stablehlo.broadcast_in_dim %4149, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4151 = stablehlo.reduce(%4143 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %4152 = stablehlo.divide %4151, %4150 : tensor<1xf32>
    %4153 = stablehlo.convert %4152 : (tensor<1xf32>) -> tensor<1xbf16>
    %4154 = stablehlo.convert %4153 : (tensor<1xbf16>) -> tensor<1xf32>
    %4155 = stablehlo.broadcast_in_dim %4154, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %4156 = stablehlo.subtract %4143, %4155 : tensor<1x12xf32>
    %4157 = stablehlo.convert %4156 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4158 = stablehlo.convert %4157 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4159 = stablehlo.multiply %4158, %4158 : tensor<1x12xf32>
    %4160 = stablehlo.convert %4159 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4161 = stablehlo.convert %4160 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4162 = stablehlo.reduce(%4161 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %4163 = stablehlo.divide %4162, %4150 : tensor<1xf32>
    %4164 = stablehlo.convert %4163 : (tensor<1xf32>) -> tensor<1xbf16>
    %4165 = stablehlo.convert %4164 : (tensor<1xbf16>) -> tensor<1xf32>
    %4166 = stablehlo.sqrt %4165 : tensor<1xf32>
    %4167 = stablehlo.convert %4166 : (tensor<1xf32>) -> tensor<1xbf16>
    %4168 = stablehlo.convert %4167 : (tensor<1xbf16>) -> tensor<1xf32>
    %4169 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %4170 = stablehlo.broadcast_in_dim %4169, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4171 = stablehlo.multiply %4168, %4170 : tensor<1xf32>
    %4172 = stablehlo.convert %4171 : (tensor<1xf32>) -> tensor<1xbf16>
    %4173 = stablehlo.convert %4172 : (tensor<1xbf16>) -> tensor<1xf32>
    %4174 = stablehlo.add %4154, %4173 : tensor<1xf32>
    %4175 = stablehlo.convert %4174 : (tensor<1xf32>) -> tensor<1xbf16>
    %4176 = stablehlo.convert %4175 : (tensor<1xbf16>) -> tensor<1xf32>
    %4177 = stablehlo.broadcast_in_dim %4176, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %4178 = stablehlo.subtract %4143, %4177 : tensor<1x12xf32>
    %4179 = stablehlo.convert %4178 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4180 = stablehlo.convert %4179 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4181 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %4182 = stablehlo.compare GT, %4180, %4181, FLOAT : (tensor<1x12xf32>, tensor<1x12xf32>) -> tensor<1x12xi1>
    %4183 = stablehlo.select %4182, %4180, %4181 : tensor<1x12xi1>, tensor<1x12xf32>
    %4184 = stablehlo.convert %4183 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4185 = stablehlo.convert %4184 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4186 = stablehlo.constant dense<0x3F4C0000> : tensor<f32>
    %4187 = stablehlo.broadcast_in_dim %4186, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %4188 = stablehlo.constant dense<0x3D370000> : tensor<f32>
    %4189 = stablehlo.broadcast_in_dim %4188, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %4190 = stablehlo.multiply %4185, %4185 : tensor<1x12xf32>
    %4191 = stablehlo.multiply %4190, %4185 : tensor<1x12xf32>
    %4192 = stablehlo.convert %4191 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4193 = stablehlo.convert %4192 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4194 = stablehlo.multiply %4189, %4193 : tensor<1x12xf32>
    %4195 = stablehlo.convert %4194 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4196 = stablehlo.convert %4195 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4197 = stablehlo.add %4185, %4196 : tensor<1x12xf32>
    %4198 = stablehlo.convert %4197 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4199 = stablehlo.convert %4198 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4200 = stablehlo.multiply %4187, %4199 : tensor<1x12xf32>
    %4201 = stablehlo.convert %4200 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4202 = stablehlo.convert %4201 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4203 = stablehlo.tanh %4202 : tensor<1x12xf32>
    %4204 = stablehlo.convert %4203 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4205 = stablehlo.convert %4204 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4206 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %4207 = stablehlo.broadcast_in_dim %4206, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %4208 = stablehlo.multiply %4207, %4185 : tensor<1x12xf32>
    %4209 = stablehlo.convert %4208 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4210 = stablehlo.convert %4209 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4211 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %4212 = stablehlo.add %4211, %4205 : tensor<1x12xf32>
    %4213 = stablehlo.convert %4212 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4214 = stablehlo.convert %4213 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4215 = stablehlo.multiply %4210, %4214 : tensor<1x12xf32>
    %4216 = stablehlo.convert %4215 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4217 = stablehlo.convert %4216 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4218 = stablehlo.multiply %4217, %4148 : tensor<1x12xf32>
    %4219 = stablehlo.convert %4218 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4220 = stablehlo.convert %4219 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4221 = stablehlo.convert %4220 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4222 = stablehlo.convert %arg27 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %4223 = stablehlo.dot_general %4221, %4222, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %4224 = stablehlo.convert %4223 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4225 = stablehlo.convert %4224 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4226 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4227 = stablehlo.broadcast_in_dim %4226, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4228 = stablehlo.multiply %4225, %4225 : tensor<1x8xf32>
    %4229 = stablehlo.reduce(%4228 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4230 = stablehlo.divide %4229, %4227 : tensor<1xf32>
    %4231 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4232 = stablehlo.add %4230, %4231 : tensor<1xf32>
    %4233 = stablehlo.rsqrt %4232 : tensor<1xf32>
    %4234 = stablehlo.broadcast_in_dim %4233, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4235 = stablehlo.multiply %4225, %4234 : tensor<1x8xf32>
    %4236 = stablehlo.convert %4235 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4237 = stablehlo.convert %4236 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4238 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4239 = stablehlo.multiply %4237, %4238 : tensor<1x8xf32>
    %4240 = stablehlo.convert %4239 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4241 = stablehlo.convert %4240 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4242 = stablehlo.add %4122, %4241 : tensor<1x8xf32>
    %4243 = stablehlo.convert %4242 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4244 = stablehlo.convert %4243 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4245 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4246 = stablehlo.broadcast_in_dim %4245, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4247 = stablehlo.multiply %4244, %4244 : tensor<1x8xf32>
    %4248 = stablehlo.reduce(%4247 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4249 = stablehlo.divide %4248, %4246 : tensor<1xf32>
    %4250 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4251 = stablehlo.add %4249, %4250 : tensor<1xf32>
    %4252 = stablehlo.rsqrt %4251 : tensor<1xf32>
    %4253 = stablehlo.broadcast_in_dim %4252, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4254 = stablehlo.multiply %4244, %4253 : tensor<1x8xf32>
    %4255 = stablehlo.convert %4254 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4256 = stablehlo.convert %4255 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4257 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4258 = stablehlo.multiply %4256, %4257 : tensor<1x8xf32>
    %4259 = stablehlo.convert %4258 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4260 = stablehlo.convert %4259 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4261 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %4262 = stablehlo.divide %4260, %4261 : tensor<1x8xf32>
    %4263 = stablehlo.convert %4262 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4264 = stablehlo.convert %4263 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4265 = stablehlo.convert %4264 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4266 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %4267 = stablehlo.dot_general %4265, %4266, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %4268 = stablehlo.convert %4267 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4269 = stablehlo.convert %4268 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4270 = stablehlo.tanh %4269 : tensor<1x2xf32>
    %4271 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %4272 = stablehlo.broadcast_in_dim %4271, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %4273 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %4274 = stablehlo.broadcast_in_dim %4273, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %4275 = stablehlo.compare GT, %arg8, %4272, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %4276 = stablehlo.select %4275, %4272, %arg8 : tensor<2x2xi1>, tensor<2x2xf32>
    %4277 = stablehlo.compare LT, %4276, %4274, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %4278 = stablehlo.select %4277, %4274, %4276 : tensor<2x2xi1>, tensor<2x2xf32>
    %4279 = stablehlo.dot_general %4270, %4278, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %4280 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4281 = stablehlo.add %4279, %4280 : tensor<1x2xf32>
    %4282 = stablehlo.subtract %4244, %3915 : tensor<1x8xf32>
    %4283 = stablehlo.convert %4282 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4284 = stablehlo.convert %4283 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4285 = stablehlo.slice %4281 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %4286 = stablehlo.broadcast_in_dim %4285, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %4287 = stablehlo.multiply %4284, %4286 : tensor<1x8xf32>
    %4288 = stablehlo.convert %4287 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4289 = stablehlo.convert %4288 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4290 = stablehlo.add %3915, %4289 : tensor<1x8xf32>
    %4291 = stablehlo.convert %4290 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4292 = stablehlo.convert %4291 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4293 = stablehlo.slice %4281 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %4294 = stablehlo.broadcast_in_dim %4293, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %4295 = stablehlo.multiply %4284, %4294 : tensor<1x8xf32>
    %4296 = stablehlo.convert %4295 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4297 = stablehlo.convert %4296 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4298 = stablehlo.add %3917, %4297 : tensor<1x8xf32>
    %4299 = stablehlo.convert %4298 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4300 = stablehlo.convert %4299 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4301 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4302 = stablehlo.multiply %4292, %4301 : tensor<1x8xf32>
    %4303 = stablehlo.convert %4302 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4304 = stablehlo.convert %4303 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4305 = stablehlo.slice %3822 [0:1, 0:1, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %4306 = stablehlo.reshape %4305 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %4307 = stablehlo.convert %4304 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4308 = stablehlo.convert %arg28 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %4309 = stablehlo.dot_general %4307, %4308, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %4310 = stablehlo.convert %4309 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4311 = stablehlo.convert %4310 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4312 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %4313 = stablehlo.broadcast_in_dim %4312, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4314 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %4315 = stablehlo.broadcast_in_dim %4314, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4316 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %4317 = stablehlo.broadcast_in_dim %4316, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4318 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %4319 = stablehlo.broadcast_in_dim %4318, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4320 = stablehlo.multiply %4311, %4311 : tensor<1x2xf32>
    %4321 = stablehlo.multiply %4320, %4311 : tensor<1x2xf32>
    %4322 = stablehlo.multiply %4315, %4321 : tensor<1x2xf32>
    %4323 = stablehlo.add %4311, %4322 : tensor<1x2xf32>
    %4324 = stablehlo.multiply %4313, %4323 : tensor<1x2xf32>
    %4325 = stablehlo.tanh %4324 : tensor<1x2xf32>
    %4326 = stablehlo.multiply %4317, %4311 : tensor<1x2xf32>
    %4327 = stablehlo.add %4319, %4325 : tensor<1x2xf32>
    %4328 = stablehlo.multiply %4326, %4327 : tensor<1x2xf32>
    %4329 = stablehlo.multiply %4328, %4306 : tensor<1x2xf32>
    %4330 = stablehlo.convert %4329 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4331 = stablehlo.convert %4330 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4332 = stablehlo.convert %4331 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4333 = stablehlo.convert %arg29 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %4334 = stablehlo.dot_general %4332, %4333, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %4335 = stablehlo.convert %4334 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4336 = stablehlo.convert %4335 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4337 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4338 = stablehlo.broadcast_in_dim %4337, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4339 = stablehlo.multiply %4336, %4336 : tensor<1x8xf32>
    %4340 = stablehlo.reduce(%4339 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4341 = stablehlo.divide %4340, %4338 : tensor<1xf32>
    %4342 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4343 = stablehlo.add %4341, %4342 : tensor<1xf32>
    %4344 = stablehlo.rsqrt %4343 : tensor<1xf32>
    %4345 = stablehlo.broadcast_in_dim %4344, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4346 = stablehlo.multiply %4336, %4345 : tensor<1x8xf32>
    %4347 = stablehlo.convert %4346 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4348 = stablehlo.convert %4347 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4349 = stablehlo.broadcast_in_dim %arg30, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4350 = stablehlo.multiply %4348, %4349 : tensor<1x8xf32>
    %4351 = stablehlo.convert %4350 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4352 = stablehlo.convert %4351 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4353 = stablehlo.add %4300, %4352 : tensor<1x8xf32>
    %4354 = stablehlo.convert %4353 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4355 = stablehlo.convert %4354 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4356 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4357 = stablehlo.broadcast_in_dim %4356, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4358 = stablehlo.multiply %4292, %4292 : tensor<1x8xf32>
    %4359 = stablehlo.reduce(%4358 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4360 = stablehlo.divide %4359, %4357 : tensor<1xf32>
    %4361 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4362 = stablehlo.add %4360, %4361 : tensor<1xf32>
    %4363 = stablehlo.rsqrt %4362 : tensor<1xf32>
    %4364 = stablehlo.broadcast_in_dim %4363, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4365 = stablehlo.multiply %4292, %4364 : tensor<1x8xf32>
    %4366 = stablehlo.convert %4365 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4367 = stablehlo.convert %4366 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4368 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4369 = stablehlo.multiply %4367, %4368 : tensor<1x8xf32>
    %4370 = stablehlo.convert %4369 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4371 = stablehlo.convert %4370 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4372 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %4373 = stablehlo.divide %4371, %4372 : tensor<1x8xf32>
    %4374 = stablehlo.convert %4373 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4375 = stablehlo.convert %4374 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4376 = stablehlo.convert %4375 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4377 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %4378 = stablehlo.dot_general %4376, %4377, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %4379 = stablehlo.convert %4378 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4380 = stablehlo.convert %4379 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4381 = stablehlo.tanh %4380 : tensor<1x2xf32>
    %4382 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %4383 = stablehlo.broadcast_in_dim %4382, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %4384 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %4385 = stablehlo.broadcast_in_dim %4384, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %4386 = stablehlo.compare GT, %arg35, %4383, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %4387 = stablehlo.select %4386, %4383, %arg35 : tensor<4x2xi1>, tensor<4x2xf32>
    %4388 = stablehlo.compare LT, %4387, %4385, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %4389 = stablehlo.select %4388, %4385, %4387 : tensor<4x2xi1>, tensor<4x2xf32>
    %4390 = stablehlo.dot_general %4381, %4389, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %4391 = stablehlo.reshape %4390 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %4392 = stablehlo.transpose %4391, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %4393 = stablehlo.reshape %4292 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %4394 = stablehlo.reshape %4355 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %4395 = stablehlo.concatenate %4393, %4394, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %4396 = stablehlo.transpose %4395, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %4397 = stablehlo.dot_general %4396, %4392, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %4398 = stablehlo.transpose %4397, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %4399 = stablehlo.add %4395, %4398 : tensor<2x1x8xf32>
    %4400 = stablehlo.convert %4399 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %4401 = stablehlo.convert %4400 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %4402 = stablehlo.slice %4401 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %4403 = stablehlo.reshape %4402 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %4404 = stablehlo.slice %4401 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %4405 = stablehlo.reshape %4404 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %4406 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4407 = stablehlo.broadcast_in_dim %4406, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4408 = stablehlo.multiply %4403, %4403 : tensor<1x8xf32>
    %4409 = stablehlo.reduce(%4408 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4410 = stablehlo.divide %4409, %4407 : tensor<1xf32>
    %4411 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4412 = stablehlo.add %4410, %4411 : tensor<1xf32>
    %4413 = stablehlo.rsqrt %4412 : tensor<1xf32>
    %4414 = stablehlo.broadcast_in_dim %4413, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4415 = stablehlo.multiply %4403, %4414 : tensor<1x8xf32>
    %4416 = stablehlo.convert %4415 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4417 = stablehlo.convert %4416 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4418 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4419 = stablehlo.multiply %4417, %4418 : tensor<1x8xf32>
    %4420 = stablehlo.convert %4419 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4421 = stablehlo.convert %4420 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4422 = stablehlo.convert %4421 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4423 = stablehlo.convert %arg36 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %4424 = stablehlo.dot_general %4422, %4423, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %4425 = stablehlo.convert %4424 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4426 = stablehlo.convert %4425 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4427 = stablehlo.convert %4426 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4428 = stablehlo.convert %arg37 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %4429 = stablehlo.dot_general %4427, %4428, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %4430 = stablehlo.convert %4429 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4431 = stablehlo.convert %4430 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4432 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4433 = stablehlo.broadcast_in_dim %4432, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4434 = stablehlo.multiply %4431, %4431 : tensor<1x8xf32>
    %4435 = stablehlo.reduce(%4434 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4436 = stablehlo.divide %4435, %4433 : tensor<1xf32>
    %4437 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4438 = stablehlo.add %4436, %4437 : tensor<1xf32>
    %4439 = stablehlo.rsqrt %4438 : tensor<1xf32>
    %4440 = stablehlo.broadcast_in_dim %4439, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4441 = stablehlo.multiply %4431, %4440 : tensor<1x8xf32>
    %4442 = stablehlo.convert %4441 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4443 = stablehlo.convert %4442 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4444 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4445 = stablehlo.multiply %4443, %4444 : tensor<1x8xf32>
    %4446 = stablehlo.convert %4445 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4447 = stablehlo.convert %4446 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4448 = stablehlo.add %4421, %4447 : tensor<1x8xf32>
    %4449 = stablehlo.convert %4448 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4450 = stablehlo.convert %4449 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4451 = stablehlo.reshape %3760 : (tensor<i32>) -> tensor<1xi32>
    %4452 = stablehlo.convert %4421 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4453 = stablehlo.convert %arg43 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %4454 = stablehlo.dot_general %4452, %4453, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %4455 = stablehlo.convert %4454 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4456 = stablehlo.convert %4455 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4457 = stablehlo.reshape %4456 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %4458 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %4459 = stablehlo.broadcast_in_dim %4458, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4460 = stablehlo.multiply %4457, %4457 : tensor<1x2x4xf32>
    %4461 = stablehlo.reduce(%4460 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %4462 = stablehlo.divide %4461, %4459 : tensor<1x2xf32>
    %4463 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4464 = stablehlo.add %4462, %4463 : tensor<1x2xf32>
    %4465 = stablehlo.rsqrt %4464 : tensor<1x2xf32>
    %4466 = stablehlo.broadcast_in_dim %4465, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %4467 = stablehlo.multiply %4457, %4466 : tensor<1x2x4xf32>
    %4468 = stablehlo.convert %4467 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %4469 = stablehlo.convert %4468 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %4470 = stablehlo.broadcast_in_dim %arg47, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %4471 = stablehlo.multiply %4469, %4470 : tensor<1x2x4xf32>
    %4472 = stablehlo.convert %4471 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %4473 = stablehlo.convert %4472 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %4474 = stablehlo.reshape %3760 : (tensor<i32>) -> tensor<1xi32>
    %4475 = stablehlo.reshape %4474 : (tensor<1xi32>) -> tensor<1x1xi32>
    %4476 = "stablehlo.gather"(%7, %4475) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %4477 = "stablehlo.gather"(%8, %4475) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %4478 = stablehlo.broadcast_in_dim %4476, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %4479 = stablehlo.broadcast_in_dim %4477, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %4480 = stablehlo.slice %4473 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %4481 = stablehlo.slice %4473 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %4482 = stablehlo.negate %4481 : tensor<1x2x2xf32>
    %4483 = stablehlo.concatenate %4482, %4480, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %4484 = stablehlo.multiply %4473, %4478 : tensor<1x2x4xf32>
    %4485 = stablehlo.multiply %4483, %4479 : tensor<1x2x4xf32>
    %4486 = stablehlo.add %4484, %4485 : tensor<1x2x4xf32>
    %4487 = stablehlo.convert %4486 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %4488 = stablehlo.convert %4487 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %4489 = stablehlo.convert %4421 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4490 = stablehlo.convert %arg44 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %4491 = stablehlo.dot_general %4489, %4490, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %4492 = stablehlo.convert %4491 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %4493 = stablehlo.convert %4492 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %4494 = stablehlo.reshape %4493 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %4495 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %4496 = stablehlo.broadcast_in_dim %4495, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %4497 = stablehlo.multiply %4494, %4494 : tensor<1x1x4xf32>
    %4498 = stablehlo.reduce(%4497 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %4499 = stablehlo.divide %4498, %4496 : tensor<1x1xf32>
    %4500 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %4501 = stablehlo.add %4499, %4500 : tensor<1x1xf32>
    %4502 = stablehlo.rsqrt %4501 : tensor<1x1xf32>
    %4503 = stablehlo.broadcast_in_dim %4502, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %4504 = stablehlo.multiply %4494, %4503 : tensor<1x1x4xf32>
    %4505 = stablehlo.convert %4504 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %4506 = stablehlo.convert %4505 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %4507 = stablehlo.broadcast_in_dim %arg48, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %4508 = stablehlo.multiply %4506, %4507 : tensor<1x1x4xf32>
    %4509 = stablehlo.convert %4508 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %4510 = stablehlo.convert %4509 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %4511 = stablehlo.reshape %4451 : (tensor<1xi32>) -> tensor<1x1xi32>
    %4512 = "stablehlo.gather"(%7, %4511) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %4513 = "stablehlo.gather"(%8, %4511) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %4514 = stablehlo.broadcast_in_dim %4512, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %4515 = stablehlo.broadcast_in_dim %4513, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %4516 = stablehlo.slice %4510 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %4517 = stablehlo.slice %4510 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %4518 = stablehlo.negate %4517 : tensor<1x1x2xf32>
    %4519 = stablehlo.concatenate %4518, %4516, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %4520 = stablehlo.multiply %4510, %4514 : tensor<1x1x4xf32>
    %4521 = stablehlo.multiply %4519, %4515 : tensor<1x1x4xf32>
    %4522 = stablehlo.add %4520, %4521 : tensor<1x1x4xf32>
    %4523 = stablehlo.convert %4522 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %4524 = stablehlo.convert %4523 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %4525 = stablehlo.convert %4421 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4526 = stablehlo.convert %arg45 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %4527 = stablehlo.dot_general %4525, %4526, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %4528 = stablehlo.convert %4527 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %4529 = stablehlo.convert %4528 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %4530 = stablehlo.reshape %4529 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %4531 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %4532 = stablehlo.broadcast_in_dim %4531, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %4533 = stablehlo.multiply %4530, %4530 : tensor<1x1x4xf32>
    %4534 = stablehlo.reduce(%4533 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %4535 = stablehlo.divide %4534, %4532 : tensor<1x1xf32>
    %4536 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %4537 = stablehlo.add %4535, %4536 : tensor<1x1xf32>
    %4538 = stablehlo.rsqrt %4537 : tensor<1x1xf32>
    %4539 = stablehlo.broadcast_in_dim %4538, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %4540 = stablehlo.multiply %4530, %4539 : tensor<1x1x4xf32>
    %4541 = stablehlo.convert %4540 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %4542 = stablehlo.convert %4541 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %4543 = stablehlo.constant dense<1> : tensor<i32>
    %4544 = stablehlo.constant dense<0> : tensor<i32>
    %4545 = stablehlo.reshape %4524 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %4546 = stablehlo.dynamic_update_slice %4058, %4545, %4543, %3760, %4544, %4544 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %4547 = stablehlo.reshape %4542 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %4548 = stablehlo.dynamic_update_slice %4060, %4547, %4543, %3760, %4544, %4544 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %4549 = stablehlo.slice %4546 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %4550 = stablehlo.reshape %4549 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %4551 = stablehlo.slice %4548 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %4552 = stablehlo.reshape %4551 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %4553 = stablehlo.reshape %4488 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %4554 = stablehlo.dot_general %4553, %4550, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %4555 = stablehlo.iota dim = 0 : tensor<4xi32>
    %4556 = stablehlo.broadcast_in_dim %3760, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %4557 = stablehlo.compare LE, %4555, %4556, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %4558 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %4559 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %4560 = stablehlo.select %4557, %4558, %4559 : tensor<4xi1>, tensor<4xf32>
    %4561 = stablehlo.broadcast_in_dim %4560, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %4562 = stablehlo.add %4554, %4561 : tensor<1x1x2x4xf32>
    %4563 = stablehlo.reduce(%4562 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %4564 = stablehlo.broadcast_in_dim %4563, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %4565 = stablehlo.subtract %4562, %4564 : tensor<1x1x2x4xf32>
    %4566 = stablehlo.exponential %4565 : tensor<1x1x2x4xf32>
    %4567 = stablehlo.reduce(%4566 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %4568 = stablehlo.broadcast_in_dim %4567, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %4569 = stablehlo.divide %4566, %4568 : tensor<1x1x2x4xf32>
    %4570 = stablehlo.dot_general %4569, %4552, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %4571 = stablehlo.transpose %4570, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %4572 = stablehlo.reshape %4571 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %4573 = stablehlo.convert %4572 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4574 = stablehlo.convert %4573 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4575 = stablehlo.convert %4574 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4576 = stablehlo.convert %arg46 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %4577 = stablehlo.dot_general %4575, %4576, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %4578 = stablehlo.convert %4577 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4579 = stablehlo.convert %4578 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4580 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4581 = stablehlo.broadcast_in_dim %4580, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4582 = stablehlo.multiply %4579, %4579 : tensor<1x8xf32>
    %4583 = stablehlo.reduce(%4582 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4584 = stablehlo.divide %4583, %4581 : tensor<1xf32>
    %4585 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4586 = stablehlo.add %4584, %4585 : tensor<1xf32>
    %4587 = stablehlo.rsqrt %4586 : tensor<1xf32>
    %4588 = stablehlo.broadcast_in_dim %4587, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4589 = stablehlo.multiply %4579, %4588 : tensor<1x8xf32>
    %4590 = stablehlo.convert %4589 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4591 = stablehlo.convert %4590 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4592 = stablehlo.broadcast_in_dim %arg40, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4593 = stablehlo.multiply %4591, %4592 : tensor<1x8xf32>
    %4594 = stablehlo.convert %4593 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4595 = stablehlo.convert %4594 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4596 = stablehlo.add %4403, %4595 : tensor<1x8xf32>
    %4597 = stablehlo.convert %4596 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4598 = stablehlo.convert %4597 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4599 = stablehlo.add %4598, %4450 : tensor<1x8xf32>
    %4600 = stablehlo.convert %4599 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4601 = stablehlo.convert %4600 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4602 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %4603 = stablehlo.multiply %4601, %4602 : tensor<1x8xf32>
    %4604 = stablehlo.convert %4603 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4605 = stablehlo.convert %4604 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4606 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4607 = stablehlo.broadcast_in_dim %4606, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4608 = stablehlo.multiply %4605, %4605 : tensor<1x8xf32>
    %4609 = stablehlo.reduce(%4608 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4610 = stablehlo.divide %4609, %4607 : tensor<1xf32>
    %4611 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4612 = stablehlo.add %4610, %4611 : tensor<1xf32>
    %4613 = stablehlo.rsqrt %4612 : tensor<1xf32>
    %4614 = stablehlo.broadcast_in_dim %4613, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4615 = stablehlo.multiply %4605, %4614 : tensor<1x8xf32>
    %4616 = stablehlo.convert %4615 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4617 = stablehlo.convert %4616 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4618 = stablehlo.broadcast_in_dim %arg41, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4619 = stablehlo.multiply %4617, %4618 : tensor<1x8xf32>
    %4620 = stablehlo.convert %4619 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4621 = stablehlo.convert %4620 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4622 = stablehlo.convert %4621 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4623 = stablehlo.convert %arg49 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %4624 = stablehlo.dot_general %4622, %4623, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %4625 = stablehlo.convert %4624 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4626 = stablehlo.convert %4625 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4627 = stablehlo.convert %4621 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4628 = stablehlo.convert %arg50 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %4629 = stablehlo.dot_general %4627, %4628, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %4630 = stablehlo.convert %4629 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4631 = stablehlo.convert %4630 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4632 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %4633 = stablehlo.broadcast_in_dim %4632, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %4634 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %4635 = stablehlo.broadcast_in_dim %4634, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %4636 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %4637 = stablehlo.broadcast_in_dim %4636, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %4638 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %4639 = stablehlo.broadcast_in_dim %4638, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %4640 = stablehlo.multiply %4626, %4626 : tensor<1x12xf32>
    %4641 = stablehlo.multiply %4640, %4626 : tensor<1x12xf32>
    %4642 = stablehlo.multiply %4635, %4641 : tensor<1x12xf32>
    %4643 = stablehlo.add %4626, %4642 : tensor<1x12xf32>
    %4644 = stablehlo.multiply %4633, %4643 : tensor<1x12xf32>
    %4645 = stablehlo.tanh %4644 : tensor<1x12xf32>
    %4646 = stablehlo.multiply %4637, %4626 : tensor<1x12xf32>
    %4647 = stablehlo.add %4639, %4645 : tensor<1x12xf32>
    %4648 = stablehlo.multiply %4646, %4647 : tensor<1x12xf32>
    %4649 = stablehlo.multiply %4648, %4631 : tensor<1x12xf32>
    %4650 = stablehlo.convert %4649 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4651 = stablehlo.convert %4650 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %4652 = stablehlo.convert %4651 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %4653 = stablehlo.convert %arg51 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %4654 = stablehlo.dot_general %4652, %4653, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %4655 = stablehlo.convert %4654 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4656 = stablehlo.convert %4655 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4657 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4658 = stablehlo.broadcast_in_dim %4657, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4659 = stablehlo.multiply %4656, %4656 : tensor<1x8xf32>
    %4660 = stablehlo.reduce(%4659 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4661 = stablehlo.divide %4660, %4658 : tensor<1xf32>
    %4662 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4663 = stablehlo.add %4661, %4662 : tensor<1xf32>
    %4664 = stablehlo.rsqrt %4663 : tensor<1xf32>
    %4665 = stablehlo.broadcast_in_dim %4664, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4666 = stablehlo.multiply %4656, %4665 : tensor<1x8xf32>
    %4667 = stablehlo.convert %4666 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4668 = stablehlo.convert %4667 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4669 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4670 = stablehlo.multiply %4668, %4669 : tensor<1x8xf32>
    %4671 = stablehlo.convert %4670 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4672 = stablehlo.convert %4671 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4673 = stablehlo.add %4605, %4672 : tensor<1x8xf32>
    %4674 = stablehlo.convert %4673 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4675 = stablehlo.convert %4674 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4676 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4677 = stablehlo.broadcast_in_dim %4676, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4678 = stablehlo.multiply %4675, %4675 : tensor<1x8xf32>
    %4679 = stablehlo.reduce(%4678 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4680 = stablehlo.divide %4679, %4677 : tensor<1xf32>
    %4681 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4682 = stablehlo.add %4680, %4681 : tensor<1xf32>
    %4683 = stablehlo.rsqrt %4682 : tensor<1xf32>
    %4684 = stablehlo.broadcast_in_dim %4683, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4685 = stablehlo.multiply %4675, %4684 : tensor<1x8xf32>
    %4686 = stablehlo.convert %4685 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4687 = stablehlo.convert %4686 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4688 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4689 = stablehlo.multiply %4687, %4688 : tensor<1x8xf32>
    %4690 = stablehlo.convert %4689 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4691 = stablehlo.convert %4690 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4692 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %4693 = stablehlo.divide %4691, %4692 : tensor<1x8xf32>
    %4694 = stablehlo.convert %4693 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4695 = stablehlo.convert %4694 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4696 = stablehlo.convert %4695 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4697 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %4698 = stablehlo.dot_general %4696, %4697, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %4699 = stablehlo.convert %4698 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4700 = stablehlo.convert %4699 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4701 = stablehlo.tanh %4700 : tensor<1x2xf32>
    %4702 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %4703 = stablehlo.broadcast_in_dim %4702, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %4704 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %4705 = stablehlo.broadcast_in_dim %4704, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %4706 = stablehlo.compare GT, %arg32, %4703, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %4707 = stablehlo.select %4706, %4703, %arg32 : tensor<2x2xi1>, tensor<2x2xf32>
    %4708 = stablehlo.compare LT, %4707, %4705, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %4709 = stablehlo.select %4708, %4705, %4707 : tensor<2x2xi1>, tensor<2x2xf32>
    %4710 = stablehlo.dot_general %4701, %4709, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %4711 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4712 = stablehlo.add %4710, %4711 : tensor<1x2xf32>
    %4713 = stablehlo.subtract %4675, %4403 : tensor<1x8xf32>
    %4714 = stablehlo.convert %4713 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4715 = stablehlo.convert %4714 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4716 = stablehlo.slice %4712 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %4717 = stablehlo.broadcast_in_dim %4716, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %4718 = stablehlo.multiply %4715, %4717 : tensor<1x8xf32>
    %4719 = stablehlo.convert %4718 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4720 = stablehlo.convert %4719 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4721 = stablehlo.add %4403, %4720 : tensor<1x8xf32>
    %4722 = stablehlo.convert %4721 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4723 = stablehlo.convert %4722 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4724 = stablehlo.slice %4712 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %4725 = stablehlo.broadcast_in_dim %4724, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %4726 = stablehlo.multiply %4715, %4725 : tensor<1x8xf32>
    %4727 = stablehlo.convert %4726 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4728 = stablehlo.convert %4727 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4729 = stablehlo.add %4405, %4728 : tensor<1x8xf32>
    %4730 = stablehlo.convert %4729 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4731 = stablehlo.convert %4730 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4732 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4733 = stablehlo.multiply %4723, %4732 : tensor<1x8xf32>
    %4734 = stablehlo.convert %4733 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4735 = stablehlo.convert %4734 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4736 = stablehlo.slice %3822 [0:1, 1:2, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %4737 = stablehlo.reshape %4736 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %4738 = stablehlo.convert %4735 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4739 = stablehlo.convert %arg52 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %4740 = stablehlo.dot_general %4738, %4739, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %4741 = stablehlo.convert %4740 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4742 = stablehlo.convert %4741 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4743 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %4744 = stablehlo.broadcast_in_dim %4743, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4745 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %4746 = stablehlo.broadcast_in_dim %4745, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4747 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %4748 = stablehlo.broadcast_in_dim %4747, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4749 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %4750 = stablehlo.broadcast_in_dim %4749, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4751 = stablehlo.multiply %4742, %4742 : tensor<1x2xf32>
    %4752 = stablehlo.multiply %4751, %4742 : tensor<1x2xf32>
    %4753 = stablehlo.multiply %4746, %4752 : tensor<1x2xf32>
    %4754 = stablehlo.add %4742, %4753 : tensor<1x2xf32>
    %4755 = stablehlo.multiply %4744, %4754 : tensor<1x2xf32>
    %4756 = stablehlo.tanh %4755 : tensor<1x2xf32>
    %4757 = stablehlo.multiply %4748, %4742 : tensor<1x2xf32>
    %4758 = stablehlo.add %4750, %4756 : tensor<1x2xf32>
    %4759 = stablehlo.multiply %4757, %4758 : tensor<1x2xf32>
    %4760 = stablehlo.multiply %4759, %4737 : tensor<1x2xf32>
    %4761 = stablehlo.convert %4760 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4762 = stablehlo.convert %4761 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4763 = stablehlo.convert %4762 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4764 = stablehlo.convert %arg53 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %4765 = stablehlo.dot_general %4763, %4764, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %4766 = stablehlo.convert %4765 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4767 = stablehlo.convert %4766 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4768 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4769 = stablehlo.broadcast_in_dim %4768, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4770 = stablehlo.multiply %4767, %4767 : tensor<1x8xf32>
    %4771 = stablehlo.reduce(%4770 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4772 = stablehlo.divide %4771, %4769 : tensor<1xf32>
    %4773 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4774 = stablehlo.add %4772, %4773 : tensor<1xf32>
    %4775 = stablehlo.rsqrt %4774 : tensor<1xf32>
    %4776 = stablehlo.broadcast_in_dim %4775, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4777 = stablehlo.multiply %4767, %4776 : tensor<1x8xf32>
    %4778 = stablehlo.convert %4777 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4779 = stablehlo.convert %4778 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4780 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4781 = stablehlo.multiply %4779, %4780 : tensor<1x8xf32>
    %4782 = stablehlo.convert %4781 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4783 = stablehlo.convert %4782 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4784 = stablehlo.add %4731, %4783 : tensor<1x8xf32>
    %4785 = stablehlo.convert %4784 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4786 = stablehlo.convert %4785 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4787 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4788 = stablehlo.broadcast_in_dim %4787, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4789 = stablehlo.multiply %4723, %4723 : tensor<1x8xf32>
    %4790 = stablehlo.reduce(%4789 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4791 = stablehlo.divide %4790, %4788 : tensor<1xf32>
    %4792 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4793 = stablehlo.add %4791, %4792 : tensor<1xf32>
    %4794 = stablehlo.rsqrt %4793 : tensor<1xf32>
    %4795 = stablehlo.broadcast_in_dim %4794, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4796 = stablehlo.multiply %4723, %4795 : tensor<1x8xf32>
    %4797 = stablehlo.convert %4796 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4798 = stablehlo.convert %4797 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4799 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4800 = stablehlo.multiply %4798, %4799 : tensor<1x8xf32>
    %4801 = stablehlo.convert %4800 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4802 = stablehlo.convert %4801 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4803 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %4804 = stablehlo.divide %4802, %4803 : tensor<1x8xf32>
    %4805 = stablehlo.convert %4804 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4806 = stablehlo.convert %4805 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4807 = stablehlo.convert %4806 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4808 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %4809 = stablehlo.dot_general %4807, %4808, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %4810 = stablehlo.convert %4809 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4811 = stablehlo.convert %4810 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4812 = stablehlo.tanh %4811 : tensor<1x2xf32>
    %4813 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %4814 = stablehlo.broadcast_in_dim %4813, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %4815 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %4816 = stablehlo.broadcast_in_dim %4815, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %4817 = stablehlo.compare GT, %arg59, %4814, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %4818 = stablehlo.select %4817, %4814, %arg59 : tensor<4x2xi1>, tensor<4x2xf32>
    %4819 = stablehlo.compare LT, %4818, %4816, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %4820 = stablehlo.select %4819, %4816, %4818 : tensor<4x2xi1>, tensor<4x2xf32>
    %4821 = stablehlo.dot_general %4812, %4820, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %4822 = stablehlo.reshape %4821 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %4823 = stablehlo.transpose %4822, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %4824 = stablehlo.reshape %4723 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %4825 = stablehlo.reshape %4786 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %4826 = stablehlo.concatenate %4824, %4825, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %4827 = stablehlo.transpose %4826, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %4828 = stablehlo.dot_general %4827, %4823, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %4829 = stablehlo.transpose %4828, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %4830 = stablehlo.add %4826, %4829 : tensor<2x1x8xf32>
    %4831 = stablehlo.convert %4830 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %4832 = stablehlo.convert %4831 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %4833 = stablehlo.slice %4832 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %4834 = stablehlo.reshape %4833 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %4835 = stablehlo.slice %4832 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %4836 = stablehlo.reshape %4835 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %4837 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4838 = stablehlo.broadcast_in_dim %4837, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4839 = stablehlo.multiply %4834, %4834 : tensor<1x8xf32>
    %4840 = stablehlo.reduce(%4839 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4841 = stablehlo.divide %4840, %4838 : tensor<1xf32>
    %4842 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4843 = stablehlo.add %4841, %4842 : tensor<1xf32>
    %4844 = stablehlo.rsqrt %4843 : tensor<1xf32>
    %4845 = stablehlo.broadcast_in_dim %4844, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4846 = stablehlo.multiply %4834, %4845 : tensor<1x8xf32>
    %4847 = stablehlo.convert %4846 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4848 = stablehlo.convert %4847 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4849 = stablehlo.broadcast_in_dim %arg63, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4850 = stablehlo.multiply %4848, %4849 : tensor<1x8xf32>
    %4851 = stablehlo.convert %4850 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4852 = stablehlo.convert %4851 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4853 = stablehlo.convert %4852 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4854 = stablehlo.convert %arg60 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %4855 = stablehlo.dot_general %4853, %4854, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %4856 = stablehlo.convert %4855 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4857 = stablehlo.convert %4856 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %4858 = stablehlo.convert %4857 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %4859 = stablehlo.convert %arg61 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %4860 = stablehlo.dot_general %4858, %4859, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %4861 = stablehlo.convert %4860 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4862 = stablehlo.convert %4861 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4863 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4864 = stablehlo.broadcast_in_dim %4863, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4865 = stablehlo.multiply %4862, %4862 : tensor<1x8xf32>
    %4866 = stablehlo.reduce(%4865 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4867 = stablehlo.divide %4866, %4864 : tensor<1xf32>
    %4868 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4869 = stablehlo.add %4867, %4868 : tensor<1xf32>
    %4870 = stablehlo.rsqrt %4869 : tensor<1xf32>
    %4871 = stablehlo.broadcast_in_dim %4870, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4872 = stablehlo.multiply %4862, %4871 : tensor<1x8xf32>
    %4873 = stablehlo.convert %4872 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4874 = stablehlo.convert %4873 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4875 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4876 = stablehlo.multiply %4874, %4875 : tensor<1x8xf32>
    %4877 = stablehlo.convert %4876 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4878 = stablehlo.convert %4877 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4879 = stablehlo.add %4852, %4878 : tensor<1x8xf32>
    %4880 = stablehlo.convert %4879 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4881 = stablehlo.convert %4880 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4882 = stablehlo.reshape %3760 : (tensor<i32>) -> tensor<1xi32>
    %4883 = stablehlo.convert %4852 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4884 = stablehlo.convert %arg67 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %4885 = stablehlo.dot_general %4883, %4884, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %4886 = stablehlo.convert %4885 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4887 = stablehlo.convert %4886 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4888 = stablehlo.reshape %4887 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %4889 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %4890 = stablehlo.broadcast_in_dim %4889, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4891 = stablehlo.multiply %4888, %4888 : tensor<1x2x4xf32>
    %4892 = stablehlo.reduce(%4891 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %4893 = stablehlo.divide %4892, %4890 : tensor<1x2xf32>
    %4894 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %4895 = stablehlo.add %4893, %4894 : tensor<1x2xf32>
    %4896 = stablehlo.rsqrt %4895 : tensor<1x2xf32>
    %4897 = stablehlo.broadcast_in_dim %4896, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %4898 = stablehlo.multiply %4888, %4897 : tensor<1x2x4xf32>
    %4899 = stablehlo.convert %4898 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %4900 = stablehlo.convert %4899 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %4901 = stablehlo.broadcast_in_dim %arg69, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %4902 = stablehlo.multiply %4900, %4901 : tensor<1x2x4xf32>
    %4903 = stablehlo.convert %4902 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %4904 = stablehlo.convert %4903 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %4905 = stablehlo.reshape %3760 : (tensor<i32>) -> tensor<1xi32>
    %4906 = stablehlo.reshape %4905 : (tensor<1xi32>) -> tensor<1x1xi32>
    %4907 = "stablehlo.gather"(%9, %4906) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %4908 = "stablehlo.gather"(%10, %4906) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %4909 = stablehlo.broadcast_in_dim %4907, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %4910 = stablehlo.broadcast_in_dim %4908, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %4911 = stablehlo.slice %4904 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %4912 = stablehlo.slice %4904 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %4913 = stablehlo.negate %4912 : tensor<1x2x2xf32>
    %4914 = stablehlo.concatenate %4913, %4911, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %4915 = stablehlo.multiply %4904, %4909 : tensor<1x2x4xf32>
    %4916 = stablehlo.multiply %4914, %4910 : tensor<1x2x4xf32>
    %4917 = stablehlo.add %4915, %4916 : tensor<1x2x4xf32>
    %4918 = stablehlo.convert %4917 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %4919 = stablehlo.convert %4918 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %4920 = stablehlo.slice %4546 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %4921 = stablehlo.reshape %4920 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %4922 = stablehlo.slice %4548 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %4923 = stablehlo.reshape %4922 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %4924 = stablehlo.reshape %4919 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %4925 = stablehlo.dot_general %4924, %4921, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %4926 = stablehlo.iota dim = 0 : tensor<4xi32>
    %4927 = stablehlo.broadcast_in_dim %3760, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %4928 = stablehlo.compare LE, %4926, %4927, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %4929 = stablehlo.constant dense<1> : tensor<i32>
    %4930 = stablehlo.subtract %3760, %4929 : tensor<i32>
    %4931 = stablehlo.broadcast_in_dim %4930, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %4932 = stablehlo.compare GE, %4926, %4931, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %4933 = stablehlo.select %4928, %4932, %4928 : tensor<4xi1>, tensor<4xi1>
    %4934 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %4935 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %4936 = stablehlo.select %4933, %4934, %4935 : tensor<4xi1>, tensor<4xf32>
    %4937 = stablehlo.broadcast_in_dim %4936, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %4938 = stablehlo.add %4925, %4937 : tensor<1x1x2x4xf32>
    %4939 = stablehlo.reduce(%4938 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %4940 = stablehlo.broadcast_in_dim %4939, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %4941 = stablehlo.subtract %4938, %4940 : tensor<1x1x2x4xf32>
    %4942 = stablehlo.exponential %4941 : tensor<1x1x2x4xf32>
    %4943 = stablehlo.reduce(%4942 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %4944 = stablehlo.broadcast_in_dim %4943, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %4945 = stablehlo.divide %4942, %4944 : tensor<1x1x2x4xf32>
    %4946 = stablehlo.dot_general %4945, %4923, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %4947 = stablehlo.transpose %4946, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %4948 = stablehlo.reshape %4947 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %4949 = stablehlo.convert %4948 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4950 = stablehlo.convert %4949 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4951 = stablehlo.convert %4950 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4952 = stablehlo.convert %arg68 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %4953 = stablehlo.dot_general %4951, %4952, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %4954 = stablehlo.convert %4953 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4955 = stablehlo.convert %4954 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4956 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4957 = stablehlo.broadcast_in_dim %4956, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4958 = stablehlo.multiply %4955, %4955 : tensor<1x8xf32>
    %4959 = stablehlo.reduce(%4958 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4960 = stablehlo.divide %4959, %4957 : tensor<1xf32>
    %4961 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4962 = stablehlo.add %4960, %4961 : tensor<1xf32>
    %4963 = stablehlo.rsqrt %4962 : tensor<1xf32>
    %4964 = stablehlo.broadcast_in_dim %4963, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4965 = stablehlo.multiply %4955, %4964 : tensor<1x8xf32>
    %4966 = stablehlo.convert %4965 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4967 = stablehlo.convert %4966 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4968 = stablehlo.broadcast_in_dim %arg64, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4969 = stablehlo.multiply %4967, %4968 : tensor<1x8xf32>
    %4970 = stablehlo.convert %4969 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4971 = stablehlo.convert %4970 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4972 = stablehlo.add %4834, %4971 : tensor<1x8xf32>
    %4973 = stablehlo.convert %4972 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4974 = stablehlo.convert %4973 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4975 = stablehlo.add %4974, %4881 : tensor<1x8xf32>
    %4976 = stablehlo.convert %4975 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4977 = stablehlo.convert %4976 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4978 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %4979 = stablehlo.multiply %4977, %4978 : tensor<1x8xf32>
    %4980 = stablehlo.convert %4979 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4981 = stablehlo.convert %4980 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4982 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %4983 = stablehlo.broadcast_in_dim %4982, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4984 = stablehlo.multiply %4981, %4981 : tensor<1x8xf32>
    %4985 = stablehlo.reduce(%4984 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %4986 = stablehlo.divide %4985, %4983 : tensor<1xf32>
    %4987 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %4988 = stablehlo.add %4986, %4987 : tensor<1xf32>
    %4989 = stablehlo.rsqrt %4988 : tensor<1xf32>
    %4990 = stablehlo.broadcast_in_dim %4989, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %4991 = stablehlo.multiply %4981, %4990 : tensor<1x8xf32>
    %4992 = stablehlo.convert %4991 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4993 = stablehlo.convert %4992 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4994 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %4995 = stablehlo.multiply %4993, %4994 : tensor<1x8xf32>
    %4996 = stablehlo.convert %4995 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4997 = stablehlo.convert %4996 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %4998 = stablehlo.convert %4997 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %4999 = stablehlo.convert %arg70 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %5000 = stablehlo.dot_general %4998, %4999, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %5001 = stablehlo.convert %5000 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %5002 = stablehlo.convert %5001 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %5003 = stablehlo.convert %4997 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5004 = stablehlo.convert %arg71 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %5005 = stablehlo.dot_general %5003, %5004, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %5006 = stablehlo.convert %5005 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %5007 = stablehlo.convert %5006 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %5008 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %5009 = stablehlo.broadcast_in_dim %5008, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %5010 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %5011 = stablehlo.broadcast_in_dim %5010, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %5012 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %5013 = stablehlo.broadcast_in_dim %5012, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %5014 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %5015 = stablehlo.broadcast_in_dim %5014, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %5016 = stablehlo.multiply %5002, %5002 : tensor<1x12xf32>
    %5017 = stablehlo.multiply %5016, %5002 : tensor<1x12xf32>
    %5018 = stablehlo.multiply %5011, %5017 : tensor<1x12xf32>
    %5019 = stablehlo.add %5002, %5018 : tensor<1x12xf32>
    %5020 = stablehlo.multiply %5009, %5019 : tensor<1x12xf32>
    %5021 = stablehlo.tanh %5020 : tensor<1x12xf32>
    %5022 = stablehlo.multiply %5013, %5002 : tensor<1x12xf32>
    %5023 = stablehlo.add %5015, %5021 : tensor<1x12xf32>
    %5024 = stablehlo.multiply %5022, %5023 : tensor<1x12xf32>
    %5025 = stablehlo.multiply %5024, %5007 : tensor<1x12xf32>
    %5026 = stablehlo.convert %5025 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %5027 = stablehlo.convert %5026 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %5028 = stablehlo.convert %5027 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %5029 = stablehlo.convert %arg72 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %5030 = stablehlo.dot_general %5028, %5029, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %5031 = stablehlo.convert %5030 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5032 = stablehlo.convert %5031 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5033 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5034 = stablehlo.broadcast_in_dim %5033, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5035 = stablehlo.multiply %5032, %5032 : tensor<1x8xf32>
    %5036 = stablehlo.reduce(%5035 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5037 = stablehlo.divide %5036, %5034 : tensor<1xf32>
    %5038 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5039 = stablehlo.add %5037, %5038 : tensor<1xf32>
    %5040 = stablehlo.rsqrt %5039 : tensor<1xf32>
    %5041 = stablehlo.broadcast_in_dim %5040, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5042 = stablehlo.multiply %5032, %5041 : tensor<1x8xf32>
    %5043 = stablehlo.convert %5042 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5044 = stablehlo.convert %5043 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5045 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5046 = stablehlo.multiply %5044, %5045 : tensor<1x8xf32>
    %5047 = stablehlo.convert %5046 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5048 = stablehlo.convert %5047 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5049 = stablehlo.add %4981, %5048 : tensor<1x8xf32>
    %5050 = stablehlo.convert %5049 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5051 = stablehlo.convert %5050 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5052 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5053 = stablehlo.broadcast_in_dim %5052, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5054 = stablehlo.multiply %5051, %5051 : tensor<1x8xf32>
    %5055 = stablehlo.reduce(%5054 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5056 = stablehlo.divide %5055, %5053 : tensor<1xf32>
    %5057 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5058 = stablehlo.add %5056, %5057 : tensor<1xf32>
    %5059 = stablehlo.rsqrt %5058 : tensor<1xf32>
    %5060 = stablehlo.broadcast_in_dim %5059, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5061 = stablehlo.multiply %5051, %5060 : tensor<1x8xf32>
    %5062 = stablehlo.convert %5061 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5063 = stablehlo.convert %5062 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5064 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5065 = stablehlo.multiply %5063, %5064 : tensor<1x8xf32>
    %5066 = stablehlo.convert %5065 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5067 = stablehlo.convert %5066 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5068 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5069 = stablehlo.divide %5067, %5068 : tensor<1x8xf32>
    %5070 = stablehlo.convert %5069 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5071 = stablehlo.convert %5070 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5072 = stablehlo.convert %5071 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5073 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %5074 = stablehlo.dot_general %5072, %5073, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %5075 = stablehlo.convert %5074 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5076 = stablehlo.convert %5075 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5077 = stablehlo.tanh %5076 : tensor<1x2xf32>
    %5078 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %5079 = stablehlo.broadcast_in_dim %5078, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %5080 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %5081 = stablehlo.broadcast_in_dim %5080, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %5082 = stablehlo.compare GT, %arg56, %5079, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %5083 = stablehlo.select %5082, %5079, %arg56 : tensor<2x2xi1>, tensor<2x2xf32>
    %5084 = stablehlo.compare LT, %5083, %5081, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %5085 = stablehlo.select %5084, %5081, %5083 : tensor<2x2xi1>, tensor<2x2xf32>
    %5086 = stablehlo.dot_general %5077, %5085, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %5087 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5088 = stablehlo.add %5086, %5087 : tensor<1x2xf32>
    %5089 = stablehlo.subtract %5051, %4834 : tensor<1x8xf32>
    %5090 = stablehlo.convert %5089 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5091 = stablehlo.convert %5090 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5092 = stablehlo.slice %5088 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %5093 = stablehlo.broadcast_in_dim %5092, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %5094 = stablehlo.multiply %5091, %5093 : tensor<1x8xf32>
    %5095 = stablehlo.convert %5094 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5096 = stablehlo.convert %5095 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5097 = stablehlo.add %4834, %5096 : tensor<1x8xf32>
    %5098 = stablehlo.convert %5097 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5099 = stablehlo.convert %5098 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5100 = stablehlo.slice %5088 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %5101 = stablehlo.broadcast_in_dim %5100, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %5102 = stablehlo.multiply %5091, %5101 : tensor<1x8xf32>
    %5103 = stablehlo.convert %5102 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5104 = stablehlo.convert %5103 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5105 = stablehlo.add %4836, %5104 : tensor<1x8xf32>
    %5106 = stablehlo.convert %5105 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5107 = stablehlo.convert %5106 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5108 = stablehlo.broadcast_in_dim %arg55, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5109 = stablehlo.multiply %5099, %5108 : tensor<1x8xf32>
    %5110 = stablehlo.convert %5109 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5111 = stablehlo.convert %5110 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5112 = stablehlo.slice %3822 [0:1, 2:3, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %5113 = stablehlo.reshape %5112 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %5114 = stablehlo.convert %5111 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5115 = stablehlo.convert %arg73 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %5116 = stablehlo.dot_general %5114, %5115, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %5117 = stablehlo.convert %5116 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5118 = stablehlo.convert %5117 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5119 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %5120 = stablehlo.broadcast_in_dim %5119, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5121 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %5122 = stablehlo.broadcast_in_dim %5121, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5123 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %5124 = stablehlo.broadcast_in_dim %5123, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5125 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %5126 = stablehlo.broadcast_in_dim %5125, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5127 = stablehlo.multiply %5118, %5118 : tensor<1x2xf32>
    %5128 = stablehlo.multiply %5127, %5118 : tensor<1x2xf32>
    %5129 = stablehlo.multiply %5122, %5128 : tensor<1x2xf32>
    %5130 = stablehlo.add %5118, %5129 : tensor<1x2xf32>
    %5131 = stablehlo.multiply %5120, %5130 : tensor<1x2xf32>
    %5132 = stablehlo.tanh %5131 : tensor<1x2xf32>
    %5133 = stablehlo.multiply %5124, %5118 : tensor<1x2xf32>
    %5134 = stablehlo.add %5126, %5132 : tensor<1x2xf32>
    %5135 = stablehlo.multiply %5133, %5134 : tensor<1x2xf32>
    %5136 = stablehlo.multiply %5135, %5113 : tensor<1x2xf32>
    %5137 = stablehlo.convert %5136 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5138 = stablehlo.convert %5137 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5139 = stablehlo.convert %5138 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5140 = stablehlo.convert %arg74 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %5141 = stablehlo.dot_general %5139, %5140, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %5142 = stablehlo.convert %5141 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5143 = stablehlo.convert %5142 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5144 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5145 = stablehlo.broadcast_in_dim %5144, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5146 = stablehlo.multiply %5143, %5143 : tensor<1x8xf32>
    %5147 = stablehlo.reduce(%5146 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5148 = stablehlo.divide %5147, %5145 : tensor<1xf32>
    %5149 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5150 = stablehlo.add %5148, %5149 : tensor<1xf32>
    %5151 = stablehlo.rsqrt %5150 : tensor<1xf32>
    %5152 = stablehlo.broadcast_in_dim %5151, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5153 = stablehlo.multiply %5143, %5152 : tensor<1x8xf32>
    %5154 = stablehlo.convert %5153 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5155 = stablehlo.convert %5154 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5156 = stablehlo.broadcast_in_dim %arg75, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5157 = stablehlo.multiply %5155, %5156 : tensor<1x8xf32>
    %5158 = stablehlo.convert %5157 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5159 = stablehlo.convert %5158 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5160 = stablehlo.add %5107, %5159 : tensor<1x8xf32>
    %5161 = stablehlo.convert %5160 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5162 = stablehlo.convert %5161 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5163 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5164 = stablehlo.broadcast_in_dim %5163, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5165 = stablehlo.multiply %5099, %5099 : tensor<1x8xf32>
    %5166 = stablehlo.reduce(%5165 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5167 = stablehlo.divide %5166, %5164 : tensor<1xf32>
    %5168 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5169 = stablehlo.add %5167, %5168 : tensor<1xf32>
    %5170 = stablehlo.rsqrt %5169 : tensor<1xf32>
    %5171 = stablehlo.broadcast_in_dim %5170, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5172 = stablehlo.multiply %5099, %5171 : tensor<1x8xf32>
    %5173 = stablehlo.convert %5172 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5174 = stablehlo.convert %5173 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5175 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5176 = stablehlo.multiply %5174, %5175 : tensor<1x8xf32>
    %5177 = stablehlo.convert %5176 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5178 = stablehlo.convert %5177 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5179 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5180 = stablehlo.divide %5178, %5179 : tensor<1x8xf32>
    %5181 = stablehlo.convert %5180 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5182 = stablehlo.convert %5181 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5183 = stablehlo.convert %5182 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5184 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %5185 = stablehlo.dot_general %5183, %5184, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %5186 = stablehlo.convert %5185 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5187 = stablehlo.convert %5186 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5188 = stablehlo.tanh %5187 : tensor<1x2xf32>
    %5189 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %5190 = stablehlo.broadcast_in_dim %5189, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %5191 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %5192 = stablehlo.broadcast_in_dim %5191, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %5193 = stablehlo.compare GT, %arg80, %5190, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %5194 = stablehlo.select %5193, %5190, %arg80 : tensor<4x2xi1>, tensor<4x2xf32>
    %5195 = stablehlo.compare LT, %5194, %5192, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %5196 = stablehlo.select %5195, %5192, %5194 : tensor<4x2xi1>, tensor<4x2xf32>
    %5197 = stablehlo.dot_general %5188, %5196, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %5198 = stablehlo.reshape %5197 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %5199 = stablehlo.transpose %5198, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %5200 = stablehlo.reshape %5099 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %5201 = stablehlo.reshape %5162 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %5202 = stablehlo.concatenate %5200, %5201, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %5203 = stablehlo.transpose %5202, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %5204 = stablehlo.dot_general %5203, %5199, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %5205 = stablehlo.transpose %5204, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %5206 = stablehlo.add %5202, %5205 : tensor<2x1x8xf32>
    %5207 = stablehlo.convert %5206 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %5208 = stablehlo.convert %5207 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %5209 = stablehlo.slice %5208 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %5210 = stablehlo.reshape %5209 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %5211 = stablehlo.slice %5208 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %5212 = stablehlo.reshape %5211 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %5213 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5214 = stablehlo.broadcast_in_dim %5213, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5215 = stablehlo.multiply %5210, %5210 : tensor<1x8xf32>
    %5216 = stablehlo.reduce(%5215 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5217 = stablehlo.divide %5216, %5214 : tensor<1xf32>
    %5218 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5219 = stablehlo.add %5217, %5218 : tensor<1xf32>
    %5220 = stablehlo.rsqrt %5219 : tensor<1xf32>
    %5221 = stablehlo.broadcast_in_dim %5220, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5222 = stablehlo.multiply %5210, %5221 : tensor<1x8xf32>
    %5223 = stablehlo.convert %5222 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5224 = stablehlo.convert %5223 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5225 = stablehlo.broadcast_in_dim %arg84, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5226 = stablehlo.multiply %5224, %5225 : tensor<1x8xf32>
    %5227 = stablehlo.convert %5226 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5228 = stablehlo.convert %5227 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5229 = stablehlo.convert %5228 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5230 = stablehlo.convert %arg81 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %5231 = stablehlo.dot_general %5229, %5230, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %5232 = stablehlo.convert %5231 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5233 = stablehlo.convert %5232 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5234 = stablehlo.convert %5233 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5235 = stablehlo.convert %arg82 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %5236 = stablehlo.dot_general %5234, %5235, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %5237 = stablehlo.convert %5236 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5238 = stablehlo.convert %5237 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5239 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5240 = stablehlo.broadcast_in_dim %5239, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5241 = stablehlo.multiply %5238, %5238 : tensor<1x8xf32>
    %5242 = stablehlo.reduce(%5241 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5243 = stablehlo.divide %5242, %5240 : tensor<1xf32>
    %5244 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5245 = stablehlo.add %5243, %5244 : tensor<1xf32>
    %5246 = stablehlo.rsqrt %5245 : tensor<1xf32>
    %5247 = stablehlo.broadcast_in_dim %5246, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5248 = stablehlo.multiply %5238, %5247 : tensor<1x8xf32>
    %5249 = stablehlo.convert %5248 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5250 = stablehlo.convert %5249 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5251 = stablehlo.broadcast_in_dim %arg83, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5252 = stablehlo.multiply %5250, %5251 : tensor<1x8xf32>
    %5253 = stablehlo.convert %5252 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5254 = stablehlo.convert %5253 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5255 = stablehlo.add %5228, %5254 : tensor<1x8xf32>
    %5256 = stablehlo.convert %5255 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5257 = stablehlo.convert %5256 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5258 = stablehlo.reshape %3760 : (tensor<i32>) -> tensor<1xi32>
    %5259 = stablehlo.convert %5228 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5260 = stablehlo.convert %arg88 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %5261 = stablehlo.dot_general %5259, %5260, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %5262 = stablehlo.convert %5261 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5263 = stablehlo.convert %5262 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5264 = stablehlo.reshape %5263 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %5265 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %5266 = stablehlo.broadcast_in_dim %5265, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5267 = stablehlo.multiply %5264, %5264 : tensor<1x2x4xf32>
    %5268 = stablehlo.reduce(%5267 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %5269 = stablehlo.divide %5268, %5266 : tensor<1x2xf32>
    %5270 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5271 = stablehlo.add %5269, %5270 : tensor<1x2xf32>
    %5272 = stablehlo.rsqrt %5271 : tensor<1x2xf32>
    %5273 = stablehlo.broadcast_in_dim %5272, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %5274 = stablehlo.multiply %5264, %5273 : tensor<1x2x4xf32>
    %5275 = stablehlo.convert %5274 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %5276 = stablehlo.convert %5275 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %5277 = stablehlo.broadcast_in_dim %arg90, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %5278 = stablehlo.multiply %5276, %5277 : tensor<1x2x4xf32>
    %5279 = stablehlo.convert %5278 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %5280 = stablehlo.convert %5279 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %5281 = stablehlo.reshape %3760 : (tensor<i32>) -> tensor<1xi32>
    %5282 = stablehlo.reshape %5281 : (tensor<1xi32>) -> tensor<1x1xi32>
    %5283 = "stablehlo.gather"(%7, %5282) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %5284 = "stablehlo.gather"(%8, %5282) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %5285 = stablehlo.broadcast_in_dim %5283, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %5286 = stablehlo.broadcast_in_dim %5284, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %5287 = stablehlo.slice %5280 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %5288 = stablehlo.slice %5280 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %5289 = stablehlo.negate %5288 : tensor<1x2x2xf32>
    %5290 = stablehlo.concatenate %5289, %5287, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %5291 = stablehlo.multiply %5280, %5285 : tensor<1x2x4xf32>
    %5292 = stablehlo.multiply %5290, %5286 : tensor<1x2x4xf32>
    %5293 = stablehlo.add %5291, %5292 : tensor<1x2x4xf32>
    %5294 = stablehlo.convert %5293 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %5295 = stablehlo.convert %5294 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %5296 = stablehlo.slice %4546 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %5297 = stablehlo.reshape %5296 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %5298 = stablehlo.slice %4548 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %5299 = stablehlo.reshape %5298 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %5300 = stablehlo.reshape %5295 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %5301 = stablehlo.dot_general %5300, %5297, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %5302 = stablehlo.iota dim = 0 : tensor<4xi32>
    %5303 = stablehlo.broadcast_in_dim %3760, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %5304 = stablehlo.compare LE, %5302, %5303, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %5305 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %5306 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %5307 = stablehlo.select %5304, %5305, %5306 : tensor<4xi1>, tensor<4xf32>
    %5308 = stablehlo.broadcast_in_dim %5307, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %5309 = stablehlo.add %5301, %5308 : tensor<1x1x2x4xf32>
    %5310 = stablehlo.reduce(%5309 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %5311 = stablehlo.broadcast_in_dim %5310, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %5312 = stablehlo.subtract %5309, %5311 : tensor<1x1x2x4xf32>
    %5313 = stablehlo.exponential %5312 : tensor<1x1x2x4xf32>
    %5314 = stablehlo.reduce(%5313 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %5315 = stablehlo.broadcast_in_dim %5314, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %5316 = stablehlo.divide %5313, %5315 : tensor<1x1x2x4xf32>
    %5317 = stablehlo.dot_general %5316, %5299, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %5318 = stablehlo.transpose %5317, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %5319 = stablehlo.reshape %5318 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %5320 = stablehlo.convert %5319 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5321 = stablehlo.convert %5320 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5322 = stablehlo.convert %5321 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5323 = stablehlo.convert %arg89 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %5324 = stablehlo.dot_general %5322, %5323, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %5325 = stablehlo.convert %5324 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5326 = stablehlo.convert %5325 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5327 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5328 = stablehlo.broadcast_in_dim %5327, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5329 = stablehlo.multiply %5326, %5326 : tensor<1x8xf32>
    %5330 = stablehlo.reduce(%5329 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5331 = stablehlo.divide %5330, %5328 : tensor<1xf32>
    %5332 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5333 = stablehlo.add %5331, %5332 : tensor<1xf32>
    %5334 = stablehlo.rsqrt %5333 : tensor<1xf32>
    %5335 = stablehlo.broadcast_in_dim %5334, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5336 = stablehlo.multiply %5326, %5335 : tensor<1x8xf32>
    %5337 = stablehlo.convert %5336 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5338 = stablehlo.convert %5337 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5339 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5340 = stablehlo.multiply %5338, %5339 : tensor<1x8xf32>
    %5341 = stablehlo.convert %5340 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5342 = stablehlo.convert %5341 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5343 = stablehlo.add %5210, %5342 : tensor<1x8xf32>
    %5344 = stablehlo.convert %5343 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5345 = stablehlo.convert %5344 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5346 = stablehlo.add %5345, %5257 : tensor<1x8xf32>
    %5347 = stablehlo.convert %5346 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5348 = stablehlo.convert %5347 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5349 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5350 = stablehlo.multiply %5348, %5349 : tensor<1x8xf32>
    %5351 = stablehlo.convert %5350 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5352 = stablehlo.convert %5351 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5353 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5354 = stablehlo.broadcast_in_dim %5353, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5355 = stablehlo.multiply %5352, %5352 : tensor<1x8xf32>
    %5356 = stablehlo.reduce(%5355 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5357 = stablehlo.divide %5356, %5354 : tensor<1xf32>
    %5358 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5359 = stablehlo.add %5357, %5358 : tensor<1xf32>
    %5360 = stablehlo.rsqrt %5359 : tensor<1xf32>
    %5361 = stablehlo.broadcast_in_dim %5360, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5362 = stablehlo.multiply %5352, %5361 : tensor<1x8xf32>
    %5363 = stablehlo.convert %5362 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5364 = stablehlo.convert %5363 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5365 = stablehlo.broadcast_in_dim %arg86, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5366 = stablehlo.multiply %5364, %5365 : tensor<1x8xf32>
    %5367 = stablehlo.convert %5366 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5368 = stablehlo.convert %5367 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5369 = stablehlo.convert %5368 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5370 = stablehlo.convert %arg91 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %5371 = stablehlo.dot_general %5369, %5370, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %5372 = stablehlo.convert %5371 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %5373 = stablehlo.convert %5372 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %5374 = stablehlo.convert %5368 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5375 = stablehlo.convert %arg92 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %5376 = stablehlo.dot_general %5374, %5375, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %5377 = stablehlo.convert %5376 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %5378 = stablehlo.convert %5377 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %5379 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %5380 = stablehlo.broadcast_in_dim %5379, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %5381 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %5382 = stablehlo.broadcast_in_dim %5381, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %5383 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %5384 = stablehlo.broadcast_in_dim %5383, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %5385 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %5386 = stablehlo.broadcast_in_dim %5385, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %5387 = stablehlo.multiply %5373, %5373 : tensor<1x12xf32>
    %5388 = stablehlo.multiply %5387, %5373 : tensor<1x12xf32>
    %5389 = stablehlo.multiply %5382, %5388 : tensor<1x12xf32>
    %5390 = stablehlo.add %5373, %5389 : tensor<1x12xf32>
    %5391 = stablehlo.multiply %5380, %5390 : tensor<1x12xf32>
    %5392 = stablehlo.tanh %5391 : tensor<1x12xf32>
    %5393 = stablehlo.multiply %5384, %5373 : tensor<1x12xf32>
    %5394 = stablehlo.add %5386, %5392 : tensor<1x12xf32>
    %5395 = stablehlo.multiply %5393, %5394 : tensor<1x12xf32>
    %5396 = stablehlo.multiply %5395, %5378 : tensor<1x12xf32>
    %5397 = stablehlo.convert %5396 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %5398 = stablehlo.convert %5397 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %5399 = stablehlo.convert %5398 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %5400 = stablehlo.convert %arg93 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %5401 = stablehlo.dot_general %5399, %5400, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %5402 = stablehlo.convert %5401 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5403 = stablehlo.convert %5402 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5404 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5405 = stablehlo.broadcast_in_dim %5404, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5406 = stablehlo.multiply %5403, %5403 : tensor<1x8xf32>
    %5407 = stablehlo.reduce(%5406 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5408 = stablehlo.divide %5407, %5405 : tensor<1xf32>
    %5409 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5410 = stablehlo.add %5408, %5409 : tensor<1xf32>
    %5411 = stablehlo.rsqrt %5410 : tensor<1xf32>
    %5412 = stablehlo.broadcast_in_dim %5411, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5413 = stablehlo.multiply %5403, %5412 : tensor<1x8xf32>
    %5414 = stablehlo.convert %5413 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5415 = stablehlo.convert %5414 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5416 = stablehlo.broadcast_in_dim %arg87, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5417 = stablehlo.multiply %5415, %5416 : tensor<1x8xf32>
    %5418 = stablehlo.convert %5417 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5419 = stablehlo.convert %5418 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5420 = stablehlo.add %5352, %5419 : tensor<1x8xf32>
    %5421 = stablehlo.convert %5420 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5422 = stablehlo.convert %5421 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5423 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5424 = stablehlo.broadcast_in_dim %5423, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5425 = stablehlo.multiply %5422, %5422 : tensor<1x8xf32>
    %5426 = stablehlo.reduce(%5425 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5427 = stablehlo.divide %5426, %5424 : tensor<1xf32>
    %5428 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5429 = stablehlo.add %5427, %5428 : tensor<1xf32>
    %5430 = stablehlo.rsqrt %5429 : tensor<1xf32>
    %5431 = stablehlo.broadcast_in_dim %5430, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5432 = stablehlo.multiply %5422, %5431 : tensor<1x8xf32>
    %5433 = stablehlo.convert %5432 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5434 = stablehlo.convert %5433 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5435 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5436 = stablehlo.multiply %5434, %5435 : tensor<1x8xf32>
    %5437 = stablehlo.convert %5436 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5438 = stablehlo.convert %5437 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5439 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5440 = stablehlo.divide %5438, %5439 : tensor<1x8xf32>
    %5441 = stablehlo.convert %5440 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5442 = stablehlo.convert %5441 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5443 = stablehlo.convert %5442 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5444 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %5445 = stablehlo.dot_general %5443, %5444, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %5446 = stablehlo.convert %5445 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5447 = stablehlo.convert %5446 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5448 = stablehlo.tanh %5447 : tensor<1x2xf32>
    %5449 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %5450 = stablehlo.broadcast_in_dim %5449, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %5451 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %5452 = stablehlo.broadcast_in_dim %5451, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %5453 = stablehlo.compare GT, %arg77, %5450, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %5454 = stablehlo.select %5453, %5450, %arg77 : tensor<2x2xi1>, tensor<2x2xf32>
    %5455 = stablehlo.compare LT, %5454, %5452, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %5456 = stablehlo.select %5455, %5452, %5454 : tensor<2x2xi1>, tensor<2x2xf32>
    %5457 = stablehlo.dot_general %5448, %5456, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %5458 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5459 = stablehlo.add %5457, %5458 : tensor<1x2xf32>
    %5460 = stablehlo.subtract %5422, %5210 : tensor<1x8xf32>
    %5461 = stablehlo.convert %5460 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5462 = stablehlo.convert %5461 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5463 = stablehlo.slice %5459 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %5464 = stablehlo.broadcast_in_dim %5463, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %5465 = stablehlo.multiply %5462, %5464 : tensor<1x8xf32>
    %5466 = stablehlo.convert %5465 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5467 = stablehlo.convert %5466 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5468 = stablehlo.add %5210, %5467 : tensor<1x8xf32>
    %5469 = stablehlo.convert %5468 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5470 = stablehlo.convert %5469 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5471 = stablehlo.slice %5459 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %5472 = stablehlo.broadcast_in_dim %5471, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %5473 = stablehlo.multiply %5462, %5472 : tensor<1x8xf32>
    %5474 = stablehlo.convert %5473 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5475 = stablehlo.convert %5474 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5476 = stablehlo.add %5212, %5475 : tensor<1x8xf32>
    %5477 = stablehlo.convert %5476 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5478 = stablehlo.convert %5477 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5479 = stablehlo.broadcast_in_dim %arg76, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5480 = stablehlo.multiply %5470, %5479 : tensor<1x8xf32>
    %5481 = stablehlo.convert %5480 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5482 = stablehlo.convert %5481 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5483 = stablehlo.slice %3822 [0:1, 3:4, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %5484 = stablehlo.reshape %5483 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %5485 = stablehlo.convert %5482 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5486 = stablehlo.convert %arg94 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %5487 = stablehlo.dot_general %5485, %5486, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %5488 = stablehlo.convert %5487 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5489 = stablehlo.convert %5488 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5490 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %5491 = stablehlo.broadcast_in_dim %5490, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5492 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %5493 = stablehlo.broadcast_in_dim %5492, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5494 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %5495 = stablehlo.broadcast_in_dim %5494, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5496 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %5497 = stablehlo.broadcast_in_dim %5496, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5498 = stablehlo.multiply %5489, %5489 : tensor<1x2xf32>
    %5499 = stablehlo.multiply %5498, %5489 : tensor<1x2xf32>
    %5500 = stablehlo.multiply %5493, %5499 : tensor<1x2xf32>
    %5501 = stablehlo.add %5489, %5500 : tensor<1x2xf32>
    %5502 = stablehlo.multiply %5491, %5501 : tensor<1x2xf32>
    %5503 = stablehlo.tanh %5502 : tensor<1x2xf32>
    %5504 = stablehlo.multiply %5495, %5489 : tensor<1x2xf32>
    %5505 = stablehlo.add %5497, %5503 : tensor<1x2xf32>
    %5506 = stablehlo.multiply %5504, %5505 : tensor<1x2xf32>
    %5507 = stablehlo.multiply %5506, %5484 : tensor<1x2xf32>
    %5508 = stablehlo.convert %5507 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5509 = stablehlo.convert %5508 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5510 = stablehlo.convert %5509 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5511 = stablehlo.convert %arg95 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %5512 = stablehlo.dot_general %5510, %5511, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %5513 = stablehlo.convert %5512 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5514 = stablehlo.convert %5513 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5515 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5516 = stablehlo.broadcast_in_dim %5515, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5517 = stablehlo.multiply %5514, %5514 : tensor<1x8xf32>
    %5518 = stablehlo.reduce(%5517 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5519 = stablehlo.divide %5518, %5516 : tensor<1xf32>
    %5520 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5521 = stablehlo.add %5519, %5520 : tensor<1xf32>
    %5522 = stablehlo.rsqrt %5521 : tensor<1xf32>
    %5523 = stablehlo.broadcast_in_dim %5522, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5524 = stablehlo.multiply %5514, %5523 : tensor<1x8xf32>
    %5525 = stablehlo.convert %5524 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5526 = stablehlo.convert %5525 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5527 = stablehlo.broadcast_in_dim %arg96, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5528 = stablehlo.multiply %5526, %5527 : tensor<1x8xf32>
    %5529 = stablehlo.convert %5528 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5530 = stablehlo.convert %5529 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5531 = stablehlo.add %5478, %5530 : tensor<1x8xf32>
    %5532 = stablehlo.convert %5531 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5533 = stablehlo.convert %5532 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5534 = stablehlo.multiply %5470, %5470 : tensor<1x8xf32>
    %5535 = stablehlo.convert %5534 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5536 = stablehlo.convert %5535 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5537 = stablehlo.reduce(%5536 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5538 = stablehlo.convert %5537 : (tensor<1xf32>) -> tensor<1xbf16>
    %5539 = stablehlo.convert %5538 : (tensor<1xbf16>) -> tensor<1xf32>
    %5540 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5541 = stablehlo.broadcast_in_dim %5540, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5542 = stablehlo.divide %5539, %5541 : tensor<1xf32>
    %5543 = stablehlo.convert %5542 : (tensor<1xf32>) -> tensor<1xbf16>
    %5544 = stablehlo.convert %5543 : (tensor<1xbf16>) -> tensor<1xf32>
    %5545 = stablehlo.sqrt %5544 : tensor<1xf32>
    %5546 = stablehlo.convert %5545 : (tensor<1xf32>) -> tensor<1xbf16>
    %5547 = stablehlo.convert %5546 : (tensor<1xbf16>) -> tensor<1xf32>
    %5548 = stablehlo.convert %5533 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5549 = stablehlo.convert %arg6 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %5550 = stablehlo.dot_general %5548, %5549, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %5551 = stablehlo.convert %5550 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5552 = stablehlo.convert %5551 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5553 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5554 = stablehlo.broadcast_in_dim %5553, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5555 = stablehlo.multiply %5552, %5552 : tensor<1x8xf32>
    %5556 = stablehlo.convert %5555 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5557 = stablehlo.convert %5556 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5558 = stablehlo.reduce(%5557 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5559 = stablehlo.convert %5558 : (tensor<1xf32>) -> tensor<1xbf16>
    %5560 = stablehlo.convert %5559 : (tensor<1xbf16>) -> tensor<1xf32>
    %5561 = stablehlo.divide %5560, %5554 : tensor<1xf32>
    %5562 = stablehlo.convert %5561 : (tensor<1xf32>) -> tensor<1xbf16>
    %5563 = stablehlo.convert %5562 : (tensor<1xbf16>) -> tensor<1xf32>
    %5564 = stablehlo.sqrt %5563 : tensor<1xf32>
    %5565 = stablehlo.convert %5564 : (tensor<1xf32>) -> tensor<1xbf16>
    %5566 = stablehlo.convert %5565 : (tensor<1xbf16>) -> tensor<1xf32>
    %5567 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5568 = stablehlo.compare GT, %5566, %5567, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %5569 = stablehlo.select %5568, %5566, %5567 : tensor<1xi1>, tensor<1xf32>
    %5570 = stablehlo.convert %5569 : (tensor<1xf32>) -> tensor<1xbf16>
    %5571 = stablehlo.convert %5570 : (tensor<1xbf16>) -> tensor<1xf32>
    %5572 = stablehlo.divide %5547, %5571 : tensor<1xf32>
    %5573 = stablehlo.convert %5572 : (tensor<1xf32>) -> tensor<1xbf16>
    %5574 = stablehlo.convert %5573 : (tensor<1xbf16>) -> tensor<1xf32>
    %5575 = stablehlo.broadcast_in_dim %5574, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5576 = stablehlo.multiply %5552, %5575 : tensor<1x8xf32>
    %5577 = stablehlo.convert %5576 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5578 = stablehlo.convert %5577 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5579 = stablehlo.reshape %5470 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %5580 = stablehlo.reshape %5578 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %5581 = stablehlo.concatenate %5579, %5580, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %5582 = stablehlo.reduce(%5581 init: %1) applies stablehlo.add across dimensions = [0] : (tensor<2x1x8xf32>, tensor<f32>) -> tensor<1x8xf32>
    %5583 = stablehlo.convert %5582 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5584 = stablehlo.convert %5583 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5585 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %5586 = stablehlo.broadcast_in_dim %5585, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5587 = stablehlo.multiply %5584, %5586 : tensor<1x8xf32>
    %5588 = stablehlo.convert %5587 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5589 = stablehlo.convert %5588 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5590 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5591 = stablehlo.broadcast_in_dim %5590, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5592 = stablehlo.multiply %5589, %5589 : tensor<1x8xf32>
    %5593 = stablehlo.reduce(%5592 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5594 = stablehlo.divide %5593, %5591 : tensor<1xf32>
    %5595 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5596 = stablehlo.add %5594, %5595 : tensor<1xf32>
    %5597 = stablehlo.rsqrt %5596 : tensor<1xf32>
    %5598 = stablehlo.broadcast_in_dim %5597, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5599 = stablehlo.multiply %5589, %5598 : tensor<1x8xf32>
    %5600 = stablehlo.convert %5599 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5601 = stablehlo.convert %5600 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5602 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5603 = stablehlo.multiply %5601, %5602 : tensor<1x8xf32>
    %5604 = stablehlo.convert %5603 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5605 = stablehlo.convert %5604 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5606 = stablehlo.reshape %5605 : (tensor<1x8xf32>) -> tensor<8xf32>
    %5607 = stablehlo.convert %5606 : (tensor<8xf32>) -> tensor<8xbf16>
    %5608 = stablehlo.convert %arg0 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %5609 = stablehlo.dot_general %5607, %5608, contracting_dims = [0] x [1] : (tensor<8xbf16>, tensor<12x8xbf16>) -> tensor<12xf32>
    %5610 = stablehlo.convert %5609 : (tensor<12xf32>) -> tensor<12xbf16>
    %5611 = stablehlo.convert %5610 : (tensor<12xbf16>) -> tensor<12xf32>
    %5612 = stablehlo.constant dense<0x41F00000> : tensor<f32>
    %5613 = stablehlo.broadcast_in_dim %5612, dims = [] : (tensor<f32>) -> tensor<12xf32>
    %5614 = stablehlo.divide %5611, %5613 : tensor<12xf32>
    %5615 = stablehlo.convert %5614 : (tensor<12xf32>) -> tensor<12xbf16>
    %5616 = stablehlo.convert %5615 : (tensor<12xbf16>) -> tensor<12xf32>
    %5617 = stablehlo.tanh %5616 : tensor<12xf32>
    %5618 = stablehlo.convert %5617 : (tensor<12xf32>) -> tensor<12xbf16>
    %5619 = stablehlo.convert %5618 : (tensor<12xbf16>) -> tensor<12xf32>
    %5620 = stablehlo.multiply %5619, %5613 : tensor<12xf32>
    %5621 = stablehlo.convert %5620 : (tensor<12xf32>) -> tensor<12xbf16>
    %5622 = stablehlo.convert %5621 : (tensor<12xbf16>) -> tensor<12xf32>
    %5623 = stablehlo.reshape %5622 : (tensor<12xf32>) -> tensor<1x12xf32>
    %5624 = stablehlo.constant dense<0> : tensor<i32>
    %5625 = stablehlo.constant dense<2> : tensor<i32>
    %5626 = stablehlo.reshape %4546 : (tensor<2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %5627 = stablehlo.dynamic_update_slice %3754, %5626, %5625, %5624, %5624, %5624, %5624 : (tensor<4x2x4x1x4xf32>, tensor<1x2x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x4x1x4xf32>
    %5628 = stablehlo.reshape %4548 : (tensor<2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %5629 = stablehlo.dynamic_update_slice %3756, %5628, %5625, %5624, %5624, %5624, %5624 : (tensor<4x2x4x1x4xf32>, tensor<1x2x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x4x1x4xf32>
    %5630 = stablehlo.slice %arg97 [3:4] : (tensor<4xi32>) -> tensor<1xi32>
    %5631 = stablehlo.reshape %5630 : (tensor<1xi32>) -> tensor<i32>
    %5632 = stablehlo.slice %arg98 [3:4] : (tensor<4xi32>) -> tensor<1xi32>
    %5633 = stablehlo.reshape %5632 : (tensor<1xi32>) -> tensor<i32>
    %5634 = stablehlo.slice %5627 [3:4, 0:2, 0:4, 0:1, 0:4] : (tensor<4x2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %5635 = stablehlo.reshape %5634 : (tensor<1x2x4x1x4xf32>) -> tensor<2x4x1x4xf32>
    %5636 = stablehlo.slice %5629 [3:4, 0:2, 0:4, 0:1, 0:4] : (tensor<4x2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %5637 = stablehlo.reshape %5636 : (tensor<1x2x4x1x4xf32>) -> tensor<2x4x1x4xf32>
    %5638 = stablehlo.reshape %5631 : (tensor<i32>) -> tensor<1xi32>
    %5639 = stablehlo.reshape %5638 : (tensor<1xi32>) -> tensor<1x1xi32>
    %5640 = "stablehlo.gather"(%arg0, %5639) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<12x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %5641 = stablehlo.constant dense<0x40350000> : tensor<f32>
    %5642 = stablehlo.broadcast_in_dim %5641, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5643 = stablehlo.multiply %5640, %5642 : tensor<1x8xf32>
    %5644 = stablehlo.convert %5643 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5645 = stablehlo.convert %5644 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5646 = stablehlo.constant dense<10> : tensor<i32>
    %5647 = stablehlo.broadcast_in_dim %5646, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %5648 = stablehlo.constant dense<0> : tensor<i32>
    %5649 = stablehlo.broadcast_in_dim %5648, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %5650 = stablehlo.compare GE, %5638, %5649, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %5651 = stablehlo.compare LT, %5638, %5647, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %5652 = stablehlo.select %5650, %5651, %5650 : tensor<1xi1>, tensor<1xi1>
    %5653 = stablehlo.select %5652, %5638, %5649 : tensor<1xi1>, tensor<1xi32>
    %5654 = stablehlo.reshape %5653 : (tensor<1xi32>) -> tensor<1x1xi32>
    %5655 = "stablehlo.gather"(%arg1, %5654) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %5656 = stablehlo.constant dense<0x3FB50000> : tensor<f32>
    %5657 = stablehlo.broadcast_in_dim %5656, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5658 = stablehlo.multiply %5655, %5657 : tensor<1x8xf32>
    %5659 = stablehlo.convert %5658 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5660 = stablehlo.convert %5659 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5661 = stablehlo.convert %5645 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5662 = stablehlo.convert %arg2 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %5663 = stablehlo.dot_general %5661, %5662, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %5664 = stablehlo.convert %5663 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5665 = stablehlo.convert %5664 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5666 = stablehlo.constant dense<0x3EB50000> : tensor<f32>
    %5667 = stablehlo.broadcast_in_dim %5666, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5668 = stablehlo.multiply %5665, %5667 : tensor<1x8xf32>
    %5669 = stablehlo.convert %5668 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5670 = stablehlo.convert %5669 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5671 = stablehlo.reshape %5670 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %5672 = stablehlo.constant dense<0x40000000> : tensor<f32>
    %5673 = stablehlo.broadcast_in_dim %5672, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %5674 = stablehlo.multiply %5671, %5671 : tensor<1x4x2xf32>
    %5675 = stablehlo.reduce(%5674 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x4x2xf32>, tensor<f32>) -> tensor<1x4xf32>
    %5676 = stablehlo.divide %5675, %5673 : tensor<1x4xf32>
    %5677 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %5678 = stablehlo.add %5676, %5677 : tensor<1x4xf32>
    %5679 = stablehlo.rsqrt %5678 : tensor<1x4xf32>
    %5680 = stablehlo.broadcast_in_dim %5679, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<1x4x2xf32>
    %5681 = stablehlo.multiply %5671, %5680 : tensor<1x4x2xf32>
    %5682 = stablehlo.convert %5681 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %5683 = stablehlo.convert %5682 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %5684 = stablehlo.broadcast_in_dim %arg3, dims = [2] : (tensor<2xf32>) -> tensor<1x4x2xf32>
    %5685 = stablehlo.multiply %5683, %5684 : tensor<1x4x2xf32>
    %5686 = stablehlo.convert %5685 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %5687 = stablehlo.convert %5686 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %5688 = stablehlo.reshape %5660 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %5689 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x4x2xf32>
    %5690 = stablehlo.add %5687, %5688 : tensor<1x4x2xf32>
    %5691 = stablehlo.convert %5690 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %5692 = stablehlo.convert %5691 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %5693 = stablehlo.multiply %5692, %5689 : tensor<1x4x2xf32>
    %5694 = stablehlo.convert %5693 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %5695 = stablehlo.convert %5694 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %5696 = stablehlo.multiply %5645, %5645 : tensor<1x8xf32>
    %5697 = stablehlo.convert %5696 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5698 = stablehlo.convert %5697 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5699 = stablehlo.reduce(%5698 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5700 = stablehlo.convert %5699 : (tensor<1xf32>) -> tensor<1xbf16>
    %5701 = stablehlo.convert %5700 : (tensor<1xbf16>) -> tensor<1xf32>
    %5702 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5703 = stablehlo.broadcast_in_dim %5702, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5704 = stablehlo.divide %5701, %5703 : tensor<1xf32>
    %5705 = stablehlo.convert %5704 : (tensor<1xf32>) -> tensor<1xbf16>
    %5706 = stablehlo.convert %5705 : (tensor<1xbf16>) -> tensor<1xf32>
    %5707 = stablehlo.sqrt %5706 : tensor<1xf32>
    %5708 = stablehlo.convert %5707 : (tensor<1xf32>) -> tensor<1xbf16>
    %5709 = stablehlo.convert %5708 : (tensor<1xbf16>) -> tensor<1xf32>
    %5710 = stablehlo.convert %5645 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5711 = stablehlo.convert %arg5 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %5712 = stablehlo.dot_general %5710, %5711, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %5713 = stablehlo.convert %5712 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5714 = stablehlo.convert %5713 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5715 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5716 = stablehlo.broadcast_in_dim %5715, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5717 = stablehlo.multiply %5714, %5714 : tensor<1x8xf32>
    %5718 = stablehlo.convert %5717 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5719 = stablehlo.convert %5718 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5720 = stablehlo.reduce(%5719 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5721 = stablehlo.convert %5720 : (tensor<1xf32>) -> tensor<1xbf16>
    %5722 = stablehlo.convert %5721 : (tensor<1xbf16>) -> tensor<1xf32>
    %5723 = stablehlo.divide %5722, %5716 : tensor<1xf32>
    %5724 = stablehlo.convert %5723 : (tensor<1xf32>) -> tensor<1xbf16>
    %5725 = stablehlo.convert %5724 : (tensor<1xbf16>) -> tensor<1xf32>
    %5726 = stablehlo.sqrt %5725 : tensor<1xf32>
    %5727 = stablehlo.convert %5726 : (tensor<1xf32>) -> tensor<1xbf16>
    %5728 = stablehlo.convert %5727 : (tensor<1xbf16>) -> tensor<1xf32>
    %5729 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5730 = stablehlo.compare GT, %5728, %5729, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %5731 = stablehlo.select %5730, %5728, %5729 : tensor<1xi1>, tensor<1xf32>
    %5732 = stablehlo.convert %5731 : (tensor<1xf32>) -> tensor<1xbf16>
    %5733 = stablehlo.convert %5732 : (tensor<1xbf16>) -> tensor<1xf32>
    %5734 = stablehlo.divide %5709, %5733 : tensor<1xf32>
    %5735 = stablehlo.convert %5734 : (tensor<1xf32>) -> tensor<1xbf16>
    %5736 = stablehlo.convert %5735 : (tensor<1xbf16>) -> tensor<1xf32>
    %5737 = stablehlo.broadcast_in_dim %5736, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5738 = stablehlo.multiply %5714, %5737 : tensor<1x8xf32>
    %5739 = stablehlo.convert %5738 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5740 = stablehlo.convert %5739 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5741 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5742 = stablehlo.broadcast_in_dim %5741, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5743 = stablehlo.multiply %5645, %5645 : tensor<1x8xf32>
    %5744 = stablehlo.reduce(%5743 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5745 = stablehlo.divide %5744, %5742 : tensor<1xf32>
    %5746 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5747 = stablehlo.add %5745, %5746 : tensor<1xf32>
    %5748 = stablehlo.rsqrt %5747 : tensor<1xf32>
    %5749 = stablehlo.broadcast_in_dim %5748, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5750 = stablehlo.multiply %5645, %5749 : tensor<1x8xf32>
    %5751 = stablehlo.convert %5750 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5752 = stablehlo.convert %5751 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5753 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5754 = stablehlo.multiply %5752, %5753 : tensor<1x8xf32>
    %5755 = stablehlo.convert %5754 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5756 = stablehlo.convert %5755 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5757 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5758 = stablehlo.divide %5756, %5757 : tensor<1x8xf32>
    %5759 = stablehlo.convert %5758 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5760 = stablehlo.convert %5759 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5761 = stablehlo.convert %5760 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5762 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %5763 = stablehlo.dot_general %5761, %5762, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %5764 = stablehlo.convert %5763 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5765 = stablehlo.convert %5764 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5766 = stablehlo.tanh %5765 : tensor<1x2xf32>
    %5767 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %5768 = stablehlo.broadcast_in_dim %5767, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %5769 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %5770 = stablehlo.broadcast_in_dim %5769, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %5771 = stablehlo.compare GT, %arg11, %5768, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %5772 = stablehlo.select %5771, %5768, %arg11 : tensor<4x2xi1>, tensor<4x2xf32>
    %5773 = stablehlo.compare LT, %5772, %5770, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %5774 = stablehlo.select %5773, %5770, %5772 : tensor<4x2xi1>, tensor<4x2xf32>
    %5775 = stablehlo.dot_general %5766, %5774, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %5776 = stablehlo.reshape %5775 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %5777 = stablehlo.transpose %5776, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %5778 = stablehlo.reshape %5645 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %5779 = stablehlo.reshape %5740 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %5780 = stablehlo.concatenate %5778, %5779, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %5781 = stablehlo.transpose %5780, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %5782 = stablehlo.dot_general %5781, %5777, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %5783 = stablehlo.transpose %5782, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %5784 = stablehlo.add %5780, %5783 : tensor<2x1x8xf32>
    %5785 = stablehlo.convert %5784 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %5786 = stablehlo.convert %5785 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %5787 = stablehlo.slice %5786 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %5788 = stablehlo.reshape %5787 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %5789 = stablehlo.slice %5786 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %5790 = stablehlo.reshape %5789 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %5791 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5792 = stablehlo.broadcast_in_dim %5791, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5793 = stablehlo.multiply %5788, %5788 : tensor<1x8xf32>
    %5794 = stablehlo.reduce(%5793 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5795 = stablehlo.divide %5794, %5792 : tensor<1xf32>
    %5796 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5797 = stablehlo.add %5795, %5796 : tensor<1xf32>
    %5798 = stablehlo.rsqrt %5797 : tensor<1xf32>
    %5799 = stablehlo.broadcast_in_dim %5798, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5800 = stablehlo.multiply %5788, %5799 : tensor<1x8xf32>
    %5801 = stablehlo.convert %5800 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5802 = stablehlo.convert %5801 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5803 = stablehlo.broadcast_in_dim %arg15, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5804 = stablehlo.multiply %5802, %5803 : tensor<1x8xf32>
    %5805 = stablehlo.convert %5804 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5806 = stablehlo.convert %5805 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5807 = stablehlo.convert %5806 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5808 = stablehlo.convert %arg12 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %5809 = stablehlo.dot_general %5807, %5808, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %5810 = stablehlo.convert %5809 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5811 = stablehlo.convert %5810 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %5812 = stablehlo.convert %5811 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %5813 = stablehlo.convert %arg13 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %5814 = stablehlo.dot_general %5812, %5813, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %5815 = stablehlo.convert %5814 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5816 = stablehlo.convert %5815 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5817 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5818 = stablehlo.broadcast_in_dim %5817, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5819 = stablehlo.multiply %5816, %5816 : tensor<1x8xf32>
    %5820 = stablehlo.reduce(%5819 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5821 = stablehlo.divide %5820, %5818 : tensor<1xf32>
    %5822 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5823 = stablehlo.add %5821, %5822 : tensor<1xf32>
    %5824 = stablehlo.rsqrt %5823 : tensor<1xf32>
    %5825 = stablehlo.broadcast_in_dim %5824, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5826 = stablehlo.multiply %5816, %5825 : tensor<1x8xf32>
    %5827 = stablehlo.convert %5826 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5828 = stablehlo.convert %5827 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5829 = stablehlo.broadcast_in_dim %arg14, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5830 = stablehlo.multiply %5828, %5829 : tensor<1x8xf32>
    %5831 = stablehlo.convert %5830 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5832 = stablehlo.convert %5831 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5833 = stablehlo.add %5806, %5832 : tensor<1x8xf32>
    %5834 = stablehlo.convert %5833 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5835 = stablehlo.convert %5834 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5836 = stablehlo.reshape %5633 : (tensor<i32>) -> tensor<1xi32>
    %5837 = stablehlo.convert %5806 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5838 = stablehlo.convert %arg19 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %5839 = stablehlo.dot_general %5837, %5838, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %5840 = stablehlo.convert %5839 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5841 = stablehlo.convert %5840 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5842 = stablehlo.reshape %5841 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %5843 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %5844 = stablehlo.broadcast_in_dim %5843, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5845 = stablehlo.multiply %5842, %5842 : tensor<1x2x4xf32>
    %5846 = stablehlo.reduce(%5845 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %5847 = stablehlo.divide %5846, %5844 : tensor<1x2xf32>
    %5848 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %5849 = stablehlo.add %5847, %5848 : tensor<1x2xf32>
    %5850 = stablehlo.rsqrt %5849 : tensor<1x2xf32>
    %5851 = stablehlo.broadcast_in_dim %5850, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %5852 = stablehlo.multiply %5842, %5851 : tensor<1x2x4xf32>
    %5853 = stablehlo.convert %5852 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %5854 = stablehlo.convert %5853 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %5855 = stablehlo.broadcast_in_dim %arg23, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %5856 = stablehlo.multiply %5854, %5855 : tensor<1x2x4xf32>
    %5857 = stablehlo.convert %5856 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %5858 = stablehlo.convert %5857 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %5859 = stablehlo.reshape %5633 : (tensor<i32>) -> tensor<1xi32>
    %5860 = stablehlo.reshape %5859 : (tensor<1xi32>) -> tensor<1x1xi32>
    %5861 = "stablehlo.gather"(%9, %5860) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %5862 = "stablehlo.gather"(%10, %5860) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %5863 = stablehlo.broadcast_in_dim %5861, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %5864 = stablehlo.broadcast_in_dim %5862, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %5865 = stablehlo.slice %5858 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %5866 = stablehlo.slice %5858 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %5867 = stablehlo.negate %5866 : tensor<1x2x2xf32>
    %5868 = stablehlo.concatenate %5867, %5865, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %5869 = stablehlo.multiply %5858, %5863 : tensor<1x2x4xf32>
    %5870 = stablehlo.multiply %5868, %5864 : tensor<1x2x4xf32>
    %5871 = stablehlo.add %5869, %5870 : tensor<1x2x4xf32>
    %5872 = stablehlo.convert %5871 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %5873 = stablehlo.convert %5872 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %5874 = stablehlo.convert %5806 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5875 = stablehlo.convert %arg20 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %5876 = stablehlo.dot_general %5874, %5875, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %5877 = stablehlo.convert %5876 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %5878 = stablehlo.convert %5877 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %5879 = stablehlo.reshape %5878 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %5880 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %5881 = stablehlo.broadcast_in_dim %5880, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %5882 = stablehlo.multiply %5879, %5879 : tensor<1x1x4xf32>
    %5883 = stablehlo.reduce(%5882 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %5884 = stablehlo.divide %5883, %5881 : tensor<1x1xf32>
    %5885 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %5886 = stablehlo.add %5884, %5885 : tensor<1x1xf32>
    %5887 = stablehlo.rsqrt %5886 : tensor<1x1xf32>
    %5888 = stablehlo.broadcast_in_dim %5887, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %5889 = stablehlo.multiply %5879, %5888 : tensor<1x1x4xf32>
    %5890 = stablehlo.convert %5889 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %5891 = stablehlo.convert %5890 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %5892 = stablehlo.broadcast_in_dim %arg24, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %5893 = stablehlo.multiply %5891, %5892 : tensor<1x1x4xf32>
    %5894 = stablehlo.convert %5893 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %5895 = stablehlo.convert %5894 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %5896 = stablehlo.reshape %5836 : (tensor<1xi32>) -> tensor<1x1xi32>
    %5897 = "stablehlo.gather"(%9, %5896) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %5898 = "stablehlo.gather"(%10, %5896) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %5899 = stablehlo.broadcast_in_dim %5897, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %5900 = stablehlo.broadcast_in_dim %5898, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %5901 = stablehlo.slice %5895 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %5902 = stablehlo.slice %5895 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %5903 = stablehlo.negate %5902 : tensor<1x1x2xf32>
    %5904 = stablehlo.concatenate %5903, %5901, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %5905 = stablehlo.multiply %5895, %5899 : tensor<1x1x4xf32>
    %5906 = stablehlo.multiply %5904, %5900 : tensor<1x1x4xf32>
    %5907 = stablehlo.add %5905, %5906 : tensor<1x1x4xf32>
    %5908 = stablehlo.convert %5907 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %5909 = stablehlo.convert %5908 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %5910 = stablehlo.convert %5806 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5911 = stablehlo.convert %arg21 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %5912 = stablehlo.dot_general %5910, %5911, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %5913 = stablehlo.convert %5912 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %5914 = stablehlo.convert %5913 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %5915 = stablehlo.reshape %5914 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %5916 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %5917 = stablehlo.broadcast_in_dim %5916, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %5918 = stablehlo.multiply %5915, %5915 : tensor<1x1x4xf32>
    %5919 = stablehlo.reduce(%5918 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %5920 = stablehlo.divide %5919, %5917 : tensor<1x1xf32>
    %5921 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %5922 = stablehlo.add %5920, %5921 : tensor<1x1xf32>
    %5923 = stablehlo.rsqrt %5922 : tensor<1x1xf32>
    %5924 = stablehlo.broadcast_in_dim %5923, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %5925 = stablehlo.multiply %5915, %5924 : tensor<1x1x4xf32>
    %5926 = stablehlo.convert %5925 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %5927 = stablehlo.convert %5926 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %5928 = stablehlo.constant dense<0> : tensor<i32>
    %5929 = stablehlo.constant dense<0> : tensor<i32>
    %5930 = stablehlo.reshape %5909 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %5931 = stablehlo.dynamic_update_slice %5635, %5930, %5928, %5633, %5929, %5929 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %5932 = stablehlo.reshape %5927 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %5933 = stablehlo.dynamic_update_slice %5637, %5932, %5928, %5633, %5929, %5929 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %5934 = stablehlo.slice %5931 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %5935 = stablehlo.reshape %5934 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %5936 = stablehlo.slice %5933 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %5937 = stablehlo.reshape %5936 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %5938 = stablehlo.reshape %5873 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %5939 = stablehlo.dot_general %5938, %5935, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %5940 = stablehlo.iota dim = 0 : tensor<4xi32>
    %5941 = stablehlo.broadcast_in_dim %5633, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %5942 = stablehlo.compare LE, %5940, %5941, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %5943 = stablehlo.constant dense<1> : tensor<i32>
    %5944 = stablehlo.subtract %5633, %5943 : tensor<i32>
    %5945 = stablehlo.broadcast_in_dim %5944, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %5946 = stablehlo.compare GE, %5940, %5945, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %5947 = stablehlo.select %5942, %5946, %5942 : tensor<4xi1>, tensor<4xi1>
    %5948 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %5949 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %5950 = stablehlo.select %5947, %5948, %5949 : tensor<4xi1>, tensor<4xf32>
    %5951 = stablehlo.broadcast_in_dim %5950, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %5952 = stablehlo.add %5939, %5951 : tensor<1x1x2x4xf32>
    %5953 = stablehlo.reduce(%5952 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %5954 = stablehlo.broadcast_in_dim %5953, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %5955 = stablehlo.subtract %5952, %5954 : tensor<1x1x2x4xf32>
    %5956 = stablehlo.exponential %5955 : tensor<1x1x2x4xf32>
    %5957 = stablehlo.reduce(%5956 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %5958 = stablehlo.broadcast_in_dim %5957, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %5959 = stablehlo.divide %5956, %5958 : tensor<1x1x2x4xf32>
    %5960 = stablehlo.dot_general %5959, %5937, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %5961 = stablehlo.transpose %5960, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %5962 = stablehlo.reshape %5961 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %5963 = stablehlo.convert %5962 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5964 = stablehlo.convert %5963 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5965 = stablehlo.convert %5964 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5966 = stablehlo.convert %arg22 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %5967 = stablehlo.dot_general %5965, %5966, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %5968 = stablehlo.convert %5967 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5969 = stablehlo.convert %5968 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5970 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5971 = stablehlo.broadcast_in_dim %5970, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5972 = stablehlo.multiply %5969, %5969 : tensor<1x8xf32>
    %5973 = stablehlo.reduce(%5972 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %5974 = stablehlo.divide %5973, %5971 : tensor<1xf32>
    %5975 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5976 = stablehlo.add %5974, %5975 : tensor<1xf32>
    %5977 = stablehlo.rsqrt %5976 : tensor<1xf32>
    %5978 = stablehlo.broadcast_in_dim %5977, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %5979 = stablehlo.multiply %5969, %5978 : tensor<1x8xf32>
    %5980 = stablehlo.convert %5979 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5981 = stablehlo.convert %5980 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5982 = stablehlo.broadcast_in_dim %arg16, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %5983 = stablehlo.multiply %5981, %5982 : tensor<1x8xf32>
    %5984 = stablehlo.convert %5983 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5985 = stablehlo.convert %5984 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5986 = stablehlo.add %5788, %5985 : tensor<1x8xf32>
    %5987 = stablehlo.convert %5986 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5988 = stablehlo.convert %5987 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5989 = stablehlo.add %5988, %5835 : tensor<1x8xf32>
    %5990 = stablehlo.convert %5989 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5991 = stablehlo.convert %5990 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5992 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %5993 = stablehlo.multiply %5991, %5992 : tensor<1x8xf32>
    %5994 = stablehlo.convert %5993 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %5995 = stablehlo.convert %5994 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %5996 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %5997 = stablehlo.broadcast_in_dim %5996, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %5998 = stablehlo.multiply %5995, %5995 : tensor<1x8xf32>
    %5999 = stablehlo.reduce(%5998 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6000 = stablehlo.divide %5999, %5997 : tensor<1xf32>
    %6001 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6002 = stablehlo.add %6000, %6001 : tensor<1xf32>
    %6003 = stablehlo.rsqrt %6002 : tensor<1xf32>
    %6004 = stablehlo.broadcast_in_dim %6003, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6005 = stablehlo.multiply %5995, %6004 : tensor<1x8xf32>
    %6006 = stablehlo.convert %6005 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6007 = stablehlo.convert %6006 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6008 = stablehlo.broadcast_in_dim %arg17, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6009 = stablehlo.multiply %6007, %6008 : tensor<1x8xf32>
    %6010 = stablehlo.convert %6009 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6011 = stablehlo.convert %6010 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6012 = stablehlo.convert %6011 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6013 = stablehlo.convert %arg25 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %6014 = stablehlo.dot_general %6012, %6013, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %6015 = stablehlo.convert %6014 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6016 = stablehlo.convert %6015 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6017 = stablehlo.convert %6011 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6018 = stablehlo.convert %arg26 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %6019 = stablehlo.dot_general %6017, %6018, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %6020 = stablehlo.convert %6019 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6021 = stablehlo.convert %6020 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6022 = stablehlo.constant dense<0x41400000> : tensor<f32>
    %6023 = stablehlo.broadcast_in_dim %6022, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6024 = stablehlo.reduce(%6016 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %6025 = stablehlo.divide %6024, %6023 : tensor<1xf32>
    %6026 = stablehlo.convert %6025 : (tensor<1xf32>) -> tensor<1xbf16>
    %6027 = stablehlo.convert %6026 : (tensor<1xbf16>) -> tensor<1xf32>
    %6028 = stablehlo.broadcast_in_dim %6027, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %6029 = stablehlo.subtract %6016, %6028 : tensor<1x12xf32>
    %6030 = stablehlo.convert %6029 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6031 = stablehlo.convert %6030 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6032 = stablehlo.multiply %6031, %6031 : tensor<1x12xf32>
    %6033 = stablehlo.convert %6032 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6034 = stablehlo.convert %6033 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6035 = stablehlo.reduce(%6034 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %6036 = stablehlo.divide %6035, %6023 : tensor<1xf32>
    %6037 = stablehlo.convert %6036 : (tensor<1xf32>) -> tensor<1xbf16>
    %6038 = stablehlo.convert %6037 : (tensor<1xbf16>) -> tensor<1xf32>
    %6039 = stablehlo.sqrt %6038 : tensor<1xf32>
    %6040 = stablehlo.convert %6039 : (tensor<1xf32>) -> tensor<1xbf16>
    %6041 = stablehlo.convert %6040 : (tensor<1xbf16>) -> tensor<1xf32>
    %6042 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %6043 = stablehlo.broadcast_in_dim %6042, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6044 = stablehlo.multiply %6041, %6043 : tensor<1xf32>
    %6045 = stablehlo.convert %6044 : (tensor<1xf32>) -> tensor<1xbf16>
    %6046 = stablehlo.convert %6045 : (tensor<1xbf16>) -> tensor<1xf32>
    %6047 = stablehlo.add %6027, %6046 : tensor<1xf32>
    %6048 = stablehlo.convert %6047 : (tensor<1xf32>) -> tensor<1xbf16>
    %6049 = stablehlo.convert %6048 : (tensor<1xbf16>) -> tensor<1xf32>
    %6050 = stablehlo.broadcast_in_dim %6049, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %6051 = stablehlo.subtract %6016, %6050 : tensor<1x12xf32>
    %6052 = stablehlo.convert %6051 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6053 = stablehlo.convert %6052 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6054 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6055 = stablehlo.compare GT, %6053, %6054, FLOAT : (tensor<1x12xf32>, tensor<1x12xf32>) -> tensor<1x12xi1>
    %6056 = stablehlo.select %6055, %6053, %6054 : tensor<1x12xi1>, tensor<1x12xf32>
    %6057 = stablehlo.convert %6056 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6058 = stablehlo.convert %6057 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6059 = stablehlo.constant dense<0x3F4C0000> : tensor<f32>
    %6060 = stablehlo.broadcast_in_dim %6059, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6061 = stablehlo.constant dense<0x3D370000> : tensor<f32>
    %6062 = stablehlo.broadcast_in_dim %6061, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6063 = stablehlo.multiply %6058, %6058 : tensor<1x12xf32>
    %6064 = stablehlo.multiply %6063, %6058 : tensor<1x12xf32>
    %6065 = stablehlo.convert %6064 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6066 = stablehlo.convert %6065 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6067 = stablehlo.multiply %6062, %6066 : tensor<1x12xf32>
    %6068 = stablehlo.convert %6067 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6069 = stablehlo.convert %6068 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6070 = stablehlo.add %6058, %6069 : tensor<1x12xf32>
    %6071 = stablehlo.convert %6070 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6072 = stablehlo.convert %6071 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6073 = stablehlo.multiply %6060, %6072 : tensor<1x12xf32>
    %6074 = stablehlo.convert %6073 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6075 = stablehlo.convert %6074 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6076 = stablehlo.tanh %6075 : tensor<1x12xf32>
    %6077 = stablehlo.convert %6076 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6078 = stablehlo.convert %6077 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6079 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %6080 = stablehlo.broadcast_in_dim %6079, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6081 = stablehlo.multiply %6080, %6058 : tensor<1x12xf32>
    %6082 = stablehlo.convert %6081 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6083 = stablehlo.convert %6082 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6084 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6085 = stablehlo.add %6084, %6078 : tensor<1x12xf32>
    %6086 = stablehlo.convert %6085 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6087 = stablehlo.convert %6086 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6088 = stablehlo.multiply %6083, %6087 : tensor<1x12xf32>
    %6089 = stablehlo.convert %6088 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6090 = stablehlo.convert %6089 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6091 = stablehlo.multiply %6090, %6021 : tensor<1x12xf32>
    %6092 = stablehlo.convert %6091 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6093 = stablehlo.convert %6092 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6094 = stablehlo.convert %6093 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6095 = stablehlo.convert %arg27 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %6096 = stablehlo.dot_general %6094, %6095, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %6097 = stablehlo.convert %6096 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6098 = stablehlo.convert %6097 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6099 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6100 = stablehlo.broadcast_in_dim %6099, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6101 = stablehlo.multiply %6098, %6098 : tensor<1x8xf32>
    %6102 = stablehlo.reduce(%6101 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6103 = stablehlo.divide %6102, %6100 : tensor<1xf32>
    %6104 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6105 = stablehlo.add %6103, %6104 : tensor<1xf32>
    %6106 = stablehlo.rsqrt %6105 : tensor<1xf32>
    %6107 = stablehlo.broadcast_in_dim %6106, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6108 = stablehlo.multiply %6098, %6107 : tensor<1x8xf32>
    %6109 = stablehlo.convert %6108 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6110 = stablehlo.convert %6109 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6111 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6112 = stablehlo.multiply %6110, %6111 : tensor<1x8xf32>
    %6113 = stablehlo.convert %6112 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6114 = stablehlo.convert %6113 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6115 = stablehlo.add %5995, %6114 : tensor<1x8xf32>
    %6116 = stablehlo.convert %6115 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6117 = stablehlo.convert %6116 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6118 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6119 = stablehlo.broadcast_in_dim %6118, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6120 = stablehlo.multiply %6117, %6117 : tensor<1x8xf32>
    %6121 = stablehlo.reduce(%6120 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6122 = stablehlo.divide %6121, %6119 : tensor<1xf32>
    %6123 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6124 = stablehlo.add %6122, %6123 : tensor<1xf32>
    %6125 = stablehlo.rsqrt %6124 : tensor<1xf32>
    %6126 = stablehlo.broadcast_in_dim %6125, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6127 = stablehlo.multiply %6117, %6126 : tensor<1x8xf32>
    %6128 = stablehlo.convert %6127 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6129 = stablehlo.convert %6128 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6130 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6131 = stablehlo.multiply %6129, %6130 : tensor<1x8xf32>
    %6132 = stablehlo.convert %6131 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6133 = stablehlo.convert %6132 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6134 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %6135 = stablehlo.divide %6133, %6134 : tensor<1x8xf32>
    %6136 = stablehlo.convert %6135 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6137 = stablehlo.convert %6136 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6138 = stablehlo.convert %6137 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6139 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6140 = stablehlo.dot_general %6138, %6139, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6141 = stablehlo.convert %6140 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6142 = stablehlo.convert %6141 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6143 = stablehlo.tanh %6142 : tensor<1x2xf32>
    %6144 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %6145 = stablehlo.broadcast_in_dim %6144, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %6146 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %6147 = stablehlo.broadcast_in_dim %6146, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %6148 = stablehlo.compare GT, %arg8, %6145, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %6149 = stablehlo.select %6148, %6145, %arg8 : tensor<2x2xi1>, tensor<2x2xf32>
    %6150 = stablehlo.compare LT, %6149, %6147, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %6151 = stablehlo.select %6150, %6147, %6149 : tensor<2x2xi1>, tensor<2x2xf32>
    %6152 = stablehlo.dot_general %6143, %6151, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %6153 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6154 = stablehlo.add %6152, %6153 : tensor<1x2xf32>
    %6155 = stablehlo.subtract %6117, %5788 : tensor<1x8xf32>
    %6156 = stablehlo.convert %6155 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6157 = stablehlo.convert %6156 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6158 = stablehlo.slice %6154 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %6159 = stablehlo.broadcast_in_dim %6158, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %6160 = stablehlo.multiply %6157, %6159 : tensor<1x8xf32>
    %6161 = stablehlo.convert %6160 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6162 = stablehlo.convert %6161 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6163 = stablehlo.add %5788, %6162 : tensor<1x8xf32>
    %6164 = stablehlo.convert %6163 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6165 = stablehlo.convert %6164 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6166 = stablehlo.slice %6154 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %6167 = stablehlo.broadcast_in_dim %6166, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %6168 = stablehlo.multiply %6157, %6167 : tensor<1x8xf32>
    %6169 = stablehlo.convert %6168 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6170 = stablehlo.convert %6169 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6171 = stablehlo.add %5790, %6170 : tensor<1x8xf32>
    %6172 = stablehlo.convert %6171 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6173 = stablehlo.convert %6172 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6174 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6175 = stablehlo.multiply %6165, %6174 : tensor<1x8xf32>
    %6176 = stablehlo.convert %6175 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6177 = stablehlo.convert %6176 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6178 = stablehlo.slice %5695 [0:1, 0:1, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %6179 = stablehlo.reshape %6178 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %6180 = stablehlo.convert %6177 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6181 = stablehlo.convert %arg28 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6182 = stablehlo.dot_general %6180, %6181, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6183 = stablehlo.convert %6182 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6184 = stablehlo.convert %6183 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6185 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %6186 = stablehlo.broadcast_in_dim %6185, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6187 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %6188 = stablehlo.broadcast_in_dim %6187, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6189 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %6190 = stablehlo.broadcast_in_dim %6189, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6191 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %6192 = stablehlo.broadcast_in_dim %6191, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6193 = stablehlo.multiply %6184, %6184 : tensor<1x2xf32>
    %6194 = stablehlo.multiply %6193, %6184 : tensor<1x2xf32>
    %6195 = stablehlo.multiply %6188, %6194 : tensor<1x2xf32>
    %6196 = stablehlo.add %6184, %6195 : tensor<1x2xf32>
    %6197 = stablehlo.multiply %6186, %6196 : tensor<1x2xf32>
    %6198 = stablehlo.tanh %6197 : tensor<1x2xf32>
    %6199 = stablehlo.multiply %6190, %6184 : tensor<1x2xf32>
    %6200 = stablehlo.add %6192, %6198 : tensor<1x2xf32>
    %6201 = stablehlo.multiply %6199, %6200 : tensor<1x2xf32>
    %6202 = stablehlo.multiply %6201, %6179 : tensor<1x2xf32>
    %6203 = stablehlo.convert %6202 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6204 = stablehlo.convert %6203 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6205 = stablehlo.convert %6204 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6206 = stablehlo.convert %arg29 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %6207 = stablehlo.dot_general %6205, %6206, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %6208 = stablehlo.convert %6207 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6209 = stablehlo.convert %6208 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6210 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6211 = stablehlo.broadcast_in_dim %6210, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6212 = stablehlo.multiply %6209, %6209 : tensor<1x8xf32>
    %6213 = stablehlo.reduce(%6212 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6214 = stablehlo.divide %6213, %6211 : tensor<1xf32>
    %6215 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6216 = stablehlo.add %6214, %6215 : tensor<1xf32>
    %6217 = stablehlo.rsqrt %6216 : tensor<1xf32>
    %6218 = stablehlo.broadcast_in_dim %6217, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6219 = stablehlo.multiply %6209, %6218 : tensor<1x8xf32>
    %6220 = stablehlo.convert %6219 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6221 = stablehlo.convert %6220 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6222 = stablehlo.broadcast_in_dim %arg30, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6223 = stablehlo.multiply %6221, %6222 : tensor<1x8xf32>
    %6224 = stablehlo.convert %6223 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6225 = stablehlo.convert %6224 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6226 = stablehlo.add %6173, %6225 : tensor<1x8xf32>
    %6227 = stablehlo.convert %6226 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6228 = stablehlo.convert %6227 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6229 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6230 = stablehlo.broadcast_in_dim %6229, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6231 = stablehlo.multiply %6165, %6165 : tensor<1x8xf32>
    %6232 = stablehlo.reduce(%6231 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6233 = stablehlo.divide %6232, %6230 : tensor<1xf32>
    %6234 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6235 = stablehlo.add %6233, %6234 : tensor<1xf32>
    %6236 = stablehlo.rsqrt %6235 : tensor<1xf32>
    %6237 = stablehlo.broadcast_in_dim %6236, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6238 = stablehlo.multiply %6165, %6237 : tensor<1x8xf32>
    %6239 = stablehlo.convert %6238 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6240 = stablehlo.convert %6239 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6241 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6242 = stablehlo.multiply %6240, %6241 : tensor<1x8xf32>
    %6243 = stablehlo.convert %6242 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6244 = stablehlo.convert %6243 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6245 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %6246 = stablehlo.divide %6244, %6245 : tensor<1x8xf32>
    %6247 = stablehlo.convert %6246 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6248 = stablehlo.convert %6247 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6249 = stablehlo.convert %6248 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6250 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6251 = stablehlo.dot_general %6249, %6250, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6252 = stablehlo.convert %6251 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6253 = stablehlo.convert %6252 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6254 = stablehlo.tanh %6253 : tensor<1x2xf32>
    %6255 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %6256 = stablehlo.broadcast_in_dim %6255, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %6257 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %6258 = stablehlo.broadcast_in_dim %6257, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %6259 = stablehlo.compare GT, %arg35, %6256, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %6260 = stablehlo.select %6259, %6256, %arg35 : tensor<4x2xi1>, tensor<4x2xf32>
    %6261 = stablehlo.compare LT, %6260, %6258, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %6262 = stablehlo.select %6261, %6258, %6260 : tensor<4x2xi1>, tensor<4x2xf32>
    %6263 = stablehlo.dot_general %6254, %6262, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %6264 = stablehlo.reshape %6263 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %6265 = stablehlo.transpose %6264, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %6266 = stablehlo.reshape %6165 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %6267 = stablehlo.reshape %6228 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %6268 = stablehlo.concatenate %6266, %6267, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %6269 = stablehlo.transpose %6268, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %6270 = stablehlo.dot_general %6269, %6265, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %6271 = stablehlo.transpose %6270, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %6272 = stablehlo.add %6268, %6271 : tensor<2x1x8xf32>
    %6273 = stablehlo.convert %6272 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %6274 = stablehlo.convert %6273 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %6275 = stablehlo.slice %6274 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %6276 = stablehlo.reshape %6275 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %6277 = stablehlo.slice %6274 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %6278 = stablehlo.reshape %6277 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %6279 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6280 = stablehlo.broadcast_in_dim %6279, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6281 = stablehlo.multiply %6276, %6276 : tensor<1x8xf32>
    %6282 = stablehlo.reduce(%6281 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6283 = stablehlo.divide %6282, %6280 : tensor<1xf32>
    %6284 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6285 = stablehlo.add %6283, %6284 : tensor<1xf32>
    %6286 = stablehlo.rsqrt %6285 : tensor<1xf32>
    %6287 = stablehlo.broadcast_in_dim %6286, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6288 = stablehlo.multiply %6276, %6287 : tensor<1x8xf32>
    %6289 = stablehlo.convert %6288 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6290 = stablehlo.convert %6289 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6291 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6292 = stablehlo.multiply %6290, %6291 : tensor<1x8xf32>
    %6293 = stablehlo.convert %6292 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6294 = stablehlo.convert %6293 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6295 = stablehlo.convert %6294 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6296 = stablehlo.convert %arg36 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6297 = stablehlo.dot_general %6295, %6296, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6298 = stablehlo.convert %6297 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6299 = stablehlo.convert %6298 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6300 = stablehlo.convert %6299 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6301 = stablehlo.convert %arg37 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %6302 = stablehlo.dot_general %6300, %6301, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %6303 = stablehlo.convert %6302 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6304 = stablehlo.convert %6303 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6305 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6306 = stablehlo.broadcast_in_dim %6305, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6307 = stablehlo.multiply %6304, %6304 : tensor<1x8xf32>
    %6308 = stablehlo.reduce(%6307 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6309 = stablehlo.divide %6308, %6306 : tensor<1xf32>
    %6310 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6311 = stablehlo.add %6309, %6310 : tensor<1xf32>
    %6312 = stablehlo.rsqrt %6311 : tensor<1xf32>
    %6313 = stablehlo.broadcast_in_dim %6312, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6314 = stablehlo.multiply %6304, %6313 : tensor<1x8xf32>
    %6315 = stablehlo.convert %6314 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6316 = stablehlo.convert %6315 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6317 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6318 = stablehlo.multiply %6316, %6317 : tensor<1x8xf32>
    %6319 = stablehlo.convert %6318 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6320 = stablehlo.convert %6319 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6321 = stablehlo.add %6294, %6320 : tensor<1x8xf32>
    %6322 = stablehlo.convert %6321 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6323 = stablehlo.convert %6322 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6324 = stablehlo.reshape %5633 : (tensor<i32>) -> tensor<1xi32>
    %6325 = stablehlo.convert %6294 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6326 = stablehlo.convert %arg43 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %6327 = stablehlo.dot_general %6325, %6326, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %6328 = stablehlo.convert %6327 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6329 = stablehlo.convert %6328 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6330 = stablehlo.reshape %6329 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %6331 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %6332 = stablehlo.broadcast_in_dim %6331, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6333 = stablehlo.multiply %6330, %6330 : tensor<1x2x4xf32>
    %6334 = stablehlo.reduce(%6333 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %6335 = stablehlo.divide %6334, %6332 : tensor<1x2xf32>
    %6336 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6337 = stablehlo.add %6335, %6336 : tensor<1x2xf32>
    %6338 = stablehlo.rsqrt %6337 : tensor<1x2xf32>
    %6339 = stablehlo.broadcast_in_dim %6338, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %6340 = stablehlo.multiply %6330, %6339 : tensor<1x2x4xf32>
    %6341 = stablehlo.convert %6340 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %6342 = stablehlo.convert %6341 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %6343 = stablehlo.broadcast_in_dim %arg47, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %6344 = stablehlo.multiply %6342, %6343 : tensor<1x2x4xf32>
    %6345 = stablehlo.convert %6344 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %6346 = stablehlo.convert %6345 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %6347 = stablehlo.reshape %5633 : (tensor<i32>) -> tensor<1xi32>
    %6348 = stablehlo.reshape %6347 : (tensor<1xi32>) -> tensor<1x1xi32>
    %6349 = "stablehlo.gather"(%7, %6348) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %6350 = "stablehlo.gather"(%8, %6348) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %6351 = stablehlo.broadcast_in_dim %6349, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %6352 = stablehlo.broadcast_in_dim %6350, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %6353 = stablehlo.slice %6346 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %6354 = stablehlo.slice %6346 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %6355 = stablehlo.negate %6354 : tensor<1x2x2xf32>
    %6356 = stablehlo.concatenate %6355, %6353, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %6357 = stablehlo.multiply %6346, %6351 : tensor<1x2x4xf32>
    %6358 = stablehlo.multiply %6356, %6352 : tensor<1x2x4xf32>
    %6359 = stablehlo.add %6357, %6358 : tensor<1x2x4xf32>
    %6360 = stablehlo.convert %6359 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %6361 = stablehlo.convert %6360 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %6362 = stablehlo.convert %6294 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6363 = stablehlo.convert %arg44 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %6364 = stablehlo.dot_general %6362, %6363, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %6365 = stablehlo.convert %6364 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %6366 = stablehlo.convert %6365 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %6367 = stablehlo.reshape %6366 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %6368 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %6369 = stablehlo.broadcast_in_dim %6368, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %6370 = stablehlo.multiply %6367, %6367 : tensor<1x1x4xf32>
    %6371 = stablehlo.reduce(%6370 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %6372 = stablehlo.divide %6371, %6369 : tensor<1x1xf32>
    %6373 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %6374 = stablehlo.add %6372, %6373 : tensor<1x1xf32>
    %6375 = stablehlo.rsqrt %6374 : tensor<1x1xf32>
    %6376 = stablehlo.broadcast_in_dim %6375, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %6377 = stablehlo.multiply %6367, %6376 : tensor<1x1x4xf32>
    %6378 = stablehlo.convert %6377 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %6379 = stablehlo.convert %6378 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %6380 = stablehlo.broadcast_in_dim %arg48, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %6381 = stablehlo.multiply %6379, %6380 : tensor<1x1x4xf32>
    %6382 = stablehlo.convert %6381 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %6383 = stablehlo.convert %6382 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %6384 = stablehlo.reshape %6324 : (tensor<1xi32>) -> tensor<1x1xi32>
    %6385 = "stablehlo.gather"(%7, %6384) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %6386 = "stablehlo.gather"(%8, %6384) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %6387 = stablehlo.broadcast_in_dim %6385, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %6388 = stablehlo.broadcast_in_dim %6386, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %6389 = stablehlo.slice %6383 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %6390 = stablehlo.slice %6383 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %6391 = stablehlo.negate %6390 : tensor<1x1x2xf32>
    %6392 = stablehlo.concatenate %6391, %6389, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %6393 = stablehlo.multiply %6383, %6387 : tensor<1x1x4xf32>
    %6394 = stablehlo.multiply %6392, %6388 : tensor<1x1x4xf32>
    %6395 = stablehlo.add %6393, %6394 : tensor<1x1x4xf32>
    %6396 = stablehlo.convert %6395 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %6397 = stablehlo.convert %6396 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %6398 = stablehlo.convert %6294 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6399 = stablehlo.convert %arg45 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %6400 = stablehlo.dot_general %6398, %6399, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %6401 = stablehlo.convert %6400 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %6402 = stablehlo.convert %6401 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %6403 = stablehlo.reshape %6402 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %6404 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %6405 = stablehlo.broadcast_in_dim %6404, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %6406 = stablehlo.multiply %6403, %6403 : tensor<1x1x4xf32>
    %6407 = stablehlo.reduce(%6406 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %6408 = stablehlo.divide %6407, %6405 : tensor<1x1xf32>
    %6409 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %6410 = stablehlo.add %6408, %6409 : tensor<1x1xf32>
    %6411 = stablehlo.rsqrt %6410 : tensor<1x1xf32>
    %6412 = stablehlo.broadcast_in_dim %6411, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %6413 = stablehlo.multiply %6403, %6412 : tensor<1x1x4xf32>
    %6414 = stablehlo.convert %6413 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %6415 = stablehlo.convert %6414 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %6416 = stablehlo.constant dense<1> : tensor<i32>
    %6417 = stablehlo.constant dense<0> : tensor<i32>
    %6418 = stablehlo.reshape %6397 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %6419 = stablehlo.dynamic_update_slice %5931, %6418, %6416, %5633, %6417, %6417 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %6420 = stablehlo.reshape %6415 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %6421 = stablehlo.dynamic_update_slice %5933, %6420, %6416, %5633, %6417, %6417 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %6422 = stablehlo.slice %6419 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %6423 = stablehlo.reshape %6422 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %6424 = stablehlo.slice %6421 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %6425 = stablehlo.reshape %6424 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %6426 = stablehlo.reshape %6361 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %6427 = stablehlo.dot_general %6426, %6423, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %6428 = stablehlo.iota dim = 0 : tensor<4xi32>
    %6429 = stablehlo.broadcast_in_dim %5633, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %6430 = stablehlo.compare LE, %6428, %6429, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %6431 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %6432 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %6433 = stablehlo.select %6430, %6431, %6432 : tensor<4xi1>, tensor<4xf32>
    %6434 = stablehlo.broadcast_in_dim %6433, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %6435 = stablehlo.add %6427, %6434 : tensor<1x1x2x4xf32>
    %6436 = stablehlo.reduce(%6435 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %6437 = stablehlo.broadcast_in_dim %6436, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %6438 = stablehlo.subtract %6435, %6437 : tensor<1x1x2x4xf32>
    %6439 = stablehlo.exponential %6438 : tensor<1x1x2x4xf32>
    %6440 = stablehlo.reduce(%6439 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %6441 = stablehlo.broadcast_in_dim %6440, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %6442 = stablehlo.divide %6439, %6441 : tensor<1x1x2x4xf32>
    %6443 = stablehlo.dot_general %6442, %6425, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %6444 = stablehlo.transpose %6443, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %6445 = stablehlo.reshape %6444 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %6446 = stablehlo.convert %6445 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6447 = stablehlo.convert %6446 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6448 = stablehlo.convert %6447 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6449 = stablehlo.convert %arg46 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %6450 = stablehlo.dot_general %6448, %6449, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %6451 = stablehlo.convert %6450 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6452 = stablehlo.convert %6451 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6453 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6454 = stablehlo.broadcast_in_dim %6453, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6455 = stablehlo.multiply %6452, %6452 : tensor<1x8xf32>
    %6456 = stablehlo.reduce(%6455 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6457 = stablehlo.divide %6456, %6454 : tensor<1xf32>
    %6458 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6459 = stablehlo.add %6457, %6458 : tensor<1xf32>
    %6460 = stablehlo.rsqrt %6459 : tensor<1xf32>
    %6461 = stablehlo.broadcast_in_dim %6460, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6462 = stablehlo.multiply %6452, %6461 : tensor<1x8xf32>
    %6463 = stablehlo.convert %6462 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6464 = stablehlo.convert %6463 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6465 = stablehlo.broadcast_in_dim %arg40, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6466 = stablehlo.multiply %6464, %6465 : tensor<1x8xf32>
    %6467 = stablehlo.convert %6466 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6468 = stablehlo.convert %6467 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6469 = stablehlo.add %6276, %6468 : tensor<1x8xf32>
    %6470 = stablehlo.convert %6469 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6471 = stablehlo.convert %6470 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6472 = stablehlo.add %6471, %6323 : tensor<1x8xf32>
    %6473 = stablehlo.convert %6472 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6474 = stablehlo.convert %6473 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6475 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %6476 = stablehlo.multiply %6474, %6475 : tensor<1x8xf32>
    %6477 = stablehlo.convert %6476 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6478 = stablehlo.convert %6477 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6479 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6480 = stablehlo.broadcast_in_dim %6479, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6481 = stablehlo.multiply %6478, %6478 : tensor<1x8xf32>
    %6482 = stablehlo.reduce(%6481 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6483 = stablehlo.divide %6482, %6480 : tensor<1xf32>
    %6484 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6485 = stablehlo.add %6483, %6484 : tensor<1xf32>
    %6486 = stablehlo.rsqrt %6485 : tensor<1xf32>
    %6487 = stablehlo.broadcast_in_dim %6486, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6488 = stablehlo.multiply %6478, %6487 : tensor<1x8xf32>
    %6489 = stablehlo.convert %6488 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6490 = stablehlo.convert %6489 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6491 = stablehlo.broadcast_in_dim %arg41, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6492 = stablehlo.multiply %6490, %6491 : tensor<1x8xf32>
    %6493 = stablehlo.convert %6492 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6494 = stablehlo.convert %6493 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6495 = stablehlo.convert %6494 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6496 = stablehlo.convert %arg49 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %6497 = stablehlo.dot_general %6495, %6496, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %6498 = stablehlo.convert %6497 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6499 = stablehlo.convert %6498 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6500 = stablehlo.convert %6494 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6501 = stablehlo.convert %arg50 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %6502 = stablehlo.dot_general %6500, %6501, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %6503 = stablehlo.convert %6502 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6504 = stablehlo.convert %6503 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6505 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %6506 = stablehlo.broadcast_in_dim %6505, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6507 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %6508 = stablehlo.broadcast_in_dim %6507, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6509 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %6510 = stablehlo.broadcast_in_dim %6509, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6511 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %6512 = stablehlo.broadcast_in_dim %6511, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6513 = stablehlo.multiply %6499, %6499 : tensor<1x12xf32>
    %6514 = stablehlo.multiply %6513, %6499 : tensor<1x12xf32>
    %6515 = stablehlo.multiply %6508, %6514 : tensor<1x12xf32>
    %6516 = stablehlo.add %6499, %6515 : tensor<1x12xf32>
    %6517 = stablehlo.multiply %6506, %6516 : tensor<1x12xf32>
    %6518 = stablehlo.tanh %6517 : tensor<1x12xf32>
    %6519 = stablehlo.multiply %6510, %6499 : tensor<1x12xf32>
    %6520 = stablehlo.add %6512, %6518 : tensor<1x12xf32>
    %6521 = stablehlo.multiply %6519, %6520 : tensor<1x12xf32>
    %6522 = stablehlo.multiply %6521, %6504 : tensor<1x12xf32>
    %6523 = stablehlo.convert %6522 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6524 = stablehlo.convert %6523 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6525 = stablehlo.convert %6524 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6526 = stablehlo.convert %arg51 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %6527 = stablehlo.dot_general %6525, %6526, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %6528 = stablehlo.convert %6527 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6529 = stablehlo.convert %6528 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6530 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6531 = stablehlo.broadcast_in_dim %6530, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6532 = stablehlo.multiply %6529, %6529 : tensor<1x8xf32>
    %6533 = stablehlo.reduce(%6532 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6534 = stablehlo.divide %6533, %6531 : tensor<1xf32>
    %6535 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6536 = stablehlo.add %6534, %6535 : tensor<1xf32>
    %6537 = stablehlo.rsqrt %6536 : tensor<1xf32>
    %6538 = stablehlo.broadcast_in_dim %6537, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6539 = stablehlo.multiply %6529, %6538 : tensor<1x8xf32>
    %6540 = stablehlo.convert %6539 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6541 = stablehlo.convert %6540 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6542 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6543 = stablehlo.multiply %6541, %6542 : tensor<1x8xf32>
    %6544 = stablehlo.convert %6543 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6545 = stablehlo.convert %6544 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6546 = stablehlo.add %6478, %6545 : tensor<1x8xf32>
    %6547 = stablehlo.convert %6546 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6548 = stablehlo.convert %6547 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6549 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6550 = stablehlo.broadcast_in_dim %6549, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6551 = stablehlo.multiply %6548, %6548 : tensor<1x8xf32>
    %6552 = stablehlo.reduce(%6551 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6553 = stablehlo.divide %6552, %6550 : tensor<1xf32>
    %6554 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6555 = stablehlo.add %6553, %6554 : tensor<1xf32>
    %6556 = stablehlo.rsqrt %6555 : tensor<1xf32>
    %6557 = stablehlo.broadcast_in_dim %6556, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6558 = stablehlo.multiply %6548, %6557 : tensor<1x8xf32>
    %6559 = stablehlo.convert %6558 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6560 = stablehlo.convert %6559 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6561 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6562 = stablehlo.multiply %6560, %6561 : tensor<1x8xf32>
    %6563 = stablehlo.convert %6562 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6564 = stablehlo.convert %6563 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6565 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %6566 = stablehlo.divide %6564, %6565 : tensor<1x8xf32>
    %6567 = stablehlo.convert %6566 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6568 = stablehlo.convert %6567 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6569 = stablehlo.convert %6568 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6570 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6571 = stablehlo.dot_general %6569, %6570, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6572 = stablehlo.convert %6571 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6573 = stablehlo.convert %6572 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6574 = stablehlo.tanh %6573 : tensor<1x2xf32>
    %6575 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %6576 = stablehlo.broadcast_in_dim %6575, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %6577 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %6578 = stablehlo.broadcast_in_dim %6577, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %6579 = stablehlo.compare GT, %arg32, %6576, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %6580 = stablehlo.select %6579, %6576, %arg32 : tensor<2x2xi1>, tensor<2x2xf32>
    %6581 = stablehlo.compare LT, %6580, %6578, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %6582 = stablehlo.select %6581, %6578, %6580 : tensor<2x2xi1>, tensor<2x2xf32>
    %6583 = stablehlo.dot_general %6574, %6582, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %6584 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6585 = stablehlo.add %6583, %6584 : tensor<1x2xf32>
    %6586 = stablehlo.subtract %6548, %6276 : tensor<1x8xf32>
    %6587 = stablehlo.convert %6586 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6588 = stablehlo.convert %6587 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6589 = stablehlo.slice %6585 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %6590 = stablehlo.broadcast_in_dim %6589, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %6591 = stablehlo.multiply %6588, %6590 : tensor<1x8xf32>
    %6592 = stablehlo.convert %6591 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6593 = stablehlo.convert %6592 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6594 = stablehlo.add %6276, %6593 : tensor<1x8xf32>
    %6595 = stablehlo.convert %6594 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6596 = stablehlo.convert %6595 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6597 = stablehlo.slice %6585 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %6598 = stablehlo.broadcast_in_dim %6597, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %6599 = stablehlo.multiply %6588, %6598 : tensor<1x8xf32>
    %6600 = stablehlo.convert %6599 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6601 = stablehlo.convert %6600 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6602 = stablehlo.add %6278, %6601 : tensor<1x8xf32>
    %6603 = stablehlo.convert %6602 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6604 = stablehlo.convert %6603 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6605 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6606 = stablehlo.multiply %6596, %6605 : tensor<1x8xf32>
    %6607 = stablehlo.convert %6606 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6608 = stablehlo.convert %6607 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6609 = stablehlo.slice %5695 [0:1, 1:2, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %6610 = stablehlo.reshape %6609 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %6611 = stablehlo.convert %6608 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6612 = stablehlo.convert %arg52 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6613 = stablehlo.dot_general %6611, %6612, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6614 = stablehlo.convert %6613 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6615 = stablehlo.convert %6614 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6616 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %6617 = stablehlo.broadcast_in_dim %6616, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6618 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %6619 = stablehlo.broadcast_in_dim %6618, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6620 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %6621 = stablehlo.broadcast_in_dim %6620, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6622 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %6623 = stablehlo.broadcast_in_dim %6622, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6624 = stablehlo.multiply %6615, %6615 : tensor<1x2xf32>
    %6625 = stablehlo.multiply %6624, %6615 : tensor<1x2xf32>
    %6626 = stablehlo.multiply %6619, %6625 : tensor<1x2xf32>
    %6627 = stablehlo.add %6615, %6626 : tensor<1x2xf32>
    %6628 = stablehlo.multiply %6617, %6627 : tensor<1x2xf32>
    %6629 = stablehlo.tanh %6628 : tensor<1x2xf32>
    %6630 = stablehlo.multiply %6621, %6615 : tensor<1x2xf32>
    %6631 = stablehlo.add %6623, %6629 : tensor<1x2xf32>
    %6632 = stablehlo.multiply %6630, %6631 : tensor<1x2xf32>
    %6633 = stablehlo.multiply %6632, %6610 : tensor<1x2xf32>
    %6634 = stablehlo.convert %6633 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6635 = stablehlo.convert %6634 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6636 = stablehlo.convert %6635 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6637 = stablehlo.convert %arg53 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %6638 = stablehlo.dot_general %6636, %6637, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %6639 = stablehlo.convert %6638 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6640 = stablehlo.convert %6639 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6641 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6642 = stablehlo.broadcast_in_dim %6641, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6643 = stablehlo.multiply %6640, %6640 : tensor<1x8xf32>
    %6644 = stablehlo.reduce(%6643 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6645 = stablehlo.divide %6644, %6642 : tensor<1xf32>
    %6646 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6647 = stablehlo.add %6645, %6646 : tensor<1xf32>
    %6648 = stablehlo.rsqrt %6647 : tensor<1xf32>
    %6649 = stablehlo.broadcast_in_dim %6648, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6650 = stablehlo.multiply %6640, %6649 : tensor<1x8xf32>
    %6651 = stablehlo.convert %6650 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6652 = stablehlo.convert %6651 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6653 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6654 = stablehlo.multiply %6652, %6653 : tensor<1x8xf32>
    %6655 = stablehlo.convert %6654 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6656 = stablehlo.convert %6655 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6657 = stablehlo.add %6604, %6656 : tensor<1x8xf32>
    %6658 = stablehlo.convert %6657 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6659 = stablehlo.convert %6658 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6660 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6661 = stablehlo.broadcast_in_dim %6660, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6662 = stablehlo.multiply %6596, %6596 : tensor<1x8xf32>
    %6663 = stablehlo.reduce(%6662 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6664 = stablehlo.divide %6663, %6661 : tensor<1xf32>
    %6665 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6666 = stablehlo.add %6664, %6665 : tensor<1xf32>
    %6667 = stablehlo.rsqrt %6666 : tensor<1xf32>
    %6668 = stablehlo.broadcast_in_dim %6667, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6669 = stablehlo.multiply %6596, %6668 : tensor<1x8xf32>
    %6670 = stablehlo.convert %6669 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6671 = stablehlo.convert %6670 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6672 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6673 = stablehlo.multiply %6671, %6672 : tensor<1x8xf32>
    %6674 = stablehlo.convert %6673 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6675 = stablehlo.convert %6674 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6676 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %6677 = stablehlo.divide %6675, %6676 : tensor<1x8xf32>
    %6678 = stablehlo.convert %6677 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6679 = stablehlo.convert %6678 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6680 = stablehlo.convert %6679 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6681 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6682 = stablehlo.dot_general %6680, %6681, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6683 = stablehlo.convert %6682 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6684 = stablehlo.convert %6683 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6685 = stablehlo.tanh %6684 : tensor<1x2xf32>
    %6686 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %6687 = stablehlo.broadcast_in_dim %6686, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %6688 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %6689 = stablehlo.broadcast_in_dim %6688, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %6690 = stablehlo.compare GT, %arg59, %6687, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %6691 = stablehlo.select %6690, %6687, %arg59 : tensor<4x2xi1>, tensor<4x2xf32>
    %6692 = stablehlo.compare LT, %6691, %6689, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %6693 = stablehlo.select %6692, %6689, %6691 : tensor<4x2xi1>, tensor<4x2xf32>
    %6694 = stablehlo.dot_general %6685, %6693, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %6695 = stablehlo.reshape %6694 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %6696 = stablehlo.transpose %6695, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %6697 = stablehlo.reshape %6596 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %6698 = stablehlo.reshape %6659 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %6699 = stablehlo.concatenate %6697, %6698, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %6700 = stablehlo.transpose %6699, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %6701 = stablehlo.dot_general %6700, %6696, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %6702 = stablehlo.transpose %6701, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %6703 = stablehlo.add %6699, %6702 : tensor<2x1x8xf32>
    %6704 = stablehlo.convert %6703 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %6705 = stablehlo.convert %6704 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %6706 = stablehlo.slice %6705 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %6707 = stablehlo.reshape %6706 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %6708 = stablehlo.slice %6705 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %6709 = stablehlo.reshape %6708 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %6710 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6711 = stablehlo.broadcast_in_dim %6710, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6712 = stablehlo.multiply %6707, %6707 : tensor<1x8xf32>
    %6713 = stablehlo.reduce(%6712 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6714 = stablehlo.divide %6713, %6711 : tensor<1xf32>
    %6715 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6716 = stablehlo.add %6714, %6715 : tensor<1xf32>
    %6717 = stablehlo.rsqrt %6716 : tensor<1xf32>
    %6718 = stablehlo.broadcast_in_dim %6717, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6719 = stablehlo.multiply %6707, %6718 : tensor<1x8xf32>
    %6720 = stablehlo.convert %6719 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6721 = stablehlo.convert %6720 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6722 = stablehlo.broadcast_in_dim %arg63, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6723 = stablehlo.multiply %6721, %6722 : tensor<1x8xf32>
    %6724 = stablehlo.convert %6723 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6725 = stablehlo.convert %6724 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6726 = stablehlo.convert %6725 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6727 = stablehlo.convert %arg60 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6728 = stablehlo.dot_general %6726, %6727, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6729 = stablehlo.convert %6728 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6730 = stablehlo.convert %6729 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6731 = stablehlo.convert %6730 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6732 = stablehlo.convert %arg61 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %6733 = stablehlo.dot_general %6731, %6732, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %6734 = stablehlo.convert %6733 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6735 = stablehlo.convert %6734 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6736 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6737 = stablehlo.broadcast_in_dim %6736, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6738 = stablehlo.multiply %6735, %6735 : tensor<1x8xf32>
    %6739 = stablehlo.reduce(%6738 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6740 = stablehlo.divide %6739, %6737 : tensor<1xf32>
    %6741 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6742 = stablehlo.add %6740, %6741 : tensor<1xf32>
    %6743 = stablehlo.rsqrt %6742 : tensor<1xf32>
    %6744 = stablehlo.broadcast_in_dim %6743, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6745 = stablehlo.multiply %6735, %6744 : tensor<1x8xf32>
    %6746 = stablehlo.convert %6745 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6747 = stablehlo.convert %6746 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6748 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6749 = stablehlo.multiply %6747, %6748 : tensor<1x8xf32>
    %6750 = stablehlo.convert %6749 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6751 = stablehlo.convert %6750 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6752 = stablehlo.add %6725, %6751 : tensor<1x8xf32>
    %6753 = stablehlo.convert %6752 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6754 = stablehlo.convert %6753 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6755 = stablehlo.reshape %5633 : (tensor<i32>) -> tensor<1xi32>
    %6756 = stablehlo.convert %6725 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6757 = stablehlo.convert %arg67 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %6758 = stablehlo.dot_general %6756, %6757, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %6759 = stablehlo.convert %6758 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6760 = stablehlo.convert %6759 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6761 = stablehlo.reshape %6760 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %6762 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %6763 = stablehlo.broadcast_in_dim %6762, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6764 = stablehlo.multiply %6761, %6761 : tensor<1x2x4xf32>
    %6765 = stablehlo.reduce(%6764 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %6766 = stablehlo.divide %6765, %6763 : tensor<1x2xf32>
    %6767 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6768 = stablehlo.add %6766, %6767 : tensor<1x2xf32>
    %6769 = stablehlo.rsqrt %6768 : tensor<1x2xf32>
    %6770 = stablehlo.broadcast_in_dim %6769, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %6771 = stablehlo.multiply %6761, %6770 : tensor<1x2x4xf32>
    %6772 = stablehlo.convert %6771 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %6773 = stablehlo.convert %6772 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %6774 = stablehlo.broadcast_in_dim %arg69, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %6775 = stablehlo.multiply %6773, %6774 : tensor<1x2x4xf32>
    %6776 = stablehlo.convert %6775 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %6777 = stablehlo.convert %6776 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %6778 = stablehlo.reshape %5633 : (tensor<i32>) -> tensor<1xi32>
    %6779 = stablehlo.reshape %6778 : (tensor<1xi32>) -> tensor<1x1xi32>
    %6780 = "stablehlo.gather"(%9, %6779) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %6781 = "stablehlo.gather"(%10, %6779) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %6782 = stablehlo.broadcast_in_dim %6780, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %6783 = stablehlo.broadcast_in_dim %6781, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %6784 = stablehlo.slice %6777 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %6785 = stablehlo.slice %6777 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %6786 = stablehlo.negate %6785 : tensor<1x2x2xf32>
    %6787 = stablehlo.concatenate %6786, %6784, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %6788 = stablehlo.multiply %6777, %6782 : tensor<1x2x4xf32>
    %6789 = stablehlo.multiply %6787, %6783 : tensor<1x2x4xf32>
    %6790 = stablehlo.add %6788, %6789 : tensor<1x2x4xf32>
    %6791 = stablehlo.convert %6790 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %6792 = stablehlo.convert %6791 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %6793 = stablehlo.slice %6419 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %6794 = stablehlo.reshape %6793 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %6795 = stablehlo.slice %6421 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %6796 = stablehlo.reshape %6795 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %6797 = stablehlo.reshape %6792 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %6798 = stablehlo.dot_general %6797, %6794, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %6799 = stablehlo.iota dim = 0 : tensor<4xi32>
    %6800 = stablehlo.broadcast_in_dim %5633, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %6801 = stablehlo.compare LE, %6799, %6800, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %6802 = stablehlo.constant dense<1> : tensor<i32>
    %6803 = stablehlo.subtract %5633, %6802 : tensor<i32>
    %6804 = stablehlo.broadcast_in_dim %6803, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %6805 = stablehlo.compare GE, %6799, %6804, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %6806 = stablehlo.select %6801, %6805, %6801 : tensor<4xi1>, tensor<4xi1>
    %6807 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %6808 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %6809 = stablehlo.select %6806, %6807, %6808 : tensor<4xi1>, tensor<4xf32>
    %6810 = stablehlo.broadcast_in_dim %6809, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %6811 = stablehlo.add %6798, %6810 : tensor<1x1x2x4xf32>
    %6812 = stablehlo.reduce(%6811 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %6813 = stablehlo.broadcast_in_dim %6812, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %6814 = stablehlo.subtract %6811, %6813 : tensor<1x1x2x4xf32>
    %6815 = stablehlo.exponential %6814 : tensor<1x1x2x4xf32>
    %6816 = stablehlo.reduce(%6815 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %6817 = stablehlo.broadcast_in_dim %6816, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %6818 = stablehlo.divide %6815, %6817 : tensor<1x1x2x4xf32>
    %6819 = stablehlo.dot_general %6818, %6796, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %6820 = stablehlo.transpose %6819, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %6821 = stablehlo.reshape %6820 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %6822 = stablehlo.convert %6821 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6823 = stablehlo.convert %6822 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6824 = stablehlo.convert %6823 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6825 = stablehlo.convert %arg68 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %6826 = stablehlo.dot_general %6824, %6825, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %6827 = stablehlo.convert %6826 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6828 = stablehlo.convert %6827 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6829 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6830 = stablehlo.broadcast_in_dim %6829, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6831 = stablehlo.multiply %6828, %6828 : tensor<1x8xf32>
    %6832 = stablehlo.reduce(%6831 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6833 = stablehlo.divide %6832, %6830 : tensor<1xf32>
    %6834 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6835 = stablehlo.add %6833, %6834 : tensor<1xf32>
    %6836 = stablehlo.rsqrt %6835 : tensor<1xf32>
    %6837 = stablehlo.broadcast_in_dim %6836, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6838 = stablehlo.multiply %6828, %6837 : tensor<1x8xf32>
    %6839 = stablehlo.convert %6838 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6840 = stablehlo.convert %6839 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6841 = stablehlo.broadcast_in_dim %arg64, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6842 = stablehlo.multiply %6840, %6841 : tensor<1x8xf32>
    %6843 = stablehlo.convert %6842 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6844 = stablehlo.convert %6843 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6845 = stablehlo.add %6707, %6844 : tensor<1x8xf32>
    %6846 = stablehlo.convert %6845 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6847 = stablehlo.convert %6846 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6848 = stablehlo.add %6847, %6754 : tensor<1x8xf32>
    %6849 = stablehlo.convert %6848 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6850 = stablehlo.convert %6849 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6851 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %6852 = stablehlo.multiply %6850, %6851 : tensor<1x8xf32>
    %6853 = stablehlo.convert %6852 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6854 = stablehlo.convert %6853 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6855 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6856 = stablehlo.broadcast_in_dim %6855, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6857 = stablehlo.multiply %6854, %6854 : tensor<1x8xf32>
    %6858 = stablehlo.reduce(%6857 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6859 = stablehlo.divide %6858, %6856 : tensor<1xf32>
    %6860 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6861 = stablehlo.add %6859, %6860 : tensor<1xf32>
    %6862 = stablehlo.rsqrt %6861 : tensor<1xf32>
    %6863 = stablehlo.broadcast_in_dim %6862, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6864 = stablehlo.multiply %6854, %6863 : tensor<1x8xf32>
    %6865 = stablehlo.convert %6864 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6866 = stablehlo.convert %6865 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6867 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6868 = stablehlo.multiply %6866, %6867 : tensor<1x8xf32>
    %6869 = stablehlo.convert %6868 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6870 = stablehlo.convert %6869 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6871 = stablehlo.convert %6870 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6872 = stablehlo.convert %arg70 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %6873 = stablehlo.dot_general %6871, %6872, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %6874 = stablehlo.convert %6873 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6875 = stablehlo.convert %6874 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6876 = stablehlo.convert %6870 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6877 = stablehlo.convert %arg71 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %6878 = stablehlo.dot_general %6876, %6877, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %6879 = stablehlo.convert %6878 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6880 = stablehlo.convert %6879 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6881 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %6882 = stablehlo.broadcast_in_dim %6881, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6883 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %6884 = stablehlo.broadcast_in_dim %6883, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6885 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %6886 = stablehlo.broadcast_in_dim %6885, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6887 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %6888 = stablehlo.broadcast_in_dim %6887, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %6889 = stablehlo.multiply %6875, %6875 : tensor<1x12xf32>
    %6890 = stablehlo.multiply %6889, %6875 : tensor<1x12xf32>
    %6891 = stablehlo.multiply %6884, %6890 : tensor<1x12xf32>
    %6892 = stablehlo.add %6875, %6891 : tensor<1x12xf32>
    %6893 = stablehlo.multiply %6882, %6892 : tensor<1x12xf32>
    %6894 = stablehlo.tanh %6893 : tensor<1x12xf32>
    %6895 = stablehlo.multiply %6886, %6875 : tensor<1x12xf32>
    %6896 = stablehlo.add %6888, %6894 : tensor<1x12xf32>
    %6897 = stablehlo.multiply %6895, %6896 : tensor<1x12xf32>
    %6898 = stablehlo.multiply %6897, %6880 : tensor<1x12xf32>
    %6899 = stablehlo.convert %6898 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6900 = stablehlo.convert %6899 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %6901 = stablehlo.convert %6900 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %6902 = stablehlo.convert %arg72 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %6903 = stablehlo.dot_general %6901, %6902, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %6904 = stablehlo.convert %6903 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6905 = stablehlo.convert %6904 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6906 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6907 = stablehlo.broadcast_in_dim %6906, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6908 = stablehlo.multiply %6905, %6905 : tensor<1x8xf32>
    %6909 = stablehlo.reduce(%6908 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6910 = stablehlo.divide %6909, %6907 : tensor<1xf32>
    %6911 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6912 = stablehlo.add %6910, %6911 : tensor<1xf32>
    %6913 = stablehlo.rsqrt %6912 : tensor<1xf32>
    %6914 = stablehlo.broadcast_in_dim %6913, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6915 = stablehlo.multiply %6905, %6914 : tensor<1x8xf32>
    %6916 = stablehlo.convert %6915 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6917 = stablehlo.convert %6916 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6918 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6919 = stablehlo.multiply %6917, %6918 : tensor<1x8xf32>
    %6920 = stablehlo.convert %6919 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6921 = stablehlo.convert %6920 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6922 = stablehlo.add %6854, %6921 : tensor<1x8xf32>
    %6923 = stablehlo.convert %6922 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6924 = stablehlo.convert %6923 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6925 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6926 = stablehlo.broadcast_in_dim %6925, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6927 = stablehlo.multiply %6924, %6924 : tensor<1x8xf32>
    %6928 = stablehlo.reduce(%6927 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %6929 = stablehlo.divide %6928, %6926 : tensor<1xf32>
    %6930 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %6931 = stablehlo.add %6929, %6930 : tensor<1xf32>
    %6932 = stablehlo.rsqrt %6931 : tensor<1xf32>
    %6933 = stablehlo.broadcast_in_dim %6932, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %6934 = stablehlo.multiply %6924, %6933 : tensor<1x8xf32>
    %6935 = stablehlo.convert %6934 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6936 = stablehlo.convert %6935 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6937 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6938 = stablehlo.multiply %6936, %6937 : tensor<1x8xf32>
    %6939 = stablehlo.convert %6938 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6940 = stablehlo.convert %6939 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6941 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %6942 = stablehlo.divide %6940, %6941 : tensor<1x8xf32>
    %6943 = stablehlo.convert %6942 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6944 = stablehlo.convert %6943 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6945 = stablehlo.convert %6944 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6946 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6947 = stablehlo.dot_general %6945, %6946, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6948 = stablehlo.convert %6947 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6949 = stablehlo.convert %6948 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6950 = stablehlo.tanh %6949 : tensor<1x2xf32>
    %6951 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %6952 = stablehlo.broadcast_in_dim %6951, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %6953 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %6954 = stablehlo.broadcast_in_dim %6953, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %6955 = stablehlo.compare GT, %arg56, %6952, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %6956 = stablehlo.select %6955, %6952, %arg56 : tensor<2x2xi1>, tensor<2x2xf32>
    %6957 = stablehlo.compare LT, %6956, %6954, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %6958 = stablehlo.select %6957, %6954, %6956 : tensor<2x2xi1>, tensor<2x2xf32>
    %6959 = stablehlo.dot_general %6950, %6958, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %6960 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6961 = stablehlo.add %6959, %6960 : tensor<1x2xf32>
    %6962 = stablehlo.subtract %6924, %6707 : tensor<1x8xf32>
    %6963 = stablehlo.convert %6962 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6964 = stablehlo.convert %6963 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6965 = stablehlo.slice %6961 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %6966 = stablehlo.broadcast_in_dim %6965, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %6967 = stablehlo.multiply %6964, %6966 : tensor<1x8xf32>
    %6968 = stablehlo.convert %6967 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6969 = stablehlo.convert %6968 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6970 = stablehlo.add %6707, %6969 : tensor<1x8xf32>
    %6971 = stablehlo.convert %6970 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6972 = stablehlo.convert %6971 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6973 = stablehlo.slice %6961 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %6974 = stablehlo.broadcast_in_dim %6973, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %6975 = stablehlo.multiply %6964, %6974 : tensor<1x8xf32>
    %6976 = stablehlo.convert %6975 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6977 = stablehlo.convert %6976 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6978 = stablehlo.add %6709, %6977 : tensor<1x8xf32>
    %6979 = stablehlo.convert %6978 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6980 = stablehlo.convert %6979 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6981 = stablehlo.broadcast_in_dim %arg55, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %6982 = stablehlo.multiply %6972, %6981 : tensor<1x8xf32>
    %6983 = stablehlo.convert %6982 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6984 = stablehlo.convert %6983 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %6985 = stablehlo.slice %5695 [0:1, 2:3, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %6986 = stablehlo.reshape %6985 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %6987 = stablehlo.convert %6984 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %6988 = stablehlo.convert %arg73 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %6989 = stablehlo.dot_general %6987, %6988, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %6990 = stablehlo.convert %6989 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %6991 = stablehlo.convert %6990 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %6992 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %6993 = stablehlo.broadcast_in_dim %6992, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6994 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %6995 = stablehlo.broadcast_in_dim %6994, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6996 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %6997 = stablehlo.broadcast_in_dim %6996, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %6998 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %6999 = stablehlo.broadcast_in_dim %6998, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %7000 = stablehlo.multiply %6991, %6991 : tensor<1x2xf32>
    %7001 = stablehlo.multiply %7000, %6991 : tensor<1x2xf32>
    %7002 = stablehlo.multiply %6995, %7001 : tensor<1x2xf32>
    %7003 = stablehlo.add %6991, %7002 : tensor<1x2xf32>
    %7004 = stablehlo.multiply %6993, %7003 : tensor<1x2xf32>
    %7005 = stablehlo.tanh %7004 : tensor<1x2xf32>
    %7006 = stablehlo.multiply %6997, %6991 : tensor<1x2xf32>
    %7007 = stablehlo.add %6999, %7005 : tensor<1x2xf32>
    %7008 = stablehlo.multiply %7006, %7007 : tensor<1x2xf32>
    %7009 = stablehlo.multiply %7008, %6986 : tensor<1x2xf32>
    %7010 = stablehlo.convert %7009 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %7011 = stablehlo.convert %7010 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %7012 = stablehlo.convert %7011 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %7013 = stablehlo.convert %arg74 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %7014 = stablehlo.dot_general %7012, %7013, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %7015 = stablehlo.convert %7014 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7016 = stablehlo.convert %7015 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7017 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7018 = stablehlo.broadcast_in_dim %7017, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7019 = stablehlo.multiply %7016, %7016 : tensor<1x8xf32>
    %7020 = stablehlo.reduce(%7019 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7021 = stablehlo.divide %7020, %7018 : tensor<1xf32>
    %7022 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7023 = stablehlo.add %7021, %7022 : tensor<1xf32>
    %7024 = stablehlo.rsqrt %7023 : tensor<1xf32>
    %7025 = stablehlo.broadcast_in_dim %7024, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7026 = stablehlo.multiply %7016, %7025 : tensor<1x8xf32>
    %7027 = stablehlo.convert %7026 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7028 = stablehlo.convert %7027 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7029 = stablehlo.broadcast_in_dim %arg75, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7030 = stablehlo.multiply %7028, %7029 : tensor<1x8xf32>
    %7031 = stablehlo.convert %7030 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7032 = stablehlo.convert %7031 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7033 = stablehlo.add %6980, %7032 : tensor<1x8xf32>
    %7034 = stablehlo.convert %7033 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7035 = stablehlo.convert %7034 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7036 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7037 = stablehlo.broadcast_in_dim %7036, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7038 = stablehlo.multiply %6972, %6972 : tensor<1x8xf32>
    %7039 = stablehlo.reduce(%7038 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7040 = stablehlo.divide %7039, %7037 : tensor<1xf32>
    %7041 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7042 = stablehlo.add %7040, %7041 : tensor<1xf32>
    %7043 = stablehlo.rsqrt %7042 : tensor<1xf32>
    %7044 = stablehlo.broadcast_in_dim %7043, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7045 = stablehlo.multiply %6972, %7044 : tensor<1x8xf32>
    %7046 = stablehlo.convert %7045 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7047 = stablehlo.convert %7046 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7048 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7049 = stablehlo.multiply %7047, %7048 : tensor<1x8xf32>
    %7050 = stablehlo.convert %7049 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7051 = stablehlo.convert %7050 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7052 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %7053 = stablehlo.divide %7051, %7052 : tensor<1x8xf32>
    %7054 = stablehlo.convert %7053 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7055 = stablehlo.convert %7054 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7056 = stablehlo.convert %7055 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7057 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %7058 = stablehlo.dot_general %7056, %7057, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %7059 = stablehlo.convert %7058 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %7060 = stablehlo.convert %7059 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %7061 = stablehlo.tanh %7060 : tensor<1x2xf32>
    %7062 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %7063 = stablehlo.broadcast_in_dim %7062, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %7064 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %7065 = stablehlo.broadcast_in_dim %7064, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %7066 = stablehlo.compare GT, %arg80, %7063, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %7067 = stablehlo.select %7066, %7063, %arg80 : tensor<4x2xi1>, tensor<4x2xf32>
    %7068 = stablehlo.compare LT, %7067, %7065, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %7069 = stablehlo.select %7068, %7065, %7067 : tensor<4x2xi1>, tensor<4x2xf32>
    %7070 = stablehlo.dot_general %7061, %7069, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %7071 = stablehlo.reshape %7070 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %7072 = stablehlo.transpose %7071, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %7073 = stablehlo.reshape %6972 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %7074 = stablehlo.reshape %7035 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %7075 = stablehlo.concatenate %7073, %7074, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %7076 = stablehlo.transpose %7075, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %7077 = stablehlo.dot_general %7076, %7072, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %7078 = stablehlo.transpose %7077, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %7079 = stablehlo.add %7075, %7078 : tensor<2x1x8xf32>
    %7080 = stablehlo.convert %7079 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %7081 = stablehlo.convert %7080 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %7082 = stablehlo.slice %7081 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %7083 = stablehlo.reshape %7082 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %7084 = stablehlo.slice %7081 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %7085 = stablehlo.reshape %7084 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %7086 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7087 = stablehlo.broadcast_in_dim %7086, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7088 = stablehlo.multiply %7083, %7083 : tensor<1x8xf32>
    %7089 = stablehlo.reduce(%7088 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7090 = stablehlo.divide %7089, %7087 : tensor<1xf32>
    %7091 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7092 = stablehlo.add %7090, %7091 : tensor<1xf32>
    %7093 = stablehlo.rsqrt %7092 : tensor<1xf32>
    %7094 = stablehlo.broadcast_in_dim %7093, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7095 = stablehlo.multiply %7083, %7094 : tensor<1x8xf32>
    %7096 = stablehlo.convert %7095 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7097 = stablehlo.convert %7096 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7098 = stablehlo.broadcast_in_dim %arg84, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7099 = stablehlo.multiply %7097, %7098 : tensor<1x8xf32>
    %7100 = stablehlo.convert %7099 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7101 = stablehlo.convert %7100 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7102 = stablehlo.convert %7101 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7103 = stablehlo.convert %arg81 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %7104 = stablehlo.dot_general %7102, %7103, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %7105 = stablehlo.convert %7104 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %7106 = stablehlo.convert %7105 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %7107 = stablehlo.convert %7106 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %7108 = stablehlo.convert %arg82 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %7109 = stablehlo.dot_general %7107, %7108, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %7110 = stablehlo.convert %7109 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7111 = stablehlo.convert %7110 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7112 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7113 = stablehlo.broadcast_in_dim %7112, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7114 = stablehlo.multiply %7111, %7111 : tensor<1x8xf32>
    %7115 = stablehlo.reduce(%7114 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7116 = stablehlo.divide %7115, %7113 : tensor<1xf32>
    %7117 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7118 = stablehlo.add %7116, %7117 : tensor<1xf32>
    %7119 = stablehlo.rsqrt %7118 : tensor<1xf32>
    %7120 = stablehlo.broadcast_in_dim %7119, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7121 = stablehlo.multiply %7111, %7120 : tensor<1x8xf32>
    %7122 = stablehlo.convert %7121 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7123 = stablehlo.convert %7122 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7124 = stablehlo.broadcast_in_dim %arg83, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7125 = stablehlo.multiply %7123, %7124 : tensor<1x8xf32>
    %7126 = stablehlo.convert %7125 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7127 = stablehlo.convert %7126 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7128 = stablehlo.add %7101, %7127 : tensor<1x8xf32>
    %7129 = stablehlo.convert %7128 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7130 = stablehlo.convert %7129 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7131 = stablehlo.reshape %5633 : (tensor<i32>) -> tensor<1xi32>
    %7132 = stablehlo.convert %7101 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7133 = stablehlo.convert %arg88 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %7134 = stablehlo.dot_general %7132, %7133, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %7135 = stablehlo.convert %7134 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7136 = stablehlo.convert %7135 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7137 = stablehlo.reshape %7136 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %7138 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %7139 = stablehlo.broadcast_in_dim %7138, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %7140 = stablehlo.multiply %7137, %7137 : tensor<1x2x4xf32>
    %7141 = stablehlo.reduce(%7140 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %7142 = stablehlo.divide %7141, %7139 : tensor<1x2xf32>
    %7143 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %7144 = stablehlo.add %7142, %7143 : tensor<1x2xf32>
    %7145 = stablehlo.rsqrt %7144 : tensor<1x2xf32>
    %7146 = stablehlo.broadcast_in_dim %7145, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %7147 = stablehlo.multiply %7137, %7146 : tensor<1x2x4xf32>
    %7148 = stablehlo.convert %7147 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %7149 = stablehlo.convert %7148 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %7150 = stablehlo.broadcast_in_dim %arg90, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %7151 = stablehlo.multiply %7149, %7150 : tensor<1x2x4xf32>
    %7152 = stablehlo.convert %7151 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %7153 = stablehlo.convert %7152 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %7154 = stablehlo.reshape %5633 : (tensor<i32>) -> tensor<1xi32>
    %7155 = stablehlo.reshape %7154 : (tensor<1xi32>) -> tensor<1x1xi32>
    %7156 = "stablehlo.gather"(%7, %7155) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %7157 = "stablehlo.gather"(%8, %7155) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %7158 = stablehlo.broadcast_in_dim %7156, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %7159 = stablehlo.broadcast_in_dim %7157, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %7160 = stablehlo.slice %7153 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %7161 = stablehlo.slice %7153 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %7162 = stablehlo.negate %7161 : tensor<1x2x2xf32>
    %7163 = stablehlo.concatenate %7162, %7160, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %7164 = stablehlo.multiply %7153, %7158 : tensor<1x2x4xf32>
    %7165 = stablehlo.multiply %7163, %7159 : tensor<1x2x4xf32>
    %7166 = stablehlo.add %7164, %7165 : tensor<1x2x4xf32>
    %7167 = stablehlo.convert %7166 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %7168 = stablehlo.convert %7167 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %7169 = stablehlo.slice %6419 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %7170 = stablehlo.reshape %7169 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %7171 = stablehlo.slice %6421 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %7172 = stablehlo.reshape %7171 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %7173 = stablehlo.reshape %7168 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %7174 = stablehlo.dot_general %7173, %7170, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %7175 = stablehlo.iota dim = 0 : tensor<4xi32>
    %7176 = stablehlo.broadcast_in_dim %5633, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %7177 = stablehlo.compare LE, %7175, %7176, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %7178 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %7179 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %7180 = stablehlo.select %7177, %7178, %7179 : tensor<4xi1>, tensor<4xf32>
    %7181 = stablehlo.broadcast_in_dim %7180, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %7182 = stablehlo.add %7174, %7181 : tensor<1x1x2x4xf32>
    %7183 = stablehlo.reduce(%7182 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %7184 = stablehlo.broadcast_in_dim %7183, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %7185 = stablehlo.subtract %7182, %7184 : tensor<1x1x2x4xf32>
    %7186 = stablehlo.exponential %7185 : tensor<1x1x2x4xf32>
    %7187 = stablehlo.reduce(%7186 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %7188 = stablehlo.broadcast_in_dim %7187, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %7189 = stablehlo.divide %7186, %7188 : tensor<1x1x2x4xf32>
    %7190 = stablehlo.dot_general %7189, %7172, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %7191 = stablehlo.transpose %7190, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %7192 = stablehlo.reshape %7191 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %7193 = stablehlo.convert %7192 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7194 = stablehlo.convert %7193 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7195 = stablehlo.convert %7194 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7196 = stablehlo.convert %arg89 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %7197 = stablehlo.dot_general %7195, %7196, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %7198 = stablehlo.convert %7197 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7199 = stablehlo.convert %7198 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7200 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7201 = stablehlo.broadcast_in_dim %7200, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7202 = stablehlo.multiply %7199, %7199 : tensor<1x8xf32>
    %7203 = stablehlo.reduce(%7202 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7204 = stablehlo.divide %7203, %7201 : tensor<1xf32>
    %7205 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7206 = stablehlo.add %7204, %7205 : tensor<1xf32>
    %7207 = stablehlo.rsqrt %7206 : tensor<1xf32>
    %7208 = stablehlo.broadcast_in_dim %7207, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7209 = stablehlo.multiply %7199, %7208 : tensor<1x8xf32>
    %7210 = stablehlo.convert %7209 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7211 = stablehlo.convert %7210 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7212 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7213 = stablehlo.multiply %7211, %7212 : tensor<1x8xf32>
    %7214 = stablehlo.convert %7213 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7215 = stablehlo.convert %7214 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7216 = stablehlo.add %7083, %7215 : tensor<1x8xf32>
    %7217 = stablehlo.convert %7216 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7218 = stablehlo.convert %7217 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7219 = stablehlo.add %7218, %7130 : tensor<1x8xf32>
    %7220 = stablehlo.convert %7219 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7221 = stablehlo.convert %7220 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7222 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %7223 = stablehlo.multiply %7221, %7222 : tensor<1x8xf32>
    %7224 = stablehlo.convert %7223 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7225 = stablehlo.convert %7224 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7226 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7227 = stablehlo.broadcast_in_dim %7226, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7228 = stablehlo.multiply %7225, %7225 : tensor<1x8xf32>
    %7229 = stablehlo.reduce(%7228 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7230 = stablehlo.divide %7229, %7227 : tensor<1xf32>
    %7231 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7232 = stablehlo.add %7230, %7231 : tensor<1xf32>
    %7233 = stablehlo.rsqrt %7232 : tensor<1xf32>
    %7234 = stablehlo.broadcast_in_dim %7233, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7235 = stablehlo.multiply %7225, %7234 : tensor<1x8xf32>
    %7236 = stablehlo.convert %7235 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7237 = stablehlo.convert %7236 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7238 = stablehlo.broadcast_in_dim %arg86, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7239 = stablehlo.multiply %7237, %7238 : tensor<1x8xf32>
    %7240 = stablehlo.convert %7239 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7241 = stablehlo.convert %7240 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7242 = stablehlo.convert %7241 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7243 = stablehlo.convert %arg91 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %7244 = stablehlo.dot_general %7242, %7243, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %7245 = stablehlo.convert %7244 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %7246 = stablehlo.convert %7245 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %7247 = stablehlo.convert %7241 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7248 = stablehlo.convert %arg92 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %7249 = stablehlo.dot_general %7247, %7248, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %7250 = stablehlo.convert %7249 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %7251 = stablehlo.convert %7250 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %7252 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %7253 = stablehlo.broadcast_in_dim %7252, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %7254 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %7255 = stablehlo.broadcast_in_dim %7254, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %7256 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %7257 = stablehlo.broadcast_in_dim %7256, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %7258 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %7259 = stablehlo.broadcast_in_dim %7258, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %7260 = stablehlo.multiply %7246, %7246 : tensor<1x12xf32>
    %7261 = stablehlo.multiply %7260, %7246 : tensor<1x12xf32>
    %7262 = stablehlo.multiply %7255, %7261 : tensor<1x12xf32>
    %7263 = stablehlo.add %7246, %7262 : tensor<1x12xf32>
    %7264 = stablehlo.multiply %7253, %7263 : tensor<1x12xf32>
    %7265 = stablehlo.tanh %7264 : tensor<1x12xf32>
    %7266 = stablehlo.multiply %7257, %7246 : tensor<1x12xf32>
    %7267 = stablehlo.add %7259, %7265 : tensor<1x12xf32>
    %7268 = stablehlo.multiply %7266, %7267 : tensor<1x12xf32>
    %7269 = stablehlo.multiply %7268, %7251 : tensor<1x12xf32>
    %7270 = stablehlo.convert %7269 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %7271 = stablehlo.convert %7270 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %7272 = stablehlo.convert %7271 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %7273 = stablehlo.convert %arg93 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %7274 = stablehlo.dot_general %7272, %7273, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %7275 = stablehlo.convert %7274 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7276 = stablehlo.convert %7275 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7277 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7278 = stablehlo.broadcast_in_dim %7277, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7279 = stablehlo.multiply %7276, %7276 : tensor<1x8xf32>
    %7280 = stablehlo.reduce(%7279 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7281 = stablehlo.divide %7280, %7278 : tensor<1xf32>
    %7282 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7283 = stablehlo.add %7281, %7282 : tensor<1xf32>
    %7284 = stablehlo.rsqrt %7283 : tensor<1xf32>
    %7285 = stablehlo.broadcast_in_dim %7284, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7286 = stablehlo.multiply %7276, %7285 : tensor<1x8xf32>
    %7287 = stablehlo.convert %7286 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7288 = stablehlo.convert %7287 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7289 = stablehlo.broadcast_in_dim %arg87, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7290 = stablehlo.multiply %7288, %7289 : tensor<1x8xf32>
    %7291 = stablehlo.convert %7290 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7292 = stablehlo.convert %7291 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7293 = stablehlo.add %7225, %7292 : tensor<1x8xf32>
    %7294 = stablehlo.convert %7293 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7295 = stablehlo.convert %7294 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7296 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7297 = stablehlo.broadcast_in_dim %7296, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7298 = stablehlo.multiply %7295, %7295 : tensor<1x8xf32>
    %7299 = stablehlo.reduce(%7298 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7300 = stablehlo.divide %7299, %7297 : tensor<1xf32>
    %7301 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7302 = stablehlo.add %7300, %7301 : tensor<1xf32>
    %7303 = stablehlo.rsqrt %7302 : tensor<1xf32>
    %7304 = stablehlo.broadcast_in_dim %7303, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7305 = stablehlo.multiply %7295, %7304 : tensor<1x8xf32>
    %7306 = stablehlo.convert %7305 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7307 = stablehlo.convert %7306 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7308 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7309 = stablehlo.multiply %7307, %7308 : tensor<1x8xf32>
    %7310 = stablehlo.convert %7309 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7311 = stablehlo.convert %7310 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7312 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %7313 = stablehlo.divide %7311, %7312 : tensor<1x8xf32>
    %7314 = stablehlo.convert %7313 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7315 = stablehlo.convert %7314 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7316 = stablehlo.convert %7315 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7317 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %7318 = stablehlo.dot_general %7316, %7317, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %7319 = stablehlo.convert %7318 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %7320 = stablehlo.convert %7319 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %7321 = stablehlo.tanh %7320 : tensor<1x2xf32>
    %7322 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %7323 = stablehlo.broadcast_in_dim %7322, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %7324 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %7325 = stablehlo.broadcast_in_dim %7324, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %7326 = stablehlo.compare GT, %arg77, %7323, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %7327 = stablehlo.select %7326, %7323, %arg77 : tensor<2x2xi1>, tensor<2x2xf32>
    %7328 = stablehlo.compare LT, %7327, %7325, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %7329 = stablehlo.select %7328, %7325, %7327 : tensor<2x2xi1>, tensor<2x2xf32>
    %7330 = stablehlo.dot_general %7321, %7329, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %7331 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %7332 = stablehlo.add %7330, %7331 : tensor<1x2xf32>
    %7333 = stablehlo.subtract %7295, %7083 : tensor<1x8xf32>
    %7334 = stablehlo.convert %7333 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7335 = stablehlo.convert %7334 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7336 = stablehlo.slice %7332 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %7337 = stablehlo.broadcast_in_dim %7336, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %7338 = stablehlo.multiply %7335, %7337 : tensor<1x8xf32>
    %7339 = stablehlo.convert %7338 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7340 = stablehlo.convert %7339 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7341 = stablehlo.add %7083, %7340 : tensor<1x8xf32>
    %7342 = stablehlo.convert %7341 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7343 = stablehlo.convert %7342 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7344 = stablehlo.slice %7332 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %7345 = stablehlo.broadcast_in_dim %7344, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %7346 = stablehlo.multiply %7335, %7345 : tensor<1x8xf32>
    %7347 = stablehlo.convert %7346 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7348 = stablehlo.convert %7347 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7349 = stablehlo.add %7085, %7348 : tensor<1x8xf32>
    %7350 = stablehlo.convert %7349 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7351 = stablehlo.convert %7350 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7352 = stablehlo.broadcast_in_dim %arg76, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7353 = stablehlo.multiply %7343, %7352 : tensor<1x8xf32>
    %7354 = stablehlo.convert %7353 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7355 = stablehlo.convert %7354 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7356 = stablehlo.slice %5695 [0:1, 3:4, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %7357 = stablehlo.reshape %7356 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %7358 = stablehlo.convert %7355 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7359 = stablehlo.convert %arg94 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %7360 = stablehlo.dot_general %7358, %7359, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %7361 = stablehlo.convert %7360 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %7362 = stablehlo.convert %7361 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %7363 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %7364 = stablehlo.broadcast_in_dim %7363, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %7365 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %7366 = stablehlo.broadcast_in_dim %7365, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %7367 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %7368 = stablehlo.broadcast_in_dim %7367, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %7369 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %7370 = stablehlo.broadcast_in_dim %7369, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %7371 = stablehlo.multiply %7362, %7362 : tensor<1x2xf32>
    %7372 = stablehlo.multiply %7371, %7362 : tensor<1x2xf32>
    %7373 = stablehlo.multiply %7366, %7372 : tensor<1x2xf32>
    %7374 = stablehlo.add %7362, %7373 : tensor<1x2xf32>
    %7375 = stablehlo.multiply %7364, %7374 : tensor<1x2xf32>
    %7376 = stablehlo.tanh %7375 : tensor<1x2xf32>
    %7377 = stablehlo.multiply %7368, %7362 : tensor<1x2xf32>
    %7378 = stablehlo.add %7370, %7376 : tensor<1x2xf32>
    %7379 = stablehlo.multiply %7377, %7378 : tensor<1x2xf32>
    %7380 = stablehlo.multiply %7379, %7357 : tensor<1x2xf32>
    %7381 = stablehlo.convert %7380 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %7382 = stablehlo.convert %7381 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %7383 = stablehlo.convert %7382 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %7384 = stablehlo.convert %arg95 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %7385 = stablehlo.dot_general %7383, %7384, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %7386 = stablehlo.convert %7385 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7387 = stablehlo.convert %7386 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7388 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7389 = stablehlo.broadcast_in_dim %7388, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7390 = stablehlo.multiply %7387, %7387 : tensor<1x8xf32>
    %7391 = stablehlo.reduce(%7390 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7392 = stablehlo.divide %7391, %7389 : tensor<1xf32>
    %7393 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7394 = stablehlo.add %7392, %7393 : tensor<1xf32>
    %7395 = stablehlo.rsqrt %7394 : tensor<1xf32>
    %7396 = stablehlo.broadcast_in_dim %7395, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7397 = stablehlo.multiply %7387, %7396 : tensor<1x8xf32>
    %7398 = stablehlo.convert %7397 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7399 = stablehlo.convert %7398 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7400 = stablehlo.broadcast_in_dim %arg96, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7401 = stablehlo.multiply %7399, %7400 : tensor<1x8xf32>
    %7402 = stablehlo.convert %7401 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7403 = stablehlo.convert %7402 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7404 = stablehlo.add %7351, %7403 : tensor<1x8xf32>
    %7405 = stablehlo.convert %7404 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7406 = stablehlo.convert %7405 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7407 = stablehlo.multiply %7343, %7343 : tensor<1x8xf32>
    %7408 = stablehlo.convert %7407 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7409 = stablehlo.convert %7408 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7410 = stablehlo.reduce(%7409 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7411 = stablehlo.convert %7410 : (tensor<1xf32>) -> tensor<1xbf16>
    %7412 = stablehlo.convert %7411 : (tensor<1xbf16>) -> tensor<1xf32>
    %7413 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7414 = stablehlo.broadcast_in_dim %7413, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7415 = stablehlo.divide %7412, %7414 : tensor<1xf32>
    %7416 = stablehlo.convert %7415 : (tensor<1xf32>) -> tensor<1xbf16>
    %7417 = stablehlo.convert %7416 : (tensor<1xbf16>) -> tensor<1xf32>
    %7418 = stablehlo.sqrt %7417 : tensor<1xf32>
    %7419 = stablehlo.convert %7418 : (tensor<1xf32>) -> tensor<1xbf16>
    %7420 = stablehlo.convert %7419 : (tensor<1xbf16>) -> tensor<1xf32>
    %7421 = stablehlo.convert %7406 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7422 = stablehlo.convert %arg6 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %7423 = stablehlo.dot_general %7421, %7422, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %7424 = stablehlo.convert %7423 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7425 = stablehlo.convert %7424 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7426 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7427 = stablehlo.broadcast_in_dim %7426, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7428 = stablehlo.multiply %7425, %7425 : tensor<1x8xf32>
    %7429 = stablehlo.convert %7428 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7430 = stablehlo.convert %7429 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7431 = stablehlo.reduce(%7430 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7432 = stablehlo.convert %7431 : (tensor<1xf32>) -> tensor<1xbf16>
    %7433 = stablehlo.convert %7432 : (tensor<1xbf16>) -> tensor<1xf32>
    %7434 = stablehlo.divide %7433, %7427 : tensor<1xf32>
    %7435 = stablehlo.convert %7434 : (tensor<1xf32>) -> tensor<1xbf16>
    %7436 = stablehlo.convert %7435 : (tensor<1xbf16>) -> tensor<1xf32>
    %7437 = stablehlo.sqrt %7436 : tensor<1xf32>
    %7438 = stablehlo.convert %7437 : (tensor<1xf32>) -> tensor<1xbf16>
    %7439 = stablehlo.convert %7438 : (tensor<1xbf16>) -> tensor<1xf32>
    %7440 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7441 = stablehlo.compare GT, %7439, %7440, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %7442 = stablehlo.select %7441, %7439, %7440 : tensor<1xi1>, tensor<1xf32>
    %7443 = stablehlo.convert %7442 : (tensor<1xf32>) -> tensor<1xbf16>
    %7444 = stablehlo.convert %7443 : (tensor<1xbf16>) -> tensor<1xf32>
    %7445 = stablehlo.divide %7420, %7444 : tensor<1xf32>
    %7446 = stablehlo.convert %7445 : (tensor<1xf32>) -> tensor<1xbf16>
    %7447 = stablehlo.convert %7446 : (tensor<1xbf16>) -> tensor<1xf32>
    %7448 = stablehlo.broadcast_in_dim %7447, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7449 = stablehlo.multiply %7425, %7448 : tensor<1x8xf32>
    %7450 = stablehlo.convert %7449 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7451 = stablehlo.convert %7450 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7452 = stablehlo.reshape %7343 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %7453 = stablehlo.reshape %7451 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %7454 = stablehlo.concatenate %7452, %7453, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %7455 = stablehlo.reduce(%7454 init: %1) applies stablehlo.add across dimensions = [0] : (tensor<2x1x8xf32>, tensor<f32>) -> tensor<1x8xf32>
    %7456 = stablehlo.convert %7455 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7457 = stablehlo.convert %7456 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7458 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %7459 = stablehlo.broadcast_in_dim %7458, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %7460 = stablehlo.multiply %7457, %7459 : tensor<1x8xf32>
    %7461 = stablehlo.convert %7460 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7462 = stablehlo.convert %7461 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7463 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %7464 = stablehlo.broadcast_in_dim %7463, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7465 = stablehlo.multiply %7462, %7462 : tensor<1x8xf32>
    %7466 = stablehlo.reduce(%7465 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %7467 = stablehlo.divide %7466, %7464 : tensor<1xf32>
    %7468 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %7469 = stablehlo.add %7467, %7468 : tensor<1xf32>
    %7470 = stablehlo.rsqrt %7469 : tensor<1xf32>
    %7471 = stablehlo.broadcast_in_dim %7470, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %7472 = stablehlo.multiply %7462, %7471 : tensor<1x8xf32>
    %7473 = stablehlo.convert %7472 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7474 = stablehlo.convert %7473 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7475 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %7476 = stablehlo.multiply %7474, %7475 : tensor<1x8xf32>
    %7477 = stablehlo.convert %7476 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %7478 = stablehlo.convert %7477 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %7479 = stablehlo.reshape %7478 : (tensor<1x8xf32>) -> tensor<8xf32>
    %7480 = stablehlo.convert %7479 : (tensor<8xf32>) -> tensor<8xbf16>
    %7481 = stablehlo.convert %arg0 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %7482 = stablehlo.dot_general %7480, %7481, contracting_dims = [0] x [1] : (tensor<8xbf16>, tensor<12x8xbf16>) -> tensor<12xf32>
    %7483 = stablehlo.convert %7482 : (tensor<12xf32>) -> tensor<12xbf16>
    %7484 = stablehlo.convert %7483 : (tensor<12xbf16>) -> tensor<12xf32>
    %7485 = stablehlo.constant dense<0x41F00000> : tensor<f32>
    %7486 = stablehlo.broadcast_in_dim %7485, dims = [] : (tensor<f32>) -> tensor<12xf32>
    %7487 = stablehlo.divide %7484, %7486 : tensor<12xf32>
    %7488 = stablehlo.convert %7487 : (tensor<12xf32>) -> tensor<12xbf16>
    %7489 = stablehlo.convert %7488 : (tensor<12xbf16>) -> tensor<12xf32>
    %7490 = stablehlo.tanh %7489 : tensor<12xf32>
    %7491 = stablehlo.convert %7490 : (tensor<12xf32>) -> tensor<12xbf16>
    %7492 = stablehlo.convert %7491 : (tensor<12xbf16>) -> tensor<12xf32>
    %7493 = stablehlo.multiply %7492, %7486 : tensor<12xf32>
    %7494 = stablehlo.convert %7493 : (tensor<12xf32>) -> tensor<12xbf16>
    %7495 = stablehlo.convert %7494 : (tensor<12xbf16>) -> tensor<12xf32>
    %7496 = stablehlo.reshape %7495 : (tensor<12xf32>) -> tensor<1x12xf32>
    %7497 = stablehlo.constant dense<0> : tensor<i32>
    %7498 = stablehlo.constant dense<3> : tensor<i32>
    %7499 = stablehlo.reshape %6419 : (tensor<2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %7500 = stablehlo.dynamic_update_slice %5627, %7499, %7498, %7497, %7497, %7497, %7497 : (tensor<4x2x4x1x4xf32>, tensor<1x2x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x4x1x4xf32>
    %7501 = stablehlo.reshape %6421 : (tensor<2x4x1x4xf32>) -> tensor<1x2x4x1x4xf32>
    %7502 = stablehlo.dynamic_update_slice %5629, %7501, %7498, %7497, %7497, %7497, %7497 : (tensor<4x2x4x1x4xf32>, tensor<1x2x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x4x1x4xf32>
    %7503 = stablehlo.concatenate %1877, %3750, dim = 0 : (tensor<1x12xf32>, tensor<1x12xf32>) -> tensor<2x12xf32>
    %7504 = stablehlo.concatenate %7503, %5623, dim = 0 : (tensor<2x12xf32>, tensor<1x12xf32>) -> tensor<3x12xf32>
    %7505 = stablehlo.concatenate %7504, %7496, dim = 0 : (tensor<3x12xf32>, tensor<1x12xf32>) -> tensor<4x12xf32>
    return %7505, %7500, %7502 : tensor<4x12xf32>, tensor<4x2x4x1x4xf32>, tensor<4x2x4x1x4xf32>
  }
}
