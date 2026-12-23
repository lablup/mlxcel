module @decode_step {
  func.func public @main(%arg0: tensor<12x8xf32> loc("model.language_model.embed_tokens.weight"), %arg1: tensor<10x8xf32> loc("model.language_model.embed_tokens_per_layer.weight"), %arg2: tensor<8x8xf32> loc("model.language_model.per_layer_model_projection.weight"), %arg3: tensor<2xf32> loc("model.language_model.per_layer_projection_norm.weight"), %arg4: tensor<8xf32> loc("model.language_model.norm.weight"), %arg5: tensor<8x8xf32> loc("model.language_model.altup_projections.0.weight"), %arg6: tensor<8x8xf32> loc("model.language_model.altup_unembed_projections.0.weight"), %arg7: tensor<8xf32> loc("model.language_model.layers.0.altup.correct_output_scale"), %arg8: tensor<2x2xf32> loc("model.language_model.layers.0.altup.correction_coefs.weight"), %arg9: tensor<2x8xf32> loc("model.language_model.layers.0.altup.modality_router.weight"), %arg10: tensor<8xf32> loc("model.language_model.layers.0.altup.router_norm.weight"), %arg11: tensor<4x2xf32> loc("model.language_model.layers.0.altup.prediction_coefs.weight"), %arg12: tensor<2x8xf32> loc("model.language_model.layers.0.laurel.linear_left.weight"), %arg13: tensor<8x2xf32> loc("model.language_model.layers.0.laurel.linear_right.weight"), %arg14: tensor<8xf32> loc("model.language_model.layers.0.laurel.post_laurel_norm.weight"), %arg15: tensor<8xf32> loc("model.language_model.layers.0.input_layernorm.weight"), %arg16: tensor<8xf32> loc("model.language_model.layers.0.post_attention_layernorm.weight"), %arg17: tensor<8xf32> loc("model.language_model.layers.0.pre_feedforward_layernorm.weight"), %arg18: tensor<8xf32> loc("model.language_model.layers.0.post_feedforward_layernorm.weight"), %arg19: tensor<8x8xf32> loc("model.language_model.layers.0.self_attn.q_proj.weight"), %arg20: tensor<4x8xf32> loc("model.language_model.layers.0.self_attn.k_proj.weight"), %arg21: tensor<4x8xf32> loc("model.language_model.layers.0.self_attn.v_proj.weight"), %arg22: tensor<8x8xf32> loc("model.language_model.layers.0.self_attn.o_proj.weight"), %arg23: tensor<4xf32> loc("model.language_model.layers.0.self_attn.q_norm.weight"), %arg24: tensor<4xf32> loc("model.language_model.layers.0.self_attn.k_norm.weight"), %arg25: tensor<12x8xf32> loc("model.language_model.layers.0.mlp.gate_proj.weight"), %arg26: tensor<12x8xf32> loc("model.language_model.layers.0.mlp.up_proj.weight"), %arg27: tensor<8x12xf32> loc("model.language_model.layers.0.mlp.down_proj.weight"), %arg28: tensor<2x8xf32> loc("model.language_model.layers.0.per_layer_input_gate.weight"), %arg29: tensor<8x2xf32> loc("model.language_model.layers.0.per_layer_projection.weight"), %arg30: tensor<8xf32> loc("model.language_model.layers.0.post_per_layer_input_norm.weight"), %arg31: tensor<8xf32> loc("model.language_model.layers.1.altup.correct_output_scale"), %arg32: tensor<2x2xf32> loc("model.language_model.layers.1.altup.correction_coefs.weight"), %arg33: tensor<2x8xf32> loc("model.language_model.layers.1.altup.modality_router.weight"), %arg34: tensor<8xf32> loc("model.language_model.layers.1.altup.router_norm.weight"), %arg35: tensor<4x2xf32> loc("model.language_model.layers.1.altup.prediction_coefs.weight"), %arg36: tensor<2x8xf32> loc("model.language_model.layers.1.laurel.linear_left.weight"), %arg37: tensor<8x2xf32> loc("model.language_model.layers.1.laurel.linear_right.weight"), %arg38: tensor<8xf32> loc("model.language_model.layers.1.laurel.post_laurel_norm.weight"), %arg39: tensor<8xf32> loc("model.language_model.layers.1.input_layernorm.weight"), %arg40: tensor<8xf32> loc("model.language_model.layers.1.post_attention_layernorm.weight"), %arg41: tensor<8xf32> loc("model.language_model.layers.1.pre_feedforward_layernorm.weight"), %arg42: tensor<8xf32> loc("model.language_model.layers.1.post_feedforward_layernorm.weight"), %arg43: tensor<8x8xf32> loc("model.language_model.layers.1.self_attn.q_proj.weight"), %arg44: tensor<4x8xf32> loc("model.language_model.layers.1.self_attn.k_proj.weight"), %arg45: tensor<4x8xf32> loc("model.language_model.layers.1.self_attn.v_proj.weight"), %arg46: tensor<8x8xf32> loc("model.language_model.layers.1.self_attn.o_proj.weight"), %arg47: tensor<4xf32> loc("model.language_model.layers.1.self_attn.q_norm.weight"), %arg48: tensor<4xf32> loc("model.language_model.layers.1.self_attn.k_norm.weight"), %arg49: tensor<12x8xf32> loc("model.language_model.layers.1.mlp.gate_proj.weight"), %arg50: tensor<12x8xf32> loc("model.language_model.layers.1.mlp.up_proj.weight"), %arg51: tensor<8x12xf32> loc("model.language_model.layers.1.mlp.down_proj.weight"), %arg52: tensor<2x8xf32> loc("model.language_model.layers.1.per_layer_input_gate.weight"), %arg53: tensor<8x2xf32> loc("model.language_model.layers.1.per_layer_projection.weight"), %arg54: tensor<8xf32> loc("model.language_model.layers.1.post_per_layer_input_norm.weight"), %arg55: tensor<8xf32> loc("model.language_model.layers.2.altup.correct_output_scale"), %arg56: tensor<2x2xf32> loc("model.language_model.layers.2.altup.correction_coefs.weight"), %arg57: tensor<2x8xf32> loc("model.language_model.layers.2.altup.modality_router.weight"), %arg58: tensor<8xf32> loc("model.language_model.layers.2.altup.router_norm.weight"), %arg59: tensor<4x2xf32> loc("model.language_model.layers.2.altup.prediction_coefs.weight"), %arg60: tensor<2x8xf32> loc("model.language_model.layers.2.laurel.linear_left.weight"), %arg61: tensor<8x2xf32> loc("model.language_model.layers.2.laurel.linear_right.weight"), %arg62: tensor<8xf32> loc("model.language_model.layers.2.laurel.post_laurel_norm.weight"), %arg63: tensor<8xf32> loc("model.language_model.layers.2.input_layernorm.weight"), %arg64: tensor<8xf32> loc("model.language_model.layers.2.post_attention_layernorm.weight"), %arg65: tensor<8xf32> loc("model.language_model.layers.2.pre_feedforward_layernorm.weight"), %arg66: tensor<8xf32> loc("model.language_model.layers.2.post_feedforward_layernorm.weight"), %arg67: tensor<8x8xf32> loc("model.language_model.layers.2.self_attn.q_proj.weight"), %arg68: tensor<8x8xf32> loc("model.language_model.layers.2.self_attn.o_proj.weight"), %arg69: tensor<4xf32> loc("model.language_model.layers.2.self_attn.q_norm.weight"), %arg70: tensor<12x8xf32> loc("model.language_model.layers.2.mlp.gate_proj.weight"), %arg71: tensor<12x8xf32> loc("model.language_model.layers.2.mlp.up_proj.weight"), %arg72: tensor<8x12xf32> loc("model.language_model.layers.2.mlp.down_proj.weight"), %arg73: tensor<2x8xf32> loc("model.language_model.layers.2.per_layer_input_gate.weight"), %arg74: tensor<8x2xf32> loc("model.language_model.layers.2.per_layer_projection.weight"), %arg75: tensor<8xf32> loc("model.language_model.layers.2.post_per_layer_input_norm.weight"), %arg76: tensor<8xf32> loc("model.language_model.layers.3.altup.correct_output_scale"), %arg77: tensor<2x2xf32> loc("model.language_model.layers.3.altup.correction_coefs.weight"), %arg78: tensor<2x8xf32> loc("model.language_model.layers.3.altup.modality_router.weight"), %arg79: tensor<8xf32> loc("model.language_model.layers.3.altup.router_norm.weight"), %arg80: tensor<4x2xf32> loc("model.language_model.layers.3.altup.prediction_coefs.weight"), %arg81: tensor<2x8xf32> loc("model.language_model.layers.3.laurel.linear_left.weight"), %arg82: tensor<8x2xf32> loc("model.language_model.layers.3.laurel.linear_right.weight"), %arg83: tensor<8xf32> loc("model.language_model.layers.3.laurel.post_laurel_norm.weight"), %arg84: tensor<8xf32> loc("model.language_model.layers.3.input_layernorm.weight"), %arg85: tensor<8xf32> loc("model.language_model.layers.3.post_attention_layernorm.weight"), %arg86: tensor<8xf32> loc("model.language_model.layers.3.pre_feedforward_layernorm.weight"), %arg87: tensor<8xf32> loc("model.language_model.layers.3.post_feedforward_layernorm.weight"), %arg88: tensor<8x8xf32> loc("model.language_model.layers.3.self_attn.q_proj.weight"), %arg89: tensor<8x8xf32> loc("model.language_model.layers.3.self_attn.o_proj.weight"), %arg90: tensor<4xf32> loc("model.language_model.layers.3.self_attn.q_norm.weight"), %arg91: tensor<12x8xf32> loc("model.language_model.layers.3.mlp.gate_proj.weight"), %arg92: tensor<12x8xf32> loc("model.language_model.layers.3.mlp.up_proj.weight"), %arg93: tensor<8x12xf32> loc("model.language_model.layers.3.mlp.down_proj.weight"), %arg94: tensor<2x8xf32> loc("model.language_model.layers.3.per_layer_input_gate.weight"), %arg95: tensor<8x2xf32> loc("model.language_model.layers.3.per_layer_projection.weight"), %arg96: tensor<8xf32> loc("model.language_model.layers.3.post_per_layer_input_norm.weight"), %arg97: tensor<i32> loc("tokens"), %arg98: tensor<i32> loc("positions"), %arg99: tensor<i32> loc("real_len"), %arg100: tensor<2x4x1x4xf32> loc("kcache"), %arg101: tensor<2x4x1x4xf32> loc("vcache")) -> (tensor<i32>, tensor<2x4x1x4xf32>, tensor<2x4x1x4xf32>) {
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
    %11 = stablehlo.reshape %arg97 : (tensor<i32>) -> tensor<1xi32>
    %12 = stablehlo.reshape %11 : (tensor<1xi32>) -> tensor<1x1xi32>
    %13 = "stablehlo.gather"(%arg0, %12) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<12x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %14 = stablehlo.constant dense<0x40350000> : tensor<f32>
    %15 = stablehlo.broadcast_in_dim %14, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %16 = stablehlo.multiply %13, %15 : tensor<1x8xf32>
    %17 = stablehlo.convert %16 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %18 = stablehlo.convert %17 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %19 = stablehlo.constant dense<10> : tensor<i32>
    %20 = stablehlo.broadcast_in_dim %19, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %21 = stablehlo.constant dense<0> : tensor<i32>
    %22 = stablehlo.broadcast_in_dim %21, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %23 = stablehlo.compare GE, %11, %22, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %24 = stablehlo.compare LT, %11, %20, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %25 = stablehlo.select %23, %24, %23 : tensor<1xi1>, tensor<1xi1>
    %26 = stablehlo.select %25, %11, %22 : tensor<1xi1>, tensor<1xi32>
    %27 = stablehlo.reshape %26 : (tensor<1xi32>) -> tensor<1x1xi32>
    %28 = "stablehlo.gather"(%arg1, %27) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<1x1xi32>) -> tensor<1x8xf32>
    %29 = stablehlo.constant dense<0x3FB50000> : tensor<f32>
    %30 = stablehlo.broadcast_in_dim %29, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %31 = stablehlo.multiply %28, %30 : tensor<1x8xf32>
    %32 = stablehlo.convert %31 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %33 = stablehlo.convert %32 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %34 = stablehlo.convert %18 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %35 = stablehlo.convert %arg2 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %36 = stablehlo.dot_general %34, %35, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %37 = stablehlo.convert %36 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %38 = stablehlo.convert %37 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %39 = stablehlo.constant dense<0x3EB50000> : tensor<f32>
    %40 = stablehlo.broadcast_in_dim %39, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %41 = stablehlo.multiply %38, %40 : tensor<1x8xf32>
    %42 = stablehlo.convert %41 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %43 = stablehlo.convert %42 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %44 = stablehlo.reshape %43 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %45 = stablehlo.constant dense<0x40000000> : tensor<f32>
    %46 = stablehlo.broadcast_in_dim %45, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %47 = stablehlo.multiply %44, %44 : tensor<1x4x2xf32>
    %48 = stablehlo.reduce(%47 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x4x2xf32>, tensor<f32>) -> tensor<1x4xf32>
    %49 = stablehlo.divide %48, %46 : tensor<1x4xf32>
    %50 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %51 = stablehlo.add %49, %50 : tensor<1x4xf32>
    %52 = stablehlo.rsqrt %51 : tensor<1x4xf32>
    %53 = stablehlo.broadcast_in_dim %52, dims = [0, 1] : (tensor<1x4xf32>) -> tensor<1x4x2xf32>
    %54 = stablehlo.multiply %44, %53 : tensor<1x4x2xf32>
    %55 = stablehlo.convert %54 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %56 = stablehlo.convert %55 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %57 = stablehlo.broadcast_in_dim %arg3, dims = [2] : (tensor<2xf32>) -> tensor<1x4x2xf32>
    %58 = stablehlo.multiply %56, %57 : tensor<1x4x2xf32>
    %59 = stablehlo.convert %58 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %60 = stablehlo.convert %59 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %61 = stablehlo.reshape %33 : (tensor<1x8xf32>) -> tensor<1x4x2xf32>
    %62 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x4x2xf32>
    %63 = stablehlo.add %60, %61 : tensor<1x4x2xf32>
    %64 = stablehlo.convert %63 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %65 = stablehlo.convert %64 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %66 = stablehlo.multiply %65, %62 : tensor<1x4x2xf32>
    %67 = stablehlo.convert %66 : (tensor<1x4x2xf32>) -> tensor<1x4x2xbf16>
    %68 = stablehlo.convert %67 : (tensor<1x4x2xbf16>) -> tensor<1x4x2xf32>
    %69 = stablehlo.multiply %18, %18 : tensor<1x8xf32>
    %70 = stablehlo.convert %69 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %71 = stablehlo.convert %70 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %72 = stablehlo.reduce(%71 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %73 = stablehlo.convert %72 : (tensor<1xf32>) -> tensor<1xbf16>
    %74 = stablehlo.convert %73 : (tensor<1xbf16>) -> tensor<1xf32>
    %75 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %76 = stablehlo.broadcast_in_dim %75, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %77 = stablehlo.divide %74, %76 : tensor<1xf32>
    %78 = stablehlo.convert %77 : (tensor<1xf32>) -> tensor<1xbf16>
    %79 = stablehlo.convert %78 : (tensor<1xbf16>) -> tensor<1xf32>
    %80 = stablehlo.sqrt %79 : tensor<1xf32>
    %81 = stablehlo.convert %80 : (tensor<1xf32>) -> tensor<1xbf16>
    %82 = stablehlo.convert %81 : (tensor<1xbf16>) -> tensor<1xf32>
    %83 = stablehlo.convert %18 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %84 = stablehlo.convert %arg5 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %85 = stablehlo.dot_general %83, %84, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %86 = stablehlo.convert %85 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %87 = stablehlo.convert %86 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %88 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %89 = stablehlo.broadcast_in_dim %88, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %90 = stablehlo.multiply %87, %87 : tensor<1x8xf32>
    %91 = stablehlo.convert %90 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %92 = stablehlo.convert %91 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %93 = stablehlo.reduce(%92 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %94 = stablehlo.convert %93 : (tensor<1xf32>) -> tensor<1xbf16>
    %95 = stablehlo.convert %94 : (tensor<1xbf16>) -> tensor<1xf32>
    %96 = stablehlo.divide %95, %89 : tensor<1xf32>
    %97 = stablehlo.convert %96 : (tensor<1xf32>) -> tensor<1xbf16>
    %98 = stablehlo.convert %97 : (tensor<1xbf16>) -> tensor<1xf32>
    %99 = stablehlo.sqrt %98 : tensor<1xf32>
    %100 = stablehlo.convert %99 : (tensor<1xf32>) -> tensor<1xbf16>
    %101 = stablehlo.convert %100 : (tensor<1xbf16>) -> tensor<1xf32>
    %102 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %103 = stablehlo.compare GT, %101, %102, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %104 = stablehlo.select %103, %101, %102 : tensor<1xi1>, tensor<1xf32>
    %105 = stablehlo.convert %104 : (tensor<1xf32>) -> tensor<1xbf16>
    %106 = stablehlo.convert %105 : (tensor<1xbf16>) -> tensor<1xf32>
    %107 = stablehlo.divide %82, %106 : tensor<1xf32>
    %108 = stablehlo.convert %107 : (tensor<1xf32>) -> tensor<1xbf16>
    %109 = stablehlo.convert %108 : (tensor<1xbf16>) -> tensor<1xf32>
    %110 = stablehlo.broadcast_in_dim %109, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %111 = stablehlo.multiply %87, %110 : tensor<1x8xf32>
    %112 = stablehlo.convert %111 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %113 = stablehlo.convert %112 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %114 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %115 = stablehlo.broadcast_in_dim %114, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %116 = stablehlo.multiply %18, %18 : tensor<1x8xf32>
    %117 = stablehlo.reduce(%116 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %118 = stablehlo.divide %117, %115 : tensor<1xf32>
    %119 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %120 = stablehlo.add %118, %119 : tensor<1xf32>
    %121 = stablehlo.rsqrt %120 : tensor<1xf32>
    %122 = stablehlo.broadcast_in_dim %121, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %123 = stablehlo.multiply %18, %122 : tensor<1x8xf32>
    %124 = stablehlo.convert %123 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %125 = stablehlo.convert %124 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %126 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %127 = stablehlo.multiply %125, %126 : tensor<1x8xf32>
    %128 = stablehlo.convert %127 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %129 = stablehlo.convert %128 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %130 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %131 = stablehlo.divide %129, %130 : tensor<1x8xf32>
    %132 = stablehlo.convert %131 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %133 = stablehlo.convert %132 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %134 = stablehlo.convert %133 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %135 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %136 = stablehlo.dot_general %134, %135, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %137 = stablehlo.convert %136 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %138 = stablehlo.convert %137 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %139 = stablehlo.tanh %138 : tensor<1x2xf32>
    %140 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %141 = stablehlo.broadcast_in_dim %140, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %142 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %143 = stablehlo.broadcast_in_dim %142, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %144 = stablehlo.compare GT, %arg11, %141, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %145 = stablehlo.select %144, %141, %arg11 : tensor<4x2xi1>, tensor<4x2xf32>
    %146 = stablehlo.compare LT, %145, %143, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %147 = stablehlo.select %146, %143, %145 : tensor<4x2xi1>, tensor<4x2xf32>
    %148 = stablehlo.dot_general %139, %147, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %149 = stablehlo.reshape %148 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %150 = stablehlo.transpose %149, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %151 = stablehlo.reshape %18 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %152 = stablehlo.reshape %113 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %153 = stablehlo.concatenate %151, %152, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %154 = stablehlo.transpose %153, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %155 = stablehlo.dot_general %154, %150, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %156 = stablehlo.transpose %155, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %157 = stablehlo.add %153, %156 : tensor<2x1x8xf32>
    %158 = stablehlo.convert %157 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %159 = stablehlo.convert %158 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %160 = stablehlo.slice %159 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %161 = stablehlo.reshape %160 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %162 = stablehlo.slice %159 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %163 = stablehlo.reshape %162 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %164 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %165 = stablehlo.broadcast_in_dim %164, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %166 = stablehlo.multiply %161, %161 : tensor<1x8xf32>
    %167 = stablehlo.reduce(%166 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %168 = stablehlo.divide %167, %165 : tensor<1xf32>
    %169 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %170 = stablehlo.add %168, %169 : tensor<1xf32>
    %171 = stablehlo.rsqrt %170 : tensor<1xf32>
    %172 = stablehlo.broadcast_in_dim %171, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %173 = stablehlo.multiply %161, %172 : tensor<1x8xf32>
    %174 = stablehlo.convert %173 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %175 = stablehlo.convert %174 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %176 = stablehlo.broadcast_in_dim %arg15, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %177 = stablehlo.multiply %175, %176 : tensor<1x8xf32>
    %178 = stablehlo.convert %177 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %179 = stablehlo.convert %178 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %180 = stablehlo.convert %179 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %181 = stablehlo.convert %arg12 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %182 = stablehlo.dot_general %180, %181, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %183 = stablehlo.convert %182 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %184 = stablehlo.convert %183 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %185 = stablehlo.convert %184 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %186 = stablehlo.convert %arg13 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %187 = stablehlo.dot_general %185, %186, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %188 = stablehlo.convert %187 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %189 = stablehlo.convert %188 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %190 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %191 = stablehlo.broadcast_in_dim %190, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %192 = stablehlo.multiply %189, %189 : tensor<1x8xf32>
    %193 = stablehlo.reduce(%192 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %194 = stablehlo.divide %193, %191 : tensor<1xf32>
    %195 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %196 = stablehlo.add %194, %195 : tensor<1xf32>
    %197 = stablehlo.rsqrt %196 : tensor<1xf32>
    %198 = stablehlo.broadcast_in_dim %197, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %199 = stablehlo.multiply %189, %198 : tensor<1x8xf32>
    %200 = stablehlo.convert %199 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %201 = stablehlo.convert %200 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %202 = stablehlo.broadcast_in_dim %arg14, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %203 = stablehlo.multiply %201, %202 : tensor<1x8xf32>
    %204 = stablehlo.convert %203 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %205 = stablehlo.convert %204 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %206 = stablehlo.add %179, %205 : tensor<1x8xf32>
    %207 = stablehlo.convert %206 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %208 = stablehlo.convert %207 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %209 = stablehlo.reshape %arg98 : (tensor<i32>) -> tensor<1xi32>
    %210 = stablehlo.convert %179 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %211 = stablehlo.convert %arg19 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %212 = stablehlo.dot_general %210, %211, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %213 = stablehlo.convert %212 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %214 = stablehlo.convert %213 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %215 = stablehlo.reshape %214 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %216 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %217 = stablehlo.broadcast_in_dim %216, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %218 = stablehlo.multiply %215, %215 : tensor<1x2x4xf32>
    %219 = stablehlo.reduce(%218 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %220 = stablehlo.divide %219, %217 : tensor<1x2xf32>
    %221 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %222 = stablehlo.add %220, %221 : tensor<1x2xf32>
    %223 = stablehlo.rsqrt %222 : tensor<1x2xf32>
    %224 = stablehlo.broadcast_in_dim %223, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %225 = stablehlo.multiply %215, %224 : tensor<1x2x4xf32>
    %226 = stablehlo.convert %225 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %227 = stablehlo.convert %226 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %228 = stablehlo.broadcast_in_dim %arg23, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %229 = stablehlo.multiply %227, %228 : tensor<1x2x4xf32>
    %230 = stablehlo.convert %229 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %231 = stablehlo.convert %230 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %232 = stablehlo.reshape %arg98 : (tensor<i32>) -> tensor<1xi32>
    %233 = stablehlo.reshape %232 : (tensor<1xi32>) -> tensor<1x1xi32>
    %234 = "stablehlo.gather"(%9, %233) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %235 = "stablehlo.gather"(%10, %233) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %236 = stablehlo.broadcast_in_dim %234, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %237 = stablehlo.broadcast_in_dim %235, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %238 = stablehlo.slice %231 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %239 = stablehlo.slice %231 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %240 = stablehlo.negate %239 : tensor<1x2x2xf32>
    %241 = stablehlo.concatenate %240, %238, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %242 = stablehlo.multiply %231, %236 : tensor<1x2x4xf32>
    %243 = stablehlo.multiply %241, %237 : tensor<1x2x4xf32>
    %244 = stablehlo.add %242, %243 : tensor<1x2x4xf32>
    %245 = stablehlo.convert %244 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %246 = stablehlo.convert %245 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %247 = stablehlo.convert %179 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %248 = stablehlo.convert %arg20 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %249 = stablehlo.dot_general %247, %248, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %250 = stablehlo.convert %249 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %251 = stablehlo.convert %250 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %252 = stablehlo.reshape %251 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %253 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %254 = stablehlo.broadcast_in_dim %253, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %255 = stablehlo.multiply %252, %252 : tensor<1x1x4xf32>
    %256 = stablehlo.reduce(%255 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %257 = stablehlo.divide %256, %254 : tensor<1x1xf32>
    %258 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %259 = stablehlo.add %257, %258 : tensor<1x1xf32>
    %260 = stablehlo.rsqrt %259 : tensor<1x1xf32>
    %261 = stablehlo.broadcast_in_dim %260, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %262 = stablehlo.multiply %252, %261 : tensor<1x1x4xf32>
    %263 = stablehlo.convert %262 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %264 = stablehlo.convert %263 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %265 = stablehlo.broadcast_in_dim %arg24, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %266 = stablehlo.multiply %264, %265 : tensor<1x1x4xf32>
    %267 = stablehlo.convert %266 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %268 = stablehlo.convert %267 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %269 = stablehlo.reshape %209 : (tensor<1xi32>) -> tensor<1x1xi32>
    %270 = "stablehlo.gather"(%9, %269) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %271 = "stablehlo.gather"(%10, %269) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %272 = stablehlo.broadcast_in_dim %270, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %273 = stablehlo.broadcast_in_dim %271, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %274 = stablehlo.slice %268 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %275 = stablehlo.slice %268 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %276 = stablehlo.negate %275 : tensor<1x1x2xf32>
    %277 = stablehlo.concatenate %276, %274, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %278 = stablehlo.multiply %268, %272 : tensor<1x1x4xf32>
    %279 = stablehlo.multiply %277, %273 : tensor<1x1x4xf32>
    %280 = stablehlo.add %278, %279 : tensor<1x1x4xf32>
    %281 = stablehlo.convert %280 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %282 = stablehlo.convert %281 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %283 = stablehlo.convert %179 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %284 = stablehlo.convert %arg21 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %285 = stablehlo.dot_general %283, %284, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %286 = stablehlo.convert %285 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %287 = stablehlo.convert %286 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %288 = stablehlo.reshape %287 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %289 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %290 = stablehlo.broadcast_in_dim %289, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %291 = stablehlo.multiply %288, %288 : tensor<1x1x4xf32>
    %292 = stablehlo.reduce(%291 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %293 = stablehlo.divide %292, %290 : tensor<1x1xf32>
    %294 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %295 = stablehlo.add %293, %294 : tensor<1x1xf32>
    %296 = stablehlo.rsqrt %295 : tensor<1x1xf32>
    %297 = stablehlo.broadcast_in_dim %296, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %298 = stablehlo.multiply %288, %297 : tensor<1x1x4xf32>
    %299 = stablehlo.convert %298 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %300 = stablehlo.convert %299 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %301 = stablehlo.constant dense<0> : tensor<i32>
    %302 = stablehlo.constant dense<0> : tensor<i32>
    %303 = stablehlo.reshape %282 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %304 = stablehlo.dynamic_update_slice %arg100, %303, %301, %arg98, %302, %302 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %305 = stablehlo.reshape %300 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %306 = stablehlo.dynamic_update_slice %arg101, %305, %301, %arg98, %302, %302 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %307 = stablehlo.slice %304 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %308 = stablehlo.reshape %307 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %309 = stablehlo.slice %306 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %310 = stablehlo.reshape %309 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %311 = stablehlo.reshape %246 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %312 = stablehlo.dot_general %311, %308, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %313 = stablehlo.iota dim = 0 : tensor<4xi32>
    %314 = stablehlo.broadcast_in_dim %arg98, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %315 = stablehlo.compare LE, %313, %314, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %316 = stablehlo.constant dense<1> : tensor<i32>
    %317 = stablehlo.subtract %arg98, %316 : tensor<i32>
    %318 = stablehlo.broadcast_in_dim %317, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %319 = stablehlo.compare GE, %313, %318, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %320 = stablehlo.select %315, %319, %315 : tensor<4xi1>, tensor<4xi1>
    %321 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %322 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %323 = stablehlo.select %320, %321, %322 : tensor<4xi1>, tensor<4xf32>
    %324 = stablehlo.broadcast_in_dim %323, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %325 = stablehlo.add %312, %324 : tensor<1x1x2x4xf32>
    %326 = stablehlo.reduce(%325 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %327 = stablehlo.broadcast_in_dim %326, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %328 = stablehlo.subtract %325, %327 : tensor<1x1x2x4xf32>
    %329 = stablehlo.exponential %328 : tensor<1x1x2x4xf32>
    %330 = stablehlo.reduce(%329 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %331 = stablehlo.broadcast_in_dim %330, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %332 = stablehlo.divide %329, %331 : tensor<1x1x2x4xf32>
    %333 = stablehlo.dot_general %332, %310, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %334 = stablehlo.transpose %333, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %335 = stablehlo.reshape %334 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %336 = stablehlo.convert %335 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %337 = stablehlo.convert %336 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %338 = stablehlo.convert %337 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %339 = stablehlo.convert %arg22 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %340 = stablehlo.dot_general %338, %339, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %341 = stablehlo.convert %340 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %342 = stablehlo.convert %341 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %343 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %344 = stablehlo.broadcast_in_dim %343, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %345 = stablehlo.multiply %342, %342 : tensor<1x8xf32>
    %346 = stablehlo.reduce(%345 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %347 = stablehlo.divide %346, %344 : tensor<1xf32>
    %348 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %349 = stablehlo.add %347, %348 : tensor<1xf32>
    %350 = stablehlo.rsqrt %349 : tensor<1xf32>
    %351 = stablehlo.broadcast_in_dim %350, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %352 = stablehlo.multiply %342, %351 : tensor<1x8xf32>
    %353 = stablehlo.convert %352 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %354 = stablehlo.convert %353 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %355 = stablehlo.broadcast_in_dim %arg16, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %356 = stablehlo.multiply %354, %355 : tensor<1x8xf32>
    %357 = stablehlo.convert %356 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %358 = stablehlo.convert %357 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %359 = stablehlo.add %161, %358 : tensor<1x8xf32>
    %360 = stablehlo.convert %359 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %361 = stablehlo.convert %360 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %362 = stablehlo.add %361, %208 : tensor<1x8xf32>
    %363 = stablehlo.convert %362 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %364 = stablehlo.convert %363 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %365 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %366 = stablehlo.multiply %364, %365 : tensor<1x8xf32>
    %367 = stablehlo.convert %366 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %368 = stablehlo.convert %367 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %369 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %370 = stablehlo.broadcast_in_dim %369, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %371 = stablehlo.multiply %368, %368 : tensor<1x8xf32>
    %372 = stablehlo.reduce(%371 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %373 = stablehlo.divide %372, %370 : tensor<1xf32>
    %374 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %375 = stablehlo.add %373, %374 : tensor<1xf32>
    %376 = stablehlo.rsqrt %375 : tensor<1xf32>
    %377 = stablehlo.broadcast_in_dim %376, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %378 = stablehlo.multiply %368, %377 : tensor<1x8xf32>
    %379 = stablehlo.convert %378 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %380 = stablehlo.convert %379 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %381 = stablehlo.broadcast_in_dim %arg17, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %382 = stablehlo.multiply %380, %381 : tensor<1x8xf32>
    %383 = stablehlo.convert %382 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %384 = stablehlo.convert %383 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %385 = stablehlo.convert %384 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %386 = stablehlo.convert %arg25 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %387 = stablehlo.dot_general %385, %386, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %388 = stablehlo.convert %387 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %389 = stablehlo.convert %388 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %390 = stablehlo.convert %384 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %391 = stablehlo.convert %arg26 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %392 = stablehlo.dot_general %390, %391, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %393 = stablehlo.convert %392 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %394 = stablehlo.convert %393 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %395 = stablehlo.constant dense<0x41400000> : tensor<f32>
    %396 = stablehlo.broadcast_in_dim %395, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %397 = stablehlo.reduce(%389 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %398 = stablehlo.divide %397, %396 : tensor<1xf32>
    %399 = stablehlo.convert %398 : (tensor<1xf32>) -> tensor<1xbf16>
    %400 = stablehlo.convert %399 : (tensor<1xbf16>) -> tensor<1xf32>
    %401 = stablehlo.broadcast_in_dim %400, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %402 = stablehlo.subtract %389, %401 : tensor<1x12xf32>
    %403 = stablehlo.convert %402 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %404 = stablehlo.convert %403 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %405 = stablehlo.multiply %404, %404 : tensor<1x12xf32>
    %406 = stablehlo.convert %405 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %407 = stablehlo.convert %406 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %408 = stablehlo.reduce(%407 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x12xf32>, tensor<f32>) -> tensor<1xf32>
    %409 = stablehlo.divide %408, %396 : tensor<1xf32>
    %410 = stablehlo.convert %409 : (tensor<1xf32>) -> tensor<1xbf16>
    %411 = stablehlo.convert %410 : (tensor<1xbf16>) -> tensor<1xf32>
    %412 = stablehlo.sqrt %411 : tensor<1xf32>
    %413 = stablehlo.convert %412 : (tensor<1xf32>) -> tensor<1xbf16>
    %414 = stablehlo.convert %413 : (tensor<1xbf16>) -> tensor<1xf32>
    %415 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %416 = stablehlo.broadcast_in_dim %415, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %417 = stablehlo.multiply %414, %416 : tensor<1xf32>
    %418 = stablehlo.convert %417 : (tensor<1xf32>) -> tensor<1xbf16>
    %419 = stablehlo.convert %418 : (tensor<1xbf16>) -> tensor<1xf32>
    %420 = stablehlo.add %400, %419 : tensor<1xf32>
    %421 = stablehlo.convert %420 : (tensor<1xf32>) -> tensor<1xbf16>
    %422 = stablehlo.convert %421 : (tensor<1xbf16>) -> tensor<1xf32>
    %423 = stablehlo.broadcast_in_dim %422, dims = [0] : (tensor<1xf32>) -> tensor<1x12xf32>
    %424 = stablehlo.subtract %389, %423 : tensor<1x12xf32>
    %425 = stablehlo.convert %424 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %426 = stablehlo.convert %425 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %427 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %428 = stablehlo.compare GT, %426, %427, FLOAT : (tensor<1x12xf32>, tensor<1x12xf32>) -> tensor<1x12xi1>
    %429 = stablehlo.select %428, %426, %427 : tensor<1x12xi1>, tensor<1x12xf32>
    %430 = stablehlo.convert %429 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %431 = stablehlo.convert %430 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %432 = stablehlo.constant dense<0x3F4C0000> : tensor<f32>
    %433 = stablehlo.broadcast_in_dim %432, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %434 = stablehlo.constant dense<0x3D370000> : tensor<f32>
    %435 = stablehlo.broadcast_in_dim %434, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %436 = stablehlo.multiply %431, %431 : tensor<1x12xf32>
    %437 = stablehlo.multiply %436, %431 : tensor<1x12xf32>
    %438 = stablehlo.convert %437 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %439 = stablehlo.convert %438 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %440 = stablehlo.multiply %435, %439 : tensor<1x12xf32>
    %441 = stablehlo.convert %440 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %442 = stablehlo.convert %441 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %443 = stablehlo.add %431, %442 : tensor<1x12xf32>
    %444 = stablehlo.convert %443 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %445 = stablehlo.convert %444 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %446 = stablehlo.multiply %433, %445 : tensor<1x12xf32>
    %447 = stablehlo.convert %446 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %448 = stablehlo.convert %447 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %449 = stablehlo.tanh %448 : tensor<1x12xf32>
    %450 = stablehlo.convert %449 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %451 = stablehlo.convert %450 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %452 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %453 = stablehlo.broadcast_in_dim %452, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %454 = stablehlo.multiply %453, %431 : tensor<1x12xf32>
    %455 = stablehlo.convert %454 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %456 = stablehlo.convert %455 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %457 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %458 = stablehlo.add %457, %451 : tensor<1x12xf32>
    %459 = stablehlo.convert %458 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %460 = stablehlo.convert %459 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %461 = stablehlo.multiply %456, %460 : tensor<1x12xf32>
    %462 = stablehlo.convert %461 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %463 = stablehlo.convert %462 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %464 = stablehlo.multiply %463, %394 : tensor<1x12xf32>
    %465 = stablehlo.convert %464 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %466 = stablehlo.convert %465 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %467 = stablehlo.convert %466 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %468 = stablehlo.convert %arg27 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %469 = stablehlo.dot_general %467, %468, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %470 = stablehlo.convert %469 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %471 = stablehlo.convert %470 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %472 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %473 = stablehlo.broadcast_in_dim %472, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %474 = stablehlo.multiply %471, %471 : tensor<1x8xf32>
    %475 = stablehlo.reduce(%474 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %476 = stablehlo.divide %475, %473 : tensor<1xf32>
    %477 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %478 = stablehlo.add %476, %477 : tensor<1xf32>
    %479 = stablehlo.rsqrt %478 : tensor<1xf32>
    %480 = stablehlo.broadcast_in_dim %479, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %481 = stablehlo.multiply %471, %480 : tensor<1x8xf32>
    %482 = stablehlo.convert %481 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %483 = stablehlo.convert %482 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %484 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %485 = stablehlo.multiply %483, %484 : tensor<1x8xf32>
    %486 = stablehlo.convert %485 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %487 = stablehlo.convert %486 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %488 = stablehlo.add %368, %487 : tensor<1x8xf32>
    %489 = stablehlo.convert %488 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %490 = stablehlo.convert %489 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %491 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %492 = stablehlo.broadcast_in_dim %491, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %493 = stablehlo.multiply %490, %490 : tensor<1x8xf32>
    %494 = stablehlo.reduce(%493 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %495 = stablehlo.divide %494, %492 : tensor<1xf32>
    %496 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %497 = stablehlo.add %495, %496 : tensor<1xf32>
    %498 = stablehlo.rsqrt %497 : tensor<1xf32>
    %499 = stablehlo.broadcast_in_dim %498, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %500 = stablehlo.multiply %490, %499 : tensor<1x8xf32>
    %501 = stablehlo.convert %500 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %502 = stablehlo.convert %501 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %503 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %504 = stablehlo.multiply %502, %503 : tensor<1x8xf32>
    %505 = stablehlo.convert %504 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %506 = stablehlo.convert %505 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %507 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %508 = stablehlo.divide %506, %507 : tensor<1x8xf32>
    %509 = stablehlo.convert %508 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %510 = stablehlo.convert %509 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %511 = stablehlo.convert %510 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %512 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %513 = stablehlo.dot_general %511, %512, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %514 = stablehlo.convert %513 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %515 = stablehlo.convert %514 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %516 = stablehlo.tanh %515 : tensor<1x2xf32>
    %517 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %518 = stablehlo.broadcast_in_dim %517, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %519 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %520 = stablehlo.broadcast_in_dim %519, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %521 = stablehlo.compare GT, %arg8, %518, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %522 = stablehlo.select %521, %518, %arg8 : tensor<2x2xi1>, tensor<2x2xf32>
    %523 = stablehlo.compare LT, %522, %520, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %524 = stablehlo.select %523, %520, %522 : tensor<2x2xi1>, tensor<2x2xf32>
    %525 = stablehlo.dot_general %516, %524, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %526 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %527 = stablehlo.add %525, %526 : tensor<1x2xf32>
    %528 = stablehlo.subtract %490, %161 : tensor<1x8xf32>
    %529 = stablehlo.convert %528 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %530 = stablehlo.convert %529 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %531 = stablehlo.slice %527 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %532 = stablehlo.broadcast_in_dim %531, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %533 = stablehlo.multiply %530, %532 : tensor<1x8xf32>
    %534 = stablehlo.convert %533 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %535 = stablehlo.convert %534 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %536 = stablehlo.add %161, %535 : tensor<1x8xf32>
    %537 = stablehlo.convert %536 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %538 = stablehlo.convert %537 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %539 = stablehlo.slice %527 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %540 = stablehlo.broadcast_in_dim %539, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %541 = stablehlo.multiply %530, %540 : tensor<1x8xf32>
    %542 = stablehlo.convert %541 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %543 = stablehlo.convert %542 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %544 = stablehlo.add %163, %543 : tensor<1x8xf32>
    %545 = stablehlo.convert %544 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %546 = stablehlo.convert %545 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %547 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %548 = stablehlo.multiply %538, %547 : tensor<1x8xf32>
    %549 = stablehlo.convert %548 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %550 = stablehlo.convert %549 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %551 = stablehlo.slice %68 [0:1, 0:1, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %552 = stablehlo.reshape %551 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %553 = stablehlo.convert %550 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %554 = stablehlo.convert %arg28 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %555 = stablehlo.dot_general %553, %554, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %556 = stablehlo.convert %555 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %557 = stablehlo.convert %556 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %558 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %559 = stablehlo.broadcast_in_dim %558, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %560 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %561 = stablehlo.broadcast_in_dim %560, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %562 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %563 = stablehlo.broadcast_in_dim %562, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %564 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %565 = stablehlo.broadcast_in_dim %564, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %566 = stablehlo.multiply %557, %557 : tensor<1x2xf32>
    %567 = stablehlo.multiply %566, %557 : tensor<1x2xf32>
    %568 = stablehlo.multiply %561, %567 : tensor<1x2xf32>
    %569 = stablehlo.add %557, %568 : tensor<1x2xf32>
    %570 = stablehlo.multiply %559, %569 : tensor<1x2xf32>
    %571 = stablehlo.tanh %570 : tensor<1x2xf32>
    %572 = stablehlo.multiply %563, %557 : tensor<1x2xf32>
    %573 = stablehlo.add %565, %571 : tensor<1x2xf32>
    %574 = stablehlo.multiply %572, %573 : tensor<1x2xf32>
    %575 = stablehlo.multiply %574, %552 : tensor<1x2xf32>
    %576 = stablehlo.convert %575 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %577 = stablehlo.convert %576 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %578 = stablehlo.convert %577 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %579 = stablehlo.convert %arg29 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %580 = stablehlo.dot_general %578, %579, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %581 = stablehlo.convert %580 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %582 = stablehlo.convert %581 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %583 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %584 = stablehlo.broadcast_in_dim %583, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %585 = stablehlo.multiply %582, %582 : tensor<1x8xf32>
    %586 = stablehlo.reduce(%585 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %587 = stablehlo.divide %586, %584 : tensor<1xf32>
    %588 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %589 = stablehlo.add %587, %588 : tensor<1xf32>
    %590 = stablehlo.rsqrt %589 : tensor<1xf32>
    %591 = stablehlo.broadcast_in_dim %590, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %592 = stablehlo.multiply %582, %591 : tensor<1x8xf32>
    %593 = stablehlo.convert %592 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %594 = stablehlo.convert %593 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %595 = stablehlo.broadcast_in_dim %arg30, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %596 = stablehlo.multiply %594, %595 : tensor<1x8xf32>
    %597 = stablehlo.convert %596 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %598 = stablehlo.convert %597 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %599 = stablehlo.add %546, %598 : tensor<1x8xf32>
    %600 = stablehlo.convert %599 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %601 = stablehlo.convert %600 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %602 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %603 = stablehlo.broadcast_in_dim %602, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %604 = stablehlo.multiply %538, %538 : tensor<1x8xf32>
    %605 = stablehlo.reduce(%604 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %606 = stablehlo.divide %605, %603 : tensor<1xf32>
    %607 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %608 = stablehlo.add %606, %607 : tensor<1xf32>
    %609 = stablehlo.rsqrt %608 : tensor<1xf32>
    %610 = stablehlo.broadcast_in_dim %609, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %611 = stablehlo.multiply %538, %610 : tensor<1x8xf32>
    %612 = stablehlo.convert %611 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %613 = stablehlo.convert %612 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %614 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %615 = stablehlo.multiply %613, %614 : tensor<1x8xf32>
    %616 = stablehlo.convert %615 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %617 = stablehlo.convert %616 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %618 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %619 = stablehlo.divide %617, %618 : tensor<1x8xf32>
    %620 = stablehlo.convert %619 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %621 = stablehlo.convert %620 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %622 = stablehlo.convert %621 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %623 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %624 = stablehlo.dot_general %622, %623, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %625 = stablehlo.convert %624 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %626 = stablehlo.convert %625 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %627 = stablehlo.tanh %626 : tensor<1x2xf32>
    %628 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %629 = stablehlo.broadcast_in_dim %628, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %630 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %631 = stablehlo.broadcast_in_dim %630, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %632 = stablehlo.compare GT, %arg35, %629, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %633 = stablehlo.select %632, %629, %arg35 : tensor<4x2xi1>, tensor<4x2xf32>
    %634 = stablehlo.compare LT, %633, %631, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %635 = stablehlo.select %634, %631, %633 : tensor<4x2xi1>, tensor<4x2xf32>
    %636 = stablehlo.dot_general %627, %635, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %637 = stablehlo.reshape %636 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %638 = stablehlo.transpose %637, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %639 = stablehlo.reshape %538 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %640 = stablehlo.reshape %601 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %641 = stablehlo.concatenate %639, %640, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %642 = stablehlo.transpose %641, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %643 = stablehlo.dot_general %642, %638, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %644 = stablehlo.transpose %643, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %645 = stablehlo.add %641, %644 : tensor<2x1x8xf32>
    %646 = stablehlo.convert %645 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %647 = stablehlo.convert %646 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %648 = stablehlo.slice %647 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %649 = stablehlo.reshape %648 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %650 = stablehlo.slice %647 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %651 = stablehlo.reshape %650 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %652 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %653 = stablehlo.broadcast_in_dim %652, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %654 = stablehlo.multiply %649, %649 : tensor<1x8xf32>
    %655 = stablehlo.reduce(%654 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %656 = stablehlo.divide %655, %653 : tensor<1xf32>
    %657 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %658 = stablehlo.add %656, %657 : tensor<1xf32>
    %659 = stablehlo.rsqrt %658 : tensor<1xf32>
    %660 = stablehlo.broadcast_in_dim %659, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %661 = stablehlo.multiply %649, %660 : tensor<1x8xf32>
    %662 = stablehlo.convert %661 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %663 = stablehlo.convert %662 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %664 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %665 = stablehlo.multiply %663, %664 : tensor<1x8xf32>
    %666 = stablehlo.convert %665 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %667 = stablehlo.convert %666 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %668 = stablehlo.convert %667 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %669 = stablehlo.convert %arg36 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %670 = stablehlo.dot_general %668, %669, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %671 = stablehlo.convert %670 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %672 = stablehlo.convert %671 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %673 = stablehlo.convert %672 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %674 = stablehlo.convert %arg37 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %675 = stablehlo.dot_general %673, %674, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %676 = stablehlo.convert %675 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %677 = stablehlo.convert %676 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %678 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %679 = stablehlo.broadcast_in_dim %678, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %680 = stablehlo.multiply %677, %677 : tensor<1x8xf32>
    %681 = stablehlo.reduce(%680 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %682 = stablehlo.divide %681, %679 : tensor<1xf32>
    %683 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %684 = stablehlo.add %682, %683 : tensor<1xf32>
    %685 = stablehlo.rsqrt %684 : tensor<1xf32>
    %686 = stablehlo.broadcast_in_dim %685, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %687 = stablehlo.multiply %677, %686 : tensor<1x8xf32>
    %688 = stablehlo.convert %687 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %689 = stablehlo.convert %688 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %690 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %691 = stablehlo.multiply %689, %690 : tensor<1x8xf32>
    %692 = stablehlo.convert %691 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %693 = stablehlo.convert %692 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %694 = stablehlo.add %667, %693 : tensor<1x8xf32>
    %695 = stablehlo.convert %694 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %696 = stablehlo.convert %695 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %697 = stablehlo.reshape %arg98 : (tensor<i32>) -> tensor<1xi32>
    %698 = stablehlo.convert %667 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %699 = stablehlo.convert %arg43 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %700 = stablehlo.dot_general %698, %699, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %701 = stablehlo.convert %700 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %702 = stablehlo.convert %701 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %703 = stablehlo.reshape %702 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %704 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %705 = stablehlo.broadcast_in_dim %704, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %706 = stablehlo.multiply %703, %703 : tensor<1x2x4xf32>
    %707 = stablehlo.reduce(%706 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %708 = stablehlo.divide %707, %705 : tensor<1x2xf32>
    %709 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %710 = stablehlo.add %708, %709 : tensor<1x2xf32>
    %711 = stablehlo.rsqrt %710 : tensor<1x2xf32>
    %712 = stablehlo.broadcast_in_dim %711, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %713 = stablehlo.multiply %703, %712 : tensor<1x2x4xf32>
    %714 = stablehlo.convert %713 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %715 = stablehlo.convert %714 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %716 = stablehlo.broadcast_in_dim %arg47, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %717 = stablehlo.multiply %715, %716 : tensor<1x2x4xf32>
    %718 = stablehlo.convert %717 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %719 = stablehlo.convert %718 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %720 = stablehlo.reshape %arg98 : (tensor<i32>) -> tensor<1xi32>
    %721 = stablehlo.reshape %720 : (tensor<1xi32>) -> tensor<1x1xi32>
    %722 = "stablehlo.gather"(%7, %721) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %723 = "stablehlo.gather"(%8, %721) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %724 = stablehlo.broadcast_in_dim %722, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %725 = stablehlo.broadcast_in_dim %723, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %726 = stablehlo.slice %719 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %727 = stablehlo.slice %719 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %728 = stablehlo.negate %727 : tensor<1x2x2xf32>
    %729 = stablehlo.concatenate %728, %726, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %730 = stablehlo.multiply %719, %724 : tensor<1x2x4xf32>
    %731 = stablehlo.multiply %729, %725 : tensor<1x2x4xf32>
    %732 = stablehlo.add %730, %731 : tensor<1x2x4xf32>
    %733 = stablehlo.convert %732 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %734 = stablehlo.convert %733 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %735 = stablehlo.convert %667 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %736 = stablehlo.convert %arg44 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %737 = stablehlo.dot_general %735, %736, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %738 = stablehlo.convert %737 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %739 = stablehlo.convert %738 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %740 = stablehlo.reshape %739 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %741 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %742 = stablehlo.broadcast_in_dim %741, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %743 = stablehlo.multiply %740, %740 : tensor<1x1x4xf32>
    %744 = stablehlo.reduce(%743 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %745 = stablehlo.divide %744, %742 : tensor<1x1xf32>
    %746 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %747 = stablehlo.add %745, %746 : tensor<1x1xf32>
    %748 = stablehlo.rsqrt %747 : tensor<1x1xf32>
    %749 = stablehlo.broadcast_in_dim %748, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %750 = stablehlo.multiply %740, %749 : tensor<1x1x4xf32>
    %751 = stablehlo.convert %750 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %752 = stablehlo.convert %751 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %753 = stablehlo.broadcast_in_dim %arg48, dims = [2] : (tensor<4xf32>) -> tensor<1x1x4xf32>
    %754 = stablehlo.multiply %752, %753 : tensor<1x1x4xf32>
    %755 = stablehlo.convert %754 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %756 = stablehlo.convert %755 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %757 = stablehlo.reshape %697 : (tensor<1xi32>) -> tensor<1x1xi32>
    %758 = "stablehlo.gather"(%7, %757) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %759 = "stablehlo.gather"(%8, %757) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %760 = stablehlo.broadcast_in_dim %758, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %761 = stablehlo.broadcast_in_dim %759, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %762 = stablehlo.slice %756 [0:1, 0:1, 0:2] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %763 = stablehlo.slice %756 [0:1, 0:1, 2:4] : (tensor<1x1x4xf32>) -> tensor<1x1x2xf32>
    %764 = stablehlo.negate %763 : tensor<1x1x2xf32>
    %765 = stablehlo.concatenate %764, %762, dim = 2 : (tensor<1x1x2xf32>, tensor<1x1x2xf32>) -> tensor<1x1x4xf32>
    %766 = stablehlo.multiply %756, %760 : tensor<1x1x4xf32>
    %767 = stablehlo.multiply %765, %761 : tensor<1x1x4xf32>
    %768 = stablehlo.add %766, %767 : tensor<1x1x4xf32>
    %769 = stablehlo.convert %768 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %770 = stablehlo.convert %769 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %771 = stablehlo.convert %667 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %772 = stablehlo.convert %arg45 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %773 = stablehlo.dot_general %771, %772, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<4x8xbf16>) -> tensor<1x4xf32>
    %774 = stablehlo.convert %773 : (tensor<1x4xf32>) -> tensor<1x4xbf16>
    %775 = stablehlo.convert %774 : (tensor<1x4xbf16>) -> tensor<1x4xf32>
    %776 = stablehlo.reshape %775 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %777 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %778 = stablehlo.broadcast_in_dim %777, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %779 = stablehlo.multiply %776, %776 : tensor<1x1x4xf32>
    %780 = stablehlo.reduce(%779 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x1x4xf32>, tensor<f32>) -> tensor<1x1xf32>
    %781 = stablehlo.divide %780, %778 : tensor<1x1xf32>
    %782 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x1xf32>
    %783 = stablehlo.add %781, %782 : tensor<1x1xf32>
    %784 = stablehlo.rsqrt %783 : tensor<1x1xf32>
    %785 = stablehlo.broadcast_in_dim %784, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x1x4xf32>
    %786 = stablehlo.multiply %776, %785 : tensor<1x1x4xf32>
    %787 = stablehlo.convert %786 : (tensor<1x1x4xf32>) -> tensor<1x1x4xbf16>
    %788 = stablehlo.convert %787 : (tensor<1x1x4xbf16>) -> tensor<1x1x4xf32>
    %789 = stablehlo.constant dense<1> : tensor<i32>
    %790 = stablehlo.constant dense<0> : tensor<i32>
    %791 = stablehlo.reshape %770 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %792 = stablehlo.dynamic_update_slice %304, %791, %789, %arg98, %790, %790 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %793 = stablehlo.reshape %788 : (tensor<1x1x4xf32>) -> tensor<1x1x1x4xf32>
    %794 = stablehlo.dynamic_update_slice %306, %793, %789, %arg98, %790, %790 : (tensor<2x4x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %795 = stablehlo.slice %792 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %796 = stablehlo.reshape %795 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %797 = stablehlo.slice %794 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %798 = stablehlo.reshape %797 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %799 = stablehlo.reshape %734 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %800 = stablehlo.dot_general %799, %796, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %801 = stablehlo.iota dim = 0 : tensor<4xi32>
    %802 = stablehlo.broadcast_in_dim %arg98, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %803 = stablehlo.compare LE, %801, %802, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %804 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %805 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %806 = stablehlo.select %803, %804, %805 : tensor<4xi1>, tensor<4xf32>
    %807 = stablehlo.broadcast_in_dim %806, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %808 = stablehlo.add %800, %807 : tensor<1x1x2x4xf32>
    %809 = stablehlo.reduce(%808 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %810 = stablehlo.broadcast_in_dim %809, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %811 = stablehlo.subtract %808, %810 : tensor<1x1x2x4xf32>
    %812 = stablehlo.exponential %811 : tensor<1x1x2x4xf32>
    %813 = stablehlo.reduce(%812 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %814 = stablehlo.broadcast_in_dim %813, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %815 = stablehlo.divide %812, %814 : tensor<1x1x2x4xf32>
    %816 = stablehlo.dot_general %815, %798, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %817 = stablehlo.transpose %816, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %818 = stablehlo.reshape %817 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %819 = stablehlo.convert %818 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %820 = stablehlo.convert %819 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %821 = stablehlo.convert %820 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %822 = stablehlo.convert %arg46 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %823 = stablehlo.dot_general %821, %822, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %824 = stablehlo.convert %823 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %825 = stablehlo.convert %824 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %826 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %827 = stablehlo.broadcast_in_dim %826, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %828 = stablehlo.multiply %825, %825 : tensor<1x8xf32>
    %829 = stablehlo.reduce(%828 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %830 = stablehlo.divide %829, %827 : tensor<1xf32>
    %831 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %832 = stablehlo.add %830, %831 : tensor<1xf32>
    %833 = stablehlo.rsqrt %832 : tensor<1xf32>
    %834 = stablehlo.broadcast_in_dim %833, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %835 = stablehlo.multiply %825, %834 : tensor<1x8xf32>
    %836 = stablehlo.convert %835 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %837 = stablehlo.convert %836 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %838 = stablehlo.broadcast_in_dim %arg40, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %839 = stablehlo.multiply %837, %838 : tensor<1x8xf32>
    %840 = stablehlo.convert %839 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %841 = stablehlo.convert %840 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %842 = stablehlo.add %649, %841 : tensor<1x8xf32>
    %843 = stablehlo.convert %842 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %844 = stablehlo.convert %843 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %845 = stablehlo.add %844, %696 : tensor<1x8xf32>
    %846 = stablehlo.convert %845 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %847 = stablehlo.convert %846 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %848 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %849 = stablehlo.multiply %847, %848 : tensor<1x8xf32>
    %850 = stablehlo.convert %849 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %851 = stablehlo.convert %850 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %852 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %853 = stablehlo.broadcast_in_dim %852, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %854 = stablehlo.multiply %851, %851 : tensor<1x8xf32>
    %855 = stablehlo.reduce(%854 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %856 = stablehlo.divide %855, %853 : tensor<1xf32>
    %857 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %858 = stablehlo.add %856, %857 : tensor<1xf32>
    %859 = stablehlo.rsqrt %858 : tensor<1xf32>
    %860 = stablehlo.broadcast_in_dim %859, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %861 = stablehlo.multiply %851, %860 : tensor<1x8xf32>
    %862 = stablehlo.convert %861 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %863 = stablehlo.convert %862 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %864 = stablehlo.broadcast_in_dim %arg41, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %865 = stablehlo.multiply %863, %864 : tensor<1x8xf32>
    %866 = stablehlo.convert %865 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %867 = stablehlo.convert %866 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %868 = stablehlo.convert %867 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %869 = stablehlo.convert %arg49 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %870 = stablehlo.dot_general %868, %869, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %871 = stablehlo.convert %870 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %872 = stablehlo.convert %871 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %873 = stablehlo.convert %867 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %874 = stablehlo.convert %arg50 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %875 = stablehlo.dot_general %873, %874, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %876 = stablehlo.convert %875 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %877 = stablehlo.convert %876 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %878 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %879 = stablehlo.broadcast_in_dim %878, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %880 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %881 = stablehlo.broadcast_in_dim %880, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %882 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %883 = stablehlo.broadcast_in_dim %882, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %884 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %885 = stablehlo.broadcast_in_dim %884, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %886 = stablehlo.multiply %872, %872 : tensor<1x12xf32>
    %887 = stablehlo.multiply %886, %872 : tensor<1x12xf32>
    %888 = stablehlo.multiply %881, %887 : tensor<1x12xf32>
    %889 = stablehlo.add %872, %888 : tensor<1x12xf32>
    %890 = stablehlo.multiply %879, %889 : tensor<1x12xf32>
    %891 = stablehlo.tanh %890 : tensor<1x12xf32>
    %892 = stablehlo.multiply %883, %872 : tensor<1x12xf32>
    %893 = stablehlo.add %885, %891 : tensor<1x12xf32>
    %894 = stablehlo.multiply %892, %893 : tensor<1x12xf32>
    %895 = stablehlo.multiply %894, %877 : tensor<1x12xf32>
    %896 = stablehlo.convert %895 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %897 = stablehlo.convert %896 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %898 = stablehlo.convert %897 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %899 = stablehlo.convert %arg51 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %900 = stablehlo.dot_general %898, %899, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %901 = stablehlo.convert %900 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %902 = stablehlo.convert %901 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %903 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %904 = stablehlo.broadcast_in_dim %903, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %905 = stablehlo.multiply %902, %902 : tensor<1x8xf32>
    %906 = stablehlo.reduce(%905 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %907 = stablehlo.divide %906, %904 : tensor<1xf32>
    %908 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %909 = stablehlo.add %907, %908 : tensor<1xf32>
    %910 = stablehlo.rsqrt %909 : tensor<1xf32>
    %911 = stablehlo.broadcast_in_dim %910, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %912 = stablehlo.multiply %902, %911 : tensor<1x8xf32>
    %913 = stablehlo.convert %912 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %914 = stablehlo.convert %913 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %915 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %916 = stablehlo.multiply %914, %915 : tensor<1x8xf32>
    %917 = stablehlo.convert %916 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %918 = stablehlo.convert %917 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %919 = stablehlo.add %851, %918 : tensor<1x8xf32>
    %920 = stablehlo.convert %919 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %921 = stablehlo.convert %920 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %922 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %923 = stablehlo.broadcast_in_dim %922, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %924 = stablehlo.multiply %921, %921 : tensor<1x8xf32>
    %925 = stablehlo.reduce(%924 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %926 = stablehlo.divide %925, %923 : tensor<1xf32>
    %927 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %928 = stablehlo.add %926, %927 : tensor<1xf32>
    %929 = stablehlo.rsqrt %928 : tensor<1xf32>
    %930 = stablehlo.broadcast_in_dim %929, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %931 = stablehlo.multiply %921, %930 : tensor<1x8xf32>
    %932 = stablehlo.convert %931 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %933 = stablehlo.convert %932 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %934 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %935 = stablehlo.multiply %933, %934 : tensor<1x8xf32>
    %936 = stablehlo.convert %935 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %937 = stablehlo.convert %936 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %938 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %939 = stablehlo.divide %937, %938 : tensor<1x8xf32>
    %940 = stablehlo.convert %939 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %941 = stablehlo.convert %940 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %942 = stablehlo.convert %941 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %943 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %944 = stablehlo.dot_general %942, %943, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %945 = stablehlo.convert %944 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %946 = stablehlo.convert %945 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %947 = stablehlo.tanh %946 : tensor<1x2xf32>
    %948 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %949 = stablehlo.broadcast_in_dim %948, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %950 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %951 = stablehlo.broadcast_in_dim %950, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %952 = stablehlo.compare GT, %arg32, %949, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %953 = stablehlo.select %952, %949, %arg32 : tensor<2x2xi1>, tensor<2x2xf32>
    %954 = stablehlo.compare LT, %953, %951, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %955 = stablehlo.select %954, %951, %953 : tensor<2x2xi1>, tensor<2x2xf32>
    %956 = stablehlo.dot_general %947, %955, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %957 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %958 = stablehlo.add %956, %957 : tensor<1x2xf32>
    %959 = stablehlo.subtract %921, %649 : tensor<1x8xf32>
    %960 = stablehlo.convert %959 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %961 = stablehlo.convert %960 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %962 = stablehlo.slice %958 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %963 = stablehlo.broadcast_in_dim %962, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %964 = stablehlo.multiply %961, %963 : tensor<1x8xf32>
    %965 = stablehlo.convert %964 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %966 = stablehlo.convert %965 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %967 = stablehlo.add %649, %966 : tensor<1x8xf32>
    %968 = stablehlo.convert %967 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %969 = stablehlo.convert %968 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %970 = stablehlo.slice %958 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %971 = stablehlo.broadcast_in_dim %970, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %972 = stablehlo.multiply %961, %971 : tensor<1x8xf32>
    %973 = stablehlo.convert %972 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %974 = stablehlo.convert %973 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %975 = stablehlo.add %651, %974 : tensor<1x8xf32>
    %976 = stablehlo.convert %975 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %977 = stablehlo.convert %976 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %978 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %979 = stablehlo.multiply %969, %978 : tensor<1x8xf32>
    %980 = stablehlo.convert %979 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %981 = stablehlo.convert %980 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %982 = stablehlo.slice %68 [0:1, 1:2, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %983 = stablehlo.reshape %982 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %984 = stablehlo.convert %981 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %985 = stablehlo.convert %arg52 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %986 = stablehlo.dot_general %984, %985, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %987 = stablehlo.convert %986 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %988 = stablehlo.convert %987 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %989 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %990 = stablehlo.broadcast_in_dim %989, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %991 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %992 = stablehlo.broadcast_in_dim %991, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %993 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %994 = stablehlo.broadcast_in_dim %993, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %995 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %996 = stablehlo.broadcast_in_dim %995, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %997 = stablehlo.multiply %988, %988 : tensor<1x2xf32>
    %998 = stablehlo.multiply %997, %988 : tensor<1x2xf32>
    %999 = stablehlo.multiply %992, %998 : tensor<1x2xf32>
    %1000 = stablehlo.add %988, %999 : tensor<1x2xf32>
    %1001 = stablehlo.multiply %990, %1000 : tensor<1x2xf32>
    %1002 = stablehlo.tanh %1001 : tensor<1x2xf32>
    %1003 = stablehlo.multiply %994, %988 : tensor<1x2xf32>
    %1004 = stablehlo.add %996, %1002 : tensor<1x2xf32>
    %1005 = stablehlo.multiply %1003, %1004 : tensor<1x2xf32>
    %1006 = stablehlo.multiply %1005, %983 : tensor<1x2xf32>
    %1007 = stablehlo.convert %1006 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1008 = stablehlo.convert %1007 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1009 = stablehlo.convert %1008 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1010 = stablehlo.convert %arg53 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1011 = stablehlo.dot_general %1009, %1010, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1012 = stablehlo.convert %1011 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1013 = stablehlo.convert %1012 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1014 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1015 = stablehlo.broadcast_in_dim %1014, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1016 = stablehlo.multiply %1013, %1013 : tensor<1x8xf32>
    %1017 = stablehlo.reduce(%1016 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1018 = stablehlo.divide %1017, %1015 : tensor<1xf32>
    %1019 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1020 = stablehlo.add %1018, %1019 : tensor<1xf32>
    %1021 = stablehlo.rsqrt %1020 : tensor<1xf32>
    %1022 = stablehlo.broadcast_in_dim %1021, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1023 = stablehlo.multiply %1013, %1022 : tensor<1x8xf32>
    %1024 = stablehlo.convert %1023 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1025 = stablehlo.convert %1024 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1026 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1027 = stablehlo.multiply %1025, %1026 : tensor<1x8xf32>
    %1028 = stablehlo.convert %1027 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1029 = stablehlo.convert %1028 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1030 = stablehlo.add %977, %1029 : tensor<1x8xf32>
    %1031 = stablehlo.convert %1030 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1032 = stablehlo.convert %1031 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1033 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1034 = stablehlo.broadcast_in_dim %1033, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1035 = stablehlo.multiply %969, %969 : tensor<1x8xf32>
    %1036 = stablehlo.reduce(%1035 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1037 = stablehlo.divide %1036, %1034 : tensor<1xf32>
    %1038 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1039 = stablehlo.add %1037, %1038 : tensor<1xf32>
    %1040 = stablehlo.rsqrt %1039 : tensor<1xf32>
    %1041 = stablehlo.broadcast_in_dim %1040, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1042 = stablehlo.multiply %969, %1041 : tensor<1x8xf32>
    %1043 = stablehlo.convert %1042 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1044 = stablehlo.convert %1043 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1045 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1046 = stablehlo.multiply %1044, %1045 : tensor<1x8xf32>
    %1047 = stablehlo.convert %1046 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1048 = stablehlo.convert %1047 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1049 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1050 = stablehlo.divide %1048, %1049 : tensor<1x8xf32>
    %1051 = stablehlo.convert %1050 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1052 = stablehlo.convert %1051 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1053 = stablehlo.convert %1052 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1054 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1055 = stablehlo.dot_general %1053, %1054, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1056 = stablehlo.convert %1055 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1057 = stablehlo.convert %1056 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1058 = stablehlo.tanh %1057 : tensor<1x2xf32>
    %1059 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1060 = stablehlo.broadcast_in_dim %1059, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1061 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1062 = stablehlo.broadcast_in_dim %1061, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1063 = stablehlo.compare GT, %arg59, %1060, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1064 = stablehlo.select %1063, %1060, %arg59 : tensor<4x2xi1>, tensor<4x2xf32>
    %1065 = stablehlo.compare LT, %1064, %1062, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1066 = stablehlo.select %1065, %1062, %1064 : tensor<4x2xi1>, tensor<4x2xf32>
    %1067 = stablehlo.dot_general %1058, %1066, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %1068 = stablehlo.reshape %1067 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %1069 = stablehlo.transpose %1068, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %1070 = stablehlo.reshape %969 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1071 = stablehlo.reshape %1032 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1072 = stablehlo.concatenate %1070, %1071, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %1073 = stablehlo.transpose %1072, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %1074 = stablehlo.dot_general %1073, %1069, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %1075 = stablehlo.transpose %1074, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %1076 = stablehlo.add %1072, %1075 : tensor<2x1x8xf32>
    %1077 = stablehlo.convert %1076 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %1078 = stablehlo.convert %1077 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %1079 = stablehlo.slice %1078 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %1080 = stablehlo.reshape %1079 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %1081 = stablehlo.slice %1078 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %1082 = stablehlo.reshape %1081 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %1083 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1084 = stablehlo.broadcast_in_dim %1083, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1085 = stablehlo.multiply %1080, %1080 : tensor<1x8xf32>
    %1086 = stablehlo.reduce(%1085 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1087 = stablehlo.divide %1086, %1084 : tensor<1xf32>
    %1088 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1089 = stablehlo.add %1087, %1088 : tensor<1xf32>
    %1090 = stablehlo.rsqrt %1089 : tensor<1xf32>
    %1091 = stablehlo.broadcast_in_dim %1090, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1092 = stablehlo.multiply %1080, %1091 : tensor<1x8xf32>
    %1093 = stablehlo.convert %1092 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1094 = stablehlo.convert %1093 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1095 = stablehlo.broadcast_in_dim %arg63, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1096 = stablehlo.multiply %1094, %1095 : tensor<1x8xf32>
    %1097 = stablehlo.convert %1096 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1098 = stablehlo.convert %1097 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1099 = stablehlo.convert %1098 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1100 = stablehlo.convert %arg60 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1101 = stablehlo.dot_general %1099, %1100, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1102 = stablehlo.convert %1101 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1103 = stablehlo.convert %1102 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1104 = stablehlo.convert %1103 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1105 = stablehlo.convert %arg61 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1106 = stablehlo.dot_general %1104, %1105, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1107 = stablehlo.convert %1106 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1108 = stablehlo.convert %1107 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1109 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1110 = stablehlo.broadcast_in_dim %1109, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1111 = stablehlo.multiply %1108, %1108 : tensor<1x8xf32>
    %1112 = stablehlo.reduce(%1111 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1113 = stablehlo.divide %1112, %1110 : tensor<1xf32>
    %1114 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1115 = stablehlo.add %1113, %1114 : tensor<1xf32>
    %1116 = stablehlo.rsqrt %1115 : tensor<1xf32>
    %1117 = stablehlo.broadcast_in_dim %1116, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1118 = stablehlo.multiply %1108, %1117 : tensor<1x8xf32>
    %1119 = stablehlo.convert %1118 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1120 = stablehlo.convert %1119 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1121 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1122 = stablehlo.multiply %1120, %1121 : tensor<1x8xf32>
    %1123 = stablehlo.convert %1122 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1124 = stablehlo.convert %1123 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1125 = stablehlo.add %1098, %1124 : tensor<1x8xf32>
    %1126 = stablehlo.convert %1125 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1127 = stablehlo.convert %1126 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1128 = stablehlo.reshape %arg98 : (tensor<i32>) -> tensor<1xi32>
    %1129 = stablehlo.convert %1098 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1130 = stablehlo.convert %arg67 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1131 = stablehlo.dot_general %1129, %1130, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1132 = stablehlo.convert %1131 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1133 = stablehlo.convert %1132 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1134 = stablehlo.reshape %1133 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %1135 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %1136 = stablehlo.broadcast_in_dim %1135, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1137 = stablehlo.multiply %1134, %1134 : tensor<1x2x4xf32>
    %1138 = stablehlo.reduce(%1137 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %1139 = stablehlo.divide %1138, %1136 : tensor<1x2xf32>
    %1140 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1141 = stablehlo.add %1139, %1140 : tensor<1x2xf32>
    %1142 = stablehlo.rsqrt %1141 : tensor<1x2xf32>
    %1143 = stablehlo.broadcast_in_dim %1142, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %1144 = stablehlo.multiply %1134, %1143 : tensor<1x2x4xf32>
    %1145 = stablehlo.convert %1144 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1146 = stablehlo.convert %1145 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1147 = stablehlo.broadcast_in_dim %arg69, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %1148 = stablehlo.multiply %1146, %1147 : tensor<1x2x4xf32>
    %1149 = stablehlo.convert %1148 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1150 = stablehlo.convert %1149 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1151 = stablehlo.reshape %arg98 : (tensor<i32>) -> tensor<1xi32>
    %1152 = stablehlo.reshape %1151 : (tensor<1xi32>) -> tensor<1x1xi32>
    %1153 = "stablehlo.gather"(%9, %1152) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %1154 = "stablehlo.gather"(%10, %1152) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %1155 = stablehlo.broadcast_in_dim %1153, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %1156 = stablehlo.broadcast_in_dim %1154, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %1157 = stablehlo.slice %1150 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %1158 = stablehlo.slice %1150 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %1159 = stablehlo.negate %1158 : tensor<1x2x2xf32>
    %1160 = stablehlo.concatenate %1159, %1157, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %1161 = stablehlo.multiply %1150, %1155 : tensor<1x2x4xf32>
    %1162 = stablehlo.multiply %1160, %1156 : tensor<1x2x4xf32>
    %1163 = stablehlo.add %1161, %1162 : tensor<1x2x4xf32>
    %1164 = stablehlo.convert %1163 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1165 = stablehlo.convert %1164 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1166 = stablehlo.slice %792 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1167 = stablehlo.reshape %1166 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1168 = stablehlo.slice %794 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1169 = stablehlo.reshape %1168 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1170 = stablehlo.reshape %1165 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %1171 = stablehlo.dot_general %1170, %1167, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %1172 = stablehlo.iota dim = 0 : tensor<4xi32>
    %1173 = stablehlo.broadcast_in_dim %arg98, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %1174 = stablehlo.compare LE, %1172, %1173, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %1175 = stablehlo.constant dense<1> : tensor<i32>
    %1176 = stablehlo.subtract %arg98, %1175 : tensor<i32>
    %1177 = stablehlo.broadcast_in_dim %1176, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %1178 = stablehlo.compare GE, %1172, %1177, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %1179 = stablehlo.select %1174, %1178, %1174 : tensor<4xi1>, tensor<4xi1>
    %1180 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1181 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1182 = stablehlo.select %1179, %1180, %1181 : tensor<4xi1>, tensor<4xf32>
    %1183 = stablehlo.broadcast_in_dim %1182, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %1184 = stablehlo.add %1171, %1183 : tensor<1x1x2x4xf32>
    %1185 = stablehlo.reduce(%1184 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %1186 = stablehlo.broadcast_in_dim %1185, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %1187 = stablehlo.subtract %1184, %1186 : tensor<1x1x2x4xf32>
    %1188 = stablehlo.exponential %1187 : tensor<1x1x2x4xf32>
    %1189 = stablehlo.reduce(%1188 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %1190 = stablehlo.broadcast_in_dim %1189, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %1191 = stablehlo.divide %1188, %1190 : tensor<1x1x2x4xf32>
    %1192 = stablehlo.dot_general %1191, %1169, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %1193 = stablehlo.transpose %1192, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %1194 = stablehlo.reshape %1193 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %1195 = stablehlo.convert %1194 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1196 = stablehlo.convert %1195 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1197 = stablehlo.convert %1196 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1198 = stablehlo.convert %arg68 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1199 = stablehlo.dot_general %1197, %1198, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1200 = stablehlo.convert %1199 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1201 = stablehlo.convert %1200 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1202 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1203 = stablehlo.broadcast_in_dim %1202, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1204 = stablehlo.multiply %1201, %1201 : tensor<1x8xf32>
    %1205 = stablehlo.reduce(%1204 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1206 = stablehlo.divide %1205, %1203 : tensor<1xf32>
    %1207 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1208 = stablehlo.add %1206, %1207 : tensor<1xf32>
    %1209 = stablehlo.rsqrt %1208 : tensor<1xf32>
    %1210 = stablehlo.broadcast_in_dim %1209, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1211 = stablehlo.multiply %1201, %1210 : tensor<1x8xf32>
    %1212 = stablehlo.convert %1211 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1213 = stablehlo.convert %1212 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1214 = stablehlo.broadcast_in_dim %arg64, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1215 = stablehlo.multiply %1213, %1214 : tensor<1x8xf32>
    %1216 = stablehlo.convert %1215 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1217 = stablehlo.convert %1216 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1218 = stablehlo.add %1080, %1217 : tensor<1x8xf32>
    %1219 = stablehlo.convert %1218 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1220 = stablehlo.convert %1219 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1221 = stablehlo.add %1220, %1127 : tensor<1x8xf32>
    %1222 = stablehlo.convert %1221 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1223 = stablehlo.convert %1222 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1224 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1225 = stablehlo.multiply %1223, %1224 : tensor<1x8xf32>
    %1226 = stablehlo.convert %1225 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1227 = stablehlo.convert %1226 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1228 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1229 = stablehlo.broadcast_in_dim %1228, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1230 = stablehlo.multiply %1227, %1227 : tensor<1x8xf32>
    %1231 = stablehlo.reduce(%1230 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1232 = stablehlo.divide %1231, %1229 : tensor<1xf32>
    %1233 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1234 = stablehlo.add %1232, %1233 : tensor<1xf32>
    %1235 = stablehlo.rsqrt %1234 : tensor<1xf32>
    %1236 = stablehlo.broadcast_in_dim %1235, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1237 = stablehlo.multiply %1227, %1236 : tensor<1x8xf32>
    %1238 = stablehlo.convert %1237 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1239 = stablehlo.convert %1238 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1240 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1241 = stablehlo.multiply %1239, %1240 : tensor<1x8xf32>
    %1242 = stablehlo.convert %1241 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1243 = stablehlo.convert %1242 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1244 = stablehlo.convert %1243 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1245 = stablehlo.convert %arg70 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1246 = stablehlo.dot_general %1244, %1245, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %1247 = stablehlo.convert %1246 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1248 = stablehlo.convert %1247 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1249 = stablehlo.convert %1243 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1250 = stablehlo.convert %arg71 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1251 = stablehlo.dot_general %1249, %1250, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %1252 = stablehlo.convert %1251 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1253 = stablehlo.convert %1252 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1254 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1255 = stablehlo.broadcast_in_dim %1254, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1256 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1257 = stablehlo.broadcast_in_dim %1256, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1258 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1259 = stablehlo.broadcast_in_dim %1258, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1260 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1261 = stablehlo.broadcast_in_dim %1260, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1262 = stablehlo.multiply %1248, %1248 : tensor<1x12xf32>
    %1263 = stablehlo.multiply %1262, %1248 : tensor<1x12xf32>
    %1264 = stablehlo.multiply %1257, %1263 : tensor<1x12xf32>
    %1265 = stablehlo.add %1248, %1264 : tensor<1x12xf32>
    %1266 = stablehlo.multiply %1255, %1265 : tensor<1x12xf32>
    %1267 = stablehlo.tanh %1266 : tensor<1x12xf32>
    %1268 = stablehlo.multiply %1259, %1248 : tensor<1x12xf32>
    %1269 = stablehlo.add %1261, %1267 : tensor<1x12xf32>
    %1270 = stablehlo.multiply %1268, %1269 : tensor<1x12xf32>
    %1271 = stablehlo.multiply %1270, %1253 : tensor<1x12xf32>
    %1272 = stablehlo.convert %1271 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1273 = stablehlo.convert %1272 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1274 = stablehlo.convert %1273 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1275 = stablehlo.convert %arg72 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %1276 = stablehlo.dot_general %1274, %1275, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %1277 = stablehlo.convert %1276 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1278 = stablehlo.convert %1277 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1279 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1280 = stablehlo.broadcast_in_dim %1279, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1281 = stablehlo.multiply %1278, %1278 : tensor<1x8xf32>
    %1282 = stablehlo.reduce(%1281 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1283 = stablehlo.divide %1282, %1280 : tensor<1xf32>
    %1284 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1285 = stablehlo.add %1283, %1284 : tensor<1xf32>
    %1286 = stablehlo.rsqrt %1285 : tensor<1xf32>
    %1287 = stablehlo.broadcast_in_dim %1286, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1288 = stablehlo.multiply %1278, %1287 : tensor<1x8xf32>
    %1289 = stablehlo.convert %1288 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1290 = stablehlo.convert %1289 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1291 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1292 = stablehlo.multiply %1290, %1291 : tensor<1x8xf32>
    %1293 = stablehlo.convert %1292 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1294 = stablehlo.convert %1293 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1295 = stablehlo.add %1227, %1294 : tensor<1x8xf32>
    %1296 = stablehlo.convert %1295 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1297 = stablehlo.convert %1296 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1298 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1299 = stablehlo.broadcast_in_dim %1298, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1300 = stablehlo.multiply %1297, %1297 : tensor<1x8xf32>
    %1301 = stablehlo.reduce(%1300 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1302 = stablehlo.divide %1301, %1299 : tensor<1xf32>
    %1303 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1304 = stablehlo.add %1302, %1303 : tensor<1xf32>
    %1305 = stablehlo.rsqrt %1304 : tensor<1xf32>
    %1306 = stablehlo.broadcast_in_dim %1305, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1307 = stablehlo.multiply %1297, %1306 : tensor<1x8xf32>
    %1308 = stablehlo.convert %1307 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1309 = stablehlo.convert %1308 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1310 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1311 = stablehlo.multiply %1309, %1310 : tensor<1x8xf32>
    %1312 = stablehlo.convert %1311 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1313 = stablehlo.convert %1312 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1314 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1315 = stablehlo.divide %1313, %1314 : tensor<1x8xf32>
    %1316 = stablehlo.convert %1315 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1317 = stablehlo.convert %1316 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1318 = stablehlo.convert %1317 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1319 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1320 = stablehlo.dot_general %1318, %1319, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1321 = stablehlo.convert %1320 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1322 = stablehlo.convert %1321 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1323 = stablehlo.tanh %1322 : tensor<1x2xf32>
    %1324 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1325 = stablehlo.broadcast_in_dim %1324, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1326 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1327 = stablehlo.broadcast_in_dim %1326, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1328 = stablehlo.compare GT, %arg56, %1325, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1329 = stablehlo.select %1328, %1325, %arg56 : tensor<2x2xi1>, tensor<2x2xf32>
    %1330 = stablehlo.compare LT, %1329, %1327, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1331 = stablehlo.select %1330, %1327, %1329 : tensor<2x2xi1>, tensor<2x2xf32>
    %1332 = stablehlo.dot_general %1323, %1331, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %1333 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1334 = stablehlo.add %1332, %1333 : tensor<1x2xf32>
    %1335 = stablehlo.subtract %1297, %1080 : tensor<1x8xf32>
    %1336 = stablehlo.convert %1335 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1337 = stablehlo.convert %1336 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1338 = stablehlo.slice %1334 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %1339 = stablehlo.broadcast_in_dim %1338, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %1340 = stablehlo.multiply %1337, %1339 : tensor<1x8xf32>
    %1341 = stablehlo.convert %1340 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1342 = stablehlo.convert %1341 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1343 = stablehlo.add %1080, %1342 : tensor<1x8xf32>
    %1344 = stablehlo.convert %1343 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1345 = stablehlo.convert %1344 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1346 = stablehlo.slice %1334 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %1347 = stablehlo.broadcast_in_dim %1346, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %1348 = stablehlo.multiply %1337, %1347 : tensor<1x8xf32>
    %1349 = stablehlo.convert %1348 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1350 = stablehlo.convert %1349 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1351 = stablehlo.add %1082, %1350 : tensor<1x8xf32>
    %1352 = stablehlo.convert %1351 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1353 = stablehlo.convert %1352 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1354 = stablehlo.broadcast_in_dim %arg55, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1355 = stablehlo.multiply %1345, %1354 : tensor<1x8xf32>
    %1356 = stablehlo.convert %1355 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1357 = stablehlo.convert %1356 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1358 = stablehlo.slice %68 [0:1, 2:3, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %1359 = stablehlo.reshape %1358 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %1360 = stablehlo.convert %1357 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1361 = stablehlo.convert %arg73 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1362 = stablehlo.dot_general %1360, %1361, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1363 = stablehlo.convert %1362 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1364 = stablehlo.convert %1363 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1365 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1366 = stablehlo.broadcast_in_dim %1365, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1367 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1368 = stablehlo.broadcast_in_dim %1367, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1369 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1370 = stablehlo.broadcast_in_dim %1369, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1371 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1372 = stablehlo.broadcast_in_dim %1371, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1373 = stablehlo.multiply %1364, %1364 : tensor<1x2xf32>
    %1374 = stablehlo.multiply %1373, %1364 : tensor<1x2xf32>
    %1375 = stablehlo.multiply %1368, %1374 : tensor<1x2xf32>
    %1376 = stablehlo.add %1364, %1375 : tensor<1x2xf32>
    %1377 = stablehlo.multiply %1366, %1376 : tensor<1x2xf32>
    %1378 = stablehlo.tanh %1377 : tensor<1x2xf32>
    %1379 = stablehlo.multiply %1370, %1364 : tensor<1x2xf32>
    %1380 = stablehlo.add %1372, %1378 : tensor<1x2xf32>
    %1381 = stablehlo.multiply %1379, %1380 : tensor<1x2xf32>
    %1382 = stablehlo.multiply %1381, %1359 : tensor<1x2xf32>
    %1383 = stablehlo.convert %1382 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1384 = stablehlo.convert %1383 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1385 = stablehlo.convert %1384 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1386 = stablehlo.convert %arg74 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1387 = stablehlo.dot_general %1385, %1386, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1388 = stablehlo.convert %1387 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1389 = stablehlo.convert %1388 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1390 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1391 = stablehlo.broadcast_in_dim %1390, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1392 = stablehlo.multiply %1389, %1389 : tensor<1x8xf32>
    %1393 = stablehlo.reduce(%1392 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1394 = stablehlo.divide %1393, %1391 : tensor<1xf32>
    %1395 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1396 = stablehlo.add %1394, %1395 : tensor<1xf32>
    %1397 = stablehlo.rsqrt %1396 : tensor<1xf32>
    %1398 = stablehlo.broadcast_in_dim %1397, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1399 = stablehlo.multiply %1389, %1398 : tensor<1x8xf32>
    %1400 = stablehlo.convert %1399 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1401 = stablehlo.convert %1400 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1402 = stablehlo.broadcast_in_dim %arg75, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1403 = stablehlo.multiply %1401, %1402 : tensor<1x8xf32>
    %1404 = stablehlo.convert %1403 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1405 = stablehlo.convert %1404 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1406 = stablehlo.add %1353, %1405 : tensor<1x8xf32>
    %1407 = stablehlo.convert %1406 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1408 = stablehlo.convert %1407 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1409 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1410 = stablehlo.broadcast_in_dim %1409, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1411 = stablehlo.multiply %1345, %1345 : tensor<1x8xf32>
    %1412 = stablehlo.reduce(%1411 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1413 = stablehlo.divide %1412, %1410 : tensor<1xf32>
    %1414 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1415 = stablehlo.add %1413, %1414 : tensor<1xf32>
    %1416 = stablehlo.rsqrt %1415 : tensor<1xf32>
    %1417 = stablehlo.broadcast_in_dim %1416, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1418 = stablehlo.multiply %1345, %1417 : tensor<1x8xf32>
    %1419 = stablehlo.convert %1418 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1420 = stablehlo.convert %1419 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1421 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1422 = stablehlo.multiply %1420, %1421 : tensor<1x8xf32>
    %1423 = stablehlo.convert %1422 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1424 = stablehlo.convert %1423 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1425 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1426 = stablehlo.divide %1424, %1425 : tensor<1x8xf32>
    %1427 = stablehlo.convert %1426 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1428 = stablehlo.convert %1427 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1429 = stablehlo.convert %1428 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1430 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1431 = stablehlo.dot_general %1429, %1430, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1432 = stablehlo.convert %1431 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1433 = stablehlo.convert %1432 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1434 = stablehlo.tanh %1433 : tensor<1x2xf32>
    %1435 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1436 = stablehlo.broadcast_in_dim %1435, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1437 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1438 = stablehlo.broadcast_in_dim %1437, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1439 = stablehlo.compare GT, %arg80, %1436, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1440 = stablehlo.select %1439, %1436, %arg80 : tensor<4x2xi1>, tensor<4x2xf32>
    %1441 = stablehlo.compare LT, %1440, %1438, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1442 = stablehlo.select %1441, %1438, %1440 : tensor<4x2xi1>, tensor<4x2xf32>
    %1443 = stablehlo.dot_general %1434, %1442, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<4x2xf32>) -> tensor<1x4xf32>
    %1444 = stablehlo.reshape %1443 : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
    %1445 = stablehlo.transpose %1444, dims = [0, 2, 1] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
    %1446 = stablehlo.reshape %1345 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1447 = stablehlo.reshape %1408 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1448 = stablehlo.concatenate %1446, %1447, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %1449 = stablehlo.transpose %1448, dims = [1, 2, 0] : (tensor<2x1x8xf32>) -> tensor<1x8x2xf32>
    %1450 = stablehlo.dot_general %1449, %1445, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<1x8x2xf32>, tensor<1x2x2xf32>) -> tensor<1x8x2xf32>
    %1451 = stablehlo.transpose %1450, dims = [2, 0, 1] : (tensor<1x8x2xf32>) -> tensor<2x1x8xf32>
    %1452 = stablehlo.add %1448, %1451 : tensor<2x1x8xf32>
    %1453 = stablehlo.convert %1452 : (tensor<2x1x8xf32>) -> tensor<2x1x8xbf16>
    %1454 = stablehlo.convert %1453 : (tensor<2x1x8xbf16>) -> tensor<2x1x8xf32>
    %1455 = stablehlo.slice %1454 [0:1, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %1456 = stablehlo.reshape %1455 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %1457 = stablehlo.slice %1454 [1:2, 0:1, 0:8] : (tensor<2x1x8xf32>) -> tensor<1x1x8xf32>
    %1458 = stablehlo.reshape %1457 : (tensor<1x1x8xf32>) -> tensor<1x8xf32>
    %1459 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1460 = stablehlo.broadcast_in_dim %1459, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1461 = stablehlo.multiply %1456, %1456 : tensor<1x8xf32>
    %1462 = stablehlo.reduce(%1461 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1463 = stablehlo.divide %1462, %1460 : tensor<1xf32>
    %1464 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1465 = stablehlo.add %1463, %1464 : tensor<1xf32>
    %1466 = stablehlo.rsqrt %1465 : tensor<1xf32>
    %1467 = stablehlo.broadcast_in_dim %1466, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1468 = stablehlo.multiply %1456, %1467 : tensor<1x8xf32>
    %1469 = stablehlo.convert %1468 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1470 = stablehlo.convert %1469 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1471 = stablehlo.broadcast_in_dim %arg84, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1472 = stablehlo.multiply %1470, %1471 : tensor<1x8xf32>
    %1473 = stablehlo.convert %1472 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1474 = stablehlo.convert %1473 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1475 = stablehlo.convert %1474 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1476 = stablehlo.convert %arg81 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1477 = stablehlo.dot_general %1475, %1476, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1478 = stablehlo.convert %1477 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1479 = stablehlo.convert %1478 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1480 = stablehlo.convert %1479 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1481 = stablehlo.convert %arg82 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1482 = stablehlo.dot_general %1480, %1481, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1483 = stablehlo.convert %1482 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1484 = stablehlo.convert %1483 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1485 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1486 = stablehlo.broadcast_in_dim %1485, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1487 = stablehlo.multiply %1484, %1484 : tensor<1x8xf32>
    %1488 = stablehlo.reduce(%1487 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1489 = stablehlo.divide %1488, %1486 : tensor<1xf32>
    %1490 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1491 = stablehlo.add %1489, %1490 : tensor<1xf32>
    %1492 = stablehlo.rsqrt %1491 : tensor<1xf32>
    %1493 = stablehlo.broadcast_in_dim %1492, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1494 = stablehlo.multiply %1484, %1493 : tensor<1x8xf32>
    %1495 = stablehlo.convert %1494 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1496 = stablehlo.convert %1495 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1497 = stablehlo.broadcast_in_dim %arg83, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1498 = stablehlo.multiply %1496, %1497 : tensor<1x8xf32>
    %1499 = stablehlo.convert %1498 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1500 = stablehlo.convert %1499 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1501 = stablehlo.add %1474, %1500 : tensor<1x8xf32>
    %1502 = stablehlo.convert %1501 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1503 = stablehlo.convert %1502 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1504 = stablehlo.reshape %arg98 : (tensor<i32>) -> tensor<1xi32>
    %1505 = stablehlo.convert %1474 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1506 = stablehlo.convert %arg88 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1507 = stablehlo.dot_general %1505, %1506, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1508 = stablehlo.convert %1507 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1509 = stablehlo.convert %1508 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1510 = stablehlo.reshape %1509 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %1511 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %1512 = stablehlo.broadcast_in_dim %1511, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1513 = stablehlo.multiply %1510, %1510 : tensor<1x2x4xf32>
    %1514 = stablehlo.reduce(%1513 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %1515 = stablehlo.divide %1514, %1512 : tensor<1x2xf32>
    %1516 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1517 = stablehlo.add %1515, %1516 : tensor<1x2xf32>
    %1518 = stablehlo.rsqrt %1517 : tensor<1x2xf32>
    %1519 = stablehlo.broadcast_in_dim %1518, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %1520 = stablehlo.multiply %1510, %1519 : tensor<1x2x4xf32>
    %1521 = stablehlo.convert %1520 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1522 = stablehlo.convert %1521 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1523 = stablehlo.broadcast_in_dim %arg90, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %1524 = stablehlo.multiply %1522, %1523 : tensor<1x2x4xf32>
    %1525 = stablehlo.convert %1524 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1526 = stablehlo.convert %1525 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1527 = stablehlo.reshape %arg98 : (tensor<i32>) -> tensor<1xi32>
    %1528 = stablehlo.reshape %1527 : (tensor<1xi32>) -> tensor<1x1xi32>
    %1529 = "stablehlo.gather"(%7, %1528) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %1530 = "stablehlo.gather"(%8, %1528) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<1x1xi32>) -> tensor<1x4xf32>
    %1531 = stablehlo.broadcast_in_dim %1529, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %1532 = stablehlo.broadcast_in_dim %1530, dims = [0, 2] : (tensor<1x4xf32>) -> tensor<1x2x4xf32>
    %1533 = stablehlo.slice %1526 [0:1, 0:2, 0:2] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %1534 = stablehlo.slice %1526 [0:1, 0:2, 2:4] : (tensor<1x2x4xf32>) -> tensor<1x2x2xf32>
    %1535 = stablehlo.negate %1534 : tensor<1x2x2xf32>
    %1536 = stablehlo.concatenate %1535, %1533, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
    %1537 = stablehlo.multiply %1526, %1531 : tensor<1x2x4xf32>
    %1538 = stablehlo.multiply %1536, %1532 : tensor<1x2x4xf32>
    %1539 = stablehlo.add %1537, %1538 : tensor<1x2x4xf32>
    %1540 = stablehlo.convert %1539 : (tensor<1x2x4xf32>) -> tensor<1x2x4xbf16>
    %1541 = stablehlo.convert %1540 : (tensor<1x2x4xbf16>) -> tensor<1x2x4xf32>
    %1542 = stablehlo.slice %792 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1543 = stablehlo.reshape %1542 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1544 = stablehlo.slice %794 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1545 = stablehlo.reshape %1544 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1546 = stablehlo.reshape %1541 : (tensor<1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %1547 = stablehlo.dot_general %1546, %1543, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %1548 = stablehlo.iota dim = 0 : tensor<4xi32>
    %1549 = stablehlo.broadcast_in_dim %arg98, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %1550 = stablehlo.compare LE, %1548, %1549, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %1551 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1552 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1553 = stablehlo.select %1550, %1551, %1552 : tensor<4xi1>, tensor<4xf32>
    %1554 = stablehlo.broadcast_in_dim %1553, dims = [3] : (tensor<4xf32>) -> tensor<1x1x2x4xf32>
    %1555 = stablehlo.add %1547, %1554 : tensor<1x1x2x4xf32>
    %1556 = stablehlo.reduce(%1555 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %1557 = stablehlo.broadcast_in_dim %1556, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %1558 = stablehlo.subtract %1555, %1557 : tensor<1x1x2x4xf32>
    %1559 = stablehlo.exponential %1558 : tensor<1x1x2x4xf32>
    %1560 = stablehlo.reduce(%1559 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x1x2x4xf32>, tensor<f32>) -> tensor<1x1x2xf32>
    %1561 = stablehlo.broadcast_in_dim %1560, dims = [0, 1, 2] : (tensor<1x1x2xf32>) -> tensor<1x1x2x4xf32>
    %1562 = stablehlo.divide %1559, %1561 : tensor<1x1x2x4xf32>
    %1563 = stablehlo.dot_general %1562, %1545, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x1x2x4xf32>
    %1564 = stablehlo.transpose %1563, dims = [1, 0, 2, 3] : (tensor<1x1x2x4xf32>) -> tensor<1x1x2x4xf32>
    %1565 = stablehlo.reshape %1564 : (tensor<1x1x2x4xf32>) -> tensor<1x8xf32>
    %1566 = stablehlo.convert %1565 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1567 = stablehlo.convert %1566 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1568 = stablehlo.convert %1567 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1569 = stablehlo.convert %arg89 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1570 = stablehlo.dot_general %1568, %1569, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1571 = stablehlo.convert %1570 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1572 = stablehlo.convert %1571 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1573 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1574 = stablehlo.broadcast_in_dim %1573, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1575 = stablehlo.multiply %1572, %1572 : tensor<1x8xf32>
    %1576 = stablehlo.reduce(%1575 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1577 = stablehlo.divide %1576, %1574 : tensor<1xf32>
    %1578 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1579 = stablehlo.add %1577, %1578 : tensor<1xf32>
    %1580 = stablehlo.rsqrt %1579 : tensor<1xf32>
    %1581 = stablehlo.broadcast_in_dim %1580, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1582 = stablehlo.multiply %1572, %1581 : tensor<1x8xf32>
    %1583 = stablehlo.convert %1582 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1584 = stablehlo.convert %1583 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1585 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1586 = stablehlo.multiply %1584, %1585 : tensor<1x8xf32>
    %1587 = stablehlo.convert %1586 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1588 = stablehlo.convert %1587 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1589 = stablehlo.add %1456, %1588 : tensor<1x8xf32>
    %1590 = stablehlo.convert %1589 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1591 = stablehlo.convert %1590 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1592 = stablehlo.add %1591, %1503 : tensor<1x8xf32>
    %1593 = stablehlo.convert %1592 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1594 = stablehlo.convert %1593 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1595 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1596 = stablehlo.multiply %1594, %1595 : tensor<1x8xf32>
    %1597 = stablehlo.convert %1596 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1598 = stablehlo.convert %1597 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1599 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1600 = stablehlo.broadcast_in_dim %1599, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1601 = stablehlo.multiply %1598, %1598 : tensor<1x8xf32>
    %1602 = stablehlo.reduce(%1601 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1603 = stablehlo.divide %1602, %1600 : tensor<1xf32>
    %1604 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1605 = stablehlo.add %1603, %1604 : tensor<1xf32>
    %1606 = stablehlo.rsqrt %1605 : tensor<1xf32>
    %1607 = stablehlo.broadcast_in_dim %1606, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1608 = stablehlo.multiply %1598, %1607 : tensor<1x8xf32>
    %1609 = stablehlo.convert %1608 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1610 = stablehlo.convert %1609 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1611 = stablehlo.broadcast_in_dim %arg86, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1612 = stablehlo.multiply %1610, %1611 : tensor<1x8xf32>
    %1613 = stablehlo.convert %1612 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1614 = stablehlo.convert %1613 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1615 = stablehlo.convert %1614 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1616 = stablehlo.convert %arg91 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1617 = stablehlo.dot_general %1615, %1616, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %1618 = stablehlo.convert %1617 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1619 = stablehlo.convert %1618 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1620 = stablehlo.convert %1614 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1621 = stablehlo.convert %arg92 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1622 = stablehlo.dot_general %1620, %1621, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<12x8xbf16>) -> tensor<1x12xf32>
    %1623 = stablehlo.convert %1622 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1624 = stablehlo.convert %1623 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1625 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1626 = stablehlo.broadcast_in_dim %1625, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1627 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1628 = stablehlo.broadcast_in_dim %1627, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1629 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1630 = stablehlo.broadcast_in_dim %1629, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1631 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1632 = stablehlo.broadcast_in_dim %1631, dims = [] : (tensor<f32>) -> tensor<1x12xf32>
    %1633 = stablehlo.multiply %1619, %1619 : tensor<1x12xf32>
    %1634 = stablehlo.multiply %1633, %1619 : tensor<1x12xf32>
    %1635 = stablehlo.multiply %1628, %1634 : tensor<1x12xf32>
    %1636 = stablehlo.add %1619, %1635 : tensor<1x12xf32>
    %1637 = stablehlo.multiply %1626, %1636 : tensor<1x12xf32>
    %1638 = stablehlo.tanh %1637 : tensor<1x12xf32>
    %1639 = stablehlo.multiply %1630, %1619 : tensor<1x12xf32>
    %1640 = stablehlo.add %1632, %1638 : tensor<1x12xf32>
    %1641 = stablehlo.multiply %1639, %1640 : tensor<1x12xf32>
    %1642 = stablehlo.multiply %1641, %1624 : tensor<1x12xf32>
    %1643 = stablehlo.convert %1642 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1644 = stablehlo.convert %1643 : (tensor<1x12xbf16>) -> tensor<1x12xf32>
    %1645 = stablehlo.convert %1644 : (tensor<1x12xf32>) -> tensor<1x12xbf16>
    %1646 = stablehlo.convert %arg93 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %1647 = stablehlo.dot_general %1645, %1646, contracting_dims = [1] x [1] : (tensor<1x12xbf16>, tensor<8x12xbf16>) -> tensor<1x8xf32>
    %1648 = stablehlo.convert %1647 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1649 = stablehlo.convert %1648 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1650 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1651 = stablehlo.broadcast_in_dim %1650, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1652 = stablehlo.multiply %1649, %1649 : tensor<1x8xf32>
    %1653 = stablehlo.reduce(%1652 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1654 = stablehlo.divide %1653, %1651 : tensor<1xf32>
    %1655 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1656 = stablehlo.add %1654, %1655 : tensor<1xf32>
    %1657 = stablehlo.rsqrt %1656 : tensor<1xf32>
    %1658 = stablehlo.broadcast_in_dim %1657, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1659 = stablehlo.multiply %1649, %1658 : tensor<1x8xf32>
    %1660 = stablehlo.convert %1659 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1661 = stablehlo.convert %1660 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1662 = stablehlo.broadcast_in_dim %arg87, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1663 = stablehlo.multiply %1661, %1662 : tensor<1x8xf32>
    %1664 = stablehlo.convert %1663 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1665 = stablehlo.convert %1664 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1666 = stablehlo.add %1598, %1665 : tensor<1x8xf32>
    %1667 = stablehlo.convert %1666 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1668 = stablehlo.convert %1667 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1669 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1670 = stablehlo.broadcast_in_dim %1669, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1671 = stablehlo.multiply %1668, %1668 : tensor<1x8xf32>
    %1672 = stablehlo.reduce(%1671 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1673 = stablehlo.divide %1672, %1670 : tensor<1xf32>
    %1674 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1675 = stablehlo.add %1673, %1674 : tensor<1xf32>
    %1676 = stablehlo.rsqrt %1675 : tensor<1xf32>
    %1677 = stablehlo.broadcast_in_dim %1676, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1678 = stablehlo.multiply %1668, %1677 : tensor<1x8xf32>
    %1679 = stablehlo.convert %1678 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1680 = stablehlo.convert %1679 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1681 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1682 = stablehlo.multiply %1680, %1681 : tensor<1x8xf32>
    %1683 = stablehlo.convert %1682 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1684 = stablehlo.convert %1683 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1685 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1686 = stablehlo.divide %1684, %1685 : tensor<1x8xf32>
    %1687 = stablehlo.convert %1686 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1688 = stablehlo.convert %1687 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1689 = stablehlo.convert %1688 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1690 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1691 = stablehlo.dot_general %1689, %1690, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1692 = stablehlo.convert %1691 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1693 = stablehlo.convert %1692 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1694 = stablehlo.tanh %1693 : tensor<1x2xf32>
    %1695 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1696 = stablehlo.broadcast_in_dim %1695, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1697 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1698 = stablehlo.broadcast_in_dim %1697, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1699 = stablehlo.compare GT, %arg77, %1696, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1700 = stablehlo.select %1699, %1696, %arg77 : tensor<2x2xi1>, tensor<2x2xf32>
    %1701 = stablehlo.compare LT, %1700, %1698, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1702 = stablehlo.select %1701, %1698, %1700 : tensor<2x2xi1>, tensor<2x2xf32>
    %1703 = stablehlo.dot_general %1694, %1702, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
    %1704 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1705 = stablehlo.add %1703, %1704 : tensor<1x2xf32>
    %1706 = stablehlo.subtract %1668, %1456 : tensor<1x8xf32>
    %1707 = stablehlo.convert %1706 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1708 = stablehlo.convert %1707 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1709 = stablehlo.slice %1705 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %1710 = stablehlo.broadcast_in_dim %1709, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %1711 = stablehlo.multiply %1708, %1710 : tensor<1x8xf32>
    %1712 = stablehlo.convert %1711 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1713 = stablehlo.convert %1712 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1714 = stablehlo.add %1456, %1713 : tensor<1x8xf32>
    %1715 = stablehlo.convert %1714 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1716 = stablehlo.convert %1715 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1717 = stablehlo.slice %1705 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %1718 = stablehlo.broadcast_in_dim %1717, dims = [0, 1] : (tensor<1x1xf32>) -> tensor<1x8xf32>
    %1719 = stablehlo.multiply %1708, %1718 : tensor<1x8xf32>
    %1720 = stablehlo.convert %1719 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1721 = stablehlo.convert %1720 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1722 = stablehlo.add %1458, %1721 : tensor<1x8xf32>
    %1723 = stablehlo.convert %1722 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1724 = stablehlo.convert %1723 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1725 = stablehlo.broadcast_in_dim %arg76, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1726 = stablehlo.multiply %1716, %1725 : tensor<1x8xf32>
    %1727 = stablehlo.convert %1726 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1728 = stablehlo.convert %1727 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1729 = stablehlo.slice %68 [0:1, 3:4, 0:2] : (tensor<1x4x2xf32>) -> tensor<1x1x2xf32>
    %1730 = stablehlo.reshape %1729 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %1731 = stablehlo.convert %1728 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1732 = stablehlo.convert %arg94 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1733 = stablehlo.dot_general %1731, %1732, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<2x8xbf16>) -> tensor<1x2xf32>
    %1734 = stablehlo.convert %1733 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1735 = stablehlo.convert %1734 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1736 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1737 = stablehlo.broadcast_in_dim %1736, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1738 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1739 = stablehlo.broadcast_in_dim %1738, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1740 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1741 = stablehlo.broadcast_in_dim %1740, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1742 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1743 = stablehlo.broadcast_in_dim %1742, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %1744 = stablehlo.multiply %1735, %1735 : tensor<1x2xf32>
    %1745 = stablehlo.multiply %1744, %1735 : tensor<1x2xf32>
    %1746 = stablehlo.multiply %1739, %1745 : tensor<1x2xf32>
    %1747 = stablehlo.add %1735, %1746 : tensor<1x2xf32>
    %1748 = stablehlo.multiply %1737, %1747 : tensor<1x2xf32>
    %1749 = stablehlo.tanh %1748 : tensor<1x2xf32>
    %1750 = stablehlo.multiply %1741, %1735 : tensor<1x2xf32>
    %1751 = stablehlo.add %1743, %1749 : tensor<1x2xf32>
    %1752 = stablehlo.multiply %1750, %1751 : tensor<1x2xf32>
    %1753 = stablehlo.multiply %1752, %1730 : tensor<1x2xf32>
    %1754 = stablehlo.convert %1753 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1755 = stablehlo.convert %1754 : (tensor<1x2xbf16>) -> tensor<1x2xf32>
    %1756 = stablehlo.convert %1755 : (tensor<1x2xf32>) -> tensor<1x2xbf16>
    %1757 = stablehlo.convert %arg95 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1758 = stablehlo.dot_general %1756, %1757, contracting_dims = [1] x [1] : (tensor<1x2xbf16>, tensor<8x2xbf16>) -> tensor<1x8xf32>
    %1759 = stablehlo.convert %1758 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1760 = stablehlo.convert %1759 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1761 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1762 = stablehlo.broadcast_in_dim %1761, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1763 = stablehlo.multiply %1760, %1760 : tensor<1x8xf32>
    %1764 = stablehlo.reduce(%1763 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1765 = stablehlo.divide %1764, %1762 : tensor<1xf32>
    %1766 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1767 = stablehlo.add %1765, %1766 : tensor<1xf32>
    %1768 = stablehlo.rsqrt %1767 : tensor<1xf32>
    %1769 = stablehlo.broadcast_in_dim %1768, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1770 = stablehlo.multiply %1760, %1769 : tensor<1x8xf32>
    %1771 = stablehlo.convert %1770 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1772 = stablehlo.convert %1771 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1773 = stablehlo.broadcast_in_dim %arg96, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1774 = stablehlo.multiply %1772, %1773 : tensor<1x8xf32>
    %1775 = stablehlo.convert %1774 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1776 = stablehlo.convert %1775 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1777 = stablehlo.add %1724, %1776 : tensor<1x8xf32>
    %1778 = stablehlo.convert %1777 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1779 = stablehlo.convert %1778 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1780 = stablehlo.multiply %1716, %1716 : tensor<1x8xf32>
    %1781 = stablehlo.convert %1780 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1782 = stablehlo.convert %1781 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1783 = stablehlo.reduce(%1782 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1784 = stablehlo.convert %1783 : (tensor<1xf32>) -> tensor<1xbf16>
    %1785 = stablehlo.convert %1784 : (tensor<1xbf16>) -> tensor<1xf32>
    %1786 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1787 = stablehlo.broadcast_in_dim %1786, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1788 = stablehlo.divide %1785, %1787 : tensor<1xf32>
    %1789 = stablehlo.convert %1788 : (tensor<1xf32>) -> tensor<1xbf16>
    %1790 = stablehlo.convert %1789 : (tensor<1xbf16>) -> tensor<1xf32>
    %1791 = stablehlo.sqrt %1790 : tensor<1xf32>
    %1792 = stablehlo.convert %1791 : (tensor<1xf32>) -> tensor<1xbf16>
    %1793 = stablehlo.convert %1792 : (tensor<1xbf16>) -> tensor<1xf32>
    %1794 = stablehlo.convert %1779 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1795 = stablehlo.convert %arg6 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1796 = stablehlo.dot_general %1794, %1795, contracting_dims = [1] x [1] : (tensor<1x8xbf16>, tensor<8x8xbf16>) -> tensor<1x8xf32>
    %1797 = stablehlo.convert %1796 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1798 = stablehlo.convert %1797 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1799 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1800 = stablehlo.broadcast_in_dim %1799, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1801 = stablehlo.multiply %1798, %1798 : tensor<1x8xf32>
    %1802 = stablehlo.convert %1801 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1803 = stablehlo.convert %1802 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1804 = stablehlo.reduce(%1803 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1805 = stablehlo.convert %1804 : (tensor<1xf32>) -> tensor<1xbf16>
    %1806 = stablehlo.convert %1805 : (tensor<1xbf16>) -> tensor<1xf32>
    %1807 = stablehlo.divide %1806, %1800 : tensor<1xf32>
    %1808 = stablehlo.convert %1807 : (tensor<1xf32>) -> tensor<1xbf16>
    %1809 = stablehlo.convert %1808 : (tensor<1xbf16>) -> tensor<1xf32>
    %1810 = stablehlo.sqrt %1809 : tensor<1xf32>
    %1811 = stablehlo.convert %1810 : (tensor<1xf32>) -> tensor<1xbf16>
    %1812 = stablehlo.convert %1811 : (tensor<1xbf16>) -> tensor<1xf32>
    %1813 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1814 = stablehlo.compare GT, %1812, %1813, FLOAT : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xi1>
    %1815 = stablehlo.select %1814, %1812, %1813 : tensor<1xi1>, tensor<1xf32>
    %1816 = stablehlo.convert %1815 : (tensor<1xf32>) -> tensor<1xbf16>
    %1817 = stablehlo.convert %1816 : (tensor<1xbf16>) -> tensor<1xf32>
    %1818 = stablehlo.divide %1793, %1817 : tensor<1xf32>
    %1819 = stablehlo.convert %1818 : (tensor<1xf32>) -> tensor<1xbf16>
    %1820 = stablehlo.convert %1819 : (tensor<1xbf16>) -> tensor<1xf32>
    %1821 = stablehlo.broadcast_in_dim %1820, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1822 = stablehlo.multiply %1798, %1821 : tensor<1x8xf32>
    %1823 = stablehlo.convert %1822 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1824 = stablehlo.convert %1823 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1825 = stablehlo.reshape %1716 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1826 = stablehlo.reshape %1824 : (tensor<1x8xf32>) -> tensor<1x1x8xf32>
    %1827 = stablehlo.concatenate %1825, %1826, dim = 0 : (tensor<1x1x8xf32>, tensor<1x1x8xf32>) -> tensor<2x1x8xf32>
    %1828 = stablehlo.reduce(%1827 init: %1) applies stablehlo.add across dimensions = [0] : (tensor<2x1x8xf32>, tensor<f32>) -> tensor<1x8xf32>
    %1829 = stablehlo.convert %1828 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1830 = stablehlo.convert %1829 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1831 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1832 = stablehlo.broadcast_in_dim %1831, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %1833 = stablehlo.multiply %1830, %1832 : tensor<1x8xf32>
    %1834 = stablehlo.convert %1833 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1835 = stablehlo.convert %1834 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1836 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1837 = stablehlo.broadcast_in_dim %1836, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1838 = stablehlo.multiply %1835, %1835 : tensor<1x8xf32>
    %1839 = stablehlo.reduce(%1838 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %1840 = stablehlo.divide %1839, %1837 : tensor<1xf32>
    %1841 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %1842 = stablehlo.add %1840, %1841 : tensor<1xf32>
    %1843 = stablehlo.rsqrt %1842 : tensor<1xf32>
    %1844 = stablehlo.broadcast_in_dim %1843, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %1845 = stablehlo.multiply %1835, %1844 : tensor<1x8xf32>
    %1846 = stablehlo.convert %1845 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1847 = stablehlo.convert %1846 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1848 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %1849 = stablehlo.multiply %1847, %1848 : tensor<1x8xf32>
    %1850 = stablehlo.convert %1849 : (tensor<1x8xf32>) -> tensor<1x8xbf16>
    %1851 = stablehlo.convert %1850 : (tensor<1x8xbf16>) -> tensor<1x8xf32>
    %1852 = stablehlo.reshape %1851 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1853 = stablehlo.convert %1852 : (tensor<8xf32>) -> tensor<8xbf16>
    %1854 = stablehlo.convert %arg0 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1855 = stablehlo.dot_general %1853, %1854, contracting_dims = [0] x [1] : (tensor<8xbf16>, tensor<12x8xbf16>) -> tensor<12xf32>
    %1856 = stablehlo.convert %1855 : (tensor<12xf32>) -> tensor<12xbf16>
    %1857 = stablehlo.convert %1856 : (tensor<12xbf16>) -> tensor<12xf32>
    %1858 = stablehlo.constant dense<0x41F00000> : tensor<f32>
    %1859 = stablehlo.broadcast_in_dim %1858, dims = [] : (tensor<f32>) -> tensor<12xf32>
    %1860 = stablehlo.divide %1857, %1859 : tensor<12xf32>
    %1861 = stablehlo.convert %1860 : (tensor<12xf32>) -> tensor<12xbf16>
    %1862 = stablehlo.convert %1861 : (tensor<12xbf16>) -> tensor<12xf32>
    %1863 = stablehlo.tanh %1862 : tensor<12xf32>
    %1864 = stablehlo.convert %1863 : (tensor<12xf32>) -> tensor<12xbf16>
    %1865 = stablehlo.convert %1864 : (tensor<12xbf16>) -> tensor<12xf32>
    %1866 = stablehlo.multiply %1865, %1859 : tensor<12xf32>
    %1867 = stablehlo.convert %1866 : (tensor<12xf32>) -> tensor<12xbf16>
    %1868 = stablehlo.convert %1867 : (tensor<12xbf16>) -> tensor<12xf32>
    %1869 = stablehlo.constant dense<0> : tensor<i32>
    %1870 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1871 = stablehlo.iota dim = 0 : tensor<12xi32>
    %1872:2 = stablehlo.reduce(%1868 init: %1870), (%1871 init: %1869) across dimensions = [0] : (tensor<12xf32>, tensor<12xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %1873 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1874 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1875 = stablehlo.or %1873, %1874 : tensor<i1>
      %1876 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1877 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %1878 = stablehlo.and %1876, %1877 : tensor<i1>
      %1879 = stablehlo.or %1875, %1878 : tensor<i1>
      %1880 = stablehlo.select %1875, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %1881 = stablehlo.select %1879, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %1880, %1881 : tensor<f32>, tensor<i32>
    }
    return %1872#1, %792, %794 : tensor<i32>, tensor<2x4x1x4xf32>, tensor<2x4x1x4xf32>
  }
}
