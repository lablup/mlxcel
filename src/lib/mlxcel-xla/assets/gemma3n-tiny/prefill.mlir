module @prefill {
  func.func public @main(%arg0: tensor<12x8xf32> loc("model.language_model.embed_tokens.weight"), %arg1: tensor<10x8xf32> loc("model.language_model.embed_tokens_per_layer.weight"), %arg2: tensor<8x8xf32> loc("model.language_model.per_layer_model_projection.weight"), %arg3: tensor<2xf32> loc("model.language_model.per_layer_projection_norm.weight"), %arg4: tensor<8xf32> loc("model.language_model.norm.weight"), %arg5: tensor<8x8xf32> loc("model.language_model.altup_projections.0.weight"), %arg6: tensor<8x8xf32> loc("model.language_model.altup_unembed_projections.0.weight"), %arg7: tensor<8xf32> loc("model.language_model.layers.0.altup.correct_output_scale"), %arg8: tensor<2x2xf32> loc("model.language_model.layers.0.altup.correction_coefs.weight"), %arg9: tensor<2x8xf32> loc("model.language_model.layers.0.altup.modality_router.weight"), %arg10: tensor<8xf32> loc("model.language_model.layers.0.altup.router_norm.weight"), %arg11: tensor<4x2xf32> loc("model.language_model.layers.0.altup.prediction_coefs.weight"), %arg12: tensor<2x8xf32> loc("model.language_model.layers.0.laurel.linear_left.weight"), %arg13: tensor<8x2xf32> loc("model.language_model.layers.0.laurel.linear_right.weight"), %arg14: tensor<8xf32> loc("model.language_model.layers.0.laurel.post_laurel_norm.weight"), %arg15: tensor<8xf32> loc("model.language_model.layers.0.input_layernorm.weight"), %arg16: tensor<8xf32> loc("model.language_model.layers.0.post_attention_layernorm.weight"), %arg17: tensor<8xf32> loc("model.language_model.layers.0.pre_feedforward_layernorm.weight"), %arg18: tensor<8xf32> loc("model.language_model.layers.0.post_feedforward_layernorm.weight"), %arg19: tensor<8x8xf32> loc("model.language_model.layers.0.self_attn.q_proj.weight"), %arg20: tensor<4x8xf32> loc("model.language_model.layers.0.self_attn.k_proj.weight"), %arg21: tensor<4x8xf32> loc("model.language_model.layers.0.self_attn.v_proj.weight"), %arg22: tensor<8x8xf32> loc("model.language_model.layers.0.self_attn.o_proj.weight"), %arg23: tensor<4xf32> loc("model.language_model.layers.0.self_attn.q_norm.weight"), %arg24: tensor<4xf32> loc("model.language_model.layers.0.self_attn.k_norm.weight"), %arg25: tensor<12x8xf32> loc("model.language_model.layers.0.mlp.gate_proj.weight"), %arg26: tensor<12x8xf32> loc("model.language_model.layers.0.mlp.up_proj.weight"), %arg27: tensor<8x12xf32> loc("model.language_model.layers.0.mlp.down_proj.weight"), %arg28: tensor<2x8xf32> loc("model.language_model.layers.0.per_layer_input_gate.weight"), %arg29: tensor<8x2xf32> loc("model.language_model.layers.0.per_layer_projection.weight"), %arg30: tensor<8xf32> loc("model.language_model.layers.0.post_per_layer_input_norm.weight"), %arg31: tensor<8xf32> loc("model.language_model.layers.1.altup.correct_output_scale"), %arg32: tensor<2x2xf32> loc("model.language_model.layers.1.altup.correction_coefs.weight"), %arg33: tensor<2x8xf32> loc("model.language_model.layers.1.altup.modality_router.weight"), %arg34: tensor<8xf32> loc("model.language_model.layers.1.altup.router_norm.weight"), %arg35: tensor<4x2xf32> loc("model.language_model.layers.1.altup.prediction_coefs.weight"), %arg36: tensor<2x8xf32> loc("model.language_model.layers.1.laurel.linear_left.weight"), %arg37: tensor<8x2xf32> loc("model.language_model.layers.1.laurel.linear_right.weight"), %arg38: tensor<8xf32> loc("model.language_model.layers.1.laurel.post_laurel_norm.weight"), %arg39: tensor<8xf32> loc("model.language_model.layers.1.input_layernorm.weight"), %arg40: tensor<8xf32> loc("model.language_model.layers.1.post_attention_layernorm.weight"), %arg41: tensor<8xf32> loc("model.language_model.layers.1.pre_feedforward_layernorm.weight"), %arg42: tensor<8xf32> loc("model.language_model.layers.1.post_feedforward_layernorm.weight"), %arg43: tensor<8x8xf32> loc("model.language_model.layers.1.self_attn.q_proj.weight"), %arg44: tensor<4x8xf32> loc("model.language_model.layers.1.self_attn.k_proj.weight"), %arg45: tensor<4x8xf32> loc("model.language_model.layers.1.self_attn.v_proj.weight"), %arg46: tensor<8x8xf32> loc("model.language_model.layers.1.self_attn.o_proj.weight"), %arg47: tensor<4xf32> loc("model.language_model.layers.1.self_attn.q_norm.weight"), %arg48: tensor<4xf32> loc("model.language_model.layers.1.self_attn.k_norm.weight"), %arg49: tensor<12x8xf32> loc("model.language_model.layers.1.mlp.gate_proj.weight"), %arg50: tensor<12x8xf32> loc("model.language_model.layers.1.mlp.up_proj.weight"), %arg51: tensor<8x12xf32> loc("model.language_model.layers.1.mlp.down_proj.weight"), %arg52: tensor<2x8xf32> loc("model.language_model.layers.1.per_layer_input_gate.weight"), %arg53: tensor<8x2xf32> loc("model.language_model.layers.1.per_layer_projection.weight"), %arg54: tensor<8xf32> loc("model.language_model.layers.1.post_per_layer_input_norm.weight"), %arg55: tensor<8xf32> loc("model.language_model.layers.2.altup.correct_output_scale"), %arg56: tensor<2x2xf32> loc("model.language_model.layers.2.altup.correction_coefs.weight"), %arg57: tensor<2x8xf32> loc("model.language_model.layers.2.altup.modality_router.weight"), %arg58: tensor<8xf32> loc("model.language_model.layers.2.altup.router_norm.weight"), %arg59: tensor<4x2xf32> loc("model.language_model.layers.2.altup.prediction_coefs.weight"), %arg60: tensor<2x8xf32> loc("model.language_model.layers.2.laurel.linear_left.weight"), %arg61: tensor<8x2xf32> loc("model.language_model.layers.2.laurel.linear_right.weight"), %arg62: tensor<8xf32> loc("model.language_model.layers.2.laurel.post_laurel_norm.weight"), %arg63: tensor<8xf32> loc("model.language_model.layers.2.input_layernorm.weight"), %arg64: tensor<8xf32> loc("model.language_model.layers.2.post_attention_layernorm.weight"), %arg65: tensor<8xf32> loc("model.language_model.layers.2.pre_feedforward_layernorm.weight"), %arg66: tensor<8xf32> loc("model.language_model.layers.2.post_feedforward_layernorm.weight"), %arg67: tensor<8x8xf32> loc("model.language_model.layers.2.self_attn.q_proj.weight"), %arg68: tensor<8x8xf32> loc("model.language_model.layers.2.self_attn.o_proj.weight"), %arg69: tensor<4xf32> loc("model.language_model.layers.2.self_attn.q_norm.weight"), %arg70: tensor<12x8xf32> loc("model.language_model.layers.2.mlp.gate_proj.weight"), %arg71: tensor<12x8xf32> loc("model.language_model.layers.2.mlp.up_proj.weight"), %arg72: tensor<8x12xf32> loc("model.language_model.layers.2.mlp.down_proj.weight"), %arg73: tensor<2x8xf32> loc("model.language_model.layers.2.per_layer_input_gate.weight"), %arg74: tensor<8x2xf32> loc("model.language_model.layers.2.per_layer_projection.weight"), %arg75: tensor<8xf32> loc("model.language_model.layers.2.post_per_layer_input_norm.weight"), %arg76: tensor<8xf32> loc("model.language_model.layers.3.altup.correct_output_scale"), %arg77: tensor<2x2xf32> loc("model.language_model.layers.3.altup.correction_coefs.weight"), %arg78: tensor<2x8xf32> loc("model.language_model.layers.3.altup.modality_router.weight"), %arg79: tensor<8xf32> loc("model.language_model.layers.3.altup.router_norm.weight"), %arg80: tensor<4x2xf32> loc("model.language_model.layers.3.altup.prediction_coefs.weight"), %arg81: tensor<2x8xf32> loc("model.language_model.layers.3.laurel.linear_left.weight"), %arg82: tensor<8x2xf32> loc("model.language_model.layers.3.laurel.linear_right.weight"), %arg83: tensor<8xf32> loc("model.language_model.layers.3.laurel.post_laurel_norm.weight"), %arg84: tensor<8xf32> loc("model.language_model.layers.3.input_layernorm.weight"), %arg85: tensor<8xf32> loc("model.language_model.layers.3.post_attention_layernorm.weight"), %arg86: tensor<8xf32> loc("model.language_model.layers.3.pre_feedforward_layernorm.weight"), %arg87: tensor<8xf32> loc("model.language_model.layers.3.post_feedforward_layernorm.weight"), %arg88: tensor<8x8xf32> loc("model.language_model.layers.3.self_attn.q_proj.weight"), %arg89: tensor<8x8xf32> loc("model.language_model.layers.3.self_attn.o_proj.weight"), %arg90: tensor<4xf32> loc("model.language_model.layers.3.self_attn.q_norm.weight"), %arg91: tensor<12x8xf32> loc("model.language_model.layers.3.mlp.gate_proj.weight"), %arg92: tensor<12x8xf32> loc("model.language_model.layers.3.mlp.up_proj.weight"), %arg93: tensor<8x12xf32> loc("model.language_model.layers.3.mlp.down_proj.weight"), %arg94: tensor<2x8xf32> loc("model.language_model.layers.3.per_layer_input_gate.weight"), %arg95: tensor<8x2xf32> loc("model.language_model.layers.3.per_layer_projection.weight"), %arg96: tensor<8xf32> loc("model.language_model.layers.3.post_per_layer_input_norm.weight"), %arg97: tensor<4xi32> loc("tokens"), %arg98: tensor<4xi32> loc("positions"), %arg99: tensor<i32> loc("real_len")) -> (tensor<i32>, tensor<2x4x1x4xf32>, tensor<2x4x1x4xf32>) {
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
    %11 = stablehlo.reshape %arg97 : (tensor<4xi32>) -> tensor<4x1xi32>
    %12 = "stablehlo.gather"(%arg0, %11) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<12x8xf32>, tensor<4x1xi32>) -> tensor<4x8xf32>
    %13 = stablehlo.constant dense<0x40350000> : tensor<f32>
    %14 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %15 = stablehlo.multiply %12, %14 : tensor<4x8xf32>
    %16 = stablehlo.convert %15 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %17 = stablehlo.convert %16 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %18 = stablehlo.constant dense<10> : tensor<i32>
    %19 = stablehlo.broadcast_in_dim %18, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %20 = stablehlo.constant dense<0> : tensor<i32>
    %21 = stablehlo.broadcast_in_dim %20, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %22 = stablehlo.compare GE, %arg97, %21, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %23 = stablehlo.compare LT, %arg97, %19, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %24 = stablehlo.select %22, %23, %22 : tensor<4xi1>, tensor<4xi1>
    %25 = stablehlo.select %24, %arg97, %21 : tensor<4xi1>, tensor<4xi32>
    %26 = stablehlo.reshape %25 : (tensor<4xi32>) -> tensor<4x1xi32>
    %27 = "stablehlo.gather"(%arg1, %26) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<4x1xi32>) -> tensor<4x8xf32>
    %28 = stablehlo.constant dense<0x3FB50000> : tensor<f32>
    %29 = stablehlo.broadcast_in_dim %28, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %30 = stablehlo.multiply %27, %29 : tensor<4x8xf32>
    %31 = stablehlo.convert %30 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %32 = stablehlo.convert %31 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %33 = stablehlo.convert %17 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %34 = stablehlo.convert %arg2 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %35 = stablehlo.dot_general %33, %34, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %36 = stablehlo.convert %35 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %37 = stablehlo.convert %36 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %38 = stablehlo.constant dense<0x3EB50000> : tensor<f32>
    %39 = stablehlo.broadcast_in_dim %38, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %40 = stablehlo.multiply %37, %39 : tensor<4x8xf32>
    %41 = stablehlo.convert %40 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %42 = stablehlo.convert %41 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %43 = stablehlo.reshape %42 : (tensor<4x8xf32>) -> tensor<4x4x2xf32>
    %44 = stablehlo.constant dense<0x40000000> : tensor<f32>
    %45 = stablehlo.broadcast_in_dim %44, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %46 = stablehlo.multiply %43, %43 : tensor<4x4x2xf32>
    %47 = stablehlo.reduce(%46 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x4x2xf32>, tensor<f32>) -> tensor<4x4xf32>
    %48 = stablehlo.divide %47, %45 : tensor<4x4xf32>
    %49 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %50 = stablehlo.add %48, %49 : tensor<4x4xf32>
    %51 = stablehlo.rsqrt %50 : tensor<4x4xf32>
    %52 = stablehlo.broadcast_in_dim %51, dims = [0, 1] : (tensor<4x4xf32>) -> tensor<4x4x2xf32>
    %53 = stablehlo.multiply %43, %52 : tensor<4x4x2xf32>
    %54 = stablehlo.convert %53 : (tensor<4x4x2xf32>) -> tensor<4x4x2xbf16>
    %55 = stablehlo.convert %54 : (tensor<4x4x2xbf16>) -> tensor<4x4x2xf32>
    %56 = stablehlo.broadcast_in_dim %arg3, dims = [2] : (tensor<2xf32>) -> tensor<4x4x2xf32>
    %57 = stablehlo.multiply %55, %56 : tensor<4x4x2xf32>
    %58 = stablehlo.convert %57 : (tensor<4x4x2xf32>) -> tensor<4x4x2xbf16>
    %59 = stablehlo.convert %58 : (tensor<4x4x2xbf16>) -> tensor<4x4x2xf32>
    %60 = stablehlo.reshape %32 : (tensor<4x8xf32>) -> tensor<4x4x2xf32>
    %61 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x4x2xf32>
    %62 = stablehlo.add %59, %60 : tensor<4x4x2xf32>
    %63 = stablehlo.convert %62 : (tensor<4x4x2xf32>) -> tensor<4x4x2xbf16>
    %64 = stablehlo.convert %63 : (tensor<4x4x2xbf16>) -> tensor<4x4x2xf32>
    %65 = stablehlo.multiply %64, %61 : tensor<4x4x2xf32>
    %66 = stablehlo.convert %65 : (tensor<4x4x2xf32>) -> tensor<4x4x2xbf16>
    %67 = stablehlo.convert %66 : (tensor<4x4x2xbf16>) -> tensor<4x4x2xf32>
    %68 = stablehlo.multiply %17, %17 : tensor<4x8xf32>
    %69 = stablehlo.convert %68 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %70 = stablehlo.convert %69 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %71 = stablehlo.reduce(%70 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %72 = stablehlo.convert %71 : (tensor<4xf32>) -> tensor<4xbf16>
    %73 = stablehlo.convert %72 : (tensor<4xbf16>) -> tensor<4xf32>
    %74 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %75 = stablehlo.divide %73, %74 : tensor<4xf32>
    %76 = stablehlo.convert %75 : (tensor<4xf32>) -> tensor<4xbf16>
    %77 = stablehlo.convert %76 : (tensor<4xbf16>) -> tensor<4xf32>
    %78 = stablehlo.sqrt %77 : tensor<4xf32>
    %79 = stablehlo.convert %78 : (tensor<4xf32>) -> tensor<4xbf16>
    %80 = stablehlo.convert %79 : (tensor<4xbf16>) -> tensor<4xf32>
    %81 = stablehlo.convert %17 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %82 = stablehlo.convert %arg5 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %83 = stablehlo.dot_general %81, %82, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %84 = stablehlo.convert %83 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %85 = stablehlo.convert %84 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %86 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %87 = stablehlo.broadcast_in_dim %86, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %88 = stablehlo.multiply %85, %85 : tensor<4x8xf32>
    %89 = stablehlo.convert %88 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %90 = stablehlo.convert %89 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %91 = stablehlo.reduce(%90 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %92 = stablehlo.convert %91 : (tensor<4xf32>) -> tensor<4xbf16>
    %93 = stablehlo.convert %92 : (tensor<4xbf16>) -> tensor<4xf32>
    %94 = stablehlo.divide %93, %87 : tensor<4xf32>
    %95 = stablehlo.convert %94 : (tensor<4xf32>) -> tensor<4xbf16>
    %96 = stablehlo.convert %95 : (tensor<4xbf16>) -> tensor<4xf32>
    %97 = stablehlo.sqrt %96 : tensor<4xf32>
    %98 = stablehlo.convert %97 : (tensor<4xf32>) -> tensor<4xbf16>
    %99 = stablehlo.convert %98 : (tensor<4xbf16>) -> tensor<4xf32>
    %100 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %101 = stablehlo.compare GT, %99, %100, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
    %102 = stablehlo.select %101, %99, %100 : tensor<4xi1>, tensor<4xf32>
    %103 = stablehlo.convert %102 : (tensor<4xf32>) -> tensor<4xbf16>
    %104 = stablehlo.convert %103 : (tensor<4xbf16>) -> tensor<4xf32>
    %105 = stablehlo.divide %80, %104 : tensor<4xf32>
    %106 = stablehlo.convert %105 : (tensor<4xf32>) -> tensor<4xbf16>
    %107 = stablehlo.convert %106 : (tensor<4xbf16>) -> tensor<4xf32>
    %108 = stablehlo.broadcast_in_dim %107, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %109 = stablehlo.multiply %85, %108 : tensor<4x8xf32>
    %110 = stablehlo.convert %109 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %111 = stablehlo.convert %110 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %112 = stablehlo.iota dim = 0 : tensor<4xi32>
    %113 = stablehlo.broadcast_in_dim %112, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %114 = stablehlo.iota dim = 0 : tensor<4xi32>
    %115 = stablehlo.broadcast_in_dim %114, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %116 = stablehlo.compare LE, %115, %113, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %117 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %118 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %119 = stablehlo.select %116, %117, %118 : tensor<4x4xi1>, tensor<4x4xf32>
    %120 = stablehlo.iota dim = 0 : tensor<4xi32>
    %121 = stablehlo.broadcast_in_dim %120, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %122 = stablehlo.iota dim = 0 : tensor<4xi32>
    %123 = stablehlo.broadcast_in_dim %122, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %124 = stablehlo.subtract %121, %123 : tensor<4x4xi32>
    %125 = stablehlo.constant dense<2> : tensor<i32>
    %126 = stablehlo.broadcast_in_dim %125, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %127 = stablehlo.compare LT, %124, %126, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %128 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %129 = stablehlo.select %127, %119, %128 : tensor<4x4xi1>, tensor<4x4xf32>
    %130 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x4x1x4xf32>
    %131 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x4x1x4xf32>
    %132 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %133 = stablehlo.broadcast_in_dim %132, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %134 = stablehlo.multiply %17, %17 : tensor<4x8xf32>
    %135 = stablehlo.reduce(%134 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %136 = stablehlo.divide %135, %133 : tensor<4xf32>
    %137 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %138 = stablehlo.add %136, %137 : tensor<4xf32>
    %139 = stablehlo.rsqrt %138 : tensor<4xf32>
    %140 = stablehlo.broadcast_in_dim %139, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %141 = stablehlo.multiply %17, %140 : tensor<4x8xf32>
    %142 = stablehlo.convert %141 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %143 = stablehlo.convert %142 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %144 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %145 = stablehlo.multiply %143, %144 : tensor<4x8xf32>
    %146 = stablehlo.convert %145 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %147 = stablehlo.convert %146 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %148 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %149 = stablehlo.divide %147, %148 : tensor<4x8xf32>
    %150 = stablehlo.convert %149 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %151 = stablehlo.convert %150 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %152 = stablehlo.convert %151 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %153 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %154 = stablehlo.dot_general %152, %153, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %155 = stablehlo.convert %154 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %156 = stablehlo.convert %155 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %157 = stablehlo.tanh %156 : tensor<4x2xf32>
    %158 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %159 = stablehlo.broadcast_in_dim %158, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %160 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %161 = stablehlo.broadcast_in_dim %160, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %162 = stablehlo.compare GT, %arg11, %159, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %163 = stablehlo.select %162, %159, %arg11 : tensor<4x2xi1>, tensor<4x2xf32>
    %164 = stablehlo.compare LT, %163, %161, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %165 = stablehlo.select %164, %161, %163 : tensor<4x2xi1>, tensor<4x2xf32>
    %166 = stablehlo.dot_general %157, %165, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
    %167 = stablehlo.reshape %166 : (tensor<4x4xf32>) -> tensor<4x2x2xf32>
    %168 = stablehlo.transpose %167, dims = [0, 2, 1] : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
    %169 = stablehlo.reshape %17 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %170 = stablehlo.reshape %111 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %171 = stablehlo.concatenate %169, %170, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %172 = stablehlo.transpose %171, dims = [1, 2, 0] : (tensor<2x4x8xf32>) -> tensor<4x8x2xf32>
    %173 = stablehlo.dot_general %172, %168, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<4x8x2xf32>, tensor<4x2x2xf32>) -> tensor<4x8x2xf32>
    %174 = stablehlo.transpose %173, dims = [2, 0, 1] : (tensor<4x8x2xf32>) -> tensor<2x4x8xf32>
    %175 = stablehlo.add %171, %174 : tensor<2x4x8xf32>
    %176 = stablehlo.convert %175 : (tensor<2x4x8xf32>) -> tensor<2x4x8xbf16>
    %177 = stablehlo.convert %176 : (tensor<2x4x8xbf16>) -> tensor<2x4x8xf32>
    %178 = stablehlo.slice %177 [0:1, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %179 = stablehlo.reshape %178 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %180 = stablehlo.slice %177 [1:2, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %181 = stablehlo.reshape %180 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %182 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %183 = stablehlo.broadcast_in_dim %182, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %184 = stablehlo.multiply %179, %179 : tensor<4x8xf32>
    %185 = stablehlo.reduce(%184 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %186 = stablehlo.divide %185, %183 : tensor<4xf32>
    %187 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %188 = stablehlo.add %186, %187 : tensor<4xf32>
    %189 = stablehlo.rsqrt %188 : tensor<4xf32>
    %190 = stablehlo.broadcast_in_dim %189, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %191 = stablehlo.multiply %179, %190 : tensor<4x8xf32>
    %192 = stablehlo.convert %191 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %193 = stablehlo.convert %192 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %194 = stablehlo.broadcast_in_dim %arg15, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %195 = stablehlo.multiply %193, %194 : tensor<4x8xf32>
    %196 = stablehlo.convert %195 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %197 = stablehlo.convert %196 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %198 = stablehlo.convert %197 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %199 = stablehlo.convert %arg12 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %200 = stablehlo.dot_general %198, %199, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %201 = stablehlo.convert %200 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %202 = stablehlo.convert %201 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %203 = stablehlo.convert %202 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %204 = stablehlo.convert %arg13 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %205 = stablehlo.dot_general %203, %204, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %206 = stablehlo.convert %205 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %207 = stablehlo.convert %206 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %208 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %209 = stablehlo.broadcast_in_dim %208, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %210 = stablehlo.multiply %207, %207 : tensor<4x8xf32>
    %211 = stablehlo.reduce(%210 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %212 = stablehlo.divide %211, %209 : tensor<4xf32>
    %213 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %214 = stablehlo.add %212, %213 : tensor<4xf32>
    %215 = stablehlo.rsqrt %214 : tensor<4xf32>
    %216 = stablehlo.broadcast_in_dim %215, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %217 = stablehlo.multiply %207, %216 : tensor<4x8xf32>
    %218 = stablehlo.convert %217 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %219 = stablehlo.convert %218 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %220 = stablehlo.broadcast_in_dim %arg14, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %221 = stablehlo.multiply %219, %220 : tensor<4x8xf32>
    %222 = stablehlo.convert %221 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %223 = stablehlo.convert %222 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %224 = stablehlo.add %197, %223 : tensor<4x8xf32>
    %225 = stablehlo.convert %224 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %226 = stablehlo.convert %225 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %227 = stablehlo.convert %197 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %228 = stablehlo.convert %arg19 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %229 = stablehlo.dot_general %227, %228, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %230 = stablehlo.convert %229 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %231 = stablehlo.convert %230 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %232 = stablehlo.reshape %231 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %233 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %234 = stablehlo.broadcast_in_dim %233, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %235 = stablehlo.multiply %232, %232 : tensor<4x2x4xf32>
    %236 = stablehlo.reduce(%235 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %237 = stablehlo.divide %236, %234 : tensor<4x2xf32>
    %238 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %239 = stablehlo.add %237, %238 : tensor<4x2xf32>
    %240 = stablehlo.rsqrt %239 : tensor<4x2xf32>
    %241 = stablehlo.broadcast_in_dim %240, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %242 = stablehlo.multiply %232, %241 : tensor<4x2x4xf32>
    %243 = stablehlo.convert %242 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %244 = stablehlo.convert %243 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %245 = stablehlo.broadcast_in_dim %arg23, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %246 = stablehlo.multiply %244, %245 : tensor<4x2x4xf32>
    %247 = stablehlo.convert %246 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %248 = stablehlo.convert %247 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %249 = stablehlo.reshape %arg98 : (tensor<4xi32>) -> tensor<4x1xi32>
    %250 = "stablehlo.gather"(%9, %249) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %251 = "stablehlo.gather"(%10, %249) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %252 = stablehlo.broadcast_in_dim %250, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %253 = stablehlo.broadcast_in_dim %251, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %254 = stablehlo.slice %248 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %255 = stablehlo.slice %248 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %256 = stablehlo.negate %255 : tensor<4x2x2xf32>
    %257 = stablehlo.concatenate %256, %254, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %258 = stablehlo.multiply %248, %252 : tensor<4x2x4xf32>
    %259 = stablehlo.multiply %257, %253 : tensor<4x2x4xf32>
    %260 = stablehlo.add %258, %259 : tensor<4x2x4xf32>
    %261 = stablehlo.convert %260 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %262 = stablehlo.convert %261 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %263 = stablehlo.convert %197 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %264 = stablehlo.convert %arg20 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %265 = stablehlo.dot_general %263, %264, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x4xf32>
    %266 = stablehlo.convert %265 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %267 = stablehlo.convert %266 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %268 = stablehlo.reshape %267 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %269 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %270 = stablehlo.broadcast_in_dim %269, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %271 = stablehlo.multiply %268, %268 : tensor<4x1x4xf32>
    %272 = stablehlo.reduce(%271 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x1x4xf32>, tensor<f32>) -> tensor<4x1xf32>
    %273 = stablehlo.divide %272, %270 : tensor<4x1xf32>
    %274 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %275 = stablehlo.add %273, %274 : tensor<4x1xf32>
    %276 = stablehlo.rsqrt %275 : tensor<4x1xf32>
    %277 = stablehlo.broadcast_in_dim %276, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x1x4xf32>
    %278 = stablehlo.multiply %268, %277 : tensor<4x1x4xf32>
    %279 = stablehlo.convert %278 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %280 = stablehlo.convert %279 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %281 = stablehlo.broadcast_in_dim %arg24, dims = [2] : (tensor<4xf32>) -> tensor<4x1x4xf32>
    %282 = stablehlo.multiply %280, %281 : tensor<4x1x4xf32>
    %283 = stablehlo.convert %282 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %284 = stablehlo.convert %283 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %285 = stablehlo.reshape %arg98 : (tensor<4xi32>) -> tensor<4x1xi32>
    %286 = "stablehlo.gather"(%9, %285) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %287 = "stablehlo.gather"(%10, %285) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %288 = stablehlo.broadcast_in_dim %286, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %289 = stablehlo.broadcast_in_dim %287, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %290 = stablehlo.slice %284 [0:4, 0:1, 0:2] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %291 = stablehlo.slice %284 [0:4, 0:1, 2:4] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %292 = stablehlo.negate %291 : tensor<4x1x2xf32>
    %293 = stablehlo.concatenate %292, %290, dim = 2 : (tensor<4x1x2xf32>, tensor<4x1x2xf32>) -> tensor<4x1x4xf32>
    %294 = stablehlo.multiply %284, %288 : tensor<4x1x4xf32>
    %295 = stablehlo.multiply %293, %289 : tensor<4x1x4xf32>
    %296 = stablehlo.add %294, %295 : tensor<4x1x4xf32>
    %297 = stablehlo.convert %296 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %298 = stablehlo.convert %297 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %299 = stablehlo.convert %197 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %300 = stablehlo.convert %arg21 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %301 = stablehlo.dot_general %299, %300, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x4xf32>
    %302 = stablehlo.convert %301 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %303 = stablehlo.convert %302 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %304 = stablehlo.reshape %303 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %305 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %306 = stablehlo.broadcast_in_dim %305, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %307 = stablehlo.multiply %304, %304 : tensor<4x1x4xf32>
    %308 = stablehlo.reduce(%307 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x1x4xf32>, tensor<f32>) -> tensor<4x1xf32>
    %309 = stablehlo.divide %308, %306 : tensor<4x1xf32>
    %310 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %311 = stablehlo.add %309, %310 : tensor<4x1xf32>
    %312 = stablehlo.rsqrt %311 : tensor<4x1xf32>
    %313 = stablehlo.broadcast_in_dim %312, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x1x4xf32>
    %314 = stablehlo.multiply %304, %313 : tensor<4x1x4xf32>
    %315 = stablehlo.convert %314 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %316 = stablehlo.convert %315 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %317 = stablehlo.constant dense<0> : tensor<i32>
    %318 = stablehlo.constant dense<0> : tensor<i32>
    %319 = stablehlo.reshape %298 : (tensor<4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %320 = stablehlo.dynamic_update_slice %130, %319, %317, %318, %318, %318 : (tensor<2x4x1x4xf32>, tensor<1x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %321 = stablehlo.reshape %316 : (tensor<4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %322 = stablehlo.dynamic_update_slice %131, %321, %317, %318, %318, %318 : (tensor<2x4x1x4xf32>, tensor<1x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %323 = stablehlo.reshape %262 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %324 = stablehlo.dot_general %323, %298, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<4x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %325 = stablehlo.convert %324 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %326 = stablehlo.convert %325 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %327 = stablehlo.convert %129 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %328 = stablehlo.convert %327 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %329 = stablehlo.broadcast_in_dim %328, dims = [1, 3] : (tensor<4x4xf32>) -> tensor<1x4x2x4xf32>
    %330 = stablehlo.add %326, %329 : tensor<1x4x2x4xf32>
    %331 = stablehlo.convert %330 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %332 = stablehlo.convert %331 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %333 = stablehlo.reduce(%332 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %334 = stablehlo.broadcast_in_dim %333, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %335 = stablehlo.subtract %332, %334 : tensor<1x4x2x4xf32>
    %336 = stablehlo.exponential %335 : tensor<1x4x2x4xf32>
    %337 = stablehlo.reduce(%336 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %338 = stablehlo.broadcast_in_dim %337, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %339 = stablehlo.divide %336, %338 : tensor<1x4x2x4xf32>
    %340 = stablehlo.convert %339 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %341 = stablehlo.convert %340 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %342 = stablehlo.dot_general %341, %316, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x4x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %343 = stablehlo.transpose %342, dims = [1, 0, 2, 3] : (tensor<1x4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %344 = stablehlo.reshape %343 : (tensor<4x1x2x4xf32>) -> tensor<4x8xf32>
    %345 = stablehlo.convert %344 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %346 = stablehlo.convert %345 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %347 = stablehlo.convert %346 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %348 = stablehlo.convert %arg22 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %349 = stablehlo.dot_general %347, %348, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %350 = stablehlo.convert %349 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %351 = stablehlo.convert %350 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %352 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %353 = stablehlo.broadcast_in_dim %352, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %354 = stablehlo.multiply %351, %351 : tensor<4x8xf32>
    %355 = stablehlo.reduce(%354 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %356 = stablehlo.divide %355, %353 : tensor<4xf32>
    %357 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %358 = stablehlo.add %356, %357 : tensor<4xf32>
    %359 = stablehlo.rsqrt %358 : tensor<4xf32>
    %360 = stablehlo.broadcast_in_dim %359, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %361 = stablehlo.multiply %351, %360 : tensor<4x8xf32>
    %362 = stablehlo.convert %361 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %363 = stablehlo.convert %362 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %364 = stablehlo.broadcast_in_dim %arg16, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %365 = stablehlo.multiply %363, %364 : tensor<4x8xf32>
    %366 = stablehlo.convert %365 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %367 = stablehlo.convert %366 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %368 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %369 = stablehlo.add %179, %367 : tensor<4x8xf32>
    %370 = stablehlo.convert %369 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %371 = stablehlo.convert %370 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %372 = stablehlo.add %371, %226 : tensor<4x8xf32>
    %373 = stablehlo.convert %372 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %374 = stablehlo.convert %373 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %375 = stablehlo.multiply %374, %368 : tensor<4x8xf32>
    %376 = stablehlo.convert %375 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %377 = stablehlo.convert %376 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %378 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %379 = stablehlo.broadcast_in_dim %378, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %380 = stablehlo.multiply %377, %377 : tensor<4x8xf32>
    %381 = stablehlo.reduce(%380 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %382 = stablehlo.divide %381, %379 : tensor<4xf32>
    %383 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %384 = stablehlo.add %382, %383 : tensor<4xf32>
    %385 = stablehlo.rsqrt %384 : tensor<4xf32>
    %386 = stablehlo.broadcast_in_dim %385, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %387 = stablehlo.multiply %377, %386 : tensor<4x8xf32>
    %388 = stablehlo.convert %387 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %389 = stablehlo.convert %388 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %390 = stablehlo.broadcast_in_dim %arg17, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %391 = stablehlo.multiply %389, %390 : tensor<4x8xf32>
    %392 = stablehlo.convert %391 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %393 = stablehlo.convert %392 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %394 = stablehlo.convert %393 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %395 = stablehlo.convert %arg25 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %396 = stablehlo.dot_general %394, %395, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %397 = stablehlo.convert %396 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %398 = stablehlo.convert %397 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %399 = stablehlo.convert %393 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %400 = stablehlo.convert %arg26 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %401 = stablehlo.dot_general %399, %400, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %402 = stablehlo.convert %401 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %403 = stablehlo.convert %402 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %404 = stablehlo.constant dense<0x41400000> : tensor<f32>
    %405 = stablehlo.broadcast_in_dim %404, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %406 = stablehlo.reduce(%398 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x12xf32>, tensor<f32>) -> tensor<4xf32>
    %407 = stablehlo.divide %406, %405 : tensor<4xf32>
    %408 = stablehlo.convert %407 : (tensor<4xf32>) -> tensor<4xbf16>
    %409 = stablehlo.convert %408 : (tensor<4xbf16>) -> tensor<4xf32>
    %410 = stablehlo.broadcast_in_dim %409, dims = [0] : (tensor<4xf32>) -> tensor<4x12xf32>
    %411 = stablehlo.subtract %398, %410 : tensor<4x12xf32>
    %412 = stablehlo.convert %411 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %413 = stablehlo.convert %412 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %414 = stablehlo.multiply %413, %413 : tensor<4x12xf32>
    %415 = stablehlo.convert %414 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %416 = stablehlo.convert %415 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %417 = stablehlo.reduce(%416 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x12xf32>, tensor<f32>) -> tensor<4xf32>
    %418 = stablehlo.divide %417, %405 : tensor<4xf32>
    %419 = stablehlo.convert %418 : (tensor<4xf32>) -> tensor<4xbf16>
    %420 = stablehlo.convert %419 : (tensor<4xbf16>) -> tensor<4xf32>
    %421 = stablehlo.sqrt %420 : tensor<4xf32>
    %422 = stablehlo.convert %421 : (tensor<4xf32>) -> tensor<4xbf16>
    %423 = stablehlo.convert %422 : (tensor<4xbf16>) -> tensor<4xf32>
    %424 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %425 = stablehlo.broadcast_in_dim %424, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %426 = stablehlo.multiply %423, %425 : tensor<4xf32>
    %427 = stablehlo.convert %426 : (tensor<4xf32>) -> tensor<4xbf16>
    %428 = stablehlo.convert %427 : (tensor<4xbf16>) -> tensor<4xf32>
    %429 = stablehlo.add %409, %428 : tensor<4xf32>
    %430 = stablehlo.convert %429 : (tensor<4xf32>) -> tensor<4xbf16>
    %431 = stablehlo.convert %430 : (tensor<4xbf16>) -> tensor<4xf32>
    %432 = stablehlo.broadcast_in_dim %431, dims = [0] : (tensor<4xf32>) -> tensor<4x12xf32>
    %433 = stablehlo.subtract %398, %432 : tensor<4x12xf32>
    %434 = stablehlo.convert %433 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %435 = stablehlo.convert %434 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %436 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %437 = stablehlo.compare GT, %435, %436, FLOAT : (tensor<4x12xf32>, tensor<4x12xf32>) -> tensor<4x12xi1>
    %438 = stablehlo.select %437, %435, %436 : tensor<4x12xi1>, tensor<4x12xf32>
    %439 = stablehlo.convert %438 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %440 = stablehlo.convert %439 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %441 = stablehlo.constant dense<0x3F4C0000> : tensor<f32>
    %442 = stablehlo.broadcast_in_dim %441, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %443 = stablehlo.constant dense<0x3D370000> : tensor<f32>
    %444 = stablehlo.broadcast_in_dim %443, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %445 = stablehlo.multiply %440, %440 : tensor<4x12xf32>
    %446 = stablehlo.multiply %445, %440 : tensor<4x12xf32>
    %447 = stablehlo.convert %446 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %448 = stablehlo.convert %447 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %449 = stablehlo.multiply %444, %448 : tensor<4x12xf32>
    %450 = stablehlo.convert %449 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %451 = stablehlo.convert %450 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %452 = stablehlo.add %440, %451 : tensor<4x12xf32>
    %453 = stablehlo.convert %452 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %454 = stablehlo.convert %453 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %455 = stablehlo.multiply %442, %454 : tensor<4x12xf32>
    %456 = stablehlo.convert %455 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %457 = stablehlo.convert %456 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %458 = stablehlo.tanh %457 : tensor<4x12xf32>
    %459 = stablehlo.convert %458 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %460 = stablehlo.convert %459 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %461 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %462 = stablehlo.broadcast_in_dim %461, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %463 = stablehlo.multiply %462, %440 : tensor<4x12xf32>
    %464 = stablehlo.convert %463 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %465 = stablehlo.convert %464 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %466 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %467 = stablehlo.add %466, %460 : tensor<4x12xf32>
    %468 = stablehlo.convert %467 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %469 = stablehlo.convert %468 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %470 = stablehlo.multiply %465, %469 : tensor<4x12xf32>
    %471 = stablehlo.convert %470 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %472 = stablehlo.convert %471 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %473 = stablehlo.multiply %472, %403 : tensor<4x12xf32>
    %474 = stablehlo.convert %473 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %475 = stablehlo.convert %474 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %476 = stablehlo.convert %475 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %477 = stablehlo.convert %arg27 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %478 = stablehlo.dot_general %476, %477, contracting_dims = [1] x [1] : (tensor<4x12xbf16>, tensor<8x12xbf16>) -> tensor<4x8xf32>
    %479 = stablehlo.convert %478 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %480 = stablehlo.convert %479 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %481 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %482 = stablehlo.broadcast_in_dim %481, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %483 = stablehlo.multiply %480, %480 : tensor<4x8xf32>
    %484 = stablehlo.reduce(%483 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %485 = stablehlo.divide %484, %482 : tensor<4xf32>
    %486 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %487 = stablehlo.add %485, %486 : tensor<4xf32>
    %488 = stablehlo.rsqrt %487 : tensor<4xf32>
    %489 = stablehlo.broadcast_in_dim %488, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %490 = stablehlo.multiply %480, %489 : tensor<4x8xf32>
    %491 = stablehlo.convert %490 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %492 = stablehlo.convert %491 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %493 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %494 = stablehlo.multiply %492, %493 : tensor<4x8xf32>
    %495 = stablehlo.convert %494 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %496 = stablehlo.convert %495 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %497 = stablehlo.add %377, %496 : tensor<4x8xf32>
    %498 = stablehlo.convert %497 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %499 = stablehlo.convert %498 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %500 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %501 = stablehlo.broadcast_in_dim %500, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %502 = stablehlo.multiply %499, %499 : tensor<4x8xf32>
    %503 = stablehlo.reduce(%502 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %504 = stablehlo.divide %503, %501 : tensor<4xf32>
    %505 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %506 = stablehlo.add %504, %505 : tensor<4xf32>
    %507 = stablehlo.rsqrt %506 : tensor<4xf32>
    %508 = stablehlo.broadcast_in_dim %507, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %509 = stablehlo.multiply %499, %508 : tensor<4x8xf32>
    %510 = stablehlo.convert %509 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %511 = stablehlo.convert %510 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %512 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %513 = stablehlo.multiply %511, %512 : tensor<4x8xf32>
    %514 = stablehlo.convert %513 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %515 = stablehlo.convert %514 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %516 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %517 = stablehlo.divide %515, %516 : tensor<4x8xf32>
    %518 = stablehlo.convert %517 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %519 = stablehlo.convert %518 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %520 = stablehlo.convert %519 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %521 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %522 = stablehlo.dot_general %520, %521, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %523 = stablehlo.convert %522 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %524 = stablehlo.convert %523 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %525 = stablehlo.tanh %524 : tensor<4x2xf32>
    %526 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %527 = stablehlo.broadcast_in_dim %526, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %528 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %529 = stablehlo.broadcast_in_dim %528, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %530 = stablehlo.compare GT, %arg8, %527, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %531 = stablehlo.select %530, %527, %arg8 : tensor<2x2xi1>, tensor<2x2xf32>
    %532 = stablehlo.compare LT, %531, %529, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %533 = stablehlo.select %532, %529, %531 : tensor<2x2xi1>, tensor<2x2xf32>
    %534 = stablehlo.dot_general %525, %533, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
    %535 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %536 = stablehlo.add %534, %535 : tensor<4x2xf32>
    %537 = stablehlo.subtract %499, %179 : tensor<4x8xf32>
    %538 = stablehlo.convert %537 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %539 = stablehlo.convert %538 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %540 = stablehlo.slice %536 [0:4, 0:1] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %541 = stablehlo.broadcast_in_dim %540, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %542 = stablehlo.multiply %539, %541 : tensor<4x8xf32>
    %543 = stablehlo.convert %542 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %544 = stablehlo.convert %543 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %545 = stablehlo.add %179, %544 : tensor<4x8xf32>
    %546 = stablehlo.convert %545 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %547 = stablehlo.convert %546 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %548 = stablehlo.slice %536 [0:4, 1:2] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %549 = stablehlo.broadcast_in_dim %548, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %550 = stablehlo.multiply %539, %549 : tensor<4x8xf32>
    %551 = stablehlo.convert %550 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %552 = stablehlo.convert %551 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %553 = stablehlo.add %181, %552 : tensor<4x8xf32>
    %554 = stablehlo.convert %553 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %555 = stablehlo.convert %554 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %556 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %557 = stablehlo.multiply %547, %556 : tensor<4x8xf32>
    %558 = stablehlo.convert %557 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %559 = stablehlo.convert %558 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %560 = stablehlo.slice %67 [0:4, 0:1, 0:2] : (tensor<4x4x2xf32>) -> tensor<4x1x2xf32>
    %561 = stablehlo.reshape %560 : (tensor<4x1x2xf32>) -> tensor<4x2xf32>
    %562 = stablehlo.convert %559 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %563 = stablehlo.convert %arg28 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %564 = stablehlo.dot_general %562, %563, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %565 = stablehlo.convert %564 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %566 = stablehlo.convert %565 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %567 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %568 = stablehlo.broadcast_in_dim %567, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %569 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %570 = stablehlo.broadcast_in_dim %569, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %571 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %572 = stablehlo.broadcast_in_dim %571, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %573 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %574 = stablehlo.broadcast_in_dim %573, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %575 = stablehlo.multiply %566, %566 : tensor<4x2xf32>
    %576 = stablehlo.multiply %575, %566 : tensor<4x2xf32>
    %577 = stablehlo.multiply %570, %576 : tensor<4x2xf32>
    %578 = stablehlo.add %566, %577 : tensor<4x2xf32>
    %579 = stablehlo.multiply %568, %578 : tensor<4x2xf32>
    %580 = stablehlo.tanh %579 : tensor<4x2xf32>
    %581 = stablehlo.multiply %572, %566 : tensor<4x2xf32>
    %582 = stablehlo.add %574, %580 : tensor<4x2xf32>
    %583 = stablehlo.multiply %581, %582 : tensor<4x2xf32>
    %584 = stablehlo.multiply %583, %561 : tensor<4x2xf32>
    %585 = stablehlo.convert %584 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %586 = stablehlo.convert %585 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %587 = stablehlo.convert %586 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %588 = stablehlo.convert %arg29 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %589 = stablehlo.dot_general %587, %588, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %590 = stablehlo.convert %589 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %591 = stablehlo.convert %590 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %592 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %593 = stablehlo.broadcast_in_dim %592, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %594 = stablehlo.multiply %591, %591 : tensor<4x8xf32>
    %595 = stablehlo.reduce(%594 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %596 = stablehlo.divide %595, %593 : tensor<4xf32>
    %597 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %598 = stablehlo.add %596, %597 : tensor<4xf32>
    %599 = stablehlo.rsqrt %598 : tensor<4xf32>
    %600 = stablehlo.broadcast_in_dim %599, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %601 = stablehlo.multiply %591, %600 : tensor<4x8xf32>
    %602 = stablehlo.convert %601 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %603 = stablehlo.convert %602 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %604 = stablehlo.broadcast_in_dim %arg30, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %605 = stablehlo.multiply %603, %604 : tensor<4x8xf32>
    %606 = stablehlo.convert %605 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %607 = stablehlo.convert %606 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %608 = stablehlo.add %555, %607 : tensor<4x8xf32>
    %609 = stablehlo.convert %608 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %610 = stablehlo.convert %609 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %611 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %612 = stablehlo.broadcast_in_dim %611, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %613 = stablehlo.multiply %547, %547 : tensor<4x8xf32>
    %614 = stablehlo.reduce(%613 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %615 = stablehlo.divide %614, %612 : tensor<4xf32>
    %616 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %617 = stablehlo.add %615, %616 : tensor<4xf32>
    %618 = stablehlo.rsqrt %617 : tensor<4xf32>
    %619 = stablehlo.broadcast_in_dim %618, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %620 = stablehlo.multiply %547, %619 : tensor<4x8xf32>
    %621 = stablehlo.convert %620 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %622 = stablehlo.convert %621 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %623 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %624 = stablehlo.multiply %622, %623 : tensor<4x8xf32>
    %625 = stablehlo.convert %624 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %626 = stablehlo.convert %625 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %627 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %628 = stablehlo.divide %626, %627 : tensor<4x8xf32>
    %629 = stablehlo.convert %628 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %630 = stablehlo.convert %629 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %631 = stablehlo.convert %630 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %632 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %633 = stablehlo.dot_general %631, %632, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %634 = stablehlo.convert %633 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %635 = stablehlo.convert %634 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %636 = stablehlo.tanh %635 : tensor<4x2xf32>
    %637 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %638 = stablehlo.broadcast_in_dim %637, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %639 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %640 = stablehlo.broadcast_in_dim %639, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %641 = stablehlo.compare GT, %arg35, %638, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %642 = stablehlo.select %641, %638, %arg35 : tensor<4x2xi1>, tensor<4x2xf32>
    %643 = stablehlo.compare LT, %642, %640, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %644 = stablehlo.select %643, %640, %642 : tensor<4x2xi1>, tensor<4x2xf32>
    %645 = stablehlo.dot_general %636, %644, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
    %646 = stablehlo.reshape %645 : (tensor<4x4xf32>) -> tensor<4x2x2xf32>
    %647 = stablehlo.transpose %646, dims = [0, 2, 1] : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
    %648 = stablehlo.reshape %547 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %649 = stablehlo.reshape %610 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %650 = stablehlo.concatenate %648, %649, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %651 = stablehlo.transpose %650, dims = [1, 2, 0] : (tensor<2x4x8xf32>) -> tensor<4x8x2xf32>
    %652 = stablehlo.dot_general %651, %647, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<4x8x2xf32>, tensor<4x2x2xf32>) -> tensor<4x8x2xf32>
    %653 = stablehlo.transpose %652, dims = [2, 0, 1] : (tensor<4x8x2xf32>) -> tensor<2x4x8xf32>
    %654 = stablehlo.add %650, %653 : tensor<2x4x8xf32>
    %655 = stablehlo.convert %654 : (tensor<2x4x8xf32>) -> tensor<2x4x8xbf16>
    %656 = stablehlo.convert %655 : (tensor<2x4x8xbf16>) -> tensor<2x4x8xf32>
    %657 = stablehlo.slice %656 [0:1, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %658 = stablehlo.reshape %657 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %659 = stablehlo.slice %656 [1:2, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %660 = stablehlo.reshape %659 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %661 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %662 = stablehlo.broadcast_in_dim %661, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %663 = stablehlo.multiply %658, %658 : tensor<4x8xf32>
    %664 = stablehlo.reduce(%663 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %665 = stablehlo.divide %664, %662 : tensor<4xf32>
    %666 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %667 = stablehlo.add %665, %666 : tensor<4xf32>
    %668 = stablehlo.rsqrt %667 : tensor<4xf32>
    %669 = stablehlo.broadcast_in_dim %668, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %670 = stablehlo.multiply %658, %669 : tensor<4x8xf32>
    %671 = stablehlo.convert %670 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %672 = stablehlo.convert %671 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %673 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %674 = stablehlo.multiply %672, %673 : tensor<4x8xf32>
    %675 = stablehlo.convert %674 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %676 = stablehlo.convert %675 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %677 = stablehlo.convert %676 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %678 = stablehlo.convert %arg36 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %679 = stablehlo.dot_general %677, %678, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %680 = stablehlo.convert %679 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %681 = stablehlo.convert %680 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %682 = stablehlo.convert %681 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %683 = stablehlo.convert %arg37 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %684 = stablehlo.dot_general %682, %683, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %685 = stablehlo.convert %684 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %686 = stablehlo.convert %685 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %687 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %688 = stablehlo.broadcast_in_dim %687, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %689 = stablehlo.multiply %686, %686 : tensor<4x8xf32>
    %690 = stablehlo.reduce(%689 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %691 = stablehlo.divide %690, %688 : tensor<4xf32>
    %692 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %693 = stablehlo.add %691, %692 : tensor<4xf32>
    %694 = stablehlo.rsqrt %693 : tensor<4xf32>
    %695 = stablehlo.broadcast_in_dim %694, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %696 = stablehlo.multiply %686, %695 : tensor<4x8xf32>
    %697 = stablehlo.convert %696 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %698 = stablehlo.convert %697 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %699 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %700 = stablehlo.multiply %698, %699 : tensor<4x8xf32>
    %701 = stablehlo.convert %700 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %702 = stablehlo.convert %701 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %703 = stablehlo.add %676, %702 : tensor<4x8xf32>
    %704 = stablehlo.convert %703 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %705 = stablehlo.convert %704 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %706 = stablehlo.convert %676 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %707 = stablehlo.convert %arg43 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %708 = stablehlo.dot_general %706, %707, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %709 = stablehlo.convert %708 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %710 = stablehlo.convert %709 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %711 = stablehlo.reshape %710 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %712 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %713 = stablehlo.broadcast_in_dim %712, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %714 = stablehlo.multiply %711, %711 : tensor<4x2x4xf32>
    %715 = stablehlo.reduce(%714 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %716 = stablehlo.divide %715, %713 : tensor<4x2xf32>
    %717 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %718 = stablehlo.add %716, %717 : tensor<4x2xf32>
    %719 = stablehlo.rsqrt %718 : tensor<4x2xf32>
    %720 = stablehlo.broadcast_in_dim %719, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %721 = stablehlo.multiply %711, %720 : tensor<4x2x4xf32>
    %722 = stablehlo.convert %721 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %723 = stablehlo.convert %722 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %724 = stablehlo.broadcast_in_dim %arg47, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %725 = stablehlo.multiply %723, %724 : tensor<4x2x4xf32>
    %726 = stablehlo.convert %725 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %727 = stablehlo.convert %726 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %728 = stablehlo.reshape %arg98 : (tensor<4xi32>) -> tensor<4x1xi32>
    %729 = "stablehlo.gather"(%7, %728) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %730 = "stablehlo.gather"(%8, %728) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %731 = stablehlo.broadcast_in_dim %729, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %732 = stablehlo.broadcast_in_dim %730, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %733 = stablehlo.slice %727 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %734 = stablehlo.slice %727 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %735 = stablehlo.negate %734 : tensor<4x2x2xf32>
    %736 = stablehlo.concatenate %735, %733, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %737 = stablehlo.multiply %727, %731 : tensor<4x2x4xf32>
    %738 = stablehlo.multiply %736, %732 : tensor<4x2x4xf32>
    %739 = stablehlo.add %737, %738 : tensor<4x2x4xf32>
    %740 = stablehlo.convert %739 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %741 = stablehlo.convert %740 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %742 = stablehlo.convert %676 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %743 = stablehlo.convert %arg44 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %744 = stablehlo.dot_general %742, %743, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x4xf32>
    %745 = stablehlo.convert %744 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %746 = stablehlo.convert %745 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %747 = stablehlo.reshape %746 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %748 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %749 = stablehlo.broadcast_in_dim %748, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %750 = stablehlo.multiply %747, %747 : tensor<4x1x4xf32>
    %751 = stablehlo.reduce(%750 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x1x4xf32>, tensor<f32>) -> tensor<4x1xf32>
    %752 = stablehlo.divide %751, %749 : tensor<4x1xf32>
    %753 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %754 = stablehlo.add %752, %753 : tensor<4x1xf32>
    %755 = stablehlo.rsqrt %754 : tensor<4x1xf32>
    %756 = stablehlo.broadcast_in_dim %755, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x1x4xf32>
    %757 = stablehlo.multiply %747, %756 : tensor<4x1x4xf32>
    %758 = stablehlo.convert %757 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %759 = stablehlo.convert %758 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %760 = stablehlo.broadcast_in_dim %arg48, dims = [2] : (tensor<4xf32>) -> tensor<4x1x4xf32>
    %761 = stablehlo.multiply %759, %760 : tensor<4x1x4xf32>
    %762 = stablehlo.convert %761 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %763 = stablehlo.convert %762 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %764 = stablehlo.reshape %arg98 : (tensor<4xi32>) -> tensor<4x1xi32>
    %765 = "stablehlo.gather"(%7, %764) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %766 = "stablehlo.gather"(%8, %764) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %767 = stablehlo.broadcast_in_dim %765, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %768 = stablehlo.broadcast_in_dim %766, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %769 = stablehlo.slice %763 [0:4, 0:1, 0:2] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %770 = stablehlo.slice %763 [0:4, 0:1, 2:4] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %771 = stablehlo.negate %770 : tensor<4x1x2xf32>
    %772 = stablehlo.concatenate %771, %769, dim = 2 : (tensor<4x1x2xf32>, tensor<4x1x2xf32>) -> tensor<4x1x4xf32>
    %773 = stablehlo.multiply %763, %767 : tensor<4x1x4xf32>
    %774 = stablehlo.multiply %772, %768 : tensor<4x1x4xf32>
    %775 = stablehlo.add %773, %774 : tensor<4x1x4xf32>
    %776 = stablehlo.convert %775 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %777 = stablehlo.convert %776 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %778 = stablehlo.convert %676 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %779 = stablehlo.convert %arg45 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %780 = stablehlo.dot_general %778, %779, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x4xf32>
    %781 = stablehlo.convert %780 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %782 = stablehlo.convert %781 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %783 = stablehlo.reshape %782 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %784 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %785 = stablehlo.broadcast_in_dim %784, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %786 = stablehlo.multiply %783, %783 : tensor<4x1x4xf32>
    %787 = stablehlo.reduce(%786 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x1x4xf32>, tensor<f32>) -> tensor<4x1xf32>
    %788 = stablehlo.divide %787, %785 : tensor<4x1xf32>
    %789 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %790 = stablehlo.add %788, %789 : tensor<4x1xf32>
    %791 = stablehlo.rsqrt %790 : tensor<4x1xf32>
    %792 = stablehlo.broadcast_in_dim %791, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x1x4xf32>
    %793 = stablehlo.multiply %783, %792 : tensor<4x1x4xf32>
    %794 = stablehlo.convert %793 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %795 = stablehlo.convert %794 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %796 = stablehlo.constant dense<1> : tensor<i32>
    %797 = stablehlo.constant dense<0> : tensor<i32>
    %798 = stablehlo.reshape %777 : (tensor<4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %799 = stablehlo.dynamic_update_slice %320, %798, %796, %797, %797, %797 : (tensor<2x4x1x4xf32>, tensor<1x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %800 = stablehlo.reshape %795 : (tensor<4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %801 = stablehlo.dynamic_update_slice %322, %800, %796, %797, %797, %797 : (tensor<2x4x1x4xf32>, tensor<1x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %802 = stablehlo.reshape %741 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %803 = stablehlo.dot_general %802, %777, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<4x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %804 = stablehlo.convert %803 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %805 = stablehlo.convert %804 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %806 = stablehlo.convert %119 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %807 = stablehlo.convert %806 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %808 = stablehlo.broadcast_in_dim %807, dims = [1, 3] : (tensor<4x4xf32>) -> tensor<1x4x2x4xf32>
    %809 = stablehlo.add %805, %808 : tensor<1x4x2x4xf32>
    %810 = stablehlo.convert %809 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %811 = stablehlo.convert %810 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %812 = stablehlo.reduce(%811 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %813 = stablehlo.broadcast_in_dim %812, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %814 = stablehlo.subtract %811, %813 : tensor<1x4x2x4xf32>
    %815 = stablehlo.exponential %814 : tensor<1x4x2x4xf32>
    %816 = stablehlo.reduce(%815 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %817 = stablehlo.broadcast_in_dim %816, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %818 = stablehlo.divide %815, %817 : tensor<1x4x2x4xf32>
    %819 = stablehlo.convert %818 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %820 = stablehlo.convert %819 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %821 = stablehlo.dot_general %820, %795, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x4x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %822 = stablehlo.transpose %821, dims = [1, 0, 2, 3] : (tensor<1x4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %823 = stablehlo.reshape %822 : (tensor<4x1x2x4xf32>) -> tensor<4x8xf32>
    %824 = stablehlo.convert %823 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %825 = stablehlo.convert %824 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %826 = stablehlo.convert %825 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %827 = stablehlo.convert %arg46 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %828 = stablehlo.dot_general %826, %827, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %829 = stablehlo.convert %828 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %830 = stablehlo.convert %829 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %831 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %832 = stablehlo.broadcast_in_dim %831, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %833 = stablehlo.multiply %830, %830 : tensor<4x8xf32>
    %834 = stablehlo.reduce(%833 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %835 = stablehlo.divide %834, %832 : tensor<4xf32>
    %836 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %837 = stablehlo.add %835, %836 : tensor<4xf32>
    %838 = stablehlo.rsqrt %837 : tensor<4xf32>
    %839 = stablehlo.broadcast_in_dim %838, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %840 = stablehlo.multiply %830, %839 : tensor<4x8xf32>
    %841 = stablehlo.convert %840 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %842 = stablehlo.convert %841 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %843 = stablehlo.broadcast_in_dim %arg40, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %844 = stablehlo.multiply %842, %843 : tensor<4x8xf32>
    %845 = stablehlo.convert %844 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %846 = stablehlo.convert %845 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %847 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %848 = stablehlo.add %658, %846 : tensor<4x8xf32>
    %849 = stablehlo.convert %848 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %850 = stablehlo.convert %849 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %851 = stablehlo.add %850, %705 : tensor<4x8xf32>
    %852 = stablehlo.convert %851 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %853 = stablehlo.convert %852 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %854 = stablehlo.multiply %853, %847 : tensor<4x8xf32>
    %855 = stablehlo.convert %854 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %856 = stablehlo.convert %855 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %857 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %858 = stablehlo.broadcast_in_dim %857, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %859 = stablehlo.multiply %856, %856 : tensor<4x8xf32>
    %860 = stablehlo.reduce(%859 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %861 = stablehlo.divide %860, %858 : tensor<4xf32>
    %862 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %863 = stablehlo.add %861, %862 : tensor<4xf32>
    %864 = stablehlo.rsqrt %863 : tensor<4xf32>
    %865 = stablehlo.broadcast_in_dim %864, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %866 = stablehlo.multiply %856, %865 : tensor<4x8xf32>
    %867 = stablehlo.convert %866 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %868 = stablehlo.convert %867 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %869 = stablehlo.broadcast_in_dim %arg41, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %870 = stablehlo.multiply %868, %869 : tensor<4x8xf32>
    %871 = stablehlo.convert %870 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %872 = stablehlo.convert %871 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %873 = stablehlo.convert %872 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %874 = stablehlo.convert %arg49 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %875 = stablehlo.dot_general %873, %874, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %876 = stablehlo.convert %875 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %877 = stablehlo.convert %876 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %878 = stablehlo.convert %872 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %879 = stablehlo.convert %arg50 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %880 = stablehlo.dot_general %878, %879, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %881 = stablehlo.convert %880 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %882 = stablehlo.convert %881 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %883 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %884 = stablehlo.broadcast_in_dim %883, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %885 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %886 = stablehlo.broadcast_in_dim %885, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %887 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %888 = stablehlo.broadcast_in_dim %887, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %889 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %890 = stablehlo.broadcast_in_dim %889, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %891 = stablehlo.multiply %877, %877 : tensor<4x12xf32>
    %892 = stablehlo.multiply %891, %877 : tensor<4x12xf32>
    %893 = stablehlo.multiply %886, %892 : tensor<4x12xf32>
    %894 = stablehlo.add %877, %893 : tensor<4x12xf32>
    %895 = stablehlo.multiply %884, %894 : tensor<4x12xf32>
    %896 = stablehlo.tanh %895 : tensor<4x12xf32>
    %897 = stablehlo.multiply %888, %877 : tensor<4x12xf32>
    %898 = stablehlo.add %890, %896 : tensor<4x12xf32>
    %899 = stablehlo.multiply %897, %898 : tensor<4x12xf32>
    %900 = stablehlo.multiply %899, %882 : tensor<4x12xf32>
    %901 = stablehlo.convert %900 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %902 = stablehlo.convert %901 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %903 = stablehlo.convert %902 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %904 = stablehlo.convert %arg51 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %905 = stablehlo.dot_general %903, %904, contracting_dims = [1] x [1] : (tensor<4x12xbf16>, tensor<8x12xbf16>) -> tensor<4x8xf32>
    %906 = stablehlo.convert %905 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %907 = stablehlo.convert %906 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %908 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %909 = stablehlo.broadcast_in_dim %908, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %910 = stablehlo.multiply %907, %907 : tensor<4x8xf32>
    %911 = stablehlo.reduce(%910 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %912 = stablehlo.divide %911, %909 : tensor<4xf32>
    %913 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %914 = stablehlo.add %912, %913 : tensor<4xf32>
    %915 = stablehlo.rsqrt %914 : tensor<4xf32>
    %916 = stablehlo.broadcast_in_dim %915, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %917 = stablehlo.multiply %907, %916 : tensor<4x8xf32>
    %918 = stablehlo.convert %917 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %919 = stablehlo.convert %918 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %920 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %921 = stablehlo.multiply %919, %920 : tensor<4x8xf32>
    %922 = stablehlo.convert %921 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %923 = stablehlo.convert %922 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %924 = stablehlo.add %856, %923 : tensor<4x8xf32>
    %925 = stablehlo.convert %924 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %926 = stablehlo.convert %925 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %927 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %928 = stablehlo.broadcast_in_dim %927, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %929 = stablehlo.multiply %926, %926 : tensor<4x8xf32>
    %930 = stablehlo.reduce(%929 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %931 = stablehlo.divide %930, %928 : tensor<4xf32>
    %932 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %933 = stablehlo.add %931, %932 : tensor<4xf32>
    %934 = stablehlo.rsqrt %933 : tensor<4xf32>
    %935 = stablehlo.broadcast_in_dim %934, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %936 = stablehlo.multiply %926, %935 : tensor<4x8xf32>
    %937 = stablehlo.convert %936 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %938 = stablehlo.convert %937 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %939 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %940 = stablehlo.multiply %938, %939 : tensor<4x8xf32>
    %941 = stablehlo.convert %940 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %942 = stablehlo.convert %941 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %943 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %944 = stablehlo.divide %942, %943 : tensor<4x8xf32>
    %945 = stablehlo.convert %944 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %946 = stablehlo.convert %945 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %947 = stablehlo.convert %946 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %948 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %949 = stablehlo.dot_general %947, %948, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %950 = stablehlo.convert %949 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %951 = stablehlo.convert %950 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %952 = stablehlo.tanh %951 : tensor<4x2xf32>
    %953 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %954 = stablehlo.broadcast_in_dim %953, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %955 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %956 = stablehlo.broadcast_in_dim %955, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %957 = stablehlo.compare GT, %arg32, %954, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %958 = stablehlo.select %957, %954, %arg32 : tensor<2x2xi1>, tensor<2x2xf32>
    %959 = stablehlo.compare LT, %958, %956, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %960 = stablehlo.select %959, %956, %958 : tensor<2x2xi1>, tensor<2x2xf32>
    %961 = stablehlo.dot_general %952, %960, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
    %962 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %963 = stablehlo.add %961, %962 : tensor<4x2xf32>
    %964 = stablehlo.subtract %926, %658 : tensor<4x8xf32>
    %965 = stablehlo.convert %964 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %966 = stablehlo.convert %965 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %967 = stablehlo.slice %963 [0:4, 0:1] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %968 = stablehlo.broadcast_in_dim %967, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %969 = stablehlo.multiply %966, %968 : tensor<4x8xf32>
    %970 = stablehlo.convert %969 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %971 = stablehlo.convert %970 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %972 = stablehlo.add %658, %971 : tensor<4x8xf32>
    %973 = stablehlo.convert %972 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %974 = stablehlo.convert %973 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %975 = stablehlo.slice %963 [0:4, 1:2] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %976 = stablehlo.broadcast_in_dim %975, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %977 = stablehlo.multiply %966, %976 : tensor<4x8xf32>
    %978 = stablehlo.convert %977 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %979 = stablehlo.convert %978 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %980 = stablehlo.add %660, %979 : tensor<4x8xf32>
    %981 = stablehlo.convert %980 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %982 = stablehlo.convert %981 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %983 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %984 = stablehlo.multiply %974, %983 : tensor<4x8xf32>
    %985 = stablehlo.convert %984 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %986 = stablehlo.convert %985 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %987 = stablehlo.slice %67 [0:4, 1:2, 0:2] : (tensor<4x4x2xf32>) -> tensor<4x1x2xf32>
    %988 = stablehlo.reshape %987 : (tensor<4x1x2xf32>) -> tensor<4x2xf32>
    %989 = stablehlo.convert %986 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %990 = stablehlo.convert %arg52 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %991 = stablehlo.dot_general %989, %990, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %992 = stablehlo.convert %991 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %993 = stablehlo.convert %992 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %994 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %995 = stablehlo.broadcast_in_dim %994, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %996 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %997 = stablehlo.broadcast_in_dim %996, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %998 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %999 = stablehlo.broadcast_in_dim %998, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1000 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1001 = stablehlo.broadcast_in_dim %1000, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1002 = stablehlo.multiply %993, %993 : tensor<4x2xf32>
    %1003 = stablehlo.multiply %1002, %993 : tensor<4x2xf32>
    %1004 = stablehlo.multiply %997, %1003 : tensor<4x2xf32>
    %1005 = stablehlo.add %993, %1004 : tensor<4x2xf32>
    %1006 = stablehlo.multiply %995, %1005 : tensor<4x2xf32>
    %1007 = stablehlo.tanh %1006 : tensor<4x2xf32>
    %1008 = stablehlo.multiply %999, %993 : tensor<4x2xf32>
    %1009 = stablehlo.add %1001, %1007 : tensor<4x2xf32>
    %1010 = stablehlo.multiply %1008, %1009 : tensor<4x2xf32>
    %1011 = stablehlo.multiply %1010, %988 : tensor<4x2xf32>
    %1012 = stablehlo.convert %1011 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1013 = stablehlo.convert %1012 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1014 = stablehlo.convert %1013 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1015 = stablehlo.convert %arg53 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1016 = stablehlo.dot_general %1014, %1015, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %1017 = stablehlo.convert %1016 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1018 = stablehlo.convert %1017 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1019 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1020 = stablehlo.broadcast_in_dim %1019, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1021 = stablehlo.multiply %1018, %1018 : tensor<4x8xf32>
    %1022 = stablehlo.reduce(%1021 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1023 = stablehlo.divide %1022, %1020 : tensor<4xf32>
    %1024 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1025 = stablehlo.add %1023, %1024 : tensor<4xf32>
    %1026 = stablehlo.rsqrt %1025 : tensor<4xf32>
    %1027 = stablehlo.broadcast_in_dim %1026, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1028 = stablehlo.multiply %1018, %1027 : tensor<4x8xf32>
    %1029 = stablehlo.convert %1028 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1030 = stablehlo.convert %1029 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1031 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1032 = stablehlo.multiply %1030, %1031 : tensor<4x8xf32>
    %1033 = stablehlo.convert %1032 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1034 = stablehlo.convert %1033 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1035 = stablehlo.add %982, %1034 : tensor<4x8xf32>
    %1036 = stablehlo.convert %1035 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1037 = stablehlo.convert %1036 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1038 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1039 = stablehlo.broadcast_in_dim %1038, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1040 = stablehlo.multiply %974, %974 : tensor<4x8xf32>
    %1041 = stablehlo.reduce(%1040 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1042 = stablehlo.divide %1041, %1039 : tensor<4xf32>
    %1043 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1044 = stablehlo.add %1042, %1043 : tensor<4xf32>
    %1045 = stablehlo.rsqrt %1044 : tensor<4xf32>
    %1046 = stablehlo.broadcast_in_dim %1045, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1047 = stablehlo.multiply %974, %1046 : tensor<4x8xf32>
    %1048 = stablehlo.convert %1047 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1049 = stablehlo.convert %1048 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1050 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1051 = stablehlo.multiply %1049, %1050 : tensor<4x8xf32>
    %1052 = stablehlo.convert %1051 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1053 = stablehlo.convert %1052 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1054 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1055 = stablehlo.divide %1053, %1054 : tensor<4x8xf32>
    %1056 = stablehlo.convert %1055 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1057 = stablehlo.convert %1056 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1058 = stablehlo.convert %1057 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1059 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1060 = stablehlo.dot_general %1058, %1059, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1061 = stablehlo.convert %1060 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1062 = stablehlo.convert %1061 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1063 = stablehlo.tanh %1062 : tensor<4x2xf32>
    %1064 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1065 = stablehlo.broadcast_in_dim %1064, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1066 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1067 = stablehlo.broadcast_in_dim %1066, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1068 = stablehlo.compare GT, %arg59, %1065, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1069 = stablehlo.select %1068, %1065, %arg59 : tensor<4x2xi1>, tensor<4x2xf32>
    %1070 = stablehlo.compare LT, %1069, %1067, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1071 = stablehlo.select %1070, %1067, %1069 : tensor<4x2xi1>, tensor<4x2xf32>
    %1072 = stablehlo.dot_general %1063, %1071, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
    %1073 = stablehlo.reshape %1072 : (tensor<4x4xf32>) -> tensor<4x2x2xf32>
    %1074 = stablehlo.transpose %1073, dims = [0, 2, 1] : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
    %1075 = stablehlo.reshape %974 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1076 = stablehlo.reshape %1037 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1077 = stablehlo.concatenate %1075, %1076, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %1078 = stablehlo.transpose %1077, dims = [1, 2, 0] : (tensor<2x4x8xf32>) -> tensor<4x8x2xf32>
    %1079 = stablehlo.dot_general %1078, %1074, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<4x8x2xf32>, tensor<4x2x2xf32>) -> tensor<4x8x2xf32>
    %1080 = stablehlo.transpose %1079, dims = [2, 0, 1] : (tensor<4x8x2xf32>) -> tensor<2x4x8xf32>
    %1081 = stablehlo.add %1077, %1080 : tensor<2x4x8xf32>
    %1082 = stablehlo.convert %1081 : (tensor<2x4x8xf32>) -> tensor<2x4x8xbf16>
    %1083 = stablehlo.convert %1082 : (tensor<2x4x8xbf16>) -> tensor<2x4x8xf32>
    %1084 = stablehlo.slice %1083 [0:1, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %1085 = stablehlo.reshape %1084 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %1086 = stablehlo.slice %1083 [1:2, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %1087 = stablehlo.reshape %1086 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %1088 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1089 = stablehlo.broadcast_in_dim %1088, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1090 = stablehlo.multiply %1085, %1085 : tensor<4x8xf32>
    %1091 = stablehlo.reduce(%1090 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1092 = stablehlo.divide %1091, %1089 : tensor<4xf32>
    %1093 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1094 = stablehlo.add %1092, %1093 : tensor<4xf32>
    %1095 = stablehlo.rsqrt %1094 : tensor<4xf32>
    %1096 = stablehlo.broadcast_in_dim %1095, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1097 = stablehlo.multiply %1085, %1096 : tensor<4x8xf32>
    %1098 = stablehlo.convert %1097 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1099 = stablehlo.convert %1098 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1100 = stablehlo.broadcast_in_dim %arg63, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1101 = stablehlo.multiply %1099, %1100 : tensor<4x8xf32>
    %1102 = stablehlo.convert %1101 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1103 = stablehlo.convert %1102 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1104 = stablehlo.convert %1103 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1105 = stablehlo.convert %arg60 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1106 = stablehlo.dot_general %1104, %1105, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1107 = stablehlo.convert %1106 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1108 = stablehlo.convert %1107 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1109 = stablehlo.convert %1108 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1110 = stablehlo.convert %arg61 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1111 = stablehlo.dot_general %1109, %1110, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %1112 = stablehlo.convert %1111 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1113 = stablehlo.convert %1112 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1114 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1115 = stablehlo.broadcast_in_dim %1114, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1116 = stablehlo.multiply %1113, %1113 : tensor<4x8xf32>
    %1117 = stablehlo.reduce(%1116 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1118 = stablehlo.divide %1117, %1115 : tensor<4xf32>
    %1119 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1120 = stablehlo.add %1118, %1119 : tensor<4xf32>
    %1121 = stablehlo.rsqrt %1120 : tensor<4xf32>
    %1122 = stablehlo.broadcast_in_dim %1121, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1123 = stablehlo.multiply %1113, %1122 : tensor<4x8xf32>
    %1124 = stablehlo.convert %1123 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1125 = stablehlo.convert %1124 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1126 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1127 = stablehlo.multiply %1125, %1126 : tensor<4x8xf32>
    %1128 = stablehlo.convert %1127 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1129 = stablehlo.convert %1128 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1130 = stablehlo.add %1103, %1129 : tensor<4x8xf32>
    %1131 = stablehlo.convert %1130 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1132 = stablehlo.convert %1131 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1133 = stablehlo.convert %1103 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1134 = stablehlo.convert %arg67 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1135 = stablehlo.dot_general %1133, %1134, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1136 = stablehlo.convert %1135 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1137 = stablehlo.convert %1136 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1138 = stablehlo.reshape %1137 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %1139 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %1140 = stablehlo.broadcast_in_dim %1139, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1141 = stablehlo.multiply %1138, %1138 : tensor<4x2x4xf32>
    %1142 = stablehlo.reduce(%1141 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %1143 = stablehlo.divide %1142, %1140 : tensor<4x2xf32>
    %1144 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1145 = stablehlo.add %1143, %1144 : tensor<4x2xf32>
    %1146 = stablehlo.rsqrt %1145 : tensor<4x2xf32>
    %1147 = stablehlo.broadcast_in_dim %1146, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %1148 = stablehlo.multiply %1138, %1147 : tensor<4x2x4xf32>
    %1149 = stablehlo.convert %1148 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1150 = stablehlo.convert %1149 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1151 = stablehlo.broadcast_in_dim %arg69, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %1152 = stablehlo.multiply %1150, %1151 : tensor<4x2x4xf32>
    %1153 = stablehlo.convert %1152 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1154 = stablehlo.convert %1153 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1155 = stablehlo.reshape %arg98 : (tensor<4xi32>) -> tensor<4x1xi32>
    %1156 = "stablehlo.gather"(%9, %1155) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %1157 = "stablehlo.gather"(%10, %1155) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %1158 = stablehlo.broadcast_in_dim %1156, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %1159 = stablehlo.broadcast_in_dim %1157, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %1160 = stablehlo.slice %1154 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %1161 = stablehlo.slice %1154 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %1162 = stablehlo.negate %1161 : tensor<4x2x2xf32>
    %1163 = stablehlo.concatenate %1162, %1160, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %1164 = stablehlo.multiply %1154, %1158 : tensor<4x2x4xf32>
    %1165 = stablehlo.multiply %1163, %1159 : tensor<4x2x4xf32>
    %1166 = stablehlo.add %1164, %1165 : tensor<4x2x4xf32>
    %1167 = stablehlo.convert %1166 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1168 = stablehlo.convert %1167 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1169 = stablehlo.slice %799 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1170 = stablehlo.slice %801 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1171 = stablehlo.reshape %1169 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1172 = stablehlo.reshape %1170 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1173 = stablehlo.reshape %1168 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %1174 = stablehlo.dot_general %1173, %1171, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<4x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %1175 = stablehlo.convert %1174 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1176 = stablehlo.convert %1175 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1177 = stablehlo.convert %129 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %1178 = stablehlo.convert %1177 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %1179 = stablehlo.broadcast_in_dim %1178, dims = [1, 3] : (tensor<4x4xf32>) -> tensor<1x4x2x4xf32>
    %1180 = stablehlo.add %1176, %1179 : tensor<1x4x2x4xf32>
    %1181 = stablehlo.convert %1180 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1182 = stablehlo.convert %1181 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1183 = stablehlo.reduce(%1182 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %1184 = stablehlo.broadcast_in_dim %1183, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %1185 = stablehlo.subtract %1182, %1184 : tensor<1x4x2x4xf32>
    %1186 = stablehlo.exponential %1185 : tensor<1x4x2x4xf32>
    %1187 = stablehlo.reduce(%1186 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %1188 = stablehlo.broadcast_in_dim %1187, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %1189 = stablehlo.divide %1186, %1188 : tensor<1x4x2x4xf32>
    %1190 = stablehlo.convert %1189 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1191 = stablehlo.convert %1190 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1192 = stablehlo.dot_general %1191, %1172, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x4x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %1193 = stablehlo.transpose %1192, dims = [1, 0, 2, 3] : (tensor<1x4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %1194 = stablehlo.reshape %1193 : (tensor<4x1x2x4xf32>) -> tensor<4x8xf32>
    %1195 = stablehlo.convert %1194 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1196 = stablehlo.convert %1195 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1197 = stablehlo.convert %1196 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1198 = stablehlo.convert %arg68 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1199 = stablehlo.dot_general %1197, %1198, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1200 = stablehlo.convert %1199 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1201 = stablehlo.convert %1200 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1202 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1203 = stablehlo.broadcast_in_dim %1202, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1204 = stablehlo.multiply %1201, %1201 : tensor<4x8xf32>
    %1205 = stablehlo.reduce(%1204 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1206 = stablehlo.divide %1205, %1203 : tensor<4xf32>
    %1207 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1208 = stablehlo.add %1206, %1207 : tensor<4xf32>
    %1209 = stablehlo.rsqrt %1208 : tensor<4xf32>
    %1210 = stablehlo.broadcast_in_dim %1209, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1211 = stablehlo.multiply %1201, %1210 : tensor<4x8xf32>
    %1212 = stablehlo.convert %1211 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1213 = stablehlo.convert %1212 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1214 = stablehlo.broadcast_in_dim %arg64, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1215 = stablehlo.multiply %1213, %1214 : tensor<4x8xf32>
    %1216 = stablehlo.convert %1215 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1217 = stablehlo.convert %1216 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1218 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1219 = stablehlo.add %1085, %1217 : tensor<4x8xf32>
    %1220 = stablehlo.convert %1219 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1221 = stablehlo.convert %1220 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1222 = stablehlo.add %1221, %1132 : tensor<4x8xf32>
    %1223 = stablehlo.convert %1222 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1224 = stablehlo.convert %1223 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1225 = stablehlo.multiply %1224, %1218 : tensor<4x8xf32>
    %1226 = stablehlo.convert %1225 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1227 = stablehlo.convert %1226 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1228 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1229 = stablehlo.broadcast_in_dim %1228, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1230 = stablehlo.multiply %1227, %1227 : tensor<4x8xf32>
    %1231 = stablehlo.reduce(%1230 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1232 = stablehlo.divide %1231, %1229 : tensor<4xf32>
    %1233 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1234 = stablehlo.add %1232, %1233 : tensor<4xf32>
    %1235 = stablehlo.rsqrt %1234 : tensor<4xf32>
    %1236 = stablehlo.broadcast_in_dim %1235, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1237 = stablehlo.multiply %1227, %1236 : tensor<4x8xf32>
    %1238 = stablehlo.convert %1237 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1239 = stablehlo.convert %1238 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1240 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1241 = stablehlo.multiply %1239, %1240 : tensor<4x8xf32>
    %1242 = stablehlo.convert %1241 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1243 = stablehlo.convert %1242 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1244 = stablehlo.convert %1243 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1245 = stablehlo.convert %arg70 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1246 = stablehlo.dot_general %1244, %1245, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %1247 = stablehlo.convert %1246 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1248 = stablehlo.convert %1247 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1249 = stablehlo.convert %1243 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1250 = stablehlo.convert %arg71 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1251 = stablehlo.dot_general %1249, %1250, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %1252 = stablehlo.convert %1251 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1253 = stablehlo.convert %1252 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1254 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1255 = stablehlo.broadcast_in_dim %1254, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1256 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1257 = stablehlo.broadcast_in_dim %1256, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1258 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1259 = stablehlo.broadcast_in_dim %1258, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1260 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1261 = stablehlo.broadcast_in_dim %1260, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1262 = stablehlo.multiply %1248, %1248 : tensor<4x12xf32>
    %1263 = stablehlo.multiply %1262, %1248 : tensor<4x12xf32>
    %1264 = stablehlo.multiply %1257, %1263 : tensor<4x12xf32>
    %1265 = stablehlo.add %1248, %1264 : tensor<4x12xf32>
    %1266 = stablehlo.multiply %1255, %1265 : tensor<4x12xf32>
    %1267 = stablehlo.tanh %1266 : tensor<4x12xf32>
    %1268 = stablehlo.multiply %1259, %1248 : tensor<4x12xf32>
    %1269 = stablehlo.add %1261, %1267 : tensor<4x12xf32>
    %1270 = stablehlo.multiply %1268, %1269 : tensor<4x12xf32>
    %1271 = stablehlo.multiply %1270, %1253 : tensor<4x12xf32>
    %1272 = stablehlo.convert %1271 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1273 = stablehlo.convert %1272 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1274 = stablehlo.convert %1273 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1275 = stablehlo.convert %arg72 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %1276 = stablehlo.dot_general %1274, %1275, contracting_dims = [1] x [1] : (tensor<4x12xbf16>, tensor<8x12xbf16>) -> tensor<4x8xf32>
    %1277 = stablehlo.convert %1276 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1278 = stablehlo.convert %1277 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1279 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1280 = stablehlo.broadcast_in_dim %1279, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1281 = stablehlo.multiply %1278, %1278 : tensor<4x8xf32>
    %1282 = stablehlo.reduce(%1281 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1283 = stablehlo.divide %1282, %1280 : tensor<4xf32>
    %1284 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1285 = stablehlo.add %1283, %1284 : tensor<4xf32>
    %1286 = stablehlo.rsqrt %1285 : tensor<4xf32>
    %1287 = stablehlo.broadcast_in_dim %1286, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1288 = stablehlo.multiply %1278, %1287 : tensor<4x8xf32>
    %1289 = stablehlo.convert %1288 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1290 = stablehlo.convert %1289 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1291 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1292 = stablehlo.multiply %1290, %1291 : tensor<4x8xf32>
    %1293 = stablehlo.convert %1292 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1294 = stablehlo.convert %1293 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1295 = stablehlo.add %1227, %1294 : tensor<4x8xf32>
    %1296 = stablehlo.convert %1295 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1297 = stablehlo.convert %1296 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1298 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1299 = stablehlo.broadcast_in_dim %1298, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1300 = stablehlo.multiply %1297, %1297 : tensor<4x8xf32>
    %1301 = stablehlo.reduce(%1300 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1302 = stablehlo.divide %1301, %1299 : tensor<4xf32>
    %1303 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1304 = stablehlo.add %1302, %1303 : tensor<4xf32>
    %1305 = stablehlo.rsqrt %1304 : tensor<4xf32>
    %1306 = stablehlo.broadcast_in_dim %1305, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1307 = stablehlo.multiply %1297, %1306 : tensor<4x8xf32>
    %1308 = stablehlo.convert %1307 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1309 = stablehlo.convert %1308 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1310 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1311 = stablehlo.multiply %1309, %1310 : tensor<4x8xf32>
    %1312 = stablehlo.convert %1311 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1313 = stablehlo.convert %1312 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1314 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1315 = stablehlo.divide %1313, %1314 : tensor<4x8xf32>
    %1316 = stablehlo.convert %1315 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1317 = stablehlo.convert %1316 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1318 = stablehlo.convert %1317 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1319 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1320 = stablehlo.dot_general %1318, %1319, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1321 = stablehlo.convert %1320 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1322 = stablehlo.convert %1321 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1323 = stablehlo.tanh %1322 : tensor<4x2xf32>
    %1324 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1325 = stablehlo.broadcast_in_dim %1324, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1326 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1327 = stablehlo.broadcast_in_dim %1326, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1328 = stablehlo.compare GT, %arg56, %1325, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1329 = stablehlo.select %1328, %1325, %arg56 : tensor<2x2xi1>, tensor<2x2xf32>
    %1330 = stablehlo.compare LT, %1329, %1327, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1331 = stablehlo.select %1330, %1327, %1329 : tensor<2x2xi1>, tensor<2x2xf32>
    %1332 = stablehlo.dot_general %1323, %1331, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
    %1333 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1334 = stablehlo.add %1332, %1333 : tensor<4x2xf32>
    %1335 = stablehlo.subtract %1297, %1085 : tensor<4x8xf32>
    %1336 = stablehlo.convert %1335 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1337 = stablehlo.convert %1336 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1338 = stablehlo.slice %1334 [0:4, 0:1] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %1339 = stablehlo.broadcast_in_dim %1338, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %1340 = stablehlo.multiply %1337, %1339 : tensor<4x8xf32>
    %1341 = stablehlo.convert %1340 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1342 = stablehlo.convert %1341 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1343 = stablehlo.add %1085, %1342 : tensor<4x8xf32>
    %1344 = stablehlo.convert %1343 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1345 = stablehlo.convert %1344 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1346 = stablehlo.slice %1334 [0:4, 1:2] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %1347 = stablehlo.broadcast_in_dim %1346, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %1348 = stablehlo.multiply %1337, %1347 : tensor<4x8xf32>
    %1349 = stablehlo.convert %1348 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1350 = stablehlo.convert %1349 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1351 = stablehlo.add %1087, %1350 : tensor<4x8xf32>
    %1352 = stablehlo.convert %1351 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1353 = stablehlo.convert %1352 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1354 = stablehlo.broadcast_in_dim %arg55, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1355 = stablehlo.multiply %1345, %1354 : tensor<4x8xf32>
    %1356 = stablehlo.convert %1355 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1357 = stablehlo.convert %1356 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1358 = stablehlo.slice %67 [0:4, 2:3, 0:2] : (tensor<4x4x2xf32>) -> tensor<4x1x2xf32>
    %1359 = stablehlo.reshape %1358 : (tensor<4x1x2xf32>) -> tensor<4x2xf32>
    %1360 = stablehlo.convert %1357 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1361 = stablehlo.convert %arg73 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1362 = stablehlo.dot_general %1360, %1361, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1363 = stablehlo.convert %1362 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1364 = stablehlo.convert %1363 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1365 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1366 = stablehlo.broadcast_in_dim %1365, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1367 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1368 = stablehlo.broadcast_in_dim %1367, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1369 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1370 = stablehlo.broadcast_in_dim %1369, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1371 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1372 = stablehlo.broadcast_in_dim %1371, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1373 = stablehlo.multiply %1364, %1364 : tensor<4x2xf32>
    %1374 = stablehlo.multiply %1373, %1364 : tensor<4x2xf32>
    %1375 = stablehlo.multiply %1368, %1374 : tensor<4x2xf32>
    %1376 = stablehlo.add %1364, %1375 : tensor<4x2xf32>
    %1377 = stablehlo.multiply %1366, %1376 : tensor<4x2xf32>
    %1378 = stablehlo.tanh %1377 : tensor<4x2xf32>
    %1379 = stablehlo.multiply %1370, %1364 : tensor<4x2xf32>
    %1380 = stablehlo.add %1372, %1378 : tensor<4x2xf32>
    %1381 = stablehlo.multiply %1379, %1380 : tensor<4x2xf32>
    %1382 = stablehlo.multiply %1381, %1359 : tensor<4x2xf32>
    %1383 = stablehlo.convert %1382 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1384 = stablehlo.convert %1383 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1385 = stablehlo.convert %1384 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1386 = stablehlo.convert %arg74 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1387 = stablehlo.dot_general %1385, %1386, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %1388 = stablehlo.convert %1387 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1389 = stablehlo.convert %1388 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1390 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1391 = stablehlo.broadcast_in_dim %1390, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1392 = stablehlo.multiply %1389, %1389 : tensor<4x8xf32>
    %1393 = stablehlo.reduce(%1392 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1394 = stablehlo.divide %1393, %1391 : tensor<4xf32>
    %1395 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1396 = stablehlo.add %1394, %1395 : tensor<4xf32>
    %1397 = stablehlo.rsqrt %1396 : tensor<4xf32>
    %1398 = stablehlo.broadcast_in_dim %1397, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1399 = stablehlo.multiply %1389, %1398 : tensor<4x8xf32>
    %1400 = stablehlo.convert %1399 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1401 = stablehlo.convert %1400 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1402 = stablehlo.broadcast_in_dim %arg75, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1403 = stablehlo.multiply %1401, %1402 : tensor<4x8xf32>
    %1404 = stablehlo.convert %1403 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1405 = stablehlo.convert %1404 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1406 = stablehlo.add %1353, %1405 : tensor<4x8xf32>
    %1407 = stablehlo.convert %1406 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1408 = stablehlo.convert %1407 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1409 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1410 = stablehlo.broadcast_in_dim %1409, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1411 = stablehlo.multiply %1345, %1345 : tensor<4x8xf32>
    %1412 = stablehlo.reduce(%1411 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1413 = stablehlo.divide %1412, %1410 : tensor<4xf32>
    %1414 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1415 = stablehlo.add %1413, %1414 : tensor<4xf32>
    %1416 = stablehlo.rsqrt %1415 : tensor<4xf32>
    %1417 = stablehlo.broadcast_in_dim %1416, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1418 = stablehlo.multiply %1345, %1417 : tensor<4x8xf32>
    %1419 = stablehlo.convert %1418 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1420 = stablehlo.convert %1419 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1421 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1422 = stablehlo.multiply %1420, %1421 : tensor<4x8xf32>
    %1423 = stablehlo.convert %1422 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1424 = stablehlo.convert %1423 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1425 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1426 = stablehlo.divide %1424, %1425 : tensor<4x8xf32>
    %1427 = stablehlo.convert %1426 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1428 = stablehlo.convert %1427 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1429 = stablehlo.convert %1428 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1430 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1431 = stablehlo.dot_general %1429, %1430, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1432 = stablehlo.convert %1431 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1433 = stablehlo.convert %1432 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1434 = stablehlo.tanh %1433 : tensor<4x2xf32>
    %1435 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1436 = stablehlo.broadcast_in_dim %1435, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1437 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1438 = stablehlo.broadcast_in_dim %1437, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1439 = stablehlo.compare GT, %arg80, %1436, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1440 = stablehlo.select %1439, %1436, %arg80 : tensor<4x2xi1>, tensor<4x2xf32>
    %1441 = stablehlo.compare LT, %1440, %1438, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1442 = stablehlo.select %1441, %1438, %1440 : tensor<4x2xi1>, tensor<4x2xf32>
    %1443 = stablehlo.dot_general %1434, %1442, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
    %1444 = stablehlo.reshape %1443 : (tensor<4x4xf32>) -> tensor<4x2x2xf32>
    %1445 = stablehlo.transpose %1444, dims = [0, 2, 1] : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
    %1446 = stablehlo.reshape %1345 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1447 = stablehlo.reshape %1408 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1448 = stablehlo.concatenate %1446, %1447, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %1449 = stablehlo.transpose %1448, dims = [1, 2, 0] : (tensor<2x4x8xf32>) -> tensor<4x8x2xf32>
    %1450 = stablehlo.dot_general %1449, %1445, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<4x8x2xf32>, tensor<4x2x2xf32>) -> tensor<4x8x2xf32>
    %1451 = stablehlo.transpose %1450, dims = [2, 0, 1] : (tensor<4x8x2xf32>) -> tensor<2x4x8xf32>
    %1452 = stablehlo.add %1448, %1451 : tensor<2x4x8xf32>
    %1453 = stablehlo.convert %1452 : (tensor<2x4x8xf32>) -> tensor<2x4x8xbf16>
    %1454 = stablehlo.convert %1453 : (tensor<2x4x8xbf16>) -> tensor<2x4x8xf32>
    %1455 = stablehlo.slice %1454 [0:1, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %1456 = stablehlo.reshape %1455 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %1457 = stablehlo.slice %1454 [1:2, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %1458 = stablehlo.reshape %1457 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %1459 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1460 = stablehlo.broadcast_in_dim %1459, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1461 = stablehlo.multiply %1456, %1456 : tensor<4x8xf32>
    %1462 = stablehlo.reduce(%1461 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1463 = stablehlo.divide %1462, %1460 : tensor<4xf32>
    %1464 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1465 = stablehlo.add %1463, %1464 : tensor<4xf32>
    %1466 = stablehlo.rsqrt %1465 : tensor<4xf32>
    %1467 = stablehlo.broadcast_in_dim %1466, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1468 = stablehlo.multiply %1456, %1467 : tensor<4x8xf32>
    %1469 = stablehlo.convert %1468 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1470 = stablehlo.convert %1469 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1471 = stablehlo.broadcast_in_dim %arg84, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1472 = stablehlo.multiply %1470, %1471 : tensor<4x8xf32>
    %1473 = stablehlo.convert %1472 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1474 = stablehlo.convert %1473 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1475 = stablehlo.convert %1474 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1476 = stablehlo.convert %arg81 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1477 = stablehlo.dot_general %1475, %1476, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1478 = stablehlo.convert %1477 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1479 = stablehlo.convert %1478 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1480 = stablehlo.convert %1479 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1481 = stablehlo.convert %arg82 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1482 = stablehlo.dot_general %1480, %1481, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %1483 = stablehlo.convert %1482 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1484 = stablehlo.convert %1483 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1485 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1486 = stablehlo.broadcast_in_dim %1485, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1487 = stablehlo.multiply %1484, %1484 : tensor<4x8xf32>
    %1488 = stablehlo.reduce(%1487 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1489 = stablehlo.divide %1488, %1486 : tensor<4xf32>
    %1490 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1491 = stablehlo.add %1489, %1490 : tensor<4xf32>
    %1492 = stablehlo.rsqrt %1491 : tensor<4xf32>
    %1493 = stablehlo.broadcast_in_dim %1492, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1494 = stablehlo.multiply %1484, %1493 : tensor<4x8xf32>
    %1495 = stablehlo.convert %1494 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1496 = stablehlo.convert %1495 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1497 = stablehlo.broadcast_in_dim %arg83, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1498 = stablehlo.multiply %1496, %1497 : tensor<4x8xf32>
    %1499 = stablehlo.convert %1498 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1500 = stablehlo.convert %1499 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1501 = stablehlo.add %1474, %1500 : tensor<4x8xf32>
    %1502 = stablehlo.convert %1501 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1503 = stablehlo.convert %1502 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1504 = stablehlo.convert %1474 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1505 = stablehlo.convert %arg88 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1506 = stablehlo.dot_general %1504, %1505, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1507 = stablehlo.convert %1506 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1508 = stablehlo.convert %1507 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1509 = stablehlo.reshape %1508 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %1510 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %1511 = stablehlo.broadcast_in_dim %1510, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1512 = stablehlo.multiply %1509, %1509 : tensor<4x2x4xf32>
    %1513 = stablehlo.reduce(%1512 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %1514 = stablehlo.divide %1513, %1511 : tensor<4x2xf32>
    %1515 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1516 = stablehlo.add %1514, %1515 : tensor<4x2xf32>
    %1517 = stablehlo.rsqrt %1516 : tensor<4x2xf32>
    %1518 = stablehlo.broadcast_in_dim %1517, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %1519 = stablehlo.multiply %1509, %1518 : tensor<4x2x4xf32>
    %1520 = stablehlo.convert %1519 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1521 = stablehlo.convert %1520 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1522 = stablehlo.broadcast_in_dim %arg90, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %1523 = stablehlo.multiply %1521, %1522 : tensor<4x2x4xf32>
    %1524 = stablehlo.convert %1523 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1525 = stablehlo.convert %1524 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1526 = stablehlo.reshape %arg98 : (tensor<4xi32>) -> tensor<4x1xi32>
    %1527 = "stablehlo.gather"(%7, %1526) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %1528 = "stablehlo.gather"(%8, %1526) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %1529 = stablehlo.broadcast_in_dim %1527, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %1530 = stablehlo.broadcast_in_dim %1528, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %1531 = stablehlo.slice %1525 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %1532 = stablehlo.slice %1525 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %1533 = stablehlo.negate %1532 : tensor<4x2x2xf32>
    %1534 = stablehlo.concatenate %1533, %1531, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %1535 = stablehlo.multiply %1525, %1529 : tensor<4x2x4xf32>
    %1536 = stablehlo.multiply %1534, %1530 : tensor<4x2x4xf32>
    %1537 = stablehlo.add %1535, %1536 : tensor<4x2x4xf32>
    %1538 = stablehlo.convert %1537 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1539 = stablehlo.convert %1538 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1540 = stablehlo.slice %799 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1541 = stablehlo.slice %801 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1542 = stablehlo.reshape %1540 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1543 = stablehlo.reshape %1541 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1544 = stablehlo.reshape %1539 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %1545 = stablehlo.dot_general %1544, %1542, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<4x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %1546 = stablehlo.convert %1545 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1547 = stablehlo.convert %1546 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1548 = stablehlo.convert %119 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %1549 = stablehlo.convert %1548 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %1550 = stablehlo.broadcast_in_dim %1549, dims = [1, 3] : (tensor<4x4xf32>) -> tensor<1x4x2x4xf32>
    %1551 = stablehlo.add %1547, %1550 : tensor<1x4x2x4xf32>
    %1552 = stablehlo.convert %1551 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1553 = stablehlo.convert %1552 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1554 = stablehlo.reduce(%1553 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %1555 = stablehlo.broadcast_in_dim %1554, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %1556 = stablehlo.subtract %1553, %1555 : tensor<1x4x2x4xf32>
    %1557 = stablehlo.exponential %1556 : tensor<1x4x2x4xf32>
    %1558 = stablehlo.reduce(%1557 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %1559 = stablehlo.broadcast_in_dim %1558, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %1560 = stablehlo.divide %1557, %1559 : tensor<1x4x2x4xf32>
    %1561 = stablehlo.convert %1560 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1562 = stablehlo.convert %1561 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1563 = stablehlo.dot_general %1562, %1543, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x4x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %1564 = stablehlo.transpose %1563, dims = [1, 0, 2, 3] : (tensor<1x4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %1565 = stablehlo.reshape %1564 : (tensor<4x1x2x4xf32>) -> tensor<4x8xf32>
    %1566 = stablehlo.convert %1565 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1567 = stablehlo.convert %1566 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1568 = stablehlo.convert %1567 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1569 = stablehlo.convert %arg89 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1570 = stablehlo.dot_general %1568, %1569, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1571 = stablehlo.convert %1570 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1572 = stablehlo.convert %1571 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1573 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1574 = stablehlo.broadcast_in_dim %1573, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1575 = stablehlo.multiply %1572, %1572 : tensor<4x8xf32>
    %1576 = stablehlo.reduce(%1575 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1577 = stablehlo.divide %1576, %1574 : tensor<4xf32>
    %1578 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1579 = stablehlo.add %1577, %1578 : tensor<4xf32>
    %1580 = stablehlo.rsqrt %1579 : tensor<4xf32>
    %1581 = stablehlo.broadcast_in_dim %1580, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1582 = stablehlo.multiply %1572, %1581 : tensor<4x8xf32>
    %1583 = stablehlo.convert %1582 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1584 = stablehlo.convert %1583 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1585 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1586 = stablehlo.multiply %1584, %1585 : tensor<4x8xf32>
    %1587 = stablehlo.convert %1586 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1588 = stablehlo.convert %1587 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1589 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1590 = stablehlo.add %1456, %1588 : tensor<4x8xf32>
    %1591 = stablehlo.convert %1590 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1592 = stablehlo.convert %1591 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1593 = stablehlo.add %1592, %1503 : tensor<4x8xf32>
    %1594 = stablehlo.convert %1593 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1595 = stablehlo.convert %1594 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1596 = stablehlo.multiply %1595, %1589 : tensor<4x8xf32>
    %1597 = stablehlo.convert %1596 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1598 = stablehlo.convert %1597 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1599 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1600 = stablehlo.broadcast_in_dim %1599, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1601 = stablehlo.multiply %1598, %1598 : tensor<4x8xf32>
    %1602 = stablehlo.reduce(%1601 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1603 = stablehlo.divide %1602, %1600 : tensor<4xf32>
    %1604 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1605 = stablehlo.add %1603, %1604 : tensor<4xf32>
    %1606 = stablehlo.rsqrt %1605 : tensor<4xf32>
    %1607 = stablehlo.broadcast_in_dim %1606, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1608 = stablehlo.multiply %1598, %1607 : tensor<4x8xf32>
    %1609 = stablehlo.convert %1608 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1610 = stablehlo.convert %1609 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1611 = stablehlo.broadcast_in_dim %arg86, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1612 = stablehlo.multiply %1610, %1611 : tensor<4x8xf32>
    %1613 = stablehlo.convert %1612 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1614 = stablehlo.convert %1613 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1615 = stablehlo.convert %1614 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1616 = stablehlo.convert %arg91 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1617 = stablehlo.dot_general %1615, %1616, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %1618 = stablehlo.convert %1617 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1619 = stablehlo.convert %1618 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1620 = stablehlo.convert %1614 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1621 = stablehlo.convert %arg92 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1622 = stablehlo.dot_general %1620, %1621, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %1623 = stablehlo.convert %1622 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1624 = stablehlo.convert %1623 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1625 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1626 = stablehlo.broadcast_in_dim %1625, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1627 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1628 = stablehlo.broadcast_in_dim %1627, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1629 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1630 = stablehlo.broadcast_in_dim %1629, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1631 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1632 = stablehlo.broadcast_in_dim %1631, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1633 = stablehlo.multiply %1619, %1619 : tensor<4x12xf32>
    %1634 = stablehlo.multiply %1633, %1619 : tensor<4x12xf32>
    %1635 = stablehlo.multiply %1628, %1634 : tensor<4x12xf32>
    %1636 = stablehlo.add %1619, %1635 : tensor<4x12xf32>
    %1637 = stablehlo.multiply %1626, %1636 : tensor<4x12xf32>
    %1638 = stablehlo.tanh %1637 : tensor<4x12xf32>
    %1639 = stablehlo.multiply %1630, %1619 : tensor<4x12xf32>
    %1640 = stablehlo.add %1632, %1638 : tensor<4x12xf32>
    %1641 = stablehlo.multiply %1639, %1640 : tensor<4x12xf32>
    %1642 = stablehlo.multiply %1641, %1624 : tensor<4x12xf32>
    %1643 = stablehlo.convert %1642 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1644 = stablehlo.convert %1643 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1645 = stablehlo.convert %1644 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1646 = stablehlo.convert %arg93 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %1647 = stablehlo.dot_general %1645, %1646, contracting_dims = [1] x [1] : (tensor<4x12xbf16>, tensor<8x12xbf16>) -> tensor<4x8xf32>
    %1648 = stablehlo.convert %1647 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1649 = stablehlo.convert %1648 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1650 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1651 = stablehlo.broadcast_in_dim %1650, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1652 = stablehlo.multiply %1649, %1649 : tensor<4x8xf32>
    %1653 = stablehlo.reduce(%1652 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1654 = stablehlo.divide %1653, %1651 : tensor<4xf32>
    %1655 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1656 = stablehlo.add %1654, %1655 : tensor<4xf32>
    %1657 = stablehlo.rsqrt %1656 : tensor<4xf32>
    %1658 = stablehlo.broadcast_in_dim %1657, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1659 = stablehlo.multiply %1649, %1658 : tensor<4x8xf32>
    %1660 = stablehlo.convert %1659 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1661 = stablehlo.convert %1660 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1662 = stablehlo.broadcast_in_dim %arg87, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1663 = stablehlo.multiply %1661, %1662 : tensor<4x8xf32>
    %1664 = stablehlo.convert %1663 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1665 = stablehlo.convert %1664 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1666 = stablehlo.add %1598, %1665 : tensor<4x8xf32>
    %1667 = stablehlo.convert %1666 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1668 = stablehlo.convert %1667 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1669 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1670 = stablehlo.broadcast_in_dim %1669, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1671 = stablehlo.multiply %1668, %1668 : tensor<4x8xf32>
    %1672 = stablehlo.reduce(%1671 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1673 = stablehlo.divide %1672, %1670 : tensor<4xf32>
    %1674 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1675 = stablehlo.add %1673, %1674 : tensor<4xf32>
    %1676 = stablehlo.rsqrt %1675 : tensor<4xf32>
    %1677 = stablehlo.broadcast_in_dim %1676, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1678 = stablehlo.multiply %1668, %1677 : tensor<4x8xf32>
    %1679 = stablehlo.convert %1678 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1680 = stablehlo.convert %1679 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1681 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1682 = stablehlo.multiply %1680, %1681 : tensor<4x8xf32>
    %1683 = stablehlo.convert %1682 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1684 = stablehlo.convert %1683 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1685 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1686 = stablehlo.divide %1684, %1685 : tensor<4x8xf32>
    %1687 = stablehlo.convert %1686 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1688 = stablehlo.convert %1687 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1689 = stablehlo.convert %1688 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1690 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1691 = stablehlo.dot_general %1689, %1690, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1692 = stablehlo.convert %1691 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1693 = stablehlo.convert %1692 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1694 = stablehlo.tanh %1693 : tensor<4x2xf32>
    %1695 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1696 = stablehlo.broadcast_in_dim %1695, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1697 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1698 = stablehlo.broadcast_in_dim %1697, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1699 = stablehlo.compare GT, %arg77, %1696, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1700 = stablehlo.select %1699, %1696, %arg77 : tensor<2x2xi1>, tensor<2x2xf32>
    %1701 = stablehlo.compare LT, %1700, %1698, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1702 = stablehlo.select %1701, %1698, %1700 : tensor<2x2xi1>, tensor<2x2xf32>
    %1703 = stablehlo.dot_general %1694, %1702, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
    %1704 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1705 = stablehlo.add %1703, %1704 : tensor<4x2xf32>
    %1706 = stablehlo.subtract %1668, %1456 : tensor<4x8xf32>
    %1707 = stablehlo.convert %1706 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1708 = stablehlo.convert %1707 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1709 = stablehlo.slice %1705 [0:4, 0:1] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %1710 = stablehlo.broadcast_in_dim %1709, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %1711 = stablehlo.multiply %1708, %1710 : tensor<4x8xf32>
    %1712 = stablehlo.convert %1711 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1713 = stablehlo.convert %1712 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1714 = stablehlo.add %1456, %1713 : tensor<4x8xf32>
    %1715 = stablehlo.convert %1714 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1716 = stablehlo.convert %1715 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1717 = stablehlo.slice %1705 [0:4, 1:2] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %1718 = stablehlo.broadcast_in_dim %1717, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %1719 = stablehlo.multiply %1708, %1718 : tensor<4x8xf32>
    %1720 = stablehlo.convert %1719 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1721 = stablehlo.convert %1720 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1722 = stablehlo.add %1458, %1721 : tensor<4x8xf32>
    %1723 = stablehlo.convert %1722 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1724 = stablehlo.convert %1723 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1725 = stablehlo.broadcast_in_dim %arg76, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1726 = stablehlo.multiply %1716, %1725 : tensor<4x8xf32>
    %1727 = stablehlo.convert %1726 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1728 = stablehlo.convert %1727 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1729 = stablehlo.slice %67 [0:4, 3:4, 0:2] : (tensor<4x4x2xf32>) -> tensor<4x1x2xf32>
    %1730 = stablehlo.reshape %1729 : (tensor<4x1x2xf32>) -> tensor<4x2xf32>
    %1731 = stablehlo.convert %1728 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1732 = stablehlo.convert %arg94 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1733 = stablehlo.dot_general %1731, %1732, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1734 = stablehlo.convert %1733 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1735 = stablehlo.convert %1734 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1736 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1737 = stablehlo.broadcast_in_dim %1736, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1738 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1739 = stablehlo.broadcast_in_dim %1738, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1740 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1741 = stablehlo.broadcast_in_dim %1740, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1742 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1743 = stablehlo.broadcast_in_dim %1742, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1744 = stablehlo.multiply %1735, %1735 : tensor<4x2xf32>
    %1745 = stablehlo.multiply %1744, %1735 : tensor<4x2xf32>
    %1746 = stablehlo.multiply %1739, %1745 : tensor<4x2xf32>
    %1747 = stablehlo.add %1735, %1746 : tensor<4x2xf32>
    %1748 = stablehlo.multiply %1737, %1747 : tensor<4x2xf32>
    %1749 = stablehlo.tanh %1748 : tensor<4x2xf32>
    %1750 = stablehlo.multiply %1741, %1735 : tensor<4x2xf32>
    %1751 = stablehlo.add %1743, %1749 : tensor<4x2xf32>
    %1752 = stablehlo.multiply %1750, %1751 : tensor<4x2xf32>
    %1753 = stablehlo.multiply %1752, %1730 : tensor<4x2xf32>
    %1754 = stablehlo.convert %1753 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1755 = stablehlo.convert %1754 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1756 = stablehlo.convert %1755 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1757 = stablehlo.convert %arg95 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1758 = stablehlo.dot_general %1756, %1757, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %1759 = stablehlo.convert %1758 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1760 = stablehlo.convert %1759 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1761 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1762 = stablehlo.broadcast_in_dim %1761, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1763 = stablehlo.multiply %1760, %1760 : tensor<4x8xf32>
    %1764 = stablehlo.reduce(%1763 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1765 = stablehlo.divide %1764, %1762 : tensor<4xf32>
    %1766 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1767 = stablehlo.add %1765, %1766 : tensor<4xf32>
    %1768 = stablehlo.rsqrt %1767 : tensor<4xf32>
    %1769 = stablehlo.broadcast_in_dim %1768, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1770 = stablehlo.multiply %1760, %1769 : tensor<4x8xf32>
    %1771 = stablehlo.convert %1770 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1772 = stablehlo.convert %1771 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1773 = stablehlo.broadcast_in_dim %arg96, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1774 = stablehlo.multiply %1772, %1773 : tensor<4x8xf32>
    %1775 = stablehlo.convert %1774 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1776 = stablehlo.convert %1775 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1777 = stablehlo.add %1724, %1776 : tensor<4x8xf32>
    %1778 = stablehlo.convert %1777 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1779 = stablehlo.convert %1778 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1780 = stablehlo.multiply %1716, %1716 : tensor<4x8xf32>
    %1781 = stablehlo.convert %1780 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1782 = stablehlo.convert %1781 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1783 = stablehlo.reduce(%1782 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1784 = stablehlo.convert %1783 : (tensor<4xf32>) -> tensor<4xbf16>
    %1785 = stablehlo.convert %1784 : (tensor<4xbf16>) -> tensor<4xf32>
    %1786 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1787 = stablehlo.divide %1785, %1786 : tensor<4xf32>
    %1788 = stablehlo.convert %1787 : (tensor<4xf32>) -> tensor<4xbf16>
    %1789 = stablehlo.convert %1788 : (tensor<4xbf16>) -> tensor<4xf32>
    %1790 = stablehlo.sqrt %1789 : tensor<4xf32>
    %1791 = stablehlo.convert %1790 : (tensor<4xf32>) -> tensor<4xbf16>
    %1792 = stablehlo.convert %1791 : (tensor<4xbf16>) -> tensor<4xf32>
    %1793 = stablehlo.convert %1779 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1794 = stablehlo.convert %arg6 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1795 = stablehlo.dot_general %1793, %1794, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1796 = stablehlo.convert %1795 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1797 = stablehlo.convert %1796 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1798 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1799 = stablehlo.broadcast_in_dim %1798, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1800 = stablehlo.multiply %1797, %1797 : tensor<4x8xf32>
    %1801 = stablehlo.convert %1800 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1802 = stablehlo.convert %1801 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1803 = stablehlo.reduce(%1802 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1804 = stablehlo.convert %1803 : (tensor<4xf32>) -> tensor<4xbf16>
    %1805 = stablehlo.convert %1804 : (tensor<4xbf16>) -> tensor<4xf32>
    %1806 = stablehlo.divide %1805, %1799 : tensor<4xf32>
    %1807 = stablehlo.convert %1806 : (tensor<4xf32>) -> tensor<4xbf16>
    %1808 = stablehlo.convert %1807 : (tensor<4xbf16>) -> tensor<4xf32>
    %1809 = stablehlo.sqrt %1808 : tensor<4xf32>
    %1810 = stablehlo.convert %1809 : (tensor<4xf32>) -> tensor<4xbf16>
    %1811 = stablehlo.convert %1810 : (tensor<4xbf16>) -> tensor<4xf32>
    %1812 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1813 = stablehlo.compare GT, %1811, %1812, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
    %1814 = stablehlo.select %1813, %1811, %1812 : tensor<4xi1>, tensor<4xf32>
    %1815 = stablehlo.convert %1814 : (tensor<4xf32>) -> tensor<4xbf16>
    %1816 = stablehlo.convert %1815 : (tensor<4xbf16>) -> tensor<4xf32>
    %1817 = stablehlo.divide %1792, %1816 : tensor<4xf32>
    %1818 = stablehlo.convert %1817 : (tensor<4xf32>) -> tensor<4xbf16>
    %1819 = stablehlo.convert %1818 : (tensor<4xbf16>) -> tensor<4xf32>
    %1820 = stablehlo.broadcast_in_dim %1819, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1821 = stablehlo.multiply %1797, %1820 : tensor<4x8xf32>
    %1822 = stablehlo.convert %1821 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1823 = stablehlo.convert %1822 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1824 = stablehlo.reshape %1716 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1825 = stablehlo.reshape %1823 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1826 = stablehlo.concatenate %1824, %1825, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %1827 = stablehlo.reduce(%1826 init: %1) applies stablehlo.add across dimensions = [0] : (tensor<2x4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
    %1828 = stablehlo.convert %1827 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1829 = stablehlo.convert %1828 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1830 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1831 = stablehlo.broadcast_in_dim %1830, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1832 = stablehlo.multiply %1829, %1831 : tensor<4x8xf32>
    %1833 = stablehlo.convert %1832 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1834 = stablehlo.convert %1833 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1835 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1836 = stablehlo.broadcast_in_dim %1835, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1837 = stablehlo.multiply %1834, %1834 : tensor<4x8xf32>
    %1838 = stablehlo.reduce(%1837 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1839 = stablehlo.divide %1838, %1836 : tensor<4xf32>
    %1840 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1841 = stablehlo.add %1839, %1840 : tensor<4xf32>
    %1842 = stablehlo.rsqrt %1841 : tensor<4xf32>
    %1843 = stablehlo.broadcast_in_dim %1842, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1844 = stablehlo.multiply %1834, %1843 : tensor<4x8xf32>
    %1845 = stablehlo.convert %1844 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1846 = stablehlo.convert %1845 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1847 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1848 = stablehlo.multiply %1846, %1847 : tensor<4x8xf32>
    %1849 = stablehlo.convert %1848 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1850 = stablehlo.convert %1849 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1851 = stablehlo.constant dense<1> : tensor<i32>
    %1852 = stablehlo.subtract %arg99, %1851 : tensor<i32>
    %1853 = stablehlo.constant dense<0> : tensor<i32>
    %1854 = stablehlo.dynamic_slice %1850, %1852, %1853, sizes = [1, 8] : (tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1855 = stablehlo.reshape %1854 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1856 = stablehlo.convert %1855 : (tensor<8xf32>) -> tensor<8xbf16>
    %1857 = stablehlo.convert %arg0 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1858 = stablehlo.dot_general %1856, %1857, contracting_dims = [0] x [1] : (tensor<8xbf16>, tensor<12x8xbf16>) -> tensor<12xf32>
    %1859 = stablehlo.convert %1858 : (tensor<12xf32>) -> tensor<12xbf16>
    %1860 = stablehlo.convert %1859 : (tensor<12xbf16>) -> tensor<12xf32>
    %1861 = stablehlo.constant dense<0x41F00000> : tensor<f32>
    %1862 = stablehlo.broadcast_in_dim %1861, dims = [] : (tensor<f32>) -> tensor<12xf32>
    %1863 = stablehlo.divide %1860, %1862 : tensor<12xf32>
    %1864 = stablehlo.convert %1863 : (tensor<12xf32>) -> tensor<12xbf16>
    %1865 = stablehlo.convert %1864 : (tensor<12xbf16>) -> tensor<12xf32>
    %1866 = stablehlo.tanh %1865 : tensor<12xf32>
    %1867 = stablehlo.convert %1866 : (tensor<12xf32>) -> tensor<12xbf16>
    %1868 = stablehlo.convert %1867 : (tensor<12xbf16>) -> tensor<12xf32>
    %1869 = stablehlo.multiply %1868, %1862 : tensor<12xf32>
    %1870 = stablehlo.convert %1869 : (tensor<12xf32>) -> tensor<12xbf16>
    %1871 = stablehlo.convert %1870 : (tensor<12xbf16>) -> tensor<12xf32>
    %1872 = stablehlo.constant dense<0> : tensor<i32>
    %1873 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1874 = stablehlo.iota dim = 0 : tensor<12xi32>
    %1875:2 = stablehlo.reduce(%1871 init: %1873), (%1874 init: %1872) across dimensions = [0] : (tensor<12xf32>, tensor<12xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %1876 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1877 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1878 = stablehlo.or %1876, %1877 : tensor<i1>
      %1879 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1880 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %1881 = stablehlo.and %1879, %1880 : tensor<i1>
      %1882 = stablehlo.or %1878, %1881 : tensor<i1>
      %1883 = stablehlo.select %1878, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %1884 = stablehlo.select %1882, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %1883, %1884 : tensor<f32>, tensor<i32>
    }
    return %1875#1, %799, %801 : tensor<i32>, tensor<2x4x1x4xf32>, tensor<2x4x1x4xf32>
  }
}
