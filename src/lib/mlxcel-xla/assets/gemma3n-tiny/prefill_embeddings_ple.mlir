module @prefill_embeddings_ple {
  func.func public @main(%arg0: tensor<12x8xf32> loc("model.language_model.embed_tokens.weight"), %arg1: tensor<10x8xf32> loc("model.language_model.embed_tokens_per_layer.weight"), %arg2: tensor<8x8xf32> loc("model.language_model.per_layer_model_projection.weight"), %arg3: tensor<2xf32> loc("model.language_model.per_layer_projection_norm.weight"), %arg4: tensor<8xf32> loc("model.language_model.norm.weight"), %arg5: tensor<8x8xf32> loc("model.language_model.altup_projections.0.weight"), %arg6: tensor<8x8xf32> loc("model.language_model.altup_unembed_projections.0.weight"), %arg7: tensor<8xf32> loc("model.language_model.layers.0.altup.correct_output_scale"), %arg8: tensor<2x2xf32> loc("model.language_model.layers.0.altup.correction_coefs.weight"), %arg9: tensor<2x8xf32> loc("model.language_model.layers.0.altup.modality_router.weight"), %arg10: tensor<8xf32> loc("model.language_model.layers.0.altup.router_norm.weight"), %arg11: tensor<4x2xf32> loc("model.language_model.layers.0.altup.prediction_coefs.weight"), %arg12: tensor<2x8xf32> loc("model.language_model.layers.0.laurel.linear_left.weight"), %arg13: tensor<8x2xf32> loc("model.language_model.layers.0.laurel.linear_right.weight"), %arg14: tensor<8xf32> loc("model.language_model.layers.0.laurel.post_laurel_norm.weight"), %arg15: tensor<8xf32> loc("model.language_model.layers.0.input_layernorm.weight"), %arg16: tensor<8xf32> loc("model.language_model.layers.0.post_attention_layernorm.weight"), %arg17: tensor<8xf32> loc("model.language_model.layers.0.pre_feedforward_layernorm.weight"), %arg18: tensor<8xf32> loc("model.language_model.layers.0.post_feedforward_layernorm.weight"), %arg19: tensor<8x8xf32> loc("model.language_model.layers.0.self_attn.q_proj.weight"), %arg20: tensor<4x8xf32> loc("model.language_model.layers.0.self_attn.k_proj.weight"), %arg21: tensor<4x8xf32> loc("model.language_model.layers.0.self_attn.v_proj.weight"), %arg22: tensor<8x8xf32> loc("model.language_model.layers.0.self_attn.o_proj.weight"), %arg23: tensor<4xf32> loc("model.language_model.layers.0.self_attn.q_norm.weight"), %arg24: tensor<4xf32> loc("model.language_model.layers.0.self_attn.k_norm.weight"), %arg25: tensor<12x8xf32> loc("model.language_model.layers.0.mlp.gate_proj.weight"), %arg26: tensor<12x8xf32> loc("model.language_model.layers.0.mlp.up_proj.weight"), %arg27: tensor<8x12xf32> loc("model.language_model.layers.0.mlp.down_proj.weight"), %arg28: tensor<2x8xf32> loc("model.language_model.layers.0.per_layer_input_gate.weight"), %arg29: tensor<8x2xf32> loc("model.language_model.layers.0.per_layer_projection.weight"), %arg30: tensor<8xf32> loc("model.language_model.layers.0.post_per_layer_input_norm.weight"), %arg31: tensor<8xf32> loc("model.language_model.layers.1.altup.correct_output_scale"), %arg32: tensor<2x2xf32> loc("model.language_model.layers.1.altup.correction_coefs.weight"), %arg33: tensor<2x8xf32> loc("model.language_model.layers.1.altup.modality_router.weight"), %arg34: tensor<8xf32> loc("model.language_model.layers.1.altup.router_norm.weight"), %arg35: tensor<4x2xf32> loc("model.language_model.layers.1.altup.prediction_coefs.weight"), %arg36: tensor<2x8xf32> loc("model.language_model.layers.1.laurel.linear_left.weight"), %arg37: tensor<8x2xf32> loc("model.language_model.layers.1.laurel.linear_right.weight"), %arg38: tensor<8xf32> loc("model.language_model.layers.1.laurel.post_laurel_norm.weight"), %arg39: tensor<8xf32> loc("model.language_model.layers.1.input_layernorm.weight"), %arg40: tensor<8xf32> loc("model.language_model.layers.1.post_attention_layernorm.weight"), %arg41: tensor<8xf32> loc("model.language_model.layers.1.pre_feedforward_layernorm.weight"), %arg42: tensor<8xf32> loc("model.language_model.layers.1.post_feedforward_layernorm.weight"), %arg43: tensor<8x8xf32> loc("model.language_model.layers.1.self_attn.q_proj.weight"), %arg44: tensor<4x8xf32> loc("model.language_model.layers.1.self_attn.k_proj.weight"), %arg45: tensor<4x8xf32> loc("model.language_model.layers.1.self_attn.v_proj.weight"), %arg46: tensor<8x8xf32> loc("model.language_model.layers.1.self_attn.o_proj.weight"), %arg47: tensor<4xf32> loc("model.language_model.layers.1.self_attn.q_norm.weight"), %arg48: tensor<4xf32> loc("model.language_model.layers.1.self_attn.k_norm.weight"), %arg49: tensor<12x8xf32> loc("model.language_model.layers.1.mlp.gate_proj.weight"), %arg50: tensor<12x8xf32> loc("model.language_model.layers.1.mlp.up_proj.weight"), %arg51: tensor<8x12xf32> loc("model.language_model.layers.1.mlp.down_proj.weight"), %arg52: tensor<2x8xf32> loc("model.language_model.layers.1.per_layer_input_gate.weight"), %arg53: tensor<8x2xf32> loc("model.language_model.layers.1.per_layer_projection.weight"), %arg54: tensor<8xf32> loc("model.language_model.layers.1.post_per_layer_input_norm.weight"), %arg55: tensor<8xf32> loc("model.language_model.layers.2.altup.correct_output_scale"), %arg56: tensor<2x2xf32> loc("model.language_model.layers.2.altup.correction_coefs.weight"), %arg57: tensor<2x8xf32> loc("model.language_model.layers.2.altup.modality_router.weight"), %arg58: tensor<8xf32> loc("model.language_model.layers.2.altup.router_norm.weight"), %arg59: tensor<4x2xf32> loc("model.language_model.layers.2.altup.prediction_coefs.weight"), %arg60: tensor<2x8xf32> loc("model.language_model.layers.2.laurel.linear_left.weight"), %arg61: tensor<8x2xf32> loc("model.language_model.layers.2.laurel.linear_right.weight"), %arg62: tensor<8xf32> loc("model.language_model.layers.2.laurel.post_laurel_norm.weight"), %arg63: tensor<8xf32> loc("model.language_model.layers.2.input_layernorm.weight"), %arg64: tensor<8xf32> loc("model.language_model.layers.2.post_attention_layernorm.weight"), %arg65: tensor<8xf32> loc("model.language_model.layers.2.pre_feedforward_layernorm.weight"), %arg66: tensor<8xf32> loc("model.language_model.layers.2.post_feedforward_layernorm.weight"), %arg67: tensor<8x8xf32> loc("model.language_model.layers.2.self_attn.q_proj.weight"), %arg68: tensor<8x8xf32> loc("model.language_model.layers.2.self_attn.o_proj.weight"), %arg69: tensor<4xf32> loc("model.language_model.layers.2.self_attn.q_norm.weight"), %arg70: tensor<12x8xf32> loc("model.language_model.layers.2.mlp.gate_proj.weight"), %arg71: tensor<12x8xf32> loc("model.language_model.layers.2.mlp.up_proj.weight"), %arg72: tensor<8x12xf32> loc("model.language_model.layers.2.mlp.down_proj.weight"), %arg73: tensor<2x8xf32> loc("model.language_model.layers.2.per_layer_input_gate.weight"), %arg74: tensor<8x2xf32> loc("model.language_model.layers.2.per_layer_projection.weight"), %arg75: tensor<8xf32> loc("model.language_model.layers.2.post_per_layer_input_norm.weight"), %arg76: tensor<8xf32> loc("model.language_model.layers.3.altup.correct_output_scale"), %arg77: tensor<2x2xf32> loc("model.language_model.layers.3.altup.correction_coefs.weight"), %arg78: tensor<2x8xf32> loc("model.language_model.layers.3.altup.modality_router.weight"), %arg79: tensor<8xf32> loc("model.language_model.layers.3.altup.router_norm.weight"), %arg80: tensor<4x2xf32> loc("model.language_model.layers.3.altup.prediction_coefs.weight"), %arg81: tensor<2x8xf32> loc("model.language_model.layers.3.laurel.linear_left.weight"), %arg82: tensor<8x2xf32> loc("model.language_model.layers.3.laurel.linear_right.weight"), %arg83: tensor<8xf32> loc("model.language_model.layers.3.laurel.post_laurel_norm.weight"), %arg84: tensor<8xf32> loc("model.language_model.layers.3.input_layernorm.weight"), %arg85: tensor<8xf32> loc("model.language_model.layers.3.post_attention_layernorm.weight"), %arg86: tensor<8xf32> loc("model.language_model.layers.3.pre_feedforward_layernorm.weight"), %arg87: tensor<8xf32> loc("model.language_model.layers.3.post_feedforward_layernorm.weight"), %arg88: tensor<8x8xf32> loc("model.language_model.layers.3.self_attn.q_proj.weight"), %arg89: tensor<8x8xf32> loc("model.language_model.layers.3.self_attn.o_proj.weight"), %arg90: tensor<4xf32> loc("model.language_model.layers.3.self_attn.q_norm.weight"), %arg91: tensor<12x8xf32> loc("model.language_model.layers.3.mlp.gate_proj.weight"), %arg92: tensor<12x8xf32> loc("model.language_model.layers.3.mlp.up_proj.weight"), %arg93: tensor<8x12xf32> loc("model.language_model.layers.3.mlp.down_proj.weight"), %arg94: tensor<2x8xf32> loc("model.language_model.layers.3.per_layer_input_gate.weight"), %arg95: tensor<8x2xf32> loc("model.language_model.layers.3.per_layer_projection.weight"), %arg96: tensor<8xf32> loc("model.language_model.layers.3.post_per_layer_input_norm.weight"), %arg97: tensor<4x8xf32> loc("embeddings"), %arg98: tensor<4x4x2xf32> loc("dense_ple"), %arg99: tensor<4xi32> loc("positions"), %arg100: tensor<i32> loc("real_len"), %arg101: tensor<4x4xf32> loc("attention_bias")) -> (tensor<i32>, tensor<2x4x1x4xf32>, tensor<2x4x1x4xf32>) {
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
    %11 = stablehlo.convert %arg97 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %12 = stablehlo.convert %11 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %13 = stablehlo.convert %arg98 : (tensor<4x4x2xf32>) -> tensor<4x4x2xbf16>
    %14 = stablehlo.convert %13 : (tensor<4x4x2xbf16>) -> tensor<4x4x2xf32>
    %15 = stablehlo.multiply %12, %12 : tensor<4x8xf32>
    %16 = stablehlo.convert %15 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %17 = stablehlo.convert %16 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %18 = stablehlo.reduce(%17 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %19 = stablehlo.convert %18 : (tensor<4xf32>) -> tensor<4xbf16>
    %20 = stablehlo.convert %19 : (tensor<4xbf16>) -> tensor<4xf32>
    %21 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %22 = stablehlo.divide %20, %21 : tensor<4xf32>
    %23 = stablehlo.convert %22 : (tensor<4xf32>) -> tensor<4xbf16>
    %24 = stablehlo.convert %23 : (tensor<4xbf16>) -> tensor<4xf32>
    %25 = stablehlo.sqrt %24 : tensor<4xf32>
    %26 = stablehlo.convert %25 : (tensor<4xf32>) -> tensor<4xbf16>
    %27 = stablehlo.convert %26 : (tensor<4xbf16>) -> tensor<4xf32>
    %28 = stablehlo.convert %12 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %29 = stablehlo.convert %arg5 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %30 = stablehlo.dot_general %28, %29, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %31 = stablehlo.convert %30 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %32 = stablehlo.convert %31 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %33 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %34 = stablehlo.broadcast_in_dim %33, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %35 = stablehlo.multiply %32, %32 : tensor<4x8xf32>
    %36 = stablehlo.convert %35 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %37 = stablehlo.convert %36 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %38 = stablehlo.reduce(%37 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %39 = stablehlo.convert %38 : (tensor<4xf32>) -> tensor<4xbf16>
    %40 = stablehlo.convert %39 : (tensor<4xbf16>) -> tensor<4xf32>
    %41 = stablehlo.divide %40, %34 : tensor<4xf32>
    %42 = stablehlo.convert %41 : (tensor<4xf32>) -> tensor<4xbf16>
    %43 = stablehlo.convert %42 : (tensor<4xbf16>) -> tensor<4xf32>
    %44 = stablehlo.sqrt %43 : tensor<4xf32>
    %45 = stablehlo.convert %44 : (tensor<4xf32>) -> tensor<4xbf16>
    %46 = stablehlo.convert %45 : (tensor<4xbf16>) -> tensor<4xf32>
    %47 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %48 = stablehlo.compare GT, %46, %47, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
    %49 = stablehlo.select %48, %46, %47 : tensor<4xi1>, tensor<4xf32>
    %50 = stablehlo.convert %49 : (tensor<4xf32>) -> tensor<4xbf16>
    %51 = stablehlo.convert %50 : (tensor<4xbf16>) -> tensor<4xf32>
    %52 = stablehlo.divide %27, %51 : tensor<4xf32>
    %53 = stablehlo.convert %52 : (tensor<4xf32>) -> tensor<4xbf16>
    %54 = stablehlo.convert %53 : (tensor<4xbf16>) -> tensor<4xf32>
    %55 = stablehlo.broadcast_in_dim %54, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %56 = stablehlo.multiply %32, %55 : tensor<4x8xf32>
    %57 = stablehlo.convert %56 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %58 = stablehlo.convert %57 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %59 = stablehlo.iota dim = 0 : tensor<4xi32>
    %60 = stablehlo.broadcast_in_dim %59, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %61 = stablehlo.iota dim = 0 : tensor<4xi32>
    %62 = stablehlo.broadcast_in_dim %61, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %63 = stablehlo.subtract %60, %62 : tensor<4x4xi32>
    %64 = stablehlo.constant dense<2> : tensor<i32>
    %65 = stablehlo.broadcast_in_dim %64, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %66 = stablehlo.compare LT, %63, %65, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %67 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %68 = stablehlo.select %66, %arg101, %67 : tensor<4x4xi1>, tensor<4x4xf32>
    %69 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x4x1x4xf32>
    %70 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2x4x1x4xf32>
    %71 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %72 = stablehlo.broadcast_in_dim %71, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %73 = stablehlo.multiply %12, %12 : tensor<4x8xf32>
    %74 = stablehlo.reduce(%73 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %75 = stablehlo.divide %74, %72 : tensor<4xf32>
    %76 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %77 = stablehlo.add %75, %76 : tensor<4xf32>
    %78 = stablehlo.rsqrt %77 : tensor<4xf32>
    %79 = stablehlo.broadcast_in_dim %78, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %80 = stablehlo.multiply %12, %79 : tensor<4x8xf32>
    %81 = stablehlo.convert %80 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %82 = stablehlo.convert %81 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %83 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %84 = stablehlo.multiply %82, %83 : tensor<4x8xf32>
    %85 = stablehlo.convert %84 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %86 = stablehlo.convert %85 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %87 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %88 = stablehlo.divide %86, %87 : tensor<4x8xf32>
    %89 = stablehlo.convert %88 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %90 = stablehlo.convert %89 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %91 = stablehlo.convert %90 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %92 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %93 = stablehlo.dot_general %91, %92, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %94 = stablehlo.convert %93 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %95 = stablehlo.convert %94 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %96 = stablehlo.tanh %95 : tensor<4x2xf32>
    %97 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %98 = stablehlo.broadcast_in_dim %97, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %99 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %100 = stablehlo.broadcast_in_dim %99, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %101 = stablehlo.compare GT, %arg11, %98, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %102 = stablehlo.select %101, %98, %arg11 : tensor<4x2xi1>, tensor<4x2xf32>
    %103 = stablehlo.compare LT, %102, %100, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %104 = stablehlo.select %103, %100, %102 : tensor<4x2xi1>, tensor<4x2xf32>
    %105 = stablehlo.dot_general %96, %104, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
    %106 = stablehlo.reshape %105 : (tensor<4x4xf32>) -> tensor<4x2x2xf32>
    %107 = stablehlo.transpose %106, dims = [0, 2, 1] : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
    %108 = stablehlo.reshape %12 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %109 = stablehlo.reshape %58 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %110 = stablehlo.concatenate %108, %109, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %111 = stablehlo.transpose %110, dims = [1, 2, 0] : (tensor<2x4x8xf32>) -> tensor<4x8x2xf32>
    %112 = stablehlo.dot_general %111, %107, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<4x8x2xf32>, tensor<4x2x2xf32>) -> tensor<4x8x2xf32>
    %113 = stablehlo.transpose %112, dims = [2, 0, 1] : (tensor<4x8x2xf32>) -> tensor<2x4x8xf32>
    %114 = stablehlo.add %110, %113 : tensor<2x4x8xf32>
    %115 = stablehlo.convert %114 : (tensor<2x4x8xf32>) -> tensor<2x4x8xbf16>
    %116 = stablehlo.convert %115 : (tensor<2x4x8xbf16>) -> tensor<2x4x8xf32>
    %117 = stablehlo.slice %116 [0:1, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %118 = stablehlo.reshape %117 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %119 = stablehlo.slice %116 [1:2, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %120 = stablehlo.reshape %119 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %121 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %122 = stablehlo.broadcast_in_dim %121, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %123 = stablehlo.multiply %118, %118 : tensor<4x8xf32>
    %124 = stablehlo.reduce(%123 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %125 = stablehlo.divide %124, %122 : tensor<4xf32>
    %126 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %127 = stablehlo.add %125, %126 : tensor<4xf32>
    %128 = stablehlo.rsqrt %127 : tensor<4xf32>
    %129 = stablehlo.broadcast_in_dim %128, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %130 = stablehlo.multiply %118, %129 : tensor<4x8xf32>
    %131 = stablehlo.convert %130 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %132 = stablehlo.convert %131 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %133 = stablehlo.broadcast_in_dim %arg15, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %134 = stablehlo.multiply %132, %133 : tensor<4x8xf32>
    %135 = stablehlo.convert %134 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %136 = stablehlo.convert %135 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %137 = stablehlo.convert %136 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %138 = stablehlo.convert %arg12 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %139 = stablehlo.dot_general %137, %138, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %140 = stablehlo.convert %139 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %141 = stablehlo.convert %140 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %142 = stablehlo.convert %141 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %143 = stablehlo.convert %arg13 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %144 = stablehlo.dot_general %142, %143, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %145 = stablehlo.convert %144 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %146 = stablehlo.convert %145 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %147 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %148 = stablehlo.broadcast_in_dim %147, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %149 = stablehlo.multiply %146, %146 : tensor<4x8xf32>
    %150 = stablehlo.reduce(%149 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %151 = stablehlo.divide %150, %148 : tensor<4xf32>
    %152 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %153 = stablehlo.add %151, %152 : tensor<4xf32>
    %154 = stablehlo.rsqrt %153 : tensor<4xf32>
    %155 = stablehlo.broadcast_in_dim %154, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %156 = stablehlo.multiply %146, %155 : tensor<4x8xf32>
    %157 = stablehlo.convert %156 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %158 = stablehlo.convert %157 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %159 = stablehlo.broadcast_in_dim %arg14, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %160 = stablehlo.multiply %158, %159 : tensor<4x8xf32>
    %161 = stablehlo.convert %160 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %162 = stablehlo.convert %161 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %163 = stablehlo.add %136, %162 : tensor<4x8xf32>
    %164 = stablehlo.convert %163 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %165 = stablehlo.convert %164 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %166 = stablehlo.convert %136 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %167 = stablehlo.convert %arg19 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %168 = stablehlo.dot_general %166, %167, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %169 = stablehlo.convert %168 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %170 = stablehlo.convert %169 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %171 = stablehlo.reshape %170 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %172 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %173 = stablehlo.broadcast_in_dim %172, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %174 = stablehlo.multiply %171, %171 : tensor<4x2x4xf32>
    %175 = stablehlo.reduce(%174 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %176 = stablehlo.divide %175, %173 : tensor<4x2xf32>
    %177 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %178 = stablehlo.add %176, %177 : tensor<4x2xf32>
    %179 = stablehlo.rsqrt %178 : tensor<4x2xf32>
    %180 = stablehlo.broadcast_in_dim %179, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %181 = stablehlo.multiply %171, %180 : tensor<4x2x4xf32>
    %182 = stablehlo.convert %181 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %183 = stablehlo.convert %182 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %184 = stablehlo.broadcast_in_dim %arg23, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %185 = stablehlo.multiply %183, %184 : tensor<4x2x4xf32>
    %186 = stablehlo.convert %185 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %187 = stablehlo.convert %186 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %188 = stablehlo.reshape %arg99 : (tensor<4xi32>) -> tensor<4x1xi32>
    %189 = "stablehlo.gather"(%9, %188) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %190 = "stablehlo.gather"(%10, %188) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %191 = stablehlo.broadcast_in_dim %189, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %192 = stablehlo.broadcast_in_dim %190, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %193 = stablehlo.slice %187 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %194 = stablehlo.slice %187 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %195 = stablehlo.negate %194 : tensor<4x2x2xf32>
    %196 = stablehlo.concatenate %195, %193, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %197 = stablehlo.multiply %187, %191 : tensor<4x2x4xf32>
    %198 = stablehlo.multiply %196, %192 : tensor<4x2x4xf32>
    %199 = stablehlo.add %197, %198 : tensor<4x2x4xf32>
    %200 = stablehlo.convert %199 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %201 = stablehlo.convert %200 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %202 = stablehlo.convert %136 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %203 = stablehlo.convert %arg20 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %204 = stablehlo.dot_general %202, %203, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x4xf32>
    %205 = stablehlo.convert %204 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %206 = stablehlo.convert %205 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %207 = stablehlo.reshape %206 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %208 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %209 = stablehlo.broadcast_in_dim %208, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %210 = stablehlo.multiply %207, %207 : tensor<4x1x4xf32>
    %211 = stablehlo.reduce(%210 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x1x4xf32>, tensor<f32>) -> tensor<4x1xf32>
    %212 = stablehlo.divide %211, %209 : tensor<4x1xf32>
    %213 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %214 = stablehlo.add %212, %213 : tensor<4x1xf32>
    %215 = stablehlo.rsqrt %214 : tensor<4x1xf32>
    %216 = stablehlo.broadcast_in_dim %215, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x1x4xf32>
    %217 = stablehlo.multiply %207, %216 : tensor<4x1x4xf32>
    %218 = stablehlo.convert %217 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %219 = stablehlo.convert %218 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %220 = stablehlo.broadcast_in_dim %arg24, dims = [2] : (tensor<4xf32>) -> tensor<4x1x4xf32>
    %221 = stablehlo.multiply %219, %220 : tensor<4x1x4xf32>
    %222 = stablehlo.convert %221 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %223 = stablehlo.convert %222 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %224 = stablehlo.reshape %arg99 : (tensor<4xi32>) -> tensor<4x1xi32>
    %225 = "stablehlo.gather"(%9, %224) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %226 = "stablehlo.gather"(%10, %224) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %227 = stablehlo.broadcast_in_dim %225, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %228 = stablehlo.broadcast_in_dim %226, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %229 = stablehlo.slice %223 [0:4, 0:1, 0:2] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %230 = stablehlo.slice %223 [0:4, 0:1, 2:4] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %231 = stablehlo.negate %230 : tensor<4x1x2xf32>
    %232 = stablehlo.concatenate %231, %229, dim = 2 : (tensor<4x1x2xf32>, tensor<4x1x2xf32>) -> tensor<4x1x4xf32>
    %233 = stablehlo.multiply %223, %227 : tensor<4x1x4xf32>
    %234 = stablehlo.multiply %232, %228 : tensor<4x1x4xf32>
    %235 = stablehlo.add %233, %234 : tensor<4x1x4xf32>
    %236 = stablehlo.convert %235 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %237 = stablehlo.convert %236 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %238 = stablehlo.convert %136 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %239 = stablehlo.convert %arg21 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %240 = stablehlo.dot_general %238, %239, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x4xf32>
    %241 = stablehlo.convert %240 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %242 = stablehlo.convert %241 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %243 = stablehlo.reshape %242 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %244 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %245 = stablehlo.broadcast_in_dim %244, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %246 = stablehlo.multiply %243, %243 : tensor<4x1x4xf32>
    %247 = stablehlo.reduce(%246 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x1x4xf32>, tensor<f32>) -> tensor<4x1xf32>
    %248 = stablehlo.divide %247, %245 : tensor<4x1xf32>
    %249 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %250 = stablehlo.add %248, %249 : tensor<4x1xf32>
    %251 = stablehlo.rsqrt %250 : tensor<4x1xf32>
    %252 = stablehlo.broadcast_in_dim %251, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x1x4xf32>
    %253 = stablehlo.multiply %243, %252 : tensor<4x1x4xf32>
    %254 = stablehlo.convert %253 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %255 = stablehlo.convert %254 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %256 = stablehlo.constant dense<0> : tensor<i32>
    %257 = stablehlo.constant dense<0> : tensor<i32>
    %258 = stablehlo.reshape %237 : (tensor<4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %259 = stablehlo.dynamic_update_slice %69, %258, %256, %257, %257, %257 : (tensor<2x4x1x4xf32>, tensor<1x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %260 = stablehlo.reshape %255 : (tensor<4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %261 = stablehlo.dynamic_update_slice %70, %260, %256, %257, %257, %257 : (tensor<2x4x1x4xf32>, tensor<1x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %262 = stablehlo.reshape %201 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %263 = stablehlo.dot_general %262, %237, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<4x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %264 = stablehlo.convert %263 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %265 = stablehlo.convert %264 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %266 = stablehlo.convert %68 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %267 = stablehlo.convert %266 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %268 = stablehlo.broadcast_in_dim %267, dims = [1, 3] : (tensor<4x4xf32>) -> tensor<1x4x2x4xf32>
    %269 = stablehlo.add %265, %268 : tensor<1x4x2x4xf32>
    %270 = stablehlo.convert %269 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %271 = stablehlo.convert %270 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %272 = stablehlo.reduce(%271 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %273 = stablehlo.broadcast_in_dim %272, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %274 = stablehlo.subtract %271, %273 : tensor<1x4x2x4xf32>
    %275 = stablehlo.exponential %274 : tensor<1x4x2x4xf32>
    %276 = stablehlo.reduce(%275 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %277 = stablehlo.broadcast_in_dim %276, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %278 = stablehlo.divide %275, %277 : tensor<1x4x2x4xf32>
    %279 = stablehlo.convert %278 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %280 = stablehlo.convert %279 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %281 = stablehlo.dot_general %280, %255, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x4x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %282 = stablehlo.transpose %281, dims = [1, 0, 2, 3] : (tensor<1x4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %283 = stablehlo.reshape %282 : (tensor<4x1x2x4xf32>) -> tensor<4x8xf32>
    %284 = stablehlo.convert %283 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %285 = stablehlo.convert %284 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %286 = stablehlo.convert %285 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %287 = stablehlo.convert %arg22 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %288 = stablehlo.dot_general %286, %287, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %289 = stablehlo.convert %288 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %290 = stablehlo.convert %289 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %291 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %292 = stablehlo.broadcast_in_dim %291, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %293 = stablehlo.multiply %290, %290 : tensor<4x8xf32>
    %294 = stablehlo.reduce(%293 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %295 = stablehlo.divide %294, %292 : tensor<4xf32>
    %296 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %297 = stablehlo.add %295, %296 : tensor<4xf32>
    %298 = stablehlo.rsqrt %297 : tensor<4xf32>
    %299 = stablehlo.broadcast_in_dim %298, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %300 = stablehlo.multiply %290, %299 : tensor<4x8xf32>
    %301 = stablehlo.convert %300 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %302 = stablehlo.convert %301 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %303 = stablehlo.broadcast_in_dim %arg16, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %304 = stablehlo.multiply %302, %303 : tensor<4x8xf32>
    %305 = stablehlo.convert %304 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %306 = stablehlo.convert %305 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %307 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %308 = stablehlo.add %118, %306 : tensor<4x8xf32>
    %309 = stablehlo.convert %308 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %310 = stablehlo.convert %309 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %311 = stablehlo.add %310, %165 : tensor<4x8xf32>
    %312 = stablehlo.convert %311 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %313 = stablehlo.convert %312 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %314 = stablehlo.multiply %313, %307 : tensor<4x8xf32>
    %315 = stablehlo.convert %314 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %316 = stablehlo.convert %315 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %317 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %318 = stablehlo.broadcast_in_dim %317, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %319 = stablehlo.multiply %316, %316 : tensor<4x8xf32>
    %320 = stablehlo.reduce(%319 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %321 = stablehlo.divide %320, %318 : tensor<4xf32>
    %322 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %323 = stablehlo.add %321, %322 : tensor<4xf32>
    %324 = stablehlo.rsqrt %323 : tensor<4xf32>
    %325 = stablehlo.broadcast_in_dim %324, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %326 = stablehlo.multiply %316, %325 : tensor<4x8xf32>
    %327 = stablehlo.convert %326 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %328 = stablehlo.convert %327 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %329 = stablehlo.broadcast_in_dim %arg17, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %330 = stablehlo.multiply %328, %329 : tensor<4x8xf32>
    %331 = stablehlo.convert %330 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %332 = stablehlo.convert %331 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %333 = stablehlo.convert %332 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %334 = stablehlo.convert %arg25 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %335 = stablehlo.dot_general %333, %334, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %336 = stablehlo.convert %335 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %337 = stablehlo.convert %336 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %338 = stablehlo.convert %332 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %339 = stablehlo.convert %arg26 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %340 = stablehlo.dot_general %338, %339, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %341 = stablehlo.convert %340 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %342 = stablehlo.convert %341 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %343 = stablehlo.constant dense<0x41400000> : tensor<f32>
    %344 = stablehlo.broadcast_in_dim %343, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %345 = stablehlo.reduce(%337 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x12xf32>, tensor<f32>) -> tensor<4xf32>
    %346 = stablehlo.divide %345, %344 : tensor<4xf32>
    %347 = stablehlo.convert %346 : (tensor<4xf32>) -> tensor<4xbf16>
    %348 = stablehlo.convert %347 : (tensor<4xbf16>) -> tensor<4xf32>
    %349 = stablehlo.broadcast_in_dim %348, dims = [0] : (tensor<4xf32>) -> tensor<4x12xf32>
    %350 = stablehlo.subtract %337, %349 : tensor<4x12xf32>
    %351 = stablehlo.convert %350 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %352 = stablehlo.convert %351 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %353 = stablehlo.multiply %352, %352 : tensor<4x12xf32>
    %354 = stablehlo.convert %353 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %355 = stablehlo.convert %354 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %356 = stablehlo.reduce(%355 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x12xf32>, tensor<f32>) -> tensor<4xf32>
    %357 = stablehlo.divide %356, %344 : tensor<4xf32>
    %358 = stablehlo.convert %357 : (tensor<4xf32>) -> tensor<4xbf16>
    %359 = stablehlo.convert %358 : (tensor<4xbf16>) -> tensor<4xf32>
    %360 = stablehlo.sqrt %359 : tensor<4xf32>
    %361 = stablehlo.convert %360 : (tensor<4xf32>) -> tensor<4xbf16>
    %362 = stablehlo.convert %361 : (tensor<4xbf16>) -> tensor<4xf32>
    %363 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %364 = stablehlo.broadcast_in_dim %363, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %365 = stablehlo.multiply %362, %364 : tensor<4xf32>
    %366 = stablehlo.convert %365 : (tensor<4xf32>) -> tensor<4xbf16>
    %367 = stablehlo.convert %366 : (tensor<4xbf16>) -> tensor<4xf32>
    %368 = stablehlo.add %348, %367 : tensor<4xf32>
    %369 = stablehlo.convert %368 : (tensor<4xf32>) -> tensor<4xbf16>
    %370 = stablehlo.convert %369 : (tensor<4xbf16>) -> tensor<4xf32>
    %371 = stablehlo.broadcast_in_dim %370, dims = [0] : (tensor<4xf32>) -> tensor<4x12xf32>
    %372 = stablehlo.subtract %337, %371 : tensor<4x12xf32>
    %373 = stablehlo.convert %372 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %374 = stablehlo.convert %373 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %375 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %376 = stablehlo.compare GT, %374, %375, FLOAT : (tensor<4x12xf32>, tensor<4x12xf32>) -> tensor<4x12xi1>
    %377 = stablehlo.select %376, %374, %375 : tensor<4x12xi1>, tensor<4x12xf32>
    %378 = stablehlo.convert %377 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %379 = stablehlo.convert %378 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %380 = stablehlo.constant dense<0x3F4C0000> : tensor<f32>
    %381 = stablehlo.broadcast_in_dim %380, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %382 = stablehlo.constant dense<0x3D370000> : tensor<f32>
    %383 = stablehlo.broadcast_in_dim %382, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %384 = stablehlo.multiply %379, %379 : tensor<4x12xf32>
    %385 = stablehlo.multiply %384, %379 : tensor<4x12xf32>
    %386 = stablehlo.convert %385 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %387 = stablehlo.convert %386 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %388 = stablehlo.multiply %383, %387 : tensor<4x12xf32>
    %389 = stablehlo.convert %388 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %390 = stablehlo.convert %389 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %391 = stablehlo.add %379, %390 : tensor<4x12xf32>
    %392 = stablehlo.convert %391 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %393 = stablehlo.convert %392 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %394 = stablehlo.multiply %381, %393 : tensor<4x12xf32>
    %395 = stablehlo.convert %394 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %396 = stablehlo.convert %395 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %397 = stablehlo.tanh %396 : tensor<4x12xf32>
    %398 = stablehlo.convert %397 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %399 = stablehlo.convert %398 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %400 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %401 = stablehlo.broadcast_in_dim %400, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %402 = stablehlo.multiply %401, %379 : tensor<4x12xf32>
    %403 = stablehlo.convert %402 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %404 = stablehlo.convert %403 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %405 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %406 = stablehlo.add %405, %399 : tensor<4x12xf32>
    %407 = stablehlo.convert %406 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %408 = stablehlo.convert %407 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %409 = stablehlo.multiply %404, %408 : tensor<4x12xf32>
    %410 = stablehlo.convert %409 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %411 = stablehlo.convert %410 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %412 = stablehlo.multiply %411, %342 : tensor<4x12xf32>
    %413 = stablehlo.convert %412 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %414 = stablehlo.convert %413 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %415 = stablehlo.convert %414 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %416 = stablehlo.convert %arg27 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %417 = stablehlo.dot_general %415, %416, contracting_dims = [1] x [1] : (tensor<4x12xbf16>, tensor<8x12xbf16>) -> tensor<4x8xf32>
    %418 = stablehlo.convert %417 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %419 = stablehlo.convert %418 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %420 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %421 = stablehlo.broadcast_in_dim %420, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %422 = stablehlo.multiply %419, %419 : tensor<4x8xf32>
    %423 = stablehlo.reduce(%422 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %424 = stablehlo.divide %423, %421 : tensor<4xf32>
    %425 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %426 = stablehlo.add %424, %425 : tensor<4xf32>
    %427 = stablehlo.rsqrt %426 : tensor<4xf32>
    %428 = stablehlo.broadcast_in_dim %427, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %429 = stablehlo.multiply %419, %428 : tensor<4x8xf32>
    %430 = stablehlo.convert %429 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %431 = stablehlo.convert %430 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %432 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %433 = stablehlo.multiply %431, %432 : tensor<4x8xf32>
    %434 = stablehlo.convert %433 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %435 = stablehlo.convert %434 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %436 = stablehlo.add %316, %435 : tensor<4x8xf32>
    %437 = stablehlo.convert %436 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %438 = stablehlo.convert %437 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %439 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %440 = stablehlo.broadcast_in_dim %439, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %441 = stablehlo.multiply %438, %438 : tensor<4x8xf32>
    %442 = stablehlo.reduce(%441 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %443 = stablehlo.divide %442, %440 : tensor<4xf32>
    %444 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %445 = stablehlo.add %443, %444 : tensor<4xf32>
    %446 = stablehlo.rsqrt %445 : tensor<4xf32>
    %447 = stablehlo.broadcast_in_dim %446, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %448 = stablehlo.multiply %438, %447 : tensor<4x8xf32>
    %449 = stablehlo.convert %448 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %450 = stablehlo.convert %449 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %451 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %452 = stablehlo.multiply %450, %451 : tensor<4x8xf32>
    %453 = stablehlo.convert %452 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %454 = stablehlo.convert %453 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %455 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %456 = stablehlo.divide %454, %455 : tensor<4x8xf32>
    %457 = stablehlo.convert %456 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %458 = stablehlo.convert %457 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %459 = stablehlo.convert %458 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %460 = stablehlo.convert %arg9 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %461 = stablehlo.dot_general %459, %460, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %462 = stablehlo.convert %461 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %463 = stablehlo.convert %462 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %464 = stablehlo.tanh %463 : tensor<4x2xf32>
    %465 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %466 = stablehlo.broadcast_in_dim %465, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %467 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %468 = stablehlo.broadcast_in_dim %467, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %469 = stablehlo.compare GT, %arg8, %466, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %470 = stablehlo.select %469, %466, %arg8 : tensor<2x2xi1>, tensor<2x2xf32>
    %471 = stablehlo.compare LT, %470, %468, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %472 = stablehlo.select %471, %468, %470 : tensor<2x2xi1>, tensor<2x2xf32>
    %473 = stablehlo.dot_general %464, %472, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
    %474 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %475 = stablehlo.add %473, %474 : tensor<4x2xf32>
    %476 = stablehlo.subtract %438, %118 : tensor<4x8xf32>
    %477 = stablehlo.convert %476 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %478 = stablehlo.convert %477 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %479 = stablehlo.slice %475 [0:4, 0:1] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %480 = stablehlo.broadcast_in_dim %479, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %481 = stablehlo.multiply %478, %480 : tensor<4x8xf32>
    %482 = stablehlo.convert %481 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %483 = stablehlo.convert %482 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %484 = stablehlo.add %118, %483 : tensor<4x8xf32>
    %485 = stablehlo.convert %484 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %486 = stablehlo.convert %485 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %487 = stablehlo.slice %475 [0:4, 1:2] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %488 = stablehlo.broadcast_in_dim %487, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %489 = stablehlo.multiply %478, %488 : tensor<4x8xf32>
    %490 = stablehlo.convert %489 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %491 = stablehlo.convert %490 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %492 = stablehlo.add %120, %491 : tensor<4x8xf32>
    %493 = stablehlo.convert %492 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %494 = stablehlo.convert %493 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %495 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %496 = stablehlo.multiply %486, %495 : tensor<4x8xf32>
    %497 = stablehlo.convert %496 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %498 = stablehlo.convert %497 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %499 = stablehlo.slice %14 [0:4, 0:1, 0:2] : (tensor<4x4x2xf32>) -> tensor<4x1x2xf32>
    %500 = stablehlo.reshape %499 : (tensor<4x1x2xf32>) -> tensor<4x2xf32>
    %501 = stablehlo.convert %498 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %502 = stablehlo.convert %arg28 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %503 = stablehlo.dot_general %501, %502, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %504 = stablehlo.convert %503 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %505 = stablehlo.convert %504 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %506 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %507 = stablehlo.broadcast_in_dim %506, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %508 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %509 = stablehlo.broadcast_in_dim %508, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %510 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %511 = stablehlo.broadcast_in_dim %510, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %512 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %513 = stablehlo.broadcast_in_dim %512, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %514 = stablehlo.multiply %505, %505 : tensor<4x2xf32>
    %515 = stablehlo.multiply %514, %505 : tensor<4x2xf32>
    %516 = stablehlo.multiply %509, %515 : tensor<4x2xf32>
    %517 = stablehlo.add %505, %516 : tensor<4x2xf32>
    %518 = stablehlo.multiply %507, %517 : tensor<4x2xf32>
    %519 = stablehlo.tanh %518 : tensor<4x2xf32>
    %520 = stablehlo.multiply %511, %505 : tensor<4x2xf32>
    %521 = stablehlo.add %513, %519 : tensor<4x2xf32>
    %522 = stablehlo.multiply %520, %521 : tensor<4x2xf32>
    %523 = stablehlo.multiply %522, %500 : tensor<4x2xf32>
    %524 = stablehlo.convert %523 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %525 = stablehlo.convert %524 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %526 = stablehlo.convert %525 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %527 = stablehlo.convert %arg29 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %528 = stablehlo.dot_general %526, %527, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %529 = stablehlo.convert %528 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %530 = stablehlo.convert %529 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %531 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %532 = stablehlo.broadcast_in_dim %531, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %533 = stablehlo.multiply %530, %530 : tensor<4x8xf32>
    %534 = stablehlo.reduce(%533 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %535 = stablehlo.divide %534, %532 : tensor<4xf32>
    %536 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %537 = stablehlo.add %535, %536 : tensor<4xf32>
    %538 = stablehlo.rsqrt %537 : tensor<4xf32>
    %539 = stablehlo.broadcast_in_dim %538, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %540 = stablehlo.multiply %530, %539 : tensor<4x8xf32>
    %541 = stablehlo.convert %540 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %542 = stablehlo.convert %541 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %543 = stablehlo.broadcast_in_dim %arg30, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %544 = stablehlo.multiply %542, %543 : tensor<4x8xf32>
    %545 = stablehlo.convert %544 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %546 = stablehlo.convert %545 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %547 = stablehlo.add %494, %546 : tensor<4x8xf32>
    %548 = stablehlo.convert %547 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %549 = stablehlo.convert %548 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %550 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %551 = stablehlo.broadcast_in_dim %550, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %552 = stablehlo.multiply %486, %486 : tensor<4x8xf32>
    %553 = stablehlo.reduce(%552 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %554 = stablehlo.divide %553, %551 : tensor<4xf32>
    %555 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %556 = stablehlo.add %554, %555 : tensor<4xf32>
    %557 = stablehlo.rsqrt %556 : tensor<4xf32>
    %558 = stablehlo.broadcast_in_dim %557, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %559 = stablehlo.multiply %486, %558 : tensor<4x8xf32>
    %560 = stablehlo.convert %559 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %561 = stablehlo.convert %560 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %562 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %563 = stablehlo.multiply %561, %562 : tensor<4x8xf32>
    %564 = stablehlo.convert %563 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %565 = stablehlo.convert %564 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %566 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %567 = stablehlo.divide %565, %566 : tensor<4x8xf32>
    %568 = stablehlo.convert %567 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %569 = stablehlo.convert %568 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %570 = stablehlo.convert %569 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %571 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %572 = stablehlo.dot_general %570, %571, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %573 = stablehlo.convert %572 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %574 = stablehlo.convert %573 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %575 = stablehlo.tanh %574 : tensor<4x2xf32>
    %576 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %577 = stablehlo.broadcast_in_dim %576, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %578 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %579 = stablehlo.broadcast_in_dim %578, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %580 = stablehlo.compare GT, %arg35, %577, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %581 = stablehlo.select %580, %577, %arg35 : tensor<4x2xi1>, tensor<4x2xf32>
    %582 = stablehlo.compare LT, %581, %579, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %583 = stablehlo.select %582, %579, %581 : tensor<4x2xi1>, tensor<4x2xf32>
    %584 = stablehlo.dot_general %575, %583, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
    %585 = stablehlo.reshape %584 : (tensor<4x4xf32>) -> tensor<4x2x2xf32>
    %586 = stablehlo.transpose %585, dims = [0, 2, 1] : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
    %587 = stablehlo.reshape %486 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %588 = stablehlo.reshape %549 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %589 = stablehlo.concatenate %587, %588, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %590 = stablehlo.transpose %589, dims = [1, 2, 0] : (tensor<2x4x8xf32>) -> tensor<4x8x2xf32>
    %591 = stablehlo.dot_general %590, %586, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<4x8x2xf32>, tensor<4x2x2xf32>) -> tensor<4x8x2xf32>
    %592 = stablehlo.transpose %591, dims = [2, 0, 1] : (tensor<4x8x2xf32>) -> tensor<2x4x8xf32>
    %593 = stablehlo.add %589, %592 : tensor<2x4x8xf32>
    %594 = stablehlo.convert %593 : (tensor<2x4x8xf32>) -> tensor<2x4x8xbf16>
    %595 = stablehlo.convert %594 : (tensor<2x4x8xbf16>) -> tensor<2x4x8xf32>
    %596 = stablehlo.slice %595 [0:1, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %597 = stablehlo.reshape %596 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %598 = stablehlo.slice %595 [1:2, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %599 = stablehlo.reshape %598 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %600 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %601 = stablehlo.broadcast_in_dim %600, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %602 = stablehlo.multiply %597, %597 : tensor<4x8xf32>
    %603 = stablehlo.reduce(%602 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %604 = stablehlo.divide %603, %601 : tensor<4xf32>
    %605 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %606 = stablehlo.add %604, %605 : tensor<4xf32>
    %607 = stablehlo.rsqrt %606 : tensor<4xf32>
    %608 = stablehlo.broadcast_in_dim %607, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %609 = stablehlo.multiply %597, %608 : tensor<4x8xf32>
    %610 = stablehlo.convert %609 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %611 = stablehlo.convert %610 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %612 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %613 = stablehlo.multiply %611, %612 : tensor<4x8xf32>
    %614 = stablehlo.convert %613 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %615 = stablehlo.convert %614 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %616 = stablehlo.convert %615 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %617 = stablehlo.convert %arg36 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %618 = stablehlo.dot_general %616, %617, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %619 = stablehlo.convert %618 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %620 = stablehlo.convert %619 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %621 = stablehlo.convert %620 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %622 = stablehlo.convert %arg37 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %623 = stablehlo.dot_general %621, %622, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %624 = stablehlo.convert %623 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %625 = stablehlo.convert %624 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %626 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %627 = stablehlo.broadcast_in_dim %626, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %628 = stablehlo.multiply %625, %625 : tensor<4x8xf32>
    %629 = stablehlo.reduce(%628 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %630 = stablehlo.divide %629, %627 : tensor<4xf32>
    %631 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %632 = stablehlo.add %630, %631 : tensor<4xf32>
    %633 = stablehlo.rsqrt %632 : tensor<4xf32>
    %634 = stablehlo.broadcast_in_dim %633, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %635 = stablehlo.multiply %625, %634 : tensor<4x8xf32>
    %636 = stablehlo.convert %635 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %637 = stablehlo.convert %636 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %638 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %639 = stablehlo.multiply %637, %638 : tensor<4x8xf32>
    %640 = stablehlo.convert %639 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %641 = stablehlo.convert %640 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %642 = stablehlo.add %615, %641 : tensor<4x8xf32>
    %643 = stablehlo.convert %642 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %644 = stablehlo.convert %643 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %645 = stablehlo.convert %615 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %646 = stablehlo.convert %arg43 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %647 = stablehlo.dot_general %645, %646, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %648 = stablehlo.convert %647 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %649 = stablehlo.convert %648 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %650 = stablehlo.reshape %649 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %651 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %652 = stablehlo.broadcast_in_dim %651, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %653 = stablehlo.multiply %650, %650 : tensor<4x2x4xf32>
    %654 = stablehlo.reduce(%653 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %655 = stablehlo.divide %654, %652 : tensor<4x2xf32>
    %656 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %657 = stablehlo.add %655, %656 : tensor<4x2xf32>
    %658 = stablehlo.rsqrt %657 : tensor<4x2xf32>
    %659 = stablehlo.broadcast_in_dim %658, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %660 = stablehlo.multiply %650, %659 : tensor<4x2x4xf32>
    %661 = stablehlo.convert %660 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %662 = stablehlo.convert %661 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %663 = stablehlo.broadcast_in_dim %arg47, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %664 = stablehlo.multiply %662, %663 : tensor<4x2x4xf32>
    %665 = stablehlo.convert %664 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %666 = stablehlo.convert %665 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %667 = stablehlo.reshape %arg99 : (tensor<4xi32>) -> tensor<4x1xi32>
    %668 = "stablehlo.gather"(%7, %667) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %669 = "stablehlo.gather"(%8, %667) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %670 = stablehlo.broadcast_in_dim %668, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %671 = stablehlo.broadcast_in_dim %669, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %672 = stablehlo.slice %666 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %673 = stablehlo.slice %666 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %674 = stablehlo.negate %673 : tensor<4x2x2xf32>
    %675 = stablehlo.concatenate %674, %672, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %676 = stablehlo.multiply %666, %670 : tensor<4x2x4xf32>
    %677 = stablehlo.multiply %675, %671 : tensor<4x2x4xf32>
    %678 = stablehlo.add %676, %677 : tensor<4x2x4xf32>
    %679 = stablehlo.convert %678 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %680 = stablehlo.convert %679 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %681 = stablehlo.convert %615 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %682 = stablehlo.convert %arg44 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %683 = stablehlo.dot_general %681, %682, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x4xf32>
    %684 = stablehlo.convert %683 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %685 = stablehlo.convert %684 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %686 = stablehlo.reshape %685 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %687 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %688 = stablehlo.broadcast_in_dim %687, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %689 = stablehlo.multiply %686, %686 : tensor<4x1x4xf32>
    %690 = stablehlo.reduce(%689 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x1x4xf32>, tensor<f32>) -> tensor<4x1xf32>
    %691 = stablehlo.divide %690, %688 : tensor<4x1xf32>
    %692 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %693 = stablehlo.add %691, %692 : tensor<4x1xf32>
    %694 = stablehlo.rsqrt %693 : tensor<4x1xf32>
    %695 = stablehlo.broadcast_in_dim %694, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x1x4xf32>
    %696 = stablehlo.multiply %686, %695 : tensor<4x1x4xf32>
    %697 = stablehlo.convert %696 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %698 = stablehlo.convert %697 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %699 = stablehlo.broadcast_in_dim %arg48, dims = [2] : (tensor<4xf32>) -> tensor<4x1x4xf32>
    %700 = stablehlo.multiply %698, %699 : tensor<4x1x4xf32>
    %701 = stablehlo.convert %700 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %702 = stablehlo.convert %701 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %703 = stablehlo.reshape %arg99 : (tensor<4xi32>) -> tensor<4x1xi32>
    %704 = "stablehlo.gather"(%7, %703) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %705 = "stablehlo.gather"(%8, %703) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %706 = stablehlo.broadcast_in_dim %704, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %707 = stablehlo.broadcast_in_dim %705, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %708 = stablehlo.slice %702 [0:4, 0:1, 0:2] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %709 = stablehlo.slice %702 [0:4, 0:1, 2:4] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %710 = stablehlo.negate %709 : tensor<4x1x2xf32>
    %711 = stablehlo.concatenate %710, %708, dim = 2 : (tensor<4x1x2xf32>, tensor<4x1x2xf32>) -> tensor<4x1x4xf32>
    %712 = stablehlo.multiply %702, %706 : tensor<4x1x4xf32>
    %713 = stablehlo.multiply %711, %707 : tensor<4x1x4xf32>
    %714 = stablehlo.add %712, %713 : tensor<4x1x4xf32>
    %715 = stablehlo.convert %714 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %716 = stablehlo.convert %715 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %717 = stablehlo.convert %615 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %718 = stablehlo.convert %arg45 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %719 = stablehlo.dot_general %717, %718, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x4xf32>
    %720 = stablehlo.convert %719 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %721 = stablehlo.convert %720 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %722 = stablehlo.reshape %721 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %723 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %724 = stablehlo.broadcast_in_dim %723, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %725 = stablehlo.multiply %722, %722 : tensor<4x1x4xf32>
    %726 = stablehlo.reduce(%725 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x1x4xf32>, tensor<f32>) -> tensor<4x1xf32>
    %727 = stablehlo.divide %726, %724 : tensor<4x1xf32>
    %728 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %729 = stablehlo.add %727, %728 : tensor<4x1xf32>
    %730 = stablehlo.rsqrt %729 : tensor<4x1xf32>
    %731 = stablehlo.broadcast_in_dim %730, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x1x4xf32>
    %732 = stablehlo.multiply %722, %731 : tensor<4x1x4xf32>
    %733 = stablehlo.convert %732 : (tensor<4x1x4xf32>) -> tensor<4x1x4xbf16>
    %734 = stablehlo.convert %733 : (tensor<4x1x4xbf16>) -> tensor<4x1x4xf32>
    %735 = stablehlo.constant dense<1> : tensor<i32>
    %736 = stablehlo.constant dense<0> : tensor<i32>
    %737 = stablehlo.reshape %716 : (tensor<4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %738 = stablehlo.dynamic_update_slice %259, %737, %735, %736, %736, %736 : (tensor<2x4x1x4xf32>, tensor<1x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %739 = stablehlo.reshape %734 : (tensor<4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %740 = stablehlo.dynamic_update_slice %261, %739, %735, %736, %736, %736 : (tensor<2x4x1x4xf32>, tensor<1x4x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x4xf32>
    %741 = stablehlo.reshape %680 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %742 = stablehlo.dot_general %741, %716, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<4x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %743 = stablehlo.convert %742 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %744 = stablehlo.convert %743 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %745 = stablehlo.convert %arg101 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %746 = stablehlo.convert %745 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %747 = stablehlo.broadcast_in_dim %746, dims = [1, 3] : (tensor<4x4xf32>) -> tensor<1x4x2x4xf32>
    %748 = stablehlo.add %744, %747 : tensor<1x4x2x4xf32>
    %749 = stablehlo.convert %748 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %750 = stablehlo.convert %749 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %751 = stablehlo.reduce(%750 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %752 = stablehlo.broadcast_in_dim %751, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %753 = stablehlo.subtract %750, %752 : tensor<1x4x2x4xf32>
    %754 = stablehlo.exponential %753 : tensor<1x4x2x4xf32>
    %755 = stablehlo.reduce(%754 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %756 = stablehlo.broadcast_in_dim %755, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %757 = stablehlo.divide %754, %756 : tensor<1x4x2x4xf32>
    %758 = stablehlo.convert %757 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %759 = stablehlo.convert %758 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %760 = stablehlo.dot_general %759, %734, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x4x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %761 = stablehlo.transpose %760, dims = [1, 0, 2, 3] : (tensor<1x4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %762 = stablehlo.reshape %761 : (tensor<4x1x2x4xf32>) -> tensor<4x8xf32>
    %763 = stablehlo.convert %762 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %764 = stablehlo.convert %763 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %765 = stablehlo.convert %764 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %766 = stablehlo.convert %arg46 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %767 = stablehlo.dot_general %765, %766, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %768 = stablehlo.convert %767 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %769 = stablehlo.convert %768 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %770 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %771 = stablehlo.broadcast_in_dim %770, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %772 = stablehlo.multiply %769, %769 : tensor<4x8xf32>
    %773 = stablehlo.reduce(%772 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %774 = stablehlo.divide %773, %771 : tensor<4xf32>
    %775 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %776 = stablehlo.add %774, %775 : tensor<4xf32>
    %777 = stablehlo.rsqrt %776 : tensor<4xf32>
    %778 = stablehlo.broadcast_in_dim %777, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %779 = stablehlo.multiply %769, %778 : tensor<4x8xf32>
    %780 = stablehlo.convert %779 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %781 = stablehlo.convert %780 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %782 = stablehlo.broadcast_in_dim %arg40, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %783 = stablehlo.multiply %781, %782 : tensor<4x8xf32>
    %784 = stablehlo.convert %783 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %785 = stablehlo.convert %784 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %786 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %787 = stablehlo.add %597, %785 : tensor<4x8xf32>
    %788 = stablehlo.convert %787 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %789 = stablehlo.convert %788 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %790 = stablehlo.add %789, %644 : tensor<4x8xf32>
    %791 = stablehlo.convert %790 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %792 = stablehlo.convert %791 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %793 = stablehlo.multiply %792, %786 : tensor<4x8xf32>
    %794 = stablehlo.convert %793 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %795 = stablehlo.convert %794 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %796 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %797 = stablehlo.broadcast_in_dim %796, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %798 = stablehlo.multiply %795, %795 : tensor<4x8xf32>
    %799 = stablehlo.reduce(%798 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %800 = stablehlo.divide %799, %797 : tensor<4xf32>
    %801 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %802 = stablehlo.add %800, %801 : tensor<4xf32>
    %803 = stablehlo.rsqrt %802 : tensor<4xf32>
    %804 = stablehlo.broadcast_in_dim %803, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %805 = stablehlo.multiply %795, %804 : tensor<4x8xf32>
    %806 = stablehlo.convert %805 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %807 = stablehlo.convert %806 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %808 = stablehlo.broadcast_in_dim %arg41, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %809 = stablehlo.multiply %807, %808 : tensor<4x8xf32>
    %810 = stablehlo.convert %809 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %811 = stablehlo.convert %810 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %812 = stablehlo.convert %811 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %813 = stablehlo.convert %arg49 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %814 = stablehlo.dot_general %812, %813, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %815 = stablehlo.convert %814 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %816 = stablehlo.convert %815 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %817 = stablehlo.convert %811 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %818 = stablehlo.convert %arg50 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %819 = stablehlo.dot_general %817, %818, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %820 = stablehlo.convert %819 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %821 = stablehlo.convert %820 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %822 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %823 = stablehlo.broadcast_in_dim %822, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %824 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %825 = stablehlo.broadcast_in_dim %824, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %826 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %827 = stablehlo.broadcast_in_dim %826, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %828 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %829 = stablehlo.broadcast_in_dim %828, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %830 = stablehlo.multiply %816, %816 : tensor<4x12xf32>
    %831 = stablehlo.multiply %830, %816 : tensor<4x12xf32>
    %832 = stablehlo.multiply %825, %831 : tensor<4x12xf32>
    %833 = stablehlo.add %816, %832 : tensor<4x12xf32>
    %834 = stablehlo.multiply %823, %833 : tensor<4x12xf32>
    %835 = stablehlo.tanh %834 : tensor<4x12xf32>
    %836 = stablehlo.multiply %827, %816 : tensor<4x12xf32>
    %837 = stablehlo.add %829, %835 : tensor<4x12xf32>
    %838 = stablehlo.multiply %836, %837 : tensor<4x12xf32>
    %839 = stablehlo.multiply %838, %821 : tensor<4x12xf32>
    %840 = stablehlo.convert %839 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %841 = stablehlo.convert %840 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %842 = stablehlo.convert %841 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %843 = stablehlo.convert %arg51 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %844 = stablehlo.dot_general %842, %843, contracting_dims = [1] x [1] : (tensor<4x12xbf16>, tensor<8x12xbf16>) -> tensor<4x8xf32>
    %845 = stablehlo.convert %844 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %846 = stablehlo.convert %845 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %847 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %848 = stablehlo.broadcast_in_dim %847, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %849 = stablehlo.multiply %846, %846 : tensor<4x8xf32>
    %850 = stablehlo.reduce(%849 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %851 = stablehlo.divide %850, %848 : tensor<4xf32>
    %852 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %853 = stablehlo.add %851, %852 : tensor<4xf32>
    %854 = stablehlo.rsqrt %853 : tensor<4xf32>
    %855 = stablehlo.broadcast_in_dim %854, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %856 = stablehlo.multiply %846, %855 : tensor<4x8xf32>
    %857 = stablehlo.convert %856 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %858 = stablehlo.convert %857 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %859 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %860 = stablehlo.multiply %858, %859 : tensor<4x8xf32>
    %861 = stablehlo.convert %860 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %862 = stablehlo.convert %861 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %863 = stablehlo.add %795, %862 : tensor<4x8xf32>
    %864 = stablehlo.convert %863 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %865 = stablehlo.convert %864 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %866 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %867 = stablehlo.broadcast_in_dim %866, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %868 = stablehlo.multiply %865, %865 : tensor<4x8xf32>
    %869 = stablehlo.reduce(%868 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %870 = stablehlo.divide %869, %867 : tensor<4xf32>
    %871 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %872 = stablehlo.add %870, %871 : tensor<4xf32>
    %873 = stablehlo.rsqrt %872 : tensor<4xf32>
    %874 = stablehlo.broadcast_in_dim %873, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %875 = stablehlo.multiply %865, %874 : tensor<4x8xf32>
    %876 = stablehlo.convert %875 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %877 = stablehlo.convert %876 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %878 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %879 = stablehlo.multiply %877, %878 : tensor<4x8xf32>
    %880 = stablehlo.convert %879 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %881 = stablehlo.convert %880 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %882 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %883 = stablehlo.divide %881, %882 : tensor<4x8xf32>
    %884 = stablehlo.convert %883 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %885 = stablehlo.convert %884 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %886 = stablehlo.convert %885 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %887 = stablehlo.convert %arg33 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %888 = stablehlo.dot_general %886, %887, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %889 = stablehlo.convert %888 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %890 = stablehlo.convert %889 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %891 = stablehlo.tanh %890 : tensor<4x2xf32>
    %892 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %893 = stablehlo.broadcast_in_dim %892, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %894 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %895 = stablehlo.broadcast_in_dim %894, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %896 = stablehlo.compare GT, %arg32, %893, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %897 = stablehlo.select %896, %893, %arg32 : tensor<2x2xi1>, tensor<2x2xf32>
    %898 = stablehlo.compare LT, %897, %895, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %899 = stablehlo.select %898, %895, %897 : tensor<2x2xi1>, tensor<2x2xf32>
    %900 = stablehlo.dot_general %891, %899, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
    %901 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %902 = stablehlo.add %900, %901 : tensor<4x2xf32>
    %903 = stablehlo.subtract %865, %597 : tensor<4x8xf32>
    %904 = stablehlo.convert %903 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %905 = stablehlo.convert %904 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %906 = stablehlo.slice %902 [0:4, 0:1] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %907 = stablehlo.broadcast_in_dim %906, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %908 = stablehlo.multiply %905, %907 : tensor<4x8xf32>
    %909 = stablehlo.convert %908 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %910 = stablehlo.convert %909 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %911 = stablehlo.add %597, %910 : tensor<4x8xf32>
    %912 = stablehlo.convert %911 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %913 = stablehlo.convert %912 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %914 = stablehlo.slice %902 [0:4, 1:2] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %915 = stablehlo.broadcast_in_dim %914, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %916 = stablehlo.multiply %905, %915 : tensor<4x8xf32>
    %917 = stablehlo.convert %916 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %918 = stablehlo.convert %917 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %919 = stablehlo.add %599, %918 : tensor<4x8xf32>
    %920 = stablehlo.convert %919 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %921 = stablehlo.convert %920 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %922 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %923 = stablehlo.multiply %913, %922 : tensor<4x8xf32>
    %924 = stablehlo.convert %923 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %925 = stablehlo.convert %924 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %926 = stablehlo.slice %14 [0:4, 1:2, 0:2] : (tensor<4x4x2xf32>) -> tensor<4x1x2xf32>
    %927 = stablehlo.reshape %926 : (tensor<4x1x2xf32>) -> tensor<4x2xf32>
    %928 = stablehlo.convert %925 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %929 = stablehlo.convert %arg52 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %930 = stablehlo.dot_general %928, %929, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %931 = stablehlo.convert %930 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %932 = stablehlo.convert %931 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %933 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %934 = stablehlo.broadcast_in_dim %933, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %935 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %936 = stablehlo.broadcast_in_dim %935, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %937 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %938 = stablehlo.broadcast_in_dim %937, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %939 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %940 = stablehlo.broadcast_in_dim %939, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %941 = stablehlo.multiply %932, %932 : tensor<4x2xf32>
    %942 = stablehlo.multiply %941, %932 : tensor<4x2xf32>
    %943 = stablehlo.multiply %936, %942 : tensor<4x2xf32>
    %944 = stablehlo.add %932, %943 : tensor<4x2xf32>
    %945 = stablehlo.multiply %934, %944 : tensor<4x2xf32>
    %946 = stablehlo.tanh %945 : tensor<4x2xf32>
    %947 = stablehlo.multiply %938, %932 : tensor<4x2xf32>
    %948 = stablehlo.add %940, %946 : tensor<4x2xf32>
    %949 = stablehlo.multiply %947, %948 : tensor<4x2xf32>
    %950 = stablehlo.multiply %949, %927 : tensor<4x2xf32>
    %951 = stablehlo.convert %950 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %952 = stablehlo.convert %951 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %953 = stablehlo.convert %952 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %954 = stablehlo.convert %arg53 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %955 = stablehlo.dot_general %953, %954, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %956 = stablehlo.convert %955 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %957 = stablehlo.convert %956 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %958 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %959 = stablehlo.broadcast_in_dim %958, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %960 = stablehlo.multiply %957, %957 : tensor<4x8xf32>
    %961 = stablehlo.reduce(%960 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %962 = stablehlo.divide %961, %959 : tensor<4xf32>
    %963 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %964 = stablehlo.add %962, %963 : tensor<4xf32>
    %965 = stablehlo.rsqrt %964 : tensor<4xf32>
    %966 = stablehlo.broadcast_in_dim %965, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %967 = stablehlo.multiply %957, %966 : tensor<4x8xf32>
    %968 = stablehlo.convert %967 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %969 = stablehlo.convert %968 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %970 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %971 = stablehlo.multiply %969, %970 : tensor<4x8xf32>
    %972 = stablehlo.convert %971 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %973 = stablehlo.convert %972 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %974 = stablehlo.add %921, %973 : tensor<4x8xf32>
    %975 = stablehlo.convert %974 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %976 = stablehlo.convert %975 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %977 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %978 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %979 = stablehlo.multiply %913, %913 : tensor<4x8xf32>
    %980 = stablehlo.reduce(%979 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %981 = stablehlo.divide %980, %978 : tensor<4xf32>
    %982 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %983 = stablehlo.add %981, %982 : tensor<4xf32>
    %984 = stablehlo.rsqrt %983 : tensor<4xf32>
    %985 = stablehlo.broadcast_in_dim %984, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %986 = stablehlo.multiply %913, %985 : tensor<4x8xf32>
    %987 = stablehlo.convert %986 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %988 = stablehlo.convert %987 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %989 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %990 = stablehlo.multiply %988, %989 : tensor<4x8xf32>
    %991 = stablehlo.convert %990 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %992 = stablehlo.convert %991 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %993 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %994 = stablehlo.divide %992, %993 : tensor<4x8xf32>
    %995 = stablehlo.convert %994 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %996 = stablehlo.convert %995 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %997 = stablehlo.convert %996 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %998 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %999 = stablehlo.dot_general %997, %998, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1000 = stablehlo.convert %999 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1001 = stablehlo.convert %1000 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1002 = stablehlo.tanh %1001 : tensor<4x2xf32>
    %1003 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1004 = stablehlo.broadcast_in_dim %1003, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1005 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1006 = stablehlo.broadcast_in_dim %1005, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1007 = stablehlo.compare GT, %arg59, %1004, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1008 = stablehlo.select %1007, %1004, %arg59 : tensor<4x2xi1>, tensor<4x2xf32>
    %1009 = stablehlo.compare LT, %1008, %1006, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1010 = stablehlo.select %1009, %1006, %1008 : tensor<4x2xi1>, tensor<4x2xf32>
    %1011 = stablehlo.dot_general %1002, %1010, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
    %1012 = stablehlo.reshape %1011 : (tensor<4x4xf32>) -> tensor<4x2x2xf32>
    %1013 = stablehlo.transpose %1012, dims = [0, 2, 1] : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
    %1014 = stablehlo.reshape %913 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1015 = stablehlo.reshape %976 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1016 = stablehlo.concatenate %1014, %1015, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %1017 = stablehlo.transpose %1016, dims = [1, 2, 0] : (tensor<2x4x8xf32>) -> tensor<4x8x2xf32>
    %1018 = stablehlo.dot_general %1017, %1013, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<4x8x2xf32>, tensor<4x2x2xf32>) -> tensor<4x8x2xf32>
    %1019 = stablehlo.transpose %1018, dims = [2, 0, 1] : (tensor<4x8x2xf32>) -> tensor<2x4x8xf32>
    %1020 = stablehlo.add %1016, %1019 : tensor<2x4x8xf32>
    %1021 = stablehlo.convert %1020 : (tensor<2x4x8xf32>) -> tensor<2x4x8xbf16>
    %1022 = stablehlo.convert %1021 : (tensor<2x4x8xbf16>) -> tensor<2x4x8xf32>
    %1023 = stablehlo.slice %1022 [0:1, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %1024 = stablehlo.reshape %1023 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %1025 = stablehlo.slice %1022 [1:2, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %1026 = stablehlo.reshape %1025 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %1027 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1028 = stablehlo.broadcast_in_dim %1027, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1029 = stablehlo.multiply %1024, %1024 : tensor<4x8xf32>
    %1030 = stablehlo.reduce(%1029 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1031 = stablehlo.divide %1030, %1028 : tensor<4xf32>
    %1032 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1033 = stablehlo.add %1031, %1032 : tensor<4xf32>
    %1034 = stablehlo.rsqrt %1033 : tensor<4xf32>
    %1035 = stablehlo.broadcast_in_dim %1034, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1036 = stablehlo.multiply %1024, %1035 : tensor<4x8xf32>
    %1037 = stablehlo.convert %1036 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1038 = stablehlo.convert %1037 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1039 = stablehlo.broadcast_in_dim %arg63, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1040 = stablehlo.multiply %1038, %1039 : tensor<4x8xf32>
    %1041 = stablehlo.convert %1040 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1042 = stablehlo.convert %1041 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1043 = stablehlo.convert %1042 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1044 = stablehlo.convert %arg60 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1045 = stablehlo.dot_general %1043, %1044, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1046 = stablehlo.convert %1045 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1047 = stablehlo.convert %1046 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1048 = stablehlo.convert %1047 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1049 = stablehlo.convert %arg61 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1050 = stablehlo.dot_general %1048, %1049, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %1051 = stablehlo.convert %1050 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1052 = stablehlo.convert %1051 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1053 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1054 = stablehlo.broadcast_in_dim %1053, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1055 = stablehlo.multiply %1052, %1052 : tensor<4x8xf32>
    %1056 = stablehlo.reduce(%1055 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1057 = stablehlo.divide %1056, %1054 : tensor<4xf32>
    %1058 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1059 = stablehlo.add %1057, %1058 : tensor<4xf32>
    %1060 = stablehlo.rsqrt %1059 : tensor<4xf32>
    %1061 = stablehlo.broadcast_in_dim %1060, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1062 = stablehlo.multiply %1052, %1061 : tensor<4x8xf32>
    %1063 = stablehlo.convert %1062 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1064 = stablehlo.convert %1063 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1065 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1066 = stablehlo.multiply %1064, %1065 : tensor<4x8xf32>
    %1067 = stablehlo.convert %1066 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1068 = stablehlo.convert %1067 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1069 = stablehlo.add %1042, %1068 : tensor<4x8xf32>
    %1070 = stablehlo.convert %1069 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1071 = stablehlo.convert %1070 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1072 = stablehlo.convert %1042 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1073 = stablehlo.convert %arg67 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1074 = stablehlo.dot_general %1072, %1073, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1075 = stablehlo.convert %1074 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1076 = stablehlo.convert %1075 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1077 = stablehlo.reshape %1076 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %1078 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %1079 = stablehlo.broadcast_in_dim %1078, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1080 = stablehlo.multiply %1077, %1077 : tensor<4x2x4xf32>
    %1081 = stablehlo.reduce(%1080 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %1082 = stablehlo.divide %1081, %1079 : tensor<4x2xf32>
    %1083 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1084 = stablehlo.add %1082, %1083 : tensor<4x2xf32>
    %1085 = stablehlo.rsqrt %1084 : tensor<4x2xf32>
    %1086 = stablehlo.broadcast_in_dim %1085, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %1087 = stablehlo.multiply %1077, %1086 : tensor<4x2x4xf32>
    %1088 = stablehlo.convert %1087 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1089 = stablehlo.convert %1088 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1090 = stablehlo.broadcast_in_dim %arg69, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %1091 = stablehlo.multiply %1089, %1090 : tensor<4x2x4xf32>
    %1092 = stablehlo.convert %1091 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1093 = stablehlo.convert %1092 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1094 = stablehlo.reshape %arg99 : (tensor<4xi32>) -> tensor<4x1xi32>
    %1095 = "stablehlo.gather"(%9, %1094) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %1096 = "stablehlo.gather"(%10, %1094) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %1097 = stablehlo.broadcast_in_dim %1095, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %1098 = stablehlo.broadcast_in_dim %1096, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %1099 = stablehlo.slice %1093 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %1100 = stablehlo.slice %1093 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %1101 = stablehlo.negate %1100 : tensor<4x2x2xf32>
    %1102 = stablehlo.concatenate %1101, %1099, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %1103 = stablehlo.multiply %1093, %1097 : tensor<4x2x4xf32>
    %1104 = stablehlo.multiply %1102, %1098 : tensor<4x2x4xf32>
    %1105 = stablehlo.add %1103, %1104 : tensor<4x2x4xf32>
    %1106 = stablehlo.convert %1105 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1107 = stablehlo.convert %1106 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1108 = stablehlo.slice %738 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1109 = stablehlo.slice %740 [0:1, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1110 = stablehlo.reshape %1108 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1111 = stablehlo.reshape %1109 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1112 = stablehlo.reshape %1107 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %1113 = stablehlo.dot_general %1112, %1110, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<4x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %1114 = stablehlo.convert %1113 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1115 = stablehlo.convert %1114 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1116 = stablehlo.convert %68 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %1117 = stablehlo.convert %1116 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %1118 = stablehlo.broadcast_in_dim %1117, dims = [1, 3] : (tensor<4x4xf32>) -> tensor<1x4x2x4xf32>
    %1119 = stablehlo.add %1115, %1118 : tensor<1x4x2x4xf32>
    %1120 = stablehlo.convert %1119 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1121 = stablehlo.convert %1120 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1122 = stablehlo.reduce(%1121 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %1123 = stablehlo.broadcast_in_dim %1122, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %1124 = stablehlo.subtract %1121, %1123 : tensor<1x4x2x4xf32>
    %1125 = stablehlo.exponential %1124 : tensor<1x4x2x4xf32>
    %1126 = stablehlo.reduce(%1125 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %1127 = stablehlo.broadcast_in_dim %1126, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %1128 = stablehlo.divide %1125, %1127 : tensor<1x4x2x4xf32>
    %1129 = stablehlo.convert %1128 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1130 = stablehlo.convert %1129 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1131 = stablehlo.dot_general %1130, %1111, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x4x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %1132 = stablehlo.transpose %1131, dims = [1, 0, 2, 3] : (tensor<1x4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %1133 = stablehlo.reshape %1132 : (tensor<4x1x2x4xf32>) -> tensor<4x8xf32>
    %1134 = stablehlo.convert %1133 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1135 = stablehlo.convert %1134 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1136 = stablehlo.convert %1135 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1137 = stablehlo.convert %arg68 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1138 = stablehlo.dot_general %1136, %1137, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1139 = stablehlo.convert %1138 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1140 = stablehlo.convert %1139 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1141 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1142 = stablehlo.broadcast_in_dim %1141, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1143 = stablehlo.multiply %1140, %1140 : tensor<4x8xf32>
    %1144 = stablehlo.reduce(%1143 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1145 = stablehlo.divide %1144, %1142 : tensor<4xf32>
    %1146 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1147 = stablehlo.add %1145, %1146 : tensor<4xf32>
    %1148 = stablehlo.rsqrt %1147 : tensor<4xf32>
    %1149 = stablehlo.broadcast_in_dim %1148, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1150 = stablehlo.multiply %1140, %1149 : tensor<4x8xf32>
    %1151 = stablehlo.convert %1150 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1152 = stablehlo.convert %1151 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1153 = stablehlo.broadcast_in_dim %arg64, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1154 = stablehlo.multiply %1152, %1153 : tensor<4x8xf32>
    %1155 = stablehlo.convert %1154 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1156 = stablehlo.convert %1155 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1157 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1158 = stablehlo.add %1024, %1156 : tensor<4x8xf32>
    %1159 = stablehlo.convert %1158 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1160 = stablehlo.convert %1159 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1161 = stablehlo.add %1160, %1071 : tensor<4x8xf32>
    %1162 = stablehlo.convert %1161 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1163 = stablehlo.convert %1162 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1164 = stablehlo.multiply %1163, %1157 : tensor<4x8xf32>
    %1165 = stablehlo.convert %1164 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1166 = stablehlo.convert %1165 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1167 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1168 = stablehlo.broadcast_in_dim %1167, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1169 = stablehlo.multiply %1166, %1166 : tensor<4x8xf32>
    %1170 = stablehlo.reduce(%1169 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1171 = stablehlo.divide %1170, %1168 : tensor<4xf32>
    %1172 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1173 = stablehlo.add %1171, %1172 : tensor<4xf32>
    %1174 = stablehlo.rsqrt %1173 : tensor<4xf32>
    %1175 = stablehlo.broadcast_in_dim %1174, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1176 = stablehlo.multiply %1166, %1175 : tensor<4x8xf32>
    %1177 = stablehlo.convert %1176 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1178 = stablehlo.convert %1177 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1179 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1180 = stablehlo.multiply %1178, %1179 : tensor<4x8xf32>
    %1181 = stablehlo.convert %1180 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1182 = stablehlo.convert %1181 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1183 = stablehlo.convert %1182 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1184 = stablehlo.convert %arg70 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1185 = stablehlo.dot_general %1183, %1184, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %1186 = stablehlo.convert %1185 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1187 = stablehlo.convert %1186 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1188 = stablehlo.convert %1182 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1189 = stablehlo.convert %arg71 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1190 = stablehlo.dot_general %1188, %1189, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %1191 = stablehlo.convert %1190 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1192 = stablehlo.convert %1191 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1193 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1194 = stablehlo.broadcast_in_dim %1193, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1195 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1196 = stablehlo.broadcast_in_dim %1195, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1197 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1198 = stablehlo.broadcast_in_dim %1197, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1199 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1200 = stablehlo.broadcast_in_dim %1199, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1201 = stablehlo.multiply %1187, %1187 : tensor<4x12xf32>
    %1202 = stablehlo.multiply %1201, %1187 : tensor<4x12xf32>
    %1203 = stablehlo.multiply %1196, %1202 : tensor<4x12xf32>
    %1204 = stablehlo.add %1187, %1203 : tensor<4x12xf32>
    %1205 = stablehlo.multiply %1194, %1204 : tensor<4x12xf32>
    %1206 = stablehlo.tanh %1205 : tensor<4x12xf32>
    %1207 = stablehlo.multiply %1198, %1187 : tensor<4x12xf32>
    %1208 = stablehlo.add %1200, %1206 : tensor<4x12xf32>
    %1209 = stablehlo.multiply %1207, %1208 : tensor<4x12xf32>
    %1210 = stablehlo.multiply %1209, %1192 : tensor<4x12xf32>
    %1211 = stablehlo.convert %1210 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1212 = stablehlo.convert %1211 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1213 = stablehlo.convert %1212 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1214 = stablehlo.convert %arg72 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %1215 = stablehlo.dot_general %1213, %1214, contracting_dims = [1] x [1] : (tensor<4x12xbf16>, tensor<8x12xbf16>) -> tensor<4x8xf32>
    %1216 = stablehlo.convert %1215 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1217 = stablehlo.convert %1216 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1218 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1219 = stablehlo.broadcast_in_dim %1218, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1220 = stablehlo.multiply %1217, %1217 : tensor<4x8xf32>
    %1221 = stablehlo.reduce(%1220 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1222 = stablehlo.divide %1221, %1219 : tensor<4xf32>
    %1223 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1224 = stablehlo.add %1222, %1223 : tensor<4xf32>
    %1225 = stablehlo.rsqrt %1224 : tensor<4xf32>
    %1226 = stablehlo.broadcast_in_dim %1225, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1227 = stablehlo.multiply %1217, %1226 : tensor<4x8xf32>
    %1228 = stablehlo.convert %1227 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1229 = stablehlo.convert %1228 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1230 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1231 = stablehlo.multiply %1229, %1230 : tensor<4x8xf32>
    %1232 = stablehlo.convert %1231 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1233 = stablehlo.convert %1232 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1234 = stablehlo.add %1166, %1233 : tensor<4x8xf32>
    %1235 = stablehlo.convert %1234 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1236 = stablehlo.convert %1235 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1237 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1238 = stablehlo.broadcast_in_dim %1237, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1239 = stablehlo.multiply %1236, %1236 : tensor<4x8xf32>
    %1240 = stablehlo.reduce(%1239 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1241 = stablehlo.divide %1240, %1238 : tensor<4xf32>
    %1242 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1243 = stablehlo.add %1241, %1242 : tensor<4xf32>
    %1244 = stablehlo.rsqrt %1243 : tensor<4xf32>
    %1245 = stablehlo.broadcast_in_dim %1244, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1246 = stablehlo.multiply %1236, %1245 : tensor<4x8xf32>
    %1247 = stablehlo.convert %1246 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1248 = stablehlo.convert %1247 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1249 = stablehlo.broadcast_in_dim %arg58, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1250 = stablehlo.multiply %1248, %1249 : tensor<4x8xf32>
    %1251 = stablehlo.convert %1250 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1252 = stablehlo.convert %1251 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1253 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1254 = stablehlo.divide %1252, %1253 : tensor<4x8xf32>
    %1255 = stablehlo.convert %1254 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1256 = stablehlo.convert %1255 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1257 = stablehlo.convert %1256 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1258 = stablehlo.convert %arg57 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1259 = stablehlo.dot_general %1257, %1258, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1260 = stablehlo.convert %1259 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1261 = stablehlo.convert %1260 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1262 = stablehlo.tanh %1261 : tensor<4x2xf32>
    %1263 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1264 = stablehlo.broadcast_in_dim %1263, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1265 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1266 = stablehlo.broadcast_in_dim %1265, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1267 = stablehlo.compare GT, %arg56, %1264, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1268 = stablehlo.select %1267, %1264, %arg56 : tensor<2x2xi1>, tensor<2x2xf32>
    %1269 = stablehlo.compare LT, %1268, %1266, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1270 = stablehlo.select %1269, %1266, %1268 : tensor<2x2xi1>, tensor<2x2xf32>
    %1271 = stablehlo.dot_general %1262, %1270, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
    %1272 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1273 = stablehlo.add %1271, %1272 : tensor<4x2xf32>
    %1274 = stablehlo.subtract %1236, %1024 : tensor<4x8xf32>
    %1275 = stablehlo.convert %1274 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1276 = stablehlo.convert %1275 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1277 = stablehlo.slice %1273 [0:4, 0:1] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %1278 = stablehlo.broadcast_in_dim %1277, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %1279 = stablehlo.multiply %1276, %1278 : tensor<4x8xf32>
    %1280 = stablehlo.convert %1279 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1281 = stablehlo.convert %1280 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1282 = stablehlo.add %1024, %1281 : tensor<4x8xf32>
    %1283 = stablehlo.convert %1282 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1284 = stablehlo.convert %1283 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1285 = stablehlo.slice %1273 [0:4, 1:2] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %1286 = stablehlo.broadcast_in_dim %1285, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %1287 = stablehlo.multiply %1276, %1286 : tensor<4x8xf32>
    %1288 = stablehlo.convert %1287 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1289 = stablehlo.convert %1288 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1290 = stablehlo.add %1026, %1289 : tensor<4x8xf32>
    %1291 = stablehlo.convert %1290 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1292 = stablehlo.convert %1291 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1293 = stablehlo.broadcast_in_dim %arg55, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1294 = stablehlo.multiply %1284, %1293 : tensor<4x8xf32>
    %1295 = stablehlo.convert %1294 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1296 = stablehlo.convert %1295 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1297 = stablehlo.slice %14 [0:4, 2:3, 0:2] : (tensor<4x4x2xf32>) -> tensor<4x1x2xf32>
    %1298 = stablehlo.reshape %1297 : (tensor<4x1x2xf32>) -> tensor<4x2xf32>
    %1299 = stablehlo.convert %1296 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1300 = stablehlo.convert %arg73 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1301 = stablehlo.dot_general %1299, %1300, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1302 = stablehlo.convert %1301 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1303 = stablehlo.convert %1302 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1304 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1305 = stablehlo.broadcast_in_dim %1304, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1306 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1307 = stablehlo.broadcast_in_dim %1306, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1308 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1309 = stablehlo.broadcast_in_dim %1308, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1310 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1311 = stablehlo.broadcast_in_dim %1310, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1312 = stablehlo.multiply %1303, %1303 : tensor<4x2xf32>
    %1313 = stablehlo.multiply %1312, %1303 : tensor<4x2xf32>
    %1314 = stablehlo.multiply %1307, %1313 : tensor<4x2xf32>
    %1315 = stablehlo.add %1303, %1314 : tensor<4x2xf32>
    %1316 = stablehlo.multiply %1305, %1315 : tensor<4x2xf32>
    %1317 = stablehlo.tanh %1316 : tensor<4x2xf32>
    %1318 = stablehlo.multiply %1309, %1303 : tensor<4x2xf32>
    %1319 = stablehlo.add %1311, %1317 : tensor<4x2xf32>
    %1320 = stablehlo.multiply %1318, %1319 : tensor<4x2xf32>
    %1321 = stablehlo.multiply %1320, %1298 : tensor<4x2xf32>
    %1322 = stablehlo.convert %1321 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1323 = stablehlo.convert %1322 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1324 = stablehlo.convert %1323 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1325 = stablehlo.convert %arg74 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1326 = stablehlo.dot_general %1324, %1325, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %1327 = stablehlo.convert %1326 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1328 = stablehlo.convert %1327 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1329 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1330 = stablehlo.broadcast_in_dim %1329, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1331 = stablehlo.multiply %1328, %1328 : tensor<4x8xf32>
    %1332 = stablehlo.reduce(%1331 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1333 = stablehlo.divide %1332, %1330 : tensor<4xf32>
    %1334 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1335 = stablehlo.add %1333, %1334 : tensor<4xf32>
    %1336 = stablehlo.rsqrt %1335 : tensor<4xf32>
    %1337 = stablehlo.broadcast_in_dim %1336, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1338 = stablehlo.multiply %1328, %1337 : tensor<4x8xf32>
    %1339 = stablehlo.convert %1338 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1340 = stablehlo.convert %1339 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1341 = stablehlo.broadcast_in_dim %arg75, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1342 = stablehlo.multiply %1340, %1341 : tensor<4x8xf32>
    %1343 = stablehlo.convert %1342 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1344 = stablehlo.convert %1343 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1345 = stablehlo.add %1292, %1344 : tensor<4x8xf32>
    %1346 = stablehlo.convert %1345 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1347 = stablehlo.convert %1346 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1348 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1349 = stablehlo.broadcast_in_dim %1348, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1350 = stablehlo.multiply %1284, %1284 : tensor<4x8xf32>
    %1351 = stablehlo.reduce(%1350 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1352 = stablehlo.divide %1351, %1349 : tensor<4xf32>
    %1353 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1354 = stablehlo.add %1352, %1353 : tensor<4xf32>
    %1355 = stablehlo.rsqrt %1354 : tensor<4xf32>
    %1356 = stablehlo.broadcast_in_dim %1355, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1357 = stablehlo.multiply %1284, %1356 : tensor<4x8xf32>
    %1358 = stablehlo.convert %1357 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1359 = stablehlo.convert %1358 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1360 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1361 = stablehlo.multiply %1359, %1360 : tensor<4x8xf32>
    %1362 = stablehlo.convert %1361 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1363 = stablehlo.convert %1362 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1364 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1365 = stablehlo.divide %1363, %1364 : tensor<4x8xf32>
    %1366 = stablehlo.convert %1365 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1367 = stablehlo.convert %1366 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1368 = stablehlo.convert %1367 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1369 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1370 = stablehlo.dot_general %1368, %1369, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1371 = stablehlo.convert %1370 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1372 = stablehlo.convert %1371 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1373 = stablehlo.tanh %1372 : tensor<4x2xf32>
    %1374 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1375 = stablehlo.broadcast_in_dim %1374, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1376 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1377 = stablehlo.broadcast_in_dim %1376, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1378 = stablehlo.compare GT, %arg80, %1375, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1379 = stablehlo.select %1378, %1375, %arg80 : tensor<4x2xi1>, tensor<4x2xf32>
    %1380 = stablehlo.compare LT, %1379, %1377, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %1381 = stablehlo.select %1380, %1377, %1379 : tensor<4x2xi1>, tensor<4x2xf32>
    %1382 = stablehlo.dot_general %1373, %1381, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
    %1383 = stablehlo.reshape %1382 : (tensor<4x4xf32>) -> tensor<4x2x2xf32>
    %1384 = stablehlo.transpose %1383, dims = [0, 2, 1] : (tensor<4x2x2xf32>) -> tensor<4x2x2xf32>
    %1385 = stablehlo.reshape %1284 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1386 = stablehlo.reshape %1347 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1387 = stablehlo.concatenate %1385, %1386, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %1388 = stablehlo.transpose %1387, dims = [1, 2, 0] : (tensor<2x4x8xf32>) -> tensor<4x8x2xf32>
    %1389 = stablehlo.dot_general %1388, %1384, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<4x8x2xf32>, tensor<4x2x2xf32>) -> tensor<4x8x2xf32>
    %1390 = stablehlo.transpose %1389, dims = [2, 0, 1] : (tensor<4x8x2xf32>) -> tensor<2x4x8xf32>
    %1391 = stablehlo.add %1387, %1390 : tensor<2x4x8xf32>
    %1392 = stablehlo.convert %1391 : (tensor<2x4x8xf32>) -> tensor<2x4x8xbf16>
    %1393 = stablehlo.convert %1392 : (tensor<2x4x8xbf16>) -> tensor<2x4x8xf32>
    %1394 = stablehlo.slice %1393 [0:1, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %1395 = stablehlo.reshape %1394 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %1396 = stablehlo.slice %1393 [1:2, 0:4, 0:8] : (tensor<2x4x8xf32>) -> tensor<1x4x8xf32>
    %1397 = stablehlo.reshape %1396 : (tensor<1x4x8xf32>) -> tensor<4x8xf32>
    %1398 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1399 = stablehlo.broadcast_in_dim %1398, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1400 = stablehlo.multiply %1395, %1395 : tensor<4x8xf32>
    %1401 = stablehlo.reduce(%1400 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1402 = stablehlo.divide %1401, %1399 : tensor<4xf32>
    %1403 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1404 = stablehlo.add %1402, %1403 : tensor<4xf32>
    %1405 = stablehlo.rsqrt %1404 : tensor<4xf32>
    %1406 = stablehlo.broadcast_in_dim %1405, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1407 = stablehlo.multiply %1395, %1406 : tensor<4x8xf32>
    %1408 = stablehlo.convert %1407 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1409 = stablehlo.convert %1408 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1410 = stablehlo.broadcast_in_dim %arg84, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1411 = stablehlo.multiply %1409, %1410 : tensor<4x8xf32>
    %1412 = stablehlo.convert %1411 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1413 = stablehlo.convert %1412 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1414 = stablehlo.convert %1413 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1415 = stablehlo.convert %arg81 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1416 = stablehlo.dot_general %1414, %1415, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1417 = stablehlo.convert %1416 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1418 = stablehlo.convert %1417 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1419 = stablehlo.convert %1418 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1420 = stablehlo.convert %arg82 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1421 = stablehlo.dot_general %1419, %1420, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %1422 = stablehlo.convert %1421 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1423 = stablehlo.convert %1422 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1424 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1425 = stablehlo.broadcast_in_dim %1424, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1426 = stablehlo.multiply %1423, %1423 : tensor<4x8xf32>
    %1427 = stablehlo.reduce(%1426 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1428 = stablehlo.divide %1427, %1425 : tensor<4xf32>
    %1429 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1430 = stablehlo.add %1428, %1429 : tensor<4xf32>
    %1431 = stablehlo.rsqrt %1430 : tensor<4xf32>
    %1432 = stablehlo.broadcast_in_dim %1431, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1433 = stablehlo.multiply %1423, %1432 : tensor<4x8xf32>
    %1434 = stablehlo.convert %1433 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1435 = stablehlo.convert %1434 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1436 = stablehlo.broadcast_in_dim %arg83, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1437 = stablehlo.multiply %1435, %1436 : tensor<4x8xf32>
    %1438 = stablehlo.convert %1437 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1439 = stablehlo.convert %1438 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1440 = stablehlo.add %1413, %1439 : tensor<4x8xf32>
    %1441 = stablehlo.convert %1440 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1442 = stablehlo.convert %1441 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1443 = stablehlo.convert %1413 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1444 = stablehlo.convert %arg88 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1445 = stablehlo.dot_general %1443, %1444, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1446 = stablehlo.convert %1445 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1447 = stablehlo.convert %1446 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1448 = stablehlo.reshape %1447 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %1449 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %1450 = stablehlo.broadcast_in_dim %1449, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1451 = stablehlo.multiply %1448, %1448 : tensor<4x2x4xf32>
    %1452 = stablehlo.reduce(%1451 init: %1) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %1453 = stablehlo.divide %1452, %1450 : tensor<4x2xf32>
    %1454 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1455 = stablehlo.add %1453, %1454 : tensor<4x2xf32>
    %1456 = stablehlo.rsqrt %1455 : tensor<4x2xf32>
    %1457 = stablehlo.broadcast_in_dim %1456, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %1458 = stablehlo.multiply %1448, %1457 : tensor<4x2x4xf32>
    %1459 = stablehlo.convert %1458 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1460 = stablehlo.convert %1459 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1461 = stablehlo.broadcast_in_dim %arg90, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %1462 = stablehlo.multiply %1460, %1461 : tensor<4x2x4xf32>
    %1463 = stablehlo.convert %1462 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1464 = stablehlo.convert %1463 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1465 = stablehlo.reshape %arg99 : (tensor<4xi32>) -> tensor<4x1xi32>
    %1466 = "stablehlo.gather"(%7, %1465) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %1467 = "stablehlo.gather"(%8, %1465) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>}> : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
    %1468 = stablehlo.broadcast_in_dim %1466, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %1469 = stablehlo.broadcast_in_dim %1467, dims = [0, 2] : (tensor<4x4xf32>) -> tensor<4x2x4xf32>
    %1470 = stablehlo.slice %1464 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %1471 = stablehlo.slice %1464 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %1472 = stablehlo.negate %1471 : tensor<4x2x2xf32>
    %1473 = stablehlo.concatenate %1472, %1470, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %1474 = stablehlo.multiply %1464, %1468 : tensor<4x2x4xf32>
    %1475 = stablehlo.multiply %1473, %1469 : tensor<4x2x4xf32>
    %1476 = stablehlo.add %1474, %1475 : tensor<4x2x4xf32>
    %1477 = stablehlo.convert %1476 : (tensor<4x2x4xf32>) -> tensor<4x2x4xbf16>
    %1478 = stablehlo.convert %1477 : (tensor<4x2x4xbf16>) -> tensor<4x2x4xf32>
    %1479 = stablehlo.slice %738 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1480 = stablehlo.slice %740 [1:2, 0:4, 0:1, 0:4] : (tensor<2x4x1x4xf32>) -> tensor<1x4x1x4xf32>
    %1481 = stablehlo.reshape %1479 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1482 = stablehlo.reshape %1480 : (tensor<1x4x1x4xf32>) -> tensor<4x1x4xf32>
    %1483 = stablehlo.reshape %1478 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %1484 = stablehlo.dot_general %1483, %1481, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<4x1x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %1485 = stablehlo.convert %1484 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1486 = stablehlo.convert %1485 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1487 = stablehlo.convert %arg101 : (tensor<4x4xf32>) -> tensor<4x4xbf16>
    %1488 = stablehlo.convert %1487 : (tensor<4x4xbf16>) -> tensor<4x4xf32>
    %1489 = stablehlo.broadcast_in_dim %1488, dims = [1, 3] : (tensor<4x4xf32>) -> tensor<1x4x2x4xf32>
    %1490 = stablehlo.add %1486, %1489 : tensor<1x4x2x4xf32>
    %1491 = stablehlo.convert %1490 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1492 = stablehlo.convert %1491 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1493 = stablehlo.reduce(%1492 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %1494 = stablehlo.broadcast_in_dim %1493, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %1495 = stablehlo.subtract %1492, %1494 : tensor<1x4x2x4xf32>
    %1496 = stablehlo.exponential %1495 : tensor<1x4x2x4xf32>
    %1497 = stablehlo.reduce(%1496 init: %1) applies stablehlo.add across dimensions = [3] : (tensor<1x4x2x4xf32>, tensor<f32>) -> tensor<1x4x2xf32>
    %1498 = stablehlo.broadcast_in_dim %1497, dims = [0, 1, 2] : (tensor<1x4x2xf32>) -> tensor<1x4x2x4xf32>
    %1499 = stablehlo.divide %1496, %1498 : tensor<1x4x2x4xf32>
    %1500 = stablehlo.convert %1499 : (tensor<1x4x2x4xf32>) -> tensor<1x4x2x4xbf16>
    %1501 = stablehlo.convert %1500 : (tensor<1x4x2x4xbf16>) -> tensor<1x4x2x4xf32>
    %1502 = stablehlo.dot_general %1501, %1482, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x4x2x4xf32>, tensor<4x1x4xf32>) -> tensor<1x4x2x4xf32>
    %1503 = stablehlo.transpose %1502, dims = [1, 0, 2, 3] : (tensor<1x4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %1504 = stablehlo.reshape %1503 : (tensor<4x1x2x4xf32>) -> tensor<4x8xf32>
    %1505 = stablehlo.convert %1504 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1506 = stablehlo.convert %1505 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1507 = stablehlo.convert %1506 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1508 = stablehlo.convert %arg89 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1509 = stablehlo.dot_general %1507, %1508, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1510 = stablehlo.convert %1509 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1511 = stablehlo.convert %1510 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1512 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1513 = stablehlo.broadcast_in_dim %1512, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1514 = stablehlo.multiply %1511, %1511 : tensor<4x8xf32>
    %1515 = stablehlo.reduce(%1514 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1516 = stablehlo.divide %1515, %1513 : tensor<4xf32>
    %1517 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1518 = stablehlo.add %1516, %1517 : tensor<4xf32>
    %1519 = stablehlo.rsqrt %1518 : tensor<4xf32>
    %1520 = stablehlo.broadcast_in_dim %1519, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1521 = stablehlo.multiply %1511, %1520 : tensor<4x8xf32>
    %1522 = stablehlo.convert %1521 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1523 = stablehlo.convert %1522 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1524 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1525 = stablehlo.multiply %1523, %1524 : tensor<4x8xf32>
    %1526 = stablehlo.convert %1525 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1527 = stablehlo.convert %1526 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1528 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1529 = stablehlo.add %1395, %1527 : tensor<4x8xf32>
    %1530 = stablehlo.convert %1529 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1531 = stablehlo.convert %1530 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1532 = stablehlo.add %1531, %1442 : tensor<4x8xf32>
    %1533 = stablehlo.convert %1532 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1534 = stablehlo.convert %1533 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1535 = stablehlo.multiply %1534, %1528 : tensor<4x8xf32>
    %1536 = stablehlo.convert %1535 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1537 = stablehlo.convert %1536 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1538 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1539 = stablehlo.broadcast_in_dim %1538, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1540 = stablehlo.multiply %1537, %1537 : tensor<4x8xf32>
    %1541 = stablehlo.reduce(%1540 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1542 = stablehlo.divide %1541, %1539 : tensor<4xf32>
    %1543 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1544 = stablehlo.add %1542, %1543 : tensor<4xf32>
    %1545 = stablehlo.rsqrt %1544 : tensor<4xf32>
    %1546 = stablehlo.broadcast_in_dim %1545, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1547 = stablehlo.multiply %1537, %1546 : tensor<4x8xf32>
    %1548 = stablehlo.convert %1547 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1549 = stablehlo.convert %1548 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1550 = stablehlo.broadcast_in_dim %arg86, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1551 = stablehlo.multiply %1549, %1550 : tensor<4x8xf32>
    %1552 = stablehlo.convert %1551 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1553 = stablehlo.convert %1552 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1554 = stablehlo.convert %1553 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1555 = stablehlo.convert %arg91 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1556 = stablehlo.dot_general %1554, %1555, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %1557 = stablehlo.convert %1556 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1558 = stablehlo.convert %1557 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1559 = stablehlo.convert %1553 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1560 = stablehlo.convert %arg92 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1561 = stablehlo.dot_general %1559, %1560, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<12x8xbf16>) -> tensor<4x12xf32>
    %1562 = stablehlo.convert %1561 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1563 = stablehlo.convert %1562 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1564 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1565 = stablehlo.broadcast_in_dim %1564, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1566 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1567 = stablehlo.broadcast_in_dim %1566, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1568 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1569 = stablehlo.broadcast_in_dim %1568, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1570 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1571 = stablehlo.broadcast_in_dim %1570, dims = [] : (tensor<f32>) -> tensor<4x12xf32>
    %1572 = stablehlo.multiply %1558, %1558 : tensor<4x12xf32>
    %1573 = stablehlo.multiply %1572, %1558 : tensor<4x12xf32>
    %1574 = stablehlo.multiply %1567, %1573 : tensor<4x12xf32>
    %1575 = stablehlo.add %1558, %1574 : tensor<4x12xf32>
    %1576 = stablehlo.multiply %1565, %1575 : tensor<4x12xf32>
    %1577 = stablehlo.tanh %1576 : tensor<4x12xf32>
    %1578 = stablehlo.multiply %1569, %1558 : tensor<4x12xf32>
    %1579 = stablehlo.add %1571, %1577 : tensor<4x12xf32>
    %1580 = stablehlo.multiply %1578, %1579 : tensor<4x12xf32>
    %1581 = stablehlo.multiply %1580, %1563 : tensor<4x12xf32>
    %1582 = stablehlo.convert %1581 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1583 = stablehlo.convert %1582 : (tensor<4x12xbf16>) -> tensor<4x12xf32>
    %1584 = stablehlo.convert %1583 : (tensor<4x12xf32>) -> tensor<4x12xbf16>
    %1585 = stablehlo.convert %arg93 : (tensor<8x12xf32>) -> tensor<8x12xbf16>
    %1586 = stablehlo.dot_general %1584, %1585, contracting_dims = [1] x [1] : (tensor<4x12xbf16>, tensor<8x12xbf16>) -> tensor<4x8xf32>
    %1587 = stablehlo.convert %1586 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1588 = stablehlo.convert %1587 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1589 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1590 = stablehlo.broadcast_in_dim %1589, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1591 = stablehlo.multiply %1588, %1588 : tensor<4x8xf32>
    %1592 = stablehlo.reduce(%1591 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1593 = stablehlo.divide %1592, %1590 : tensor<4xf32>
    %1594 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1595 = stablehlo.add %1593, %1594 : tensor<4xf32>
    %1596 = stablehlo.rsqrt %1595 : tensor<4xf32>
    %1597 = stablehlo.broadcast_in_dim %1596, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1598 = stablehlo.multiply %1588, %1597 : tensor<4x8xf32>
    %1599 = stablehlo.convert %1598 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1600 = stablehlo.convert %1599 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1601 = stablehlo.broadcast_in_dim %arg87, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1602 = stablehlo.multiply %1600, %1601 : tensor<4x8xf32>
    %1603 = stablehlo.convert %1602 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1604 = stablehlo.convert %1603 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1605 = stablehlo.add %1537, %1604 : tensor<4x8xf32>
    %1606 = stablehlo.convert %1605 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1607 = stablehlo.convert %1606 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1608 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1609 = stablehlo.broadcast_in_dim %1608, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1610 = stablehlo.multiply %1607, %1607 : tensor<4x8xf32>
    %1611 = stablehlo.reduce(%1610 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1612 = stablehlo.divide %1611, %1609 : tensor<4xf32>
    %1613 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1614 = stablehlo.add %1612, %1613 : tensor<4xf32>
    %1615 = stablehlo.rsqrt %1614 : tensor<4xf32>
    %1616 = stablehlo.broadcast_in_dim %1615, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1617 = stablehlo.multiply %1607, %1616 : tensor<4x8xf32>
    %1618 = stablehlo.convert %1617 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1619 = stablehlo.convert %1618 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1620 = stablehlo.broadcast_in_dim %arg79, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1621 = stablehlo.multiply %1619, %1620 : tensor<4x8xf32>
    %1622 = stablehlo.convert %1621 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1623 = stablehlo.convert %1622 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1624 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1625 = stablehlo.divide %1623, %1624 : tensor<4x8xf32>
    %1626 = stablehlo.convert %1625 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1627 = stablehlo.convert %1626 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1628 = stablehlo.convert %1627 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1629 = stablehlo.convert %arg78 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1630 = stablehlo.dot_general %1628, %1629, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1631 = stablehlo.convert %1630 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1632 = stablehlo.convert %1631 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1633 = stablehlo.tanh %1632 : tensor<4x2xf32>
    %1634 = stablehlo.constant dense<0x42F00000> : tensor<f32>
    %1635 = stablehlo.broadcast_in_dim %1634, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1636 = stablehlo.constant dense<0xC2F00000> : tensor<f32>
    %1637 = stablehlo.broadcast_in_dim %1636, dims = [] : (tensor<f32>) -> tensor<2x2xf32>
    %1638 = stablehlo.compare GT, %arg77, %1635, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1639 = stablehlo.select %1638, %1635, %arg77 : tensor<2x2xi1>, tensor<2x2xf32>
    %1640 = stablehlo.compare LT, %1639, %1637, FLOAT : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xi1>
    %1641 = stablehlo.select %1640, %1637, %1639 : tensor<2x2xi1>, tensor<2x2xf32>
    %1642 = stablehlo.dot_general %1633, %1641, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
    %1643 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1644 = stablehlo.add %1642, %1643 : tensor<4x2xf32>
    %1645 = stablehlo.subtract %1607, %1395 : tensor<4x8xf32>
    %1646 = stablehlo.convert %1645 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1647 = stablehlo.convert %1646 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1648 = stablehlo.slice %1644 [0:4, 0:1] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %1649 = stablehlo.broadcast_in_dim %1648, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %1650 = stablehlo.multiply %1647, %1649 : tensor<4x8xf32>
    %1651 = stablehlo.convert %1650 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1652 = stablehlo.convert %1651 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1653 = stablehlo.add %1395, %1652 : tensor<4x8xf32>
    %1654 = stablehlo.convert %1653 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1655 = stablehlo.convert %1654 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1656 = stablehlo.slice %1644 [0:4, 1:2] : (tensor<4x2xf32>) -> tensor<4x1xf32>
    %1657 = stablehlo.broadcast_in_dim %1656, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x8xf32>
    %1658 = stablehlo.multiply %1647, %1657 : tensor<4x8xf32>
    %1659 = stablehlo.convert %1658 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1660 = stablehlo.convert %1659 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1661 = stablehlo.add %1397, %1660 : tensor<4x8xf32>
    %1662 = stablehlo.convert %1661 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1663 = stablehlo.convert %1662 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1664 = stablehlo.broadcast_in_dim %arg76, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1665 = stablehlo.multiply %1655, %1664 : tensor<4x8xf32>
    %1666 = stablehlo.convert %1665 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1667 = stablehlo.convert %1666 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1668 = stablehlo.slice %14 [0:4, 3:4, 0:2] : (tensor<4x4x2xf32>) -> tensor<4x1x2xf32>
    %1669 = stablehlo.reshape %1668 : (tensor<4x1x2xf32>) -> tensor<4x2xf32>
    %1670 = stablehlo.convert %1667 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1671 = stablehlo.convert %arg94 : (tensor<2x8xf32>) -> tensor<2x8xbf16>
    %1672 = stablehlo.dot_general %1670, %1671, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<2x8xbf16>) -> tensor<4x2xf32>
    %1673 = stablehlo.convert %1672 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1674 = stablehlo.convert %1673 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1675 = stablehlo.constant dense<0x3F4C4229> : tensor<f32>
    %1676 = stablehlo.broadcast_in_dim %1675, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1677 = stablehlo.constant dense<0x3D372713> : tensor<f32>
    %1678 = stablehlo.broadcast_in_dim %1677, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1679 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1680 = stablehlo.broadcast_in_dim %1679, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1681 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1682 = stablehlo.broadcast_in_dim %1681, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %1683 = stablehlo.multiply %1674, %1674 : tensor<4x2xf32>
    %1684 = stablehlo.multiply %1683, %1674 : tensor<4x2xf32>
    %1685 = stablehlo.multiply %1678, %1684 : tensor<4x2xf32>
    %1686 = stablehlo.add %1674, %1685 : tensor<4x2xf32>
    %1687 = stablehlo.multiply %1676, %1686 : tensor<4x2xf32>
    %1688 = stablehlo.tanh %1687 : tensor<4x2xf32>
    %1689 = stablehlo.multiply %1680, %1674 : tensor<4x2xf32>
    %1690 = stablehlo.add %1682, %1688 : tensor<4x2xf32>
    %1691 = stablehlo.multiply %1689, %1690 : tensor<4x2xf32>
    %1692 = stablehlo.multiply %1691, %1669 : tensor<4x2xf32>
    %1693 = stablehlo.convert %1692 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1694 = stablehlo.convert %1693 : (tensor<4x2xbf16>) -> tensor<4x2xf32>
    %1695 = stablehlo.convert %1694 : (tensor<4x2xf32>) -> tensor<4x2xbf16>
    %1696 = stablehlo.convert %arg95 : (tensor<8x2xf32>) -> tensor<8x2xbf16>
    %1697 = stablehlo.dot_general %1695, %1696, contracting_dims = [1] x [1] : (tensor<4x2xbf16>, tensor<8x2xbf16>) -> tensor<4x8xf32>
    %1698 = stablehlo.convert %1697 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1699 = stablehlo.convert %1698 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1700 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1701 = stablehlo.broadcast_in_dim %1700, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1702 = stablehlo.multiply %1699, %1699 : tensor<4x8xf32>
    %1703 = stablehlo.reduce(%1702 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1704 = stablehlo.divide %1703, %1701 : tensor<4xf32>
    %1705 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1706 = stablehlo.add %1704, %1705 : tensor<4xf32>
    %1707 = stablehlo.rsqrt %1706 : tensor<4xf32>
    %1708 = stablehlo.broadcast_in_dim %1707, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1709 = stablehlo.multiply %1699, %1708 : tensor<4x8xf32>
    %1710 = stablehlo.convert %1709 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1711 = stablehlo.convert %1710 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1712 = stablehlo.broadcast_in_dim %arg96, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1713 = stablehlo.multiply %1711, %1712 : tensor<4x8xf32>
    %1714 = stablehlo.convert %1713 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1715 = stablehlo.convert %1714 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1716 = stablehlo.add %1663, %1715 : tensor<4x8xf32>
    %1717 = stablehlo.convert %1716 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1718 = stablehlo.convert %1717 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1719 = stablehlo.multiply %1655, %1655 : tensor<4x8xf32>
    %1720 = stablehlo.convert %1719 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1721 = stablehlo.convert %1720 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1722 = stablehlo.reduce(%1721 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1723 = stablehlo.convert %1722 : (tensor<4xf32>) -> tensor<4xbf16>
    %1724 = stablehlo.convert %1723 : (tensor<4xbf16>) -> tensor<4xf32>
    %1725 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1726 = stablehlo.divide %1724, %1725 : tensor<4xf32>
    %1727 = stablehlo.convert %1726 : (tensor<4xf32>) -> tensor<4xbf16>
    %1728 = stablehlo.convert %1727 : (tensor<4xbf16>) -> tensor<4xf32>
    %1729 = stablehlo.sqrt %1728 : tensor<4xf32>
    %1730 = stablehlo.convert %1729 : (tensor<4xf32>) -> tensor<4xbf16>
    %1731 = stablehlo.convert %1730 : (tensor<4xbf16>) -> tensor<4xf32>
    %1732 = stablehlo.convert %1718 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1733 = stablehlo.convert %arg6 : (tensor<8x8xf32>) -> tensor<8x8xbf16>
    %1734 = stablehlo.dot_general %1732, %1733, contracting_dims = [1] x [1] : (tensor<4x8xbf16>, tensor<8x8xbf16>) -> tensor<4x8xf32>
    %1735 = stablehlo.convert %1734 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1736 = stablehlo.convert %1735 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1737 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1738 = stablehlo.broadcast_in_dim %1737, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1739 = stablehlo.multiply %1736, %1736 : tensor<4x8xf32>
    %1740 = stablehlo.convert %1739 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1741 = stablehlo.convert %1740 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1742 = stablehlo.reduce(%1741 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1743 = stablehlo.convert %1742 : (tensor<4xf32>) -> tensor<4xbf16>
    %1744 = stablehlo.convert %1743 : (tensor<4xbf16>) -> tensor<4xf32>
    %1745 = stablehlo.divide %1744, %1738 : tensor<4xf32>
    %1746 = stablehlo.convert %1745 : (tensor<4xf32>) -> tensor<4xbf16>
    %1747 = stablehlo.convert %1746 : (tensor<4xbf16>) -> tensor<4xf32>
    %1748 = stablehlo.sqrt %1747 : tensor<4xf32>
    %1749 = stablehlo.convert %1748 : (tensor<4xf32>) -> tensor<4xbf16>
    %1750 = stablehlo.convert %1749 : (tensor<4xbf16>) -> tensor<4xf32>
    %1751 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1752 = stablehlo.compare GT, %1750, %1751, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
    %1753 = stablehlo.select %1752, %1750, %1751 : tensor<4xi1>, tensor<4xf32>
    %1754 = stablehlo.convert %1753 : (tensor<4xf32>) -> tensor<4xbf16>
    %1755 = stablehlo.convert %1754 : (tensor<4xbf16>) -> tensor<4xf32>
    %1756 = stablehlo.divide %1731, %1755 : tensor<4xf32>
    %1757 = stablehlo.convert %1756 : (tensor<4xf32>) -> tensor<4xbf16>
    %1758 = stablehlo.convert %1757 : (tensor<4xbf16>) -> tensor<4xf32>
    %1759 = stablehlo.broadcast_in_dim %1758, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1760 = stablehlo.multiply %1736, %1759 : tensor<4x8xf32>
    %1761 = stablehlo.convert %1760 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1762 = stablehlo.convert %1761 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1763 = stablehlo.reshape %1655 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1764 = stablehlo.reshape %1762 : (tensor<4x8xf32>) -> tensor<1x4x8xf32>
    %1765 = stablehlo.concatenate %1763, %1764, dim = 0 : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> tensor<2x4x8xf32>
    %1766 = stablehlo.reduce(%1765 init: %1) applies stablehlo.add across dimensions = [0] : (tensor<2x4x8xf32>, tensor<f32>) -> tensor<4x8xf32>
    %1767 = stablehlo.convert %1766 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1768 = stablehlo.convert %1767 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1769 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %1770 = stablehlo.broadcast_in_dim %1769, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %1771 = stablehlo.multiply %1768, %1770 : tensor<4x8xf32>
    %1772 = stablehlo.convert %1771 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1773 = stablehlo.convert %1772 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1774 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1775 = stablehlo.broadcast_in_dim %1774, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1776 = stablehlo.multiply %1773, %1773 : tensor<4x8xf32>
    %1777 = stablehlo.reduce(%1776 init: %1) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %1778 = stablehlo.divide %1777, %1775 : tensor<4xf32>
    %1779 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %1780 = stablehlo.add %1778, %1779 : tensor<4xf32>
    %1781 = stablehlo.rsqrt %1780 : tensor<4xf32>
    %1782 = stablehlo.broadcast_in_dim %1781, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %1783 = stablehlo.multiply %1773, %1782 : tensor<4x8xf32>
    %1784 = stablehlo.convert %1783 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1785 = stablehlo.convert %1784 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1786 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %1787 = stablehlo.multiply %1785, %1786 : tensor<4x8xf32>
    %1788 = stablehlo.convert %1787 : (tensor<4x8xf32>) -> tensor<4x8xbf16>
    %1789 = stablehlo.convert %1788 : (tensor<4x8xbf16>) -> tensor<4x8xf32>
    %1790 = stablehlo.constant dense<1> : tensor<i32>
    %1791 = stablehlo.subtract %arg100, %1790 : tensor<i32>
    %1792 = stablehlo.constant dense<0> : tensor<i32>
    %1793 = stablehlo.dynamic_slice %1789, %1791, %1792, sizes = [1, 8] : (tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1794 = stablehlo.reshape %1793 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1795 = stablehlo.convert %1794 : (tensor<8xf32>) -> tensor<8xbf16>
    %1796 = stablehlo.convert %arg0 : (tensor<12x8xf32>) -> tensor<12x8xbf16>
    %1797 = stablehlo.dot_general %1795, %1796, contracting_dims = [0] x [1] : (tensor<8xbf16>, tensor<12x8xbf16>) -> tensor<12xf32>
    %1798 = stablehlo.convert %1797 : (tensor<12xf32>) -> tensor<12xbf16>
    %1799 = stablehlo.convert %1798 : (tensor<12xbf16>) -> tensor<12xf32>
    %1800 = stablehlo.constant dense<0x41F00000> : tensor<f32>
    %1801 = stablehlo.broadcast_in_dim %1800, dims = [] : (tensor<f32>) -> tensor<12xf32>
    %1802 = stablehlo.divide %1799, %1801 : tensor<12xf32>
    %1803 = stablehlo.convert %1802 : (tensor<12xf32>) -> tensor<12xbf16>
    %1804 = stablehlo.convert %1803 : (tensor<12xbf16>) -> tensor<12xf32>
    %1805 = stablehlo.tanh %1804 : tensor<12xf32>
    %1806 = stablehlo.convert %1805 : (tensor<12xf32>) -> tensor<12xbf16>
    %1807 = stablehlo.convert %1806 : (tensor<12xbf16>) -> tensor<12xf32>
    %1808 = stablehlo.multiply %1807, %1801 : tensor<12xf32>
    %1809 = stablehlo.convert %1808 : (tensor<12xf32>) -> tensor<12xbf16>
    %1810 = stablehlo.convert %1809 : (tensor<12xbf16>) -> tensor<12xf32>
    %1811 = stablehlo.constant dense<0> : tensor<i32>
    %1812 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1813 = stablehlo.iota dim = 0 : tensor<12xi32>
    %1814:2 = stablehlo.reduce(%1810 init: %1812), (%1813 init: %1811) across dimensions = [0] : (tensor<12xf32>, tensor<12xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %1815 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1816 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1817 = stablehlo.or %1815, %1816 : tensor<i1>
      %1818 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1819 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %1820 = stablehlo.and %1818, %1819 : tensor<i1>
      %1821 = stablehlo.or %1817, %1820 : tensor<i1>
      %1822 = stablehlo.select %1817, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %1823 = stablehlo.select %1821, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %1822, %1823 : tensor<f32>, tensor<i32>
    }
    return %1814#1, %738, %740 : tensor<i32>, tensor<2x4x1x4xf32>, tensor<2x4x1x4xf32>
  }
}
