module @prefill {
  func.func public @main(%arg0: tensor<40x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<40x8xf32> loc("params['lm_head']"), %arg3: tensor<8xf32> loc("params['layers'][0]['attn_norm']"), %arg4: tensor<8xf32> loc("params['layers'][0]['ffn_norm']"), %arg5: tensor<8xf32> loc("params['layers'][0]['pre_norm']"), %arg6: tensor<8xf32> loc("params['layers'][0]['attn.x_r']"), %arg7: tensor<8xf32> loc("params['layers'][0]['attn.x_w']"), %arg8: tensor<8xf32> loc("params['layers'][0]['attn.x_k']"), %arg9: tensor<8xf32> loc("params['layers'][0]['attn.x_v']"), %arg10: tensor<8xf32> loc("params['layers'][0]['attn.x_a']"), %arg11: tensor<8xf32> loc("params['layers'][0]['attn.x_g']"), %arg12: tensor<8xf32> loc("params['layers'][0]['attn.k_k']"), %arg13: tensor<8xf32> loc("params['layers'][0]['attn.k_a']"), %arg14: tensor<2x4xf32> loc("params['layers'][0]['attn.r_k']"), %arg15: tensor<8x8xf32> loc("params['layers'][0]['attn.r_proj']"), %arg16: tensor<8x8xf32> loc("params['layers'][0]['attn.k_proj']"), %arg17: tensor<8x8xf32> loc("params['layers'][0]['attn.v_proj']"), %arg18: tensor<8x8xf32> loc("params['layers'][0]['attn.o_proj']"), %arg19: tensor<8xf32> loc("params['layers'][0]['attn.g_norm.weight']"), %arg20: tensor<8xf32> loc("params['layers'][0]['attn.g_norm.bias']"), %arg21: tensor<2x8xf32> loc("params['layers'][0]['attn.w_lora.lora.0']"), %arg22: tensor<8x2xf32> loc("params['layers'][0]['attn.w_lora.lora.2']"), %arg23: tensor<8xf32> loc("params['layers'][0]['attn.w_lora.lora.2.bias']"), %arg24: tensor<2x8xf32> loc("params['layers'][0]['attn.a_lora.lora.0']"), %arg25: tensor<8x2xf32> loc("params['layers'][0]['attn.a_lora.lora.2']"), %arg26: tensor<8xf32> loc("params['layers'][0]['attn.a_lora.lora.2.bias']"), %arg27: tensor<3x8xf32> loc("params['layers'][0]['attn.g_lora.lora.0']"), %arg28: tensor<8x3xf32> loc("params['layers'][0]['attn.g_lora.lora.2']"), %arg29: tensor<16x8xf32> loc("params['layers'][0]['ffn.key']"), %arg30: tensor<8x16xf32> loc("params['layers'][0]['ffn.value']"), %arg31: tensor<8xf32> loc("params['layers'][0]['ffn.x_k']"), %arg32: tensor<8xf32> loc("params['layers'][1]['attn_norm']"), %arg33: tensor<8xf32> loc("params['layers'][1]['ffn_norm']"), %arg34: tensor<8xf32> loc("params['layers'][1]['attn.x_r']"), %arg35: tensor<8xf32> loc("params['layers'][1]['attn.x_w']"), %arg36: tensor<8xf32> loc("params['layers'][1]['attn.x_k']"), %arg37: tensor<8xf32> loc("params['layers'][1]['attn.x_v']"), %arg38: tensor<8xf32> loc("params['layers'][1]['attn.x_a']"), %arg39: tensor<8xf32> loc("params['layers'][1]['attn.x_g']"), %arg40: tensor<8xf32> loc("params['layers'][1]['attn.k_k']"), %arg41: tensor<8xf32> loc("params['layers'][1]['attn.k_a']"), %arg42: tensor<2x4xf32> loc("params['layers'][1]['attn.r_k']"), %arg43: tensor<8x8xf32> loc("params['layers'][1]['attn.r_proj']"), %arg44: tensor<8x8xf32> loc("params['layers'][1]['attn.k_proj']"), %arg45: tensor<8x8xf32> loc("params['layers'][1]['attn.v_proj']"), %arg46: tensor<8x8xf32> loc("params['layers'][1]['attn.o_proj']"), %arg47: tensor<8xf32> loc("params['layers'][1]['attn.g_norm.weight']"), %arg48: tensor<8xf32> loc("params['layers'][1]['attn.g_norm.bias']"), %arg49: tensor<2x8xf32> loc("params['layers'][1]['attn.w_lora.lora.0']"), %arg50: tensor<8x2xf32> loc("params['layers'][1]['attn.w_lora.lora.2']"), %arg51: tensor<8xf32> loc("params['layers'][1]['attn.w_lora.lora.2.bias']"), %arg52: tensor<2x8xf32> loc("params['layers'][1]['attn.a_lora.lora.0']"), %arg53: tensor<8x2xf32> loc("params['layers'][1]['attn.a_lora.lora.2']"), %arg54: tensor<8xf32> loc("params['layers'][1]['attn.a_lora.lora.2.bias']"), %arg55: tensor<3x8xf32> loc("params['layers'][1]['attn.g_lora.lora.0']"), %arg56: tensor<8x3xf32> loc("params['layers'][1]['attn.g_lora.lora.2']"), %arg57: tensor<2x8xf32> loc("params['layers'][1]['attn.v_lora.lora.0']"), %arg58: tensor<8x2xf32> loc("params['layers'][1]['attn.v_lora.lora.2']"), %arg59: tensor<8xf32> loc("params['layers'][1]['attn.v_lora.lora.2.bias']"), %arg60: tensor<16x8xf32> loc("params['layers'][1]['ffn.key']"), %arg61: tensor<8x16xf32> loc("params['layers'][1]['ffn.value']"), %arg62: tensor<8xf32> loc("params['layers'][1]['ffn.x_k']"), %arg63: tensor<8xf32> loc("params['layers'][2]['attn_norm']"), %arg64: tensor<8xf32> loc("params['layers'][2]['ffn_norm']"), %arg65: tensor<8xf32> loc("params['layers'][2]['attn.x_r']"), %arg66: tensor<8xf32> loc("params['layers'][2]['attn.x_w']"), %arg67: tensor<8xf32> loc("params['layers'][2]['attn.x_k']"), %arg68: tensor<8xf32> loc("params['layers'][2]['attn.x_v']"), %arg69: tensor<8xf32> loc("params['layers'][2]['attn.x_a']"), %arg70: tensor<8xf32> loc("params['layers'][2]['attn.x_g']"), %arg71: tensor<8xf32> loc("params['layers'][2]['attn.k_k']"), %arg72: tensor<8xf32> loc("params['layers'][2]['attn.k_a']"), %arg73: tensor<2x4xf32> loc("params['layers'][2]['attn.r_k']"), %arg74: tensor<8x8xf32> loc("params['layers'][2]['attn.r_proj']"), %arg75: tensor<8x8xf32> loc("params['layers'][2]['attn.k_proj']"), %arg76: tensor<8x8xf32> loc("params['layers'][2]['attn.v_proj']"), %arg77: tensor<8x8xf32> loc("params['layers'][2]['attn.o_proj']"), %arg78: tensor<8xf32> loc("params['layers'][2]['attn.g_norm.weight']"), %arg79: tensor<8xf32> loc("params['layers'][2]['attn.g_norm.bias']"), %arg80: tensor<2x8xf32> loc("params['layers'][2]['attn.w_lora.lora.0']"), %arg81: tensor<8x2xf32> loc("params['layers'][2]['attn.w_lora.lora.2']"), %arg82: tensor<8xf32> loc("params['layers'][2]['attn.w_lora.lora.2.bias']"), %arg83: tensor<2x8xf32> loc("params['layers'][2]['attn.a_lora.lora.0']"), %arg84: tensor<8x2xf32> loc("params['layers'][2]['attn.a_lora.lora.2']"), %arg85: tensor<8xf32> loc("params['layers'][2]['attn.a_lora.lora.2.bias']"), %arg86: tensor<3x8xf32> loc("params['layers'][2]['attn.g_lora.lora.0']"), %arg87: tensor<8x3xf32> loc("params['layers'][2]['attn.g_lora.lora.2']"), %arg88: tensor<2x8xf32> loc("params['layers'][2]['attn.v_lora.lora.0']"), %arg89: tensor<8x2xf32> loc("params['layers'][2]['attn.v_lora.lora.2']"), %arg90: tensor<8xf32> loc("params['layers'][2]['attn.v_lora.lora.2.bias']"), %arg91: tensor<16x8xf32> loc("params['layers'][2]['ffn.key']"), %arg92: tensor<8x16xf32> loc("params['layers'][2]['ffn.value']"), %arg93: tensor<8xf32> loc("params['layers'][2]['ffn.x_k']"), %arg94: tensor<256xi32> loc("tokens"), %arg95: tensor<256xi32> loc("positions"), %arg96: tensor<i32> loc("real_len"), %arg97: tensor<3x2x4x4xf32> loc("wkv_s"), %arg98: tensor<3x8xf32> loc("shift_attn"), %arg99: tensor<3x8xf32> loc("shift_ffn")) -> (tensor<i32>, tensor<3x2x4x4xf32>, tensor<3x8xf32>, tensor<3x8xf32>) {
    %0 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %2 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %3 = stablehlo.constant dense<0xF149F2CA> : tensor<f32>
    %4 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %5 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %6 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %7 = stablehlo.constant dense<0> : tensor<i32>
    %8 = stablehlo.constant dense<0> : tensor<i32>
    %9 = stablehlo.constant dense<1> : tensor<i32>
    %10 = stablehlo.constant dense<2> : tensor<i32>
    %11 = stablehlo.reshape %arg94 : (tensor<256xi32>) -> tensor<256x1xi32>
    %12 = "stablehlo.gather"(%arg0, %11) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<40x8xf32>, tensor<256x1xi32>) -> tensor<256x8xf32>
    %13 = stablehlo.slice %arg97 [0:1, 0:2, 0:4, 0:4] : (tensor<3x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %14 = stablehlo.slice %arg98 [0:1, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %15 = stablehlo.slice %arg99 [0:1, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %16 = stablehlo.reshape %13 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %17 = stablehlo.reshape %14 : (tensor<1x8xf32>) -> tensor<8xf32>
    %18 = stablehlo.reshape %15 : (tensor<1x8xf32>) -> tensor<8xf32>
    %19 = stablehlo.slice %arg97 [1:2, 0:2, 0:4, 0:4] : (tensor<3x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %20 = stablehlo.slice %arg98 [1:2, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %21 = stablehlo.slice %arg99 [1:2, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %22 = stablehlo.reshape %19 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %23 = stablehlo.reshape %20 : (tensor<1x8xf32>) -> tensor<8xf32>
    %24 = stablehlo.reshape %21 : (tensor<1x8xf32>) -> tensor<8xf32>
    %25 = stablehlo.slice %arg97 [2:3, 0:2, 0:4, 0:4] : (tensor<3x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %26 = stablehlo.slice %arg98 [2:3, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %27 = stablehlo.slice %arg99 [2:3, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %28 = stablehlo.reshape %25 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %29 = stablehlo.reshape %26 : (tensor<1x8xf32>) -> tensor<8xf32>
    %30 = stablehlo.reshape %27 : (tensor<1x8xf32>) -> tensor<8xf32>
    %31 = stablehlo.multiply %12, %12 : tensor<256x8xf32>
    %32 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %33 = stablehlo.reduce(%31 init: %32) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %34 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %35 = stablehlo.broadcast_in_dim %34, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %36 = stablehlo.divide %33, %35 : tensor<256xf32>
    %37 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %38 = stablehlo.broadcast_in_dim %37, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %39 = stablehlo.add %36, %38 : tensor<256xf32>
    %40 = stablehlo.rsqrt %39 : tensor<256xf32>
    %41 = stablehlo.broadcast_in_dim %40, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %42 = stablehlo.multiply %12, %41 : tensor<256x8xf32>
    %43 = stablehlo.reshape %arg5 : (tensor<8xf32>) -> tensor<8xf32>
    %44 = stablehlo.broadcast_in_dim %43, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %45 = stablehlo.multiply %42, %44 : tensor<256x8xf32>
    %46 = stablehlo.multiply %45, %45 : tensor<256x8xf32>
    %47 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %48 = stablehlo.reduce(%46 init: %47) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %49 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %50 = stablehlo.broadcast_in_dim %49, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %51 = stablehlo.divide %48, %50 : tensor<256xf32>
    %52 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %53 = stablehlo.broadcast_in_dim %52, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %54 = stablehlo.add %51, %53 : tensor<256xf32>
    %55 = stablehlo.rsqrt %54 : tensor<256xf32>
    %56 = stablehlo.broadcast_in_dim %55, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %57 = stablehlo.multiply %45, %56 : tensor<256x8xf32>
    %58 = stablehlo.reshape %arg3 : (tensor<8xf32>) -> tensor<8xf32>
    %59 = stablehlo.broadcast_in_dim %58, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %60 = stablehlo.multiply %57, %59 : tensor<256x8xf32>
    %61 = stablehlo.reshape %17 : (tensor<8xf32>) -> tensor<1x8xf32>
    %62 = stablehlo.slice %60 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %63 = stablehlo.concatenate %61, %62, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %64 = stablehlo.subtract %63, %60 : tensor<256x8xf32>
    %65 = stablehlo.broadcast_in_dim %arg6, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %66 = stablehlo.multiply %64, %65 : tensor<256x8xf32>
    %67 = stablehlo.add %60, %66 : tensor<256x8xf32>
    %68 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %69 = stablehlo.multiply %64, %68 : tensor<256x8xf32>
    %70 = stablehlo.add %60, %69 : tensor<256x8xf32>
    %71 = stablehlo.broadcast_in_dim %arg8, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %72 = stablehlo.multiply %64, %71 : tensor<256x8xf32>
    %73 = stablehlo.add %60, %72 : tensor<256x8xf32>
    %74 = stablehlo.broadcast_in_dim %arg9, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %75 = stablehlo.multiply %64, %74 : tensor<256x8xf32>
    %76 = stablehlo.add %60, %75 : tensor<256x8xf32>
    %77 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %78 = stablehlo.multiply %64, %77 : tensor<256x8xf32>
    %79 = stablehlo.add %60, %78 : tensor<256x8xf32>
    %80 = stablehlo.broadcast_in_dim %arg11, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %81 = stablehlo.multiply %64, %80 : tensor<256x8xf32>
    %82 = stablehlo.add %60, %81 : tensor<256x8xf32>
    %83 = stablehlo.dot_general %73, %arg16, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %84 = stablehlo.reshape %83 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %85 = stablehlo.dot_general %76, %arg17, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %86 = stablehlo.reshape %85 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %87 = stablehlo.dot_general %67, %arg15, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %88 = stablehlo.reshape %87 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %89 = stablehlo.dot_general %79, %arg24, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %90 = stablehlo.dot_general %89, %arg25, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %91 = stablehlo.broadcast_in_dim %arg26, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %92 = stablehlo.add %90, %91 : tensor<256x8xf32>
    %93 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %94 = stablehlo.broadcast_in_dim %93, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %95 = stablehlo.negate %92 : tensor<256x8xf32>
    %96 = stablehlo.exponential %95 : tensor<256x8xf32>
    %97 = stablehlo.add %94, %96 : tensor<256x8xf32>
    %98 = stablehlo.divide %94, %97 : tensor<256x8xf32>
    %99 = stablehlo.reshape %98 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %100 = stablehlo.dot_general %82, %arg27, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<3x8xf32>) -> tensor<256x3xf32>
    %101 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %102 = stablehlo.broadcast_in_dim %101, dims = [] : (tensor<f32>) -> tensor<256x3xf32>
    %103 = stablehlo.negate %100 : tensor<256x3xf32>
    %104 = stablehlo.exponential %103 : tensor<256x3xf32>
    %105 = stablehlo.add %102, %104 : tensor<256x3xf32>
    %106 = stablehlo.divide %102, %105 : tensor<256x3xf32>
    %107 = stablehlo.dot_general %106, %arg28, contracting_dims = [1] x [1] : (tensor<256x3xf32>, tensor<8x3xf32>) -> tensor<256x8xf32>
    %108 = stablehlo.dot_general %70, %arg21, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %109 = stablehlo.tanh %108 : tensor<256x2xf32>
    %110 = stablehlo.dot_general %109, %arg22, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %111 = stablehlo.broadcast_in_dim %arg23, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %112 = stablehlo.add %110, %111 : tensor<256x8xf32>
    %113 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %114 = stablehlo.broadcast_in_dim %113, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %115 = stablehlo.negate %112 : tensor<256x8xf32>
    %116 = stablehlo.exponential %115 : tensor<256x8xf32>
    %117 = stablehlo.add %114, %116 : tensor<256x8xf32>
    %118 = stablehlo.divide %114, %117 : tensor<256x8xf32>
    %119 = stablehlo.reshape %118 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %120 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %121 = stablehlo.broadcast_in_dim %120, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %122 = stablehlo.multiply %121, %119 : tensor<256x2x4xf32>
    %123 = stablehlo.exponential %122 : tensor<256x2x4xf32>
    %124 = stablehlo.reshape %arg12 : (tensor<8xf32>) -> tensor<2x4xf32>
    %125 = stablehlo.broadcast_in_dim %124, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %126 = stablehlo.multiply %84, %125 : tensor<256x2x4xf32>
    %127 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %128 = stablehlo.multiply %126, %126 : tensor<256x2x4xf32>
    %129 = stablehlo.reduce(%128 init: %127) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %130 = stablehlo.sqrt %129 : tensor<256x2xf32>
    %131 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %132 = stablehlo.broadcast_in_dim %131, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %133 = stablehlo.maximum %130, %132 : tensor<256x2xf32>
    %134 = stablehlo.broadcast_in_dim %133, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %135 = stablehlo.divide %126, %134 : tensor<256x2x4xf32>
    %136 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %137 = stablehlo.broadcast_in_dim %136, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %138 = stablehlo.reshape %arg13 : (tensor<8xf32>) -> tensor<2x4xf32>
    %139 = stablehlo.broadcast_in_dim %138, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %140 = stablehlo.subtract %99, %137 : tensor<256x2x4xf32>
    %141 = stablehlo.multiply %140, %139 : tensor<256x2x4xf32>
    %142 = stablehlo.add %137, %141 : tensor<256x2x4xf32>
    %143 = stablehlo.multiply %84, %142 : tensor<256x2x4xf32>
    %144 = stablehlo.negate %135 : tensor<256x2x4xf32>
    %145 = stablehlo.multiply %135, %99 : tensor<256x2x4xf32>
    %146 = stablehlo.iota dim = 0 : tensor<4xi32>
    %147 = stablehlo.broadcast_in_dim %146, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %148 = stablehlo.broadcast_in_dim %146, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %149 = stablehlo.compare EQ, %147, %148, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %150 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %151 = stablehlo.broadcast_in_dim %150, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %152 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %153 = stablehlo.broadcast_in_dim %152, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %154 = stablehlo.select %149, %151, %153 : tensor<4x4xi1>, tensor<4x4xf32>
    %155 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %156 = stablehlo.iota dim = 0 : tensor<256xi32>
    %157 = stablehlo.slice %88 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %158 = stablehlo.slice %123 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %159 = stablehlo.slice %143 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %160 = stablehlo.slice %86 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %161 = stablehlo.slice %144 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %162 = stablehlo.slice %145 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %163 = stablehlo.broadcast_in_dim %149, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %164 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %165 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %166 = stablehlo.broadcast_in_dim %158, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %167 = stablehlo.select %163, %166, %165 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %168 = stablehlo.broadcast_in_dim %161, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %169 = stablehlo.broadcast_in_dim %162, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %170 = stablehlo.multiply %168, %169 : tensor<128x2x4x4xf32>
    %171 = stablehlo.add %167, %170 : tensor<128x2x4x4xf32>
    %172 = stablehlo.broadcast_in_dim %160, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %173 = stablehlo.broadcast_in_dim %159, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %174 = stablehlo.multiply %172, %173 : tensor<128x2x4x4xf32>
    %175 = stablehlo.slice %156 [0:128] : (tensor<256xi32>) -> tensor<128xi32>
    %176 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %177 = stablehlo.compare LT, %175, %176, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %178 = stablehlo.convert %177 : (tensor<128xi1>) -> tensor<128xi32>
    %179 = stablehlo.negate %178 : tensor<128xi32>
    %180 = stablehlo.broadcast_in_dim %179, dims = [0] : (tensor<128xi32>) -> tensor<128x2x4x4xi32>
    %181 = stablehlo.bitcast_convert %171 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %182 = stablehlo.and %181, %180 : tensor<128x2x4x4xi32>
    %183 = stablehlo.not %180 : tensor<128x2x4x4xi32>
    %184 = stablehlo.bitcast_convert %164 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %185 = stablehlo.and %184, %183 : tensor<128x2x4x4xi32>
    %186 = stablehlo.or %182, %185 : tensor<128x2x4x4xi32>
    %187 = stablehlo.bitcast_convert %186 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %188 = stablehlo.bitcast_convert %174 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %189 = stablehlo.and %188, %180 : tensor<128x2x4x4xi32>
    %190 = stablehlo.bitcast_convert %189 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %191 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %192 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %193 = stablehlo.slice %187 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %194 = stablehlo.concatenate %191, %193, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %195 = stablehlo.slice %190 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %196 = stablehlo.concatenate %192, %195, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %197 = stablehlo.dot_general %194, %187, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %198 = stablehlo.dot_general %196, %187, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %199 = stablehlo.add %198, %190 : tensor<128x2x4x4xf32>
    %200 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %201 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %202 = stablehlo.slice %197 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %203 = stablehlo.concatenate %200, %202, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %204 = stablehlo.slice %199 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %205 = stablehlo.concatenate %201, %204, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %206 = stablehlo.dot_general %203, %197, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %207 = stablehlo.dot_general %205, %197, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %208 = stablehlo.add %207, %199 : tensor<128x2x4x4xf32>
    %209 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %210 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %211 = stablehlo.slice %206 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %212 = stablehlo.concatenate %209, %211, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %213 = stablehlo.slice %208 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %214 = stablehlo.concatenate %210, %213, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %215 = stablehlo.dot_general %212, %206, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %216 = stablehlo.dot_general %214, %206, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %217 = stablehlo.add %216, %208 : tensor<128x2x4x4xf32>
    %218 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %219 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %220 = stablehlo.slice %215 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %221 = stablehlo.concatenate %218, %220, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %222 = stablehlo.slice %217 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %223 = stablehlo.concatenate %219, %222, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %224 = stablehlo.dot_general %221, %215, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %225 = stablehlo.dot_general %223, %215, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %226 = stablehlo.add %225, %217 : tensor<128x2x4x4xf32>
    %227 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %228 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %229 = stablehlo.slice %224 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %230 = stablehlo.concatenate %227, %229, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %231 = stablehlo.slice %226 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %232 = stablehlo.concatenate %228, %231, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %233 = stablehlo.dot_general %230, %224, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %234 = stablehlo.dot_general %232, %224, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %235 = stablehlo.add %234, %226 : tensor<128x2x4x4xf32>
    %236 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %237 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %238 = stablehlo.slice %233 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %239 = stablehlo.concatenate %236, %238, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %240 = stablehlo.slice %235 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %241 = stablehlo.concatenate %237, %240, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %242 = stablehlo.dot_general %239, %233, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %243 = stablehlo.dot_general %241, %233, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %244 = stablehlo.add %243, %235 : tensor<128x2x4x4xf32>
    %245 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %246 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %247 = stablehlo.slice %242 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %248 = stablehlo.concatenate %245, %247, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %249 = stablehlo.slice %244 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %250 = stablehlo.concatenate %246, %249, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %251 = stablehlo.dot_general %248, %242, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %252 = stablehlo.dot_general %250, %242, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %253 = stablehlo.add %252, %244 : tensor<128x2x4x4xf32>
    %254 = stablehlo.reshape %157 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %255 = stablehlo.dot_general %251, %254, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %256 = stablehlo.reshape %255 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %257 = stablehlo.reshape %256 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %258 = stablehlo.broadcast_in_dim %16, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %259 = stablehlo.dot_general %258, %257, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %260 = stablehlo.reshape %259 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %261 = stablehlo.dot_general %253, %254, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %262 = stablehlo.reshape %261 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %263 = stablehlo.add %260, %262 : tensor<128x2x4xf32>
    %264 = stablehlo.slice %251 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %265 = stablehlo.reshape %264 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %266 = stablehlo.slice %253 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %267 = stablehlo.reshape %266 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %268 = stablehlo.dot_general %16, %265, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %269 = stablehlo.add %268, %267 : tensor<2x4x4xf32>
    %270 = stablehlo.slice %88 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %271 = stablehlo.slice %123 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %272 = stablehlo.slice %143 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %273 = stablehlo.slice %86 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %274 = stablehlo.slice %144 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %275 = stablehlo.slice %145 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %276 = stablehlo.broadcast_in_dim %149, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %277 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %278 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %279 = stablehlo.broadcast_in_dim %271, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %280 = stablehlo.select %276, %279, %278 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %281 = stablehlo.broadcast_in_dim %274, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %282 = stablehlo.broadcast_in_dim %275, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %283 = stablehlo.multiply %281, %282 : tensor<128x2x4x4xf32>
    %284 = stablehlo.add %280, %283 : tensor<128x2x4x4xf32>
    %285 = stablehlo.broadcast_in_dim %273, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %286 = stablehlo.broadcast_in_dim %272, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %287 = stablehlo.multiply %285, %286 : tensor<128x2x4x4xf32>
    %288 = stablehlo.slice %156 [128:256] : (tensor<256xi32>) -> tensor<128xi32>
    %289 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %290 = stablehlo.compare LT, %288, %289, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %291 = stablehlo.convert %290 : (tensor<128xi1>) -> tensor<128xi32>
    %292 = stablehlo.negate %291 : tensor<128xi32>
    %293 = stablehlo.broadcast_in_dim %292, dims = [0] : (tensor<128xi32>) -> tensor<128x2x4x4xi32>
    %294 = stablehlo.bitcast_convert %284 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %295 = stablehlo.and %294, %293 : tensor<128x2x4x4xi32>
    %296 = stablehlo.not %293 : tensor<128x2x4x4xi32>
    %297 = stablehlo.bitcast_convert %277 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %298 = stablehlo.and %297, %296 : tensor<128x2x4x4xi32>
    %299 = stablehlo.or %295, %298 : tensor<128x2x4x4xi32>
    %300 = stablehlo.bitcast_convert %299 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %301 = stablehlo.bitcast_convert %287 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %302 = stablehlo.and %301, %293 : tensor<128x2x4x4xi32>
    %303 = stablehlo.bitcast_convert %302 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %304 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %305 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %306 = stablehlo.slice %300 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %307 = stablehlo.concatenate %304, %306, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %308 = stablehlo.slice %303 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %309 = stablehlo.concatenate %305, %308, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %310 = stablehlo.dot_general %307, %300, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %311 = stablehlo.dot_general %309, %300, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %312 = stablehlo.add %311, %303 : tensor<128x2x4x4xf32>
    %313 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %314 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %315 = stablehlo.slice %310 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %316 = stablehlo.concatenate %313, %315, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %317 = stablehlo.slice %312 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %318 = stablehlo.concatenate %314, %317, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %319 = stablehlo.dot_general %316, %310, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %320 = stablehlo.dot_general %318, %310, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %321 = stablehlo.add %320, %312 : tensor<128x2x4x4xf32>
    %322 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %323 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %324 = stablehlo.slice %319 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %325 = stablehlo.concatenate %322, %324, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %326 = stablehlo.slice %321 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %327 = stablehlo.concatenate %323, %326, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %328 = stablehlo.dot_general %325, %319, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %329 = stablehlo.dot_general %327, %319, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %330 = stablehlo.add %329, %321 : tensor<128x2x4x4xf32>
    %331 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %332 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %333 = stablehlo.slice %328 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %334 = stablehlo.concatenate %331, %333, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %335 = stablehlo.slice %330 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %336 = stablehlo.concatenate %332, %335, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %337 = stablehlo.dot_general %334, %328, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %338 = stablehlo.dot_general %336, %328, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %339 = stablehlo.add %338, %330 : tensor<128x2x4x4xf32>
    %340 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %341 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %342 = stablehlo.slice %337 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %343 = stablehlo.concatenate %340, %342, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %344 = stablehlo.slice %339 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %345 = stablehlo.concatenate %341, %344, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %346 = stablehlo.dot_general %343, %337, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %347 = stablehlo.dot_general %345, %337, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %348 = stablehlo.add %347, %339 : tensor<128x2x4x4xf32>
    %349 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %350 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %351 = stablehlo.slice %346 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %352 = stablehlo.concatenate %349, %351, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %353 = stablehlo.slice %348 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %354 = stablehlo.concatenate %350, %353, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %355 = stablehlo.dot_general %352, %346, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %356 = stablehlo.dot_general %354, %346, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %357 = stablehlo.add %356, %348 : tensor<128x2x4x4xf32>
    %358 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %359 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %360 = stablehlo.slice %355 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %361 = stablehlo.concatenate %358, %360, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %362 = stablehlo.slice %357 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %363 = stablehlo.concatenate %359, %362, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %364 = stablehlo.dot_general %361, %355, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %365 = stablehlo.dot_general %363, %355, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %366 = stablehlo.add %365, %357 : tensor<128x2x4x4xf32>
    %367 = stablehlo.reshape %270 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %368 = stablehlo.dot_general %364, %367, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %369 = stablehlo.reshape %368 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %370 = stablehlo.reshape %369 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %371 = stablehlo.broadcast_in_dim %269, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %372 = stablehlo.dot_general %371, %370, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %373 = stablehlo.reshape %372 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %374 = stablehlo.dot_general %366, %367, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %375 = stablehlo.reshape %374 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %376 = stablehlo.add %373, %375 : tensor<128x2x4xf32>
    %377 = stablehlo.concatenate %263, %376, dim = 0 : (tensor<128x2x4xf32>, tensor<128x2x4xf32>) -> tensor<256x2x4xf32>
    %378 = stablehlo.slice %364 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %379 = stablehlo.reshape %378 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %380 = stablehlo.slice %366 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %381 = stablehlo.reshape %380 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %382 = stablehlo.dot_general %269, %379, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %383 = stablehlo.add %382, %381 : tensor<2x4x4xf32>
    %384 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %385 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %386 = stablehlo.broadcast_in_dim %385, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %387 = stablehlo.reduce(%377 init: %384) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %388 = stablehlo.multiply %387, %386 : tensor<256x2xf32>
    %389 = stablehlo.broadcast_in_dim %388, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %390 = stablehlo.subtract %377, %389 : tensor<256x2x4xf32>
    %391 = stablehlo.multiply %390, %390 : tensor<256x2x4xf32>
    %392 = stablehlo.reduce(%391 init: %384) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %393 = stablehlo.multiply %392, %386 : tensor<256x2xf32>
    %394 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %395 = stablehlo.broadcast_in_dim %394, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %396 = stablehlo.add %393, %395 : tensor<256x2xf32>
    %397 = stablehlo.sqrt %396 : tensor<256x2xf32>
    %398 = stablehlo.broadcast_in_dim %397, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %399 = stablehlo.divide %390, %398 : tensor<256x2x4xf32>
    %400 = stablehlo.reshape %arg19 : (tensor<8xf32>) -> tensor<2x4xf32>
    %401 = stablehlo.broadcast_in_dim %400, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %402 = stablehlo.reshape %arg20 : (tensor<8xf32>) -> tensor<2x4xf32>
    %403 = stablehlo.broadcast_in_dim %402, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %404 = stablehlo.multiply %399, %401 : tensor<256x2x4xf32>
    %405 = stablehlo.add %404, %403 : tensor<256x2x4xf32>
    %406 = stablehlo.broadcast_in_dim %arg14, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %407 = stablehlo.multiply %88, %84 : tensor<256x2x4xf32>
    %408 = stablehlo.multiply %407, %406 : tensor<256x2x4xf32>
    %409 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %410 = stablehlo.reduce(%408 init: %409) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %411 = stablehlo.broadcast_in_dim %410, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %412 = stablehlo.multiply %411, %86 : tensor<256x2x4xf32>
    %413 = stablehlo.add %405, %412 : tensor<256x2x4xf32>
    %414 = stablehlo.reshape %413 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %415 = stablehlo.multiply %414, %107 : tensor<256x8xf32>
    %416 = stablehlo.dot_general %415, %arg18, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %417 = stablehlo.add %45, %416 : tensor<256x8xf32>
    %418 = stablehlo.multiply %417, %417 : tensor<256x8xf32>
    %419 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %420 = stablehlo.reduce(%418 init: %419) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %421 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %422 = stablehlo.broadcast_in_dim %421, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %423 = stablehlo.divide %420, %422 : tensor<256xf32>
    %424 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %425 = stablehlo.broadcast_in_dim %424, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %426 = stablehlo.add %423, %425 : tensor<256xf32>
    %427 = stablehlo.rsqrt %426 : tensor<256xf32>
    %428 = stablehlo.broadcast_in_dim %427, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %429 = stablehlo.multiply %417, %428 : tensor<256x8xf32>
    %430 = stablehlo.reshape %arg4 : (tensor<8xf32>) -> tensor<8xf32>
    %431 = stablehlo.broadcast_in_dim %430, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %432 = stablehlo.multiply %429, %431 : tensor<256x8xf32>
    %433 = stablehlo.reshape %18 : (tensor<8xf32>) -> tensor<1x8xf32>
    %434 = stablehlo.slice %432 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %435 = stablehlo.concatenate %433, %434, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %436 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %437 = stablehlo.subtract %435, %432 : tensor<256x8xf32>
    %438 = stablehlo.multiply %437, %436 : tensor<256x8xf32>
    %439 = stablehlo.add %432, %438 : tensor<256x8xf32>
    %440 = stablehlo.dot_general %439, %arg29, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %441 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %442 = stablehlo.broadcast_in_dim %441, dims = [] : (tensor<f32>) -> tensor<256x16xf32>
    %443 = stablehlo.maximum %440, %442 : tensor<256x16xf32>
    %444 = stablehlo.multiply %443, %443 : tensor<256x16xf32>
    %445 = stablehlo.dot_general %444, %arg30, contracting_dims = [1] x [1] : (tensor<256x16xf32>, tensor<8x16xf32>) -> tensor<256x8xf32>
    %446 = stablehlo.add %417, %445 : tensor<256x8xf32>
    %447 = stablehlo.constant dense<1> : tensor<i32>
    %448 = stablehlo.constant dense<0> : tensor<i32>
    %449 = stablehlo.subtract %arg96, %447 : tensor<i32>
    %450 = stablehlo.maximum %449, %448 : tensor<i32>
    %451 = stablehlo.compare GT, %arg96, %448, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %452 = stablehlo.convert %451 : (tensor<i1>) -> tensor<i32>
    %453 = stablehlo.negate %452 : tensor<i32>
    %454 = stablehlo.broadcast_in_dim %453, dims = [] : (tensor<i32>) -> tensor<8xi32>
    %455 = stablehlo.dynamic_slice %60, %450, %448, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %456 = stablehlo.reshape %455 : (tensor<1x8xf32>) -> tensor<8xf32>
    %457 = stablehlo.reshape %17 : (tensor<8xf32>) -> tensor<8xf32>
    %458 = stablehlo.bitcast_convert %456 : (tensor<8xf32>) -> tensor<8xi32>
    %459 = stablehlo.and %458, %454 : tensor<8xi32>
    %460 = stablehlo.not %454 : tensor<8xi32>
    %461 = stablehlo.bitcast_convert %457 : (tensor<8xf32>) -> tensor<8xi32>
    %462 = stablehlo.and %461, %460 : tensor<8xi32>
    %463 = stablehlo.or %459, %462 : tensor<8xi32>
    %464 = stablehlo.bitcast_convert %463 : (tensor<8xi32>) -> tensor<8xf32>
    %465 = stablehlo.dynamic_slice %432, %450, %448, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %466 = stablehlo.reshape %465 : (tensor<1x8xf32>) -> tensor<8xf32>
    %467 = stablehlo.reshape %18 : (tensor<8xf32>) -> tensor<8xf32>
    %468 = stablehlo.bitcast_convert %466 : (tensor<8xf32>) -> tensor<8xi32>
    %469 = stablehlo.and %468, %454 : tensor<8xi32>
    %470 = stablehlo.not %454 : tensor<8xi32>
    %471 = stablehlo.bitcast_convert %467 : (tensor<8xf32>) -> tensor<8xi32>
    %472 = stablehlo.and %471, %470 : tensor<8xi32>
    %473 = stablehlo.or %469, %472 : tensor<8xi32>
    %474 = stablehlo.bitcast_convert %473 : (tensor<8xi32>) -> tensor<8xf32>
    %475 = stablehlo.multiply %446, %446 : tensor<256x8xf32>
    %476 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %477 = stablehlo.reduce(%475 init: %476) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %478 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %479 = stablehlo.broadcast_in_dim %478, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %480 = stablehlo.divide %477, %479 : tensor<256xf32>
    %481 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %482 = stablehlo.broadcast_in_dim %481, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %483 = stablehlo.add %480, %482 : tensor<256xf32>
    %484 = stablehlo.rsqrt %483 : tensor<256xf32>
    %485 = stablehlo.broadcast_in_dim %484, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %486 = stablehlo.multiply %446, %485 : tensor<256x8xf32>
    %487 = stablehlo.reshape %arg32 : (tensor<8xf32>) -> tensor<8xf32>
    %488 = stablehlo.broadcast_in_dim %487, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %489 = stablehlo.multiply %486, %488 : tensor<256x8xf32>
    %490 = stablehlo.reshape %23 : (tensor<8xf32>) -> tensor<1x8xf32>
    %491 = stablehlo.slice %489 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %492 = stablehlo.concatenate %490, %491, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %493 = stablehlo.subtract %492, %489 : tensor<256x8xf32>
    %494 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %495 = stablehlo.multiply %493, %494 : tensor<256x8xf32>
    %496 = stablehlo.add %489, %495 : tensor<256x8xf32>
    %497 = stablehlo.broadcast_in_dim %arg35, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %498 = stablehlo.multiply %493, %497 : tensor<256x8xf32>
    %499 = stablehlo.add %489, %498 : tensor<256x8xf32>
    %500 = stablehlo.broadcast_in_dim %arg36, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %501 = stablehlo.multiply %493, %500 : tensor<256x8xf32>
    %502 = stablehlo.add %489, %501 : tensor<256x8xf32>
    %503 = stablehlo.broadcast_in_dim %arg37, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %504 = stablehlo.multiply %493, %503 : tensor<256x8xf32>
    %505 = stablehlo.add %489, %504 : tensor<256x8xf32>
    %506 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %507 = stablehlo.multiply %493, %506 : tensor<256x8xf32>
    %508 = stablehlo.add %489, %507 : tensor<256x8xf32>
    %509 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %510 = stablehlo.multiply %493, %509 : tensor<256x8xf32>
    %511 = stablehlo.add %489, %510 : tensor<256x8xf32>
    %512 = stablehlo.dot_general %502, %arg44, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %513 = stablehlo.reshape %512 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %514 = stablehlo.dot_general %505, %arg45, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %515 = stablehlo.reshape %514 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %516 = stablehlo.dot_general %496, %arg43, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %517 = stablehlo.reshape %516 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %518 = stablehlo.dot_general %508, %arg52, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %519 = stablehlo.dot_general %518, %arg53, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %520 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %521 = stablehlo.add %519, %520 : tensor<256x8xf32>
    %522 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %523 = stablehlo.broadcast_in_dim %522, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %524 = stablehlo.negate %521 : tensor<256x8xf32>
    %525 = stablehlo.exponential %524 : tensor<256x8xf32>
    %526 = stablehlo.add %523, %525 : tensor<256x8xf32>
    %527 = stablehlo.divide %523, %526 : tensor<256x8xf32>
    %528 = stablehlo.reshape %527 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %529 = stablehlo.dot_general %511, %arg55, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<3x8xf32>) -> tensor<256x3xf32>
    %530 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %531 = stablehlo.broadcast_in_dim %530, dims = [] : (tensor<f32>) -> tensor<256x3xf32>
    %532 = stablehlo.negate %529 : tensor<256x3xf32>
    %533 = stablehlo.exponential %532 : tensor<256x3xf32>
    %534 = stablehlo.add %531, %533 : tensor<256x3xf32>
    %535 = stablehlo.divide %531, %534 : tensor<256x3xf32>
    %536 = stablehlo.dot_general %535, %arg56, contracting_dims = [1] x [1] : (tensor<256x3xf32>, tensor<8x3xf32>) -> tensor<256x8xf32>
    %537 = stablehlo.dot_general %505, %arg57, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %538 = stablehlo.dot_general %537, %arg58, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %539 = stablehlo.broadcast_in_dim %arg59, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %540 = stablehlo.add %538, %539 : tensor<256x8xf32>
    %541 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %542 = stablehlo.broadcast_in_dim %541, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %543 = stablehlo.negate %540 : tensor<256x8xf32>
    %544 = stablehlo.exponential %543 : tensor<256x8xf32>
    %545 = stablehlo.add %542, %544 : tensor<256x8xf32>
    %546 = stablehlo.divide %542, %545 : tensor<256x8xf32>
    %547 = stablehlo.reshape %546 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %548 = stablehlo.subtract %86, %515 : tensor<256x2x4xf32>
    %549 = stablehlo.multiply %548, %547 : tensor<256x2x4xf32>
    %550 = stablehlo.add %515, %549 : tensor<256x2x4xf32>
    %551 = stablehlo.dot_general %499, %arg49, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %552 = stablehlo.tanh %551 : tensor<256x2xf32>
    %553 = stablehlo.dot_general %552, %arg50, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %554 = stablehlo.broadcast_in_dim %arg51, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %555 = stablehlo.add %553, %554 : tensor<256x8xf32>
    %556 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %557 = stablehlo.broadcast_in_dim %556, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %558 = stablehlo.negate %555 : tensor<256x8xf32>
    %559 = stablehlo.exponential %558 : tensor<256x8xf32>
    %560 = stablehlo.add %557, %559 : tensor<256x8xf32>
    %561 = stablehlo.divide %557, %560 : tensor<256x8xf32>
    %562 = stablehlo.reshape %561 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %563 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %564 = stablehlo.broadcast_in_dim %563, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %565 = stablehlo.multiply %564, %562 : tensor<256x2x4xf32>
    %566 = stablehlo.exponential %565 : tensor<256x2x4xf32>
    %567 = stablehlo.reshape %arg40 : (tensor<8xf32>) -> tensor<2x4xf32>
    %568 = stablehlo.broadcast_in_dim %567, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %569 = stablehlo.multiply %513, %568 : tensor<256x2x4xf32>
    %570 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %571 = stablehlo.multiply %569, %569 : tensor<256x2x4xf32>
    %572 = stablehlo.reduce(%571 init: %570) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %573 = stablehlo.sqrt %572 : tensor<256x2xf32>
    %574 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %575 = stablehlo.broadcast_in_dim %574, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %576 = stablehlo.maximum %573, %575 : tensor<256x2xf32>
    %577 = stablehlo.broadcast_in_dim %576, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %578 = stablehlo.divide %569, %577 : tensor<256x2x4xf32>
    %579 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %580 = stablehlo.broadcast_in_dim %579, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %581 = stablehlo.reshape %arg41 : (tensor<8xf32>) -> tensor<2x4xf32>
    %582 = stablehlo.broadcast_in_dim %581, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %583 = stablehlo.subtract %528, %580 : tensor<256x2x4xf32>
    %584 = stablehlo.multiply %583, %582 : tensor<256x2x4xf32>
    %585 = stablehlo.add %580, %584 : tensor<256x2x4xf32>
    %586 = stablehlo.multiply %513, %585 : tensor<256x2x4xf32>
    %587 = stablehlo.negate %578 : tensor<256x2x4xf32>
    %588 = stablehlo.multiply %578, %528 : tensor<256x2x4xf32>
    %589 = stablehlo.iota dim = 0 : tensor<4xi32>
    %590 = stablehlo.broadcast_in_dim %589, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %591 = stablehlo.broadcast_in_dim %589, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %592 = stablehlo.compare EQ, %590, %591, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %593 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %594 = stablehlo.broadcast_in_dim %593, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %595 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %596 = stablehlo.broadcast_in_dim %595, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %597 = stablehlo.select %592, %594, %596 : tensor<4x4xi1>, tensor<4x4xf32>
    %598 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %599 = stablehlo.iota dim = 0 : tensor<256xi32>
    %600 = stablehlo.slice %517 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %601 = stablehlo.slice %566 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %602 = stablehlo.slice %586 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %603 = stablehlo.slice %550 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %604 = stablehlo.slice %587 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %605 = stablehlo.slice %588 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %606 = stablehlo.broadcast_in_dim %592, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %607 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %608 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %609 = stablehlo.broadcast_in_dim %601, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %610 = stablehlo.select %606, %609, %608 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %611 = stablehlo.broadcast_in_dim %604, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %612 = stablehlo.broadcast_in_dim %605, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %613 = stablehlo.multiply %611, %612 : tensor<128x2x4x4xf32>
    %614 = stablehlo.add %610, %613 : tensor<128x2x4x4xf32>
    %615 = stablehlo.broadcast_in_dim %603, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %616 = stablehlo.broadcast_in_dim %602, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %617 = stablehlo.multiply %615, %616 : tensor<128x2x4x4xf32>
    %618 = stablehlo.slice %599 [0:128] : (tensor<256xi32>) -> tensor<128xi32>
    %619 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %620 = stablehlo.compare LT, %618, %619, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %621 = stablehlo.convert %620 : (tensor<128xi1>) -> tensor<128xi32>
    %622 = stablehlo.negate %621 : tensor<128xi32>
    %623 = stablehlo.broadcast_in_dim %622, dims = [0] : (tensor<128xi32>) -> tensor<128x2x4x4xi32>
    %624 = stablehlo.bitcast_convert %614 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %625 = stablehlo.and %624, %623 : tensor<128x2x4x4xi32>
    %626 = stablehlo.not %623 : tensor<128x2x4x4xi32>
    %627 = stablehlo.bitcast_convert %607 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %628 = stablehlo.and %627, %626 : tensor<128x2x4x4xi32>
    %629 = stablehlo.or %625, %628 : tensor<128x2x4x4xi32>
    %630 = stablehlo.bitcast_convert %629 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %631 = stablehlo.bitcast_convert %617 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %632 = stablehlo.and %631, %623 : tensor<128x2x4x4xi32>
    %633 = stablehlo.bitcast_convert %632 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %634 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %635 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %636 = stablehlo.slice %630 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %637 = stablehlo.concatenate %634, %636, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %638 = stablehlo.slice %633 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %639 = stablehlo.concatenate %635, %638, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %640 = stablehlo.dot_general %637, %630, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %641 = stablehlo.dot_general %639, %630, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %642 = stablehlo.add %641, %633 : tensor<128x2x4x4xf32>
    %643 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %644 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %645 = stablehlo.slice %640 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %646 = stablehlo.concatenate %643, %645, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %647 = stablehlo.slice %642 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %648 = stablehlo.concatenate %644, %647, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %649 = stablehlo.dot_general %646, %640, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %650 = stablehlo.dot_general %648, %640, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %651 = stablehlo.add %650, %642 : tensor<128x2x4x4xf32>
    %652 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %653 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %654 = stablehlo.slice %649 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %655 = stablehlo.concatenate %652, %654, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %656 = stablehlo.slice %651 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %657 = stablehlo.concatenate %653, %656, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %658 = stablehlo.dot_general %655, %649, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %659 = stablehlo.dot_general %657, %649, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %660 = stablehlo.add %659, %651 : tensor<128x2x4x4xf32>
    %661 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %662 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %663 = stablehlo.slice %658 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %664 = stablehlo.concatenate %661, %663, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %665 = stablehlo.slice %660 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %666 = stablehlo.concatenate %662, %665, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %667 = stablehlo.dot_general %664, %658, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %668 = stablehlo.dot_general %666, %658, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %669 = stablehlo.add %668, %660 : tensor<128x2x4x4xf32>
    %670 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %671 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %672 = stablehlo.slice %667 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %673 = stablehlo.concatenate %670, %672, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %674 = stablehlo.slice %669 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %675 = stablehlo.concatenate %671, %674, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %676 = stablehlo.dot_general %673, %667, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %677 = stablehlo.dot_general %675, %667, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %678 = stablehlo.add %677, %669 : tensor<128x2x4x4xf32>
    %679 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %680 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %681 = stablehlo.slice %676 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %682 = stablehlo.concatenate %679, %681, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %683 = stablehlo.slice %678 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %684 = stablehlo.concatenate %680, %683, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %685 = stablehlo.dot_general %682, %676, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %686 = stablehlo.dot_general %684, %676, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %687 = stablehlo.add %686, %678 : tensor<128x2x4x4xf32>
    %688 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %689 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %690 = stablehlo.slice %685 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %691 = stablehlo.concatenate %688, %690, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %692 = stablehlo.slice %687 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %693 = stablehlo.concatenate %689, %692, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %694 = stablehlo.dot_general %691, %685, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %695 = stablehlo.dot_general %693, %685, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %696 = stablehlo.add %695, %687 : tensor<128x2x4x4xf32>
    %697 = stablehlo.reshape %600 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %698 = stablehlo.dot_general %694, %697, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %699 = stablehlo.reshape %698 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %700 = stablehlo.reshape %699 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %701 = stablehlo.broadcast_in_dim %22, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %702 = stablehlo.dot_general %701, %700, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %703 = stablehlo.reshape %702 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %704 = stablehlo.dot_general %696, %697, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %705 = stablehlo.reshape %704 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %706 = stablehlo.add %703, %705 : tensor<128x2x4xf32>
    %707 = stablehlo.slice %694 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %708 = stablehlo.reshape %707 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %709 = stablehlo.slice %696 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %710 = stablehlo.reshape %709 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %711 = stablehlo.dot_general %22, %708, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %712 = stablehlo.add %711, %710 : tensor<2x4x4xf32>
    %713 = stablehlo.slice %517 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %714 = stablehlo.slice %566 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %715 = stablehlo.slice %586 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %716 = stablehlo.slice %550 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %717 = stablehlo.slice %587 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %718 = stablehlo.slice %588 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %719 = stablehlo.broadcast_in_dim %592, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %720 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %721 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %722 = stablehlo.broadcast_in_dim %714, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %723 = stablehlo.select %719, %722, %721 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %724 = stablehlo.broadcast_in_dim %717, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %725 = stablehlo.broadcast_in_dim %718, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %726 = stablehlo.multiply %724, %725 : tensor<128x2x4x4xf32>
    %727 = stablehlo.add %723, %726 : tensor<128x2x4x4xf32>
    %728 = stablehlo.broadcast_in_dim %716, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %729 = stablehlo.broadcast_in_dim %715, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %730 = stablehlo.multiply %728, %729 : tensor<128x2x4x4xf32>
    %731 = stablehlo.slice %599 [128:256] : (tensor<256xi32>) -> tensor<128xi32>
    %732 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %733 = stablehlo.compare LT, %731, %732, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %734 = stablehlo.convert %733 : (tensor<128xi1>) -> tensor<128xi32>
    %735 = stablehlo.negate %734 : tensor<128xi32>
    %736 = stablehlo.broadcast_in_dim %735, dims = [0] : (tensor<128xi32>) -> tensor<128x2x4x4xi32>
    %737 = stablehlo.bitcast_convert %727 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %738 = stablehlo.and %737, %736 : tensor<128x2x4x4xi32>
    %739 = stablehlo.not %736 : tensor<128x2x4x4xi32>
    %740 = stablehlo.bitcast_convert %720 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %741 = stablehlo.and %740, %739 : tensor<128x2x4x4xi32>
    %742 = stablehlo.or %738, %741 : tensor<128x2x4x4xi32>
    %743 = stablehlo.bitcast_convert %742 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %744 = stablehlo.bitcast_convert %730 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %745 = stablehlo.and %744, %736 : tensor<128x2x4x4xi32>
    %746 = stablehlo.bitcast_convert %745 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %747 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %748 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %749 = stablehlo.slice %743 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %750 = stablehlo.concatenate %747, %749, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %751 = stablehlo.slice %746 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %752 = stablehlo.concatenate %748, %751, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %753 = stablehlo.dot_general %750, %743, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %754 = stablehlo.dot_general %752, %743, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %755 = stablehlo.add %754, %746 : tensor<128x2x4x4xf32>
    %756 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %757 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %758 = stablehlo.slice %753 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %759 = stablehlo.concatenate %756, %758, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %760 = stablehlo.slice %755 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %761 = stablehlo.concatenate %757, %760, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %762 = stablehlo.dot_general %759, %753, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %763 = stablehlo.dot_general %761, %753, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %764 = stablehlo.add %763, %755 : tensor<128x2x4x4xf32>
    %765 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %766 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %767 = stablehlo.slice %762 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %768 = stablehlo.concatenate %765, %767, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %769 = stablehlo.slice %764 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %770 = stablehlo.concatenate %766, %769, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %771 = stablehlo.dot_general %768, %762, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %772 = stablehlo.dot_general %770, %762, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %773 = stablehlo.add %772, %764 : tensor<128x2x4x4xf32>
    %774 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %775 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %776 = stablehlo.slice %771 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %777 = stablehlo.concatenate %774, %776, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %778 = stablehlo.slice %773 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %779 = stablehlo.concatenate %775, %778, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %780 = stablehlo.dot_general %777, %771, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %781 = stablehlo.dot_general %779, %771, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %782 = stablehlo.add %781, %773 : tensor<128x2x4x4xf32>
    %783 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %784 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %785 = stablehlo.slice %780 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %786 = stablehlo.concatenate %783, %785, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %787 = stablehlo.slice %782 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %788 = stablehlo.concatenate %784, %787, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %789 = stablehlo.dot_general %786, %780, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %790 = stablehlo.dot_general %788, %780, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %791 = stablehlo.add %790, %782 : tensor<128x2x4x4xf32>
    %792 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %793 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %794 = stablehlo.slice %789 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %795 = stablehlo.concatenate %792, %794, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %796 = stablehlo.slice %791 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %797 = stablehlo.concatenate %793, %796, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %798 = stablehlo.dot_general %795, %789, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %799 = stablehlo.dot_general %797, %789, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %800 = stablehlo.add %799, %791 : tensor<128x2x4x4xf32>
    %801 = stablehlo.broadcast_in_dim %597, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %802 = stablehlo.broadcast_in_dim %598, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %803 = stablehlo.slice %798 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %804 = stablehlo.concatenate %801, %803, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %805 = stablehlo.slice %800 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %806 = stablehlo.concatenate %802, %805, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %807 = stablehlo.dot_general %804, %798, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %808 = stablehlo.dot_general %806, %798, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %809 = stablehlo.add %808, %800 : tensor<128x2x4x4xf32>
    %810 = stablehlo.reshape %713 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %811 = stablehlo.dot_general %807, %810, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %812 = stablehlo.reshape %811 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %813 = stablehlo.reshape %812 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %814 = stablehlo.broadcast_in_dim %712, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %815 = stablehlo.dot_general %814, %813, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %816 = stablehlo.reshape %815 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %817 = stablehlo.dot_general %809, %810, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %818 = stablehlo.reshape %817 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %819 = stablehlo.add %816, %818 : tensor<128x2x4xf32>
    %820 = stablehlo.concatenate %706, %819, dim = 0 : (tensor<128x2x4xf32>, tensor<128x2x4xf32>) -> tensor<256x2x4xf32>
    %821 = stablehlo.slice %807 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %822 = stablehlo.reshape %821 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %823 = stablehlo.slice %809 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %824 = stablehlo.reshape %823 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %825 = stablehlo.dot_general %712, %822, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %826 = stablehlo.add %825, %824 : tensor<2x4x4xf32>
    %827 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %828 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %829 = stablehlo.broadcast_in_dim %828, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %830 = stablehlo.reduce(%820 init: %827) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %831 = stablehlo.multiply %830, %829 : tensor<256x2xf32>
    %832 = stablehlo.broadcast_in_dim %831, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %833 = stablehlo.subtract %820, %832 : tensor<256x2x4xf32>
    %834 = stablehlo.multiply %833, %833 : tensor<256x2x4xf32>
    %835 = stablehlo.reduce(%834 init: %827) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %836 = stablehlo.multiply %835, %829 : tensor<256x2xf32>
    %837 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %838 = stablehlo.broadcast_in_dim %837, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %839 = stablehlo.add %836, %838 : tensor<256x2xf32>
    %840 = stablehlo.sqrt %839 : tensor<256x2xf32>
    %841 = stablehlo.broadcast_in_dim %840, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %842 = stablehlo.divide %833, %841 : tensor<256x2x4xf32>
    %843 = stablehlo.reshape %arg47 : (tensor<8xf32>) -> tensor<2x4xf32>
    %844 = stablehlo.broadcast_in_dim %843, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %845 = stablehlo.reshape %arg48 : (tensor<8xf32>) -> tensor<2x4xf32>
    %846 = stablehlo.broadcast_in_dim %845, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %847 = stablehlo.multiply %842, %844 : tensor<256x2x4xf32>
    %848 = stablehlo.add %847, %846 : tensor<256x2x4xf32>
    %849 = stablehlo.broadcast_in_dim %arg42, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %850 = stablehlo.multiply %517, %513 : tensor<256x2x4xf32>
    %851 = stablehlo.multiply %850, %849 : tensor<256x2x4xf32>
    %852 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %853 = stablehlo.reduce(%851 init: %852) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %854 = stablehlo.broadcast_in_dim %853, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %855 = stablehlo.multiply %854, %550 : tensor<256x2x4xf32>
    %856 = stablehlo.add %848, %855 : tensor<256x2x4xf32>
    %857 = stablehlo.reshape %856 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %858 = stablehlo.multiply %857, %536 : tensor<256x8xf32>
    %859 = stablehlo.dot_general %858, %arg46, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %860 = stablehlo.add %446, %859 : tensor<256x8xf32>
    %861 = stablehlo.multiply %860, %860 : tensor<256x8xf32>
    %862 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %863 = stablehlo.reduce(%861 init: %862) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %864 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %865 = stablehlo.broadcast_in_dim %864, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %866 = stablehlo.divide %863, %865 : tensor<256xf32>
    %867 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %868 = stablehlo.broadcast_in_dim %867, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %869 = stablehlo.add %866, %868 : tensor<256xf32>
    %870 = stablehlo.rsqrt %869 : tensor<256xf32>
    %871 = stablehlo.broadcast_in_dim %870, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %872 = stablehlo.multiply %860, %871 : tensor<256x8xf32>
    %873 = stablehlo.reshape %arg33 : (tensor<8xf32>) -> tensor<8xf32>
    %874 = stablehlo.broadcast_in_dim %873, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %875 = stablehlo.multiply %872, %874 : tensor<256x8xf32>
    %876 = stablehlo.reshape %24 : (tensor<8xf32>) -> tensor<1x8xf32>
    %877 = stablehlo.slice %875 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %878 = stablehlo.concatenate %876, %877, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %879 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %880 = stablehlo.subtract %878, %875 : tensor<256x8xf32>
    %881 = stablehlo.multiply %880, %879 : tensor<256x8xf32>
    %882 = stablehlo.add %875, %881 : tensor<256x8xf32>
    %883 = stablehlo.dot_general %882, %arg60, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %884 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %885 = stablehlo.broadcast_in_dim %884, dims = [] : (tensor<f32>) -> tensor<256x16xf32>
    %886 = stablehlo.maximum %883, %885 : tensor<256x16xf32>
    %887 = stablehlo.multiply %886, %886 : tensor<256x16xf32>
    %888 = stablehlo.dot_general %887, %arg61, contracting_dims = [1] x [1] : (tensor<256x16xf32>, tensor<8x16xf32>) -> tensor<256x8xf32>
    %889 = stablehlo.add %860, %888 : tensor<256x8xf32>
    %890 = stablehlo.constant dense<1> : tensor<i32>
    %891 = stablehlo.constant dense<0> : tensor<i32>
    %892 = stablehlo.subtract %arg96, %890 : tensor<i32>
    %893 = stablehlo.maximum %892, %891 : tensor<i32>
    %894 = stablehlo.compare GT, %arg96, %891, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %895 = stablehlo.convert %894 : (tensor<i1>) -> tensor<i32>
    %896 = stablehlo.negate %895 : tensor<i32>
    %897 = stablehlo.broadcast_in_dim %896, dims = [] : (tensor<i32>) -> tensor<8xi32>
    %898 = stablehlo.dynamic_slice %489, %893, %891, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %899 = stablehlo.reshape %898 : (tensor<1x8xf32>) -> tensor<8xf32>
    %900 = stablehlo.reshape %23 : (tensor<8xf32>) -> tensor<8xf32>
    %901 = stablehlo.bitcast_convert %899 : (tensor<8xf32>) -> tensor<8xi32>
    %902 = stablehlo.and %901, %897 : tensor<8xi32>
    %903 = stablehlo.not %897 : tensor<8xi32>
    %904 = stablehlo.bitcast_convert %900 : (tensor<8xf32>) -> tensor<8xi32>
    %905 = stablehlo.and %904, %903 : tensor<8xi32>
    %906 = stablehlo.or %902, %905 : tensor<8xi32>
    %907 = stablehlo.bitcast_convert %906 : (tensor<8xi32>) -> tensor<8xf32>
    %908 = stablehlo.dynamic_slice %875, %893, %891, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %909 = stablehlo.reshape %908 : (tensor<1x8xf32>) -> tensor<8xf32>
    %910 = stablehlo.reshape %24 : (tensor<8xf32>) -> tensor<8xf32>
    %911 = stablehlo.bitcast_convert %909 : (tensor<8xf32>) -> tensor<8xi32>
    %912 = stablehlo.and %911, %897 : tensor<8xi32>
    %913 = stablehlo.not %897 : tensor<8xi32>
    %914 = stablehlo.bitcast_convert %910 : (tensor<8xf32>) -> tensor<8xi32>
    %915 = stablehlo.and %914, %913 : tensor<8xi32>
    %916 = stablehlo.or %912, %915 : tensor<8xi32>
    %917 = stablehlo.bitcast_convert %916 : (tensor<8xi32>) -> tensor<8xf32>
    %918 = stablehlo.multiply %889, %889 : tensor<256x8xf32>
    %919 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %920 = stablehlo.reduce(%918 init: %919) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %921 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %922 = stablehlo.broadcast_in_dim %921, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %923 = stablehlo.divide %920, %922 : tensor<256xf32>
    %924 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %925 = stablehlo.broadcast_in_dim %924, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %926 = stablehlo.add %923, %925 : tensor<256xf32>
    %927 = stablehlo.rsqrt %926 : tensor<256xf32>
    %928 = stablehlo.broadcast_in_dim %927, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %929 = stablehlo.multiply %889, %928 : tensor<256x8xf32>
    %930 = stablehlo.reshape %arg63 : (tensor<8xf32>) -> tensor<8xf32>
    %931 = stablehlo.broadcast_in_dim %930, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %932 = stablehlo.multiply %929, %931 : tensor<256x8xf32>
    %933 = stablehlo.reshape %29 : (tensor<8xf32>) -> tensor<1x8xf32>
    %934 = stablehlo.slice %932 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %935 = stablehlo.concatenate %933, %934, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %936 = stablehlo.subtract %935, %932 : tensor<256x8xf32>
    %937 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %938 = stablehlo.multiply %936, %937 : tensor<256x8xf32>
    %939 = stablehlo.add %932, %938 : tensor<256x8xf32>
    %940 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %941 = stablehlo.multiply %936, %940 : tensor<256x8xf32>
    %942 = stablehlo.add %932, %941 : tensor<256x8xf32>
    %943 = stablehlo.broadcast_in_dim %arg67, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %944 = stablehlo.multiply %936, %943 : tensor<256x8xf32>
    %945 = stablehlo.add %932, %944 : tensor<256x8xf32>
    %946 = stablehlo.broadcast_in_dim %arg68, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %947 = stablehlo.multiply %936, %946 : tensor<256x8xf32>
    %948 = stablehlo.add %932, %947 : tensor<256x8xf32>
    %949 = stablehlo.broadcast_in_dim %arg69, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %950 = stablehlo.multiply %936, %949 : tensor<256x8xf32>
    %951 = stablehlo.add %932, %950 : tensor<256x8xf32>
    %952 = stablehlo.broadcast_in_dim %arg70, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %953 = stablehlo.multiply %936, %952 : tensor<256x8xf32>
    %954 = stablehlo.add %932, %953 : tensor<256x8xf32>
    %955 = stablehlo.dot_general %945, %arg75, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %956 = stablehlo.reshape %955 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %957 = stablehlo.dot_general %948, %arg76, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %958 = stablehlo.reshape %957 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %959 = stablehlo.dot_general %939, %arg74, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %960 = stablehlo.reshape %959 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %961 = stablehlo.dot_general %951, %arg83, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %962 = stablehlo.dot_general %961, %arg84, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %963 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %964 = stablehlo.add %962, %963 : tensor<256x8xf32>
    %965 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %966 = stablehlo.broadcast_in_dim %965, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %967 = stablehlo.negate %964 : tensor<256x8xf32>
    %968 = stablehlo.exponential %967 : tensor<256x8xf32>
    %969 = stablehlo.add %966, %968 : tensor<256x8xf32>
    %970 = stablehlo.divide %966, %969 : tensor<256x8xf32>
    %971 = stablehlo.reshape %970 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %972 = stablehlo.dot_general %954, %arg86, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<3x8xf32>) -> tensor<256x3xf32>
    %973 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %974 = stablehlo.broadcast_in_dim %973, dims = [] : (tensor<f32>) -> tensor<256x3xf32>
    %975 = stablehlo.negate %972 : tensor<256x3xf32>
    %976 = stablehlo.exponential %975 : tensor<256x3xf32>
    %977 = stablehlo.add %974, %976 : tensor<256x3xf32>
    %978 = stablehlo.divide %974, %977 : tensor<256x3xf32>
    %979 = stablehlo.dot_general %978, %arg87, contracting_dims = [1] x [1] : (tensor<256x3xf32>, tensor<8x3xf32>) -> tensor<256x8xf32>
    %980 = stablehlo.dot_general %948, %arg88, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %981 = stablehlo.dot_general %980, %arg89, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %982 = stablehlo.broadcast_in_dim %arg90, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %983 = stablehlo.add %981, %982 : tensor<256x8xf32>
    %984 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %985 = stablehlo.broadcast_in_dim %984, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %986 = stablehlo.negate %983 : tensor<256x8xf32>
    %987 = stablehlo.exponential %986 : tensor<256x8xf32>
    %988 = stablehlo.add %985, %987 : tensor<256x8xf32>
    %989 = stablehlo.divide %985, %988 : tensor<256x8xf32>
    %990 = stablehlo.reshape %989 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %991 = stablehlo.subtract %86, %958 : tensor<256x2x4xf32>
    %992 = stablehlo.multiply %991, %990 : tensor<256x2x4xf32>
    %993 = stablehlo.add %958, %992 : tensor<256x2x4xf32>
    %994 = stablehlo.dot_general %942, %arg80, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %995 = stablehlo.tanh %994 : tensor<256x2xf32>
    %996 = stablehlo.dot_general %995, %arg81, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %997 = stablehlo.broadcast_in_dim %arg82, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %998 = stablehlo.add %996, %997 : tensor<256x8xf32>
    %999 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1000 = stablehlo.broadcast_in_dim %999, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %1001 = stablehlo.negate %998 : tensor<256x8xf32>
    %1002 = stablehlo.exponential %1001 : tensor<256x8xf32>
    %1003 = stablehlo.add %1000, %1002 : tensor<256x8xf32>
    %1004 = stablehlo.divide %1000, %1003 : tensor<256x8xf32>
    %1005 = stablehlo.reshape %1004 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %1006 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %1007 = stablehlo.broadcast_in_dim %1006, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %1008 = stablehlo.multiply %1007, %1005 : tensor<256x2x4xf32>
    %1009 = stablehlo.exponential %1008 : tensor<256x2x4xf32>
    %1010 = stablehlo.reshape %arg71 : (tensor<8xf32>) -> tensor<2x4xf32>
    %1011 = stablehlo.broadcast_in_dim %1010, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %1012 = stablehlo.multiply %956, %1011 : tensor<256x2x4xf32>
    %1013 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1014 = stablehlo.multiply %1012, %1012 : tensor<256x2x4xf32>
    %1015 = stablehlo.reduce(%1014 init: %1013) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %1016 = stablehlo.sqrt %1015 : tensor<256x2xf32>
    %1017 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %1018 = stablehlo.broadcast_in_dim %1017, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %1019 = stablehlo.maximum %1016, %1018 : tensor<256x2xf32>
    %1020 = stablehlo.broadcast_in_dim %1019, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %1021 = stablehlo.divide %1012, %1020 : tensor<256x2x4xf32>
    %1022 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1023 = stablehlo.broadcast_in_dim %1022, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %1024 = stablehlo.reshape %arg72 : (tensor<8xf32>) -> tensor<2x4xf32>
    %1025 = stablehlo.broadcast_in_dim %1024, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %1026 = stablehlo.subtract %971, %1023 : tensor<256x2x4xf32>
    %1027 = stablehlo.multiply %1026, %1025 : tensor<256x2x4xf32>
    %1028 = stablehlo.add %1023, %1027 : tensor<256x2x4xf32>
    %1029 = stablehlo.multiply %956, %1028 : tensor<256x2x4xf32>
    %1030 = stablehlo.negate %1021 : tensor<256x2x4xf32>
    %1031 = stablehlo.multiply %1021, %971 : tensor<256x2x4xf32>
    %1032 = stablehlo.iota dim = 0 : tensor<4xi32>
    %1033 = stablehlo.broadcast_in_dim %1032, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %1034 = stablehlo.broadcast_in_dim %1032, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %1035 = stablehlo.compare EQ, %1033, %1034, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %1036 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %1037 = stablehlo.broadcast_in_dim %1036, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %1038 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1039 = stablehlo.broadcast_in_dim %1038, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %1040 = stablehlo.select %1035, %1037, %1039 : tensor<4x4xi1>, tensor<4x4xf32>
    %1041 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1042 = stablehlo.iota dim = 0 : tensor<256xi32>
    %1043 = stablehlo.slice %960 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1044 = stablehlo.slice %1009 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1045 = stablehlo.slice %1029 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1046 = stablehlo.slice %993 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1047 = stablehlo.slice %1030 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1048 = stablehlo.slice %1031 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1049 = stablehlo.broadcast_in_dim %1035, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %1050 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %1051 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %1052 = stablehlo.broadcast_in_dim %1044, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1053 = stablehlo.select %1049, %1052, %1051 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %1054 = stablehlo.broadcast_in_dim %1047, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1055 = stablehlo.broadcast_in_dim %1048, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1056 = stablehlo.multiply %1054, %1055 : tensor<128x2x4x4xf32>
    %1057 = stablehlo.add %1053, %1056 : tensor<128x2x4x4xf32>
    %1058 = stablehlo.broadcast_in_dim %1046, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1059 = stablehlo.broadcast_in_dim %1045, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1060 = stablehlo.multiply %1058, %1059 : tensor<128x2x4x4xf32>
    %1061 = stablehlo.slice %1042 [0:128] : (tensor<256xi32>) -> tensor<128xi32>
    %1062 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %1063 = stablehlo.compare LT, %1061, %1062, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %1064 = stablehlo.convert %1063 : (tensor<128xi1>) -> tensor<128xi32>
    %1065 = stablehlo.negate %1064 : tensor<128xi32>
    %1066 = stablehlo.broadcast_in_dim %1065, dims = [0] : (tensor<128xi32>) -> tensor<128x2x4x4xi32>
    %1067 = stablehlo.bitcast_convert %1057 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %1068 = stablehlo.and %1067, %1066 : tensor<128x2x4x4xi32>
    %1069 = stablehlo.not %1066 : tensor<128x2x4x4xi32>
    %1070 = stablehlo.bitcast_convert %1050 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %1071 = stablehlo.and %1070, %1069 : tensor<128x2x4x4xi32>
    %1072 = stablehlo.or %1068, %1071 : tensor<128x2x4x4xi32>
    %1073 = stablehlo.bitcast_convert %1072 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %1074 = stablehlo.bitcast_convert %1060 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %1075 = stablehlo.and %1074, %1066 : tensor<128x2x4x4xi32>
    %1076 = stablehlo.bitcast_convert %1075 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %1077 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %1078 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %1079 = stablehlo.slice %1073 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %1080 = stablehlo.concatenate %1077, %1079, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1081 = stablehlo.slice %1076 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %1082 = stablehlo.concatenate %1078, %1081, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1083 = stablehlo.dot_general %1080, %1073, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1084 = stablehlo.dot_general %1082, %1073, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1085 = stablehlo.add %1084, %1076 : tensor<128x2x4x4xf32>
    %1086 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %1087 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %1088 = stablehlo.slice %1083 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %1089 = stablehlo.concatenate %1086, %1088, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1090 = stablehlo.slice %1085 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %1091 = stablehlo.concatenate %1087, %1090, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1092 = stablehlo.dot_general %1089, %1083, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1093 = stablehlo.dot_general %1091, %1083, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1094 = stablehlo.add %1093, %1085 : tensor<128x2x4x4xf32>
    %1095 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %1096 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %1097 = stablehlo.slice %1092 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %1098 = stablehlo.concatenate %1095, %1097, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1099 = stablehlo.slice %1094 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %1100 = stablehlo.concatenate %1096, %1099, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1101 = stablehlo.dot_general %1098, %1092, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1102 = stablehlo.dot_general %1100, %1092, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1103 = stablehlo.add %1102, %1094 : tensor<128x2x4x4xf32>
    %1104 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %1105 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %1106 = stablehlo.slice %1101 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %1107 = stablehlo.concatenate %1104, %1106, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1108 = stablehlo.slice %1103 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %1109 = stablehlo.concatenate %1105, %1108, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1110 = stablehlo.dot_general %1107, %1101, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1111 = stablehlo.dot_general %1109, %1101, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1112 = stablehlo.add %1111, %1103 : tensor<128x2x4x4xf32>
    %1113 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %1114 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %1115 = stablehlo.slice %1110 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %1116 = stablehlo.concatenate %1113, %1115, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1117 = stablehlo.slice %1112 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %1118 = stablehlo.concatenate %1114, %1117, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1119 = stablehlo.dot_general %1116, %1110, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1120 = stablehlo.dot_general %1118, %1110, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1121 = stablehlo.add %1120, %1112 : tensor<128x2x4x4xf32>
    %1122 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %1123 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %1124 = stablehlo.slice %1119 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %1125 = stablehlo.concatenate %1122, %1124, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1126 = stablehlo.slice %1121 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %1127 = stablehlo.concatenate %1123, %1126, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1128 = stablehlo.dot_general %1125, %1119, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1129 = stablehlo.dot_general %1127, %1119, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1130 = stablehlo.add %1129, %1121 : tensor<128x2x4x4xf32>
    %1131 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %1132 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %1133 = stablehlo.slice %1128 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %1134 = stablehlo.concatenate %1131, %1133, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1135 = stablehlo.slice %1130 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %1136 = stablehlo.concatenate %1132, %1135, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1137 = stablehlo.dot_general %1134, %1128, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1138 = stablehlo.dot_general %1136, %1128, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1139 = stablehlo.add %1138, %1130 : tensor<128x2x4x4xf32>
    %1140 = stablehlo.reshape %1043 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %1141 = stablehlo.dot_general %1137, %1140, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1142 = stablehlo.reshape %1141 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1143 = stablehlo.reshape %1142 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %1144 = stablehlo.broadcast_in_dim %28, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1145 = stablehlo.dot_general %1144, %1143, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1146 = stablehlo.reshape %1145 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1147 = stablehlo.dot_general %1139, %1140, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1148 = stablehlo.reshape %1147 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1149 = stablehlo.add %1146, %1148 : tensor<128x2x4xf32>
    %1150 = stablehlo.slice %1137 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1151 = stablehlo.reshape %1150 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %1152 = stablehlo.slice %1139 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1153 = stablehlo.reshape %1152 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %1154 = stablehlo.dot_general %28, %1151, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %1155 = stablehlo.add %1154, %1153 : tensor<2x4x4xf32>
    %1156 = stablehlo.slice %960 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1157 = stablehlo.slice %1009 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1158 = stablehlo.slice %1029 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1159 = stablehlo.slice %993 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1160 = stablehlo.slice %1030 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1161 = stablehlo.slice %1031 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1162 = stablehlo.broadcast_in_dim %1035, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %1163 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %1164 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %1165 = stablehlo.broadcast_in_dim %1157, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1166 = stablehlo.select %1162, %1165, %1164 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %1167 = stablehlo.broadcast_in_dim %1160, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1168 = stablehlo.broadcast_in_dim %1161, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1169 = stablehlo.multiply %1167, %1168 : tensor<128x2x4x4xf32>
    %1170 = stablehlo.add %1166, %1169 : tensor<128x2x4x4xf32>
    %1171 = stablehlo.broadcast_in_dim %1159, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1172 = stablehlo.broadcast_in_dim %1158, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1173 = stablehlo.multiply %1171, %1172 : tensor<128x2x4x4xf32>
    %1174 = stablehlo.slice %1042 [128:256] : (tensor<256xi32>) -> tensor<128xi32>
    %1175 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %1176 = stablehlo.compare LT, %1174, %1175, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %1177 = stablehlo.convert %1176 : (tensor<128xi1>) -> tensor<128xi32>
    %1178 = stablehlo.negate %1177 : tensor<128xi32>
    %1179 = stablehlo.broadcast_in_dim %1178, dims = [0] : (tensor<128xi32>) -> tensor<128x2x4x4xi32>
    %1180 = stablehlo.bitcast_convert %1170 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %1181 = stablehlo.and %1180, %1179 : tensor<128x2x4x4xi32>
    %1182 = stablehlo.not %1179 : tensor<128x2x4x4xi32>
    %1183 = stablehlo.bitcast_convert %1163 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %1184 = stablehlo.and %1183, %1182 : tensor<128x2x4x4xi32>
    %1185 = stablehlo.or %1181, %1184 : tensor<128x2x4x4xi32>
    %1186 = stablehlo.bitcast_convert %1185 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %1187 = stablehlo.bitcast_convert %1173 : (tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xi32>
    %1188 = stablehlo.and %1187, %1179 : tensor<128x2x4x4xi32>
    %1189 = stablehlo.bitcast_convert %1188 : (tensor<128x2x4x4xi32>) -> tensor<128x2x4x4xf32>
    %1190 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %1191 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %1192 = stablehlo.slice %1186 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %1193 = stablehlo.concatenate %1190, %1192, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1194 = stablehlo.slice %1189 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %1195 = stablehlo.concatenate %1191, %1194, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1196 = stablehlo.dot_general %1193, %1186, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1197 = stablehlo.dot_general %1195, %1186, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1198 = stablehlo.add %1197, %1189 : tensor<128x2x4x4xf32>
    %1199 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %1200 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %1201 = stablehlo.slice %1196 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %1202 = stablehlo.concatenate %1199, %1201, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1203 = stablehlo.slice %1198 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %1204 = stablehlo.concatenate %1200, %1203, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1205 = stablehlo.dot_general %1202, %1196, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1206 = stablehlo.dot_general %1204, %1196, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1207 = stablehlo.add %1206, %1198 : tensor<128x2x4x4xf32>
    %1208 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %1209 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %1210 = stablehlo.slice %1205 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %1211 = stablehlo.concatenate %1208, %1210, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1212 = stablehlo.slice %1207 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %1213 = stablehlo.concatenate %1209, %1212, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1214 = stablehlo.dot_general %1211, %1205, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1215 = stablehlo.dot_general %1213, %1205, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1216 = stablehlo.add %1215, %1207 : tensor<128x2x4x4xf32>
    %1217 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %1218 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %1219 = stablehlo.slice %1214 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %1220 = stablehlo.concatenate %1217, %1219, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1221 = stablehlo.slice %1216 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %1222 = stablehlo.concatenate %1218, %1221, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1223 = stablehlo.dot_general %1220, %1214, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1224 = stablehlo.dot_general %1222, %1214, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1225 = stablehlo.add %1224, %1216 : tensor<128x2x4x4xf32>
    %1226 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %1227 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %1228 = stablehlo.slice %1223 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %1229 = stablehlo.concatenate %1226, %1228, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1230 = stablehlo.slice %1225 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %1231 = stablehlo.concatenate %1227, %1230, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1232 = stablehlo.dot_general %1229, %1223, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1233 = stablehlo.dot_general %1231, %1223, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1234 = stablehlo.add %1233, %1225 : tensor<128x2x4x4xf32>
    %1235 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %1236 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %1237 = stablehlo.slice %1232 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %1238 = stablehlo.concatenate %1235, %1237, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1239 = stablehlo.slice %1234 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %1240 = stablehlo.concatenate %1236, %1239, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1241 = stablehlo.dot_general %1238, %1232, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1242 = stablehlo.dot_general %1240, %1232, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1243 = stablehlo.add %1242, %1234 : tensor<128x2x4x4xf32>
    %1244 = stablehlo.broadcast_in_dim %1040, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %1245 = stablehlo.broadcast_in_dim %1041, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %1246 = stablehlo.slice %1241 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %1247 = stablehlo.concatenate %1244, %1246, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1248 = stablehlo.slice %1243 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %1249 = stablehlo.concatenate %1245, %1248, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1250 = stablehlo.dot_general %1247, %1241, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1251 = stablehlo.dot_general %1249, %1241, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1252 = stablehlo.add %1251, %1243 : tensor<128x2x4x4xf32>
    %1253 = stablehlo.reshape %1156 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %1254 = stablehlo.dot_general %1250, %1253, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1255 = stablehlo.reshape %1254 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1256 = stablehlo.reshape %1255 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %1257 = stablehlo.broadcast_in_dim %1155, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1258 = stablehlo.dot_general %1257, %1256, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1259 = stablehlo.reshape %1258 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1260 = stablehlo.dot_general %1252, %1253, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1261 = stablehlo.reshape %1260 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1262 = stablehlo.add %1259, %1261 : tensor<128x2x4xf32>
    %1263 = stablehlo.concatenate %1149, %1262, dim = 0 : (tensor<128x2x4xf32>, tensor<128x2x4xf32>) -> tensor<256x2x4xf32>
    %1264 = stablehlo.slice %1250 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1265 = stablehlo.reshape %1264 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %1266 = stablehlo.slice %1252 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1267 = stablehlo.reshape %1266 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %1268 = stablehlo.dot_general %1155, %1265, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %1269 = stablehlo.add %1268, %1267 : tensor<2x4x4xf32>
    %1270 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1271 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %1272 = stablehlo.broadcast_in_dim %1271, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %1273 = stablehlo.reduce(%1263 init: %1270) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %1274 = stablehlo.multiply %1273, %1272 : tensor<256x2xf32>
    %1275 = stablehlo.broadcast_in_dim %1274, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %1276 = stablehlo.subtract %1263, %1275 : tensor<256x2x4xf32>
    %1277 = stablehlo.multiply %1276, %1276 : tensor<256x2x4xf32>
    %1278 = stablehlo.reduce(%1277 init: %1270) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %1279 = stablehlo.multiply %1278, %1272 : tensor<256x2xf32>
    %1280 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %1281 = stablehlo.broadcast_in_dim %1280, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %1282 = stablehlo.add %1279, %1281 : tensor<256x2xf32>
    %1283 = stablehlo.sqrt %1282 : tensor<256x2xf32>
    %1284 = stablehlo.broadcast_in_dim %1283, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %1285 = stablehlo.divide %1276, %1284 : tensor<256x2x4xf32>
    %1286 = stablehlo.reshape %arg78 : (tensor<8xf32>) -> tensor<2x4xf32>
    %1287 = stablehlo.broadcast_in_dim %1286, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %1288 = stablehlo.reshape %arg79 : (tensor<8xf32>) -> tensor<2x4xf32>
    %1289 = stablehlo.broadcast_in_dim %1288, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %1290 = stablehlo.multiply %1285, %1287 : tensor<256x2x4xf32>
    %1291 = stablehlo.add %1290, %1289 : tensor<256x2x4xf32>
    %1292 = stablehlo.broadcast_in_dim %arg73, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %1293 = stablehlo.multiply %960, %956 : tensor<256x2x4xf32>
    %1294 = stablehlo.multiply %1293, %1292 : tensor<256x2x4xf32>
    %1295 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1296 = stablehlo.reduce(%1294 init: %1295) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %1297 = stablehlo.broadcast_in_dim %1296, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %1298 = stablehlo.multiply %1297, %993 : tensor<256x2x4xf32>
    %1299 = stablehlo.add %1291, %1298 : tensor<256x2x4xf32>
    %1300 = stablehlo.reshape %1299 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %1301 = stablehlo.multiply %1300, %979 : tensor<256x8xf32>
    %1302 = stablehlo.dot_general %1301, %arg77, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %1303 = stablehlo.add %889, %1302 : tensor<256x8xf32>
    %1304 = stablehlo.multiply %1303, %1303 : tensor<256x8xf32>
    %1305 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1306 = stablehlo.reduce(%1304 init: %1305) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %1307 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1308 = stablehlo.broadcast_in_dim %1307, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1309 = stablehlo.divide %1306, %1308 : tensor<256xf32>
    %1310 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %1311 = stablehlo.broadcast_in_dim %1310, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1312 = stablehlo.add %1309, %1311 : tensor<256xf32>
    %1313 = stablehlo.rsqrt %1312 : tensor<256xf32>
    %1314 = stablehlo.broadcast_in_dim %1313, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %1315 = stablehlo.multiply %1303, %1314 : tensor<256x8xf32>
    %1316 = stablehlo.reshape %arg64 : (tensor<8xf32>) -> tensor<8xf32>
    %1317 = stablehlo.broadcast_in_dim %1316, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %1318 = stablehlo.multiply %1315, %1317 : tensor<256x8xf32>
    %1319 = stablehlo.reshape %30 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1320 = stablehlo.slice %1318 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %1321 = stablehlo.concatenate %1319, %1320, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %1322 = stablehlo.broadcast_in_dim %arg93, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %1323 = stablehlo.subtract %1321, %1318 : tensor<256x8xf32>
    %1324 = stablehlo.multiply %1323, %1322 : tensor<256x8xf32>
    %1325 = stablehlo.add %1318, %1324 : tensor<256x8xf32>
    %1326 = stablehlo.dot_general %1325, %arg91, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %1327 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1328 = stablehlo.broadcast_in_dim %1327, dims = [] : (tensor<f32>) -> tensor<256x16xf32>
    %1329 = stablehlo.maximum %1326, %1328 : tensor<256x16xf32>
    %1330 = stablehlo.multiply %1329, %1329 : tensor<256x16xf32>
    %1331 = stablehlo.dot_general %1330, %arg92, contracting_dims = [1] x [1] : (tensor<256x16xf32>, tensor<8x16xf32>) -> tensor<256x8xf32>
    %1332 = stablehlo.add %1303, %1331 : tensor<256x8xf32>
    %1333 = stablehlo.constant dense<1> : tensor<i32>
    %1334 = stablehlo.constant dense<0> : tensor<i32>
    %1335 = stablehlo.subtract %arg96, %1333 : tensor<i32>
    %1336 = stablehlo.maximum %1335, %1334 : tensor<i32>
    %1337 = stablehlo.compare GT, %arg96, %1334, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %1338 = stablehlo.convert %1337 : (tensor<i1>) -> tensor<i32>
    %1339 = stablehlo.negate %1338 : tensor<i32>
    %1340 = stablehlo.broadcast_in_dim %1339, dims = [] : (tensor<i32>) -> tensor<8xi32>
    %1341 = stablehlo.dynamic_slice %932, %1336, %1334, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1342 = stablehlo.reshape %1341 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1343 = stablehlo.reshape %29 : (tensor<8xf32>) -> tensor<8xf32>
    %1344 = stablehlo.bitcast_convert %1342 : (tensor<8xf32>) -> tensor<8xi32>
    %1345 = stablehlo.and %1344, %1340 : tensor<8xi32>
    %1346 = stablehlo.not %1340 : tensor<8xi32>
    %1347 = stablehlo.bitcast_convert %1343 : (tensor<8xf32>) -> tensor<8xi32>
    %1348 = stablehlo.and %1347, %1346 : tensor<8xi32>
    %1349 = stablehlo.or %1345, %1348 : tensor<8xi32>
    %1350 = stablehlo.bitcast_convert %1349 : (tensor<8xi32>) -> tensor<8xf32>
    %1351 = stablehlo.dynamic_slice %1318, %1336, %1334, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1352 = stablehlo.reshape %1351 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1353 = stablehlo.reshape %30 : (tensor<8xf32>) -> tensor<8xf32>
    %1354 = stablehlo.bitcast_convert %1352 : (tensor<8xf32>) -> tensor<8xi32>
    %1355 = stablehlo.and %1354, %1340 : tensor<8xi32>
    %1356 = stablehlo.not %1340 : tensor<8xi32>
    %1357 = stablehlo.bitcast_convert %1353 : (tensor<8xf32>) -> tensor<8xi32>
    %1358 = stablehlo.and %1357, %1356 : tensor<8xi32>
    %1359 = stablehlo.or %1355, %1358 : tensor<8xi32>
    %1360 = stablehlo.bitcast_convert %1359 : (tensor<8xi32>) -> tensor<8xf32>
    %1361 = stablehlo.multiply %1332, %1332 : tensor<256x8xf32>
    %1362 = stablehlo.reduce(%1361 init: %0) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %1363 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1364 = stablehlo.divide %1362, %1363 : tensor<256xf32>
    %1365 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1366 = stablehlo.add %1364, %1365 : tensor<256xf32>
    %1367 = stablehlo.rsqrt %1366 : tensor<256xf32>
    %1368 = stablehlo.broadcast_in_dim %1367, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %1369 = stablehlo.multiply %1332, %1368 : tensor<256x8xf32>
    %1370 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %1371 = stablehlo.multiply %1369, %1370 : tensor<256x8xf32>
    %1372 = stablehlo.constant dense<1> : tensor<i32>
    %1373 = stablehlo.subtract %arg96, %1372 : tensor<i32>
    %1374 = stablehlo.dynamic_slice %1371, %1373, %7, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1375 = stablehlo.reshape %1374 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1376 = stablehlo.dot_general %1375, %arg2, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<40x8xf32>) -> tensor<40xf32>
    %1377 = stablehlo.constant dense<0> : tensor<i32>
    %1378 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1379 = stablehlo.iota dim = 0 : tensor<40xi32>
    %1380:2 = stablehlo.reduce(%1376 init: %1378), (%1379 init: %1377) across dimensions = [0] : (tensor<40xf32>, tensor<40xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %1381 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1382 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1383 = stablehlo.or %1381, %1382 : tensor<i1>
      %1384 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1385 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %1386 = stablehlo.and %1384, %1385 : tensor<i1>
      %1387 = stablehlo.or %1383, %1386 : tensor<i1>
      %1388 = stablehlo.select %1383, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %1389 = stablehlo.select %1387, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %1388, %1389 : tensor<f32>, tensor<i32>
    }
    %1390 = stablehlo.constant dense<0> : tensor<i32>
    %1391 = stablehlo.constant dense<0> : tensor<i32>
    %1392 = stablehlo.reshape %383 : (tensor<2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1393 = stablehlo.dynamic_update_slice %arg97, %1392, %1390, %1391, %1391, %1391 : (tensor<3x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x4x4xf32>
    %1394 = stablehlo.reshape %464 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1395 = stablehlo.reshape %474 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1396 = stablehlo.dynamic_update_slice %arg98, %1394, %1390, %1391 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1397 = stablehlo.dynamic_update_slice %arg99, %1395, %1390, %1391 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1398 = stablehlo.constant dense<1> : tensor<i32>
    %1399 = stablehlo.constant dense<0> : tensor<i32>
    %1400 = stablehlo.reshape %826 : (tensor<2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1401 = stablehlo.dynamic_update_slice %1393, %1400, %1398, %1399, %1399, %1399 : (tensor<3x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x4x4xf32>
    %1402 = stablehlo.reshape %907 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1403 = stablehlo.reshape %917 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1404 = stablehlo.dynamic_update_slice %1396, %1402, %1398, %1399 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1405 = stablehlo.dynamic_update_slice %1397, %1403, %1398, %1399 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1406 = stablehlo.constant dense<2> : tensor<i32>
    %1407 = stablehlo.constant dense<0> : tensor<i32>
    %1408 = stablehlo.reshape %1269 : (tensor<2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1409 = stablehlo.dynamic_update_slice %1401, %1408, %1406, %1407, %1407, %1407 : (tensor<3x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x4x4xf32>
    %1410 = stablehlo.reshape %1350 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1411 = stablehlo.reshape %1360 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1412 = stablehlo.dynamic_update_slice %1404, %1410, %1406, %1407 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1413 = stablehlo.dynamic_update_slice %1405, %1411, %1406, %1407 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    return %1380#1, %1409, %1412, %1413 : tensor<i32>, tensor<3x2x4x4xf32>, tensor<3x8xf32>, tensor<3x8xf32>
  }
}
