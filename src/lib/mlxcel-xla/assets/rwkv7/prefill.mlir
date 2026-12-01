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
    %178 = stablehlo.broadcast_in_dim %177, dims = [0] : (tensor<128xi1>) -> tensor<128x2x4x4xi1>
    %179 = stablehlo.select %178, %171, %164 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %180 = stablehlo.select %178, %174, %165 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %181 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %182 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %183 = stablehlo.slice %179 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %184 = stablehlo.concatenate %181, %183, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %185 = stablehlo.slice %180 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %186 = stablehlo.concatenate %182, %185, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %187 = stablehlo.dot_general %184, %179, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %188 = stablehlo.dot_general %186, %179, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %189 = stablehlo.add %188, %180 : tensor<128x2x4x4xf32>
    %190 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %191 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %192 = stablehlo.slice %187 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %193 = stablehlo.concatenate %190, %192, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %194 = stablehlo.slice %189 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %195 = stablehlo.concatenate %191, %194, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %196 = stablehlo.dot_general %193, %187, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %197 = stablehlo.dot_general %195, %187, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %198 = stablehlo.add %197, %189 : tensor<128x2x4x4xf32>
    %199 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %200 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %201 = stablehlo.slice %196 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %202 = stablehlo.concatenate %199, %201, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %203 = stablehlo.slice %198 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %204 = stablehlo.concatenate %200, %203, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %205 = stablehlo.dot_general %202, %196, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %206 = stablehlo.dot_general %204, %196, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %207 = stablehlo.add %206, %198 : tensor<128x2x4x4xf32>
    %208 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %209 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %210 = stablehlo.slice %205 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %211 = stablehlo.concatenate %208, %210, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %212 = stablehlo.slice %207 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %213 = stablehlo.concatenate %209, %212, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %214 = stablehlo.dot_general %211, %205, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %215 = stablehlo.dot_general %213, %205, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %216 = stablehlo.add %215, %207 : tensor<128x2x4x4xf32>
    %217 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %218 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %219 = stablehlo.slice %214 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %220 = stablehlo.concatenate %217, %219, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %221 = stablehlo.slice %216 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %222 = stablehlo.concatenate %218, %221, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %223 = stablehlo.dot_general %220, %214, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %224 = stablehlo.dot_general %222, %214, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %225 = stablehlo.add %224, %216 : tensor<128x2x4x4xf32>
    %226 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %227 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %228 = stablehlo.slice %223 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %229 = stablehlo.concatenate %226, %228, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %230 = stablehlo.slice %225 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %231 = stablehlo.concatenate %227, %230, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %232 = stablehlo.dot_general %229, %223, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %233 = stablehlo.dot_general %231, %223, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %234 = stablehlo.add %233, %225 : tensor<128x2x4x4xf32>
    %235 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %236 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %237 = stablehlo.slice %232 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %238 = stablehlo.concatenate %235, %237, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %239 = stablehlo.slice %234 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %240 = stablehlo.concatenate %236, %239, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %241 = stablehlo.dot_general %238, %232, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %242 = stablehlo.dot_general %240, %232, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %243 = stablehlo.add %242, %234 : tensor<128x2x4x4xf32>
    %244 = stablehlo.reshape %157 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %245 = stablehlo.dot_general %241, %244, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %246 = stablehlo.reshape %245 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %247 = stablehlo.reshape %246 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %248 = stablehlo.broadcast_in_dim %16, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %249 = stablehlo.dot_general %248, %247, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %250 = stablehlo.reshape %249 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %251 = stablehlo.dot_general %243, %244, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %252 = stablehlo.reshape %251 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %253 = stablehlo.add %250, %252 : tensor<128x2x4xf32>
    %254 = stablehlo.slice %241 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %255 = stablehlo.reshape %254 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %256 = stablehlo.slice %243 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %257 = stablehlo.reshape %256 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %258 = stablehlo.dot_general %16, %255, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %259 = stablehlo.add %258, %257 : tensor<2x4x4xf32>
    %260 = stablehlo.slice %88 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %261 = stablehlo.slice %123 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %262 = stablehlo.slice %143 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %263 = stablehlo.slice %86 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %264 = stablehlo.slice %144 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %265 = stablehlo.slice %145 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %266 = stablehlo.broadcast_in_dim %149, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %267 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %268 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %269 = stablehlo.broadcast_in_dim %261, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %270 = stablehlo.select %266, %269, %268 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %271 = stablehlo.broadcast_in_dim %264, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %272 = stablehlo.broadcast_in_dim %265, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %273 = stablehlo.multiply %271, %272 : tensor<128x2x4x4xf32>
    %274 = stablehlo.add %270, %273 : tensor<128x2x4x4xf32>
    %275 = stablehlo.broadcast_in_dim %263, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %276 = stablehlo.broadcast_in_dim %262, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %277 = stablehlo.multiply %275, %276 : tensor<128x2x4x4xf32>
    %278 = stablehlo.slice %156 [128:256] : (tensor<256xi32>) -> tensor<128xi32>
    %279 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %280 = stablehlo.compare LT, %278, %279, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %281 = stablehlo.broadcast_in_dim %280, dims = [0] : (tensor<128xi1>) -> tensor<128x2x4x4xi1>
    %282 = stablehlo.select %281, %274, %267 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %283 = stablehlo.select %281, %277, %268 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %284 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %285 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %286 = stablehlo.slice %282 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %287 = stablehlo.concatenate %284, %286, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %288 = stablehlo.slice %283 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %289 = stablehlo.concatenate %285, %288, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %290 = stablehlo.dot_general %287, %282, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %291 = stablehlo.dot_general %289, %282, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %292 = stablehlo.add %291, %283 : tensor<128x2x4x4xf32>
    %293 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %294 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %295 = stablehlo.slice %290 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %296 = stablehlo.concatenate %293, %295, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %297 = stablehlo.slice %292 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %298 = stablehlo.concatenate %294, %297, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %299 = stablehlo.dot_general %296, %290, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %300 = stablehlo.dot_general %298, %290, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %301 = stablehlo.add %300, %292 : tensor<128x2x4x4xf32>
    %302 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %303 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %304 = stablehlo.slice %299 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %305 = stablehlo.concatenate %302, %304, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %306 = stablehlo.slice %301 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %307 = stablehlo.concatenate %303, %306, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %308 = stablehlo.dot_general %305, %299, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %309 = stablehlo.dot_general %307, %299, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %310 = stablehlo.add %309, %301 : tensor<128x2x4x4xf32>
    %311 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %312 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %313 = stablehlo.slice %308 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %314 = stablehlo.concatenate %311, %313, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %315 = stablehlo.slice %310 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %316 = stablehlo.concatenate %312, %315, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %317 = stablehlo.dot_general %314, %308, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %318 = stablehlo.dot_general %316, %308, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %319 = stablehlo.add %318, %310 : tensor<128x2x4x4xf32>
    %320 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %321 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %322 = stablehlo.slice %317 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %323 = stablehlo.concatenate %320, %322, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %324 = stablehlo.slice %319 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %325 = stablehlo.concatenate %321, %324, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %326 = stablehlo.dot_general %323, %317, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %327 = stablehlo.dot_general %325, %317, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %328 = stablehlo.add %327, %319 : tensor<128x2x4x4xf32>
    %329 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %330 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %331 = stablehlo.slice %326 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %332 = stablehlo.concatenate %329, %331, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %333 = stablehlo.slice %328 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %334 = stablehlo.concatenate %330, %333, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %335 = stablehlo.dot_general %332, %326, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %336 = stablehlo.dot_general %334, %326, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %337 = stablehlo.add %336, %328 : tensor<128x2x4x4xf32>
    %338 = stablehlo.broadcast_in_dim %154, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %339 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %340 = stablehlo.slice %335 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %341 = stablehlo.concatenate %338, %340, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %342 = stablehlo.slice %337 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %343 = stablehlo.concatenate %339, %342, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %344 = stablehlo.dot_general %341, %335, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %345 = stablehlo.dot_general %343, %335, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %346 = stablehlo.add %345, %337 : tensor<128x2x4x4xf32>
    %347 = stablehlo.reshape %260 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %348 = stablehlo.dot_general %344, %347, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %349 = stablehlo.reshape %348 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %350 = stablehlo.reshape %349 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %351 = stablehlo.broadcast_in_dim %259, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %352 = stablehlo.dot_general %351, %350, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %353 = stablehlo.reshape %352 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %354 = stablehlo.dot_general %346, %347, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %355 = stablehlo.reshape %354 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %356 = stablehlo.add %353, %355 : tensor<128x2x4xf32>
    %357 = stablehlo.concatenate %253, %356, dim = 0 : (tensor<128x2x4xf32>, tensor<128x2x4xf32>) -> tensor<256x2x4xf32>
    %358 = stablehlo.slice %344 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %359 = stablehlo.reshape %358 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %360 = stablehlo.slice %346 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %361 = stablehlo.reshape %360 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %362 = stablehlo.dot_general %259, %359, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %363 = stablehlo.add %362, %361 : tensor<2x4x4xf32>
    %364 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %365 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %366 = stablehlo.broadcast_in_dim %365, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %367 = stablehlo.reduce(%357 init: %364) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %368 = stablehlo.multiply %367, %366 : tensor<256x2xf32>
    %369 = stablehlo.broadcast_in_dim %368, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %370 = stablehlo.subtract %357, %369 : tensor<256x2x4xf32>
    %371 = stablehlo.multiply %370, %370 : tensor<256x2x4xf32>
    %372 = stablehlo.reduce(%371 init: %364) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %373 = stablehlo.multiply %372, %366 : tensor<256x2xf32>
    %374 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %375 = stablehlo.broadcast_in_dim %374, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %376 = stablehlo.add %373, %375 : tensor<256x2xf32>
    %377 = stablehlo.sqrt %376 : tensor<256x2xf32>
    %378 = stablehlo.broadcast_in_dim %377, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %379 = stablehlo.divide %370, %378 : tensor<256x2x4xf32>
    %380 = stablehlo.reshape %arg19 : (tensor<8xf32>) -> tensor<2x4xf32>
    %381 = stablehlo.broadcast_in_dim %380, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %382 = stablehlo.reshape %arg20 : (tensor<8xf32>) -> tensor<2x4xf32>
    %383 = stablehlo.broadcast_in_dim %382, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %384 = stablehlo.multiply %379, %381 : tensor<256x2x4xf32>
    %385 = stablehlo.add %384, %383 : tensor<256x2x4xf32>
    %386 = stablehlo.broadcast_in_dim %arg14, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %387 = stablehlo.multiply %88, %84 : tensor<256x2x4xf32>
    %388 = stablehlo.multiply %387, %386 : tensor<256x2x4xf32>
    %389 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %390 = stablehlo.reduce(%388 init: %389) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %391 = stablehlo.broadcast_in_dim %390, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %392 = stablehlo.multiply %391, %86 : tensor<256x2x4xf32>
    %393 = stablehlo.add %385, %392 : tensor<256x2x4xf32>
    %394 = stablehlo.reshape %393 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %395 = stablehlo.multiply %394, %107 : tensor<256x8xf32>
    %396 = stablehlo.dot_general %395, %arg18, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %397 = stablehlo.add %45, %396 : tensor<256x8xf32>
    %398 = stablehlo.multiply %397, %397 : tensor<256x8xf32>
    %399 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %400 = stablehlo.reduce(%398 init: %399) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %401 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %402 = stablehlo.broadcast_in_dim %401, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %403 = stablehlo.divide %400, %402 : tensor<256xf32>
    %404 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %405 = stablehlo.broadcast_in_dim %404, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %406 = stablehlo.add %403, %405 : tensor<256xf32>
    %407 = stablehlo.rsqrt %406 : tensor<256xf32>
    %408 = stablehlo.broadcast_in_dim %407, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %409 = stablehlo.multiply %397, %408 : tensor<256x8xf32>
    %410 = stablehlo.reshape %arg4 : (tensor<8xf32>) -> tensor<8xf32>
    %411 = stablehlo.broadcast_in_dim %410, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %412 = stablehlo.multiply %409, %411 : tensor<256x8xf32>
    %413 = stablehlo.reshape %18 : (tensor<8xf32>) -> tensor<1x8xf32>
    %414 = stablehlo.slice %412 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %415 = stablehlo.concatenate %413, %414, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %416 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %417 = stablehlo.subtract %415, %412 : tensor<256x8xf32>
    %418 = stablehlo.multiply %417, %416 : tensor<256x8xf32>
    %419 = stablehlo.add %412, %418 : tensor<256x8xf32>
    %420 = stablehlo.dot_general %419, %arg29, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %421 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %422 = stablehlo.broadcast_in_dim %421, dims = [] : (tensor<f32>) -> tensor<256x16xf32>
    %423 = stablehlo.maximum %420, %422 : tensor<256x16xf32>
    %424 = stablehlo.multiply %423, %423 : tensor<256x16xf32>
    %425 = stablehlo.dot_general %424, %arg30, contracting_dims = [1] x [1] : (tensor<256x16xf32>, tensor<8x16xf32>) -> tensor<256x8xf32>
    %426 = stablehlo.add %397, %425 : tensor<256x8xf32>
    %427 = stablehlo.constant dense<1> : tensor<i32>
    %428 = stablehlo.constant dense<0> : tensor<i32>
    %429 = stablehlo.subtract %arg96, %427 : tensor<i32>
    %430 = stablehlo.maximum %429, %428 : tensor<i32>
    %431 = stablehlo.dynamic_slice %60, %430, %428, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %432 = stablehlo.reshape %431 : (tensor<1x8xf32>) -> tensor<8xf32>
    %433 = stablehlo.compare GT, %arg96, %428, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %434 = stablehlo.broadcast_in_dim %433, dims = [] : (tensor<i1>) -> tensor<8xi1>
    %435 = stablehlo.reshape %17 : (tensor<8xf32>) -> tensor<8xf32>
    %436 = stablehlo.select %434, %432, %435 : tensor<8xi1>, tensor<8xf32>
    %437 = stablehlo.dynamic_slice %412, %430, %428, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %438 = stablehlo.reshape %437 : (tensor<1x8xf32>) -> tensor<8xf32>
    %439 = stablehlo.compare GT, %arg96, %428, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %440 = stablehlo.broadcast_in_dim %439, dims = [] : (tensor<i1>) -> tensor<8xi1>
    %441 = stablehlo.reshape %18 : (tensor<8xf32>) -> tensor<8xf32>
    %442 = stablehlo.select %440, %438, %441 : tensor<8xi1>, tensor<8xf32>
    %443 = stablehlo.multiply %426, %426 : tensor<256x8xf32>
    %444 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %445 = stablehlo.reduce(%443 init: %444) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %446 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %447 = stablehlo.broadcast_in_dim %446, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %448 = stablehlo.divide %445, %447 : tensor<256xf32>
    %449 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %450 = stablehlo.broadcast_in_dim %449, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %451 = stablehlo.add %448, %450 : tensor<256xf32>
    %452 = stablehlo.rsqrt %451 : tensor<256xf32>
    %453 = stablehlo.broadcast_in_dim %452, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %454 = stablehlo.multiply %426, %453 : tensor<256x8xf32>
    %455 = stablehlo.reshape %arg32 : (tensor<8xf32>) -> tensor<8xf32>
    %456 = stablehlo.broadcast_in_dim %455, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %457 = stablehlo.multiply %454, %456 : tensor<256x8xf32>
    %458 = stablehlo.reshape %23 : (tensor<8xf32>) -> tensor<1x8xf32>
    %459 = stablehlo.slice %457 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %460 = stablehlo.concatenate %458, %459, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %461 = stablehlo.subtract %460, %457 : tensor<256x8xf32>
    %462 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %463 = stablehlo.multiply %461, %462 : tensor<256x8xf32>
    %464 = stablehlo.add %457, %463 : tensor<256x8xf32>
    %465 = stablehlo.broadcast_in_dim %arg35, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %466 = stablehlo.multiply %461, %465 : tensor<256x8xf32>
    %467 = stablehlo.add %457, %466 : tensor<256x8xf32>
    %468 = stablehlo.broadcast_in_dim %arg36, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %469 = stablehlo.multiply %461, %468 : tensor<256x8xf32>
    %470 = stablehlo.add %457, %469 : tensor<256x8xf32>
    %471 = stablehlo.broadcast_in_dim %arg37, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %472 = stablehlo.multiply %461, %471 : tensor<256x8xf32>
    %473 = stablehlo.add %457, %472 : tensor<256x8xf32>
    %474 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %475 = stablehlo.multiply %461, %474 : tensor<256x8xf32>
    %476 = stablehlo.add %457, %475 : tensor<256x8xf32>
    %477 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %478 = stablehlo.multiply %461, %477 : tensor<256x8xf32>
    %479 = stablehlo.add %457, %478 : tensor<256x8xf32>
    %480 = stablehlo.dot_general %470, %arg44, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %481 = stablehlo.reshape %480 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %482 = stablehlo.dot_general %473, %arg45, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %483 = stablehlo.reshape %482 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %484 = stablehlo.dot_general %464, %arg43, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %485 = stablehlo.reshape %484 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %486 = stablehlo.dot_general %476, %arg52, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %487 = stablehlo.dot_general %486, %arg53, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %488 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %489 = stablehlo.add %487, %488 : tensor<256x8xf32>
    %490 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %491 = stablehlo.broadcast_in_dim %490, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %492 = stablehlo.negate %489 : tensor<256x8xf32>
    %493 = stablehlo.exponential %492 : tensor<256x8xf32>
    %494 = stablehlo.add %491, %493 : tensor<256x8xf32>
    %495 = stablehlo.divide %491, %494 : tensor<256x8xf32>
    %496 = stablehlo.reshape %495 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %497 = stablehlo.dot_general %479, %arg55, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<3x8xf32>) -> tensor<256x3xf32>
    %498 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %499 = stablehlo.broadcast_in_dim %498, dims = [] : (tensor<f32>) -> tensor<256x3xf32>
    %500 = stablehlo.negate %497 : tensor<256x3xf32>
    %501 = stablehlo.exponential %500 : tensor<256x3xf32>
    %502 = stablehlo.add %499, %501 : tensor<256x3xf32>
    %503 = stablehlo.divide %499, %502 : tensor<256x3xf32>
    %504 = stablehlo.dot_general %503, %arg56, contracting_dims = [1] x [1] : (tensor<256x3xf32>, tensor<8x3xf32>) -> tensor<256x8xf32>
    %505 = stablehlo.dot_general %473, %arg57, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %506 = stablehlo.dot_general %505, %arg58, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %507 = stablehlo.broadcast_in_dim %arg59, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %508 = stablehlo.add %506, %507 : tensor<256x8xf32>
    %509 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %510 = stablehlo.broadcast_in_dim %509, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %511 = stablehlo.negate %508 : tensor<256x8xf32>
    %512 = stablehlo.exponential %511 : tensor<256x8xf32>
    %513 = stablehlo.add %510, %512 : tensor<256x8xf32>
    %514 = stablehlo.divide %510, %513 : tensor<256x8xf32>
    %515 = stablehlo.reshape %514 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %516 = stablehlo.subtract %86, %483 : tensor<256x2x4xf32>
    %517 = stablehlo.multiply %516, %515 : tensor<256x2x4xf32>
    %518 = stablehlo.add %483, %517 : tensor<256x2x4xf32>
    %519 = stablehlo.dot_general %467, %arg49, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %520 = stablehlo.tanh %519 : tensor<256x2xf32>
    %521 = stablehlo.dot_general %520, %arg50, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %522 = stablehlo.broadcast_in_dim %arg51, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %523 = stablehlo.add %521, %522 : tensor<256x8xf32>
    %524 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %525 = stablehlo.broadcast_in_dim %524, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %526 = stablehlo.negate %523 : tensor<256x8xf32>
    %527 = stablehlo.exponential %526 : tensor<256x8xf32>
    %528 = stablehlo.add %525, %527 : tensor<256x8xf32>
    %529 = stablehlo.divide %525, %528 : tensor<256x8xf32>
    %530 = stablehlo.reshape %529 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %531 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %532 = stablehlo.broadcast_in_dim %531, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %533 = stablehlo.multiply %532, %530 : tensor<256x2x4xf32>
    %534 = stablehlo.exponential %533 : tensor<256x2x4xf32>
    %535 = stablehlo.reshape %arg40 : (tensor<8xf32>) -> tensor<2x4xf32>
    %536 = stablehlo.broadcast_in_dim %535, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %537 = stablehlo.multiply %481, %536 : tensor<256x2x4xf32>
    %538 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %539 = stablehlo.multiply %537, %537 : tensor<256x2x4xf32>
    %540 = stablehlo.reduce(%539 init: %538) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %541 = stablehlo.sqrt %540 : tensor<256x2xf32>
    %542 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %543 = stablehlo.broadcast_in_dim %542, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %544 = stablehlo.maximum %541, %543 : tensor<256x2xf32>
    %545 = stablehlo.broadcast_in_dim %544, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %546 = stablehlo.divide %537, %545 : tensor<256x2x4xf32>
    %547 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %548 = stablehlo.broadcast_in_dim %547, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %549 = stablehlo.reshape %arg41 : (tensor<8xf32>) -> tensor<2x4xf32>
    %550 = stablehlo.broadcast_in_dim %549, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %551 = stablehlo.subtract %496, %548 : tensor<256x2x4xf32>
    %552 = stablehlo.multiply %551, %550 : tensor<256x2x4xf32>
    %553 = stablehlo.add %548, %552 : tensor<256x2x4xf32>
    %554 = stablehlo.multiply %481, %553 : tensor<256x2x4xf32>
    %555 = stablehlo.negate %546 : tensor<256x2x4xf32>
    %556 = stablehlo.multiply %546, %496 : tensor<256x2x4xf32>
    %557 = stablehlo.iota dim = 0 : tensor<4xi32>
    %558 = stablehlo.broadcast_in_dim %557, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %559 = stablehlo.broadcast_in_dim %557, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %560 = stablehlo.compare EQ, %558, %559, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %561 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %562 = stablehlo.broadcast_in_dim %561, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %563 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %564 = stablehlo.broadcast_in_dim %563, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %565 = stablehlo.select %560, %562, %564 : tensor<4x4xi1>, tensor<4x4xf32>
    %566 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %567 = stablehlo.iota dim = 0 : tensor<256xi32>
    %568 = stablehlo.slice %485 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %569 = stablehlo.slice %534 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %570 = stablehlo.slice %554 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %571 = stablehlo.slice %518 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %572 = stablehlo.slice %555 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %573 = stablehlo.slice %556 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %574 = stablehlo.broadcast_in_dim %560, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %575 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %576 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %577 = stablehlo.broadcast_in_dim %569, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %578 = stablehlo.select %574, %577, %576 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %579 = stablehlo.broadcast_in_dim %572, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %580 = stablehlo.broadcast_in_dim %573, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %581 = stablehlo.multiply %579, %580 : tensor<128x2x4x4xf32>
    %582 = stablehlo.add %578, %581 : tensor<128x2x4x4xf32>
    %583 = stablehlo.broadcast_in_dim %571, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %584 = stablehlo.broadcast_in_dim %570, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %585 = stablehlo.multiply %583, %584 : tensor<128x2x4x4xf32>
    %586 = stablehlo.slice %567 [0:128] : (tensor<256xi32>) -> tensor<128xi32>
    %587 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %588 = stablehlo.compare LT, %586, %587, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %589 = stablehlo.broadcast_in_dim %588, dims = [0] : (tensor<128xi1>) -> tensor<128x2x4x4xi1>
    %590 = stablehlo.select %589, %582, %575 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %591 = stablehlo.select %589, %585, %576 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %592 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %593 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %594 = stablehlo.slice %590 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %595 = stablehlo.concatenate %592, %594, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %596 = stablehlo.slice %591 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %597 = stablehlo.concatenate %593, %596, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %598 = stablehlo.dot_general %595, %590, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %599 = stablehlo.dot_general %597, %590, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %600 = stablehlo.add %599, %591 : tensor<128x2x4x4xf32>
    %601 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %602 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %603 = stablehlo.slice %598 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %604 = stablehlo.concatenate %601, %603, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %605 = stablehlo.slice %600 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %606 = stablehlo.concatenate %602, %605, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %607 = stablehlo.dot_general %604, %598, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %608 = stablehlo.dot_general %606, %598, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %609 = stablehlo.add %608, %600 : tensor<128x2x4x4xf32>
    %610 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %611 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %612 = stablehlo.slice %607 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %613 = stablehlo.concatenate %610, %612, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %614 = stablehlo.slice %609 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %615 = stablehlo.concatenate %611, %614, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %616 = stablehlo.dot_general %613, %607, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %617 = stablehlo.dot_general %615, %607, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %618 = stablehlo.add %617, %609 : tensor<128x2x4x4xf32>
    %619 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %620 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %621 = stablehlo.slice %616 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %622 = stablehlo.concatenate %619, %621, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %623 = stablehlo.slice %618 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %624 = stablehlo.concatenate %620, %623, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %625 = stablehlo.dot_general %622, %616, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %626 = stablehlo.dot_general %624, %616, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %627 = stablehlo.add %626, %618 : tensor<128x2x4x4xf32>
    %628 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %629 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %630 = stablehlo.slice %625 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %631 = stablehlo.concatenate %628, %630, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %632 = stablehlo.slice %627 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %633 = stablehlo.concatenate %629, %632, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %634 = stablehlo.dot_general %631, %625, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %635 = stablehlo.dot_general %633, %625, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %636 = stablehlo.add %635, %627 : tensor<128x2x4x4xf32>
    %637 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %638 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %639 = stablehlo.slice %634 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %640 = stablehlo.concatenate %637, %639, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %641 = stablehlo.slice %636 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %642 = stablehlo.concatenate %638, %641, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %643 = stablehlo.dot_general %640, %634, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %644 = stablehlo.dot_general %642, %634, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %645 = stablehlo.add %644, %636 : tensor<128x2x4x4xf32>
    %646 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %647 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %648 = stablehlo.slice %643 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %649 = stablehlo.concatenate %646, %648, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %650 = stablehlo.slice %645 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %651 = stablehlo.concatenate %647, %650, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %652 = stablehlo.dot_general %649, %643, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %653 = stablehlo.dot_general %651, %643, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %654 = stablehlo.add %653, %645 : tensor<128x2x4x4xf32>
    %655 = stablehlo.reshape %568 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %656 = stablehlo.dot_general %652, %655, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %657 = stablehlo.reshape %656 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %658 = stablehlo.reshape %657 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %659 = stablehlo.broadcast_in_dim %22, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %660 = stablehlo.dot_general %659, %658, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %661 = stablehlo.reshape %660 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %662 = stablehlo.dot_general %654, %655, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %663 = stablehlo.reshape %662 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %664 = stablehlo.add %661, %663 : tensor<128x2x4xf32>
    %665 = stablehlo.slice %652 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %666 = stablehlo.reshape %665 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %667 = stablehlo.slice %654 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %668 = stablehlo.reshape %667 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %669 = stablehlo.dot_general %22, %666, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %670 = stablehlo.add %669, %668 : tensor<2x4x4xf32>
    %671 = stablehlo.slice %485 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %672 = stablehlo.slice %534 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %673 = stablehlo.slice %554 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %674 = stablehlo.slice %518 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %675 = stablehlo.slice %555 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %676 = stablehlo.slice %556 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %677 = stablehlo.broadcast_in_dim %560, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %678 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %679 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %680 = stablehlo.broadcast_in_dim %672, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %681 = stablehlo.select %677, %680, %679 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %682 = stablehlo.broadcast_in_dim %675, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %683 = stablehlo.broadcast_in_dim %676, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %684 = stablehlo.multiply %682, %683 : tensor<128x2x4x4xf32>
    %685 = stablehlo.add %681, %684 : tensor<128x2x4x4xf32>
    %686 = stablehlo.broadcast_in_dim %674, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %687 = stablehlo.broadcast_in_dim %673, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %688 = stablehlo.multiply %686, %687 : tensor<128x2x4x4xf32>
    %689 = stablehlo.slice %567 [128:256] : (tensor<256xi32>) -> tensor<128xi32>
    %690 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %691 = stablehlo.compare LT, %689, %690, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %692 = stablehlo.broadcast_in_dim %691, dims = [0] : (tensor<128xi1>) -> tensor<128x2x4x4xi1>
    %693 = stablehlo.select %692, %685, %678 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %694 = stablehlo.select %692, %688, %679 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %695 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %696 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %697 = stablehlo.slice %693 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %698 = stablehlo.concatenate %695, %697, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %699 = stablehlo.slice %694 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %700 = stablehlo.concatenate %696, %699, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %701 = stablehlo.dot_general %698, %693, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %702 = stablehlo.dot_general %700, %693, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %703 = stablehlo.add %702, %694 : tensor<128x2x4x4xf32>
    %704 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %705 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %706 = stablehlo.slice %701 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %707 = stablehlo.concatenate %704, %706, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %708 = stablehlo.slice %703 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %709 = stablehlo.concatenate %705, %708, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %710 = stablehlo.dot_general %707, %701, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %711 = stablehlo.dot_general %709, %701, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %712 = stablehlo.add %711, %703 : tensor<128x2x4x4xf32>
    %713 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %714 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %715 = stablehlo.slice %710 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %716 = stablehlo.concatenate %713, %715, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %717 = stablehlo.slice %712 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %718 = stablehlo.concatenate %714, %717, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %719 = stablehlo.dot_general %716, %710, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %720 = stablehlo.dot_general %718, %710, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %721 = stablehlo.add %720, %712 : tensor<128x2x4x4xf32>
    %722 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %723 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %724 = stablehlo.slice %719 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %725 = stablehlo.concatenate %722, %724, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %726 = stablehlo.slice %721 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %727 = stablehlo.concatenate %723, %726, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %728 = stablehlo.dot_general %725, %719, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %729 = stablehlo.dot_general %727, %719, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %730 = stablehlo.add %729, %721 : tensor<128x2x4x4xf32>
    %731 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %732 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %733 = stablehlo.slice %728 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %734 = stablehlo.concatenate %731, %733, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %735 = stablehlo.slice %730 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %736 = stablehlo.concatenate %732, %735, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %737 = stablehlo.dot_general %734, %728, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %738 = stablehlo.dot_general %736, %728, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %739 = stablehlo.add %738, %730 : tensor<128x2x4x4xf32>
    %740 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %741 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %742 = stablehlo.slice %737 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %743 = stablehlo.concatenate %740, %742, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %744 = stablehlo.slice %739 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %745 = stablehlo.concatenate %741, %744, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %746 = stablehlo.dot_general %743, %737, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %747 = stablehlo.dot_general %745, %737, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %748 = stablehlo.add %747, %739 : tensor<128x2x4x4xf32>
    %749 = stablehlo.broadcast_in_dim %565, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %750 = stablehlo.broadcast_in_dim %566, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %751 = stablehlo.slice %746 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %752 = stablehlo.concatenate %749, %751, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %753 = stablehlo.slice %748 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %754 = stablehlo.concatenate %750, %753, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %755 = stablehlo.dot_general %752, %746, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %756 = stablehlo.dot_general %754, %746, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %757 = stablehlo.add %756, %748 : tensor<128x2x4x4xf32>
    %758 = stablehlo.reshape %671 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %759 = stablehlo.dot_general %755, %758, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %760 = stablehlo.reshape %759 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %761 = stablehlo.reshape %760 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %762 = stablehlo.broadcast_in_dim %670, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %763 = stablehlo.dot_general %762, %761, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %764 = stablehlo.reshape %763 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %765 = stablehlo.dot_general %757, %758, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %766 = stablehlo.reshape %765 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %767 = stablehlo.add %764, %766 : tensor<128x2x4xf32>
    %768 = stablehlo.concatenate %664, %767, dim = 0 : (tensor<128x2x4xf32>, tensor<128x2x4xf32>) -> tensor<256x2x4xf32>
    %769 = stablehlo.slice %755 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %770 = stablehlo.reshape %769 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %771 = stablehlo.slice %757 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %772 = stablehlo.reshape %771 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %773 = stablehlo.dot_general %670, %770, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %774 = stablehlo.add %773, %772 : tensor<2x4x4xf32>
    %775 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %776 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %777 = stablehlo.broadcast_in_dim %776, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %778 = stablehlo.reduce(%768 init: %775) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %779 = stablehlo.multiply %778, %777 : tensor<256x2xf32>
    %780 = stablehlo.broadcast_in_dim %779, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %781 = stablehlo.subtract %768, %780 : tensor<256x2x4xf32>
    %782 = stablehlo.multiply %781, %781 : tensor<256x2x4xf32>
    %783 = stablehlo.reduce(%782 init: %775) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %784 = stablehlo.multiply %783, %777 : tensor<256x2xf32>
    %785 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %786 = stablehlo.broadcast_in_dim %785, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %787 = stablehlo.add %784, %786 : tensor<256x2xf32>
    %788 = stablehlo.sqrt %787 : tensor<256x2xf32>
    %789 = stablehlo.broadcast_in_dim %788, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %790 = stablehlo.divide %781, %789 : tensor<256x2x4xf32>
    %791 = stablehlo.reshape %arg47 : (tensor<8xf32>) -> tensor<2x4xf32>
    %792 = stablehlo.broadcast_in_dim %791, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %793 = stablehlo.reshape %arg48 : (tensor<8xf32>) -> tensor<2x4xf32>
    %794 = stablehlo.broadcast_in_dim %793, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %795 = stablehlo.multiply %790, %792 : tensor<256x2x4xf32>
    %796 = stablehlo.add %795, %794 : tensor<256x2x4xf32>
    %797 = stablehlo.broadcast_in_dim %arg42, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %798 = stablehlo.multiply %485, %481 : tensor<256x2x4xf32>
    %799 = stablehlo.multiply %798, %797 : tensor<256x2x4xf32>
    %800 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %801 = stablehlo.reduce(%799 init: %800) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %802 = stablehlo.broadcast_in_dim %801, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %803 = stablehlo.multiply %802, %518 : tensor<256x2x4xf32>
    %804 = stablehlo.add %796, %803 : tensor<256x2x4xf32>
    %805 = stablehlo.reshape %804 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %806 = stablehlo.multiply %805, %504 : tensor<256x8xf32>
    %807 = stablehlo.dot_general %806, %arg46, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %808 = stablehlo.add %426, %807 : tensor<256x8xf32>
    %809 = stablehlo.multiply %808, %808 : tensor<256x8xf32>
    %810 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %811 = stablehlo.reduce(%809 init: %810) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %812 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %813 = stablehlo.broadcast_in_dim %812, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %814 = stablehlo.divide %811, %813 : tensor<256xf32>
    %815 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %816 = stablehlo.broadcast_in_dim %815, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %817 = stablehlo.add %814, %816 : tensor<256xf32>
    %818 = stablehlo.rsqrt %817 : tensor<256xf32>
    %819 = stablehlo.broadcast_in_dim %818, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %820 = stablehlo.multiply %808, %819 : tensor<256x8xf32>
    %821 = stablehlo.reshape %arg33 : (tensor<8xf32>) -> tensor<8xf32>
    %822 = stablehlo.broadcast_in_dim %821, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %823 = stablehlo.multiply %820, %822 : tensor<256x8xf32>
    %824 = stablehlo.reshape %24 : (tensor<8xf32>) -> tensor<1x8xf32>
    %825 = stablehlo.slice %823 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %826 = stablehlo.concatenate %824, %825, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %827 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %828 = stablehlo.subtract %826, %823 : tensor<256x8xf32>
    %829 = stablehlo.multiply %828, %827 : tensor<256x8xf32>
    %830 = stablehlo.add %823, %829 : tensor<256x8xf32>
    %831 = stablehlo.dot_general %830, %arg60, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %832 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %833 = stablehlo.broadcast_in_dim %832, dims = [] : (tensor<f32>) -> tensor<256x16xf32>
    %834 = stablehlo.maximum %831, %833 : tensor<256x16xf32>
    %835 = stablehlo.multiply %834, %834 : tensor<256x16xf32>
    %836 = stablehlo.dot_general %835, %arg61, contracting_dims = [1] x [1] : (tensor<256x16xf32>, tensor<8x16xf32>) -> tensor<256x8xf32>
    %837 = stablehlo.add %808, %836 : tensor<256x8xf32>
    %838 = stablehlo.constant dense<1> : tensor<i32>
    %839 = stablehlo.constant dense<0> : tensor<i32>
    %840 = stablehlo.subtract %arg96, %838 : tensor<i32>
    %841 = stablehlo.maximum %840, %839 : tensor<i32>
    %842 = stablehlo.dynamic_slice %457, %841, %839, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %843 = stablehlo.reshape %842 : (tensor<1x8xf32>) -> tensor<8xf32>
    %844 = stablehlo.compare GT, %arg96, %839, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %845 = stablehlo.broadcast_in_dim %844, dims = [] : (tensor<i1>) -> tensor<8xi1>
    %846 = stablehlo.reshape %23 : (tensor<8xf32>) -> tensor<8xf32>
    %847 = stablehlo.select %845, %843, %846 : tensor<8xi1>, tensor<8xf32>
    %848 = stablehlo.dynamic_slice %823, %841, %839, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %849 = stablehlo.reshape %848 : (tensor<1x8xf32>) -> tensor<8xf32>
    %850 = stablehlo.compare GT, %arg96, %839, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %851 = stablehlo.broadcast_in_dim %850, dims = [] : (tensor<i1>) -> tensor<8xi1>
    %852 = stablehlo.reshape %24 : (tensor<8xf32>) -> tensor<8xf32>
    %853 = stablehlo.select %851, %849, %852 : tensor<8xi1>, tensor<8xf32>
    %854 = stablehlo.multiply %837, %837 : tensor<256x8xf32>
    %855 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %856 = stablehlo.reduce(%854 init: %855) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %857 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %858 = stablehlo.broadcast_in_dim %857, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %859 = stablehlo.divide %856, %858 : tensor<256xf32>
    %860 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %861 = stablehlo.broadcast_in_dim %860, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %862 = stablehlo.add %859, %861 : tensor<256xf32>
    %863 = stablehlo.rsqrt %862 : tensor<256xf32>
    %864 = stablehlo.broadcast_in_dim %863, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %865 = stablehlo.multiply %837, %864 : tensor<256x8xf32>
    %866 = stablehlo.reshape %arg63 : (tensor<8xf32>) -> tensor<8xf32>
    %867 = stablehlo.broadcast_in_dim %866, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %868 = stablehlo.multiply %865, %867 : tensor<256x8xf32>
    %869 = stablehlo.reshape %29 : (tensor<8xf32>) -> tensor<1x8xf32>
    %870 = stablehlo.slice %868 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %871 = stablehlo.concatenate %869, %870, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %872 = stablehlo.subtract %871, %868 : tensor<256x8xf32>
    %873 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %874 = stablehlo.multiply %872, %873 : tensor<256x8xf32>
    %875 = stablehlo.add %868, %874 : tensor<256x8xf32>
    %876 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %877 = stablehlo.multiply %872, %876 : tensor<256x8xf32>
    %878 = stablehlo.add %868, %877 : tensor<256x8xf32>
    %879 = stablehlo.broadcast_in_dim %arg67, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %880 = stablehlo.multiply %872, %879 : tensor<256x8xf32>
    %881 = stablehlo.add %868, %880 : tensor<256x8xf32>
    %882 = stablehlo.broadcast_in_dim %arg68, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %883 = stablehlo.multiply %872, %882 : tensor<256x8xf32>
    %884 = stablehlo.add %868, %883 : tensor<256x8xf32>
    %885 = stablehlo.broadcast_in_dim %arg69, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %886 = stablehlo.multiply %872, %885 : tensor<256x8xf32>
    %887 = stablehlo.add %868, %886 : tensor<256x8xf32>
    %888 = stablehlo.broadcast_in_dim %arg70, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %889 = stablehlo.multiply %872, %888 : tensor<256x8xf32>
    %890 = stablehlo.add %868, %889 : tensor<256x8xf32>
    %891 = stablehlo.dot_general %881, %arg75, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %892 = stablehlo.reshape %891 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %893 = stablehlo.dot_general %884, %arg76, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %894 = stablehlo.reshape %893 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %895 = stablehlo.dot_general %875, %arg74, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %896 = stablehlo.reshape %895 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %897 = stablehlo.dot_general %887, %arg83, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %898 = stablehlo.dot_general %897, %arg84, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %899 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %900 = stablehlo.add %898, %899 : tensor<256x8xf32>
    %901 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %902 = stablehlo.broadcast_in_dim %901, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %903 = stablehlo.negate %900 : tensor<256x8xf32>
    %904 = stablehlo.exponential %903 : tensor<256x8xf32>
    %905 = stablehlo.add %902, %904 : tensor<256x8xf32>
    %906 = stablehlo.divide %902, %905 : tensor<256x8xf32>
    %907 = stablehlo.reshape %906 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %908 = stablehlo.dot_general %890, %arg86, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<3x8xf32>) -> tensor<256x3xf32>
    %909 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %910 = stablehlo.broadcast_in_dim %909, dims = [] : (tensor<f32>) -> tensor<256x3xf32>
    %911 = stablehlo.negate %908 : tensor<256x3xf32>
    %912 = stablehlo.exponential %911 : tensor<256x3xf32>
    %913 = stablehlo.add %910, %912 : tensor<256x3xf32>
    %914 = stablehlo.divide %910, %913 : tensor<256x3xf32>
    %915 = stablehlo.dot_general %914, %arg87, contracting_dims = [1] x [1] : (tensor<256x3xf32>, tensor<8x3xf32>) -> tensor<256x8xf32>
    %916 = stablehlo.dot_general %884, %arg88, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %917 = stablehlo.dot_general %916, %arg89, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %918 = stablehlo.broadcast_in_dim %arg90, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %919 = stablehlo.add %917, %918 : tensor<256x8xf32>
    %920 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %921 = stablehlo.broadcast_in_dim %920, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %922 = stablehlo.negate %919 : tensor<256x8xf32>
    %923 = stablehlo.exponential %922 : tensor<256x8xf32>
    %924 = stablehlo.add %921, %923 : tensor<256x8xf32>
    %925 = stablehlo.divide %921, %924 : tensor<256x8xf32>
    %926 = stablehlo.reshape %925 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %927 = stablehlo.subtract %86, %894 : tensor<256x2x4xf32>
    %928 = stablehlo.multiply %927, %926 : tensor<256x2x4xf32>
    %929 = stablehlo.add %894, %928 : tensor<256x2x4xf32>
    %930 = stablehlo.dot_general %878, %arg80, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %931 = stablehlo.tanh %930 : tensor<256x2xf32>
    %932 = stablehlo.dot_general %931, %arg81, contracting_dims = [1] x [1] : (tensor<256x2xf32>, tensor<8x2xf32>) -> tensor<256x8xf32>
    %933 = stablehlo.broadcast_in_dim %arg82, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %934 = stablehlo.add %932, %933 : tensor<256x8xf32>
    %935 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %936 = stablehlo.broadcast_in_dim %935, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %937 = stablehlo.negate %934 : tensor<256x8xf32>
    %938 = stablehlo.exponential %937 : tensor<256x8xf32>
    %939 = stablehlo.add %936, %938 : tensor<256x8xf32>
    %940 = stablehlo.divide %936, %939 : tensor<256x8xf32>
    %941 = stablehlo.reshape %940 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %942 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %943 = stablehlo.broadcast_in_dim %942, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %944 = stablehlo.multiply %943, %941 : tensor<256x2x4xf32>
    %945 = stablehlo.exponential %944 : tensor<256x2x4xf32>
    %946 = stablehlo.reshape %arg71 : (tensor<8xf32>) -> tensor<2x4xf32>
    %947 = stablehlo.broadcast_in_dim %946, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %948 = stablehlo.multiply %892, %947 : tensor<256x2x4xf32>
    %949 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %950 = stablehlo.multiply %948, %948 : tensor<256x2x4xf32>
    %951 = stablehlo.reduce(%950 init: %949) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %952 = stablehlo.sqrt %951 : tensor<256x2xf32>
    %953 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %954 = stablehlo.broadcast_in_dim %953, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %955 = stablehlo.maximum %952, %954 : tensor<256x2xf32>
    %956 = stablehlo.broadcast_in_dim %955, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %957 = stablehlo.divide %948, %956 : tensor<256x2x4xf32>
    %958 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %959 = stablehlo.broadcast_in_dim %958, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %960 = stablehlo.reshape %arg72 : (tensor<8xf32>) -> tensor<2x4xf32>
    %961 = stablehlo.broadcast_in_dim %960, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %962 = stablehlo.subtract %907, %959 : tensor<256x2x4xf32>
    %963 = stablehlo.multiply %962, %961 : tensor<256x2x4xf32>
    %964 = stablehlo.add %959, %963 : tensor<256x2x4xf32>
    %965 = stablehlo.multiply %892, %964 : tensor<256x2x4xf32>
    %966 = stablehlo.negate %957 : tensor<256x2x4xf32>
    %967 = stablehlo.multiply %957, %907 : tensor<256x2x4xf32>
    %968 = stablehlo.iota dim = 0 : tensor<4xi32>
    %969 = stablehlo.broadcast_in_dim %968, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %970 = stablehlo.broadcast_in_dim %968, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %971 = stablehlo.compare EQ, %969, %970, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %972 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %973 = stablehlo.broadcast_in_dim %972, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %974 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %975 = stablehlo.broadcast_in_dim %974, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %976 = stablehlo.select %971, %973, %975 : tensor<4x4xi1>, tensor<4x4xf32>
    %977 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %978 = stablehlo.iota dim = 0 : tensor<256xi32>
    %979 = stablehlo.slice %896 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %980 = stablehlo.slice %945 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %981 = stablehlo.slice %965 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %982 = stablehlo.slice %929 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %983 = stablehlo.slice %966 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %984 = stablehlo.slice %967 [0:128, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %985 = stablehlo.broadcast_in_dim %971, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %986 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %987 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %988 = stablehlo.broadcast_in_dim %980, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %989 = stablehlo.select %985, %988, %987 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %990 = stablehlo.broadcast_in_dim %983, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %991 = stablehlo.broadcast_in_dim %984, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %992 = stablehlo.multiply %990, %991 : tensor<128x2x4x4xf32>
    %993 = stablehlo.add %989, %992 : tensor<128x2x4x4xf32>
    %994 = stablehlo.broadcast_in_dim %982, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %995 = stablehlo.broadcast_in_dim %981, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %996 = stablehlo.multiply %994, %995 : tensor<128x2x4x4xf32>
    %997 = stablehlo.slice %978 [0:128] : (tensor<256xi32>) -> tensor<128xi32>
    %998 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %999 = stablehlo.compare LT, %997, %998, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %1000 = stablehlo.broadcast_in_dim %999, dims = [0] : (tensor<128xi1>) -> tensor<128x2x4x4xi1>
    %1001 = stablehlo.select %1000, %993, %986 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %1002 = stablehlo.select %1000, %996, %987 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %1003 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %1004 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %1005 = stablehlo.slice %1001 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %1006 = stablehlo.concatenate %1003, %1005, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1007 = stablehlo.slice %1002 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %1008 = stablehlo.concatenate %1004, %1007, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1009 = stablehlo.dot_general %1006, %1001, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1010 = stablehlo.dot_general %1008, %1001, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1011 = stablehlo.add %1010, %1002 : tensor<128x2x4x4xf32>
    %1012 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %1013 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %1014 = stablehlo.slice %1009 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %1015 = stablehlo.concatenate %1012, %1014, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1016 = stablehlo.slice %1011 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %1017 = stablehlo.concatenate %1013, %1016, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1018 = stablehlo.dot_general %1015, %1009, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1019 = stablehlo.dot_general %1017, %1009, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1020 = stablehlo.add %1019, %1011 : tensor<128x2x4x4xf32>
    %1021 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %1022 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %1023 = stablehlo.slice %1018 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %1024 = stablehlo.concatenate %1021, %1023, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1025 = stablehlo.slice %1020 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %1026 = stablehlo.concatenate %1022, %1025, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1027 = stablehlo.dot_general %1024, %1018, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1028 = stablehlo.dot_general %1026, %1018, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1029 = stablehlo.add %1028, %1020 : tensor<128x2x4x4xf32>
    %1030 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %1031 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %1032 = stablehlo.slice %1027 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %1033 = stablehlo.concatenate %1030, %1032, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1034 = stablehlo.slice %1029 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %1035 = stablehlo.concatenate %1031, %1034, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1036 = stablehlo.dot_general %1033, %1027, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1037 = stablehlo.dot_general %1035, %1027, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1038 = stablehlo.add %1037, %1029 : tensor<128x2x4x4xf32>
    %1039 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %1040 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %1041 = stablehlo.slice %1036 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %1042 = stablehlo.concatenate %1039, %1041, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1043 = stablehlo.slice %1038 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %1044 = stablehlo.concatenate %1040, %1043, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1045 = stablehlo.dot_general %1042, %1036, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1046 = stablehlo.dot_general %1044, %1036, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1047 = stablehlo.add %1046, %1038 : tensor<128x2x4x4xf32>
    %1048 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %1049 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %1050 = stablehlo.slice %1045 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %1051 = stablehlo.concatenate %1048, %1050, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1052 = stablehlo.slice %1047 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %1053 = stablehlo.concatenate %1049, %1052, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1054 = stablehlo.dot_general %1051, %1045, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1055 = stablehlo.dot_general %1053, %1045, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1056 = stablehlo.add %1055, %1047 : tensor<128x2x4x4xf32>
    %1057 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %1058 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %1059 = stablehlo.slice %1054 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %1060 = stablehlo.concatenate %1057, %1059, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1061 = stablehlo.slice %1056 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %1062 = stablehlo.concatenate %1058, %1061, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1063 = stablehlo.dot_general %1060, %1054, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1064 = stablehlo.dot_general %1062, %1054, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1065 = stablehlo.add %1064, %1056 : tensor<128x2x4x4xf32>
    %1066 = stablehlo.reshape %979 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %1067 = stablehlo.dot_general %1063, %1066, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1068 = stablehlo.reshape %1067 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1069 = stablehlo.reshape %1068 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %1070 = stablehlo.broadcast_in_dim %28, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1071 = stablehlo.dot_general %1070, %1069, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1072 = stablehlo.reshape %1071 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1073 = stablehlo.dot_general %1065, %1066, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1074 = stablehlo.reshape %1073 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1075 = stablehlo.add %1072, %1074 : tensor<128x2x4xf32>
    %1076 = stablehlo.slice %1063 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1077 = stablehlo.reshape %1076 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %1078 = stablehlo.slice %1065 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1079 = stablehlo.reshape %1078 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %1080 = stablehlo.dot_general %28, %1077, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %1081 = stablehlo.add %1080, %1079 : tensor<2x4x4xf32>
    %1082 = stablehlo.slice %896 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1083 = stablehlo.slice %945 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1084 = stablehlo.slice %965 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1085 = stablehlo.slice %929 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1086 = stablehlo.slice %966 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1087 = stablehlo.slice %967 [128:256, 0:2, 0:4] : (tensor<256x2x4xf32>) -> tensor<128x2x4xf32>
    %1088 = stablehlo.broadcast_in_dim %971, dims = [2, 3] : (tensor<4x4xi1>) -> tensor<128x2x4x4xi1>
    %1089 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<128x2x4x4xf32>
    %1090 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<128x2x4x4xf32>
    %1091 = stablehlo.broadcast_in_dim %1083, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1092 = stablehlo.select %1088, %1091, %1090 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %1093 = stablehlo.broadcast_in_dim %1086, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1094 = stablehlo.broadcast_in_dim %1087, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1095 = stablehlo.multiply %1093, %1094 : tensor<128x2x4x4xf32>
    %1096 = stablehlo.add %1092, %1095 : tensor<128x2x4x4xf32>
    %1097 = stablehlo.broadcast_in_dim %1085, dims = [0, 1, 2] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1098 = stablehlo.broadcast_in_dim %1084, dims = [0, 1, 3] : (tensor<128x2x4xf32>) -> tensor<128x2x4x4xf32>
    %1099 = stablehlo.multiply %1097, %1098 : tensor<128x2x4x4xf32>
    %1100 = stablehlo.slice %978 [128:256] : (tensor<256xi32>) -> tensor<128xi32>
    %1101 = stablehlo.broadcast_in_dim %arg96, dims = [] : (tensor<i32>) -> tensor<128xi32>
    %1102 = stablehlo.compare LT, %1100, %1101, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
    %1103 = stablehlo.broadcast_in_dim %1102, dims = [0] : (tensor<128xi1>) -> tensor<128x2x4x4xi1>
    %1104 = stablehlo.select %1103, %1096, %1089 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %1105 = stablehlo.select %1103, %1099, %1090 : tensor<128x2x4x4xi1>, tensor<128x2x4x4xf32>
    %1106 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<1x2x4x4xf32>
    %1107 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<1x2x4x4xf32>
    %1108 = stablehlo.slice %1104 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %1109 = stablehlo.concatenate %1106, %1108, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1110 = stablehlo.slice %1105 [0:127, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<127x2x4x4xf32>
    %1111 = stablehlo.concatenate %1107, %1110, dim = 0 : (tensor<1x2x4x4xf32>, tensor<127x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1112 = stablehlo.dot_general %1109, %1104, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1113 = stablehlo.dot_general %1111, %1104, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1114 = stablehlo.add %1113, %1105 : tensor<128x2x4x4xf32>
    %1115 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<2x2x4x4xf32>
    %1116 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<2x2x4x4xf32>
    %1117 = stablehlo.slice %1112 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %1118 = stablehlo.concatenate %1115, %1117, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1119 = stablehlo.slice %1114 [0:126, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<126x2x4x4xf32>
    %1120 = stablehlo.concatenate %1116, %1119, dim = 0 : (tensor<2x2x4x4xf32>, tensor<126x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1121 = stablehlo.dot_general %1118, %1112, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1122 = stablehlo.dot_general %1120, %1112, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1123 = stablehlo.add %1122, %1114 : tensor<128x2x4x4xf32>
    %1124 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<4x2x4x4xf32>
    %1125 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<4x2x4x4xf32>
    %1126 = stablehlo.slice %1121 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %1127 = stablehlo.concatenate %1124, %1126, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1128 = stablehlo.slice %1123 [0:124, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<124x2x4x4xf32>
    %1129 = stablehlo.concatenate %1125, %1128, dim = 0 : (tensor<4x2x4x4xf32>, tensor<124x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1130 = stablehlo.dot_general %1127, %1121, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1131 = stablehlo.dot_general %1129, %1121, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1132 = stablehlo.add %1131, %1123 : tensor<128x2x4x4xf32>
    %1133 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<8x2x4x4xf32>
    %1134 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<8x2x4x4xf32>
    %1135 = stablehlo.slice %1130 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %1136 = stablehlo.concatenate %1133, %1135, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1137 = stablehlo.slice %1132 [0:120, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<120x2x4x4xf32>
    %1138 = stablehlo.concatenate %1134, %1137, dim = 0 : (tensor<8x2x4x4xf32>, tensor<120x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1139 = stablehlo.dot_general %1136, %1130, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1140 = stablehlo.dot_general %1138, %1130, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1141 = stablehlo.add %1140, %1132 : tensor<128x2x4x4xf32>
    %1142 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<16x2x4x4xf32>
    %1143 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<16x2x4x4xf32>
    %1144 = stablehlo.slice %1139 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %1145 = stablehlo.concatenate %1142, %1144, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1146 = stablehlo.slice %1141 [0:112, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<112x2x4x4xf32>
    %1147 = stablehlo.concatenate %1143, %1146, dim = 0 : (tensor<16x2x4x4xf32>, tensor<112x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1148 = stablehlo.dot_general %1145, %1139, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1149 = stablehlo.dot_general %1147, %1139, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1150 = stablehlo.add %1149, %1141 : tensor<128x2x4x4xf32>
    %1151 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<32x2x4x4xf32>
    %1152 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<32x2x4x4xf32>
    %1153 = stablehlo.slice %1148 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %1154 = stablehlo.concatenate %1151, %1153, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1155 = stablehlo.slice %1150 [0:96, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<96x2x4x4xf32>
    %1156 = stablehlo.concatenate %1152, %1155, dim = 0 : (tensor<32x2x4x4xf32>, tensor<96x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1157 = stablehlo.dot_general %1154, %1148, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1158 = stablehlo.dot_general %1156, %1148, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1159 = stablehlo.add %1158, %1150 : tensor<128x2x4x4xf32>
    %1160 = stablehlo.broadcast_in_dim %976, dims = [2, 3] : (tensor<4x4xf32>) -> tensor<64x2x4x4xf32>
    %1161 = stablehlo.broadcast_in_dim %977, dims = [] : (tensor<f32>) -> tensor<64x2x4x4xf32>
    %1162 = stablehlo.slice %1157 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %1163 = stablehlo.concatenate %1160, %1162, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1164 = stablehlo.slice %1159 [0:64, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<64x2x4x4xf32>
    %1165 = stablehlo.concatenate %1161, %1164, dim = 0 : (tensor<64x2x4x4xf32>, tensor<64x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1166 = stablehlo.dot_general %1163, %1157, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1167 = stablehlo.dot_general %1165, %1157, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1168 = stablehlo.add %1167, %1159 : tensor<128x2x4x4xf32>
    %1169 = stablehlo.reshape %1082 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %1170 = stablehlo.dot_general %1166, %1169, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1171 = stablehlo.reshape %1170 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1172 = stablehlo.reshape %1171 : (tensor<128x2x4xf32>) -> tensor<128x2x4x1xf32>
    %1173 = stablehlo.broadcast_in_dim %1081, dims = [1, 2, 3] : (tensor<2x4x4xf32>) -> tensor<128x2x4x4xf32>
    %1174 = stablehlo.dot_general %1173, %1172, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1175 = stablehlo.reshape %1174 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1176 = stablehlo.dot_general %1168, %1169, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<128x2x4x4xf32>, tensor<128x2x4x1xf32>) -> tensor<128x2x4x1xf32>
    %1177 = stablehlo.reshape %1176 : (tensor<128x2x4x1xf32>) -> tensor<128x2x4xf32>
    %1178 = stablehlo.add %1175, %1177 : tensor<128x2x4xf32>
    %1179 = stablehlo.concatenate %1075, %1178, dim = 0 : (tensor<128x2x4xf32>, tensor<128x2x4xf32>) -> tensor<256x2x4xf32>
    %1180 = stablehlo.slice %1166 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1181 = stablehlo.reshape %1180 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %1182 = stablehlo.slice %1168 [127:128, 0:2, 0:4, 0:4] : (tensor<128x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1183 = stablehlo.reshape %1182 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %1184 = stablehlo.dot_general %1081, %1181, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>) -> tensor<2x4x4xf32>
    %1185 = stablehlo.add %1184, %1183 : tensor<2x4x4xf32>
    %1186 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1187 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %1188 = stablehlo.broadcast_in_dim %1187, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %1189 = stablehlo.reduce(%1179 init: %1186) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %1190 = stablehlo.multiply %1189, %1188 : tensor<256x2xf32>
    %1191 = stablehlo.broadcast_in_dim %1190, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %1192 = stablehlo.subtract %1179, %1191 : tensor<256x2x4xf32>
    %1193 = stablehlo.multiply %1192, %1192 : tensor<256x2x4xf32>
    %1194 = stablehlo.reduce(%1193 init: %1186) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %1195 = stablehlo.multiply %1194, %1188 : tensor<256x2xf32>
    %1196 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %1197 = stablehlo.broadcast_in_dim %1196, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %1198 = stablehlo.add %1195, %1197 : tensor<256x2xf32>
    %1199 = stablehlo.sqrt %1198 : tensor<256x2xf32>
    %1200 = stablehlo.broadcast_in_dim %1199, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %1201 = stablehlo.divide %1192, %1200 : tensor<256x2x4xf32>
    %1202 = stablehlo.reshape %arg78 : (tensor<8xf32>) -> tensor<2x4xf32>
    %1203 = stablehlo.broadcast_in_dim %1202, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %1204 = stablehlo.reshape %arg79 : (tensor<8xf32>) -> tensor<2x4xf32>
    %1205 = stablehlo.broadcast_in_dim %1204, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %1206 = stablehlo.multiply %1201, %1203 : tensor<256x2x4xf32>
    %1207 = stablehlo.add %1206, %1205 : tensor<256x2x4xf32>
    %1208 = stablehlo.broadcast_in_dim %arg73, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<256x2x4xf32>
    %1209 = stablehlo.multiply %896, %892 : tensor<256x2x4xf32>
    %1210 = stablehlo.multiply %1209, %1208 : tensor<256x2x4xf32>
    %1211 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1212 = stablehlo.reduce(%1210 init: %1211) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %1213 = stablehlo.broadcast_in_dim %1212, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %1214 = stablehlo.multiply %1213, %929 : tensor<256x2x4xf32>
    %1215 = stablehlo.add %1207, %1214 : tensor<256x2x4xf32>
    %1216 = stablehlo.reshape %1215 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %1217 = stablehlo.multiply %1216, %915 : tensor<256x8xf32>
    %1218 = stablehlo.dot_general %1217, %arg77, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %1219 = stablehlo.add %837, %1218 : tensor<256x8xf32>
    %1220 = stablehlo.multiply %1219, %1219 : tensor<256x8xf32>
    %1221 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1222 = stablehlo.reduce(%1220 init: %1221) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %1223 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %1224 = stablehlo.broadcast_in_dim %1223, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1225 = stablehlo.divide %1222, %1224 : tensor<256xf32>
    %1226 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %1227 = stablehlo.broadcast_in_dim %1226, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1228 = stablehlo.add %1225, %1227 : tensor<256xf32>
    %1229 = stablehlo.rsqrt %1228 : tensor<256xf32>
    %1230 = stablehlo.broadcast_in_dim %1229, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %1231 = stablehlo.multiply %1219, %1230 : tensor<256x8xf32>
    %1232 = stablehlo.reshape %arg64 : (tensor<8xf32>) -> tensor<8xf32>
    %1233 = stablehlo.broadcast_in_dim %1232, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %1234 = stablehlo.multiply %1231, %1233 : tensor<256x8xf32>
    %1235 = stablehlo.reshape %30 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1236 = stablehlo.slice %1234 [0:255, 0:8] : (tensor<256x8xf32>) -> tensor<255x8xf32>
    %1237 = stablehlo.concatenate %1235, %1236, dim = 0 : (tensor<1x8xf32>, tensor<255x8xf32>) -> tensor<256x8xf32>
    %1238 = stablehlo.broadcast_in_dim %arg93, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %1239 = stablehlo.subtract %1237, %1234 : tensor<256x8xf32>
    %1240 = stablehlo.multiply %1239, %1238 : tensor<256x8xf32>
    %1241 = stablehlo.add %1234, %1240 : tensor<256x8xf32>
    %1242 = stablehlo.dot_general %1241, %arg91, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %1243 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %1244 = stablehlo.broadcast_in_dim %1243, dims = [] : (tensor<f32>) -> tensor<256x16xf32>
    %1245 = stablehlo.maximum %1242, %1244 : tensor<256x16xf32>
    %1246 = stablehlo.multiply %1245, %1245 : tensor<256x16xf32>
    %1247 = stablehlo.dot_general %1246, %arg92, contracting_dims = [1] x [1] : (tensor<256x16xf32>, tensor<8x16xf32>) -> tensor<256x8xf32>
    %1248 = stablehlo.add %1219, %1247 : tensor<256x8xf32>
    %1249 = stablehlo.constant dense<1> : tensor<i32>
    %1250 = stablehlo.constant dense<0> : tensor<i32>
    %1251 = stablehlo.subtract %arg96, %1249 : tensor<i32>
    %1252 = stablehlo.maximum %1251, %1250 : tensor<i32>
    %1253 = stablehlo.dynamic_slice %868, %1252, %1250, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1254 = stablehlo.reshape %1253 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1255 = stablehlo.compare GT, %arg96, %1250, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %1256 = stablehlo.broadcast_in_dim %1255, dims = [] : (tensor<i1>) -> tensor<8xi1>
    %1257 = stablehlo.reshape %29 : (tensor<8xf32>) -> tensor<8xf32>
    %1258 = stablehlo.select %1256, %1254, %1257 : tensor<8xi1>, tensor<8xf32>
    %1259 = stablehlo.dynamic_slice %1234, %1252, %1250, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1260 = stablehlo.reshape %1259 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1261 = stablehlo.compare GT, %arg96, %1250, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %1262 = stablehlo.broadcast_in_dim %1261, dims = [] : (tensor<i1>) -> tensor<8xi1>
    %1263 = stablehlo.reshape %30 : (tensor<8xf32>) -> tensor<8xf32>
    %1264 = stablehlo.select %1262, %1260, %1263 : tensor<8xi1>, tensor<8xf32>
    %1265 = stablehlo.multiply %1248, %1248 : tensor<256x8xf32>
    %1266 = stablehlo.reduce(%1265 init: %0) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %1267 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1268 = stablehlo.divide %1266, %1267 : tensor<256xf32>
    %1269 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1270 = stablehlo.add %1268, %1269 : tensor<256xf32>
    %1271 = stablehlo.rsqrt %1270 : tensor<256xf32>
    %1272 = stablehlo.broadcast_in_dim %1271, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %1273 = stablehlo.multiply %1248, %1272 : tensor<256x8xf32>
    %1274 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %1275 = stablehlo.multiply %1273, %1274 : tensor<256x8xf32>
    %1276 = stablehlo.constant dense<1> : tensor<i32>
    %1277 = stablehlo.subtract %arg96, %1276 : tensor<i32>
    %1278 = stablehlo.dynamic_slice %1275, %1277, %7, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1279 = stablehlo.reshape %1278 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1280 = stablehlo.dot_general %1279, %arg2, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<40x8xf32>) -> tensor<40xf32>
    %1281 = stablehlo.constant dense<0> : tensor<i32>
    %1282 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1283 = stablehlo.iota dim = 0 : tensor<40xi32>
    %1284:2 = stablehlo.reduce(%1280 init: %1282), (%1283 init: %1281) across dimensions = [0] : (tensor<40xf32>, tensor<40xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %1285 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1286 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1287 = stablehlo.or %1285, %1286 : tensor<i1>
      %1288 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1289 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %1290 = stablehlo.and %1288, %1289 : tensor<i1>
      %1291 = stablehlo.or %1287, %1290 : tensor<i1>
      %1292 = stablehlo.select %1287, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %1293 = stablehlo.select %1291, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %1292, %1293 : tensor<f32>, tensor<i32>
    }
    %1294 = stablehlo.constant dense<0> : tensor<i32>
    %1295 = stablehlo.constant dense<0> : tensor<i32>
    %1296 = stablehlo.reshape %363 : (tensor<2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1297 = stablehlo.dynamic_update_slice %arg97, %1296, %1294, %1295, %1295, %1295 : (tensor<3x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x4x4xf32>
    %1298 = stablehlo.reshape %436 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1299 = stablehlo.reshape %442 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1300 = stablehlo.dynamic_update_slice %arg98, %1298, %1294, %1295 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1301 = stablehlo.dynamic_update_slice %arg99, %1299, %1294, %1295 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1302 = stablehlo.constant dense<1> : tensor<i32>
    %1303 = stablehlo.constant dense<0> : tensor<i32>
    %1304 = stablehlo.reshape %774 : (tensor<2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1305 = stablehlo.dynamic_update_slice %1297, %1304, %1302, %1303, %1303, %1303 : (tensor<3x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x4x4xf32>
    %1306 = stablehlo.reshape %847 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1307 = stablehlo.reshape %853 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1308 = stablehlo.dynamic_update_slice %1300, %1306, %1302, %1303 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1309 = stablehlo.dynamic_update_slice %1301, %1307, %1302, %1303 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1310 = stablehlo.constant dense<2> : tensor<i32>
    %1311 = stablehlo.constant dense<0> : tensor<i32>
    %1312 = stablehlo.reshape %1185 : (tensor<2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1313 = stablehlo.dynamic_update_slice %1305, %1312, %1310, %1311, %1311, %1311 : (tensor<3x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x4x4xf32>
    %1314 = stablehlo.reshape %1258 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1315 = stablehlo.reshape %1264 : (tensor<8xf32>) -> tensor<1x8xf32>
    %1316 = stablehlo.dynamic_update_slice %1308, %1314, %1310, %1311 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %1317 = stablehlo.dynamic_update_slice %1309, %1315, %1310, %1311 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    return %1284#1, %1313, %1316, %1317 : tensor<i32>, tensor<3x2x4x4xf32>, tensor<3x8xf32>, tensor<3x8xf32>
  }
}
