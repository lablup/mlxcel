module @decode_step {
  func.func public @main(%arg0: tensor<40x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<40x8xf32> loc("params['lm_head']"), %arg3: tensor<8xf32> loc("params['layers'][0]['attn_norm']"), %arg4: tensor<8xf32> loc("params['layers'][0]['ffn_norm']"), %arg5: tensor<8xf32> loc("params['layers'][0]['pre_norm']"), %arg6: tensor<8xf32> loc("params['layers'][0]['attn.x_r']"), %arg7: tensor<8xf32> loc("params['layers'][0]['attn.x_w']"), %arg8: tensor<8xf32> loc("params['layers'][0]['attn.x_k']"), %arg9: tensor<8xf32> loc("params['layers'][0]['attn.x_v']"), %arg10: tensor<8xf32> loc("params['layers'][0]['attn.x_a']"), %arg11: tensor<8xf32> loc("params['layers'][0]['attn.x_g']"), %arg12: tensor<8xf32> loc("params['layers'][0]['attn.k_k']"), %arg13: tensor<8xf32> loc("params['layers'][0]['attn.k_a']"), %arg14: tensor<2x4xf32> loc("params['layers'][0]['attn.r_k']"), %arg15: tensor<8x8xf32> loc("params['layers'][0]['attn.r_proj']"), %arg16: tensor<8x8xf32> loc("params['layers'][0]['attn.k_proj']"), %arg17: tensor<8x8xf32> loc("params['layers'][0]['attn.v_proj']"), %arg18: tensor<8x8xf32> loc("params['layers'][0]['attn.o_proj']"), %arg19: tensor<8xf32> loc("params['layers'][0]['attn.g_norm.weight']"), %arg20: tensor<8xf32> loc("params['layers'][0]['attn.g_norm.bias']"), %arg21: tensor<2x8xf32> loc("params['layers'][0]['attn.w_lora.lora.0']"), %arg22: tensor<8x2xf32> loc("params['layers'][0]['attn.w_lora.lora.2']"), %arg23: tensor<8xf32> loc("params['layers'][0]['attn.w_lora.lora.2.bias']"), %arg24: tensor<2x8xf32> loc("params['layers'][0]['attn.a_lora.lora.0']"), %arg25: tensor<8x2xf32> loc("params['layers'][0]['attn.a_lora.lora.2']"), %arg26: tensor<8xf32> loc("params['layers'][0]['attn.a_lora.lora.2.bias']"), %arg27: tensor<3x8xf32> loc("params['layers'][0]['attn.g_lora.lora.0']"), %arg28: tensor<8x3xf32> loc("params['layers'][0]['attn.g_lora.lora.2']"), %arg29: tensor<16x8xf32> loc("params['layers'][0]['ffn.key']"), %arg30: tensor<8x16xf32> loc("params['layers'][0]['ffn.value']"), %arg31: tensor<8xf32> loc("params['layers'][0]['ffn.x_k']"), %arg32: tensor<8xf32> loc("params['layers'][1]['attn_norm']"), %arg33: tensor<8xf32> loc("params['layers'][1]['ffn_norm']"), %arg34: tensor<8xf32> loc("params['layers'][1]['attn.x_r']"), %arg35: tensor<8xf32> loc("params['layers'][1]['attn.x_w']"), %arg36: tensor<8xf32> loc("params['layers'][1]['attn.x_k']"), %arg37: tensor<8xf32> loc("params['layers'][1]['attn.x_v']"), %arg38: tensor<8xf32> loc("params['layers'][1]['attn.x_a']"), %arg39: tensor<8xf32> loc("params['layers'][1]['attn.x_g']"), %arg40: tensor<8xf32> loc("params['layers'][1]['attn.k_k']"), %arg41: tensor<8xf32> loc("params['layers'][1]['attn.k_a']"), %arg42: tensor<2x4xf32> loc("params['layers'][1]['attn.r_k']"), %arg43: tensor<8x8xf32> loc("params['layers'][1]['attn.r_proj']"), %arg44: tensor<8x8xf32> loc("params['layers'][1]['attn.k_proj']"), %arg45: tensor<8x8xf32> loc("params['layers'][1]['attn.v_proj']"), %arg46: tensor<8x8xf32> loc("params['layers'][1]['attn.o_proj']"), %arg47: tensor<8xf32> loc("params['layers'][1]['attn.g_norm.weight']"), %arg48: tensor<8xf32> loc("params['layers'][1]['attn.g_norm.bias']"), %arg49: tensor<2x8xf32> loc("params['layers'][1]['attn.w_lora.lora.0']"), %arg50: tensor<8x2xf32> loc("params['layers'][1]['attn.w_lora.lora.2']"), %arg51: tensor<8xf32> loc("params['layers'][1]['attn.w_lora.lora.2.bias']"), %arg52: tensor<2x8xf32> loc("params['layers'][1]['attn.a_lora.lora.0']"), %arg53: tensor<8x2xf32> loc("params['layers'][1]['attn.a_lora.lora.2']"), %arg54: tensor<8xf32> loc("params['layers'][1]['attn.a_lora.lora.2.bias']"), %arg55: tensor<3x8xf32> loc("params['layers'][1]['attn.g_lora.lora.0']"), %arg56: tensor<8x3xf32> loc("params['layers'][1]['attn.g_lora.lora.2']"), %arg57: tensor<2x8xf32> loc("params['layers'][1]['attn.v_lora.lora.0']"), %arg58: tensor<8x2xf32> loc("params['layers'][1]['attn.v_lora.lora.2']"), %arg59: tensor<8xf32> loc("params['layers'][1]['attn.v_lora.lora.2.bias']"), %arg60: tensor<16x8xf32> loc("params['layers'][1]['ffn.key']"), %arg61: tensor<8x16xf32> loc("params['layers'][1]['ffn.value']"), %arg62: tensor<8xf32> loc("params['layers'][1]['ffn.x_k']"), %arg63: tensor<8xf32> loc("params['layers'][2]['attn_norm']"), %arg64: tensor<8xf32> loc("params['layers'][2]['ffn_norm']"), %arg65: tensor<8xf32> loc("params['layers'][2]['attn.x_r']"), %arg66: tensor<8xf32> loc("params['layers'][2]['attn.x_w']"), %arg67: tensor<8xf32> loc("params['layers'][2]['attn.x_k']"), %arg68: tensor<8xf32> loc("params['layers'][2]['attn.x_v']"), %arg69: tensor<8xf32> loc("params['layers'][2]['attn.x_a']"), %arg70: tensor<8xf32> loc("params['layers'][2]['attn.x_g']"), %arg71: tensor<8xf32> loc("params['layers'][2]['attn.k_k']"), %arg72: tensor<8xf32> loc("params['layers'][2]['attn.k_a']"), %arg73: tensor<2x4xf32> loc("params['layers'][2]['attn.r_k']"), %arg74: tensor<8x8xf32> loc("params['layers'][2]['attn.r_proj']"), %arg75: tensor<8x8xf32> loc("params['layers'][2]['attn.k_proj']"), %arg76: tensor<8x8xf32> loc("params['layers'][2]['attn.v_proj']"), %arg77: tensor<8x8xf32> loc("params['layers'][2]['attn.o_proj']"), %arg78: tensor<8xf32> loc("params['layers'][2]['attn.g_norm.weight']"), %arg79: tensor<8xf32> loc("params['layers'][2]['attn.g_norm.bias']"), %arg80: tensor<2x8xf32> loc("params['layers'][2]['attn.w_lora.lora.0']"), %arg81: tensor<8x2xf32> loc("params['layers'][2]['attn.w_lora.lora.2']"), %arg82: tensor<8xf32> loc("params['layers'][2]['attn.w_lora.lora.2.bias']"), %arg83: tensor<2x8xf32> loc("params['layers'][2]['attn.a_lora.lora.0']"), %arg84: tensor<8x2xf32> loc("params['layers'][2]['attn.a_lora.lora.2']"), %arg85: tensor<8xf32> loc("params['layers'][2]['attn.a_lora.lora.2.bias']"), %arg86: tensor<3x8xf32> loc("params['layers'][2]['attn.g_lora.lora.0']"), %arg87: tensor<8x3xf32> loc("params['layers'][2]['attn.g_lora.lora.2']"), %arg88: tensor<2x8xf32> loc("params['layers'][2]['attn.v_lora.lora.0']"), %arg89: tensor<8x2xf32> loc("params['layers'][2]['attn.v_lora.lora.2']"), %arg90: tensor<8xf32> loc("params['layers'][2]['attn.v_lora.lora.2.bias']"), %arg91: tensor<16x8xf32> loc("params['layers'][2]['ffn.key']"), %arg92: tensor<8x16xf32> loc("params['layers'][2]['ffn.value']"), %arg93: tensor<8xf32> loc("params['layers'][2]['ffn.x_k']"), %arg94: tensor<4xi32> loc("token"), %arg95: tensor<4xi32> loc("pos"), %arg96: tensor<4xi32> loc("cache_len"), %arg97: tensor<4x3x2x4x4xf32> loc("wkv_s"), %arg98: tensor<4x3x8xf32> loc("shift_attn"), %arg99: tensor<4x3x8xf32> loc("shift_ffn")) -> (tensor<4x40xf32>, tensor<4x3x2x4x4xf32>, tensor<4x3x8xf32>, tensor<4x3x8xf32>) {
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
    %11 = stablehlo.constant dense<0> : tensor<i32>
    %12 = stablehlo.constant dense<1> : tensor<i32>
    %13 = stablehlo.constant dense<2> : tensor<i32>
    %14 = stablehlo.constant dense<3> : tensor<i32>
    %15 = stablehlo.reshape %arg94 : (tensor<4xi32>) -> tensor<4x1xi32>
    %16 = "stablehlo.gather"(%arg0, %15) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<40x8xf32>, tensor<4x1xi32>) -> tensor<4x8xf32>
    %17 = stablehlo.slice %arg97 [0:4, 0:1, 0:2, 0:4, 0:4] : (tensor<4x3x2x4x4xf32>) -> tensor<4x1x2x4x4xf32>
    %18 = stablehlo.slice %arg98 [0:4, 0:1, 0:8] : (tensor<4x3x8xf32>) -> tensor<4x1x8xf32>
    %19 = stablehlo.slice %arg99 [0:4, 0:1, 0:8] : (tensor<4x3x8xf32>) -> tensor<4x1x8xf32>
    %20 = stablehlo.reshape %17 : (tensor<4x1x2x4x4xf32>) -> tensor<4x2x4x4xf32>
    %21 = stablehlo.reshape %18 : (tensor<4x1x8xf32>) -> tensor<4x8xf32>
    %22 = stablehlo.reshape %19 : (tensor<4x1x8xf32>) -> tensor<4x8xf32>
    %23 = stablehlo.slice %arg97 [0:4, 1:2, 0:2, 0:4, 0:4] : (tensor<4x3x2x4x4xf32>) -> tensor<4x1x2x4x4xf32>
    %24 = stablehlo.slice %arg98 [0:4, 1:2, 0:8] : (tensor<4x3x8xf32>) -> tensor<4x1x8xf32>
    %25 = stablehlo.slice %arg99 [0:4, 1:2, 0:8] : (tensor<4x3x8xf32>) -> tensor<4x1x8xf32>
    %26 = stablehlo.reshape %23 : (tensor<4x1x2x4x4xf32>) -> tensor<4x2x4x4xf32>
    %27 = stablehlo.reshape %24 : (tensor<4x1x8xf32>) -> tensor<4x8xf32>
    %28 = stablehlo.reshape %25 : (tensor<4x1x8xf32>) -> tensor<4x8xf32>
    %29 = stablehlo.slice %arg97 [0:4, 2:3, 0:2, 0:4, 0:4] : (tensor<4x3x2x4x4xf32>) -> tensor<4x1x2x4x4xf32>
    %30 = stablehlo.slice %arg98 [0:4, 2:3, 0:8] : (tensor<4x3x8xf32>) -> tensor<4x1x8xf32>
    %31 = stablehlo.slice %arg99 [0:4, 2:3, 0:8] : (tensor<4x3x8xf32>) -> tensor<4x1x8xf32>
    %32 = stablehlo.reshape %29 : (tensor<4x1x2x4x4xf32>) -> tensor<4x2x4x4xf32>
    %33 = stablehlo.reshape %30 : (tensor<4x1x8xf32>) -> tensor<4x8xf32>
    %34 = stablehlo.reshape %31 : (tensor<4x1x8xf32>) -> tensor<4x8xf32>
    %35 = stablehlo.multiply %16, %16 : tensor<4x8xf32>
    %36 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %37 = stablehlo.reduce(%35 init: %36) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %38 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %39 = stablehlo.broadcast_in_dim %38, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %40 = stablehlo.divide %37, %39 : tensor<4xf32>
    %41 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %42 = stablehlo.broadcast_in_dim %41, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %43 = stablehlo.add %40, %42 : tensor<4xf32>
    %44 = stablehlo.rsqrt %43 : tensor<4xf32>
    %45 = stablehlo.broadcast_in_dim %44, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %46 = stablehlo.multiply %16, %45 : tensor<4x8xf32>
    %47 = stablehlo.reshape %arg5 : (tensor<8xf32>) -> tensor<8xf32>
    %48 = stablehlo.broadcast_in_dim %47, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %49 = stablehlo.multiply %46, %48 : tensor<4x8xf32>
    %50 = stablehlo.multiply %49, %49 : tensor<4x8xf32>
    %51 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %52 = stablehlo.reduce(%50 init: %51) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %53 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %54 = stablehlo.broadcast_in_dim %53, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %55 = stablehlo.divide %52, %54 : tensor<4xf32>
    %56 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %57 = stablehlo.broadcast_in_dim %56, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %58 = stablehlo.add %55, %57 : tensor<4xf32>
    %59 = stablehlo.rsqrt %58 : tensor<4xf32>
    %60 = stablehlo.broadcast_in_dim %59, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %61 = stablehlo.multiply %49, %60 : tensor<4x8xf32>
    %62 = stablehlo.reshape %arg3 : (tensor<8xf32>) -> tensor<8xf32>
    %63 = stablehlo.broadcast_in_dim %62, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %64 = stablehlo.multiply %61, %63 : tensor<4x8xf32>
    %65 = stablehlo.subtract %21, %64 : tensor<4x8xf32>
    %66 = stablehlo.broadcast_in_dim %arg6, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %67 = stablehlo.multiply %65, %66 : tensor<4x8xf32>
    %68 = stablehlo.add %64, %67 : tensor<4x8xf32>
    %69 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %70 = stablehlo.multiply %65, %69 : tensor<4x8xf32>
    %71 = stablehlo.add %64, %70 : tensor<4x8xf32>
    %72 = stablehlo.broadcast_in_dim %arg8, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %73 = stablehlo.multiply %65, %72 : tensor<4x8xf32>
    %74 = stablehlo.add %64, %73 : tensor<4x8xf32>
    %75 = stablehlo.broadcast_in_dim %arg9, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %76 = stablehlo.multiply %65, %75 : tensor<4x8xf32>
    %77 = stablehlo.add %64, %76 : tensor<4x8xf32>
    %78 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %79 = stablehlo.multiply %65, %78 : tensor<4x8xf32>
    %80 = stablehlo.add %64, %79 : tensor<4x8xf32>
    %81 = stablehlo.broadcast_in_dim %arg11, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %82 = stablehlo.multiply %65, %81 : tensor<4x8xf32>
    %83 = stablehlo.add %64, %82 : tensor<4x8xf32>
    %84 = stablehlo.dot_general %74, %arg16, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %85 = stablehlo.reshape %84 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %86 = stablehlo.dot_general %77, %arg17, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %87 = stablehlo.reshape %86 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %88 = stablehlo.dot_general %68, %arg15, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %89 = stablehlo.reshape %88 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %90 = stablehlo.dot_general %80, %arg24, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %91 = stablehlo.dot_general %90, %arg25, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<8x2xf32>) -> tensor<4x8xf32>
    %92 = stablehlo.broadcast_in_dim %arg26, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %93 = stablehlo.add %91, %92 : tensor<4x8xf32>
    %94 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %95 = stablehlo.broadcast_in_dim %94, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %96 = stablehlo.negate %93 : tensor<4x8xf32>
    %97 = stablehlo.exponential %96 : tensor<4x8xf32>
    %98 = stablehlo.add %95, %97 : tensor<4x8xf32>
    %99 = stablehlo.divide %95, %98 : tensor<4x8xf32>
    %100 = stablehlo.reshape %99 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %101 = stablehlo.dot_general %83, %arg27, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<3x8xf32>) -> tensor<4x3xf32>
    %102 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %103 = stablehlo.broadcast_in_dim %102, dims = [] : (tensor<f32>) -> tensor<4x3xf32>
    %104 = stablehlo.negate %101 : tensor<4x3xf32>
    %105 = stablehlo.exponential %104 : tensor<4x3xf32>
    %106 = stablehlo.add %103, %105 : tensor<4x3xf32>
    %107 = stablehlo.divide %103, %106 : tensor<4x3xf32>
    %108 = stablehlo.dot_general %107, %arg28, contracting_dims = [1] x [1] : (tensor<4x3xf32>, tensor<8x3xf32>) -> tensor<4x8xf32>
    %109 = stablehlo.dot_general %71, %arg21, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %110 = stablehlo.tanh %109 : tensor<4x2xf32>
    %111 = stablehlo.dot_general %110, %arg22, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<8x2xf32>) -> tensor<4x8xf32>
    %112 = stablehlo.broadcast_in_dim %arg23, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %113 = stablehlo.add %111, %112 : tensor<4x8xf32>
    %114 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %115 = stablehlo.broadcast_in_dim %114, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %116 = stablehlo.negate %113 : tensor<4x8xf32>
    %117 = stablehlo.exponential %116 : tensor<4x8xf32>
    %118 = stablehlo.add %115, %117 : tensor<4x8xf32>
    %119 = stablehlo.divide %115, %118 : tensor<4x8xf32>
    %120 = stablehlo.reshape %119 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %121 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %122 = stablehlo.broadcast_in_dim %121, dims = [] : (tensor<f32>) -> tensor<4x2x4xf32>
    %123 = stablehlo.multiply %122, %120 : tensor<4x2x4xf32>
    %124 = stablehlo.exponential %123 : tensor<4x2x4xf32>
    %125 = stablehlo.reshape %arg12 : (tensor<8xf32>) -> tensor<2x4xf32>
    %126 = stablehlo.broadcast_in_dim %125, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %127 = stablehlo.multiply %85, %126 : tensor<4x2x4xf32>
    %128 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %129 = stablehlo.multiply %127, %127 : tensor<4x2x4xf32>
    %130 = stablehlo.reduce(%129 init: %128) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %131 = stablehlo.sqrt %130 : tensor<4x2xf32>
    %132 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %133 = stablehlo.broadcast_in_dim %132, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %134 = stablehlo.maximum %131, %133 : tensor<4x2xf32>
    %135 = stablehlo.broadcast_in_dim %134, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %136 = stablehlo.divide %127, %135 : tensor<4x2x4xf32>
    %137 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %138 = stablehlo.broadcast_in_dim %137, dims = [] : (tensor<f32>) -> tensor<4x2x4xf32>
    %139 = stablehlo.reshape %arg13 : (tensor<8xf32>) -> tensor<2x4xf32>
    %140 = stablehlo.broadcast_in_dim %139, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %141 = stablehlo.subtract %100, %138 : tensor<4x2x4xf32>
    %142 = stablehlo.multiply %141, %140 : tensor<4x2x4xf32>
    %143 = stablehlo.add %138, %142 : tensor<4x2x4xf32>
    %144 = stablehlo.multiply %85, %143 : tensor<4x2x4xf32>
    %145 = stablehlo.negate %136 : tensor<4x2x4xf32>
    %146 = stablehlo.multiply %136, %100 : tensor<4x2x4xf32>
    %147 = stablehlo.reshape %145 : (tensor<4x2x4xf32>) -> tensor<4x2x4x1xf32>
    %148 = stablehlo.dot_general %20, %147, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<4x2x4x4xf32>, tensor<4x2x4x1xf32>) -> tensor<4x2x4x1xf32>
    %149 = stablehlo.reshape %148 : (tensor<4x2x4x1xf32>) -> tensor<4x2x4xf32>
    %150 = stablehlo.broadcast_in_dim %149, dims = [0, 1, 2] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %151 = stablehlo.broadcast_in_dim %146, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %152 = stablehlo.multiply %150, %151 : tensor<4x2x4x4xf32>
    %153 = stablehlo.broadcast_in_dim %87, dims = [0, 1, 2] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %154 = stablehlo.broadcast_in_dim %144, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %155 = stablehlo.multiply %153, %154 : tensor<4x2x4x4xf32>
    %156 = stablehlo.broadcast_in_dim %124, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %157 = stablehlo.multiply %20, %156 : tensor<4x2x4x4xf32>
    %158 = stablehlo.add %157, %155 : tensor<4x2x4x4xf32>
    %159 = stablehlo.add %158, %152 : tensor<4x2x4x4xf32>
    %160 = stablehlo.reshape %89 : (tensor<4x2x4xf32>) -> tensor<4x2x4x1xf32>
    %161 = stablehlo.dot_general %159, %160, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<4x2x4x4xf32>, tensor<4x2x4x1xf32>) -> tensor<4x2x4x1xf32>
    %162 = stablehlo.reshape %161 : (tensor<4x2x4x1xf32>) -> tensor<4x2x4xf32>
    %163 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %164 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %165 = stablehlo.broadcast_in_dim %164, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %166 = stablehlo.reduce(%162 init: %163) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %167 = stablehlo.multiply %166, %165 : tensor<4x2xf32>
    %168 = stablehlo.broadcast_in_dim %167, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %169 = stablehlo.subtract %162, %168 : tensor<4x2x4xf32>
    %170 = stablehlo.multiply %169, %169 : tensor<4x2x4xf32>
    %171 = stablehlo.reduce(%170 init: %163) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %172 = stablehlo.multiply %171, %165 : tensor<4x2xf32>
    %173 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %174 = stablehlo.broadcast_in_dim %173, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %175 = stablehlo.add %172, %174 : tensor<4x2xf32>
    %176 = stablehlo.sqrt %175 : tensor<4x2xf32>
    %177 = stablehlo.broadcast_in_dim %176, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %178 = stablehlo.divide %169, %177 : tensor<4x2x4xf32>
    %179 = stablehlo.reshape %arg19 : (tensor<8xf32>) -> tensor<2x4xf32>
    %180 = stablehlo.broadcast_in_dim %179, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %181 = stablehlo.reshape %arg20 : (tensor<8xf32>) -> tensor<2x4xf32>
    %182 = stablehlo.broadcast_in_dim %181, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %183 = stablehlo.multiply %178, %180 : tensor<4x2x4xf32>
    %184 = stablehlo.add %183, %182 : tensor<4x2x4xf32>
    %185 = stablehlo.broadcast_in_dim %arg14, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %186 = stablehlo.multiply %89, %85 : tensor<4x2x4xf32>
    %187 = stablehlo.multiply %186, %185 : tensor<4x2x4xf32>
    %188 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %189 = stablehlo.reduce(%187 init: %188) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %190 = stablehlo.broadcast_in_dim %189, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %191 = stablehlo.multiply %190, %87 : tensor<4x2x4xf32>
    %192 = stablehlo.add %184, %191 : tensor<4x2x4xf32>
    %193 = stablehlo.reshape %192 : (tensor<4x2x4xf32>) -> tensor<4x8xf32>
    %194 = stablehlo.multiply %193, %108 : tensor<4x8xf32>
    %195 = stablehlo.dot_general %194, %arg18, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %196 = stablehlo.add %49, %195 : tensor<4x8xf32>
    %197 = stablehlo.multiply %196, %196 : tensor<4x8xf32>
    %198 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %199 = stablehlo.reduce(%197 init: %198) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %200 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %201 = stablehlo.broadcast_in_dim %200, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %202 = stablehlo.divide %199, %201 : tensor<4xf32>
    %203 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %204 = stablehlo.broadcast_in_dim %203, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %205 = stablehlo.add %202, %204 : tensor<4xf32>
    %206 = stablehlo.rsqrt %205 : tensor<4xf32>
    %207 = stablehlo.broadcast_in_dim %206, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %208 = stablehlo.multiply %196, %207 : tensor<4x8xf32>
    %209 = stablehlo.reshape %arg4 : (tensor<8xf32>) -> tensor<8xf32>
    %210 = stablehlo.broadcast_in_dim %209, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %211 = stablehlo.multiply %208, %210 : tensor<4x8xf32>
    %212 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %213 = stablehlo.subtract %22, %211 : tensor<4x8xf32>
    %214 = stablehlo.multiply %213, %212 : tensor<4x8xf32>
    %215 = stablehlo.add %211, %214 : tensor<4x8xf32>
    %216 = stablehlo.dot_general %215, %arg29, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>
    %217 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %218 = stablehlo.broadcast_in_dim %217, dims = [] : (tensor<f32>) -> tensor<4x16xf32>
    %219 = stablehlo.maximum %216, %218 : tensor<4x16xf32>
    %220 = stablehlo.multiply %219, %219 : tensor<4x16xf32>
    %221 = stablehlo.dot_general %220, %arg30, contracting_dims = [1] x [1] : (tensor<4x16xf32>, tensor<8x16xf32>) -> tensor<4x8xf32>
    %222 = stablehlo.add %196, %221 : tensor<4x8xf32>
    %223 = stablehlo.multiply %222, %222 : tensor<4x8xf32>
    %224 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %225 = stablehlo.reduce(%223 init: %224) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %226 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %227 = stablehlo.broadcast_in_dim %226, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %228 = stablehlo.divide %225, %227 : tensor<4xf32>
    %229 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %230 = stablehlo.broadcast_in_dim %229, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %231 = stablehlo.add %228, %230 : tensor<4xf32>
    %232 = stablehlo.rsqrt %231 : tensor<4xf32>
    %233 = stablehlo.broadcast_in_dim %232, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %234 = stablehlo.multiply %222, %233 : tensor<4x8xf32>
    %235 = stablehlo.reshape %arg32 : (tensor<8xf32>) -> tensor<8xf32>
    %236 = stablehlo.broadcast_in_dim %235, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %237 = stablehlo.multiply %234, %236 : tensor<4x8xf32>
    %238 = stablehlo.subtract %27, %237 : tensor<4x8xf32>
    %239 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %240 = stablehlo.multiply %238, %239 : tensor<4x8xf32>
    %241 = stablehlo.add %237, %240 : tensor<4x8xf32>
    %242 = stablehlo.broadcast_in_dim %arg35, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %243 = stablehlo.multiply %238, %242 : tensor<4x8xf32>
    %244 = stablehlo.add %237, %243 : tensor<4x8xf32>
    %245 = stablehlo.broadcast_in_dim %arg36, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %246 = stablehlo.multiply %238, %245 : tensor<4x8xf32>
    %247 = stablehlo.add %237, %246 : tensor<4x8xf32>
    %248 = stablehlo.broadcast_in_dim %arg37, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %249 = stablehlo.multiply %238, %248 : tensor<4x8xf32>
    %250 = stablehlo.add %237, %249 : tensor<4x8xf32>
    %251 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %252 = stablehlo.multiply %238, %251 : tensor<4x8xf32>
    %253 = stablehlo.add %237, %252 : tensor<4x8xf32>
    %254 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %255 = stablehlo.multiply %238, %254 : tensor<4x8xf32>
    %256 = stablehlo.add %237, %255 : tensor<4x8xf32>
    %257 = stablehlo.dot_general %247, %arg44, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %258 = stablehlo.reshape %257 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %259 = stablehlo.dot_general %250, %arg45, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %260 = stablehlo.reshape %259 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %261 = stablehlo.dot_general %241, %arg43, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %262 = stablehlo.reshape %261 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %263 = stablehlo.dot_general %253, %arg52, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %264 = stablehlo.dot_general %263, %arg53, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<8x2xf32>) -> tensor<4x8xf32>
    %265 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %266 = stablehlo.add %264, %265 : tensor<4x8xf32>
    %267 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %268 = stablehlo.broadcast_in_dim %267, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %269 = stablehlo.negate %266 : tensor<4x8xf32>
    %270 = stablehlo.exponential %269 : tensor<4x8xf32>
    %271 = stablehlo.add %268, %270 : tensor<4x8xf32>
    %272 = stablehlo.divide %268, %271 : tensor<4x8xf32>
    %273 = stablehlo.reshape %272 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %274 = stablehlo.dot_general %256, %arg55, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<3x8xf32>) -> tensor<4x3xf32>
    %275 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %276 = stablehlo.broadcast_in_dim %275, dims = [] : (tensor<f32>) -> tensor<4x3xf32>
    %277 = stablehlo.negate %274 : tensor<4x3xf32>
    %278 = stablehlo.exponential %277 : tensor<4x3xf32>
    %279 = stablehlo.add %276, %278 : tensor<4x3xf32>
    %280 = stablehlo.divide %276, %279 : tensor<4x3xf32>
    %281 = stablehlo.dot_general %280, %arg56, contracting_dims = [1] x [1] : (tensor<4x3xf32>, tensor<8x3xf32>) -> tensor<4x8xf32>
    %282 = stablehlo.dot_general %250, %arg57, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %283 = stablehlo.dot_general %282, %arg58, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<8x2xf32>) -> tensor<4x8xf32>
    %284 = stablehlo.broadcast_in_dim %arg59, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %285 = stablehlo.add %283, %284 : tensor<4x8xf32>
    %286 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %287 = stablehlo.broadcast_in_dim %286, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %288 = stablehlo.negate %285 : tensor<4x8xf32>
    %289 = stablehlo.exponential %288 : tensor<4x8xf32>
    %290 = stablehlo.add %287, %289 : tensor<4x8xf32>
    %291 = stablehlo.divide %287, %290 : tensor<4x8xf32>
    %292 = stablehlo.reshape %291 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %293 = stablehlo.subtract %87, %260 : tensor<4x2x4xf32>
    %294 = stablehlo.multiply %293, %292 : tensor<4x2x4xf32>
    %295 = stablehlo.add %260, %294 : tensor<4x2x4xf32>
    %296 = stablehlo.dot_general %244, %arg49, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %297 = stablehlo.tanh %296 : tensor<4x2xf32>
    %298 = stablehlo.dot_general %297, %arg50, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<8x2xf32>) -> tensor<4x8xf32>
    %299 = stablehlo.broadcast_in_dim %arg51, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %300 = stablehlo.add %298, %299 : tensor<4x8xf32>
    %301 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %302 = stablehlo.broadcast_in_dim %301, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %303 = stablehlo.negate %300 : tensor<4x8xf32>
    %304 = stablehlo.exponential %303 : tensor<4x8xf32>
    %305 = stablehlo.add %302, %304 : tensor<4x8xf32>
    %306 = stablehlo.divide %302, %305 : tensor<4x8xf32>
    %307 = stablehlo.reshape %306 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %308 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %309 = stablehlo.broadcast_in_dim %308, dims = [] : (tensor<f32>) -> tensor<4x2x4xf32>
    %310 = stablehlo.multiply %309, %307 : tensor<4x2x4xf32>
    %311 = stablehlo.exponential %310 : tensor<4x2x4xf32>
    %312 = stablehlo.reshape %arg40 : (tensor<8xf32>) -> tensor<2x4xf32>
    %313 = stablehlo.broadcast_in_dim %312, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %314 = stablehlo.multiply %258, %313 : tensor<4x2x4xf32>
    %315 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %316 = stablehlo.multiply %314, %314 : tensor<4x2x4xf32>
    %317 = stablehlo.reduce(%316 init: %315) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %318 = stablehlo.sqrt %317 : tensor<4x2xf32>
    %319 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %320 = stablehlo.broadcast_in_dim %319, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %321 = stablehlo.maximum %318, %320 : tensor<4x2xf32>
    %322 = stablehlo.broadcast_in_dim %321, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %323 = stablehlo.divide %314, %322 : tensor<4x2x4xf32>
    %324 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %325 = stablehlo.broadcast_in_dim %324, dims = [] : (tensor<f32>) -> tensor<4x2x4xf32>
    %326 = stablehlo.reshape %arg41 : (tensor<8xf32>) -> tensor<2x4xf32>
    %327 = stablehlo.broadcast_in_dim %326, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %328 = stablehlo.subtract %273, %325 : tensor<4x2x4xf32>
    %329 = stablehlo.multiply %328, %327 : tensor<4x2x4xf32>
    %330 = stablehlo.add %325, %329 : tensor<4x2x4xf32>
    %331 = stablehlo.multiply %258, %330 : tensor<4x2x4xf32>
    %332 = stablehlo.negate %323 : tensor<4x2x4xf32>
    %333 = stablehlo.multiply %323, %273 : tensor<4x2x4xf32>
    %334 = stablehlo.reshape %332 : (tensor<4x2x4xf32>) -> tensor<4x2x4x1xf32>
    %335 = stablehlo.dot_general %26, %334, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<4x2x4x4xf32>, tensor<4x2x4x1xf32>) -> tensor<4x2x4x1xf32>
    %336 = stablehlo.reshape %335 : (tensor<4x2x4x1xf32>) -> tensor<4x2x4xf32>
    %337 = stablehlo.broadcast_in_dim %336, dims = [0, 1, 2] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %338 = stablehlo.broadcast_in_dim %333, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %339 = stablehlo.multiply %337, %338 : tensor<4x2x4x4xf32>
    %340 = stablehlo.broadcast_in_dim %295, dims = [0, 1, 2] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %341 = stablehlo.broadcast_in_dim %331, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %342 = stablehlo.multiply %340, %341 : tensor<4x2x4x4xf32>
    %343 = stablehlo.broadcast_in_dim %311, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %344 = stablehlo.multiply %26, %343 : tensor<4x2x4x4xf32>
    %345 = stablehlo.add %344, %342 : tensor<4x2x4x4xf32>
    %346 = stablehlo.add %345, %339 : tensor<4x2x4x4xf32>
    %347 = stablehlo.reshape %262 : (tensor<4x2x4xf32>) -> tensor<4x2x4x1xf32>
    %348 = stablehlo.dot_general %346, %347, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<4x2x4x4xf32>, tensor<4x2x4x1xf32>) -> tensor<4x2x4x1xf32>
    %349 = stablehlo.reshape %348 : (tensor<4x2x4x1xf32>) -> tensor<4x2x4xf32>
    %350 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %351 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %352 = stablehlo.broadcast_in_dim %351, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %353 = stablehlo.reduce(%349 init: %350) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %354 = stablehlo.multiply %353, %352 : tensor<4x2xf32>
    %355 = stablehlo.broadcast_in_dim %354, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %356 = stablehlo.subtract %349, %355 : tensor<4x2x4xf32>
    %357 = stablehlo.multiply %356, %356 : tensor<4x2x4xf32>
    %358 = stablehlo.reduce(%357 init: %350) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %359 = stablehlo.multiply %358, %352 : tensor<4x2xf32>
    %360 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %361 = stablehlo.broadcast_in_dim %360, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %362 = stablehlo.add %359, %361 : tensor<4x2xf32>
    %363 = stablehlo.sqrt %362 : tensor<4x2xf32>
    %364 = stablehlo.broadcast_in_dim %363, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %365 = stablehlo.divide %356, %364 : tensor<4x2x4xf32>
    %366 = stablehlo.reshape %arg47 : (tensor<8xf32>) -> tensor<2x4xf32>
    %367 = stablehlo.broadcast_in_dim %366, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %368 = stablehlo.reshape %arg48 : (tensor<8xf32>) -> tensor<2x4xf32>
    %369 = stablehlo.broadcast_in_dim %368, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %370 = stablehlo.multiply %365, %367 : tensor<4x2x4xf32>
    %371 = stablehlo.add %370, %369 : tensor<4x2x4xf32>
    %372 = stablehlo.broadcast_in_dim %arg42, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %373 = stablehlo.multiply %262, %258 : tensor<4x2x4xf32>
    %374 = stablehlo.multiply %373, %372 : tensor<4x2x4xf32>
    %375 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %376 = stablehlo.reduce(%374 init: %375) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %377 = stablehlo.broadcast_in_dim %376, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %378 = stablehlo.multiply %377, %295 : tensor<4x2x4xf32>
    %379 = stablehlo.add %371, %378 : tensor<4x2x4xf32>
    %380 = stablehlo.reshape %379 : (tensor<4x2x4xf32>) -> tensor<4x8xf32>
    %381 = stablehlo.multiply %380, %281 : tensor<4x8xf32>
    %382 = stablehlo.dot_general %381, %arg46, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %383 = stablehlo.add %222, %382 : tensor<4x8xf32>
    %384 = stablehlo.multiply %383, %383 : tensor<4x8xf32>
    %385 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %386 = stablehlo.reduce(%384 init: %385) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %387 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %388 = stablehlo.broadcast_in_dim %387, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %389 = stablehlo.divide %386, %388 : tensor<4xf32>
    %390 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %391 = stablehlo.broadcast_in_dim %390, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %392 = stablehlo.add %389, %391 : tensor<4xf32>
    %393 = stablehlo.rsqrt %392 : tensor<4xf32>
    %394 = stablehlo.broadcast_in_dim %393, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %395 = stablehlo.multiply %383, %394 : tensor<4x8xf32>
    %396 = stablehlo.reshape %arg33 : (tensor<8xf32>) -> tensor<8xf32>
    %397 = stablehlo.broadcast_in_dim %396, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %398 = stablehlo.multiply %395, %397 : tensor<4x8xf32>
    %399 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %400 = stablehlo.subtract %28, %398 : tensor<4x8xf32>
    %401 = stablehlo.multiply %400, %399 : tensor<4x8xf32>
    %402 = stablehlo.add %398, %401 : tensor<4x8xf32>
    %403 = stablehlo.dot_general %402, %arg60, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>
    %404 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %405 = stablehlo.broadcast_in_dim %404, dims = [] : (tensor<f32>) -> tensor<4x16xf32>
    %406 = stablehlo.maximum %403, %405 : tensor<4x16xf32>
    %407 = stablehlo.multiply %406, %406 : tensor<4x16xf32>
    %408 = stablehlo.dot_general %407, %arg61, contracting_dims = [1] x [1] : (tensor<4x16xf32>, tensor<8x16xf32>) -> tensor<4x8xf32>
    %409 = stablehlo.add %383, %408 : tensor<4x8xf32>
    %410 = stablehlo.multiply %409, %409 : tensor<4x8xf32>
    %411 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %412 = stablehlo.reduce(%410 init: %411) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %413 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %414 = stablehlo.broadcast_in_dim %413, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %415 = stablehlo.divide %412, %414 : tensor<4xf32>
    %416 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %417 = stablehlo.broadcast_in_dim %416, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %418 = stablehlo.add %415, %417 : tensor<4xf32>
    %419 = stablehlo.rsqrt %418 : tensor<4xf32>
    %420 = stablehlo.broadcast_in_dim %419, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %421 = stablehlo.multiply %409, %420 : tensor<4x8xf32>
    %422 = stablehlo.reshape %arg63 : (tensor<8xf32>) -> tensor<8xf32>
    %423 = stablehlo.broadcast_in_dim %422, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %424 = stablehlo.multiply %421, %423 : tensor<4x8xf32>
    %425 = stablehlo.subtract %33, %424 : tensor<4x8xf32>
    %426 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %427 = stablehlo.multiply %425, %426 : tensor<4x8xf32>
    %428 = stablehlo.add %424, %427 : tensor<4x8xf32>
    %429 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %430 = stablehlo.multiply %425, %429 : tensor<4x8xf32>
    %431 = stablehlo.add %424, %430 : tensor<4x8xf32>
    %432 = stablehlo.broadcast_in_dim %arg67, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %433 = stablehlo.multiply %425, %432 : tensor<4x8xf32>
    %434 = stablehlo.add %424, %433 : tensor<4x8xf32>
    %435 = stablehlo.broadcast_in_dim %arg68, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %436 = stablehlo.multiply %425, %435 : tensor<4x8xf32>
    %437 = stablehlo.add %424, %436 : tensor<4x8xf32>
    %438 = stablehlo.broadcast_in_dim %arg69, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %439 = stablehlo.multiply %425, %438 : tensor<4x8xf32>
    %440 = stablehlo.add %424, %439 : tensor<4x8xf32>
    %441 = stablehlo.broadcast_in_dim %arg70, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %442 = stablehlo.multiply %425, %441 : tensor<4x8xf32>
    %443 = stablehlo.add %424, %442 : tensor<4x8xf32>
    %444 = stablehlo.dot_general %434, %arg75, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %445 = stablehlo.reshape %444 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %446 = stablehlo.dot_general %437, %arg76, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %447 = stablehlo.reshape %446 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %448 = stablehlo.dot_general %428, %arg74, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %449 = stablehlo.reshape %448 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %450 = stablehlo.dot_general %440, %arg83, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %451 = stablehlo.dot_general %450, %arg84, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<8x2xf32>) -> tensor<4x8xf32>
    %452 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %453 = stablehlo.add %451, %452 : tensor<4x8xf32>
    %454 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %455 = stablehlo.broadcast_in_dim %454, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %456 = stablehlo.negate %453 : tensor<4x8xf32>
    %457 = stablehlo.exponential %456 : tensor<4x8xf32>
    %458 = stablehlo.add %455, %457 : tensor<4x8xf32>
    %459 = stablehlo.divide %455, %458 : tensor<4x8xf32>
    %460 = stablehlo.reshape %459 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %461 = stablehlo.dot_general %443, %arg86, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<3x8xf32>) -> tensor<4x3xf32>
    %462 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %463 = stablehlo.broadcast_in_dim %462, dims = [] : (tensor<f32>) -> tensor<4x3xf32>
    %464 = stablehlo.negate %461 : tensor<4x3xf32>
    %465 = stablehlo.exponential %464 : tensor<4x3xf32>
    %466 = stablehlo.add %463, %465 : tensor<4x3xf32>
    %467 = stablehlo.divide %463, %466 : tensor<4x3xf32>
    %468 = stablehlo.dot_general %467, %arg87, contracting_dims = [1] x [1] : (tensor<4x3xf32>, tensor<8x3xf32>) -> tensor<4x8xf32>
    %469 = stablehlo.dot_general %437, %arg88, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %470 = stablehlo.dot_general %469, %arg89, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<8x2xf32>) -> tensor<4x8xf32>
    %471 = stablehlo.broadcast_in_dim %arg90, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %472 = stablehlo.add %470, %471 : tensor<4x8xf32>
    %473 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %474 = stablehlo.broadcast_in_dim %473, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %475 = stablehlo.negate %472 : tensor<4x8xf32>
    %476 = stablehlo.exponential %475 : tensor<4x8xf32>
    %477 = stablehlo.add %474, %476 : tensor<4x8xf32>
    %478 = stablehlo.divide %474, %477 : tensor<4x8xf32>
    %479 = stablehlo.reshape %478 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %480 = stablehlo.subtract %87, %447 : tensor<4x2x4xf32>
    %481 = stablehlo.multiply %480, %479 : tensor<4x2x4xf32>
    %482 = stablehlo.add %447, %481 : tensor<4x2x4xf32>
    %483 = stablehlo.dot_general %431, %arg80, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %484 = stablehlo.tanh %483 : tensor<4x2xf32>
    %485 = stablehlo.dot_general %484, %arg81, contracting_dims = [1] x [1] : (tensor<4x2xf32>, tensor<8x2xf32>) -> tensor<4x8xf32>
    %486 = stablehlo.broadcast_in_dim %arg82, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %487 = stablehlo.add %485, %486 : tensor<4x8xf32>
    %488 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %489 = stablehlo.broadcast_in_dim %488, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %490 = stablehlo.negate %487 : tensor<4x8xf32>
    %491 = stablehlo.exponential %490 : tensor<4x8xf32>
    %492 = stablehlo.add %489, %491 : tensor<4x8xf32>
    %493 = stablehlo.divide %489, %492 : tensor<4x8xf32>
    %494 = stablehlo.reshape %493 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %495 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %496 = stablehlo.broadcast_in_dim %495, dims = [] : (tensor<f32>) -> tensor<4x2x4xf32>
    %497 = stablehlo.multiply %496, %494 : tensor<4x2x4xf32>
    %498 = stablehlo.exponential %497 : tensor<4x2x4xf32>
    %499 = stablehlo.reshape %arg71 : (tensor<8xf32>) -> tensor<2x4xf32>
    %500 = stablehlo.broadcast_in_dim %499, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %501 = stablehlo.multiply %445, %500 : tensor<4x2x4xf32>
    %502 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %503 = stablehlo.multiply %501, %501 : tensor<4x2x4xf32>
    %504 = stablehlo.reduce(%503 init: %502) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %505 = stablehlo.sqrt %504 : tensor<4x2xf32>
    %506 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %507 = stablehlo.broadcast_in_dim %506, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %508 = stablehlo.maximum %505, %507 : tensor<4x2xf32>
    %509 = stablehlo.broadcast_in_dim %508, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %510 = stablehlo.divide %501, %509 : tensor<4x2x4xf32>
    %511 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %512 = stablehlo.broadcast_in_dim %511, dims = [] : (tensor<f32>) -> tensor<4x2x4xf32>
    %513 = stablehlo.reshape %arg72 : (tensor<8xf32>) -> tensor<2x4xf32>
    %514 = stablehlo.broadcast_in_dim %513, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %515 = stablehlo.subtract %460, %512 : tensor<4x2x4xf32>
    %516 = stablehlo.multiply %515, %514 : tensor<4x2x4xf32>
    %517 = stablehlo.add %512, %516 : tensor<4x2x4xf32>
    %518 = stablehlo.multiply %445, %517 : tensor<4x2x4xf32>
    %519 = stablehlo.negate %510 : tensor<4x2x4xf32>
    %520 = stablehlo.multiply %510, %460 : tensor<4x2x4xf32>
    %521 = stablehlo.reshape %519 : (tensor<4x2x4xf32>) -> tensor<4x2x4x1xf32>
    %522 = stablehlo.dot_general %32, %521, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<4x2x4x4xf32>, tensor<4x2x4x1xf32>) -> tensor<4x2x4x1xf32>
    %523 = stablehlo.reshape %522 : (tensor<4x2x4x1xf32>) -> tensor<4x2x4xf32>
    %524 = stablehlo.broadcast_in_dim %523, dims = [0, 1, 2] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %525 = stablehlo.broadcast_in_dim %520, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %526 = stablehlo.multiply %524, %525 : tensor<4x2x4x4xf32>
    %527 = stablehlo.broadcast_in_dim %482, dims = [0, 1, 2] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %528 = stablehlo.broadcast_in_dim %518, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %529 = stablehlo.multiply %527, %528 : tensor<4x2x4x4xf32>
    %530 = stablehlo.broadcast_in_dim %498, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %531 = stablehlo.multiply %32, %530 : tensor<4x2x4x4xf32>
    %532 = stablehlo.add %531, %529 : tensor<4x2x4x4xf32>
    %533 = stablehlo.add %532, %526 : tensor<4x2x4x4xf32>
    %534 = stablehlo.reshape %449 : (tensor<4x2x4xf32>) -> tensor<4x2x4x1xf32>
    %535 = stablehlo.dot_general %533, %534, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<4x2x4x4xf32>, tensor<4x2x4x1xf32>) -> tensor<4x2x4x1xf32>
    %536 = stablehlo.reshape %535 : (tensor<4x2x4x1xf32>) -> tensor<4x2x4xf32>
    %537 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %538 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %539 = stablehlo.broadcast_in_dim %538, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %540 = stablehlo.reduce(%536 init: %537) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %541 = stablehlo.multiply %540, %539 : tensor<4x2xf32>
    %542 = stablehlo.broadcast_in_dim %541, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %543 = stablehlo.subtract %536, %542 : tensor<4x2x4xf32>
    %544 = stablehlo.multiply %543, %543 : tensor<4x2x4xf32>
    %545 = stablehlo.reduce(%544 init: %537) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %546 = stablehlo.multiply %545, %539 : tensor<4x2xf32>
    %547 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %548 = stablehlo.broadcast_in_dim %547, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %549 = stablehlo.add %546, %548 : tensor<4x2xf32>
    %550 = stablehlo.sqrt %549 : tensor<4x2xf32>
    %551 = stablehlo.broadcast_in_dim %550, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %552 = stablehlo.divide %543, %551 : tensor<4x2x4xf32>
    %553 = stablehlo.reshape %arg78 : (tensor<8xf32>) -> tensor<2x4xf32>
    %554 = stablehlo.broadcast_in_dim %553, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %555 = stablehlo.reshape %arg79 : (tensor<8xf32>) -> tensor<2x4xf32>
    %556 = stablehlo.broadcast_in_dim %555, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %557 = stablehlo.multiply %552, %554 : tensor<4x2x4xf32>
    %558 = stablehlo.add %557, %556 : tensor<4x2x4xf32>
    %559 = stablehlo.broadcast_in_dim %arg73, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<4x2x4xf32>
    %560 = stablehlo.multiply %449, %445 : tensor<4x2x4xf32>
    %561 = stablehlo.multiply %560, %559 : tensor<4x2x4xf32>
    %562 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %563 = stablehlo.reduce(%561 init: %562) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %564 = stablehlo.broadcast_in_dim %563, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %565 = stablehlo.multiply %564, %482 : tensor<4x2x4xf32>
    %566 = stablehlo.add %558, %565 : tensor<4x2x4xf32>
    %567 = stablehlo.reshape %566 : (tensor<4x2x4xf32>) -> tensor<4x8xf32>
    %568 = stablehlo.multiply %567, %468 : tensor<4x8xf32>
    %569 = stablehlo.dot_general %568, %arg77, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %570 = stablehlo.add %409, %569 : tensor<4x8xf32>
    %571 = stablehlo.multiply %570, %570 : tensor<4x8xf32>
    %572 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %573 = stablehlo.reduce(%571 init: %572) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %574 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %575 = stablehlo.broadcast_in_dim %574, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %576 = stablehlo.divide %573, %575 : tensor<4xf32>
    %577 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %578 = stablehlo.broadcast_in_dim %577, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %579 = stablehlo.add %576, %578 : tensor<4xf32>
    %580 = stablehlo.rsqrt %579 : tensor<4xf32>
    %581 = stablehlo.broadcast_in_dim %580, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %582 = stablehlo.multiply %570, %581 : tensor<4x8xf32>
    %583 = stablehlo.reshape %arg64 : (tensor<8xf32>) -> tensor<8xf32>
    %584 = stablehlo.broadcast_in_dim %583, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %585 = stablehlo.multiply %582, %584 : tensor<4x8xf32>
    %586 = stablehlo.broadcast_in_dim %arg93, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %587 = stablehlo.subtract %34, %585 : tensor<4x8xf32>
    %588 = stablehlo.multiply %587, %586 : tensor<4x8xf32>
    %589 = stablehlo.add %585, %588 : tensor<4x8xf32>
    %590 = stablehlo.dot_general %589, %arg91, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>
    %591 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %592 = stablehlo.broadcast_in_dim %591, dims = [] : (tensor<f32>) -> tensor<4x16xf32>
    %593 = stablehlo.maximum %590, %592 : tensor<4x16xf32>
    %594 = stablehlo.multiply %593, %593 : tensor<4x16xf32>
    %595 = stablehlo.dot_general %594, %arg92, contracting_dims = [1] x [1] : (tensor<4x16xf32>, tensor<8x16xf32>) -> tensor<4x8xf32>
    %596 = stablehlo.add %570, %595 : tensor<4x8xf32>
    %597 = stablehlo.multiply %596, %596 : tensor<4x8xf32>
    %598 = stablehlo.reduce(%597 init: %0) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %599 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %600 = stablehlo.divide %598, %599 : tensor<4xf32>
    %601 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %602 = stablehlo.add %600, %601 : tensor<4xf32>
    %603 = stablehlo.rsqrt %602 : tensor<4xf32>
    %604 = stablehlo.broadcast_in_dim %603, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %605 = stablehlo.multiply %596, %604 : tensor<4x8xf32>
    %606 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %607 = stablehlo.multiply %605, %606 : tensor<4x8xf32>
    %608 = stablehlo.dot_general %607, %arg2, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<40x8xf32>) -> tensor<4x40xf32>
    %609 = stablehlo.constant dense<0> : tensor<i32>
    %610 = stablehlo.constant dense<0> : tensor<i32>
    %611 = stablehlo.reshape %159 : (tensor<4x2x4x4xf32>) -> tensor<4x1x2x4x4xf32>
    %612 = stablehlo.dynamic_update_slice %arg97, %611, %610, %609, %610, %610, %610 : (tensor<4x3x2x4x4xf32>, tensor<4x1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x2x4x4xf32>
    %613 = stablehlo.reshape %64 : (tensor<4x8xf32>) -> tensor<4x1x8xf32>
    %614 = stablehlo.reshape %211 : (tensor<4x8xf32>) -> tensor<4x1x8xf32>
    %615 = stablehlo.dynamic_update_slice %arg98, %613, %610, %609, %610 : (tensor<4x3x8xf32>, tensor<4x1x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x8xf32>
    %616 = stablehlo.dynamic_update_slice %arg99, %614, %610, %609, %610 : (tensor<4x3x8xf32>, tensor<4x1x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x8xf32>
    %617 = stablehlo.constant dense<1> : tensor<i32>
    %618 = stablehlo.constant dense<0> : tensor<i32>
    %619 = stablehlo.reshape %346 : (tensor<4x2x4x4xf32>) -> tensor<4x1x2x4x4xf32>
    %620 = stablehlo.dynamic_update_slice %612, %619, %618, %617, %618, %618, %618 : (tensor<4x3x2x4x4xf32>, tensor<4x1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x2x4x4xf32>
    %621 = stablehlo.reshape %237 : (tensor<4x8xf32>) -> tensor<4x1x8xf32>
    %622 = stablehlo.reshape %398 : (tensor<4x8xf32>) -> tensor<4x1x8xf32>
    %623 = stablehlo.dynamic_update_slice %615, %621, %618, %617, %618 : (tensor<4x3x8xf32>, tensor<4x1x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x8xf32>
    %624 = stablehlo.dynamic_update_slice %616, %622, %618, %617, %618 : (tensor<4x3x8xf32>, tensor<4x1x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x8xf32>
    %625 = stablehlo.constant dense<2> : tensor<i32>
    %626 = stablehlo.constant dense<0> : tensor<i32>
    %627 = stablehlo.reshape %533 : (tensor<4x2x4x4xf32>) -> tensor<4x1x2x4x4xf32>
    %628 = stablehlo.dynamic_update_slice %620, %627, %626, %625, %626, %626, %626 : (tensor<4x3x2x4x4xf32>, tensor<4x1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x2x4x4xf32>
    %629 = stablehlo.reshape %424 : (tensor<4x8xf32>) -> tensor<4x1x8xf32>
    %630 = stablehlo.reshape %585 : (tensor<4x8xf32>) -> tensor<4x1x8xf32>
    %631 = stablehlo.dynamic_update_slice %623, %629, %626, %625, %626 : (tensor<4x3x8xf32>, tensor<4x1x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x8xf32>
    %632 = stablehlo.dynamic_update_slice %624, %630, %626, %625, %626 : (tensor<4x3x8xf32>, tensor<4x1x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x8xf32>
    return %608, %628, %631, %632 : tensor<4x40xf32>, tensor<4x3x2x4x4xf32>, tensor<4x3x8xf32>, tensor<4x3x8xf32>
  }
}
