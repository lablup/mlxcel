module @decode_step {
  util.global private mutable @wkv_s : tensor<3x2x4x4xf32>
  util.global private mutable @shift_attn : tensor<3x8xf32>
  util.global private mutable @shift_ffn : tensor<3x8xf32>
  func.func public @main(%arg0: tensor<40x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<40x8xf32> loc("params['lm_head']"), %arg3: tensor<8xf32> loc("params['layers'][0]['attn_norm']"), %arg4: tensor<8xf32> loc("params['layers'][0]['ffn_norm']"), %arg5: tensor<8xf32> loc("params['layers'][0]['pre_norm']"), %arg6: tensor<8xf32> loc("params['layers'][0]['attn.x_r']"), %arg7: tensor<8xf32> loc("params['layers'][0]['attn.x_w']"), %arg8: tensor<8xf32> loc("params['layers'][0]['attn.x_k']"), %arg9: tensor<8xf32> loc("params['layers'][0]['attn.x_v']"), %arg10: tensor<8xf32> loc("params['layers'][0]['attn.x_a']"), %arg11: tensor<8xf32> loc("params['layers'][0]['attn.x_g']"), %arg12: tensor<8xf32> loc("params['layers'][0]['attn.k_k']"), %arg13: tensor<8xf32> loc("params['layers'][0]['attn.k_a']"), %arg14: tensor<2x4xf32> loc("params['layers'][0]['attn.r_k']"), %arg15: tensor<8x8xf32> loc("params['layers'][0]['attn.r_proj']"), %arg16: tensor<8x8xf32> loc("params['layers'][0]['attn.k_proj']"), %arg17: tensor<8x8xf32> loc("params['layers'][0]['attn.v_proj']"), %arg18: tensor<8x8xf32> loc("params['layers'][0]['attn.o_proj']"), %arg19: tensor<8xf32> loc("params['layers'][0]['attn.g_norm.weight']"), %arg20: tensor<8xf32> loc("params['layers'][0]['attn.g_norm.bias']"), %arg21: tensor<2x8xf32> loc("params['layers'][0]['attn.w_lora.lora.0']"), %arg22: tensor<8x2xf32> loc("params['layers'][0]['attn.w_lora.lora.2']"), %arg23: tensor<8xf32> loc("params['layers'][0]['attn.w_lora.lora.2.bias']"), %arg24: tensor<2x8xf32> loc("params['layers'][0]['attn.a_lora.lora.0']"), %arg25: tensor<8x2xf32> loc("params['layers'][0]['attn.a_lora.lora.2']"), %arg26: tensor<8xf32> loc("params['layers'][0]['attn.a_lora.lora.2.bias']"), %arg27: tensor<3x8xf32> loc("params['layers'][0]['attn.g_lora.lora.0']"), %arg28: tensor<8x3xf32> loc("params['layers'][0]['attn.g_lora.lora.2']"), %arg29: tensor<16x8xf32> loc("params['layers'][0]['ffn.key']"), %arg30: tensor<8x16xf32> loc("params['layers'][0]['ffn.value']"), %arg31: tensor<8xf32> loc("params['layers'][0]['ffn.x_k']"), %arg32: tensor<8xf32> loc("params['layers'][1]['attn_norm']"), %arg33: tensor<8xf32> loc("params['layers'][1]['ffn_norm']"), %arg34: tensor<8xf32> loc("params['layers'][1]['attn.x_r']"), %arg35: tensor<8xf32> loc("params['layers'][1]['attn.x_w']"), %arg36: tensor<8xf32> loc("params['layers'][1]['attn.x_k']"), %arg37: tensor<8xf32> loc("params['layers'][1]['attn.x_v']"), %arg38: tensor<8xf32> loc("params['layers'][1]['attn.x_a']"), %arg39: tensor<8xf32> loc("params['layers'][1]['attn.x_g']"), %arg40: tensor<8xf32> loc("params['layers'][1]['attn.k_k']"), %arg41: tensor<8xf32> loc("params['layers'][1]['attn.k_a']"), %arg42: tensor<2x4xf32> loc("params['layers'][1]['attn.r_k']"), %arg43: tensor<8x8xf32> loc("params['layers'][1]['attn.r_proj']"), %arg44: tensor<8x8xf32> loc("params['layers'][1]['attn.k_proj']"), %arg45: tensor<8x8xf32> loc("params['layers'][1]['attn.v_proj']"), %arg46: tensor<8x8xf32> loc("params['layers'][1]['attn.o_proj']"), %arg47: tensor<8xf32> loc("params['layers'][1]['attn.g_norm.weight']"), %arg48: tensor<8xf32> loc("params['layers'][1]['attn.g_norm.bias']"), %arg49: tensor<2x8xf32> loc("params['layers'][1]['attn.w_lora.lora.0']"), %arg50: tensor<8x2xf32> loc("params['layers'][1]['attn.w_lora.lora.2']"), %arg51: tensor<8xf32> loc("params['layers'][1]['attn.w_lora.lora.2.bias']"), %arg52: tensor<2x8xf32> loc("params['layers'][1]['attn.a_lora.lora.0']"), %arg53: tensor<8x2xf32> loc("params['layers'][1]['attn.a_lora.lora.2']"), %arg54: tensor<8xf32> loc("params['layers'][1]['attn.a_lora.lora.2.bias']"), %arg55: tensor<3x8xf32> loc("params['layers'][1]['attn.g_lora.lora.0']"), %arg56: tensor<8x3xf32> loc("params['layers'][1]['attn.g_lora.lora.2']"), %arg57: tensor<2x8xf32> loc("params['layers'][1]['attn.v_lora.lora.0']"), %arg58: tensor<8x2xf32> loc("params['layers'][1]['attn.v_lora.lora.2']"), %arg59: tensor<8xf32> loc("params['layers'][1]['attn.v_lora.lora.2.bias']"), %arg60: tensor<16x8xf32> loc("params['layers'][1]['ffn.key']"), %arg61: tensor<8x16xf32> loc("params['layers'][1]['ffn.value']"), %arg62: tensor<8xf32> loc("params['layers'][1]['ffn.x_k']"), %arg63: tensor<8xf32> loc("params['layers'][2]['attn_norm']"), %arg64: tensor<8xf32> loc("params['layers'][2]['ffn_norm']"), %arg65: tensor<8xf32> loc("params['layers'][2]['attn.x_r']"), %arg66: tensor<8xf32> loc("params['layers'][2]['attn.x_w']"), %arg67: tensor<8xf32> loc("params['layers'][2]['attn.x_k']"), %arg68: tensor<8xf32> loc("params['layers'][2]['attn.x_v']"), %arg69: tensor<8xf32> loc("params['layers'][2]['attn.x_a']"), %arg70: tensor<8xf32> loc("params['layers'][2]['attn.x_g']"), %arg71: tensor<8xf32> loc("params['layers'][2]['attn.k_k']"), %arg72: tensor<8xf32> loc("params['layers'][2]['attn.k_a']"), %arg73: tensor<2x4xf32> loc("params['layers'][2]['attn.r_k']"), %arg74: tensor<8x8xf32> loc("params['layers'][2]['attn.r_proj']"), %arg75: tensor<8x8xf32> loc("params['layers'][2]['attn.k_proj']"), %arg76: tensor<8x8xf32> loc("params['layers'][2]['attn.v_proj']"), %arg77: tensor<8x8xf32> loc("params['layers'][2]['attn.o_proj']"), %arg78: tensor<8xf32> loc("params['layers'][2]['attn.g_norm.weight']"), %arg79: tensor<8xf32> loc("params['layers'][2]['attn.g_norm.bias']"), %arg80: tensor<2x8xf32> loc("params['layers'][2]['attn.w_lora.lora.0']"), %arg81: tensor<8x2xf32> loc("params['layers'][2]['attn.w_lora.lora.2']"), %arg82: tensor<8xf32> loc("params['layers'][2]['attn.w_lora.lora.2.bias']"), %arg83: tensor<2x8xf32> loc("params['layers'][2]['attn.a_lora.lora.0']"), %arg84: tensor<8x2xf32> loc("params['layers'][2]['attn.a_lora.lora.2']"), %arg85: tensor<8xf32> loc("params['layers'][2]['attn.a_lora.lora.2.bias']"), %arg86: tensor<3x8xf32> loc("params['layers'][2]['attn.g_lora.lora.0']"), %arg87: tensor<8x3xf32> loc("params['layers'][2]['attn.g_lora.lora.2']"), %arg88: tensor<2x8xf32> loc("params['layers'][2]['attn.v_lora.lora.0']"), %arg89: tensor<8x2xf32> loc("params['layers'][2]['attn.v_lora.lora.2']"), %arg90: tensor<8xf32> loc("params['layers'][2]['attn.v_lora.lora.2.bias']"), %arg91: tensor<16x8xf32> loc("params['layers'][2]['ffn.key']"), %arg92: tensor<8x16xf32> loc("params['layers'][2]['ffn.value']"), %arg93: tensor<8xf32> loc("params['layers'][2]['ffn.x_k']"), %arg94: i32 loc("token"), %arg95: i32 loc("pos"), %arg96: i32 loc("cache_len")) -> tensor<i32> {
    %0 = tensor.from_elements %arg94 : tensor<i32>
    %1 = tensor.from_elements %arg95 : tensor<i32>
    %2 = tensor.from_elements %arg96 : tensor<i32>
    %3 = util.global.load @wkv_s : tensor<3x2x4x4xf32>
    %4 = util.global.load @shift_attn : tensor<3x8xf32>
    %5 = util.global.load @shift_ffn : tensor<3x8xf32>
    %6 = stablehlo.slice %3 [0:1, 0:2, 0:4, 0:4] : (tensor<3x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %7 = stablehlo.slice %4 [0:1, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %8 = stablehlo.slice %5 [0:1, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %9 = stablehlo.slice %3 [1:2, 0:2, 0:4, 0:4] : (tensor<3x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %10 = stablehlo.slice %4 [1:2, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %11 = stablehlo.slice %5 [1:2, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %12 = stablehlo.slice %3 [2:3, 0:2, 0:4, 0:4] : (tensor<3x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %13 = stablehlo.slice %4 [2:3, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %14 = stablehlo.slice %5 [2:3, 0:8] : (tensor<3x8xf32>) -> tensor<1x8xf32>
    %15 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %16 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %17 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %18 = stablehlo.constant dense<0xF149F2CA> : tensor<f32>
    %19 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %20 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %21 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %22 = stablehlo.constant dense<0> : tensor<i32>
    %23 = stablehlo.constant dense<0> : tensor<i32>
    %24 = stablehlo.constant dense<1> : tensor<i32>
    %25 = stablehlo.constant dense<2> : tensor<i32>
    %26 = stablehlo.dynamic_slice %arg0, %0, %22, sizes = [1, 8] : (tensor<40x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %27 = stablehlo.reshape %26 : (tensor<1x8xf32>) -> tensor<8xf32>
    %28 = stablehlo.reshape %27 : (tensor<8xf32>) -> tensor<1x8xf32>
    %29 = stablehlo.multiply %28, %28 : tensor<1x8xf32>
    %30 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %31 = stablehlo.reduce(%29 init: %30) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %32 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %33 = stablehlo.broadcast_in_dim %32, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %34 = stablehlo.divide %31, %33 : tensor<1xf32>
    %35 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %36 = stablehlo.broadcast_in_dim %35, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %37 = stablehlo.add %34, %36 : tensor<1xf32>
    %38 = stablehlo.rsqrt %37 : tensor<1xf32>
    %39 = stablehlo.broadcast_in_dim %38, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %40 = stablehlo.multiply %28, %39 : tensor<1x8xf32>
    %41 = stablehlo.reshape %arg5 : (tensor<8xf32>) -> tensor<8xf32>
    %42 = stablehlo.broadcast_in_dim %41, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %43 = stablehlo.multiply %40, %42 : tensor<1x8xf32>
    %44 = stablehlo.multiply %43, %43 : tensor<1x8xf32>
    %45 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %46 = stablehlo.reduce(%44 init: %45) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %47 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %48 = stablehlo.broadcast_in_dim %47, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %49 = stablehlo.divide %46, %48 : tensor<1xf32>
    %50 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %51 = stablehlo.broadcast_in_dim %50, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %52 = stablehlo.add %49, %51 : tensor<1xf32>
    %53 = stablehlo.rsqrt %52 : tensor<1xf32>
    %54 = stablehlo.broadcast_in_dim %53, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %55 = stablehlo.multiply %43, %54 : tensor<1x8xf32>
    %56 = stablehlo.reshape %arg3 : (tensor<8xf32>) -> tensor<8xf32>
    %57 = stablehlo.broadcast_in_dim %56, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %58 = stablehlo.multiply %55, %57 : tensor<1x8xf32>
    %59 = stablehlo.subtract %7, %58 : tensor<1x8xf32>
    %60 = stablehlo.broadcast_in_dim %arg6, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %61 = stablehlo.multiply %59, %60 : tensor<1x8xf32>
    %62 = stablehlo.add %58, %61 : tensor<1x8xf32>
    %63 = stablehlo.broadcast_in_dim %arg7, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %64 = stablehlo.multiply %59, %63 : tensor<1x8xf32>
    %65 = stablehlo.add %58, %64 : tensor<1x8xf32>
    %66 = stablehlo.broadcast_in_dim %arg8, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %67 = stablehlo.multiply %59, %66 : tensor<1x8xf32>
    %68 = stablehlo.add %58, %67 : tensor<1x8xf32>
    %69 = stablehlo.broadcast_in_dim %arg9, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %70 = stablehlo.multiply %59, %69 : tensor<1x8xf32>
    %71 = stablehlo.add %58, %70 : tensor<1x8xf32>
    %72 = stablehlo.broadcast_in_dim %arg10, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %73 = stablehlo.multiply %59, %72 : tensor<1x8xf32>
    %74 = stablehlo.add %58, %73 : tensor<1x8xf32>
    %75 = stablehlo.broadcast_in_dim %arg11, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %76 = stablehlo.multiply %59, %75 : tensor<1x8xf32>
    %77 = stablehlo.add %58, %76 : tensor<1x8xf32>
    %78 = stablehlo.dot_general %68, %arg16, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %79 = stablehlo.reshape %78 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %80 = stablehlo.dot_general %71, %arg17, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %81 = stablehlo.reshape %80 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %82 = stablehlo.dot_general %62, %arg15, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %83 = stablehlo.reshape %82 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %84 = stablehlo.dot_general %74, %arg24, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %85 = stablehlo.dot_general %84, %arg25, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<8x2xf32>) -> tensor<1x8xf32>
    %86 = stablehlo.broadcast_in_dim %arg26, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %87 = stablehlo.add %85, %86 : tensor<1x8xf32>
    %88 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %89 = stablehlo.broadcast_in_dim %88, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %90 = stablehlo.negate %87 : tensor<1x8xf32>
    %91 = stablehlo.exponential %90 : tensor<1x8xf32>
    %92 = stablehlo.add %89, %91 : tensor<1x8xf32>
    %93 = stablehlo.divide %89, %92 : tensor<1x8xf32>
    %94 = stablehlo.reshape %93 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %95 = stablehlo.dot_general %77, %arg27, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<3x8xf32>) -> tensor<1x3xf32>
    %96 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %97 = stablehlo.broadcast_in_dim %96, dims = [] : (tensor<f32>) -> tensor<1x3xf32>
    %98 = stablehlo.negate %95 : tensor<1x3xf32>
    %99 = stablehlo.exponential %98 : tensor<1x3xf32>
    %100 = stablehlo.add %97, %99 : tensor<1x3xf32>
    %101 = stablehlo.divide %97, %100 : tensor<1x3xf32>
    %102 = stablehlo.dot_general %101, %arg28, contracting_dims = [1] x [1] : (tensor<1x3xf32>, tensor<8x3xf32>) -> tensor<1x8xf32>
    %103 = stablehlo.dot_general %65, %arg21, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %104 = stablehlo.tanh %103 : tensor<1x2xf32>
    %105 = stablehlo.dot_general %104, %arg22, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<8x2xf32>) -> tensor<1x8xf32>
    %106 = stablehlo.broadcast_in_dim %arg23, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %107 = stablehlo.add %105, %106 : tensor<1x8xf32>
    %108 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %109 = stablehlo.broadcast_in_dim %108, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %110 = stablehlo.negate %107 : tensor<1x8xf32>
    %111 = stablehlo.exponential %110 : tensor<1x8xf32>
    %112 = stablehlo.add %109, %111 : tensor<1x8xf32>
    %113 = stablehlo.divide %109, %112 : tensor<1x8xf32>
    %114 = stablehlo.reshape %113 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %115 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %116 = stablehlo.broadcast_in_dim %115, dims = [] : (tensor<f32>) -> tensor<1x2x4xf32>
    %117 = stablehlo.multiply %116, %114 : tensor<1x2x4xf32>
    %118 = stablehlo.exponential %117 : tensor<1x2x4xf32>
    %119 = stablehlo.reshape %arg12 : (tensor<8xf32>) -> tensor<2x4xf32>
    %120 = stablehlo.broadcast_in_dim %119, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %121 = stablehlo.multiply %79, %120 : tensor<1x2x4xf32>
    %122 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %123 = stablehlo.multiply %121, %121 : tensor<1x2x4xf32>
    %124 = stablehlo.reduce(%123 init: %122) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %125 = stablehlo.sqrt %124 : tensor<1x2xf32>
    %126 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %127 = stablehlo.broadcast_in_dim %126, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %128 = stablehlo.maximum %125, %127 : tensor<1x2xf32>
    %129 = stablehlo.broadcast_in_dim %128, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %130 = stablehlo.divide %121, %129 : tensor<1x2x4xf32>
    %131 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %132 = stablehlo.broadcast_in_dim %131, dims = [] : (tensor<f32>) -> tensor<1x2x4xf32>
    %133 = stablehlo.reshape %arg13 : (tensor<8xf32>) -> tensor<2x4xf32>
    %134 = stablehlo.broadcast_in_dim %133, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %135 = stablehlo.subtract %94, %132 : tensor<1x2x4xf32>
    %136 = stablehlo.multiply %135, %134 : tensor<1x2x4xf32>
    %137 = stablehlo.add %132, %136 : tensor<1x2x4xf32>
    %138 = stablehlo.multiply %79, %137 : tensor<1x2x4xf32>
    %139 = stablehlo.negate %130 : tensor<1x2x4xf32>
    %140 = stablehlo.multiply %130, %94 : tensor<1x2x4xf32>
    %141 = stablehlo.reshape %139 : (tensor<1x2x4xf32>) -> tensor<1x2x4x1xf32>
    %142 = stablehlo.dot_general %6, %141, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) -> tensor<1x2x4x1xf32>
    %143 = stablehlo.reshape %142 : (tensor<1x2x4x1xf32>) -> tensor<1x2x4xf32>
    %144 = stablehlo.broadcast_in_dim %143, dims = [0, 1, 2] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %145 = stablehlo.broadcast_in_dim %140, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %146 = stablehlo.multiply %144, %145 : tensor<1x2x4x4xf32>
    %147 = stablehlo.broadcast_in_dim %81, dims = [0, 1, 2] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %148 = stablehlo.broadcast_in_dim %138, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %149 = stablehlo.multiply %147, %148 : tensor<1x2x4x4xf32>
    %150 = stablehlo.broadcast_in_dim %118, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %151 = stablehlo.multiply %6, %150 : tensor<1x2x4x4xf32>
    %152 = stablehlo.add %151, %149 : tensor<1x2x4x4xf32>
    %153 = stablehlo.add %152, %146 : tensor<1x2x4x4xf32>
    %154 = stablehlo.reshape %83 : (tensor<1x2x4xf32>) -> tensor<1x2x4x1xf32>
    %155 = stablehlo.dot_general %153, %154, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) -> tensor<1x2x4x1xf32>
    %156 = stablehlo.reshape %155 : (tensor<1x2x4x1xf32>) -> tensor<1x2x4xf32>
    %157 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %158 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %159 = stablehlo.broadcast_in_dim %158, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %160 = stablehlo.reduce(%156 init: %157) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %161 = stablehlo.multiply %160, %159 : tensor<1x2xf32>
    %162 = stablehlo.broadcast_in_dim %161, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %163 = stablehlo.subtract %156, %162 : tensor<1x2x4xf32>
    %164 = stablehlo.multiply %163, %163 : tensor<1x2x4xf32>
    %165 = stablehlo.reduce(%164 init: %157) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %166 = stablehlo.multiply %165, %159 : tensor<1x2xf32>
    %167 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %168 = stablehlo.broadcast_in_dim %167, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %169 = stablehlo.add %166, %168 : tensor<1x2xf32>
    %170 = stablehlo.sqrt %169 : tensor<1x2xf32>
    %171 = stablehlo.broadcast_in_dim %170, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %172 = stablehlo.divide %163, %171 : tensor<1x2x4xf32>
    %173 = stablehlo.reshape %arg19 : (tensor<8xf32>) -> tensor<2x4xf32>
    %174 = stablehlo.broadcast_in_dim %173, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %175 = stablehlo.reshape %arg20 : (tensor<8xf32>) -> tensor<2x4xf32>
    %176 = stablehlo.broadcast_in_dim %175, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %177 = stablehlo.multiply %172, %174 : tensor<1x2x4xf32>
    %178 = stablehlo.add %177, %176 : tensor<1x2x4xf32>
    %179 = stablehlo.broadcast_in_dim %arg14, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %180 = stablehlo.multiply %83, %79 : tensor<1x2x4xf32>
    %181 = stablehlo.multiply %180, %179 : tensor<1x2x4xf32>
    %182 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %183 = stablehlo.reduce(%181 init: %182) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %184 = stablehlo.broadcast_in_dim %183, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %185 = stablehlo.multiply %184, %81 : tensor<1x2x4xf32>
    %186 = stablehlo.add %178, %185 : tensor<1x2x4xf32>
    %187 = stablehlo.reshape %186 : (tensor<1x2x4xf32>) -> tensor<1x8xf32>
    %188 = stablehlo.multiply %187, %102 : tensor<1x8xf32>
    %189 = stablehlo.dot_general %188, %arg18, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %190 = stablehlo.add %43, %189 : tensor<1x8xf32>
    %191 = stablehlo.multiply %190, %190 : tensor<1x8xf32>
    %192 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %193 = stablehlo.reduce(%191 init: %192) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %194 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %195 = stablehlo.broadcast_in_dim %194, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %196 = stablehlo.divide %193, %195 : tensor<1xf32>
    %197 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %198 = stablehlo.broadcast_in_dim %197, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %199 = stablehlo.add %196, %198 : tensor<1xf32>
    %200 = stablehlo.rsqrt %199 : tensor<1xf32>
    %201 = stablehlo.broadcast_in_dim %200, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %202 = stablehlo.multiply %190, %201 : tensor<1x8xf32>
    %203 = stablehlo.reshape %arg4 : (tensor<8xf32>) -> tensor<8xf32>
    %204 = stablehlo.broadcast_in_dim %203, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %205 = stablehlo.multiply %202, %204 : tensor<1x8xf32>
    %206 = stablehlo.broadcast_in_dim %arg31, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %207 = stablehlo.subtract %8, %205 : tensor<1x8xf32>
    %208 = stablehlo.multiply %207, %206 : tensor<1x8xf32>
    %209 = stablehlo.add %205, %208 : tensor<1x8xf32>
    %210 = stablehlo.dot_general %209, %arg29, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<16x8xf32>) -> tensor<1x16xf32>
    %211 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %212 = stablehlo.broadcast_in_dim %211, dims = [] : (tensor<f32>) -> tensor<1x16xf32>
    %213 = stablehlo.maximum %210, %212 : tensor<1x16xf32>
    %214 = stablehlo.multiply %213, %213 : tensor<1x16xf32>
    %215 = stablehlo.dot_general %214, %arg30, contracting_dims = [1] x [1] : (tensor<1x16xf32>, tensor<8x16xf32>) -> tensor<1x8xf32>
    %216 = stablehlo.add %190, %215 : tensor<1x8xf32>
    %217 = stablehlo.reshape %216 : (tensor<1x8xf32>) -> tensor<8xf32>
    %218 = stablehlo.reshape %58 : (tensor<1x8xf32>) -> tensor<8xf32>
    %219 = stablehlo.reshape %205 : (tensor<1x8xf32>) -> tensor<8xf32>
    %220 = stablehlo.reshape %217 : (tensor<8xf32>) -> tensor<1x8xf32>
    %221 = stablehlo.multiply %220, %220 : tensor<1x8xf32>
    %222 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %223 = stablehlo.reduce(%221 init: %222) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %224 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %225 = stablehlo.broadcast_in_dim %224, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %226 = stablehlo.divide %223, %225 : tensor<1xf32>
    %227 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %228 = stablehlo.broadcast_in_dim %227, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %229 = stablehlo.add %226, %228 : tensor<1xf32>
    %230 = stablehlo.rsqrt %229 : tensor<1xf32>
    %231 = stablehlo.broadcast_in_dim %230, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %232 = stablehlo.multiply %220, %231 : tensor<1x8xf32>
    %233 = stablehlo.reshape %arg32 : (tensor<8xf32>) -> tensor<8xf32>
    %234 = stablehlo.broadcast_in_dim %233, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %235 = stablehlo.multiply %232, %234 : tensor<1x8xf32>
    %236 = stablehlo.subtract %10, %235 : tensor<1x8xf32>
    %237 = stablehlo.broadcast_in_dim %arg34, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %238 = stablehlo.multiply %236, %237 : tensor<1x8xf32>
    %239 = stablehlo.add %235, %238 : tensor<1x8xf32>
    %240 = stablehlo.broadcast_in_dim %arg35, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %241 = stablehlo.multiply %236, %240 : tensor<1x8xf32>
    %242 = stablehlo.add %235, %241 : tensor<1x8xf32>
    %243 = stablehlo.broadcast_in_dim %arg36, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %244 = stablehlo.multiply %236, %243 : tensor<1x8xf32>
    %245 = stablehlo.add %235, %244 : tensor<1x8xf32>
    %246 = stablehlo.broadcast_in_dim %arg37, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %247 = stablehlo.multiply %236, %246 : tensor<1x8xf32>
    %248 = stablehlo.add %235, %247 : tensor<1x8xf32>
    %249 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %250 = stablehlo.multiply %236, %249 : tensor<1x8xf32>
    %251 = stablehlo.add %235, %250 : tensor<1x8xf32>
    %252 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %253 = stablehlo.multiply %236, %252 : tensor<1x8xf32>
    %254 = stablehlo.add %235, %253 : tensor<1x8xf32>
    %255 = stablehlo.dot_general %245, %arg44, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %256 = stablehlo.reshape %255 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %257 = stablehlo.dot_general %248, %arg45, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %258 = stablehlo.reshape %257 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %259 = stablehlo.dot_general %239, %arg43, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %260 = stablehlo.reshape %259 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %261 = stablehlo.dot_general %251, %arg52, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %262 = stablehlo.dot_general %261, %arg53, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<8x2xf32>) -> tensor<1x8xf32>
    %263 = stablehlo.broadcast_in_dim %arg54, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %264 = stablehlo.add %262, %263 : tensor<1x8xf32>
    %265 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %266 = stablehlo.broadcast_in_dim %265, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %267 = stablehlo.negate %264 : tensor<1x8xf32>
    %268 = stablehlo.exponential %267 : tensor<1x8xf32>
    %269 = stablehlo.add %266, %268 : tensor<1x8xf32>
    %270 = stablehlo.divide %266, %269 : tensor<1x8xf32>
    %271 = stablehlo.reshape %270 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %272 = stablehlo.dot_general %254, %arg55, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<3x8xf32>) -> tensor<1x3xf32>
    %273 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %274 = stablehlo.broadcast_in_dim %273, dims = [] : (tensor<f32>) -> tensor<1x3xf32>
    %275 = stablehlo.negate %272 : tensor<1x3xf32>
    %276 = stablehlo.exponential %275 : tensor<1x3xf32>
    %277 = stablehlo.add %274, %276 : tensor<1x3xf32>
    %278 = stablehlo.divide %274, %277 : tensor<1x3xf32>
    %279 = stablehlo.dot_general %278, %arg56, contracting_dims = [1] x [1] : (tensor<1x3xf32>, tensor<8x3xf32>) -> tensor<1x8xf32>
    %280 = stablehlo.dot_general %248, %arg57, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %281 = stablehlo.dot_general %280, %arg58, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<8x2xf32>) -> tensor<1x8xf32>
    %282 = stablehlo.broadcast_in_dim %arg59, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %283 = stablehlo.add %281, %282 : tensor<1x8xf32>
    %284 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %285 = stablehlo.broadcast_in_dim %284, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %286 = stablehlo.negate %283 : tensor<1x8xf32>
    %287 = stablehlo.exponential %286 : tensor<1x8xf32>
    %288 = stablehlo.add %285, %287 : tensor<1x8xf32>
    %289 = stablehlo.divide %285, %288 : tensor<1x8xf32>
    %290 = stablehlo.reshape %289 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %291 = stablehlo.subtract %81, %258 : tensor<1x2x4xf32>
    %292 = stablehlo.multiply %291, %290 : tensor<1x2x4xf32>
    %293 = stablehlo.add %258, %292 : tensor<1x2x4xf32>
    %294 = stablehlo.dot_general %242, %arg49, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %295 = stablehlo.tanh %294 : tensor<1x2xf32>
    %296 = stablehlo.dot_general %295, %arg50, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<8x2xf32>) -> tensor<1x8xf32>
    %297 = stablehlo.broadcast_in_dim %arg51, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %298 = stablehlo.add %296, %297 : tensor<1x8xf32>
    %299 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %300 = stablehlo.broadcast_in_dim %299, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %301 = stablehlo.negate %298 : tensor<1x8xf32>
    %302 = stablehlo.exponential %301 : tensor<1x8xf32>
    %303 = stablehlo.add %300, %302 : tensor<1x8xf32>
    %304 = stablehlo.divide %300, %303 : tensor<1x8xf32>
    %305 = stablehlo.reshape %304 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %306 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %307 = stablehlo.broadcast_in_dim %306, dims = [] : (tensor<f32>) -> tensor<1x2x4xf32>
    %308 = stablehlo.multiply %307, %305 : tensor<1x2x4xf32>
    %309 = stablehlo.exponential %308 : tensor<1x2x4xf32>
    %310 = stablehlo.reshape %arg40 : (tensor<8xf32>) -> tensor<2x4xf32>
    %311 = stablehlo.broadcast_in_dim %310, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %312 = stablehlo.multiply %256, %311 : tensor<1x2x4xf32>
    %313 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %314 = stablehlo.multiply %312, %312 : tensor<1x2x4xf32>
    %315 = stablehlo.reduce(%314 init: %313) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %316 = stablehlo.sqrt %315 : tensor<1x2xf32>
    %317 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %318 = stablehlo.broadcast_in_dim %317, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %319 = stablehlo.maximum %316, %318 : tensor<1x2xf32>
    %320 = stablehlo.broadcast_in_dim %319, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %321 = stablehlo.divide %312, %320 : tensor<1x2x4xf32>
    %322 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %323 = stablehlo.broadcast_in_dim %322, dims = [] : (tensor<f32>) -> tensor<1x2x4xf32>
    %324 = stablehlo.reshape %arg41 : (tensor<8xf32>) -> tensor<2x4xf32>
    %325 = stablehlo.broadcast_in_dim %324, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %326 = stablehlo.subtract %271, %323 : tensor<1x2x4xf32>
    %327 = stablehlo.multiply %326, %325 : tensor<1x2x4xf32>
    %328 = stablehlo.add %323, %327 : tensor<1x2x4xf32>
    %329 = stablehlo.multiply %256, %328 : tensor<1x2x4xf32>
    %330 = stablehlo.negate %321 : tensor<1x2x4xf32>
    %331 = stablehlo.multiply %321, %271 : tensor<1x2x4xf32>
    %332 = stablehlo.reshape %330 : (tensor<1x2x4xf32>) -> tensor<1x2x4x1xf32>
    %333 = stablehlo.dot_general %9, %332, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) -> tensor<1x2x4x1xf32>
    %334 = stablehlo.reshape %333 : (tensor<1x2x4x1xf32>) -> tensor<1x2x4xf32>
    %335 = stablehlo.broadcast_in_dim %334, dims = [0, 1, 2] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %336 = stablehlo.broadcast_in_dim %331, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %337 = stablehlo.multiply %335, %336 : tensor<1x2x4x4xf32>
    %338 = stablehlo.broadcast_in_dim %293, dims = [0, 1, 2] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %339 = stablehlo.broadcast_in_dim %329, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %340 = stablehlo.multiply %338, %339 : tensor<1x2x4x4xf32>
    %341 = stablehlo.broadcast_in_dim %309, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %342 = stablehlo.multiply %9, %341 : tensor<1x2x4x4xf32>
    %343 = stablehlo.add %342, %340 : tensor<1x2x4x4xf32>
    %344 = stablehlo.add %343, %337 : tensor<1x2x4x4xf32>
    %345 = stablehlo.reshape %260 : (tensor<1x2x4xf32>) -> tensor<1x2x4x1xf32>
    %346 = stablehlo.dot_general %344, %345, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) -> tensor<1x2x4x1xf32>
    %347 = stablehlo.reshape %346 : (tensor<1x2x4x1xf32>) -> tensor<1x2x4xf32>
    %348 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %349 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %350 = stablehlo.broadcast_in_dim %349, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %351 = stablehlo.reduce(%347 init: %348) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %352 = stablehlo.multiply %351, %350 : tensor<1x2xf32>
    %353 = stablehlo.broadcast_in_dim %352, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %354 = stablehlo.subtract %347, %353 : tensor<1x2x4xf32>
    %355 = stablehlo.multiply %354, %354 : tensor<1x2x4xf32>
    %356 = stablehlo.reduce(%355 init: %348) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %357 = stablehlo.multiply %356, %350 : tensor<1x2xf32>
    %358 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %359 = stablehlo.broadcast_in_dim %358, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %360 = stablehlo.add %357, %359 : tensor<1x2xf32>
    %361 = stablehlo.sqrt %360 : tensor<1x2xf32>
    %362 = stablehlo.broadcast_in_dim %361, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %363 = stablehlo.divide %354, %362 : tensor<1x2x4xf32>
    %364 = stablehlo.reshape %arg47 : (tensor<8xf32>) -> tensor<2x4xf32>
    %365 = stablehlo.broadcast_in_dim %364, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %366 = stablehlo.reshape %arg48 : (tensor<8xf32>) -> tensor<2x4xf32>
    %367 = stablehlo.broadcast_in_dim %366, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %368 = stablehlo.multiply %363, %365 : tensor<1x2x4xf32>
    %369 = stablehlo.add %368, %367 : tensor<1x2x4xf32>
    %370 = stablehlo.broadcast_in_dim %arg42, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %371 = stablehlo.multiply %260, %256 : tensor<1x2x4xf32>
    %372 = stablehlo.multiply %371, %370 : tensor<1x2x4xf32>
    %373 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %374 = stablehlo.reduce(%372 init: %373) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %375 = stablehlo.broadcast_in_dim %374, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %376 = stablehlo.multiply %375, %293 : tensor<1x2x4xf32>
    %377 = stablehlo.add %369, %376 : tensor<1x2x4xf32>
    %378 = stablehlo.reshape %377 : (tensor<1x2x4xf32>) -> tensor<1x8xf32>
    %379 = stablehlo.multiply %378, %279 : tensor<1x8xf32>
    %380 = stablehlo.dot_general %379, %arg46, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %381 = stablehlo.add %220, %380 : tensor<1x8xf32>
    %382 = stablehlo.multiply %381, %381 : tensor<1x8xf32>
    %383 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %384 = stablehlo.reduce(%382 init: %383) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %385 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %386 = stablehlo.broadcast_in_dim %385, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %387 = stablehlo.divide %384, %386 : tensor<1xf32>
    %388 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %389 = stablehlo.broadcast_in_dim %388, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %390 = stablehlo.add %387, %389 : tensor<1xf32>
    %391 = stablehlo.rsqrt %390 : tensor<1xf32>
    %392 = stablehlo.broadcast_in_dim %391, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %393 = stablehlo.multiply %381, %392 : tensor<1x8xf32>
    %394 = stablehlo.reshape %arg33 : (tensor<8xf32>) -> tensor<8xf32>
    %395 = stablehlo.broadcast_in_dim %394, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %396 = stablehlo.multiply %393, %395 : tensor<1x8xf32>
    %397 = stablehlo.broadcast_in_dim %arg62, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %398 = stablehlo.subtract %11, %396 : tensor<1x8xf32>
    %399 = stablehlo.multiply %398, %397 : tensor<1x8xf32>
    %400 = stablehlo.add %396, %399 : tensor<1x8xf32>
    %401 = stablehlo.dot_general %400, %arg60, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<16x8xf32>) -> tensor<1x16xf32>
    %402 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %403 = stablehlo.broadcast_in_dim %402, dims = [] : (tensor<f32>) -> tensor<1x16xf32>
    %404 = stablehlo.maximum %401, %403 : tensor<1x16xf32>
    %405 = stablehlo.multiply %404, %404 : tensor<1x16xf32>
    %406 = stablehlo.dot_general %405, %arg61, contracting_dims = [1] x [1] : (tensor<1x16xf32>, tensor<8x16xf32>) -> tensor<1x8xf32>
    %407 = stablehlo.add %381, %406 : tensor<1x8xf32>
    %408 = stablehlo.reshape %407 : (tensor<1x8xf32>) -> tensor<8xf32>
    %409 = stablehlo.reshape %235 : (tensor<1x8xf32>) -> tensor<8xf32>
    %410 = stablehlo.reshape %396 : (tensor<1x8xf32>) -> tensor<8xf32>
    %411 = stablehlo.reshape %408 : (tensor<8xf32>) -> tensor<1x8xf32>
    %412 = stablehlo.multiply %411, %411 : tensor<1x8xf32>
    %413 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %414 = stablehlo.reduce(%412 init: %413) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %415 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %416 = stablehlo.broadcast_in_dim %415, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %417 = stablehlo.divide %414, %416 : tensor<1xf32>
    %418 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %419 = stablehlo.broadcast_in_dim %418, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %420 = stablehlo.add %417, %419 : tensor<1xf32>
    %421 = stablehlo.rsqrt %420 : tensor<1xf32>
    %422 = stablehlo.broadcast_in_dim %421, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %423 = stablehlo.multiply %411, %422 : tensor<1x8xf32>
    %424 = stablehlo.reshape %arg63 : (tensor<8xf32>) -> tensor<8xf32>
    %425 = stablehlo.broadcast_in_dim %424, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %426 = stablehlo.multiply %423, %425 : tensor<1x8xf32>
    %427 = stablehlo.subtract %13, %426 : tensor<1x8xf32>
    %428 = stablehlo.broadcast_in_dim %arg65, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %429 = stablehlo.multiply %427, %428 : tensor<1x8xf32>
    %430 = stablehlo.add %426, %429 : tensor<1x8xf32>
    %431 = stablehlo.broadcast_in_dim %arg66, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %432 = stablehlo.multiply %427, %431 : tensor<1x8xf32>
    %433 = stablehlo.add %426, %432 : tensor<1x8xf32>
    %434 = stablehlo.broadcast_in_dim %arg67, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %435 = stablehlo.multiply %427, %434 : tensor<1x8xf32>
    %436 = stablehlo.add %426, %435 : tensor<1x8xf32>
    %437 = stablehlo.broadcast_in_dim %arg68, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %438 = stablehlo.multiply %427, %437 : tensor<1x8xf32>
    %439 = stablehlo.add %426, %438 : tensor<1x8xf32>
    %440 = stablehlo.broadcast_in_dim %arg69, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %441 = stablehlo.multiply %427, %440 : tensor<1x8xf32>
    %442 = stablehlo.add %426, %441 : tensor<1x8xf32>
    %443 = stablehlo.broadcast_in_dim %arg70, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %444 = stablehlo.multiply %427, %443 : tensor<1x8xf32>
    %445 = stablehlo.add %426, %444 : tensor<1x8xf32>
    %446 = stablehlo.dot_general %436, %arg75, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %447 = stablehlo.reshape %446 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %448 = stablehlo.dot_general %439, %arg76, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %449 = stablehlo.reshape %448 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %450 = stablehlo.dot_general %430, %arg74, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %451 = stablehlo.reshape %450 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %452 = stablehlo.dot_general %442, %arg83, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %453 = stablehlo.dot_general %452, %arg84, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<8x2xf32>) -> tensor<1x8xf32>
    %454 = stablehlo.broadcast_in_dim %arg85, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %455 = stablehlo.add %453, %454 : tensor<1x8xf32>
    %456 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %457 = stablehlo.broadcast_in_dim %456, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %458 = stablehlo.negate %455 : tensor<1x8xf32>
    %459 = stablehlo.exponential %458 : tensor<1x8xf32>
    %460 = stablehlo.add %457, %459 : tensor<1x8xf32>
    %461 = stablehlo.divide %457, %460 : tensor<1x8xf32>
    %462 = stablehlo.reshape %461 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %463 = stablehlo.dot_general %445, %arg86, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<3x8xf32>) -> tensor<1x3xf32>
    %464 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %465 = stablehlo.broadcast_in_dim %464, dims = [] : (tensor<f32>) -> tensor<1x3xf32>
    %466 = stablehlo.negate %463 : tensor<1x3xf32>
    %467 = stablehlo.exponential %466 : tensor<1x3xf32>
    %468 = stablehlo.add %465, %467 : tensor<1x3xf32>
    %469 = stablehlo.divide %465, %468 : tensor<1x3xf32>
    %470 = stablehlo.dot_general %469, %arg87, contracting_dims = [1] x [1] : (tensor<1x3xf32>, tensor<8x3xf32>) -> tensor<1x8xf32>
    %471 = stablehlo.dot_general %439, %arg88, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %472 = stablehlo.dot_general %471, %arg89, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<8x2xf32>) -> tensor<1x8xf32>
    %473 = stablehlo.broadcast_in_dim %arg90, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %474 = stablehlo.add %472, %473 : tensor<1x8xf32>
    %475 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %476 = stablehlo.broadcast_in_dim %475, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %477 = stablehlo.negate %474 : tensor<1x8xf32>
    %478 = stablehlo.exponential %477 : tensor<1x8xf32>
    %479 = stablehlo.add %476, %478 : tensor<1x8xf32>
    %480 = stablehlo.divide %476, %479 : tensor<1x8xf32>
    %481 = stablehlo.reshape %480 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %482 = stablehlo.subtract %81, %449 : tensor<1x2x4xf32>
    %483 = stablehlo.multiply %482, %481 : tensor<1x2x4xf32>
    %484 = stablehlo.add %449, %483 : tensor<1x2x4xf32>
    %485 = stablehlo.dot_general %433, %arg80, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %486 = stablehlo.tanh %485 : tensor<1x2xf32>
    %487 = stablehlo.dot_general %486, %arg81, contracting_dims = [1] x [1] : (tensor<1x2xf32>, tensor<8x2xf32>) -> tensor<1x8xf32>
    %488 = stablehlo.broadcast_in_dim %arg82, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %489 = stablehlo.add %487, %488 : tensor<1x8xf32>
    %490 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %491 = stablehlo.broadcast_in_dim %490, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %492 = stablehlo.negate %489 : tensor<1x8xf32>
    %493 = stablehlo.exponential %492 : tensor<1x8xf32>
    %494 = stablehlo.add %491, %493 : tensor<1x8xf32>
    %495 = stablehlo.divide %491, %494 : tensor<1x8xf32>
    %496 = stablehlo.reshape %495 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %497 = stablehlo.constant dense<0xBF1B459E> : tensor<f32>
    %498 = stablehlo.broadcast_in_dim %497, dims = [] : (tensor<f32>) -> tensor<1x2x4xf32>
    %499 = stablehlo.multiply %498, %496 : tensor<1x2x4xf32>
    %500 = stablehlo.exponential %499 : tensor<1x2x4xf32>
    %501 = stablehlo.reshape %arg71 : (tensor<8xf32>) -> tensor<2x4xf32>
    %502 = stablehlo.broadcast_in_dim %501, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %503 = stablehlo.multiply %447, %502 : tensor<1x2x4xf32>
    %504 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %505 = stablehlo.multiply %503, %503 : tensor<1x2x4xf32>
    %506 = stablehlo.reduce(%505 init: %504) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %507 = stablehlo.sqrt %506 : tensor<1x2xf32>
    %508 = stablehlo.constant dense<0x33D6BF95> : tensor<f32>
    %509 = stablehlo.broadcast_in_dim %508, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %510 = stablehlo.maximum %507, %509 : tensor<1x2xf32>
    %511 = stablehlo.broadcast_in_dim %510, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %512 = stablehlo.divide %503, %511 : tensor<1x2x4xf32>
    %513 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %514 = stablehlo.broadcast_in_dim %513, dims = [] : (tensor<f32>) -> tensor<1x2x4xf32>
    %515 = stablehlo.reshape %arg72 : (tensor<8xf32>) -> tensor<2x4xf32>
    %516 = stablehlo.broadcast_in_dim %515, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %517 = stablehlo.subtract %462, %514 : tensor<1x2x4xf32>
    %518 = stablehlo.multiply %517, %516 : tensor<1x2x4xf32>
    %519 = stablehlo.add %514, %518 : tensor<1x2x4xf32>
    %520 = stablehlo.multiply %447, %519 : tensor<1x2x4xf32>
    %521 = stablehlo.negate %512 : tensor<1x2x4xf32>
    %522 = stablehlo.multiply %512, %462 : tensor<1x2x4xf32>
    %523 = stablehlo.reshape %521 : (tensor<1x2x4xf32>) -> tensor<1x2x4x1xf32>
    %524 = stablehlo.dot_general %12, %523, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) -> tensor<1x2x4x1xf32>
    %525 = stablehlo.reshape %524 : (tensor<1x2x4x1xf32>) -> tensor<1x2x4xf32>
    %526 = stablehlo.broadcast_in_dim %525, dims = [0, 1, 2] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %527 = stablehlo.broadcast_in_dim %522, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %528 = stablehlo.multiply %526, %527 : tensor<1x2x4x4xf32>
    %529 = stablehlo.broadcast_in_dim %484, dims = [0, 1, 2] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %530 = stablehlo.broadcast_in_dim %520, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %531 = stablehlo.multiply %529, %530 : tensor<1x2x4x4xf32>
    %532 = stablehlo.broadcast_in_dim %500, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %533 = stablehlo.multiply %12, %532 : tensor<1x2x4x4xf32>
    %534 = stablehlo.add %533, %531 : tensor<1x2x4x4xf32>
    %535 = stablehlo.add %534, %528 : tensor<1x2x4x4xf32>
    %536 = stablehlo.reshape %451 : (tensor<1x2x4xf32>) -> tensor<1x2x4x1xf32>
    %537 = stablehlo.dot_general %535, %536, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2] : (tensor<1x2x4x4xf32>, tensor<1x2x4x1xf32>) -> tensor<1x2x4x1xf32>
    %538 = stablehlo.reshape %537 : (tensor<1x2x4x1xf32>) -> tensor<1x2x4xf32>
    %539 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %540 = stablehlo.constant dense<0x3E800000> : tensor<f32>
    %541 = stablehlo.broadcast_in_dim %540, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %542 = stablehlo.reduce(%538 init: %539) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %543 = stablehlo.multiply %542, %541 : tensor<1x2xf32>
    %544 = stablehlo.broadcast_in_dim %543, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %545 = stablehlo.subtract %538, %544 : tensor<1x2x4xf32>
    %546 = stablehlo.multiply %545, %545 : tensor<1x2x4xf32>
    %547 = stablehlo.reduce(%546 init: %539) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %548 = stablehlo.multiply %547, %541 : tensor<1x2xf32>
    %549 = stablehlo.constant dense<0x3A27C5AC> : tensor<f32>
    %550 = stablehlo.broadcast_in_dim %549, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %551 = stablehlo.add %548, %550 : tensor<1x2xf32>
    %552 = stablehlo.sqrt %551 : tensor<1x2xf32>
    %553 = stablehlo.broadcast_in_dim %552, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %554 = stablehlo.divide %545, %553 : tensor<1x2x4xf32>
    %555 = stablehlo.reshape %arg78 : (tensor<8xf32>) -> tensor<2x4xf32>
    %556 = stablehlo.broadcast_in_dim %555, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %557 = stablehlo.reshape %arg79 : (tensor<8xf32>) -> tensor<2x4xf32>
    %558 = stablehlo.broadcast_in_dim %557, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %559 = stablehlo.multiply %554, %556 : tensor<1x2x4xf32>
    %560 = stablehlo.add %559, %558 : tensor<1x2x4xf32>
    %561 = stablehlo.broadcast_in_dim %arg73, dims = [1, 2] : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %562 = stablehlo.multiply %451, %447 : tensor<1x2x4xf32>
    %563 = stablehlo.multiply %562, %561 : tensor<1x2x4xf32>
    %564 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %565 = stablehlo.reduce(%563 init: %564) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %566 = stablehlo.broadcast_in_dim %565, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %567 = stablehlo.multiply %566, %484 : tensor<1x2x4xf32>
    %568 = stablehlo.add %560, %567 : tensor<1x2x4xf32>
    %569 = stablehlo.reshape %568 : (tensor<1x2x4xf32>) -> tensor<1x8xf32>
    %570 = stablehlo.multiply %569, %470 : tensor<1x8xf32>
    %571 = stablehlo.dot_general %570, %arg77, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %572 = stablehlo.add %411, %571 : tensor<1x8xf32>
    %573 = stablehlo.multiply %572, %572 : tensor<1x8xf32>
    %574 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %575 = stablehlo.reduce(%573 init: %574) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %576 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %577 = stablehlo.broadcast_in_dim %576, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %578 = stablehlo.divide %575, %577 : tensor<1xf32>
    %579 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %580 = stablehlo.broadcast_in_dim %579, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %581 = stablehlo.add %578, %580 : tensor<1xf32>
    %582 = stablehlo.rsqrt %581 : tensor<1xf32>
    %583 = stablehlo.broadcast_in_dim %582, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %584 = stablehlo.multiply %572, %583 : tensor<1x8xf32>
    %585 = stablehlo.reshape %arg64 : (tensor<8xf32>) -> tensor<8xf32>
    %586 = stablehlo.broadcast_in_dim %585, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %587 = stablehlo.multiply %584, %586 : tensor<1x8xf32>
    %588 = stablehlo.broadcast_in_dim %arg93, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %589 = stablehlo.subtract %14, %587 : tensor<1x8xf32>
    %590 = stablehlo.multiply %589, %588 : tensor<1x8xf32>
    %591 = stablehlo.add %587, %590 : tensor<1x8xf32>
    %592 = stablehlo.dot_general %591, %arg91, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<16x8xf32>) -> tensor<1x16xf32>
    %593 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %594 = stablehlo.broadcast_in_dim %593, dims = [] : (tensor<f32>) -> tensor<1x16xf32>
    %595 = stablehlo.maximum %592, %594 : tensor<1x16xf32>
    %596 = stablehlo.multiply %595, %595 : tensor<1x16xf32>
    %597 = stablehlo.dot_general %596, %arg92, contracting_dims = [1] x [1] : (tensor<1x16xf32>, tensor<8x16xf32>) -> tensor<1x8xf32>
    %598 = stablehlo.add %572, %597 : tensor<1x8xf32>
    %599 = stablehlo.reshape %598 : (tensor<1x8xf32>) -> tensor<8xf32>
    %600 = stablehlo.reshape %426 : (tensor<1x8xf32>) -> tensor<8xf32>
    %601 = stablehlo.reshape %587 : (tensor<1x8xf32>) -> tensor<8xf32>
    %602 = stablehlo.multiply %599, %599 : tensor<8xf32>
    %603 = stablehlo.reduce(%602 init: %15) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %604 = stablehlo.divide %603, %20 : tensor<f32>
    %605 = stablehlo.add %604, %19 : tensor<f32>
    %606 = stablehlo.rsqrt %605 : tensor<f32>
    %607 = stablehlo.broadcast_in_dim %606, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %608 = stablehlo.multiply %599, %607 : tensor<8xf32>
    %609 = stablehlo.multiply %608, %arg1 : tensor<8xf32>
    %610 = stablehlo.dot_general %609, %arg2, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<40x8xf32>) -> tensor<40xf32>
    %611 = stablehlo.constant dense<0> : tensor<i32>
    %612 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %613 = stablehlo.iota dim = 0 : tensor<40xi32>
    %614:2 = stablehlo.reduce(%610 init: %612), (%613 init: %611) across dimensions = [0] : (tensor<40xf32>, tensor<40xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %615 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %616 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %617 = stablehlo.or %615, %616 : tensor<i1>
      %618 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %619 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %620 = stablehlo.and %618, %619 : tensor<i1>
      %621 = stablehlo.or %617, %620 : tensor<i1>
      %622 = stablehlo.select %617, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %623 = stablehlo.select %621, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %622, %623 : tensor<f32>, tensor<i32>
    }
    %624 = stablehlo.constant dense<0> : tensor<i32>
    %625 = stablehlo.constant dense<0> : tensor<i32>
    %626 = stablehlo.reshape %153 : (tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %627 = stablehlo.dynamic_update_slice %3, %626, %624, %625, %625, %625 : (tensor<3x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x4x4xf32>
    %628 = stablehlo.reshape %218 : (tensor<8xf32>) -> tensor<1x8xf32>
    %629 = stablehlo.reshape %219 : (tensor<8xf32>) -> tensor<1x8xf32>
    %630 = stablehlo.dynamic_update_slice %4, %628, %624, %625 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %631 = stablehlo.dynamic_update_slice %5, %629, %624, %625 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %632 = stablehlo.constant dense<1> : tensor<i32>
    %633 = stablehlo.constant dense<0> : tensor<i32>
    %634 = stablehlo.reshape %344 : (tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %635 = stablehlo.dynamic_update_slice %627, %634, %632, %633, %633, %633 : (tensor<3x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x4x4xf32>
    %636 = stablehlo.reshape %409 : (tensor<8xf32>) -> tensor<1x8xf32>
    %637 = stablehlo.reshape %410 : (tensor<8xf32>) -> tensor<1x8xf32>
    %638 = stablehlo.dynamic_update_slice %630, %636, %632, %633 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %639 = stablehlo.dynamic_update_slice %631, %637, %632, %633 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %640 = stablehlo.constant dense<2> : tensor<i32>
    %641 = stablehlo.constant dense<0> : tensor<i32>
    %642 = stablehlo.reshape %535 : (tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %643 = stablehlo.dynamic_update_slice %635, %642, %640, %641, %641, %641 : (tensor<3x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x2x4x4xf32>
    %644 = stablehlo.reshape %600 : (tensor<8xf32>) -> tensor<1x8xf32>
    %645 = stablehlo.reshape %601 : (tensor<8xf32>) -> tensor<1x8xf32>
    %646 = stablehlo.dynamic_update_slice %638, %644, %640, %641 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    %647 = stablehlo.dynamic_update_slice %639, %645, %640, %641 : (tensor<3x8xf32>, tensor<1x8xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
    util.global.store %643, @wkv_s : tensor<3x2x4x4xf32>
    util.global.store %646, @shift_attn : tensor<3x8xf32>
    util.global.store %647, @shift_ffn : tensor<3x8xf32>
    return %614#1 : tensor<i32>
  }
  func.func public @state_import(%s0: tensor<3x2x4x4xf32>, %s1: tensor<3x8xf32>, %s2: tensor<3x8xf32>) {
    util.global.store %s0, @wkv_s : tensor<3x2x4x4xf32>
    util.global.store %s1, @shift_attn : tensor<3x8xf32>
    util.global.store %s2, @shift_ffn : tensor<3x8xf32>
    return
  }
  func.func public @scalar_inputs() {
    return
  }
}
