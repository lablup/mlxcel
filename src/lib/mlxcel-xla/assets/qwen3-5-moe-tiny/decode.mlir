module @decode_step {
  util.global private mutable @kcache : tensor<1x256x1x4xf32>
  util.global private mutable @vcache : tensor<1x256x1x4xf32>
  util.global private mutable @delta_s : tensor<1x2x4x4xf32>
  util.global private mutable @delta_conv : tensor<1x3x16xf32>
  func.func public @main(%arg0: tensor<10x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<10x8xf32> loc("params['lm_head']"), %arg3: tensor<8xf32> loc("params['layers'][0]['in_ln']"), %arg4: tensor<8xf32> loc("params['layers'][0]['post_ln']"), %arg5: tensor<4x8xf32> loc("params['layers'][0]['moe_router']"), %arg6: tensor<4x6x8xf32> loc("params['layers'][0]['moe_gate']"), %arg7: tensor<4x6x8xf32> loc("params['layers'][0]['moe_up']"), %arg8: tensor<4x8x6xf32> loc("params['layers'][0]['moe_down']"), %arg9: tensor<6x8xf32> loc("params['layers'][0]['moe_shared_gate']"), %arg10: tensor<6x8xf32> loc("params['layers'][0]['moe_shared_up']"), %arg11: tensor<8x6xf32> loc("params['layers'][0]['moe_shared_down']"), %arg12: tensor<1x8xf32> loc("params['layers'][0]['moe_shared_expert_gate']"), %arg13: tensor<16x8xf32> loc("params['layers'][0]['linear_attn.in_proj_qkv']"), %arg14: tensor<8x8xf32> loc("params['layers'][0]['linear_attn.in_proj_z']"), %arg15: tensor<2x8xf32> loc("params['layers'][0]['linear_attn.in_proj_b']"), %arg16: tensor<2x8xf32> loc("params['layers'][0]['linear_attn.in_proj_a']"), %arg17: tensor<16x1x4xf32> loc("params['layers'][0]['linear_attn.conv1d.weight']"), %arg18: tensor<2xf32> loc("params['layers'][0]['linear_attn.dt_bias']"), %arg19: tensor<2xf32> loc("params['layers'][0]['linear_attn.A_log']"), %arg20: tensor<4xf32> loc("params['layers'][0]['linear_attn.norm.weight']"), %arg21: tensor<8x8xf32> loc("params['layers'][0]['linear_attn.out_proj']"), %arg22: tensor<8xf32> loc("params['layers'][1]['in_ln']"), %arg23: tensor<8xf32> loc("params['layers'][1]['post_ln']"), %arg24: tensor<4x8xf32> loc("params['layers'][1]['wk']"), %arg25: tensor<8x8xf32> loc("params['layers'][1]['wo']"), %arg26: tensor<16x8xf32> loc("params['layers'][1]['wq']"), %arg27: tensor<4x8xf32> loc("params['layers'][1]['wv']"), %arg28: tensor<4xf32> loc("params['layers'][1]['q_norm']"), %arg29: tensor<4xf32> loc("params['layers'][1]['k_norm']"), %arg30: tensor<4x8xf32> loc("params['layers'][1]['moe_router']"), %arg31: tensor<4x6x8xf32> loc("params['layers'][1]['moe_gate']"), %arg32: tensor<4x6x8xf32> loc("params['layers'][1]['moe_up']"), %arg33: tensor<4x8x6xf32> loc("params['layers'][1]['moe_down']"), %arg34: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_gate']"), %arg35: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_up']"), %arg36: tensor<8x6xf32> loc("params['layers'][1]['moe_shared_down']"), %arg37: tensor<1x8xf32> loc("params['layers'][1]['moe_shared_expert_gate']"), %arg38: i32 loc("token"), %arg39: i32 loc("pos"), %arg40: i32 loc("cache_len")) -> tensor<i32> {
    %0 = tensor.from_elements %arg38 : tensor<i32>
    %1 = tensor.from_elements %arg39 : tensor<i32>
    %2 = tensor.from_elements %arg40 : tensor<i32>
    %3 = util.global.load @kcache : tensor<1x256x1x4xf32>
    %4 = util.global.load @vcache : tensor<1x256x1x4xf32>
    %5 = util.global.load @delta_s : tensor<1x2x4x4xf32>
    %6 = util.global.load @delta_conv : tensor<1x3x16xf32>
    %7 = stablehlo.slice %5 [0:1, 0:2, 0:4, 0:4] : (tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %8 = stablehlo.slice %6 [0:1, 0:3, 0:16] : (tensor<1x3x16xf32>) -> tensor<1x3x16xf32>
    %9 = stablehlo.constant dense<"0x0000803F0000803F40510A3F40510A3F3311D5BE3311D5BE26707DBF26707DBF305527BF305527BF2C3C913E2C3C913EB8CD753FB8CD753FBDFF403FBDFF403FF6FD14BEF6FD14BED53F69BFD53F69BF64CD56BF64CD56BF7205913B7205913BD006583FD006583F6F4E683F6F4E683FD7040C3ED7040C3EE87A42BFE87A42BF2C2975BF2C2975BF36E28CBE36E28CBE840A293F840A293FBF1B7D3FBF1B7D3F22F0D03E22F0D03EFC370CBFFC370CBF6FFD7FBF6FFD7FBFBF6708BFBF6708BFFE2DD93EFE2DD93E78BF7D3F78BF7D3F819C253F819C253F389395BE389395BE576D76BF576D76BFB3803FBFB3803FBF18F41D3E18F41D3E8E2C6A3F8E2C6A3FAA8F553FAA8F553FB78659BCB78659BCE73B59BFE73B59BF5F5867BF5F5867BFEA0803BEEA0803BE2DF2433F2DF2433FB57F743FB57F743F6C85883E6C85883E74BC2ABF74BC2ABF44C27CBF44C27CBFE0CACCBEE0CACCBEE81B0E3FE81B0E3FBBF57F3FBBF57F3F807B063F807B063F6D46DDBE6D46DDBEB3097EBFB3097EBF80E023BF80E023BF44E7993E44E7993E0308773F0308773FD1FD3D3FD1FD3D3F0EE726BE0EE726BE95146BBF95146BBFA64D54BFA64D54BF2C43B53C2C43B53CA26C5A3FA26C5A3FAC5D663FAC5D663FB714F43DB714F43D836545BF836545BF56D173BF56D173BFE62584BEE62584BEF76A2C3FF76A2C3FB8637C3FB8637C3F83A1C83E83A1C83EFAFC0FBFFAFC0FBFE5E87FBFE5E87FBF908C04BF908C04BF6D5AE13E6D5AE13ED54E7E3FD54E7E3F3521223F3521223F3A389EBE3A389EBEBC9D77BFBC9D77BF20773CBF20773CBFACD62F3EACD62F3EE4F76B3FE4F76B3F6107533F6107533F5ABFFDBC5ABFFDBCFC985BBFFC985BBF5A5E65BF5A5E65BFB512E2BDB512E2BDE4D4463FE4D4463F141E733F141E733F72877F3E72877F3E05162EBF05162EBF1C007CBF1C007CBF1F74C4BE1F74C4BE28DB113F28DB113FEDD67F3FEDD67F3FF69A023FF69A023FE869E5BEE869E5BEDE8E7EBFDE8E7EBFAA5E20BFAA5E20BF0486A23E0486A23E7D2E783F7D2E783FA8EC3A3FA8EC3A3FC2C238BEC2C238BE78D66CBF78D66CBFE0BC51BFE0BC51BF381B233D381B233DEEC05C3FEEC05C3F6E5A643F6E5A643F2A0CD03D2A0CD03D494048BF494048BFF16572BFF16572BFF8BD76BEF8BD76BE95BD2F3F95BD2F3F71977B3F71977B3FCB42C03ECB42C03E6AB613BF6AB613BFD4BF7FBFD4BF7FBFBFA600BFBFA600BFC874E93EC874E93ECBC97E3FCBC97E3FE7981E3FE7981E3F8BD0A6BE8BD0A6BE44BA78BF44BA78BF6F5E39BF6F5E39BF25AB413E25AB413E4CB06D3F4CB06D3F2A6E503F2A6E503F7E5347BD7E5347BD73E45DBF73E45DBFEE5163BFEE5163BF7301BEBD7301BEBDA9A7493FA9A7493FF2A8713FF2A8713F8BEF6D3E8BEF6D3E9F6131BF9F6131BFBB297BBFBB297BBF9C0DBCBE9C0DBCBEB68E153FB68E153F99A37F3F99A37F3FE45FFD3EE45FFD3EFA7AEDBEFA7AEDBE9DFF7EBF9DFF7EBFF6CF1CBFF6CF1CBFBA17AB3EBA17AB3E0E41793F0E41793F7FCC373F7FCC373FA48F4ABEA48F4ABE5B856EBF5B856EBF461B4FBF461B4FBFC5876B3DC5876B3D84035F3F84035F3FDF44623FDF44623FEDF2AB3DEDF2AB3DFD0A4BBFFD0A4BBF1AE770BF1AE770BF591C65BE591C65BE1A02333F1A02333FFCB67A3FFCB67A3FA7D4B73EA7D4B73E016417BF016417BF3E827FBF3E827FBF366DF9BE366DF9BE697CF13E697CF13E51307F3F51307F3FE0031B3FE0031B3F7A5BAFBE7A5BAFBED8C279BFD8C279BFDF3636BFDF3636BF1470533E1470533EA2556F3FA2556F3F3BC44D3F3BC44D3FA9DB87BDA9DB87BD1C1E60BF1C1E60BF463361BF463361BFF3E099BDF3E099BD3F6A4C3F3F6A4C3F6D20703F6D20703F8E445C3E8E445C3EFE9E34BFFE9E34BF353F7ABF353F7ABF0298B3BE0298B3BE4336193F4336193FC35B7F3FC35B7F3F8875F53E8875F53EFF78F5BEFF78F5BEE75B7FBFE75B7FBFAE3419BFAE3419BFB69BB33EB69BB33E9F3F7A3F9F3F7A3F979D343F979D343F464C5CBE464C5CBE1C2170BF1C2170BF0F694CBF0F694CBFB6F0993DB6F0993D3634613F3634613F281D603F281D603FE4CB873DE4CB873D67C54DBF67C54DBFEF546FBFEF546FBF586853BE586853BE4238363F4238363F69C2793F69C2793FC357AF3EC357AF3E72051BBF72051BBF29307FBF29307FBFED78F1BEED78F1BEAA70F93EAA70F93E5D827F3F5D827F3F6962173F6962173F57D8B7BE57D8B7BE62B77ABF62B77ABFB00033BFB00033BF0D24653E0D24653EC5E7703FC5E7703FC9094B3FC9094B3FAC02ACBDAC02ACBDCB4562BFCB4562BF8C025FBF8C025FBF36686BBD36686BBD6F1C4F3F6F1C4F3FA4846E3FA4846E3FE5874A3EE5874A3EDFCD37BFDFCD37BF9A4079BF9A4079BF0014ABBE0014ABBE86D11C3F86D11C3F70FF7E3F70FF7E3F7A77ED3E7A77ED3E5363FDBE5363FDBEB4A37FBFB4A37FBF1B8D15BF1B8D15BF4911BC3E4911BC3E1D2A7B3F1D2A7B3F3260313F3260313F3BF76DBE3BF76DBE99A971BF99A971BF71A649BF71A649BF3011BE3D3011BE3DD752633FD752633F76E35D3F76E35D3FEC33473DEC33473D506F50BF506F50BF90AF6DBF90AF6DBF62A341BE62A341BECC5F393FCC5F393FCCB9783FCCB9783FCFCCA63ECFCCA63E749A1EBF749A1EBF9AC97EBF9AC97EBF4471E9BE4471E9BE74A8003F74A8003FEABF7F3FEABF7F3FCDB4133FCDB4133F7546C0BE7546C0BECF977BBFCF977BBF25BC2FBF25BC2FBFA3C5763EA3C5763E9466723F9466723F0E3F483F0E3F483FE31BD0BDE31BD0BD535B64BF535B64BFEEBF5CBFEEBF5CBF"> : tensor<256x2xf32>
    %10 = stablehlo.constant dense<"0x0000000000000000A46A573FA46A573FB7C7683FB7C7683FC381103EC381103ECFBD41BFCFBD41BF107C75BF107C75BF8C0F8FBE8C0F8FBE4630283F4630283F95467D3F95467D3F3201D33E3201D33EF8440BBFF8440BBF5CFF7FBF5CFF7FBFD85C09BFD85C09BF2220D73E2220D73E72987D3F72987D3F4479263F4479263F106893BE106893BE251E76BF251E76BFB34040BFB34040BF6979193E6979193EC8B6693FC8B6693F102F563F102F563F150511BC150511BCE7A158BFE7A158BFFCD367BFFCD367BF388707BE388707BE0837433F0837433F0ED5743F0ED5743F2AB48A3E2AB48A3EE9E329BFE9E329BFA4EF7CBFA4EF7CBF06DECEBE06DECEBE4D2A0D3F4D2A0D3F39FA7F3F39FA7F3FF771073FF771073FC23ADBBEC23ADBBE38E57DBF38E57DBFEABE24BFEABE24BF9FBD973E9FBD973E4BBB763F4BBB763FBCBF3E3FBCBF3E3FFB6D22BEFB6D22BE28A16ABF28A16ABF31EF54BF31EF54BFA103913CA103913CD0D4593FD0D4593F9ADB663F9ADB663FE813FD3DE813FD3D56AC44BF56AC44BF222974BF222974BFFF5586BEFF5586BE24942B3F24942B3FA0937C3FA0937C3FB4B6CA3EB4B6CA3ECD0C0FBFCD0C0FBFF4EF7FBFF4EF7FBF5E8405BF5E8405BFFD50DF3EFD50DF3EE72C7E3FE72C7E3F4301233F4301233F23109CBE23109CBE7F5377BF7F5377BFF23A3DBFF23A3DBF4B5F2B3E4B5F2B3ED4866B3FD4866B3F0BAB533F0BAB533FCE81D9BCCE81D9BC5B035BBF5B035BBF97DE65BF97DE65BF4D14EBBD4D14EBBDB31D463FB31D463F5178733F5178733F23F5813E23F5813EED402DBFED402DBF8C327CBF8C327CBF518BC6BE518BC6BE6EEC103F6EEC103F8EE07F3F8EE07F3F1894033F1894033FBC62E3BEBC62E3BE7D6F7EBF7D6F7EBF574021BF574021BF865FA03E865FA03EBCE6773FBCE6773F5CB23B3F5CB23B3F2B4D34BE2B4D34BEC6676CBFC6676CBFA76252BFA76252BFD0FD103DD0FD103D822D5C3F822D5C3FF7DC643FF7DC643FFB0FD93DFB0FD93D178B47BF178B47BF9EC272BF9EC272BF56237BBE56237BBE3DEA2E3F3DEA2E3F68CC7B3F68CC7B3FF25BC23EF25BC23E28C912BF28C912BF05CC7FBF05CC7FBF2EA101BF2EA101BFED6FE73EED6FE73EF8AC7E3FF8AC7E3F2F7C1F3F2F7C1F3FB1ABA4BEB1ABA4BE007578BF007578BF03263ABF03263ABF6D373D3E6D373D3EFA436D3FFA436D3F0B16513F0B16513FCF3735BDCF3735BD3E535DBF3E535DBFC0D663BFC0D663BF4F07C7BD4F07C7BD7AF4483F7AF4483F0D08723F0D08723F5D57723E5D57723E0B9030BF0B9030BF38617BBF38617BBFAE28BEBEAE28BEBEEFA2143FEFA2143F5BB27F3F5BB27F3F5557FF3E5557FF3E7878EBBE7878EBBE58E57EBF58E57EBFD4B41DBFD4B41DBF8FF4A83E8FF4A83E49FE783F49FE783FED95383FED95383FE41D46BEE41D46BE6C1B6EBF6C1B6EBF3DC54FBF3DC54FBF2D6E593D2D6E593D8A745E3F8A745E3FF8CB623FF8CB623FA4FAB43DA4FAB43DD5594ABFD5594ABFA14871BFA14871BF888669BE888669BE4F32323F4F32323FFCF07A3FFCF07A3F99F1B93E99F1B93EBC7916BFBC7916BF90937FBF90937FBF2F67FBBE2F67FBBE4B7CEF3E4B7CEF3E9B187F3F9B187F3F4FEA1B3F4FEA1B3F093AADBE093AADBE938279BF938279BF240237BF240237BF61004F3E61004F3E18EE6E3F18EE6E3F45704E3F45704E3F2EA07DBD2EA07DBD60915FBF60915FBFA3BC61BFA3BC61BF59EAA2BD59EAA2BD21BB4B3F21BB4B3F5D84703F5D84703F04B1603E04B1603EFFD033BFFFD033BFB97B7ABFB97B7ABFC9B6B5BEC9B6B5BE844D183F844D183FA46F7F3FA46F7F3FFE71F73EFE71F73E507BF3BE507BF3BEC0467FBFC0467FBFAA1C1ABFAA1C1ABF0A7CB13E0A7CB13EDC017A3FDC017A3FAF6A353FAF6A353FB7DE57BEB7DE57BEF9BB6FBFF9BB6FBF28174DBF28174DBF8CE6903D8CE6903DB9A9603FB9A9603FC7A8603FC7A8603FC9D6903DC9D6903D57184DBF57184DBF47BB6FBF47BB6FBFFED657BEFED657BE146C353F146C353F6F017A3F6F017A3F5578B13E5578B13E3E1E1ABF3E1E1ABF9A467FBF9A467FBFD777F3BED777F3BE7375F73E7375F73EC66F7F3FC66F7F3FED4B183FED4B183F7BBAB5BE7BBAB5BE217C7ABF217C7ABF97CF33BF97CF33BFB9B8603EB9B8603E0B85703F0B85703FEFB94B3FEFB94B3F1AFAA2BD1AFAA2BD92BD61BF92BD61BF69905FBF69905FBFA2807DBDA2807DBD70714E3F70714E3F62ED6E3F62ED6E3FA4F84E3EA4F84E3E860337BF860337BF228279BF228279BF5136ADBE5136ADBEE0EB1B3FE0EB1B3F70187F3F70187F3FCD78EF3ECD78EF3EA06AFBBEA06AFBBEAD937FBFAD937FBF237816BF237816BF47F5B93E47F5B93E61F17A3F61F17A3FE430323FE430323F3A8E69BE3A8E69BE4A4971BF4A4971BF9F584ABF9F584ABF620AB53D620AB53DE3CC623FE3CC623F90735E3F90735E3F9D4E593D9D4E593D65C64FBF65C64FBFB31A6EBFB31A6EBF231646BE231646BE4C97383F4C97383FD3FD783FD3FD783FD4F0A83ED4F0A83E62B61DBF62B61DBF29E57EBF29E57EBFF674EBBEF674EBBEC15AFF3EC15AFF3E73B27F3F73B27F3F53A1143F53A1143F592CBEBE592CBEBE97617BBF97617BBF9D8E30BF9D8E30BF0B5F723E0B5F723EB208723FB208723F40F3483F40F3483F0917C7BD0917C7BDA7D763BFA7D763BF40525DBF40525DBF3C1835BD3C1835BD2F17513F2F17513F3C436D3F3C436D3FA92F3D3EA92F3D3E5E273ABF5E273ABF867478BF867478BFF3A7A4BEF3A7A4BEBA7D1F3FBA7D1F3FC5AC7E3FC5AC7E3F666CE73E666CE73EE2A201BFE2A201BF"> : tensor<256x2xf32>
    %11 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %12 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %13 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %14 = stablehlo.constant dense<0xF149F2CA> : tensor<f32>
    %15 = stablehlo.constant dense<0x358637BD> : tensor<f32>
    %16 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %17 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %18 = stablehlo.constant dense<0> : tensor<i32>
    %19 = stablehlo.constant dense<0> : tensor<i32>
    %20 = stablehlo.constant dense<1> : tensor<i32>
    %21 = stablehlo.dynamic_slice %arg0, %0, %18, sizes = [1, 8] : (tensor<10x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %22 = stablehlo.reshape %21 : (tensor<1x8xf32>) -> tensor<8xf32>
    %23 = stablehlo.dynamic_slice %9, %1, %18, sizes = [1, 2] : (tensor<256x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
    %24 = stablehlo.reshape %23 : (tensor<1x2xf32>) -> tensor<2xf32>
    %25 = stablehlo.dynamic_slice %10, %1, %18, sizes = [1, 2] : (tensor<256x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
    %26 = stablehlo.reshape %25 : (tensor<1x2xf32>) -> tensor<2xf32>
    %27 = stablehlo.iota dim = 0 : tensor<256xi32>
    %28 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %29 = stablehlo.compare LE, %27, %28, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %30 = stablehlo.broadcast_in_dim %11, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %31 = stablehlo.broadcast_in_dim %14, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %32 = stablehlo.select %29, %30, %31 : tensor<256xi1>, tensor<256xf32>
    %33 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %34 = stablehlo.add %arg3, %33 : tensor<8xf32>
    %35 = stablehlo.multiply %22, %22 : tensor<8xf32>
    %36 = stablehlo.reduce(%35 init: %11) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %37 = stablehlo.divide %36, %16 : tensor<f32>
    %38 = stablehlo.add %37, %15 : tensor<f32>
    %39 = stablehlo.rsqrt %38 : tensor<f32>
    %40 = stablehlo.broadcast_in_dim %39, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %41 = stablehlo.multiply %22, %40 : tensor<8xf32>
    %42 = stablehlo.multiply %41, %34 : tensor<8xf32>
    %43 = stablehlo.reshape %42 : (tensor<8xf32>) -> tensor<1x8xf32>
    %44 = stablehlo.dot_general %43, %arg13, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<16x8xf32>) -> tensor<1x16xf32>
    %45 = stablehlo.dot_general %43, %arg14, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %46 = stablehlo.dot_general %43, %arg15, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %47 = stablehlo.dot_general %43, %arg16, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<2x8xf32>) -> tensor<1x2xf32>
    %48 = stablehlo.slice %44 [0:1, 0:4] : (tensor<1x16xf32>) -> tensor<1x4xf32>
    %49 = stablehlo.slice %44 [0:1, 4:8] : (tensor<1x16xf32>) -> tensor<1x4xf32>
    %50 = stablehlo.slice %44 [0:1, 8:16] : (tensor<1x16xf32>) -> tensor<1x8xf32>
    %51 = stablehlo.concatenate %48, %49, dim = 1 : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x8xf32>
    %52 = stablehlo.concatenate %51, %50, dim = 1 : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x16xf32>
    %53 = stablehlo.reshape %52 : (tensor<1x16xf32>) -> tensor<1x1x16xf32>
    %54 = stablehlo.concatenate %8, %53, dim = 1 : (tensor<1x3x16xf32>, tensor<1x1x16xf32>) -> tensor<1x4x16xf32>
    %55 = stablehlo.reshape %arg17 : (tensor<16x1x4xf32>) -> tensor<16x4xf32>
    %56 = stablehlo.transpose %55, dims = [1, 0] : (tensor<16x4xf32>) -> tensor<4x16xf32>
    %57 = stablehlo.broadcast_in_dim %56, dims = [1, 2] : (tensor<4x16xf32>) -> tensor<1x4x16xf32>
    %58 = stablehlo.multiply %54, %57 : tensor<1x4x16xf32>
    %59 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %60 = stablehlo.reduce(%58 init: %59) applies stablehlo.add across dimensions = [1] : (tensor<1x4x16xf32>, tensor<f32>) -> tensor<1x16xf32>
    %61 = stablehlo.slice %54 [0:1, 1:4, 0:16] : (tensor<1x4x16xf32>) -> tensor<1x3x16xf32>
    %62 = stablehlo.negate %60 : tensor<1x16xf32>
    %63 = stablehlo.exponential %62 : tensor<1x16xf32>
    %64 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %65 = stablehlo.broadcast_in_dim %64, dims = [] : (tensor<f32>) -> tensor<1x16xf32>
    %66 = stablehlo.add %65, %63 : tensor<1x16xf32>
    %67 = stablehlo.divide %65, %66 : tensor<1x16xf32>
    %68 = stablehlo.multiply %60, %67 : tensor<1x16xf32>
    %69 = stablehlo.slice %68 [0:1, 0:4] : (tensor<1x16xf32>) -> tensor<1x4xf32>
    %70 = stablehlo.slice %68 [0:1, 4:8] : (tensor<1x16xf32>) -> tensor<1x4xf32>
    %71 = stablehlo.slice %68 [0:1, 8:16] : (tensor<1x16xf32>) -> tensor<1x8xf32>
    %72 = stablehlo.reshape %69 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %73 = stablehlo.reshape %70 : (tensor<1x4xf32>) -> tensor<1x1x4xf32>
    %74 = stablehlo.reshape %71 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %75 = stablehlo.broadcast_in_dim %72, dims = [0, 1, 3] : (tensor<1x1x4xf32>) -> tensor<1x1x2x4xf32>
    %76 = stablehlo.reshape %75 : (tensor<1x1x2x4xf32>) -> tensor<1x2x4xf32>
    %77 = stablehlo.broadcast_in_dim %73, dims = [0, 1, 3] : (tensor<1x1x4xf32>) -> tensor<1x1x2x4xf32>
    %78 = stablehlo.reshape %77 : (tensor<1x1x2x4xf32>) -> tensor<1x2x4xf32>
    %79 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %80 = stablehlo.add %47, %79 : tensor<1x2xf32>
    %81 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %82 = stablehlo.broadcast_in_dim %81, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %83 = stablehlo.maximum %80, %82 : tensor<1x2xf32>
    %84 = stablehlo.abs %80 : tensor<1x2xf32>
    %85 = stablehlo.negate %84 : tensor<1x2xf32>
    %86 = stablehlo.exponential %85 : tensor<1x2xf32>
    %87 = stablehlo.log_plus_one %86 : tensor<1x2xf32>
    %88 = stablehlo.add %83, %87 : tensor<1x2xf32>
    %89 = stablehlo.exponential %arg19 : tensor<2xf32>
    %90 = stablehlo.broadcast_in_dim %89, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %91 = stablehlo.multiply %90, %88 : tensor<1x2xf32>
    %92 = stablehlo.negate %91 : tensor<1x2xf32>
    %93 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %94 = stablehlo.negate %46 : tensor<1x2xf32>
    %95 = stablehlo.exponential %94 : tensor<1x2xf32>
    %96 = stablehlo.add %93, %95 : tensor<1x2xf32>
    %97 = stablehlo.divide %93, %96 : tensor<1x2xf32>
    %98 = stablehlo.multiply %76, %76 : tensor<1x2x4xf32>
    %99 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %100 = stablehlo.reduce(%98 init: %99) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %101 = stablehlo.constant dense<0x358637BD> : tensor<f32>
    %102 = stablehlo.broadcast_in_dim %101, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %103 = stablehlo.add %100, %102 : tensor<1x2xf32>
    %104 = stablehlo.rsqrt %103 : tensor<1x2xf32>
    %105 = stablehlo.broadcast_in_dim %104, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %106 = stablehlo.multiply %76, %105 : tensor<1x2x4xf32>
    %107 = stablehlo.multiply %78, %78 : tensor<1x2x4xf32>
    %108 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %109 = stablehlo.reduce(%107 init: %108) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %110 = stablehlo.constant dense<0x358637BD> : tensor<f32>
    %111 = stablehlo.broadcast_in_dim %110, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %112 = stablehlo.add %109, %111 : tensor<1x2xf32>
    %113 = stablehlo.rsqrt %112 : tensor<1x2xf32>
    %114 = stablehlo.broadcast_in_dim %113, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %115 = stablehlo.multiply %78, %114 : tensor<1x2x4xf32>
    %116 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %117 = stablehlo.broadcast_in_dim %116, dims = [] : (tensor<f32>) -> tensor<1x2x4xf32>
    %118 = stablehlo.multiply %106, %117 : tensor<1x2x4xf32>
    %119 = stablehlo.exponential %92 : tensor<1x2xf32>
    %120 = stablehlo.broadcast_in_dim %119, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4x4xf32>
    %121 = stablehlo.multiply %7, %120 : tensor<1x2x4x4xf32>
    %122 = stablehlo.dot_general %121, %115, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2] : (tensor<1x2x4x4xf32>, tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
    %123 = stablehlo.broadcast_in_dim %97, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %124 = stablehlo.subtract %74, %122 : tensor<1x2x4xf32>
    %125 = stablehlo.multiply %124, %123 : tensor<1x2x4xf32>
    %126 = stablehlo.broadcast_in_dim %115, dims = [0, 1, 2] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %127 = stablehlo.broadcast_in_dim %125, dims = [0, 1, 3] : (tensor<1x2x4xf32>) -> tensor<1x2x4x4xf32>
    %128 = stablehlo.multiply %126, %127 : tensor<1x2x4x4xf32>
    %129 = stablehlo.add %121, %128 : tensor<1x2x4x4xf32>
    %130 = stablehlo.dot_general %129, %118, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2] : (tensor<1x2x4x4xf32>, tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
    %131 = stablehlo.reshape %45 : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
    %132 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %133 = stablehlo.multiply %130, %130 : tensor<1x2x4xf32>
    %134 = stablehlo.reduce(%133 init: %11) applies stablehlo.add across dimensions = [2] : (tensor<1x2x4xf32>, tensor<f32>) -> tensor<1x2xf32>
    %135 = stablehlo.broadcast_in_dim %132, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %136 = stablehlo.divide %134, %135 : tensor<1x2xf32>
    %137 = stablehlo.broadcast_in_dim %15, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %138 = stablehlo.add %136, %137 : tensor<1x2xf32>
    %139 = stablehlo.rsqrt %138 : tensor<1x2xf32>
    %140 = stablehlo.broadcast_in_dim %139, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<1x2x4xf32>
    %141 = stablehlo.multiply %130, %140 : tensor<1x2x4xf32>
    %142 = stablehlo.broadcast_in_dim %arg20, dims = [2] : (tensor<4xf32>) -> tensor<1x2x4xf32>
    %143 = stablehlo.multiply %141, %142 : tensor<1x2x4xf32>
    %144 = stablehlo.negate %131 : tensor<1x2x4xf32>
    %145 = stablehlo.exponential %144 : tensor<1x2x4xf32>
    %146 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %147 = stablehlo.broadcast_in_dim %146, dims = [] : (tensor<f32>) -> tensor<1x2x4xf32>
    %148 = stablehlo.add %147, %145 : tensor<1x2x4xf32>
    %149 = stablehlo.divide %147, %148 : tensor<1x2x4xf32>
    %150 = stablehlo.multiply %131, %149 : tensor<1x2x4xf32>
    %151 = stablehlo.multiply %143, %150 : tensor<1x2x4xf32>
    %152 = stablehlo.reshape %151 : (tensor<1x2x4xf32>) -> tensor<1x8xf32>
    %153 = stablehlo.dot_general %152, %arg21, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %154 = stablehlo.reshape %153 : (tensor<1x8xf32>) -> tensor<8xf32>
    %155 = stablehlo.add %22, %154 : tensor<8xf32>
    %156 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %157 = stablehlo.add %arg4, %156 : tensor<8xf32>
    %158 = stablehlo.multiply %155, %155 : tensor<8xf32>
    %159 = stablehlo.reduce(%158 init: %11) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %160 = stablehlo.divide %159, %16 : tensor<f32>
    %161 = stablehlo.add %160, %15 : tensor<f32>
    %162 = stablehlo.rsqrt %161 : tensor<f32>
    %163 = stablehlo.broadcast_in_dim %162, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %164 = stablehlo.multiply %155, %163 : tensor<8xf32>
    %165 = stablehlo.multiply %164, %157 : tensor<8xf32>
    %166 = stablehlo.reshape %165 : (tensor<8xf32>) -> tensor<1x8xf32>
    %167 = stablehlo.dot_general %166, %arg5, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<4x8xf32>) -> tensor<1x4xf32>
    %168 = stablehlo.reduce(%167 init: %13) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %169 = stablehlo.broadcast_in_dim %168, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %170 = stablehlo.subtract %167, %169 : tensor<1x4xf32>
    %171 = stablehlo.exponential %170 : tensor<1x4xf32>
    %172 = stablehlo.reduce(%171 init: %11) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %173 = stablehlo.broadcast_in_dim %172, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %174 = stablehlo.divide %171, %173 : tensor<1x4xf32>
    %175 = stablehlo.iota dim = 0 : tensor<4xi32>
    %176 = stablehlo.broadcast_in_dim %175, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %177 = stablehlo.broadcast_in_dim %11, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %178 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %179 = stablehlo.constant dense<0> : tensor<i32>
    %180 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %181 = stablehlo.iota dim = 1 : tensor<1x4xi32>
    %182:2 = stablehlo.reduce(%174 init: %180), (%181 init: %179) across dimensions = [1] : (tensor<1x4xf32>, tensor<1x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<1xf32>, tensor<1xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %183 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %184 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %185 = stablehlo.or %183, %184 : tensor<i1>
      %186 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %187 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %188 = stablehlo.and %186, %187 : tensor<i1>
      %189 = stablehlo.or %185, %188 : tensor<i1>
      %190 = stablehlo.select %185, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %191 = stablehlo.select %189, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %190, %191 : tensor<f32>, tensor<i32>
    }
    %192 = stablehlo.broadcast_in_dim %182#1, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %193 = stablehlo.compare EQ, %176, %192, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %194 = stablehlo.select %193, %174, %177 : tensor<1x4xi1>, tensor<1x4xf32>
    %195 = stablehlo.reduce(%194 init: %11) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %196 = stablehlo.select %193, %178, %174 : tensor<1x4xi1>, tensor<1x4xf32>
    %197 = stablehlo.constant dense<0> : tensor<i32>
    %198 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %199 = stablehlo.iota dim = 1 : tensor<1x4xi32>
    %200:2 = stablehlo.reduce(%196 init: %198), (%199 init: %197) across dimensions = [1] : (tensor<1x4xf32>, tensor<1x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<1xf32>, tensor<1xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %201 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %202 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %203 = stablehlo.or %201, %202 : tensor<i1>
      %204 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %205 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %206 = stablehlo.and %204, %205 : tensor<i1>
      %207 = stablehlo.or %203, %206 : tensor<i1>
      %208 = stablehlo.select %203, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %209 = stablehlo.select %207, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %208, %209 : tensor<f32>, tensor<i32>
    }
    %210 = stablehlo.broadcast_in_dim %200#1, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %211 = stablehlo.compare EQ, %176, %210, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %212 = stablehlo.select %211, %196, %177 : tensor<1x4xi1>, tensor<1x4xf32>
    %213 = stablehlo.reduce(%212 init: %11) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %214 = stablehlo.select %211, %178, %196 : tensor<1x4xi1>, tensor<1x4xf32>
    %215 = stablehlo.add %195, %213 : tensor<1xf32>
    %216 = stablehlo.divide %195, %215 : tensor<1xf32>
    %217 = stablehlo.divide %213, %215 : tensor<1xf32>
    %218 = stablehlo.broadcast_in_dim %11, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %219 = stablehlo.broadcast_in_dim %216, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %220 = stablehlo.select %193, %219, %177 : tensor<1x4xi1>, tensor<1x4xf32>
    %221 = stablehlo.add %218, %220 : tensor<1x4xf32>
    %222 = stablehlo.broadcast_in_dim %217, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %223 = stablehlo.select %211, %222, %177 : tensor<1x4xi1>, tensor<1x4xf32>
    %224 = stablehlo.add %221, %223 : tensor<1x4xf32>
    %225 = stablehlo.broadcast_in_dim %166, dims = [1, 2] : (tensor<1x8xf32>) -> tensor<4x1x8xf32>
    %226 = stablehlo.dot_general %225, %arg6, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x1x8xf32>, tensor<4x6x8xf32>) -> tensor<4x1x6xf32>
    %227 = stablehlo.dot_general %225, %arg7, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x1x8xf32>, tensor<4x6x8xf32>) -> tensor<4x1x6xf32>
    %228 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<4x1x6xf32>
    %229 = stablehlo.negate %226 : tensor<4x1x6xf32>
    %230 = stablehlo.exponential %229 : tensor<4x1x6xf32>
    %231 = stablehlo.add %228, %230 : tensor<4x1x6xf32>
    %232 = stablehlo.divide %228, %231 : tensor<4x1x6xf32>
    %233 = stablehlo.multiply %226, %232 : tensor<4x1x6xf32>
    %234 = stablehlo.multiply %233, %227 : tensor<4x1x6xf32>
    %235 = stablehlo.dot_general %234, %arg8, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x1x6xf32>, tensor<4x8x6xf32>) -> tensor<4x1x8xf32>
    %236 = stablehlo.dot_general %224, %235, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<1x4xf32>, tensor<4x1x8xf32>) -> tensor<1x8xf32>
    %237 = stablehlo.dot_general %166, %arg9, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<6x8xf32>) -> tensor<1x6xf32>
    %238 = stablehlo.dot_general %166, %arg10, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<6x8xf32>) -> tensor<1x6xf32>
    %239 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<1x6xf32>
    %240 = stablehlo.negate %237 : tensor<1x6xf32>
    %241 = stablehlo.exponential %240 : tensor<1x6xf32>
    %242 = stablehlo.add %239, %241 : tensor<1x6xf32>
    %243 = stablehlo.divide %239, %242 : tensor<1x6xf32>
    %244 = stablehlo.multiply %237, %243 : tensor<1x6xf32>
    %245 = stablehlo.multiply %244, %238 : tensor<1x6xf32>
    %246 = stablehlo.dot_general %245, %arg11, contracting_dims = [1] x [1] : (tensor<1x6xf32>, tensor<8x6xf32>) -> tensor<1x8xf32>
    %247 = stablehlo.dot_general %166, %arg12, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x1xf32>
    %248 = stablehlo.reshape %247 : (tensor<1x1xf32>) -> tensor<1xf32>
    %249 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %250 = stablehlo.negate %248 : tensor<1xf32>
    %251 = stablehlo.exponential %250 : tensor<1xf32>
    %252 = stablehlo.add %249, %251 : tensor<1xf32>
    %253 = stablehlo.divide %249, %252 : tensor<1xf32>
    %254 = stablehlo.broadcast_in_dim %253, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %255 = stablehlo.multiply %246, %254 : tensor<1x8xf32>
    %256 = stablehlo.add %236, %255 : tensor<1x8xf32>
    %257 = stablehlo.reshape %256 : (tensor<1x8xf32>) -> tensor<8xf32>
    %258 = stablehlo.add %155, %257 : tensor<8xf32>
    %259 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %260 = stablehlo.add %arg22, %259 : tensor<8xf32>
    %261 = stablehlo.multiply %258, %258 : tensor<8xf32>
    %262 = stablehlo.reduce(%261 init: %11) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %263 = stablehlo.divide %262, %16 : tensor<f32>
    %264 = stablehlo.add %263, %15 : tensor<f32>
    %265 = stablehlo.rsqrt %264 : tensor<f32>
    %266 = stablehlo.broadcast_in_dim %265, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %267 = stablehlo.multiply %258, %266 : tensor<8xf32>
    %268 = stablehlo.multiply %267, %260 : tensor<8xf32>
    %269 = stablehlo.dot_general %268, %arg26, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<16x8xf32>) -> tensor<16xf32>
    %270 = stablehlo.reshape %269 : (tensor<16xf32>) -> tensor<2x8xf32>
    %271 = stablehlo.slice %270 [0:2, 0:4] : (tensor<2x8xf32>) -> tensor<2x4xf32>
    %272 = stablehlo.slice %270 [0:2, 4:8] : (tensor<2x8xf32>) -> tensor<2x4xf32>
    %273 = stablehlo.dot_general %268, %arg24, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %274 = stablehlo.reshape %273 : (tensor<4xf32>) -> tensor<1x4xf32>
    %275 = stablehlo.dot_general %268, %arg27, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %276 = stablehlo.reshape %275 : (tensor<4xf32>) -> tensor<1x4xf32>
    %277 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %278 = stablehlo.multiply %271, %271 : tensor<2x4xf32>
    %279 = stablehlo.reduce(%278 init: %11) applies stablehlo.add across dimensions = [1] : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %280 = stablehlo.broadcast_in_dim %277, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %281 = stablehlo.divide %279, %280 : tensor<2xf32>
    %282 = stablehlo.broadcast_in_dim %15, dims = [] : (tensor<f32>) -> tensor<2xf32>
    %283 = stablehlo.add %281, %282 : tensor<2xf32>
    %284 = stablehlo.rsqrt %283 : tensor<2xf32>
    %285 = stablehlo.broadcast_in_dim %284, dims = [0] : (tensor<2xf32>) -> tensor<2x4xf32>
    %286 = stablehlo.multiply %271, %285 : tensor<2x4xf32>
    %287 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %288 = stablehlo.add %arg28, %287 : tensor<4xf32>
    %289 = stablehlo.broadcast_in_dim %288, dims = [1] : (tensor<4xf32>) -> tensor<2x4xf32>
    %290 = stablehlo.multiply %286, %289 : tensor<2x4xf32>
    %291 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %292 = stablehlo.multiply %274, %274 : tensor<1x4xf32>
    %293 = stablehlo.reduce(%292 init: %11) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %294 = stablehlo.broadcast_in_dim %291, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %295 = stablehlo.divide %293, %294 : tensor<1xf32>
    %296 = stablehlo.broadcast_in_dim %15, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %297 = stablehlo.add %295, %296 : tensor<1xf32>
    %298 = stablehlo.rsqrt %297 : tensor<1xf32>
    %299 = stablehlo.broadcast_in_dim %298, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %300 = stablehlo.multiply %274, %299 : tensor<1x4xf32>
    %301 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %302 = stablehlo.add %arg29, %301 : tensor<4xf32>
    %303 = stablehlo.broadcast_in_dim %302, dims = [1] : (tensor<4xf32>) -> tensor<1x4xf32>
    %304 = stablehlo.multiply %300, %303 : tensor<1x4xf32>
    %305 = stablehlo.slice %290 [0:2, 0:2] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %306 = stablehlo.slice %290 [0:2, 2:4] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %307 = stablehlo.broadcast_in_dim %24, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %308 = stablehlo.broadcast_in_dim %26, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %309 = stablehlo.multiply %305, %307 : tensor<2x2xf32>
    %310 = stablehlo.slice %305 [0:2, 0:1] : (tensor<2x2xf32>) -> tensor<2x1xf32>
    %311 = stablehlo.slice %305 [0:2, 1:2] : (tensor<2x2xf32>) -> tensor<2x1xf32>
    %312 = stablehlo.negate %311 : tensor<2x1xf32>
    %313 = stablehlo.concatenate %312, %310, dim = 1 : (tensor<2x1xf32>, tensor<2x1xf32>) -> tensor<2x2xf32>
    %314 = stablehlo.multiply %313, %308 : tensor<2x2xf32>
    %315 = stablehlo.add %309, %314 : tensor<2x2xf32>
    %316 = stablehlo.concatenate %315, %306, dim = 1 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    %317 = stablehlo.slice %304 [0:1, 0:2] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %318 = stablehlo.slice %304 [0:1, 2:4] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %319 = stablehlo.broadcast_in_dim %24, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %320 = stablehlo.broadcast_in_dim %26, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %321 = stablehlo.multiply %317, %319 : tensor<1x2xf32>
    %322 = stablehlo.slice %317 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %323 = stablehlo.slice %317 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %324 = stablehlo.negate %323 : tensor<1x1xf32>
    %325 = stablehlo.concatenate %324, %322, dim = 1 : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x2xf32>
    %326 = stablehlo.multiply %325, %320 : tensor<1x2xf32>
    %327 = stablehlo.add %321, %326 : tensor<1x2xf32>
    %328 = stablehlo.concatenate %327, %318, dim = 1 : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x4xf32>
    %329 = stablehlo.reshape %328 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %330 = stablehlo.dynamic_update_slice %3, %329, %19, %2, %18, %18 : (tensor<1x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x256x1x4xf32>
    %331 = stablehlo.reshape %276 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %332 = stablehlo.dynamic_update_slice %4, %331, %19, %2, %18, %18 : (tensor<1x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x256x1x4xf32>
    %333 = stablehlo.slice %330 [0:1, 0:256, 0:1, 0:4] : (tensor<1x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %334 = stablehlo.reshape %333 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %335 = stablehlo.slice %332 [0:1, 0:256, 0:1, 0:4] : (tensor<1x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %336 = stablehlo.reshape %335 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %337 = stablehlo.reshape %316 : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %338 = stablehlo.dot_general %337, %334, batching_dims = [0] x [1], contracting_dims = [2] x [2] : (tensor<1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x2x256xf32>
    %339 = stablehlo.reshape %338 : (tensor<1x2x256xf32>) -> tensor<2x256xf32>
    %340 = stablehlo.broadcast_in_dim %17, dims = [] : (tensor<f32>) -> tensor<2x256xf32>
    %341 = stablehlo.multiply %339, %340 : tensor<2x256xf32>
    %342 = stablehlo.broadcast_in_dim %32, dims = [1] : (tensor<256xf32>) -> tensor<2x256xf32>
    %343 = stablehlo.add %341, %342 : tensor<2x256xf32>
    %344 = stablehlo.reduce(%343 init: %13) applies stablehlo.maximum across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %345 = stablehlo.broadcast_in_dim %344, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %346 = stablehlo.subtract %343, %345 : tensor<2x256xf32>
    %347 = stablehlo.exponential %346 : tensor<2x256xf32>
    %348 = stablehlo.reduce(%347 init: %11) applies stablehlo.add across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %349 = stablehlo.broadcast_in_dim %348, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %350 = stablehlo.divide %347, %349 : tensor<2x256xf32>
    %351 = stablehlo.reshape %350 : (tensor<2x256xf32>) -> tensor<1x2x256xf32>
    %352 = stablehlo.dot_general %351, %336, batching_dims = [0] x [1], contracting_dims = [2] x [0] : (tensor<1x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x2x4xf32>
    %353 = stablehlo.reshape %352 : (tensor<1x2x4xf32>) -> tensor<2x4xf32>
    %354 = stablehlo.reshape %353 : (tensor<2x4xf32>) -> tensor<8xf32>
    %355 = stablehlo.reshape %272 : (tensor<2x4xf32>) -> tensor<8xf32>
    %356 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %357 = stablehlo.negate %355 : tensor<8xf32>
    %358 = stablehlo.exponential %357 : tensor<8xf32>
    %359 = stablehlo.add %356, %358 : tensor<8xf32>
    %360 = stablehlo.divide %356, %359 : tensor<8xf32>
    %361 = stablehlo.multiply %354, %360 : tensor<8xf32>
    %362 = stablehlo.dot_general %361, %arg25, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %363 = stablehlo.add %258, %362 : tensor<8xf32>
    %364 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %365 = stablehlo.add %arg23, %364 : tensor<8xf32>
    %366 = stablehlo.multiply %363, %363 : tensor<8xf32>
    %367 = stablehlo.reduce(%366 init: %11) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %368 = stablehlo.divide %367, %16 : tensor<f32>
    %369 = stablehlo.add %368, %15 : tensor<f32>
    %370 = stablehlo.rsqrt %369 : tensor<f32>
    %371 = stablehlo.broadcast_in_dim %370, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %372 = stablehlo.multiply %363, %371 : tensor<8xf32>
    %373 = stablehlo.multiply %372, %365 : tensor<8xf32>
    %374 = stablehlo.reshape %373 : (tensor<8xf32>) -> tensor<1x8xf32>
    %375 = stablehlo.dot_general %374, %arg30, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<4x8xf32>) -> tensor<1x4xf32>
    %376 = stablehlo.reduce(%375 init: %13) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %377 = stablehlo.broadcast_in_dim %376, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %378 = stablehlo.subtract %375, %377 : tensor<1x4xf32>
    %379 = stablehlo.exponential %378 : tensor<1x4xf32>
    %380 = stablehlo.reduce(%379 init: %11) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %381 = stablehlo.broadcast_in_dim %380, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %382 = stablehlo.divide %379, %381 : tensor<1x4xf32>
    %383 = stablehlo.iota dim = 0 : tensor<4xi32>
    %384 = stablehlo.broadcast_in_dim %383, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %385 = stablehlo.broadcast_in_dim %11, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %386 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %387 = stablehlo.constant dense<0> : tensor<i32>
    %388 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %389 = stablehlo.iota dim = 1 : tensor<1x4xi32>
    %390:2 = stablehlo.reduce(%382 init: %388), (%389 init: %387) across dimensions = [1] : (tensor<1x4xf32>, tensor<1x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<1xf32>, tensor<1xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %391 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %392 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %393 = stablehlo.or %391, %392 : tensor<i1>
      %394 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %395 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %396 = stablehlo.and %394, %395 : tensor<i1>
      %397 = stablehlo.or %393, %396 : tensor<i1>
      %398 = stablehlo.select %393, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %399 = stablehlo.select %397, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %398, %399 : tensor<f32>, tensor<i32>
    }
    %400 = stablehlo.broadcast_in_dim %390#1, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %401 = stablehlo.compare EQ, %384, %400, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %402 = stablehlo.select %401, %382, %385 : tensor<1x4xi1>, tensor<1x4xf32>
    %403 = stablehlo.reduce(%402 init: %11) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %404 = stablehlo.select %401, %386, %382 : tensor<1x4xi1>, tensor<1x4xf32>
    %405 = stablehlo.constant dense<0> : tensor<i32>
    %406 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %407 = stablehlo.iota dim = 1 : tensor<1x4xi32>
    %408:2 = stablehlo.reduce(%404 init: %406), (%407 init: %405) across dimensions = [1] : (tensor<1x4xf32>, tensor<1x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<1xf32>, tensor<1xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %409 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %410 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %411 = stablehlo.or %409, %410 : tensor<i1>
      %412 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %413 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %414 = stablehlo.and %412, %413 : tensor<i1>
      %415 = stablehlo.or %411, %414 : tensor<i1>
      %416 = stablehlo.select %411, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %417 = stablehlo.select %415, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %416, %417 : tensor<f32>, tensor<i32>
    }
    %418 = stablehlo.broadcast_in_dim %408#1, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %419 = stablehlo.compare EQ, %384, %418, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %420 = stablehlo.select %419, %404, %385 : tensor<1x4xi1>, tensor<1x4xf32>
    %421 = stablehlo.reduce(%420 init: %11) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %422 = stablehlo.select %419, %386, %404 : tensor<1x4xi1>, tensor<1x4xf32>
    %423 = stablehlo.add %403, %421 : tensor<1xf32>
    %424 = stablehlo.divide %403, %423 : tensor<1xf32>
    %425 = stablehlo.divide %421, %423 : tensor<1xf32>
    %426 = stablehlo.broadcast_in_dim %11, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %427 = stablehlo.broadcast_in_dim %424, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %428 = stablehlo.select %401, %427, %385 : tensor<1x4xi1>, tensor<1x4xf32>
    %429 = stablehlo.add %426, %428 : tensor<1x4xf32>
    %430 = stablehlo.broadcast_in_dim %425, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %431 = stablehlo.select %419, %430, %385 : tensor<1x4xi1>, tensor<1x4xf32>
    %432 = stablehlo.add %429, %431 : tensor<1x4xf32>
    %433 = stablehlo.broadcast_in_dim %374, dims = [1, 2] : (tensor<1x8xf32>) -> tensor<4x1x8xf32>
    %434 = stablehlo.dot_general %433, %arg31, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x1x8xf32>, tensor<4x6x8xf32>) -> tensor<4x1x6xf32>
    %435 = stablehlo.dot_general %433, %arg32, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x1x8xf32>, tensor<4x6x8xf32>) -> tensor<4x1x6xf32>
    %436 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<4x1x6xf32>
    %437 = stablehlo.negate %434 : tensor<4x1x6xf32>
    %438 = stablehlo.exponential %437 : tensor<4x1x6xf32>
    %439 = stablehlo.add %436, %438 : tensor<4x1x6xf32>
    %440 = stablehlo.divide %436, %439 : tensor<4x1x6xf32>
    %441 = stablehlo.multiply %434, %440 : tensor<4x1x6xf32>
    %442 = stablehlo.multiply %441, %435 : tensor<4x1x6xf32>
    %443 = stablehlo.dot_general %442, %arg33, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x1x6xf32>, tensor<4x8x6xf32>) -> tensor<4x1x8xf32>
    %444 = stablehlo.dot_general %432, %443, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<1x4xf32>, tensor<4x1x8xf32>) -> tensor<1x8xf32>
    %445 = stablehlo.dot_general %374, %arg34, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<6x8xf32>) -> tensor<1x6xf32>
    %446 = stablehlo.dot_general %374, %arg35, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<6x8xf32>) -> tensor<1x6xf32>
    %447 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<1x6xf32>
    %448 = stablehlo.negate %445 : tensor<1x6xf32>
    %449 = stablehlo.exponential %448 : tensor<1x6xf32>
    %450 = stablehlo.add %447, %449 : tensor<1x6xf32>
    %451 = stablehlo.divide %447, %450 : tensor<1x6xf32>
    %452 = stablehlo.multiply %445, %451 : tensor<1x6xf32>
    %453 = stablehlo.multiply %452, %446 : tensor<1x6xf32>
    %454 = stablehlo.dot_general %453, %arg36, contracting_dims = [1] x [1] : (tensor<1x6xf32>, tensor<8x6xf32>) -> tensor<1x8xf32>
    %455 = stablehlo.dot_general %374, %arg37, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x1xf32>
    %456 = stablehlo.reshape %455 : (tensor<1x1xf32>) -> tensor<1xf32>
    %457 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %458 = stablehlo.negate %456 : tensor<1xf32>
    %459 = stablehlo.exponential %458 : tensor<1xf32>
    %460 = stablehlo.add %457, %459 : tensor<1xf32>
    %461 = stablehlo.divide %457, %460 : tensor<1xf32>
    %462 = stablehlo.broadcast_in_dim %461, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %463 = stablehlo.multiply %454, %462 : tensor<1x8xf32>
    %464 = stablehlo.add %444, %463 : tensor<1x8xf32>
    %465 = stablehlo.reshape %464 : (tensor<1x8xf32>) -> tensor<8xf32>
    %466 = stablehlo.add %363, %465 : tensor<8xf32>
    %467 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %468 = stablehlo.add %arg1, %467 : tensor<8xf32>
    %469 = stablehlo.multiply %466, %466 : tensor<8xf32>
    %470 = stablehlo.reduce(%469 init: %11) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %471 = stablehlo.divide %470, %16 : tensor<f32>
    %472 = stablehlo.add %471, %15 : tensor<f32>
    %473 = stablehlo.rsqrt %472 : tensor<f32>
    %474 = stablehlo.broadcast_in_dim %473, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %475 = stablehlo.multiply %466, %474 : tensor<8xf32>
    %476 = stablehlo.multiply %475, %468 : tensor<8xf32>
    %477 = stablehlo.dot_general %476, %arg2, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<10x8xf32>) -> tensor<10xf32>
    %478 = stablehlo.constant dense<0> : tensor<i32>
    %479 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %480 = stablehlo.iota dim = 0 : tensor<10xi32>
    %481:2 = stablehlo.reduce(%477 init: %479), (%480 init: %478) across dimensions = [0] : (tensor<10xf32>, tensor<10xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %482 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %483 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %484 = stablehlo.or %482, %483 : tensor<i1>
      %485 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %486 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %487 = stablehlo.and %485, %486 : tensor<i1>
      %488 = stablehlo.or %484, %487 : tensor<i1>
      %489 = stablehlo.select %484, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %490 = stablehlo.select %488, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %489, %490 : tensor<f32>, tensor<i32>
    }
    util.global.store %330, @kcache : tensor<1x256x1x4xf32>
    util.global.store %332, @vcache : tensor<1x256x1x4xf32>
    %491 = stablehlo.constant dense<0> : tensor<i32>
    %492 = stablehlo.constant dense<0> : tensor<i32>
    %493 = stablehlo.reshape %129 : (tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %494 = stablehlo.reshape %61 : (tensor<1x3x16xf32>) -> tensor<1x3x16xf32>
    %495 = stablehlo.dynamic_update_slice %5, %493, %492, %491, %491, %491 : (tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x2x4x4xf32>
    %496 = stablehlo.dynamic_update_slice %6, %494, %492, %491, %491 : (tensor<1x3x16xf32>, tensor<1x3x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x3x16xf32>
    util.global.store %495, @delta_s : tensor<1x2x4x4xf32>
    util.global.store %496, @delta_conv : tensor<1x3x16xf32>
    return %481#1 : tensor<i32>
  }
  func.func public @kv_import(%k: tensor<1x256x1x4xf32>, %v: tensor<1x256x1x4xf32>) {
    util.global.store %k, @kcache : tensor<1x256x1x4xf32>
    util.global.store %v, @vcache : tensor<1x256x1x4xf32>
    return
  }
  func.func public @state_import(%s0: tensor<1x2x4x4xf32>, %s1: tensor<1x3x16xf32>) {
    util.global.store %s0, @delta_s : tensor<1x2x4x4xf32>
    util.global.store %s1, @delta_conv : tensor<1x3x16xf32>
    return
  }
  func.func public @scalar_inputs() {
    return
  }
}
