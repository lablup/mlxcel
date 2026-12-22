module @decode_step {
  func.func public @main(%arg0: tensor<10x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<10x8xf32> loc("params['lm_head']"), %arg3: tensor<8xf32> loc("params['layers'][0]['in_ln']"), %arg4: tensor<8xf32> loc("params['layers'][0]['post_ln']"), %arg5: tensor<4x8xf32> loc("params['layers'][0]['moe_router']"), %arg6: tensor<4x6x8xf32> loc("params['layers'][0]['moe_gate']"), %arg7: tensor<4x6x8xf32> loc("params['layers'][0]['moe_up']"), %arg8: tensor<4x8x6xf32> loc("params['layers'][0]['moe_down']"), %arg9: tensor<6x8xf32> loc("params['layers'][0]['moe_shared_gate']"), %arg10: tensor<6x8xf32> loc("params['layers'][0]['moe_shared_up']"), %arg11: tensor<8x6xf32> loc("params['layers'][0]['moe_shared_down']"), %arg12: tensor<1x8xf32> loc("params['layers'][0]['moe_shared_expert_gate']"), %arg13: tensor<16x8xf32> loc("params['layers'][0]['linear_attn.in_proj_qkv']"), %arg14: tensor<8x8xf32> loc("params['layers'][0]['linear_attn.in_proj_z']"), %arg15: tensor<2x8xf32> loc("params['layers'][0]['linear_attn.in_proj_b']"), %arg16: tensor<2x8xf32> loc("params['layers'][0]['linear_attn.in_proj_a']"), %arg17: tensor<16x1x4xf32> loc("params['layers'][0]['linear_attn.conv1d.weight']"), %arg18: tensor<2xf32> loc("params['layers'][0]['linear_attn.dt_bias']"), %arg19: tensor<2xf32> loc("params['layers'][0]['linear_attn.A_log']"), %arg20: tensor<4xf32> loc("params['layers'][0]['linear_attn.norm.weight']"), %arg21: tensor<8x8xf32> loc("params['layers'][0]['linear_attn.out_proj']"), %arg22: tensor<8xf32> loc("params['layers'][1]['in_ln']"), %arg23: tensor<8xf32> loc("params['layers'][1]['post_ln']"), %arg24: tensor<4x8xf32> loc("params['layers'][1]['wk']"), %arg25: tensor<8x8xf32> loc("params['layers'][1]['wo']"), %arg26: tensor<16x8xf32> loc("params['layers'][1]['wq']"), %arg27: tensor<4x8xf32> loc("params['layers'][1]['wv']"), %arg28: tensor<4xf32> loc("params['layers'][1]['q_norm']"), %arg29: tensor<4xf32> loc("params['layers'][1]['k_norm']"), %arg30: tensor<4x8xf32> loc("params['layers'][1]['moe_router']"), %arg31: tensor<4x6x8xf32> loc("params['layers'][1]['moe_gate']"), %arg32: tensor<4x6x8xf32> loc("params['layers'][1]['moe_up']"), %arg33: tensor<4x8x6xf32> loc("params['layers'][1]['moe_down']"), %arg34: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_gate']"), %arg35: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_up']"), %arg36: tensor<8x6xf32> loc("params['layers'][1]['moe_shared_down']"), %arg37: tensor<1x8xf32> loc("params['layers'][1]['moe_shared_expert_gate']"), %arg38: tensor<4xi32> loc("token"), %arg39: tensor<4xi32> loc("pos"), %arg40: tensor<4xi32> loc("cache_len"), %arg41: tensor<4x1x256x1x4xf32> loc("kcache"), %arg42: tensor<4x1x256x1x4xf32> loc("vcache"), %arg43: tensor<4x1x2x4x4xf32> loc("delta_s"), %arg44: tensor<4x1x3x16xf32> loc("delta_conv")) -> (tensor<4x10xf32>, tensor<4x1x256x1x4xf32>, tensor<4x1x256x1x4xf32>, tensor<4x1x2x4x4xf32>, tensor<4x1x3x16xf32>) {
    %0 = stablehlo.constant dense<"0x0000803F0000803F40510A3F40510A3F3311D5BE3311D5BE26707DBF26707DBF305527BF305527BF2C3C913E2C3C913EB8CD753FB8CD753FBDFF403FBDFF403FF6FD14BEF6FD14BED53F69BFD53F69BF64CD56BF64CD56BF7205913B7205913BD006583FD006583F6F4E683F6F4E683FD7040C3ED7040C3EE87A42BFE87A42BF2C2975BF2C2975BF36E28CBE36E28CBE840A293F840A293FBF1B7D3FBF1B7D3F22F0D03E22F0D03EFC370CBFFC370CBF6FFD7FBF6FFD7FBFBF6708BFBF6708BFFE2DD93EFE2DD93E78BF7D3F78BF7D3F819C253F819C253F389395BE389395BE576D76BF576D76BFB3803FBFB3803FBF18F41D3E18F41D3E8E2C6A3F8E2C6A3FAA8F553FAA8F553FB78659BCB78659BCE73B59BFE73B59BF5F5867BF5F5867BFEA0803BEEA0803BE2DF2433F2DF2433FB57F743FB57F743F6C85883E6C85883E74BC2ABF74BC2ABF44C27CBF44C27CBFE0CACCBEE0CACCBEE81B0E3FE81B0E3FBBF57F3FBBF57F3F807B063F807B063F6D46DDBE6D46DDBEB3097EBFB3097EBF80E023BF80E023BF44E7993E44E7993E0308773F0308773FD1FD3D3FD1FD3D3F0EE726BE0EE726BE95146BBF95146BBFA64D54BFA64D54BF2C43B53C2C43B53CA26C5A3FA26C5A3FAC5D663FAC5D663FB714F43DB714F43D836545BF836545BF56D173BF56D173BFE62584BEE62584BEF76A2C3FF76A2C3FB8637C3FB8637C3F83A1C83E83A1C83EFAFC0FBFFAFC0FBFE5E87FBFE5E87FBF908C04BF908C04BF6D5AE13E6D5AE13ED54E7E3FD54E7E3F3521223F3521223F3A389EBE3A389EBEBC9D77BFBC9D77BF20773CBF20773CBFACD62F3EACD62F3EE4F76B3FE4F76B3F6107533F6107533F5ABFFDBC5ABFFDBCFC985BBFFC985BBF5A5E65BF5A5E65BFB512E2BDB512E2BDE4D4463FE4D4463F141E733F141E733F72877F3E72877F3E05162EBF05162EBF1C007CBF1C007CBF1F74C4BE1F74C4BE28DB113F28DB113FEDD67F3FEDD67F3FF69A023FF69A023FE869E5BEE869E5BEDE8E7EBFDE8E7EBFAA5E20BFAA5E20BF0486A23E0486A23E7D2E783F7D2E783FA8EC3A3FA8EC3A3FC2C238BEC2C238BE78D66CBF78D66CBFE0BC51BFE0BC51BF381B233D381B233DEEC05C3FEEC05C3F6E5A643F6E5A643F2A0CD03D2A0CD03D494048BF494048BFF16572BFF16572BFF8BD76BEF8BD76BE95BD2F3F95BD2F3F71977B3F71977B3FCB42C03ECB42C03E6AB613BF6AB613BFD4BF7FBFD4BF7FBFBFA600BFBFA600BFC874E93EC874E93ECBC97E3FCBC97E3FE7981E3FE7981E3F8BD0A6BE8BD0A6BE44BA78BF44BA78BF6F5E39BF6F5E39BF25AB413E25AB413E4CB06D3F4CB06D3F2A6E503F2A6E503F7E5347BD7E5347BD73E45DBF73E45DBFEE5163BFEE5163BF7301BEBD7301BEBDA9A7493FA9A7493FF2A8713FF2A8713F8BEF6D3E8BEF6D3E9F6131BF9F6131BFBB297BBFBB297BBF9C0DBCBE9C0DBCBEB68E153FB68E153F99A37F3F99A37F3FE45FFD3EE45FFD3EFA7AEDBEFA7AEDBE9DFF7EBF9DFF7EBFF6CF1CBFF6CF1CBFBA17AB3EBA17AB3E0E41793F0E41793F7FCC373F7FCC373FA48F4ABEA48F4ABE5B856EBF5B856EBF461B4FBF461B4FBFC5876B3DC5876B3D84035F3F84035F3FDF44623FDF44623FEDF2AB3DEDF2AB3DFD0A4BBFFD0A4BBF1AE770BF1AE770BF591C65BE591C65BE1A02333F1A02333FFCB67A3FFCB67A3FA7D4B73EA7D4B73E016417BF016417BF3E827FBF3E827FBF366DF9BE366DF9BE697CF13E697CF13E51307F3F51307F3FE0031B3FE0031B3F7A5BAFBE7A5BAFBED8C279BFD8C279BFDF3636BFDF3636BF1470533E1470533EA2556F3FA2556F3F3BC44D3F3BC44D3FA9DB87BDA9DB87BD1C1E60BF1C1E60BF463361BF463361BFF3E099BDF3E099BD3F6A4C3F3F6A4C3F6D20703F6D20703F8E445C3E8E445C3EFE9E34BFFE9E34BF353F7ABF353F7ABF0298B3BE0298B3BE4336193F4336193FC35B7F3FC35B7F3F8875F53E8875F53EFF78F5BEFF78F5BEE75B7FBFE75B7FBFAE3419BFAE3419BFB69BB33EB69BB33E9F3F7A3F9F3F7A3F979D343F979D343F464C5CBE464C5CBE1C2170BF1C2170BF0F694CBF0F694CBFB6F0993DB6F0993D3634613F3634613F281D603F281D603FE4CB873DE4CB873D67C54DBF67C54DBFEF546FBFEF546FBF586853BE586853BE4238363F4238363F69C2793F69C2793FC357AF3EC357AF3E72051BBF72051BBF29307FBF29307FBFED78F1BEED78F1BEAA70F93EAA70F93E5D827F3F5D827F3F6962173F6962173F57D8B7BE57D8B7BE62B77ABF62B77ABFB00033BFB00033BF0D24653E0D24653EC5E7703FC5E7703FC9094B3FC9094B3FAC02ACBDAC02ACBDCB4562BFCB4562BF8C025FBF8C025FBF36686BBD36686BBD6F1C4F3F6F1C4F3FA4846E3FA4846E3FE5874A3EE5874A3EDFCD37BFDFCD37BF9A4079BF9A4079BF0014ABBE0014ABBE86D11C3F86D11C3F70FF7E3F70FF7E3F7A77ED3E7A77ED3E5363FDBE5363FDBEB4A37FBFB4A37FBF1B8D15BF1B8D15BF4911BC3E4911BC3E1D2A7B3F1D2A7B3F3260313F3260313F3BF76DBE3BF76DBE99A971BF99A971BF71A649BF71A649BF3011BE3D3011BE3DD752633FD752633F76E35D3F76E35D3FEC33473DEC33473D506F50BF506F50BF90AF6DBF90AF6DBF62A341BE62A341BECC5F393FCC5F393FCCB9783FCCB9783FCFCCA63ECFCCA63E749A1EBF749A1EBF9AC97EBF9AC97EBF4471E9BE4471E9BE74A8003F74A8003FEABF7F3FEABF7F3FCDB4133FCDB4133F7546C0BE7546C0BECF977BBFCF977BBF25BC2FBF25BC2FBFA3C5763EA3C5763E9466723F9466723F0E3F483F0E3F483FE31BD0BDE31BD0BD535B64BF535B64BFEEBF5CBFEEBF5CBF"> : tensor<256x2xf32>
    %1 = stablehlo.constant dense<"0x0000000000000000A46A573FA46A573FB7C7683FB7C7683FC381103EC381103ECFBD41BFCFBD41BF107C75BF107C75BF8C0F8FBE8C0F8FBE4630283F4630283F95467D3F95467D3F3201D33E3201D33EF8440BBFF8440BBF5CFF7FBF5CFF7FBFD85C09BFD85C09BF2220D73E2220D73E72987D3F72987D3F4479263F4479263F106893BE106893BE251E76BF251E76BFB34040BFB34040BF6979193E6979193EC8B6693FC8B6693F102F563F102F563F150511BC150511BCE7A158BFE7A158BFFCD367BFFCD367BF388707BE388707BE0837433F0837433F0ED5743F0ED5743F2AB48A3E2AB48A3EE9E329BFE9E329BFA4EF7CBFA4EF7CBF06DECEBE06DECEBE4D2A0D3F4D2A0D3F39FA7F3F39FA7F3FF771073FF771073FC23ADBBEC23ADBBE38E57DBF38E57DBFEABE24BFEABE24BF9FBD973E9FBD973E4BBB763F4BBB763FBCBF3E3FBCBF3E3FFB6D22BEFB6D22BE28A16ABF28A16ABF31EF54BF31EF54BFA103913CA103913CD0D4593FD0D4593F9ADB663F9ADB663FE813FD3DE813FD3D56AC44BF56AC44BF222974BF222974BFFF5586BEFF5586BE24942B3F24942B3FA0937C3FA0937C3FB4B6CA3EB4B6CA3ECD0C0FBFCD0C0FBFF4EF7FBFF4EF7FBF5E8405BF5E8405BFFD50DF3EFD50DF3EE72C7E3FE72C7E3F4301233F4301233F23109CBE23109CBE7F5377BF7F5377BFF23A3DBFF23A3DBF4B5F2B3E4B5F2B3ED4866B3FD4866B3F0BAB533F0BAB533FCE81D9BCCE81D9BC5B035BBF5B035BBF97DE65BF97DE65BF4D14EBBD4D14EBBDB31D463FB31D463F5178733F5178733F23F5813E23F5813EED402DBFED402DBF8C327CBF8C327CBF518BC6BE518BC6BE6EEC103F6EEC103F8EE07F3F8EE07F3F1894033F1894033FBC62E3BEBC62E3BE7D6F7EBF7D6F7EBF574021BF574021BF865FA03E865FA03EBCE6773FBCE6773F5CB23B3F5CB23B3F2B4D34BE2B4D34BEC6676CBFC6676CBFA76252BFA76252BFD0FD103DD0FD103D822D5C3F822D5C3FF7DC643FF7DC643FFB0FD93DFB0FD93D178B47BF178B47BF9EC272BF9EC272BF56237BBE56237BBE3DEA2E3F3DEA2E3F68CC7B3F68CC7B3FF25BC23EF25BC23E28C912BF28C912BF05CC7FBF05CC7FBF2EA101BF2EA101BFED6FE73EED6FE73EF8AC7E3FF8AC7E3F2F7C1F3F2F7C1F3FB1ABA4BEB1ABA4BE007578BF007578BF03263ABF03263ABF6D373D3E6D373D3EFA436D3FFA436D3F0B16513F0B16513FCF3735BDCF3735BD3E535DBF3E535DBFC0D663BFC0D663BF4F07C7BD4F07C7BD7AF4483F7AF4483F0D08723F0D08723F5D57723E5D57723E0B9030BF0B9030BF38617BBF38617BBFAE28BEBEAE28BEBEEFA2143FEFA2143F5BB27F3F5BB27F3F5557FF3E5557FF3E7878EBBE7878EBBE58E57EBF58E57EBFD4B41DBFD4B41DBF8FF4A83E8FF4A83E49FE783F49FE783FED95383FED95383FE41D46BEE41D46BE6C1B6EBF6C1B6EBF3DC54FBF3DC54FBF2D6E593D2D6E593D8A745E3F8A745E3FF8CB623FF8CB623FA4FAB43DA4FAB43DD5594ABFD5594ABFA14871BFA14871BF888669BE888669BE4F32323F4F32323FFCF07A3FFCF07A3F99F1B93E99F1B93EBC7916BFBC7916BF90937FBF90937FBF2F67FBBE2F67FBBE4B7CEF3E4B7CEF3E9B187F3F9B187F3F4FEA1B3F4FEA1B3F093AADBE093AADBE938279BF938279BF240237BF240237BF61004F3E61004F3E18EE6E3F18EE6E3F45704E3F45704E3F2EA07DBD2EA07DBD60915FBF60915FBFA3BC61BFA3BC61BF59EAA2BD59EAA2BD21BB4B3F21BB4B3F5D84703F5D84703F04B1603E04B1603EFFD033BFFFD033BFB97B7ABFB97B7ABFC9B6B5BEC9B6B5BE844D183F844D183FA46F7F3FA46F7F3FFE71F73EFE71F73E507BF3BE507BF3BEC0467FBFC0467FBFAA1C1ABFAA1C1ABF0A7CB13E0A7CB13EDC017A3FDC017A3FAF6A353FAF6A353FB7DE57BEB7DE57BEF9BB6FBFF9BB6FBF28174DBF28174DBF8CE6903D8CE6903DB9A9603FB9A9603FC7A8603FC7A8603FC9D6903DC9D6903D57184DBF57184DBF47BB6FBF47BB6FBFFED657BEFED657BE146C353F146C353F6F017A3F6F017A3F5578B13E5578B13E3E1E1ABF3E1E1ABF9A467FBF9A467FBFD777F3BED777F3BE7375F73E7375F73EC66F7F3FC66F7F3FED4B183FED4B183F7BBAB5BE7BBAB5BE217C7ABF217C7ABF97CF33BF97CF33BFB9B8603EB9B8603E0B85703F0B85703FEFB94B3FEFB94B3F1AFAA2BD1AFAA2BD92BD61BF92BD61BF69905FBF69905FBFA2807DBDA2807DBD70714E3F70714E3F62ED6E3F62ED6E3FA4F84E3EA4F84E3E860337BF860337BF228279BF228279BF5136ADBE5136ADBEE0EB1B3FE0EB1B3F70187F3F70187F3FCD78EF3ECD78EF3EA06AFBBEA06AFBBEAD937FBFAD937FBF237816BF237816BF47F5B93E47F5B93E61F17A3F61F17A3FE430323FE430323F3A8E69BE3A8E69BE4A4971BF4A4971BF9F584ABF9F584ABF620AB53D620AB53DE3CC623FE3CC623F90735E3F90735E3F9D4E593D9D4E593D65C64FBF65C64FBFB31A6EBFB31A6EBF231646BE231646BE4C97383F4C97383FD3FD783FD3FD783FD4F0A83ED4F0A83E62B61DBF62B61DBF29E57EBF29E57EBFF674EBBEF674EBBEC15AFF3EC15AFF3E73B27F3F73B27F3F53A1143F53A1143F592CBEBE592CBEBE97617BBF97617BBF9D8E30BF9D8E30BF0B5F723E0B5F723EB208723FB208723F40F3483F40F3483F0917C7BD0917C7BDA7D763BFA7D763BF40525DBF40525DBF3C1835BD3C1835BD2F17513F2F17513F3C436D3F3C436D3FA92F3D3EA92F3D3E5E273ABF5E273ABF867478BF867478BFF3A7A4BEF3A7A4BEBA7D1F3FBA7D1F3FC5AC7E3FC5AC7E3F666CE73E666CE73EE2A201BFE2A201BF"> : tensor<256x2xf32>
    %2 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %3 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %4 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %5 = stablehlo.constant dense<0xF149F2CA> : tensor<f32>
    %6 = stablehlo.constant dense<0x358637BD> : tensor<f32>
    %7 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %8 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %9 = stablehlo.constant dense<0> : tensor<i32>
    %10 = stablehlo.constant dense<0> : tensor<i32>
    %11 = stablehlo.constant dense<1> : tensor<i32>
    %12 = stablehlo.constant dense<0> : tensor<i32>
    %13 = stablehlo.constant dense<1> : tensor<i32>
    %14 = stablehlo.constant dense<2> : tensor<i32>
    %15 = stablehlo.constant dense<3> : tensor<i32>
    %16 = stablehlo.reshape %arg38 : (tensor<4xi32>) -> tensor<4x1xi32>
    %17 = "stablehlo.gather"(%arg0, %16) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<4x1xi32>) -> tensor<4x8xf32>
    %18 = stablehlo.reshape %arg39 : (tensor<4xi32>) -> tensor<4x1xi32>
    %19 = "stablehlo.gather"(%0, %18) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<256x2xf32>, tensor<4x1xi32>) -> tensor<4x2xf32>
    %20 = "stablehlo.gather"(%1, %18) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<256x2xf32>, tensor<4x1xi32>) -> tensor<4x2xf32>
    %21 = stablehlo.iota dim = 0 : tensor<256xi32>
    %22 = stablehlo.broadcast_in_dim %21, dims = [1] : (tensor<256xi32>) -> tensor<4x256xi32>
    %23 = stablehlo.broadcast_in_dim %arg40, dims = [0] : (tensor<4xi32>) -> tensor<4x256xi32>
    %24 = stablehlo.compare LE, %22, %23, SIGNED : (tensor<4x256xi32>, tensor<4x256xi32>) -> tensor<4x256xi1>
    %25 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x256xf32>
    %26 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4x256xf32>
    %27 = stablehlo.select %24, %25, %26 : tensor<4x256xi1>, tensor<4x256xf32>
    %28 = stablehlo.slice %arg43 [0:4, 0:1, 0:2, 0:4, 0:4] : (tensor<4x1x2x4x4xf32>) -> tensor<4x1x2x4x4xf32>
    %29 = stablehlo.slice %arg44 [0:4, 0:1, 0:3, 0:16] : (tensor<4x1x3x16xf32>) -> tensor<4x1x3x16xf32>
    %30 = stablehlo.reshape %28 : (tensor<4x1x2x4x4xf32>) -> tensor<4x2x4x4xf32>
    %31 = stablehlo.reshape %29 : (tensor<4x1x3x16xf32>) -> tensor<4x3x16xf32>
    %32 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %33 = stablehlo.add %arg3, %32 : tensor<8xf32>
    %34 = stablehlo.multiply %17, %17 : tensor<4x8xf32>
    %35 = stablehlo.reduce(%34 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %36 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %37 = stablehlo.divide %35, %36 : tensor<4xf32>
    %38 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %39 = stablehlo.add %37, %38 : tensor<4xf32>
    %40 = stablehlo.rsqrt %39 : tensor<4xf32>
    %41 = stablehlo.broadcast_in_dim %40, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %42 = stablehlo.multiply %17, %41 : tensor<4x8xf32>
    %43 = stablehlo.broadcast_in_dim %33, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %44 = stablehlo.multiply %42, %43 : tensor<4x8xf32>
    %45 = stablehlo.dot_general %44, %arg13, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>
    %46 = stablehlo.dot_general %44, %arg14, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %47 = stablehlo.dot_general %44, %arg15, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %48 = stablehlo.dot_general %44, %arg16, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<4x2xf32>
    %49 = stablehlo.slice %45 [0:4, 0:4] : (tensor<4x16xf32>) -> tensor<4x4xf32>
    %50 = stablehlo.slice %45 [0:4, 4:8] : (tensor<4x16xf32>) -> tensor<4x4xf32>
    %51 = stablehlo.slice %45 [0:4, 8:16] : (tensor<4x16xf32>) -> tensor<4x8xf32>
    %52 = stablehlo.concatenate %49, %50, dim = 1 : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x8xf32>
    %53 = stablehlo.concatenate %52, %51, dim = 1 : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x16xf32>
    %54 = stablehlo.reshape %53 : (tensor<4x16xf32>) -> tensor<4x1x16xf32>
    %55 = stablehlo.concatenate %31, %54, dim = 1 : (tensor<4x3x16xf32>, tensor<4x1x16xf32>) -> tensor<4x4x16xf32>
    %56 = stablehlo.reshape %arg17 : (tensor<16x1x4xf32>) -> tensor<16x4xf32>
    %57 = stablehlo.transpose %56, dims = [1, 0] : (tensor<16x4xf32>) -> tensor<4x16xf32>
    %58 = stablehlo.broadcast_in_dim %57, dims = [1, 2] : (tensor<4x16xf32>) -> tensor<4x4x16xf32>
    %59 = stablehlo.multiply %55, %58 : tensor<4x4x16xf32>
    %60 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %61 = stablehlo.reduce(%59 init: %60) applies stablehlo.add across dimensions = [1] : (tensor<4x4x16xf32>, tensor<f32>) -> tensor<4x16xf32>
    %62 = stablehlo.slice %55 [0:4, 1:4, 0:16] : (tensor<4x4x16xf32>) -> tensor<4x3x16xf32>
    %63 = stablehlo.negate %61 : tensor<4x16xf32>
    %64 = stablehlo.exponential %63 : tensor<4x16xf32>
    %65 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %66 = stablehlo.broadcast_in_dim %65, dims = [] : (tensor<f32>) -> tensor<4x16xf32>
    %67 = stablehlo.add %66, %64 : tensor<4x16xf32>
    %68 = stablehlo.divide %66, %67 : tensor<4x16xf32>
    %69 = stablehlo.multiply %61, %68 : tensor<4x16xf32>
    %70 = stablehlo.slice %69 [0:4, 0:4] : (tensor<4x16xf32>) -> tensor<4x4xf32>
    %71 = stablehlo.slice %69 [0:4, 4:8] : (tensor<4x16xf32>) -> tensor<4x4xf32>
    %72 = stablehlo.slice %69 [0:4, 8:16] : (tensor<4x16xf32>) -> tensor<4x8xf32>
    %73 = stablehlo.reshape %70 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %74 = stablehlo.reshape %71 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %75 = stablehlo.reshape %72 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %76 = stablehlo.broadcast_in_dim %73, dims = [0, 1, 3] : (tensor<4x1x4xf32>) -> tensor<4x1x2x4xf32>
    %77 = stablehlo.reshape %76 : (tensor<4x1x2x4xf32>) -> tensor<4x2x4xf32>
    %78 = stablehlo.broadcast_in_dim %74, dims = [0, 1, 3] : (tensor<4x1x4xf32>) -> tensor<4x1x2x4xf32>
    %79 = stablehlo.reshape %78 : (tensor<4x1x2x4xf32>) -> tensor<4x2x4xf32>
    %80 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<2xf32>) -> tensor<4x2xf32>
    %81 = stablehlo.add %48, %80 : tensor<4x2xf32>
    %82 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %83 = stablehlo.broadcast_in_dim %82, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %84 = stablehlo.maximum %81, %83 : tensor<4x2xf32>
    %85 = stablehlo.abs %81 : tensor<4x2xf32>
    %86 = stablehlo.negate %85 : tensor<4x2xf32>
    %87 = stablehlo.exponential %86 : tensor<4x2xf32>
    %88 = stablehlo.log_plus_one %87 : tensor<4x2xf32>
    %89 = stablehlo.add %84, %88 : tensor<4x2xf32>
    %90 = stablehlo.exponential %arg19 : tensor<2xf32>
    %91 = stablehlo.broadcast_in_dim %90, dims = [1] : (tensor<2xf32>) -> tensor<4x2xf32>
    %92 = stablehlo.multiply %91, %89 : tensor<4x2xf32>
    %93 = stablehlo.negate %92 : tensor<4x2xf32>
    %94 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %95 = stablehlo.negate %47 : tensor<4x2xf32>
    %96 = stablehlo.exponential %95 : tensor<4x2xf32>
    %97 = stablehlo.add %94, %96 : tensor<4x2xf32>
    %98 = stablehlo.divide %94, %97 : tensor<4x2xf32>
    %99 = stablehlo.multiply %77, %77 : tensor<4x2x4xf32>
    %100 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %101 = stablehlo.reduce(%99 init: %100) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %102 = stablehlo.constant dense<0x358637BD> : tensor<f32>
    %103 = stablehlo.broadcast_in_dim %102, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %104 = stablehlo.add %101, %103 : tensor<4x2xf32>
    %105 = stablehlo.rsqrt %104 : tensor<4x2xf32>
    %106 = stablehlo.broadcast_in_dim %105, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %107 = stablehlo.multiply %77, %106 : tensor<4x2x4xf32>
    %108 = stablehlo.multiply %79, %79 : tensor<4x2x4xf32>
    %109 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %110 = stablehlo.reduce(%108 init: %109) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %111 = stablehlo.constant dense<0x358637BD> : tensor<f32>
    %112 = stablehlo.broadcast_in_dim %111, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %113 = stablehlo.add %110, %112 : tensor<4x2xf32>
    %114 = stablehlo.rsqrt %113 : tensor<4x2xf32>
    %115 = stablehlo.broadcast_in_dim %114, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %116 = stablehlo.multiply %79, %115 : tensor<4x2x4xf32>
    %117 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %118 = stablehlo.broadcast_in_dim %117, dims = [] : (tensor<f32>) -> tensor<4x2x4xf32>
    %119 = stablehlo.multiply %107, %118 : tensor<4x2x4xf32>
    %120 = stablehlo.exponential %93 : tensor<4x2xf32>
    %121 = stablehlo.broadcast_in_dim %120, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4x4xf32>
    %122 = stablehlo.multiply %30, %121 : tensor<4x2x4x4xf32>
    %123 = stablehlo.dot_general %122, %116, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2] : (tensor<4x2x4x4xf32>, tensor<4x2x4xf32>) -> tensor<4x2x4xf32>
    %124 = stablehlo.broadcast_in_dim %98, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %125 = stablehlo.subtract %75, %123 : tensor<4x2x4xf32>
    %126 = stablehlo.multiply %125, %124 : tensor<4x2x4xf32>
    %127 = stablehlo.broadcast_in_dim %116, dims = [0, 1, 2] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %128 = stablehlo.broadcast_in_dim %126, dims = [0, 1, 3] : (tensor<4x2x4xf32>) -> tensor<4x2x4x4xf32>
    %129 = stablehlo.multiply %127, %128 : tensor<4x2x4x4xf32>
    %130 = stablehlo.add %122, %129 : tensor<4x2x4x4xf32>
    %131 = stablehlo.dot_general %130, %119, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2] : (tensor<4x2x4x4xf32>, tensor<4x2x4xf32>) -> tensor<4x2x4xf32>
    %132 = stablehlo.reshape %46 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %133 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %134 = stablehlo.multiply %131, %131 : tensor<4x2x4xf32>
    %135 = stablehlo.reduce(%134 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %136 = stablehlo.broadcast_in_dim %133, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %137 = stablehlo.divide %135, %136 : tensor<4x2xf32>
    %138 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %139 = stablehlo.add %137, %138 : tensor<4x2xf32>
    %140 = stablehlo.rsqrt %139 : tensor<4x2xf32>
    %141 = stablehlo.broadcast_in_dim %140, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %142 = stablehlo.multiply %131, %141 : tensor<4x2x4xf32>
    %143 = stablehlo.broadcast_in_dim %arg20, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %144 = stablehlo.multiply %142, %143 : tensor<4x2x4xf32>
    %145 = stablehlo.negate %132 : tensor<4x2x4xf32>
    %146 = stablehlo.exponential %145 : tensor<4x2x4xf32>
    %147 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %148 = stablehlo.broadcast_in_dim %147, dims = [] : (tensor<f32>) -> tensor<4x2x4xf32>
    %149 = stablehlo.add %148, %146 : tensor<4x2x4xf32>
    %150 = stablehlo.divide %148, %149 : tensor<4x2x4xf32>
    %151 = stablehlo.multiply %132, %150 : tensor<4x2x4xf32>
    %152 = stablehlo.multiply %144, %151 : tensor<4x2x4xf32>
    %153 = stablehlo.reshape %152 : (tensor<4x2x4xf32>) -> tensor<4x8xf32>
    %154 = stablehlo.dot_general %153, %arg21, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %155 = stablehlo.add %17, %154 : tensor<4x8xf32>
    %156 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %157 = stablehlo.add %arg4, %156 : tensor<8xf32>
    %158 = stablehlo.multiply %155, %155 : tensor<4x8xf32>
    %159 = stablehlo.reduce(%158 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %160 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %161 = stablehlo.divide %159, %160 : tensor<4xf32>
    %162 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %163 = stablehlo.add %161, %162 : tensor<4xf32>
    %164 = stablehlo.rsqrt %163 : tensor<4xf32>
    %165 = stablehlo.broadcast_in_dim %164, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %166 = stablehlo.multiply %155, %165 : tensor<4x8xf32>
    %167 = stablehlo.broadcast_in_dim %157, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %168 = stablehlo.multiply %166, %167 : tensor<4x8xf32>
    %169 = stablehlo.dot_general %168, %arg5, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %170 = stablehlo.reduce(%169 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %171 = stablehlo.broadcast_in_dim %170, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %172 = stablehlo.subtract %169, %171 : tensor<4x4xf32>
    %173 = stablehlo.exponential %172 : tensor<4x4xf32>
    %174 = stablehlo.reduce(%173 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %175 = stablehlo.broadcast_in_dim %174, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %176 = stablehlo.divide %173, %175 : tensor<4x4xf32>
    %177 = stablehlo.iota dim = 0 : tensor<4xi32>
    %178 = stablehlo.broadcast_in_dim %177, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %179 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %180 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %181 = stablehlo.constant dense<0> : tensor<i32>
    %182 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %183 = stablehlo.iota dim = 1 : tensor<4x4xi32>
    %184:2 = stablehlo.reduce(%176 init: %182), (%183 init: %181) across dimensions = [1] : (tensor<4x4xf32>, tensor<4x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %185 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %186 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %187 = stablehlo.or %185, %186 : tensor<i1>
      %188 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %189 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %190 = stablehlo.and %188, %189 : tensor<i1>
      %191 = stablehlo.or %187, %190 : tensor<i1>
      %192 = stablehlo.select %187, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %193 = stablehlo.select %191, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %192, %193 : tensor<f32>, tensor<i32>
    }
    %194 = stablehlo.broadcast_in_dim %184#1, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %195 = stablehlo.compare EQ, %178, %194, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %196 = stablehlo.select %195, %176, %179 : tensor<4x4xi1>, tensor<4x4xf32>
    %197 = stablehlo.reduce(%196 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %198 = stablehlo.select %195, %180, %176 : tensor<4x4xi1>, tensor<4x4xf32>
    %199 = stablehlo.constant dense<0> : tensor<i32>
    %200 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %201 = stablehlo.iota dim = 1 : tensor<4x4xi32>
    %202:2 = stablehlo.reduce(%198 init: %200), (%201 init: %199) across dimensions = [1] : (tensor<4x4xf32>, tensor<4x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %203 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %204 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %205 = stablehlo.or %203, %204 : tensor<i1>
      %206 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %207 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %208 = stablehlo.and %206, %207 : tensor<i1>
      %209 = stablehlo.or %205, %208 : tensor<i1>
      %210 = stablehlo.select %205, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %211 = stablehlo.select %209, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %210, %211 : tensor<f32>, tensor<i32>
    }
    %212 = stablehlo.broadcast_in_dim %202#1, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %213 = stablehlo.compare EQ, %178, %212, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %214 = stablehlo.select %213, %198, %179 : tensor<4x4xi1>, tensor<4x4xf32>
    %215 = stablehlo.reduce(%214 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %216 = stablehlo.select %213, %180, %198 : tensor<4x4xi1>, tensor<4x4xf32>
    %217 = stablehlo.add %197, %215 : tensor<4xf32>
    %218 = stablehlo.divide %197, %217 : tensor<4xf32>
    %219 = stablehlo.divide %215, %217 : tensor<4xf32>
    %220 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %221 = stablehlo.broadcast_in_dim %218, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %222 = stablehlo.select %195, %221, %179 : tensor<4x4xi1>, tensor<4x4xf32>
    %223 = stablehlo.add %220, %222 : tensor<4x4xf32>
    %224 = stablehlo.broadcast_in_dim %219, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %225 = stablehlo.select %213, %224, %179 : tensor<4x4xi1>, tensor<4x4xf32>
    %226 = stablehlo.add %223, %225 : tensor<4x4xf32>
    %227 = stablehlo.broadcast_in_dim %168, dims = [1, 2] : (tensor<4x8xf32>) -> tensor<4x4x8xf32>
    %228 = stablehlo.dot_general %227, %arg6, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x4x8xf32>, tensor<4x6x8xf32>) -> tensor<4x4x6xf32>
    %229 = stablehlo.dot_general %227, %arg7, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x4x8xf32>, tensor<4x6x8xf32>) -> tensor<4x4x6xf32>
    %230 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x4x6xf32>
    %231 = stablehlo.negate %228 : tensor<4x4x6xf32>
    %232 = stablehlo.exponential %231 : tensor<4x4x6xf32>
    %233 = stablehlo.add %230, %232 : tensor<4x4x6xf32>
    %234 = stablehlo.divide %230, %233 : tensor<4x4x6xf32>
    %235 = stablehlo.multiply %228, %234 : tensor<4x4x6xf32>
    %236 = stablehlo.multiply %235, %229 : tensor<4x4x6xf32>
    %237 = stablehlo.dot_general %236, %arg8, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x4x6xf32>, tensor<4x8x6xf32>) -> tensor<4x4x8xf32>
    %238 = stablehlo.dot_general %226, %237, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4x8xf32>) -> tensor<4x8xf32>
    %239 = stablehlo.dot_general %168, %arg9, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<6x8xf32>) -> tensor<4x6xf32>
    %240 = stablehlo.dot_general %168, %arg10, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<6x8xf32>) -> tensor<4x6xf32>
    %241 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %242 = stablehlo.negate %239 : tensor<4x6xf32>
    %243 = stablehlo.exponential %242 : tensor<4x6xf32>
    %244 = stablehlo.add %241, %243 : tensor<4x6xf32>
    %245 = stablehlo.divide %241, %244 : tensor<4x6xf32>
    %246 = stablehlo.multiply %239, %245 : tensor<4x6xf32>
    %247 = stablehlo.multiply %246, %240 : tensor<4x6xf32>
    %248 = stablehlo.dot_general %247, %arg11, contracting_dims = [1] x [1] : (tensor<4x6xf32>, tensor<8x6xf32>) -> tensor<4x8xf32>
    %249 = stablehlo.dot_general %168, %arg12, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<1x8xf32>) -> tensor<4x1xf32>
    %250 = stablehlo.reshape %249 : (tensor<4x1xf32>) -> tensor<4xf32>
    %251 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %252 = stablehlo.negate %250 : tensor<4xf32>
    %253 = stablehlo.exponential %252 : tensor<4xf32>
    %254 = stablehlo.add %251, %253 : tensor<4xf32>
    %255 = stablehlo.divide %251, %254 : tensor<4xf32>
    %256 = stablehlo.broadcast_in_dim %255, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %257 = stablehlo.multiply %248, %256 : tensor<4x8xf32>
    %258 = stablehlo.add %238, %257 : tensor<4x8xf32>
    %259 = stablehlo.add %155, %258 : tensor<4x8xf32>
    %260 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %261 = stablehlo.add %arg22, %260 : tensor<8xf32>
    %262 = stablehlo.multiply %259, %259 : tensor<4x8xf32>
    %263 = stablehlo.reduce(%262 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %264 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %265 = stablehlo.divide %263, %264 : tensor<4xf32>
    %266 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %267 = stablehlo.add %265, %266 : tensor<4xf32>
    %268 = stablehlo.rsqrt %267 : tensor<4xf32>
    %269 = stablehlo.broadcast_in_dim %268, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %270 = stablehlo.multiply %259, %269 : tensor<4x8xf32>
    %271 = stablehlo.broadcast_in_dim %261, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %272 = stablehlo.multiply %270, %271 : tensor<4x8xf32>
    %273 = stablehlo.dot_general %272, %arg26, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>
    %274 = stablehlo.reshape %273 : (tensor<4x16xf32>) -> tensor<4x2x8xf32>
    %275 = stablehlo.slice %274 [0:4, 0:2, 0:4] : (tensor<4x2x8xf32>) -> tensor<4x2x4xf32>
    %276 = stablehlo.slice %274 [0:4, 0:2, 4:8] : (tensor<4x2x8xf32>) -> tensor<4x2x4xf32>
    %277 = stablehlo.dot_general %272, %arg24, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %278 = stablehlo.reshape %277 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %279 = stablehlo.dot_general %272, %arg27, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %280 = stablehlo.reshape %279 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %281 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %282 = stablehlo.multiply %275, %275 : tensor<4x2x4xf32>
    %283 = stablehlo.reduce(%282 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<4x2x4xf32>, tensor<f32>) -> tensor<4x2xf32>
    %284 = stablehlo.broadcast_in_dim %281, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %285 = stablehlo.divide %283, %284 : tensor<4x2xf32>
    %286 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %287 = stablehlo.add %285, %286 : tensor<4x2xf32>
    %288 = stablehlo.rsqrt %287 : tensor<4x2xf32>
    %289 = stablehlo.broadcast_in_dim %288, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x4xf32>
    %290 = stablehlo.multiply %275, %289 : tensor<4x2x4xf32>
    %291 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %292 = stablehlo.add %arg28, %291 : tensor<4xf32>
    %293 = stablehlo.broadcast_in_dim %292, dims = [2] : (tensor<4xf32>) -> tensor<4x2x4xf32>
    %294 = stablehlo.multiply %290, %293 : tensor<4x2x4xf32>
    %295 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %296 = stablehlo.multiply %278, %278 : tensor<4x1x4xf32>
    %297 = stablehlo.reduce(%296 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<4x1x4xf32>, tensor<f32>) -> tensor<4x1xf32>
    %298 = stablehlo.broadcast_in_dim %295, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %299 = stablehlo.divide %297, %298 : tensor<4x1xf32>
    %300 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4x1xf32>
    %301 = stablehlo.add %299, %300 : tensor<4x1xf32>
    %302 = stablehlo.rsqrt %301 : tensor<4x1xf32>
    %303 = stablehlo.broadcast_in_dim %302, dims = [0, 1] : (tensor<4x1xf32>) -> tensor<4x1x4xf32>
    %304 = stablehlo.multiply %278, %303 : tensor<4x1x4xf32>
    %305 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %306 = stablehlo.add %arg29, %305 : tensor<4xf32>
    %307 = stablehlo.broadcast_in_dim %306, dims = [2] : (tensor<4xf32>) -> tensor<4x1x4xf32>
    %308 = stablehlo.multiply %304, %307 : tensor<4x1x4xf32>
    %309 = stablehlo.slice %294 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %310 = stablehlo.slice %294 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %311 = stablehlo.broadcast_in_dim %19, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
    %312 = stablehlo.broadcast_in_dim %20, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
    %313 = stablehlo.multiply %309, %311 : tensor<4x2x2xf32>
    %314 = stablehlo.slice %309 [0:4, 0:2, 0:1] : (tensor<4x2x2xf32>) -> tensor<4x2x1xf32>
    %315 = stablehlo.slice %309 [0:4, 0:2, 1:2] : (tensor<4x2x2xf32>) -> tensor<4x2x1xf32>
    %316 = stablehlo.negate %315 : tensor<4x2x1xf32>
    %317 = stablehlo.concatenate %316, %314, dim = 2 : (tensor<4x2x1xf32>, tensor<4x2x1xf32>) -> tensor<4x2x2xf32>
    %318 = stablehlo.multiply %317, %312 : tensor<4x2x2xf32>
    %319 = stablehlo.add %313, %318 : tensor<4x2x2xf32>
    %320 = stablehlo.concatenate %319, %310, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %321 = stablehlo.slice %308 [0:4, 0:1, 0:2] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %322 = stablehlo.slice %308 [0:4, 0:1, 2:4] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %323 = stablehlo.broadcast_in_dim %19, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x1x2xf32>
    %324 = stablehlo.broadcast_in_dim %20, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x1x2xf32>
    %325 = stablehlo.multiply %321, %323 : tensor<4x1x2xf32>
    %326 = stablehlo.slice %321 [0:4, 0:1, 0:1] : (tensor<4x1x2xf32>) -> tensor<4x1x1xf32>
    %327 = stablehlo.slice %321 [0:4, 0:1, 1:2] : (tensor<4x1x2xf32>) -> tensor<4x1x1xf32>
    %328 = stablehlo.negate %327 : tensor<4x1x1xf32>
    %329 = stablehlo.concatenate %328, %326, dim = 2 : (tensor<4x1x1xf32>, tensor<4x1x1xf32>) -> tensor<4x1x2xf32>
    %330 = stablehlo.multiply %329, %324 : tensor<4x1x2xf32>
    %331 = stablehlo.add %325, %330 : tensor<4x1x2xf32>
    %332 = stablehlo.concatenate %331, %322, dim = 2 : (tensor<4x1x2xf32>, tensor<4x1x2xf32>) -> tensor<4x1x4xf32>
    %333 = stablehlo.slice %arg39 [0:1] : (tensor<4xi32>) -> tensor<1xi32>
    %334 = stablehlo.reshape %333 : (tensor<1xi32>) -> tensor<i32>
    %335 = stablehlo.slice %332 [0:1, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %336 = stablehlo.reshape %335 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %337 = stablehlo.dynamic_update_slice %arg41, %336, %12, %10, %334, %9, %9 : (tensor<4x1x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x256x1x4xf32>
    %338 = stablehlo.slice %280 [0:1, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %339 = stablehlo.reshape %338 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %340 = stablehlo.dynamic_update_slice %arg42, %339, %12, %10, %334, %9, %9 : (tensor<4x1x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x256x1x4xf32>
    %341 = stablehlo.slice %arg39 [1:2] : (tensor<4xi32>) -> tensor<1xi32>
    %342 = stablehlo.reshape %341 : (tensor<1xi32>) -> tensor<i32>
    %343 = stablehlo.slice %332 [1:2, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %344 = stablehlo.reshape %343 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %345 = stablehlo.dynamic_update_slice %337, %344, %13, %10, %342, %9, %9 : (tensor<4x1x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x256x1x4xf32>
    %346 = stablehlo.slice %280 [1:2, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %347 = stablehlo.reshape %346 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %348 = stablehlo.dynamic_update_slice %340, %347, %13, %10, %342, %9, %9 : (tensor<4x1x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x256x1x4xf32>
    %349 = stablehlo.slice %arg39 [2:3] : (tensor<4xi32>) -> tensor<1xi32>
    %350 = stablehlo.reshape %349 : (tensor<1xi32>) -> tensor<i32>
    %351 = stablehlo.slice %332 [2:3, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %352 = stablehlo.reshape %351 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %353 = stablehlo.dynamic_update_slice %345, %352, %14, %10, %350, %9, %9 : (tensor<4x1x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x256x1x4xf32>
    %354 = stablehlo.slice %280 [2:3, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %355 = stablehlo.reshape %354 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %356 = stablehlo.dynamic_update_slice %348, %355, %14, %10, %350, %9, %9 : (tensor<4x1x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x256x1x4xf32>
    %357 = stablehlo.slice %arg39 [3:4] : (tensor<4xi32>) -> tensor<1xi32>
    %358 = stablehlo.reshape %357 : (tensor<1xi32>) -> tensor<i32>
    %359 = stablehlo.slice %332 [3:4, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %360 = stablehlo.reshape %359 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %361 = stablehlo.dynamic_update_slice %353, %360, %15, %10, %358, %9, %9 : (tensor<4x1x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x256x1x4xf32>
    %362 = stablehlo.slice %280 [3:4, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %363 = stablehlo.reshape %362 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %364 = stablehlo.dynamic_update_slice %356, %363, %15, %10, %358, %9, %9 : (tensor<4x1x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x256x1x4xf32>
    %365 = stablehlo.slice %361 [0:4, 0:1, 0:256, 0:1, 0:4] : (tensor<4x1x256x1x4xf32>) -> tensor<4x1x256x1x4xf32>
    %366 = stablehlo.reshape %365 : (tensor<4x1x256x1x4xf32>) -> tensor<4x256x1x4xf32>
    %367 = stablehlo.slice %364 [0:4, 0:1, 0:256, 0:1, 0:4] : (tensor<4x1x256x1x4xf32>) -> tensor<4x1x256x1x4xf32>
    %368 = stablehlo.reshape %367 : (tensor<4x1x256x1x4xf32>) -> tensor<4x256x1x4xf32>
    %369 = stablehlo.reshape %320 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %370 = stablehlo.dot_general %369, %366, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [3] : (tensor<4x1x2x4xf32>, tensor<4x256x1x4xf32>) -> tensor<4x1x2x256xf32>
    %371 = stablehlo.reshape %370 : (tensor<4x1x2x256xf32>) -> tensor<4x2x256xf32>
    %372 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<4x2x256xf32>
    %373 = stablehlo.multiply %371, %372 : tensor<4x2x256xf32>
    %374 = stablehlo.broadcast_in_dim %27, dims = [0, 2] : (tensor<4x256xf32>) -> tensor<4x2x256xf32>
    %375 = stablehlo.add %373, %374 : tensor<4x2x256xf32>
    %376 = stablehlo.reduce(%375 init: %4) applies stablehlo.maximum across dimensions = [2] : (tensor<4x2x256xf32>, tensor<f32>) -> tensor<4x2xf32>
    %377 = stablehlo.broadcast_in_dim %376, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x256xf32>
    %378 = stablehlo.subtract %375, %377 : tensor<4x2x256xf32>
    %379 = stablehlo.exponential %378 : tensor<4x2x256xf32>
    %380 = stablehlo.reduce(%379 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<4x2x256xf32>, tensor<f32>) -> tensor<4x2xf32>
    %381 = stablehlo.broadcast_in_dim %380, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x256xf32>
    %382 = stablehlo.divide %379, %381 : tensor<4x2x256xf32>
    %383 = stablehlo.reshape %382 : (tensor<4x2x256xf32>) -> tensor<4x1x2x256xf32>
    %384 = stablehlo.dot_general %383, %368, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [1] : (tensor<4x1x2x256xf32>, tensor<4x256x1x4xf32>) -> tensor<4x1x2x4xf32>
    %385 = stablehlo.reshape %384 : (tensor<4x1x2x4xf32>) -> tensor<4x2x4xf32>
    %386 = stablehlo.reshape %385 : (tensor<4x2x4xf32>) -> tensor<4x8xf32>
    %387 = stablehlo.reshape %276 : (tensor<4x2x4xf32>) -> tensor<4x8xf32>
    %388 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %389 = stablehlo.negate %387 : tensor<4x8xf32>
    %390 = stablehlo.exponential %389 : tensor<4x8xf32>
    %391 = stablehlo.add %388, %390 : tensor<4x8xf32>
    %392 = stablehlo.divide %388, %391 : tensor<4x8xf32>
    %393 = stablehlo.multiply %386, %392 : tensor<4x8xf32>
    %394 = stablehlo.dot_general %393, %arg25, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %395 = stablehlo.add %259, %394 : tensor<4x8xf32>
    %396 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %397 = stablehlo.add %arg23, %396 : tensor<8xf32>
    %398 = stablehlo.multiply %395, %395 : tensor<4x8xf32>
    %399 = stablehlo.reduce(%398 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %400 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %401 = stablehlo.divide %399, %400 : tensor<4xf32>
    %402 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %403 = stablehlo.add %401, %402 : tensor<4xf32>
    %404 = stablehlo.rsqrt %403 : tensor<4xf32>
    %405 = stablehlo.broadcast_in_dim %404, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %406 = stablehlo.multiply %395, %405 : tensor<4x8xf32>
    %407 = stablehlo.broadcast_in_dim %397, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %408 = stablehlo.multiply %406, %407 : tensor<4x8xf32>
    %409 = stablehlo.dot_general %408, %arg30, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %410 = stablehlo.reduce(%409 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %411 = stablehlo.broadcast_in_dim %410, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %412 = stablehlo.subtract %409, %411 : tensor<4x4xf32>
    %413 = stablehlo.exponential %412 : tensor<4x4xf32>
    %414 = stablehlo.reduce(%413 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %415 = stablehlo.broadcast_in_dim %414, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %416 = stablehlo.divide %413, %415 : tensor<4x4xf32>
    %417 = stablehlo.iota dim = 0 : tensor<4xi32>
    %418 = stablehlo.broadcast_in_dim %417, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %419 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %420 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %421 = stablehlo.constant dense<0> : tensor<i32>
    %422 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %423 = stablehlo.iota dim = 1 : tensor<4x4xi32>
    %424:2 = stablehlo.reduce(%416 init: %422), (%423 init: %421) across dimensions = [1] : (tensor<4x4xf32>, tensor<4x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %425 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %426 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %427 = stablehlo.or %425, %426 : tensor<i1>
      %428 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %429 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %430 = stablehlo.and %428, %429 : tensor<i1>
      %431 = stablehlo.or %427, %430 : tensor<i1>
      %432 = stablehlo.select %427, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %433 = stablehlo.select %431, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %432, %433 : tensor<f32>, tensor<i32>
    }
    %434 = stablehlo.broadcast_in_dim %424#1, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %435 = stablehlo.compare EQ, %418, %434, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %436 = stablehlo.select %435, %416, %419 : tensor<4x4xi1>, tensor<4x4xf32>
    %437 = stablehlo.reduce(%436 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %438 = stablehlo.select %435, %420, %416 : tensor<4x4xi1>, tensor<4x4xf32>
    %439 = stablehlo.constant dense<0> : tensor<i32>
    %440 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %441 = stablehlo.iota dim = 1 : tensor<4x4xi32>
    %442:2 = stablehlo.reduce(%438 init: %440), (%441 init: %439) across dimensions = [1] : (tensor<4x4xf32>, tensor<4x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %443 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %444 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %445 = stablehlo.or %443, %444 : tensor<i1>
      %446 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %447 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %448 = stablehlo.and %446, %447 : tensor<i1>
      %449 = stablehlo.or %445, %448 : tensor<i1>
      %450 = stablehlo.select %445, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %451 = stablehlo.select %449, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %450, %451 : tensor<f32>, tensor<i32>
    }
    %452 = stablehlo.broadcast_in_dim %442#1, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %453 = stablehlo.compare EQ, %418, %452, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %454 = stablehlo.select %453, %438, %419 : tensor<4x4xi1>, tensor<4x4xf32>
    %455 = stablehlo.reduce(%454 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %456 = stablehlo.select %453, %420, %438 : tensor<4x4xi1>, tensor<4x4xf32>
    %457 = stablehlo.add %437, %455 : tensor<4xf32>
    %458 = stablehlo.divide %437, %457 : tensor<4xf32>
    %459 = stablehlo.divide %455, %457 : tensor<4xf32>
    %460 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %461 = stablehlo.broadcast_in_dim %458, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %462 = stablehlo.select %435, %461, %419 : tensor<4x4xi1>, tensor<4x4xf32>
    %463 = stablehlo.add %460, %462 : tensor<4x4xf32>
    %464 = stablehlo.broadcast_in_dim %459, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %465 = stablehlo.select %453, %464, %419 : tensor<4x4xi1>, tensor<4x4xf32>
    %466 = stablehlo.add %463, %465 : tensor<4x4xf32>
    %467 = stablehlo.broadcast_in_dim %408, dims = [1, 2] : (tensor<4x8xf32>) -> tensor<4x4x8xf32>
    %468 = stablehlo.dot_general %467, %arg31, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x4x8xf32>, tensor<4x6x8xf32>) -> tensor<4x4x6xf32>
    %469 = stablehlo.dot_general %467, %arg32, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x4x8xf32>, tensor<4x6x8xf32>) -> tensor<4x4x6xf32>
    %470 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x4x6xf32>
    %471 = stablehlo.negate %468 : tensor<4x4x6xf32>
    %472 = stablehlo.exponential %471 : tensor<4x4x6xf32>
    %473 = stablehlo.add %470, %472 : tensor<4x4x6xf32>
    %474 = stablehlo.divide %470, %473 : tensor<4x4x6xf32>
    %475 = stablehlo.multiply %468, %474 : tensor<4x4x6xf32>
    %476 = stablehlo.multiply %475, %469 : tensor<4x4x6xf32>
    %477 = stablehlo.dot_general %476, %arg33, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x4x6xf32>, tensor<4x8x6xf32>) -> tensor<4x4x8xf32>
    %478 = stablehlo.dot_general %466, %477, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4x8xf32>) -> tensor<4x8xf32>
    %479 = stablehlo.dot_general %408, %arg34, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<6x8xf32>) -> tensor<4x6xf32>
    %480 = stablehlo.dot_general %408, %arg35, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<6x8xf32>) -> tensor<4x6xf32>
    %481 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %482 = stablehlo.negate %479 : tensor<4x6xf32>
    %483 = stablehlo.exponential %482 : tensor<4x6xf32>
    %484 = stablehlo.add %481, %483 : tensor<4x6xf32>
    %485 = stablehlo.divide %481, %484 : tensor<4x6xf32>
    %486 = stablehlo.multiply %479, %485 : tensor<4x6xf32>
    %487 = stablehlo.multiply %486, %480 : tensor<4x6xf32>
    %488 = stablehlo.dot_general %487, %arg36, contracting_dims = [1] x [1] : (tensor<4x6xf32>, tensor<8x6xf32>) -> tensor<4x8xf32>
    %489 = stablehlo.dot_general %408, %arg37, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<1x8xf32>) -> tensor<4x1xf32>
    %490 = stablehlo.reshape %489 : (tensor<4x1xf32>) -> tensor<4xf32>
    %491 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %492 = stablehlo.negate %490 : tensor<4xf32>
    %493 = stablehlo.exponential %492 : tensor<4xf32>
    %494 = stablehlo.add %491, %493 : tensor<4xf32>
    %495 = stablehlo.divide %491, %494 : tensor<4xf32>
    %496 = stablehlo.broadcast_in_dim %495, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %497 = stablehlo.multiply %488, %496 : tensor<4x8xf32>
    %498 = stablehlo.add %478, %497 : tensor<4x8xf32>
    %499 = stablehlo.add %395, %498 : tensor<4x8xf32>
    %500 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %501 = stablehlo.add %arg1, %500 : tensor<8xf32>
    %502 = stablehlo.multiply %499, %499 : tensor<4x8xf32>
    %503 = stablehlo.reduce(%502 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %504 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %505 = stablehlo.divide %503, %504 : tensor<4xf32>
    %506 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %507 = stablehlo.add %505, %506 : tensor<4xf32>
    %508 = stablehlo.rsqrt %507 : tensor<4xf32>
    %509 = stablehlo.broadcast_in_dim %508, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %510 = stablehlo.multiply %499, %509 : tensor<4x8xf32>
    %511 = stablehlo.broadcast_in_dim %501, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %512 = stablehlo.multiply %510, %511 : tensor<4x8xf32>
    %513 = stablehlo.dot_general %512, %arg2, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<10x8xf32>) -> tensor<4x10xf32>
    %514 = stablehlo.constant dense<0> : tensor<i32>
    %515 = stablehlo.constant dense<0> : tensor<i32>
    %516 = stablehlo.reshape %130 : (tensor<4x2x4x4xf32>) -> tensor<4x1x2x4x4xf32>
    %517 = stablehlo.reshape %62 : (tensor<4x3x16xf32>) -> tensor<4x1x3x16xf32>
    %518 = stablehlo.dynamic_update_slice %arg43, %516, %514, %515, %514, %514, %514 : (tensor<4x1x2x4x4xf32>, tensor<4x1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x2x4x4xf32>
    %519 = stablehlo.dynamic_update_slice %arg44, %517, %514, %515, %514, %514 : (tensor<4x1x3x16xf32>, tensor<4x1x3x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x1x3x16xf32>
    return %513, %361, %364, %518, %519 : tensor<4x10xf32>, tensor<4x1x256x1x4xf32>, tensor<4x1x256x1x4xf32>, tensor<4x1x2x4x4xf32>, tensor<4x1x3x16xf32>
  }
}
