module @prefill {
  func.func public @main(%arg0: tensor<10x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<10x8xf32> loc("params['lm_head']"), %arg3: tensor<8xf32> loc("params['layers'][0]['in_ln']"), %arg4: tensor<8xf32> loc("params['layers'][0]['post_ln']"), %arg5: tensor<4x8xf32> loc("params['layers'][0]['moe_router']"), %arg6: tensor<4x6x8xf32> loc("params['layers'][0]['moe_gate']"), %arg7: tensor<4x6x8xf32> loc("params['layers'][0]['moe_up']"), %arg8: tensor<4x8x6xf32> loc("params['layers'][0]['moe_down']"), %arg9: tensor<6x8xf32> loc("params['layers'][0]['moe_shared_gate']"), %arg10: tensor<6x8xf32> loc("params['layers'][0]['moe_shared_up']"), %arg11: tensor<8x6xf32> loc("params['layers'][0]['moe_shared_down']"), %arg12: tensor<1x8xf32> loc("params['layers'][0]['moe_shared_expert_gate']"), %arg13: tensor<16x8xf32> loc("params['layers'][0]['linear_attn.in_proj_qkv']"), %arg14: tensor<8x8xf32> loc("params['layers'][0]['linear_attn.in_proj_z']"), %arg15: tensor<2x8xf32> loc("params['layers'][0]['linear_attn.in_proj_b']"), %arg16: tensor<2x8xf32> loc("params['layers'][0]['linear_attn.in_proj_a']"), %arg17: tensor<16x1x4xf32> loc("params['layers'][0]['linear_attn.conv1d.weight']"), %arg18: tensor<2xf32> loc("params['layers'][0]['linear_attn.dt_bias']"), %arg19: tensor<2xf32> loc("params['layers'][0]['linear_attn.A_log']"), %arg20: tensor<4xf32> loc("params['layers'][0]['linear_attn.norm.weight']"), %arg21: tensor<8x8xf32> loc("params['layers'][0]['linear_attn.out_proj']"), %arg22: tensor<8xf32> loc("params['layers'][1]['in_ln']"), %arg23: tensor<8xf32> loc("params['layers'][1]['post_ln']"), %arg24: tensor<4x8xf32> loc("params['layers'][1]['wk']"), %arg25: tensor<8x8xf32> loc("params['layers'][1]['wo']"), %arg26: tensor<16x8xf32> loc("params['layers'][1]['wq']"), %arg27: tensor<4x8xf32> loc("params['layers'][1]['wv']"), %arg28: tensor<4xf32> loc("params['layers'][1]['q_norm']"), %arg29: tensor<4xf32> loc("params['layers'][1]['k_norm']"), %arg30: tensor<4x8xf32> loc("params['layers'][1]['moe_router']"), %arg31: tensor<4x6x8xf32> loc("params['layers'][1]['moe_gate']"), %arg32: tensor<4x6x8xf32> loc("params['layers'][1]['moe_up']"), %arg33: tensor<4x8x6xf32> loc("params['layers'][1]['moe_down']"), %arg34: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_gate']"), %arg35: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_up']"), %arg36: tensor<8x6xf32> loc("params['layers'][1]['moe_shared_down']"), %arg37: tensor<1x8xf32> loc("params['layers'][1]['moe_shared_expert_gate']"), %arg38: tensor<256xi32> loc("tokens"), %arg39: tensor<256xi32> loc("positions"), %arg40: tensor<i32> loc("real_len"), %arg41: tensor<1x2x4x4xf32> loc("delta_s"), %arg42: tensor<1x3x16xf32> loc("delta_conv")) -> (tensor<i32>, tensor<1x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<1x2x4x4xf32>, tensor<1x3x16xf32>) {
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
    %12 = stablehlo.reshape %arg38 : (tensor<256xi32>) -> tensor<256x1xi32>
    %13 = "stablehlo.gather"(%arg0, %12) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<256x1xi32>) -> tensor<256x8xf32>
    %14 = stablehlo.reshape %arg39 : (tensor<256xi32>) -> tensor<256x1xi32>
    %15 = "stablehlo.gather"(%0, %14) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<256x2xf32>, tensor<256x1xi32>) -> tensor<256x2xf32>
    %16 = "stablehlo.gather"(%1, %14) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<256x2xf32>, tensor<256x1xi32>) -> tensor<256x2xf32>
    %17 = stablehlo.iota dim = 0 : tensor<256xi32>
    %18 = stablehlo.broadcast_in_dim %17, dims = [0] : (tensor<256xi32>) -> tensor<256x256xi32>
    %19 = stablehlo.iota dim = 0 : tensor<256xi32>
    %20 = stablehlo.broadcast_in_dim %19, dims = [1] : (tensor<256xi32>) -> tensor<256x256xi32>
    %21 = stablehlo.compare LE, %20, %18, SIGNED : (tensor<256x256xi32>, tensor<256x256xi32>) -> tensor<256x256xi1>
    %22 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x256xf32>
    %23 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<256x256xf32>
    %24 = stablehlo.select %21, %22, %23 : tensor<256x256xi1>, tensor<256x256xf32>
    %25 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x256x1x4xf32>
    %26 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<1x256x1x4xf32>
    %27 = stablehlo.slice %arg41 [0:1, 0:2, 0:4, 0:4] : (tensor<1x2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %28 = stablehlo.slice %arg42 [0:1, 0:3, 0:16] : (tensor<1x3x16xf32>) -> tensor<1x3x16xf32>
    %29 = stablehlo.reshape %27 : (tensor<1x2x4x4xf32>) -> tensor<2x4x4xf32>
    %30 = stablehlo.reshape %28 : (tensor<1x3x16xf32>) -> tensor<3x16xf32>
    %31 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %32 = stablehlo.add %arg3, %31 : tensor<8xf32>
    %33 = stablehlo.multiply %13, %13 : tensor<256x8xf32>
    %34 = stablehlo.reduce(%33 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %35 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %36 = stablehlo.divide %34, %35 : tensor<256xf32>
    %37 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %38 = stablehlo.add %36, %37 : tensor<256xf32>
    %39 = stablehlo.rsqrt %38 : tensor<256xf32>
    %40 = stablehlo.broadcast_in_dim %39, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %41 = stablehlo.multiply %13, %40 : tensor<256x8xf32>
    %42 = stablehlo.broadcast_in_dim %32, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %43 = stablehlo.multiply %41, %42 : tensor<256x8xf32>
    %44 = stablehlo.dot_general %43, %arg13, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %45 = stablehlo.dot_general %43, %arg14, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %46 = stablehlo.dot_general %43, %arg15, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %47 = stablehlo.dot_general %43, %arg16, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<2x8xf32>) -> tensor<256x2xf32>
    %48 = stablehlo.slice %44 [0:256, 0:4] : (tensor<256x16xf32>) -> tensor<256x4xf32>
    %49 = stablehlo.slice %44 [0:256, 4:8] : (tensor<256x16xf32>) -> tensor<256x4xf32>
    %50 = stablehlo.slice %44 [0:256, 8:16] : (tensor<256x16xf32>) -> tensor<256x8xf32>
    %51 = stablehlo.concatenate %48, %49, dim = 1 : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x8xf32>
    %52 = stablehlo.concatenate %51, %50, dim = 1 : (tensor<256x8xf32>, tensor<256x8xf32>) -> tensor<256x16xf32>
    %53 = stablehlo.concatenate %30, %52, dim = 0 : (tensor<3x16xf32>, tensor<256x16xf32>) -> tensor<259x16xf32>
    %54 = stablehlo.reshape %arg17 : (tensor<16x1x4xf32>) -> tensor<16x4xf32>
    %55 = stablehlo.slice %53 [0:256, 0:16] : (tensor<259x16xf32>) -> tensor<256x16xf32>
    %56 = stablehlo.slice %54 [0:16, 0:1] : (tensor<16x4xf32>) -> tensor<16x1xf32>
    %57 = stablehlo.reshape %56 : (tensor<16x1xf32>) -> tensor<16xf32>
    %58 = stablehlo.broadcast_in_dim %57, dims = [1] : (tensor<16xf32>) -> tensor<256x16xf32>
    %59 = stablehlo.multiply %55, %58 : tensor<256x16xf32>
    %60 = stablehlo.slice %53 [1:257, 0:16] : (tensor<259x16xf32>) -> tensor<256x16xf32>
    %61 = stablehlo.slice %54 [0:16, 1:2] : (tensor<16x4xf32>) -> tensor<16x1xf32>
    %62 = stablehlo.reshape %61 : (tensor<16x1xf32>) -> tensor<16xf32>
    %63 = stablehlo.broadcast_in_dim %62, dims = [1] : (tensor<16xf32>) -> tensor<256x16xf32>
    %64 = stablehlo.multiply %60, %63 : tensor<256x16xf32>
    %65 = stablehlo.add %59, %64 : tensor<256x16xf32>
    %66 = stablehlo.slice %53 [2:258, 0:16] : (tensor<259x16xf32>) -> tensor<256x16xf32>
    %67 = stablehlo.slice %54 [0:16, 2:3] : (tensor<16x4xf32>) -> tensor<16x1xf32>
    %68 = stablehlo.reshape %67 : (tensor<16x1xf32>) -> tensor<16xf32>
    %69 = stablehlo.broadcast_in_dim %68, dims = [1] : (tensor<16xf32>) -> tensor<256x16xf32>
    %70 = stablehlo.multiply %66, %69 : tensor<256x16xf32>
    %71 = stablehlo.add %65, %70 : tensor<256x16xf32>
    %72 = stablehlo.slice %53 [3:259, 0:16] : (tensor<259x16xf32>) -> tensor<256x16xf32>
    %73 = stablehlo.slice %54 [0:16, 3:4] : (tensor<16x4xf32>) -> tensor<16x1xf32>
    %74 = stablehlo.reshape %73 : (tensor<16x1xf32>) -> tensor<16xf32>
    %75 = stablehlo.broadcast_in_dim %74, dims = [1] : (tensor<16xf32>) -> tensor<256x16xf32>
    %76 = stablehlo.multiply %72, %75 : tensor<256x16xf32>
    %77 = stablehlo.add %71, %76 : tensor<256x16xf32>
    %78 = stablehlo.constant dense<0> : tensor<i32>
    %79 = stablehlo.dynamic_slice %53, %arg40, %78, sizes = [3, 16] : (tensor<259x16xf32>, tensor<i32>, tensor<i32>) -> tensor<3x16xf32>
    %80 = stablehlo.negate %77 : tensor<256x16xf32>
    %81 = stablehlo.exponential %80 : tensor<256x16xf32>
    %82 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %83 = stablehlo.broadcast_in_dim %82, dims = [] : (tensor<f32>) -> tensor<256x16xf32>
    %84 = stablehlo.add %83, %81 : tensor<256x16xf32>
    %85 = stablehlo.divide %83, %84 : tensor<256x16xf32>
    %86 = stablehlo.multiply %77, %85 : tensor<256x16xf32>
    %87 = stablehlo.slice %86 [0:256, 0:4] : (tensor<256x16xf32>) -> tensor<256x4xf32>
    %88 = stablehlo.slice %86 [0:256, 4:8] : (tensor<256x16xf32>) -> tensor<256x4xf32>
    %89 = stablehlo.slice %86 [0:256, 8:16] : (tensor<256x16xf32>) -> tensor<256x8xf32>
    %90 = stablehlo.reshape %87 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %91 = stablehlo.reshape %88 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %92 = stablehlo.reshape %89 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %93 = stablehlo.broadcast_in_dim %90, dims = [0, 1, 3] : (tensor<256x1x4xf32>) -> tensor<256x1x2x4xf32>
    %94 = stablehlo.reshape %93 : (tensor<256x1x2x4xf32>) -> tensor<256x2x4xf32>
    %95 = stablehlo.broadcast_in_dim %91, dims = [0, 1, 3] : (tensor<256x1x4xf32>) -> tensor<256x1x2x4xf32>
    %96 = stablehlo.reshape %95 : (tensor<256x1x2x4xf32>) -> tensor<256x2x4xf32>
    %97 = stablehlo.broadcast_in_dim %arg18, dims = [1] : (tensor<2xf32>) -> tensor<256x2xf32>
    %98 = stablehlo.add %47, %97 : tensor<256x2xf32>
    %99 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %100 = stablehlo.broadcast_in_dim %99, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %101 = stablehlo.maximum %98, %100 : tensor<256x2xf32>
    %102 = stablehlo.abs %98 : tensor<256x2xf32>
    %103 = stablehlo.negate %102 : tensor<256x2xf32>
    %104 = stablehlo.exponential %103 : tensor<256x2xf32>
    %105 = stablehlo.log_plus_one %104 : tensor<256x2xf32>
    %106 = stablehlo.add %101, %105 : tensor<256x2xf32>
    %107 = stablehlo.exponential %arg19 : tensor<2xf32>
    %108 = stablehlo.broadcast_in_dim %107, dims = [1] : (tensor<2xf32>) -> tensor<256x2xf32>
    %109 = stablehlo.multiply %108, %106 : tensor<256x2xf32>
    %110 = stablehlo.negate %109 : tensor<256x2xf32>
    %111 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %112 = stablehlo.negate %46 : tensor<256x2xf32>
    %113 = stablehlo.exponential %112 : tensor<256x2xf32>
    %114 = stablehlo.add %111, %113 : tensor<256x2xf32>
    %115 = stablehlo.divide %111, %114 : tensor<256x2xf32>
    %116 = stablehlo.multiply %94, %94 : tensor<256x2x4xf32>
    %117 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %118 = stablehlo.reduce(%116 init: %117) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %119 = stablehlo.constant dense<0x358637BD> : tensor<f32>
    %120 = stablehlo.broadcast_in_dim %119, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %121 = stablehlo.add %118, %120 : tensor<256x2xf32>
    %122 = stablehlo.rsqrt %121 : tensor<256x2xf32>
    %123 = stablehlo.broadcast_in_dim %122, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %124 = stablehlo.multiply %94, %123 : tensor<256x2x4xf32>
    %125 = stablehlo.multiply %96, %96 : tensor<256x2x4xf32>
    %126 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %127 = stablehlo.reduce(%125 init: %126) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %128 = stablehlo.constant dense<0x358637BD> : tensor<f32>
    %129 = stablehlo.broadcast_in_dim %128, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %130 = stablehlo.add %127, %129 : tensor<256x2xf32>
    %131 = stablehlo.rsqrt %130 : tensor<256x2xf32>
    %132 = stablehlo.broadcast_in_dim %131, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %133 = stablehlo.multiply %96, %132 : tensor<256x2x4xf32>
    %134 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %135 = stablehlo.broadcast_in_dim %134, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %136 = stablehlo.multiply %124, %135 : tensor<256x2x4xf32>
    %137 = stablehlo.iota dim = 0 : tensor<256xi32>
    %138 = stablehlo.broadcast_in_dim %arg40, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %139 = stablehlo.compare LT, %137, %138, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %140 = stablehlo.broadcast_in_dim %139, dims = [0] : (tensor<256xi1>) -> tensor<256x2x4xi1>
    %141 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %142 = stablehlo.broadcast_in_dim %141, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %143 = stablehlo.select %140, %136, %142 : tensor<256x2x4xi1>, tensor<256x2x4xf32>
    %144 = stablehlo.broadcast_in_dim %139, dims = [0] : (tensor<256xi1>) -> tensor<256x2x4xi1>
    %145 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %146 = stablehlo.broadcast_in_dim %145, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %147 = stablehlo.select %144, %133, %146 : tensor<256x2x4xi1>, tensor<256x2x4xf32>
    %148 = stablehlo.broadcast_in_dim %139, dims = [0] : (tensor<256xi1>) -> tensor<256x2x4xi1>
    %149 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %150 = stablehlo.broadcast_in_dim %149, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %151 = stablehlo.select %148, %92, %150 : tensor<256x2x4xi1>, tensor<256x2x4xf32>
    %152 = stablehlo.broadcast_in_dim %139, dims = [0] : (tensor<256xi1>) -> tensor<256x2xi1>
    %153 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %154 = stablehlo.broadcast_in_dim %153, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %155 = stablehlo.select %152, %110, %154 : tensor<256x2xi1>, tensor<256x2xf32>
    %156 = stablehlo.broadcast_in_dim %139, dims = [0] : (tensor<256xi1>) -> tensor<256x2xi1>
    %157 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %158 = stablehlo.broadcast_in_dim %157, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %159 = stablehlo.select %156, %115, %158 : tensor<256x2xi1>, tensor<256x2xf32>
    %160 = stablehlo.reshape %143 : (tensor<256x2x4xf32>) -> tensor<4x64x2x4xf32>
    %161 = stablehlo.transpose %160, dims = [0, 2, 1, 3] : (tensor<4x64x2x4xf32>) -> tensor<4x2x64x4xf32>
    %162 = stablehlo.reshape %147 : (tensor<256x2x4xf32>) -> tensor<4x64x2x4xf32>
    %163 = stablehlo.transpose %162, dims = [0, 2, 1, 3] : (tensor<4x64x2x4xf32>) -> tensor<4x2x64x4xf32>
    %164 = stablehlo.reshape %151 : (tensor<256x2x4xf32>) -> tensor<4x64x2x4xf32>
    %165 = stablehlo.transpose %164, dims = [0, 2, 1, 3] : (tensor<4x64x2x4xf32>) -> tensor<4x2x64x4xf32>
    %166 = stablehlo.reshape %159 : (tensor<256x2xf32>) -> tensor<4x64x2xf32>
    %167 = stablehlo.transpose %166, dims = [0, 2, 1] : (tensor<4x64x2xf32>) -> tensor<4x2x64xf32>
    %168 = stablehlo.reshape %155 : (tensor<256x2xf32>) -> tensor<4x64x2xf32>
    %169 = stablehlo.transpose %168, dims = [0, 2, 1] : (tensor<4x64x2xf32>) -> tensor<4x2x64xf32>
    %170 = stablehlo.slice %169 [0:4, 0:2, 0:63] : (tensor<4x2x64xf32>) -> tensor<4x2x63xf32>
    %171 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %172 = "stablehlo.pad"(%170, %171) {edge_padding_low = array<i64: 0, 0, 1>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x63xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %173 = stablehlo.add %169, %172 : tensor<4x2x64xf32>
    %174 = stablehlo.slice %173 [0:4, 0:2, 0:62] : (tensor<4x2x64xf32>) -> tensor<4x2x62xf32>
    %175 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %176 = "stablehlo.pad"(%174, %175) {edge_padding_low = array<i64: 0, 0, 2>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x62xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %177 = stablehlo.add %173, %176 : tensor<4x2x64xf32>
    %178 = stablehlo.slice %177 [0:4, 0:2, 0:60] : (tensor<4x2x64xf32>) -> tensor<4x2x60xf32>
    %179 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %180 = "stablehlo.pad"(%178, %179) {edge_padding_low = array<i64: 0, 0, 4>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x60xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %181 = stablehlo.add %177, %180 : tensor<4x2x64xf32>
    %182 = stablehlo.slice %181 [0:4, 0:2, 0:56] : (tensor<4x2x64xf32>) -> tensor<4x2x56xf32>
    %183 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %184 = "stablehlo.pad"(%182, %183) {edge_padding_low = array<i64: 0, 0, 8>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x56xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %185 = stablehlo.add %181, %184 : tensor<4x2x64xf32>
    %186 = stablehlo.slice %185 [0:4, 0:2, 0:48] : (tensor<4x2x64xf32>) -> tensor<4x2x48xf32>
    %187 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %188 = "stablehlo.pad"(%186, %187) {edge_padding_low = array<i64: 0, 0, 16>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x48xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %189 = stablehlo.add %185, %188 : tensor<4x2x64xf32>
    %190 = stablehlo.slice %189 [0:4, 0:2, 0:32] : (tensor<4x2x64xf32>) -> tensor<4x2x32xf32>
    %191 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %192 = "stablehlo.pad"(%190, %191) {edge_padding_low = array<i64: 0, 0, 32>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x32xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %193 = stablehlo.add %189, %192 : tensor<4x2x64xf32>
    %194 = stablehlo.exponential %193 : tensor<4x2x64xf32>
    %195 = stablehlo.slice %193 [0:4, 0:2, 63:64] : (tensor<4x2x64xf32>) -> tensor<4x2x1xf32>
    %196 = stablehlo.broadcast_in_dim %193, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x64xf32>
    %197 = stablehlo.broadcast_in_dim %193, dims = [0, 1, 3] : (tensor<4x2x64xf32>) -> tensor<4x2x64x64xf32>
    %198 = stablehlo.subtract %196, %197 : tensor<4x2x64x64xf32>
    %199 = stablehlo.iota dim = 0 : tensor<64xi32>
    %200 = stablehlo.broadcast_in_dim %199, dims = [2] : (tensor<64xi32>) -> tensor<4x2x64x64xi32>
    %201 = stablehlo.iota dim = 0 : tensor<64xi32>
    %202 = stablehlo.broadcast_in_dim %201, dims = [3] : (tensor<64xi32>) -> tensor<4x2x64x64xi32>
    %203 = stablehlo.compare GE, %200, %202, SIGNED : (tensor<4x2x64x64xi32>, tensor<4x2x64x64xi32>) -> tensor<4x2x64x64xi1>
    %204 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %205 = stablehlo.broadcast_in_dim %204, dims = [] : (tensor<f32>) -> tensor<4x2x64x64xf32>
    %206 = stablehlo.select %203, %198, %205 : tensor<4x2x64x64xi1>, tensor<4x2x64x64xf32>
    %207 = stablehlo.exponential %206 : tensor<4x2x64x64xf32>
    %208 = stablehlo.select %203, %207, %205 : tensor<4x2x64x64xi1>, tensor<4x2x64x64xf32>
    %209 = stablehlo.dot_general %163, %163, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<4x2x64x4xf32>, tensor<4x2x64x4xf32>) -> tensor<4x2x64x64xf32>
    %210 = stablehlo.dot_general %161, %163, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<4x2x64x4xf32>, tensor<4x2x64x4xf32>) -> tensor<4x2x64x64xf32>
    %211 = stablehlo.multiply %209, %208 : tensor<4x2x64x64xf32>
    %212 = stablehlo.multiply %210, %208 : tensor<4x2x64x64xf32>
    %213 = stablehlo.iota dim = 0 : tensor<64xi32>
    %214 = stablehlo.broadcast_in_dim %213, dims = [2] : (tensor<64xi32>) -> tensor<4x2x64x64xi32>
    %215 = stablehlo.iota dim = 0 : tensor<64xi32>
    %216 = stablehlo.broadcast_in_dim %215, dims = [3] : (tensor<64xi32>) -> tensor<4x2x64x64xi32>
    %217 = stablehlo.compare GT, %214, %216, SIGNED : (tensor<4x2x64x64xi32>, tensor<4x2x64x64xi32>) -> tensor<4x2x64x64xi1>
    %218 = stablehlo.convert %217 : (tensor<4x2x64x64xi1>) -> tensor<4x2x64x64xf32>
    %219 = stablehlo.broadcast_in_dim %167, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x64xf32>
    %220 = stablehlo.multiply %219, %211 : tensor<4x2x64x64xf32>
    %221 = stablehlo.multiply %220, %218 : tensor<4x2x64x64xf32>
    %222 = stablehlo.broadcast_in_dim %167, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x1xf32>
    %223 = stablehlo.broadcast_in_dim %222, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x4xf32>
    %224 = stablehlo.multiply %223, %165 : tensor<4x2x64x4xf32>
    %225 = stablehlo.broadcast_in_dim %222, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x4xf32>
    %226 = stablehlo.broadcast_in_dim %194, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x4xf32>
    %227 = stablehlo.multiply %226, %163 : tensor<4x2x64x4xf32>
    %228 = stablehlo.multiply %225, %227 : tensor<4x2x64x4xf32>
    %229 = stablehlo.concatenate %224, %228, dim = 3 : (tensor<4x2x64x4xf32>, tensor<4x2x64x4xf32>) -> tensor<4x2x64x8xf32>
    %230 = stablehlo.slice %229 [0:4, 0:2, 0:1, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %231 = stablehlo.slice %221 [0:4, 0:2, 0:64, 0:1] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %232 = stablehlo.broadcast_in_dim %230, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %233 = stablehlo.broadcast_in_dim %231, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %234 = stablehlo.multiply %233, %232 : tensor<4x2x64x8xf32>
    %235 = stablehlo.subtract %229, %234 : tensor<4x2x64x8xf32>
    %236 = stablehlo.slice %235 [0:4, 0:2, 1:2, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %237 = stablehlo.slice %221 [0:4, 0:2, 0:64, 1:2] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %238 = stablehlo.broadcast_in_dim %236, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %239 = stablehlo.broadcast_in_dim %237, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %240 = stablehlo.multiply %239, %238 : tensor<4x2x64x8xf32>
    %241 = stablehlo.subtract %235, %240 : tensor<4x2x64x8xf32>
    %242 = stablehlo.slice %241 [0:4, 0:2, 2:3, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %243 = stablehlo.slice %221 [0:4, 0:2, 0:64, 2:3] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %244 = stablehlo.broadcast_in_dim %242, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %245 = stablehlo.broadcast_in_dim %243, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %246 = stablehlo.multiply %245, %244 : tensor<4x2x64x8xf32>
    %247 = stablehlo.subtract %241, %246 : tensor<4x2x64x8xf32>
    %248 = stablehlo.slice %247 [0:4, 0:2, 3:4, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %249 = stablehlo.slice %221 [0:4, 0:2, 0:64, 3:4] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %250 = stablehlo.broadcast_in_dim %248, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %251 = stablehlo.broadcast_in_dim %249, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %252 = stablehlo.multiply %251, %250 : tensor<4x2x64x8xf32>
    %253 = stablehlo.subtract %247, %252 : tensor<4x2x64x8xf32>
    %254 = stablehlo.slice %253 [0:4, 0:2, 4:5, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %255 = stablehlo.slice %221 [0:4, 0:2, 0:64, 4:5] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %256 = stablehlo.broadcast_in_dim %254, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %257 = stablehlo.broadcast_in_dim %255, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %258 = stablehlo.multiply %257, %256 : tensor<4x2x64x8xf32>
    %259 = stablehlo.subtract %253, %258 : tensor<4x2x64x8xf32>
    %260 = stablehlo.slice %259 [0:4, 0:2, 5:6, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %261 = stablehlo.slice %221 [0:4, 0:2, 0:64, 5:6] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %262 = stablehlo.broadcast_in_dim %260, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %263 = stablehlo.broadcast_in_dim %261, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %264 = stablehlo.multiply %263, %262 : tensor<4x2x64x8xf32>
    %265 = stablehlo.subtract %259, %264 : tensor<4x2x64x8xf32>
    %266 = stablehlo.slice %265 [0:4, 0:2, 6:7, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %267 = stablehlo.slice %221 [0:4, 0:2, 0:64, 6:7] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %268 = stablehlo.broadcast_in_dim %266, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %269 = stablehlo.broadcast_in_dim %267, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %270 = stablehlo.multiply %269, %268 : tensor<4x2x64x8xf32>
    %271 = stablehlo.subtract %265, %270 : tensor<4x2x64x8xf32>
    %272 = stablehlo.slice %271 [0:4, 0:2, 7:8, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %273 = stablehlo.slice %221 [0:4, 0:2, 0:64, 7:8] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %274 = stablehlo.broadcast_in_dim %272, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %275 = stablehlo.broadcast_in_dim %273, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %276 = stablehlo.multiply %275, %274 : tensor<4x2x64x8xf32>
    %277 = stablehlo.subtract %271, %276 : tensor<4x2x64x8xf32>
    %278 = stablehlo.slice %277 [0:4, 0:2, 8:9, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %279 = stablehlo.slice %221 [0:4, 0:2, 0:64, 8:9] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %280 = stablehlo.broadcast_in_dim %278, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %281 = stablehlo.broadcast_in_dim %279, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %282 = stablehlo.multiply %281, %280 : tensor<4x2x64x8xf32>
    %283 = stablehlo.subtract %277, %282 : tensor<4x2x64x8xf32>
    %284 = stablehlo.slice %283 [0:4, 0:2, 9:10, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %285 = stablehlo.slice %221 [0:4, 0:2, 0:64, 9:10] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %286 = stablehlo.broadcast_in_dim %284, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %287 = stablehlo.broadcast_in_dim %285, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %288 = stablehlo.multiply %287, %286 : tensor<4x2x64x8xf32>
    %289 = stablehlo.subtract %283, %288 : tensor<4x2x64x8xf32>
    %290 = stablehlo.slice %289 [0:4, 0:2, 10:11, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %291 = stablehlo.slice %221 [0:4, 0:2, 0:64, 10:11] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %292 = stablehlo.broadcast_in_dim %290, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %293 = stablehlo.broadcast_in_dim %291, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %294 = stablehlo.multiply %293, %292 : tensor<4x2x64x8xf32>
    %295 = stablehlo.subtract %289, %294 : tensor<4x2x64x8xf32>
    %296 = stablehlo.slice %295 [0:4, 0:2, 11:12, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %297 = stablehlo.slice %221 [0:4, 0:2, 0:64, 11:12] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %298 = stablehlo.broadcast_in_dim %296, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %299 = stablehlo.broadcast_in_dim %297, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %300 = stablehlo.multiply %299, %298 : tensor<4x2x64x8xf32>
    %301 = stablehlo.subtract %295, %300 : tensor<4x2x64x8xf32>
    %302 = stablehlo.slice %301 [0:4, 0:2, 12:13, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %303 = stablehlo.slice %221 [0:4, 0:2, 0:64, 12:13] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %304 = stablehlo.broadcast_in_dim %302, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %305 = stablehlo.broadcast_in_dim %303, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %306 = stablehlo.multiply %305, %304 : tensor<4x2x64x8xf32>
    %307 = stablehlo.subtract %301, %306 : tensor<4x2x64x8xf32>
    %308 = stablehlo.slice %307 [0:4, 0:2, 13:14, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %309 = stablehlo.slice %221 [0:4, 0:2, 0:64, 13:14] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %310 = stablehlo.broadcast_in_dim %308, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %311 = stablehlo.broadcast_in_dim %309, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %312 = stablehlo.multiply %311, %310 : tensor<4x2x64x8xf32>
    %313 = stablehlo.subtract %307, %312 : tensor<4x2x64x8xf32>
    %314 = stablehlo.slice %313 [0:4, 0:2, 14:15, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %315 = stablehlo.slice %221 [0:4, 0:2, 0:64, 14:15] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %316 = stablehlo.broadcast_in_dim %314, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %317 = stablehlo.broadcast_in_dim %315, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %318 = stablehlo.multiply %317, %316 : tensor<4x2x64x8xf32>
    %319 = stablehlo.subtract %313, %318 : tensor<4x2x64x8xf32>
    %320 = stablehlo.slice %319 [0:4, 0:2, 15:16, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %321 = stablehlo.slice %221 [0:4, 0:2, 0:64, 15:16] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %322 = stablehlo.broadcast_in_dim %320, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %323 = stablehlo.broadcast_in_dim %321, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %324 = stablehlo.multiply %323, %322 : tensor<4x2x64x8xf32>
    %325 = stablehlo.subtract %319, %324 : tensor<4x2x64x8xf32>
    %326 = stablehlo.slice %325 [0:4, 0:2, 16:17, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %327 = stablehlo.slice %221 [0:4, 0:2, 0:64, 16:17] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %328 = stablehlo.broadcast_in_dim %326, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %329 = stablehlo.broadcast_in_dim %327, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %330 = stablehlo.multiply %329, %328 : tensor<4x2x64x8xf32>
    %331 = stablehlo.subtract %325, %330 : tensor<4x2x64x8xf32>
    %332 = stablehlo.slice %331 [0:4, 0:2, 17:18, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %333 = stablehlo.slice %221 [0:4, 0:2, 0:64, 17:18] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %334 = stablehlo.broadcast_in_dim %332, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %335 = stablehlo.broadcast_in_dim %333, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %336 = stablehlo.multiply %335, %334 : tensor<4x2x64x8xf32>
    %337 = stablehlo.subtract %331, %336 : tensor<4x2x64x8xf32>
    %338 = stablehlo.slice %337 [0:4, 0:2, 18:19, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %339 = stablehlo.slice %221 [0:4, 0:2, 0:64, 18:19] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %340 = stablehlo.broadcast_in_dim %338, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %341 = stablehlo.broadcast_in_dim %339, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %342 = stablehlo.multiply %341, %340 : tensor<4x2x64x8xf32>
    %343 = stablehlo.subtract %337, %342 : tensor<4x2x64x8xf32>
    %344 = stablehlo.slice %343 [0:4, 0:2, 19:20, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %345 = stablehlo.slice %221 [0:4, 0:2, 0:64, 19:20] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %346 = stablehlo.broadcast_in_dim %344, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %347 = stablehlo.broadcast_in_dim %345, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %348 = stablehlo.multiply %347, %346 : tensor<4x2x64x8xf32>
    %349 = stablehlo.subtract %343, %348 : tensor<4x2x64x8xf32>
    %350 = stablehlo.slice %349 [0:4, 0:2, 20:21, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %351 = stablehlo.slice %221 [0:4, 0:2, 0:64, 20:21] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %352 = stablehlo.broadcast_in_dim %350, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %353 = stablehlo.broadcast_in_dim %351, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %354 = stablehlo.multiply %353, %352 : tensor<4x2x64x8xf32>
    %355 = stablehlo.subtract %349, %354 : tensor<4x2x64x8xf32>
    %356 = stablehlo.slice %355 [0:4, 0:2, 21:22, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %357 = stablehlo.slice %221 [0:4, 0:2, 0:64, 21:22] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %358 = stablehlo.broadcast_in_dim %356, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %359 = stablehlo.broadcast_in_dim %357, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %360 = stablehlo.multiply %359, %358 : tensor<4x2x64x8xf32>
    %361 = stablehlo.subtract %355, %360 : tensor<4x2x64x8xf32>
    %362 = stablehlo.slice %361 [0:4, 0:2, 22:23, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %363 = stablehlo.slice %221 [0:4, 0:2, 0:64, 22:23] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %364 = stablehlo.broadcast_in_dim %362, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %365 = stablehlo.broadcast_in_dim %363, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %366 = stablehlo.multiply %365, %364 : tensor<4x2x64x8xf32>
    %367 = stablehlo.subtract %361, %366 : tensor<4x2x64x8xf32>
    %368 = stablehlo.slice %367 [0:4, 0:2, 23:24, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %369 = stablehlo.slice %221 [0:4, 0:2, 0:64, 23:24] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %370 = stablehlo.broadcast_in_dim %368, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %371 = stablehlo.broadcast_in_dim %369, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %372 = stablehlo.multiply %371, %370 : tensor<4x2x64x8xf32>
    %373 = stablehlo.subtract %367, %372 : tensor<4x2x64x8xf32>
    %374 = stablehlo.slice %373 [0:4, 0:2, 24:25, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %375 = stablehlo.slice %221 [0:4, 0:2, 0:64, 24:25] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %376 = stablehlo.broadcast_in_dim %374, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %377 = stablehlo.broadcast_in_dim %375, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %378 = stablehlo.multiply %377, %376 : tensor<4x2x64x8xf32>
    %379 = stablehlo.subtract %373, %378 : tensor<4x2x64x8xf32>
    %380 = stablehlo.slice %379 [0:4, 0:2, 25:26, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %381 = stablehlo.slice %221 [0:4, 0:2, 0:64, 25:26] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %382 = stablehlo.broadcast_in_dim %380, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %383 = stablehlo.broadcast_in_dim %381, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %384 = stablehlo.multiply %383, %382 : tensor<4x2x64x8xf32>
    %385 = stablehlo.subtract %379, %384 : tensor<4x2x64x8xf32>
    %386 = stablehlo.slice %385 [0:4, 0:2, 26:27, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %387 = stablehlo.slice %221 [0:4, 0:2, 0:64, 26:27] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %388 = stablehlo.broadcast_in_dim %386, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %389 = stablehlo.broadcast_in_dim %387, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %390 = stablehlo.multiply %389, %388 : tensor<4x2x64x8xf32>
    %391 = stablehlo.subtract %385, %390 : tensor<4x2x64x8xf32>
    %392 = stablehlo.slice %391 [0:4, 0:2, 27:28, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %393 = stablehlo.slice %221 [0:4, 0:2, 0:64, 27:28] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %394 = stablehlo.broadcast_in_dim %392, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %395 = stablehlo.broadcast_in_dim %393, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %396 = stablehlo.multiply %395, %394 : tensor<4x2x64x8xf32>
    %397 = stablehlo.subtract %391, %396 : tensor<4x2x64x8xf32>
    %398 = stablehlo.slice %397 [0:4, 0:2, 28:29, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %399 = stablehlo.slice %221 [0:4, 0:2, 0:64, 28:29] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %400 = stablehlo.broadcast_in_dim %398, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %401 = stablehlo.broadcast_in_dim %399, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %402 = stablehlo.multiply %401, %400 : tensor<4x2x64x8xf32>
    %403 = stablehlo.subtract %397, %402 : tensor<4x2x64x8xf32>
    %404 = stablehlo.slice %403 [0:4, 0:2, 29:30, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %405 = stablehlo.slice %221 [0:4, 0:2, 0:64, 29:30] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %406 = stablehlo.broadcast_in_dim %404, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %407 = stablehlo.broadcast_in_dim %405, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %408 = stablehlo.multiply %407, %406 : tensor<4x2x64x8xf32>
    %409 = stablehlo.subtract %403, %408 : tensor<4x2x64x8xf32>
    %410 = stablehlo.slice %409 [0:4, 0:2, 30:31, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %411 = stablehlo.slice %221 [0:4, 0:2, 0:64, 30:31] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %412 = stablehlo.broadcast_in_dim %410, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %413 = stablehlo.broadcast_in_dim %411, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %414 = stablehlo.multiply %413, %412 : tensor<4x2x64x8xf32>
    %415 = stablehlo.subtract %409, %414 : tensor<4x2x64x8xf32>
    %416 = stablehlo.slice %415 [0:4, 0:2, 31:32, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %417 = stablehlo.slice %221 [0:4, 0:2, 0:64, 31:32] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %418 = stablehlo.broadcast_in_dim %416, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %419 = stablehlo.broadcast_in_dim %417, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %420 = stablehlo.multiply %419, %418 : tensor<4x2x64x8xf32>
    %421 = stablehlo.subtract %415, %420 : tensor<4x2x64x8xf32>
    %422 = stablehlo.slice %421 [0:4, 0:2, 32:33, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %423 = stablehlo.slice %221 [0:4, 0:2, 0:64, 32:33] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %424 = stablehlo.broadcast_in_dim %422, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %425 = stablehlo.broadcast_in_dim %423, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %426 = stablehlo.multiply %425, %424 : tensor<4x2x64x8xf32>
    %427 = stablehlo.subtract %421, %426 : tensor<4x2x64x8xf32>
    %428 = stablehlo.slice %427 [0:4, 0:2, 33:34, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %429 = stablehlo.slice %221 [0:4, 0:2, 0:64, 33:34] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %430 = stablehlo.broadcast_in_dim %428, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %431 = stablehlo.broadcast_in_dim %429, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %432 = stablehlo.multiply %431, %430 : tensor<4x2x64x8xf32>
    %433 = stablehlo.subtract %427, %432 : tensor<4x2x64x8xf32>
    %434 = stablehlo.slice %433 [0:4, 0:2, 34:35, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %435 = stablehlo.slice %221 [0:4, 0:2, 0:64, 34:35] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %436 = stablehlo.broadcast_in_dim %434, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %437 = stablehlo.broadcast_in_dim %435, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %438 = stablehlo.multiply %437, %436 : tensor<4x2x64x8xf32>
    %439 = stablehlo.subtract %433, %438 : tensor<4x2x64x8xf32>
    %440 = stablehlo.slice %439 [0:4, 0:2, 35:36, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %441 = stablehlo.slice %221 [0:4, 0:2, 0:64, 35:36] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %442 = stablehlo.broadcast_in_dim %440, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %443 = stablehlo.broadcast_in_dim %441, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %444 = stablehlo.multiply %443, %442 : tensor<4x2x64x8xf32>
    %445 = stablehlo.subtract %439, %444 : tensor<4x2x64x8xf32>
    %446 = stablehlo.slice %445 [0:4, 0:2, 36:37, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %447 = stablehlo.slice %221 [0:4, 0:2, 0:64, 36:37] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %448 = stablehlo.broadcast_in_dim %446, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %449 = stablehlo.broadcast_in_dim %447, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %450 = stablehlo.multiply %449, %448 : tensor<4x2x64x8xf32>
    %451 = stablehlo.subtract %445, %450 : tensor<4x2x64x8xf32>
    %452 = stablehlo.slice %451 [0:4, 0:2, 37:38, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %453 = stablehlo.slice %221 [0:4, 0:2, 0:64, 37:38] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %454 = stablehlo.broadcast_in_dim %452, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %455 = stablehlo.broadcast_in_dim %453, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %456 = stablehlo.multiply %455, %454 : tensor<4x2x64x8xf32>
    %457 = stablehlo.subtract %451, %456 : tensor<4x2x64x8xf32>
    %458 = stablehlo.slice %457 [0:4, 0:2, 38:39, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %459 = stablehlo.slice %221 [0:4, 0:2, 0:64, 38:39] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %460 = stablehlo.broadcast_in_dim %458, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %461 = stablehlo.broadcast_in_dim %459, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %462 = stablehlo.multiply %461, %460 : tensor<4x2x64x8xf32>
    %463 = stablehlo.subtract %457, %462 : tensor<4x2x64x8xf32>
    %464 = stablehlo.slice %463 [0:4, 0:2, 39:40, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %465 = stablehlo.slice %221 [0:4, 0:2, 0:64, 39:40] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %466 = stablehlo.broadcast_in_dim %464, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %467 = stablehlo.broadcast_in_dim %465, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %468 = stablehlo.multiply %467, %466 : tensor<4x2x64x8xf32>
    %469 = stablehlo.subtract %463, %468 : tensor<4x2x64x8xf32>
    %470 = stablehlo.slice %469 [0:4, 0:2, 40:41, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %471 = stablehlo.slice %221 [0:4, 0:2, 0:64, 40:41] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %472 = stablehlo.broadcast_in_dim %470, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %473 = stablehlo.broadcast_in_dim %471, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %474 = stablehlo.multiply %473, %472 : tensor<4x2x64x8xf32>
    %475 = stablehlo.subtract %469, %474 : tensor<4x2x64x8xf32>
    %476 = stablehlo.slice %475 [0:4, 0:2, 41:42, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %477 = stablehlo.slice %221 [0:4, 0:2, 0:64, 41:42] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %478 = stablehlo.broadcast_in_dim %476, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %479 = stablehlo.broadcast_in_dim %477, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %480 = stablehlo.multiply %479, %478 : tensor<4x2x64x8xf32>
    %481 = stablehlo.subtract %475, %480 : tensor<4x2x64x8xf32>
    %482 = stablehlo.slice %481 [0:4, 0:2, 42:43, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %483 = stablehlo.slice %221 [0:4, 0:2, 0:64, 42:43] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %484 = stablehlo.broadcast_in_dim %482, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %485 = stablehlo.broadcast_in_dim %483, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %486 = stablehlo.multiply %485, %484 : tensor<4x2x64x8xf32>
    %487 = stablehlo.subtract %481, %486 : tensor<4x2x64x8xf32>
    %488 = stablehlo.slice %487 [0:4, 0:2, 43:44, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %489 = stablehlo.slice %221 [0:4, 0:2, 0:64, 43:44] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %490 = stablehlo.broadcast_in_dim %488, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %491 = stablehlo.broadcast_in_dim %489, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %492 = stablehlo.multiply %491, %490 : tensor<4x2x64x8xf32>
    %493 = stablehlo.subtract %487, %492 : tensor<4x2x64x8xf32>
    %494 = stablehlo.slice %493 [0:4, 0:2, 44:45, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %495 = stablehlo.slice %221 [0:4, 0:2, 0:64, 44:45] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %496 = stablehlo.broadcast_in_dim %494, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %497 = stablehlo.broadcast_in_dim %495, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %498 = stablehlo.multiply %497, %496 : tensor<4x2x64x8xf32>
    %499 = stablehlo.subtract %493, %498 : tensor<4x2x64x8xf32>
    %500 = stablehlo.slice %499 [0:4, 0:2, 45:46, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %501 = stablehlo.slice %221 [0:4, 0:2, 0:64, 45:46] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %502 = stablehlo.broadcast_in_dim %500, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %503 = stablehlo.broadcast_in_dim %501, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %504 = stablehlo.multiply %503, %502 : tensor<4x2x64x8xf32>
    %505 = stablehlo.subtract %499, %504 : tensor<4x2x64x8xf32>
    %506 = stablehlo.slice %505 [0:4, 0:2, 46:47, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %507 = stablehlo.slice %221 [0:4, 0:2, 0:64, 46:47] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %508 = stablehlo.broadcast_in_dim %506, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %509 = stablehlo.broadcast_in_dim %507, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %510 = stablehlo.multiply %509, %508 : tensor<4x2x64x8xf32>
    %511 = stablehlo.subtract %505, %510 : tensor<4x2x64x8xf32>
    %512 = stablehlo.slice %511 [0:4, 0:2, 47:48, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %513 = stablehlo.slice %221 [0:4, 0:2, 0:64, 47:48] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %514 = stablehlo.broadcast_in_dim %512, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %515 = stablehlo.broadcast_in_dim %513, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %516 = stablehlo.multiply %515, %514 : tensor<4x2x64x8xf32>
    %517 = stablehlo.subtract %511, %516 : tensor<4x2x64x8xf32>
    %518 = stablehlo.slice %517 [0:4, 0:2, 48:49, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %519 = stablehlo.slice %221 [0:4, 0:2, 0:64, 48:49] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %520 = stablehlo.broadcast_in_dim %518, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %521 = stablehlo.broadcast_in_dim %519, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %522 = stablehlo.multiply %521, %520 : tensor<4x2x64x8xf32>
    %523 = stablehlo.subtract %517, %522 : tensor<4x2x64x8xf32>
    %524 = stablehlo.slice %523 [0:4, 0:2, 49:50, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %525 = stablehlo.slice %221 [0:4, 0:2, 0:64, 49:50] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %526 = stablehlo.broadcast_in_dim %524, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %527 = stablehlo.broadcast_in_dim %525, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %528 = stablehlo.multiply %527, %526 : tensor<4x2x64x8xf32>
    %529 = stablehlo.subtract %523, %528 : tensor<4x2x64x8xf32>
    %530 = stablehlo.slice %529 [0:4, 0:2, 50:51, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %531 = stablehlo.slice %221 [0:4, 0:2, 0:64, 50:51] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %532 = stablehlo.broadcast_in_dim %530, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %533 = stablehlo.broadcast_in_dim %531, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %534 = stablehlo.multiply %533, %532 : tensor<4x2x64x8xf32>
    %535 = stablehlo.subtract %529, %534 : tensor<4x2x64x8xf32>
    %536 = stablehlo.slice %535 [0:4, 0:2, 51:52, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %537 = stablehlo.slice %221 [0:4, 0:2, 0:64, 51:52] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %538 = stablehlo.broadcast_in_dim %536, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %539 = stablehlo.broadcast_in_dim %537, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %540 = stablehlo.multiply %539, %538 : tensor<4x2x64x8xf32>
    %541 = stablehlo.subtract %535, %540 : tensor<4x2x64x8xf32>
    %542 = stablehlo.slice %541 [0:4, 0:2, 52:53, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %543 = stablehlo.slice %221 [0:4, 0:2, 0:64, 52:53] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %544 = stablehlo.broadcast_in_dim %542, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %545 = stablehlo.broadcast_in_dim %543, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %546 = stablehlo.multiply %545, %544 : tensor<4x2x64x8xf32>
    %547 = stablehlo.subtract %541, %546 : tensor<4x2x64x8xf32>
    %548 = stablehlo.slice %547 [0:4, 0:2, 53:54, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %549 = stablehlo.slice %221 [0:4, 0:2, 0:64, 53:54] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %550 = stablehlo.broadcast_in_dim %548, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %551 = stablehlo.broadcast_in_dim %549, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %552 = stablehlo.multiply %551, %550 : tensor<4x2x64x8xf32>
    %553 = stablehlo.subtract %547, %552 : tensor<4x2x64x8xf32>
    %554 = stablehlo.slice %553 [0:4, 0:2, 54:55, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %555 = stablehlo.slice %221 [0:4, 0:2, 0:64, 54:55] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %556 = stablehlo.broadcast_in_dim %554, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %557 = stablehlo.broadcast_in_dim %555, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %558 = stablehlo.multiply %557, %556 : tensor<4x2x64x8xf32>
    %559 = stablehlo.subtract %553, %558 : tensor<4x2x64x8xf32>
    %560 = stablehlo.slice %559 [0:4, 0:2, 55:56, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %561 = stablehlo.slice %221 [0:4, 0:2, 0:64, 55:56] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %562 = stablehlo.broadcast_in_dim %560, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %563 = stablehlo.broadcast_in_dim %561, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %564 = stablehlo.multiply %563, %562 : tensor<4x2x64x8xf32>
    %565 = stablehlo.subtract %559, %564 : tensor<4x2x64x8xf32>
    %566 = stablehlo.slice %565 [0:4, 0:2, 56:57, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %567 = stablehlo.slice %221 [0:4, 0:2, 0:64, 56:57] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %568 = stablehlo.broadcast_in_dim %566, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %569 = stablehlo.broadcast_in_dim %567, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %570 = stablehlo.multiply %569, %568 : tensor<4x2x64x8xf32>
    %571 = stablehlo.subtract %565, %570 : tensor<4x2x64x8xf32>
    %572 = stablehlo.slice %571 [0:4, 0:2, 57:58, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %573 = stablehlo.slice %221 [0:4, 0:2, 0:64, 57:58] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %574 = stablehlo.broadcast_in_dim %572, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %575 = stablehlo.broadcast_in_dim %573, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %576 = stablehlo.multiply %575, %574 : tensor<4x2x64x8xf32>
    %577 = stablehlo.subtract %571, %576 : tensor<4x2x64x8xf32>
    %578 = stablehlo.slice %577 [0:4, 0:2, 58:59, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %579 = stablehlo.slice %221 [0:4, 0:2, 0:64, 58:59] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %580 = stablehlo.broadcast_in_dim %578, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %581 = stablehlo.broadcast_in_dim %579, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %582 = stablehlo.multiply %581, %580 : tensor<4x2x64x8xf32>
    %583 = stablehlo.subtract %577, %582 : tensor<4x2x64x8xf32>
    %584 = stablehlo.slice %583 [0:4, 0:2, 59:60, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %585 = stablehlo.slice %221 [0:4, 0:2, 0:64, 59:60] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %586 = stablehlo.broadcast_in_dim %584, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %587 = stablehlo.broadcast_in_dim %585, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %588 = stablehlo.multiply %587, %586 : tensor<4x2x64x8xf32>
    %589 = stablehlo.subtract %583, %588 : tensor<4x2x64x8xf32>
    %590 = stablehlo.slice %589 [0:4, 0:2, 60:61, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %591 = stablehlo.slice %221 [0:4, 0:2, 0:64, 60:61] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %592 = stablehlo.broadcast_in_dim %590, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %593 = stablehlo.broadcast_in_dim %591, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %594 = stablehlo.multiply %593, %592 : tensor<4x2x64x8xf32>
    %595 = stablehlo.subtract %589, %594 : tensor<4x2x64x8xf32>
    %596 = stablehlo.slice %595 [0:4, 0:2, 61:62, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %597 = stablehlo.slice %221 [0:4, 0:2, 0:64, 61:62] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %598 = stablehlo.broadcast_in_dim %596, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %599 = stablehlo.broadcast_in_dim %597, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %600 = stablehlo.multiply %599, %598 : tensor<4x2x64x8xf32>
    %601 = stablehlo.subtract %595, %600 : tensor<4x2x64x8xf32>
    %602 = stablehlo.slice %601 [0:4, 0:2, 62:63, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %603 = stablehlo.slice %221 [0:4, 0:2, 0:64, 62:63] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %604 = stablehlo.broadcast_in_dim %602, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %605 = stablehlo.broadcast_in_dim %603, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %606 = stablehlo.multiply %605, %604 : tensor<4x2x64x8xf32>
    %607 = stablehlo.subtract %601, %606 : tensor<4x2x64x8xf32>
    %608 = stablehlo.slice %607 [0:4, 0:2, 63:64, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %609 = stablehlo.slice %221 [0:4, 0:2, 0:64, 63:64] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %610 = stablehlo.broadcast_in_dim %608, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %611 = stablehlo.broadcast_in_dim %609, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %612 = stablehlo.multiply %611, %610 : tensor<4x2x64x8xf32>
    %613 = stablehlo.subtract %607, %612 : tensor<4x2x64x8xf32>
    %614 = stablehlo.slice %613 [0:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x8xf32>) -> tensor<4x2x64x4xf32>
    %615 = stablehlo.slice %613 [0:4, 0:2, 0:64, 4:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x64x4xf32>
    %616 = stablehlo.broadcast_in_dim %195, dims = [0, 1, 2] : (tensor<4x2x1xf32>) -> tensor<4x2x64xf32>
    %617 = stablehlo.subtract %616, %193 : tensor<4x2x64xf32>
    %618 = stablehlo.exponential %617 : tensor<4x2x64xf32>
    %619 = stablehlo.broadcast_in_dim %618, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x4xf32>
    %620 = stablehlo.multiply %163, %619 : tensor<4x2x64x4xf32>
    %621 = stablehlo.broadcast_in_dim %194, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x4xf32>
    %622 = stablehlo.multiply %161, %621 : tensor<4x2x64x4xf32>
    %623 = stablehlo.slice %194 [0:4, 0:2, 63:64] : (tensor<4x2x64xf32>) -> tensor<4x2x1xf32>
    %624 = stablehlo.reshape %623 : (tensor<4x2x1xf32>) -> tensor<4x2xf32>
    %625 = stablehlo.slice %212 [0:1, 0:2, 0:64, 0:64] : (tensor<4x2x64x64xf32>) -> tensor<1x2x64x64xf32>
    %626 = stablehlo.reshape %625 : (tensor<1x2x64x64xf32>) -> tensor<2x64x64xf32>
    %627 = stablehlo.slice %622 [0:1, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %628 = stablehlo.reshape %627 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %629 = stablehlo.slice %614 [0:1, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %630 = stablehlo.reshape %629 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %631 = stablehlo.slice %615 [0:1, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %632 = stablehlo.reshape %631 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %633 = stablehlo.slice %620 [0:1, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %634 = stablehlo.reshape %633 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %635 = stablehlo.slice %624 [0:1, 0:2] : (tensor<4x2xf32>) -> tensor<1x2xf32>
    %636 = stablehlo.reshape %635 : (tensor<1x2xf32>) -> tensor<2xf32>
    %637 = stablehlo.dot_general %632, %29, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %638 = stablehlo.subtract %630, %637 : tensor<2x64x4xf32>
    %639 = stablehlo.dot_general %628, %29, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %640 = stablehlo.dot_general %626, %638, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x64xf32>, tensor<2x64x4xf32>) -> tensor<2x64x4xf32>
    %641 = stablehlo.add %639, %640 : tensor<2x64x4xf32>
    %642 = stablehlo.broadcast_in_dim %636, dims = [0] : (tensor<2xf32>) -> tensor<2x4x4xf32>
    %643 = stablehlo.multiply %29, %642 : tensor<2x4x4xf32>
    %644 = stablehlo.dot_general %634, %638, batching_dims = [0] x [0], contracting_dims = [1] x [1] : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x4x4xf32>
    %645 = stablehlo.add %643, %644 : tensor<2x4x4xf32>
    %646 = stablehlo.slice %212 [1:2, 0:2, 0:64, 0:64] : (tensor<4x2x64x64xf32>) -> tensor<1x2x64x64xf32>
    %647 = stablehlo.reshape %646 : (tensor<1x2x64x64xf32>) -> tensor<2x64x64xf32>
    %648 = stablehlo.slice %622 [1:2, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %649 = stablehlo.reshape %648 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %650 = stablehlo.slice %614 [1:2, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %651 = stablehlo.reshape %650 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %652 = stablehlo.slice %615 [1:2, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %653 = stablehlo.reshape %652 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %654 = stablehlo.slice %620 [1:2, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %655 = stablehlo.reshape %654 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %656 = stablehlo.slice %624 [1:2, 0:2] : (tensor<4x2xf32>) -> tensor<1x2xf32>
    %657 = stablehlo.reshape %656 : (tensor<1x2xf32>) -> tensor<2xf32>
    %658 = stablehlo.dot_general %653, %645, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %659 = stablehlo.subtract %651, %658 : tensor<2x64x4xf32>
    %660 = stablehlo.dot_general %649, %645, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %661 = stablehlo.dot_general %647, %659, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x64xf32>, tensor<2x64x4xf32>) -> tensor<2x64x4xf32>
    %662 = stablehlo.add %660, %661 : tensor<2x64x4xf32>
    %663 = stablehlo.broadcast_in_dim %657, dims = [0] : (tensor<2xf32>) -> tensor<2x4x4xf32>
    %664 = stablehlo.multiply %645, %663 : tensor<2x4x4xf32>
    %665 = stablehlo.dot_general %655, %659, batching_dims = [0] x [0], contracting_dims = [1] x [1] : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x4x4xf32>
    %666 = stablehlo.add %664, %665 : tensor<2x4x4xf32>
    %667 = stablehlo.slice %212 [2:3, 0:2, 0:64, 0:64] : (tensor<4x2x64x64xf32>) -> tensor<1x2x64x64xf32>
    %668 = stablehlo.reshape %667 : (tensor<1x2x64x64xf32>) -> tensor<2x64x64xf32>
    %669 = stablehlo.slice %622 [2:3, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %670 = stablehlo.reshape %669 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %671 = stablehlo.slice %614 [2:3, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %672 = stablehlo.reshape %671 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %673 = stablehlo.slice %615 [2:3, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %674 = stablehlo.reshape %673 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %675 = stablehlo.slice %620 [2:3, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %676 = stablehlo.reshape %675 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %677 = stablehlo.slice %624 [2:3, 0:2] : (tensor<4x2xf32>) -> tensor<1x2xf32>
    %678 = stablehlo.reshape %677 : (tensor<1x2xf32>) -> tensor<2xf32>
    %679 = stablehlo.dot_general %674, %666, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %680 = stablehlo.subtract %672, %679 : tensor<2x64x4xf32>
    %681 = stablehlo.dot_general %670, %666, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %682 = stablehlo.dot_general %668, %680, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x64xf32>, tensor<2x64x4xf32>) -> tensor<2x64x4xf32>
    %683 = stablehlo.add %681, %682 : tensor<2x64x4xf32>
    %684 = stablehlo.broadcast_in_dim %678, dims = [0] : (tensor<2xf32>) -> tensor<2x4x4xf32>
    %685 = stablehlo.multiply %666, %684 : tensor<2x4x4xf32>
    %686 = stablehlo.dot_general %676, %680, batching_dims = [0] x [0], contracting_dims = [1] x [1] : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x4x4xf32>
    %687 = stablehlo.add %685, %686 : tensor<2x4x4xf32>
    %688 = stablehlo.slice %212 [3:4, 0:2, 0:64, 0:64] : (tensor<4x2x64x64xf32>) -> tensor<1x2x64x64xf32>
    %689 = stablehlo.reshape %688 : (tensor<1x2x64x64xf32>) -> tensor<2x64x64xf32>
    %690 = stablehlo.slice %622 [3:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %691 = stablehlo.reshape %690 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %692 = stablehlo.slice %614 [3:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %693 = stablehlo.reshape %692 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %694 = stablehlo.slice %615 [3:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %695 = stablehlo.reshape %694 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %696 = stablehlo.slice %620 [3:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %697 = stablehlo.reshape %696 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %698 = stablehlo.slice %624 [3:4, 0:2] : (tensor<4x2xf32>) -> tensor<1x2xf32>
    %699 = stablehlo.reshape %698 : (tensor<1x2xf32>) -> tensor<2xf32>
    %700 = stablehlo.dot_general %695, %687, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %701 = stablehlo.subtract %693, %700 : tensor<2x64x4xf32>
    %702 = stablehlo.dot_general %691, %687, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %703 = stablehlo.dot_general %689, %701, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x64xf32>, tensor<2x64x4xf32>) -> tensor<2x64x4xf32>
    %704 = stablehlo.add %702, %703 : tensor<2x64x4xf32>
    %705 = stablehlo.broadcast_in_dim %699, dims = [0] : (tensor<2xf32>) -> tensor<2x4x4xf32>
    %706 = stablehlo.multiply %687, %705 : tensor<2x4x4xf32>
    %707 = stablehlo.dot_general %697, %701, batching_dims = [0] x [0], contracting_dims = [1] x [1] : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x4x4xf32>
    %708 = stablehlo.add %706, %707 : tensor<2x4x4xf32>
    %709 = stablehlo.concatenate %641, %662, dim = 1 : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x128x4xf32>
    %710 = stablehlo.concatenate %709, %683, dim = 1 : (tensor<2x128x4xf32>, tensor<2x64x4xf32>) -> tensor<2x192x4xf32>
    %711 = stablehlo.concatenate %710, %704, dim = 1 : (tensor<2x192x4xf32>, tensor<2x64x4xf32>) -> tensor<2x256x4xf32>
    %712 = stablehlo.transpose %711, dims = [1, 0, 2] : (tensor<2x256x4xf32>) -> tensor<256x2x4xf32>
    %713 = stablehlo.reshape %45 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %714 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %715 = stablehlo.multiply %712, %712 : tensor<256x2x4xf32>
    %716 = stablehlo.reduce(%715 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %717 = stablehlo.broadcast_in_dim %714, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %718 = stablehlo.divide %716, %717 : tensor<256x2xf32>
    %719 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %720 = stablehlo.add %718, %719 : tensor<256x2xf32>
    %721 = stablehlo.rsqrt %720 : tensor<256x2xf32>
    %722 = stablehlo.broadcast_in_dim %721, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %723 = stablehlo.multiply %712, %722 : tensor<256x2x4xf32>
    %724 = stablehlo.broadcast_in_dim %arg20, dims = [2] : (tensor<4xf32>) -> tensor<256x2x4xf32>
    %725 = stablehlo.multiply %723, %724 : tensor<256x2x4xf32>
    %726 = stablehlo.negate %713 : tensor<256x2x4xf32>
    %727 = stablehlo.exponential %726 : tensor<256x2x4xf32>
    %728 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %729 = stablehlo.broadcast_in_dim %728, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %730 = stablehlo.add %729, %727 : tensor<256x2x4xf32>
    %731 = stablehlo.divide %729, %730 : tensor<256x2x4xf32>
    %732 = stablehlo.multiply %713, %731 : tensor<256x2x4xf32>
    %733 = stablehlo.multiply %725, %732 : tensor<256x2x4xf32>
    %734 = stablehlo.reshape %733 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %735 = stablehlo.dot_general %734, %arg21, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %736 = stablehlo.add %13, %735 : tensor<256x8xf32>
    %737 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %738 = stablehlo.add %arg4, %737 : tensor<8xf32>
    %739 = stablehlo.multiply %736, %736 : tensor<256x8xf32>
    %740 = stablehlo.reduce(%739 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %741 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %742 = stablehlo.divide %740, %741 : tensor<256xf32>
    %743 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %744 = stablehlo.add %742, %743 : tensor<256xf32>
    %745 = stablehlo.rsqrt %744 : tensor<256xf32>
    %746 = stablehlo.broadcast_in_dim %745, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %747 = stablehlo.multiply %736, %746 : tensor<256x8xf32>
    %748 = stablehlo.broadcast_in_dim %738, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %749 = stablehlo.multiply %747, %748 : tensor<256x8xf32>
    %750 = stablehlo.dot_general %749, %arg5, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %751 = stablehlo.reduce(%750 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %752 = stablehlo.broadcast_in_dim %751, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %753 = stablehlo.subtract %750, %752 : tensor<256x4xf32>
    %754 = stablehlo.exponential %753 : tensor<256x4xf32>
    %755 = stablehlo.reduce(%754 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %756 = stablehlo.broadcast_in_dim %755, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %757 = stablehlo.divide %754, %756 : tensor<256x4xf32>
    %758 = stablehlo.iota dim = 0 : tensor<4xi32>
    %759 = stablehlo.broadcast_in_dim %758, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %760 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %761 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %762 = stablehlo.constant dense<0> : tensor<i32>
    %763 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %764 = stablehlo.iota dim = 1 : tensor<256x4xi32>
    %765:2 = stablehlo.reduce(%757 init: %763), (%764 init: %762) across dimensions = [1] : (tensor<256x4xf32>, tensor<256x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<256xf32>, tensor<256xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %766 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %767 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %768 = stablehlo.or %766, %767 : tensor<i1>
      %769 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %770 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %771 = stablehlo.and %769, %770 : tensor<i1>
      %772 = stablehlo.or %768, %771 : tensor<i1>
      %773 = stablehlo.select %768, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %774 = stablehlo.select %772, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %773, %774 : tensor<f32>, tensor<i32>
    }
    %775 = stablehlo.broadcast_in_dim %765#1, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %776 = stablehlo.compare EQ, %759, %775, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %777 = stablehlo.select %776, %757, %760 : tensor<256x4xi1>, tensor<256x4xf32>
    %778 = stablehlo.reduce(%777 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %779 = stablehlo.select %776, %761, %757 : tensor<256x4xi1>, tensor<256x4xf32>
    %780 = stablehlo.constant dense<0> : tensor<i32>
    %781 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %782 = stablehlo.iota dim = 1 : tensor<256x4xi32>
    %783:2 = stablehlo.reduce(%779 init: %781), (%782 init: %780) across dimensions = [1] : (tensor<256x4xf32>, tensor<256x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<256xf32>, tensor<256xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %784 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %785 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %786 = stablehlo.or %784, %785 : tensor<i1>
      %787 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %788 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %789 = stablehlo.and %787, %788 : tensor<i1>
      %790 = stablehlo.or %786, %789 : tensor<i1>
      %791 = stablehlo.select %786, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %792 = stablehlo.select %790, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %791, %792 : tensor<f32>, tensor<i32>
    }
    %793 = stablehlo.broadcast_in_dim %783#1, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %794 = stablehlo.compare EQ, %759, %793, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %795 = stablehlo.select %794, %779, %760 : tensor<256x4xi1>, tensor<256x4xf32>
    %796 = stablehlo.reduce(%795 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %797 = stablehlo.select %794, %761, %779 : tensor<256x4xi1>, tensor<256x4xf32>
    %798 = stablehlo.add %778, %796 : tensor<256xf32>
    %799 = stablehlo.divide %778, %798 : tensor<256xf32>
    %800 = stablehlo.divide %796, %798 : tensor<256xf32>
    %801 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %802 = stablehlo.broadcast_in_dim %799, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %803 = stablehlo.select %776, %802, %760 : tensor<256x4xi1>, tensor<256x4xf32>
    %804 = stablehlo.add %801, %803 : tensor<256x4xf32>
    %805 = stablehlo.broadcast_in_dim %800, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %806 = stablehlo.select %794, %805, %760 : tensor<256x4xi1>, tensor<256x4xf32>
    %807 = stablehlo.add %804, %806 : tensor<256x4xf32>
    %808 = stablehlo.broadcast_in_dim %749, dims = [1, 2] : (tensor<256x8xf32>) -> tensor<4x256x8xf32>
    %809 = stablehlo.dot_general %808, %arg6, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x8xf32>, tensor<4x6x8xf32>) -> tensor<4x256x6xf32>
    %810 = stablehlo.dot_general %808, %arg7, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x8xf32>, tensor<4x6x8xf32>) -> tensor<4x256x6xf32>
    %811 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x256x6xf32>
    %812 = stablehlo.negate %809 : tensor<4x256x6xf32>
    %813 = stablehlo.exponential %812 : tensor<4x256x6xf32>
    %814 = stablehlo.add %811, %813 : tensor<4x256x6xf32>
    %815 = stablehlo.divide %811, %814 : tensor<4x256x6xf32>
    %816 = stablehlo.multiply %809, %815 : tensor<4x256x6xf32>
    %817 = stablehlo.multiply %816, %810 : tensor<4x256x6xf32>
    %818 = stablehlo.dot_general %817, %arg8, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x6xf32>, tensor<4x8x6xf32>) -> tensor<4x256x8xf32>
    %819 = stablehlo.dot_general %807, %818, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<256x4xf32>, tensor<4x256x8xf32>) -> tensor<256x8xf32>
    %820 = stablehlo.dot_general %749, %arg9, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %821 = stablehlo.dot_general %749, %arg10, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %822 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x6xf32>
    %823 = stablehlo.negate %820 : tensor<256x6xf32>
    %824 = stablehlo.exponential %823 : tensor<256x6xf32>
    %825 = stablehlo.add %822, %824 : tensor<256x6xf32>
    %826 = stablehlo.divide %822, %825 : tensor<256x6xf32>
    %827 = stablehlo.multiply %820, %826 : tensor<256x6xf32>
    %828 = stablehlo.multiply %827, %821 : tensor<256x6xf32>
    %829 = stablehlo.dot_general %828, %arg11, contracting_dims = [1] x [1] : (tensor<256x6xf32>, tensor<8x6xf32>) -> tensor<256x8xf32>
    %830 = stablehlo.dot_general %749, %arg12, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<1x8xf32>) -> tensor<256x1xf32>
    %831 = stablehlo.reshape %830 : (tensor<256x1xf32>) -> tensor<256xf32>
    %832 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %833 = stablehlo.negate %831 : tensor<256xf32>
    %834 = stablehlo.exponential %833 : tensor<256xf32>
    %835 = stablehlo.add %832, %834 : tensor<256xf32>
    %836 = stablehlo.divide %832, %835 : tensor<256xf32>
    %837 = stablehlo.broadcast_in_dim %836, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %838 = stablehlo.multiply %829, %837 : tensor<256x8xf32>
    %839 = stablehlo.add %819, %838 : tensor<256x8xf32>
    %840 = stablehlo.add %736, %839 : tensor<256x8xf32>
    %841 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %842 = stablehlo.add %arg22, %841 : tensor<8xf32>
    %843 = stablehlo.multiply %840, %840 : tensor<256x8xf32>
    %844 = stablehlo.reduce(%843 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %845 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %846 = stablehlo.divide %844, %845 : tensor<256xf32>
    %847 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %848 = stablehlo.add %846, %847 : tensor<256xf32>
    %849 = stablehlo.rsqrt %848 : tensor<256xf32>
    %850 = stablehlo.broadcast_in_dim %849, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %851 = stablehlo.multiply %840, %850 : tensor<256x8xf32>
    %852 = stablehlo.broadcast_in_dim %842, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %853 = stablehlo.multiply %851, %852 : tensor<256x8xf32>
    %854 = stablehlo.dot_general %853, %arg26, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %855 = stablehlo.reshape %854 : (tensor<256x16xf32>) -> tensor<256x2x8xf32>
    %856 = stablehlo.slice %855 [0:256, 0:2, 0:4] : (tensor<256x2x8xf32>) -> tensor<256x2x4xf32>
    %857 = stablehlo.slice %855 [0:256, 0:2, 4:8] : (tensor<256x2x8xf32>) -> tensor<256x2x4xf32>
    %858 = stablehlo.dot_general %853, %arg24, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %859 = stablehlo.reshape %858 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %860 = stablehlo.dot_general %853, %arg27, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %861 = stablehlo.reshape %860 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %862 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %863 = stablehlo.multiply %856, %856 : tensor<256x2x4xf32>
    %864 = stablehlo.reduce(%863 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %865 = stablehlo.broadcast_in_dim %862, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %866 = stablehlo.divide %864, %865 : tensor<256x2xf32>
    %867 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %868 = stablehlo.add %866, %867 : tensor<256x2xf32>
    %869 = stablehlo.rsqrt %868 : tensor<256x2xf32>
    %870 = stablehlo.broadcast_in_dim %869, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %871 = stablehlo.multiply %856, %870 : tensor<256x2x4xf32>
    %872 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %873 = stablehlo.add %arg28, %872 : tensor<4xf32>
    %874 = stablehlo.broadcast_in_dim %873, dims = [2] : (tensor<4xf32>) -> tensor<256x2x4xf32>
    %875 = stablehlo.multiply %871, %874 : tensor<256x2x4xf32>
    %876 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %877 = stablehlo.multiply %859, %859 : tensor<256x1x4xf32>
    %878 = stablehlo.reduce(%877 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<256x1x4xf32>, tensor<f32>) -> tensor<256x1xf32>
    %879 = stablehlo.broadcast_in_dim %876, dims = [] : (tensor<f32>) -> tensor<256x1xf32>
    %880 = stablehlo.divide %878, %879 : tensor<256x1xf32>
    %881 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256x1xf32>
    %882 = stablehlo.add %880, %881 : tensor<256x1xf32>
    %883 = stablehlo.rsqrt %882 : tensor<256x1xf32>
    %884 = stablehlo.broadcast_in_dim %883, dims = [0, 1] : (tensor<256x1xf32>) -> tensor<256x1x4xf32>
    %885 = stablehlo.multiply %859, %884 : tensor<256x1x4xf32>
    %886 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %887 = stablehlo.add %arg29, %886 : tensor<4xf32>
    %888 = stablehlo.broadcast_in_dim %887, dims = [2] : (tensor<4xf32>) -> tensor<256x1x4xf32>
    %889 = stablehlo.multiply %885, %888 : tensor<256x1x4xf32>
    %890 = stablehlo.slice %875 [0:256, 0:2, 0:2] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %891 = stablehlo.slice %875 [0:256, 0:2, 2:4] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %892 = stablehlo.broadcast_in_dim %15, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %893 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %894 = stablehlo.multiply %890, %892 : tensor<256x2x2xf32>
    %895 = stablehlo.slice %890 [0:256, 0:2, 0:1] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %896 = stablehlo.slice %890 [0:256, 0:2, 1:2] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %897 = stablehlo.negate %896 : tensor<256x2x1xf32>
    %898 = stablehlo.concatenate %897, %895, dim = 2 : (tensor<256x2x1xf32>, tensor<256x2x1xf32>) -> tensor<256x2x2xf32>
    %899 = stablehlo.multiply %898, %893 : tensor<256x2x2xf32>
    %900 = stablehlo.add %894, %899 : tensor<256x2x2xf32>
    %901 = stablehlo.concatenate %900, %891, dim = 2 : (tensor<256x2x2xf32>, tensor<256x2x2xf32>) -> tensor<256x2x4xf32>
    %902 = stablehlo.slice %889 [0:256, 0:1, 0:2] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %903 = stablehlo.slice %889 [0:256, 0:1, 2:4] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %904 = stablehlo.broadcast_in_dim %15, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %905 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %906 = stablehlo.multiply %902, %904 : tensor<256x1x2xf32>
    %907 = stablehlo.slice %902 [0:256, 0:1, 0:1] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %908 = stablehlo.slice %902 [0:256, 0:1, 1:2] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %909 = stablehlo.negate %908 : tensor<256x1x1xf32>
    %910 = stablehlo.concatenate %909, %907, dim = 2 : (tensor<256x1x1xf32>, tensor<256x1x1xf32>) -> tensor<256x1x2xf32>
    %911 = stablehlo.multiply %910, %905 : tensor<256x1x2xf32>
    %912 = stablehlo.add %906, %911 : tensor<256x1x2xf32>
    %913 = stablehlo.concatenate %912, %903, dim = 2 : (tensor<256x1x2xf32>, tensor<256x1x2xf32>) -> tensor<256x1x4xf32>
    %914 = stablehlo.reshape %913 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %915 = stablehlo.dynamic_update_slice %25, %914, %10, %9, %9, %9 : (tensor<1x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x256x1x4xf32>
    %916 = stablehlo.reshape %861 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %917 = stablehlo.dynamic_update_slice %26, %916, %10, %9, %9, %9 : (tensor<1x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x256x1x4xf32>
    %918 = stablehlo.reshape %901 : (tensor<256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %919 = stablehlo.dot_general %918, %913, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<256x1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x256xf32>
    %920 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<1x256x2x256xf32>
    %921 = stablehlo.multiply %919, %920 : tensor<1x256x2x256xf32>
    %922 = stablehlo.broadcast_in_dim %24, dims = [1, 3] : (tensor<256x256xf32>) -> tensor<1x256x2x256xf32>
    %923 = stablehlo.add %921, %922 : tensor<1x256x2x256xf32>
    %924 = stablehlo.reduce(%923 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %925 = stablehlo.broadcast_in_dim %924, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %926 = stablehlo.subtract %923, %925 : tensor<1x256x2x256xf32>
    %927 = stablehlo.exponential %926 : tensor<1x256x2x256xf32>
    %928 = stablehlo.reduce(%927 init: %2) applies stablehlo.add across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %929 = stablehlo.broadcast_in_dim %928, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %930 = stablehlo.divide %927, %929 : tensor<1x256x2x256xf32>
    %931 = stablehlo.dot_general %930, %861, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x256x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x4xf32>
    %932 = stablehlo.transpose %931, dims = [1, 0, 2, 3] : (tensor<1x256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %933 = stablehlo.reshape %932 : (tensor<256x1x2x4xf32>) -> tensor<256x8xf32>
    %934 = stablehlo.reshape %857 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %935 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %936 = stablehlo.negate %934 : tensor<256x8xf32>
    %937 = stablehlo.exponential %936 : tensor<256x8xf32>
    %938 = stablehlo.add %935, %937 : tensor<256x8xf32>
    %939 = stablehlo.divide %935, %938 : tensor<256x8xf32>
    %940 = stablehlo.multiply %933, %939 : tensor<256x8xf32>
    %941 = stablehlo.dot_general %940, %arg25, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %942 = stablehlo.add %840, %941 : tensor<256x8xf32>
    %943 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %944 = stablehlo.add %arg23, %943 : tensor<8xf32>
    %945 = stablehlo.multiply %942, %942 : tensor<256x8xf32>
    %946 = stablehlo.reduce(%945 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %947 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %948 = stablehlo.divide %946, %947 : tensor<256xf32>
    %949 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %950 = stablehlo.add %948, %949 : tensor<256xf32>
    %951 = stablehlo.rsqrt %950 : tensor<256xf32>
    %952 = stablehlo.broadcast_in_dim %951, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %953 = stablehlo.multiply %942, %952 : tensor<256x8xf32>
    %954 = stablehlo.broadcast_in_dim %944, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %955 = stablehlo.multiply %953, %954 : tensor<256x8xf32>
    %956 = stablehlo.dot_general %955, %arg30, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %957 = stablehlo.reduce(%956 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %958 = stablehlo.broadcast_in_dim %957, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %959 = stablehlo.subtract %956, %958 : tensor<256x4xf32>
    %960 = stablehlo.exponential %959 : tensor<256x4xf32>
    %961 = stablehlo.reduce(%960 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %962 = stablehlo.broadcast_in_dim %961, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %963 = stablehlo.divide %960, %962 : tensor<256x4xf32>
    %964 = stablehlo.iota dim = 0 : tensor<4xi32>
    %965 = stablehlo.broadcast_in_dim %964, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %966 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %967 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %968 = stablehlo.constant dense<0> : tensor<i32>
    %969 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %970 = stablehlo.iota dim = 1 : tensor<256x4xi32>
    %971:2 = stablehlo.reduce(%963 init: %969), (%970 init: %968) across dimensions = [1] : (tensor<256x4xf32>, tensor<256x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<256xf32>, tensor<256xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %972 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %973 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %974 = stablehlo.or %972, %973 : tensor<i1>
      %975 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %976 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %977 = stablehlo.and %975, %976 : tensor<i1>
      %978 = stablehlo.or %974, %977 : tensor<i1>
      %979 = stablehlo.select %974, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %980 = stablehlo.select %978, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %979, %980 : tensor<f32>, tensor<i32>
    }
    %981 = stablehlo.broadcast_in_dim %971#1, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %982 = stablehlo.compare EQ, %965, %981, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %983 = stablehlo.select %982, %963, %966 : tensor<256x4xi1>, tensor<256x4xf32>
    %984 = stablehlo.reduce(%983 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %985 = stablehlo.select %982, %967, %963 : tensor<256x4xi1>, tensor<256x4xf32>
    %986 = stablehlo.constant dense<0> : tensor<i32>
    %987 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %988 = stablehlo.iota dim = 1 : tensor<256x4xi32>
    %989:2 = stablehlo.reduce(%985 init: %987), (%988 init: %986) across dimensions = [1] : (tensor<256x4xf32>, tensor<256x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<256xf32>, tensor<256xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %990 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %991 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %992 = stablehlo.or %990, %991 : tensor<i1>
      %993 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %994 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %995 = stablehlo.and %993, %994 : tensor<i1>
      %996 = stablehlo.or %992, %995 : tensor<i1>
      %997 = stablehlo.select %992, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %998 = stablehlo.select %996, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %997, %998 : tensor<f32>, tensor<i32>
    }
    %999 = stablehlo.broadcast_in_dim %989#1, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %1000 = stablehlo.compare EQ, %965, %999, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %1001 = stablehlo.select %1000, %985, %966 : tensor<256x4xi1>, tensor<256x4xf32>
    %1002 = stablehlo.reduce(%1001 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %1003 = stablehlo.select %1000, %967, %985 : tensor<256x4xi1>, tensor<256x4xf32>
    %1004 = stablehlo.add %984, %1002 : tensor<256xf32>
    %1005 = stablehlo.divide %984, %1004 : tensor<256xf32>
    %1006 = stablehlo.divide %1002, %1004 : tensor<256xf32>
    %1007 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %1008 = stablehlo.broadcast_in_dim %1005, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %1009 = stablehlo.select %982, %1008, %966 : tensor<256x4xi1>, tensor<256x4xf32>
    %1010 = stablehlo.add %1007, %1009 : tensor<256x4xf32>
    %1011 = stablehlo.broadcast_in_dim %1006, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %1012 = stablehlo.select %1000, %1011, %966 : tensor<256x4xi1>, tensor<256x4xf32>
    %1013 = stablehlo.add %1010, %1012 : tensor<256x4xf32>
    %1014 = stablehlo.broadcast_in_dim %955, dims = [1, 2] : (tensor<256x8xf32>) -> tensor<4x256x8xf32>
    %1015 = stablehlo.dot_general %1014, %arg31, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x8xf32>, tensor<4x6x8xf32>) -> tensor<4x256x6xf32>
    %1016 = stablehlo.dot_general %1014, %arg32, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x8xf32>, tensor<4x6x8xf32>) -> tensor<4x256x6xf32>
    %1017 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x256x6xf32>
    %1018 = stablehlo.negate %1015 : tensor<4x256x6xf32>
    %1019 = stablehlo.exponential %1018 : tensor<4x256x6xf32>
    %1020 = stablehlo.add %1017, %1019 : tensor<4x256x6xf32>
    %1021 = stablehlo.divide %1017, %1020 : tensor<4x256x6xf32>
    %1022 = stablehlo.multiply %1015, %1021 : tensor<4x256x6xf32>
    %1023 = stablehlo.multiply %1022, %1016 : tensor<4x256x6xf32>
    %1024 = stablehlo.dot_general %1023, %arg33, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x6xf32>, tensor<4x8x6xf32>) -> tensor<4x256x8xf32>
    %1025 = stablehlo.dot_general %1013, %1024, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<256x4xf32>, tensor<4x256x8xf32>) -> tensor<256x8xf32>
    %1026 = stablehlo.dot_general %955, %arg34, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %1027 = stablehlo.dot_general %955, %arg35, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %1028 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x6xf32>
    %1029 = stablehlo.negate %1026 : tensor<256x6xf32>
    %1030 = stablehlo.exponential %1029 : tensor<256x6xf32>
    %1031 = stablehlo.add %1028, %1030 : tensor<256x6xf32>
    %1032 = stablehlo.divide %1028, %1031 : tensor<256x6xf32>
    %1033 = stablehlo.multiply %1026, %1032 : tensor<256x6xf32>
    %1034 = stablehlo.multiply %1033, %1027 : tensor<256x6xf32>
    %1035 = stablehlo.dot_general %1034, %arg36, contracting_dims = [1] x [1] : (tensor<256x6xf32>, tensor<8x6xf32>) -> tensor<256x8xf32>
    %1036 = stablehlo.dot_general %955, %arg37, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<1x8xf32>) -> tensor<256x1xf32>
    %1037 = stablehlo.reshape %1036 : (tensor<256x1xf32>) -> tensor<256xf32>
    %1038 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1039 = stablehlo.negate %1037 : tensor<256xf32>
    %1040 = stablehlo.exponential %1039 : tensor<256xf32>
    %1041 = stablehlo.add %1038, %1040 : tensor<256xf32>
    %1042 = stablehlo.divide %1038, %1041 : tensor<256xf32>
    %1043 = stablehlo.broadcast_in_dim %1042, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %1044 = stablehlo.multiply %1035, %1043 : tensor<256x8xf32>
    %1045 = stablehlo.add %1025, %1044 : tensor<256x8xf32>
    %1046 = stablehlo.add %942, %1045 : tensor<256x8xf32>
    %1047 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %1048 = stablehlo.add %arg1, %1047 : tensor<8xf32>
    %1049 = stablehlo.multiply %1046, %1046 : tensor<256x8xf32>
    %1050 = stablehlo.reduce(%1049 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %1051 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1052 = stablehlo.divide %1050, %1051 : tensor<256xf32>
    %1053 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1054 = stablehlo.add %1052, %1053 : tensor<256xf32>
    %1055 = stablehlo.rsqrt %1054 : tensor<256xf32>
    %1056 = stablehlo.broadcast_in_dim %1055, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %1057 = stablehlo.multiply %1046, %1056 : tensor<256x8xf32>
    %1058 = stablehlo.broadcast_in_dim %1048, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %1059 = stablehlo.multiply %1057, %1058 : tensor<256x8xf32>
    %1060 = stablehlo.constant dense<1> : tensor<i32>
    %1061 = stablehlo.subtract %arg40, %1060 : tensor<i32>
    %1062 = stablehlo.dynamic_slice %1059, %1061, %9, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1063 = stablehlo.reshape %1062 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1064 = stablehlo.dot_general %1063, %arg2, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<10x8xf32>) -> tensor<10xf32>
    %1065 = stablehlo.constant dense<0> : tensor<i32>
    %1066 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1067 = stablehlo.iota dim = 0 : tensor<10xi32>
    %1068:2 = stablehlo.reduce(%1064 init: %1066), (%1067 init: %1065) across dimensions = [0] : (tensor<10xf32>, tensor<10xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %1069 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1070 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1071 = stablehlo.or %1069, %1070 : tensor<i1>
      %1072 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1073 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %1074 = stablehlo.and %1072, %1073 : tensor<i1>
      %1075 = stablehlo.or %1071, %1074 : tensor<i1>
      %1076 = stablehlo.select %1071, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %1077 = stablehlo.select %1075, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %1076, %1077 : tensor<f32>, tensor<i32>
    }
    %1078 = stablehlo.constant dense<0> : tensor<i32>
    %1079 = stablehlo.constant dense<0> : tensor<i32>
    %1080 = stablehlo.reshape %708 : (tensor<2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1081 = stablehlo.reshape %79 : (tensor<3x16xf32>) -> tensor<1x3x16xf32>
    %1082 = stablehlo.dynamic_update_slice %arg41, %1080, %1079, %1078, %1078, %1078 : (tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x2x4x4xf32>
    %1083 = stablehlo.dynamic_update_slice %arg42, %1081, %1079, %1078, %1078 : (tensor<1x3x16xf32>, tensor<1x3x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x3x16xf32>
    return %1068#1, %915, %917, %1082, %1083 : tensor<i32>, tensor<1x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<1x2x4x4xf32>, tensor<1x3x16xf32>
  }
}
