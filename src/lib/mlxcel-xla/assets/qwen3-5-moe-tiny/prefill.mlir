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
    %140 = stablehlo.convert %139 : (tensor<256xi1>) -> tensor<256xi32>
    %141 = stablehlo.negate %140 : tensor<256xi32>
    %142 = stablehlo.broadcast_in_dim %141, dims = [0] : (tensor<256xi32>) -> tensor<256x2x4xi32>
    %143 = stablehlo.bitcast_convert %136 : (tensor<256x2x4xf32>) -> tensor<256x2x4xi32>
    %144 = stablehlo.and %143, %142 : tensor<256x2x4xi32>
    %145 = stablehlo.bitcast_convert %144 : (tensor<256x2x4xi32>) -> tensor<256x2x4xf32>
    %146 = stablehlo.broadcast_in_dim %141, dims = [0] : (tensor<256xi32>) -> tensor<256x2x4xi32>
    %147 = stablehlo.bitcast_convert %133 : (tensor<256x2x4xf32>) -> tensor<256x2x4xi32>
    %148 = stablehlo.and %147, %146 : tensor<256x2x4xi32>
    %149 = stablehlo.bitcast_convert %148 : (tensor<256x2x4xi32>) -> tensor<256x2x4xf32>
    %150 = stablehlo.broadcast_in_dim %141, dims = [0] : (tensor<256xi32>) -> tensor<256x2x4xi32>
    %151 = stablehlo.bitcast_convert %92 : (tensor<256x2x4xf32>) -> tensor<256x2x4xi32>
    %152 = stablehlo.and %151, %150 : tensor<256x2x4xi32>
    %153 = stablehlo.bitcast_convert %152 : (tensor<256x2x4xi32>) -> tensor<256x2x4xf32>
    %154 = stablehlo.broadcast_in_dim %141, dims = [0] : (tensor<256xi32>) -> tensor<256x2xi32>
    %155 = stablehlo.bitcast_convert %110 : (tensor<256x2xf32>) -> tensor<256x2xi32>
    %156 = stablehlo.and %155, %154 : tensor<256x2xi32>
    %157 = stablehlo.bitcast_convert %156 : (tensor<256x2xi32>) -> tensor<256x2xf32>
    %158 = stablehlo.broadcast_in_dim %141, dims = [0] : (tensor<256xi32>) -> tensor<256x2xi32>
    %159 = stablehlo.bitcast_convert %115 : (tensor<256x2xf32>) -> tensor<256x2xi32>
    %160 = stablehlo.and %159, %158 : tensor<256x2xi32>
    %161 = stablehlo.bitcast_convert %160 : (tensor<256x2xi32>) -> tensor<256x2xf32>
    %162 = stablehlo.reshape %145 : (tensor<256x2x4xf32>) -> tensor<4x64x2x4xf32>
    %163 = stablehlo.transpose %162, dims = [0, 2, 1, 3] : (tensor<4x64x2x4xf32>) -> tensor<4x2x64x4xf32>
    %164 = stablehlo.reshape %149 : (tensor<256x2x4xf32>) -> tensor<4x64x2x4xf32>
    %165 = stablehlo.transpose %164, dims = [0, 2, 1, 3] : (tensor<4x64x2x4xf32>) -> tensor<4x2x64x4xf32>
    %166 = stablehlo.reshape %153 : (tensor<256x2x4xf32>) -> tensor<4x64x2x4xf32>
    %167 = stablehlo.transpose %166, dims = [0, 2, 1, 3] : (tensor<4x64x2x4xf32>) -> tensor<4x2x64x4xf32>
    %168 = stablehlo.reshape %161 : (tensor<256x2xf32>) -> tensor<4x64x2xf32>
    %169 = stablehlo.transpose %168, dims = [0, 2, 1] : (tensor<4x64x2xf32>) -> tensor<4x2x64xf32>
    %170 = stablehlo.reshape %157 : (tensor<256x2xf32>) -> tensor<4x64x2xf32>
    %171 = stablehlo.transpose %170, dims = [0, 2, 1] : (tensor<4x64x2xf32>) -> tensor<4x2x64xf32>
    %172 = stablehlo.slice %171 [0:4, 0:2, 0:63] : (tensor<4x2x64xf32>) -> tensor<4x2x63xf32>
    %173 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %174 = "stablehlo.pad"(%172, %173) {edge_padding_low = array<i64: 0, 0, 1>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x63xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %175 = stablehlo.add %171, %174 : tensor<4x2x64xf32>
    %176 = stablehlo.slice %175 [0:4, 0:2, 0:62] : (tensor<4x2x64xf32>) -> tensor<4x2x62xf32>
    %177 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %178 = "stablehlo.pad"(%176, %177) {edge_padding_low = array<i64: 0, 0, 2>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x62xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %179 = stablehlo.add %175, %178 : tensor<4x2x64xf32>
    %180 = stablehlo.slice %179 [0:4, 0:2, 0:60] : (tensor<4x2x64xf32>) -> tensor<4x2x60xf32>
    %181 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %182 = "stablehlo.pad"(%180, %181) {edge_padding_low = array<i64: 0, 0, 4>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x60xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %183 = stablehlo.add %179, %182 : tensor<4x2x64xf32>
    %184 = stablehlo.slice %183 [0:4, 0:2, 0:56] : (tensor<4x2x64xf32>) -> tensor<4x2x56xf32>
    %185 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %186 = "stablehlo.pad"(%184, %185) {edge_padding_low = array<i64: 0, 0, 8>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x56xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %187 = stablehlo.add %183, %186 : tensor<4x2x64xf32>
    %188 = stablehlo.slice %187 [0:4, 0:2, 0:48] : (tensor<4x2x64xf32>) -> tensor<4x2x48xf32>
    %189 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %190 = "stablehlo.pad"(%188, %189) {edge_padding_low = array<i64: 0, 0, 16>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x48xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %191 = stablehlo.add %187, %190 : tensor<4x2x64xf32>
    %192 = stablehlo.slice %191 [0:4, 0:2, 0:32] : (tensor<4x2x64xf32>) -> tensor<4x2x32xf32>
    %193 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %194 = "stablehlo.pad"(%192, %193) {edge_padding_low = array<i64: 0, 0, 32>, edge_padding_high = array<i64: 0, 0, 0>, interior_padding = array<i64: 0, 0, 0>} : (tensor<4x2x32xf32>, tensor<f32>) -> tensor<4x2x64xf32>
    %195 = stablehlo.add %191, %194 : tensor<4x2x64xf32>
    %196 = stablehlo.exponential %195 : tensor<4x2x64xf32>
    %197 = stablehlo.slice %195 [0:4, 0:2, 63:64] : (tensor<4x2x64xf32>) -> tensor<4x2x1xf32>
    %198 = stablehlo.broadcast_in_dim %195, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x64xf32>
    %199 = stablehlo.broadcast_in_dim %195, dims = [0, 1, 3] : (tensor<4x2x64xf32>) -> tensor<4x2x64x64xf32>
    %200 = stablehlo.subtract %198, %199 : tensor<4x2x64x64xf32>
    %201 = stablehlo.iota dim = 0 : tensor<64xi32>
    %202 = stablehlo.broadcast_in_dim %201, dims = [2] : (tensor<64xi32>) -> tensor<4x2x64x64xi32>
    %203 = stablehlo.iota dim = 0 : tensor<64xi32>
    %204 = stablehlo.broadcast_in_dim %203, dims = [3] : (tensor<64xi32>) -> tensor<4x2x64x64xi32>
    %205 = stablehlo.compare GE, %202, %204, SIGNED : (tensor<4x2x64x64xi32>, tensor<4x2x64x64xi32>) -> tensor<4x2x64x64xi1>
    %206 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %207 = stablehlo.broadcast_in_dim %206, dims = [] : (tensor<f32>) -> tensor<4x2x64x64xf32>
    %208 = stablehlo.select %205, %200, %207 : tensor<4x2x64x64xi1>, tensor<4x2x64x64xf32>
    %209 = stablehlo.exponential %208 : tensor<4x2x64x64xf32>
    %210 = stablehlo.select %205, %209, %207 : tensor<4x2x64x64xi1>, tensor<4x2x64x64xf32>
    %211 = stablehlo.dot_general %165, %165, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<4x2x64x4xf32>, tensor<4x2x64x4xf32>) -> tensor<4x2x64x64xf32>
    %212 = stablehlo.dot_general %163, %165, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3] : (tensor<4x2x64x4xf32>, tensor<4x2x64x4xf32>) -> tensor<4x2x64x64xf32>
    %213 = stablehlo.multiply %211, %210 : tensor<4x2x64x64xf32>
    %214 = stablehlo.multiply %212, %210 : tensor<4x2x64x64xf32>
    %215 = stablehlo.iota dim = 0 : tensor<64xi32>
    %216 = stablehlo.broadcast_in_dim %215, dims = [2] : (tensor<64xi32>) -> tensor<4x2x64x64xi32>
    %217 = stablehlo.iota dim = 0 : tensor<64xi32>
    %218 = stablehlo.broadcast_in_dim %217, dims = [3] : (tensor<64xi32>) -> tensor<4x2x64x64xi32>
    %219 = stablehlo.compare GT, %216, %218, SIGNED : (tensor<4x2x64x64xi32>, tensor<4x2x64x64xi32>) -> tensor<4x2x64x64xi1>
    %220 = stablehlo.convert %219 : (tensor<4x2x64x64xi1>) -> tensor<4x2x64x64xf32>
    %221 = stablehlo.broadcast_in_dim %169, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x64xf32>
    %222 = stablehlo.multiply %221, %213 : tensor<4x2x64x64xf32>
    %223 = stablehlo.multiply %222, %220 : tensor<4x2x64x64xf32>
    %224 = stablehlo.broadcast_in_dim %169, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x1xf32>
    %225 = stablehlo.broadcast_in_dim %224, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x4xf32>
    %226 = stablehlo.multiply %225, %167 : tensor<4x2x64x4xf32>
    %227 = stablehlo.broadcast_in_dim %224, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x4xf32>
    %228 = stablehlo.broadcast_in_dim %196, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x4xf32>
    %229 = stablehlo.multiply %228, %165 : tensor<4x2x64x4xf32>
    %230 = stablehlo.multiply %227, %229 : tensor<4x2x64x4xf32>
    %231 = stablehlo.concatenate %226, %230, dim = 3 : (tensor<4x2x64x4xf32>, tensor<4x2x64x4xf32>) -> tensor<4x2x64x8xf32>
    %232 = stablehlo.slice %231 [0:4, 0:2, 0:1, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %233 = stablehlo.slice %223 [0:4, 0:2, 0:64, 0:1] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %234 = stablehlo.broadcast_in_dim %232, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %235 = stablehlo.broadcast_in_dim %233, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %236 = stablehlo.multiply %235, %234 : tensor<4x2x64x8xf32>
    %237 = stablehlo.subtract %231, %236 : tensor<4x2x64x8xf32>
    %238 = stablehlo.slice %237 [0:4, 0:2, 1:2, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %239 = stablehlo.slice %223 [0:4, 0:2, 0:64, 1:2] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %240 = stablehlo.broadcast_in_dim %238, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %241 = stablehlo.broadcast_in_dim %239, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %242 = stablehlo.multiply %241, %240 : tensor<4x2x64x8xf32>
    %243 = stablehlo.subtract %237, %242 : tensor<4x2x64x8xf32>
    %244 = stablehlo.slice %243 [0:4, 0:2, 2:3, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %245 = stablehlo.slice %223 [0:4, 0:2, 0:64, 2:3] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %246 = stablehlo.broadcast_in_dim %244, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %247 = stablehlo.broadcast_in_dim %245, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %248 = stablehlo.multiply %247, %246 : tensor<4x2x64x8xf32>
    %249 = stablehlo.subtract %243, %248 : tensor<4x2x64x8xf32>
    %250 = stablehlo.slice %249 [0:4, 0:2, 3:4, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %251 = stablehlo.slice %223 [0:4, 0:2, 0:64, 3:4] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %252 = stablehlo.broadcast_in_dim %250, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %253 = stablehlo.broadcast_in_dim %251, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %254 = stablehlo.multiply %253, %252 : tensor<4x2x64x8xf32>
    %255 = stablehlo.subtract %249, %254 : tensor<4x2x64x8xf32>
    %256 = stablehlo.slice %255 [0:4, 0:2, 4:5, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %257 = stablehlo.slice %223 [0:4, 0:2, 0:64, 4:5] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %258 = stablehlo.broadcast_in_dim %256, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %259 = stablehlo.broadcast_in_dim %257, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %260 = stablehlo.multiply %259, %258 : tensor<4x2x64x8xf32>
    %261 = stablehlo.subtract %255, %260 : tensor<4x2x64x8xf32>
    %262 = stablehlo.slice %261 [0:4, 0:2, 5:6, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %263 = stablehlo.slice %223 [0:4, 0:2, 0:64, 5:6] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %264 = stablehlo.broadcast_in_dim %262, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %265 = stablehlo.broadcast_in_dim %263, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %266 = stablehlo.multiply %265, %264 : tensor<4x2x64x8xf32>
    %267 = stablehlo.subtract %261, %266 : tensor<4x2x64x8xf32>
    %268 = stablehlo.slice %267 [0:4, 0:2, 6:7, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %269 = stablehlo.slice %223 [0:4, 0:2, 0:64, 6:7] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %270 = stablehlo.broadcast_in_dim %268, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %271 = stablehlo.broadcast_in_dim %269, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %272 = stablehlo.multiply %271, %270 : tensor<4x2x64x8xf32>
    %273 = stablehlo.subtract %267, %272 : tensor<4x2x64x8xf32>
    %274 = stablehlo.slice %273 [0:4, 0:2, 7:8, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %275 = stablehlo.slice %223 [0:4, 0:2, 0:64, 7:8] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %276 = stablehlo.broadcast_in_dim %274, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %277 = stablehlo.broadcast_in_dim %275, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %278 = stablehlo.multiply %277, %276 : tensor<4x2x64x8xf32>
    %279 = stablehlo.subtract %273, %278 : tensor<4x2x64x8xf32>
    %280 = stablehlo.slice %279 [0:4, 0:2, 8:9, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %281 = stablehlo.slice %223 [0:4, 0:2, 0:64, 8:9] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %282 = stablehlo.broadcast_in_dim %280, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %283 = stablehlo.broadcast_in_dim %281, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %284 = stablehlo.multiply %283, %282 : tensor<4x2x64x8xf32>
    %285 = stablehlo.subtract %279, %284 : tensor<4x2x64x8xf32>
    %286 = stablehlo.slice %285 [0:4, 0:2, 9:10, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %287 = stablehlo.slice %223 [0:4, 0:2, 0:64, 9:10] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %288 = stablehlo.broadcast_in_dim %286, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %289 = stablehlo.broadcast_in_dim %287, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %290 = stablehlo.multiply %289, %288 : tensor<4x2x64x8xf32>
    %291 = stablehlo.subtract %285, %290 : tensor<4x2x64x8xf32>
    %292 = stablehlo.slice %291 [0:4, 0:2, 10:11, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %293 = stablehlo.slice %223 [0:4, 0:2, 0:64, 10:11] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %294 = stablehlo.broadcast_in_dim %292, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %295 = stablehlo.broadcast_in_dim %293, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %296 = stablehlo.multiply %295, %294 : tensor<4x2x64x8xf32>
    %297 = stablehlo.subtract %291, %296 : tensor<4x2x64x8xf32>
    %298 = stablehlo.slice %297 [0:4, 0:2, 11:12, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %299 = stablehlo.slice %223 [0:4, 0:2, 0:64, 11:12] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %300 = stablehlo.broadcast_in_dim %298, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %301 = stablehlo.broadcast_in_dim %299, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %302 = stablehlo.multiply %301, %300 : tensor<4x2x64x8xf32>
    %303 = stablehlo.subtract %297, %302 : tensor<4x2x64x8xf32>
    %304 = stablehlo.slice %303 [0:4, 0:2, 12:13, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %305 = stablehlo.slice %223 [0:4, 0:2, 0:64, 12:13] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %306 = stablehlo.broadcast_in_dim %304, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %307 = stablehlo.broadcast_in_dim %305, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %308 = stablehlo.multiply %307, %306 : tensor<4x2x64x8xf32>
    %309 = stablehlo.subtract %303, %308 : tensor<4x2x64x8xf32>
    %310 = stablehlo.slice %309 [0:4, 0:2, 13:14, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %311 = stablehlo.slice %223 [0:4, 0:2, 0:64, 13:14] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %312 = stablehlo.broadcast_in_dim %310, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %313 = stablehlo.broadcast_in_dim %311, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %314 = stablehlo.multiply %313, %312 : tensor<4x2x64x8xf32>
    %315 = stablehlo.subtract %309, %314 : tensor<4x2x64x8xf32>
    %316 = stablehlo.slice %315 [0:4, 0:2, 14:15, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %317 = stablehlo.slice %223 [0:4, 0:2, 0:64, 14:15] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %318 = stablehlo.broadcast_in_dim %316, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %319 = stablehlo.broadcast_in_dim %317, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %320 = stablehlo.multiply %319, %318 : tensor<4x2x64x8xf32>
    %321 = stablehlo.subtract %315, %320 : tensor<4x2x64x8xf32>
    %322 = stablehlo.slice %321 [0:4, 0:2, 15:16, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %323 = stablehlo.slice %223 [0:4, 0:2, 0:64, 15:16] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %324 = stablehlo.broadcast_in_dim %322, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %325 = stablehlo.broadcast_in_dim %323, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %326 = stablehlo.multiply %325, %324 : tensor<4x2x64x8xf32>
    %327 = stablehlo.subtract %321, %326 : tensor<4x2x64x8xf32>
    %328 = stablehlo.slice %327 [0:4, 0:2, 16:17, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %329 = stablehlo.slice %223 [0:4, 0:2, 0:64, 16:17] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %330 = stablehlo.broadcast_in_dim %328, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %331 = stablehlo.broadcast_in_dim %329, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %332 = stablehlo.multiply %331, %330 : tensor<4x2x64x8xf32>
    %333 = stablehlo.subtract %327, %332 : tensor<4x2x64x8xf32>
    %334 = stablehlo.slice %333 [0:4, 0:2, 17:18, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %335 = stablehlo.slice %223 [0:4, 0:2, 0:64, 17:18] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %336 = stablehlo.broadcast_in_dim %334, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %337 = stablehlo.broadcast_in_dim %335, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %338 = stablehlo.multiply %337, %336 : tensor<4x2x64x8xf32>
    %339 = stablehlo.subtract %333, %338 : tensor<4x2x64x8xf32>
    %340 = stablehlo.slice %339 [0:4, 0:2, 18:19, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %341 = stablehlo.slice %223 [0:4, 0:2, 0:64, 18:19] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %342 = stablehlo.broadcast_in_dim %340, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %343 = stablehlo.broadcast_in_dim %341, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %344 = stablehlo.multiply %343, %342 : tensor<4x2x64x8xf32>
    %345 = stablehlo.subtract %339, %344 : tensor<4x2x64x8xf32>
    %346 = stablehlo.slice %345 [0:4, 0:2, 19:20, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %347 = stablehlo.slice %223 [0:4, 0:2, 0:64, 19:20] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %348 = stablehlo.broadcast_in_dim %346, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %349 = stablehlo.broadcast_in_dim %347, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %350 = stablehlo.multiply %349, %348 : tensor<4x2x64x8xf32>
    %351 = stablehlo.subtract %345, %350 : tensor<4x2x64x8xf32>
    %352 = stablehlo.slice %351 [0:4, 0:2, 20:21, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %353 = stablehlo.slice %223 [0:4, 0:2, 0:64, 20:21] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %354 = stablehlo.broadcast_in_dim %352, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %355 = stablehlo.broadcast_in_dim %353, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %356 = stablehlo.multiply %355, %354 : tensor<4x2x64x8xf32>
    %357 = stablehlo.subtract %351, %356 : tensor<4x2x64x8xf32>
    %358 = stablehlo.slice %357 [0:4, 0:2, 21:22, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %359 = stablehlo.slice %223 [0:4, 0:2, 0:64, 21:22] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %360 = stablehlo.broadcast_in_dim %358, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %361 = stablehlo.broadcast_in_dim %359, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %362 = stablehlo.multiply %361, %360 : tensor<4x2x64x8xf32>
    %363 = stablehlo.subtract %357, %362 : tensor<4x2x64x8xf32>
    %364 = stablehlo.slice %363 [0:4, 0:2, 22:23, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %365 = stablehlo.slice %223 [0:4, 0:2, 0:64, 22:23] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %366 = stablehlo.broadcast_in_dim %364, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %367 = stablehlo.broadcast_in_dim %365, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %368 = stablehlo.multiply %367, %366 : tensor<4x2x64x8xf32>
    %369 = stablehlo.subtract %363, %368 : tensor<4x2x64x8xf32>
    %370 = stablehlo.slice %369 [0:4, 0:2, 23:24, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %371 = stablehlo.slice %223 [0:4, 0:2, 0:64, 23:24] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %372 = stablehlo.broadcast_in_dim %370, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %373 = stablehlo.broadcast_in_dim %371, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %374 = stablehlo.multiply %373, %372 : tensor<4x2x64x8xf32>
    %375 = stablehlo.subtract %369, %374 : tensor<4x2x64x8xf32>
    %376 = stablehlo.slice %375 [0:4, 0:2, 24:25, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %377 = stablehlo.slice %223 [0:4, 0:2, 0:64, 24:25] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %378 = stablehlo.broadcast_in_dim %376, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %379 = stablehlo.broadcast_in_dim %377, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %380 = stablehlo.multiply %379, %378 : tensor<4x2x64x8xf32>
    %381 = stablehlo.subtract %375, %380 : tensor<4x2x64x8xf32>
    %382 = stablehlo.slice %381 [0:4, 0:2, 25:26, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %383 = stablehlo.slice %223 [0:4, 0:2, 0:64, 25:26] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %384 = stablehlo.broadcast_in_dim %382, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %385 = stablehlo.broadcast_in_dim %383, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %386 = stablehlo.multiply %385, %384 : tensor<4x2x64x8xf32>
    %387 = stablehlo.subtract %381, %386 : tensor<4x2x64x8xf32>
    %388 = stablehlo.slice %387 [0:4, 0:2, 26:27, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %389 = stablehlo.slice %223 [0:4, 0:2, 0:64, 26:27] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %390 = stablehlo.broadcast_in_dim %388, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %391 = stablehlo.broadcast_in_dim %389, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %392 = stablehlo.multiply %391, %390 : tensor<4x2x64x8xf32>
    %393 = stablehlo.subtract %387, %392 : tensor<4x2x64x8xf32>
    %394 = stablehlo.slice %393 [0:4, 0:2, 27:28, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %395 = stablehlo.slice %223 [0:4, 0:2, 0:64, 27:28] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %396 = stablehlo.broadcast_in_dim %394, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %397 = stablehlo.broadcast_in_dim %395, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %398 = stablehlo.multiply %397, %396 : tensor<4x2x64x8xf32>
    %399 = stablehlo.subtract %393, %398 : tensor<4x2x64x8xf32>
    %400 = stablehlo.slice %399 [0:4, 0:2, 28:29, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %401 = stablehlo.slice %223 [0:4, 0:2, 0:64, 28:29] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %402 = stablehlo.broadcast_in_dim %400, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %403 = stablehlo.broadcast_in_dim %401, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %404 = stablehlo.multiply %403, %402 : tensor<4x2x64x8xf32>
    %405 = stablehlo.subtract %399, %404 : tensor<4x2x64x8xf32>
    %406 = stablehlo.slice %405 [0:4, 0:2, 29:30, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %407 = stablehlo.slice %223 [0:4, 0:2, 0:64, 29:30] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %408 = stablehlo.broadcast_in_dim %406, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %409 = stablehlo.broadcast_in_dim %407, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %410 = stablehlo.multiply %409, %408 : tensor<4x2x64x8xf32>
    %411 = stablehlo.subtract %405, %410 : tensor<4x2x64x8xf32>
    %412 = stablehlo.slice %411 [0:4, 0:2, 30:31, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %413 = stablehlo.slice %223 [0:4, 0:2, 0:64, 30:31] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %414 = stablehlo.broadcast_in_dim %412, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %415 = stablehlo.broadcast_in_dim %413, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %416 = stablehlo.multiply %415, %414 : tensor<4x2x64x8xf32>
    %417 = stablehlo.subtract %411, %416 : tensor<4x2x64x8xf32>
    %418 = stablehlo.slice %417 [0:4, 0:2, 31:32, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %419 = stablehlo.slice %223 [0:4, 0:2, 0:64, 31:32] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %420 = stablehlo.broadcast_in_dim %418, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %421 = stablehlo.broadcast_in_dim %419, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %422 = stablehlo.multiply %421, %420 : tensor<4x2x64x8xf32>
    %423 = stablehlo.subtract %417, %422 : tensor<4x2x64x8xf32>
    %424 = stablehlo.slice %423 [0:4, 0:2, 32:33, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %425 = stablehlo.slice %223 [0:4, 0:2, 0:64, 32:33] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %426 = stablehlo.broadcast_in_dim %424, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %427 = stablehlo.broadcast_in_dim %425, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %428 = stablehlo.multiply %427, %426 : tensor<4x2x64x8xf32>
    %429 = stablehlo.subtract %423, %428 : tensor<4x2x64x8xf32>
    %430 = stablehlo.slice %429 [0:4, 0:2, 33:34, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %431 = stablehlo.slice %223 [0:4, 0:2, 0:64, 33:34] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %432 = stablehlo.broadcast_in_dim %430, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %433 = stablehlo.broadcast_in_dim %431, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %434 = stablehlo.multiply %433, %432 : tensor<4x2x64x8xf32>
    %435 = stablehlo.subtract %429, %434 : tensor<4x2x64x8xf32>
    %436 = stablehlo.slice %435 [0:4, 0:2, 34:35, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %437 = stablehlo.slice %223 [0:4, 0:2, 0:64, 34:35] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %438 = stablehlo.broadcast_in_dim %436, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %439 = stablehlo.broadcast_in_dim %437, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %440 = stablehlo.multiply %439, %438 : tensor<4x2x64x8xf32>
    %441 = stablehlo.subtract %435, %440 : tensor<4x2x64x8xf32>
    %442 = stablehlo.slice %441 [0:4, 0:2, 35:36, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %443 = stablehlo.slice %223 [0:4, 0:2, 0:64, 35:36] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %444 = stablehlo.broadcast_in_dim %442, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %445 = stablehlo.broadcast_in_dim %443, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %446 = stablehlo.multiply %445, %444 : tensor<4x2x64x8xf32>
    %447 = stablehlo.subtract %441, %446 : tensor<4x2x64x8xf32>
    %448 = stablehlo.slice %447 [0:4, 0:2, 36:37, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %449 = stablehlo.slice %223 [0:4, 0:2, 0:64, 36:37] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %450 = stablehlo.broadcast_in_dim %448, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %451 = stablehlo.broadcast_in_dim %449, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %452 = stablehlo.multiply %451, %450 : tensor<4x2x64x8xf32>
    %453 = stablehlo.subtract %447, %452 : tensor<4x2x64x8xf32>
    %454 = stablehlo.slice %453 [0:4, 0:2, 37:38, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %455 = stablehlo.slice %223 [0:4, 0:2, 0:64, 37:38] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %456 = stablehlo.broadcast_in_dim %454, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %457 = stablehlo.broadcast_in_dim %455, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %458 = stablehlo.multiply %457, %456 : tensor<4x2x64x8xf32>
    %459 = stablehlo.subtract %453, %458 : tensor<4x2x64x8xf32>
    %460 = stablehlo.slice %459 [0:4, 0:2, 38:39, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %461 = stablehlo.slice %223 [0:4, 0:2, 0:64, 38:39] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %462 = stablehlo.broadcast_in_dim %460, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %463 = stablehlo.broadcast_in_dim %461, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %464 = stablehlo.multiply %463, %462 : tensor<4x2x64x8xf32>
    %465 = stablehlo.subtract %459, %464 : tensor<4x2x64x8xf32>
    %466 = stablehlo.slice %465 [0:4, 0:2, 39:40, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %467 = stablehlo.slice %223 [0:4, 0:2, 0:64, 39:40] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %468 = stablehlo.broadcast_in_dim %466, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %469 = stablehlo.broadcast_in_dim %467, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %470 = stablehlo.multiply %469, %468 : tensor<4x2x64x8xf32>
    %471 = stablehlo.subtract %465, %470 : tensor<4x2x64x8xf32>
    %472 = stablehlo.slice %471 [0:4, 0:2, 40:41, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %473 = stablehlo.slice %223 [0:4, 0:2, 0:64, 40:41] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %474 = stablehlo.broadcast_in_dim %472, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %475 = stablehlo.broadcast_in_dim %473, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %476 = stablehlo.multiply %475, %474 : tensor<4x2x64x8xf32>
    %477 = stablehlo.subtract %471, %476 : tensor<4x2x64x8xf32>
    %478 = stablehlo.slice %477 [0:4, 0:2, 41:42, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %479 = stablehlo.slice %223 [0:4, 0:2, 0:64, 41:42] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %480 = stablehlo.broadcast_in_dim %478, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %481 = stablehlo.broadcast_in_dim %479, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %482 = stablehlo.multiply %481, %480 : tensor<4x2x64x8xf32>
    %483 = stablehlo.subtract %477, %482 : tensor<4x2x64x8xf32>
    %484 = stablehlo.slice %483 [0:4, 0:2, 42:43, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %485 = stablehlo.slice %223 [0:4, 0:2, 0:64, 42:43] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %486 = stablehlo.broadcast_in_dim %484, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %487 = stablehlo.broadcast_in_dim %485, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %488 = stablehlo.multiply %487, %486 : tensor<4x2x64x8xf32>
    %489 = stablehlo.subtract %483, %488 : tensor<4x2x64x8xf32>
    %490 = stablehlo.slice %489 [0:4, 0:2, 43:44, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %491 = stablehlo.slice %223 [0:4, 0:2, 0:64, 43:44] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %492 = stablehlo.broadcast_in_dim %490, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %493 = stablehlo.broadcast_in_dim %491, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %494 = stablehlo.multiply %493, %492 : tensor<4x2x64x8xf32>
    %495 = stablehlo.subtract %489, %494 : tensor<4x2x64x8xf32>
    %496 = stablehlo.slice %495 [0:4, 0:2, 44:45, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %497 = stablehlo.slice %223 [0:4, 0:2, 0:64, 44:45] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %498 = stablehlo.broadcast_in_dim %496, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %499 = stablehlo.broadcast_in_dim %497, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %500 = stablehlo.multiply %499, %498 : tensor<4x2x64x8xf32>
    %501 = stablehlo.subtract %495, %500 : tensor<4x2x64x8xf32>
    %502 = stablehlo.slice %501 [0:4, 0:2, 45:46, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %503 = stablehlo.slice %223 [0:4, 0:2, 0:64, 45:46] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %504 = stablehlo.broadcast_in_dim %502, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %505 = stablehlo.broadcast_in_dim %503, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %506 = stablehlo.multiply %505, %504 : tensor<4x2x64x8xf32>
    %507 = stablehlo.subtract %501, %506 : tensor<4x2x64x8xf32>
    %508 = stablehlo.slice %507 [0:4, 0:2, 46:47, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %509 = stablehlo.slice %223 [0:4, 0:2, 0:64, 46:47] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %510 = stablehlo.broadcast_in_dim %508, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %511 = stablehlo.broadcast_in_dim %509, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %512 = stablehlo.multiply %511, %510 : tensor<4x2x64x8xf32>
    %513 = stablehlo.subtract %507, %512 : tensor<4x2x64x8xf32>
    %514 = stablehlo.slice %513 [0:4, 0:2, 47:48, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %515 = stablehlo.slice %223 [0:4, 0:2, 0:64, 47:48] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %516 = stablehlo.broadcast_in_dim %514, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %517 = stablehlo.broadcast_in_dim %515, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %518 = stablehlo.multiply %517, %516 : tensor<4x2x64x8xf32>
    %519 = stablehlo.subtract %513, %518 : tensor<4x2x64x8xf32>
    %520 = stablehlo.slice %519 [0:4, 0:2, 48:49, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %521 = stablehlo.slice %223 [0:4, 0:2, 0:64, 48:49] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %522 = stablehlo.broadcast_in_dim %520, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %523 = stablehlo.broadcast_in_dim %521, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %524 = stablehlo.multiply %523, %522 : tensor<4x2x64x8xf32>
    %525 = stablehlo.subtract %519, %524 : tensor<4x2x64x8xf32>
    %526 = stablehlo.slice %525 [0:4, 0:2, 49:50, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %527 = stablehlo.slice %223 [0:4, 0:2, 0:64, 49:50] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %528 = stablehlo.broadcast_in_dim %526, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %529 = stablehlo.broadcast_in_dim %527, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %530 = stablehlo.multiply %529, %528 : tensor<4x2x64x8xf32>
    %531 = stablehlo.subtract %525, %530 : tensor<4x2x64x8xf32>
    %532 = stablehlo.slice %531 [0:4, 0:2, 50:51, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %533 = stablehlo.slice %223 [0:4, 0:2, 0:64, 50:51] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %534 = stablehlo.broadcast_in_dim %532, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %535 = stablehlo.broadcast_in_dim %533, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %536 = stablehlo.multiply %535, %534 : tensor<4x2x64x8xf32>
    %537 = stablehlo.subtract %531, %536 : tensor<4x2x64x8xf32>
    %538 = stablehlo.slice %537 [0:4, 0:2, 51:52, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %539 = stablehlo.slice %223 [0:4, 0:2, 0:64, 51:52] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %540 = stablehlo.broadcast_in_dim %538, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %541 = stablehlo.broadcast_in_dim %539, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %542 = stablehlo.multiply %541, %540 : tensor<4x2x64x8xf32>
    %543 = stablehlo.subtract %537, %542 : tensor<4x2x64x8xf32>
    %544 = stablehlo.slice %543 [0:4, 0:2, 52:53, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %545 = stablehlo.slice %223 [0:4, 0:2, 0:64, 52:53] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %546 = stablehlo.broadcast_in_dim %544, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %547 = stablehlo.broadcast_in_dim %545, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %548 = stablehlo.multiply %547, %546 : tensor<4x2x64x8xf32>
    %549 = stablehlo.subtract %543, %548 : tensor<4x2x64x8xf32>
    %550 = stablehlo.slice %549 [0:4, 0:2, 53:54, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %551 = stablehlo.slice %223 [0:4, 0:2, 0:64, 53:54] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %552 = stablehlo.broadcast_in_dim %550, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %553 = stablehlo.broadcast_in_dim %551, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %554 = stablehlo.multiply %553, %552 : tensor<4x2x64x8xf32>
    %555 = stablehlo.subtract %549, %554 : tensor<4x2x64x8xf32>
    %556 = stablehlo.slice %555 [0:4, 0:2, 54:55, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %557 = stablehlo.slice %223 [0:4, 0:2, 0:64, 54:55] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %558 = stablehlo.broadcast_in_dim %556, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %559 = stablehlo.broadcast_in_dim %557, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %560 = stablehlo.multiply %559, %558 : tensor<4x2x64x8xf32>
    %561 = stablehlo.subtract %555, %560 : tensor<4x2x64x8xf32>
    %562 = stablehlo.slice %561 [0:4, 0:2, 55:56, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %563 = stablehlo.slice %223 [0:4, 0:2, 0:64, 55:56] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %564 = stablehlo.broadcast_in_dim %562, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %565 = stablehlo.broadcast_in_dim %563, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %566 = stablehlo.multiply %565, %564 : tensor<4x2x64x8xf32>
    %567 = stablehlo.subtract %561, %566 : tensor<4x2x64x8xf32>
    %568 = stablehlo.slice %567 [0:4, 0:2, 56:57, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %569 = stablehlo.slice %223 [0:4, 0:2, 0:64, 56:57] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %570 = stablehlo.broadcast_in_dim %568, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %571 = stablehlo.broadcast_in_dim %569, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %572 = stablehlo.multiply %571, %570 : tensor<4x2x64x8xf32>
    %573 = stablehlo.subtract %567, %572 : tensor<4x2x64x8xf32>
    %574 = stablehlo.slice %573 [0:4, 0:2, 57:58, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %575 = stablehlo.slice %223 [0:4, 0:2, 0:64, 57:58] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %576 = stablehlo.broadcast_in_dim %574, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %577 = stablehlo.broadcast_in_dim %575, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %578 = stablehlo.multiply %577, %576 : tensor<4x2x64x8xf32>
    %579 = stablehlo.subtract %573, %578 : tensor<4x2x64x8xf32>
    %580 = stablehlo.slice %579 [0:4, 0:2, 58:59, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %581 = stablehlo.slice %223 [0:4, 0:2, 0:64, 58:59] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %582 = stablehlo.broadcast_in_dim %580, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %583 = stablehlo.broadcast_in_dim %581, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %584 = stablehlo.multiply %583, %582 : tensor<4x2x64x8xf32>
    %585 = stablehlo.subtract %579, %584 : tensor<4x2x64x8xf32>
    %586 = stablehlo.slice %585 [0:4, 0:2, 59:60, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %587 = stablehlo.slice %223 [0:4, 0:2, 0:64, 59:60] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %588 = stablehlo.broadcast_in_dim %586, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %589 = stablehlo.broadcast_in_dim %587, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %590 = stablehlo.multiply %589, %588 : tensor<4x2x64x8xf32>
    %591 = stablehlo.subtract %585, %590 : tensor<4x2x64x8xf32>
    %592 = stablehlo.slice %591 [0:4, 0:2, 60:61, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %593 = stablehlo.slice %223 [0:4, 0:2, 0:64, 60:61] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %594 = stablehlo.broadcast_in_dim %592, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %595 = stablehlo.broadcast_in_dim %593, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %596 = stablehlo.multiply %595, %594 : tensor<4x2x64x8xf32>
    %597 = stablehlo.subtract %591, %596 : tensor<4x2x64x8xf32>
    %598 = stablehlo.slice %597 [0:4, 0:2, 61:62, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %599 = stablehlo.slice %223 [0:4, 0:2, 0:64, 61:62] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %600 = stablehlo.broadcast_in_dim %598, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %601 = stablehlo.broadcast_in_dim %599, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %602 = stablehlo.multiply %601, %600 : tensor<4x2x64x8xf32>
    %603 = stablehlo.subtract %597, %602 : tensor<4x2x64x8xf32>
    %604 = stablehlo.slice %603 [0:4, 0:2, 62:63, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %605 = stablehlo.slice %223 [0:4, 0:2, 0:64, 62:63] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %606 = stablehlo.broadcast_in_dim %604, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %607 = stablehlo.broadcast_in_dim %605, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %608 = stablehlo.multiply %607, %606 : tensor<4x2x64x8xf32>
    %609 = stablehlo.subtract %603, %608 : tensor<4x2x64x8xf32>
    %610 = stablehlo.slice %609 [0:4, 0:2, 63:64, 0:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x1x8xf32>
    %611 = stablehlo.slice %223 [0:4, 0:2, 0:64, 63:64] : (tensor<4x2x64x64xf32>) -> tensor<4x2x64x1xf32>
    %612 = stablehlo.broadcast_in_dim %610, dims = [0, 1, 2, 3] : (tensor<4x2x1x8xf32>) -> tensor<4x2x64x8xf32>
    %613 = stablehlo.broadcast_in_dim %611, dims = [0, 1, 2, 3] : (tensor<4x2x64x1xf32>) -> tensor<4x2x64x8xf32>
    %614 = stablehlo.multiply %613, %612 : tensor<4x2x64x8xf32>
    %615 = stablehlo.subtract %609, %614 : tensor<4x2x64x8xf32>
    %616 = stablehlo.slice %615 [0:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x8xf32>) -> tensor<4x2x64x4xf32>
    %617 = stablehlo.slice %615 [0:4, 0:2, 0:64, 4:8] : (tensor<4x2x64x8xf32>) -> tensor<4x2x64x4xf32>
    %618 = stablehlo.broadcast_in_dim %197, dims = [0, 1, 2] : (tensor<4x2x1xf32>) -> tensor<4x2x64xf32>
    %619 = stablehlo.subtract %618, %195 : tensor<4x2x64xf32>
    %620 = stablehlo.exponential %619 : tensor<4x2x64xf32>
    %621 = stablehlo.broadcast_in_dim %620, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x4xf32>
    %622 = stablehlo.multiply %165, %621 : tensor<4x2x64x4xf32>
    %623 = stablehlo.broadcast_in_dim %196, dims = [0, 1, 2] : (tensor<4x2x64xf32>) -> tensor<4x2x64x4xf32>
    %624 = stablehlo.multiply %163, %623 : tensor<4x2x64x4xf32>
    %625 = stablehlo.slice %196 [0:4, 0:2, 63:64] : (tensor<4x2x64xf32>) -> tensor<4x2x1xf32>
    %626 = stablehlo.reshape %625 : (tensor<4x2x1xf32>) -> tensor<4x2xf32>
    %627 = stablehlo.slice %214 [0:1, 0:2, 0:64, 0:64] : (tensor<4x2x64x64xf32>) -> tensor<1x2x64x64xf32>
    %628 = stablehlo.reshape %627 : (tensor<1x2x64x64xf32>) -> tensor<2x64x64xf32>
    %629 = stablehlo.slice %624 [0:1, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %630 = stablehlo.reshape %629 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %631 = stablehlo.slice %616 [0:1, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %632 = stablehlo.reshape %631 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %633 = stablehlo.slice %617 [0:1, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %634 = stablehlo.reshape %633 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %635 = stablehlo.slice %622 [0:1, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %636 = stablehlo.reshape %635 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %637 = stablehlo.slice %626 [0:1, 0:2] : (tensor<4x2xf32>) -> tensor<1x2xf32>
    %638 = stablehlo.reshape %637 : (tensor<1x2xf32>) -> tensor<2xf32>
    %639 = stablehlo.dot_general %634, %29, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %640 = stablehlo.subtract %632, %639 : tensor<2x64x4xf32>
    %641 = stablehlo.dot_general %630, %29, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %642 = stablehlo.dot_general %628, %640, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x64xf32>, tensor<2x64x4xf32>) -> tensor<2x64x4xf32>
    %643 = stablehlo.add %641, %642 : tensor<2x64x4xf32>
    %644 = stablehlo.broadcast_in_dim %638, dims = [0] : (tensor<2xf32>) -> tensor<2x4x4xf32>
    %645 = stablehlo.multiply %29, %644 : tensor<2x4x4xf32>
    %646 = stablehlo.dot_general %636, %640, batching_dims = [0] x [0], contracting_dims = [1] x [1] : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x4x4xf32>
    %647 = stablehlo.add %645, %646 : tensor<2x4x4xf32>
    %648 = stablehlo.slice %214 [1:2, 0:2, 0:64, 0:64] : (tensor<4x2x64x64xf32>) -> tensor<1x2x64x64xf32>
    %649 = stablehlo.reshape %648 : (tensor<1x2x64x64xf32>) -> tensor<2x64x64xf32>
    %650 = stablehlo.slice %624 [1:2, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %651 = stablehlo.reshape %650 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %652 = stablehlo.slice %616 [1:2, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %653 = stablehlo.reshape %652 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %654 = stablehlo.slice %617 [1:2, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %655 = stablehlo.reshape %654 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %656 = stablehlo.slice %622 [1:2, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %657 = stablehlo.reshape %656 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %658 = stablehlo.slice %626 [1:2, 0:2] : (tensor<4x2xf32>) -> tensor<1x2xf32>
    %659 = stablehlo.reshape %658 : (tensor<1x2xf32>) -> tensor<2xf32>
    %660 = stablehlo.dot_general %655, %647, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %661 = stablehlo.subtract %653, %660 : tensor<2x64x4xf32>
    %662 = stablehlo.dot_general %651, %647, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %663 = stablehlo.dot_general %649, %661, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x64xf32>, tensor<2x64x4xf32>) -> tensor<2x64x4xf32>
    %664 = stablehlo.add %662, %663 : tensor<2x64x4xf32>
    %665 = stablehlo.broadcast_in_dim %659, dims = [0] : (tensor<2xf32>) -> tensor<2x4x4xf32>
    %666 = stablehlo.multiply %647, %665 : tensor<2x4x4xf32>
    %667 = stablehlo.dot_general %657, %661, batching_dims = [0] x [0], contracting_dims = [1] x [1] : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x4x4xf32>
    %668 = stablehlo.add %666, %667 : tensor<2x4x4xf32>
    %669 = stablehlo.slice %214 [2:3, 0:2, 0:64, 0:64] : (tensor<4x2x64x64xf32>) -> tensor<1x2x64x64xf32>
    %670 = stablehlo.reshape %669 : (tensor<1x2x64x64xf32>) -> tensor<2x64x64xf32>
    %671 = stablehlo.slice %624 [2:3, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %672 = stablehlo.reshape %671 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %673 = stablehlo.slice %616 [2:3, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %674 = stablehlo.reshape %673 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %675 = stablehlo.slice %617 [2:3, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %676 = stablehlo.reshape %675 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %677 = stablehlo.slice %622 [2:3, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %678 = stablehlo.reshape %677 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %679 = stablehlo.slice %626 [2:3, 0:2] : (tensor<4x2xf32>) -> tensor<1x2xf32>
    %680 = stablehlo.reshape %679 : (tensor<1x2xf32>) -> tensor<2xf32>
    %681 = stablehlo.dot_general %676, %668, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %682 = stablehlo.subtract %674, %681 : tensor<2x64x4xf32>
    %683 = stablehlo.dot_general %672, %668, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %684 = stablehlo.dot_general %670, %682, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x64xf32>, tensor<2x64x4xf32>) -> tensor<2x64x4xf32>
    %685 = stablehlo.add %683, %684 : tensor<2x64x4xf32>
    %686 = stablehlo.broadcast_in_dim %680, dims = [0] : (tensor<2xf32>) -> tensor<2x4x4xf32>
    %687 = stablehlo.multiply %668, %686 : tensor<2x4x4xf32>
    %688 = stablehlo.dot_general %678, %682, batching_dims = [0] x [0], contracting_dims = [1] x [1] : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x4x4xf32>
    %689 = stablehlo.add %687, %688 : tensor<2x4x4xf32>
    %690 = stablehlo.slice %214 [3:4, 0:2, 0:64, 0:64] : (tensor<4x2x64x64xf32>) -> tensor<1x2x64x64xf32>
    %691 = stablehlo.reshape %690 : (tensor<1x2x64x64xf32>) -> tensor<2x64x64xf32>
    %692 = stablehlo.slice %624 [3:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %693 = stablehlo.reshape %692 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %694 = stablehlo.slice %616 [3:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %695 = stablehlo.reshape %694 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %696 = stablehlo.slice %617 [3:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %697 = stablehlo.reshape %696 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %698 = stablehlo.slice %622 [3:4, 0:2, 0:64, 0:4] : (tensor<4x2x64x4xf32>) -> tensor<1x2x64x4xf32>
    %699 = stablehlo.reshape %698 : (tensor<1x2x64x4xf32>) -> tensor<2x64x4xf32>
    %700 = stablehlo.slice %626 [3:4, 0:2] : (tensor<4x2xf32>) -> tensor<1x2xf32>
    %701 = stablehlo.reshape %700 : (tensor<1x2xf32>) -> tensor<2xf32>
    %702 = stablehlo.dot_general %697, %689, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %703 = stablehlo.subtract %695, %702 : tensor<2x64x4xf32>
    %704 = stablehlo.dot_general %693, %689, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x4xf32>, tensor<2x4x4xf32>) -> tensor<2x64x4xf32>
    %705 = stablehlo.dot_general %691, %703, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x64x64xf32>, tensor<2x64x4xf32>) -> tensor<2x64x4xf32>
    %706 = stablehlo.add %704, %705 : tensor<2x64x4xf32>
    %707 = stablehlo.broadcast_in_dim %701, dims = [0] : (tensor<2xf32>) -> tensor<2x4x4xf32>
    %708 = stablehlo.multiply %689, %707 : tensor<2x4x4xf32>
    %709 = stablehlo.dot_general %699, %703, batching_dims = [0] x [0], contracting_dims = [1] x [1] : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x4x4xf32>
    %710 = stablehlo.add %708, %709 : tensor<2x4x4xf32>
    %711 = stablehlo.concatenate %643, %664, dim = 1 : (tensor<2x64x4xf32>, tensor<2x64x4xf32>) -> tensor<2x128x4xf32>
    %712 = stablehlo.concatenate %711, %685, dim = 1 : (tensor<2x128x4xf32>, tensor<2x64x4xf32>) -> tensor<2x192x4xf32>
    %713 = stablehlo.concatenate %712, %706, dim = 1 : (tensor<2x192x4xf32>, tensor<2x64x4xf32>) -> tensor<2x256x4xf32>
    %714 = stablehlo.transpose %713, dims = [1, 0, 2] : (tensor<2x256x4xf32>) -> tensor<256x2x4xf32>
    %715 = stablehlo.reshape %45 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %716 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %717 = stablehlo.multiply %714, %714 : tensor<256x2x4xf32>
    %718 = stablehlo.reduce(%717 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %719 = stablehlo.broadcast_in_dim %716, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %720 = stablehlo.divide %718, %719 : tensor<256x2xf32>
    %721 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %722 = stablehlo.add %720, %721 : tensor<256x2xf32>
    %723 = stablehlo.rsqrt %722 : tensor<256x2xf32>
    %724 = stablehlo.broadcast_in_dim %723, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %725 = stablehlo.multiply %714, %724 : tensor<256x2x4xf32>
    %726 = stablehlo.broadcast_in_dim %arg20, dims = [2] : (tensor<4xf32>) -> tensor<256x2x4xf32>
    %727 = stablehlo.multiply %725, %726 : tensor<256x2x4xf32>
    %728 = stablehlo.negate %715 : tensor<256x2x4xf32>
    %729 = stablehlo.exponential %728 : tensor<256x2x4xf32>
    %730 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %731 = stablehlo.broadcast_in_dim %730, dims = [] : (tensor<f32>) -> tensor<256x2x4xf32>
    %732 = stablehlo.add %731, %729 : tensor<256x2x4xf32>
    %733 = stablehlo.divide %731, %732 : tensor<256x2x4xf32>
    %734 = stablehlo.multiply %715, %733 : tensor<256x2x4xf32>
    %735 = stablehlo.multiply %727, %734 : tensor<256x2x4xf32>
    %736 = stablehlo.reshape %735 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %737 = stablehlo.dot_general %736, %arg21, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %738 = stablehlo.add %13, %737 : tensor<256x8xf32>
    %739 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %740 = stablehlo.add %arg4, %739 : tensor<8xf32>
    %741 = stablehlo.multiply %738, %738 : tensor<256x8xf32>
    %742 = stablehlo.reduce(%741 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %743 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %744 = stablehlo.divide %742, %743 : tensor<256xf32>
    %745 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %746 = stablehlo.add %744, %745 : tensor<256xf32>
    %747 = stablehlo.rsqrt %746 : tensor<256xf32>
    %748 = stablehlo.broadcast_in_dim %747, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %749 = stablehlo.multiply %738, %748 : tensor<256x8xf32>
    %750 = stablehlo.broadcast_in_dim %740, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %751 = stablehlo.multiply %749, %750 : tensor<256x8xf32>
    %752 = stablehlo.dot_general %751, %arg5, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %753 = stablehlo.reduce(%752 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %754 = stablehlo.broadcast_in_dim %753, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %755 = stablehlo.subtract %752, %754 : tensor<256x4xf32>
    %756 = stablehlo.exponential %755 : tensor<256x4xf32>
    %757 = stablehlo.reduce(%756 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %758 = stablehlo.broadcast_in_dim %757, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %759 = stablehlo.divide %756, %758 : tensor<256x4xf32>
    %760 = stablehlo.iota dim = 0 : tensor<4xi32>
    %761 = stablehlo.broadcast_in_dim %760, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %762 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %763 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %764 = stablehlo.constant dense<0> : tensor<i32>
    %765 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %766 = stablehlo.iota dim = 1 : tensor<256x4xi32>
    %767:2 = stablehlo.reduce(%759 init: %765), (%766 init: %764) across dimensions = [1] : (tensor<256x4xf32>, tensor<256x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<256xf32>, tensor<256xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %768 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %769 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %770 = stablehlo.or %768, %769 : tensor<i1>
      %771 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %772 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %773 = stablehlo.and %771, %772 : tensor<i1>
      %774 = stablehlo.or %770, %773 : tensor<i1>
      %775 = stablehlo.select %770, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %776 = stablehlo.select %774, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %775, %776 : tensor<f32>, tensor<i32>
    }
    %777 = stablehlo.broadcast_in_dim %767#1, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %778 = stablehlo.compare EQ, %761, %777, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %779 = stablehlo.select %778, %759, %762 : tensor<256x4xi1>, tensor<256x4xf32>
    %780 = stablehlo.reduce(%779 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %781 = stablehlo.select %778, %763, %759 : tensor<256x4xi1>, tensor<256x4xf32>
    %782 = stablehlo.constant dense<0> : tensor<i32>
    %783 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %784 = stablehlo.iota dim = 1 : tensor<256x4xi32>
    %785:2 = stablehlo.reduce(%781 init: %783), (%784 init: %782) across dimensions = [1] : (tensor<256x4xf32>, tensor<256x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<256xf32>, tensor<256xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %786 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %787 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %788 = stablehlo.or %786, %787 : tensor<i1>
      %789 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %790 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %791 = stablehlo.and %789, %790 : tensor<i1>
      %792 = stablehlo.or %788, %791 : tensor<i1>
      %793 = stablehlo.select %788, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %794 = stablehlo.select %792, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %793, %794 : tensor<f32>, tensor<i32>
    }
    %795 = stablehlo.broadcast_in_dim %785#1, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %796 = stablehlo.compare EQ, %761, %795, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %797 = stablehlo.select %796, %781, %762 : tensor<256x4xi1>, tensor<256x4xf32>
    %798 = stablehlo.reduce(%797 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %799 = stablehlo.select %796, %763, %781 : tensor<256x4xi1>, tensor<256x4xf32>
    %800 = stablehlo.add %780, %798 : tensor<256xf32>
    %801 = stablehlo.divide %780, %800 : tensor<256xf32>
    %802 = stablehlo.divide %798, %800 : tensor<256xf32>
    %803 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %804 = stablehlo.broadcast_in_dim %801, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %805 = stablehlo.select %778, %804, %762 : tensor<256x4xi1>, tensor<256x4xf32>
    %806 = stablehlo.add %803, %805 : tensor<256x4xf32>
    %807 = stablehlo.broadcast_in_dim %802, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %808 = stablehlo.select %796, %807, %762 : tensor<256x4xi1>, tensor<256x4xf32>
    %809 = stablehlo.add %806, %808 : tensor<256x4xf32>
    %810 = stablehlo.broadcast_in_dim %751, dims = [1, 2] : (tensor<256x8xf32>) -> tensor<4x256x8xf32>
    %811 = stablehlo.dot_general %810, %arg6, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x8xf32>, tensor<4x6x8xf32>) -> tensor<4x256x6xf32>
    %812 = stablehlo.dot_general %810, %arg7, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x8xf32>, tensor<4x6x8xf32>) -> tensor<4x256x6xf32>
    %813 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x256x6xf32>
    %814 = stablehlo.negate %811 : tensor<4x256x6xf32>
    %815 = stablehlo.exponential %814 : tensor<4x256x6xf32>
    %816 = stablehlo.add %813, %815 : tensor<4x256x6xf32>
    %817 = stablehlo.divide %813, %816 : tensor<4x256x6xf32>
    %818 = stablehlo.multiply %811, %817 : tensor<4x256x6xf32>
    %819 = stablehlo.multiply %818, %812 : tensor<4x256x6xf32>
    %820 = stablehlo.dot_general %819, %arg8, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x6xf32>, tensor<4x8x6xf32>) -> tensor<4x256x8xf32>
    %821 = stablehlo.dot_general %809, %820, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<256x4xf32>, tensor<4x256x8xf32>) -> tensor<256x8xf32>
    %822 = stablehlo.dot_general %751, %arg9, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %823 = stablehlo.dot_general %751, %arg10, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %824 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x6xf32>
    %825 = stablehlo.negate %822 : tensor<256x6xf32>
    %826 = stablehlo.exponential %825 : tensor<256x6xf32>
    %827 = stablehlo.add %824, %826 : tensor<256x6xf32>
    %828 = stablehlo.divide %824, %827 : tensor<256x6xf32>
    %829 = stablehlo.multiply %822, %828 : tensor<256x6xf32>
    %830 = stablehlo.multiply %829, %823 : tensor<256x6xf32>
    %831 = stablehlo.dot_general %830, %arg11, contracting_dims = [1] x [1] : (tensor<256x6xf32>, tensor<8x6xf32>) -> tensor<256x8xf32>
    %832 = stablehlo.dot_general %751, %arg12, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<1x8xf32>) -> tensor<256x1xf32>
    %833 = stablehlo.reshape %832 : (tensor<256x1xf32>) -> tensor<256xf32>
    %834 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %835 = stablehlo.negate %833 : tensor<256xf32>
    %836 = stablehlo.exponential %835 : tensor<256xf32>
    %837 = stablehlo.add %834, %836 : tensor<256xf32>
    %838 = stablehlo.divide %834, %837 : tensor<256xf32>
    %839 = stablehlo.broadcast_in_dim %838, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %840 = stablehlo.multiply %831, %839 : tensor<256x8xf32>
    %841 = stablehlo.add %821, %840 : tensor<256x8xf32>
    %842 = stablehlo.add %738, %841 : tensor<256x8xf32>
    %843 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %844 = stablehlo.add %arg22, %843 : tensor<8xf32>
    %845 = stablehlo.multiply %842, %842 : tensor<256x8xf32>
    %846 = stablehlo.reduce(%845 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %847 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %848 = stablehlo.divide %846, %847 : tensor<256xf32>
    %849 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %850 = stablehlo.add %848, %849 : tensor<256xf32>
    %851 = stablehlo.rsqrt %850 : tensor<256xf32>
    %852 = stablehlo.broadcast_in_dim %851, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %853 = stablehlo.multiply %842, %852 : tensor<256x8xf32>
    %854 = stablehlo.broadcast_in_dim %844, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %855 = stablehlo.multiply %853, %854 : tensor<256x8xf32>
    %856 = stablehlo.dot_general %855, %arg26, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %857 = stablehlo.reshape %856 : (tensor<256x16xf32>) -> tensor<256x2x8xf32>
    %858 = stablehlo.slice %857 [0:256, 0:2, 0:4] : (tensor<256x2x8xf32>) -> tensor<256x2x4xf32>
    %859 = stablehlo.slice %857 [0:256, 0:2, 4:8] : (tensor<256x2x8xf32>) -> tensor<256x2x4xf32>
    %860 = stablehlo.dot_general %855, %arg24, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %861 = stablehlo.reshape %860 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %862 = stablehlo.dot_general %855, %arg27, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %863 = stablehlo.reshape %862 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %864 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %865 = stablehlo.multiply %858, %858 : tensor<256x2x4xf32>
    %866 = stablehlo.reduce(%865 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<256x2x4xf32>, tensor<f32>) -> tensor<256x2xf32>
    %867 = stablehlo.broadcast_in_dim %864, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %868 = stablehlo.divide %866, %867 : tensor<256x2xf32>
    %869 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %870 = stablehlo.add %868, %869 : tensor<256x2xf32>
    %871 = stablehlo.rsqrt %870 : tensor<256x2xf32>
    %872 = stablehlo.broadcast_in_dim %871, dims = [0, 1] : (tensor<256x2xf32>) -> tensor<256x2x4xf32>
    %873 = stablehlo.multiply %858, %872 : tensor<256x2x4xf32>
    %874 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %875 = stablehlo.add %arg28, %874 : tensor<4xf32>
    %876 = stablehlo.broadcast_in_dim %875, dims = [2] : (tensor<4xf32>) -> tensor<256x2x4xf32>
    %877 = stablehlo.multiply %873, %876 : tensor<256x2x4xf32>
    %878 = stablehlo.constant dense<0x40800000> : tensor<f32>
    %879 = stablehlo.multiply %861, %861 : tensor<256x1x4xf32>
    %880 = stablehlo.reduce(%879 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<256x1x4xf32>, tensor<f32>) -> tensor<256x1xf32>
    %881 = stablehlo.broadcast_in_dim %878, dims = [] : (tensor<f32>) -> tensor<256x1xf32>
    %882 = stablehlo.divide %880, %881 : tensor<256x1xf32>
    %883 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256x1xf32>
    %884 = stablehlo.add %882, %883 : tensor<256x1xf32>
    %885 = stablehlo.rsqrt %884 : tensor<256x1xf32>
    %886 = stablehlo.broadcast_in_dim %885, dims = [0, 1] : (tensor<256x1xf32>) -> tensor<256x1x4xf32>
    %887 = stablehlo.multiply %861, %886 : tensor<256x1x4xf32>
    %888 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %889 = stablehlo.add %arg29, %888 : tensor<4xf32>
    %890 = stablehlo.broadcast_in_dim %889, dims = [2] : (tensor<4xf32>) -> tensor<256x1x4xf32>
    %891 = stablehlo.multiply %887, %890 : tensor<256x1x4xf32>
    %892 = stablehlo.slice %877 [0:256, 0:2, 0:2] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %893 = stablehlo.slice %877 [0:256, 0:2, 2:4] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %894 = stablehlo.broadcast_in_dim %15, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %895 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %896 = stablehlo.multiply %892, %894 : tensor<256x2x2xf32>
    %897 = stablehlo.slice %892 [0:256, 0:2, 0:1] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %898 = stablehlo.slice %892 [0:256, 0:2, 1:2] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %899 = stablehlo.negate %898 : tensor<256x2x1xf32>
    %900 = stablehlo.concatenate %899, %897, dim = 2 : (tensor<256x2x1xf32>, tensor<256x2x1xf32>) -> tensor<256x2x2xf32>
    %901 = stablehlo.multiply %900, %895 : tensor<256x2x2xf32>
    %902 = stablehlo.add %896, %901 : tensor<256x2x2xf32>
    %903 = stablehlo.concatenate %902, %893, dim = 2 : (tensor<256x2x2xf32>, tensor<256x2x2xf32>) -> tensor<256x2x4xf32>
    %904 = stablehlo.slice %891 [0:256, 0:1, 0:2] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %905 = stablehlo.slice %891 [0:256, 0:1, 2:4] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %906 = stablehlo.broadcast_in_dim %15, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %907 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %908 = stablehlo.multiply %904, %906 : tensor<256x1x2xf32>
    %909 = stablehlo.slice %904 [0:256, 0:1, 0:1] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %910 = stablehlo.slice %904 [0:256, 0:1, 1:2] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %911 = stablehlo.negate %910 : tensor<256x1x1xf32>
    %912 = stablehlo.concatenate %911, %909, dim = 2 : (tensor<256x1x1xf32>, tensor<256x1x1xf32>) -> tensor<256x1x2xf32>
    %913 = stablehlo.multiply %912, %907 : tensor<256x1x2xf32>
    %914 = stablehlo.add %908, %913 : tensor<256x1x2xf32>
    %915 = stablehlo.concatenate %914, %905, dim = 2 : (tensor<256x1x2xf32>, tensor<256x1x2xf32>) -> tensor<256x1x4xf32>
    %916 = stablehlo.reshape %915 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %917 = stablehlo.dynamic_update_slice %25, %916, %10, %9, %9, %9 : (tensor<1x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x256x1x4xf32>
    %918 = stablehlo.reshape %863 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %919 = stablehlo.dynamic_update_slice %26, %918, %10, %9, %9, %9 : (tensor<1x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x256x1x4xf32>
    %920 = stablehlo.reshape %903 : (tensor<256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %921 = stablehlo.dot_general %920, %915, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<256x1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x256xf32>
    %922 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<1x256x2x256xf32>
    %923 = stablehlo.multiply %921, %922 : tensor<1x256x2x256xf32>
    %924 = stablehlo.broadcast_in_dim %24, dims = [1, 3] : (tensor<256x256xf32>) -> tensor<1x256x2x256xf32>
    %925 = stablehlo.add %923, %924 : tensor<1x256x2x256xf32>
    %926 = stablehlo.reduce(%925 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %927 = stablehlo.broadcast_in_dim %926, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %928 = stablehlo.subtract %925, %927 : tensor<1x256x2x256xf32>
    %929 = stablehlo.exponential %928 : tensor<1x256x2x256xf32>
    %930 = stablehlo.reduce(%929 init: %2) applies stablehlo.add across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %931 = stablehlo.broadcast_in_dim %930, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %932 = stablehlo.divide %929, %931 : tensor<1x256x2x256xf32>
    %933 = stablehlo.dot_general %932, %863, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x256x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x4xf32>
    %934 = stablehlo.transpose %933, dims = [1, 0, 2, 3] : (tensor<1x256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %935 = stablehlo.reshape %934 : (tensor<256x1x2x4xf32>) -> tensor<256x8xf32>
    %936 = stablehlo.reshape %859 : (tensor<256x2x4xf32>) -> tensor<256x8xf32>
    %937 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %938 = stablehlo.negate %936 : tensor<256x8xf32>
    %939 = stablehlo.exponential %938 : tensor<256x8xf32>
    %940 = stablehlo.add %937, %939 : tensor<256x8xf32>
    %941 = stablehlo.divide %937, %940 : tensor<256x8xf32>
    %942 = stablehlo.multiply %935, %941 : tensor<256x8xf32>
    %943 = stablehlo.dot_general %942, %arg25, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %944 = stablehlo.add %842, %943 : tensor<256x8xf32>
    %945 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %946 = stablehlo.add %arg23, %945 : tensor<8xf32>
    %947 = stablehlo.multiply %944, %944 : tensor<256x8xf32>
    %948 = stablehlo.reduce(%947 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %949 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %950 = stablehlo.divide %948, %949 : tensor<256xf32>
    %951 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %952 = stablehlo.add %950, %951 : tensor<256xf32>
    %953 = stablehlo.rsqrt %952 : tensor<256xf32>
    %954 = stablehlo.broadcast_in_dim %953, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %955 = stablehlo.multiply %944, %954 : tensor<256x8xf32>
    %956 = stablehlo.broadcast_in_dim %946, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %957 = stablehlo.multiply %955, %956 : tensor<256x8xf32>
    %958 = stablehlo.dot_general %957, %arg30, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %959 = stablehlo.reduce(%958 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %960 = stablehlo.broadcast_in_dim %959, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %961 = stablehlo.subtract %958, %960 : tensor<256x4xf32>
    %962 = stablehlo.exponential %961 : tensor<256x4xf32>
    %963 = stablehlo.reduce(%962 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %964 = stablehlo.broadcast_in_dim %963, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %965 = stablehlo.divide %962, %964 : tensor<256x4xf32>
    %966 = stablehlo.iota dim = 0 : tensor<4xi32>
    %967 = stablehlo.broadcast_in_dim %966, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %968 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %969 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %970 = stablehlo.constant dense<0> : tensor<i32>
    %971 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %972 = stablehlo.iota dim = 1 : tensor<256x4xi32>
    %973:2 = stablehlo.reduce(%965 init: %971), (%972 init: %970) across dimensions = [1] : (tensor<256x4xf32>, tensor<256x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<256xf32>, tensor<256xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %974 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %975 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %976 = stablehlo.or %974, %975 : tensor<i1>
      %977 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %978 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %979 = stablehlo.and %977, %978 : tensor<i1>
      %980 = stablehlo.or %976, %979 : tensor<i1>
      %981 = stablehlo.select %976, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %982 = stablehlo.select %980, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %981, %982 : tensor<f32>, tensor<i32>
    }
    %983 = stablehlo.broadcast_in_dim %973#1, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %984 = stablehlo.compare EQ, %967, %983, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %985 = stablehlo.select %984, %965, %968 : tensor<256x4xi1>, tensor<256x4xf32>
    %986 = stablehlo.reduce(%985 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %987 = stablehlo.select %984, %969, %965 : tensor<256x4xi1>, tensor<256x4xf32>
    %988 = stablehlo.constant dense<0> : tensor<i32>
    %989 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %990 = stablehlo.iota dim = 1 : tensor<256x4xi32>
    %991:2 = stablehlo.reduce(%987 init: %989), (%990 init: %988) across dimensions = [1] : (tensor<256x4xf32>, tensor<256x4xi32>, tensor<f32>, tensor<i32>) -> (tensor<256xf32>, tensor<256xi32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %992 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %993 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %994 = stablehlo.or %992, %993 : tensor<i1>
      %995 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %996 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %997 = stablehlo.and %995, %996 : tensor<i1>
      %998 = stablehlo.or %994, %997 : tensor<i1>
      %999 = stablehlo.select %994, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %1000 = stablehlo.select %998, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %999, %1000 : tensor<f32>, tensor<i32>
    }
    %1001 = stablehlo.broadcast_in_dim %991#1, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %1002 = stablehlo.compare EQ, %967, %1001, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %1003 = stablehlo.select %1002, %987, %968 : tensor<256x4xi1>, tensor<256x4xf32>
    %1004 = stablehlo.reduce(%1003 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %1005 = stablehlo.select %1002, %969, %987 : tensor<256x4xi1>, tensor<256x4xf32>
    %1006 = stablehlo.add %986, %1004 : tensor<256xf32>
    %1007 = stablehlo.divide %986, %1006 : tensor<256xf32>
    %1008 = stablehlo.divide %1004, %1006 : tensor<256xf32>
    %1009 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %1010 = stablehlo.broadcast_in_dim %1007, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %1011 = stablehlo.select %984, %1010, %968 : tensor<256x4xi1>, tensor<256x4xf32>
    %1012 = stablehlo.add %1009, %1011 : tensor<256x4xf32>
    %1013 = stablehlo.broadcast_in_dim %1008, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %1014 = stablehlo.select %1002, %1013, %968 : tensor<256x4xi1>, tensor<256x4xf32>
    %1015 = stablehlo.add %1012, %1014 : tensor<256x4xf32>
    %1016 = stablehlo.broadcast_in_dim %957, dims = [1, 2] : (tensor<256x8xf32>) -> tensor<4x256x8xf32>
    %1017 = stablehlo.dot_general %1016, %arg31, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x8xf32>, tensor<4x6x8xf32>) -> tensor<4x256x6xf32>
    %1018 = stablehlo.dot_general %1016, %arg32, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x8xf32>, tensor<4x6x8xf32>) -> tensor<4x256x6xf32>
    %1019 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x256x6xf32>
    %1020 = stablehlo.negate %1017 : tensor<4x256x6xf32>
    %1021 = stablehlo.exponential %1020 : tensor<4x256x6xf32>
    %1022 = stablehlo.add %1019, %1021 : tensor<4x256x6xf32>
    %1023 = stablehlo.divide %1019, %1022 : tensor<4x256x6xf32>
    %1024 = stablehlo.multiply %1017, %1023 : tensor<4x256x6xf32>
    %1025 = stablehlo.multiply %1024, %1018 : tensor<4x256x6xf32>
    %1026 = stablehlo.dot_general %1025, %arg33, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<4x256x6xf32>, tensor<4x8x6xf32>) -> tensor<4x256x8xf32>
    %1027 = stablehlo.dot_general %1015, %1026, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<256x4xf32>, tensor<4x256x8xf32>) -> tensor<256x8xf32>
    %1028 = stablehlo.dot_general %957, %arg34, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %1029 = stablehlo.dot_general %957, %arg35, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %1030 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x6xf32>
    %1031 = stablehlo.negate %1028 : tensor<256x6xf32>
    %1032 = stablehlo.exponential %1031 : tensor<256x6xf32>
    %1033 = stablehlo.add %1030, %1032 : tensor<256x6xf32>
    %1034 = stablehlo.divide %1030, %1033 : tensor<256x6xf32>
    %1035 = stablehlo.multiply %1028, %1034 : tensor<256x6xf32>
    %1036 = stablehlo.multiply %1035, %1029 : tensor<256x6xf32>
    %1037 = stablehlo.dot_general %1036, %arg36, contracting_dims = [1] x [1] : (tensor<256x6xf32>, tensor<8x6xf32>) -> tensor<256x8xf32>
    %1038 = stablehlo.dot_general %957, %arg37, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<1x8xf32>) -> tensor<256x1xf32>
    %1039 = stablehlo.reshape %1038 : (tensor<256x1xf32>) -> tensor<256xf32>
    %1040 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1041 = stablehlo.negate %1039 : tensor<256xf32>
    %1042 = stablehlo.exponential %1041 : tensor<256xf32>
    %1043 = stablehlo.add %1040, %1042 : tensor<256xf32>
    %1044 = stablehlo.divide %1040, %1043 : tensor<256xf32>
    %1045 = stablehlo.broadcast_in_dim %1044, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %1046 = stablehlo.multiply %1037, %1045 : tensor<256x8xf32>
    %1047 = stablehlo.add %1027, %1046 : tensor<256x8xf32>
    %1048 = stablehlo.add %944, %1047 : tensor<256x8xf32>
    %1049 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %1050 = stablehlo.add %arg1, %1049 : tensor<8xf32>
    %1051 = stablehlo.multiply %1048, %1048 : tensor<256x8xf32>
    %1052 = stablehlo.reduce(%1051 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %1053 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1054 = stablehlo.divide %1052, %1053 : tensor<256xf32>
    %1055 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %1056 = stablehlo.add %1054, %1055 : tensor<256xf32>
    %1057 = stablehlo.rsqrt %1056 : tensor<256xf32>
    %1058 = stablehlo.broadcast_in_dim %1057, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %1059 = stablehlo.multiply %1048, %1058 : tensor<256x8xf32>
    %1060 = stablehlo.broadcast_in_dim %1050, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %1061 = stablehlo.multiply %1059, %1060 : tensor<256x8xf32>
    %1062 = stablehlo.constant dense<1> : tensor<i32>
    %1063 = stablehlo.subtract %arg40, %1062 : tensor<i32>
    %1064 = stablehlo.dynamic_slice %1061, %1063, %9, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %1065 = stablehlo.reshape %1064 : (tensor<1x8xf32>) -> tensor<8xf32>
    %1066 = stablehlo.dot_general %1065, %arg2, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<10x8xf32>) -> tensor<10xf32>
    %1067 = stablehlo.constant dense<0> : tensor<i32>
    %1068 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1069 = stablehlo.iota dim = 0 : tensor<10xi32>
    %1070:2 = stablehlo.reduce(%1066 init: %1068), (%1069 init: %1067) across dimensions = [0] : (tensor<10xf32>, tensor<10xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %1071 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1072 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1073 = stablehlo.or %1071, %1072 : tensor<i1>
      %1074 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %1075 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %1076 = stablehlo.and %1074, %1075 : tensor<i1>
      %1077 = stablehlo.or %1073, %1076 : tensor<i1>
      %1078 = stablehlo.select %1073, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %1079 = stablehlo.select %1077, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %1078, %1079 : tensor<f32>, tensor<i32>
    }
    %1080 = stablehlo.constant dense<0> : tensor<i32>
    %1081 = stablehlo.constant dense<0> : tensor<i32>
    %1082 = stablehlo.reshape %710 : (tensor<2x4x4xf32>) -> tensor<1x2x4x4xf32>
    %1083 = stablehlo.reshape %79 : (tensor<3x16xf32>) -> tensor<1x3x16xf32>
    %1084 = stablehlo.dynamic_update_slice %arg41, %1082, %1081, %1080, %1080, %1080 : (tensor<1x2x4x4xf32>, tensor<1x2x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x2x4x4xf32>
    %1085 = stablehlo.dynamic_update_slice %arg42, %1083, %1081, %1080, %1080 : (tensor<1x3x16xf32>, tensor<1x3x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x3x16xf32>
    return %1070#1, %917, %919, %1084, %1085 : tensor<i32>, tensor<1x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<1x2x4x4xf32>, tensor<1x3x16xf32>
  }
}
