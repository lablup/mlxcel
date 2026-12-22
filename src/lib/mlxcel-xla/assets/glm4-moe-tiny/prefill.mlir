module @prefill {
  func.func public @main(%arg0: tensor<10x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<10x8xf32> loc("params['lm_head']"), %arg3: tensor<8x16xf32> loc("params['layers'][0]['down']"), %arg4: tensor<16x8xf32> loc("params['layers'][0]['gate']"), %arg5: tensor<8xf32> loc("params['layers'][0]['in_ln']"), %arg6: tensor<8xf32> loc("params['layers'][0]['post_ln']"), %arg7: tensor<16x8xf32> loc("params['layers'][0]['up']"), %arg8: tensor<4x8xf32> loc("params['layers'][0]['wk']"), %arg9: tensor<8x8xf32> loc("params['layers'][0]['wo']"), %arg10: tensor<8x8xf32> loc("params['layers'][0]['wq']"), %arg11: tensor<4x8xf32> loc("params['layers'][0]['wv']"), %arg12: tensor<4xf32> loc("params['layers'][0]['bk']"), %arg13: tensor<8xf32> loc("params['layers'][0]['bq']"), %arg14: tensor<4xf32> loc("params['layers'][0]['bv']"), %arg15: tensor<8xf32> loc("params['layers'][1]['in_ln']"), %arg16: tensor<8xf32> loc("params['layers'][1]['post_ln']"), %arg17: tensor<4x8xf32> loc("params['layers'][1]['wk']"), %arg18: tensor<8x8xf32> loc("params['layers'][1]['wo']"), %arg19: tensor<8x8xf32> loc("params['layers'][1]['wq']"), %arg20: tensor<4x8xf32> loc("params['layers'][1]['wv']"), %arg21: tensor<4xf32> loc("params['layers'][1]['bk']"), %arg22: tensor<8xf32> loc("params['layers'][1]['bq']"), %arg23: tensor<4xf32> loc("params['layers'][1]['bv']"), %arg24: tensor<8x8xf32> loc("params['layers'][1]['moe_router']"), %arg25: tensor<8xf32> loc("params['layers'][1]['moe_correction_bias']"), %arg26: tensor<8x6x8xf32> loc("params['layers'][1]['moe_gate']"), %arg27: tensor<8x6x8xf32> loc("params['layers'][1]['moe_up']"), %arg28: tensor<8x8x6xf32> loc("params['layers'][1]['moe_down']"), %arg29: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_gate']"), %arg30: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_up']"), %arg31: tensor<8x6xf32> loc("params['layers'][1]['moe_shared_down']"), %arg32: tensor<8xf32> loc("params['layers'][2]['in_ln']"), %arg33: tensor<8xf32> loc("params['layers'][2]['post_ln']"), %arg34: tensor<4x8xf32> loc("params['layers'][2]['wk']"), %arg35: tensor<8x8xf32> loc("params['layers'][2]['wo']"), %arg36: tensor<8x8xf32> loc("params['layers'][2]['wq']"), %arg37: tensor<4x8xf32> loc("params['layers'][2]['wv']"), %arg38: tensor<4xf32> loc("params['layers'][2]['bk']"), %arg39: tensor<8xf32> loc("params['layers'][2]['bq']"), %arg40: tensor<4xf32> loc("params['layers'][2]['bv']"), %arg41: tensor<8x8xf32> loc("params['layers'][2]['moe_router']"), %arg42: tensor<8xf32> loc("params['layers'][2]['moe_correction_bias']"), %arg43: tensor<8x6x8xf32> loc("params['layers'][2]['moe_gate']"), %arg44: tensor<8x6x8xf32> loc("params['layers'][2]['moe_up']"), %arg45: tensor<8x8x6xf32> loc("params['layers'][2]['moe_down']"), %arg46: tensor<6x8xf32> loc("params['layers'][2]['moe_shared_gate']"), %arg47: tensor<6x8xf32> loc("params['layers'][2]['moe_shared_up']"), %arg48: tensor<8x6xf32> loc("params['layers'][2]['moe_shared_down']"), %arg49: tensor<256xi32> loc("tokens"), %arg50: tensor<256xi32> loc("positions"), %arg51: tensor<i32> loc("real_len")) -> (tensor<i32>, tensor<3x256x1x4xf32>, tensor<3x256x1x4xf32>) {
    %0 = stablehlo.constant dense<"0x0000803F0000803F40510A3F40510A3F3311D5BE3311D5BE26707DBF26707DBF305527BF305527BF2C3C913E2C3C913EB8CD753FB8CD753FBDFF403FBDFF403FF6FD14BEF6FD14BED53F69BFD53F69BF64CD56BF64CD56BF7205913B7205913BD006583FD006583F6F4E683F6F4E683FD7040C3ED7040C3EE87A42BFE87A42BF2C2975BF2C2975BF36E28CBE36E28CBE840A293F840A293FBF1B7D3FBF1B7D3F22F0D03E22F0D03EFC370CBFFC370CBF6FFD7FBF6FFD7FBFBF6708BFBF6708BFFE2DD93EFE2DD93E78BF7D3F78BF7D3F819C253F819C253F389395BE389395BE576D76BF576D76BFB3803FBFB3803FBF18F41D3E18F41D3E8E2C6A3F8E2C6A3FAA8F553FAA8F553FB78659BCB78659BCE73B59BFE73B59BF5F5867BF5F5867BFEA0803BEEA0803BE2DF2433F2DF2433FB57F743FB57F743F6C85883E6C85883E74BC2ABF74BC2ABF44C27CBF44C27CBFE0CACCBEE0CACCBEE81B0E3FE81B0E3FBBF57F3FBBF57F3F807B063F807B063F6D46DDBE6D46DDBEB3097EBFB3097EBF80E023BF80E023BF44E7993E44E7993E0308773F0308773FD1FD3D3FD1FD3D3F0EE726BE0EE726BE95146BBF95146BBFA64D54BFA64D54BF2C43B53C2C43B53CA26C5A3FA26C5A3FAC5D663FAC5D663FB714F43DB714F43D836545BF836545BF56D173BF56D173BFE62584BEE62584BEF76A2C3FF76A2C3FB8637C3FB8637C3F83A1C83E83A1C83EFAFC0FBFFAFC0FBFE5E87FBFE5E87FBF908C04BF908C04BF6D5AE13E6D5AE13ED54E7E3FD54E7E3F3521223F3521223F3A389EBE3A389EBEBC9D77BFBC9D77BF20773CBF20773CBFACD62F3EACD62F3EE4F76B3FE4F76B3F6107533F6107533F5ABFFDBC5ABFFDBCFC985BBFFC985BBF5A5E65BF5A5E65BFB512E2BDB512E2BDE4D4463FE4D4463F141E733F141E733F72877F3E72877F3E05162EBF05162EBF1C007CBF1C007CBF1F74C4BE1F74C4BE28DB113F28DB113FEDD67F3FEDD67F3FF69A023FF69A023FE869E5BEE869E5BEDE8E7EBFDE8E7EBFAA5E20BFAA5E20BF0486A23E0486A23E7D2E783F7D2E783FA8EC3A3FA8EC3A3FC2C238BEC2C238BE78D66CBF78D66CBFE0BC51BFE0BC51BF381B233D381B233DEEC05C3FEEC05C3F6E5A643F6E5A643F2A0CD03D2A0CD03D494048BF494048BFF16572BFF16572BFF8BD76BEF8BD76BE95BD2F3F95BD2F3F71977B3F71977B3FCB42C03ECB42C03E6AB613BF6AB613BFD4BF7FBFD4BF7FBFBFA600BFBFA600BFC874E93EC874E93ECBC97E3FCBC97E3FE7981E3FE7981E3F8BD0A6BE8BD0A6BE44BA78BF44BA78BF6F5E39BF6F5E39BF25AB413E25AB413E4CB06D3F4CB06D3F2A6E503F2A6E503F7E5347BD7E5347BD73E45DBF73E45DBFEE5163BFEE5163BF7301BEBD7301BEBDA9A7493FA9A7493FF2A8713FF2A8713F8BEF6D3E8BEF6D3E9F6131BF9F6131BFBB297BBFBB297BBF9C0DBCBE9C0DBCBEB68E153FB68E153F99A37F3F99A37F3FE45FFD3EE45FFD3EFA7AEDBEFA7AEDBE9DFF7EBF9DFF7EBFF6CF1CBFF6CF1CBFBA17AB3EBA17AB3E0E41793F0E41793F7FCC373F7FCC373FA48F4ABEA48F4ABE5B856EBF5B856EBF461B4FBF461B4FBFC5876B3DC5876B3D84035F3F84035F3FDF44623FDF44623FEDF2AB3DEDF2AB3DFD0A4BBFFD0A4BBF1AE770BF1AE770BF591C65BE591C65BE1A02333F1A02333FFCB67A3FFCB67A3FA7D4B73EA7D4B73E016417BF016417BF3E827FBF3E827FBF366DF9BE366DF9BE697CF13E697CF13E51307F3F51307F3FE0031B3FE0031B3F7A5BAFBE7A5BAFBED8C279BFD8C279BFDF3636BFDF3636BF1470533E1470533EA2556F3FA2556F3F3BC44D3F3BC44D3FA9DB87BDA9DB87BD1C1E60BF1C1E60BF463361BF463361BFF3E099BDF3E099BD3F6A4C3F3F6A4C3F6D20703F6D20703F8E445C3E8E445C3EFE9E34BFFE9E34BF353F7ABF353F7ABF0298B3BE0298B3BE4336193F4336193FC35B7F3FC35B7F3F8875F53E8875F53EFF78F5BEFF78F5BEE75B7FBFE75B7FBFAE3419BFAE3419BFB69BB33EB69BB33E9F3F7A3F9F3F7A3F979D343F979D343F464C5CBE464C5CBE1C2170BF1C2170BF0F694CBF0F694CBFB6F0993DB6F0993D3634613F3634613F281D603F281D603FE4CB873DE4CB873D67C54DBF67C54DBFEF546FBFEF546FBF586853BE586853BE4238363F4238363F69C2793F69C2793FC357AF3EC357AF3E72051BBF72051BBF29307FBF29307FBFED78F1BEED78F1BEAA70F93EAA70F93E5D827F3F5D827F3F6962173F6962173F57D8B7BE57D8B7BE62B77ABF62B77ABFB00033BFB00033BF0D24653E0D24653EC5E7703FC5E7703FC9094B3FC9094B3FAC02ACBDAC02ACBDCB4562BFCB4562BF8C025FBF8C025FBF36686BBD36686BBD6F1C4F3F6F1C4F3FA4846E3FA4846E3FE5874A3EE5874A3EDFCD37BFDFCD37BF9A4079BF9A4079BF0014ABBE0014ABBE86D11C3F86D11C3F70FF7E3F70FF7E3F7A77ED3E7A77ED3E5363FDBE5363FDBEB4A37FBFB4A37FBF1B8D15BF1B8D15BF4911BC3E4911BC3E1D2A7B3F1D2A7B3F3260313F3260313F3BF76DBE3BF76DBE99A971BF99A971BF71A649BF71A649BF3011BE3D3011BE3DD752633FD752633F76E35D3F76E35D3FEC33473DEC33473D506F50BF506F50BF90AF6DBF90AF6DBF62A341BE62A341BECC5F393FCC5F393FCCB9783FCCB9783FCFCCA63ECFCCA63E749A1EBF749A1EBF9AC97EBF9AC97EBF4471E9BE4471E9BE74A8003F74A8003FEABF7F3FEABF7F3FCDB4133FCDB4133F7546C0BE7546C0BECF977BBFCF977BBF25BC2FBF25BC2FBFA3C5763EA3C5763E9466723F9466723F0E3F483F0E3F483FE31BD0BDE31BD0BD535B64BF535B64BFEEBF5CBFEEBF5CBF"> : tensor<256x2xf32>
    %1 = stablehlo.constant dense<"0x0000000000000000A46A573FA46A573FB7C7683FB7C7683FC381103EC381103ECFBD41BFCFBD41BF107C75BF107C75BF8C0F8FBE8C0F8FBE4630283F4630283F95467D3F95467D3F3201D33E3201D33EF8440BBFF8440BBF5CFF7FBF5CFF7FBFD85C09BFD85C09BF2220D73E2220D73E72987D3F72987D3F4479263F4479263F106893BE106893BE251E76BF251E76BFB34040BFB34040BF6979193E6979193EC8B6693FC8B6693F102F563F102F563F150511BC150511BCE7A158BFE7A158BFFCD367BFFCD367BF388707BE388707BE0837433F0837433F0ED5743F0ED5743F2AB48A3E2AB48A3EE9E329BFE9E329BFA4EF7CBFA4EF7CBF06DECEBE06DECEBE4D2A0D3F4D2A0D3F39FA7F3F39FA7F3FF771073FF771073FC23ADBBEC23ADBBE38E57DBF38E57DBFEABE24BFEABE24BF9FBD973E9FBD973E4BBB763F4BBB763FBCBF3E3FBCBF3E3FFB6D22BEFB6D22BE28A16ABF28A16ABF31EF54BF31EF54BFA103913CA103913CD0D4593FD0D4593F9ADB663F9ADB663FE813FD3DE813FD3D56AC44BF56AC44BF222974BF222974BFFF5586BEFF5586BE24942B3F24942B3FA0937C3FA0937C3FB4B6CA3EB4B6CA3ECD0C0FBFCD0C0FBFF4EF7FBFF4EF7FBF5E8405BF5E8405BFFD50DF3EFD50DF3EE72C7E3FE72C7E3F4301233F4301233F23109CBE23109CBE7F5377BF7F5377BFF23A3DBFF23A3DBF4B5F2B3E4B5F2B3ED4866B3FD4866B3F0BAB533F0BAB533FCE81D9BCCE81D9BC5B035BBF5B035BBF97DE65BF97DE65BF4D14EBBD4D14EBBDB31D463FB31D463F5178733F5178733F23F5813E23F5813EED402DBFED402DBF8C327CBF8C327CBF518BC6BE518BC6BE6EEC103F6EEC103F8EE07F3F8EE07F3F1894033F1894033FBC62E3BEBC62E3BE7D6F7EBF7D6F7EBF574021BF574021BF865FA03E865FA03EBCE6773FBCE6773F5CB23B3F5CB23B3F2B4D34BE2B4D34BEC6676CBFC6676CBFA76252BFA76252BFD0FD103DD0FD103D822D5C3F822D5C3FF7DC643FF7DC643FFB0FD93DFB0FD93D178B47BF178B47BF9EC272BF9EC272BF56237BBE56237BBE3DEA2E3F3DEA2E3F68CC7B3F68CC7B3FF25BC23EF25BC23E28C912BF28C912BF05CC7FBF05CC7FBF2EA101BF2EA101BFED6FE73EED6FE73EF8AC7E3FF8AC7E3F2F7C1F3F2F7C1F3FB1ABA4BEB1ABA4BE007578BF007578BF03263ABF03263ABF6D373D3E6D373D3EFA436D3FFA436D3F0B16513F0B16513FCF3735BDCF3735BD3E535DBF3E535DBFC0D663BFC0D663BF4F07C7BD4F07C7BD7AF4483F7AF4483F0D08723F0D08723F5D57723E5D57723E0B9030BF0B9030BF38617BBF38617BBFAE28BEBEAE28BEBEEFA2143FEFA2143F5BB27F3F5BB27F3F5557FF3E5557FF3E7878EBBE7878EBBE58E57EBF58E57EBFD4B41DBFD4B41DBF8FF4A83E8FF4A83E49FE783F49FE783FED95383FED95383FE41D46BEE41D46BE6C1B6EBF6C1B6EBF3DC54FBF3DC54FBF2D6E593D2D6E593D8A745E3F8A745E3FF8CB623FF8CB623FA4FAB43DA4FAB43DD5594ABFD5594ABFA14871BFA14871BF888669BE888669BE4F32323F4F32323FFCF07A3FFCF07A3F99F1B93E99F1B93EBC7916BFBC7916BF90937FBF90937FBF2F67FBBE2F67FBBE4B7CEF3E4B7CEF3E9B187F3F9B187F3F4FEA1B3F4FEA1B3F093AADBE093AADBE938279BF938279BF240237BF240237BF61004F3E61004F3E18EE6E3F18EE6E3F45704E3F45704E3F2EA07DBD2EA07DBD60915FBF60915FBFA3BC61BFA3BC61BF59EAA2BD59EAA2BD21BB4B3F21BB4B3F5D84703F5D84703F04B1603E04B1603EFFD033BFFFD033BFB97B7ABFB97B7ABFC9B6B5BEC9B6B5BE844D183F844D183FA46F7F3FA46F7F3FFE71F73EFE71F73E507BF3BE507BF3BEC0467FBFC0467FBFAA1C1ABFAA1C1ABF0A7CB13E0A7CB13EDC017A3FDC017A3FAF6A353FAF6A353FB7DE57BEB7DE57BEF9BB6FBFF9BB6FBF28174DBF28174DBF8CE6903D8CE6903DB9A9603FB9A9603FC7A8603FC7A8603FC9D6903DC9D6903D57184DBF57184DBF47BB6FBF47BB6FBFFED657BEFED657BE146C353F146C353F6F017A3F6F017A3F5578B13E5578B13E3E1E1ABF3E1E1ABF9A467FBF9A467FBFD777F3BED777F3BE7375F73E7375F73EC66F7F3FC66F7F3FED4B183FED4B183F7BBAB5BE7BBAB5BE217C7ABF217C7ABF97CF33BF97CF33BFB9B8603EB9B8603E0B85703F0B85703FEFB94B3FEFB94B3F1AFAA2BD1AFAA2BD92BD61BF92BD61BF69905FBF69905FBFA2807DBDA2807DBD70714E3F70714E3F62ED6E3F62ED6E3FA4F84E3EA4F84E3E860337BF860337BF228279BF228279BF5136ADBE5136ADBEE0EB1B3FE0EB1B3F70187F3F70187F3FCD78EF3ECD78EF3EA06AFBBEA06AFBBEAD937FBFAD937FBF237816BF237816BF47F5B93E47F5B93E61F17A3F61F17A3FE430323FE430323F3A8E69BE3A8E69BE4A4971BF4A4971BF9F584ABF9F584ABF620AB53D620AB53DE3CC623FE3CC623F90735E3F90735E3F9D4E593D9D4E593D65C64FBF65C64FBFB31A6EBFB31A6EBF231646BE231646BE4C97383F4C97383FD3FD783FD3FD783FD4F0A83ED4F0A83E62B61DBF62B61DBF29E57EBF29E57EBFF674EBBEF674EBBEC15AFF3EC15AFF3E73B27F3F73B27F3F53A1143F53A1143F592CBEBE592CBEBE97617BBF97617BBF9D8E30BF9D8E30BF0B5F723E0B5F723EB208723FB208723F40F3483F40F3483F0917C7BD0917C7BDA7D763BFA7D763BF40525DBF40525DBF3C1835BD3C1835BD2F17513F2F17513F3C436D3F3C436D3FA92F3D3EA92F3D3E5E273ABF5E273ABF867478BF867478BFF3A7A4BEF3A7A4BEBA7D1F3FBA7D1F3FC5AC7E3FC5AC7E3F666CE73E666CE73EE2A201BFE2A201BF"> : tensor<256x2xf32>
    %2 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %3 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %4 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %5 = stablehlo.constant dense<0xF149F2CA> : tensor<f32>
    %6 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %7 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %8 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %9 = stablehlo.constant dense<0> : tensor<i32>
    %10 = stablehlo.constant dense<0> : tensor<i32>
    %11 = stablehlo.constant dense<1> : tensor<i32>
    %12 = stablehlo.constant dense<2> : tensor<i32>
    %13 = stablehlo.reshape %arg49 : (tensor<256xi32>) -> tensor<256x1xi32>
    %14 = "stablehlo.gather"(%arg0, %13) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<256x1xi32>) -> tensor<256x8xf32>
    %15 = stablehlo.reshape %arg50 : (tensor<256xi32>) -> tensor<256x1xi32>
    %16 = "stablehlo.gather"(%0, %15) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<256x2xf32>, tensor<256x1xi32>) -> tensor<256x2xf32>
    %17 = "stablehlo.gather"(%1, %15) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<256x2xf32>, tensor<256x1xi32>) -> tensor<256x2xf32>
    %18 = stablehlo.iota dim = 0 : tensor<256xi32>
    %19 = stablehlo.broadcast_in_dim %18, dims = [0] : (tensor<256xi32>) -> tensor<256x256xi32>
    %20 = stablehlo.iota dim = 0 : tensor<256xi32>
    %21 = stablehlo.broadcast_in_dim %20, dims = [1] : (tensor<256xi32>) -> tensor<256x256xi32>
    %22 = stablehlo.compare LE, %21, %19, SIGNED : (tensor<256x256xi32>, tensor<256x256xi32>) -> tensor<256x256xi1>
    %23 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x256xf32>
    %24 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<256x256xf32>
    %25 = stablehlo.select %22, %23, %24 : tensor<256x256xi1>, tensor<256x256xf32>
    %26 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<3x256x1x4xf32>
    %27 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<3x256x1x4xf32>
    %28 = stablehlo.multiply %14, %14 : tensor<256x8xf32>
    %29 = stablehlo.reduce(%28 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %30 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %31 = stablehlo.divide %29, %30 : tensor<256xf32>
    %32 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %33 = stablehlo.add %31, %32 : tensor<256xf32>
    %34 = stablehlo.rsqrt %33 : tensor<256xf32>
    %35 = stablehlo.broadcast_in_dim %34, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %36 = stablehlo.multiply %14, %35 : tensor<256x8xf32>
    %37 = stablehlo.broadcast_in_dim %arg5, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %38 = stablehlo.multiply %36, %37 : tensor<256x8xf32>
    %39 = stablehlo.dot_general %38, %arg10, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %40 = stablehlo.broadcast_in_dim %arg13, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %41 = stablehlo.add %39, %40 : tensor<256x8xf32>
    %42 = stablehlo.reshape %41 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %43 = stablehlo.dot_general %38, %arg8, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %44 = stablehlo.broadcast_in_dim %arg12, dims = [1] : (tensor<4xf32>) -> tensor<256x4xf32>
    %45 = stablehlo.add %43, %44 : tensor<256x4xf32>
    %46 = stablehlo.reshape %45 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %47 = stablehlo.dot_general %38, %arg11, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %48 = stablehlo.broadcast_in_dim %arg14, dims = [1] : (tensor<4xf32>) -> tensor<256x4xf32>
    %49 = stablehlo.add %47, %48 : tensor<256x4xf32>
    %50 = stablehlo.reshape %49 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %51 = stablehlo.slice %42 [0:256, 0:2, 0:2] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %52 = stablehlo.slice %42 [0:256, 0:2, 2:4] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %53 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %54 = stablehlo.broadcast_in_dim %17, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %55 = stablehlo.multiply %51, %53 : tensor<256x2x2xf32>
    %56 = stablehlo.slice %51 [0:256, 0:2, 0:1] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %57 = stablehlo.slice %51 [0:256, 0:2, 1:2] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %58 = stablehlo.negate %57 : tensor<256x2x1xf32>
    %59 = stablehlo.concatenate %58, %56, dim = 2 : (tensor<256x2x1xf32>, tensor<256x2x1xf32>) -> tensor<256x2x2xf32>
    %60 = stablehlo.multiply %59, %54 : tensor<256x2x2xf32>
    %61 = stablehlo.add %55, %60 : tensor<256x2x2xf32>
    %62 = stablehlo.concatenate %61, %52, dim = 2 : (tensor<256x2x2xf32>, tensor<256x2x2xf32>) -> tensor<256x2x4xf32>
    %63 = stablehlo.slice %46 [0:256, 0:1, 0:2] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %64 = stablehlo.slice %46 [0:256, 0:1, 2:4] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %65 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %66 = stablehlo.broadcast_in_dim %17, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %67 = stablehlo.multiply %63, %65 : tensor<256x1x2xf32>
    %68 = stablehlo.slice %63 [0:256, 0:1, 0:1] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %69 = stablehlo.slice %63 [0:256, 0:1, 1:2] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %70 = stablehlo.negate %69 : tensor<256x1x1xf32>
    %71 = stablehlo.concatenate %70, %68, dim = 2 : (tensor<256x1x1xf32>, tensor<256x1x1xf32>) -> tensor<256x1x2xf32>
    %72 = stablehlo.multiply %71, %66 : tensor<256x1x2xf32>
    %73 = stablehlo.add %67, %72 : tensor<256x1x2xf32>
    %74 = stablehlo.concatenate %73, %64, dim = 2 : (tensor<256x1x2xf32>, tensor<256x1x2xf32>) -> tensor<256x1x4xf32>
    %75 = stablehlo.reshape %74 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %76 = stablehlo.dynamic_update_slice %26, %75, %10, %9, %9, %9 : (tensor<3x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %77 = stablehlo.reshape %50 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %78 = stablehlo.dynamic_update_slice %27, %77, %10, %9, %9, %9 : (tensor<3x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %79 = stablehlo.reshape %62 : (tensor<256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %80 = stablehlo.dot_general %79, %74, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<256x1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x256xf32>
    %81 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<1x256x2x256xf32>
    %82 = stablehlo.multiply %80, %81 : tensor<1x256x2x256xf32>
    %83 = stablehlo.broadcast_in_dim %25, dims = [1, 3] : (tensor<256x256xf32>) -> tensor<1x256x2x256xf32>
    %84 = stablehlo.add %82, %83 : tensor<1x256x2x256xf32>
    %85 = stablehlo.reduce(%84 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %86 = stablehlo.broadcast_in_dim %85, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %87 = stablehlo.subtract %84, %86 : tensor<1x256x2x256xf32>
    %88 = stablehlo.exponential %87 : tensor<1x256x2x256xf32>
    %89 = stablehlo.reduce(%88 init: %2) applies stablehlo.add across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %90 = stablehlo.broadcast_in_dim %89, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %91 = stablehlo.divide %88, %90 : tensor<1x256x2x256xf32>
    %92 = stablehlo.dot_general %91, %50, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x256x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x4xf32>
    %93 = stablehlo.transpose %92, dims = [1, 0, 2, 3] : (tensor<1x256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %94 = stablehlo.reshape %93 : (tensor<256x1x2x4xf32>) -> tensor<256x8xf32>
    %95 = stablehlo.dot_general %94, %arg9, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %96 = stablehlo.add %14, %95 : tensor<256x8xf32>
    %97 = stablehlo.multiply %96, %96 : tensor<256x8xf32>
    %98 = stablehlo.reduce(%97 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %99 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %100 = stablehlo.divide %98, %99 : tensor<256xf32>
    %101 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %102 = stablehlo.add %100, %101 : tensor<256xf32>
    %103 = stablehlo.rsqrt %102 : tensor<256xf32>
    %104 = stablehlo.broadcast_in_dim %103, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %105 = stablehlo.multiply %96, %104 : tensor<256x8xf32>
    %106 = stablehlo.broadcast_in_dim %arg6, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %107 = stablehlo.multiply %105, %106 : tensor<256x8xf32>
    %108 = stablehlo.dot_general %107, %arg4, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %109 = stablehlo.dot_general %107, %arg7, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<16x8xf32>) -> tensor<256x16xf32>
    %110 = stablehlo.negate %108 : tensor<256x16xf32>
    %111 = stablehlo.exponential %110 : tensor<256x16xf32>
    %112 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x16xf32>
    %113 = stablehlo.add %112, %111 : tensor<256x16xf32>
    %114 = stablehlo.divide %112, %113 : tensor<256x16xf32>
    %115 = stablehlo.multiply %108, %114 : tensor<256x16xf32>
    %116 = stablehlo.multiply %115, %109 : tensor<256x16xf32>
    %117 = stablehlo.dot_general %116, %arg3, contracting_dims = [1] x [1] : (tensor<256x16xf32>, tensor<8x16xf32>) -> tensor<256x8xf32>
    %118 = stablehlo.add %96, %117 : tensor<256x8xf32>
    %119 = stablehlo.multiply %118, %118 : tensor<256x8xf32>
    %120 = stablehlo.reduce(%119 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %121 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %122 = stablehlo.divide %120, %121 : tensor<256xf32>
    %123 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %124 = stablehlo.add %122, %123 : tensor<256xf32>
    %125 = stablehlo.rsqrt %124 : tensor<256xf32>
    %126 = stablehlo.broadcast_in_dim %125, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %127 = stablehlo.multiply %118, %126 : tensor<256x8xf32>
    %128 = stablehlo.broadcast_in_dim %arg15, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %129 = stablehlo.multiply %127, %128 : tensor<256x8xf32>
    %130 = stablehlo.dot_general %129, %arg19, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %131 = stablehlo.broadcast_in_dim %arg22, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %132 = stablehlo.add %130, %131 : tensor<256x8xf32>
    %133 = stablehlo.reshape %132 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %134 = stablehlo.dot_general %129, %arg17, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %135 = stablehlo.broadcast_in_dim %arg21, dims = [1] : (tensor<4xf32>) -> tensor<256x4xf32>
    %136 = stablehlo.add %134, %135 : tensor<256x4xf32>
    %137 = stablehlo.reshape %136 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %138 = stablehlo.dot_general %129, %arg20, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %139 = stablehlo.broadcast_in_dim %arg23, dims = [1] : (tensor<4xf32>) -> tensor<256x4xf32>
    %140 = stablehlo.add %138, %139 : tensor<256x4xf32>
    %141 = stablehlo.reshape %140 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %142 = stablehlo.slice %133 [0:256, 0:2, 0:2] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %143 = stablehlo.slice %133 [0:256, 0:2, 2:4] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %144 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %145 = stablehlo.broadcast_in_dim %17, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %146 = stablehlo.multiply %142, %144 : tensor<256x2x2xf32>
    %147 = stablehlo.slice %142 [0:256, 0:2, 0:1] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %148 = stablehlo.slice %142 [0:256, 0:2, 1:2] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %149 = stablehlo.negate %148 : tensor<256x2x1xf32>
    %150 = stablehlo.concatenate %149, %147, dim = 2 : (tensor<256x2x1xf32>, tensor<256x2x1xf32>) -> tensor<256x2x2xf32>
    %151 = stablehlo.multiply %150, %145 : tensor<256x2x2xf32>
    %152 = stablehlo.add %146, %151 : tensor<256x2x2xf32>
    %153 = stablehlo.concatenate %152, %143, dim = 2 : (tensor<256x2x2xf32>, tensor<256x2x2xf32>) -> tensor<256x2x4xf32>
    %154 = stablehlo.slice %137 [0:256, 0:1, 0:2] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %155 = stablehlo.slice %137 [0:256, 0:1, 2:4] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %156 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %157 = stablehlo.broadcast_in_dim %17, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %158 = stablehlo.multiply %154, %156 : tensor<256x1x2xf32>
    %159 = stablehlo.slice %154 [0:256, 0:1, 0:1] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %160 = stablehlo.slice %154 [0:256, 0:1, 1:2] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %161 = stablehlo.negate %160 : tensor<256x1x1xf32>
    %162 = stablehlo.concatenate %161, %159, dim = 2 : (tensor<256x1x1xf32>, tensor<256x1x1xf32>) -> tensor<256x1x2xf32>
    %163 = stablehlo.multiply %162, %157 : tensor<256x1x2xf32>
    %164 = stablehlo.add %158, %163 : tensor<256x1x2xf32>
    %165 = stablehlo.concatenate %164, %155, dim = 2 : (tensor<256x1x2xf32>, tensor<256x1x2xf32>) -> tensor<256x1x4xf32>
    %166 = stablehlo.reshape %165 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %167 = stablehlo.dynamic_update_slice %76, %166, %11, %9, %9, %9 : (tensor<3x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %168 = stablehlo.reshape %141 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %169 = stablehlo.dynamic_update_slice %78, %168, %11, %9, %9, %9 : (tensor<3x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %170 = stablehlo.reshape %153 : (tensor<256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %171 = stablehlo.dot_general %170, %165, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<256x1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x256xf32>
    %172 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<1x256x2x256xf32>
    %173 = stablehlo.multiply %171, %172 : tensor<1x256x2x256xf32>
    %174 = stablehlo.broadcast_in_dim %25, dims = [1, 3] : (tensor<256x256xf32>) -> tensor<1x256x2x256xf32>
    %175 = stablehlo.add %173, %174 : tensor<1x256x2x256xf32>
    %176 = stablehlo.reduce(%175 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %177 = stablehlo.broadcast_in_dim %176, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %178 = stablehlo.subtract %175, %177 : tensor<1x256x2x256xf32>
    %179 = stablehlo.exponential %178 : tensor<1x256x2x256xf32>
    %180 = stablehlo.reduce(%179 init: %2) applies stablehlo.add across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %181 = stablehlo.broadcast_in_dim %180, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %182 = stablehlo.divide %179, %181 : tensor<1x256x2x256xf32>
    %183 = stablehlo.dot_general %182, %141, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x256x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x4xf32>
    %184 = stablehlo.transpose %183, dims = [1, 0, 2, 3] : (tensor<1x256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %185 = stablehlo.reshape %184 : (tensor<256x1x2x4xf32>) -> tensor<256x8xf32>
    %186 = stablehlo.dot_general %185, %arg18, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %187 = stablehlo.add %118, %186 : tensor<256x8xf32>
    %188 = stablehlo.multiply %187, %187 : tensor<256x8xf32>
    %189 = stablehlo.reduce(%188 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %190 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %191 = stablehlo.divide %189, %190 : tensor<256xf32>
    %192 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %193 = stablehlo.add %191, %192 : tensor<256xf32>
    %194 = stablehlo.rsqrt %193 : tensor<256xf32>
    %195 = stablehlo.broadcast_in_dim %194, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %196 = stablehlo.multiply %187, %195 : tensor<256x8xf32>
    %197 = stablehlo.broadcast_in_dim %arg16, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %198 = stablehlo.multiply %196, %197 : tensor<256x8xf32>
    %199 = stablehlo.dot_general %198, %arg24, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %200 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %201 = stablehlo.negate %199 : tensor<256x8xf32>
    %202 = stablehlo.exponential %201 : tensor<256x8xf32>
    %203 = stablehlo.add %200, %202 : tensor<256x8xf32>
    %204 = stablehlo.divide %200, %203 : tensor<256x8xf32>
    %205 = stablehlo.broadcast_in_dim %arg25, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %206 = stablehlo.add %204, %205 : tensor<256x8xf32>
    %207 = stablehlo.slice %206 [0:256, 0:4] : (tensor<256x8xf32>) -> tensor<256x4xf32>
    %208 = stablehlo.iota dim = 0 : tensor<4xi32>
    %209 = stablehlo.broadcast_in_dim %208, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %210 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %211 = stablehlo.iota dim = 0 : tensor<4xi32>
    %212 = stablehlo.broadcast_in_dim %211, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %213 = stablehlo.constant dense<4> : tensor<i32>
    %214 = stablehlo.broadcast_in_dim %213, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %215 = stablehlo.broadcast_in_dim %213, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %216 = stablehlo.subtract %214, %212 : tensor<256x4xi32>
    %217 = stablehlo.constant dense<0> : tensor<i32>
    %218 = stablehlo.broadcast_in_dim %217, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %219 = stablehlo.broadcast_in_dim %217, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %220 = stablehlo.compare NE, %207, %207, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %221 = stablehlo.select %220, %216, %218 : tensor<256x4xi1>, tensor<256x4xi32>
    %222 = stablehlo.reduce(%221 init: %217) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %223 = stablehlo.compare GT, %222, %219, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %224 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %225 = stablehlo.select %220, %224, %207 : tensor<256x4xi1>, tensor<256x4xf32>
    %226 = stablehlo.reduce(%225 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %227 = stablehlo.broadcast_in_dim %226, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %228 = stablehlo.compare EQ, %225, %227, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %229 = stablehlo.select %228, %216, %218 : tensor<256x4xi1>, tensor<256x4xi32>
    %230 = stablehlo.reduce(%229 init: %217) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %231 = stablehlo.select %223, %222, %230 : tensor<256xi1>, tensor<256xi32>
    %232 = stablehlo.subtract %215, %231 : tensor<256xi32>
    %233 = stablehlo.broadcast_in_dim %232, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %234 = stablehlo.compare EQ, %209, %233, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %235 = stablehlo.select %234, %210, %207 : tensor<256x4xi1>, tensor<256x4xf32>
    %236 = stablehlo.iota dim = 0 : tensor<4xi32>
    %237 = stablehlo.broadcast_in_dim %236, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %238 = stablehlo.constant dense<4> : tensor<i32>
    %239 = stablehlo.broadcast_in_dim %238, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %240 = stablehlo.broadcast_in_dim %238, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %241 = stablehlo.subtract %239, %237 : tensor<256x4xi32>
    %242 = stablehlo.constant dense<0> : tensor<i32>
    %243 = stablehlo.broadcast_in_dim %242, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %244 = stablehlo.broadcast_in_dim %242, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %245 = stablehlo.compare NE, %235, %235, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %246 = stablehlo.select %245, %241, %243 : tensor<256x4xi1>, tensor<256x4xi32>
    %247 = stablehlo.reduce(%246 init: %242) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %248 = stablehlo.compare GT, %247, %244, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %249 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %250 = stablehlo.select %245, %249, %235 : tensor<256x4xi1>, tensor<256x4xf32>
    %251 = stablehlo.reduce(%250 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %252 = stablehlo.broadcast_in_dim %251, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %253 = stablehlo.compare EQ, %250, %252, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %254 = stablehlo.select %253, %241, %243 : tensor<256x4xi1>, tensor<256x4xi32>
    %255 = stablehlo.reduce(%254 init: %242) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %256 = stablehlo.select %248, %247, %255 : tensor<256xi1>, tensor<256xi32>
    %257 = stablehlo.subtract %240, %256 : tensor<256xi32>
    %258 = stablehlo.broadcast_in_dim %257, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %259 = stablehlo.compare EQ, %209, %258, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %260 = stablehlo.select %259, %210, %235 : tensor<256x4xi1>, tensor<256x4xf32>
    %261 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %262 = stablehlo.select %234, %207, %261 : tensor<256x4xi1>, tensor<256x4xf32>
    %263 = stablehlo.reduce(%262 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %264 = stablehlo.select %259, %207, %261 : tensor<256x4xi1>, tensor<256x4xf32>
    %265 = stablehlo.reduce(%264 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %266 = stablehlo.add %263, %265 : tensor<256xf32>
    %267 = stablehlo.reshape %266 : (tensor<256xf32>) -> tensor<256x1xf32>
    %268 = stablehlo.slice %206 [0:256, 4:8] : (tensor<256x8xf32>) -> tensor<256x4xf32>
    %269 = stablehlo.iota dim = 0 : tensor<4xi32>
    %270 = stablehlo.broadcast_in_dim %269, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %271 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %272 = stablehlo.iota dim = 0 : tensor<4xi32>
    %273 = stablehlo.broadcast_in_dim %272, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %274 = stablehlo.constant dense<4> : tensor<i32>
    %275 = stablehlo.broadcast_in_dim %274, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %276 = stablehlo.broadcast_in_dim %274, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %277 = stablehlo.subtract %275, %273 : tensor<256x4xi32>
    %278 = stablehlo.constant dense<0> : tensor<i32>
    %279 = stablehlo.broadcast_in_dim %278, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %280 = stablehlo.broadcast_in_dim %278, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %281 = stablehlo.compare NE, %268, %268, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %282 = stablehlo.select %281, %277, %279 : tensor<256x4xi1>, tensor<256x4xi32>
    %283 = stablehlo.reduce(%282 init: %278) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %284 = stablehlo.compare GT, %283, %280, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %285 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %286 = stablehlo.select %281, %285, %268 : tensor<256x4xi1>, tensor<256x4xf32>
    %287 = stablehlo.reduce(%286 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %288 = stablehlo.broadcast_in_dim %287, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %289 = stablehlo.compare EQ, %286, %288, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %290 = stablehlo.select %289, %277, %279 : tensor<256x4xi1>, tensor<256x4xi32>
    %291 = stablehlo.reduce(%290 init: %278) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %292 = stablehlo.select %284, %283, %291 : tensor<256xi1>, tensor<256xi32>
    %293 = stablehlo.subtract %276, %292 : tensor<256xi32>
    %294 = stablehlo.broadcast_in_dim %293, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %295 = stablehlo.compare EQ, %270, %294, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %296 = stablehlo.select %295, %271, %268 : tensor<256x4xi1>, tensor<256x4xf32>
    %297 = stablehlo.iota dim = 0 : tensor<4xi32>
    %298 = stablehlo.broadcast_in_dim %297, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %299 = stablehlo.constant dense<4> : tensor<i32>
    %300 = stablehlo.broadcast_in_dim %299, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %301 = stablehlo.broadcast_in_dim %299, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %302 = stablehlo.subtract %300, %298 : tensor<256x4xi32>
    %303 = stablehlo.constant dense<0> : tensor<i32>
    %304 = stablehlo.broadcast_in_dim %303, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %305 = stablehlo.broadcast_in_dim %303, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %306 = stablehlo.compare NE, %296, %296, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %307 = stablehlo.select %306, %302, %304 : tensor<256x4xi1>, tensor<256x4xi32>
    %308 = stablehlo.reduce(%307 init: %303) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %309 = stablehlo.compare GT, %308, %305, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %310 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %311 = stablehlo.select %306, %310, %296 : tensor<256x4xi1>, tensor<256x4xf32>
    %312 = stablehlo.reduce(%311 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %313 = stablehlo.broadcast_in_dim %312, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %314 = stablehlo.compare EQ, %311, %313, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %315 = stablehlo.select %314, %302, %304 : tensor<256x4xi1>, tensor<256x4xi32>
    %316 = stablehlo.reduce(%315 init: %303) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %317 = stablehlo.select %309, %308, %316 : tensor<256xi1>, tensor<256xi32>
    %318 = stablehlo.subtract %301, %317 : tensor<256xi32>
    %319 = stablehlo.broadcast_in_dim %318, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %320 = stablehlo.compare EQ, %270, %319, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %321 = stablehlo.select %320, %271, %296 : tensor<256x4xi1>, tensor<256x4xf32>
    %322 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %323 = stablehlo.select %295, %268, %322 : tensor<256x4xi1>, tensor<256x4xf32>
    %324 = stablehlo.reduce(%323 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %325 = stablehlo.select %320, %268, %322 : tensor<256x4xi1>, tensor<256x4xf32>
    %326 = stablehlo.reduce(%325 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %327 = stablehlo.add %324, %326 : tensor<256xf32>
    %328 = stablehlo.reshape %327 : (tensor<256xf32>) -> tensor<256x1xf32>
    %329 = stablehlo.concatenate %267, %328, dim = 1 : (tensor<256x1xf32>, tensor<256x1xf32>) -> tensor<256x2xf32>
    %330 = stablehlo.iota dim = 0 : tensor<2xi32>
    %331 = stablehlo.broadcast_in_dim %330, dims = [1] : (tensor<2xi32>) -> tensor<256x2xi32>
    %332 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %333 = stablehlo.iota dim = 0 : tensor<2xi32>
    %334 = stablehlo.broadcast_in_dim %333, dims = [1] : (tensor<2xi32>) -> tensor<256x2xi32>
    %335 = stablehlo.constant dense<2> : tensor<i32>
    %336 = stablehlo.broadcast_in_dim %335, dims = [] : (tensor<i32>) -> tensor<256x2xi32>
    %337 = stablehlo.broadcast_in_dim %335, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %338 = stablehlo.subtract %336, %334 : tensor<256x2xi32>
    %339 = stablehlo.constant dense<0> : tensor<i32>
    %340 = stablehlo.broadcast_in_dim %339, dims = [] : (tensor<i32>) -> tensor<256x2xi32>
    %341 = stablehlo.broadcast_in_dim %339, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %342 = stablehlo.compare NE, %329, %329, FLOAT : (tensor<256x2xf32>, tensor<256x2xf32>) -> tensor<256x2xi1>
    %343 = stablehlo.select %342, %338, %340 : tensor<256x2xi1>, tensor<256x2xi32>
    %344 = stablehlo.reduce(%343 init: %339) applies stablehlo.maximum across dimensions = [1] : (tensor<256x2xi32>, tensor<i32>) -> tensor<256xi32>
    %345 = stablehlo.compare GT, %344, %341, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %346 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %347 = stablehlo.select %342, %346, %329 : tensor<256x2xi1>, tensor<256x2xf32>
    %348 = stablehlo.reduce(%347 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x2xf32>, tensor<f32>) -> tensor<256xf32>
    %349 = stablehlo.broadcast_in_dim %348, dims = [0] : (tensor<256xf32>) -> tensor<256x2xf32>
    %350 = stablehlo.compare EQ, %347, %349, FLOAT : (tensor<256x2xf32>, tensor<256x2xf32>) -> tensor<256x2xi1>
    %351 = stablehlo.select %350, %338, %340 : tensor<256x2xi1>, tensor<256x2xi32>
    %352 = stablehlo.reduce(%351 init: %339) applies stablehlo.maximum across dimensions = [1] : (tensor<256x2xi32>, tensor<i32>) -> tensor<256xi32>
    %353 = stablehlo.select %345, %344, %352 : tensor<256xi1>, tensor<256xi32>
    %354 = stablehlo.subtract %337, %353 : tensor<256xi32>
    %355 = stablehlo.broadcast_in_dim %354, dims = [0] : (tensor<256xi32>) -> tensor<256x2xi32>
    %356 = stablehlo.compare EQ, %331, %355, SIGNED : (tensor<256x2xi32>, tensor<256x2xi32>) -> tensor<256x2xi1>
    %357 = stablehlo.select %356, %332, %329 : tensor<256x2xi1>, tensor<256x2xf32>
    %358 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %359 = stablehlo.slice %356 [0:256, 0:1] : (tensor<256x2xi1>) -> tensor<256x1xi1>
    %360 = stablehlo.reshape %359 : (tensor<256x1xi1>) -> tensor<256xi1>
    %361 = stablehlo.broadcast_in_dim %360, dims = [0] : (tensor<256xi1>) -> tensor<256x4xi1>
    %362 = stablehlo.slice %356 [0:256, 1:2] : (tensor<256x2xi1>) -> tensor<256x1xi1>
    %363 = stablehlo.reshape %362 : (tensor<256x1xi1>) -> tensor<256xi1>
    %364 = stablehlo.broadcast_in_dim %363, dims = [0] : (tensor<256xi1>) -> tensor<256x4xi1>
    %365 = stablehlo.concatenate %361, %364, dim = 1 : (tensor<256x4xi1>, tensor<256x4xi1>) -> tensor<256x8xi1>
    %366 = stablehlo.select %365, %206, %358 : tensor<256x8xi1>, tensor<256x8xf32>
    %367 = stablehlo.iota dim = 0 : tensor<8xi32>
    %368 = stablehlo.broadcast_in_dim %367, dims = [1] : (tensor<8xi32>) -> tensor<256x8xi32>
    %369 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %370 = stablehlo.iota dim = 0 : tensor<8xi32>
    %371 = stablehlo.broadcast_in_dim %370, dims = [1] : (tensor<8xi32>) -> tensor<256x8xi32>
    %372 = stablehlo.constant dense<8> : tensor<i32>
    %373 = stablehlo.broadcast_in_dim %372, dims = [] : (tensor<i32>) -> tensor<256x8xi32>
    %374 = stablehlo.broadcast_in_dim %372, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %375 = stablehlo.subtract %373, %371 : tensor<256x8xi32>
    %376 = stablehlo.constant dense<0> : tensor<i32>
    %377 = stablehlo.broadcast_in_dim %376, dims = [] : (tensor<i32>) -> tensor<256x8xi32>
    %378 = stablehlo.broadcast_in_dim %376, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %379 = stablehlo.compare NE, %366, %366, FLOAT : (tensor<256x8xf32>, tensor<256x8xf32>) -> tensor<256x8xi1>
    %380 = stablehlo.select %379, %375, %377 : tensor<256x8xi1>, tensor<256x8xi32>
    %381 = stablehlo.reduce(%380 init: %376) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xi32>, tensor<i32>) -> tensor<256xi32>
    %382 = stablehlo.compare GT, %381, %378, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %383 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %384 = stablehlo.select %379, %383, %366 : tensor<256x8xi1>, tensor<256x8xf32>
    %385 = stablehlo.reduce(%384 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %386 = stablehlo.broadcast_in_dim %385, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %387 = stablehlo.compare EQ, %384, %386, FLOAT : (tensor<256x8xf32>, tensor<256x8xf32>) -> tensor<256x8xi1>
    %388 = stablehlo.select %387, %375, %377 : tensor<256x8xi1>, tensor<256x8xi32>
    %389 = stablehlo.reduce(%388 init: %376) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xi32>, tensor<i32>) -> tensor<256xi32>
    %390 = stablehlo.select %382, %381, %389 : tensor<256xi1>, tensor<256xi32>
    %391 = stablehlo.subtract %374, %390 : tensor<256xi32>
    %392 = stablehlo.broadcast_in_dim %391, dims = [0] : (tensor<256xi32>) -> tensor<256x8xi32>
    %393 = stablehlo.compare EQ, %368, %392, SIGNED : (tensor<256x8xi32>, tensor<256x8xi32>) -> tensor<256x8xi1>
    %394 = stablehlo.select %393, %369, %366 : tensor<256x8xi1>, tensor<256x8xf32>
    %395 = stablehlo.iota dim = 0 : tensor<8xi32>
    %396 = stablehlo.broadcast_in_dim %395, dims = [1] : (tensor<8xi32>) -> tensor<256x8xi32>
    %397 = stablehlo.constant dense<8> : tensor<i32>
    %398 = stablehlo.broadcast_in_dim %397, dims = [] : (tensor<i32>) -> tensor<256x8xi32>
    %399 = stablehlo.broadcast_in_dim %397, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %400 = stablehlo.subtract %398, %396 : tensor<256x8xi32>
    %401 = stablehlo.constant dense<0> : tensor<i32>
    %402 = stablehlo.broadcast_in_dim %401, dims = [] : (tensor<i32>) -> tensor<256x8xi32>
    %403 = stablehlo.broadcast_in_dim %401, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %404 = stablehlo.compare NE, %394, %394, FLOAT : (tensor<256x8xf32>, tensor<256x8xf32>) -> tensor<256x8xi1>
    %405 = stablehlo.select %404, %400, %402 : tensor<256x8xi1>, tensor<256x8xi32>
    %406 = stablehlo.reduce(%405 init: %401) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xi32>, tensor<i32>) -> tensor<256xi32>
    %407 = stablehlo.compare GT, %406, %403, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %408 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %409 = stablehlo.select %404, %408, %394 : tensor<256x8xi1>, tensor<256x8xf32>
    %410 = stablehlo.reduce(%409 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %411 = stablehlo.broadcast_in_dim %410, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %412 = stablehlo.compare EQ, %409, %411, FLOAT : (tensor<256x8xf32>, tensor<256x8xf32>) -> tensor<256x8xi1>
    %413 = stablehlo.select %412, %400, %402 : tensor<256x8xi1>, tensor<256x8xi32>
    %414 = stablehlo.reduce(%413 init: %401) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xi32>, tensor<i32>) -> tensor<256xi32>
    %415 = stablehlo.select %407, %406, %414 : tensor<256xi1>, tensor<256xi32>
    %416 = stablehlo.subtract %399, %415 : tensor<256xi32>
    %417 = stablehlo.broadcast_in_dim %416, dims = [0] : (tensor<256xi32>) -> tensor<256x8xi32>
    %418 = stablehlo.compare EQ, %368, %417, SIGNED : (tensor<256x8xi32>, tensor<256x8xi32>) -> tensor<256x8xi1>
    %419 = stablehlo.select %418, %369, %394 : tensor<256x8xi1>, tensor<256x8xf32>
    %420 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %421 = stablehlo.select %393, %204, %420 : tensor<256x8xi1>, tensor<256x8xf32>
    %422 = stablehlo.reduce(%421 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %423 = stablehlo.select %418, %204, %420 : tensor<256x8xi1>, tensor<256x8xf32>
    %424 = stablehlo.reduce(%423 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %425 = stablehlo.add %422, %424 : tensor<256xf32>
    %426 = stablehlo.constant dense<0x1E3CE508> : tensor<f32>
    %427 = stablehlo.broadcast_in_dim %426, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %428 = stablehlo.add %425, %427 : tensor<256xf32>
    %429 = stablehlo.divide %422, %428 : tensor<256xf32>
    %430 = stablehlo.divide %424, %428 : tensor<256xf32>
    %431 = stablehlo.constant dense<0x3FC00000> : tensor<f32>
    %432 = stablehlo.broadcast_in_dim %431, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %433 = stablehlo.multiply %429, %432 : tensor<256xf32>
    %434 = stablehlo.broadcast_in_dim %431, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %435 = stablehlo.multiply %430, %434 : tensor<256xf32>
    %436 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %437 = stablehlo.broadcast_in_dim %433, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %438 = stablehlo.select %393, %437, %436 : tensor<256x8xi1>, tensor<256x8xf32>
    %439 = stablehlo.add %436, %438 : tensor<256x8xf32>
    %440 = stablehlo.broadcast_in_dim %435, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %441 = stablehlo.select %418, %440, %436 : tensor<256x8xi1>, tensor<256x8xf32>
    %442 = stablehlo.add %439, %441 : tensor<256x8xf32>
    %443 = stablehlo.broadcast_in_dim %198, dims = [1, 2] : (tensor<256x8xf32>) -> tensor<8x256x8xf32>
    %444 = stablehlo.dot_general %443, %arg26, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x256x8xf32>, tensor<8x6x8xf32>) -> tensor<8x256x6xf32>
    %445 = stablehlo.dot_general %443, %arg27, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x256x8xf32>, tensor<8x6x8xf32>) -> tensor<8x256x6xf32>
    %446 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8x256x6xf32>
    %447 = stablehlo.negate %444 : tensor<8x256x6xf32>
    %448 = stablehlo.exponential %447 : tensor<8x256x6xf32>
    %449 = stablehlo.add %446, %448 : tensor<8x256x6xf32>
    %450 = stablehlo.divide %446, %449 : tensor<8x256x6xf32>
    %451 = stablehlo.multiply %444, %450 : tensor<8x256x6xf32>
    %452 = stablehlo.multiply %451, %445 : tensor<8x256x6xf32>
    %453 = stablehlo.dot_general %452, %arg28, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x256x6xf32>, tensor<8x8x6xf32>) -> tensor<8x256x8xf32>
    %454 = stablehlo.dot_general %442, %453, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<256x8xf32>, tensor<8x256x8xf32>) -> tensor<256x8xf32>
    %455 = stablehlo.dot_general %198, %arg29, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %456 = stablehlo.dot_general %198, %arg30, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %457 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x6xf32>
    %458 = stablehlo.negate %455 : tensor<256x6xf32>
    %459 = stablehlo.exponential %458 : tensor<256x6xf32>
    %460 = stablehlo.add %457, %459 : tensor<256x6xf32>
    %461 = stablehlo.divide %457, %460 : tensor<256x6xf32>
    %462 = stablehlo.multiply %455, %461 : tensor<256x6xf32>
    %463 = stablehlo.multiply %462, %456 : tensor<256x6xf32>
    %464 = stablehlo.dot_general %463, %arg31, contracting_dims = [1] x [1] : (tensor<256x6xf32>, tensor<8x6xf32>) -> tensor<256x8xf32>
    %465 = stablehlo.add %454, %464 : tensor<256x8xf32>
    %466 = stablehlo.add %187, %465 : tensor<256x8xf32>
    %467 = stablehlo.multiply %466, %466 : tensor<256x8xf32>
    %468 = stablehlo.reduce(%467 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %469 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %470 = stablehlo.divide %468, %469 : tensor<256xf32>
    %471 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %472 = stablehlo.add %470, %471 : tensor<256xf32>
    %473 = stablehlo.rsqrt %472 : tensor<256xf32>
    %474 = stablehlo.broadcast_in_dim %473, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %475 = stablehlo.multiply %466, %474 : tensor<256x8xf32>
    %476 = stablehlo.broadcast_in_dim %arg32, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %477 = stablehlo.multiply %475, %476 : tensor<256x8xf32>
    %478 = stablehlo.dot_general %477, %arg36, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %479 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %480 = stablehlo.add %478, %479 : tensor<256x8xf32>
    %481 = stablehlo.reshape %480 : (tensor<256x8xf32>) -> tensor<256x2x4xf32>
    %482 = stablehlo.dot_general %477, %arg34, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %483 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<4xf32>) -> tensor<256x4xf32>
    %484 = stablehlo.add %482, %483 : tensor<256x4xf32>
    %485 = stablehlo.reshape %484 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %486 = stablehlo.dot_general %477, %arg37, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<4x8xf32>) -> tensor<256x4xf32>
    %487 = stablehlo.broadcast_in_dim %arg40, dims = [1] : (tensor<4xf32>) -> tensor<256x4xf32>
    %488 = stablehlo.add %486, %487 : tensor<256x4xf32>
    %489 = stablehlo.reshape %488 : (tensor<256x4xf32>) -> tensor<256x1x4xf32>
    %490 = stablehlo.slice %481 [0:256, 0:2, 0:2] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %491 = stablehlo.slice %481 [0:256, 0:2, 2:4] : (tensor<256x2x4xf32>) -> tensor<256x2x2xf32>
    %492 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %493 = stablehlo.broadcast_in_dim %17, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x2x2xf32>
    %494 = stablehlo.multiply %490, %492 : tensor<256x2x2xf32>
    %495 = stablehlo.slice %490 [0:256, 0:2, 0:1] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %496 = stablehlo.slice %490 [0:256, 0:2, 1:2] : (tensor<256x2x2xf32>) -> tensor<256x2x1xf32>
    %497 = stablehlo.negate %496 : tensor<256x2x1xf32>
    %498 = stablehlo.concatenate %497, %495, dim = 2 : (tensor<256x2x1xf32>, tensor<256x2x1xf32>) -> tensor<256x2x2xf32>
    %499 = stablehlo.multiply %498, %493 : tensor<256x2x2xf32>
    %500 = stablehlo.add %494, %499 : tensor<256x2x2xf32>
    %501 = stablehlo.concatenate %500, %491, dim = 2 : (tensor<256x2x2xf32>, tensor<256x2x2xf32>) -> tensor<256x2x4xf32>
    %502 = stablehlo.slice %485 [0:256, 0:1, 0:2] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %503 = stablehlo.slice %485 [0:256, 0:1, 2:4] : (tensor<256x1x4xf32>) -> tensor<256x1x2xf32>
    %504 = stablehlo.broadcast_in_dim %16, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %505 = stablehlo.broadcast_in_dim %17, dims = [0, 2] : (tensor<256x2xf32>) -> tensor<256x1x2xf32>
    %506 = stablehlo.multiply %502, %504 : tensor<256x1x2xf32>
    %507 = stablehlo.slice %502 [0:256, 0:1, 0:1] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %508 = stablehlo.slice %502 [0:256, 0:1, 1:2] : (tensor<256x1x2xf32>) -> tensor<256x1x1xf32>
    %509 = stablehlo.negate %508 : tensor<256x1x1xf32>
    %510 = stablehlo.concatenate %509, %507, dim = 2 : (tensor<256x1x1xf32>, tensor<256x1x1xf32>) -> tensor<256x1x2xf32>
    %511 = stablehlo.multiply %510, %505 : tensor<256x1x2xf32>
    %512 = stablehlo.add %506, %511 : tensor<256x1x2xf32>
    %513 = stablehlo.concatenate %512, %503, dim = 2 : (tensor<256x1x2xf32>, tensor<256x1x2xf32>) -> tensor<256x1x4xf32>
    %514 = stablehlo.reshape %513 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %515 = stablehlo.dynamic_update_slice %167, %514, %12, %9, %9, %9 : (tensor<3x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %516 = stablehlo.reshape %489 : (tensor<256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %517 = stablehlo.dynamic_update_slice %169, %516, %12, %9, %9, %9 : (tensor<3x256x1x4xf32>, tensor<1x256x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %518 = stablehlo.reshape %501 : (tensor<256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %519 = stablehlo.dot_general %518, %513, batching_dims = [1] x [1], contracting_dims = [3] x [2] : (tensor<256x1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x256xf32>
    %520 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<1x256x2x256xf32>
    %521 = stablehlo.multiply %519, %520 : tensor<1x256x2x256xf32>
    %522 = stablehlo.broadcast_in_dim %25, dims = [1, 3] : (tensor<256x256xf32>) -> tensor<1x256x2x256xf32>
    %523 = stablehlo.add %521, %522 : tensor<1x256x2x256xf32>
    %524 = stablehlo.reduce(%523 init: %4) applies stablehlo.maximum across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %525 = stablehlo.broadcast_in_dim %524, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %526 = stablehlo.subtract %523, %525 : tensor<1x256x2x256xf32>
    %527 = stablehlo.exponential %526 : tensor<1x256x2x256xf32>
    %528 = stablehlo.reduce(%527 init: %2) applies stablehlo.add across dimensions = [3] : (tensor<1x256x2x256xf32>, tensor<f32>) -> tensor<1x256x2xf32>
    %529 = stablehlo.broadcast_in_dim %528, dims = [0, 1, 2] : (tensor<1x256x2xf32>) -> tensor<1x256x2x256xf32>
    %530 = stablehlo.divide %527, %529 : tensor<1x256x2x256xf32>
    %531 = stablehlo.dot_general %530, %489, batching_dims = [0] x [1], contracting_dims = [3] x [0] : (tensor<1x256x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x256x2x4xf32>
    %532 = stablehlo.transpose %531, dims = [1, 0, 2, 3] : (tensor<1x256x2x4xf32>) -> tensor<256x1x2x4xf32>
    %533 = stablehlo.reshape %532 : (tensor<256x1x2x4xf32>) -> tensor<256x8xf32>
    %534 = stablehlo.dot_general %533, %arg35, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %535 = stablehlo.add %466, %534 : tensor<256x8xf32>
    %536 = stablehlo.multiply %535, %535 : tensor<256x8xf32>
    %537 = stablehlo.reduce(%536 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %538 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %539 = stablehlo.divide %537, %538 : tensor<256xf32>
    %540 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %541 = stablehlo.add %539, %540 : tensor<256xf32>
    %542 = stablehlo.rsqrt %541 : tensor<256xf32>
    %543 = stablehlo.broadcast_in_dim %542, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %544 = stablehlo.multiply %535, %543 : tensor<256x8xf32>
    %545 = stablehlo.broadcast_in_dim %arg33, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %546 = stablehlo.multiply %544, %545 : tensor<256x8xf32>
    %547 = stablehlo.dot_general %546, %arg41, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<8x8xf32>) -> tensor<256x8xf32>
    %548 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %549 = stablehlo.negate %547 : tensor<256x8xf32>
    %550 = stablehlo.exponential %549 : tensor<256x8xf32>
    %551 = stablehlo.add %548, %550 : tensor<256x8xf32>
    %552 = stablehlo.divide %548, %551 : tensor<256x8xf32>
    %553 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %554 = stablehlo.add %552, %553 : tensor<256x8xf32>
    %555 = stablehlo.slice %554 [0:256, 0:4] : (tensor<256x8xf32>) -> tensor<256x4xf32>
    %556 = stablehlo.iota dim = 0 : tensor<4xi32>
    %557 = stablehlo.broadcast_in_dim %556, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %558 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %559 = stablehlo.iota dim = 0 : tensor<4xi32>
    %560 = stablehlo.broadcast_in_dim %559, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %561 = stablehlo.constant dense<4> : tensor<i32>
    %562 = stablehlo.broadcast_in_dim %561, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %563 = stablehlo.broadcast_in_dim %561, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %564 = stablehlo.subtract %562, %560 : tensor<256x4xi32>
    %565 = stablehlo.constant dense<0> : tensor<i32>
    %566 = stablehlo.broadcast_in_dim %565, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %567 = stablehlo.broadcast_in_dim %565, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %568 = stablehlo.compare NE, %555, %555, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %569 = stablehlo.select %568, %564, %566 : tensor<256x4xi1>, tensor<256x4xi32>
    %570 = stablehlo.reduce(%569 init: %565) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %571 = stablehlo.compare GT, %570, %567, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %572 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %573 = stablehlo.select %568, %572, %555 : tensor<256x4xi1>, tensor<256x4xf32>
    %574 = stablehlo.reduce(%573 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %575 = stablehlo.broadcast_in_dim %574, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %576 = stablehlo.compare EQ, %573, %575, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %577 = stablehlo.select %576, %564, %566 : tensor<256x4xi1>, tensor<256x4xi32>
    %578 = stablehlo.reduce(%577 init: %565) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %579 = stablehlo.select %571, %570, %578 : tensor<256xi1>, tensor<256xi32>
    %580 = stablehlo.subtract %563, %579 : tensor<256xi32>
    %581 = stablehlo.broadcast_in_dim %580, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %582 = stablehlo.compare EQ, %557, %581, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %583 = stablehlo.select %582, %558, %555 : tensor<256x4xi1>, tensor<256x4xf32>
    %584 = stablehlo.iota dim = 0 : tensor<4xi32>
    %585 = stablehlo.broadcast_in_dim %584, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %586 = stablehlo.constant dense<4> : tensor<i32>
    %587 = stablehlo.broadcast_in_dim %586, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %588 = stablehlo.broadcast_in_dim %586, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %589 = stablehlo.subtract %587, %585 : tensor<256x4xi32>
    %590 = stablehlo.constant dense<0> : tensor<i32>
    %591 = stablehlo.broadcast_in_dim %590, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %592 = stablehlo.broadcast_in_dim %590, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %593 = stablehlo.compare NE, %583, %583, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %594 = stablehlo.select %593, %589, %591 : tensor<256x4xi1>, tensor<256x4xi32>
    %595 = stablehlo.reduce(%594 init: %590) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %596 = stablehlo.compare GT, %595, %592, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %597 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %598 = stablehlo.select %593, %597, %583 : tensor<256x4xi1>, tensor<256x4xf32>
    %599 = stablehlo.reduce(%598 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %600 = stablehlo.broadcast_in_dim %599, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %601 = stablehlo.compare EQ, %598, %600, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %602 = stablehlo.select %601, %589, %591 : tensor<256x4xi1>, tensor<256x4xi32>
    %603 = stablehlo.reduce(%602 init: %590) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %604 = stablehlo.select %596, %595, %603 : tensor<256xi1>, tensor<256xi32>
    %605 = stablehlo.subtract %588, %604 : tensor<256xi32>
    %606 = stablehlo.broadcast_in_dim %605, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %607 = stablehlo.compare EQ, %557, %606, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %608 = stablehlo.select %607, %558, %583 : tensor<256x4xi1>, tensor<256x4xf32>
    %609 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %610 = stablehlo.select %582, %555, %609 : tensor<256x4xi1>, tensor<256x4xf32>
    %611 = stablehlo.reduce(%610 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %612 = stablehlo.select %607, %555, %609 : tensor<256x4xi1>, tensor<256x4xf32>
    %613 = stablehlo.reduce(%612 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %614 = stablehlo.add %611, %613 : tensor<256xf32>
    %615 = stablehlo.reshape %614 : (tensor<256xf32>) -> tensor<256x1xf32>
    %616 = stablehlo.slice %554 [0:256, 4:8] : (tensor<256x8xf32>) -> tensor<256x4xf32>
    %617 = stablehlo.iota dim = 0 : tensor<4xi32>
    %618 = stablehlo.broadcast_in_dim %617, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %619 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %620 = stablehlo.iota dim = 0 : tensor<4xi32>
    %621 = stablehlo.broadcast_in_dim %620, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %622 = stablehlo.constant dense<4> : tensor<i32>
    %623 = stablehlo.broadcast_in_dim %622, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %624 = stablehlo.broadcast_in_dim %622, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %625 = stablehlo.subtract %623, %621 : tensor<256x4xi32>
    %626 = stablehlo.constant dense<0> : tensor<i32>
    %627 = stablehlo.broadcast_in_dim %626, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %628 = stablehlo.broadcast_in_dim %626, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %629 = stablehlo.compare NE, %616, %616, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %630 = stablehlo.select %629, %625, %627 : tensor<256x4xi1>, tensor<256x4xi32>
    %631 = stablehlo.reduce(%630 init: %626) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %632 = stablehlo.compare GT, %631, %628, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %633 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %634 = stablehlo.select %629, %633, %616 : tensor<256x4xi1>, tensor<256x4xf32>
    %635 = stablehlo.reduce(%634 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %636 = stablehlo.broadcast_in_dim %635, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %637 = stablehlo.compare EQ, %634, %636, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %638 = stablehlo.select %637, %625, %627 : tensor<256x4xi1>, tensor<256x4xi32>
    %639 = stablehlo.reduce(%638 init: %626) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %640 = stablehlo.select %632, %631, %639 : tensor<256xi1>, tensor<256xi32>
    %641 = stablehlo.subtract %624, %640 : tensor<256xi32>
    %642 = stablehlo.broadcast_in_dim %641, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %643 = stablehlo.compare EQ, %618, %642, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %644 = stablehlo.select %643, %619, %616 : tensor<256x4xi1>, tensor<256x4xf32>
    %645 = stablehlo.iota dim = 0 : tensor<4xi32>
    %646 = stablehlo.broadcast_in_dim %645, dims = [1] : (tensor<4xi32>) -> tensor<256x4xi32>
    %647 = stablehlo.constant dense<4> : tensor<i32>
    %648 = stablehlo.broadcast_in_dim %647, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %649 = stablehlo.broadcast_in_dim %647, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %650 = stablehlo.subtract %648, %646 : tensor<256x4xi32>
    %651 = stablehlo.constant dense<0> : tensor<i32>
    %652 = stablehlo.broadcast_in_dim %651, dims = [] : (tensor<i32>) -> tensor<256x4xi32>
    %653 = stablehlo.broadcast_in_dim %651, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %654 = stablehlo.compare NE, %644, %644, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %655 = stablehlo.select %654, %650, %652 : tensor<256x4xi1>, tensor<256x4xi32>
    %656 = stablehlo.reduce(%655 init: %651) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %657 = stablehlo.compare GT, %656, %653, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %658 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %659 = stablehlo.select %654, %658, %644 : tensor<256x4xi1>, tensor<256x4xf32>
    %660 = stablehlo.reduce(%659 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %661 = stablehlo.broadcast_in_dim %660, dims = [0] : (tensor<256xf32>) -> tensor<256x4xf32>
    %662 = stablehlo.compare EQ, %659, %661, FLOAT : (tensor<256x4xf32>, tensor<256x4xf32>) -> tensor<256x4xi1>
    %663 = stablehlo.select %662, %650, %652 : tensor<256x4xi1>, tensor<256x4xi32>
    %664 = stablehlo.reduce(%663 init: %651) applies stablehlo.maximum across dimensions = [1] : (tensor<256x4xi32>, tensor<i32>) -> tensor<256xi32>
    %665 = stablehlo.select %657, %656, %664 : tensor<256xi1>, tensor<256xi32>
    %666 = stablehlo.subtract %649, %665 : tensor<256xi32>
    %667 = stablehlo.broadcast_in_dim %666, dims = [0] : (tensor<256xi32>) -> tensor<256x4xi32>
    %668 = stablehlo.compare EQ, %618, %667, SIGNED : (tensor<256x4xi32>, tensor<256x4xi32>) -> tensor<256x4xi1>
    %669 = stablehlo.select %668, %619, %644 : tensor<256x4xi1>, tensor<256x4xf32>
    %670 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x4xf32>
    %671 = stablehlo.select %643, %616, %670 : tensor<256x4xi1>, tensor<256x4xf32>
    %672 = stablehlo.reduce(%671 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %673 = stablehlo.select %668, %616, %670 : tensor<256x4xi1>, tensor<256x4xf32>
    %674 = stablehlo.reduce(%673 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x4xf32>, tensor<f32>) -> tensor<256xf32>
    %675 = stablehlo.add %672, %674 : tensor<256xf32>
    %676 = stablehlo.reshape %675 : (tensor<256xf32>) -> tensor<256x1xf32>
    %677 = stablehlo.concatenate %615, %676, dim = 1 : (tensor<256x1xf32>, tensor<256x1xf32>) -> tensor<256x2xf32>
    %678 = stablehlo.iota dim = 0 : tensor<2xi32>
    %679 = stablehlo.broadcast_in_dim %678, dims = [1] : (tensor<2xi32>) -> tensor<256x2xi32>
    %680 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %681 = stablehlo.iota dim = 0 : tensor<2xi32>
    %682 = stablehlo.broadcast_in_dim %681, dims = [1] : (tensor<2xi32>) -> tensor<256x2xi32>
    %683 = stablehlo.constant dense<2> : tensor<i32>
    %684 = stablehlo.broadcast_in_dim %683, dims = [] : (tensor<i32>) -> tensor<256x2xi32>
    %685 = stablehlo.broadcast_in_dim %683, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %686 = stablehlo.subtract %684, %682 : tensor<256x2xi32>
    %687 = stablehlo.constant dense<0> : tensor<i32>
    %688 = stablehlo.broadcast_in_dim %687, dims = [] : (tensor<i32>) -> tensor<256x2xi32>
    %689 = stablehlo.broadcast_in_dim %687, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %690 = stablehlo.compare NE, %677, %677, FLOAT : (tensor<256x2xf32>, tensor<256x2xf32>) -> tensor<256x2xi1>
    %691 = stablehlo.select %690, %686, %688 : tensor<256x2xi1>, tensor<256x2xi32>
    %692 = stablehlo.reduce(%691 init: %687) applies stablehlo.maximum across dimensions = [1] : (tensor<256x2xi32>, tensor<i32>) -> tensor<256xi32>
    %693 = stablehlo.compare GT, %692, %689, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %694 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x2xf32>
    %695 = stablehlo.select %690, %694, %677 : tensor<256x2xi1>, tensor<256x2xf32>
    %696 = stablehlo.reduce(%695 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x2xf32>, tensor<f32>) -> tensor<256xf32>
    %697 = stablehlo.broadcast_in_dim %696, dims = [0] : (tensor<256xf32>) -> tensor<256x2xf32>
    %698 = stablehlo.compare EQ, %695, %697, FLOAT : (tensor<256x2xf32>, tensor<256x2xf32>) -> tensor<256x2xi1>
    %699 = stablehlo.select %698, %686, %688 : tensor<256x2xi1>, tensor<256x2xi32>
    %700 = stablehlo.reduce(%699 init: %687) applies stablehlo.maximum across dimensions = [1] : (tensor<256x2xi32>, tensor<i32>) -> tensor<256xi32>
    %701 = stablehlo.select %693, %692, %700 : tensor<256xi1>, tensor<256xi32>
    %702 = stablehlo.subtract %685, %701 : tensor<256xi32>
    %703 = stablehlo.broadcast_in_dim %702, dims = [0] : (tensor<256xi32>) -> tensor<256x2xi32>
    %704 = stablehlo.compare EQ, %679, %703, SIGNED : (tensor<256x2xi32>, tensor<256x2xi32>) -> tensor<256x2xi1>
    %705 = stablehlo.select %704, %680, %677 : tensor<256x2xi1>, tensor<256x2xf32>
    %706 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %707 = stablehlo.slice %704 [0:256, 0:1] : (tensor<256x2xi1>) -> tensor<256x1xi1>
    %708 = stablehlo.reshape %707 : (tensor<256x1xi1>) -> tensor<256xi1>
    %709 = stablehlo.broadcast_in_dim %708, dims = [0] : (tensor<256xi1>) -> tensor<256x4xi1>
    %710 = stablehlo.slice %704 [0:256, 1:2] : (tensor<256x2xi1>) -> tensor<256x1xi1>
    %711 = stablehlo.reshape %710 : (tensor<256x1xi1>) -> tensor<256xi1>
    %712 = stablehlo.broadcast_in_dim %711, dims = [0] : (tensor<256xi1>) -> tensor<256x4xi1>
    %713 = stablehlo.concatenate %709, %712, dim = 1 : (tensor<256x4xi1>, tensor<256x4xi1>) -> tensor<256x8xi1>
    %714 = stablehlo.select %713, %554, %706 : tensor<256x8xi1>, tensor<256x8xf32>
    %715 = stablehlo.iota dim = 0 : tensor<8xi32>
    %716 = stablehlo.broadcast_in_dim %715, dims = [1] : (tensor<8xi32>) -> tensor<256x8xi32>
    %717 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %718 = stablehlo.iota dim = 0 : tensor<8xi32>
    %719 = stablehlo.broadcast_in_dim %718, dims = [1] : (tensor<8xi32>) -> tensor<256x8xi32>
    %720 = stablehlo.constant dense<8> : tensor<i32>
    %721 = stablehlo.broadcast_in_dim %720, dims = [] : (tensor<i32>) -> tensor<256x8xi32>
    %722 = stablehlo.broadcast_in_dim %720, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %723 = stablehlo.subtract %721, %719 : tensor<256x8xi32>
    %724 = stablehlo.constant dense<0> : tensor<i32>
    %725 = stablehlo.broadcast_in_dim %724, dims = [] : (tensor<i32>) -> tensor<256x8xi32>
    %726 = stablehlo.broadcast_in_dim %724, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %727 = stablehlo.compare NE, %714, %714, FLOAT : (tensor<256x8xf32>, tensor<256x8xf32>) -> tensor<256x8xi1>
    %728 = stablehlo.select %727, %723, %725 : tensor<256x8xi1>, tensor<256x8xi32>
    %729 = stablehlo.reduce(%728 init: %724) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xi32>, tensor<i32>) -> tensor<256xi32>
    %730 = stablehlo.compare GT, %729, %726, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %731 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %732 = stablehlo.select %727, %731, %714 : tensor<256x8xi1>, tensor<256x8xf32>
    %733 = stablehlo.reduce(%732 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %734 = stablehlo.broadcast_in_dim %733, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %735 = stablehlo.compare EQ, %732, %734, FLOAT : (tensor<256x8xf32>, tensor<256x8xf32>) -> tensor<256x8xi1>
    %736 = stablehlo.select %735, %723, %725 : tensor<256x8xi1>, tensor<256x8xi32>
    %737 = stablehlo.reduce(%736 init: %724) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xi32>, tensor<i32>) -> tensor<256xi32>
    %738 = stablehlo.select %730, %729, %737 : tensor<256xi1>, tensor<256xi32>
    %739 = stablehlo.subtract %722, %738 : tensor<256xi32>
    %740 = stablehlo.broadcast_in_dim %739, dims = [0] : (tensor<256xi32>) -> tensor<256x8xi32>
    %741 = stablehlo.compare EQ, %716, %740, SIGNED : (tensor<256x8xi32>, tensor<256x8xi32>) -> tensor<256x8xi1>
    %742 = stablehlo.select %741, %717, %714 : tensor<256x8xi1>, tensor<256x8xf32>
    %743 = stablehlo.iota dim = 0 : tensor<8xi32>
    %744 = stablehlo.broadcast_in_dim %743, dims = [1] : (tensor<8xi32>) -> tensor<256x8xi32>
    %745 = stablehlo.constant dense<8> : tensor<i32>
    %746 = stablehlo.broadcast_in_dim %745, dims = [] : (tensor<i32>) -> tensor<256x8xi32>
    %747 = stablehlo.broadcast_in_dim %745, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %748 = stablehlo.subtract %746, %744 : tensor<256x8xi32>
    %749 = stablehlo.constant dense<0> : tensor<i32>
    %750 = stablehlo.broadcast_in_dim %749, dims = [] : (tensor<i32>) -> tensor<256x8xi32>
    %751 = stablehlo.broadcast_in_dim %749, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %752 = stablehlo.compare NE, %742, %742, FLOAT : (tensor<256x8xf32>, tensor<256x8xf32>) -> tensor<256x8xi1>
    %753 = stablehlo.select %752, %748, %750 : tensor<256x8xi1>, tensor<256x8xi32>
    %754 = stablehlo.reduce(%753 init: %749) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xi32>, tensor<i32>) -> tensor<256xi32>
    %755 = stablehlo.compare GT, %754, %751, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %756 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %757 = stablehlo.select %752, %756, %742 : tensor<256x8xi1>, tensor<256x8xf32>
    %758 = stablehlo.reduce(%757 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %759 = stablehlo.broadcast_in_dim %758, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %760 = stablehlo.compare EQ, %757, %759, FLOAT : (tensor<256x8xf32>, tensor<256x8xf32>) -> tensor<256x8xi1>
    %761 = stablehlo.select %760, %748, %750 : tensor<256x8xi1>, tensor<256x8xi32>
    %762 = stablehlo.reduce(%761 init: %749) applies stablehlo.maximum across dimensions = [1] : (tensor<256x8xi32>, tensor<i32>) -> tensor<256xi32>
    %763 = stablehlo.select %755, %754, %762 : tensor<256xi1>, tensor<256xi32>
    %764 = stablehlo.subtract %747, %763 : tensor<256xi32>
    %765 = stablehlo.broadcast_in_dim %764, dims = [0] : (tensor<256xi32>) -> tensor<256x8xi32>
    %766 = stablehlo.compare EQ, %716, %765, SIGNED : (tensor<256x8xi32>, tensor<256x8xi32>) -> tensor<256x8xi1>
    %767 = stablehlo.select %766, %717, %742 : tensor<256x8xi1>, tensor<256x8xf32>
    %768 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %769 = stablehlo.select %741, %552, %768 : tensor<256x8xi1>, tensor<256x8xf32>
    %770 = stablehlo.reduce(%769 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %771 = stablehlo.select %766, %552, %768 : tensor<256x8xi1>, tensor<256x8xf32>
    %772 = stablehlo.reduce(%771 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %773 = stablehlo.add %770, %772 : tensor<256xf32>
    %774 = stablehlo.constant dense<0x1E3CE508> : tensor<f32>
    %775 = stablehlo.broadcast_in_dim %774, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %776 = stablehlo.add %773, %775 : tensor<256xf32>
    %777 = stablehlo.divide %770, %776 : tensor<256xf32>
    %778 = stablehlo.divide %772, %776 : tensor<256xf32>
    %779 = stablehlo.constant dense<0x3FC00000> : tensor<f32>
    %780 = stablehlo.broadcast_in_dim %779, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %781 = stablehlo.multiply %777, %780 : tensor<256xf32>
    %782 = stablehlo.broadcast_in_dim %779, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %783 = stablehlo.multiply %778, %782 : tensor<256xf32>
    %784 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<256x8xf32>
    %785 = stablehlo.broadcast_in_dim %781, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %786 = stablehlo.select %741, %785, %784 : tensor<256x8xi1>, tensor<256x8xf32>
    %787 = stablehlo.add %784, %786 : tensor<256x8xf32>
    %788 = stablehlo.broadcast_in_dim %783, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %789 = stablehlo.select %766, %788, %784 : tensor<256x8xi1>, tensor<256x8xf32>
    %790 = stablehlo.add %787, %789 : tensor<256x8xf32>
    %791 = stablehlo.broadcast_in_dim %546, dims = [1, 2] : (tensor<256x8xf32>) -> tensor<8x256x8xf32>
    %792 = stablehlo.dot_general %791, %arg43, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x256x8xf32>, tensor<8x6x8xf32>) -> tensor<8x256x6xf32>
    %793 = stablehlo.dot_general %791, %arg44, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x256x8xf32>, tensor<8x6x8xf32>) -> tensor<8x256x6xf32>
    %794 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8x256x6xf32>
    %795 = stablehlo.negate %792 : tensor<8x256x6xf32>
    %796 = stablehlo.exponential %795 : tensor<8x256x6xf32>
    %797 = stablehlo.add %794, %796 : tensor<8x256x6xf32>
    %798 = stablehlo.divide %794, %797 : tensor<8x256x6xf32>
    %799 = stablehlo.multiply %792, %798 : tensor<8x256x6xf32>
    %800 = stablehlo.multiply %799, %793 : tensor<8x256x6xf32>
    %801 = stablehlo.dot_general %800, %arg45, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x256x6xf32>, tensor<8x8x6xf32>) -> tensor<8x256x8xf32>
    %802 = stablehlo.dot_general %790, %801, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<256x8xf32>, tensor<8x256x8xf32>) -> tensor<256x8xf32>
    %803 = stablehlo.dot_general %546, %arg46, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %804 = stablehlo.dot_general %546, %arg47, contracting_dims = [1] x [1] : (tensor<256x8xf32>, tensor<6x8xf32>) -> tensor<256x6xf32>
    %805 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<256x6xf32>
    %806 = stablehlo.negate %803 : tensor<256x6xf32>
    %807 = stablehlo.exponential %806 : tensor<256x6xf32>
    %808 = stablehlo.add %805, %807 : tensor<256x6xf32>
    %809 = stablehlo.divide %805, %808 : tensor<256x6xf32>
    %810 = stablehlo.multiply %803, %809 : tensor<256x6xf32>
    %811 = stablehlo.multiply %810, %804 : tensor<256x6xf32>
    %812 = stablehlo.dot_general %811, %arg48, contracting_dims = [1] x [1] : (tensor<256x6xf32>, tensor<8x6xf32>) -> tensor<256x8xf32>
    %813 = stablehlo.add %802, %812 : tensor<256x8xf32>
    %814 = stablehlo.add %535, %813 : tensor<256x8xf32>
    %815 = stablehlo.multiply %814, %814 : tensor<256x8xf32>
    %816 = stablehlo.reduce(%815 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<256x8xf32>, tensor<f32>) -> tensor<256xf32>
    %817 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %818 = stablehlo.divide %816, %817 : tensor<256xf32>
    %819 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %820 = stablehlo.add %818, %819 : tensor<256xf32>
    %821 = stablehlo.rsqrt %820 : tensor<256xf32>
    %822 = stablehlo.broadcast_in_dim %821, dims = [0] : (tensor<256xf32>) -> tensor<256x8xf32>
    %823 = stablehlo.multiply %814, %822 : tensor<256x8xf32>
    %824 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<8xf32>) -> tensor<256x8xf32>
    %825 = stablehlo.multiply %823, %824 : tensor<256x8xf32>
    %826 = stablehlo.constant dense<1> : tensor<i32>
    %827 = stablehlo.subtract %arg51, %826 : tensor<i32>
    %828 = stablehlo.dynamic_slice %825, %827, %9, sizes = [1, 8] : (tensor<256x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %829 = stablehlo.reshape %828 : (tensor<1x8xf32>) -> tensor<8xf32>
    %830 = stablehlo.dot_general %829, %arg2, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<10x8xf32>) -> tensor<10xf32>
    %831 = stablehlo.constant dense<0> : tensor<i32>
    %832 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %833 = stablehlo.iota dim = 0 : tensor<10xi32>
    %834:2 = stablehlo.reduce(%830 init: %832), (%833 init: %831) across dimensions = [0] : (tensor<10xf32>, tensor<10xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %835 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %836 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %837 = stablehlo.or %835, %836 : tensor<i1>
      %838 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %839 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %840 = stablehlo.and %838, %839 : tensor<i1>
      %841 = stablehlo.or %837, %840 : tensor<i1>
      %842 = stablehlo.select %837, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %843 = stablehlo.select %841, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %842, %843 : tensor<f32>, tensor<i32>
    }
    return %834#1, %515, %517 : tensor<i32>, tensor<3x256x1x4xf32>, tensor<3x256x1x4xf32>
  }
}
