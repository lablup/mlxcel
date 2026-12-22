module @decode_step {
  func.func public @main(%arg0: tensor<10x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<10x8xf32> loc("params['lm_head']"), %arg3: tensor<8x16xf32> loc("params['layers'][0]['down']"), %arg4: tensor<16x8xf32> loc("params['layers'][0]['gate']"), %arg5: tensor<8xf32> loc("params['layers'][0]['in_ln']"), %arg6: tensor<8xf32> loc("params['layers'][0]['post_ln']"), %arg7: tensor<16x8xf32> loc("params['layers'][0]['up']"), %arg8: tensor<4x8xf32> loc("params['layers'][0]['wk']"), %arg9: tensor<8x8xf32> loc("params['layers'][0]['wo']"), %arg10: tensor<8x8xf32> loc("params['layers'][0]['wq']"), %arg11: tensor<4x8xf32> loc("params['layers'][0]['wv']"), %arg12: tensor<4xf32> loc("params['layers'][0]['bk']"), %arg13: tensor<8xf32> loc("params['layers'][0]['bq']"), %arg14: tensor<4xf32> loc("params['layers'][0]['bv']"), %arg15: tensor<8xf32> loc("params['layers'][1]['in_ln']"), %arg16: tensor<8xf32> loc("params['layers'][1]['post_ln']"), %arg17: tensor<4x8xf32> loc("params['layers'][1]['wk']"), %arg18: tensor<8x8xf32> loc("params['layers'][1]['wo']"), %arg19: tensor<8x8xf32> loc("params['layers'][1]['wq']"), %arg20: tensor<4x8xf32> loc("params['layers'][1]['wv']"), %arg21: tensor<4xf32> loc("params['layers'][1]['bk']"), %arg22: tensor<8xf32> loc("params['layers'][1]['bq']"), %arg23: tensor<4xf32> loc("params['layers'][1]['bv']"), %arg24: tensor<8x8xf32> loc("params['layers'][1]['moe_router']"), %arg25: tensor<8xf32> loc("params['layers'][1]['moe_correction_bias']"), %arg26: tensor<8x6x8xf32> loc("params['layers'][1]['moe_gate']"), %arg27: tensor<8x6x8xf32> loc("params['layers'][1]['moe_up']"), %arg28: tensor<8x8x6xf32> loc("params['layers'][1]['moe_down']"), %arg29: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_gate']"), %arg30: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_up']"), %arg31: tensor<8x6xf32> loc("params['layers'][1]['moe_shared_down']"), %arg32: tensor<8xf32> loc("params['layers'][2]['in_ln']"), %arg33: tensor<8xf32> loc("params['layers'][2]['post_ln']"), %arg34: tensor<4x8xf32> loc("params['layers'][2]['wk']"), %arg35: tensor<8x8xf32> loc("params['layers'][2]['wo']"), %arg36: tensor<8x8xf32> loc("params['layers'][2]['wq']"), %arg37: tensor<4x8xf32> loc("params['layers'][2]['wv']"), %arg38: tensor<4xf32> loc("params['layers'][2]['bk']"), %arg39: tensor<8xf32> loc("params['layers'][2]['bq']"), %arg40: tensor<4xf32> loc("params['layers'][2]['bv']"), %arg41: tensor<8x8xf32> loc("params['layers'][2]['moe_router']"), %arg42: tensor<8xf32> loc("params['layers'][2]['moe_correction_bias']"), %arg43: tensor<8x6x8xf32> loc("params['layers'][2]['moe_gate']"), %arg44: tensor<8x6x8xf32> loc("params['layers'][2]['moe_up']"), %arg45: tensor<8x8x6xf32> loc("params['layers'][2]['moe_down']"), %arg46: tensor<6x8xf32> loc("params['layers'][2]['moe_shared_gate']"), %arg47: tensor<6x8xf32> loc("params['layers'][2]['moe_shared_up']"), %arg48: tensor<8x6xf32> loc("params['layers'][2]['moe_shared_down']"), %arg49: tensor<4xi32> loc("token"), %arg50: tensor<4xi32> loc("pos"), %arg51: tensor<4xi32> loc("cache_len"), %arg52: tensor<4x3x256x1x4xf32> loc("kcache"), %arg53: tensor<4x3x256x1x4xf32> loc("vcache")) -> (tensor<4x10xf32>, tensor<4x3x256x1x4xf32>, tensor<4x3x256x1x4xf32>) {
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
    %13 = stablehlo.constant dense<0> : tensor<i32>
    %14 = stablehlo.constant dense<1> : tensor<i32>
    %15 = stablehlo.constant dense<2> : tensor<i32>
    %16 = stablehlo.constant dense<3> : tensor<i32>
    %17 = stablehlo.reshape %arg49 : (tensor<4xi32>) -> tensor<4x1xi32>
    %18 = "stablehlo.gather"(%arg0, %17) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 8>}> : (tensor<10x8xf32>, tensor<4x1xi32>) -> tensor<4x8xf32>
    %19 = stablehlo.reshape %arg50 : (tensor<4xi32>) -> tensor<4x1xi32>
    %20 = "stablehlo.gather"(%0, %19) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<256x2xf32>, tensor<4x1xi32>) -> tensor<4x2xf32>
    %21 = "stablehlo.gather"(%1, %19) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<256x2xf32>, tensor<4x1xi32>) -> tensor<4x2xf32>
    %22 = stablehlo.iota dim = 0 : tensor<256xi32>
    %23 = stablehlo.broadcast_in_dim %22, dims = [1] : (tensor<256xi32>) -> tensor<4x256xi32>
    %24 = stablehlo.broadcast_in_dim %arg51, dims = [0] : (tensor<4xi32>) -> tensor<4x256xi32>
    %25 = stablehlo.compare LE, %23, %24, SIGNED : (tensor<4x256xi32>, tensor<4x256xi32>) -> tensor<4x256xi1>
    %26 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x256xf32>
    %27 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<f32>) -> tensor<4x256xf32>
    %28 = stablehlo.select %25, %26, %27 : tensor<4x256xi1>, tensor<4x256xf32>
    %29 = stablehlo.multiply %18, %18 : tensor<4x8xf32>
    %30 = stablehlo.reduce(%29 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %31 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %32 = stablehlo.divide %30, %31 : tensor<4xf32>
    %33 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %34 = stablehlo.add %32, %33 : tensor<4xf32>
    %35 = stablehlo.rsqrt %34 : tensor<4xf32>
    %36 = stablehlo.broadcast_in_dim %35, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %37 = stablehlo.multiply %18, %36 : tensor<4x8xf32>
    %38 = stablehlo.broadcast_in_dim %arg5, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %39 = stablehlo.multiply %37, %38 : tensor<4x8xf32>
    %40 = stablehlo.dot_general %39, %arg10, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %41 = stablehlo.broadcast_in_dim %arg13, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %42 = stablehlo.add %40, %41 : tensor<4x8xf32>
    %43 = stablehlo.reshape %42 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %44 = stablehlo.dot_general %39, %arg8, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %45 = stablehlo.broadcast_in_dim %arg12, dims = [1] : (tensor<4xf32>) -> tensor<4x4xf32>
    %46 = stablehlo.add %44, %45 : tensor<4x4xf32>
    %47 = stablehlo.reshape %46 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %48 = stablehlo.dot_general %39, %arg11, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %49 = stablehlo.broadcast_in_dim %arg14, dims = [1] : (tensor<4xf32>) -> tensor<4x4xf32>
    %50 = stablehlo.add %48, %49 : tensor<4x4xf32>
    %51 = stablehlo.reshape %50 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %52 = stablehlo.slice %43 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %53 = stablehlo.slice %43 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %54 = stablehlo.broadcast_in_dim %20, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
    %55 = stablehlo.broadcast_in_dim %21, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
    %56 = stablehlo.multiply %52, %54 : tensor<4x2x2xf32>
    %57 = stablehlo.slice %52 [0:4, 0:2, 0:1] : (tensor<4x2x2xf32>) -> tensor<4x2x1xf32>
    %58 = stablehlo.slice %52 [0:4, 0:2, 1:2] : (tensor<4x2x2xf32>) -> tensor<4x2x1xf32>
    %59 = stablehlo.negate %58 : tensor<4x2x1xf32>
    %60 = stablehlo.concatenate %59, %57, dim = 2 : (tensor<4x2x1xf32>, tensor<4x2x1xf32>) -> tensor<4x2x2xf32>
    %61 = stablehlo.multiply %60, %55 : tensor<4x2x2xf32>
    %62 = stablehlo.add %56, %61 : tensor<4x2x2xf32>
    %63 = stablehlo.concatenate %62, %53, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %64 = stablehlo.slice %47 [0:4, 0:1, 0:2] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %65 = stablehlo.slice %47 [0:4, 0:1, 2:4] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %66 = stablehlo.broadcast_in_dim %20, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x1x2xf32>
    %67 = stablehlo.broadcast_in_dim %21, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x1x2xf32>
    %68 = stablehlo.multiply %64, %66 : tensor<4x1x2xf32>
    %69 = stablehlo.slice %64 [0:4, 0:1, 0:1] : (tensor<4x1x2xf32>) -> tensor<4x1x1xf32>
    %70 = stablehlo.slice %64 [0:4, 0:1, 1:2] : (tensor<4x1x2xf32>) -> tensor<4x1x1xf32>
    %71 = stablehlo.negate %70 : tensor<4x1x1xf32>
    %72 = stablehlo.concatenate %71, %69, dim = 2 : (tensor<4x1x1xf32>, tensor<4x1x1xf32>) -> tensor<4x1x2xf32>
    %73 = stablehlo.multiply %72, %67 : tensor<4x1x2xf32>
    %74 = stablehlo.add %68, %73 : tensor<4x1x2xf32>
    %75 = stablehlo.concatenate %74, %65, dim = 2 : (tensor<4x1x2xf32>, tensor<4x1x2xf32>) -> tensor<4x1x4xf32>
    %76 = stablehlo.slice %arg50 [0:1] : (tensor<4xi32>) -> tensor<1xi32>
    %77 = stablehlo.reshape %76 : (tensor<1xi32>) -> tensor<i32>
    %78 = stablehlo.slice %75 [0:1, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %79 = stablehlo.reshape %78 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %80 = stablehlo.dynamic_update_slice %arg52, %79, %13, %10, %77, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %81 = stablehlo.slice %51 [0:1, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %82 = stablehlo.reshape %81 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %83 = stablehlo.dynamic_update_slice %arg53, %82, %13, %10, %77, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %84 = stablehlo.slice %arg50 [1:2] : (tensor<4xi32>) -> tensor<1xi32>
    %85 = stablehlo.reshape %84 : (tensor<1xi32>) -> tensor<i32>
    %86 = stablehlo.slice %75 [1:2, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %87 = stablehlo.reshape %86 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %88 = stablehlo.dynamic_update_slice %80, %87, %14, %10, %85, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %89 = stablehlo.slice %51 [1:2, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %90 = stablehlo.reshape %89 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %91 = stablehlo.dynamic_update_slice %83, %90, %14, %10, %85, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %92 = stablehlo.slice %arg50 [2:3] : (tensor<4xi32>) -> tensor<1xi32>
    %93 = stablehlo.reshape %92 : (tensor<1xi32>) -> tensor<i32>
    %94 = stablehlo.slice %75 [2:3, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %95 = stablehlo.reshape %94 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %96 = stablehlo.dynamic_update_slice %88, %95, %15, %10, %93, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %97 = stablehlo.slice %51 [2:3, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %98 = stablehlo.reshape %97 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %99 = stablehlo.dynamic_update_slice %91, %98, %15, %10, %93, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %100 = stablehlo.slice %arg50 [3:4] : (tensor<4xi32>) -> tensor<1xi32>
    %101 = stablehlo.reshape %100 : (tensor<1xi32>) -> tensor<i32>
    %102 = stablehlo.slice %75 [3:4, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %103 = stablehlo.reshape %102 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %104 = stablehlo.dynamic_update_slice %96, %103, %16, %10, %101, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %105 = stablehlo.slice %51 [3:4, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %106 = stablehlo.reshape %105 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %107 = stablehlo.dynamic_update_slice %99, %106, %16, %10, %101, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %108 = stablehlo.slice %104 [0:4, 0:1, 0:256, 0:1, 0:4] : (tensor<4x3x256x1x4xf32>) -> tensor<4x1x256x1x4xf32>
    %109 = stablehlo.reshape %108 : (tensor<4x1x256x1x4xf32>) -> tensor<4x256x1x4xf32>
    %110 = stablehlo.slice %107 [0:4, 0:1, 0:256, 0:1, 0:4] : (tensor<4x3x256x1x4xf32>) -> tensor<4x1x256x1x4xf32>
    %111 = stablehlo.reshape %110 : (tensor<4x1x256x1x4xf32>) -> tensor<4x256x1x4xf32>
    %112 = stablehlo.reshape %63 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %113 = stablehlo.dot_general %112, %109, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [3] : (tensor<4x1x2x4xf32>, tensor<4x256x1x4xf32>) -> tensor<4x1x2x256xf32>
    %114 = stablehlo.reshape %113 : (tensor<4x1x2x256xf32>) -> tensor<4x2x256xf32>
    %115 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<4x2x256xf32>
    %116 = stablehlo.multiply %114, %115 : tensor<4x2x256xf32>
    %117 = stablehlo.broadcast_in_dim %28, dims = [0, 2] : (tensor<4x256xf32>) -> tensor<4x2x256xf32>
    %118 = stablehlo.add %116, %117 : tensor<4x2x256xf32>
    %119 = stablehlo.reduce(%118 init: %4) applies stablehlo.maximum across dimensions = [2] : (tensor<4x2x256xf32>, tensor<f32>) -> tensor<4x2xf32>
    %120 = stablehlo.broadcast_in_dim %119, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x256xf32>
    %121 = stablehlo.subtract %118, %120 : tensor<4x2x256xf32>
    %122 = stablehlo.exponential %121 : tensor<4x2x256xf32>
    %123 = stablehlo.reduce(%122 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<4x2x256xf32>, tensor<f32>) -> tensor<4x2xf32>
    %124 = stablehlo.broadcast_in_dim %123, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x256xf32>
    %125 = stablehlo.divide %122, %124 : tensor<4x2x256xf32>
    %126 = stablehlo.reshape %125 : (tensor<4x2x256xf32>) -> tensor<4x1x2x256xf32>
    %127 = stablehlo.dot_general %126, %111, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [1] : (tensor<4x1x2x256xf32>, tensor<4x256x1x4xf32>) -> tensor<4x1x2x4xf32>
    %128 = stablehlo.reshape %127 : (tensor<4x1x2x4xf32>) -> tensor<4x2x4xf32>
    %129 = stablehlo.reshape %128 : (tensor<4x2x4xf32>) -> tensor<4x8xf32>
    %130 = stablehlo.dot_general %129, %arg9, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %131 = stablehlo.add %18, %130 : tensor<4x8xf32>
    %132 = stablehlo.multiply %131, %131 : tensor<4x8xf32>
    %133 = stablehlo.reduce(%132 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %134 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %135 = stablehlo.divide %133, %134 : tensor<4xf32>
    %136 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %137 = stablehlo.add %135, %136 : tensor<4xf32>
    %138 = stablehlo.rsqrt %137 : tensor<4xf32>
    %139 = stablehlo.broadcast_in_dim %138, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %140 = stablehlo.multiply %131, %139 : tensor<4x8xf32>
    %141 = stablehlo.broadcast_in_dim %arg6, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %142 = stablehlo.multiply %140, %141 : tensor<4x8xf32>
    %143 = stablehlo.dot_general %142, %arg4, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>
    %144 = stablehlo.dot_general %142, %arg7, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<16x8xf32>) -> tensor<4x16xf32>
    %145 = stablehlo.negate %143 : tensor<4x16xf32>
    %146 = stablehlo.exponential %145 : tensor<4x16xf32>
    %147 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x16xf32>
    %148 = stablehlo.add %147, %146 : tensor<4x16xf32>
    %149 = stablehlo.divide %147, %148 : tensor<4x16xf32>
    %150 = stablehlo.multiply %143, %149 : tensor<4x16xf32>
    %151 = stablehlo.multiply %150, %144 : tensor<4x16xf32>
    %152 = stablehlo.dot_general %151, %arg3, contracting_dims = [1] x [1] : (tensor<4x16xf32>, tensor<8x16xf32>) -> tensor<4x8xf32>
    %153 = stablehlo.add %131, %152 : tensor<4x8xf32>
    %154 = stablehlo.multiply %153, %153 : tensor<4x8xf32>
    %155 = stablehlo.reduce(%154 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %156 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %157 = stablehlo.divide %155, %156 : tensor<4xf32>
    %158 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %159 = stablehlo.add %157, %158 : tensor<4xf32>
    %160 = stablehlo.rsqrt %159 : tensor<4xf32>
    %161 = stablehlo.broadcast_in_dim %160, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %162 = stablehlo.multiply %153, %161 : tensor<4x8xf32>
    %163 = stablehlo.broadcast_in_dim %arg15, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %164 = stablehlo.multiply %162, %163 : tensor<4x8xf32>
    %165 = stablehlo.dot_general %164, %arg19, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %166 = stablehlo.broadcast_in_dim %arg22, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %167 = stablehlo.add %165, %166 : tensor<4x8xf32>
    %168 = stablehlo.reshape %167 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %169 = stablehlo.dot_general %164, %arg17, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %170 = stablehlo.broadcast_in_dim %arg21, dims = [1] : (tensor<4xf32>) -> tensor<4x4xf32>
    %171 = stablehlo.add %169, %170 : tensor<4x4xf32>
    %172 = stablehlo.reshape %171 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %173 = stablehlo.dot_general %164, %arg20, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %174 = stablehlo.broadcast_in_dim %arg23, dims = [1] : (tensor<4xf32>) -> tensor<4x4xf32>
    %175 = stablehlo.add %173, %174 : tensor<4x4xf32>
    %176 = stablehlo.reshape %175 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %177 = stablehlo.slice %168 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %178 = stablehlo.slice %168 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %179 = stablehlo.broadcast_in_dim %20, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
    %180 = stablehlo.broadcast_in_dim %21, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
    %181 = stablehlo.multiply %177, %179 : tensor<4x2x2xf32>
    %182 = stablehlo.slice %177 [0:4, 0:2, 0:1] : (tensor<4x2x2xf32>) -> tensor<4x2x1xf32>
    %183 = stablehlo.slice %177 [0:4, 0:2, 1:2] : (tensor<4x2x2xf32>) -> tensor<4x2x1xf32>
    %184 = stablehlo.negate %183 : tensor<4x2x1xf32>
    %185 = stablehlo.concatenate %184, %182, dim = 2 : (tensor<4x2x1xf32>, tensor<4x2x1xf32>) -> tensor<4x2x2xf32>
    %186 = stablehlo.multiply %185, %180 : tensor<4x2x2xf32>
    %187 = stablehlo.add %181, %186 : tensor<4x2x2xf32>
    %188 = stablehlo.concatenate %187, %178, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %189 = stablehlo.slice %172 [0:4, 0:1, 0:2] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %190 = stablehlo.slice %172 [0:4, 0:1, 2:4] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %191 = stablehlo.broadcast_in_dim %20, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x1x2xf32>
    %192 = stablehlo.broadcast_in_dim %21, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x1x2xf32>
    %193 = stablehlo.multiply %189, %191 : tensor<4x1x2xf32>
    %194 = stablehlo.slice %189 [0:4, 0:1, 0:1] : (tensor<4x1x2xf32>) -> tensor<4x1x1xf32>
    %195 = stablehlo.slice %189 [0:4, 0:1, 1:2] : (tensor<4x1x2xf32>) -> tensor<4x1x1xf32>
    %196 = stablehlo.negate %195 : tensor<4x1x1xf32>
    %197 = stablehlo.concatenate %196, %194, dim = 2 : (tensor<4x1x1xf32>, tensor<4x1x1xf32>) -> tensor<4x1x2xf32>
    %198 = stablehlo.multiply %197, %192 : tensor<4x1x2xf32>
    %199 = stablehlo.add %193, %198 : tensor<4x1x2xf32>
    %200 = stablehlo.concatenate %199, %190, dim = 2 : (tensor<4x1x2xf32>, tensor<4x1x2xf32>) -> tensor<4x1x4xf32>
    %201 = stablehlo.slice %arg50 [0:1] : (tensor<4xi32>) -> tensor<1xi32>
    %202 = stablehlo.reshape %201 : (tensor<1xi32>) -> tensor<i32>
    %203 = stablehlo.slice %200 [0:1, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %204 = stablehlo.reshape %203 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %205 = stablehlo.dynamic_update_slice %104, %204, %13, %11, %202, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %206 = stablehlo.slice %176 [0:1, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %207 = stablehlo.reshape %206 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %208 = stablehlo.dynamic_update_slice %107, %207, %13, %11, %202, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %209 = stablehlo.slice %arg50 [1:2] : (tensor<4xi32>) -> tensor<1xi32>
    %210 = stablehlo.reshape %209 : (tensor<1xi32>) -> tensor<i32>
    %211 = stablehlo.slice %200 [1:2, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %212 = stablehlo.reshape %211 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %213 = stablehlo.dynamic_update_slice %205, %212, %14, %11, %210, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %214 = stablehlo.slice %176 [1:2, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %215 = stablehlo.reshape %214 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %216 = stablehlo.dynamic_update_slice %208, %215, %14, %11, %210, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %217 = stablehlo.slice %arg50 [2:3] : (tensor<4xi32>) -> tensor<1xi32>
    %218 = stablehlo.reshape %217 : (tensor<1xi32>) -> tensor<i32>
    %219 = stablehlo.slice %200 [2:3, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %220 = stablehlo.reshape %219 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %221 = stablehlo.dynamic_update_slice %213, %220, %15, %11, %218, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %222 = stablehlo.slice %176 [2:3, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %223 = stablehlo.reshape %222 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %224 = stablehlo.dynamic_update_slice %216, %223, %15, %11, %218, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %225 = stablehlo.slice %arg50 [3:4] : (tensor<4xi32>) -> tensor<1xi32>
    %226 = stablehlo.reshape %225 : (tensor<1xi32>) -> tensor<i32>
    %227 = stablehlo.slice %200 [3:4, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %228 = stablehlo.reshape %227 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %229 = stablehlo.dynamic_update_slice %221, %228, %16, %11, %226, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %230 = stablehlo.slice %176 [3:4, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %231 = stablehlo.reshape %230 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %232 = stablehlo.dynamic_update_slice %224, %231, %16, %11, %226, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %233 = stablehlo.slice %229 [0:4, 1:2, 0:256, 0:1, 0:4] : (tensor<4x3x256x1x4xf32>) -> tensor<4x1x256x1x4xf32>
    %234 = stablehlo.reshape %233 : (tensor<4x1x256x1x4xf32>) -> tensor<4x256x1x4xf32>
    %235 = stablehlo.slice %232 [0:4, 1:2, 0:256, 0:1, 0:4] : (tensor<4x3x256x1x4xf32>) -> tensor<4x1x256x1x4xf32>
    %236 = stablehlo.reshape %235 : (tensor<4x1x256x1x4xf32>) -> tensor<4x256x1x4xf32>
    %237 = stablehlo.reshape %188 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %238 = stablehlo.dot_general %237, %234, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [3] : (tensor<4x1x2x4xf32>, tensor<4x256x1x4xf32>) -> tensor<4x1x2x256xf32>
    %239 = stablehlo.reshape %238 : (tensor<4x1x2x256xf32>) -> tensor<4x2x256xf32>
    %240 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<4x2x256xf32>
    %241 = stablehlo.multiply %239, %240 : tensor<4x2x256xf32>
    %242 = stablehlo.broadcast_in_dim %28, dims = [0, 2] : (tensor<4x256xf32>) -> tensor<4x2x256xf32>
    %243 = stablehlo.add %241, %242 : tensor<4x2x256xf32>
    %244 = stablehlo.reduce(%243 init: %4) applies stablehlo.maximum across dimensions = [2] : (tensor<4x2x256xf32>, tensor<f32>) -> tensor<4x2xf32>
    %245 = stablehlo.broadcast_in_dim %244, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x256xf32>
    %246 = stablehlo.subtract %243, %245 : tensor<4x2x256xf32>
    %247 = stablehlo.exponential %246 : tensor<4x2x256xf32>
    %248 = stablehlo.reduce(%247 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<4x2x256xf32>, tensor<f32>) -> tensor<4x2xf32>
    %249 = stablehlo.broadcast_in_dim %248, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x256xf32>
    %250 = stablehlo.divide %247, %249 : tensor<4x2x256xf32>
    %251 = stablehlo.reshape %250 : (tensor<4x2x256xf32>) -> tensor<4x1x2x256xf32>
    %252 = stablehlo.dot_general %251, %236, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [1] : (tensor<4x1x2x256xf32>, tensor<4x256x1x4xf32>) -> tensor<4x1x2x4xf32>
    %253 = stablehlo.reshape %252 : (tensor<4x1x2x4xf32>) -> tensor<4x2x4xf32>
    %254 = stablehlo.reshape %253 : (tensor<4x2x4xf32>) -> tensor<4x8xf32>
    %255 = stablehlo.dot_general %254, %arg18, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %256 = stablehlo.add %153, %255 : tensor<4x8xf32>
    %257 = stablehlo.multiply %256, %256 : tensor<4x8xf32>
    %258 = stablehlo.reduce(%257 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %259 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %260 = stablehlo.divide %258, %259 : tensor<4xf32>
    %261 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %262 = stablehlo.add %260, %261 : tensor<4xf32>
    %263 = stablehlo.rsqrt %262 : tensor<4xf32>
    %264 = stablehlo.broadcast_in_dim %263, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %265 = stablehlo.multiply %256, %264 : tensor<4x8xf32>
    %266 = stablehlo.broadcast_in_dim %arg16, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %267 = stablehlo.multiply %265, %266 : tensor<4x8xf32>
    %268 = stablehlo.dot_general %267, %arg24, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %269 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %270 = stablehlo.negate %268 : tensor<4x8xf32>
    %271 = stablehlo.exponential %270 : tensor<4x8xf32>
    %272 = stablehlo.add %269, %271 : tensor<4x8xf32>
    %273 = stablehlo.divide %269, %272 : tensor<4x8xf32>
    %274 = stablehlo.broadcast_in_dim %arg25, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %275 = stablehlo.add %273, %274 : tensor<4x8xf32>
    %276 = stablehlo.slice %275 [0:4, 0:4] : (tensor<4x8xf32>) -> tensor<4x4xf32>
    %277 = stablehlo.iota dim = 0 : tensor<4xi32>
    %278 = stablehlo.broadcast_in_dim %277, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %279 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %280 = stablehlo.iota dim = 0 : tensor<4xi32>
    %281 = stablehlo.broadcast_in_dim %280, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %282 = stablehlo.constant dense<4> : tensor<i32>
    %283 = stablehlo.broadcast_in_dim %282, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %284 = stablehlo.broadcast_in_dim %282, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %285 = stablehlo.subtract %283, %281 : tensor<4x4xi32>
    %286 = stablehlo.constant dense<0> : tensor<i32>
    %287 = stablehlo.broadcast_in_dim %286, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %288 = stablehlo.broadcast_in_dim %286, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %289 = stablehlo.compare NE, %276, %276, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %290 = stablehlo.select %289, %285, %287 : tensor<4x4xi1>, tensor<4x4xi32>
    %291 = stablehlo.reduce(%290 init: %286) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %292 = stablehlo.compare GT, %291, %288, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %293 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %294 = stablehlo.select %289, %293, %276 : tensor<4x4xi1>, tensor<4x4xf32>
    %295 = stablehlo.reduce(%294 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %296 = stablehlo.broadcast_in_dim %295, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %297 = stablehlo.compare EQ, %294, %296, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %298 = stablehlo.select %297, %285, %287 : tensor<4x4xi1>, tensor<4x4xi32>
    %299 = stablehlo.reduce(%298 init: %286) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %300 = stablehlo.select %292, %291, %299 : tensor<4xi1>, tensor<4xi32>
    %301 = stablehlo.subtract %284, %300 : tensor<4xi32>
    %302 = stablehlo.broadcast_in_dim %301, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %303 = stablehlo.compare EQ, %278, %302, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %304 = stablehlo.select %303, %279, %276 : tensor<4x4xi1>, tensor<4x4xf32>
    %305 = stablehlo.iota dim = 0 : tensor<4xi32>
    %306 = stablehlo.broadcast_in_dim %305, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %307 = stablehlo.constant dense<4> : tensor<i32>
    %308 = stablehlo.broadcast_in_dim %307, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %309 = stablehlo.broadcast_in_dim %307, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %310 = stablehlo.subtract %308, %306 : tensor<4x4xi32>
    %311 = stablehlo.constant dense<0> : tensor<i32>
    %312 = stablehlo.broadcast_in_dim %311, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %313 = stablehlo.broadcast_in_dim %311, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %314 = stablehlo.compare NE, %304, %304, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %315 = stablehlo.select %314, %310, %312 : tensor<4x4xi1>, tensor<4x4xi32>
    %316 = stablehlo.reduce(%315 init: %311) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %317 = stablehlo.compare GT, %316, %313, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %318 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %319 = stablehlo.select %314, %318, %304 : tensor<4x4xi1>, tensor<4x4xf32>
    %320 = stablehlo.reduce(%319 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %321 = stablehlo.broadcast_in_dim %320, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %322 = stablehlo.compare EQ, %319, %321, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %323 = stablehlo.select %322, %310, %312 : tensor<4x4xi1>, tensor<4x4xi32>
    %324 = stablehlo.reduce(%323 init: %311) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %325 = stablehlo.select %317, %316, %324 : tensor<4xi1>, tensor<4xi32>
    %326 = stablehlo.subtract %309, %325 : tensor<4xi32>
    %327 = stablehlo.broadcast_in_dim %326, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %328 = stablehlo.compare EQ, %278, %327, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %329 = stablehlo.select %328, %279, %304 : tensor<4x4xi1>, tensor<4x4xf32>
    %330 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %331 = stablehlo.select %303, %276, %330 : tensor<4x4xi1>, tensor<4x4xf32>
    %332 = stablehlo.reduce(%331 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %333 = stablehlo.select %328, %276, %330 : tensor<4x4xi1>, tensor<4x4xf32>
    %334 = stablehlo.reduce(%333 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %335 = stablehlo.add %332, %334 : tensor<4xf32>
    %336 = stablehlo.reshape %335 : (tensor<4xf32>) -> tensor<4x1xf32>
    %337 = stablehlo.slice %275 [0:4, 4:8] : (tensor<4x8xf32>) -> tensor<4x4xf32>
    %338 = stablehlo.iota dim = 0 : tensor<4xi32>
    %339 = stablehlo.broadcast_in_dim %338, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %340 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %341 = stablehlo.iota dim = 0 : tensor<4xi32>
    %342 = stablehlo.broadcast_in_dim %341, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %343 = stablehlo.constant dense<4> : tensor<i32>
    %344 = stablehlo.broadcast_in_dim %343, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %345 = stablehlo.broadcast_in_dim %343, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %346 = stablehlo.subtract %344, %342 : tensor<4x4xi32>
    %347 = stablehlo.constant dense<0> : tensor<i32>
    %348 = stablehlo.broadcast_in_dim %347, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %349 = stablehlo.broadcast_in_dim %347, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %350 = stablehlo.compare NE, %337, %337, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %351 = stablehlo.select %350, %346, %348 : tensor<4x4xi1>, tensor<4x4xi32>
    %352 = stablehlo.reduce(%351 init: %347) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %353 = stablehlo.compare GT, %352, %349, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %354 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %355 = stablehlo.select %350, %354, %337 : tensor<4x4xi1>, tensor<4x4xf32>
    %356 = stablehlo.reduce(%355 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %357 = stablehlo.broadcast_in_dim %356, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %358 = stablehlo.compare EQ, %355, %357, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %359 = stablehlo.select %358, %346, %348 : tensor<4x4xi1>, tensor<4x4xi32>
    %360 = stablehlo.reduce(%359 init: %347) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %361 = stablehlo.select %353, %352, %360 : tensor<4xi1>, tensor<4xi32>
    %362 = stablehlo.subtract %345, %361 : tensor<4xi32>
    %363 = stablehlo.broadcast_in_dim %362, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %364 = stablehlo.compare EQ, %339, %363, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %365 = stablehlo.select %364, %340, %337 : tensor<4x4xi1>, tensor<4x4xf32>
    %366 = stablehlo.iota dim = 0 : tensor<4xi32>
    %367 = stablehlo.broadcast_in_dim %366, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %368 = stablehlo.constant dense<4> : tensor<i32>
    %369 = stablehlo.broadcast_in_dim %368, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %370 = stablehlo.broadcast_in_dim %368, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %371 = stablehlo.subtract %369, %367 : tensor<4x4xi32>
    %372 = stablehlo.constant dense<0> : tensor<i32>
    %373 = stablehlo.broadcast_in_dim %372, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %374 = stablehlo.broadcast_in_dim %372, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %375 = stablehlo.compare NE, %365, %365, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %376 = stablehlo.select %375, %371, %373 : tensor<4x4xi1>, tensor<4x4xi32>
    %377 = stablehlo.reduce(%376 init: %372) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %378 = stablehlo.compare GT, %377, %374, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %379 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %380 = stablehlo.select %375, %379, %365 : tensor<4x4xi1>, tensor<4x4xf32>
    %381 = stablehlo.reduce(%380 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %382 = stablehlo.broadcast_in_dim %381, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %383 = stablehlo.compare EQ, %380, %382, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %384 = stablehlo.select %383, %371, %373 : tensor<4x4xi1>, tensor<4x4xi32>
    %385 = stablehlo.reduce(%384 init: %372) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %386 = stablehlo.select %378, %377, %385 : tensor<4xi1>, tensor<4xi32>
    %387 = stablehlo.subtract %370, %386 : tensor<4xi32>
    %388 = stablehlo.broadcast_in_dim %387, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %389 = stablehlo.compare EQ, %339, %388, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %390 = stablehlo.select %389, %340, %365 : tensor<4x4xi1>, tensor<4x4xf32>
    %391 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %392 = stablehlo.select %364, %337, %391 : tensor<4x4xi1>, tensor<4x4xf32>
    %393 = stablehlo.reduce(%392 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %394 = stablehlo.select %389, %337, %391 : tensor<4x4xi1>, tensor<4x4xf32>
    %395 = stablehlo.reduce(%394 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %396 = stablehlo.add %393, %395 : tensor<4xf32>
    %397 = stablehlo.reshape %396 : (tensor<4xf32>) -> tensor<4x1xf32>
    %398 = stablehlo.concatenate %336, %397, dim = 1 : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x2xf32>
    %399 = stablehlo.iota dim = 0 : tensor<2xi32>
    %400 = stablehlo.broadcast_in_dim %399, dims = [1] : (tensor<2xi32>) -> tensor<4x2xi32>
    %401 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %402 = stablehlo.iota dim = 0 : tensor<2xi32>
    %403 = stablehlo.broadcast_in_dim %402, dims = [1] : (tensor<2xi32>) -> tensor<4x2xi32>
    %404 = stablehlo.constant dense<2> : tensor<i32>
    %405 = stablehlo.broadcast_in_dim %404, dims = [] : (tensor<i32>) -> tensor<4x2xi32>
    %406 = stablehlo.broadcast_in_dim %404, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %407 = stablehlo.subtract %405, %403 : tensor<4x2xi32>
    %408 = stablehlo.constant dense<0> : tensor<i32>
    %409 = stablehlo.broadcast_in_dim %408, dims = [] : (tensor<i32>) -> tensor<4x2xi32>
    %410 = stablehlo.broadcast_in_dim %408, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %411 = stablehlo.compare NE, %398, %398, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %412 = stablehlo.select %411, %407, %409 : tensor<4x2xi1>, tensor<4x2xi32>
    %413 = stablehlo.reduce(%412 init: %408) applies stablehlo.maximum across dimensions = [1] : (tensor<4x2xi32>, tensor<i32>) -> tensor<4xi32>
    %414 = stablehlo.compare GT, %413, %410, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %415 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %416 = stablehlo.select %411, %415, %398 : tensor<4x2xi1>, tensor<4x2xf32>
    %417 = stablehlo.reduce(%416 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4xf32>
    %418 = stablehlo.broadcast_in_dim %417, dims = [0] : (tensor<4xf32>) -> tensor<4x2xf32>
    %419 = stablehlo.compare EQ, %416, %418, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %420 = stablehlo.select %419, %407, %409 : tensor<4x2xi1>, tensor<4x2xi32>
    %421 = stablehlo.reduce(%420 init: %408) applies stablehlo.maximum across dimensions = [1] : (tensor<4x2xi32>, tensor<i32>) -> tensor<4xi32>
    %422 = stablehlo.select %414, %413, %421 : tensor<4xi1>, tensor<4xi32>
    %423 = stablehlo.subtract %406, %422 : tensor<4xi32>
    %424 = stablehlo.broadcast_in_dim %423, dims = [0] : (tensor<4xi32>) -> tensor<4x2xi32>
    %425 = stablehlo.compare EQ, %400, %424, SIGNED : (tensor<4x2xi32>, tensor<4x2xi32>) -> tensor<4x2xi1>
    %426 = stablehlo.select %425, %401, %398 : tensor<4x2xi1>, tensor<4x2xf32>
    %427 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %428 = stablehlo.slice %425 [0:4, 0:1] : (tensor<4x2xi1>) -> tensor<4x1xi1>
    %429 = stablehlo.reshape %428 : (tensor<4x1xi1>) -> tensor<4xi1>
    %430 = stablehlo.broadcast_in_dim %429, dims = [0] : (tensor<4xi1>) -> tensor<4x4xi1>
    %431 = stablehlo.slice %425 [0:4, 1:2] : (tensor<4x2xi1>) -> tensor<4x1xi1>
    %432 = stablehlo.reshape %431 : (tensor<4x1xi1>) -> tensor<4xi1>
    %433 = stablehlo.broadcast_in_dim %432, dims = [0] : (tensor<4xi1>) -> tensor<4x4xi1>
    %434 = stablehlo.concatenate %430, %433, dim = 1 : (tensor<4x4xi1>, tensor<4x4xi1>) -> tensor<4x8xi1>
    %435 = stablehlo.select %434, %275, %427 : tensor<4x8xi1>, tensor<4x8xf32>
    %436 = stablehlo.iota dim = 0 : tensor<8xi32>
    %437 = stablehlo.broadcast_in_dim %436, dims = [1] : (tensor<8xi32>) -> tensor<4x8xi32>
    %438 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %439 = stablehlo.iota dim = 0 : tensor<8xi32>
    %440 = stablehlo.broadcast_in_dim %439, dims = [1] : (tensor<8xi32>) -> tensor<4x8xi32>
    %441 = stablehlo.constant dense<8> : tensor<i32>
    %442 = stablehlo.broadcast_in_dim %441, dims = [] : (tensor<i32>) -> tensor<4x8xi32>
    %443 = stablehlo.broadcast_in_dim %441, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %444 = stablehlo.subtract %442, %440 : tensor<4x8xi32>
    %445 = stablehlo.constant dense<0> : tensor<i32>
    %446 = stablehlo.broadcast_in_dim %445, dims = [] : (tensor<i32>) -> tensor<4x8xi32>
    %447 = stablehlo.broadcast_in_dim %445, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %448 = stablehlo.compare NE, %435, %435, FLOAT : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    %449 = stablehlo.select %448, %444, %446 : tensor<4x8xi1>, tensor<4x8xi32>
    %450 = stablehlo.reduce(%449 init: %445) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
    %451 = stablehlo.compare GT, %450, %447, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %452 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %453 = stablehlo.select %448, %452, %435 : tensor<4x8xi1>, tensor<4x8xf32>
    %454 = stablehlo.reduce(%453 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %455 = stablehlo.broadcast_in_dim %454, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %456 = stablehlo.compare EQ, %453, %455, FLOAT : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    %457 = stablehlo.select %456, %444, %446 : tensor<4x8xi1>, tensor<4x8xi32>
    %458 = stablehlo.reduce(%457 init: %445) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
    %459 = stablehlo.select %451, %450, %458 : tensor<4xi1>, tensor<4xi32>
    %460 = stablehlo.subtract %443, %459 : tensor<4xi32>
    %461 = stablehlo.broadcast_in_dim %460, dims = [0] : (tensor<4xi32>) -> tensor<4x8xi32>
    %462 = stablehlo.compare EQ, %437, %461, SIGNED : (tensor<4x8xi32>, tensor<4x8xi32>) -> tensor<4x8xi1>
    %463 = stablehlo.select %462, %438, %435 : tensor<4x8xi1>, tensor<4x8xf32>
    %464 = stablehlo.iota dim = 0 : tensor<8xi32>
    %465 = stablehlo.broadcast_in_dim %464, dims = [1] : (tensor<8xi32>) -> tensor<4x8xi32>
    %466 = stablehlo.constant dense<8> : tensor<i32>
    %467 = stablehlo.broadcast_in_dim %466, dims = [] : (tensor<i32>) -> tensor<4x8xi32>
    %468 = stablehlo.broadcast_in_dim %466, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %469 = stablehlo.subtract %467, %465 : tensor<4x8xi32>
    %470 = stablehlo.constant dense<0> : tensor<i32>
    %471 = stablehlo.broadcast_in_dim %470, dims = [] : (tensor<i32>) -> tensor<4x8xi32>
    %472 = stablehlo.broadcast_in_dim %470, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %473 = stablehlo.compare NE, %463, %463, FLOAT : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    %474 = stablehlo.select %473, %469, %471 : tensor<4x8xi1>, tensor<4x8xi32>
    %475 = stablehlo.reduce(%474 init: %470) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
    %476 = stablehlo.compare GT, %475, %472, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %477 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %478 = stablehlo.select %473, %477, %463 : tensor<4x8xi1>, tensor<4x8xf32>
    %479 = stablehlo.reduce(%478 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %480 = stablehlo.broadcast_in_dim %479, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %481 = stablehlo.compare EQ, %478, %480, FLOAT : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    %482 = stablehlo.select %481, %469, %471 : tensor<4x8xi1>, tensor<4x8xi32>
    %483 = stablehlo.reduce(%482 init: %470) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
    %484 = stablehlo.select %476, %475, %483 : tensor<4xi1>, tensor<4xi32>
    %485 = stablehlo.subtract %468, %484 : tensor<4xi32>
    %486 = stablehlo.broadcast_in_dim %485, dims = [0] : (tensor<4xi32>) -> tensor<4x8xi32>
    %487 = stablehlo.compare EQ, %437, %486, SIGNED : (tensor<4x8xi32>, tensor<4x8xi32>) -> tensor<4x8xi1>
    %488 = stablehlo.select %487, %438, %463 : tensor<4x8xi1>, tensor<4x8xf32>
    %489 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %490 = stablehlo.select %462, %273, %489 : tensor<4x8xi1>, tensor<4x8xf32>
    %491 = stablehlo.reduce(%490 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %492 = stablehlo.select %487, %273, %489 : tensor<4x8xi1>, tensor<4x8xf32>
    %493 = stablehlo.reduce(%492 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %494 = stablehlo.add %491, %493 : tensor<4xf32>
    %495 = stablehlo.constant dense<0x1E3CE508> : tensor<f32>
    %496 = stablehlo.broadcast_in_dim %495, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %497 = stablehlo.add %494, %496 : tensor<4xf32>
    %498 = stablehlo.divide %491, %497 : tensor<4xf32>
    %499 = stablehlo.divide %493, %497 : tensor<4xf32>
    %500 = stablehlo.constant dense<0x3FC00000> : tensor<f32>
    %501 = stablehlo.broadcast_in_dim %500, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %502 = stablehlo.multiply %498, %501 : tensor<4xf32>
    %503 = stablehlo.broadcast_in_dim %500, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %504 = stablehlo.multiply %499, %503 : tensor<4xf32>
    %505 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %506 = stablehlo.broadcast_in_dim %502, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %507 = stablehlo.select %462, %506, %505 : tensor<4x8xi1>, tensor<4x8xf32>
    %508 = stablehlo.add %505, %507 : tensor<4x8xf32>
    %509 = stablehlo.broadcast_in_dim %504, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %510 = stablehlo.select %487, %509, %505 : tensor<4x8xi1>, tensor<4x8xf32>
    %511 = stablehlo.add %508, %510 : tensor<4x8xf32>
    %512 = stablehlo.broadcast_in_dim %267, dims = [1, 2] : (tensor<4x8xf32>) -> tensor<8x4x8xf32>
    %513 = stablehlo.dot_general %512, %arg26, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x4x8xf32>, tensor<8x6x8xf32>) -> tensor<8x4x6xf32>
    %514 = stablehlo.dot_general %512, %arg27, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x4x8xf32>, tensor<8x6x8xf32>) -> tensor<8x4x6xf32>
    %515 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8x4x6xf32>
    %516 = stablehlo.negate %513 : tensor<8x4x6xf32>
    %517 = stablehlo.exponential %516 : tensor<8x4x6xf32>
    %518 = stablehlo.add %515, %517 : tensor<8x4x6xf32>
    %519 = stablehlo.divide %515, %518 : tensor<8x4x6xf32>
    %520 = stablehlo.multiply %513, %519 : tensor<8x4x6xf32>
    %521 = stablehlo.multiply %520, %514 : tensor<8x4x6xf32>
    %522 = stablehlo.dot_general %521, %arg28, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x4x6xf32>, tensor<8x8x6xf32>) -> tensor<8x4x8xf32>
    %523 = stablehlo.dot_general %511, %522, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x4x8xf32>) -> tensor<4x8xf32>
    %524 = stablehlo.dot_general %267, %arg29, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<6x8xf32>) -> tensor<4x6xf32>
    %525 = stablehlo.dot_general %267, %arg30, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<6x8xf32>) -> tensor<4x6xf32>
    %526 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %527 = stablehlo.negate %524 : tensor<4x6xf32>
    %528 = stablehlo.exponential %527 : tensor<4x6xf32>
    %529 = stablehlo.add %526, %528 : tensor<4x6xf32>
    %530 = stablehlo.divide %526, %529 : tensor<4x6xf32>
    %531 = stablehlo.multiply %524, %530 : tensor<4x6xf32>
    %532 = stablehlo.multiply %531, %525 : tensor<4x6xf32>
    %533 = stablehlo.dot_general %532, %arg31, contracting_dims = [1] x [1] : (tensor<4x6xf32>, tensor<8x6xf32>) -> tensor<4x8xf32>
    %534 = stablehlo.add %523, %533 : tensor<4x8xf32>
    %535 = stablehlo.add %256, %534 : tensor<4x8xf32>
    %536 = stablehlo.multiply %535, %535 : tensor<4x8xf32>
    %537 = stablehlo.reduce(%536 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %538 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %539 = stablehlo.divide %537, %538 : tensor<4xf32>
    %540 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %541 = stablehlo.add %539, %540 : tensor<4xf32>
    %542 = stablehlo.rsqrt %541 : tensor<4xf32>
    %543 = stablehlo.broadcast_in_dim %542, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %544 = stablehlo.multiply %535, %543 : tensor<4x8xf32>
    %545 = stablehlo.broadcast_in_dim %arg32, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %546 = stablehlo.multiply %544, %545 : tensor<4x8xf32>
    %547 = stablehlo.dot_general %546, %arg36, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %548 = stablehlo.broadcast_in_dim %arg39, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %549 = stablehlo.add %547, %548 : tensor<4x8xf32>
    %550 = stablehlo.reshape %549 : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %551 = stablehlo.dot_general %546, %arg34, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %552 = stablehlo.broadcast_in_dim %arg38, dims = [1] : (tensor<4xf32>) -> tensor<4x4xf32>
    %553 = stablehlo.add %551, %552 : tensor<4x4xf32>
    %554 = stablehlo.reshape %553 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %555 = stablehlo.dot_general %546, %arg37, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x4xf32>
    %556 = stablehlo.broadcast_in_dim %arg40, dims = [1] : (tensor<4xf32>) -> tensor<4x4xf32>
    %557 = stablehlo.add %555, %556 : tensor<4x4xf32>
    %558 = stablehlo.reshape %557 : (tensor<4x4xf32>) -> tensor<4x1x4xf32>
    %559 = stablehlo.slice %550 [0:4, 0:2, 0:2] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %560 = stablehlo.slice %550 [0:4, 0:2, 2:4] : (tensor<4x2x4xf32>) -> tensor<4x2x2xf32>
    %561 = stablehlo.broadcast_in_dim %20, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
    %562 = stablehlo.broadcast_in_dim %21, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x2x2xf32>
    %563 = stablehlo.multiply %559, %561 : tensor<4x2x2xf32>
    %564 = stablehlo.slice %559 [0:4, 0:2, 0:1] : (tensor<4x2x2xf32>) -> tensor<4x2x1xf32>
    %565 = stablehlo.slice %559 [0:4, 0:2, 1:2] : (tensor<4x2x2xf32>) -> tensor<4x2x1xf32>
    %566 = stablehlo.negate %565 : tensor<4x2x1xf32>
    %567 = stablehlo.concatenate %566, %564, dim = 2 : (tensor<4x2x1xf32>, tensor<4x2x1xf32>) -> tensor<4x2x2xf32>
    %568 = stablehlo.multiply %567, %562 : tensor<4x2x2xf32>
    %569 = stablehlo.add %563, %568 : tensor<4x2x2xf32>
    %570 = stablehlo.concatenate %569, %560, dim = 2 : (tensor<4x2x2xf32>, tensor<4x2x2xf32>) -> tensor<4x2x4xf32>
    %571 = stablehlo.slice %554 [0:4, 0:1, 0:2] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %572 = stablehlo.slice %554 [0:4, 0:1, 2:4] : (tensor<4x1x4xf32>) -> tensor<4x1x2xf32>
    %573 = stablehlo.broadcast_in_dim %20, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x1x2xf32>
    %574 = stablehlo.broadcast_in_dim %21, dims = [0, 2] : (tensor<4x2xf32>) -> tensor<4x1x2xf32>
    %575 = stablehlo.multiply %571, %573 : tensor<4x1x2xf32>
    %576 = stablehlo.slice %571 [0:4, 0:1, 0:1] : (tensor<4x1x2xf32>) -> tensor<4x1x1xf32>
    %577 = stablehlo.slice %571 [0:4, 0:1, 1:2] : (tensor<4x1x2xf32>) -> tensor<4x1x1xf32>
    %578 = stablehlo.negate %577 : tensor<4x1x1xf32>
    %579 = stablehlo.concatenate %578, %576, dim = 2 : (tensor<4x1x1xf32>, tensor<4x1x1xf32>) -> tensor<4x1x2xf32>
    %580 = stablehlo.multiply %579, %574 : tensor<4x1x2xf32>
    %581 = stablehlo.add %575, %580 : tensor<4x1x2xf32>
    %582 = stablehlo.concatenate %581, %572, dim = 2 : (tensor<4x1x2xf32>, tensor<4x1x2xf32>) -> tensor<4x1x4xf32>
    %583 = stablehlo.slice %arg50 [0:1] : (tensor<4xi32>) -> tensor<1xi32>
    %584 = stablehlo.reshape %583 : (tensor<1xi32>) -> tensor<i32>
    %585 = stablehlo.slice %582 [0:1, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %586 = stablehlo.reshape %585 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %587 = stablehlo.dynamic_update_slice %229, %586, %13, %12, %584, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %588 = stablehlo.slice %558 [0:1, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %589 = stablehlo.reshape %588 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %590 = stablehlo.dynamic_update_slice %232, %589, %13, %12, %584, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %591 = stablehlo.slice %arg50 [1:2] : (tensor<4xi32>) -> tensor<1xi32>
    %592 = stablehlo.reshape %591 : (tensor<1xi32>) -> tensor<i32>
    %593 = stablehlo.slice %582 [1:2, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %594 = stablehlo.reshape %593 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %595 = stablehlo.dynamic_update_slice %587, %594, %14, %12, %592, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %596 = stablehlo.slice %558 [1:2, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %597 = stablehlo.reshape %596 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %598 = stablehlo.dynamic_update_slice %590, %597, %14, %12, %592, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %599 = stablehlo.slice %arg50 [2:3] : (tensor<4xi32>) -> tensor<1xi32>
    %600 = stablehlo.reshape %599 : (tensor<1xi32>) -> tensor<i32>
    %601 = stablehlo.slice %582 [2:3, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %602 = stablehlo.reshape %601 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %603 = stablehlo.dynamic_update_slice %595, %602, %15, %12, %600, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %604 = stablehlo.slice %558 [2:3, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %605 = stablehlo.reshape %604 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %606 = stablehlo.dynamic_update_slice %598, %605, %15, %12, %600, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %607 = stablehlo.slice %arg50 [3:4] : (tensor<4xi32>) -> tensor<1xi32>
    %608 = stablehlo.reshape %607 : (tensor<1xi32>) -> tensor<i32>
    %609 = stablehlo.slice %582 [3:4, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %610 = stablehlo.reshape %609 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %611 = stablehlo.dynamic_update_slice %603, %610, %16, %12, %608, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %612 = stablehlo.slice %558 [3:4, 0:1, 0:4] : (tensor<4x1x4xf32>) -> tensor<1x1x4xf32>
    %613 = stablehlo.reshape %612 : (tensor<1x1x4xf32>) -> tensor<1x1x1x1x4xf32>
    %614 = stablehlo.dynamic_update_slice %606, %613, %16, %12, %608, %9, %9 : (tensor<4x3x256x1x4xf32>, tensor<1x1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x256x1x4xf32>
    %615 = stablehlo.slice %611 [0:4, 2:3, 0:256, 0:1, 0:4] : (tensor<4x3x256x1x4xf32>) -> tensor<4x1x256x1x4xf32>
    %616 = stablehlo.reshape %615 : (tensor<4x1x256x1x4xf32>) -> tensor<4x256x1x4xf32>
    %617 = stablehlo.slice %614 [0:4, 2:3, 0:256, 0:1, 0:4] : (tensor<4x3x256x1x4xf32>) -> tensor<4x1x256x1x4xf32>
    %618 = stablehlo.reshape %617 : (tensor<4x1x256x1x4xf32>) -> tensor<4x256x1x4xf32>
    %619 = stablehlo.reshape %570 : (tensor<4x2x4xf32>) -> tensor<4x1x2x4xf32>
    %620 = stablehlo.dot_general %619, %616, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [3] : (tensor<4x1x2x4xf32>, tensor<4x256x1x4xf32>) -> tensor<4x1x2x256xf32>
    %621 = stablehlo.reshape %620 : (tensor<4x1x2x256xf32>) -> tensor<4x2x256xf32>
    %622 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<4x2x256xf32>
    %623 = stablehlo.multiply %621, %622 : tensor<4x2x256xf32>
    %624 = stablehlo.broadcast_in_dim %28, dims = [0, 2] : (tensor<4x256xf32>) -> tensor<4x2x256xf32>
    %625 = stablehlo.add %623, %624 : tensor<4x2x256xf32>
    %626 = stablehlo.reduce(%625 init: %4) applies stablehlo.maximum across dimensions = [2] : (tensor<4x2x256xf32>, tensor<f32>) -> tensor<4x2xf32>
    %627 = stablehlo.broadcast_in_dim %626, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x256xf32>
    %628 = stablehlo.subtract %625, %627 : tensor<4x2x256xf32>
    %629 = stablehlo.exponential %628 : tensor<4x2x256xf32>
    %630 = stablehlo.reduce(%629 init: %2) applies stablehlo.add across dimensions = [2] : (tensor<4x2x256xf32>, tensor<f32>) -> tensor<4x2xf32>
    %631 = stablehlo.broadcast_in_dim %630, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x256xf32>
    %632 = stablehlo.divide %629, %631 : tensor<4x2x256xf32>
    %633 = stablehlo.reshape %632 : (tensor<4x2x256xf32>) -> tensor<4x1x2x256xf32>
    %634 = stablehlo.dot_general %633, %618, batching_dims = [0, 1] x [0, 2], contracting_dims = [3] x [1] : (tensor<4x1x2x256xf32>, tensor<4x256x1x4xf32>) -> tensor<4x1x2x4xf32>
    %635 = stablehlo.reshape %634 : (tensor<4x1x2x4xf32>) -> tensor<4x2x4xf32>
    %636 = stablehlo.reshape %635 : (tensor<4x2x4xf32>) -> tensor<4x8xf32>
    %637 = stablehlo.dot_general %636, %arg35, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %638 = stablehlo.add %535, %637 : tensor<4x8xf32>
    %639 = stablehlo.multiply %638, %638 : tensor<4x8xf32>
    %640 = stablehlo.reduce(%639 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %641 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %642 = stablehlo.divide %640, %641 : tensor<4xf32>
    %643 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %644 = stablehlo.add %642, %643 : tensor<4xf32>
    %645 = stablehlo.rsqrt %644 : tensor<4xf32>
    %646 = stablehlo.broadcast_in_dim %645, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %647 = stablehlo.multiply %638, %646 : tensor<4x8xf32>
    %648 = stablehlo.broadcast_in_dim %arg33, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %649 = stablehlo.multiply %647, %648 : tensor<4x8xf32>
    %650 = stablehlo.dot_general %649, %arg41, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<8x8xf32>) -> tensor<4x8xf32>
    %651 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %652 = stablehlo.negate %650 : tensor<4x8xf32>
    %653 = stablehlo.exponential %652 : tensor<4x8xf32>
    %654 = stablehlo.add %651, %653 : tensor<4x8xf32>
    %655 = stablehlo.divide %651, %654 : tensor<4x8xf32>
    %656 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %657 = stablehlo.add %655, %656 : tensor<4x8xf32>
    %658 = stablehlo.slice %657 [0:4, 0:4] : (tensor<4x8xf32>) -> tensor<4x4xf32>
    %659 = stablehlo.iota dim = 0 : tensor<4xi32>
    %660 = stablehlo.broadcast_in_dim %659, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %661 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %662 = stablehlo.iota dim = 0 : tensor<4xi32>
    %663 = stablehlo.broadcast_in_dim %662, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %664 = stablehlo.constant dense<4> : tensor<i32>
    %665 = stablehlo.broadcast_in_dim %664, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %666 = stablehlo.broadcast_in_dim %664, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %667 = stablehlo.subtract %665, %663 : tensor<4x4xi32>
    %668 = stablehlo.constant dense<0> : tensor<i32>
    %669 = stablehlo.broadcast_in_dim %668, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %670 = stablehlo.broadcast_in_dim %668, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %671 = stablehlo.compare NE, %658, %658, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %672 = stablehlo.select %671, %667, %669 : tensor<4x4xi1>, tensor<4x4xi32>
    %673 = stablehlo.reduce(%672 init: %668) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %674 = stablehlo.compare GT, %673, %670, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %675 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %676 = stablehlo.select %671, %675, %658 : tensor<4x4xi1>, tensor<4x4xf32>
    %677 = stablehlo.reduce(%676 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %678 = stablehlo.broadcast_in_dim %677, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %679 = stablehlo.compare EQ, %676, %678, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %680 = stablehlo.select %679, %667, %669 : tensor<4x4xi1>, tensor<4x4xi32>
    %681 = stablehlo.reduce(%680 init: %668) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %682 = stablehlo.select %674, %673, %681 : tensor<4xi1>, tensor<4xi32>
    %683 = stablehlo.subtract %666, %682 : tensor<4xi32>
    %684 = stablehlo.broadcast_in_dim %683, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %685 = stablehlo.compare EQ, %660, %684, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %686 = stablehlo.select %685, %661, %658 : tensor<4x4xi1>, tensor<4x4xf32>
    %687 = stablehlo.iota dim = 0 : tensor<4xi32>
    %688 = stablehlo.broadcast_in_dim %687, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %689 = stablehlo.constant dense<4> : tensor<i32>
    %690 = stablehlo.broadcast_in_dim %689, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %691 = stablehlo.broadcast_in_dim %689, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %692 = stablehlo.subtract %690, %688 : tensor<4x4xi32>
    %693 = stablehlo.constant dense<0> : tensor<i32>
    %694 = stablehlo.broadcast_in_dim %693, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %695 = stablehlo.broadcast_in_dim %693, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %696 = stablehlo.compare NE, %686, %686, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %697 = stablehlo.select %696, %692, %694 : tensor<4x4xi1>, tensor<4x4xi32>
    %698 = stablehlo.reduce(%697 init: %693) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %699 = stablehlo.compare GT, %698, %695, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %700 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %701 = stablehlo.select %696, %700, %686 : tensor<4x4xi1>, tensor<4x4xf32>
    %702 = stablehlo.reduce(%701 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %703 = stablehlo.broadcast_in_dim %702, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %704 = stablehlo.compare EQ, %701, %703, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %705 = stablehlo.select %704, %692, %694 : tensor<4x4xi1>, tensor<4x4xi32>
    %706 = stablehlo.reduce(%705 init: %693) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %707 = stablehlo.select %699, %698, %706 : tensor<4xi1>, tensor<4xi32>
    %708 = stablehlo.subtract %691, %707 : tensor<4xi32>
    %709 = stablehlo.broadcast_in_dim %708, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %710 = stablehlo.compare EQ, %660, %709, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %711 = stablehlo.select %710, %661, %686 : tensor<4x4xi1>, tensor<4x4xf32>
    %712 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %713 = stablehlo.select %685, %658, %712 : tensor<4x4xi1>, tensor<4x4xf32>
    %714 = stablehlo.reduce(%713 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %715 = stablehlo.select %710, %658, %712 : tensor<4x4xi1>, tensor<4x4xf32>
    %716 = stablehlo.reduce(%715 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %717 = stablehlo.add %714, %716 : tensor<4xf32>
    %718 = stablehlo.reshape %717 : (tensor<4xf32>) -> tensor<4x1xf32>
    %719 = stablehlo.slice %657 [0:4, 4:8] : (tensor<4x8xf32>) -> tensor<4x4xf32>
    %720 = stablehlo.iota dim = 0 : tensor<4xi32>
    %721 = stablehlo.broadcast_in_dim %720, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %722 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %723 = stablehlo.iota dim = 0 : tensor<4xi32>
    %724 = stablehlo.broadcast_in_dim %723, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %725 = stablehlo.constant dense<4> : tensor<i32>
    %726 = stablehlo.broadcast_in_dim %725, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %727 = stablehlo.broadcast_in_dim %725, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %728 = stablehlo.subtract %726, %724 : tensor<4x4xi32>
    %729 = stablehlo.constant dense<0> : tensor<i32>
    %730 = stablehlo.broadcast_in_dim %729, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %731 = stablehlo.broadcast_in_dim %729, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %732 = stablehlo.compare NE, %719, %719, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %733 = stablehlo.select %732, %728, %730 : tensor<4x4xi1>, tensor<4x4xi32>
    %734 = stablehlo.reduce(%733 init: %729) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %735 = stablehlo.compare GT, %734, %731, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %736 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %737 = stablehlo.select %732, %736, %719 : tensor<4x4xi1>, tensor<4x4xf32>
    %738 = stablehlo.reduce(%737 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %739 = stablehlo.broadcast_in_dim %738, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %740 = stablehlo.compare EQ, %737, %739, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %741 = stablehlo.select %740, %728, %730 : tensor<4x4xi1>, tensor<4x4xi32>
    %742 = stablehlo.reduce(%741 init: %729) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %743 = stablehlo.select %735, %734, %742 : tensor<4xi1>, tensor<4xi32>
    %744 = stablehlo.subtract %727, %743 : tensor<4xi32>
    %745 = stablehlo.broadcast_in_dim %744, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %746 = stablehlo.compare EQ, %721, %745, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %747 = stablehlo.select %746, %722, %719 : tensor<4x4xi1>, tensor<4x4xf32>
    %748 = stablehlo.iota dim = 0 : tensor<4xi32>
    %749 = stablehlo.broadcast_in_dim %748, dims = [1] : (tensor<4xi32>) -> tensor<4x4xi32>
    %750 = stablehlo.constant dense<4> : tensor<i32>
    %751 = stablehlo.broadcast_in_dim %750, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %752 = stablehlo.broadcast_in_dim %750, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %753 = stablehlo.subtract %751, %749 : tensor<4x4xi32>
    %754 = stablehlo.constant dense<0> : tensor<i32>
    %755 = stablehlo.broadcast_in_dim %754, dims = [] : (tensor<i32>) -> tensor<4x4xi32>
    %756 = stablehlo.broadcast_in_dim %754, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %757 = stablehlo.compare NE, %747, %747, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %758 = stablehlo.select %757, %753, %755 : tensor<4x4xi1>, tensor<4x4xi32>
    %759 = stablehlo.reduce(%758 init: %754) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %760 = stablehlo.compare GT, %759, %756, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %761 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %762 = stablehlo.select %757, %761, %747 : tensor<4x4xi1>, tensor<4x4xf32>
    %763 = stablehlo.reduce(%762 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %764 = stablehlo.broadcast_in_dim %763, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
    %765 = stablehlo.compare EQ, %762, %764, FLOAT : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xi1>
    %766 = stablehlo.select %765, %753, %755 : tensor<4x4xi1>, tensor<4x4xi32>
    %767 = stablehlo.reduce(%766 init: %754) applies stablehlo.maximum across dimensions = [1] : (tensor<4x4xi32>, tensor<i32>) -> tensor<4xi32>
    %768 = stablehlo.select %760, %759, %767 : tensor<4xi1>, tensor<4xi32>
    %769 = stablehlo.subtract %752, %768 : tensor<4xi32>
    %770 = stablehlo.broadcast_in_dim %769, dims = [0] : (tensor<4xi32>) -> tensor<4x4xi32>
    %771 = stablehlo.compare EQ, %721, %770, SIGNED : (tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<4x4xi1>
    %772 = stablehlo.select %771, %722, %747 : tensor<4x4xi1>, tensor<4x4xf32>
    %773 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x4xf32>
    %774 = stablehlo.select %746, %719, %773 : tensor<4x4xi1>, tensor<4x4xf32>
    %775 = stablehlo.reduce(%774 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %776 = stablehlo.select %771, %719, %773 : tensor<4x4xi1>, tensor<4x4xf32>
    %777 = stablehlo.reduce(%776 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
    %778 = stablehlo.add %775, %777 : tensor<4xf32>
    %779 = stablehlo.reshape %778 : (tensor<4xf32>) -> tensor<4x1xf32>
    %780 = stablehlo.concatenate %718, %779, dim = 1 : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x2xf32>
    %781 = stablehlo.iota dim = 0 : tensor<2xi32>
    %782 = stablehlo.broadcast_in_dim %781, dims = [1] : (tensor<2xi32>) -> tensor<4x2xi32>
    %783 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %784 = stablehlo.iota dim = 0 : tensor<2xi32>
    %785 = stablehlo.broadcast_in_dim %784, dims = [1] : (tensor<2xi32>) -> tensor<4x2xi32>
    %786 = stablehlo.constant dense<2> : tensor<i32>
    %787 = stablehlo.broadcast_in_dim %786, dims = [] : (tensor<i32>) -> tensor<4x2xi32>
    %788 = stablehlo.broadcast_in_dim %786, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %789 = stablehlo.subtract %787, %785 : tensor<4x2xi32>
    %790 = stablehlo.constant dense<0> : tensor<i32>
    %791 = stablehlo.broadcast_in_dim %790, dims = [] : (tensor<i32>) -> tensor<4x2xi32>
    %792 = stablehlo.broadcast_in_dim %790, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %793 = stablehlo.compare NE, %780, %780, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %794 = stablehlo.select %793, %789, %791 : tensor<4x2xi1>, tensor<4x2xi32>
    %795 = stablehlo.reduce(%794 init: %790) applies stablehlo.maximum across dimensions = [1] : (tensor<4x2xi32>, tensor<i32>) -> tensor<4xi32>
    %796 = stablehlo.compare GT, %795, %792, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %797 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
    %798 = stablehlo.select %793, %797, %780 : tensor<4x2xi1>, tensor<4x2xf32>
    %799 = stablehlo.reduce(%798 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4xf32>
    %800 = stablehlo.broadcast_in_dim %799, dims = [0] : (tensor<4xf32>) -> tensor<4x2xf32>
    %801 = stablehlo.compare EQ, %798, %800, FLOAT : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xi1>
    %802 = stablehlo.select %801, %789, %791 : tensor<4x2xi1>, tensor<4x2xi32>
    %803 = stablehlo.reduce(%802 init: %790) applies stablehlo.maximum across dimensions = [1] : (tensor<4x2xi32>, tensor<i32>) -> tensor<4xi32>
    %804 = stablehlo.select %796, %795, %803 : tensor<4xi1>, tensor<4xi32>
    %805 = stablehlo.subtract %788, %804 : tensor<4xi32>
    %806 = stablehlo.broadcast_in_dim %805, dims = [0] : (tensor<4xi32>) -> tensor<4x2xi32>
    %807 = stablehlo.compare EQ, %782, %806, SIGNED : (tensor<4x2xi32>, tensor<4x2xi32>) -> tensor<4x2xi1>
    %808 = stablehlo.select %807, %783, %780 : tensor<4x2xi1>, tensor<4x2xf32>
    %809 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %810 = stablehlo.slice %807 [0:4, 0:1] : (tensor<4x2xi1>) -> tensor<4x1xi1>
    %811 = stablehlo.reshape %810 : (tensor<4x1xi1>) -> tensor<4xi1>
    %812 = stablehlo.broadcast_in_dim %811, dims = [0] : (tensor<4xi1>) -> tensor<4x4xi1>
    %813 = stablehlo.slice %807 [0:4, 1:2] : (tensor<4x2xi1>) -> tensor<4x1xi1>
    %814 = stablehlo.reshape %813 : (tensor<4x1xi1>) -> tensor<4xi1>
    %815 = stablehlo.broadcast_in_dim %814, dims = [0] : (tensor<4xi1>) -> tensor<4x4xi1>
    %816 = stablehlo.concatenate %812, %815, dim = 1 : (tensor<4x4xi1>, tensor<4x4xi1>) -> tensor<4x8xi1>
    %817 = stablehlo.select %816, %657, %809 : tensor<4x8xi1>, tensor<4x8xf32>
    %818 = stablehlo.iota dim = 0 : tensor<8xi32>
    %819 = stablehlo.broadcast_in_dim %818, dims = [1] : (tensor<8xi32>) -> tensor<4x8xi32>
    %820 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %821 = stablehlo.iota dim = 0 : tensor<8xi32>
    %822 = stablehlo.broadcast_in_dim %821, dims = [1] : (tensor<8xi32>) -> tensor<4x8xi32>
    %823 = stablehlo.constant dense<8> : tensor<i32>
    %824 = stablehlo.broadcast_in_dim %823, dims = [] : (tensor<i32>) -> tensor<4x8xi32>
    %825 = stablehlo.broadcast_in_dim %823, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %826 = stablehlo.subtract %824, %822 : tensor<4x8xi32>
    %827 = stablehlo.constant dense<0> : tensor<i32>
    %828 = stablehlo.broadcast_in_dim %827, dims = [] : (tensor<i32>) -> tensor<4x8xi32>
    %829 = stablehlo.broadcast_in_dim %827, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %830 = stablehlo.compare NE, %817, %817, FLOAT : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    %831 = stablehlo.select %830, %826, %828 : tensor<4x8xi1>, tensor<4x8xi32>
    %832 = stablehlo.reduce(%831 init: %827) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
    %833 = stablehlo.compare GT, %832, %829, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %834 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %835 = stablehlo.select %830, %834, %817 : tensor<4x8xi1>, tensor<4x8xf32>
    %836 = stablehlo.reduce(%835 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %837 = stablehlo.broadcast_in_dim %836, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %838 = stablehlo.compare EQ, %835, %837, FLOAT : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    %839 = stablehlo.select %838, %826, %828 : tensor<4x8xi1>, tensor<4x8xi32>
    %840 = stablehlo.reduce(%839 init: %827) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
    %841 = stablehlo.select %833, %832, %840 : tensor<4xi1>, tensor<4xi32>
    %842 = stablehlo.subtract %825, %841 : tensor<4xi32>
    %843 = stablehlo.broadcast_in_dim %842, dims = [0] : (tensor<4xi32>) -> tensor<4x8xi32>
    %844 = stablehlo.compare EQ, %819, %843, SIGNED : (tensor<4x8xi32>, tensor<4x8xi32>) -> tensor<4x8xi1>
    %845 = stablehlo.select %844, %820, %817 : tensor<4x8xi1>, tensor<4x8xf32>
    %846 = stablehlo.iota dim = 0 : tensor<8xi32>
    %847 = stablehlo.broadcast_in_dim %846, dims = [1] : (tensor<8xi32>) -> tensor<4x8xi32>
    %848 = stablehlo.constant dense<8> : tensor<i32>
    %849 = stablehlo.broadcast_in_dim %848, dims = [] : (tensor<i32>) -> tensor<4x8xi32>
    %850 = stablehlo.broadcast_in_dim %848, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %851 = stablehlo.subtract %849, %847 : tensor<4x8xi32>
    %852 = stablehlo.constant dense<0> : tensor<i32>
    %853 = stablehlo.broadcast_in_dim %852, dims = [] : (tensor<i32>) -> tensor<4x8xi32>
    %854 = stablehlo.broadcast_in_dim %852, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %855 = stablehlo.compare NE, %845, %845, FLOAT : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    %856 = stablehlo.select %855, %851, %853 : tensor<4x8xi1>, tensor<4x8xi32>
    %857 = stablehlo.reduce(%856 init: %852) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
    %858 = stablehlo.compare GT, %857, %854, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
    %859 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %860 = stablehlo.select %855, %859, %845 : tensor<4x8xi1>, tensor<4x8xf32>
    %861 = stablehlo.reduce(%860 init: %4) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %862 = stablehlo.broadcast_in_dim %861, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %863 = stablehlo.compare EQ, %860, %862, FLOAT : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    %864 = stablehlo.select %863, %851, %853 : tensor<4x8xi1>, tensor<4x8xi32>
    %865 = stablehlo.reduce(%864 init: %852) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xi32>, tensor<i32>) -> tensor<4xi32>
    %866 = stablehlo.select %858, %857, %865 : tensor<4xi1>, tensor<4xi32>
    %867 = stablehlo.subtract %850, %866 : tensor<4xi32>
    %868 = stablehlo.broadcast_in_dim %867, dims = [0] : (tensor<4xi32>) -> tensor<4x8xi32>
    %869 = stablehlo.compare EQ, %819, %868, SIGNED : (tensor<4x8xi32>, tensor<4x8xi32>) -> tensor<4x8xi1>
    %870 = stablehlo.select %869, %820, %845 : tensor<4x8xi1>, tensor<4x8xf32>
    %871 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %872 = stablehlo.select %844, %655, %871 : tensor<4x8xi1>, tensor<4x8xf32>
    %873 = stablehlo.reduce(%872 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %874 = stablehlo.select %869, %655, %871 : tensor<4x8xi1>, tensor<4x8xf32>
    %875 = stablehlo.reduce(%874 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %876 = stablehlo.add %873, %875 : tensor<4xf32>
    %877 = stablehlo.constant dense<0x1E3CE508> : tensor<f32>
    %878 = stablehlo.broadcast_in_dim %877, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %879 = stablehlo.add %876, %878 : tensor<4xf32>
    %880 = stablehlo.divide %873, %879 : tensor<4xf32>
    %881 = stablehlo.divide %875, %879 : tensor<4xf32>
    %882 = stablehlo.constant dense<0x3FC00000> : tensor<f32>
    %883 = stablehlo.broadcast_in_dim %882, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %884 = stablehlo.multiply %880, %883 : tensor<4xf32>
    %885 = stablehlo.broadcast_in_dim %882, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %886 = stablehlo.multiply %881, %885 : tensor<4xf32>
    %887 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4x8xf32>
    %888 = stablehlo.broadcast_in_dim %884, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %889 = stablehlo.select %844, %888, %887 : tensor<4x8xi1>, tensor<4x8xf32>
    %890 = stablehlo.add %887, %889 : tensor<4x8xf32>
    %891 = stablehlo.broadcast_in_dim %886, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %892 = stablehlo.select %869, %891, %887 : tensor<4x8xi1>, tensor<4x8xf32>
    %893 = stablehlo.add %890, %892 : tensor<4x8xf32>
    %894 = stablehlo.broadcast_in_dim %649, dims = [1, 2] : (tensor<4x8xf32>) -> tensor<8x4x8xf32>
    %895 = stablehlo.dot_general %894, %arg43, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x4x8xf32>, tensor<8x6x8xf32>) -> tensor<8x4x6xf32>
    %896 = stablehlo.dot_general %894, %arg44, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x4x8xf32>, tensor<8x6x8xf32>) -> tensor<8x4x6xf32>
    %897 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<8x4x6xf32>
    %898 = stablehlo.negate %895 : tensor<8x4x6xf32>
    %899 = stablehlo.exponential %898 : tensor<8x4x6xf32>
    %900 = stablehlo.add %897, %899 : tensor<8x4x6xf32>
    %901 = stablehlo.divide %897, %900 : tensor<8x4x6xf32>
    %902 = stablehlo.multiply %895, %901 : tensor<8x4x6xf32>
    %903 = stablehlo.multiply %902, %896 : tensor<8x4x6xf32>
    %904 = stablehlo.dot_general %903, %arg45, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x4x6xf32>, tensor<8x8x6xf32>) -> tensor<8x4x8xf32>
    %905 = stablehlo.dot_general %893, %904, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x4x8xf32>) -> tensor<4x8xf32>
    %906 = stablehlo.dot_general %649, %arg46, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<6x8xf32>) -> tensor<4x6xf32>
    %907 = stablehlo.dot_general %649, %arg47, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<6x8xf32>) -> tensor<4x6xf32>
    %908 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<4x6xf32>
    %909 = stablehlo.negate %906 : tensor<4x6xf32>
    %910 = stablehlo.exponential %909 : tensor<4x6xf32>
    %911 = stablehlo.add %908, %910 : tensor<4x6xf32>
    %912 = stablehlo.divide %908, %911 : tensor<4x6xf32>
    %913 = stablehlo.multiply %906, %912 : tensor<4x6xf32>
    %914 = stablehlo.multiply %913, %907 : tensor<4x6xf32>
    %915 = stablehlo.dot_general %914, %arg48, contracting_dims = [1] x [1] : (tensor<4x6xf32>, tensor<8x6xf32>) -> tensor<4x8xf32>
    %916 = stablehlo.add %905, %915 : tensor<4x8xf32>
    %917 = stablehlo.add %638, %916 : tensor<4x8xf32>
    %918 = stablehlo.multiply %917, %917 : tensor<4x8xf32>
    %919 = stablehlo.reduce(%918 init: %2) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %920 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %921 = stablehlo.divide %919, %920 : tensor<4xf32>
    %922 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %923 = stablehlo.add %921, %922 : tensor<4xf32>
    %924 = stablehlo.rsqrt %923 : tensor<4xf32>
    %925 = stablehlo.broadcast_in_dim %924, dims = [0] : (tensor<4xf32>) -> tensor<4x8xf32>
    %926 = stablehlo.multiply %917, %925 : tensor<4x8xf32>
    %927 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<8xf32>) -> tensor<4x8xf32>
    %928 = stablehlo.multiply %926, %927 : tensor<4x8xf32>
    %929 = stablehlo.dot_general %928, %arg2, contracting_dims = [1] x [1] : (tensor<4x8xf32>, tensor<10x8xf32>) -> tensor<4x10xf32>
    return %929, %611, %614 : tensor<4x10xf32>, tensor<4x3x256x1x4xf32>, tensor<4x3x256x1x4xf32>
  }
}
