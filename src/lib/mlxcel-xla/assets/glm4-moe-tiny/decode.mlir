module @decode_step {
  util.global private mutable @kcache : tensor<3x256x1x4xf32>
  util.global private mutable @vcache : tensor<3x256x1x4xf32>
  func.func public @main(%arg0: tensor<10x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<10x8xf32> loc("params['lm_head']"), %arg3: tensor<8x16xf32> loc("params['layers'][0]['down']"), %arg4: tensor<16x8xf32> loc("params['layers'][0]['gate']"), %arg5: tensor<8xf32> loc("params['layers'][0]['in_ln']"), %arg6: tensor<8xf32> loc("params['layers'][0]['post_ln']"), %arg7: tensor<16x8xf32> loc("params['layers'][0]['up']"), %arg8: tensor<4x8xf32> loc("params['layers'][0]['wk']"), %arg9: tensor<8x8xf32> loc("params['layers'][0]['wo']"), %arg10: tensor<8x8xf32> loc("params['layers'][0]['wq']"), %arg11: tensor<4x8xf32> loc("params['layers'][0]['wv']"), %arg12: tensor<4xf32> loc("params['layers'][0]['bk']"), %arg13: tensor<8xf32> loc("params['layers'][0]['bq']"), %arg14: tensor<4xf32> loc("params['layers'][0]['bv']"), %arg15: tensor<8xf32> loc("params['layers'][1]['in_ln']"), %arg16: tensor<8xf32> loc("params['layers'][1]['post_ln']"), %arg17: tensor<4x8xf32> loc("params['layers'][1]['wk']"), %arg18: tensor<8x8xf32> loc("params['layers'][1]['wo']"), %arg19: tensor<8x8xf32> loc("params['layers'][1]['wq']"), %arg20: tensor<4x8xf32> loc("params['layers'][1]['wv']"), %arg21: tensor<4xf32> loc("params['layers'][1]['bk']"), %arg22: tensor<8xf32> loc("params['layers'][1]['bq']"), %arg23: tensor<4xf32> loc("params['layers'][1]['bv']"), %arg24: tensor<8x8xf32> loc("params['layers'][1]['moe_router']"), %arg25: tensor<8xf32> loc("params['layers'][1]['moe_correction_bias']"), %arg26: tensor<8x6x8xf32> loc("params['layers'][1]['moe_gate']"), %arg27: tensor<8x6x8xf32> loc("params['layers'][1]['moe_up']"), %arg28: tensor<8x8x6xf32> loc("params['layers'][1]['moe_down']"), %arg29: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_gate']"), %arg30: tensor<6x8xf32> loc("params['layers'][1]['moe_shared_up']"), %arg31: tensor<8x6xf32> loc("params['layers'][1]['moe_shared_down']"), %arg32: tensor<8xf32> loc("params['layers'][2]['in_ln']"), %arg33: tensor<8xf32> loc("params['layers'][2]['post_ln']"), %arg34: tensor<4x8xf32> loc("params['layers'][2]['wk']"), %arg35: tensor<8x8xf32> loc("params['layers'][2]['wo']"), %arg36: tensor<8x8xf32> loc("params['layers'][2]['wq']"), %arg37: tensor<4x8xf32> loc("params['layers'][2]['wv']"), %arg38: tensor<4xf32> loc("params['layers'][2]['bk']"), %arg39: tensor<8xf32> loc("params['layers'][2]['bq']"), %arg40: tensor<4xf32> loc("params['layers'][2]['bv']"), %arg41: tensor<8x8xf32> loc("params['layers'][2]['moe_router']"), %arg42: tensor<8xf32> loc("params['layers'][2]['moe_correction_bias']"), %arg43: tensor<8x6x8xf32> loc("params['layers'][2]['moe_gate']"), %arg44: tensor<8x6x8xf32> loc("params['layers'][2]['moe_up']"), %arg45: tensor<8x8x6xf32> loc("params['layers'][2]['moe_down']"), %arg46: tensor<6x8xf32> loc("params['layers'][2]['moe_shared_gate']"), %arg47: tensor<6x8xf32> loc("params['layers'][2]['moe_shared_up']"), %arg48: tensor<8x6xf32> loc("params['layers'][2]['moe_shared_down']"), %arg49: i32 loc("token"), %arg50: i32 loc("pos"), %arg51: i32 loc("cache_len")) -> tensor<i32> {
    %0 = tensor.from_elements %arg49 : tensor<i32>
    %1 = tensor.from_elements %arg50 : tensor<i32>
    %2 = tensor.from_elements %arg51 : tensor<i32>
    %3 = util.global.load @kcache : tensor<3x256x1x4xf32>
    %4 = util.global.load @vcache : tensor<3x256x1x4xf32>
    %5 = stablehlo.constant dense<"0x0000803F0000803F40510A3F40510A3F3311D5BE3311D5BE26707DBF26707DBF305527BF305527BF2C3C913E2C3C913EB8CD753FB8CD753FBDFF403FBDFF403FF6FD14BEF6FD14BED53F69BFD53F69BF64CD56BF64CD56BF7205913B7205913BD006583FD006583F6F4E683F6F4E683FD7040C3ED7040C3EE87A42BFE87A42BF2C2975BF2C2975BF36E28CBE36E28CBE840A293F840A293FBF1B7D3FBF1B7D3F22F0D03E22F0D03EFC370CBFFC370CBF6FFD7FBF6FFD7FBFBF6708BFBF6708BFFE2DD93EFE2DD93E78BF7D3F78BF7D3F819C253F819C253F389395BE389395BE576D76BF576D76BFB3803FBFB3803FBF18F41D3E18F41D3E8E2C6A3F8E2C6A3FAA8F553FAA8F553FB78659BCB78659BCE73B59BFE73B59BF5F5867BF5F5867BFEA0803BEEA0803BE2DF2433F2DF2433FB57F743FB57F743F6C85883E6C85883E74BC2ABF74BC2ABF44C27CBF44C27CBFE0CACCBEE0CACCBEE81B0E3FE81B0E3FBBF57F3FBBF57F3F807B063F807B063F6D46DDBE6D46DDBEB3097EBFB3097EBF80E023BF80E023BF44E7993E44E7993E0308773F0308773FD1FD3D3FD1FD3D3F0EE726BE0EE726BE95146BBF95146BBFA64D54BFA64D54BF2C43B53C2C43B53CA26C5A3FA26C5A3FAC5D663FAC5D663FB714F43DB714F43D836545BF836545BF56D173BF56D173BFE62584BEE62584BEF76A2C3FF76A2C3FB8637C3FB8637C3F83A1C83E83A1C83EFAFC0FBFFAFC0FBFE5E87FBFE5E87FBF908C04BF908C04BF6D5AE13E6D5AE13ED54E7E3FD54E7E3F3521223F3521223F3A389EBE3A389EBEBC9D77BFBC9D77BF20773CBF20773CBFACD62F3EACD62F3EE4F76B3FE4F76B3F6107533F6107533F5ABFFDBC5ABFFDBCFC985BBFFC985BBF5A5E65BF5A5E65BFB512E2BDB512E2BDE4D4463FE4D4463F141E733F141E733F72877F3E72877F3E05162EBF05162EBF1C007CBF1C007CBF1F74C4BE1F74C4BE28DB113F28DB113FEDD67F3FEDD67F3FF69A023FF69A023FE869E5BEE869E5BEDE8E7EBFDE8E7EBFAA5E20BFAA5E20BF0486A23E0486A23E7D2E783F7D2E783FA8EC3A3FA8EC3A3FC2C238BEC2C238BE78D66CBF78D66CBFE0BC51BFE0BC51BF381B233D381B233DEEC05C3FEEC05C3F6E5A643F6E5A643F2A0CD03D2A0CD03D494048BF494048BFF16572BFF16572BFF8BD76BEF8BD76BE95BD2F3F95BD2F3F71977B3F71977B3FCB42C03ECB42C03E6AB613BF6AB613BFD4BF7FBFD4BF7FBFBFA600BFBFA600BFC874E93EC874E93ECBC97E3FCBC97E3FE7981E3FE7981E3F8BD0A6BE8BD0A6BE44BA78BF44BA78BF6F5E39BF6F5E39BF25AB413E25AB413E4CB06D3F4CB06D3F2A6E503F2A6E503F7E5347BD7E5347BD73E45DBF73E45DBFEE5163BFEE5163BF7301BEBD7301BEBDA9A7493FA9A7493FF2A8713FF2A8713F8BEF6D3E8BEF6D3E9F6131BF9F6131BFBB297BBFBB297BBF9C0DBCBE9C0DBCBEB68E153FB68E153F99A37F3F99A37F3FE45FFD3EE45FFD3EFA7AEDBEFA7AEDBE9DFF7EBF9DFF7EBFF6CF1CBFF6CF1CBFBA17AB3EBA17AB3E0E41793F0E41793F7FCC373F7FCC373FA48F4ABEA48F4ABE5B856EBF5B856EBF461B4FBF461B4FBFC5876B3DC5876B3D84035F3F84035F3FDF44623FDF44623FEDF2AB3DEDF2AB3DFD0A4BBFFD0A4BBF1AE770BF1AE770BF591C65BE591C65BE1A02333F1A02333FFCB67A3FFCB67A3FA7D4B73EA7D4B73E016417BF016417BF3E827FBF3E827FBF366DF9BE366DF9BE697CF13E697CF13E51307F3F51307F3FE0031B3FE0031B3F7A5BAFBE7A5BAFBED8C279BFD8C279BFDF3636BFDF3636BF1470533E1470533EA2556F3FA2556F3F3BC44D3F3BC44D3FA9DB87BDA9DB87BD1C1E60BF1C1E60BF463361BF463361BFF3E099BDF3E099BD3F6A4C3F3F6A4C3F6D20703F6D20703F8E445C3E8E445C3EFE9E34BFFE9E34BF353F7ABF353F7ABF0298B3BE0298B3BE4336193F4336193FC35B7F3FC35B7F3F8875F53E8875F53EFF78F5BEFF78F5BEE75B7FBFE75B7FBFAE3419BFAE3419BFB69BB33EB69BB33E9F3F7A3F9F3F7A3F979D343F979D343F464C5CBE464C5CBE1C2170BF1C2170BF0F694CBF0F694CBFB6F0993DB6F0993D3634613F3634613F281D603F281D603FE4CB873DE4CB873D67C54DBF67C54DBFEF546FBFEF546FBF586853BE586853BE4238363F4238363F69C2793F69C2793FC357AF3EC357AF3E72051BBF72051BBF29307FBF29307FBFED78F1BEED78F1BEAA70F93EAA70F93E5D827F3F5D827F3F6962173F6962173F57D8B7BE57D8B7BE62B77ABF62B77ABFB00033BFB00033BF0D24653E0D24653EC5E7703FC5E7703FC9094B3FC9094B3FAC02ACBDAC02ACBDCB4562BFCB4562BF8C025FBF8C025FBF36686BBD36686BBD6F1C4F3F6F1C4F3FA4846E3FA4846E3FE5874A3EE5874A3EDFCD37BFDFCD37BF9A4079BF9A4079BF0014ABBE0014ABBE86D11C3F86D11C3F70FF7E3F70FF7E3F7A77ED3E7A77ED3E5363FDBE5363FDBEB4A37FBFB4A37FBF1B8D15BF1B8D15BF4911BC3E4911BC3E1D2A7B3F1D2A7B3F3260313F3260313F3BF76DBE3BF76DBE99A971BF99A971BF71A649BF71A649BF3011BE3D3011BE3DD752633FD752633F76E35D3F76E35D3FEC33473DEC33473D506F50BF506F50BF90AF6DBF90AF6DBF62A341BE62A341BECC5F393FCC5F393FCCB9783FCCB9783FCFCCA63ECFCCA63E749A1EBF749A1EBF9AC97EBF9AC97EBF4471E9BE4471E9BE74A8003F74A8003FEABF7F3FEABF7F3FCDB4133FCDB4133F7546C0BE7546C0BECF977BBFCF977BBF25BC2FBF25BC2FBFA3C5763EA3C5763E9466723F9466723F0E3F483F0E3F483FE31BD0BDE31BD0BD535B64BF535B64BFEEBF5CBFEEBF5CBF"> : tensor<256x2xf32>
    %6 = stablehlo.constant dense<"0x0000000000000000A46A573FA46A573FB7C7683FB7C7683FC381103EC381103ECFBD41BFCFBD41BF107C75BF107C75BF8C0F8FBE8C0F8FBE4630283F4630283F95467D3F95467D3F3201D33E3201D33EF8440BBFF8440BBF5CFF7FBF5CFF7FBFD85C09BFD85C09BF2220D73E2220D73E72987D3F72987D3F4479263F4479263F106893BE106893BE251E76BF251E76BFB34040BFB34040BF6979193E6979193EC8B6693FC8B6693F102F563F102F563F150511BC150511BCE7A158BFE7A158BFFCD367BFFCD367BF388707BE388707BE0837433F0837433F0ED5743F0ED5743F2AB48A3E2AB48A3EE9E329BFE9E329BFA4EF7CBFA4EF7CBF06DECEBE06DECEBE4D2A0D3F4D2A0D3F39FA7F3F39FA7F3FF771073FF771073FC23ADBBEC23ADBBE38E57DBF38E57DBFEABE24BFEABE24BF9FBD973E9FBD973E4BBB763F4BBB763FBCBF3E3FBCBF3E3FFB6D22BEFB6D22BE28A16ABF28A16ABF31EF54BF31EF54BFA103913CA103913CD0D4593FD0D4593F9ADB663F9ADB663FE813FD3DE813FD3D56AC44BF56AC44BF222974BF222974BFFF5586BEFF5586BE24942B3F24942B3FA0937C3FA0937C3FB4B6CA3EB4B6CA3ECD0C0FBFCD0C0FBFF4EF7FBFF4EF7FBF5E8405BF5E8405BFFD50DF3EFD50DF3EE72C7E3FE72C7E3F4301233F4301233F23109CBE23109CBE7F5377BF7F5377BFF23A3DBFF23A3DBF4B5F2B3E4B5F2B3ED4866B3FD4866B3F0BAB533F0BAB533FCE81D9BCCE81D9BC5B035BBF5B035BBF97DE65BF97DE65BF4D14EBBD4D14EBBDB31D463FB31D463F5178733F5178733F23F5813E23F5813EED402DBFED402DBF8C327CBF8C327CBF518BC6BE518BC6BE6EEC103F6EEC103F8EE07F3F8EE07F3F1894033F1894033FBC62E3BEBC62E3BE7D6F7EBF7D6F7EBF574021BF574021BF865FA03E865FA03EBCE6773FBCE6773F5CB23B3F5CB23B3F2B4D34BE2B4D34BEC6676CBFC6676CBFA76252BFA76252BFD0FD103DD0FD103D822D5C3F822D5C3FF7DC643FF7DC643FFB0FD93DFB0FD93D178B47BF178B47BF9EC272BF9EC272BF56237BBE56237BBE3DEA2E3F3DEA2E3F68CC7B3F68CC7B3FF25BC23EF25BC23E28C912BF28C912BF05CC7FBF05CC7FBF2EA101BF2EA101BFED6FE73EED6FE73EF8AC7E3FF8AC7E3F2F7C1F3F2F7C1F3FB1ABA4BEB1ABA4BE007578BF007578BF03263ABF03263ABF6D373D3E6D373D3EFA436D3FFA436D3F0B16513F0B16513FCF3735BDCF3735BD3E535DBF3E535DBFC0D663BFC0D663BF4F07C7BD4F07C7BD7AF4483F7AF4483F0D08723F0D08723F5D57723E5D57723E0B9030BF0B9030BF38617BBF38617BBFAE28BEBEAE28BEBEEFA2143FEFA2143F5BB27F3F5BB27F3F5557FF3E5557FF3E7878EBBE7878EBBE58E57EBF58E57EBFD4B41DBFD4B41DBF8FF4A83E8FF4A83E49FE783F49FE783FED95383FED95383FE41D46BEE41D46BE6C1B6EBF6C1B6EBF3DC54FBF3DC54FBF2D6E593D2D6E593D8A745E3F8A745E3FF8CB623FF8CB623FA4FAB43DA4FAB43DD5594ABFD5594ABFA14871BFA14871BF888669BE888669BE4F32323F4F32323FFCF07A3FFCF07A3F99F1B93E99F1B93EBC7916BFBC7916BF90937FBF90937FBF2F67FBBE2F67FBBE4B7CEF3E4B7CEF3E9B187F3F9B187F3F4FEA1B3F4FEA1B3F093AADBE093AADBE938279BF938279BF240237BF240237BF61004F3E61004F3E18EE6E3F18EE6E3F45704E3F45704E3F2EA07DBD2EA07DBD60915FBF60915FBFA3BC61BFA3BC61BF59EAA2BD59EAA2BD21BB4B3F21BB4B3F5D84703F5D84703F04B1603E04B1603EFFD033BFFFD033BFB97B7ABFB97B7ABFC9B6B5BEC9B6B5BE844D183F844D183FA46F7F3FA46F7F3FFE71F73EFE71F73E507BF3BE507BF3BEC0467FBFC0467FBFAA1C1ABFAA1C1ABF0A7CB13E0A7CB13EDC017A3FDC017A3FAF6A353FAF6A353FB7DE57BEB7DE57BEF9BB6FBFF9BB6FBF28174DBF28174DBF8CE6903D8CE6903DB9A9603FB9A9603FC7A8603FC7A8603FC9D6903DC9D6903D57184DBF57184DBF47BB6FBF47BB6FBFFED657BEFED657BE146C353F146C353F6F017A3F6F017A3F5578B13E5578B13E3E1E1ABF3E1E1ABF9A467FBF9A467FBFD777F3BED777F3BE7375F73E7375F73EC66F7F3FC66F7F3FED4B183FED4B183F7BBAB5BE7BBAB5BE217C7ABF217C7ABF97CF33BF97CF33BFB9B8603EB9B8603E0B85703F0B85703FEFB94B3FEFB94B3F1AFAA2BD1AFAA2BD92BD61BF92BD61BF69905FBF69905FBFA2807DBDA2807DBD70714E3F70714E3F62ED6E3F62ED6E3FA4F84E3EA4F84E3E860337BF860337BF228279BF228279BF5136ADBE5136ADBEE0EB1B3FE0EB1B3F70187F3F70187F3FCD78EF3ECD78EF3EA06AFBBEA06AFBBEAD937FBFAD937FBF237816BF237816BF47F5B93E47F5B93E61F17A3F61F17A3FE430323FE430323F3A8E69BE3A8E69BE4A4971BF4A4971BF9F584ABF9F584ABF620AB53D620AB53DE3CC623FE3CC623F90735E3F90735E3F9D4E593D9D4E593D65C64FBF65C64FBFB31A6EBFB31A6EBF231646BE231646BE4C97383F4C97383FD3FD783FD3FD783FD4F0A83ED4F0A83E62B61DBF62B61DBF29E57EBF29E57EBFF674EBBEF674EBBEC15AFF3EC15AFF3E73B27F3F73B27F3F53A1143F53A1143F592CBEBE592CBEBE97617BBF97617BBF9D8E30BF9D8E30BF0B5F723E0B5F723EB208723FB208723F40F3483F40F3483F0917C7BD0917C7BDA7D763BFA7D763BF40525DBF40525DBF3C1835BD3C1835BD2F17513F2F17513F3C436D3F3C436D3FA92F3D3EA92F3D3E5E273ABF5E273ABF867478BF867478BFF3A7A4BEF3A7A4BEBA7D1F3FBA7D1F3FC5AC7E3FC5AC7E3F666CE73E666CE73EE2A201BFE2A201BF"> : tensor<256x2xf32>
    %7 = stablehlo.constant dense<0x00000000> : tensor<f32>
    %8 = stablehlo.constant dense<0x3F800000> : tensor<f32>
    %9 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %10 = stablehlo.constant dense<0xF149F2CA> : tensor<f32>
    %11 = stablehlo.constant dense<0x3727C5AC> : tensor<f32>
    %12 = stablehlo.constant dense<0x41000000> : tensor<f32>
    %13 = stablehlo.constant dense<0x3F000000> : tensor<f32>
    %14 = stablehlo.constant dense<0> : tensor<i32>
    %15 = stablehlo.constant dense<0> : tensor<i32>
    %16 = stablehlo.constant dense<1> : tensor<i32>
    %17 = stablehlo.constant dense<2> : tensor<i32>
    %18 = stablehlo.dynamic_slice %arg0, %0, %14, sizes = [1, 8] : (tensor<10x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %19 = stablehlo.reshape %18 : (tensor<1x8xf32>) -> tensor<8xf32>
    %20 = stablehlo.dynamic_slice %5, %1, %14, sizes = [1, 2] : (tensor<256x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
    %21 = stablehlo.reshape %20 : (tensor<1x2xf32>) -> tensor<2xf32>
    %22 = stablehlo.dynamic_slice %6, %1, %14, sizes = [1, 2] : (tensor<256x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
    %23 = stablehlo.reshape %22 : (tensor<1x2xf32>) -> tensor<2xf32>
    %24 = stablehlo.iota dim = 0 : tensor<256xi32>
    %25 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %26 = stablehlo.compare LE, %24, %25, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %27 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %28 = stablehlo.broadcast_in_dim %10, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %29 = stablehlo.select %26, %27, %28 : tensor<256xi1>, tensor<256xf32>
    %30 = stablehlo.multiply %19, %19 : tensor<8xf32>
    %31 = stablehlo.reduce(%30 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %32 = stablehlo.divide %31, %12 : tensor<f32>
    %33 = stablehlo.add %32, %11 : tensor<f32>
    %34 = stablehlo.rsqrt %33 : tensor<f32>
    %35 = stablehlo.broadcast_in_dim %34, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %36 = stablehlo.multiply %19, %35 : tensor<8xf32>
    %37 = stablehlo.multiply %36, %arg5 : tensor<8xf32>
    %38 = stablehlo.dot_general %37, %arg10, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %39 = stablehlo.add %38, %arg13 : tensor<8xf32>
    %40 = stablehlo.reshape %39 : (tensor<8xf32>) -> tensor<2x4xf32>
    %41 = stablehlo.dot_general %37, %arg8, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %42 = stablehlo.add %41, %arg12 : tensor<4xf32>
    %43 = stablehlo.reshape %42 : (tensor<4xf32>) -> tensor<1x4xf32>
    %44 = stablehlo.dot_general %37, %arg11, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %45 = stablehlo.add %44, %arg14 : tensor<4xf32>
    %46 = stablehlo.reshape %45 : (tensor<4xf32>) -> tensor<1x4xf32>
    %47 = stablehlo.slice %40 [0:2, 0:2] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %48 = stablehlo.slice %40 [0:2, 2:4] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %49 = stablehlo.broadcast_in_dim %21, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %50 = stablehlo.broadcast_in_dim %23, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %51 = stablehlo.multiply %47, %49 : tensor<2x2xf32>
    %52 = stablehlo.slice %47 [0:2, 0:1] : (tensor<2x2xf32>) -> tensor<2x1xf32>
    %53 = stablehlo.slice %47 [0:2, 1:2] : (tensor<2x2xf32>) -> tensor<2x1xf32>
    %54 = stablehlo.negate %53 : tensor<2x1xf32>
    %55 = stablehlo.concatenate %54, %52, dim = 1 : (tensor<2x1xf32>, tensor<2x1xf32>) -> tensor<2x2xf32>
    %56 = stablehlo.multiply %55, %50 : tensor<2x2xf32>
    %57 = stablehlo.add %51, %56 : tensor<2x2xf32>
    %58 = stablehlo.concatenate %57, %48, dim = 1 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    %59 = stablehlo.slice %43 [0:1, 0:2] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %60 = stablehlo.slice %43 [0:1, 2:4] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %61 = stablehlo.broadcast_in_dim %21, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %62 = stablehlo.broadcast_in_dim %23, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %63 = stablehlo.multiply %59, %61 : tensor<1x2xf32>
    %64 = stablehlo.slice %59 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %65 = stablehlo.slice %59 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %66 = stablehlo.negate %65 : tensor<1x1xf32>
    %67 = stablehlo.concatenate %66, %64, dim = 1 : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x2xf32>
    %68 = stablehlo.multiply %67, %62 : tensor<1x2xf32>
    %69 = stablehlo.add %63, %68 : tensor<1x2xf32>
    %70 = stablehlo.concatenate %69, %60, dim = 1 : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x4xf32>
    %71 = stablehlo.reshape %70 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %72 = stablehlo.dynamic_update_slice %3, %71, %15, %2, %14, %14 : (tensor<3x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %73 = stablehlo.reshape %46 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %74 = stablehlo.dynamic_update_slice %4, %73, %15, %2, %14, %14 : (tensor<3x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %75 = stablehlo.slice %72 [0:1, 0:256, 0:1, 0:4] : (tensor<3x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %76 = stablehlo.reshape %75 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %77 = stablehlo.slice %74 [0:1, 0:256, 0:1, 0:4] : (tensor<3x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %78 = stablehlo.reshape %77 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %79 = stablehlo.reshape %58 : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %80 = stablehlo.dot_general %79, %76, batching_dims = [0] x [1], contracting_dims = [2] x [2] : (tensor<1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x2x256xf32>
    %81 = stablehlo.reshape %80 : (tensor<1x2x256xf32>) -> tensor<2x256xf32>
    %82 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<2x256xf32>
    %83 = stablehlo.multiply %81, %82 : tensor<2x256xf32>
    %84 = stablehlo.broadcast_in_dim %29, dims = [1] : (tensor<256xf32>) -> tensor<2x256xf32>
    %85 = stablehlo.add %83, %84 : tensor<2x256xf32>
    %86 = stablehlo.reduce(%85 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %87 = stablehlo.broadcast_in_dim %86, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %88 = stablehlo.subtract %85, %87 : tensor<2x256xf32>
    %89 = stablehlo.exponential %88 : tensor<2x256xf32>
    %90 = stablehlo.reduce(%89 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %91 = stablehlo.broadcast_in_dim %90, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %92 = stablehlo.divide %89, %91 : tensor<2x256xf32>
    %93 = stablehlo.reshape %92 : (tensor<2x256xf32>) -> tensor<1x2x256xf32>
    %94 = stablehlo.dot_general %93, %78, batching_dims = [0] x [1], contracting_dims = [2] x [0] : (tensor<1x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x2x4xf32>
    %95 = stablehlo.reshape %94 : (tensor<1x2x4xf32>) -> tensor<2x4xf32>
    %96 = stablehlo.reshape %95 : (tensor<2x4xf32>) -> tensor<8xf32>
    %97 = stablehlo.dot_general %96, %arg9, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %98 = stablehlo.add %19, %97 : tensor<8xf32>
    %99 = stablehlo.multiply %98, %98 : tensor<8xf32>
    %100 = stablehlo.reduce(%99 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %101 = stablehlo.divide %100, %12 : tensor<f32>
    %102 = stablehlo.add %101, %11 : tensor<f32>
    %103 = stablehlo.rsqrt %102 : tensor<f32>
    %104 = stablehlo.broadcast_in_dim %103, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %105 = stablehlo.multiply %98, %104 : tensor<8xf32>
    %106 = stablehlo.multiply %105, %arg6 : tensor<8xf32>
    %107 = stablehlo.dot_general %106, %arg4, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<16x8xf32>) -> tensor<16xf32>
    %108 = stablehlo.dot_general %106, %arg7, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<16x8xf32>) -> tensor<16xf32>
    %109 = stablehlo.negate %107 : tensor<16xf32>
    %110 = stablehlo.exponential %109 : tensor<16xf32>
    %111 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<16xf32>
    %112 = stablehlo.add %111, %110 : tensor<16xf32>
    %113 = stablehlo.divide %111, %112 : tensor<16xf32>
    %114 = stablehlo.multiply %107, %113 : tensor<16xf32>
    %115 = stablehlo.multiply %114, %108 : tensor<16xf32>
    %116 = stablehlo.dot_general %115, %arg3, contracting_dims = [0] x [1] : (tensor<16xf32>, tensor<8x16xf32>) -> tensor<8xf32>
    %117 = stablehlo.add %98, %116 : tensor<8xf32>
    %118 = stablehlo.multiply %117, %117 : tensor<8xf32>
    %119 = stablehlo.reduce(%118 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %120 = stablehlo.divide %119, %12 : tensor<f32>
    %121 = stablehlo.add %120, %11 : tensor<f32>
    %122 = stablehlo.rsqrt %121 : tensor<f32>
    %123 = stablehlo.broadcast_in_dim %122, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %124 = stablehlo.multiply %117, %123 : tensor<8xf32>
    %125 = stablehlo.multiply %124, %arg15 : tensor<8xf32>
    %126 = stablehlo.dot_general %125, %arg19, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %127 = stablehlo.add %126, %arg22 : tensor<8xf32>
    %128 = stablehlo.reshape %127 : (tensor<8xf32>) -> tensor<2x4xf32>
    %129 = stablehlo.dot_general %125, %arg17, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %130 = stablehlo.add %129, %arg21 : tensor<4xf32>
    %131 = stablehlo.reshape %130 : (tensor<4xf32>) -> tensor<1x4xf32>
    %132 = stablehlo.dot_general %125, %arg20, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %133 = stablehlo.add %132, %arg23 : tensor<4xf32>
    %134 = stablehlo.reshape %133 : (tensor<4xf32>) -> tensor<1x4xf32>
    %135 = stablehlo.slice %128 [0:2, 0:2] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %136 = stablehlo.slice %128 [0:2, 2:4] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %137 = stablehlo.broadcast_in_dim %21, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %138 = stablehlo.broadcast_in_dim %23, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %139 = stablehlo.multiply %135, %137 : tensor<2x2xf32>
    %140 = stablehlo.slice %135 [0:2, 0:1] : (tensor<2x2xf32>) -> tensor<2x1xf32>
    %141 = stablehlo.slice %135 [0:2, 1:2] : (tensor<2x2xf32>) -> tensor<2x1xf32>
    %142 = stablehlo.negate %141 : tensor<2x1xf32>
    %143 = stablehlo.concatenate %142, %140, dim = 1 : (tensor<2x1xf32>, tensor<2x1xf32>) -> tensor<2x2xf32>
    %144 = stablehlo.multiply %143, %138 : tensor<2x2xf32>
    %145 = stablehlo.add %139, %144 : tensor<2x2xf32>
    %146 = stablehlo.concatenate %145, %136, dim = 1 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    %147 = stablehlo.slice %131 [0:1, 0:2] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %148 = stablehlo.slice %131 [0:1, 2:4] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %149 = stablehlo.broadcast_in_dim %21, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %150 = stablehlo.broadcast_in_dim %23, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %151 = stablehlo.multiply %147, %149 : tensor<1x2xf32>
    %152 = stablehlo.slice %147 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %153 = stablehlo.slice %147 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %154 = stablehlo.negate %153 : tensor<1x1xf32>
    %155 = stablehlo.concatenate %154, %152, dim = 1 : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x2xf32>
    %156 = stablehlo.multiply %155, %150 : tensor<1x2xf32>
    %157 = stablehlo.add %151, %156 : tensor<1x2xf32>
    %158 = stablehlo.concatenate %157, %148, dim = 1 : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x4xf32>
    %159 = stablehlo.reshape %158 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %160 = stablehlo.dynamic_update_slice %72, %159, %16, %2, %14, %14 : (tensor<3x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %161 = stablehlo.reshape %134 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %162 = stablehlo.dynamic_update_slice %74, %161, %16, %2, %14, %14 : (tensor<3x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %163 = stablehlo.slice %160 [1:2, 0:256, 0:1, 0:4] : (tensor<3x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %164 = stablehlo.reshape %163 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %165 = stablehlo.slice %162 [1:2, 0:256, 0:1, 0:4] : (tensor<3x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %166 = stablehlo.reshape %165 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %167 = stablehlo.reshape %146 : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %168 = stablehlo.dot_general %167, %164, batching_dims = [0] x [1], contracting_dims = [2] x [2] : (tensor<1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x2x256xf32>
    %169 = stablehlo.reshape %168 : (tensor<1x2x256xf32>) -> tensor<2x256xf32>
    %170 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<2x256xf32>
    %171 = stablehlo.multiply %169, %170 : tensor<2x256xf32>
    %172 = stablehlo.broadcast_in_dim %29, dims = [1] : (tensor<256xf32>) -> tensor<2x256xf32>
    %173 = stablehlo.add %171, %172 : tensor<2x256xf32>
    %174 = stablehlo.reduce(%173 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %175 = stablehlo.broadcast_in_dim %174, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %176 = stablehlo.subtract %173, %175 : tensor<2x256xf32>
    %177 = stablehlo.exponential %176 : tensor<2x256xf32>
    %178 = stablehlo.reduce(%177 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %179 = stablehlo.broadcast_in_dim %178, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %180 = stablehlo.divide %177, %179 : tensor<2x256xf32>
    %181 = stablehlo.reshape %180 : (tensor<2x256xf32>) -> tensor<1x2x256xf32>
    %182 = stablehlo.dot_general %181, %166, batching_dims = [0] x [1], contracting_dims = [2] x [0] : (tensor<1x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x2x4xf32>
    %183 = stablehlo.reshape %182 : (tensor<1x2x4xf32>) -> tensor<2x4xf32>
    %184 = stablehlo.reshape %183 : (tensor<2x4xf32>) -> tensor<8xf32>
    %185 = stablehlo.dot_general %184, %arg18, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %186 = stablehlo.add %117, %185 : tensor<8xf32>
    %187 = stablehlo.multiply %186, %186 : tensor<8xf32>
    %188 = stablehlo.reduce(%187 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %189 = stablehlo.divide %188, %12 : tensor<f32>
    %190 = stablehlo.add %189, %11 : tensor<f32>
    %191 = stablehlo.rsqrt %190 : tensor<f32>
    %192 = stablehlo.broadcast_in_dim %191, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %193 = stablehlo.multiply %186, %192 : tensor<8xf32>
    %194 = stablehlo.multiply %193, %arg16 : tensor<8xf32>
    %195 = stablehlo.reshape %194 : (tensor<8xf32>) -> tensor<1x8xf32>
    %196 = stablehlo.dot_general %195, %arg24, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %197 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %198 = stablehlo.negate %196 : tensor<1x8xf32>
    %199 = stablehlo.exponential %198 : tensor<1x8xf32>
    %200 = stablehlo.add %197, %199 : tensor<1x8xf32>
    %201 = stablehlo.divide %197, %200 : tensor<1x8xf32>
    %202 = stablehlo.broadcast_in_dim %arg25, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %203 = stablehlo.add %201, %202 : tensor<1x8xf32>
    %204 = stablehlo.slice %203 [0:1, 0:4] : (tensor<1x8xf32>) -> tensor<1x4xf32>
    %205 = stablehlo.iota dim = 0 : tensor<4xi32>
    %206 = stablehlo.broadcast_in_dim %205, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %207 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %208 = stablehlo.iota dim = 0 : tensor<4xi32>
    %209 = stablehlo.broadcast_in_dim %208, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %210 = stablehlo.constant dense<4> : tensor<i32>
    %211 = stablehlo.broadcast_in_dim %210, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %212 = stablehlo.broadcast_in_dim %210, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %213 = stablehlo.subtract %211, %209 : tensor<1x4xi32>
    %214 = stablehlo.constant dense<0> : tensor<i32>
    %215 = stablehlo.broadcast_in_dim %214, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %216 = stablehlo.broadcast_in_dim %214, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %217 = stablehlo.compare NE, %204, %204, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %218 = stablehlo.select %217, %213, %215 : tensor<1x4xi1>, tensor<1x4xi32>
    %219 = stablehlo.reduce(%218 init: %214) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %220 = stablehlo.compare GT, %219, %216, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %221 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %222 = stablehlo.select %217, %221, %204 : tensor<1x4xi1>, tensor<1x4xf32>
    %223 = stablehlo.reduce(%222 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %224 = stablehlo.broadcast_in_dim %223, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %225 = stablehlo.compare EQ, %222, %224, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %226 = stablehlo.select %225, %213, %215 : tensor<1x4xi1>, tensor<1x4xi32>
    %227 = stablehlo.reduce(%226 init: %214) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %228 = stablehlo.select %220, %219, %227 : tensor<1xi1>, tensor<1xi32>
    %229 = stablehlo.subtract %212, %228 : tensor<1xi32>
    %230 = stablehlo.broadcast_in_dim %229, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %231 = stablehlo.compare EQ, %206, %230, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %232 = stablehlo.select %231, %207, %204 : tensor<1x4xi1>, tensor<1x4xf32>
    %233 = stablehlo.iota dim = 0 : tensor<4xi32>
    %234 = stablehlo.broadcast_in_dim %233, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %235 = stablehlo.constant dense<4> : tensor<i32>
    %236 = stablehlo.broadcast_in_dim %235, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %237 = stablehlo.broadcast_in_dim %235, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %238 = stablehlo.subtract %236, %234 : tensor<1x4xi32>
    %239 = stablehlo.constant dense<0> : tensor<i32>
    %240 = stablehlo.broadcast_in_dim %239, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %241 = stablehlo.broadcast_in_dim %239, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %242 = stablehlo.compare NE, %232, %232, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %243 = stablehlo.select %242, %238, %240 : tensor<1x4xi1>, tensor<1x4xi32>
    %244 = stablehlo.reduce(%243 init: %239) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %245 = stablehlo.compare GT, %244, %241, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %246 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %247 = stablehlo.select %242, %246, %232 : tensor<1x4xi1>, tensor<1x4xf32>
    %248 = stablehlo.reduce(%247 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %249 = stablehlo.broadcast_in_dim %248, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %250 = stablehlo.compare EQ, %247, %249, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %251 = stablehlo.select %250, %238, %240 : tensor<1x4xi1>, tensor<1x4xi32>
    %252 = stablehlo.reduce(%251 init: %239) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %253 = stablehlo.select %245, %244, %252 : tensor<1xi1>, tensor<1xi32>
    %254 = stablehlo.subtract %237, %253 : tensor<1xi32>
    %255 = stablehlo.broadcast_in_dim %254, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %256 = stablehlo.compare EQ, %206, %255, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %257 = stablehlo.select %256, %207, %232 : tensor<1x4xi1>, tensor<1x4xf32>
    %258 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %259 = stablehlo.select %231, %204, %258 : tensor<1x4xi1>, tensor<1x4xf32>
    %260 = stablehlo.reduce(%259 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %261 = stablehlo.select %256, %204, %258 : tensor<1x4xi1>, tensor<1x4xf32>
    %262 = stablehlo.reduce(%261 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %263 = stablehlo.add %260, %262 : tensor<1xf32>
    %264 = stablehlo.reshape %263 : (tensor<1xf32>) -> tensor<1x1xf32>
    %265 = stablehlo.slice %203 [0:1, 4:8] : (tensor<1x8xf32>) -> tensor<1x4xf32>
    %266 = stablehlo.iota dim = 0 : tensor<4xi32>
    %267 = stablehlo.broadcast_in_dim %266, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %268 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %269 = stablehlo.iota dim = 0 : tensor<4xi32>
    %270 = stablehlo.broadcast_in_dim %269, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %271 = stablehlo.constant dense<4> : tensor<i32>
    %272 = stablehlo.broadcast_in_dim %271, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %273 = stablehlo.broadcast_in_dim %271, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %274 = stablehlo.subtract %272, %270 : tensor<1x4xi32>
    %275 = stablehlo.constant dense<0> : tensor<i32>
    %276 = stablehlo.broadcast_in_dim %275, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %277 = stablehlo.broadcast_in_dim %275, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %278 = stablehlo.compare NE, %265, %265, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %279 = stablehlo.select %278, %274, %276 : tensor<1x4xi1>, tensor<1x4xi32>
    %280 = stablehlo.reduce(%279 init: %275) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %281 = stablehlo.compare GT, %280, %277, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %282 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %283 = stablehlo.select %278, %282, %265 : tensor<1x4xi1>, tensor<1x4xf32>
    %284 = stablehlo.reduce(%283 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %285 = stablehlo.broadcast_in_dim %284, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %286 = stablehlo.compare EQ, %283, %285, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %287 = stablehlo.select %286, %274, %276 : tensor<1x4xi1>, tensor<1x4xi32>
    %288 = stablehlo.reduce(%287 init: %275) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %289 = stablehlo.select %281, %280, %288 : tensor<1xi1>, tensor<1xi32>
    %290 = stablehlo.subtract %273, %289 : tensor<1xi32>
    %291 = stablehlo.broadcast_in_dim %290, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %292 = stablehlo.compare EQ, %267, %291, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %293 = stablehlo.select %292, %268, %265 : tensor<1x4xi1>, tensor<1x4xf32>
    %294 = stablehlo.iota dim = 0 : tensor<4xi32>
    %295 = stablehlo.broadcast_in_dim %294, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %296 = stablehlo.constant dense<4> : tensor<i32>
    %297 = stablehlo.broadcast_in_dim %296, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %298 = stablehlo.broadcast_in_dim %296, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %299 = stablehlo.subtract %297, %295 : tensor<1x4xi32>
    %300 = stablehlo.constant dense<0> : tensor<i32>
    %301 = stablehlo.broadcast_in_dim %300, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %302 = stablehlo.broadcast_in_dim %300, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %303 = stablehlo.compare NE, %293, %293, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %304 = stablehlo.select %303, %299, %301 : tensor<1x4xi1>, tensor<1x4xi32>
    %305 = stablehlo.reduce(%304 init: %300) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %306 = stablehlo.compare GT, %305, %302, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %307 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %308 = stablehlo.select %303, %307, %293 : tensor<1x4xi1>, tensor<1x4xf32>
    %309 = stablehlo.reduce(%308 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %310 = stablehlo.broadcast_in_dim %309, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %311 = stablehlo.compare EQ, %308, %310, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %312 = stablehlo.select %311, %299, %301 : tensor<1x4xi1>, tensor<1x4xi32>
    %313 = stablehlo.reduce(%312 init: %300) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %314 = stablehlo.select %306, %305, %313 : tensor<1xi1>, tensor<1xi32>
    %315 = stablehlo.subtract %298, %314 : tensor<1xi32>
    %316 = stablehlo.broadcast_in_dim %315, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %317 = stablehlo.compare EQ, %267, %316, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %318 = stablehlo.select %317, %268, %293 : tensor<1x4xi1>, tensor<1x4xf32>
    %319 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %320 = stablehlo.select %292, %265, %319 : tensor<1x4xi1>, tensor<1x4xf32>
    %321 = stablehlo.reduce(%320 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %322 = stablehlo.select %317, %265, %319 : tensor<1x4xi1>, tensor<1x4xf32>
    %323 = stablehlo.reduce(%322 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %324 = stablehlo.add %321, %323 : tensor<1xf32>
    %325 = stablehlo.reshape %324 : (tensor<1xf32>) -> tensor<1x1xf32>
    %326 = stablehlo.concatenate %264, %325, dim = 1 : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x2xf32>
    %327 = stablehlo.iota dim = 0 : tensor<2xi32>
    %328 = stablehlo.broadcast_in_dim %327, dims = [1] : (tensor<2xi32>) -> tensor<1x2xi32>
    %329 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %330 = stablehlo.iota dim = 0 : tensor<2xi32>
    %331 = stablehlo.broadcast_in_dim %330, dims = [1] : (tensor<2xi32>) -> tensor<1x2xi32>
    %332 = stablehlo.constant dense<2> : tensor<i32>
    %333 = stablehlo.broadcast_in_dim %332, dims = [] : (tensor<i32>) -> tensor<1x2xi32>
    %334 = stablehlo.broadcast_in_dim %332, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %335 = stablehlo.subtract %333, %331 : tensor<1x2xi32>
    %336 = stablehlo.constant dense<0> : tensor<i32>
    %337 = stablehlo.broadcast_in_dim %336, dims = [] : (tensor<i32>) -> tensor<1x2xi32>
    %338 = stablehlo.broadcast_in_dim %336, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %339 = stablehlo.compare NE, %326, %326, FLOAT : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x2xi1>
    %340 = stablehlo.select %339, %335, %337 : tensor<1x2xi1>, tensor<1x2xi32>
    %341 = stablehlo.reduce(%340 init: %336) applies stablehlo.maximum across dimensions = [1] : (tensor<1x2xi32>, tensor<i32>) -> tensor<1xi32>
    %342 = stablehlo.compare GT, %341, %338, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %343 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %344 = stablehlo.select %339, %343, %326 : tensor<1x2xi1>, tensor<1x2xf32>
    %345 = stablehlo.reduce(%344 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x2xf32>, tensor<f32>) -> tensor<1xf32>
    %346 = stablehlo.broadcast_in_dim %345, dims = [0] : (tensor<1xf32>) -> tensor<1x2xf32>
    %347 = stablehlo.compare EQ, %344, %346, FLOAT : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x2xi1>
    %348 = stablehlo.select %347, %335, %337 : tensor<1x2xi1>, tensor<1x2xi32>
    %349 = stablehlo.reduce(%348 init: %336) applies stablehlo.maximum across dimensions = [1] : (tensor<1x2xi32>, tensor<i32>) -> tensor<1xi32>
    %350 = stablehlo.select %342, %341, %349 : tensor<1xi1>, tensor<1xi32>
    %351 = stablehlo.subtract %334, %350 : tensor<1xi32>
    %352 = stablehlo.broadcast_in_dim %351, dims = [0] : (tensor<1xi32>) -> tensor<1x2xi32>
    %353 = stablehlo.compare EQ, %328, %352, SIGNED : (tensor<1x2xi32>, tensor<1x2xi32>) -> tensor<1x2xi1>
    %354 = stablehlo.select %353, %329, %326 : tensor<1x2xi1>, tensor<1x2xf32>
    %355 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %356 = stablehlo.slice %353 [0:1, 0:1] : (tensor<1x2xi1>) -> tensor<1x1xi1>
    %357 = stablehlo.reshape %356 : (tensor<1x1xi1>) -> tensor<1xi1>
    %358 = stablehlo.broadcast_in_dim %357, dims = [0] : (tensor<1xi1>) -> tensor<1x4xi1>
    %359 = stablehlo.slice %353 [0:1, 1:2] : (tensor<1x2xi1>) -> tensor<1x1xi1>
    %360 = stablehlo.reshape %359 : (tensor<1x1xi1>) -> tensor<1xi1>
    %361 = stablehlo.broadcast_in_dim %360, dims = [0] : (tensor<1xi1>) -> tensor<1x4xi1>
    %362 = stablehlo.concatenate %358, %361, dim = 1 : (tensor<1x4xi1>, tensor<1x4xi1>) -> tensor<1x8xi1>
    %363 = stablehlo.select %362, %203, %355 : tensor<1x8xi1>, tensor<1x8xf32>
    %364 = stablehlo.iota dim = 0 : tensor<8xi32>
    %365 = stablehlo.broadcast_in_dim %364, dims = [1] : (tensor<8xi32>) -> tensor<1x8xi32>
    %366 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %367 = stablehlo.iota dim = 0 : tensor<8xi32>
    %368 = stablehlo.broadcast_in_dim %367, dims = [1] : (tensor<8xi32>) -> tensor<1x8xi32>
    %369 = stablehlo.constant dense<8> : tensor<i32>
    %370 = stablehlo.broadcast_in_dim %369, dims = [] : (tensor<i32>) -> tensor<1x8xi32>
    %371 = stablehlo.broadcast_in_dim %369, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %372 = stablehlo.subtract %370, %368 : tensor<1x8xi32>
    %373 = stablehlo.constant dense<0> : tensor<i32>
    %374 = stablehlo.broadcast_in_dim %373, dims = [] : (tensor<i32>) -> tensor<1x8xi32>
    %375 = stablehlo.broadcast_in_dim %373, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %376 = stablehlo.compare NE, %363, %363, FLOAT : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xi1>
    %377 = stablehlo.select %376, %372, %374 : tensor<1x8xi1>, tensor<1x8xi32>
    %378 = stablehlo.reduce(%377 init: %373) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xi32>, tensor<i32>) -> tensor<1xi32>
    %379 = stablehlo.compare GT, %378, %375, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %380 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %381 = stablehlo.select %376, %380, %363 : tensor<1x8xi1>, tensor<1x8xf32>
    %382 = stablehlo.reduce(%381 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %383 = stablehlo.broadcast_in_dim %382, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %384 = stablehlo.compare EQ, %381, %383, FLOAT : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xi1>
    %385 = stablehlo.select %384, %372, %374 : tensor<1x8xi1>, tensor<1x8xi32>
    %386 = stablehlo.reduce(%385 init: %373) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xi32>, tensor<i32>) -> tensor<1xi32>
    %387 = stablehlo.select %379, %378, %386 : tensor<1xi1>, tensor<1xi32>
    %388 = stablehlo.subtract %371, %387 : tensor<1xi32>
    %389 = stablehlo.broadcast_in_dim %388, dims = [0] : (tensor<1xi32>) -> tensor<1x8xi32>
    %390 = stablehlo.compare EQ, %365, %389, SIGNED : (tensor<1x8xi32>, tensor<1x8xi32>) -> tensor<1x8xi1>
    %391 = stablehlo.select %390, %366, %363 : tensor<1x8xi1>, tensor<1x8xf32>
    %392 = stablehlo.iota dim = 0 : tensor<8xi32>
    %393 = stablehlo.broadcast_in_dim %392, dims = [1] : (tensor<8xi32>) -> tensor<1x8xi32>
    %394 = stablehlo.constant dense<8> : tensor<i32>
    %395 = stablehlo.broadcast_in_dim %394, dims = [] : (tensor<i32>) -> tensor<1x8xi32>
    %396 = stablehlo.broadcast_in_dim %394, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %397 = stablehlo.subtract %395, %393 : tensor<1x8xi32>
    %398 = stablehlo.constant dense<0> : tensor<i32>
    %399 = stablehlo.broadcast_in_dim %398, dims = [] : (tensor<i32>) -> tensor<1x8xi32>
    %400 = stablehlo.broadcast_in_dim %398, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %401 = stablehlo.compare NE, %391, %391, FLOAT : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xi1>
    %402 = stablehlo.select %401, %397, %399 : tensor<1x8xi1>, tensor<1x8xi32>
    %403 = stablehlo.reduce(%402 init: %398) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xi32>, tensor<i32>) -> tensor<1xi32>
    %404 = stablehlo.compare GT, %403, %400, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %405 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %406 = stablehlo.select %401, %405, %391 : tensor<1x8xi1>, tensor<1x8xf32>
    %407 = stablehlo.reduce(%406 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %408 = stablehlo.broadcast_in_dim %407, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %409 = stablehlo.compare EQ, %406, %408, FLOAT : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xi1>
    %410 = stablehlo.select %409, %397, %399 : tensor<1x8xi1>, tensor<1x8xi32>
    %411 = stablehlo.reduce(%410 init: %398) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xi32>, tensor<i32>) -> tensor<1xi32>
    %412 = stablehlo.select %404, %403, %411 : tensor<1xi1>, tensor<1xi32>
    %413 = stablehlo.subtract %396, %412 : tensor<1xi32>
    %414 = stablehlo.broadcast_in_dim %413, dims = [0] : (tensor<1xi32>) -> tensor<1x8xi32>
    %415 = stablehlo.compare EQ, %365, %414, SIGNED : (tensor<1x8xi32>, tensor<1x8xi32>) -> tensor<1x8xi1>
    %416 = stablehlo.select %415, %366, %391 : tensor<1x8xi1>, tensor<1x8xf32>
    %417 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %418 = stablehlo.select %390, %201, %417 : tensor<1x8xi1>, tensor<1x8xf32>
    %419 = stablehlo.reduce(%418 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %420 = stablehlo.select %415, %201, %417 : tensor<1x8xi1>, tensor<1x8xf32>
    %421 = stablehlo.reduce(%420 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %422 = stablehlo.add %419, %421 : tensor<1xf32>
    %423 = stablehlo.constant dense<0x1E3CE508> : tensor<f32>
    %424 = stablehlo.broadcast_in_dim %423, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %425 = stablehlo.add %422, %424 : tensor<1xf32>
    %426 = stablehlo.divide %419, %425 : tensor<1xf32>
    %427 = stablehlo.divide %421, %425 : tensor<1xf32>
    %428 = stablehlo.constant dense<0x3FC00000> : tensor<f32>
    %429 = stablehlo.broadcast_in_dim %428, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %430 = stablehlo.multiply %426, %429 : tensor<1xf32>
    %431 = stablehlo.broadcast_in_dim %428, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %432 = stablehlo.multiply %427, %431 : tensor<1xf32>
    %433 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %434 = stablehlo.broadcast_in_dim %430, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %435 = stablehlo.select %390, %434, %433 : tensor<1x8xi1>, tensor<1x8xf32>
    %436 = stablehlo.add %433, %435 : tensor<1x8xf32>
    %437 = stablehlo.broadcast_in_dim %432, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %438 = stablehlo.select %415, %437, %433 : tensor<1x8xi1>, tensor<1x8xf32>
    %439 = stablehlo.add %436, %438 : tensor<1x8xf32>
    %440 = stablehlo.broadcast_in_dim %195, dims = [1, 2] : (tensor<1x8xf32>) -> tensor<8x1x8xf32>
    %441 = stablehlo.dot_general %440, %arg26, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x1x8xf32>, tensor<8x6x8xf32>) -> tensor<8x1x6xf32>
    %442 = stablehlo.dot_general %440, %arg27, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x1x8xf32>, tensor<8x6x8xf32>) -> tensor<8x1x6xf32>
    %443 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<8x1x6xf32>
    %444 = stablehlo.negate %441 : tensor<8x1x6xf32>
    %445 = stablehlo.exponential %444 : tensor<8x1x6xf32>
    %446 = stablehlo.add %443, %445 : tensor<8x1x6xf32>
    %447 = stablehlo.divide %443, %446 : tensor<8x1x6xf32>
    %448 = stablehlo.multiply %441, %447 : tensor<8x1x6xf32>
    %449 = stablehlo.multiply %448, %442 : tensor<8x1x6xf32>
    %450 = stablehlo.dot_general %449, %arg28, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x1x6xf32>, tensor<8x8x6xf32>) -> tensor<8x1x8xf32>
    %451 = stablehlo.dot_general %439, %450, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<1x8xf32>, tensor<8x1x8xf32>) -> tensor<1x8xf32>
    %452 = stablehlo.dot_general %195, %arg29, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<6x8xf32>) -> tensor<1x6xf32>
    %453 = stablehlo.dot_general %195, %arg30, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<6x8xf32>) -> tensor<1x6xf32>
    %454 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<1x6xf32>
    %455 = stablehlo.negate %452 : tensor<1x6xf32>
    %456 = stablehlo.exponential %455 : tensor<1x6xf32>
    %457 = stablehlo.add %454, %456 : tensor<1x6xf32>
    %458 = stablehlo.divide %454, %457 : tensor<1x6xf32>
    %459 = stablehlo.multiply %452, %458 : tensor<1x6xf32>
    %460 = stablehlo.multiply %459, %453 : tensor<1x6xf32>
    %461 = stablehlo.dot_general %460, %arg31, contracting_dims = [1] x [1] : (tensor<1x6xf32>, tensor<8x6xf32>) -> tensor<1x8xf32>
    %462 = stablehlo.add %451, %461 : tensor<1x8xf32>
    %463 = stablehlo.reshape %462 : (tensor<1x8xf32>) -> tensor<8xf32>
    %464 = stablehlo.add %186, %463 : tensor<8xf32>
    %465 = stablehlo.multiply %464, %464 : tensor<8xf32>
    %466 = stablehlo.reduce(%465 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %467 = stablehlo.divide %466, %12 : tensor<f32>
    %468 = stablehlo.add %467, %11 : tensor<f32>
    %469 = stablehlo.rsqrt %468 : tensor<f32>
    %470 = stablehlo.broadcast_in_dim %469, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %471 = stablehlo.multiply %464, %470 : tensor<8xf32>
    %472 = stablehlo.multiply %471, %arg32 : tensor<8xf32>
    %473 = stablehlo.dot_general %472, %arg36, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %474 = stablehlo.add %473, %arg39 : tensor<8xf32>
    %475 = stablehlo.reshape %474 : (tensor<8xf32>) -> tensor<2x4xf32>
    %476 = stablehlo.dot_general %472, %arg34, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %477 = stablehlo.add %476, %arg38 : tensor<4xf32>
    %478 = stablehlo.reshape %477 : (tensor<4xf32>) -> tensor<1x4xf32>
    %479 = stablehlo.dot_general %472, %arg37, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %480 = stablehlo.add %479, %arg40 : tensor<4xf32>
    %481 = stablehlo.reshape %480 : (tensor<4xf32>) -> tensor<1x4xf32>
    %482 = stablehlo.slice %475 [0:2, 0:2] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %483 = stablehlo.slice %475 [0:2, 2:4] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %484 = stablehlo.broadcast_in_dim %21, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %485 = stablehlo.broadcast_in_dim %23, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %486 = stablehlo.multiply %482, %484 : tensor<2x2xf32>
    %487 = stablehlo.slice %482 [0:2, 0:1] : (tensor<2x2xf32>) -> tensor<2x1xf32>
    %488 = stablehlo.slice %482 [0:2, 1:2] : (tensor<2x2xf32>) -> tensor<2x1xf32>
    %489 = stablehlo.negate %488 : tensor<2x1xf32>
    %490 = stablehlo.concatenate %489, %487, dim = 1 : (tensor<2x1xf32>, tensor<2x1xf32>) -> tensor<2x2xf32>
    %491 = stablehlo.multiply %490, %485 : tensor<2x2xf32>
    %492 = stablehlo.add %486, %491 : tensor<2x2xf32>
    %493 = stablehlo.concatenate %492, %483, dim = 1 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    %494 = stablehlo.slice %478 [0:1, 0:2] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %495 = stablehlo.slice %478 [0:1, 2:4] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %496 = stablehlo.broadcast_in_dim %21, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %497 = stablehlo.broadcast_in_dim %23, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %498 = stablehlo.multiply %494, %496 : tensor<1x2xf32>
    %499 = stablehlo.slice %494 [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %500 = stablehlo.slice %494 [0:1, 1:2] : (tensor<1x2xf32>) -> tensor<1x1xf32>
    %501 = stablehlo.negate %500 : tensor<1x1xf32>
    %502 = stablehlo.concatenate %501, %499, dim = 1 : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x2xf32>
    %503 = stablehlo.multiply %502, %497 : tensor<1x2xf32>
    %504 = stablehlo.add %498, %503 : tensor<1x2xf32>
    %505 = stablehlo.concatenate %504, %495, dim = 1 : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x4xf32>
    %506 = stablehlo.reshape %505 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %507 = stablehlo.dynamic_update_slice %160, %506, %17, %2, %14, %14 : (tensor<3x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %508 = stablehlo.reshape %481 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %509 = stablehlo.dynamic_update_slice %162, %508, %17, %2, %14, %14 : (tensor<3x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x256x1x4xf32>
    %510 = stablehlo.slice %507 [2:3, 0:256, 0:1, 0:4] : (tensor<3x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %511 = stablehlo.reshape %510 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %512 = stablehlo.slice %509 [2:3, 0:256, 0:1, 0:4] : (tensor<3x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %513 = stablehlo.reshape %512 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %514 = stablehlo.reshape %493 : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %515 = stablehlo.dot_general %514, %511, batching_dims = [0] x [1], contracting_dims = [2] x [2] : (tensor<1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x2x256xf32>
    %516 = stablehlo.reshape %515 : (tensor<1x2x256xf32>) -> tensor<2x256xf32>
    %517 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<2x256xf32>
    %518 = stablehlo.multiply %516, %517 : tensor<2x256xf32>
    %519 = stablehlo.broadcast_in_dim %29, dims = [1] : (tensor<256xf32>) -> tensor<2x256xf32>
    %520 = stablehlo.add %518, %519 : tensor<2x256xf32>
    %521 = stablehlo.reduce(%520 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %522 = stablehlo.broadcast_in_dim %521, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %523 = stablehlo.subtract %520, %522 : tensor<2x256xf32>
    %524 = stablehlo.exponential %523 : tensor<2x256xf32>
    %525 = stablehlo.reduce(%524 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %526 = stablehlo.broadcast_in_dim %525, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %527 = stablehlo.divide %524, %526 : tensor<2x256xf32>
    %528 = stablehlo.reshape %527 : (tensor<2x256xf32>) -> tensor<1x2x256xf32>
    %529 = stablehlo.dot_general %528, %513, batching_dims = [0] x [1], contracting_dims = [2] x [0] : (tensor<1x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x2x4xf32>
    %530 = stablehlo.reshape %529 : (tensor<1x2x4xf32>) -> tensor<2x4xf32>
    %531 = stablehlo.reshape %530 : (tensor<2x4xf32>) -> tensor<8xf32>
    %532 = stablehlo.dot_general %531, %arg35, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %533 = stablehlo.add %464, %532 : tensor<8xf32>
    %534 = stablehlo.multiply %533, %533 : tensor<8xf32>
    %535 = stablehlo.reduce(%534 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %536 = stablehlo.divide %535, %12 : tensor<f32>
    %537 = stablehlo.add %536, %11 : tensor<f32>
    %538 = stablehlo.rsqrt %537 : tensor<f32>
    %539 = stablehlo.broadcast_in_dim %538, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %540 = stablehlo.multiply %533, %539 : tensor<8xf32>
    %541 = stablehlo.multiply %540, %arg33 : tensor<8xf32>
    %542 = stablehlo.reshape %541 : (tensor<8xf32>) -> tensor<1x8xf32>
    %543 = stablehlo.dot_general %542, %arg41, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<8x8xf32>) -> tensor<1x8xf32>
    %544 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %545 = stablehlo.negate %543 : tensor<1x8xf32>
    %546 = stablehlo.exponential %545 : tensor<1x8xf32>
    %547 = stablehlo.add %544, %546 : tensor<1x8xf32>
    %548 = stablehlo.divide %544, %547 : tensor<1x8xf32>
    %549 = stablehlo.broadcast_in_dim %arg42, dims = [1] : (tensor<8xf32>) -> tensor<1x8xf32>
    %550 = stablehlo.add %548, %549 : tensor<1x8xf32>
    %551 = stablehlo.slice %550 [0:1, 0:4] : (tensor<1x8xf32>) -> tensor<1x4xf32>
    %552 = stablehlo.iota dim = 0 : tensor<4xi32>
    %553 = stablehlo.broadcast_in_dim %552, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %554 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %555 = stablehlo.iota dim = 0 : tensor<4xi32>
    %556 = stablehlo.broadcast_in_dim %555, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %557 = stablehlo.constant dense<4> : tensor<i32>
    %558 = stablehlo.broadcast_in_dim %557, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %559 = stablehlo.broadcast_in_dim %557, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %560 = stablehlo.subtract %558, %556 : tensor<1x4xi32>
    %561 = stablehlo.constant dense<0> : tensor<i32>
    %562 = stablehlo.broadcast_in_dim %561, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %563 = stablehlo.broadcast_in_dim %561, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %564 = stablehlo.compare NE, %551, %551, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %565 = stablehlo.select %564, %560, %562 : tensor<1x4xi1>, tensor<1x4xi32>
    %566 = stablehlo.reduce(%565 init: %561) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %567 = stablehlo.compare GT, %566, %563, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %568 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %569 = stablehlo.select %564, %568, %551 : tensor<1x4xi1>, tensor<1x4xf32>
    %570 = stablehlo.reduce(%569 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %571 = stablehlo.broadcast_in_dim %570, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %572 = stablehlo.compare EQ, %569, %571, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %573 = stablehlo.select %572, %560, %562 : tensor<1x4xi1>, tensor<1x4xi32>
    %574 = stablehlo.reduce(%573 init: %561) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %575 = stablehlo.select %567, %566, %574 : tensor<1xi1>, tensor<1xi32>
    %576 = stablehlo.subtract %559, %575 : tensor<1xi32>
    %577 = stablehlo.broadcast_in_dim %576, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %578 = stablehlo.compare EQ, %553, %577, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %579 = stablehlo.select %578, %554, %551 : tensor<1x4xi1>, tensor<1x4xf32>
    %580 = stablehlo.iota dim = 0 : tensor<4xi32>
    %581 = stablehlo.broadcast_in_dim %580, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %582 = stablehlo.constant dense<4> : tensor<i32>
    %583 = stablehlo.broadcast_in_dim %582, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %584 = stablehlo.broadcast_in_dim %582, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %585 = stablehlo.subtract %583, %581 : tensor<1x4xi32>
    %586 = stablehlo.constant dense<0> : tensor<i32>
    %587 = stablehlo.broadcast_in_dim %586, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %588 = stablehlo.broadcast_in_dim %586, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %589 = stablehlo.compare NE, %579, %579, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %590 = stablehlo.select %589, %585, %587 : tensor<1x4xi1>, tensor<1x4xi32>
    %591 = stablehlo.reduce(%590 init: %586) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %592 = stablehlo.compare GT, %591, %588, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %593 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %594 = stablehlo.select %589, %593, %579 : tensor<1x4xi1>, tensor<1x4xf32>
    %595 = stablehlo.reduce(%594 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %596 = stablehlo.broadcast_in_dim %595, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %597 = stablehlo.compare EQ, %594, %596, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %598 = stablehlo.select %597, %585, %587 : tensor<1x4xi1>, tensor<1x4xi32>
    %599 = stablehlo.reduce(%598 init: %586) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %600 = stablehlo.select %592, %591, %599 : tensor<1xi1>, tensor<1xi32>
    %601 = stablehlo.subtract %584, %600 : tensor<1xi32>
    %602 = stablehlo.broadcast_in_dim %601, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %603 = stablehlo.compare EQ, %553, %602, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %604 = stablehlo.select %603, %554, %579 : tensor<1x4xi1>, tensor<1x4xf32>
    %605 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %606 = stablehlo.select %578, %551, %605 : tensor<1x4xi1>, tensor<1x4xf32>
    %607 = stablehlo.reduce(%606 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %608 = stablehlo.select %603, %551, %605 : tensor<1x4xi1>, tensor<1x4xf32>
    %609 = stablehlo.reduce(%608 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %610 = stablehlo.add %607, %609 : tensor<1xf32>
    %611 = stablehlo.reshape %610 : (tensor<1xf32>) -> tensor<1x1xf32>
    %612 = stablehlo.slice %550 [0:1, 4:8] : (tensor<1x8xf32>) -> tensor<1x4xf32>
    %613 = stablehlo.iota dim = 0 : tensor<4xi32>
    %614 = stablehlo.broadcast_in_dim %613, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %615 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %616 = stablehlo.iota dim = 0 : tensor<4xi32>
    %617 = stablehlo.broadcast_in_dim %616, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %618 = stablehlo.constant dense<4> : tensor<i32>
    %619 = stablehlo.broadcast_in_dim %618, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %620 = stablehlo.broadcast_in_dim %618, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %621 = stablehlo.subtract %619, %617 : tensor<1x4xi32>
    %622 = stablehlo.constant dense<0> : tensor<i32>
    %623 = stablehlo.broadcast_in_dim %622, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %624 = stablehlo.broadcast_in_dim %622, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %625 = stablehlo.compare NE, %612, %612, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %626 = stablehlo.select %625, %621, %623 : tensor<1x4xi1>, tensor<1x4xi32>
    %627 = stablehlo.reduce(%626 init: %622) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %628 = stablehlo.compare GT, %627, %624, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %629 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %630 = stablehlo.select %625, %629, %612 : tensor<1x4xi1>, tensor<1x4xf32>
    %631 = stablehlo.reduce(%630 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %632 = stablehlo.broadcast_in_dim %631, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %633 = stablehlo.compare EQ, %630, %632, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %634 = stablehlo.select %633, %621, %623 : tensor<1x4xi1>, tensor<1x4xi32>
    %635 = stablehlo.reduce(%634 init: %622) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %636 = stablehlo.select %628, %627, %635 : tensor<1xi1>, tensor<1xi32>
    %637 = stablehlo.subtract %620, %636 : tensor<1xi32>
    %638 = stablehlo.broadcast_in_dim %637, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %639 = stablehlo.compare EQ, %614, %638, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %640 = stablehlo.select %639, %615, %612 : tensor<1x4xi1>, tensor<1x4xf32>
    %641 = stablehlo.iota dim = 0 : tensor<4xi32>
    %642 = stablehlo.broadcast_in_dim %641, dims = [1] : (tensor<4xi32>) -> tensor<1x4xi32>
    %643 = stablehlo.constant dense<4> : tensor<i32>
    %644 = stablehlo.broadcast_in_dim %643, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %645 = stablehlo.broadcast_in_dim %643, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %646 = stablehlo.subtract %644, %642 : tensor<1x4xi32>
    %647 = stablehlo.constant dense<0> : tensor<i32>
    %648 = stablehlo.broadcast_in_dim %647, dims = [] : (tensor<i32>) -> tensor<1x4xi32>
    %649 = stablehlo.broadcast_in_dim %647, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %650 = stablehlo.compare NE, %640, %640, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %651 = stablehlo.select %650, %646, %648 : tensor<1x4xi1>, tensor<1x4xi32>
    %652 = stablehlo.reduce(%651 init: %647) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %653 = stablehlo.compare GT, %652, %649, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %654 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %655 = stablehlo.select %650, %654, %640 : tensor<1x4xi1>, tensor<1x4xf32>
    %656 = stablehlo.reduce(%655 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %657 = stablehlo.broadcast_in_dim %656, dims = [0] : (tensor<1xf32>) -> tensor<1x4xf32>
    %658 = stablehlo.compare EQ, %655, %657, FLOAT : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x4xi1>
    %659 = stablehlo.select %658, %646, %648 : tensor<1x4xi1>, tensor<1x4xi32>
    %660 = stablehlo.reduce(%659 init: %647) applies stablehlo.maximum across dimensions = [1] : (tensor<1x4xi32>, tensor<i32>) -> tensor<1xi32>
    %661 = stablehlo.select %653, %652, %660 : tensor<1xi1>, tensor<1xi32>
    %662 = stablehlo.subtract %645, %661 : tensor<1xi32>
    %663 = stablehlo.broadcast_in_dim %662, dims = [0] : (tensor<1xi32>) -> tensor<1x4xi32>
    %664 = stablehlo.compare EQ, %614, %663, SIGNED : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<1x4xi1>
    %665 = stablehlo.select %664, %615, %640 : tensor<1x4xi1>, tensor<1x4xf32>
    %666 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<1x4xf32>
    %667 = stablehlo.select %639, %612, %666 : tensor<1x4xi1>, tensor<1x4xf32>
    %668 = stablehlo.reduce(%667 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %669 = stablehlo.select %664, %612, %666 : tensor<1x4xi1>, tensor<1x4xf32>
    %670 = stablehlo.reduce(%669 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x4xf32>, tensor<f32>) -> tensor<1xf32>
    %671 = stablehlo.add %668, %670 : tensor<1xf32>
    %672 = stablehlo.reshape %671 : (tensor<1xf32>) -> tensor<1x1xf32>
    %673 = stablehlo.concatenate %611, %672, dim = 1 : (tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<1x2xf32>
    %674 = stablehlo.iota dim = 0 : tensor<2xi32>
    %675 = stablehlo.broadcast_in_dim %674, dims = [1] : (tensor<2xi32>) -> tensor<1x2xi32>
    %676 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %677 = stablehlo.iota dim = 0 : tensor<2xi32>
    %678 = stablehlo.broadcast_in_dim %677, dims = [1] : (tensor<2xi32>) -> tensor<1x2xi32>
    %679 = stablehlo.constant dense<2> : tensor<i32>
    %680 = stablehlo.broadcast_in_dim %679, dims = [] : (tensor<i32>) -> tensor<1x2xi32>
    %681 = stablehlo.broadcast_in_dim %679, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %682 = stablehlo.subtract %680, %678 : tensor<1x2xi32>
    %683 = stablehlo.constant dense<0> : tensor<i32>
    %684 = stablehlo.broadcast_in_dim %683, dims = [] : (tensor<i32>) -> tensor<1x2xi32>
    %685 = stablehlo.broadcast_in_dim %683, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %686 = stablehlo.compare NE, %673, %673, FLOAT : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x2xi1>
    %687 = stablehlo.select %686, %682, %684 : tensor<1x2xi1>, tensor<1x2xi32>
    %688 = stablehlo.reduce(%687 init: %683) applies stablehlo.maximum across dimensions = [1] : (tensor<1x2xi32>, tensor<i32>) -> tensor<1xi32>
    %689 = stablehlo.compare GT, %688, %685, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %690 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x2xf32>
    %691 = stablehlo.select %686, %690, %673 : tensor<1x2xi1>, tensor<1x2xf32>
    %692 = stablehlo.reduce(%691 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x2xf32>, tensor<f32>) -> tensor<1xf32>
    %693 = stablehlo.broadcast_in_dim %692, dims = [0] : (tensor<1xf32>) -> tensor<1x2xf32>
    %694 = stablehlo.compare EQ, %691, %693, FLOAT : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x2xi1>
    %695 = stablehlo.select %694, %682, %684 : tensor<1x2xi1>, tensor<1x2xi32>
    %696 = stablehlo.reduce(%695 init: %683) applies stablehlo.maximum across dimensions = [1] : (tensor<1x2xi32>, tensor<i32>) -> tensor<1xi32>
    %697 = stablehlo.select %689, %688, %696 : tensor<1xi1>, tensor<1xi32>
    %698 = stablehlo.subtract %681, %697 : tensor<1xi32>
    %699 = stablehlo.broadcast_in_dim %698, dims = [0] : (tensor<1xi32>) -> tensor<1x2xi32>
    %700 = stablehlo.compare EQ, %675, %699, SIGNED : (tensor<1x2xi32>, tensor<1x2xi32>) -> tensor<1x2xi1>
    %701 = stablehlo.select %700, %676, %673 : tensor<1x2xi1>, tensor<1x2xf32>
    %702 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %703 = stablehlo.slice %700 [0:1, 0:1] : (tensor<1x2xi1>) -> tensor<1x1xi1>
    %704 = stablehlo.reshape %703 : (tensor<1x1xi1>) -> tensor<1xi1>
    %705 = stablehlo.broadcast_in_dim %704, dims = [0] : (tensor<1xi1>) -> tensor<1x4xi1>
    %706 = stablehlo.slice %700 [0:1, 1:2] : (tensor<1x2xi1>) -> tensor<1x1xi1>
    %707 = stablehlo.reshape %706 : (tensor<1x1xi1>) -> tensor<1xi1>
    %708 = stablehlo.broadcast_in_dim %707, dims = [0] : (tensor<1xi1>) -> tensor<1x4xi1>
    %709 = stablehlo.concatenate %705, %708, dim = 1 : (tensor<1x4xi1>, tensor<1x4xi1>) -> tensor<1x8xi1>
    %710 = stablehlo.select %709, %550, %702 : tensor<1x8xi1>, tensor<1x8xf32>
    %711 = stablehlo.iota dim = 0 : tensor<8xi32>
    %712 = stablehlo.broadcast_in_dim %711, dims = [1] : (tensor<8xi32>) -> tensor<1x8xi32>
    %713 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %714 = stablehlo.iota dim = 0 : tensor<8xi32>
    %715 = stablehlo.broadcast_in_dim %714, dims = [1] : (tensor<8xi32>) -> tensor<1x8xi32>
    %716 = stablehlo.constant dense<8> : tensor<i32>
    %717 = stablehlo.broadcast_in_dim %716, dims = [] : (tensor<i32>) -> tensor<1x8xi32>
    %718 = stablehlo.broadcast_in_dim %716, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %719 = stablehlo.subtract %717, %715 : tensor<1x8xi32>
    %720 = stablehlo.constant dense<0> : tensor<i32>
    %721 = stablehlo.broadcast_in_dim %720, dims = [] : (tensor<i32>) -> tensor<1x8xi32>
    %722 = stablehlo.broadcast_in_dim %720, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %723 = stablehlo.compare NE, %710, %710, FLOAT : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xi1>
    %724 = stablehlo.select %723, %719, %721 : tensor<1x8xi1>, tensor<1x8xi32>
    %725 = stablehlo.reduce(%724 init: %720) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xi32>, tensor<i32>) -> tensor<1xi32>
    %726 = stablehlo.compare GT, %725, %722, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %727 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %728 = stablehlo.select %723, %727, %710 : tensor<1x8xi1>, tensor<1x8xf32>
    %729 = stablehlo.reduce(%728 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %730 = stablehlo.broadcast_in_dim %729, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %731 = stablehlo.compare EQ, %728, %730, FLOAT : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xi1>
    %732 = stablehlo.select %731, %719, %721 : tensor<1x8xi1>, tensor<1x8xi32>
    %733 = stablehlo.reduce(%732 init: %720) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xi32>, tensor<i32>) -> tensor<1xi32>
    %734 = stablehlo.select %726, %725, %733 : tensor<1xi1>, tensor<1xi32>
    %735 = stablehlo.subtract %718, %734 : tensor<1xi32>
    %736 = stablehlo.broadcast_in_dim %735, dims = [0] : (tensor<1xi32>) -> tensor<1x8xi32>
    %737 = stablehlo.compare EQ, %712, %736, SIGNED : (tensor<1x8xi32>, tensor<1x8xi32>) -> tensor<1x8xi1>
    %738 = stablehlo.select %737, %713, %710 : tensor<1x8xi1>, tensor<1x8xf32>
    %739 = stablehlo.iota dim = 0 : tensor<8xi32>
    %740 = stablehlo.broadcast_in_dim %739, dims = [1] : (tensor<8xi32>) -> tensor<1x8xi32>
    %741 = stablehlo.constant dense<8> : tensor<i32>
    %742 = stablehlo.broadcast_in_dim %741, dims = [] : (tensor<i32>) -> tensor<1x8xi32>
    %743 = stablehlo.broadcast_in_dim %741, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %744 = stablehlo.subtract %742, %740 : tensor<1x8xi32>
    %745 = stablehlo.constant dense<0> : tensor<i32>
    %746 = stablehlo.broadcast_in_dim %745, dims = [] : (tensor<i32>) -> tensor<1x8xi32>
    %747 = stablehlo.broadcast_in_dim %745, dims = [] : (tensor<i32>) -> tensor<1xi32>
    %748 = stablehlo.compare NE, %738, %738, FLOAT : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xi1>
    %749 = stablehlo.select %748, %744, %746 : tensor<1x8xi1>, tensor<1x8xi32>
    %750 = stablehlo.reduce(%749 init: %745) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xi32>, tensor<i32>) -> tensor<1xi32>
    %751 = stablehlo.compare GT, %750, %747, SIGNED : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi1>
    %752 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %753 = stablehlo.select %748, %752, %738 : tensor<1x8xi1>, tensor<1x8xf32>
    %754 = stablehlo.reduce(%753 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %755 = stablehlo.broadcast_in_dim %754, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %756 = stablehlo.compare EQ, %753, %755, FLOAT : (tensor<1x8xf32>, tensor<1x8xf32>) -> tensor<1x8xi1>
    %757 = stablehlo.select %756, %744, %746 : tensor<1x8xi1>, tensor<1x8xi32>
    %758 = stablehlo.reduce(%757 init: %745) applies stablehlo.maximum across dimensions = [1] : (tensor<1x8xi32>, tensor<i32>) -> tensor<1xi32>
    %759 = stablehlo.select %751, %750, %758 : tensor<1xi1>, tensor<1xi32>
    %760 = stablehlo.subtract %743, %759 : tensor<1xi32>
    %761 = stablehlo.broadcast_in_dim %760, dims = [0] : (tensor<1xi32>) -> tensor<1x8xi32>
    %762 = stablehlo.compare EQ, %712, %761, SIGNED : (tensor<1x8xi32>, tensor<1x8xi32>) -> tensor<1x8xi1>
    %763 = stablehlo.select %762, %713, %738 : tensor<1x8xi1>, tensor<1x8xf32>
    %764 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %765 = stablehlo.select %737, %548, %764 : tensor<1x8xi1>, tensor<1x8xf32>
    %766 = stablehlo.reduce(%765 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %767 = stablehlo.select %762, %548, %764 : tensor<1x8xi1>, tensor<1x8xf32>
    %768 = stablehlo.reduce(%767 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<1x8xf32>, tensor<f32>) -> tensor<1xf32>
    %769 = stablehlo.add %766, %768 : tensor<1xf32>
    %770 = stablehlo.constant dense<0x1E3CE508> : tensor<f32>
    %771 = stablehlo.broadcast_in_dim %770, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %772 = stablehlo.add %769, %771 : tensor<1xf32>
    %773 = stablehlo.divide %766, %772 : tensor<1xf32>
    %774 = stablehlo.divide %768, %772 : tensor<1xf32>
    %775 = stablehlo.constant dense<0x3FC00000> : tensor<f32>
    %776 = stablehlo.broadcast_in_dim %775, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %777 = stablehlo.multiply %773, %776 : tensor<1xf32>
    %778 = stablehlo.broadcast_in_dim %775, dims = [] : (tensor<f32>) -> tensor<1xf32>
    %779 = stablehlo.multiply %774, %778 : tensor<1xf32>
    %780 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<1x8xf32>
    %781 = stablehlo.broadcast_in_dim %777, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %782 = stablehlo.select %737, %781, %780 : tensor<1x8xi1>, tensor<1x8xf32>
    %783 = stablehlo.add %780, %782 : tensor<1x8xf32>
    %784 = stablehlo.broadcast_in_dim %779, dims = [0] : (tensor<1xf32>) -> tensor<1x8xf32>
    %785 = stablehlo.select %762, %784, %780 : tensor<1x8xi1>, tensor<1x8xf32>
    %786 = stablehlo.add %783, %785 : tensor<1x8xf32>
    %787 = stablehlo.broadcast_in_dim %542, dims = [1, 2] : (tensor<1x8xf32>) -> tensor<8x1x8xf32>
    %788 = stablehlo.dot_general %787, %arg43, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x1x8xf32>, tensor<8x6x8xf32>) -> tensor<8x1x6xf32>
    %789 = stablehlo.dot_general %787, %arg44, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x1x8xf32>, tensor<8x6x8xf32>) -> tensor<8x1x6xf32>
    %790 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<8x1x6xf32>
    %791 = stablehlo.negate %788 : tensor<8x1x6xf32>
    %792 = stablehlo.exponential %791 : tensor<8x1x6xf32>
    %793 = stablehlo.add %790, %792 : tensor<8x1x6xf32>
    %794 = stablehlo.divide %790, %793 : tensor<8x1x6xf32>
    %795 = stablehlo.multiply %788, %794 : tensor<8x1x6xf32>
    %796 = stablehlo.multiply %795, %789 : tensor<8x1x6xf32>
    %797 = stablehlo.dot_general %796, %arg45, batching_dims = [0] x [0], contracting_dims = [2] x [2] : (tensor<8x1x6xf32>, tensor<8x8x6xf32>) -> tensor<8x1x8xf32>
    %798 = stablehlo.dot_general %786, %797, batching_dims = [0] x [1], contracting_dims = [1] x [0] : (tensor<1x8xf32>, tensor<8x1x8xf32>) -> tensor<1x8xf32>
    %799 = stablehlo.dot_general %542, %arg46, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<6x8xf32>) -> tensor<1x6xf32>
    %800 = stablehlo.dot_general %542, %arg47, contracting_dims = [1] x [1] : (tensor<1x8xf32>, tensor<6x8xf32>) -> tensor<1x6xf32>
    %801 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<1x6xf32>
    %802 = stablehlo.negate %799 : tensor<1x6xf32>
    %803 = stablehlo.exponential %802 : tensor<1x6xf32>
    %804 = stablehlo.add %801, %803 : tensor<1x6xf32>
    %805 = stablehlo.divide %801, %804 : tensor<1x6xf32>
    %806 = stablehlo.multiply %799, %805 : tensor<1x6xf32>
    %807 = stablehlo.multiply %806, %800 : tensor<1x6xf32>
    %808 = stablehlo.dot_general %807, %arg48, contracting_dims = [1] x [1] : (tensor<1x6xf32>, tensor<8x6xf32>) -> tensor<1x8xf32>
    %809 = stablehlo.add %798, %808 : tensor<1x8xf32>
    %810 = stablehlo.reshape %809 : (tensor<1x8xf32>) -> tensor<8xf32>
    %811 = stablehlo.add %533, %810 : tensor<8xf32>
    %812 = stablehlo.multiply %811, %811 : tensor<8xf32>
    %813 = stablehlo.reduce(%812 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %814 = stablehlo.divide %813, %12 : tensor<f32>
    %815 = stablehlo.add %814, %11 : tensor<f32>
    %816 = stablehlo.rsqrt %815 : tensor<f32>
    %817 = stablehlo.broadcast_in_dim %816, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %818 = stablehlo.multiply %811, %817 : tensor<8xf32>
    %819 = stablehlo.multiply %818, %arg1 : tensor<8xf32>
    %820 = stablehlo.dot_general %819, %arg2, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<10x8xf32>) -> tensor<10xf32>
    %821 = stablehlo.constant dense<0> : tensor<i32>
    %822 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %823 = stablehlo.iota dim = 0 : tensor<10xi32>
    %824:2 = stablehlo.reduce(%820 init: %822), (%823 init: %821) across dimensions = [0] : (tensor<10xf32>, tensor<10xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %825 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %826 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %827 = stablehlo.or %825, %826 : tensor<i1>
      %828 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %829 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %830 = stablehlo.and %828, %829 : tensor<i1>
      %831 = stablehlo.or %827, %830 : tensor<i1>
      %832 = stablehlo.select %827, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %833 = stablehlo.select %831, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %832, %833 : tensor<f32>, tensor<i32>
    }
    util.global.store %507, @kcache : tensor<3x256x1x4xf32>
    util.global.store %509, @vcache : tensor<3x256x1x4xf32>
    return %824#1 : tensor<i32>
  }
  func.func public @kv_import(%k: tensor<3x256x1x4xf32>, %v: tensor<3x256x1x4xf32>) {
    util.global.store %k, @kcache : tensor<3x256x1x4xf32>
    util.global.store %v, @vcache : tensor<3x256x1x4xf32>
    return
  }
  func.func public @scalar_inputs() {
    return
  }
}
