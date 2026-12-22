module @decode_step {
  util.global private mutable @kcache : tensor<2x256x1x4xf32>
  util.global private mutable @vcache : tensor<2x256x1x4xf32>
  func.func public @main(%arg0: tensor<10x8xf32> loc("params['embed']"), %arg1: tensor<8xf32> loc("params['final_norm']"), %arg2: tensor<10x8xf32> loc("params['lm_head']"), %arg3: tensor<8x16xf32> loc("params['layers'][0]['down']"), %arg4: tensor<16x8xf32> loc("params['layers'][0]['gate']"), %arg5: tensor<8xf32> loc("params['layers'][0]['in_ln']"), %arg6: tensor<8xf32> loc("params['layers'][0]['post_ln']"), %arg7: tensor<16x8xf32> loc("params['layers'][0]['up']"), %arg8: tensor<4x8xf32> loc("params['layers'][0]['wk']"), %arg9: tensor<8x8xf32> loc("params['layers'][0]['wo']"), %arg10: tensor<8x8xf32> loc("params['layers'][0]['wq']"), %arg11: tensor<4x8xf32> loc("params['layers'][0]['wv']"), %arg12: tensor<4xf32> loc("params['layers'][0]['bk']"), %arg13: tensor<8xf32> loc("params['layers'][0]['bq']"), %arg14: tensor<4xf32> loc("params['layers'][0]['bv']"), %arg15: tensor<8xf32> loc("params['layers'][0]['pre_ff_ln']"), %arg16: tensor<8xf32> loc("params['layers'][0]['post_ff_ln']"), %arg17: tensor<8x16xf32> loc("params['layers'][1]['down']"), %arg18: tensor<16x8xf32> loc("params['layers'][1]['gate']"), %arg19: tensor<8xf32> loc("params['layers'][1]['in_ln']"), %arg20: tensor<8xf32> loc("params['layers'][1]['post_ln']"), %arg21: tensor<16x8xf32> loc("params['layers'][1]['up']"), %arg22: tensor<4x8xf32> loc("params['layers'][1]['wk']"), %arg23: tensor<8x8xf32> loc("params['layers'][1]['wo']"), %arg24: tensor<8x8xf32> loc("params['layers'][1]['wq']"), %arg25: tensor<4x8xf32> loc("params['layers'][1]['wv']"), %arg26: tensor<4xf32> loc("params['layers'][1]['bk']"), %arg27: tensor<8xf32> loc("params['layers'][1]['bq']"), %arg28: tensor<4xf32> loc("params['layers'][1]['bv']"), %arg29: tensor<8xf32> loc("params['layers'][1]['pre_ff_ln']"), %arg30: tensor<8xf32> loc("params['layers'][1]['post_ff_ln']"), %arg31: i32 loc("token"), %arg32: i32 loc("pos"), %arg33: i32 loc("cache_len")) -> tensor<i32> {
    %0 = tensor.from_elements %arg31 : tensor<i32>
    %1 = tensor.from_elements %arg32 : tensor<i32>
    %2 = tensor.from_elements %arg33 : tensor<i32>
    %3 = util.global.load @kcache : tensor<2x256x1x4xf32>
    %4 = util.global.load @vcache : tensor<2x256x1x4xf32>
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
    %17 = stablehlo.dynamic_slice %arg0, %0, %14, sizes = [1, 8] : (tensor<10x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    %18 = stablehlo.reshape %17 : (tensor<1x8xf32>) -> tensor<8xf32>
    %19 = stablehlo.dynamic_slice %5, %1, %14, sizes = [1, 2] : (tensor<256x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
    %20 = stablehlo.reshape %19 : (tensor<1x2xf32>) -> tensor<2xf32>
    %21 = stablehlo.dynamic_slice %6, %1, %14, sizes = [1, 2] : (tensor<256x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
    %22 = stablehlo.reshape %21 : (tensor<1x2xf32>) -> tensor<2xf32>
    %23 = stablehlo.iota dim = 0 : tensor<256xi32>
    %24 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<i32>) -> tensor<256xi32>
    %25 = stablehlo.compare LE, %23, %24, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
    %26 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %27 = stablehlo.broadcast_in_dim %10, dims = [] : (tensor<f32>) -> tensor<256xf32>
    %28 = stablehlo.select %25, %26, %27 : tensor<256xi1>, tensor<256xf32>
    %29 = stablehlo.multiply %18, %18 : tensor<8xf32>
    %30 = stablehlo.reduce(%29 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %31 = stablehlo.divide %30, %12 : tensor<f32>
    %32 = stablehlo.add %31, %11 : tensor<f32>
    %33 = stablehlo.rsqrt %32 : tensor<f32>
    %34 = stablehlo.broadcast_in_dim %33, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %35 = stablehlo.multiply %18, %34 : tensor<8xf32>
    %36 = stablehlo.multiply %35, %arg5 : tensor<8xf32>
    %37 = stablehlo.dot_general %36, %arg10, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %38 = stablehlo.add %37, %arg13 : tensor<8xf32>
    %39 = stablehlo.reshape %38 : (tensor<8xf32>) -> tensor<2x4xf32>
    %40 = stablehlo.dot_general %36, %arg8, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %41 = stablehlo.add %40, %arg12 : tensor<4xf32>
    %42 = stablehlo.reshape %41 : (tensor<4xf32>) -> tensor<1x4xf32>
    %43 = stablehlo.dot_general %36, %arg11, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %44 = stablehlo.add %43, %arg14 : tensor<4xf32>
    %45 = stablehlo.reshape %44 : (tensor<4xf32>) -> tensor<1x4xf32>
    %46 = stablehlo.slice %39 [0:2, 0:2] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %47 = stablehlo.slice %39 [0:2, 2:4] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %48 = stablehlo.broadcast_in_dim %20, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %49 = stablehlo.broadcast_in_dim %22, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %50 = stablehlo.multiply %46, %48 : tensor<2x2xf32>
    %51 = stablehlo.reshape %46 : (tensor<2x2xf32>) -> tensor<2x1x2xf32>
    %52 = stablehlo.slice %51 [0:2, 0:1, 0:1] : (tensor<2x1x2xf32>) -> tensor<2x1x1xf32>
    %53 = stablehlo.slice %51 [0:2, 0:1, 1:2] : (tensor<2x1x2xf32>) -> tensor<2x1x1xf32>
    %54 = stablehlo.negate %53 : tensor<2x1x1xf32>
    %55 = stablehlo.concatenate %54, %52, dim = 2 : (tensor<2x1x1xf32>, tensor<2x1x1xf32>) -> tensor<2x1x2xf32>
    %56 = stablehlo.reshape %55 : (tensor<2x1x2xf32>) -> tensor<2x2xf32>
    %57 = stablehlo.multiply %56, %49 : tensor<2x2xf32>
    %58 = stablehlo.add %50, %57 : tensor<2x2xf32>
    %59 = stablehlo.concatenate %58, %47, dim = 1 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    %60 = stablehlo.slice %42 [0:1, 0:2] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %61 = stablehlo.slice %42 [0:1, 2:4] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %62 = stablehlo.broadcast_in_dim %20, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %63 = stablehlo.broadcast_in_dim %22, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %64 = stablehlo.multiply %60, %62 : tensor<1x2xf32>
    %65 = stablehlo.reshape %60 : (tensor<1x2xf32>) -> tensor<1x1x2xf32>
    %66 = stablehlo.slice %65 [0:1, 0:1, 0:1] : (tensor<1x1x2xf32>) -> tensor<1x1x1xf32>
    %67 = stablehlo.slice %65 [0:1, 0:1, 1:2] : (tensor<1x1x2xf32>) -> tensor<1x1x1xf32>
    %68 = stablehlo.negate %67 : tensor<1x1x1xf32>
    %69 = stablehlo.concatenate %68, %66, dim = 2 : (tensor<1x1x1xf32>, tensor<1x1x1xf32>) -> tensor<1x1x2xf32>
    %70 = stablehlo.reshape %69 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %71 = stablehlo.multiply %70, %63 : tensor<1x2xf32>
    %72 = stablehlo.add %64, %71 : tensor<1x2xf32>
    %73 = stablehlo.concatenate %72, %61, dim = 1 : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x4xf32>
    %74 = stablehlo.reshape %73 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %75 = stablehlo.dynamic_update_slice %3, %74, %15, %2, %14, %14 : (tensor<2x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x256x1x4xf32>
    %76 = stablehlo.reshape %45 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %77 = stablehlo.dynamic_update_slice %4, %76, %15, %2, %14, %14 : (tensor<2x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x256x1x4xf32>
    %78 = stablehlo.slice %75 [0:1, 0:256, 0:1, 0:4] : (tensor<2x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %79 = stablehlo.reshape %78 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %80 = stablehlo.slice %77 [0:1, 0:256, 0:1, 0:4] : (tensor<2x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %81 = stablehlo.reshape %80 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %82 = stablehlo.reshape %59 : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %83 = stablehlo.dot_general %82, %79, batching_dims = [0] x [1], contracting_dims = [2] x [2] : (tensor<1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x2x256xf32>
    %84 = stablehlo.reshape %83 : (tensor<1x2x256xf32>) -> tensor<2x256xf32>
    %85 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<2x256xf32>
    %86 = stablehlo.multiply %84, %85 : tensor<2x256xf32>
    %87 = stablehlo.broadcast_in_dim %28, dims = [1] : (tensor<256xf32>) -> tensor<2x256xf32>
    %88 = stablehlo.add %86, %87 : tensor<2x256xf32>
    %89 = stablehlo.reduce(%88 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %90 = stablehlo.broadcast_in_dim %89, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %91 = stablehlo.subtract %88, %90 : tensor<2x256xf32>
    %92 = stablehlo.exponential %91 : tensor<2x256xf32>
    %93 = stablehlo.reduce(%92 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %94 = stablehlo.broadcast_in_dim %93, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %95 = stablehlo.divide %92, %94 : tensor<2x256xf32>
    %96 = stablehlo.reshape %95 : (tensor<2x256xf32>) -> tensor<1x2x256xf32>
    %97 = stablehlo.dot_general %96, %81, batching_dims = [0] x [1], contracting_dims = [2] x [0] : (tensor<1x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x2x4xf32>
    %98 = stablehlo.reshape %97 : (tensor<1x2x4xf32>) -> tensor<2x4xf32>
    %99 = stablehlo.reshape %98 : (tensor<2x4xf32>) -> tensor<8xf32>
    %100 = stablehlo.dot_general %99, %arg9, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %101 = stablehlo.multiply %100, %100 : tensor<8xf32>
    %102 = stablehlo.reduce(%101 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %103 = stablehlo.divide %102, %12 : tensor<f32>
    %104 = stablehlo.add %103, %11 : tensor<f32>
    %105 = stablehlo.rsqrt %104 : tensor<f32>
    %106 = stablehlo.broadcast_in_dim %105, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %107 = stablehlo.multiply %100, %106 : tensor<8xf32>
    %108 = stablehlo.multiply %107, %arg6 : tensor<8xf32>
    %109 = stablehlo.add %18, %108 : tensor<8xf32>
    %110 = stablehlo.multiply %109, %109 : tensor<8xf32>
    %111 = stablehlo.reduce(%110 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %112 = stablehlo.divide %111, %12 : tensor<f32>
    %113 = stablehlo.add %112, %11 : tensor<f32>
    %114 = stablehlo.rsqrt %113 : tensor<f32>
    %115 = stablehlo.broadcast_in_dim %114, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %116 = stablehlo.multiply %109, %115 : tensor<8xf32>
    %117 = stablehlo.multiply %116, %arg15 : tensor<8xf32>
    %118 = stablehlo.dot_general %117, %arg4, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<16x8xf32>) -> tensor<16xf32>
    %119 = stablehlo.dot_general %117, %arg7, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<16x8xf32>) -> tensor<16xf32>
    %120 = stablehlo.negate %118 : tensor<16xf32>
    %121 = stablehlo.exponential %120 : tensor<16xf32>
    %122 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<16xf32>
    %123 = stablehlo.add %122, %121 : tensor<16xf32>
    %124 = stablehlo.divide %122, %123 : tensor<16xf32>
    %125 = stablehlo.multiply %118, %124 : tensor<16xf32>
    %126 = stablehlo.multiply %125, %119 : tensor<16xf32>
    %127 = stablehlo.dot_general %126, %arg3, contracting_dims = [0] x [1] : (tensor<16xf32>, tensor<8x16xf32>) -> tensor<8xf32>
    %128 = stablehlo.multiply %127, %127 : tensor<8xf32>
    %129 = stablehlo.reduce(%128 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %130 = stablehlo.divide %129, %12 : tensor<f32>
    %131 = stablehlo.add %130, %11 : tensor<f32>
    %132 = stablehlo.rsqrt %131 : tensor<f32>
    %133 = stablehlo.broadcast_in_dim %132, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %134 = stablehlo.multiply %127, %133 : tensor<8xf32>
    %135 = stablehlo.multiply %134, %arg16 : tensor<8xf32>
    %136 = stablehlo.add %109, %135 : tensor<8xf32>
    %137 = stablehlo.multiply %136, %136 : tensor<8xf32>
    %138 = stablehlo.reduce(%137 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %139 = stablehlo.divide %138, %12 : tensor<f32>
    %140 = stablehlo.add %139, %11 : tensor<f32>
    %141 = stablehlo.rsqrt %140 : tensor<f32>
    %142 = stablehlo.broadcast_in_dim %141, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %143 = stablehlo.multiply %136, %142 : tensor<8xf32>
    %144 = stablehlo.multiply %143, %arg19 : tensor<8xf32>
    %145 = stablehlo.dot_general %144, %arg24, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %146 = stablehlo.add %145, %arg27 : tensor<8xf32>
    %147 = stablehlo.reshape %146 : (tensor<8xf32>) -> tensor<2x4xf32>
    %148 = stablehlo.dot_general %144, %arg22, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %149 = stablehlo.add %148, %arg26 : tensor<4xf32>
    %150 = stablehlo.reshape %149 : (tensor<4xf32>) -> tensor<1x4xf32>
    %151 = stablehlo.dot_general %144, %arg25, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<4x8xf32>) -> tensor<4xf32>
    %152 = stablehlo.add %151, %arg28 : tensor<4xf32>
    %153 = stablehlo.reshape %152 : (tensor<4xf32>) -> tensor<1x4xf32>
    %154 = stablehlo.slice %147 [0:2, 0:2] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %155 = stablehlo.slice %147 [0:2, 2:4] : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %156 = stablehlo.broadcast_in_dim %20, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %157 = stablehlo.broadcast_in_dim %22, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
    %158 = stablehlo.multiply %154, %156 : tensor<2x2xf32>
    %159 = stablehlo.reshape %154 : (tensor<2x2xf32>) -> tensor<2x1x2xf32>
    %160 = stablehlo.slice %159 [0:2, 0:1, 0:1] : (tensor<2x1x2xf32>) -> tensor<2x1x1xf32>
    %161 = stablehlo.slice %159 [0:2, 0:1, 1:2] : (tensor<2x1x2xf32>) -> tensor<2x1x1xf32>
    %162 = stablehlo.negate %161 : tensor<2x1x1xf32>
    %163 = stablehlo.concatenate %162, %160, dim = 2 : (tensor<2x1x1xf32>, tensor<2x1x1xf32>) -> tensor<2x1x2xf32>
    %164 = stablehlo.reshape %163 : (tensor<2x1x2xf32>) -> tensor<2x2xf32>
    %165 = stablehlo.multiply %164, %157 : tensor<2x2xf32>
    %166 = stablehlo.add %158, %165 : tensor<2x2xf32>
    %167 = stablehlo.concatenate %166, %155, dim = 1 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    %168 = stablehlo.slice %150 [0:1, 0:2] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %169 = stablehlo.slice %150 [0:1, 2:4] : (tensor<1x4xf32>) -> tensor<1x2xf32>
    %170 = stablehlo.broadcast_in_dim %20, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %171 = stablehlo.broadcast_in_dim %22, dims = [1] : (tensor<2xf32>) -> tensor<1x2xf32>
    %172 = stablehlo.multiply %168, %170 : tensor<1x2xf32>
    %173 = stablehlo.reshape %168 : (tensor<1x2xf32>) -> tensor<1x1x2xf32>
    %174 = stablehlo.slice %173 [0:1, 0:1, 0:1] : (tensor<1x1x2xf32>) -> tensor<1x1x1xf32>
    %175 = stablehlo.slice %173 [0:1, 0:1, 1:2] : (tensor<1x1x2xf32>) -> tensor<1x1x1xf32>
    %176 = stablehlo.negate %175 : tensor<1x1x1xf32>
    %177 = stablehlo.concatenate %176, %174, dim = 2 : (tensor<1x1x1xf32>, tensor<1x1x1xf32>) -> tensor<1x1x2xf32>
    %178 = stablehlo.reshape %177 : (tensor<1x1x2xf32>) -> tensor<1x2xf32>
    %179 = stablehlo.multiply %178, %171 : tensor<1x2xf32>
    %180 = stablehlo.add %172, %179 : tensor<1x2xf32>
    %181 = stablehlo.concatenate %180, %169, dim = 1 : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x4xf32>
    %182 = stablehlo.reshape %181 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %183 = stablehlo.dynamic_update_slice %75, %182, %16, %2, %14, %14 : (tensor<2x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x256x1x4xf32>
    %184 = stablehlo.reshape %153 : (tensor<1x4xf32>) -> tensor<1x1x1x4xf32>
    %185 = stablehlo.dynamic_update_slice %77, %184, %16, %2, %14, %14 : (tensor<2x256x1x4xf32>, tensor<1x1x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x256x1x4xf32>
    %186 = stablehlo.slice %183 [1:2, 0:256, 0:1, 0:4] : (tensor<2x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %187 = stablehlo.reshape %186 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %188 = stablehlo.slice %185 [1:2, 0:256, 0:1, 0:4] : (tensor<2x256x1x4xf32>) -> tensor<1x256x1x4xf32>
    %189 = stablehlo.reshape %188 : (tensor<1x256x1x4xf32>) -> tensor<256x1x4xf32>
    %190 = stablehlo.reshape %167 : (tensor<2x4xf32>) -> tensor<1x2x4xf32>
    %191 = stablehlo.dot_general %190, %187, batching_dims = [0] x [1], contracting_dims = [2] x [2] : (tensor<1x2x4xf32>, tensor<256x1x4xf32>) -> tensor<1x2x256xf32>
    %192 = stablehlo.reshape %191 : (tensor<1x2x256xf32>) -> tensor<2x256xf32>
    %193 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<2x256xf32>
    %194 = stablehlo.multiply %192, %193 : tensor<2x256xf32>
    %195 = stablehlo.broadcast_in_dim %28, dims = [1] : (tensor<256xf32>) -> tensor<2x256xf32>
    %196 = stablehlo.add %194, %195 : tensor<2x256xf32>
    %197 = stablehlo.reduce(%196 init: %9) applies stablehlo.maximum across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %198 = stablehlo.broadcast_in_dim %197, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %199 = stablehlo.subtract %196, %198 : tensor<2x256xf32>
    %200 = stablehlo.exponential %199 : tensor<2x256xf32>
    %201 = stablehlo.reduce(%200 init: %7) applies stablehlo.add across dimensions = [1] : (tensor<2x256xf32>, tensor<f32>) -> tensor<2xf32>
    %202 = stablehlo.broadcast_in_dim %201, dims = [0] : (tensor<2xf32>) -> tensor<2x256xf32>
    %203 = stablehlo.divide %200, %202 : tensor<2x256xf32>
    %204 = stablehlo.reshape %203 : (tensor<2x256xf32>) -> tensor<1x2x256xf32>
    %205 = stablehlo.dot_general %204, %189, batching_dims = [0] x [1], contracting_dims = [2] x [0] : (tensor<1x2x256xf32>, tensor<256x1x4xf32>) -> tensor<1x2x4xf32>
    %206 = stablehlo.reshape %205 : (tensor<1x2x4xf32>) -> tensor<2x4xf32>
    %207 = stablehlo.reshape %206 : (tensor<2x4xf32>) -> tensor<8xf32>
    %208 = stablehlo.dot_general %207, %arg23, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8xf32>
    %209 = stablehlo.multiply %208, %208 : tensor<8xf32>
    %210 = stablehlo.reduce(%209 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %211 = stablehlo.divide %210, %12 : tensor<f32>
    %212 = stablehlo.add %211, %11 : tensor<f32>
    %213 = stablehlo.rsqrt %212 : tensor<f32>
    %214 = stablehlo.broadcast_in_dim %213, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %215 = stablehlo.multiply %208, %214 : tensor<8xf32>
    %216 = stablehlo.multiply %215, %arg20 : tensor<8xf32>
    %217 = stablehlo.add %136, %216 : tensor<8xf32>
    %218 = stablehlo.multiply %217, %217 : tensor<8xf32>
    %219 = stablehlo.reduce(%218 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %220 = stablehlo.divide %219, %12 : tensor<f32>
    %221 = stablehlo.add %220, %11 : tensor<f32>
    %222 = stablehlo.rsqrt %221 : tensor<f32>
    %223 = stablehlo.broadcast_in_dim %222, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %224 = stablehlo.multiply %217, %223 : tensor<8xf32>
    %225 = stablehlo.multiply %224, %arg29 : tensor<8xf32>
    %226 = stablehlo.dot_general %225, %arg18, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<16x8xf32>) -> tensor<16xf32>
    %227 = stablehlo.dot_general %225, %arg21, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<16x8xf32>) -> tensor<16xf32>
    %228 = stablehlo.negate %226 : tensor<16xf32>
    %229 = stablehlo.exponential %228 : tensor<16xf32>
    %230 = stablehlo.broadcast_in_dim %8, dims = [] : (tensor<f32>) -> tensor<16xf32>
    %231 = stablehlo.add %230, %229 : tensor<16xf32>
    %232 = stablehlo.divide %230, %231 : tensor<16xf32>
    %233 = stablehlo.multiply %226, %232 : tensor<16xf32>
    %234 = stablehlo.multiply %233, %227 : tensor<16xf32>
    %235 = stablehlo.dot_general %234, %arg17, contracting_dims = [0] x [1] : (tensor<16xf32>, tensor<8x16xf32>) -> tensor<8xf32>
    %236 = stablehlo.multiply %235, %235 : tensor<8xf32>
    %237 = stablehlo.reduce(%236 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %238 = stablehlo.divide %237, %12 : tensor<f32>
    %239 = stablehlo.add %238, %11 : tensor<f32>
    %240 = stablehlo.rsqrt %239 : tensor<f32>
    %241 = stablehlo.broadcast_in_dim %240, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %242 = stablehlo.multiply %235, %241 : tensor<8xf32>
    %243 = stablehlo.multiply %242, %arg30 : tensor<8xf32>
    %244 = stablehlo.add %217, %243 : tensor<8xf32>
    %245 = stablehlo.multiply %244, %244 : tensor<8xf32>
    %246 = stablehlo.reduce(%245 init: %7) applies stablehlo.add across dimensions = [0] : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    %247 = stablehlo.divide %246, %12 : tensor<f32>
    %248 = stablehlo.add %247, %11 : tensor<f32>
    %249 = stablehlo.rsqrt %248 : tensor<f32>
    %250 = stablehlo.broadcast_in_dim %249, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %251 = stablehlo.multiply %244, %250 : tensor<8xf32>
    %252 = stablehlo.multiply %251, %arg1 : tensor<8xf32>
    %253 = stablehlo.dot_general %252, %arg2, contracting_dims = [0] x [1] : (tensor<8xf32>, tensor<10x8xf32>) -> tensor<10xf32>
    %254 = stablehlo.constant dense<0> : tensor<i32>
    %255 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %256 = stablehlo.iota dim = 0 : tensor<10xi32>
    %257:2 = stablehlo.reduce(%253 init: %255), (%256 init: %254) across dimensions = [0] : (tensor<10xf32>, tensor<10xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%amv_l: tensor<f32>, %amv_r: tensor<f32>) (%ami_l: tensor<i32>, %ami_r: tensor<i32>) {
      %258 = stablehlo.compare GT, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %259 = stablehlo.compare NE, %amv_l, %amv_l, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %260 = stablehlo.or %258, %259 : tensor<i1>
      %261 = stablehlo.compare EQ, %amv_l, %amv_r, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %262 = stablehlo.compare LT, %ami_l, %ami_r, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %263 = stablehlo.and %261, %262 : tensor<i1>
      %264 = stablehlo.or %260, %263 : tensor<i1>
      %265 = stablehlo.select %260, %amv_l, %amv_r : tensor<i1>, tensor<f32>
      %266 = stablehlo.select %264, %ami_l, %ami_r : tensor<i1>, tensor<i32>
      stablehlo.return %265, %266 : tensor<f32>, tensor<i32>
    }
    util.global.store %183, @kcache : tensor<2x256x1x4xf32>
    util.global.store %185, @vcache : tensor<2x256x1x4xf32>
    return %257#1 : tensor<i32>
  }
  func.func public @kv_import(%k: tensor<2x256x1x4xf32>, %v: tensor<2x256x1x4xf32>) {
    util.global.store %k, @kcache : tensor<2x256x1x4xf32>
    util.global.store %v, @vcache : tensor<2x256x1x4xf32>
    return
  }
  func.func public @scalar_inputs() {
    return
  }
}
