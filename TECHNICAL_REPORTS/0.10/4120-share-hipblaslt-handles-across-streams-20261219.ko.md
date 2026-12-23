# 기술 보고서: PR #4120 - hipBLASLt matmul 핸들을 최대 64개 스트림이 공유

**작성일**: 2026-12-19
**상태**: 완료 (#4117 종료)
**언어**: C++ (ROCm 오버레이), Rust, Markdown
**위험도**: 중간 (ROCm의 모든 hipBLASLt GEMM이 바뀐 코드에서 핸들을 받음)

## 요약

PR #4089는 스트림마다 hipBLASLt 핸들을 따로 주었다. 핸들 하나를 공유하면 긴 테스트 바이너리에서 Stream-K 플래그 영역이 바닥나고, 그 뒤 GEMM이 `HIPBLAS_STATUS_INTERNAL_ERROR`로 실패했기 때문이다. 그런데 핸들 하나가 장치 메모리 34 MiB를 차지하고 해제되지 않아서, mlxcel-core lib 테스트 바이너리 전체 실행에서 핸들 50개(약 1.7 GiB)가 남았다. 이 호스트는 CPU와 GPU가 30 GiB를 함께 쓴다. 이제 스트림은 공유 핸들의 자리를 하나 받고, 핸들 하나에 자리가 64개다. 같은 바이너리가 핸들 2개로 끝난다. 서버와 디코드 처리량은 그대로다.

## 1. 문제 정의

설치된 hipBLASLt 1.4는 호스트에 소스가 없는 로컬 빌드라서, 슬롯 동작은 소스를 읽지 않고 측정했다.

- 핸들 하나로 새 스트림(살아 있는 상태)마다 bf16 GEMM을 하나씩 돌리는 hipcc 프로브는 여러 shape에서 65번째 스트림에서 status 6으로 실패한다. Stream-K가 아닌 커널(`SK0`)도 똑같이 실패한다. `rocblaslt_matmul_impl`이 모든 matmul마다 슬롯을 잡는다.
- 디스어셈블리를 보면 핸들 안에 `hipStream_t` 값을 키로 하는 64칸 테이블이 있고, `lock cmpxchg`로 칸을 잡으며 비우지 않는다. 파괴된 스트림의 값이 재사용되면 예전 칸을 다시 쓴다. 생성 후 파괴를 반복하는 루프가 실패하지 않은 것, 그리고 살아 있는 스트림 수가 많을 때만 버그가 드러난 것이 이 때문이다.
- `hipblasLtCreate`는 고정 크기 `hipMalloc`을 두 번 한다. 25 MiB(커널 실행에 전달)와 8 MiB(128 KiB 플래그 영역 64개)다. 둘 다 즉시값이라 설정이나 환경 변수로 줄일 수 없다.

## 2. 기술적 선택과 그 이유

| 주제 | 결정 |
|---|---|
| 공유 단위 | 핸들 하나에 스트림 최대 `kStreamsPerHandle = 64`개. 측정한 슬롯 수를 그대로 쓰고 일부만 쓰지 않는다. 자리를 받은 핸들의 matmul은 모두 그 자리의 스트림을 넘기므로, 자리 수는 사용 중인 슬롯 수를 과대평가할 수만 있다 |
| 자리 재사용 | 하지 않는다. 해제된 스트림의 슬롯은 hipBLASLt 안에서 계속 소모된 상태이므로 자리는 영구히 센다. 빈 자리는 열린 핸들에만 있다 |
| 해제 | 가득 찬 핸들은 마지막 스트림이 해제될 때 파괴한다. 각 스트림은 자리를 반납하기 전에 drain한다(리뷰 수정 55f8f200a). 반납을 먼저 하면 동시에 진행된 다른 해제가, 다른 스트림에 GEMM이 아직 대기 중인 핸들을 파괴할 수 있었다 |
| 워크스페이스 | 여전히 스트림마다 하나. 동시에 도는 GEMM이 스크래치를 공유하면 안 된다 |
| 생성 실패 | 이전처럼 자리 없이 장치 핸들로 대체한다 |
| 진단 | `MLX_ROCM_HIPBLASLT_STREAMS_PER_HANDLE`(1..4096)로 자리 수를 바꿀 수 있고, 64를 넘으면 경고를 한 번 출력한다. `hipblaslt_handle_stats()`(생성, 파괴, 배정된 스트림, 생성 실패, matmul 실패)는 Rust에서 `mlxcel_core::rocm_hipblaslt_handles::handle_stats`로 읽는다 |

채택하지 않은 방법: 락을 피하려고 스레드별로 핸들을 캐시하는 것. `hipStream_t` 값이 재사용되면 캐시가 해제된 핸들을 가리킨다. GEMM마다 락과 맵 조회를 하는 비용은 main과 같다.

부수 발견: 핸들 슬롯이 바닥나면 `matmul.cpp`의 dense 호출부가 예외를 잡고 GEMM을 rocBLAS로 다시 돌린다. 그래서 출력은 맞고 속도만 떨어진다. 슬롯 고갈은 새 `matmul_failures` 카운터에만 나타나고, 테스트가 이 값을 확인한다.

## 3. 검증

- `tests/rocm_hipblaslt_stream_slots.rs`, 각 케이스는 새 자식 프로세스에서 실행한다. 살아 있는 스트림 136개에서 결과를 확인한 GEMM, 실패한 matmul 없음, 핸들 정확히 3개. 핸들당 자리 65개로 설정하면 65번째 스트림에서 hipBLASLt GEMM 실패가 기록되어야 하며, 이것으로 실제 슬롯 수보다 큰 자리 수를 테스트가 잡는다는 것을 보인다. `clear_streams`를 거친 해제 경로는 가득 찬 핸들을 파괴하고 열린 핸들은 남긴다.
- mlxcel-core lib 바이너리 전체를 LD_PRELOAD `hipblasLtCreate`/`hipblasLtDestroy` 카운터로 실행: 이전 생성 50개, 최대 동시 50개. 이후 2개, 2개.
- 보안 점검 프로브: 핸들 하나를 동시 스트림 4개에서 사용, bf16 shape 7개의 상위 알고리즘 10개, 출력 2240개가 모두 CPU 참조값과 일치.
- 처리량, release 빌드, qwen3-8b-4bit: `mlxcel-server --parallel 4`, 요청 24개씩 3번, 전후 모두 웨이브당 22.5초. 단일 스트림 512토큰 디코드는 이전 44.39 tok/s, 이후 44.22 tok/s(번갈아 4회씩, 범위가 겹침). 기준 바이너리는 main의 최근 커밋 23개 이전 트리다.
- 로컬 ROCm 게이트(호스팅 CI 중단 중): 정적 검사, `-D warnings` workspace clippy, GPU smoke, 모든 workspace 테스트 바이너리를 `--test-threads=1`로 청크 실행, 실패 0. 한 청크가 `raon_dflash2::tests_mixed`의 알려진 `gather_rows_kernel` 메모리 폴트(#4118)로 중단됐다. 그 테스트는 단독으로 통과하고, 그 뒤 25개 테스트는 다시 실행해 통과했다.

## 4. 알려진 한계

- 슬롯 수와 버퍼 크기는 이 호스트의 hipBLASLt 1.4 빌드 기준이다. 슬롯 수가 다른 빌드에서는 65자리 테스트가 실패하며, 그때 `kStreamsPerHandle`을 바꿔야 한다.
- 해제 경로는 `clear_streams`로만 도달한다. 평소에는 command encoder가 프로세스가 끝날 때까지 살아 있다.
- `hipblasLtCreate`가 계속 실패하는 동안에는 자리 없는 스트림의 GEMM마다 `g_sh_mutex` 안에서 생성을 다시 시도한다(main과 동일).
- 25 MiB 버퍼의 원래 용도(아마 GSU synchronizer)는 추정이다.
