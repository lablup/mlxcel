# PR #4573 — GPT-OSS용 grouped MXFP4 전문가 연산

**날짜**: 2026-12-28

**상태**: 이슈 구현 범위 완료, 더 넓은 epic 인수 검증을 기다리는 draft

**언어**: C++, CUDA, Rust, Markdown

**위험도**: 높음(새 양자화 연산, 라우팅 GPU 실행, 모델 디스패치)

## 요약

PR #4573은 GPT-OSS 전문가를 위한 네이티브 grouped MXFP4 W4A4 projection을 추가한다. 정렬된 라우팅 활성값을 group-32 E2M1/UE8M0 형식으로 동적 양자화하고, 체크포인트의 packed weight는 제자리에 둔 채 device에서 전문가 문제 테이블을 만든 다음 CUTLASS pointer-array grouped GEMM을 실행한다. `MLXCEL_FP4_MODE=w4a4`를 명시한 경우에만 사용하며 `auto`, 강제 W4A16, 미지원 shape, 미지원 device, 비연속 expert bank는 기존 `gather_qmm` 동작을 유지한다.

모델은 gate/up/down 전문가 bias, clamp와 alpha가 적용된 SwiGLU, down projection, unsorting, routing weight를 기존 순서대로 계속 적용한다. Affine attention과 MX가 아닌 projection은 변경하지 않았다. GB10 증거는 grouped projection, 반복 launch 안전성, 전체 GPT-OSS 20B와 120B 실행, teacher-forced W4A16 비교를 검증한다. 처리량은 더 넓은 epic 인수 검증 배치에 남아 있다.

## 1. 문제

GPT-OSS는 라우팅 전문가 가중치를 MXFP4로 저장하지만 weight-only 활성값 metadata를 선언한다. 변경 전에는 W4A4 실험을 명시해도 W4A16 `gather_qmm`을 계속 사용했다. Dense MX 커널만 재사용해서는 충분하지 않다. 라우팅 실행은 각 group-32 scale plane에 대응하는 전문가를 보존하고, 빈 전문가와 매우 편향된 배치를 처리하며, route count를 host로 읽지 않고 narrow decode를 지원해야 하기 때문이다.

정식 GPT-OSS 20B의 전문가 너비 2880은 MX group 경계에는 맞지만 128의 배수는 아니다. 올바른 구현은 모델의 per-expert bias와 커스텀 SwiGLU 순서도 보존해야 하며, 이를 표현하지 못하는 fused epilogue에 숨기면 안 된다.

## 2. 변경 사항

| 영역 | 변경 |
|---|---|
| 라우팅 레이아웃 | 정렬된 expert ID를 device에서 한 번 순회하여 빈 전문가를 포함한 row count, compact offset, 128-row padded activation offset을 만든다. |
| 활성값 packing | BF16/F16을 group-32 E2M1 값과 CUTLASS tiled layout의 UE8M0 scale로 동적 MXFP4 packing한다. Packing 전에 K tail과 padded expert row를 포함한 전체 물리 scale plane을 device에서 초기화한다. |
| 네이티브 GEMM | 정확한 Blackwell target image가 컴파일된 경우에만 선택하는 SM100/SM120 CUTLASS grouped 구성을 추가했다. 출력 너비는 8의 배수, K는 32의 배수를 허용하여 2880 residue를 지원한다. |
| Device table | 문제 shape, 피연산자 pointer, scale layout, stride, workspace 초기화를 device에서 기록한다. 라우팅 metadata를 host에 동기화하지 않는다. |
| 메모리 동작 | Packed expert weight를 제자리에서 참조한다. 비연속 bank는 구성 전에 거부하며 tiled weight scale은 device와 원본 buffer identity별로 한 번 변환해 캐시한다. |
| 모델 디스패치 | Narrow decode를 포함하여 eligible explicit W4A4 projection에서 GPT-OSS의 기존 device sort를 강제한다. `auto`는 W4A16을 유지한다. |
| 의미 보존 | Gate/up/down bias는 공통 post-projection helper를 사용한다. SwiGLU clamp, alpha, 인자 순서, down projection, unsorting, routing reduction은 별도 모델 graph 연산으로 유지한다. |
| 증거 | 명시적 per-expert dequantized oracle, 정책 테스트, launch 전 shape 거부, bias permutation 테스트, clamp 경계 assertion, trace site, 실행 문서를 추가했다. |

초기 구현 커밋은 `248ca43f4`이며 이후 review 커밋은 route 검증, allocation 산술, 반복 launch scale 초기화를 강화했다.

## 3. 기술적 결정

### 라우팅 metadata와 CUTLASS setup을 device에 유지

정렬된 ID vector를 CUDA kernel이 직접 소비한다. 첫 커널은 전문가 count와 offset을 만들고, 두 번째 setup 커널은 CUTLASS workspace를 초기화하면서 grouped 문제 shape, pointer, stride, tiled-scale layout을 기록한다. MLX command graph는 두 node 모두에 공유 workspace를 선언하므로 host에서 count를 읽거나 동기화하지 않고도 setup과 GEMM 순서를 보장한다.

### 전체 물리 activation-scale plane 초기화

GPT-OSS 20B의 K=2880은 90개 논리 group-32 scale에 해당한다. CUTLASS tiled layout은 물리 row마다 92 scale byte를 사용하므로 논리 group만 기록하면 tail 2 byte와 모든 padded expert row가 allocator 상태에 의존한다. 재사용된 `0xff` UE8M0 tail은 packed data nibble이 0이어도 다음 chunk를 non-finite로 만들 수 있다. Quantization graph는 이제 전체 scale allocation을 CUDA kernel로 지우고 packing의 input/output dependency로 이 buffer를 선언한다. Host read나 synchronization을 추가하지 않으며 다른 stride를 만들지 않고 CUTLASS의 92-byte layout을 유지한다.

### 활성값을 fuse하지 않고 모델 의미 보존

GPT-OSS는 모든 projection에 checkpoint expert bias가 있고 clamp를 포함한 SwiGLU를 사용한다. Grouped primitive는 projection 하나만 구현한다. 기존 모델 graph가 up과 gate projection을 따로 계산하고 각각 bias를 적용한 뒤 원래 clamp 이후 `(linear + 1) * gate * sigmoid(alpha * gate)`를 평가하며, 이어서 down projection과 routing reduction을 실행한다. 따라서 epilogue가 checkpoint 연산을 조용히 변경하는 문제를 피한다.

### Group에 맞는 residue shape를 허용하고 launch 전에 fallback

Grouped 구성은 dense 커널의 128 x 128 제한을 그대로 물려받지 않고 N은 8의 배수, K는 32의 배수를 허용한다. Rust와 C++이 같은 shape 검사를 적용한다. 지원하지 않는 유효 tensor는 custom primitive를 launch하기 전에 graph 구성 단계에서 `gather_qmm`으로 돌아간다.

### W4A4는 명시적으로만 선택

공유 정책은 weight-only routed MXFP4 plane을 `auto`에서 W4A16으로 해석하며 명시적인 요청에서만 W4A4로 해석한다. 전체 체크포인트 품질과 처리량 증거는 epic 인수 검증 배치의 책임이므로 이 PR은 자동 heuristic이나 새 기본값을 추가하지 않는다.

## 4. 검증 결과

모든 GPU 명령은 NVIDIA GB10, compute capability 12.1에서 `gpu-lock`으로 실행했다.

- `MLX_CUDA_ARCHITECTURES=121`, `CARGO_TARGET_DIR=/tmp/target-4543`을 사용한 지정 CUDA test-fast no-run 빌드가 통과했다.
- Grouped oracle은 1-row decode, 빈 전문가가 있는 route, 195-row 편향/chunked route에서 통과했다. Fixture는 독립적으로 scale을 바꾼 네 전문가 plane, 반복 ID, N=160, K=288을 사용하여 GPT-OSS 20B와 같은 group-valid residue 종류를 검증했다.
- 명시적 per-expert reference는 선택된 각 전문가 weight를 dequantize하고 대응하는 활성값 row를 FP32로 곱한 뒤 grouped 결과와 비교했다. 모든 경우가 미리 정한 relative-L2 한계 0.35 아래였다.
- 실행 trace는 fallback 없이 `format=mxfp4`, `op=routed_moe`, `effective_mode=w4a4`, `device=sm_121`, `kernel=mxfp4_cutlass_grouped_gemm`을 보고했다.
- 정책 테스트는 `auto`와 강제 W4A16이 W4A16을 유지하고 강제 W4A4만 네이티브 routed capability를 선택함을 증명했다.
- 잘못된 너비 테스트는 8로 나누어지지 않는 출력 너비를 네이티브 launch 전에 거부했다.
- Route hardening 테스트는 먼저 유효하게 정렬된 ID가 0이 아닌 결과를 만드는지 확인한 뒤, 범위를 벗어난 vector와 내림차순 vector가 모두 bit-identical zero buffer를 반환함을 증명했다. 검증과 fail-closed 초기화는 device에 남아 host synchronization을 추가하지 않는다.
- GPT-OSS 너비 regression은 N=K=2880을 사용하고 세 번의 launch 전에 정확히 384 x 92 크기의 scale allocation을 `0xff`로 오염시킨 뒤, 모든 결과가 finite이고 allocator 재사용에서도 byte-identical인지 확인한다. 마지막 locked `grouped_mxfp4_` filter는 test thread 하나로 집중 테스트 네 개를 모두 통과했다.
- 수정 전 실제 GPT-OSS 20B 실행은 chunk 0을 완료했지만 chunk 1 position 0에서 non-finite NLL을 보고했다. 전체 plane 초기화 후 세 개의 독립 process가 각각 512 position짜리 chunk 2개를 grouped W4A4 trace로 완료했고 1,024개의 finite position과 byte-identical TSV를 생성했다. 수정된 chunk 0도 수정 전 유효한 chunk 0과 byte-identical했다.
- 상위 인수 비교는 TF32를 끄고 같은 512 x 2 top-8 corpus를 강제 W4A16과 비교했다. Top-1은 1,024개 중 134개가 달랐고 reference gap이 2 이상인 439개 position 중 1개가 뒤집혔으며 최대 gap은 2.312였고 두 trace 모두 non-finite 값은 없었다.
- GPT-OSS 120B도 같은 protocol을 통과했다. 강제 W4A4는 top-1 token 1,024개 중 64개가 달랐고 474개 decided position 중 1개가 뒤집혔으며 최대 gap은 2.625였다. 20B와 120B automatic-mode control은 모두 1,024개 중 flip이 0개였고, 두 강제 실행 모두 fallback이나 non-finite 값 없이 `mxfp4_cutlass_grouped_gemm`을 trace했다.
- Bias 테스트는 독립적으로 다른 전문가 plane과 반복되는 비자명 ID permutation을 사용한다. SwiGLU 테스트는 음수, 내부, 상한 clamp 입력을 포함하며 BF16/F16 dtype 보존과 선언된 alpha 수식을 확인한다. 이 모델 package 테스트는 커밋했지만 의도적으로 좁은 core-only 로컬 빌드에서는 실행하지 않았다.
- `cargo fmt --all -- --check`, `make verify-kernel-dtype-keys`, `git diff --check`, `python3 scripts/ci/check_cross_repo_refs.py`가 통과했다.

개발 중 실패는 유용한 진단 증거였다. 첫 수치 실행은 command graph가 device table workspace를 setup과 GEMM 양쪽의 dependency로 선언하지 않아 0을 반환했으며, 각 node에 workspace를 선언하여 순서를 복구했다. 그 뒤 실제 두 chunk 실행이 allocator에 의존하는 물리 scale padding을 드러냈고 전체 plane clear와 정확한 너비의 poison regression으로 해결했다.

## 5. 성능과 정확성 영향

명시적으로 W4A4를 요청하면 routed MXFP4 전문가 projection을 더 높은 정밀도의 활성값으로 실행할 필요가 없어졌다. 라우팅된 활성값 row만 packing한다. Expert weight는 hot path에서 복사하거나 dequantize하지 않고 더 작은 scale plane만 한 번 tiled 변환하여 캐시한다. Route count와 pointer table은 device에 유지한다.

End-to-end 성능을 주장하지 않는다. 새 연산에는 narrow explicit-W4A4 decode의 sorting, activation packing, 한 번의 device-side scale-plane clear, padded expert row, device-table setup이 포함된다. 실제 효과는 실제 route 분포의 처리량 실행에서 계속 측정해야 한다. 정확성 증거는 이제 중간 grouped projection, 반복 가능한 실제 20B 실행, 상위 teacher-forced 20B와 120B 비교를 포함한다.

## 6. 위험과 후속 작업

- 런타임 실행은 GB10/SM121에서만 검증했다. 등록된 다른 Blackwell target은 이 worktree에서 실행하지 않았다.
- GPT-OSS 20B는 반복 가능한 실제 체크포인트 trace 세 번을 완료했고 20B와 120B는 W4A16 비교를 완료했다. 처리량 인수 검증은 이 이슈 worktree 범위 밖에 남아 있다.
- Grouped table은 빈 group을 포함하여 전문가마다 entry 하나를 예약한다. Oracle은 SM121 CUTLASS가 빈 전문가 shape를 허용함을 증명하지만 다른 target family는 하드웨어 검증이 필요하다.
- Weight-scale tiling은 첫 평가에서 전체 scale plane을 한 번 변환하고 캐시한다. Packed weight와 라우팅 metadata는 host나 선택된 expert bank로 복사하지 않는다.
- Public primitive dimension은 64-bit padding 연산으로 검사한다. Tiled scale plane, activation buffer, CUTLASS workspace가 지원하는 int32 경계를 넘으면 narrowing allocation 전에 거부한다.
- PR은 의도적으로 draft와 explicit-only 상태를 유지한다. W4A4를 자동 기본값으로 만들지 않는다.

관련 작업: 이슈 #4543, epic #4534, dense MXFP4 PR #4570, routed NVFP4 이슈 #4542, 전체 체크포인트 인수 검증 이슈 #4548.

## 7. 체크리스트

- [x] 네이티브 grouped MXFP4 projection 구현
- [x] 빈/반복/narrow/편향 route를 GPU oracle으로 검증
- [x] 미지원 너비를 launch 전에 거부
- [x] `auto`는 weight-only W4A16 유지
- [x] 모델 graph에서 expert bias와 SwiGLU 순서 보존
- [x] CUTLASS 출처와 실행 문서 갱신
- [x] GB10 빌드, 집중 테스트, 포맷, 저장소 검사 기록
- [x] GPT-OSS 20B 실제 체크포인트 반복 trace와 최종 reduction 품질 비교
- [x] GPT-OSS 120B 실제 체크포인트 trace와 최종 reduction 품질 비교
- [ ] GPT-OSS 20B와 120B 처리량 인수 검증(epic 인수 검증)
