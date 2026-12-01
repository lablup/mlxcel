# Technical Report: PR #3622 - test(xla): validate Phase 4 families on IREE-CUDA

**작성일**: 2026-12-01
**리뷰어**: -
**상태**: 완료 (검증 단위, PR 열림, #3357 종료)
**언어**: Python, Bash (측정 도구), Rust 변경 없음
**위험도**: Low

---

## 요약

이 PR은 GB10 호스트의 IREE CUDA HAL에서 Phase 4 순환 계열 다섯 개를 검증한다: Qwen3.5-0.8B, 합성 Qwen3-Next, 합성 Kimi-Linear, RWKV7 0.1B, RecurrentGemma-2B. 다섯 개 모두 token-exact와 serve reference-exact 게이트를 통과했고, gated delta-rule 프로브는 두 gate 모드에서 11/11 케이스를 통과했으며 최악 max-abs는 5e-5 허용치 대비 7.75e-7이다. 캐시 없이 컴파일한 production dispatch 파일 2,326개 중 `iree_linalg_ext.scatter`를 포함한 파일은 없다. lowering 수정이 필요하지 않았으므로 이 PR은 Rust 변경을 전혀 포함하지 않는다. 들어가는 것은 측정 도구, `FINDINGS_ssm.md`의 CUDA 절, 그리고 `spike/openxla/cuda_phase4_reference/` 아래에 커밋된 증거뿐이다.

---

## 1. 문제 정의

### 1.1 배경

에픽 #564는 OpenXLA/IREE 백엔드를 SSM, 하이브리드, MoE, gated delta-rule 작업까지 끌고 왔다. 앞선 단위들은 이미 CUDA에서 실행된 적이 있다(Mamba2 스캔은 `#3342`, Phase 3 하이브리드는 `#3350`, packed MoE expert bank는 `#3585`). `#3585`는 CUDA에서만 나타나는 실제 결함, 즉 grouped sigmoid 라우터의 부호 있는 i32 reduction 버그를 찾아 고쳤다. selective scan 대신 행렬값 delta rule을 쓰는 Phase 4 계열은 `llvm-cpu`와 `hip` 게이트만 있고 CUDA 증거가 전혀 없었다.

이슈 #3357은 바로 그 증거를 요구했다. 모든 Phase 4 계열을 CUDA HAL에서 같은 `validate_arch` 게이트로 돌리고, delta 프로브를 두 gate 모드에서 실행하고, production 그래프가 `scatter` 없이 lowering되는지 확인하는 것이다. 이 단위는 #3352에서 넘어온 특정 우려도 물려받았다. chunked delta rule에는 고정 64단계 forward substitution이 있고, 이슈는 그 그래프가 capacity 4096에서 CUDA에서도 컴파일되는지 물었다.

### 1.2 기존 문제점

- **Phase 4 계열의 CUDA 실행 증거 없음**: Qwen3.5, Qwen3-Next, Kimi-Linear, RWKV7, RecurrentGemma는 `local-task`와 `hip`에서만 증명되어 있었다.
- **delta lowering이 `llvm-cpu`와 `rocm`에서만 측정됨**: #3352의 lowering 표에는 CUDA 행이 없었고, GB10에서 실제로 출시되는 백엔드만 컴파일 시간 데이터가 없었다.
- **production CUDA dump에 대한 scatter 감사 없음**: 앞선 단위들은 dispatch 개수만 셌고 dispatch 안에 `iree_linalg_ext.scatter`가 있는지는 세지 않았으므로, scatter를 쓰는 lowering이 token-exact 게이트를 통과해도 눈에 띄지 않을 수 있었다.
- **oracle 가용성 불균일**: Kimi-Linear와 RWKV7은 CPU에서 돌릴 수 있는 HF 레퍼런스가 없어 mlxcel 자체 MLX eager 모델을 쓴다. RecurrentGemma는 이 계정에서 gated 라이선스가 수락되어 실제 체크포인트를 여기서 실행할 수 있었다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|------------|
| Phase 4 계열이 production CUDA에서 조용히 실패하거나 발산 | High | 이 게이트가 없으면 Medium |
| scatter를 쓰는 lowering이 정확성은 통과하지만 GPU 성능을 갉아먹음 | Medium | Medium |
| 64단계 delta substitution이 CUDA에서 capacity-4096 컴파일을 비현실적으로 만듦 | Medium | Low, 이제 측정됨 |
| CUDA를 고치려는 lowering 수정이 ROCm을 회귀시킴 | High | Low, lowering을 바꾸지 않아 회피 |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

이 단위는 로컬 체크포인트와 로컬 oracle만 실행하며 네트워크, 입력 파싱, 인증 표면을 추가하지 않는다. 보안과 인접한 유일한 결정은 라이선스다. `google/recurrentgemma-2b`는 gated이고 이 계정에서 라이선스가 수락되어 대체물이 아니라 실제 체크포인트를 썼다. 체크포인트 바이트나 라이선스 자료는 커밋되지 않는다. 증거 디렉터리에는 로그, 타이밍, oracle continuation만 들어간다.

### 2.2 성능 관점

B=1(순차 기준선)과 B=4(배치) 처리량, 같은 8개 요청(170 토큰)에 대한 generation만 측정한 값이며 커밋된 `validate_arch` 로그에서 가져왔다:

| 계열 | 체크포인트 | B=1 tok/s | B=4 tok/s | 배치/순차 |
|---|---|---|---|---|
| Qwen3.5 | `Qwen/Qwen3.5-0.8B` @ `2fc06364` | 26.5 | 25.1 | 0.9x |
| Qwen3-Next | 합성 tiny | 453.2 | 476.2 | 1.1x |
| Kimi-Linear | 합성 tiny (MLX oracle) | 563.6 | 621.0 | 1.1x |
| RWKV7 | `fla-hub/rwkv7-0.1B-g1` @ `7450ee04` | 50.7 | 59.8 | 1.2x |
| RecurrentGemma | `google/recurrentgemma-2b` @ `3620f4ca` | 10.5 | 8.1 | 0.8x |

작은 순환 그래프에서는 CUDA에서 배치가 이득이고 RecurrentGemma-2B에서는 손해다. 실제 Qwen3.5-0.8B 체크포인트에서 CUDA는 앞선 단위가 기록한 hip 측정치와 대등하다. 순차 26.5 대 29.4 tok/s, B=4에서 25.1 대 18.0 tok/s이므로, 배치가 hip에서 손해(0.6x)인 반면 CUDA에서는 이득(0.9x)이다. tiny 합성과 0.1B 계열에서 CUDA decode는 hip보다 느리다(Kimi-Linear B=4에서 621 대 2115 tok/s, RWKV7 59.8 대 85.4, Qwen3-Next 476 대 hip `--maxcap 12`의 1906). 이는 순환 수학이 아니라 작은 그래프의 launch 경로를 따른다.

capacity 256에서 모듈당 캐시 없는 컴파일 시간이며, dump wrapper가 측정하므로 dump 오버헤드를 포함한다:

| 계열 | prefill | decode | prefill_logits | decode_ragged_logits B=4 |
|------|--------:|-------:|---------------:|-------------------------:|
| Qwen3.5 | 20.6 | 5.4 | 21.2 | 7.1 |
| Qwen3-Next | 7.1 | 2.6 | 7.1 | 4.7 |
| Kimi-Linear | 16.7 | 3.5 | 9.5 | 4.0 |
| RWKV7 | 16.8 | 4.5 | 17.5 | 4.6 |
| RecurrentGemma | 11.8 | 8.4 | 13.8 | 15.9 |

capacity 256과 4096에서 CUDA delta lowering, 캐시 없이, tiny 프로브 차원:

| gate | capacity | ops | dispatches | 컴파일 s / peak RSS MiB | transient MiB | 오차 |
|------|---------:|----:|-----------:|-------------------------:|--------------:|------:|
| scalar | 256 | 597 | 115 | 3.81 / 184.2 | 1.0 | 5.96e-7 |
| per_channel | 256 | 601 | 116 | 2.20 / 188.0 | 6.7 | 3.87e-7 |
| scalar | 4096 | 1917 | 475 | 17.61 / 327.1 | 15.3 | 2.32e-6 |
| per_channel | 4096 | 1921 | 476 | 22.02 / 323.0 | 107.2 | 8.34e-7 |

이슈가 컴파일 위험으로 지목한 64단계 substitution은 문제가 되지 않는다. capacity-4096 그래프는 CUDA에서 17.6에서 22.0초에 컴파일되며, `llvm-cpu`(22.0에서 24.6초)와 비슷하고 ROCm(6.4에서 6.6초)보다 훨씬 느리다. op와 dispatch 개수는 타깃 독립적이며 앞선 표와 일치하고, CUDA transient 계획도 다른 백엔드의 계획과 같다.

### 2.3 호환성/의존성 관점

- **호환성 파괴**: 없음. production에 인접한 유일한 변경은 추가적이다. `delta_lowering_measure.py`가 `cuda` 타깃과 `device_target` 매핑을 얻고, `llvm-cpu`와 `rocm` 경로는 그대로 둔다.
- **새 의존성**: 없음. 고정된 IREE `3.12.0rc20260721`(`@ dc9601f8`, LLVM 24.0.0git), 기존 `spike/openxla/.venv`(torch 2.12.1+cpu, transformers 5.12.1), 기존 `gpu-lock`과 `validate_arch.sh`를 쓴다.
- **호환 환경**: NVIDIA GB10, `sm_121`, 드라이버 580.178.04, 커널 7.0.0-1019-nvidia, 121 GiB 통합 메모리, base commit `fc4a1a2be`. ROCm 게이트와 등록된 golden은 건드리지 않는다. 이것이 lowering 변경을 넣지 않는 이유다.

### 2.4 코드 품질 관점

- **테스트 커버리지**: structural byte-exact 사전 게이트를 락 없이 한 번 실행했고(`cargo test -p mlxcel-xla --lib validation::tests`, 10 passed, 0 failed), 네 개 contract 게이트 `verify-env-var-docs`, `verify-used-by`, `verify-versions`, `verify-kernel-dtype-keys`가 통과한다.
- **코드 복잡도**: 새로 만들거나 바꾼 네 스크립트는 작고 단일 목적이다. 컴파일 wrapper, scatter 카운터, 게이트 드라이버, 기존 lowering 도구의 `cuda` 타깃이다.
- **기술 부채**: production 코드에서는 변화 없음. 이 단위는 별도 하네스를 만들지 않고 `validate_arch.sh`를 재사용하므로, CUDA 증거가 앞선 계열들과 같은 게이트 경로를 탄다.

---

## 3. 기술적 선택과 그 이유

### 3.1 lowering 변경이 아니라 증거를 넣는다

**컨텍스트:** 이 단위는 CUDA 실패가 나오면 emitter나 lowering을 바꿀 수도 있었다. 그러나 대응할 실패가 없었다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| 실행되지 않은 경로를 미리 피하려고 lowering을 바꾼다 | 도움이 될 수도 있음 | 필요하다는 증거가 없고, ROCm 회귀와 golden 무효화 위험 |
| **선택: 먼저 측정하고 도구와 증거만 넣는다** | production 위험 없음, ROCm과 golden 불변, 향후 실패에 기준선 제공 | 재현 가능하고 완전해야 하므로 산출물 집합이 큼 |

**선택 이유:** 다섯 계열 모두 수정 없이 CUDA 타깃으로 컴파일되고 실행됐고, delta 프로브는 두 모드에서 통과했으며, production dump 어디에도 `scatter`가 없었다. 이를 정당화할 실패 테스트가 없는 변경은 추측일 뿐이고, 측정된 이득 없이 회귀 표면을 넓힌다.

**트레이드오프:** PR은 바이트 기준으로 크지만(107 파일, +7,964 / -11) 거의 전부 로그, JSON, oracle 데이터다. diff 통계만 보는 독자는 코드 변경으로 오해할 수 있으므로 아래 변경 요약에서 구분을 명시한다.

### 3.2 전달 wrapper 뒤에서 캐시 없는 컴파일

**컨텍스트:** 모든 모듈을 새로 컴파일해야만 컴파일 시간이 의미가 있고, scatter 감사에는 직접 만든 프로브가 아니라 production 그래프의 executable source가 필요하다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| 따뜻한 캐시의 시간을 잰다 | 실행이 빠름 | 캐시 적중을 재는 것이지 컴파일 시간이 아님 |
| dump용 별도 프로브 그래프를 만든다 | 단순함 | production이 실제로 컴파일하는 것을 증명하지 못함 |
| **선택: 새 절대 경로 `MLXCEL_CACHE_DIR`와 dump 플래그만 덧붙이는 wrapper** | 실제 production 모듈을 캐시 없이 측정 | 타이밍에 dump 오버헤드가 붙고 디스크를 씀 |

**선택 이유:** `iree_dump_wrapper.sh`는 백엔드의 모든 플래그를 그대로 전달하고 `--iree-hal-dump-executable-sources-to=<module>`만 추가한다. 백엔드는 입력을 `<tag>-c<capacity>-<hash>.mlir`로 이름 붙이므로 각 모듈의 dump가 자기 디렉터리에 떨어지고 서로 덮어쓰지 않는다. wrapper는 호출마다 모듈, 경과 시간, 종료 상태를 JSON 한 줄로 추가 기록하며, 이것이 추정이 아닌 컴파일 시간 표를 만든다.

**트레이드오프:** 기록된 초에는 dump 오버헤드가 포함되므로 상한이다. 도구 주석에 이 점을 밝혀 두고, 측정하지 않은 상수를 빼지 않는다.

### 3.3 executable-source 수준에서 모듈별 `scatter` 감사

**컨텍스트:** `scatter`는 CUDA에서 합법이므로 정확성으로 잡을 수 없다. 컴파일된 dispatch에서 찾아야 한다.

**선택 이유:** `scatter_summary.py`는 네 개 production 모듈(prefill, decode, prefill_logits, ragged B=4) 각각의 모든 executable-source 파일에서 `iree_linalg_ext.scatter`를 센다. 결과는 계열 단위 판정이 아니라 모듈별 개수이므로, 향후 회귀가 어느 모듈에서 생겼는지 가리킨다.

**트레이드오프:** 감사는 최종 디바이스 바이너리가 아니라 executable source를 보므로, lowering이 `scatter`를 요청하지 않는다는 것을 증명할 뿐 이후 백엔드 pass가 도입하지 않는다는 것까지는 아니다. 앞선 단위들도 같은 계약을 썼으므로 CUDA 행이 비교 가능하다.

### 3.4 계열별 oracle, gated 체크포인트 포함

**컨텍스트:** Kimi-Linear와 RWKV7은 이 형상에서 CPU로 도는 HF 레퍼런스가 없다.

**선택 이유:** Qwen3.5, Qwen3-Next, RecurrentGemma는 HF transformers fp32 continuation을 쓴다. Kimi-Linear와 RWKV7은 #3352에서 승인된 대체물인 mlxcel 자체 MLX eager 모델을 쓴다. RecurrentGemma는 gated 라이선스가 수락되어 실제 `google/recurrentgemma-2b` 체크포인트가 실행됐고, 그 fp32 oracle이 `recurrent_gemma-oracle.json`으로 커밋된다. 기록된 oracle 덕분에 실시간 HF 호출 없이 게이트를 다시 돌릴 수 있다.

**트레이드오프:** MLX eager oracle은 독립 레퍼런스가 아니므로, Kimi-Linear와 RWKV7 게이트는 외부 구현이 아니라 mlxcel-XLA 대 mlxcel-MLX다.

### 3.5 별도 하네스 대신 `validate_arch.sh` 재사용

**컨텍스트:** 계열 게이트에는 token-exact 스트림, 배치 serve 검사, 처리량이 필요하다.

**선택 이유:** `scripts/xla/validate_arch.sh --device cuda --batch 4 --requests 8 --maxcap 24`는 이미 세 가지를 모두 만들고, hip 단위가 쓴 것과 같은 진입점이다. `cuda_phase4_gates.sh`는 계열마다 새 캐시와 dump wrapper로 이를 한 번씩 조율할 뿐이므로, CUDA 증거가 ROCm 증거와 직접 비교된다.

**트레이드오프:** 하네스는 서버 측 token ID가 아니라 텍스트와 토큰 수를 보고하므로, Qwen3.5 serve 게이트는 ID 동등성이 아니라 exact-text와 토큰 수 동등성이다. 커밋된 `result.json`이 그 경계를 명시한다.

---

## 4. 구현 상세

### 4.1 도구

| 경로 | 변경 |
|---|---|
| `spike/openxla/delta_lowering_measure.py` | `cuda` 타깃과 `device_target()` 매핑을 추가해 `--targets cuda --devices cuda`로 기존 lowering 측정을 CUDA HAL에서 돌린다. `llvm-cpu`, `rocm` 경로에는 추가적이다. |
| `spike/openxla/iree_dump_wrapper.sh` | 모든 `iree-compile` 플래그를 그대로 전달하고 모듈별 `--iree-hal-dump-executable-sources-to`를 덧붙이며, 호출마다 JSON 타이밍 한 줄을 기록한다. |
| `spike/openxla/scatter_summary.py` | executable-source 모듈별로 `iree_linalg_ext.scatter`를 세고 모듈별 JSON 요약을 쓴다. |
| `spike/openxla/cuda_phase4_gates.sh` | delta 게이트와 계열별 `validate_arch` 한 번을 새 절대 경로 캐시, dump wrapper, scatter 요약으로 구동한다. |

### 4.2 증거 배치

`spike/openxla/cuda_phase4_reference/`에는 `provenance.json`(호스트, 드라이버, 커널, IREE 커밋, base commit, 체크포인트와 리비전, oracle 환경, 게이트 명령), 계열별 `validate_arch` 로그와 `compile-times-*.jsonl`, 계열별 `scatter-summary-*.json`, `delta-cuda.log`와 케이스별 JSON, `delta-lowering-cuda.json`과 `.log`, Kimi 프로브 로그, RWKV7 합성 패리티 로그, RecurrentGemma fp32 oracle, 그리고 `server/` 아래의 Qwen3.5 CLI/server 증거가 들어 있다.

### 4.3 재현

```bash
eval "$(scripts/iree/setup-cuda.sh --env)"
cargo build --release --features xla-iree --bin mlxcel --bin mlxcel-server \
  --example xla_ssm_probe --example xla_oracle_check --example xla_batch_bench
cargo test -p mlxcel-xla --lib validation::tests    # structural gate, unlocked
gpu-lock run --tag xla-ssm -- spike/openxla/cuda_phase4_gates.sh OUT_DIR
```

드라이버는 `delta_gate.sh OUT_DIR/delta-cuda cuda`를 실행한 뒤 계열마다 `validate_arch.sh`를 한 번씩 돌린다. 모든 GPU 명령은 `gpu-lock` 아래에 있고, structural cargo 테스트는 의도적으로 락 밖에 둔다. 락으로 감싼 빌드는 sccache 데몬이 락을 잡고 있기 때문이다.

---

## 5. 학습 포인트

### 5.1 lowering 감사로서의 executable-source dump

**개념:** `iree-compile`은 lowering 뒤의 dispatch 수준 프로그램인 executable-source 모듈을 dump할 수 있다. 여기서 op를 세면 "lowering이 이 op를 썼는가"에 답할 수 있고, 정확성 게이트는 `scatter`처럼 합법이지만 느린 op에 이 답을 줄 수 없다.

**이 PR에서의 적용:** wrapper가 모든 production 컴파일에 dump 플래그를 덧붙이고, 각 모듈은 백엔드의 `<tag>-c<capacity>` 입력 이름으로 자기 디렉터리를 받으며, `scatter_summary.py`가 모듈별로 집계한다. 결과는 Qwen3.5 642개 중 0, Qwen3-Next 526개 중 0, Kimi-Linear 474개 중 0, RWKV7 334개 중 0, RecurrentGemma 350개 중 0이며, 총 2,326 파일이다.

**일반적 사용 사례:**
- 실제 production 그래프에서 특정 op(`scatter`, `gather`, `reduce_window`) 감사.
- 같은 StableHLO 입력에 대한 두 타깃의 lowering 비교.
- 컴파일 시간 기록에 dispatch 개수와 transient 계획을 붙이기.

### 5.2 launch-bound 소형 모델은 처리량 게이트가 아니다

**개념:** tiny 순환 그래프는 스텝마다 대부분을 launch 오버헤드에 쓰므로, 토큰 속도가 모델 수학보다 호스트와 드라이버 스케줄링을 따른다.

**이 PR에서의 적용:** 캐시 경로를 절대 경로로 바꾸기 전의 첫 패스는 Qwen3-Next를 순차 704.5 tok/s로 측정했고, 커밋된 패스는 같은 그래프를 453.2 tok/s로 측정했다. FINDINGS 절은 첫 패스를 명시적으로 기록하고 소형 모델 수치를 범위로 다룬다. Qwen3.5-0.8B만 3% 이내로 반복되므로 CUDA 대 hip 비교는 그 체크포인트에서 한다.

**일반적 사용 사례:**
- 어떤 모델이 성능 주장을 뒷받침할 수 있는지 결정하기.
- 스윕을 단일 값이 아니라 쌍별 범위로 보고하기.
- 정확성 게이트와 처리량 관찰을 분리하기.

### 5.3 컴파일 시간 노이즈에는 폐기한 패스 기록이 필요하다

**개념:** 호스트 노이즈는 단일 캐시 없는 컴파일을 배수 단위로 흔들므로, 컴파일 시간 표는 이상치를 매끄럽게 하지 말고 공개해야 한다.

**이 PR에서의 적용:** Kimi-Linear prefill 하나가 폐기한 패스에서 8.3초, 커밋된 패스에서 16.7초에 컴파일됐다. 커밋된 표는 16.7초를 유지하고 본문에 8.3초 패스를 밝혀, 독자가 표를 촘촘한 측정으로 오해하지 않게 한다.

**일반적 사용 사례:**
- 공유 호스트에서 만든 모든 컴파일 시간 또는 처리량 표.
- null arm으로 방법 바닥을 세우는 A/B 비교.
- 측정 노이즈와 코드 효과를 구분해야 하는 재현성 기록.

---

## 6. 추가 학습 리소스

### 핵심 키워드

| 키워드 | 설명 | 이 PR에서의 관련성 |
|---------|-------------|-----------|
| `iree_linalg_ext.scatter` | 인덱스로 텐서 원소를 쓰는 IREE dialect op | 이 단위가 감사하는 op이며, CUDA에서 합법이지만 성능 위험 |
| executable source | IREE 백엔드가 StableHLO에서 만드는 dispatch 수준 모듈 | dump가 세는 대상이며 입력 그래프보다 디바이스 프로그램에 가까움 |
| delta rule | 스텝별 보정이 있는 행렬값 linear-attention 순환 | Qwen3.5, Qwen3-Next, Kimi-Linear 뒤의 순환 |
| chunked forward substitution | 청크 내 delta 시스템의 고정 64단계 해법 | 이슈가 capacity-4096 컴파일 시간을 물은 그래프 |
| `validate_arch.sh` | 모델별 공용 게이트: structural, token-exact, serve reference-exact, 처리량 | CUDA와 hip 결과를 비교 가능하게 하는 재사용 하네스 |

### 관련 기술/프레임워크

- **IREE**: OpenXLA의 컴파일러와 런타임. 이 단위는 `sm_121`의 CUDA HAL을 대상으로 한다.
- **OpenXLA / StableHLO**: mlxcel XLA emitter가 만드는 그래프 dialect.
- **MLX**: Kimi-Linear와 RWKV7의 oracle로 쓰인 eager 구현.

### 관련 PR/이슈

- 이슈 #3357: Phase 4 계열을 IREE-CUDA에서 검증. 이 PR이 종료한다.
- 이슈 #3352: gated delta-rule 원시 연산과 그 `llvm-cpu`/`rocm` lowering 표.
- 이슈 #3350: IREE-CUDA의 Phase 3 하이브리드, 계열 표의 원형.
- 이슈 #3585: packed MoE expert bank, CUDA의 부호 있는 i32 라우터 reduction을 고쳤다.
- 에픽 #564: OpenXLA/IREE 백엔드 프로그램.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-------|
| 변경 파일 | 107 |
| 추가 라인 | +7,964 |
| 삭제 라인 | -11 |
| Rust 소스 변경 | 0 |
| 신규 또는 변경 스크립트 | 4 |
| 증거 파일 | 102 (로그, JSON, oracle 데이터, provenance) |
| 감사한 dispatch 파일 | 2,326 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|-------|---------|
| 성능 측정 | 4 | lowering 도구의 `cuda` 타깃, dump wrapper, scatter 요약, 게이트 드라이버 |
| 문서 | 1 | `FINDINGS_ssm.md`의 CUDA 절 |
| 증거 | 102 | 계열 로그, 컴파일 타이밍, scatter 요약, delta 프로브와 lowering 행, oracle, provenance |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|---------|
| `b806994` | test | test(xla): validate Phase 4 families on IREE-CUDA |

---

## 8. 후속 조치

### 완료 필요

- [ ] 이 단위에는 없음. production 코드가 바뀌지 않았고 등록된 게이트도 움직이지 않았다.

### 한계

- 이 호스트에는 ROCm 디바이스가 없어 ROCm/hip 게이트를 여기서 실행하지 않았다. 따라서 CUDA 결과는 앞선 단위가 기록한 hip 결과를 다시 재측정한 것이 아니라 확장한 것이다.
- Kimi-Linear 48B-A3B 체크포인트는 쓰지 않았다. f32 로드가 메모리에 들어가지 않아 합성 tiny 체크포인트와 `kimi_prod` 프로브 차원이 대상으로 남았다.
- 별도의 RWKV7 CLI/server 공용 하네스 게이트는 실행하지 않았고 RecurrentGemma CLI/server 게이트도 실행하지 않았다. 이 단위에서 end-to-end serve 증거는 Qwen3.5 CLI/server 게이트뿐이다.
- tiny 합성과 0.1B 계열은 launch-bound라 처리량이 실행마다 달라진다. Qwen3-Next는 패스에 따라 453에서 704 tok/s로 측정됐으므로, 그 수치는 정밀한 값이 아니라 범위로 읽어야 한다.
- 컴파일 시간은 호스트 노이즈가 있다. Kimi-Linear prefill 하나가 폐기한 패스에서 8.3초, 커밋된 패스에서 16.7초로 측정됐다.
- Kimi-Linear 단위가 기록한 production 폭 per-channel transient 12.4 GiB는 아직 해결되지 않았다. 이 단위는 tiny 차원 프로브만 다시 검사하며, production 폭에서 그 transient를 줄이거나 다시 측정하지 않는다.

### 모니터링 필요

- 없음. production 경로가 바뀌지 않아 이 PR 때문에 움직이는 런타임 지표가 없다.

### 향후 개선 사항

- Qwen3.5 serve 증거에 맞춘 RWKV7과 RecurrentGemma CLI/server 게이트.
- ROCm 디바이스가 있는 호스트에서 같은 드라이버를 다시 돌려 백엔드 간 표를 완성하기.
- per-channel 12.4 GiB production transient를 제한하는 chunk 크기 또는 `Dk` 블로킹 변경(#3354에 이미 기록된 후속).

---

## 부록

### A. 테스트 결과

| 게이트 | 결과 |
|------|--------|
| delta 프로브, `cuda`, 두 모드 | PASS, 11/11 케이스, 최악 max-abs 5e-5 대비 7.75e-7 |
| Qwen3.5 `validate_arch` | token-exact PASS, serve reference-exact PASS |
| Qwen3-Next `validate_arch` | token-exact PASS, serve reference-exact PASS |
| Kimi-Linear `validate_arch` | token-exact PASS, serve reference-exact PASS |
| RWKV7 `validate_arch` | token-exact PASS, serve reference-exact PASS (MLX oracle) |
| RecurrentGemma `validate_arch` | token-exact PASS, serve reference-exact PASS |
| RWKV7 합성 패리티, CUDA | 1 passed, 6.05 s |
| Qwen3.5 CLI 대 HF oracle | 40/40 token-exact |
| Qwen3.5 동시 서버 | 8/8 exact text와 토큰 수 (non-stream과 SSE) |
| Structural byte-exact | 10 passed, 0 failed |
| Contract 게이트 | `verify-env-var-docs`, `verify-used-by`, `verify-versions`, `verify-kernel-dtype-keys` 모두 통과 |

### B. 성능 벤치마크

처리량과 컴파일 시간 표는 2.2절에 있다. delta 프로브의 케이스별 값은 `spike/openxla/cuda_phase4_reference/delta-cuda.log`에, lowering 행은 `delta-lowering-cuda.json`에 있다. hip 대비 Kimi-Linear 프로브 차원:

| 차원 | 모드 | CUDA 최악 | hip 최악 |
|------|------|-----------:|----------:|
| `kda` (`Hv 4`, `Dk 16`) | decode B=3 | 1.79e-7 | 1.19e-7 |
| `kda` | prefill 256, real_len 200 | 3.58e-7 | 3.58e-7 |
| `kimi_prod` (`Hv 32`, `Dk 128`) | decode B=3 | 1.19e-7 | 1.19e-7 |
| `kimi_prod` | prefill 256, real_len 200 | 2.83e-7 | 2.68e-7 |

### C. 참고 자료

- `spike/openxla/FINDINGS_ssm.md`의 "Phase 4 families on IREE-CUDA (issue #3357)" 절.
- `spike/openxla/cuda_phase4_reference/provenance.json`.
- `spike/openxla/cuda_phase4_reference/delta-cuda.log`, `delta-lowering-cuda.json`, `scatter-summary-*.json`, `compile-times-*.jsonl`.
- Qwen3.5 serve 증거는 `spike/openxla/cuda_phase4_reference/server/result.json`.
- 이슈 #3357과 에픽 #564.
