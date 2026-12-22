# PR #4271 - OpenXLA의 모든 f32 expert bank load 경로에 host memory guard 적용

**날짜**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4243을 닫음, #4242의 일부)
**언어**: Rust (OpenXLA loader와 emitter, integration test), Markdown 문서
**위험도**: 높음 (issue에 `type:security`와 `priority:high` label이 있음. checkpoint가 loader를 host memory 고갈로 몰 수 있었고, 이 수정은 거부되는 load의 범위를 바꿈)

## 요약

OpenXLA loader는 packed bank를 요청했다가 실패했거나 top-level quantization이 affine이 아닐 때만 dequantize된 MoE expert bank를 host memory와 비교했습니다. `MLXCEL_XLA_QUANT_EXPERTS=dequant`이거나 Metal이거나 quantize되지 않은 checkpoint이면 그대로 할당을 시작했습니다. Llama 4 Scout 4-bit는 f32 약 410 GB, mixed 4/6-bit dots.llm1 export는 약 550 GB입니다. 이 PR은 bank가 f32가 되는 모든 결과를 두 engine에서 guard 하나(`refuse_unfittable_f32_bank`)로 보내며, graph를 compile하거나 weight를 읽기 전에 검사합니다. 성능은 측정하지 않았습니다. Metal 하드웨어에서는 실행하지 않았습니다.

## 1. 문제 정의

### 1.1 배경

#4196과 #4198은 f32 형태가 host memory에 들어가지 않는 expert bank를 거부하게 했지만 일부 경로에만 적용했습니다. single-sequence loader와 ragged loader가 함께 호출하는 `resolve_packed_experts`는 packed bank를 지원하지 않거나 요청하지 않으면 먼저 반환했으므로, packed fallback 안의 검사는 실행되지 않았습니다.

### 1.2 기존 문제점

| f32 bank가 되는 경로 | 이전의 검사 여부 |
|---|---|
| affine이 아닌 top-level quantization (mxfp4) | 검사함 |
| packed bank를 요청했지만 쓸 수 없음 | 검사함 |
| `MLXCEL_XLA_QUANT_EXPERTS=dequant` | 검사 안 함 |
| Metal (packed bank 없음) | 검사 안 함 |
| quantize되지 않은 (bf16/f16) checkpoint | 검사 안 함 |

dots.llm1의 mixed-width 거부는 packed를 요청한 분기에서만 도달했으므로 같은 경로에서 건너뛰었습니다. 또한 host 크기를 `/proc/meminfo`에서만 읽어서 macOS host에서는 guard가 동작할 수 없었습니다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| 크거나 신뢰할 수 없는 checkpoint가 load 중 host memory를 고갈시킴 | 높음 | guard가 없는 경로에서 높음 |
| guard가 동작했을 load를 거부함 | 중간 | 낮음: bank가 전체 physical memory를 넘을 때만 거부 |

## 2. 기술적 검토 사항

### 2.1 보안 관점

issue는 신뢰할 수 없는 checkpoint로 도달할 수 있고 모든 MoE family에 해당하는 host memory 고갈 경로를 설명합니다. 두 engine의 모든 load에서 f32 expert bank에 대해 이 경로를 막았으며, 9절의 한계가 있습니다. 비교 대상은 전체 physical memory이고, 크기는 `config.json`에서 오며, packed bank는 검사하지 않고, 개발자용 `load_host_weights`는 guard를 거치지 않습니다.

### 2.2 성능 관점

측정하지 않았습니다. 5절의 표는 거부된 load의 시간과 peak memory를 기록한 것이며 처리량이 아닙니다.

### 2.3 호환성/의존성 관점

- **동작 변경**: f32 bank가 physical memory를 넘는 checkpoint는 이 경로들에서 macOS를 포함해 load를 시도하지 않고 거부합니다. 들어가는 bank이거나 host 크기를 알 수 없으면 이전처럼 load합니다.
- **API**: `packed_experts_requested`를 제거했습니다. loader가 env 값을 읽어 `packed_experts_with_override`에 넘깁니다.
- **새 의존성**: 없음. macOS host 크기는 `mlxcel_core::host_memory`에서 읽습니다.

### 2.4 코드 품질 관점

- 거부 helper 두 개를 reason enum 하나와 guard 하나로 바꿨습니다.
- 결정 함수가 env 값과 host 크기를 인자로 받으므로, process 환경을 바꾸거나 bank를 할당하지 않고 모든 경로를 test합니다.
- `docs/environment-variables.md`와 `mlxcel-xla` README에 guard와 한계를 적었습니다.

## 3. 기술적 선택과 그 이유

### 3.1 검사는 bank의 최종 결정에 붙임

**컨텍스트:** guard가 특정 분기에 붙어 있어서, f32 bank를 만드는 다른 분기는 모두 검사를 건너뛰었습니다.

| 선택지 | 장점 | 단점 |
|---|---|---|
| family reader마다 두 번째 guard 추가 | family별로 국소적 | 이미 중앙에 있는 크기 계산이 중복됨 (issue에서 기각) |
| early return마다 검사 추가 | diff가 작음 | 새 분기가 다시 건너뛸 수 있음 |
| **선택: `F32BankReason` 하나와 guard 하나** | 모든 f32 결과가 같은 함수를 거치고, 메시지에 이유가 남음 | 결정 함수를 재구성 |

`resolve_with_host`는 MoE bank가 없는 config이거나 bank가 packed로 남을 때만 먼저 반환합니다. 나머지는 모두 `NonAffine`, `Unquantized`, `NotRequested`, `CannotPack` 중 하나가 되어 guard에 도달합니다. f32 bank가 되는 새 경로는 새 variant입니다. bank 크기는 그대로 `Config::dequantized_expert_bank_bytes`를 씁니다.

### 3.2 해결 방법 안내는 이유를 따름

packing을 껐고 bank가 들어가지 않으면, loader는 shard header로 packed 상태를 유지할 수 있었는지 확인합니다. 가능했고 packed bank를 실행하는 device이면 switch를 해제하라고 안내합니다. 불가능했으면 dots.llm1의 6-bit tensor처럼 막는 tensor의 이름을 알립니다. 이 확인은 bank가 host memory를 넘을 때만 실행합니다.

### 3.3 사용 가능한 memory가 아닌 전체 physical memory

issue가 전체 memory를 지정합니다. 사용 가능한 memory와 비교하면 같은 checkpoint가 시점에 따라 load되거나 실패하므로, 그 결정은 별도로 남겼습니다. 대가로, 전체보다 작은 bank는 바쁜 host에서 여전히 OOM kill될 수 있습니다.

## 4. 구현 상세

```
resolve_packed_experts (env 값, host 크기)
  -> MoE bank 없음: 반환
  -> packed 요청, 사용 가능: packed 유지, 반환
  -> 그 외: F32BankReason -> refuse_unfittable_f32_bank(reason, bank bytes, host bytes)
```

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-xla/src/iree_packed_experts.rs` | `F32BankReason`, 단일 guard, `resolve_with_host`, `probe_packed_bank`, macOS host 크기, unit test |
| `src/lib/mlxcel-xla/src/iree.rs` | `RuntimeConfig::supports_packed_experts` 제거 |
| `src/lib/mlxcel-xla/src/emitter/builder.rs`, `config.rs`, `mod.rs` | `packed_experts_requested` 제거, export와 doc comment 갱신 |
| `tests/xla_expert_bank_guard.rs` | weight 없이 multi-PiB bank를 두 engine이 거부 |
| `docs/environment-variables.md`, `src/lib/mlxcel-xla/README.md` | guard 동작과 한계 |

## 5. 검증

PR 본문에 기록된 내용입니다. GB10(121.7 GiB)에서 `--features cuda,xla-iree`로 build하고, `MLXCEL_XLA_QUANT_EXPERTS=dequant`와 안전장치인 8 GB cgroup memory 상한을 두고 실제 checkpoint를 실행했습니다.

| Checkpoint | Engine | 결과 | 시간 | Peak RSS |
|---|---|---|---|---|
| `llama-4-scout-17b-16e-instruct-4bit` | `mlxcel generate` | 거부, 382.5 GiB | 1.35 s | 760 MB |
| `dots.llm1.inst-mixed-4-6bit` | `mlxcel generate` | 거부, 511.1 GiB, 6-bit `experts.down_proj.weight`를 명시 | 0.77 s | 527 MB |
| `llama-4-scout-17b-16e-instruct-4bit` | `mlxcel-server` (ragged) | 거부, 382.5 GiB | 1.66 s | 968 MB |

들어가는 bank는 그대로 load되어 "Paris"라고 답합니다. `granite-3.1-1b-a400m-instruct`(quantize 안 됨), 그리고 기본값과 `dequant` 양쪽의 `granite-4.0-h-tiny-4bit`입니다.

어느 test도 f32 bank를 할당하지 않습니다.

- `iree::packed_experts` unit test는 `dequant`를 준 `cuda`, `metal`, quantize되지 않은 bank, mixed-width dots1 checkpoint에 대해 결정을 실행합니다. 예전 early return을 되살리면 이 경로를 다루는 test 네 개가 실패합니다.
- `tests/xla_expert_bank_guard.rs`는 multi-PiB bank를 선언하고 weight가 없는 config를 두 engine으로 load합니다. root build script만 IREE runtime을 link하므로 root crate에 있습니다.
- `an_unfittable_dequantized_bank_is_refused_by_name`과 `an_unfittable_mxfp4_bank_is_refused_by_name`은 이제 단일 guard를 호출합니다. 확인하는 값은 바뀌지 않았습니다.

실행하지 않은 것: Metal 하드웨어. `metal` 경로는 host 크기를 주입한 unit test로 확인했습니다.

## 7. 학습 포인트

- 결정의 한 분기에 붙인 resource 제한은 다른 분기를 덮지 않습니다. 이유를 데이터로 만들어 결정 결과에 붙이면, 새 경로는 자기 이유를 선언하고 같은 검사에 도달합니다.
- 한 platform의 interface로만 host 크기를 읽는 guard는 다른 곳에서 동작하지 않습니다. 새 test `the_host_memory_size_is_known`은 Linux와 macOS 모두 크기를 보고하는지 확인합니다.
- config만 있고 weight가 없는 상태로 거부를 test하면, guard가 빠졌을 때 할당하지 않고 weight 부재로 실패합니다.

## 8. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 8 (이 보고서 제외) |
| 추가 줄 | +468 |
| 삭제 줄 | -107 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `4ecb49842` | fix | guard host memory on every f32 expert bank path |
| `eb998cb11` | fix | apply the expert bank guard on macOS hosts |
| `4c0274521` | test | gate the expert bank guard test on test-utils |
| `390e764c9` | docs | state that the bank guard compares total memory |
| `58fd8e875` | merge | origin/main을 branch에 merge |

## 9. 후속 조치와 주의 사항

- guard는 f32 bank를 load 시점의 사용 가능 memory가 아닌 전체 physical memory와 비교합니다. gpt-oss-20b mxfp4는 f32 약 71 GiB가 필요하며, 121.7 GiB host가 아무리 바빠도 통과합니다.
- packed로 남는 bank는 f32 bank를 만들지 않으므로 검사하지 않습니다. 기본 설정의 Llama 4 Scout 4-bit(disk 57 GB)가 여기에 속하므로, guard는 바쁜 host에서 그 load의 OOM kill을 막지 못합니다.
- bank 크기는 tensor shape를 비교하지 않고 `config.json`으로 계산합니다. 대부분의 MoE family는 widen하기 전에 expert tensor shape를 config와 비교하지 않으므로, 작은 bank를 선언하고 큰 tensor를 담은 checkpoint는 걸러지지 않습니다. 이는 이 PR 이전부터의 동작이며 loader가 widen하는 모든 tensor에 해당합니다.
- 개발자용 SSM model check에서만 쓰는 `load_host_weights`는 guard 없이 weight를 읽습니다.
- Metal에서는 실행하지 않았습니다.
