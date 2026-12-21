# PR #4213 - IREE 3.14에서 Gemma3n QMV 파싱 수정과 큰 Qwen-VL 이미지 수용

**날짜**: 2026-12-21
**상태**: 완료, 머지 전 보고서 기록 (closes #4192, epic #4202의 일부)
**언어**: Rust (OpenXLA emitter, 멀티모달 호스트 전처리기, 공용 Qwen2-VL 프로세서)
**위험도**: 낮음에서 중간 (MLIR 텍스트 변경은 기계적이며 컴파일 테스트로 검증됨. 용량 상한은 OpenXLA Qwen-VL 경로가 큰 이미지를 다루는 방식을 바꾸지만 MLX 경로는 건드리지 않음)

## 요약

이슈 #4192는 GB10 OpenXLA 점검에서 나온 멀티모달 결함 세 가지를 묶은 것입니다. 이 PR은 그중 두 가지를 고치고, 세 번째는 결함이 아니라 모델 자체의 동작으로 결론지었습니다.

1. **Gemma3n 네이티브 QMV가 IREE 3.14에서 파싱되지 않음.** emitter가 `hal.executable.source`의 고유 속성 `objects`와 모든 `hal.executable.export`의 `workgroup_size`를 예전 `attributes {...}` 딕셔너리 형식으로 썼습니다. IREE 3.14는 이 속성을 `<{...}>` properties 형식으로만 받으므로 gemma-3n-e2b-it-4bit가 prefill 컴파일에서 실패했습니다. 두 커스텀 디스패치 emitter(Gemma3n QMV, opt-in 네이티브 4비트 GEMV)가 이제 properties 형식을 쓰며, 새 테스트가 생성된 텍스트를 고정된 `iree-compile`로 컴파일합니다.
2. **Qwen-VL이 평범한 이미지를 거부함.** 448px 이미지는 Qwen2-VL에서 1024 패치, Qwen3-VL에서 784 패치가 되어 컴파일된 최대 비전 버킷(256, 512)을 넘었고 거부되었습니다. 이제 OpenXLA 호스트 전처리기가 리사이즈 면적을 최대 버킷으로 제한하므로, 큰 이미지 한 장은 맞는 크기로 축소되고 그 사실이 로그에 남습니다.
3. **Qwen2-VL이 단색 주황 이미지를 잘못 읽음.** 이는 Hugging Face 레퍼런스 모델과 공유하는 모델 동작입니다. MLX, XLA, 원본 BF16 비전 타워를 넣은 체크포인트, 그리고 transformers의 공식 `Qwen/Qwen2-VL-2B-Instruct` 모두 같은 오답을 냅니다. 갈라지는 인코더 단계가 없으므로 이 PR은 Qwen2-VL 인코더를 변경하지 않으며, 해당 수용 기준은 결함 아님으로 정리했습니다.

## 1. 문제 정의

### 1.1 Gemma3n QMV 텍스트 형식

Gemma3n 네이티브 커널은 PTX를 dense 바이트 벡터로 품은 외부 `hal.executable.source`로 그래프에 들어갑니다. 텍스트는 `emitter/gemma3n_qmv.rs`의 `format!` 템플릿에서 나왔습니다.

```
hal.executable.source private @custom_qmv attributes { objects = ... } { ... }
hal.executable.export ... { ... } attributes { workgroup_size = [...] }
```

IREE 3.14는 이 op들에 대해 assembly format의 strict properties를 켜므로, 딕셔너리 형식은 "custom op 'hal.executable.source' inherent attribute 'objects' cannot be parsed from attr-dict when strict properties in assembly format is enabled"로 실패합니다. bf16 Gemma3n e4b는 QMV를 쓰지 않아 정상 동작했고, 그래서 4비트 체크포인트만 깨졌습니다. `native_qmv.rs`(opt-in `MLXCEL_XLA_QUANT=native` GEMV)도 같은 패턴으로 블록을 만들고 있어 같은 문제가 잠재해 있었습니다.

emitter가 이 텍스트를 직접 만들기 때문에, IREE가 dialect 문법을 바꿔도 Rust 타입이나 golden은 알아채지 못합니다. 생성된 텍스트를 실제 컴파일러에 넣어 보는 테스트만이 이를 잡을 수 있습니다.

### 1.2 Qwen-VL 비전 용량

OpenXLA Qwen2-VL / Qwen2.5-VL 타워는 패킹된 패치 버킷 `[16, 64, 256]`으로, Qwen3-VL 타워는 `[16, 64, 256, 512]`로 컴파일됩니다. 버킷마다 컴파일 비용이 들고, 최대 버킷을 넘는 그리드는 즉석 컴파일 대신 거부됩니다. 공용 `Qwen2VLProcessor`는 레퍼런스 기본 `max_pixels`로 리사이즈하는데 이 값이 버킷보다 훨씬 크므로, 224px보다 많이 큰 이미지는 모두 "exceeding qualified capacity"로 거부되었습니다.

### 1.3 Qwen2-VL 주황 이미지 (코드 결함 아님)

이슈는 qwen2-vl-2b-instruct-4bit가 224px 단색 주황 fixture(`tests/fixtures/test_image.png`)를 "a white cat with black spots"로 설명하고, Qwen2.5-VL과 Qwen3-VL은 주황이라고 답한다고 보고하며, XLA 비전 경로의 Qwen2 전용 분기를 의심했습니다. 조사 결과 모든 경로에서 같은 답이 나왔습니다.

| 경로 | "Describe this image in one sentence." | "What color is this image?" |
|---|---|---|
| mlxcel MLX, qwen2-vl-2b-instruct-4bit | a white cat with black spots | blue |
| mlxcel XLA, IREE CUDA (f16, f32) | a white cat with black spots | (실행 안 함) |
| mlxcel MLX, 원본 HF BF16 비전 타워를 넣은 하이브리드 체크포인트 | a white cat with black spots | blue |
| HF `Qwen/Qwen2-VL-2B-Instruct`, transformers 4.49, fp32, CPU | a person standing in front of a wall, holding a cell phone | blue |

전정밀도 레퍼런스 모델도 색을 맞히지 못하고, 색 질문에는 mlxcel과 같은 답을 냅니다. 4비트 비전 가중치는 양자화 한 스텝 이내로 HF BF16 가중치와 일치합니다(0, 15, 31번 레이어의 모든 projection에서 확인). 하이브리드 실행으로 양자화도 원인에서 제외됩니다. 실제 내용이 있는 이미지에서는 XLA와 MLX가 일치합니다. shapes 이미지는 양쪽 모두 "a red square, a blue circle, and a green triangle"이고, 두 남자 사진은 양쪽 모두 "two men ... wearing a suit"입니다. 갈라지는 단계가 없으니 고칠 첫 단계도 없고, "main에서 실패하는" 단계별 parity 테스트도 만들 수 없습니다. 이 내용은 PR 본문과 #4192 이슈 코멘트에 기록되어 있으며, 레퍼런스 모델도 통과하지 못하므로 해당 수용 기준은 미충족으로 표시했습니다.

## 2. 변경 요약

| 영역 | 파일 | 변경 |
|---|---|---|
| Gemma3n QMV 텍스트 | `src/lib/mlxcel-xla/src/emitter/gemma3n_qmv.rs` | source와 여섯 export(`gemma3n_qmv`, `gemma3n_tanh`, `gemma3n_altup_coeff`, `gemma3n_altup_predict`, `gemma3n_geglu_bf16`, SDPA vector export)가 `<{...}>`를 사용. PTX 없이 텍스트를 만들 수 있도록 템플릿을 `format_executable_source(bytes)`로 분리. `GEMMA3N_QMV_ABI_VERSION` 6 -> 7. |
| 네이티브 GEMV 텍스트 | `src/lib/mlxcel-xla/src/native_qmv.rs` | `export_block`과 `executable_source_object`가 properties 형식 사용. 버전 증가 없음(기술적 선택 참고). |
| 컴파일 검사 | `src/lib/mlxcel-xla/src/iree_compile_check.rs` (신규, 테스트 전용) | `compile_for_cuda(tag, mlir)`가 `iree::iree_compile_bin()`(런타임 `MLXCEL_XLA_IREE_COMPILE`, 없으면 빌드 시 값)으로 컴파일러를 찾고, `TempDir` 안에서 `sm_80`용 vmfb로 컴파일하며, 컴파일러가 없으면 `None`을 반환. |
| 용량 상수 | `src/lib/mlxcel-xla/src/vision_capacity.rs` (신규), `lib.rs`, `emitter/qwen2_vl.rs`, `emitter/qwen3_vl.rs` | 버킷 배열을 항상 컴파일되는 모듈로 옮기고 emitter는 이를 re-export. 공개 상수 `QWEN2_VL_MAX_IMAGE_PATCHES`(256), `QWEN3_VL_MAX_IMAGE_PATCHES`(512) 추가. |
| 프로세서 상한 | `src/vision/processors/qwen2_vl.rs` | `capacity_max_pixels: Option<usize>` 필드, `with_capacity_max_pixels`, `capacity_resize`(상한이 결과를 바꿨을 때 `uncapped -> capped` 반환) 추가. 체크포인트 범위와 `--image-min-tokens` / `--image-max-tokens` override 이후에 범위를 clamp. 상한이 있으면 얇은 이미지의 긴 변 trim이 종횡비와 무관하게 적용. |
| 호스트 전처리기 | `src/multimodal/xla_vision_capacity.rs` (신규), `host_preprocessor.rs`, `mod.rs` | `cap_processor`가 상한을 `max_patches * patch_size^2`로 설정. `Qwen2VlIreeHostPreprocessor`와 `Qwen3VlIreeHostPreprocessor`가 생성 시 상한을 걸고, 축소된 이미지가 있으면 요청당 한 번 `tracing::info!`로 기록. |
| 컨텍스트 하한 | `src/multimodal/host_preprocessor.rs` | `xla-backend`에서 Qwen2-VL 이미지 컨텍스트 하한을 상한이 걸린 면적으로 계산하여 16384가 아닌 64 토큰. |
| 문서 | `docs/environment-variables.md`, `xla_image_prefill.rs` 모듈 문서 | `MLXCEL_XLA_CONTEXT_CAPACITY` 설명에 단일 이미지 축소와 용량 초과 다중 이미지 요청 거부를 기술. |

## 3. 기술적 선택과 그 이유

| 주제 | 선택 | 이유 |
|---|---|---|
| 텍스트 형식 | 고유 속성을 `<{...}>` properties로 작성 | IREE 3.14가 파싱하는 형식이며, 이슈에서 고정된 `iree-opt`로 샘플을 왕복시켜 확인했습니다. |
| Gemma3n 아티팩트 버전 | `GEMMA3N_QMV_ABI_VERSION`을 7로 증가 | Gemma3n 아티팩트 identity가 이 버전에 묶여 있어, 옛 텍스트로 만든 캐시 아티팩트를 재사용하지 않고 다시 빌드합니다. |
| 네이티브 GEMV 버전 | 증가 없음 | source 텍스트가 vmfb 캐시 키인 그래프 해시에 포함되므로, 텍스트 변경만으로 옛 아티팩트가 무효화됩니다. |
| 회귀 테스트 | 생성된 텍스트를 실제 컴파일러로 컴파일하고, 별도로 게이트 없는 텍스트 형태 테스트 추가 | 문자열 검사만으로는 지금의 문법을 고정할 뿐 IREE가 받아들이는지 증명하지 못합니다. 컴파일 테스트는 이를 증명하지만 고정 컴파일러가 없으면 건너뛰므로, 게이트 없는 테스트(`format_executable_source`에 더미 바이트)가 CUDA PTX가 없는 빌드에서도 방어선을 유지합니다. |
| 용량 정책 | 이미지 한 장을 최대 버킷에 맞게 축소 | 이슈가 버킷 추가를 배제했습니다(버킷마다 컴파일 비용). 축소는 컴파일된 그래프가 지원하는 해상도로 요청을 처리하며, 평범한 사진을 거부하는 것보다 사용자에게 낫습니다. |
| 상한의 위치 | 공용 프로세서의 선택적 상한, OpenXLA 전처리기만 설정 | MLX 경로는 고정 용량이 없으므로 레퍼런스 리사이즈를 그대로 유지합니다. 두 생성자 모두 기본값이 `None`이라 MLX 호출자가 실수로 상한을 받을 수 없습니다. |
| clamp 순서 | 체크포인트 범위와 토큰 예산 override 이후 | override는 선언된 범위를 대체하므로, 그 전에 clamp하면 `--image-max-tokens`가 그래프 용량을 넘을 수 있습니다. `min_pixels`도 clamp하여 큰 `--image-min-tokens`가 상한을 넘는 업스케일을 강제하지 못하게 합니다. |
| 얇은 이미지 | 상한이 있으면 종횡비와 무관하게 긴 변을 trim | 레퍼런스는 200:1을 넘을 때만 trim하고, 그 외에는 짧은 변이 한 factor로 올라가 상한을 넘을 수 있습니다. 상한은 hard limit이므로 trim이 항상 적용되어야 합니다. 매우 얇은 이미지는 거부 대신 긴 변 방향의 디테일을 잃습니다. |
| 상수 위치 | IREE 런타임 없이 컴파일되는 `mlxcel-xla` 모듈 | 메인 크레이트가 `iree` 기능이 꺼진 빌드에서도 컨텍스트 하한 가드에 용량을 읽어야 하므로, 상수를 그 기능 뒤에 둘 수 없습니다. |
| 다중 이미지 요청 | 기존 거부 유지 | 용량 예산을 여러 이미지에 나누는 것은 별도의 정책 결정이며, 이슈가 이 PR의 범위를 큰 단일 이미지로 한정했습니다. |

배제한 대안: 더 큰 비전 버킷 추가, 큰 이미지에 대한 MLX 인코더 폴백(OpenXLA 경로는 설계상 fail closed), 주황 이미지에 대한 Qwen2-VL 인코더 변경(고칠 divergence가 없음).

## 4. 검증

- 새 테스트: `gemma3n_qmv::tests::emitted_executable_source_compiles_with_pinned_iree`와 `native_qmv::tests::cuda_module_parts_compile_with_pinned_iree`는 고정된 CUDA `iree-compile`로 컴파일하며, main의 텍스트 형식에서는 strict-properties 파싱 오류로 실패합니다. `executable_source_text_uses_the_properties_form`과 `executable_blocks_use_the_properties_form`은 컴파일러 없이 텍스트를 검사합니다. `capacity_cap_holds_against_a_larger_override`와 `xla_vision_capacity::tests::*`는 448px, 큰 비정형 종횡비, 얇은 이미지가 256 패치(Qwen2-VL, patch 14)와 512 패치(Qwen3-VL, patch 16)에 맞는지, 로그 줄에 실제로 바뀐 이미지만 나오는지 확인합니다.
- 바뀐 기대값은 모두 이슈가 바꾸는 동작을 따릅니다. Qwen2-VL 하한 테스트는 `xla-backend`에서 64를, 그 외에는 16384를 유지하며, identity 테스트는 `abi-v7`을 기대합니다.
- GB10, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`: gemma-3n-e2b-it-4bit가 `generate`와 `serve` 모두에서 "The capital of France is Paris."로 답합니다. 448px shapes 이미지가 qwen2-vl-2b-instruct-4bit(`448x448 -> 224x224` 로그), qwen2.5-vl-3b-instruct-4bit, qwen3-vl-2b-instruct-4bit에서 실행되며, 모두 빨간 사각형, 파란 원, 초록 삼각형을 말합니다.
- 컴파일 테스트에는 `cargo test -p mlxcel-xla --features iree --release --lib`가 필요합니다. `test-fast` iree lib 빌드는 링크되지 않습니다(크레이트 README 참고).

## 5. 알려진 한계

- **컴파일러가 없으면 컴파일 테스트는 건너뜀.** `MLXCEL_XLA_IREE_COMPILE`을 설정한 호스트와 CI 작업만 보호합니다. 그 외에는 텍스트 형태 테스트만 실행되며, 이는 문법을 고정할 뿐 IREE의 수용 여부를 확인하지는 않습니다.
- **축소는 디테일을 잃음.** Qwen2-VL에서 448px 이미지는 224px로 보입니다. 더 큰 버킷이 생기기 전까지 텍스트가 많거나 세밀한 이미지는 OpenXLA 경로에서 MLX보다 덜 정확하게 읽힙니다.
- **다중 이미지 요청**의 패킹 총량이 버킷을 넘으면 여전히 "exceeding qualified capacity"로 거부됩니다.
- **하한과 상한의 게이트가 다름.** 컨텍스트 하한은 `xla-backend` 빌드면 항상 상한을 적용하고, 상한 자체는 IREE 호스트 전처리기(`xla-iree`)가 적용합니다. IREE 비전 경로를 실행하는 모든 빌드에서는 두 값이 일치합니다.
- **단색 이미지에서의 Qwen2-VL.** Qwen2-VL-2B는 레퍼런스 모델을 포함한 모든 경로에서 균일한 이미지를 잘못 읽습니다. 이 계열을 검사하는 테스트와 데모는 내용이 있는 이미지를 사용해야 합니다.
