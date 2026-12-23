# 기술 보고서: PR #4332 - OpenXLA에서 재패키징된 VLM 변환본 로드

**작성일**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4309를 닫음)
**언어**: Rust (OpenXLA crate)
**위험도**: 중간 (모든 OpenXLA checkpoint의 shard 목록이 이제 한 함수에서 나옴)

## 요약

MLX에서는 로드되는 mlx-community의 재패키징 VLM 변환본이 OpenXLA에서는 weight를 읽기도 전에 거부됐다. 이제 설정 검사와 loader가 shard, tensor 이름, 압축된 vision weight를 같은 규칙으로 찾는다. `molmo2-4b`와 Qwen3-VL 8B, 32B의 4-bit 변환본이 로드되고 올바르게 답한다.

## 1. 문제 정의

| Checkpoint | 거부된 원인 |
|---|---|
| `molmo2-4b` | `model.safetensors.index.json`이 원본 저장소의 것이라 존재하지 않는 shard를 가리킨다 |
| `qwen3-vl-8b-4bit`, `qwen3-vl-32b-4bit` | 같은 index 문제에 더해, 설정 reader가 `config.json`의 양자화를 vision tower의 양자화로 받아들였다 |

weight loader는 index가 낡았으면 이미 디렉터리를 대신 읽었다. 먼저 실행되는 설정 검사는 그러지 않았다.

## 2. 기술 결정

| 선택지 | 평가 |
|---|---|
| 각 검사에 대체 경로 추가 | 기각: 이런 중복 때문에 reader들의 동작이 서로 달라졌다 |
| **채택: `weight_map`을 읽는 곳을 하나로 통일** | `shard_path::checkpoint_shard_files`를 설정 검사, loader, Phi-4 audio loader가 함께 쓴다 |
| vision tower의 압축 여부를 `config.json`에서 판단 | 기각: 양자화된 설정에서도 tower는 부동소수점으로 남아 있을 수 있다 |
| **채택: tensor마다 safetensors header로 판단** | 압축된 tensor는 기존 `QuantPlan::for_tensor`로 해석하므로 module별 설정이 적용된다 |

index 항목이 단순한 파일 이름이 아니면 낡은 것이 아니라 악의적인 것으로 보고 거부하며, 디렉터리 검색으로 넘어가지 않는다.

## 3. 구현

| 파일 | 변경 |
|---|---|
| `shard_path.rs` | `checkpoint_shard_files`와 `required_shard_files` |
| `emitter/quant_plan.rs` | `HeaderProbe`가 loader와 같은 방식으로 이름을 찾고, `vision_tensor_packing`이 vision tensor의 저장 방식을 판단 |
| `emitter/moe_families.rs`, `emitter/mla_config.rs` | ERNIE, GraniteMoE, MLA 검사가 `HeaderProbe`를 사용 |
| `qwen2_vl_runtime.rs`, `qwen3_vl_runtime.rs` | 두 loader가 `vision_tensor_packing`을 사용 |
| `phi4_audio.rs`, `iree.rs` | 공용 shard 목록을 사용하고 자체 사본은 제거 |

파일은 `src/lib/mlxcel-xla/src/`에 있다.

## 4. 검증

GB10, OpenXLA CUDA에서 확인했다.

- `molmo2-4b`, `qwen3-vl-4b-4bit`, `qwen3-vl-8b-4bit`, `qwen3-vl-32b-4bit`, `qwen2-vl-2b-4bit`가 text 질문에 답하고, 빨간 사각형과 "CODE 5739" 글자를 읽었다. 다섯 모델 모두 main을 마지막으로 병합하기 전에 실행했고, 병합 뒤에는 `qwen3-vl-8b-4bit`만 다시 실행했다.
- Phi-4 multimodal은 새 shard 조회 경로로 음성 질문을 올바르게 받아 적었다.
- 로컬 디렉터리 354개의 header 검사에서 171개를 확인하고 183개를 건너뛰었으며 거부는 없었다. index가 낡아 건너뛰던 디렉터리 5개도 이제 확인한다.
- `mlxcel-xla` lib 테스트: `iree` 포함 948개, 미포함 882개 통과. clippy, fmt, 환경 변수 문서 검사도 통과했다.
- 낡은 index, 없는 index, 접두사가 붙은 이름, vision 너비에 대한 새 테스트는 이전 코드에서 실패한다.

기댓값 하나는 값이 아니라 타입만 바뀌었다. `quantization`을 `(4, 64)` 대신 `QuantConfig::affine(4, 64)`와 비교한다. 이미 로드되던 checkpoint의 artifact fingerprint는 그대로다.

## 5. 주의 사항과 후속 작업

- **Qwen3-VL 8B가 원래 크기의 테스트 이미지를 잘못 읽는 것은 MLX 백엔드가 아니라 모델 자체의 동작이다.** `qwen3-vl-8b-4bit`로 생성한 테스트 이미지 5장을 MLX는 모두 틀렸고, OpenXLA는 입력한 2장을 모두 맞혔다. 원본 weight를 HF transformers로 실행해도 같은 원래 크기 이미지 5장을 모두 틀린다. OpenXLA가 이 이미지들을 줄이는 크기인 352x352로 입력하면 MLX도 글자를 읽는다. 30B-A3B도 마찬가지다. 원본 weight를 HF로 실행하면 실패하는 800x800 이미지에서 MLX와 같은 틀린 토큰으로 시작하며, 글이 많은 일반 문서는 MLX도 정확히 읽는다(모델 자체의 동작으로 보고 #4334를 닫음).
- 두 가지 bit 폭이나 group 크기를 섞은 Qwen vision tower는 여전히 거부하며, 이제 해당 tensor 이름을 알려준다.
- Phi-4 shard 두 곳에 저장된 audio tensor는 거부한다. 이전에는 index가 하나를 골랐다.
- `llava-1.5-7b-4bit`는 올바르게 답하지만, center-crop 전처리가 IREE 경로에 없어 vision tower가 host에서 실행된다.
