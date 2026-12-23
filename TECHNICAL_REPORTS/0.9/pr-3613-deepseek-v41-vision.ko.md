# 기술 보고서: PR #3613 - DeepSeek-V4.1 비전(deepseek_v41 VLM) 추가

**작성일**: 2026-12-01
**상태**: PR 열림 (#2389 종료). 단위 및 정적 검증 통과, 실제 체크포인트 이미지 검증 없음(팩이 약 239GB이며 로컬 저장소에 없음).
**언어**: Rust, Python
**위험도**: 낮음

## 요약

이 PR은 #3603에서 병합된 DeepSeek-V4.1 텍스트 디코더를 이미지 입력이 가능한 모델로 확장한다. 2D half-split RoPE를 쓰는 ViT 타워, space-to-depth Aligner, 학습된 이미지 span 마커, 이미지 인식 MoE 라우터(`gate.bias_vl`), 엔그램 dead-token 마스킹, 리사이즈/패치파이 프로세서를 추가하고, 체크포인트가 실제로 `vision.*` 텐서를 포함할 때만 `deepseek_v41`을 새 `DeepSeekV41VLM`으로 라우팅한다. 병합 리뷰에서는 이미지 계획의 경계와 가중치 형상 검증도 추가했는데, 이는 이미지 바이트가 아니라 잘못된 체크포인트를 통해 도달 가능한 문제였다.

## 1. 문제 정의

### 1.1 빠져 있던 것

텍스트 디코더는 프롬프트에 답할 수 있지만 이미지를 받을 방법이 없다. DeepSeek-V4.1의 이미지 입력은 단순 부착이 아니다. 이미지는 프롬프트 안의 학습된 span 토큰 연속으로 표현되고, 각 이미지 슬롯은 Aligner 행으로 채워지며, MoE 라우터는 이미지 위치에서 별도의 선택 바이어스를 쓰고, 엔그램은 이미지 위치를 dead token으로 보아 n-gram 룩백이 이를 넘지 않게 해야 한다. mlxcel에는 V4/V4.1 비전 타워 자체가 없었는데, V4 포트가 VLM 래핑을 범위 밖으로 두었기 때문이다.

### 1.2 텍스트 디코더를 그대로 재사용할 수 없었던 이유

병합된 텍스트 경로는 text-versus-VLM 판정을 어디에서도 하지 않고, sanitize에서 vision 키를 버리며, 이미지 마스크가 없다. 세 가지 모두 텍스트 디코더를 회귀시키지 않고 바꿔야 했고, 이는 #3603이 막 병합되어 그 테스트가 계속 통과해야 했기 때문에 중요했다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| `src/vision/encoders/deepseek_v41.rs` | ViT(`3*patch^2` 위의 patch Linear, 32개 pre-norm 블록, `wqkv` 바이어스를 쓰는 양방향 어텐션, 2D half-split RoPE, SwiGLU)와 space-to-depth Aligner(채널 우선, 뒤쪽 블록 제로 패딩). |
| `src/vision/processors/deepseek_v41.rs` | 리사이즈 계획, 종횡비 클램프, 최소 픽셀 업스케일, 1024 토큰 축소, 회색 패딩, 정규화, 행 우선 패치파이. |
| `src/vision/deepseek_v41_vl.rs` | 이미지별 span 행(`image_start`, `image_newline`이 붙은 행들, `image_end`)을 만들고 공유 `masked_scatter` 계약으로 병합. |
| `src/loading/vlm_deepseek_v41.rs`, `src/loading/vlm.rs`, `src/loading/mod.rs` | VLM 로더, keep-vision sanitize 호출, 인코더/얼라이너/마커 빌드, 동료들과 함께 등록. |
| `src/models/deepseek_v41.rs`, `_block.rs`, `_moe.rs` | `input_ids == image_token_id`에서 선택적 이미지 마스크, 입력 임베딩 프리필 경로, `bias_vl` 라우터 선택, 엔그램 dead-token 마스크, 샘플링에서 이미지 토큰 억제. |
| `src/models/deepseek_v41_sanitize.rs` | `vision.*`, `aligner.*`, `image_*`를 유지하고 `.gate.bias_vl`을 이름 변경하는 keep-vision 모드. 텍스트 경로는 그대로. |
| `src/multimodal/deepseek_v41_prompt.rs`, `vlm_runtime.rs` | 이미지별 span 확장과 준비, 텍스트 전용 체크포인트에서 이미지 요청 시 이름 있는 오류. |
| `src/models/detection.rs`, `mod.rs`, `registry.rs`, `model_metadata.rs`, `loaded_model*.rs` | `DeepSeekV41VLM`, `vision_config`와 실제 `vision.*` 존재를 함께 요구하는 text-or-VLM 감지, 런타임 능력과 `VlmRuntimeRef` 연결. |
| `docs/supported-models.md` | V4.1 행에 VLM 능력, 메모리 요구사항, 미검증 항목. |

35개 파일, +2584 / -46줄.

## 3. 기술적 선택

### 3.1 감지는 vision 설정과 실제 vision 가중치를 모두 요구한다

`deepseek_v41` 설정이 `vision_config`를 가져도 변환된 팩이 텍스트 가중치만 담을 수 있다. 설정만 보고 라우팅하면 로드에서 실패하는 VLM을 만들게 된다. 그래서 감지 암은 `vision.` 접두사 프로브와 함께 `detect_text_or_vlm_by_weights`를 쓴다. vision 설정과 `vision.*` 텐서가 모두 있으면 `DeepSeekV41VLM`으로, 아니면 텍스트 디코더로 간다. `deepseek_v41_text`는 VLM으로 가지 않는다. 이는 이미 모델 타입만이 아니라 가중치로 분기하는 `muse_glimmer`와 같은 방식이다.

### 3.2 두 번째 sanitizer 대신 keep-vision 모드

#3603의 sanitizer는 텍스트 로딩을 위해 `vision.`, `aligner.`, `image_`, `.gate.bias_vl`을 버린다. 이를 복제하면 키 이름 변경, fp8/fp4 재패킹, 전문가 스태킹의 구현이 두 개가 되어 서로 어긋날 수 있다. 이 PR은 모드 플래그를 추가한다. 텍스트 암은 병합된 동작과 바이트 단위로 같고, keep-vision 암은 드롭 조건과 `bias_vl` 이름 변경만 뒤집는다. sanitize 테스트가 두 암을 모두 검사하므로 한쪽 변경이 다른 쪽을 조용히 바꿀 수 없다.

### 3.3 이미지 마스크는 선택 전용이며 이미지가 없으면 무동작이다

이미지 위치에서 라우터는 `bias` 대신 `bias_vl`로 전문가를 선택하지만 게이트 가중치는 편향되지 않는다. 마스크는 VLM 경로가 그 id를 설정했을 때만 `input_ids == image_token_id`로 유도되므로, 텍스트 전용 경로는 `None`을 넘기고 모든 where-select가 무동작이다. 이미지 토큰 id는 억제 집합에도 들어가 디코드가 이를 샘플링하지 않는다. 엔그램은 역마스크를 받아 이미지 위치를 dead token으로 보고, 이는 게이트를 닫고 n-gram 룩백을 끊는다.

### 3.4 이미지마다 span이 달라 전용 확장기를 둔다

`vlm_prompt.rs`의 공유 확장기는 이미지당 하나의 토큰 수를 가정한다. DeepSeek의 span 길이는 이미지별로 리사이즈된 그리드에 달려 있으므로, 준비 단계는 플레이스홀더 하나를 그 이미지의 span으로 확장하고 플레이스홀더 수와 이미지 수가 다르면 이름 있는 오류로 거부한다. 산포는 여전히 공유 `masked_scatter` 계약을 쓰므로 병합 동작은 한 곳에 남는다.

### 3.5 이미지 계획은 병합 전에 경계가 정해졌다

첫 구현은 span `n_llm_h * (n_llm_w + 1) + 2`을 i32로 계산했고 `vision_max_image_tokens`를 제한 없이 받았다. 잘못된 설정은 span을 감싸 예산 검사를 통과하고 `pad_to`를 수 기가바이트 할당으로 몰 수 있었다. 병합 수정은 span을 i64로 포화 연산하고, 계획된 모서리를 클램프하며, patch 크기, 다운샘플 비율, 최대 이미지 토큰, 최소 픽셀에 상한을 두고, 모서리가 0인 계획에는 빈 캔버스를 돌려준다. 동시에 ViT와 Aligner는 로드 시 모든 가중치 형상을 검증하는데, 형상 불일치가 무오류 matmul에 도달하면 Rust 오류 대신 MLX FFI를 넘어 중단되기 때문이다. 원시 이미지 바이트는 이미 공유 디코더 한도로 제한되므로 이 경로들은 이미지가 아니라 체크포인트를 통해 도달 가능했다.

## 4. 검증

`cargo test --lib deepseek_v41`이 89개 테스트를 통과하고, `models::deepseek_v41`(66), `models::detection`(109), `models::registry`(22), `multimodal::vlm_runtime`(64)도 통과한다. 프로세서 테스트는 1024 토큰 초과 축소와 최소 픽셀 미만 업스케일을 포함한 네 가지 이상의 종횡비를 덮고, 인코더 테스트는 Aligner의 채널 우선 순서와 제로 패딩, 손으로 계산한 cos/sin과의 2D RoPE를 검사하며, MoE 테스트는 `bias_vl`이 이미지 위치에서만 쓰이는지 확인한다. 엔그램 테스트는 이미지 span 뒤 해시 id가 span 끝에서 시작한 새 시퀀스와 같음을 확인하고, 병합 테스트는 span 행 순서와 산포 순서를 확인한다. 리뷰어는 업스트림 `plan_image_grid`와 순수 파이썬 Aligner, RoPE 재구현을 다시 돌려 Rust 벡터와 일치함을 확인했다. `cargo clippy --lib --tests -- -D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_cross_repo_refs.py`가 통과한다.

## 5. 검증되지 않은 것

약 239GB의 `mlx-community/DeepSeek-V4.1-Flash-MLX-2bit` 팩이 없어 실제 체크포인트 이미지 생성, 이미지를 포함한 `mlx_vlm.generate --temp 0`와의 그리디 일치, `image_url` 파트를 쓰는 `mlxcel-server` 채팅 완료를 실행하지 않았다. 모델은 최소 256GB 통합 메모리를 가진 M 시리즈 호스트, 또는 오프로드 엔그램 경로와 축소 전문가 팩이 필요하다. 그 밖의 잔여 위험은 이 계열의 텍스트 전용 이미지 거부가 감지와 메시지 수준에서 덮이지만 작은 가중치 픽스처가 없어 끝에서 끝까지 구동되지 않는 점, 저장소가 PIL bicubic 대체로 CatmullRom을 써서 픽셀 수준 패딩 일치가 미검증인 점, 공개된 모든 팩이 레이어마다 `gate.bias_vl`을 제공하고 vision 텐서를 bf16으로 유지하는지 팩 없이는 알 수 없는 점이다. `.scale` 사이드카를 가진 네이티브 패킹 vision 가중치는 역양자화하지 않고 이름으로 거부한다.

## 6. 학습 포인트

막 병합된 디코더를 감쌀 때는 기존 sanitizer에 모드를 더하는 편이 복제보다 낫다. 텍스트 경로가 회귀 표면이기 때문이다. 감지는 설정이 선언한 것만이 아니라 팩이 실제로 담은 것에 의존해야 한다. 그리고 이미지 계획은 이미지 디코더가 제한되어 있어도 신뢰할 수 없는 차원에 대한 산술이므로, 너비, 높이, patch 크기, 토큰 예산 모두 span 자체와 같은 오버플로 규율이 필요하다.
