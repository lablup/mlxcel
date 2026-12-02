# 기술 리포트: PR #3673 - feat: load a Qwen 3.5 base checkpoint's bundled MTP head

**작성일**: 2026-12-02
**상태**: 완료
**언어**: Rust, Markdown 문서
**위험도**: 낮음

---

## 요약

dense Qwen 3.5 / 3.6 / 3.8 base checkpoint를 자체 speculative decoding drafter로 지정할 수 있게 되었다. `resolve_drafter_kind`는 config 또는 `mtp.*` 텐서 존재 여부로 체크포인트에 내장된 MTP head를 감지하고, `Qwen35MtpDraftModel::from_base_checkpoint`는 index-filtered loader를 통해 head 텐서만 읽어 기존 drafter를 구성한다. head를 선언하지만 내장 runtime이 없는 base 계열은 Gemma 4 assistant loader 내부에서 실패하는 대신 이름을 밝힌 오류로 거부된다. 기존에는 이 경로가 엉뚱한 계열을 지목했다.

---

## 1. 문제 정의

### 1.1 배경

Qwen 3.5 / 3.6 / 3.8은 multi-token prediction(MTP) head를 별도 companion 모델이 아니라 target checkpoint 안에 포함해 배포한다. raw Hugging Face 레이아웃에서 head는 루트 `mtp.` 접두사를 가진 15개 텐서(`mtp.fc.weight`, `mtp.layers.0.*`)이며, config는 깊이를 `mtp_num_hidden_layers`로 선언한다. 이 값은 export에 따라 루트에 있거나 `text_config` 아래에 있다. 기준 사례인 `Qwen/Qwen3.5-0.8B`는 head 텐서 15개와 `text_config.mtp_num_hidden_layers: 1`을 가진다.

mlxcel은 이 head를 `model_type`이 `qwen3_5_mtp`인 별도 디렉터리로 분리한 뒤에만 사용할 수 있었다. 저장소의 splitter는 GLM-4.7-Flash 레이아웃(`glm4_moe_lite`, [`split_mtp.rs`](../../src/lib/mlxcel-surgery/src/ops/split_mtp.rs))만 지원하므로, raw Qwen base checkpoint에는 speculative decoding으로 가는 지원 경로가 아예 없었다. upstream mlx-vlm은 base checkpoint를 draft model로 넘겼을 때 내장 head를 직접 로드하고([Neywa-Labs/mlx-vlm#2457](https://github.com/Neywa-Labs/mlx-vlm/pull/2457)), `num_nextn_predict_layers`로 native MTP를 감지하며([Neywa-Labs/mlx-vlm#2120](https://github.com/Neywa-Labs/mlx-vlm/pull/2120)), splitter에 text-only alias도 등록했다([Neywa-Labs/mlx-vlm#2677](https://github.com/Neywa-Labs/mlx-vlm/pull/2677)).

### 1.2 기존 문제점

- **Resolver 사각지대**: `drafter_kind_by_model_type()`에 `qwen3_5`, `qwen3_5_text`, `deepseek_v3`, MoE alias 항목이 없었다. 알 수 없는 drafter 디렉터리는 `DEFAULT_DRAFTER_KIND`(DFlash)로 떨어져 DFlash loader 안에서 실패했다.
- **잘못된 계열의 오류**: core `load_drafter`의 `Mtp` arm은 알 수 없는 `model_type`을 `Gemma4AssistantDraftModel::from_path`로 보냈다. 따라서 Qwen 또는 DeepSeek base checkpoint는 실제 계열도, 실제 원인도 지목하지 않는 Gemma 4 weight inventory 오류를 냈다.
- **splitter 부재**: `mlxcel split-mtp`는 `glm4_moe_lite`만 처리하므로, 문서화된 별도 디렉터리 경로를 Qwen 3.5 head에 쓸 수 없었다.
- **결합된 변경**: 감지만 넣으면 base checkpoint가 이를 구성할 수 없는 loader로 라우팅되고, loader만 넣으면 resolution이 `Mtp`를 선택하지 않아 도달할 수 없다. 두 변경은 함께 들어와야 했다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|-------------|
| generic 규칙이 이후에 추가되는 계열별 arm보다 아래에 있지 않아 해당 계열을 가로챈다 | 중간 | 낮음 |
| `mtp.*` 접두사 텐서를 우연히 가진 알 수 없는 drafter 디렉터리가 MTP로 resolve된다 | 중간 | 낮음 |
| `deepseek_v3`, `glm4_moe_lite`, `qwen3_5_moe` 사용자가 기존 Gemma inventory 오류 대신 이름 있는 거부를 보게 된다 | 낮음 | 높음 (의도된 동작) |
| resolution이 알 수 없는 디렉터리의 safetensors header를 읽으므로 손상된 shard가 load가 아니라 resolve 시점에 드러난다 | 낮음 | 낮음 |
| base-head 경로에 CI 실제 체크포인트 커버리지가 없다(실제 테스트가 `#[ignore]`) | 중간 | 중간 |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

**체크리스트:**
- [x] 입력 검증: 새 표면은 drafter 디렉터리의 `config.json`과 safetensors index다. 감지는 관대하게 파싱하고(config가 없거나 잘못되면 `false`), 구성은 엄격하게 파싱해 잘못된 `model_type`, 없는 `text_config`, 없는 head를 거부한다.
- [ ] 인증/인가: 해당 없음, 로컬 추론 런타임이다.
- [ ] 데이터 암호화: 해당 없음.
- [x] 로깅: load 경로는 drafter 디렉터리, 텐서 수, resident bytes와 GiB를 기록한다. 프롬프트나 weight 내용은 기록하지 않는다.

**발견된 문제:**

| 문제 | 심각도 | 상태 |
|------|--------|------|
| 없음 | - | - |

### 2.2 성능 관점

이 변경은 연산을 추가하지 않으며 round loop, kernel, sampling, cache 처리를 건드리지 않는다. 실행 시 비용은 drafter load 시점에만 발생한다.

**성능 영향:**

| 영역 | 이전 | 이후 | 효과 |
|------|------|------|------|
| raw base checkpoint를 drafter로 로드 | split 디렉터리 없이는 미지원 | checkpoint index와 `mtp.*` 텐서를 담은 shard만 연다 | target shard 데이터를 두 번 읽지 않는다 |
| Drafter 상주 메모리 | 전체 loader로 target을 다시 읽음(이전에는 불가능) | head 텐서만 | 기록되는 resident 크기는 head의 크기다 |
| 지속 decode | 변화 없음 | 변화 없음 | split drafter와 같은 MTP round loop |

acceptance는 측정되었고, 이 base-head 조합의 decode throughput은 측정되지 않았다. 부록 B를 참고한다.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: CLI나 API 제거는 없다. `DrafterError`는 `#[non_exhaustive]`이므로 `NoBundledDrafterRuntime` 추가는 wildcard를 이미 처리하는 downstream `match`를 깨지 않는다.
- **동작 변경**: `deepseek_v3`, `glm4_moe_lite`, `qwen3_5_moe`, `qwen3_5_moe_text`를 drafter로 넘기면 Gemma 4 assistant inventory 오류 대신 계열별 힌트가 붙은 이름 있는 오류가 난다. `glm4_moe_lite`는 `mlxcel split-mtp`를 안내하고, MoE Qwen 계열은 `--draft-model` 없이 서빙하라고 안내한다.
- **새 의존성**: 없음.
- **호환성**: `--draft-model` / `--model-draft`와 `--draft-kind`의 의미는 그대로다. 명시적 `--draft-kind`는 자동 감지보다 우선하며, 잘못된 선택을 포함해 mismatch 경고를 계속 낸다.

### 2.4 코드 품질 관점

- **테스트 커버리지**: 테스트 13개 추가(`#[ignore]` 실제 체크포인트 테스트 1개 포함). config와 텐서로부터의 감지, 계열별 거부, `from_base_checkpoint` inventory, head 없는 fixture와 text-only fixture, `qwen4_exp` 회귀 방지를 다룬다.
- **코드 복잡도**: `drafter/mod.rs`가 288줄 늘었고 대부분 감지 helper, 거부 힌트, 테스트다. 새 model 생성자는 문서를 포함해 약 110줄이다.
- **기술 부채**: 소폭 감소. YaRN 설치가 `install_qwen35_mtp_yarn`으로 추출되어 split 경로와 base 경로가 중복 없이 공유한다.

---

## 3. 기술적 선택과 그 이유

### 3.1 계열별 arm 뒤에 generic 규칙으로 resolver에서 감지

**컨텍스트:**
base checkpoint는 어떤 loader보다 먼저 `DrafterKind::Mtp`로 resolve되어야 한다. `mlxcel generate`, server drafter slot, `speculative_bench`가 모두 `resolve_drafter_kind`를 먼저 호출하기 때문이다. 여러 계열에는 이미 전용 감지 arm이 있고, `qwen4_exp`는 head가 없는 conversion을 위해 의도적으로 이전 resolution을 유지한다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| A: `qwen3_5`, `qwen3_5_text`, `deepseek_v3`, MoE alias를 `drafter_kind_by_model_type()`에 추가 | 단순한 lookup | model type은 drafter kind가 아니다. MoE alias를 `Mtp`로 매핑하고 `qwen4_exp` 특례를 우회하며, 일부 계열에 runtime이 없다는 사실을 숨긴다 |
| B: 각 호출부에서 감지 | resolver 변경 없음 | 세 호출부가 규칙을 중복하고, loader를 직접 호출하는 경로는 여전히 남는다 |
| **선택: C: 모든 계열별 arm 뒤의 generic 규칙** | 구현이 하나이고 기존 우선순위를 보존하며 모든 호출부에서 동작 | 새 계열 추가 시 순서 규율이 필요하다 |

**선택 이유:**
규칙은 `kind.is_none()`(명시적 선택 우선), `expected.is_none()`(kind map이 이미 분류한 디렉터리 제외), `model_type != "qwen4_exp"`로 제한된다. 그리고 `config_declares_mtp_layers()` 또는 `has_native_mtp_tensors()`가 참이면 `Mtp`로 resolve한다. Gemma 4 kind-map 경로, Inkling, Inkling 2 DSpark, `qwen4_exp` 뒤에 있으므로 자체 bundled drafter를 가진 계열은 절대 가로채이지 않는다. 코드 주석에는 issue #3262의 DeepSeek-V4.1 DSpark arm을 이 블록 위에 넣어야 하고, fall-through가 가능하면 exclusion에도 추가해야 한다고 기록했다.

**트레이드오프:**
순서가 이제 계약의 일부이며, 그 계약은 타입 시스템이 아니라 코드 주석으로 강제된다. `qwen4_exp` 회귀 테스트가 규칙이 위로 올라가지 않게 막는 guard다. 또한 config가 아무것도 선언하지 않을 때 감지가 텐서 header를 조회하므로, 손상된 safetensors shard를 가진 알 수 없는 디렉터리는 이후 loader가 아니라 resolution 중에 실패한다.

### 3.2 index-filtered load로 head 구성

**컨텍스트:**
base checkpoint는 target이기도 하다. 일반 model loader로 두 번째 로드하면 모든 shard를 두 번 읽고 drafter가 target 크기로 상주해, 작은 head를 쓰는 의미가 사라진다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| A: base checkpoint에 기존 `from_path` 호출 | 새 loader 코드 없음 | `from_path`는 split 디렉터리를 기대한다. target 텐서가 엄격한 inventory에서 실패하고 모든 shard를 읽는다 |
| B: 이미 로드된 target weight를 drafter에 전달 | 중복 읽기 없음 | path만 받는 `load_drafter` 인터페이스와 세 호출부를 바꾸고, drafter의 dtype/quantization 정책을 target의 로드 상태에 결합한다 |
| **선택: C: `load_weights_from_dir_index_filtered(path, is_native_mtp_tensor_name)`** | head 텐서만 읽고 기존 인터페이스를 유지하며 drafter 자체 정책을 보존 | index와 head shard를 다시 연다. target에 비하면 저렴하다 |

**선택 이유:**
`from_base_checkpoint`는 이후 split 경로와 정확히 같은 pipeline을 실행한다. `sanitize_weights`(`mtp.` 제거와 head norm에 +1.0 RMSNorm shift 적용), `quantize_dense_projections`, `apply_drafter_load_dtype_policy`, 엄격한 inventory를 가진 `from_weights`다. 선택 결과가 비면 missing weight 실패 대신 `NoEmbeddedMtpHead`로 이름을 밝혀 반환한다. index-filtered loader는 유지할 텐서를 하나라도 담은 shard만 열고, index에 없는 safetensors 파일도 유지 이름으로 필터링해 스캔한다.

**트레이드오프:**
생성자는 checkpoint에 사용 가능한 index 또는 소규모 shard 집합이 있어야 한다. head를 target과 함께 담은 단일 shard는 통째로 열리므로(이름은 여전히 필터링), "두 번 로드하지 않음" 보장은 공개 레이아웃인 indexed multi-shard checkpoint에서 가장 강하다.

### 3.3 text-only 루트를 text config로 취급

**컨텍스트:**
multimodal `qwen3_5` export는 text geometry와 `mtp_num_hidden_layers`를 `text_config` 아래에 둔다. text-only `qwen3_5_text` export에는 중첩 블록이 없고 루트 config가 곧 text config다. upstream은 둘 다 splitter 입력으로 등록했다([Neywa-Labs/mlx-vlm#2677](https://github.com/Neywa-Labs/mlx-vlm/pull/2677)).

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| A: 모든 레이아웃에 `text_config` 요구 | 코드 경로 하나 | text-only export를 거부한다 |
| B: 루트를 drafter config로 파싱 | 매핑 코드가 조금 적음 | 루트 `model_type`은 `qwen3_5_text`이고 target 전용 필드를 담는다. drafter의 inventory와 검증이 거부한다 |
| **선택: C: `qwen3_5`는 `text_config`, `qwen3_5_text`는 루트 파싱** | 두 레이아웃 모두 동작하고 엄격한 검증 유지 | 명시적 분기 하나 |

**선택 이유:**
`base_config`는 먼저 루트 `model_type`을 읽고 `QWEN35_BASE_MODEL_TYPES` 밖이면 거부하므로, 분기가 무관한 checkpoint에 도달할 수 없다. 그다음 파일 전체가 아니라 `Qwen35MtpTextConfig`만 역직렬화하고, `block_size: None`으로 `Qwen35MtpConfig`를 만들어 `normalize()`가 `mtp_num_hidden_layers + 2`를 유도하게 한다. 0.8B checkpoint(1 layer)에서는 block 3이며, split 경로가 유도하는 폭과 같다.

**트레이드오프:**
분기는 상수 목록에 더해 문자열 `"qwen3_5_text"`를 직접 검사한다. 향후 text-only alias가 추가되면 목록과 분기를 모두 고쳐야 하지만, loader가 검증에 쓰는 단일 지점이 목록이므로 영향 범위는 제한적이다.

### 3.4 runtime이 없는 head 보유 계열을 이름으로 거부

**컨텍스트:**
`deepseek_v3`, `glm4_moe_lite`, MoE Qwen alias는 MTP 깊이를 선언하지만 bundled runtime이 없다. dense-only drafter는 `normalize()`에서 MoE text config를 거부한다. Gemma 4 loader로 떨어지면 엉뚱한 계열에 대한 오류가 났다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| A: Gemma 4 fallback 유지 | 새 코드 없음 | 오해를 부르는 오류이고 실제 역량 공백을 숨긴다 |
| B: 모든 계열에 generic MTP load 시도 | 경로 하나 | dense decoder layer는 MoE head를 실행할 수 없다. 나중에 shape 또는 inventory 오류로 실패한다 |
| **선택: C: `DrafterError::NoBundledDrafterRuntime { model_type, hint }`** | 가장 이른 지점에서 계열과 해결책을 밝힌다 | error variant 하나 추가 |

**선택 이유:**
거부는 두 곳에 있다. MoE alias는 `Mtp` dispatch에 명시적 arm이 있다. 다른 base 계열은 `_` fallback에 도달하며, 이 경로는 `config_declares_mtp_layers(path)`가 참일 때만 거부한다. 이 조건이 MTP 깊이를 선언하지 않는 수제 Gemma fixture의 기존 Gemma 경로를 보존한다. 힌트는 계열별이다. `glm4_moe_lite`는 `mlxcel split-mtp`를, MoE Qwen 계열은 `--draft-model` 없이 서빙하라고 안내한다.

**트레이드오프:**
`deepseek_v3`에 명시적 `--draft-kind mtp`를 주고 config에 깊이 선언이 없으면 여전히 Gemma loader로 간다. 코드가 잘못 표기된 fixture와 실제 base checkpoint를 구분할 수 없기 때문이다. 이는 의도된 동작이다. 명시적 kind는 우선한다.

### 3.5 두 load 경로 모두에서 binary crate가 YaRN 설치

**컨텍스트:**
Qwen 3.5 MTP drafter는 `rope_parameters`가 선언하면 YaRN rotation table이 필요하다(issue #3479). table builder는 binary crate(`models::qwen3_5::qwen35_yarn`)에 있어 core가 닿을 수 없으므로, core의 생성자는 이를 설치할 수 없다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| A: base 경로에서 YaRN 생략 | 배선 없음 | YaRN scaling을 쓰는 base checkpoint가 잘못된 rotation으로 draft한다 |
| B: base arm에 install 블록 복제 | 국소 변경 | 같은 config lookup과 setter가 두 벌이 된다 |
| **선택: C: `install_qwen35_mtp_yarn` 추출 후 두 arm에서 호출** | 구현 하나, split 경로 불변 | 엄격한 범위 밖의 작은 refactor |

**선택 이유:**
`src/models/drafter_loader.rs`는 이미 `QWEN35_MTP_MODEL_TYPE`을 core에 위임하기 전에 가로채 YaRN을 설치한다. 새 base arm도 공유 helper를 통해 같은 일을 한다. core의 `load_drafter`를 직접 호출하는 경로(현재는 테스트)는 table 없이 모델을 얻고, 모든 binary 호출부는 wrapper를 거친다.

**트레이드오프:**
"core가 모델을 만들고 binary가 마무리한다"는 분리가 이제 두 경로에 쓰이므로 계층이 더 잘 드러나지만 단순해지지는 않는다. core의 `from_base_checkpoint`는 테스트와 향후 비-YaRN 구성에서 독립적으로 사용할 수 있다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[이전]
base checkpoint --resolve_drafter_kind--> (kind-map 항목 없음)
                --> DEFAULT_DRAFTER_KIND (DFlash)
                --> DFlash loader: unsupported model type

base checkpoint --resolve_drafter_kind + --draft-kind mtp--> Mtp
                --> core load_drafter: 알 수 없는 model_type
                --> Gemma4AssistantDraftModel: 잘못된 계열 inventory 오류

[이후]
base checkpoint --resolve_drafter_kind--> generic bundled-MTP 규칙
                (config 깊이 OR mtp.* 텐서)
                --> DrafterKind::Mtp
                --> qwen3_5 / qwen3_5_text:
                      from_base_checkpoint
                        -> index-filtered mtp.* load
                        -> sanitize / quantize / dtype policy
                        -> Qwen35MtpDraftModel
                      (binary wrapper가 YaRN 설치)
                --> qwen3_5_moe / qwen3_5_moe_text:
                      NoBundledDrafterRuntime (계열별 힌트)
                --> 그 밖에 head를 선언한 계열:
                      NoBundledDrafterRuntime (계열별 힌트)
```

### 4.2 주요 코드 변경

**파일: [`src/lib/mlxcel-core/src/drafter/mod.rs`](../../src/lib/mlxcel-core/src/drafter/mod.rs)**

```rust
if kind.is_none()
    && expected.is_none()
    && model_type.as_deref() != Some(QWEN4_EXP_MODEL_TYPE)
    && (config_declares_mtp_layers(model_path) || has_native_mtp_tensors(model_path)?)
{
    tracing::info!(/* ... */ "Auto-detected a base checkpoint's bundled MTP head ...");
    return Ok(DrafterKind::Mtp);
}
```

**변경 이유:** generic probe를 모든 계열별 arm 뒤에 두고, kind map이 이미 분류한 항목을 건너뛰며, `qwen4_exp` 특례를 보존한다. `config_declares_mtp_layers`는 루트 또는 `text_config`의 `mtp_num_hidden_layers`나 `num_nextn_predict_layers`를 읽고, `has_native_mtp_tensors`는 `dir_has_tensor_name`으로 safetensors header를 읽는다.

```rust
Some(mt) if QWEN35_BASE_MODEL_TYPES.contains(&mt) => {
    let model = qwen3_5_mtp::Qwen35MtpDraftModel::from_base_checkpoint(path)?;
    Ok((Box::new(model), resolved))
}
Some(mt) if QWEN35_MOE_BASE_MODEL_TYPES.contains(&mt) => {
    Err(no_bundled_drafter_runtime(mt))
}
```

**변경 이유:** `Mtp` arm 안에서 drafter 자체 `model_type`으로 dispatch하며, Gemma 4 fallback보다 앞에 둔다.

**파일: [`src/lib/mlxcel-core/src/drafter/qwen3_5_mtp/model.rs`](../../src/lib/mlxcel-core/src/drafter/qwen3_5_mtp/model.rs)**

```rust
let config = Self::base_config(path)?;
let mut weights = crate::weights::load_weights_from_dir_index_filtered(
    path,
    crate::drafter::is_native_mtp_tensor_name,
)?;
if weights.is_empty() {
    return Err(DrafterError::NoEmbeddedMtpHead { path: path.display().to_string() });
}
Self::sanitize_weights(&mut weights);
Self::quantize_dense_projections(&mut weights, &config)?;
apply_drafter_load_dtype_policy(&mut weights);
```

**변경 이유:** 내장 텐서로 head를 구성하되 split 경로와 같은 후처리를 적용하고, target 텐서는 materialize하지 않는다.

**파일: [`src/models/drafter_loader.rs`](../../src/models/drafter_loader.rs)**

```rust
Some(mt) if QWEN35_BASE_MODEL_TYPES.contains(&mt) => {
    let model = install_qwen35_mtp_yarn(Qwen35MtpDraftModel::from_base_checkpoint(path)?)?;
    return Ok((Box::new(model), resolved));
}
```

**변경 이유:** base config가 선언한 YaRN table을 split 경로와 공유하는 helper로 적용한다.

### 4.3 데이터 모델 변경

해당 없음. schema, 직렬화 형식, checkpoint 레이아웃을 바꾸지 않는다. 기존 raw Hugging Face `mtp.*` 레이아웃을 소비한다.

---

## 5. 학습 포인트

### 5.1 self-drafter로서의 multi-token prediction

**개념:**
speculative decoding에서 작은 drafter가 여러 토큰을 제안하고 target이 한 번의 forward로 검증한다. MTP는 target 계열이 그 drafter를 추가 head로 제공하게 하며, target의 hidden state에서 미래 위치를 예측하도록 학습된다. head가 같은 checkpoint의 일부이므로 조합은 구조적으로 정확하다. tokenizer나 vocabulary mismatch가 생길 수 없다.

**이 PR에서의 적용:**
head를 target 디렉터리에서 로드해 기존 `Qwen35MtpDraftModel`에 붙인다. target이 accept된 모든 위치를 결정하므로 drafter는 속도와 acceptance에만 영향을 주고 sampled stream은 바꿀 수 없다.

**일반적인 사용 사례:**
- head를 유지하는 conversion(raw base checkpoint)을 서빙할 때.
- mlx-community Qwen target처럼 quantized conversion이 `mtp.*`를 삭제한 경우 공개 split head와 조합할 때.
- 계열의 head가 MoE이고 runtime이 dense-only일 때 조합을 조기에 거부할 때.

### 5.2 index-filtered checkpoint loading

**개념:**
sharded safetensors checkpoint는 모든 텐서 이름을 shard 파일로 매핑하는 `model.safetensors.index.json`을 함께 배포한다. 일부만 원하는 loader는 index를 조회해 원하는 이름을 하나라도 담은 shard를 모으고 그것만 연다. 나머지 shard의 텐서 데이터는 읽지 않는다.

**이 PR에서의 적용:**
`load_weights_from_dir_index_filtered(dir, is_native_mtp_tensor_name)`이 "target을 두 번 로드하지 않는다"의 전부다. 테스트 fixture가 이 보장을 관찰 가능하게 만든다. `mtp.*` 텐서는 정상 `mtp.safetensors`에 있고, target 텐서는 `not safetensors` 바이트를 담은 `target.safetensors`에 매핑된다. target shard를 건드리는 loader는 실패한다.

**일반적인 사용 사례:**
- 전체 checkpoint에서 내장 head, adapter, 추가 module만 로드할 때.
- 전체 I/O 비용 없이 checkpoint를 검사할 때.
- drafter 상주 메모리를 drafter 자체 weight 크기로 유지할 때.

### 5.3 resolver 우선순위와 명시적 사용자 선택

**개념:**
`resolve_drafter_kind`에는 네 계층이 있다. 명시적 `--draft-kind`, 정적 `model_type` map, 계열별 probe(Inkling, Inkling 2 DSpark, `qwen4_exp`), default다. 새 generic probe는 default 앞, 모든 특정 probe 뒤에 들어가는 다섯 번째 계층이다.

**이 PR에서의 적용:**
이 순서가 기존 자동 감지를 회귀시키지 않게 한다. `qwen4_exp` 테스트가 구체적 guard다. `mtp_num_hidden_layers`를 선언하지만 head 텐서가 없는 `qwen4_exp` config는 전용 arm이 의도적으로 그렇게 하므로 여전히 이전 default로 resolve되어야 한다.

**일반적인 사용 사례:**
- 기존 flag의 의미를 바꾸지 않고 역량을 추가할 때.
- 잘못된 경우에도 경고와 함께 운영자의 명시적 선택을 우선할 때.

---

## 6. 추가 학습 리소스

### 핵심 키워드

| 키워드 | 설명 | 이 PR에서의 관련성 |
|--------|------|--------------------|
| MTP | speculative drafter로 쓰이는 multi-token prediction head | 이 PR이 가능하게 하는 기능 |
| Acceptance rate | 제안된 draft 토큰 중 accept된 비율 | 부록 B의 핵심 품질 지표 |
| Block size | bonus를 포함해 한 draft round가 검증하는 토큰 수 | `mtp_num_hidden_layers + 2`로 유도, 0.8B checkpoint는 3 |
| Index-filtered load | 원하는 텐서를 담은 shard만 읽기 | target을 두 번 로드하지 않게 한다 |
| `model_type` | Hugging Face config 필드 | resolver와 loader dispatch를 결정 |
| YaRN | `rope_parameters`에 선언되는 rotary scaling | binary wrapper가 두 load 경로에 설치 |
| `NoBundledDrafterRuntime` | 새 이름 있는 거부 | 오해를 부르는 Gemma 4 loader 오류를 대체 |

### 관련 기술/프레임워크

- **MLX**: 런타임이 기반으로 하는 Apple Silicon 배열 프레임워크.
  - 공식 문서: https://ml-explore.github.io/mlx/
- **mlx-vlm**: drafter 동작과 splitter 등록의 upstream Python 참조 구현.
  - 저장소: https://github.com/Neywa-Labs/mlx-vlm
  - Qwen 3.5 MTP README: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/qwen3_5_mtp/README.md
  - MTP splitter registry: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/mtp_split.py
- **safetensors**: checkpoint 형식과 shard index.
  - 저장소: https://github.com/huggingface/safetensors

### 관련 PR/이슈

- Issue #2400: bundled Qwen 3.5 MTP 로딩의 요청과 acceptance criteria, text-only scope extension 포함.
- [Neywa-Labs/mlx-vlm#2457](https://github.com/Neywa-Labs/mlx-vlm/pull/2457): upstream CLI와 server에서 bundled drafter를 직접 로드.
- [Neywa-Labs/mlx-vlm#2120](https://github.com/Neywa-Labs/mlx-vlm/pull/2120): `num_nextn_predict_layers`로 native MTP 감지.
- [Neywa-Labs/mlx-vlm#2677](https://github.com/Neywa-Labs/mlx-vlm/pull/2677): `qwen3_5_text`와 `qwen3_5_moe_text` alias 등록.
- PR #3479: Qwen 3.5 MTP drafter layer에 YaRN rope scaling 적용. 이 PR이 그 helper를 base 경로에 재사용한다.
- PR #2917: `qwen4_exp` checkpoint 자체 head를 drafter로 사용. generic 규칙은 해당 model type을 의도적으로 제외한다.
- Issue #3262: DeepSeek-V4.1 bundled DSpark drafter. 해당 arm은 generic 규칙 위에 들어가야 한다.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 8 |
| 추가 라인 | +649 |
| 삭제 라인 | -12 |
| 추가 테스트 | 13 (`#[ignore]` 실제 체크포인트 테스트 1개 포함) |
| 집중 테스트 실행 | 348 passed, 0 failed, 2 ignored |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|-----|------|
| 기능 | 3 파일 | generic resolver 규칙, `NoBundledDrafterRuntime`, `from_base_checkpoint`, binary YaRN 배선 |
| 테스트 | 2 파일 | `drafter/mod.rs`의 resolver/거부 테스트 9개, `qwen3_5_mtp/tests.rs`의 loader 테스트 4개 |
| 문서 | 3 파일 | `supported-models.md`, `speculative-acceptance.md`, `benchmarks.md` |
| CLI 도움말 | 1 파일 | `mlx_server.rs`의 `--model-draft` 설명 |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `0082665b1` | feat | load a Qwen 3.5 base checkpoint's bundled MTP head |

---

## 8. 후속 조치

### 완료 필요

- [ ] base-head 경로의 실제 체크포인트 커버리지를 추가한다. `real_base_checkpoint_loads_the_bundled_head` 테스트는 `#[ignore]`이고 `MLXCEL_TEST_QWEN35_MTP_BASE`가 필요하다. 이 변수를 설정하는 job이 없으면 CI는 실제 base checkpoint를 한 번도 실행하지 않는다.
- [ ] 최소 한 target host에서 base-head 조합의 decode throughput을 측정한다. PR은 acceptance와 byte-identity만 기록했고 tokens per second는 기록하지 않았다.
- [ ] issue #3262 구현 시 DeepSeek-V4.1 DSpark arm을 generic bundled-MTP 규칙 위에 넣고, fall-through가 가능하면 해당 model type을 exclusion에 추가한다.

### 모니터링 필요

- drafter load 로그가 base 경로의 `tensors`와 `resident_gib`를 보고한다. resident 크기가 target이 아니라 head의 크기인지 확인한다.
- CLI는 실행 후 stderr에 acceptance와 draft-forward counter를 출력한다. base 조합에서 acceptance가 0에 가까우면 head 레이아웃이나 rope mismatch를 의심한다.

### 향후 개선 사항

- `mtp.*`를 삭제한 conversion을 위해 `mlxcel split-mtp`에 `qwen3_5` splitter를 추가한다. 이 PR은 head가 있을 때 split 디렉터리의 필요를 없앤 것이지, 없을 때의 필요를 없앤 것이 아니다.
- MoE decoder layer를 실행할 수 있는 drafter가 생기면 bundled MoE Qwen head를 지원한다. 현재 `qwen3_5_moe`와 `qwen3_5_moe_text`는 이름으로 거부된다.
- 기존 27B 측정과 함께 0.8B 조합의 head resident 크기를 문서나 benchmark note에 기록한다.

---

## 부록

### A. 테스트 결과

| 명령 | 결과 |
|------|------|
| `cargo test --profile test-fast -p mlxcel-core drafter::` | 348 passed, 0 failed, 2 ignored, 2310 filtered out |
| `cargo fmt --check` | 통과 |
| `cargo clippy -p mlxcel-core --lib --tests -- -D warnings` | 통과 |

이 리포트를 위해 집중 테스트를 다시 실행해 PR의 348/0/2 결과를 재현했다. repository 전체 root clippy는 이 변경이 건드리지 않는 `src/vision/dense/preprocess.rs`와 `src/vision/encoders/qwen3_vl_tests.rs`의 기존 lint로 막혀 있고, 변경된 root 파일에 대한 clippy는 아무것도 보고하지 않는다.

새 테스트:

| 테스트 | 입증 내용 |
|--------|-----------|
| `qwen35_base_config_with_mtp_layers_resolves_to_mtp` | `text_config.mtp_num_hidden_layers`로 감지 |
| `deepseek_v3_config_with_num_nextn_predict_layers_resolves_to_mtp` | Qwen 키가 아닌 generic config 키 |
| `qwen35_text_root_config_with_mtp_layers_resolves_to_mtp` | text-only 루트 레이아웃 |
| `bundled_mtp_tensor_presence_alone_resolves_to_mtp` | config 선언 없이 텐서 존재만으로 감지 |
| `plain_dflash_dir_still_resolves_to_dflash` | DFlash default가 그대로 유지됨 |
| `qwen4_exp_config_declaring_mtp_depth_without_tensors_keeps_the_old_resolution` | generic 규칙이 `qwen4_exp`를 가로채지 않음 |
| `load_refuses_deepseek_v3_bundled_head_by_name` | 이름 있는 거부, Gemma 언급 없음 |
| `load_refuses_qwen35_moe_text_bundled_head_by_name` | MoE alias 거부 |
| `load_refuses_glm4_moe_lite_target_with_the_split_mtp_hint` | 거부 메시지에 `split-mtp` 힌트 포함 |
| `from_base_checkpoint_loads_only_mtp_tensors_and_matches_the_split_inventory` | head만 로드하고 inventory가 split과 동일, target shard는 의도적으로 무효 |
| `from_base_checkpoint_reads_a_text_only_root_as_its_text_config` | 두 base 레이아웃이 같은 sanitized inventory를 구성 |
| `from_base_checkpoint_refuses_a_head_less_conversion` | 깊이 선언만 있고 텐서가 없으면 `NoEmbeddedMtpHead` |
| `real_base_checkpoint_loads_the_bundled_head` (`#[ignore]`) | 실제 `Qwen/Qwen3.5-0.8B` 로드, 수동 실행 |

### B. 성능 벤치마크

| 실행 | 결과 |
|------|------|
| Offline CLI, `Qwen/Qwen3.5-0.8B`를 `-m`과 `--draft-model`로 사용, greedy 128 tokens | MTP 51 rounds, 152 proposed, 77 accepted, acceptance 0.507. 258자 completion이 `--draft-model` 없는 실행과 byte-identical |
| Server, 같은 디렉터리를 `--model`과 `--model-draft`로 사용 | 128 tokens를 33 rounds로, 95 accepted draft tokens, acceptance 0.969 |
| Host | PR 설명에 기록되지 않음 |
| Decode throughput | 이 조합에 대해 측정되지 않음 |

프롬프트는 temperature 0에서 `Write a quicksort in Python.`이었다. byte-identity는 MTP 경로의 exactness 계약이다. target이 모든 위치를 검증하므로 올바른 head 조합은 greedy stream을 바꿀 수 없다.

### C. 참고 자료

- [mlx-vlm의 Qwen 3.5 MTP bundled-head 동작](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/qwen3_5_mtp/README.md)
- [mlx-vlm MTP splitter registry](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/mtp_split.py)
- [MLX 문서](https://ml-explore.github.io/mlx/)
- [safetensors](https://github.com/huggingface/safetensors)
- 저장소 문서: [`docs/speculative-acceptance.md`](../../docs/speculative-acceptance.md), [`docs/supported-models.md`](../../docs/supported-models.md), [`docs/benchmarks.md`](../../docs/benchmarks.md)
