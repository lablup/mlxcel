# 기술 보고서: PR #3681 - Nemotron 3.5 Super VL (nemotron_h_omni)

**작성일**: 2026-12-02

**상태**: Open, 머지 전. Nemotron 3.5 Super VL과 Nemotron 3 Nano Omni를 모두 실제 4-bit 체크포인트로 실행했고, 변경 arm과 되돌린 arm의 수치를 트레이스로 비교했다. NVFP4 팩, `mlx_vlm.generate` 교차 검증, `OpenXLA feature compile` 잡은 검증되지 않았다(8절 참고).

**언어**: Rust (모델 지원 문서 포함)

**위험도**: Medium. Super VL에 대해서는 추가적인 변경이지만, float32 리사이즈와 float32 position-embedding 리샘플이 Nano Omni 수치도 움직이며, 패리티 주장은 `mlx_vlm`이 아니라 이전 Rust arm과 비교한 결과다.

---

## 요약

Nemotron 3.5 Super VL은 120B-A12B 하이브리드 VLM으로, 디코더는 mlxcel이 이미 지원하는 Nemotron-H 스택이고 비전 쪽은 Nemotron 3 Nano Omni와 같은 C-RADIOv2.5-H 타워와 `mlp1` 프로젝터다. 이 PR은 기존 Omni 경로가 이를 로드하도록 `nemotron_h_omni` 모델 타입을 라우팅하고, 새 가중치 이름을 sanitize하고, 선택적 vision final LayerNorm을 붙이고, `null` `sound_config`를 허용한다. 또한 Python 레퍼런스와 달랐던 공유 이미지 경로의 수치 세 가지를 고친다: 리사이즈를 반올림되지 않은 픽셀에 대한 float32 안티앨리어스 bicubic으로 수행하고, RADIO position 테이블을 float32로 리샘플하고, 토큰 수가 다른 여러 이미지의 특징을 행 축으로 연결한다. 두 패밀리 모두 변경 arm과 되돌린 arm으로 트레이스했고, 변경은 레퍼런스 자체가 미결로 남긴 위치만 움직였다.

---

## 1. 문제 정의

### 1.1 배경

Nemotron 3.5 Super VL은 `model_type: nemotron_h_omni`, 아키텍처 `NemotronH_Omni_Reasoning_V3`로 배포된다. 텍스트 디코더는 mlxcel이 지원하는 Nemotron-H 체크포인트와 같은 인터리브 Mamba / attention / LatentMoE 스케줄(88 레이어, 512 experts, top-22, `moe_latent_size` 1024)이고, 비전 경로는 Nemotron 3 Nano Omni가 쓰는 C-RADIOv2.5-H 타워와 `mlp1` 프로젝터다. 따라서 두 모델은 런타임의 거의 전부를 공유하므로 별도 모델 패밀리가 필요하지 않다. 다만 Super VL의 config와 체크포인트는 기존 로더와 이미지 경로가 처리하지 못하던 몇 가지에서 Nano Omni와 다르다.

이미지 경로에도 `mlx_vlm` 레퍼런스와의 수치 차이가 세 가지 있었는데, Nano Omni가 그럴듯한 설명을 계속 내놓았기 때문에 드러나지 않았다. 레퍼런스는 float32 `[0, 255]` 픽셀을 정규화 전에 안티앨리어스 bicubic 커널로 리사이즈하지만, mlxcel은 `image` 크레이트의 CatmullRom 경로로 u8 이미지를 리사이즈해 반올림과 클리핑이 먼저 일어났다. 레퍼런스는 학습된 RADIO position 테이블을 리샘플 전에 float32로 캐스팅하지만, mlxcel은 저장된 활성화 dtype으로 리샘플했다. 그리고 다중 이미지 경로는 이미지별 `[1, n_i, H]` 특징을 axis 0으로 연결했는데, 두 이미지의 토큰 수가 다르면 곧바로 shape 에러가 된다.

### 1.2 기존 문제점

- **라우팅 없음**: `nemotron_h_omni`가 detection과 아키텍처 레지스트리에 없어서 `mlxcel arch --json`에 나오지 않았고, Super VL 체크포인트가 Omni VLM 로더에 도달하지 못했다.
- **로더가 config를 거부**: Super VL `config.json`은 `sound_config`를 명시적 `null`로 유지한다. 단순한 `get("sound_config")`는 `null`을 `NemotronOmniAudioConfig`로 역직렬화하려다 실패했고, 오디오 없음으로 처리하지 못했다.
- **가중치 레이아웃**: Super VL 체크포인트는 선택적 final LayerNorm을 `vision_projector.vision_final_layernorm.*`에 저장하고, 레퍼런스가 버리는 학습 전용 `summary_idxs` 텐서를 포함한다. 이름 변경과 삭제가 모두 없었다.
- **선택적 final LayerNorm**: Super VL은 pixel-shuffle reshape 전에 RADIO 특징에 LayerNorm을 적용한다. Nano Omni에는 그런 텐서가 없다. 공유 래퍼에는 이를 붙일 자리가 없었다.
- **리사이즈 수치**: u8 CatmullRom이 정규화 전에 반올림과 클리핑을 했고, 레퍼런스는 float32 `[0, 255]` 픽셀을 `antialias=True`로 리사이즈한다.
- **Position-embedding 수치**: bf16 또는 f16 `pos_embed` 테이블을 해당 dtype으로 리샘플해 보간 가중치가 반올림됐다.
- **혼합 이미지 크기**: 이미지별 특징을 flatten하기 전에 연결해서 `n_1 != n_2`일 때 쌓이지 않고 실패했다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|-------------|
| Super VL이 로드되지 않거나 다른 모델이 조용히 로드됨 | High | 이 변경 없이는 High |
| 공유 리사이즈와 pos-embed 변경이 반올림 이상으로 Nano Omni 출력을 바꿈 | High | Low, 트레이스에서 decided-position 불일치 0 |
| Float 경로가 이미지당 전처리 시간을 늘림 | Low | Low, 전처리는 요청당 한 번 |
| Config가 활성화했는데 선택적 LayerNorm이 조용히 생략됨 | High | Low, 누락 가중치는 이제 텐서 이름을 담은 로드 에러 |
| `mlx_vlm`을 실행하지 않아 레퍼런스 패리티가 미증명 | Medium | 확정, deferral로 기록 |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

이 변경은 새로운 네트워크나 파일 시스템 입력 표면을 추가하지 않는다. 새 값(final-LayerNorm 플래그, `layer_norm_eps`, 이미지 크기)은 모두 체크포인트 메타데이터나 기존 프로세서 경로에서 온다. 새로 생긴 실패 모드는 의도적이다. Config가 final LayerNorm을 활성화했는데 체크포인트에 `vision_final_layernorm.weight`가 없으면, 구조가 다른 모델을 실행하는 대신 로더가 로드를 거부하고 누락된 텐서 이름을 알린다.

**체크리스트:**

- [x] 입력 검증: config 값은 명시적 기본값과 함께 serde로 타입 지정되고, 필수 텐서 누락은 로드 에러다.
- [x] 인증/인가: 해당 없음.
- [x] 데이터 암호화: 해당 없음.
- [x] 로깅: 사용자 데이터를 새로 로깅하지 않으며, 로드 에러는 가중치 키만 언급한다.

**발견된 문제:**

| 문제 | 심각도 | 상태 |
|------|--------|------|
| 없음 | - | - |

### 2.2 성능 관점

체크포인트는 크지만 대상 호스트에서 실행된다. 추가된 float 리사이즈는 이미지당 한 번의 분리형 행렬 수축을 호스트/MLX에서 수행하고 결과를 한 번 eval하므로, 69 GB 로드와 256 토큰 디코드에 비해 무시할 수준이다. PR은 128 GB M1 Ultra에서의 구현 실행 수치를 다음과 같이 보고한다. 이 보고서를 작성하면서 독립적으로 다시 측정하지는 않았다.

| 영역 | 이전 | 이후 | 비고 |
|------|------|------|------|
| Super VL 로드 | 로드 불가 | 19.9-24.5 s | 69.4 GB 팩, 상주 63.43 GB |
| Super VL 텍스트 디코드 | 로드 불가 | 24.17 tok/s | 42 토큰, greedy |
| Super VL 이미지 디코드 | 로드 불가 | 32.29 tok/s | 256 토큰, 이미지 토큰 256 |
| Nano Omni 로드 | 3.8 s | 3.8 s | 상주 16.64 GB, 변화 없음 |
| Nano Omni 이미지 디코드 | 이전 arm 재측정 안 함 | 77.74 tok/s | 256 토큰 |

처리량 수치는 한 호스트에서의 단일 실행이며 벤치마크 스윕이 아니다. 모델이 실행된다는 것과 대략적인 위치를 보여줄 뿐, 회귀 기준선은 아니다.

### 2.3 호환성/의존성 관점

- **호환성 파괴**: 공개 API에는 없음. 공유 이미지 경로가 Nano Omni의 수치 출력을 바꾸지만 이는 동작 변경이지 인터페이스 변경은 아니다.
- **새 의존성**: 없음. Float 리사이즈는 이미 DeepSeek-OCR과 LFM2-VL이 쓰는 `src/vision/encoders/resample_matrix.rs`를 재사용한다.
- **호환성**: Nano Omni 체크포인트는 `vision_final_layernorm = None`으로 계속 로드되고, config에 키가 없으면 `num_nextn_predict_layers > 0`으로 폴백하므로 Nano Omni에서는 꺼지고 MTP를 가진 Super VL 체크포인트에서는 켜진다.
- **체크포인트 범위**: 4-bit `Duckets` 팩을 실행했다. 80.2 GB `nativ-community` NVFP4 팩은 로더 레이아웃을 공유하지만 다운로드하거나 실행하지 않았다.

### 2.4 코드 품질 관점

- **테스트 커버리지**: 새 테스트 7개(부록 A). 라우팅, 가중치 sanitize, config 기본값 조합, 치명적 누락 가중치, 혼합 토큰 수 연결, float 리사이즈 계약, f32 position-embedding 리샘플을 다룬다.
- **코드 복잡도**: 공유 래퍼는 `Option<LayerNorm>` 하나와 빌더 메서드 하나를 얻고, 로더는 작은 헬퍼 세 개와 sanitizer 이름 변경을 얻는다.
- **기술 부채**: 감소. 공유 Omni 이미지 경로의 오래된 수치 차이 두 개를 플래그 뒤에 중복하지 않고 닫았다. PR은 더 새로운 툴체인에서 로컬 clippy 경고 두 개를 보고하는데, 둘 다 이 diff에 없는 파일이고 `origin/main`과 바이트 단위로 동일하므로 툴체인 드리프트이지 회귀가 아니다.

---

## 3. 기술적 선택과 그 이유

### 3.1 Nano Omni 경로를 선택적 LayerNorm과 함께 재사용

**컨텍스트:**
Super VL과 Nano Omni는 디코더 패밀리, RADIO 타워, 프로젝터, 이미지 프로세서, 시퀀스 상태 표면을 공유한다. 차이는 config 키, 가중치 이름 변경, 선택적 LayerNorm, 디코더 크기다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| 새 `NemotronHOmniVlModel`과 로더 | 공유 경로 위험 없음 | 래퍼, 프로세서, 시퀀스 상태 배관이 중복되고 두 복사본이 어긋남 |
| **선택: `NemotronHNanoOmniVlModel`에 `Option<LayerNorm>` 추가** | 단일 코드 경로, 단일 테스트 집합, Nano에는 추가적 | 공유 이미지 경로 변경이 Nano 수치를 움직임 |
| 모든 메서드 안에서 감지 후 분기 | 패밀리별 동작이 명시적 | 분기 확산, 두 패밀리는 선택적 레이어 하나와 config 키만 다름 |

**선택 이유:**
포워드 경로의 유일한 구조적 차이가 선택적 LayerNorm 하나이므로 `Option` 필드가 런타임을 단일 경로로 유지한다. 공유 수치 수정은 Super 전용 동작이 아니라 레퍼런스에 대한 교정이므로 두 패밀리에 적용하는 것이 목적이며, 그래서 두 패밀리 모두 트레이스로 증명했다.

**트레이드오프:**
Nano Omni 출력이 약간 바뀐다. 수정을 Super VL에만 게이팅하는 대안은 오래된 Nano 수치를 보존하는 대신 알려진 레퍼런스 차이를 남긴다. 트레이스는 변경이 undecided 위치만 움직임을 보인다.

### 3.2 u8 CatmullRom 대신 float32 안티앨리어스 bicubic

**컨텍스트:**
레퍼런스 프로세서는 이미지를 정규화 전에 float32 `[0, 255]`로 `resize_bicubic_nhwc(..., antialias=True)`한다. 이전 Rust 경로는 `u8` 이미지에 `DynamicImage::resize_exact(..., FilterType::CatmullRom)`를 사용했다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| Nano는 u8 CatmullRom 유지, Super에 float 추가 | Nano 변화 없음 | 리사이즈 경로 두 개, 알려진 차이 잔존 |
| 새 float bicubic을 직접 작성 | 완전한 제어 | 기존 분리형 커널 중복 |
| **선택: `interp_matrix` + `separable_resample`을 `Cubic, antialias=true`로 재사용** | 레퍼런스 산술과 일치, 커널 하나 공유 | 이미지당 호스트 수축과 eval 한 번 |

**선택 이유:**
`interp_matrix`는 ATen의 `a = -0.5`를 쓰는 PyTorch 안티앨리어스 cubic 공식을 이미 구현하며, 이것이 레퍼런스 리사이즈의 산술이다. 재사용하면 구현이 정직해지고 독립적인 호스트 수축과 비교해 테스트할 수 있다. 새 테스트는 결과가 이전 u8 경로와 다르다는 것도 단언하므로 둘이 반올림만으로 조용히 수렴할 수 없다.

**트레이드오프:**
리사이즈가 float 그리드를 할당하고 eval한다. 이미지 전처리는 요청당 한 번이고 포워드 패스에 비해 작으므로 수용 가능하다.

### 3.3 Position 테이블을 float32로 리샘플한 뒤 다시 캐스팅

**컨텍스트:**
레퍼런스는 보간 전에 `pos_embed`를 float32로 캐스팅하고 이후 활성화 dtype으로 되돌린다. bf16 테이블을 직접 리샘플하면 보간 가중치가 반올림된다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| 저장 dtype으로 리샘플 유지 | 추가 캐스트 없음 | 가중치 반올림, 레퍼런스와 차이 |
| **선택: f32로 캐스팅, 리샘플, 저장 dtype으로 복귀** | 레퍼런스 일치, 테스트가 왕복 후 두 dtype 일치를 증명 | 호출당 캐스트 두 번 |

**선택 이유:**
비용은 이미 메모리에 있는 테이블에 대한 작은 캐스트 두 번이다. 테스트는 같은 값을 bf16과 f32로 저장하고 둘 다 다른 그리드로 리샘플한 뒤, bf16 결과가 f32 결과를 내린 것과 비트 단위로 같아야 한다고 요구한다.

### 3.4 명시적 config 플래그가 우선, 없으면 MTP 레이어에서 추론

**컨텍스트:**
레퍼런스의 `Model.__init__`은 최상위 `vision_final_layernorm`이 명시되면 이를 권위로 삼는다. 키가 없으면 `text_config.num_nextn_predict_layers > 0`으로 기본값을 정하는데, MTP head를 포함한 체크포인트가 LayerNorm 가중치도 포함하기 때문이다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| 명시적 키를 필수로 | 단순 | 키를 생략한 체크포인트를 잘못 처리 |
| 텐서가 있으면 활성화 | Config 로직 없음 | 레퍼런스와 차이, config/텐서 불일치를 숨김 |
| **선택: 명시적 키 우선, 다음 MTP 기본값, `llm_config` 허용** | 레퍼런스 일치, 두 config 형태 처리 | 테스트할 3분기 헬퍼 |

**선택 이유:**
플래그는 레이어가 *기대되는지*를 결정하고, 로더는 이어서 `vision_final_layernorm.weight`를 요구하며 부재를 로드 에러로 처리한다. 이는 "config가 그렇다고 함"과 "체크포인트가 일관되지 않음"을 분리하며, 레퍼런스도 마주칠 실패다.

### 3.5 연결 전에 이미지별 특징을 flatten

**컨텍스트:**
이전 코드는 `[1, n_i, H]` 텐서를 axis 0으로 연결했다. 토큰 수가 다른 이미지에서는 shape 에러다. 레퍼런스는 이미지별 토큰 행을 연결한다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| 최대 토큰 수로 패딩 후 연결 | 끝까지 3D 텐서 유지 | 패딩 행을 scatter에서 마스킹해야 함 |
| **선택: 각 이미지를 `[n_i, H]`로 flatten, axis 0 연결, `[1, sum(n_i), H]`로 reshape** | 혼합 크기에 정확, 마스킹 불필요 | reshape 두 번 |

**선택 이유:**
Scatter는 평탄한 토큰 시퀀스를 소비하므로 배치 축은 끝까지 정보를 담지 않는다. 먼저 flatten하면 연결이 단순한 행 스택이 되고 배치 축은 한 번만 복원하면 된다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
config.json (model_type: nemotron_h_omni)
        |
        v
detection / registry  ->  NemotronHNanoOmniVLM
        |
        v
load_nemotron_h_nano_omni_vlm
  text_config / vision_config / processor_config 파싱
  null sound_config 제거
  sanitize_vision_weights: summary_idxs 삭제, final LayerNorm 이름 변경, mlp1 이름 변경
  기존 Nemotron-H 경로로 텍스트 모델 빌드
  RADIO 타워 + mlp1 프로젝터 빌드
  final LayerNorm 활성화 시: vision_final_layernorm.weight 요구, 부착
        |
        v
NemotronHNanoOmniVlModel
  vision tower -> [선택적 LayerNorm] -> pixel shuffle -> projector
  이미지별 [1, n_i, H] -> [n_i, H] -> 행 연결 -> [1, sum(n_i), H]
        |
        v
텍스트 임베딩에 merge -> Nemotron-H 디코더
```

### 4.2 주요 코드 변경

**파일: `src/vision/nemotron_h_nano_omni_vl.rs`**

이전에는 첫 이미지가 누적기를 초기화하고 이후 이미지가 전체 `[1, n_i, H]` 텐서를 axis 0으로 연결했다. 이후에는 각 이미지를 먼저 flatten하고 배치 축을 마지막에 한 번 복원한다.

```rust
let shape = mlxcel_core::array_shape(&features);
let flat = mlxcel_core::reshape(&features, &[shape[1], shape[2]]);
acc = Some(match acc {
    None => flat,
    Some(previous) => mlxcel_core::concatenate(&previous, &flat, 0),
});
// ...
Some(mlxcel_core::reshape(&acc, &[1, shape[0], shape[1]]))
```

**변경 이유:** 혼합 토큰 수가 이전에는 shape 에러를 냈고, 이제는 행 축으로 쌓인다.

**파일: `src/vision/processors/nemotron_h_nano_omni.rs`**

u8 분기(`DynamicImage::resize_exact(..., FilterType::CatmullRom)`)를 `resize_float_bicubic`으로 교체한다. 이 함수는 축마다 `interp_matrix(..., ResampleKernel::Cubic, true)`를 만들고 `separable_resample`을 적용한 뒤 한 번 eval하고 float 바이트를 읽는다. 같은 크기 요청은 레퍼런스의 크기 검사와 같이 원본을 그대로 반환한다.

**변경 이유:** 레퍼런스는 정규화 전에 반올림되지 않은 float32 픽셀을 안티앨리어스 커널로 리사이즈하지만, u8 경로는 먼저 반올림하고 클리핑했다.

**파일: `src/vision/encoders/nemotron_h_nano_omni.rs`**

```rust
let pos_dtype = mlxcel_core::array_dtype(&self.pos_embed);
let pos_embed_f32 = mlxcel_core::astype(&self.pos_embed, mlxcel_core::dtype::FLOAT32);
// ... 리샘플 ...
mlxcel_core::astype(&broadcast, pos_dtype)
```

**변경 이유:** 레퍼런스는 float32로 리샘플하고 활성화 dtype으로 되돌린다.

**파일: `src/loading/vlm_nemotron_h_nano_omni.rs`**

`sanitize_vision_weights`는 `vision_model.summary_idxs`와 `vision_model.radio_model.summary_idxs`를 삭제하고, `vision_projector.vision_final_layernorm.*`를 `vision_final_layernorm.*`로 바꾸며, 기존 `mlp1.{0,1,3}.*`에서 `mlp1.layers.{0,1,3}.*`로의 재작성을 유지한다. `vision_final_layernorm_enabled`는 명시적 플래그 우선, 다음 MTP 기본값을 구현하고 `text_config` 또는 `llm_config`를 모두 받는다. `load_vision_final_layernorm`은 weight를 요구하고 bias는 선택으로 두어 `LayerNorm`의 `None` bias와 맞춘다.

**변경 이유:** Super VL 체크포인트가 새 레이아웃을 쓰며, config/텐서 불일치는 크게 실패해야 한다.

### 4.3 데이터 모델 변경

없음. 캐시, 스키마, 직렬화 형식 변경은 없다.

---

## 5. 학습 포인트

### 5.1 Float 픽셀의 안티앨리어스 bicubic과 u8 필터링

**개념:**
정규화 전 리사이즈는 레퍼런스와 같은 수치 영역에서 일어나야 한다. `u8` 리사이즈는 중간값을 양자화하고 bicubic 오버슈트를 클램프하는 반면, float 안티앨리어스 리사이즈는 링잉과 소수 위치를 보존한다. 정규화가 뒤따르면 픽셀당 차이는 작지만 체계적이다.

**이 PR에서의 적용:**
프로세서는 RGB8을 float32 `[0, 255]`로 바꾸고, `interp_matrix(..., antialias=true)`로 분리형 안티앨리어스 cubic 행렬을 만들어 `separable_resample`로 수축한다. 테스트는 독립적인 호스트 수축과 비교하고, 결과가 이전 `CatmullRom` 경로와 다르다는 것도 단언하므로 향후 리팩터가 u8 반올림을 조용히 복원할 수 없다.

**일반적인 사용 사례:**
- 정규화 전에 `antialias=True`로 리사이즈하는 Python 레퍼런스에서 포팅한 모든 비전 전처리기.
- 소스 그리드와 런타임 그리드가 다른 position-embedding 리샘플.

### 5.2 Config와 텐서 존재 여부로 구동되는 선택적 레이어

**개념:**
체크포인트는 config에 선택적 모듈을 설명하면서도 일관되지 않을 수 있다. 견고한 패턴은 config로 기대 여부를 정하고, 기대되면 텐서를 요구하며, 없으면 텐서 이름을 담아 실패하는 것이다.

**이 PR에서의 적용:**
`vision_final_layernorm_enabled`가 config의 답을 반환한다. 로더는 이어서 `load_vision_final_layernorm`을 호출하고, 그 에러는 `vision_final_layernorm.weight`를 지목한다. 누락된 텐서가 레이어를 건너뛰는 모델을 조용히 만들 수 없다.

**일반적인 사용 사례:**
- 존재 여부가 버전에 따라 달라지는 선택적 final norm, 출력 head, 어댑터.
- 키를 생략하지 않고 `null`로 두는 체크포인트.

### 5.3 가변 길이 이미지 특징 연결

**개념:**
멀티모달 특징은 이미지별 `[1, n_i, H]`다. 배치 축 연결은 모든 이미지의 토큰 수가 같을 때만 동작한다. 먼저 `[n_i, H]`로 flatten하면 연산이 행 스택이 되고 배치 축 복원은 끝으로 미뤄진다.

**이 PR에서의 적용:**
`extract_image_features`는 각 이미지를 flatten하고 axis 0으로 연결한 뒤 `[1, sum(n_i), H]`로 reshape한다. 테스트는 256 토큰과 512 토큰 이미지를 사용해 결합된 행 수를 확인한다.

---

## 6. 추가 학습 리소스

### 핵심 키워드

| 키워드 | 설명 | 이 PR에서의 관련성 |
|--------|------|--------------------|
| `nemotron_h_omni` | Nemotron 3.5 Super VL의 최상위 `model_type` | 새 detection/레지스트리 키 |
| `NemotronH_Omni_Reasoning_V3` | 체크포인트의 아키텍처 문자열 | 별도 패밀리가 아닌 라우팅의 근거 |
| C-RADIOv2.5-H | Nano Omni와 공유하는 비전 백본 | 타워를 그대로 재사용하는 이유 |
| `interp_matrix` | 호스트에서 만드는 분리형 보간 행렬 | 안티앨리어스 리사이즈에 재사용 |
| `vision_final_layernorm` | RADIO 특징에 대한 선택적 LayerNorm | 포워드의 유일한 구조적 차이 |
| MTP | Multi-token prediction, `num_nextn_predict_layers` | LayerNorm 플래그의 기본값 출처 |

### 관련 기술/프레임워크

- **MLX**: `mlxcel-core` 아래의 배열 런타임. 공식 문서: https://ml-explore.github.io/mlx/
- **mlx-vlm**: Omni VLM 경로의 Python 레퍼런스. 모델 디렉터리: https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/nemotron_h_nano_omni
- **PyTorch ATen upsample 커널**: 안티앨리어스 cubic 공식의 출처. https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/UpSampleKernel.cpp

### 관련 PR/이슈

- Issue #3258: 이 PR이 닫는 Super VL 지원 요청.
- Issue #3260: 번들 MTP head, 이 PR에서 명시적으로 범위 밖.
- Issue #3201: 네이티브 ModelOpt 혼합 정밀도 팩, 명시적으로 범위 밖.
- PR/issue #1979: Omni 래퍼에 시퀀스별 상태를 부여한 선행 작업으로, Super VL이 이를 상속한다.
- PR #3490: 선행 비전 리사이즈/프레임 샘플링 패리티 작업으로, float 리사이즈 경로의 관련 맥락이다.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 11 |
| 추가 라인 | +559 |
| 삭제 라인 | -47 |
| 추가 테스트 | 7 |
| 검증 체크포인트 | `Duckets/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MLX-4bit` (69.4 GB) |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|-----|------|
| 모델 지원 | 3 | Detection, 레지스트리 별칭, 로더 라우팅과 sanitize |
| 비전 수치 | 2 | Float 안티앨리어스 리사이즈, f32 position-embed 리샘플 |
| VLM 래퍼 | 1 | 선택적 final LayerNorm, 혼합 크기 연결 |
| 테스트 | 4 | Detection, 로더, 프로세서, 타워, 래퍼에 걸친 테스트 7개 |
| 문서 | 1 | 69 GB 풋프린트를 포함한 `docs/supported-models.md` 행 |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `120f390be` | feat | `feat(vlm): add Nemotron 3.5 Super VL (nemotron_h_omni) support` |

브랜치는 `main`에서 `6eae5aaac` 및 그 이전 커밋도 상속하지만, 리뷰 대상은 이 단일 커밋이다.

---

## 8. 후속 조치

### 완료 필요

- [ ] `nativ-community/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` 팩(80.2 GB)을 실행한다. 로더 레이아웃을 공유하지만 다운로드하거나 실행하지 않았다.
- [ ] 최소한 첫 greedy 토큰과 teacher-forced 트레이스를 `mlx_vlm.generate`와 교차 검증한다. `mlx_vlm`이 설치되어 있지 않고 같은 128 GB 호스트에서 69 GB를 두 번 로드하는 것이 불가능했으므로, 이슈의 "matches mlx_vlm"과 "improves or holds" 하위 기준은 여전히 미측정이다. 아래 both-arms 트레이스가 대체 증거다.
- [ ] `OpenXLA feature compile` CI 잡을 확인한다. 브랜치를 넘겨받을 때 self-hosted 러너에서 pending이었고, `main` 자체의 실행도 이 diff와 무관한 기존 인프라 에러로 해당 잡이 실패한다.

### 모니터링 필요

- 리사이즈와 pos-embed 변경 이후의 Nano Omni 이미지 출력. 트레이스는 decided-position 불일치가 없다고 보이지만, 이 변경은 해당 패밀리의 모든 이미지 요청에서 활성이다.
- 큰 patch grid에서의 float 리사이즈 경로 이미지 요청당 전처리 시간.

### 향후 개선 사항

- 번들 MTP head(#3260)와 네이티브 ModelOpt 혼합 정밀도 팩(#3201)은 범위 밖으로 남는다.
- Omni 경로의 네이티브 비디오 입력은 구현되지 않았다.
- Super VL의 긴 컨텍스트는 128 GB 호스트를 초과한다. 69 GB 풋프린트가 KV 여유를 제한한다.

---

## 부록

### A. 테스트 결과

단위 테스트는 `cargo test --profile test-fast --features metal,accelerate --lib <filter> -- --test-threads=1`로 실행했다. Nemotron 필터에서 50개, detection 필터에서 1개가 통과했다.

| 테스트 | 고정하는 동작 |
|--------|---------------|
| `nemotron_h_omni_routes_to_the_omni_vlm` | `nemotron_h_omni`가 `llm_config` 형태를 포함해 `NemotronHNanoOmniVLM`에 도달 |
| `vision_projector_final_layernorm_is_renamed_and_summary_idxs_dropped` | Sanitizer 이름 변경, 삭제, `mlp1` 재작성, 무관 키 통과 |
| `final_layernorm_defaults_on_when_mtp_layers_declared` | 명시적 플래그 우선, MTP 기본값, `llm_config` 폴백, 빈 config는 꺼짐 |
| `missing_final_layernorm_weight_names_the_tensor` | 누락 가중치가 `vision_final_layernorm.weight`를 지목하는 로드 에러 |
| `two_images_with_different_token_counts_concatenate` | 256 + 512 토큰 이미지가 768 행 생성 |
| `resize_is_float_antialiased_bicubic` | 독립 호스트 수축과 일치하고 u8 CatmullRom 결과와 다름 |
| `pos_embed_resample_runs_in_f32` | bf16과 f32 테이블이 비트 단위로 같은 bf16 출력으로 리샘플 |

최종 커밋 이후 실행한 정적 검사는 모두 0으로 종료했다: `check_env_var_docs.py`(이름 434개, 문서화 282개, allowlist 152개), `check_cross_repo_refs.py`, `check_kernel_dtype_keys.py`, `check_crate_versions.py`, `check_technical_report_layout.py`, `cargo fmt --check`. `cargo-clippy` CI 잡은 PR에서 통과한다.

### B. 성능 벤치마크와 수치

체크포인트 실행, 128 GB M1 Ultra, 구현 실행 기준:

| 체크포인트 | 로드 | 상주 | 텍스트 | 이미지 |
|------------|------|------|--------|--------|
| Super VL 4-bit, 69.4 GB | 19.9-24.5 s | 63.43 GB | 42 tok, 24.17 tok/s | 256 tok, 32.29 tok/s |
| Nano Omni 4-bit | 3.8 s | 16.64 GB | - | 256 tok, 77.74 tok/s |

서버 확인: `image_url` 데이터 URI를 쓴 `POST /v1/chat/completions`가 HTTP 200, `prompt_tokens: 277`(이미지 토큰 256), completion 토큰 128을 반환했고, 토큰 예산이 reasoning 채널에 쓰여 답은 `reasoning_content`에 있었다. `mlxcel arch --json`은 `nemotron_h_omni`를 나열한다.

Teacher-forced 이미지 트레이스(`examples/logit_trace`, `MLXCEL_TRACE_IMAGE=tests/fixtures/test_image_shapes.png`, 61 positions, `--decided 2`). 되돌린 arm은 u8 CatmullRom 리사이즈와 저장 dtype pos-embed 리샘플만 복원하고 나머지는 그대로 둔다.

| 패밀리 | Top-1 | Decided 불일치 | 불일치 시 최대 gap | Perplexity (되돌림 -> 변경) |
|--------|-------|----------------|---------------------|------------------------------|
| Super VL 4-bit | 2 / 61 | 0 / 18 | 0.500 | 18.4097 -> 18.1235 (-1.554%) |
| Nano Omni 4-bit | 2 / 61 | 0 / 17 | 0.250 | 28.1970 -> 28.0835 (-0.403%) |

두 arm 모두 되돌린 레퍼런스가 미결로 남긴 위치(gap < 0.5)만 움직이며, 이는 동작 변경이 아니라 반올림 계열이다. 입력은 변경된 분기에 도달한다. 448x448 픽스처는 512x512 / 32x32 그리드로 업샘플되고 저장된 RADIO 그리드는 128x128이므로, 새 리사이즈와 f32 pos-embed 리샘플이 모두 실행된다.

**증거 출처:** 체크포인트 실행, 서버 확인, 트레이스는 PR의 구현 실행이 보고한 것이다. 이 보고서를 작성하면서 독립적으로 다시 실행하지 않았으며, 보고서의 독립 작업은 diff, 테스트, 주변 코드를 읽은 것이다.

### C. 참고 자료

- PR #3681: https://github.com/lablup/mlxcel/pull/3681
- Issue #3258: https://github.com/lablup/mlxcel/issues/3258
- 업스트림 이미지 프로세서: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/nemotron_h_nano_omni/image_processing_nemotron_h_nano_omni.py
- 업스트림 비전 타워: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/nemotron_h_nano_omni/vision.py
- 업스트림 모델: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/nemotron_h_nano_omni/nemotron_h_nano_omni.py
- 공유 리샘플 커널: `src/vision/encoders/resample_matrix.rs`
- 벤치마크 방법론: `docs/benchmarks.md` (Judging a change that moves the numbers)
