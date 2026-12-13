# PR #3946: 음악 토큰을 latent로 바꾸는 ACE-Music DiT 포팅

**작성일**: 2026-12-14

**리뷰어**: -

**상태**: 완료 (Closes #3940. 아직 아무도 호출하지 않는 라이브러리 함수이며 #3942와 #3943에서 연결한다. CUDA와 실제 음악 토큰으로는 실행하지 않았고, 출력을 들어 본 사람도 없다)

**언어**: Rust, Python(fixture 생성기)

**위험도**: 중간 (아직 호출하는 곳이 없는 새 모델. 공용 코드 변경은 `Qwen3NextAttention`에서 분리한 projection 헬퍼, `RMSNorm`의 새 생성자, LLaDA-Image와 Sapiens2의 자체 구현을 대체하는 `addmm` 메서드 하나)

## 요약

이 PR은 ACE-Music V1 Flash의 diffusion transformer를 포팅한다. 음악 토큰과 텍스트 조건을 초당 25프레임의 `[frames, 128]` float32 latent로 바꾸며, 곡 전체를 한 번에 처리하거나 앞부분을 고정한 768프레임 윈도우로 처리한다. 실제 8-bit 체크포인트에서 float32로 돌린 upstream과의 거리는 upstream 자신의 BF16 결과가 갖는 거리와 거의 같다(곡 전체 latent의 상대 RMS 9.41e-3 대 9.35e-3). 속도는 upstream과 비슷하지만, 10분짜리 곡에서 메모리 최대치가 12.83 GiB로 upstream의 8.92 GiB보다 높다. 모든 측정에 무작위 id를 음악 토큰으로 썼으므로, 이 수치는 소리가 어떻게 들리는지에 대해 아무것도 말해 주지 않는다.

---

## 1. 문제 정의

### 1.1 배경
에픽 #3937은 ACE-Music V1 Flash로 텍스트에서 음악을 생성하는 기능을 추가한다. 언어 모델이 음악 토큰을 쓰고, DiT가 이를 오디오 latent로 바꾸고, 디코더가 latent를 소리로 바꾼다. 이슈 #3940은 가운데 단계를 다룬다. full attention과 Gated Delta Net을 섞은 24개 레이어의 backbone, 24개 레이어짜리 Qwen3.5 텍스트 인코더 두 개, 마지막 여섯 레이어의 refiner, AB3 solver, adaptive projected guidance(APG)로 이루어진다.

### 1.2 기존 문제점
- **Solver와 guidance**: `src/imagegen/scheduler.rs`에는 flow-match Euler만 있었고 APG는 없었다.
- **Gated Delta Net**: 기존 레이어는 디코드용이다. 호출 사이에 상태를 유지하고 그 상태를 활성화 dtype으로 반올림한다. DiT에는 시퀀스 전체를 한 번에 처리하는 경로, float32 recurrence, 홀수 레이어의 시간 역방향 스캔이 필요하다.
- **Offset norm**: 체크포인트는 norm 가중치를 1을 기준으로 한 offset으로 저장한다. `GemmaRMSNorm`은 가중치의 dtype에서 1을 더하므로 BF16에서는 `2^-8`보다 작은 offset이 모두 사라진다.
- **에픽 규칙**: 다른 모델이 쓸 수 있는 부분은 ACE 타입, 상수, 텐서 접두사를 언급하지 않는 공용 모듈이어야 한다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 잘못된 항이 반올림 잡음에 가려 parity 비교에서 드러나지 않음 | 높음 | 낮음~중간 (허용치를 upstream 자신의 반올림 오차에 대한 비율로 정했고, 그보다 작은 결함은 정확 비교 테스트로 검사. 3.3 참고) |
| 잘못된 체크포인트나 요청이 MLX 안에서 서버 프로세스를 종료시킴 | 높음 | 2.1의 수정 이후 낮음 |
| 긴 곡의 메모리 최대치 | 중간 | 기본 청크 예산에서 높음 (2.2 참고) |
| CUDA에서의 다른 동작 | 중간 | 알 수 없음, 실행하지 않음 |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점
체크포인트 디렉터리, 그 안의 토크나이저, 요청은 모두 신뢰할 수 없는 입력이다. MLX로 가는 bridge 호출 중 상당수는 오류를 반환할 수 없어서, 그 안에서 MLX 예외가 나면 프로세스가 종료된다. 보안 검토에서 이런 일을 일으키는 HIGH 등급 입력 세 가지를 찾았고, 모두 `42b44639a`에서 수정했다.

| 이슈 | 심각도 | 상태 |
|------|--------|------|
| config의 rotary 폭이 0이거나 홀수이거나 head보다 넓으면 forward 도중 `fast::rope`가 예외를 던짐 | 높음 | 수정: `config.json`을 파싱할 때 `check_supported`가 거부 |
| 토크나이저가 프롬프트를 토큰 0개로 바꾸면 MLX가 빈 시퀀스에서 예외를 던짐 | 높음 | 수정: `TextEncoder::encode`가 오류를 반환 |
| 32비트를 넘는 head 수가 `i32`에서 0이 되고, refiner가 로드 중에 그 값으로 나눔 | 높음 | 수정: 각 크기는 1에서 65,536 사이여야 하며 refiner 로드 전에 검사 |
| 정수와 복소수 가중치 텐서가 로드되어 나중에 MLX 예외를 일으킬 수 있음 | 중간 | 수정: 모든 텐서는 BF16, F16, F32 중 하나여야 함 |
| `cfg_scale`과 sampler 값을 f64로 검사하고 f32로 사용했으며, NaN latent가 정상 결과로 반환됨 | 중간 | 수정: 둘 다 오류 |
| 테이블 길이에 대한 행 계산이 오버플로할 수 있고, 폭이 다른 조건이 프로세스를 종료시킴 | 낮음 | 수정 |
| caption과 가사를 512토큰과 2,048토큰으로 자르기 전에 전체를 토큰화함. 가사 5 MB에 1.7초와 약 1 GB 메모리가 듦 | 낮음 | 미해결, #3942 몫: 서버가 크기를 제한해야 함 |

앞선 구현 리뷰(`104a1d260`)에서는 정확히 20,475프레임인 곡이 시간 임베딩 테이블 끝을 넘어 읽는 문제, 프로세스를 종료시키는 평가 실패, `steps`의 상한 누락(현재 1,000)을 이미 수정했다. 이 PR이 추가한 `unsafe` 블록은 하나이며, 호출이 끝날 때까지 배열이 살아 있다.

### 2.2 성능 관점
Apple M3 Ultra, `ACE-Music-V1-Flash-8bit`, 8-bit 텍스트 인코더, 모델 평가 16회의 곡 전체 처리 1회.

| 프레임 | 이 포트 | Upstream |
|--------|---------|----------|
| 4,500 (3분) | 12.2 s, 최대 5.52 GiB | 12.8 s, 최대 5.28 GiB |
| 15,000 (10분) | 51.3 s, 최대 12.83 GiB | 48.6 s, 최대 8.92 GiB |

**긴 곡에서는 upstream보다 메모리를 더 쓴다.** 3분에서는 차이가 작지만 10분에서는 3.91 GiB다. 원인은 여섯 개의 full attention 레이어다. mask가 있고 head 폭이 256이면 MLX의 unfused attention이 score 행렬 전체를 보유하는데, 15,000프레임에서 BF16으로 3.4 GiB다. mlxcel의 공용 `attention()`은 이를 줄이려고 query를 청크로 나누며 기본 예산은 256 MiB다. 그런데도 최대치는 청크 하나 크기의 여러 배에 이른다. 여러 청크가 동시에 처리 중이기 때문일 가능성이 가장 크지만 입증하지는 못했다. 청크 분할을 끄면 upstream보다 최대치가 높아지는 이유도 밝히지 못했다. 그래프 컴파일은 원인이 아니다. 컴파일을 끈 upstream의 최대치는 8.96 GiB다.

예산을 줄이면 속도는 거의 그대로이고 최대치가 내려간다.

| `MLXCEL_ATTENTION_CHUNK_BUDGET_MB`, 15,000프레임 | 시간 | 최대치 |
|---|---|---|
| 256 (기본값) | 51.4 s | 12.83 GiB |
| 128 | 51.7 s | 9.65 GiB |
| 64 | 51.9 s | 7.35 GiB |
| 청크 분할 끔 | 51.9 s | 16.88 GiB |

기본값은 모든 모델이 공유하므로 256으로 두었다. 곡 전체 모드는 모든 위치에 attention을 하므로 mask가 아예 필요 없을 수도 있다. upstream의 MLX 0.32.5에서 attention 호출 하나는 mask가 없으면 0.06 GiB, 있으면 3.38 GiB를 썼다. 이 포트에서는 시도하지 않았다.

### 2.3 호환성/의존성 관점
- **Breaking Changes**: 없음. CLI, 서버, 문서 변경도 없다.
- **새 의존성**: 없음. 포팅한 upstream 코드(Apache 2.0)에 대한 항목을 `NOTICE`에 추가했다.
- **호환성**: Apple Silicon에서만 측정했다. 1이 아닌 `patch_size`, `apg`가 아닌 `guidance_mode`, 일부 구간에만 적용하는 guidance는 해당 이름을 밝히며 거부한다.

### 2.4 코드 품질 관점
- **테스트 커버리지**: 새 테스트 58개, fixture 132 KB. fixture 가중치는 Rust가 다시 만들어 내는 닫힌 식이므로 upstream의 출력만 저장한다.
- **코드 복잡도**: ACE 모듈에는 config 파싱, 텐서 이름, 프롬프트, 연결 코드만 있고 수치 계산은 공용 모듈에 있다.
- **기술 부채**: fused-bias linear의 다른 자체 구현(ERNIE-Image, DINOv2 objects, SAM 3 등)은 남아 있다. 각 모델의 parity 테스트를 돌릴 수 있는 별도 변경으로 미루고 PR 본문에 목록을 적었다.

---

## 3. 기술적 선택과 그 이유

### 3.1 AB3와 APG를 `src/diffusion`의 공용 모듈로

**컨텍스트:** 이슈는 중립적인 diffusion 모듈 또는 `src/imagegen/scheduler.rs` 확장을 제안했다.

**고려한 대안:**

| 옵션 | 장점 | 단점 |
|------|------|------|
| `src/imagegen/scheduler.rs` 확장 | 새 모듈이 없음 | 오디오 모델의 solver가 이미지 모듈에 의존하게 됨 |
| `musicgen/ace_music` 안에 둠 | 작업량이 가장 적음 | 에픽의 공유 규칙 위반 |
| **선택: `src/diffusion/{adams_bashforth,guidance}.rs`** | 모달리티에 중립적이고 파라미터를 인자로 받음 | 아직 사용처가 하나뿐인 새 최상위 모듈 |

**선택 이유:** 둘 다 오디오를 알 필요가 없다. `solve_ab3`는 시작 상태, 순감소하는 grid, closure를 받는다. `adaptive_projected_guidance`는 예측 두 개, mask, 이전 차이, 축을 받는다. 시간 grid는 기존 `FlowMatchEulerDiscrete::static_shift`를, timestep 임베딩은 `flux2::embeddings`를 그대로 쓴다.

**트레이드오프:** APG의 momentum은 solver가 알아서는 안 되는 상태인데, solver는 첫 구간의 중점에서 grid 밖 평가를 한 번 한다. `VelocityPoint::midpoint`가 이를 호출자에게 알리고, DiT는 그때 momentum을 바꾸지 않는다.

### 3.2 `Qwen35Model` 대신 별도의 시퀀스 tower

**컨텍스트:** 두 텍스트 인코더와 backbone은 모두 Qwen3.5 방식 레이어의 스택이며, 완성된 시퀀스를 한 번만 처리한다.

**고려한 대안:**

| 옵션 | 장점 | 단점 |
|------|------|------|
| `Qwen35Model`에 모드 추가 | 타입이 하나 | recurrent 상태를 활성화 dtype으로 유지하고, 디코드 정책을 포함하며, 자체 키 이름으로 norm 가중치를 이동시킴 |
| **선택: `Qwen35SequenceTower`** | 캐시 없음, float32 recurrence, 세 스택에 타입 하나 | 같은 종류의 레이어를 조립하는 코드가 하나 더 생김 |

**선택 이유:** tower는 부품(`gated_delta_update_precise`, `normalize_qk`, `RMSNormGated`, `MLP`, `Qwen3NextAttention`)을 재사용하고 연결만 바꾼다. hook이 residual 덧셈 전에 각 mixer의 출력과 query를 받으므로, tower가 ACE refiner를 몰라도 refiner를 붙일 수 있다.

**트레이드오프:** upstream의 BF16 `rsqrt` 형태 대신 `normalize_qk`를 쓴다. 체크포인트에서 두 방식과 upstream의 거리는 비슷하다(곡 전체 평가 1회의 상대 RMS 6.4e-3 대 6.7e-3).

### 3.3 upstream 자신의 반올림 오차를 기준으로 한 parity

**컨텍스트:** upstream은 backbone을 BF16으로 돌린다. 올바른 BF16 구현 두 개도 반올림 때문에 서로 다르므로, 고정 허용치는 어림짐작이 된다.

**선택 이유:** upstream을 BF16으로 한 번, 전부 float32로 한 번 돌렸다. 두 결과 사이의 상대 RMS가 floor이며, upstream이 BF16을 쓰면서 스스로 받아들인 오차다. float32 결과와의 거리가 floor 정도이면 포트는 upstream만큼 정확하다. 잘못된 항이 있으면 거리가 더 커진다.

**기준을 벗어난 결과가 나온 뒤 허용치를 완화했다.** 작은 모델의 fixture 허용치는 처음에 floor의 1.5배였다. 고정된 행이 있는 guided 윈도우 케이스 하나가 upstream의 BF16 결과와 비교해 1.67배로 이를 벗어났고, 그 뒤 허용치를 2배로 올렸다. 근거는 두 가지다.
- BF16 결과 두 개를 비교하면 독립적인 반올림 오차가 두 번 들어가므로, 결함이 없어도 floor를 넘을 수 있다. 같은 케이스를 float32 결과와 비교하면 floor 안에 있다(1.84e-2 대 1.90e-2).
- 커널의 반올림은 GPU마다 다르므로, 한 기계에서 겨우 통과하는 허용치는 쉽게 깨진다.

현재 DiT fixture 테스트는 float32와의 거리를 검사하고 BF16과의 거리는 출력만 한다. 공용 tower와 Gated Delta Net의 테스트는 여전히 BF16 결과와 비교하며, 허용치는 마찬가지로 floor의 2배다.

**트레이드오프:** 결과를 본 뒤 바꾼 허용치는 미리 정한 허용치보다 약한 근거이고, 넓은 허용치는 더 많은 것을 가린다. 그래서 결함을 하나씩 일부러 넣어 보았다. 몇 가지는 2배뿐 아니라 1.5배에서도 허용치 안에 머물렀다. 중점 평가가 momentum을 바꾸는 경우, 홀수 길이 곡의 패딩 행이 0에서 시작하거나 고정되지 않는 경우, 고정된 행을 잘못된 시각에 맞추는 경우다. 이제 이들에는 정확 비교 테스트가 있고, 일부러 넣은 결함은 모두 하나 이상의 테스트에서 실패한다.

### 3.4 텍스트 인코더의 정밀도

**선택 이유:** upstream은 두 인코더를 함께 쓰는 언어 모델의 정밀도로 양자화하므로, `AceMusicDit::load`는 그 정밀도를 인자로 받는다(BF16, 8-bit, 4-bit). backbone은 BF16을 유지한다. 가중치를 직접 읽기 때문에 Apple Silicon에서 BF16을 F16으로 바꾸는 로더 단계는 적용되지 않는다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
caption, 가사 -> tokenizer -> Qwen35SequenceTower 2개 (causal) -> EncodedCondition (재사용 가능)
                                                                        |
음악 토큰 -> Layout::check -> Inputs -----------------------------------+
                                                                        v
noise -> solve_ab3 -> Network::velocity -> [cfg_scale != 1이면 APG] -> latent [frames, 128]
                      Qwen35SequenceTower (양방향) + Refiner hook
```

| 공용 구성 요소 | 위치 | 상태 |
|---|---|---|
| AB3 solver, `ab_weights` | `src/diffusion/adams_bashforth.rs` | 신규 |
| APG | `src/diffusion/guidance.rs` | 신규 |
| 시퀀스 전체를 처리하며 역방향 스캔이 가능한 Gated Delta Net | `src/models/gated_delta_sequence.rs` | 신규 |
| mixer hook이 있는 시퀀스 tower | `src/models/qwen3_5_sequence_tower.rs` | 신규 |
| `forward_sequence`, `use_offset_qk_norms` | `src/models/qwen3_next.rs` | 확장 |
| `RMSNorm::from_offset`, `Linear::forward_fused_bias` | `src/lib/mlxcel-core/src/layers.rs` | 확장 |
| `quantize_matrices_in_place` | `src/lib/mlxcel-core/src/weights.rs` | 신규 |

### 4.2 주요 코드 변경

**파일: `src/diffusion/adams_bashforth.rs`**: 첫 구간은 중점 스텝, 둘째 구간은 AB2, 나머지는 AB3다. `ab_weights`는 Lagrange 보간 다항식을 2점 Gauss-Legendre 구적법으로 적분하는데, 이 차수에서는 정확하므로 grid가 균일하지 않아도 된다. 15개 구간에 평가 16회가 든다. 매 스텝 뒤에 상태를 평가하므로 그래프가 다음 스텝으로 이어지지 않는다.

**파일: `src/models/gated_delta_sequence.rs`**: 역방향 처리는 인덱스 배열 하나로 한다.

```rust
let order: Vec<i32> = (0..len)
    .map(|i| if i < valid { valid - 1 - i } else { i })
    .collect();
```

**변경 이유:** 이 배열은 자기 자신의 역이므로 스캔 순서로 바꿀 때와 되돌릴 때 같은 배열을 쓰고, 유효한 앞부분 뒤의 패딩은 제자리에 남는다. 유효한 앞부분에는 텍스트도 포함되므로 텍스트도 오디오와 함께 뒤집힌다. 이 레이어는 convolution 직후의 query도 곡 순서로 반환하며, refiner가 이 값을 읽는다.

**파일: `src/musicgen/ace_music/dit/refiner.rs`**: refiner가 없거나, 일부만 있거나, shape이 틀리거나, 엉뚱한 위치에 있으면 타입이 있는 로드 오류가 된다. 수 GB의 가중치를 읽기 전에 가장 먼저 검사한다.

**파일: `src/musicgen/ace_music/dit/mod.rs`**: API는 `load`, `encode_condition`, `generate`다. 모델 평가마다 그 직전에 callback이 실행되고, callback이 오류를 반환하면 호출이 끝난다. 호출자는 이 방법으로 취소한다.

---

## 5. 학습 포인트

### 5.1 기준 구현 자신의 반올림 오차를 척도로 쓰기

**개념:** 기준 구현이 half precision으로 돌면 그 출력은 올바르게 반올림된 여러 결과 중 하나일 뿐이다. 기준 구현을 float32로 한 번 더 돌리면 반올림만으로 결과가 얼마나 움직이는지 알 수 있다.

**이 PR에서의 적용:** parity 표의 모든 행에 자체 floor가 있다. guidance 3.0의 오차 3.32e-2는 guidance가 없을 때의 9.41e-3에 비해 나빠 보이지만, 그 floor는 3.57e-2다.

**일반적인 활용 사례:**
- 기준 구현이 BF16이나 F16으로 도는 모델의 포팅.
- guidance나 많은 solver 스텝이 증폭한 반올림과 실제 결함의 구분.

### 5.2 허용치 테스트가 무엇을 보지 못하는지 알기

**개념:** 결함을 일부러 넣어 보면 허용치가 어떤 실수를 통과시키는지 알 수 있다. 이 과정 없이 허용치를 넓히면 그 비용이 보이지 않는다.

**이 PR에서의 적용:** 세 종류의 결함이 parity 허용치 안에 머물렀고, 이제 정확 비교 테스트가 있다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| AB3 | 이전 velocity를 재사용하는 3차 Adams-Bashforth 다단계 solver | 첫 스텝 이후 스텝당 새 평가 1회 |
| APG | Adaptive projected guidance. 역방향 momentum, norm 상한, 평행 성분과 직교 성분의 분리 | `cfg_scale`이 1이 아닐 때 사용 |
| Gated Delta Net | attention 레이어 사이에 쓰는 선형 recurrence | 시퀀스 전체에 적용하며 backbone의 홀수 레이어에서는 역방향 |
| Floor | upstream의 BF16 결과와 float32 결과 사이의 상대 RMS | 모든 parity 허용치의 단위 |

### 관련 기술/프레임워크
- **ACE-Music V1 Flash**: 기준 구현, 커밋 d51f48d9.
  - 소스: https://github.com/ACE-Music/ACE-Music-V1-Flash
- **APG 논문**: https://arxiv.org/abs/2410.02416

### 관련 PR/이슈
- 이슈 #3940: 이 PR이 닫는 이슈.
- 이슈 #3937: ACE-Music 에픽.
- 이슈 #3942: CLI와 HTTP, 곡 전체 모드를 사용.
- 이슈 #3943: 스트리밍, 윈도우 모드를 사용.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경된 파일 | 이 리포트 전 43개, 포함 시 45개 |
| 추가된 줄 | +5952 (이 리포트 전) |
| 삭제된 줄 | -45 (이 리포트 전) |
| 추가된 테스트 | 58개 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 기능 | 1 | 곡 전체 모드와 윈도우 모드를 갖춘 ACE-Music DiT |
| 공용 구성 요소 | 7 | 4.1 참고 |
| 보안 | HIGH 3, MEDIUM 2 | 프로세스를 종료시키거나 조용히 통과하던 입력을 오류로 처리 |
| 성능 | 0 | 최적화 없음. 긴 곡의 메모리 차이를 기록 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `79a661941` | feat | add offset RMSNorm, fused-bias linear, load-time packing |
| `0c31de1e9` | feat | port the ACE-Music DiT from music tokens to latents |
| `104a1d260` | fix | return errors for ACE-Music inputs that could crash |
| `d045882fb` | test | cover ACE-Music DiT defects below the parity bound |
| `42b44639a` | fix | refuse ACE-Music inputs that end the process in MLX |
| `1aa854eb5` | docs | wrap the Errors section of quantize_matrices_in_place |

---

## 8. 후속 조치

### 완료 필요
- [ ] 곡 전체 모드를 CLI와 서버에 연결하고, 거기서 caption과 가사의 크기를 제한 (#3942).
- [ ] 윈도우 모드 연결 (#3943).
- [ ] 다른 단계가 갖춰지면 실제 음악 토큰으로 만든 오디오를 들어 보기. 어떤 parity 수치도 이를 대신하지 못한다.

### 모니터링 필요
- 서버가 긴 곡을 요청할 수 있게 된 뒤의 메모리 최대치.

### 향후 개선 사항
- 곡 전체 모드에서 mask 없는 attention 시도.
- 청크 경로의 최대치가 예산을 크게 넘는 이유와, 청크 분할을 끈 경로의 최대치가 upstream보다 높은 이유 확인.
- 남은 fused-bias linear 자체 구현을 모델별 parity 테스트와 함께 하나씩 공용 메서드로 이전.

---

## 부록

### A. 테스트 결과
M3 Ultra에서 실행했다.
- 메인 crate의 관련 테스트(새 테스트와 Qwen3.5, Qwen3-Next, Gated Delta Net, LLaDA-Image, Sapiens2, 이미지 scheduler, `batched_decode_coverage`): 316개 통과, 43개 ignored.
- `mlxcel-core`의 layer, weight, dtype 테스트: 189개 통과, 1개 ignored.
- `mlx_test_guard_coverage`(6개)와 `model_loader_stdout_guard`(2개), clippy, fmt, 저장소 검사 스크립트 통과.

**실행하지 않은 것:**
- CUDA에서의 모든 실행.
- 워크스페이스 전체 테스트. ignored 테스트도 실행하지 않았고 원격 CI는 취소했다.
- 실제 음악 토큰. 체크포인트 측정은 모두 무작위 id를 썼다.
- 청취 확인. 출력을 들어 본 사람이 없다.

체크포인트 비교에는 PR에 포함되지 않은 로컬 하네스를 썼으므로 저장소만으로는 재현할 수 없다.

### B. 실제 체크포인트의 parity
M3 Ultra, `ACE-Music-V1-Flash-8bit`에서 측정한 상대 RMS다. floor는 upstream의 BF16 결과와 float32 결과 사이의 거리다. 인코더 아래의 행은 upstream이 인코딩한 텍스트를 쓴다.

| 단계 | 포트 vs upstream BF16 | 포트 vs upstream float32 | Floor |
|---|---|---|---|
| Caption 인코더, BF16 | 1.58e-2 | 1.22e-2 | 1.25e-2 |
| 가사 인코더, BF16 | 4.11e-3 | 4.80e-3 | 5.26e-3 |
| 평가 1회, 곡 전체 (751프레임) | 6.40e-3 | 9.22e-3 | 9.20e-3 |
| 평가 1회, 윈도우 (500프레임) | 6.29e-3 | 8.89e-3 | 8.86e-3 |
| Latent, 곡 전체 | 8.95e-3 | 9.41e-3 | 9.35e-3 |
| Latent, 윈도우 | 7.42e-3 | 8.19e-3 | 7.61e-3 |
| Latent, 윈도우, 참조 300프레임, redo 16 | 5.13e-3 | 4.76e-3 | 4.85e-3 |
| Latent, 곡 전체, guidance 3.0 | 3.86e-2 | 3.32e-2 | 3.57e-2 |

| 양자화된 인코더 | 포트 vs upstream, 같은 비트 수 | Upstream vs 자신의 BF16 |
|---|---|---|
| Caption, 8-bit | 1.61e-2 | 2.83e-2 |
| 가사, 8-bit | 4.05e-3 | 6.84e-3 |
| Caption, 4-bit | 1.57e-2 | 2.82e-1 |
| 가사, 4-bit | 3.26e-3 | 5.55e-2 |

시드로 만든 noise는 이 기계에서 upstream과 동일하다. 리뷰와 보안 수정 뒤에 비교를 다시 했고 결과는 같았다.

### C. 참고 자료
- 이슈 #3940, PR #3946의 리뷰 코멘트와 보안 코멘트.
- Fixture 생성기: `tests/fixtures/generate_ace_music_dit_fixtures.py`.
