# 기술 보고서: PR #4290 - OpenXLA의 absorbed MLA decode

**작성일**: 2026-12-23
**상태**: 완료, 머지 전 기록 (#4251 종료, epic #4242의 일부)
**언어**: Rust (OpenXLA emitter, IREE loader)
**위험도**: 중간 (모든 MLA 계열의 기본 decode 그래프가 바뀜. 이전 그래프는 스위치 하나로 쓸 수 있고 golden은 바이트 단위로 같음)

## 요약

OpenXLA MLA decode는 압축된 latent를 캐시하면서도 매 step마다 전체를 head별 key와 value로 펼쳤다. 이제는 이 확장을 query와 attention 출력에 접어 넣고 latent에 직접 attention한다. GB10에서 checkpoint 세 개로 측정한 결과 capacity 256에서 1.1~1.2배, 2048에서 1.5~2.2배 빨랐고 greedy 토큰은 같았다. `MLXCEL_XLA_MLA_ABSORB=0`을 쓰면 이전 방식으로 돌아간다.

## 1. 문제

캐시된 latent `c`에 대해 한 head의 key와 value는 `W_UK c`와 `W_UV c`다. 기존 decode는 정적 캐시의 모든 자리에 대해 둘을 계산했으므로, step 비용이 새 토큰에 필요한 계산량이 아니라 context capacity에 따라 커졌다. absorbed 방식은 다음 두 등식을 쓴다.

```text
score:  q_nope . (W_UK c)  ==  (W_UK^T q_nope) . c
output: attn @ (W_UV c)    ==  (attn @ c) @ W_UV
```

수학적으로는 같고 f32에서는 반올림만큼 다르다.

## 2. 기술적 결정

### 2.1 모든 계열이 쓰는 구현 하나

`emitter/model_mla.rs`는 각 factor를 weight와 head, rank, width 축의 위치로 나타낸다(`HeadFactor`). 두 projection layout의 fused `kv_b_proj`와 split `embed_q` / `unembed_out` 쌍이 모두 같은 두 factor가 되고, 확장과 absorbed 계산은 각각 한 번만 작성된다. DeepSeek-V2/V3, GLM-4.7-Flash, MiniCPM3, Youtu-VL, Kimi-Linear의 MLA layer가 모두 이 코드를 쓴다.

### 2.2 큰 피연산자를 왼쪽에 둔다

첫 버전은 query를 왼쪽에 두었고 기존 decode보다 느렸다. IREE 3.14.0은 CUDA dispatch를 왼쪽 피연산자의 행으로 나누는데, query head 16개로는 나눌 것이 거의 없다. 그래서 factor나 캐시 slab을 왼쪽에 두고 작은 결과를 transpose한다.

| kernel 시간, head 16개, f32 | query가 왼쪽 | slab이 왼쪽 |
|---|---|---|
| latent score, 2048행 | 1.88 ms | 0.06 ms |
| rope score, 2048행 | 0.31 ms | 0.012 ms |
| latent context, 2048행 | 3.03 ms | 0.14 ms |
| 출력 unfold, batch 4 | 1.27 ms | 0.02 ms |

짧은 benchmark의 wall-clock 값에서는 이 차이가 보이지 않았고, `nsys`의 kernel 시간에서 드러났다.

### 2.3 prefill은 그대로 확장한다

prefill에서는 확장 한 번을 prompt의 모든 query가 함께 쓴다. prefill 그래프는 바뀌지 않았다.

### 2.4 기본값은 측정 결과를 따른다

파싱만 한 config는 확장 방식을 쓰므로 golden이 그대로다. 두 엔진이 모두 거치는 `RuntimeConfig::from_json`에서 loader가 absorption을 켠다. 스위치는 `mlxcel_core::mla::AbsorbedMode`를 재사용하므로 MLX 쪽 스위치와 같은 값을 받는다.

## 3. 검증

- 테스트용 HLO evaluator가 이제 dense decode 그래프 전체를 계산한다. 무작위 weight에서 두 방식의 logit이 상대 오차 1e-4 안에서 일치한다. fused와 split, single과 ragged, 두 projection layout을 모두 확인했다.
- shape 테스트는 absorbed decode에 모든 캐시 위치의 head별 key나 value를 담은 tensor가 없음을 확인한다. Kimi-Linear도 포함한다.
- DeepSeek-V2-Lite, GLM-4.7-Flash, MiniCPM3-4B(4-bit, CUDA)는 prompt 두 개씩에서 두 방식의 greedy 토큰 48개가 같다.
- 같은 checkpoint에서 ragged 엔진의 출력이 single-sequence 기준과 일치한다.

decode 구간만의 tok/s, 칸마다 두 번 측정:

| Checkpoint | Capacity | Absorbed | Expanded |
|---|---|---|---|
| DeepSeek-V2-Lite | 256 | 3.29, 3.18 | 2.98, 2.98 |
| DeepSeek-V2-Lite | 2048 | 3.22, 3.21 | 2.13, 2.15 |
| GLM-4.7-Flash | 256 | 3.03, 2.98 | 2.54, 2.54 |
| GLM-4.7-Flash | 2048 | 2.63, 2.64 | 1.18, 1.18 |
| MiniCPM3-4B | 256 | 8.57, 8.49 | 7.25, 7.14 |
| MiniCPM3-4B | 2048 | 6.12, 6.06 | 3.13, 3.13 |

일부 측정 중에는 호스트에서 다른 빌드가 돌고 있었다. load average는 PR 본문에 있다.

## 4. 후속 작업과 주의점

- #4255에서 유휴 호스트로 표를 다시 측정할 수 있다.
- DeepSeek-V3 전체 checkpoint는 이 호스트에 들어가지 않는다. 앞 다섯 layer만 실행했고 출력이 의미 없는 반복이어서, 컴파일과 실행은 확인했지만 수치 근거는 약하다.
- 피연산자 순서는 CUDA와 IREE 3.14.0에서 측정했다. Metal, ROCm, CPU도 같은 그래프를 쓰지만 측정하지 않았다.
- MoE checkpoint의 절대 속도는 여전히 낮다. packed expert의 dequantization이 step 시간의 대부분을 차지하기 때문이다.
