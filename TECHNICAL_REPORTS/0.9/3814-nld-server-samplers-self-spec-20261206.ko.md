# Nemotron-Labs-Diffusion 서버 모드, 샘플러, 자기추측 디코딩, ar_weight

[PR #3814](https://github.com/lablup/mlxcel/pull/3814) · 2026년 12월 6일 · 이슈 #3792 (#3758 / PR #3759 후속)

## 요약

Nemotron-Labs-Diffusion(NLD)은 `mlxcel generate`에서만, 그리고 `native` 샘플러로만 블록 디퓨전을 실행했다. 이 PR은 mlx-vlm 0.8.1 `generate_blocks`의 나머지 기능을 이식하고 서버에서 제공한다. 전송 샘플러 네 개(`fixed`, `confidence_threshold_ref`, `confidence_threshold_bound`, `cumulative_error`), `ar_weight` 혼합, LoRA 드래프트를 쓰는 `linear_speculative` 디코딩, 그리고 `mlxcel serve --generation-mode ar|diffusion|linear_speculative`(`mlxcel-server` 포함)를 추가한다. `ar`은 배치 스케줄러를 그대로 쓰고, 나머지 두 모드는 새 단일 스트림 워커 루프에서 한 번에 한 요청씩 처리한다. 모든 동작은 실제 3B 체크포인트에서 mlx-vlm 레퍼런스로 기록한 픽스처와 대조했다. 메인테이너가 수락한 편차 두 가지(자체 격차 토큰 허용 오차, 블록 커밋 단위 취소 지연)를 아래에 기록한다.

## 문제 정의

PR #3759는 `native` 샘플러만, CLI에서만 제공했다. 서버는 모드를 고를 수 없었고, 레퍼런스의 다른 샘플러와 자기추측 경로에 해당하는 mlxcel 구현이 없었으며, 체크포인트의 `default_diffusion_threshold`가 엔진에 전달되지 않았다. 이슈는 그럴듯한 출력이 아니라 레퍼런스 대비 증거를 요구했다. 그러려면 레퍼런스 자신의 confidence를 담은 픽스처와, 실제 결함과 bf16 반올림 잡음을 구분할 수 있는 테스트가 필요했다.

## 변경 요약

- 어텐션 모드(`forward.rs`, `mod.rs`): `NldAttention { Eager, Fast }`와 블록 포워드의 세 번째 캐시 모드 `ReadOnlyCausal`. `Eager`(f32 패리티 어텐션)는 `native`용으로 유지한다. 나머지는 MLX SDPA를 쓰고 2,048토큰(`FAST_PREFILL_CHUNK`)까지 한 번에 프리필한다. `Eager`는 512토큰 청크를 유지한다.
- 샘플러(`sampler.rs`, `sampling.rs`, `options.rs`): 새 샘플러 네 개와 레퍼런스의 별칭, 파라미터. 임계값 비교는 confidence dtype으로 디바이스에서 수행하고, 순위는 안정 정렬을 호스트에서 수행해 동률을 레퍼런스의 `argsort`처럼 위치 순으로 정한다.
- `ar_weight`: 한 칸 밀린 인과 hidden state를 각 디노이징 스텝에 섞는다.
- 자기추측(`linear_spec.rs`, `lora.rs`): LoRA 드래프트, 인과 검증, 적응형 윈도우. `linear_spec_lora` 어댑터는 한 번만 로드하고 융합하지 않는다. 어댑터가 없거나 잘못되면 경로를 명시한 오류를 낸다. `linear_speculative` 서버는 워커 시작 전에 어댑터를 로드하고, 정상 기동 후 모든 요청이 실패하는 대신 그 오류로 종료한다.
- 기본값: `--diffusion-threshold`에는 플래그 기본값이 없어 체크포인트의 `default_diffusion_threshold`가 엔진에 도달한다(없으면 0.9, 명시적 `null`이면 0.95). DiffusionGemma는 플래그가 없으면 여전히 0.9로 해석한다.
- 서버(`nld_serve.rs`, `diffusion_worker_nld.rs`, `model_worker.rs`, `startup.rs`, `mlx_server.rs`, `main.rs`, `commands/serve.rs`): `--generation-mode`가 시작 시점에 모드를 고정한다. `diffusion`과 `linear_speculative`는 `run_nld_worker_loop`에서 실행하며 큐 허용은 결정된 모드를 따른다. `generate`와 `serve`에 NLD 전용 플래그 여섯 개(`--diffusion-transfer-sampler`, `--diffusion-min-threshold`, `--diffusion-scaling-factor`, `--diffusion-num-to-transfer`, `--diffusion-max-transfer-per-step`, `--ar-weight`)를 추가했다.
- 시작 시 검증: NLD가 아닌 체크포인트, 드래프트 모델, `--tp-size`, `--node-role decode`, `--pp-auto`, `--pp-peer`, `--distributed-config`, `--no-batch`(레거시 워커는 조용히 무시한다)와 함께 쓴 `--generation-mode`와 샘플러 플래그를 거부한다. WebUI의 다음 로드 프로필도 같은 검증을 실행하고 사유를 보고한다.
- 인프로세스 서버(`run.rs`, `in_process_client.rs`): `mlxcel run -p`와 `mlxcel chat`은 NLD를 `ar`로 고정한다. 그래서 `default_generation_mode`가 `ar`이 아닌 체크포인트에서도 REPL이 디퓨전으로 디코드하지 않는다. 일회성 `run -p --generation-mode diffusion|linear_speculative`는 `generate` 흐름을 그대로 쓴다.
- 입력 강화: `--diffusion-scaling-factor`는 파싱 시점에 유한한 양수여야 한다. LoRA 로더는 `i32`에 들어가지 않는 rank, 유한하지 않거나 양수가 아닌 `lora_alpha`, 비트 수가 0인 양자화 `o_proj`를 거부한다.
- 설정과 WebUI: `ServerConfig`에 `nld_generation_mode`와 `nld_diffusion`을 추가했고 런타임 설정 스키마에서 읽기 전용으로 분류했다. 시작 라벨은 en, ko 모두 추가했다.
- 오라클과 테스트: `scripts/nld_oracle_trace.py`가 650 KB 픽스처 `testdata/mlx_vlm_reference_followups.json`을 만든다. `tests_followups.rs`(합성)와 `tests_real_followups.rs`(실제 체크포인트, 기본 무시)가 새 기능을 검증한다. `docs/block-diffusion.md`에 모드와 플래그를 문서화했다.

## 기술적 선택과 그 이유

- 이슈가 선호한 대로 PR 하나로 묶었다. 서버 부분은 테스트를 제외한 약 3,000줄 중 약 700줄이며, 서버 테스트는 샘플러 테스트와 같은 엔진 옵션이 필요하다.
- 자유 실행 일치 대신 teacher-forced 패리티를 썼다. 자유 실행 비교는 첫 bf16 근접 동률에서 갈라진 뒤에는 정보가 없다. 각 스텝을 레퍼런스의 토큰으로 강제하면 모든 위치를 채점할 수 있어, 앞부분만이 아니라 16,832개 위치를 비교한다.
- 레퍼런스 자신의 confidence 기준 공개 규칙. 비교한 1,040개 스텝 전부가 레퍼런스의 공개 결과를 정확히 재현해 동률 순서 허용이 필요 없었다. 공개가 달라지는 스텝은 mlxcel 자신의 confidence가 bf16 한 단계 다를 때만 나타난다.
- 픽스처는 `MLX_ENABLE_TF32=0`으로 기록했다. MLX CUDA 기본값(TF32 켜짐)에서는 레퍼런스 자신의 기본 실행이 PR #3759의 기록 토큰에서 프롬프트 2~4 기준 58, 8, 10토큰 뒤에 벗어난다. 오라클 스크립트는 이 변수를 설정하고 먼저 기록 토큰 일치를 요구한다. 오라클만 이 변수에 의존한다. mlxcel의 실제 모델 테스트 두 개는 값이 0일 때와 미설정일 때 집계가 같았다.
- 자기추측 드래프트는 윈도우의 첫 토큰을 덮어쓰지 않는다. 레퍼런스는 모든 마스크 위치를 채우므로 마스크 id와 같은 첫 토큰도 교체한다. 확정된 토큰을 잃으므로 의도적으로 다르게 했다.
- 명시적 `null`인 `default_diffusion_min_threshold`는 `generate_blocks`처럼 0.5로 해석한다(없으면 0.45).
- `--no-batch`와 병렬화 플래그는 조용히 버리지 않고 시작 시 거부한다. 레거시 워커는 이슈 명세대로 체크포인트 기본 모드와 엔진 기본값으로 서비스하므로, 플래그를 받아들이면 거짓이 된다.

## 수락된 편차

### 토큰 허용 오차(자체 격차)

이슈는 레퍼런스 근접 동률(마진 0.25 이하)에서만 토큰 차이를 허용한다. `main`을 병합하며 들어온 CUDA RoPE 커널 변경(#3813)이 bf16 반올림을 바꿔, 레퍼런스 마진이 0.375인 위치 하나(프롬프트 1, EOS 이후)가 뒤집혔다. 그래서 테스트는 mlxcel 자신의 로짓이 레퍼런스 토큰을 자신의 선택 대비 0.25 이내에 두는 경우도 아래 제한 아래 허용한다.

- 검증 행과 수락된 드래프트 행은 엄격하게 유지한다(레퍼런스 근접 동률만).
- 자체 격차 허용은 디퓨전 토큰, 헤드 선택, 수락되지 않은 드래프트 행에만 적용한다.
- 실행과 프롬프트별 상한은 측정 횟수 더하기 2이다.
- 헤드 선택 차이는 분류한다(동률, 자체 격차, 설명 불가).

측정 결과: 채점한 16,832개 위치 중 5개(같은 위치가 다섯 번의 실행에서 나타남, mlxcel 로짓에서 정확한 동률), 드래프트 행 412개 중 1개(격차 0.25, 미수락), 검증 행 0개, 수락된 드래프트 행 0개. 달라진 헤드 선택 하나는 레퍼런스 근접 동률이다. float32는 병합 전후로 동일했다. 귀속은 이 브랜치에서의 A/B로 확인했다. `rope.cu`를 #3813 이전(`b2cf2a567`)으로 되돌리면 프롬프트 1의 해당 위치는 다섯 번 중 어디에서도 근접 동률을 벗어나지 않고, #3813을 복원하면 다섯 번 모두 벗어난다.

### 취소 지연

이슈는 취소된 요청이 디노이징 한 스텝 안에 멈추기를 요구한다. 워커는 매 스텝 취소를 확인하지만, 서버는 다음 토큰을 쓸 때, 즉 블록 커밋 시점에야 클라이언트 연결 끊김을 알아챈다. 따라서 취소는 다음 블록 경계에서 적용된다. 취소 뒤 보낸 짧은 요청은 `diffusion` 모드에서 1.07초 뒤(단독 실행 0.33초), `linear_speculative` 모드에서 0.28초 뒤(단독 0.48초)에 응답했다. LLaDA-2가 쓰는 것과 같은 연결 끊김 처리 경로다. 스텝 단위 취소는 토큰 쓰기와 독립적인 연결 끊김 신호가 필요하다.

## 검증

GB10(sm_121), CUDA, bf16 `nvidia/Nemotron-Labs-Diffusion-3B` `0d51902d`, 레퍼런스 mlx-vlm 0.8.1(MLX 0.32.4, `MLX_ENABLE_TF32=0`).

- 공개 규칙: 비교한 1,040개 스텝 전부가 레퍼런스의 공개 결과를 정확히 재현했다.
- teacher-forced 토큰 차이: 채점한 16,832개 위치 중 602개, 그중 597개는 레퍼런스 근접 동률이고 5개는 자체 격차 허용에 해당한다. confidence는 16,792개 중 11,046개가 비트 단위로 같고 나머지는 로그 공간에서 0.252 이내다. 프리필 뒤 헤드 토큰과 모든 레퍼런스 커밋은 53개 중 52개가 일치하고, 나머지 하나는 레퍼런스 근접 동률이다.
- `confidence_threshold_bound`는 프롬프트 2~4에서 레퍼런스 31, 27, 18스텝이 걸리며, `native`는 50, 50, 56스텝이다.
- 자기추측 라운드별: 네 프롬프트 모두 수락 개수가 다른 라운드가 0개다. 자유 실행 출력은 모든 프롬프트에서 첫 근접 동률까지 레퍼런스 및 mlxcel 그리디 AR과 같다.
- float32 교차 검증(`real_model_followups_match_mlx_vlm_end_to_end_in_f32`): 28개 실행 전부가 병합 전후로 끝까지 동일하며, float32 사본에서 `mlxcel generate`를 돌려도 같은 토큰과 개수가 나온다.
- 서버는 `786f8d74a`의 `mlxcel-server`에서 수동으로, 온도 0으로 `mlxcel generate --no-chat-template` 텍스트와 비교했다. `diffusion`과 `linear_speculative` 모두 4/4 일치, 동시 요청 두 개는 직렬화되며 순차 실행 결과와 같고, `--max-queue-depth 1`에 동시 요청 네 개는 200, 200, 503, 503(`server_busy`), 플래그가 없으면 `BatchScheduler`가 시작되어 동시 요청이 겹치며, `linear_spec_lora/`가 없으면 워커 시작 시 어댑터 경로를 명시하며 종료하고, 체크포인트 `default_diffusion_threshold` 0.0은 프롬프트 2를 3스텝에 디코드하는 반면 `--diffusion-threshold 0.9`에서는 51스텝이며, 시작 시 거부 16개 사례가 실제 바이너리에서 통과했다.
- `786f8d74a`의 로컬 게이트: fmt, CUDA workspace clippy(`-D warnings`), NLD, `diffusion_worker`, `nld_serve`, `runtime_settings`, `cli_input`, `model_provider`, `startup`, `load_profile` 라이브러리 테스트, 그리고 `generate_nld`, `run`, `serve`, `cli_server` 바이너리 테스트.
- 오케스트레이터의 최종 헤드 `786f8d74a`(현재 `main` 포함) 재검증: `check_env_var_docs.py`와 `check_used_by.py` 통과, `mlx_test_guard_coverage` 6/6, 실제 체크포인트로 `models::nemotron_labs_diffusion` 라이브러리 테스트 59개 통과, 임계값 플래그 없이 실행한 DiffusionGemma `generate`가 여전히 정상 디코드된다(미설정 플래그는 여전히 0.9로 해석).

## 검증하지 않은 것

- 전체 라이브러리 테스트 스위트.
- WebUI vitest 스위트(`startup-labels.test.ts`): 호스트에 `node_modules`가 없다. Rust 픽스처 테스트와 `check_webui_contract.py`는 통과한다.
- float32 end-to-end 테스트는 오케스트레이터가 다시 실행하지 않았다. float32 체크포인트 사본이 필요한데 삭제되었기 때문이다. 결과는 작성자가 병합 전후에 얻은 값이다.
- Metal, 8B와 14B 체크포인트, 양자화 내보내기.
- 스텝 단위 취소(위의 수락된 편차).

## 학습 포인트

- 두 구현이 bf16에서 갈라질 때는 후보를 레퍼런스 토큰으로 teacher-forcing해 모든 위치를 채점한다. 자유 실행 비교는 첫 근접 동률 이후 정보가 없다.
- 허용 오차에는 로짓 스케일과 귀속 실험이 필요하다. 자체 격차 허용은 격차 크기가 아니라, `rope.cu`를 #3813 이전으로 되돌리면 다섯 번 모두 뒤집힘이 사라지는 것으로 정당화했다.
- 레퍼런스 픽스처는 레퍼런스가 드러내지 않는 수치 모드에 의존할 수 있다. 여기서는 TF32가 레퍼런스 자신의 토큰을 바꿨으므로 오라클 스크립트가 기록 토큰 일치부터 단언한다.
- 지원하지 않는 플래그 조합은 시작 시 거부한다. 샘플러 플래그를 조용히 무시하는 워커는 그럴듯하지만 틀린 출력을 낸다.
- 스텝마다 취소를 확인해도 워커에 도달하는 신호만큼만 빠르다. 여기서는 연결 끊김이 토큰 쓰기 시점에 관측된다.
