# CHANGELOG — CaRA × PSOFT 4-Commonsense Integration

이 파일은 `/home/mason/work/research/cara/` 안의 `peft/` (CaRA 구현이 들어 있는 PEFT fork) 와 `PSOFT/` (commonsense 실험 harness) 에 가한 모든 변경사항을 시간순으로 기록한다. 앞으로의 변경도 새 섹션을 위에 추가하는 식으로 누적한다.

목적: CaRA (Cayley Rotational Adaptation) 를 PSOFT 의 4-Commonsense 실험 harness 위에서 **PSOFT 베이스라인과 fair하게** 비교할 수 있게 한다.

---

## [Unreleased] — 2026-05-21 (GitHub 통합 push)

### Added

- **`MasonJK/cara_commonsense` GitHub repo 생성** — 메인 통합 저장소.
  - Submodules: [`peft → MasonJK/peft`](https://github.com/MasonJK/peft), [`PSOFT → MasonJK/PSOFT`](https://github.com/MasonJK/PSOFT). Clone 시 `--recursive` 한 번이면 모두 받음.
  - 메인 repo 파일: setup_env.sh, compat_test.py, PORTABILITY.md, VERSION.md, README.md, .gitignore, .gitmodules.
- **MasonJK/peft** — cotton-ahn/peft fork. 변경 없이 그대로 (CaRA 는 이미 cotton-ahn/peft 의 main 에 commit 되어 있음). head `55885d8`.
- **MasonJK/PSOFT** — fei407/PSOFT fork. 우리 변경사항 + 평가 데이터셋을 commit `14dbd9d` 로 master 에 push. 변경 내역:
  - `4-Commonsense/fine-tuning_comm.py` — CaRA dispatcher, CLI 인자, merge 스킵, save_total_limit↑ 등 (이전 섹션 참조).
  - `4-Commonsense/script/llama-3-8b-cara.sh`, `4-Commonsense/script/smoke-cara.sh` — 신규.
  - `4-Commonsense/dataset/` — 8-task 평가 데이터셋 + 추가 math 데이터셋 모두 commit (115 MB). 새 머신에서 LLM-Adapters repo 별도 다운로드 불필요.
- **README.md** (신규, repo root) — 저장소 개요, 빠른 시작 명령, fair comparison 설정 표.

### Changed

- 로컬 `peft/` 의 origin remote: `cotton-ahn/peft` → `MasonJK/peft`.
- 로컬 `PSOFT/` 의 origin remote: `fei407/PSOFT` → `MasonJK/PSOFT`.
- 로컬 `cara_commonsense/` 가 일반 디렉터리에서 git repo 로 전환 — `peft/`, `PSOFT/` 가 nested git working tree 였던 것을 submodule 로 등록.

### Verification

- `git clone --recursive https://github.com/MasonJK/cara_commonsense.git` 을 별도 디렉터리에서 실행, 6개 메인 파일 + 두 submodule 이 올바른 commit 으로 checkout 되는 것 확인. CaRA tuner 파일들, 새 셸 스크립트들, dataset/, fine-tuning_comm.py 의 CaRA dispatcher 변경 모두 포함됨.

---

## [Unreleased] — 2026-05-20 (오후, portability 준비)

### Added

- **[setup_env.sh](setup_env.sh)** (신규, repo root)
  - 새 머신에서 `psoft` conda env 를 한 번에 세팅하는 스크립트. python 3.10 env 생성 → pip 으로 torch/transformers/wandb 등 설치 → `pip install -e peft/` → 토큰 상태 보고.
- **[compat_test.py](compat_test.py)** (신규, repo root)
  - 환경 호환성 검사 스크립트. `--quick` (기본) 은 ~30 초, `--full` 은 Llama-3.1-8B 실제 다운로드 + bf16 load + CaRA forward/backward 까지 검증. 총 13 + 2 개 check 항목.
- **[PORTABILITY.md](PORTABILITY.md)** (신규, repo root)
  - 다른 머신으로 이전하는 절차 문서. rsync/tar 옵션, target 머신에서의 step 1~8 순서, 트러블슈팅 표 포함.

### Decision (RTX 5090 → 더 큰 GPU)

- **사유**: PSOFT 의 학습 설정이 `torch_dtype=torch.float32` ([fine-tuning_comm.py:197](PSOFT/4-Commonsense/fine-tuning_comm.py#L197)) + `TrainingArguments(bf16=True)` ([:392](PSOFT/4-Commonsense/fine-tuning_comm.py#L392)) 라 master weights 는 fp32 로 GPU 에 상주. Llama-3.1-8B (8B 파라미터) × 4 bytes = **32GB 단순 weights** + bf16 autocast activations + 기타 → 약 40-50GB GPU 필요.
- **확인**: 셸 스크립트 `H100_PSOFT_r424` prefix 가 H100 80GB 가정 증거.
- **시도 결과**: RTX 5090 (32GB) 에서 fp32 weights 단계에서 OOM ([/tmp/cara_smoke_logs/b2.log](/tmp/cara_smoke_logs/b2.log) 참고). bf16 load 로 강제 변경하면 PSOFT 의 mixed-precision 설정과 미세하게 다르므로 fair-comparison 우선해서 **더 큰 GPU 머신으로 이전 결정**.
- **선택 안 한 대안**: 8-bit load (사용자 거부), bf16 master 강제 변경 (PSOFT 와 다른 설정), Llama-3.2-3B 같은 작은 모델 (논문 baseline 와 불일치).

### Smoke test 상태 업데이트

- **B1 (Import & wrapping)**: ✓ PASSED (이전과 동일)
- **B2 (Short training)**: ✗ FAILED — RTX 5090 32GB 에서 Llama-3.1-8B fp32 load OOM. 더 큰 GPU 에서 재시도 예정.
- **B3, B4**: 새 머신 이전 후 진행.
- **새 호환성 검사 (compat_test.py)**: 13/13 PASSED (현재 머신 5090 에서 quick 만, `--full` 은 미실행 — OOM 으로 의미 없음)

---

## [Unreleased] — 2026-05-20 (오전, 초기 통합)

### Added

- **[PSOFT/4-Commonsense/script/llama-3-8b-cara.sh](PSOFT/4-Commonsense/script/llama-3-8b-cara.sh)** (신규)
  - 본 실험용 CaRA 학습 셸 스크립트. `llama-3-8b-psoft.sh` 의 hyperparameter 골격을 그대로 따르되, `peft_name=cara`, `rank=8` (CaRA intended r), `cara_noise_alpha=0.01`, `cara_noise_step_interval=5`, wandb 명시 적용.
- **[PSOFT/4-Commonsense/script/smoke-cara.sh](PSOFT/4-Commonsense/script/smoke-cara.sh)** (신규)
  - Smoke test 변종. `num_epochs=0.1` (~23 steps), `eval_step=10`, `save_step=10`, `cutoff_len=256`, `val_set_size=64` 로 짧게 돌려 파이프라인 검증용. 본 실험에선 사용하지 않음.
- **CHANGELOG (이 파일)** — 모든 변경사항을 시간순으로 누적.

### Changed

- **[PSOFT/4-Commonsense/fine-tuning_comm.py](PSOFT/4-Commonsense/fine-tuning_comm.py)** — 6 곳 수정
  1. L26: `from peft import (...)` 블록에 `CaraConfig` 추가.
  2. L80-81: `train()` signature에 `cara_noise_alpha: float = 0.01`, `cara_noise_step_interval: int = 5` 인자 추가. (fire.Fire 가 자동으로 CLI 인자로 노출함.)
  3. L131-132: 시작 시 print 블록에 두 인자 출력 추가 (디버깅 가시성).
  4. L331-338: dispatcher 에 `elif peft_name == "cara":` 분기 추가. `CaraConfig(r=peft_rank, noise_alpha=..., noise_step_interval=..., target_modules=..., task_type="CAUSAL_LM")` 생성. 이후 통합 `get_peft_model(model, peft_config)` (L344-345) 가 wrapping 수행.
  5. L388: `save_total_limit=1 → 3` 으로 변경. **사유**: resume 시 마지막 1개만 남아 있으면 학습 중 중단 직후 직전 checkpoint 까지밖에 못 돌아감. 3개 유지하면 안전성↑. 디스크 비용은 어댑터 크기 (~수십 MB) 라 무시 가능.
  6. L389: `load_best_model_at_end` 의 제외 리스트에 `cara` 추가 (`peft_name not in ["boft", "vera", "cara"]`). **사유**: 보수적 선택 — CaRA + best-model reload 의 상호작용을 smoke test 전에 신뢰할 수 없어 일단 제외. boft/vera 와 동일한 처리. 본 실험에서 학습 안정성에 문제 없으면 smoke 완료 후 다시 켤 수 있음.
  7. L453: merge 단계 (`print("model merging...")` 직후) 분기를 `elif peft_name == "full": pass` → `elif peft_name in ("full", "cara"): pass` 로 변경. **사유**: `CaraLinear` 에 `merge()` 메서드가 미구현이므로 `model.merge_and_unload()` 가 깨진다. CaRA 도 merge 스킵하고 adapter 형태로 저장. 평가 측 (`commonsense_evaluate.py`) 은 이미 `PeftModel.from_pretrained` 로 로드하므로 동작에 영향 없음.

### Setup (사용자가 수행한 환경 준비)

- Conda env `psoft` 생성 (python 3.10).
- `pip install -e /home/mason/work/research/cara/peft/` 로 로컬 fork 를 editable install (peft==0.18.2.dev0).
- HF_TOKEN, WANDB_API_KEY 는 `~/.bashrc` 에 정의되어 있음 — 단, bashrc 가 non-interactive shell 에서는 일찍 return 하므로 스크립트 실행 시 명시적으로 source 하거나 환경변수로 전달 필요.
- 평가 데이터셋 8개 (`boolq, piqa, social_i_qa, hellaswag, winogrande, ARC-Easy, ARC-Challenge, openbookqa`) 가 `PSOFT/4-Commonsense/dataset/` 에 다운로드됨.

### Smoke test 진행 상태

- **B1 (Import & wrapping)** ✓ PASSED — 작은 mock TinyLlama 위에서 `CaraConfig` 로 wrapping, trainable param 수 일치 (`2·d·r·n_modules` 공식), `save_pretrained` 가 정확히 16 개 cara_A/B 키 만 포함하는 adapter 파일 생성.
- **B2 (Short training on Llama-3.1-8B)** 진행 중.
- **B3 (Resume)** 대기.
- **B4 (Single-task eval)** 대기.

### 알려진 제약 / 향후 작업

- `CaraLinear.merge()` / `unmerge()` 미구현 → 이번 실험에서는 merge 스킵으로 우회. 추후 추론 배포 시 구현 필요 (`W_new = W @ Q` 로 수학적으로 흡수 가능).
- `step_counter` 가 직렬화되지 않음 ([peft/src/peft/tuners/cara/layer.py:22](peft/src/peft/tuners/cara/layer.py#L22)). resume 시 0 리셋, 평가 단계엔 무영향 (training=False).
- CaRA 에 공식 디폴트 LR 없음 — peft fork 내 example/script/README 부재. Fairness 위해 PSOFT 의 1e-4 그대로 사용.

---

## 변경 기록 작성 규칙

- 새 변경사항은 **상단** (가장 최신이 위) 에 새 `## [Unreleased] — YYYY-MM-DD` 또는 `## [vX.Y] — YYYY-MM-DD` 섹션으로 추가한다.
- 카테고리: `Added` (신규 파일/기능), `Changed` (기존 코드 수정), `Removed` (삭제), `Fixed` (버그 수정), `Setup` (환경/외부 의존성), `Smoke test 진행 상태` (실험 검증 단계).
- 각 코드 변경 entry 는 **파일 경로 + 라인 번호 + 무엇을 + 왜** 의 4 요소를 모두 포함한다. "왜" 가 가장 중요.
- 본 실험 결과가 나오면 별도 `## [Experiment] — YYYY-MM-DD` 섹션에 기록.
