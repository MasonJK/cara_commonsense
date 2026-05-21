# cara_commonsense

CaRA (Cayley Rotational Adaptation) 를 PSOFT 의 4-Commonsense (Commonsense Reasoning 8-task) 실험 harness 위에서 **PSOFT 베이스라인과 fair 하게 비교**하기 위한 통합 저장소.

## 구성

```
cara_commonsense/
├── peft/           # submodule → MasonJK/peft (cotton-ahn/peft fork, CaRA 구현 포함)
├── PSOFT/          # submodule → MasonJK/PSOFT (fei407/PSOFT fork, CaRA dispatcher 추가)
├── setup_env.sh    # conda env + peft editable install one-shot
├── compat_test.py  # 환경 호환성 검사 (13 + 2 check)
├── PORTABILITY.md  # 새 머신 이전·세팅 순서
├── VERSION.md      # 모든 변경 이력
└── README.md       # 이 파일
```

## 빠른 시작 (새 머신에서)

```bash
# 1. 저장소 clone (submodule 포함)
git clone --recursive https://github.com/MasonJK/cara_commonsense.git
cd cara_commonsense

# 2. 환경 setup (psoft conda env + peft editable install)
bash setup_env.sh

# 3. 토큰 export (~/.bashrc 에 HF_TOKEN, WANDB_API_KEY 가 있다는 전제)
conda activate psoft
eval "$(grep -E '^export (HF_TOKEN|WANDB_API_KEY)=' ~/.bashrc)"

# 4. 호환성 검사 (Llama-3.1-8B 다운로드 포함 - 처음만 ~20분)
python compat_test.py --full

# 5. Smoke training (~10분)
cd PSOFT/4-Commonsense/script
bash smoke-cara.sh

# 6. 본 실험 (~1-2시간 학습 + 평가)
bash llama-3-8b-cara.sh    # CaRA r=8
bash llama-3-8b-psoft.sh   # PSOFT r=424 (베이스라인 재현 시)
bash ../eval_all.sh        # 8-task 평가
```

자세한 절차와 트러블슈팅은 [PORTABILITY.md](PORTABILITY.md), 모든 변경 이력은 [VERSION.md](VERSION.md).

## 하드웨어 요구사항

- **권장**: GPU ≥ 40GB VRAM (H100/A100 80GB) — PSOFT 의 fp32 master + bf16 autocast 설정을 재현하려면 fp32 weights 만 32GB 필요.
- **불가**: RTX 5090 (32GB) 에서는 fp32 load 가 OOM 으로 안 들어감. 자세한 분석은 VERSION.md.

## Fair comparison 설정

| 항목 | CaRA (본 실험) | PSOFT (베이스라인) |
|---|---|---|
| Base model | meta-llama/Llama-3.1-8B | (동일) |
| Train data | commonsense_15k.json | (동일) |
| Target modules | q_proj, v_proj | (동일) |
| Rank | **8** (CaRA intended) | **424** (PSOFT intended) |
| LR | 1e-4 | (동일) |
| Batch / epochs | 64 / 3 | (동일) |
| 추가 hp | noise_alpha=0.01, interval=5 | psoft_orth=True, mag_a/b=True, Cayley-Neumann n=5 |
| 저장 | adapter (merge skip) | merged HF model |

평가는 동일 8-task suite (boolq, piqa, social_i_qa, hellaswag, winogrande, ARC-Easy, ARC-Challenge, openbookqa).
