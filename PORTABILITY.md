# 다른 머신으로 이전 가이드

이 저장소를 RTX 5090 (32GB) → 더 큰 GPU (H100/A100 80GB 등) 머신으로 옮긴 뒤, 바로 학습을 시작할 수 있게 하는 순서.

목표는 PSOFT 의 fp32 master + bf16 autocast 설정을 그대로 재현하는 것이므로 ≥ 40GB GPU 메모리가 필요하다.

---

## 1) 무엇을 옮기는가

복사할 디렉터리 (이 저장소 전체):

```
/home/mason/work/research/cara/
├── peft/                   # CaRA 가 들어 있는 PEFT fork (editable install 대상)
├── PSOFT/
│   └── 4-Commonsense/      # 실험 harness, 우리 수정사항 포함
│       ├── fine-tuning_comm.py    (수정됨)
│       ├── script/
│       │   ├── llama-3-8b-cara.sh (신규)
│       │   ├── llama-3-8b-psoft.sh
│       │   └── smoke-cara.sh      (신규)
│       ├── ft-training_set/commonsense_15k.json
│       └── dataset/        # 8 task 평가 데이터셋 (이미 다운로드 됨)
├── setup_env.sh            # 환경 설치 one-shot 스크립트
├── compat_test.py          # 호환성 검사 스크립트
├── VERSION.md              # 변경 이력
└── PORTABILITY.md          # 이 문서
```

복사 명령 예시 (소스 머신에서):

```bash
# 옵션 A — rsync (가장 효율적, 부분 전송 지원)
rsync -avz --progress \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.git' \
  --exclude='PSOFT/4-Commonsense/results' \
  /home/mason/work/research/cara/ \
  user@target-host:/path/on/target/cara/

# 옵션 B — tarball (네트워크가 일시적일 때)
tar --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='.git' --exclude='PSOFT/4-Commonsense/results' \
    -czf /tmp/cara.tar.gz -C /home/mason/work/research cara
# 그 후 target 으로 scp/sftp 전송 후 tar -xzf
```

**HF 캐시 (Llama-3.1-8B 모델 weights, ~16GB)** 도 옮기면 target 에서 재다운로드 시간을 절약 가능 (옵션):

```bash
rsync -avz --progress \
  ~/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B \
  user@target-host:~/.cache/huggingface/hub/
```

이 캐시 복사를 안 하면 target 머신에서 첫 학습 시 자동 다운로드 (HF_TOKEN 필요).

**제외해도 되는 것**: `PSOFT/4-Commonsense/results/` (학습 산출물), `__pycache__/`, `.git/`.

---

## 2) Target 머신에서 실행할 순서

### Step 1. 사전 조건
- conda 또는 miniforge 설치
- HF_TOKEN, WANDB_API_KEY 가 `~/.bashrc` 또는 환경변수에 export 됨
- Llama-3.1-8B 접근권 (이미 소스 머신에서 받았다면 동일 HF 계정에서 자동 적용)

### Step 2. 환경 설치 (한 번만)

```bash
cd /path/on/target/cara
bash setup_env.sh
```

이 스크립트는:
- `psoft` conda env (python 3.10) 를 생성
- pip 으로 torch, transformers, peft (local, editable), wandb 등 설치
- 디렉터리 구조 검증
- HF_TOKEN, WANDB_API_KEY 환경변수 존재 여부 보고

### Step 3. 빠른 호환성 검사 (~30초)

```bash
conda activate psoft
# 토큰을 non-interactive shell 에 명시적으로 export (bashrc 가 일찍 return 하는 환경에서)
eval "$(grep -E '^export (HF_TOKEN|WANDB_API_KEY)=' ~/.bashrc)"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"

python compat_test.py
```

13 개 check 통과해야 함:
- Python deps import / peft local fork / CaRA importable
- GPU available + 메모리 등급
- HF token / Llama-3.1-8B 접근권 / Wandb token
- 학습 데이터 + 8-task 평가 데이터
- CaRA wrap on tiny model + save 검증 (5,000 ms 이내)
- 우리가 추가한 PSOFT 디스패처 분기 정적 검증

### Step 4. 전체 호환성 검사 (Llama-3.1-8B 다운로드/load 포함, ~20분)

```bash
python compat_test.py --full
```

추가로 2 개 check:
- 실제 Llama-3.1-8B 를 bf16 로 GPU 에 로드 (target 머신이 PSOFT 식 fp32 master 를 견디는지 검증하려면 별도 — 이 check 는 bf16 로만 로드해서 메모리 등급 분기 확인용)
- 실제 모델 위에 CaRA r=8 wrap + 1 step forward + backward

전체 통과하면 **본 실험으로 진입 가능**.

### Step 5. Smoke training (실제 학습 파이프라인 ~10분)

```bash
cd PSOFT/4-Commonsense/script
bash smoke-cara.sh
```

`num_epochs=0.1` (~23 steps), `save_step=10` 으로 짧게. 끝나면:
- `../results/SMOKE/commonsense15k/Llama-3.1-8B/H100_CaRA_r8/` 안에 `adapter_config.json` + `adapter_model.safetensors` 생성
- wandb 에 SMOKE_CaRA_r8_... run 생성, loss curve 기록

### Step 6. Resume smoke (5분)

가장 최근 checkpoint 를 가지고 재개:

```bash
LATEST_CKPT=$(ls -td /path/on/target/cara/PSOFT/4-Commonsense/results/SMOKE/commonsense15k/Llama-3.1-8B/H100_CaRA_r8/checkpoint-* | head -1)
echo "Resuming from $LATEST_CKPT"

# 동일 smoke 셸을 다시 돌리되 --resume_from_checkpoint 만 추가
python ../fine-tuning_comm.py \
  --base_model meta-llama/Llama-3.1-8B \
  --data_path '../ft-training_set/commonsense_15k.json' \
  --output_dir "../results/SMOKE/commonsense15k/Llama-3.1-8B/H100_CaRA_r8" \
  --batch_size 64 --micro_batch_size 2 --num_epochs 0.1 \
  --learning_rate 1e-4 --eval_step 10 --save_step 10 \
  --cutoff_len 256 --val_set_size 64 \
  --peft_name cara --peft_inserted_modules "q_proj","v_proj" \
  --peft_dropout 0.0 --peft_rank 8 \
  --cara_noise_alpha 0.01 --cara_noise_step_interval 5 \
  --resume_from_checkpoint "$LATEST_CKPT"
```

trainer 로그에 `Continuing training from checkpoint, will skip to global step N` 같은 줄이 보이면 resume OK.

### Step 7. Single-task 평가 smoke (boolq)

```bash
ADAPTER_DIR=/path/on/target/cara/PSOFT/4-Commonsense/results/SMOKE/commonsense15k/Llama-3.1-8B/H100_CaRA_r8
cd /path/on/target/cara/PSOFT/4-Commonsense
python commonsense_evaluate.py \
  --model LLaMA3-8B \
  --adapter LoRA \
  --base_model meta-llama/Llama-3.1-8B \
  --lora_weights "$ADAPTER_DIR" \
  --dataset boolq
```

generation 출력이 정상 텍스트면 평가 파이프라인 OK. (smoke 단계에서는 정확도 의미 없음 — 23 step 학습이라 거의 base model 거동임.)

### Step 8. 본 실험

위 7 step 까지 통과했다면:

```bash
cd /path/on/target/cara/PSOFT/4-Commonsense/script
bash llama-3-8b-cara.sh    # CaRA r=8 본 실험 (3 epochs, 약 1-2 시간)
bash llama-3-8b-psoft.sh   # PSOFT r=424 (필요 시 재현)
```

학습 완료 후:

```bash
bash eval_all.sh           # 8-task 평가
```

---

## 3) 트러블슈팅

| 증상 | 원인 / 해결 |
|---|---|
| `ModuleNotFoundError: No module named 'peft'` | conda env activate 안 됨, 또는 editable install 빠짐. `pip install -e peft/` 재실행. |
| `peft.__file__` 가 site-packages 아래를 가리킴 | 공식 peft 가 같이 설치된 것. `pip uninstall peft` 후 `pip install -e peft/` 다시. |
| `KeyError: 'HF_TOKEN'` | bashrc 가 non-interactive shell 에서 return 함. 스크립트 안에 `eval "$(grep -E '^export (HF_TOKEN|WANDB_API_KEY)=' ~/.bashrc)"` 추가. |
| `OSError: meta-llama/Llama-3.1-8B is gated` | HF account 에서 모델 access 신청 안 됨. https://huggingface.co/meta-llama/Llama-3.1-8B 방문 후 신청. |
| `torch.OutOfMemoryError` during model load | GPU 메모리 부족. PSOFT 의 fp32 master 설정은 ≥40GB 필요. 5090 에서 발생한 우리 케이스가 이거였음. |
| compat_test 의 `PSOFT dispatcher includes CaRA` FAIL | `fine-tuning_comm.py` 가 옛 버전. 우리 수정본이 잘 복사됐는지 [VERSION.md](VERSION.md) 의 변경 내역과 대조. |
