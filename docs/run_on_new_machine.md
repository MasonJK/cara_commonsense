# Run on a New Machine — Agent Instructions

> **For the receiving Claude Code agent**: this is your task. Follow the phases in order. Do environment self-detection (Phase 1) before deciding the execution path. Report back at each milestone marked **REPORT**. Stop and ask the user only at marked **ASK USER** points; otherwise make the reasonable call and continue.

---

## Goal

Reproduce the **CaRA (r=8) vs PSOFT (r=424) commonsense benchmark** on LLaMA-3.1-8B under the paper's **FP32 protocol**, then return the comparison table.

- Repo: `https://github.com/MasonJK/cara_commonsense.git`, branch `train`
- 8 tasks: BoolQ, PIQA, SIQA, HellaSwag, Winogrande, ARC-easy, ARC-challenge, OpenBookQA
- Acceptance gate: PSOFT mean ∈ **[81.84, 83.24]** (Table 5 target = 82.54)
- Comparison must be **symmetric** (both fp32 train + fp32 eval). Do not mix dtypes between methods.

---

## Phase 1 — Environment self-detection

Run these once and **REPORT** the table at the end. Do NOT install or modify anything yet.

```bash
# 1A. Scheduler
echo "=== Scheduler ==="
command -v sbatch >/dev/null 2>&1 && echo "slurm: yes (sbatch=$(command -v sbatch))" || echo "slurm: NO"
command -v sinfo  >/dev/null 2>&1 && sinfo --version 2>&1 | head -1

# 1B. GPU
echo "=== GPU ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv
else
    echo "no nvidia-smi (no NVIDIA GPU visible)"
fi

# 1C. Conda
echo "=== Conda ==="
for c in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" "/opt/conda" "/apps/applications/Miniconda"/*; do
    [ -f "$c/etc/profile.d/conda.sh" ] && echo "conda found: $c"
done
command -v conda >/dev/null 2>&1 && echo "conda on PATH: $(conda --version)"

# 1D. Disk + RAM + arch
echo "=== Host ==="
echo "arch: $(uname -m)   host: $(hostname)   cores: $(nproc)"
free -g | head -2
df -h "$HOME" "$PWD" 2>/dev/null | tail -3

# 1E. Network reachability to required services
echo "=== Network ==="
timeout 5 curl -sI https://huggingface.co     | head -1 || echo "HF unreachable"
timeout 5 curl -sI https://api.wandb.ai       | head -1 || echo "WANDB unreachable"
timeout 5 curl -sI https://github.com         | head -1 || echo "GitHub unreachable"

# 1F. If Slurm: list partitions with A100 80GB / H100 / H200
if command -v sinfo >/dev/null 2>&1; then
    echo "=== Slurm partitions with 80GB+ GPU ==="
    for n in $(sinfo -h -o "%N" | tr ',' '\n' | sort -u | head -50); do
        feat=$(scontrol show node "$n" 2>/dev/null | grep -oE 'ActiveFeatures=[^ ]+' | head -1)
        part=$(scontrol show node "$n" 2>/dev/null | grep -oE 'Partitions=[^ ]+' | head -1)
        case "$feat" in *A100-80GB*|*H100*|*H200*|*GH200*)
            echo "  $n  $part  $feat" ;;
        esac
    done | sort -u | head -20
fi
```

**Decision matrix from Phase 1 output:**

| Signal | Action |
|---|---|
| Slurm available + ≥1 partition with 80GB+ GPU | **Path A — Cluster/Slurm** (use sbatch) |
| Slurm available but only <80GB GPUs | **STOP & ASK USER**: fp32 needs 80GB. Options: smaller GPU + gradient checkpointing, or a different cluster |
| No Slurm + local NVIDIA 80GB+ GPU | **Path B — Standalone GPU** (run python directly via tmux/nohup) |
| No 80GB+ GPU at all | **STOP & ASK USER**: not enough VRAM for fp32 8B. Stop here, do not start. |
| `arch != x86_64` | **STOP & ASK USER**: conda packages are x86_64; ARM (e.g. GH200) needs separate env build. |

**REPORT to user after Phase 1:** the decision table answer plus the GPU model(s) found.

---

## Phase 2 — Clone + submodules

```bash
# Choose a workdir with plenty of disk (>= 100 GB; Llama-3.1-8B weights + checkpoints + HF cache)
WORKDIR="${WORKDIR:-$HOME/cara_repro}"
mkdir -p "$WORKDIR" && cd "$WORKDIR"

git clone https://github.com/MasonJK/cara_commonsense.git
cd cara_commonsense
git checkout train
git submodule update --init --recursive

# Verify both submodules populated
ls peft/setup.py PSOFT/4-Commonsense/fine-tuning_comm.py
```

If `git clone` fails on the gated HF base model or auth, you don't need credentials at this step (the model is fetched later, see Phase 4).

---

## Phase 3 — Python environment

Use `cara` as the conda env name (matches sbatch files).

```bash
# Activate conda from whichever path Phase 1 found:
source "$DETECTED_CONDA_PATH/etc/profile.d/conda.sh"

conda create -n cara python=3.10 -y
conda activate cara

pip install --upgrade pip
pip install -r requirements.txt

# CRITICAL: editable peft fork (CaRA + PSOFT layers live here, not in mainline peft)
pip install -e peft/

# Verify
python - <<'PY'
import torch
from peft import CaraConfig, PsoftConfig
print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available())
print("peft fork OK (CaraConfig, PsoftConfig imported)")
PY
```

If `torch.cuda.is_available()` is False, you're on a CPU-only login shell. On a Slurm cluster this is expected — the actual GPU comes from the sbatch allocation. Only fail-stop here on Path B (standalone).

**REPORT:** torch version + CUDA availability + peft-fork import success.

---

## Phase 4 — Tokens

Both required:
- `HF_TOKEN` — for gated `meta-llama/Llama-3.1-8B` access. Get from https://huggingface.co/settings/tokens (Read scope; also accept the Llama 3.1 license on the model page).
- `WANDB_API_KEY` — for run logging. Get from https://wandb.ai/authorize.

**ASK USER** to provide both (don't try to find them in environment yet). Then:

```bash
cat >> ~/.bashrc <<EOF

# CaRA × PSOFT experiment tokens
export HF_TOKEN=<paste>
export WANDB_API_KEY=<paste>
export HUGGING_FACE_HUB_TOKEN="\$HF_TOKEN"
EOF
chmod 600 ~/.bashrc
source ~/.bashrc

# Confirm both visible (8-char prefix each):
echo "HF=${HF_TOKEN:0:8}...  WB=${WANDB_API_KEY:0:8}..."

# Sanity: can we pull the gated model's config?
python -c "from huggingface_hub import HfApi; HfApi().model_info('meta-llama/Llama-3.1-8B', token='$HF_TOKEN').id" \
    && echo "HF gated access: OK" || echo "HF gated access: FAILED (accept license at https://huggingface.co/meta-llama/Llama-3.1-8B)"
```

---

## Phase 5 — Data verification

```bash
cd PSOFT/4-Commonsense
python -c "import json; print('train rows:', len(json.load(open('ft-training_set/commonsense_15k.json'))))"
# Must print 15119

for d in boolq piqa social_i_qa hellaswag winogrande ARC-Easy ARC-Challenge openbookqa; do
    test -f "dataset/$d/test.json" && echo "$d: OK" || echo "$d: MISSING"
done
```

If any dataset missing, **ASK USER** — they come bundled with the PSOFT submodule via `git submodule update`, so a missing file means submodule init failed. Re-run Phase 2's submodule step.

---

## Phase 6 — Path-specific execution

### Path A — Cluster (Slurm)

1. **Customize sbatch headers** for this cluster. Edit four files in `PSOFT/4-Commonsense/script/`:
   - `llama-3-8b-cara.sbatch`, `llama-3-8b-psoft.sbatch`, `eval-cara.sbatch`, `eval-psoft.sbatch`

   In each, replace the `#SBATCH --partition=amd_h200nv_8` line with the partition you picked from Phase 1F. Adjust `--mem`, `--cpus-per-task`, `--comment`, `--time` to match this cluster's limits (use `scontrol show partition <name>` to check). Memory limits per partition are common — try `dry-run` (`sbatch --test-only`) and adjust on the error message.

2. **Dry-run all four sbatch** files; only proceed when all four return a `start at ...` line (not an error).

   ```bash
   cd PSOFT/4-Commonsense/script
   for f in llama-3-8b-cara.sbatch eval-cara.sbatch llama-3-8b-psoft.sbatch eval-psoft.sbatch; do
       echo "=== $f ==="
       sbatch --test-only "$f"
   done
   ```

3. **Submit** in TRAIN.md's order (CaRA first to grab earlier queue position):

   ```bash
   CARA_TRAIN=$(sbatch --parsable llama-3-8b-cara.sbatch)
   CARA_EVAL=$(sbatch --parsable --dependency=afterok:$CARA_TRAIN eval-cara.sbatch)
   PSOFT_TRAIN=$(sbatch --parsable llama-3-8b-psoft.sbatch)
   PSOFT_EVAL=$(sbatch --parsable --dependency=afterok:$PSOFT_TRAIN eval-psoft.sbatch)
   echo "CaRA  train=$CARA_TRAIN  eval=$CARA_EVAL"
   echo "PSOFT train=$PSOFT_TRAIN eval=$PSOFT_EVAL"
   squeue -u $USER
   ```

   **REPORT** the four jobids. Tell the user that monitoring uses `squeue` / `tail -f script/logs/<job>.out`. Do **not** poll in a sleep loop — slurm will notify on completion.

### Path B — Standalone GPU (no Slurm)

Estimated wall-time: 3–5 h training + 1–2 h eval per method, so **8–12 h total** wall-clock. Run in `tmux`/`screen` so it survives disconnects.

```bash
mkdir -p PSOFT/4-Commonsense/script/logs
cd PSOFT/4-Commonsense/script

# 1. CaRA train (foreground inside tmux). Logs to file too.
tmux new-session -d -s cara-train "bash llama-3-8b-cara.sh 2>&1 | tee logs/cara-train.log"

# 2. Watch progress (optional):
#    tmux attach -t cara-train

# 3. After CaRA train completes, CaRA eval (single GPU; no Slurm dep needed):
#    cd PSOFT/4-Commonsense && python multi_dataset_eval.py \
#        ./results/commonsense15k/Llama-3.1-8B/H100_CaRA_r8_QKVUD/ 2>&1 | tee script/logs/cara-eval.log

# 4. Repeat for PSOFT (separate tmux session). Or run sequentially.
```

If the host has multiple GPUs visible and you want to run CaRA + PSOFT in parallel, set `CUDA_VISIBLE_DEVICES` differently per session (e.g., `CUDA_VISIBLE_DEVICES=0 bash ...` for one, `CUDA_VISIBLE_DEVICES=1 bash ...` for the other).

**REPORT** the tmux session names and the log file paths. Note: training is long-running — do not stay foreground. Let the user know to check back later or use `tmux attach`.

---

## Phase 7 — Wait + result extraction

Once both eval jobs finish (Path A: notifications; Path B: tmux session ends or `tail -f` shows "=== done"), extract per-dataset accuracy:

```bash
cd PSOFT/4-Commonsense

extract_acc() {
    local model_dir="$1"
    local name="$2"
    local eval_dir="${model_dir/results/evaluation}"
    echo "=== $name ($eval_dir) ==="
    local sum=0 cnt=0
    for f in "$eval_dir"/*.txt; do
        local task=$(basename "$f" .txt)
        local acc=$(grep -E "test:[0-9]+/[0-9]+ \| accuracy" "$f" | tail -1 | awk '{print $NF}')
        printf "  %-18s %s\n" "$task" "$acc"
        if [ -n "$acc" ]; then
            sum=$(python -c "print($sum + $acc * 100)")
            cnt=$((cnt + 1))
        fi
    done
    [ "$cnt" -gt 0 ] && printf "  %-18s %.2f (n=%d)\n" "MEAN" "$(python -c "print($sum/$cnt)")" "$cnt"
}

extract_acc "./results/commonsense15k/Llama-3.1-8B/H100_PSOFT_r424_QKVUD/" "PSOFT"
extract_acc "./results/commonsense15k/Llama-3.1-8B/H100_CaRA_r8_QKVUD/"   "CaRA"
```

Also pull the `[PARAMS] / [MEM] / [TIME]` instrumentation:
```bash
for log in script/logs/cara-*.out script/logs/psoft-*.out; do
    echo "=== $log ==="
    grep -E '^\[PARAMS\]|^\[MEM\]|^\[TIME\]' "$log"
done
```

## Phase 8 — Acceptance gate + comparison report

**Gate:** PSOFT mean must be in `[81.84, 83.24]`.

- **PASS** → report the full comparison table:

  ```
  Precision policy: train fp32 / eval fp32 (both)
  Hardware: <GPU model from Phase 1>

                       PSOFT r=424   CaRA r=8    Δ (CaRA−PSOFT)
  Trainable params     ?M            ?M          ?
  Peak mem (GB)        ?             ?           ?
  Train wall-time      ?             ?           ?
  sec/step             ?             ?           ?

  Accuracy:
    BoolQ / PIQA / SIQA / HS / WG / ARC-e / ARC-c / OBQA / Mean
    PSOFT: __ __ __ __ __ __ __ __ | __
    CaRA : __ __ __ __ __ __ __ __ | __
    Δ    : __ __ __ __ __ __ __ __ | __

  Gate: PASS
  ```

- **FAIL** → STOP. Do not interpret the CaRA result on its own. Per-task PSOFT vs Table 5 reference:
  - BoolQ 72.17, PIQA 86.51, SIQA 75.79, HS 91.28, WG 75.61, ARC-e 91.46, ARC-c 81.48, OBQA 86.00, **Avg 82.54**.
  - Most likely causes when precision is already matched: decoding settings (paper unspecified — verify against Hu 2023 / DoRA framework, not the paper), data split, checkpoint selection. Read `docs/QKVUD_verification_checklist.md` Phase 5 + `docs/fp32_migration_instructions.md` Acceptance gate section.

---

## Background docs in the repo

If anything in this guide is unclear, the cloned repo has more depth:
- `TRAIN.md` — high-level reproduction guide
- `docs/QKVUD_verification_checklist.md` — full static + dynamic correctness checks
- `docs/fp32_migration_instructions.md` — why fp32, the 3-job structure, watch-items

## Hard rules (don't break these)

1. **Never change `batch_size`, `num_beams`, `learning_rate`, `num_epochs`, `cutoff_len`, `seed`, target modules, or rank.** Those are the locked experimental config. If something OOMs, change *GPU* or use gradient checkpointing — not the experiment config.
2. **Both methods must use the same precision** for the comparison (currently fp32 / fp32). If you change one, change both.
3. **Both methods must run on the same hardware** (same GPU model, same partition). Report any deviation.
4. **Acceptance gate is judged on PSOFT only.** CaRA result is not meaningful until the gate passes.
5. **No polling sleeps.** For Slurm, you'll get notifications. For tmux, attach to see status.
