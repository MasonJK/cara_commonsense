# Training Guide — CaRA vs PSOFT (Commonsense Reasoning, LLaMA-3.1-8B)

> **Branch:** `train`. This guide lets you clone the repo on a fresh machine and reproduce the PSOFT/CaRA commonsense experiments under the paper's **FP32** protocol.

---

## 1. What this experiment is
- Benchmark **CaRA** (Cayley Rotational Adaptation, r=8) against **PSOFT** (ICLR 2026, r=424) on eight commonsense reasoning tasks.
- Base model: `meta-llama/Llama-3.1-8B` (gated — requires HF access).
- Train set: **Commonsense-15K** (15,119 examples), `ft-training_set/commonsense_15k.json`.
- Eval tasks: BoolQ, PIQA, SIQA, HellaSwag, Winogrande, ARC-easy, ARC-challenge, OpenBookQA.
- Goal: reproduce PSOFT Table 5 (avg ≈ **82.54**) under identical conditions, then compare CaRA at the same module set.

## 2. Locked experimental config (do not change)

| Item | Value |
|---|---|
| Precision | **FP32 train + FP32 eval** (paper p.7: "all experiments … FP32 … H100-SXM 80GB for decoder-only models") |
| Target modules | `q_proj, k_proj, v_proj, up_proj, down_proj` (160 = 5 × 32 layers) |
| CaRA | r=8, `noise_alpha=0.01`, `noise_step_interval=5`, **input-side** rotation |
| PSOFT | r=424, `orth=T, mag_a=T, mag_b=T, use_cayley_neumann=T, num_cayley_neumann_terms=5, ab_svd_init=psoft_init, psoft_svd=lowrank` |
| Learning rate | 1e-4 |
| Batch size | 64 (micro 2 × grad-accum 32) |
| Epochs | 3 (→ ~235 steps/epoch, ~705 total) |
| Max seq length | 512 |
| Warmup steps | 100 |
| Optimizer / schedule | AdamW / linear |
| Seed | 42 |
| Checkpoint | `load_best_model_at_end=True` (both methods) |
| Expected trainable params | PSOFT ≈ **14.48M** · CaRA ≈ **15.73M** (precision-independent) |

## 3. Hardware
- Single GPU with **80 GB** (A100 or H100). FP32 8B peaks ~58 GB (paper).
- If OOM: enable gradient checkpointing and/or set micro-batch = 1 with grad-accum = 64 — **keep effective batch = 64**.
- FP32 is ~2–3× slower than bf16 (expect ~3.5–5 h/training run vs ~1h48m in bf16).
- SLURM scheduler. Adjust `--partition` / account in the `.sbatch` files for your cluster (ours: `amd_a100nv_8`, A100 80 GB).

## 4. Setup on a new machine
```bash
# 1. clone + submodules
git clone https://github.com/MasonJK/cara_commonsense.git
cd cara_commonsense
git checkout train
git submodule update --init --recursive    # PSOFT is tracked as a submodule

# 2. environment
conda env create -f environment.yml         # or: pip install -r requirements.txt
conda activate cara

# 3. tokens (gated model + logging)
export HF_TOKEN=<your_hf_token>
export WANDB_API_KEY=<your_wandb_key>
echo "HF=${HF_TOKEN:0:8}... WB=${WANDB_API_KEY:0:8}..."   # both must show 8 chars

# 4. data — ensure these exist (sourced from LLM-Adapters / Hu et al. 2023 if missing):
#   ft-training_set/commonsense_15k.json                 (15,119 rows)
#   dataset/{boolq,piqa,social_i_qa,hellaswag,winogrande,ARC-Easy,ARC-Challenge,openbookqa}/test.json
```

> **Path note:** the experiment code lives under `PSOFT/4-Commonsense/` (observed working directory). Verify against the actual tree after checkout and `cd` there before running.

## 5. How to run

**Submission order: Job 2 (CaRA) first, then Job 3 (PSOFT)** — the queue is congested, so CaRA gets the earlier queue slot. Order does **not** affect validity; only the comparison pairing and the gate do.

```bash
cd PSOFT/4-Commonsense/script

# --- Job 2: CaRA fp32 (submit FIRST) ---
CARA_TRAIN=$(sbatch --parsable llama-3-8b-cara.sbatch)
echo "CaRA train: $CARA_TRAIN"
CARA_EVAL=$(sbatch --parsable --dependency=afterok:$CARA_TRAIN eval-cara.sbatch)
echo "CaRA eval:  $CARA_EVAL"

# --- Job 3: PSOFT fp32 retrain (submit AFTER) ---
PSOFT_TRAIN=$(sbatch --parsable llama-3-8b-psoft.sbatch)
echo "PSOFT train: $PSOFT_TRAIN"
PSOFT_EVAL=$(sbatch --parsable --dependency=afterok:$PSOFT_TRAIN eval-psoft.sbatch)
echo "PSOFT eval:  $PSOFT_EVAL"

squeue -u $USER
```

**Optional Job 1 (diagnostic, cheap):** re-evaluate the existing *bf16-trained* PSOFT checkpoint in fp32 to isolate whether the earlier gap was eval-precision vs training-precision. Informative only — **not** the comparison basis (its training is bf16, which is asymmetric vs fp32-trained CaRA).

## 6. Acceptance gate (judged on Job 3, PSOFT fp32)
- **PSOFT fp32 mean must land in [81.84, 83.24]** (target 82.54 ± 0.7).
- Per-task reference (Table 5, PSOFT r=424): BoolQ 72.17 · PIQA 86.51 · SIQA 75.79 · HS 91.28 · WG 75.61 · ARC-e 91.46 · ARC-c 81.48 · OBQA 86.00 · **Avg 82.54**.
- **Pass** → compare CaRA (Job 2) vs PSOFT (Job 3), both fp32 train+eval (symmetric).
- **Fail** → precision is no longer the suspect (we now match the paper). Debug the eval framework — note the paper does **not** specify decoding / `num_beams`, so verify those against the Hu 2023 / DoRA framework, not the paper — then data split and checkpoint selection.

## 7. What to record (instrumentation is wired into the trainer)
- `[PARAMS]` trainable count + %
- `[MEM]` peak GPU memory in GB (use `max_memory_allocated`, same metric for both methods)
- `[TIME]` wall-time, sec/step, total steps
- 8-task accuracy per method

## 8. Supporting docs
- `docs/QKVUD_verification_checklist.md` — full static code-correctness checks (module set, skew/orthogonality/norm, frozen base, noise train-only, checkpoint symmetry).
- `docs/fp32_migration_instructions.md` — precision rationale and the 3-job plan.

## 9. Known issues to reconcile before publication
- **CaRA side:** the implementation is **input-side** (`forward = base(x @ O)`, i.e. (XO)W) while the CaRA derivation describes **output-side** (XWO). Consistent across all runs (so the comparison is valid), but reconcile in the writeup. Output-side would also be more parameter-efficient on this module set (~12.58M vs 15.73M, since it avoids down_proj's 14336 input dimension).
- **Eval decoding:** `num_beams` and decoding strategy are not specified in the PSOFT paper; they follow the Hu 2023 / DoRA evaluation framework.
