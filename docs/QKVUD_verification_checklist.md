# Verification & Migration Checklist — PSOFT vs CaRA
**Target:** LLaMA-3.1-8B · `commonsense_15k` · switch `q_proj,v_proj` → **`q_proj,k_proj,v_proj,up_proj,down_proj`**
**Goal:** Reproduce PSOFT Table 5 (avg ≈ 82.54) on Q,K,V,U,D, then run CaRA r=8 on the same module set for an apples-to-apples 424-vs-8 comparison. Capture **trainable params**, **peak GPU memory (GB)**, and **training wall-time** for both.

> **Hard rule for the agent:** Do the static verification (Phase 1–4) *before* launching full runs. Do **not** trust the CaRA comparison until PSOFT clears the acceptance gate in Phase 6. If any check fails, stop and report — do not "fix" by silently changing hyperparameters.

---

## Phase 0 — Scope & files

- [ ] Confirm the two entry scripts exist: `script/llama-3-8b-psoft.sh`, `script/llama-3-8b-cara.sh`.
- [ ] Confirm trainer `fine-tuning_comm.py` and evaluator `commonsense_evaluate.py` exist.
- [ ] Confirm training data path `ft-training_set/commonsense_15k.json` resolves and has ~15k rows: `python -c "import json;print(len(json.load(open('ft-training_set/commonsense_15k.json'))))"`.
- [ ] Record current git commit hash and a `git status --short` (so results are traceable). No uncommitted logic changes beyond what's in this checklist.

---

## Phase 1 — Switch target modules to Q,K,V,U,D

LLaMA-3.1-8B module → paper-letter mapping: **Q**=`q_proj`, **K**=`k_proj`, **V**=`v_proj`, **U**=`up_proj`, **D**=`down_proj`. (Explicitly **exclude** `o_proj` and `gate_proj` — Table 5 does not use them.)

- [ ] In **both** `.sh` scripts, set the target-modules argument to exactly: `q_proj k_proj v_proj up_proj down_proj` (or the comma form the parser expects). The set must be **identical** for PSOFT and CaRA.
- [ ] Grep to confirm no leftover `q_proj,v_proj`-only string anywhere: `grep -rn "q_proj" script/ *.py | grep -v "k_proj"` should return nothing meaningful.
- [ ] Confirm the module list is read from the script and not hard-coded/overridden in `fine-tuning_comm.py`. Print the resolved list at runtime: it must show all 5 names.
- [ ] After model construction, **count adapted modules** and assert `== 160` (5 modules × 32 layers) for both methods. Print the actual adapted module names (first 10 + count).

---

## Phase 2 — Static correctness of the two methods

### 2A. Base frozen, only adapters train (both methods)
- [ ] Assert base model weights have `requires_grad=False`; only adapter tensors are trainable.
- [ ] Print trainable tensor name patterns — they should belong only to the inserted adapters.

### 2B. CaRA math (the higher-risk method on Q,K,V,U,D)
CaRA's derivation assumes a **square** attention `W`. `up_proj` (4096→14336) and `down_proj` (14336→4096) are **non-square**, so this is where a module extension most often silently breaks.

- [ ] **Dimension match:** For every adapted layer, the rotation `O` must be square and equal the dimension of the activation it multiplies. Determine which side CaRA rotates (input dim vs output dim) and assert shapes line up for *all five* layer types — especially the non-square `up_proj`/`down_proj`. No layer may be skipped, padded, or silently truncated.
  - Note: your Q,V run gave 4.19M = `2·4096·8·64`, which implies CaRA rotates the **4096-wide side** for both q and v. Confirm the same convention is applied consistently to the MLP layers, and that the resulting `O` dim is correct for each.
- [ ] **Skew-symmetry:** for a sampled module, build `S = AB^T − BA^T` and assert `‖S + S^T‖_F < 1e-5`.
- [ ] **Orthogonality of the Cayley/Woodbury output:** reconstruct `O = I − 2U(I_{2r} + V^T U)^{-1} V^T` for one module of each layer type and assert `‖O^T O − I‖_F` is small (set tolerance for the working precision; see 2D).
- [ ] **Norm preservation:** push a random `h` through `O` and assert `| ‖hO‖ − ‖h‖ | / ‖h‖ < 1e-3`. This is CaRA's core invariant; if it fails, the rotation is wrong.
- [ ] **Woodbury identity sanity:** for a small synthetic case, compare `O` from the Woodbury form against the direct `(I−S)(I+S)^{-1}`; they must match to tolerance. Confirms the `O(dr²)` path is correct, not just cheap.

### 2C. PSOFT math
- [ ] **SVD init:** confirm `ab_svd_init=psoft_init`, `psoft_svd=lowrank` actually run and the principal subspace basis is constructed from the pretrained weight (not random). Confirm A/B principal weights are **frozen** (only the rotation + tunable vectors `α,β` train — that's what makes params dimension-independent).
- [ ] **Cayley-Neumann:** confirm `use_cayley_neumann=T`, `num_cayley_neumann_terms=5`. Verify the truncated Neumann series approximates `(I+Q)^{-1}` (compare against a direct solve on a small case).
- [ ] **Orthogonality:** assert the resulting rotation `R` satisfies `‖R^T R − I‖_F` small under the chosen `K=5`.

### 2D. Precision parity (decide once, apply to both)
The paper ran **FP32**; your runs are **bf16**. For a fair head-to-head, PSOFT and CaRA must use the **same** precision.
- [ ] Confirm both methods use identical precision settings (dtype, autocast scope, any FP32 fallback).
- [ ] Because CaRA's Woodbury **inverse** `(I+V^T U)^{-1}` is more bf16-sensitive than PSOFT's Neumann-truncated inverse, run the matrix solve/inverse in **FP32** even if the rest is bf16 — and apply the equivalent care to PSOFT's solve. Document the exact policy used.
- [ ] Note in the report that this deviates from the paper's FP32 — relevant for exact repro, neutral for the CaRA-vs-PSOFT comparison as long as both match.

### 2E. Stochastic Lie perturbation is **train-only** (CaRA)
- [ ] Confirm noise (`noise_alpha=0.01`, `noise_step_interval=5`) is applied **only** in training and is fully disabled under `model.eval()` / at inference. A single code path that leaves noise on at eval would tank downstream accuracy while barely moving eval-loss — exactly the loss-vs-accuracy gap pattern seen previously.
- [ ] Confirm noise injection follows the norm-preserving form `h(I+αS_rand)` (multiplicative rotation), not additive `h+αR`.

---

## Phase 3 — Config / hyperparameter parity (Table 14)

For LLaMA-3.1-8B on `commonsense_15k`, confirm in **both** scripts:

- [ ] Optimizer: AdamW (torch)
- [ ] LR schedule: linear, **warmup steps = 100**
- [ ] Max seq length: 512
- [ ] Batch size: 64 (micro 2 × grad_accum 32)
- [ ] Epochs: 3  → expect **~235 steps/epoch, ~705 total** (data-dependent, identical for both methods regardless of module set)
- [ ] Learning rate: **1e-4** (Table 14 value for r=424; you already used 1e-4)
- [ ] peft_dropout: 0.0
- [ ] Seed: 42; same train/val split (val size 120) for both
- [ ] eval/save step: 80; save_total_limit: 3
- [ ] Method args unchanged from repo originals: CaRA `rank=8, noise_alpha=0.01, noise_step_interval=5`; PSOFT `rank=424, orth=T, mag_a=T, mag_b=T, use_cayley_neumann=T, num_cayley_neumann_terms=5, ab_svd_init=psoft_init, psoft_svd=lowrank`
- [ ] **Checkpoint-selection symmetry:** make both methods pick the **best-eval** checkpoint. (Previously PSOFT used `load_best_model_at_end=True`; CaRA used `False` + manual pick. Align them — either both `load_best=True`, or both manual-best with the same rule.)

---

## Phase 4 — Instrumentation (params, memory, time)

Add this around `trainer.train()` in `fine-tuning_comm.py` (both methods, identical code, identical measurement method):

```python
import torch, time

# --- param count (after model+adapters built, before train) ---
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"[PARAMS] trainable={trainable:,}  total={total:,}  pct={100*trainable/total:.4f}%")

# --- reset peak memory tracker ---
torch.cuda.reset_peak_memory_stats()

# --- timed training ---
t0 = time.perf_counter()
trainer.train()
train_sec = time.perf_counter() - t0

# --- peak memory (use the SAME metric for both methods) ---
peak_alloc_gb    = torch.cuda.max_memory_allocated() / 1024**3
peak_reserved_gb = torch.cuda.max_memory_reserved()  / 1024**3
n_steps = trainer.state.global_step
print(f"[TIME] train_wall_sec={train_sec:.1f}  min={train_sec/60:.2f}  sec_per_step={train_sec/max(n_steps,1):.3f}")
print(f"[MEM]  peak_alloc_GB={peak_alloc_gb:.2f}  peak_reserved_GB={peak_reserved_gb:.2f}")
```

- [ ] **Params:** report trainable count + % for each.
  - PSOFT r=424 Q,K,V,U,D → **expect ≈ 14.48M** (`(424·423/2 + 2·424) × 160 = 90,524 × 160`). Matches Table 5's 14.5M → confirms PSOFT is dimension-independent.
  - CaRA r=8 Q,K,V,U,D → **expect ≈ 12.6M (output-side) or ≈ 15.7M (input-side)** depending on which dim `O` acts on. Report the **actual** number; it will likely **equal or exceed** PSOFT's 14.5M (CaRA scales with the 14336-wide MLP layers). Flag this in the report — CaRA no longer has the param-efficiency edge it had on Q,V.
- [ ] **Memory:** report peak for **both** methods this time (last run had no PSOFT memory measurement). Use the **identical** metric (prefer `max_memory_allocated`) on the **same** GPU/partition. Reset stats before train. Note if anything else shares the GPU.
- [ ] **Time:** report total wall-time, `sec_per_step`, and total steps. Same hardware (`amd_a100nv_8`, A100 80GB) and same 705 steps → clean basis for the later LoRA-vs-CaRA timing comparison. Also log per-step timing if cheap (needed for that comparison).

---

## Phase 5 — Eval-path correctness (the previous yellow flag)

Last run showed a **small eval-loss gap but a large downstream-accuracy gap** (esp. HellaSwag −0.15). Before trusting accuracy, confirm the CaRA eval path is sound:

- [ ] Noise is **off** during the accuracy eval job (see 2E).
- [ ] The CaRA adapter-detection branch in `commonsense_evaluate.py` applies the **multiplicative** rotation `H_rot = HO` correctly — not as an additive LoRA-style delta, and not skipping the `−2U(I+V^T U)^{-1}V^T` term. Verify on one prompt that the adapted forward matches the trainer's forward for the same weights.
- [ ] PSOFT eval still uses the merged path; CaRA uses the adapter path — confirm both load the **best-eval** checkpoint and that merged vs adapter produce identical logits for PSOFT on a sanity prompt (merge correctness).
- [ ] Eight task datasets resolve and are the standard splits: BoolQ, PIQA, SIQA, HellaSwag, Winogrande, ARC-easy, ARC-challenge, OpenBookQA.

---

## Phase 6 — Run order & **acceptance gate**

1. [ ] Run **PSOFT** Q,K,V,U,D r=424 first.
2. [ ] **GATE:** PSOFT average over the 8 tasks must land **≈ 82.54** (treat **within ±0.7** as a pass, allowing for bf16-vs-FP32 and val-split differences). Per-task reference (Table 5): BoolQ 72.17 · PIQA 86.51 · SIQA 75.79 · HS 91.28 · WG 75.61 · ARC-e 91.46 · ARC-c 81.48 · OBQA 86.00.
   - If **pass** → repro confirmed; proceed.
   - If **fail** → **stop.** Do not run/trust CaRA yet. Report the per-task table and the most likely cause (module set, precision, checkpoint selection, eval path). Fix PSOFT repro first.
3. [ ] Run **CaRA** Q,K,V,U,D r=8 with the identical config/precision/checkpoint rule.
4. [ ] Produce the comparison table (below).

---

## Phase 7 — Reporting template

Fill and return this:

```
Config parity: target_modules = q,k,v,up,down (both) | LR 1e-4 | bs 64 | 3 ep | seq 512 | seed 42 | precision: <bf16/fp32 policy>
Checkpoint rule: <both best-eval>     Inverse precision: <fp32 solve? both>

                 PSOFT r=424      CaRA r=8       Δ (CaRA−PSOFT)
Trainable params  14.48M (?)       ____M          ____
% of model        0.18% (?)        ____%          ____
Peak mem (GB)     ____             ____           ____   [metric: max_memory_allocated]
Train wall-time   ____             ____           ____
sec/step          ____             ____           ____
Total steps       705              705

Accuracy:
  BoolQ   ____  ____   ____
  PIQA    ____  ____   ____
  SIQA    ____  ____   ____
  HellaSw ____  ____   ____
  Winogr  ____  ____   ____
  ARC-e   ____  ____   ____
  ARC-c   ____  ____   ____
  OBQA    ____  ____   ____
  ----    ----  ----   ----
  Mean    ____  ____   ____   <-- PSOFT mean must be ≈82.54 (±0.7) or the gate failed

Acceptance gate (PSOFT≈82.54): PASS / FAIL
Flags raised: <non-square handling, noise-at-eval, param flip, etc.>
```

- [ ] Include the raw stdout lines `[PARAMS] / [MEM] / [TIME]` for both runs.
- [ ] List any check in Phases 1–5 that failed or was ambiguous, with the file/line.
