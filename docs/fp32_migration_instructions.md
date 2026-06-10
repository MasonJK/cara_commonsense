# FP32 Migration — PSOFT & CaRA (LLaMA-3.1-8B · commonsense_15k)

**Why:** PSOFT Q,K,V,U,D r=424 missed the gate (81.14 vs target 82.54 ±0.7). The paper states explicitly (p.7): *"All experiments are performed on a single GPU with FP32 ... an NVIDIA H100-SXM (80 GB) for decoder-only models."* Our run used **bf16 training + fp16 eval** — both deviate. This migrates everything to **FP32** to match the paper's protocol.

> **Read first — symmetry rule.** The final CaRA-vs-PSOFT comparison must use the **same precision on both methods, for both train and eval.** Re-evaluating the *bf16-trained* PSOFT in fp32 while training CaRA in fp32 is **not** a valid comparison (asymmetric training precision). The diagnostic re-eval (Job 1) is for learning only; the comparison basis is Job 2 vs **Job 3** (both fp32 train+eval). Do not compare fp32-trained CaRA against bf16-trained PSOFT.

All Phase 1–5 checks from the prior checklist (module set, skew/orthogonality/norm, frozen base, noise train-only, best-eval symmetry, etc.) **still hold** — this doc only changes precision and re-runs instrumentation.

---

## Code changes (apply to both methods)

### Training → FP32 (`fine-tuning_comm.py`)
- [ ] `TrainingArguments`: set `bf16=False` **and** `fp16=False` (→ defaults to fp32). Grep to confirm no leftover `bf16=True`.
- [ ] Base model load: `torch_dtype=torch.float32` (was `bfloat16`). Confirm the adapter/PEFT wrap inherits fp32.
- [ ] CaRA Woodbury inverse (`layer.py:79`) was already fp32 — now the whole model is fp32, so confirm it does **not** double-cast or silently downcast back. One consistent fp32 path.

### Eval → FP32 (`commonsense_evaluate.py`)
- [ ] Line ~217: `torch_dtype=torch.float16` → `torch.float32`. This is the line that caused the fp16 downcast.
- [ ] Confirm the model is loaded fp32 for **all 8 tasks** (no per-task override).

### tf32 note (read, don't over-engineer)
- [ ] Leave PyTorch's tf32 settings at **framework default** (do not force-disable). The paper's "FP32" almost certainly means standard fp32 storage with default matmul behavior; forcing `allow_tf32=False` would diverge from their likely setup and only slow things down. Just ensure bf16/fp16 are off. If you want a bit-faithfulness ablation later, that's separate.

---

## Jobs

### Job 1 — PSOFT fp32 RE-EVAL (diagnostic, cheap, no retrain)
- [ ] Point `commonsense_evaluate.py` (now fp32) at the **existing** bf16-trained PSOFT checkpoint. Eval only (~1 h), no training.
- [ ] Purpose: isolate whether the gap was **eval precision alone**.
  - If fp32-eval of the bf16 checkpoint lands in **[81.84, 83.24]** → bf16 *training* was adequate for PSOFT; the fp16 eval was the culprit.
  - If still short → bf16 *training* itself lost accuracy → Job 3 (fp32 retrain) is mandatory, not just recommended.
- [ ] This run is **not** the comparison basis (its training is bf16). It is information only.

### Job 2 — CaRA fp32 TRAIN + fp32 EVAL
- [ ] Full fp32 training (Q,K,V,U,D, r=8, all other config identical to the prior checklist) → chained fp32 eval.
- [ ] Re-emit `[PARAMS] / [MEM] / [TIME]` (see instrumentation note).

### Job 3 — PSOFT fp32 RETRAIN + fp32 EVAL  ← comparison basis for PSOFT
- [ ] Full fp32 retrain (Q,K,V,U,D, r=424, LR 1e-4, all else identical) → chained fp32 eval.
- [ ] This is the PSOFT number the gate is judged on and that CaRA (Job 2) is compared against — both now fp32 train+eval, symmetric and paper-faithful.

**Scheduling (submit sequentially: Job 2 → Job 3):** the queue is congested, so submit **Job 2 (CaRA fp32) first**, then submit **Job 3 (PSOFT fp32 retrain)** right after it. Submission order has **no effect on validity** — which job runs first is irrelevant to the science; only the comparison *pairing* (Job 2 vs Job 3, both fp32 train+eval) and the *gate* matter. Submitting CaRA first simply gives your own method the earlier queue position so its result lands soonest. Run Job 1 opportunistically (short eval — may slip through faster than a training slot). **Caution:** even if CaRA (Job 2) finishes before PSOFT (Job 3), do **not** interpret the CaRA result on its own — the comparison conclusion waits until Job 3 PSOFT clears the acceptance band [81.84, 83.24].

---

## FP32 practical watch-items
- [ ] **Memory:** fp32 is heavier than bf16 (our bf16 run was 55.48 GB alloc). Paper reports 58.4 GB for PSOFT r=424 in fp32 on an 80 GB card, so it should fit on the A100 80 GB — but monitor. If OOM: enable gradient checkpointing and/or drop micro-batch to 1 while keeping **effective batch = 64** via grad-accum (micro 1 × accum 64). Do **not** change effective batch size.
- [ ] **Wall-time:** fp32 ≈ 2–3× slower than bf16 (bf16 QKVUD PSOFT was ~1h48m → expect ~3.5–5 h). Fine, just record it.
- [ ] **Steps unchanged:** still ~235/epoch × 3 = 705 (data/batch-determined, precision-independent). Confirm.

---

## Re-run instrumentation (both Job 2 & Job 3)
Same snippet as before. Note that params are precision-independent but **memory and time will change** — re-record both:
- [ ] PSOFT fp32 → trainable still ≈ **14.48M** (params don't change with dtype); record new peak mem + wall-time.
- [ ] CaRA fp32 → trainable still ≈ **15.73M** (input-side); record new peak mem + wall-time.
- [ ] Use the **same** memory metric (`max_memory_allocated`) for both.

---

## Acceptance gate (unchanged)
- [ ] **Job 3 (PSOFT fp32) mean must land in [81.84, 83.24].**
  - Pass → comparison is valid; report Job 2 (CaRA fp32) vs Job 3 (PSOFT fp32).
  - Fail → stop and report per-task table + Job 1 result; the cause is no longer precision (we've now matched the paper) → re-examine eval framework (decoding/`num_beams` — note the paper does **not** specify these, so verify against the Hu 2023 / DoRA framework, not the paper), data split, or checkpoint selection.

Per-task reference (Table 5, PSOFT r=424): BoolQ 72.17 · PIQA 86.51 · SIQA 75.79 · HS 91.28 · WG 75.61 · ARC-e 91.46 · ARC-c 81.48 · OBQA 86.00 · **Avg 82.54**.

---

## Report template

```
Precision policy: train fp32 / eval fp32 (both methods)   [paper: FP32 end-to-end]

Job 1 (PSOFT bf16-train + fp32-eval, DIAGNOSTIC ONLY): mean = ____   (in band? Y/N)
   → tells us: bf16 training was [adequate / lossy] for PSOFT

                          PSOFT r=424 (Job 3)   CaRA r=8 (Job 2)   Δ (CaRA−PSOFT)
Trainable params           14.48M               15.73M             ____
Peak mem (GB, fp32)        ____                 ____               ____
Train wall-time (fp32)     ____                 ____               ____
sec/step                   ____                 ____               ____

Accuracy (fp32 train+eval):
  BoolQ / PIQA / SIQA / HS / WG / ARC-e / ARC-c / OBQA / Mean
  PSOFT: __ __ __ __ __ __ __ __ | __
  CaRA : __ __ __ __ __ __ __ __ | __
  Δ    : __ __ __ __ __ __ __ __ | __

Gate (PSOFT fp32 mean ∈ [81.84, 83.24]): PASS / FAIL
```

- [ ] Include raw `[PARAMS]/[MEM]/[TIME]` lines for Job 2 and Job 3.
- [ ] State explicitly that the comparison pair is **both fp32 train+eval** (symmetric).
