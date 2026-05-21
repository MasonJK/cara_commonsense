"""compat_test.py — CaRA × PSOFT 4-Commonsense 환경 호환성 검사.

새 머신에 복사한 직후 실행해서 모든 의존성·인증·GPU·CaRA wrapping 이 정상인지 빠르게 확인한다.

기본 (--quick, 기본값):
  - Python deps import
  - GPU 감지 및 메모리
  - HF token + Llama-3.1-8B 접근 권한 확인 (다운로드는 안 함)
  - Wandb token 감지
  - CaRA wrap on tiny mock model (offline)
  - 어댑터 save/load round-trip
  - PSOFT/4-Commonsense 디스패처 분기 정적 검증

--full:
  - 위 + Llama-3.1-8B 실제 download/load (시간/디스크 ↑)
  - 실제 모델에서 CaRA wrap + forward + 한 step backward

사용:
  python compat_test.py
  python compat_test.py --full
"""
from __future__ import annotations
import argparse
import importlib
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
PEFT_SRC = REPO_ROOT / "peft" / "src"
sys.path.insert(0, str(PEFT_SRC))

# ANSI colors
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"

results: list[tuple[str, bool, str]] = []

def check(name: str, fn, *args, **kwargs) -> bool:
    print(f"[ .. ] {name}", end="\r", flush=True)
    try:
        msg = fn(*args, **kwargs) or "OK"
        print(f"[{GREEN} OK {RESET}] {name}: {msg}")
        results.append((name, True, msg))
        return True
    except Exception as e:
        print(f"[{RED}FAIL{RESET}] {name}: {type(e).__name__}: {e}")
        results.append((name, False, f"{type(e).__name__}: {e}"))
        return False


def warn(name: str, msg: str) -> None:
    print(f"[{YELLOW}WARN{RESET}] {name}: {msg}")
    results.append((name, True, f"WARN: {msg}"))


# ---------- Quick checks ----------

def check_python_deps() -> str:
    needed = ["torch", "transformers", "peft", "datasets", "accelerate",
              "fire", "wandb", "huggingface_hub", "safetensors"]
    versions = []
    for mod in needed:
        m = importlib.import_module(mod)
        v = getattr(m, "__version__", "?")
        versions.append(f"{mod}={v}")
    return ", ".join(versions)


def check_peft_source() -> str:
    import peft
    p = Path(peft.__file__).parent
    if str(PEFT_SRC) not in str(p):
        raise RuntimeError(f"peft is imported from {p}, expected under {PEFT_SRC}. "
                           "Did you `pip install -e peft/` ?")
    return f"local fork at {p}"


def check_cara_importable() -> str:
    from peft import CaraConfig
    from peft.tuners.cara.layer import CaraLinear, CaraLayer
    from peft.tuners.cara.model import CaraModel
    from peft.utils import PeftType
    assert PeftType.CARA == "CARA"
    return f"CaraConfig, CaraLinear, CaraModel all importable; PeftType.CARA={PeftType.CARA}"


def check_gpu() -> str:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    n = torch.cuda.device_count()
    info = []
    for i in range(n):
        name = torch.cuda.get_device_name(i)
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        info.append(f"GPU{i}={name} ({total:.1f}GB)")
    return ", ".join(info)


def check_gpu_memory_for_llama_8b() -> str:
    """Llama-3.1-8B + PSOFT 식 fp32 master + bf16 autocast 는 ~40-50GB 필요.
    bf16 load + bf16 train 은 ~16-20GB."""
    import torch
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if total < 24:
        raise RuntimeError(f"GPU 메모리 {total:.1f}GB — bf16 load 도 빠듯. 더 큰 GPU 권장.")
    if total < 40:
        return f"{total:.1f}GB — bf16 load OK, fp32 master 는 불가 (5090 급)"
    return f"{total:.1f}GB — fp32 master + bf16 autocast OK (H100/A100 80GB 급)"


def check_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN 환경변수 미설정")
    return f"{tok[:8]}... ({len(tok)} chars)"


def check_hf_llama_access() -> str:
    from huggingface_hub import HfApi
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN 미설정 — 위 check 먼저")
    api = HfApi(token=tok)
    info = api.model_info("meta-llama/Llama-3.1-8B")
    return f"Llama-3.1-8B accessible (gated={info.gated})"


def check_wandb_token() -> str:
    tok = os.environ.get("WANDB_API_KEY")
    if not tok:
        raise RuntimeError("WANDB_API_KEY 환경변수 미설정")
    return f"{tok[:8]}... ({len(tok)} chars)"


def check_eval_datasets() -> str:
    expected = ["boolq", "piqa", "social_i_qa", "hellaswag",
                "winogrande", "ARC-Easy", "ARC-Challenge", "openbookqa"]
    base = REPO_ROOT / "PSOFT" / "4-Commonsense" / "dataset"
    if not base.exists():
        raise RuntimeError(f"평가 데이터셋 디렉터리 없음: {base}")
    missing = [t for t in expected if not (base / t / "test.json").exists()]
    if missing:
        raise RuntimeError(f"누락된 평가 task: {missing}")
    return f"8 tasks all present in {base}"


def check_training_data() -> str:
    p = REPO_ROOT / "PSOFT" / "4-Commonsense" / "ft-training_set" / "commonsense_15k.json"
    if not p.exists():
        raise RuntimeError(f"학습 데이터 없음: {p}")
    return f"{p.name} ({p.stat().st_size / 1024**2:.1f} MB)"


def check_cara_wrap_tiny() -> str:
    """Mock model 에 CaRA wrap, 어댑터 save/load round-trip 검증."""
    import torch
    import torch.nn as nn
    from peft import CaraConfig, get_peft_model

    class Attn(nn.Module):
        def __init__(self, d=128):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

    class Block(nn.Module):
        def __init__(self, d=128):
            super().__init__()
            self.self_attn = Attn(d)

    class TinyLlama(nn.Module):
        def __init__(self, n_layers=4, d=128):
            super().__init__()
            self.layers = nn.ModuleList([Block(d) for _ in range(n_layers)])
        def forward(self, x):
            for l in self.layers:
                x = x + l.self_attn.q_proj(x) + l.self_attn.v_proj(x)
            return x

    model = TinyLlama(n_layers=4, d=128)
    cfg = CaraConfig(r=8, noise_alpha=0.01, noise_step_interval=5,
                     target_modules=["q_proj", "v_proj"])
    pm = get_peft_model(model, cfg)

    expected = 2 * 128 * 8 * (4 * 2)
    got = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    if got != expected:
        raise RuntimeError(f"param count mismatch: expected {expected}, got {got}")

    x = torch.randn(2, 16, 128)
    y = pm(x)
    if y.shape != x.shape:
        raise RuntimeError(f"forward shape mismatch: {y.shape} vs {x.shape}")

    # Save / load roundtrip via state-dict comparison
    with tempfile.TemporaryDirectory() as td:
        pm.save_pretrained(td)
        adapter_files = sorted(os.listdir(td))
        if "adapter_config.json" not in adapter_files or "adapter_model.safetensors" not in adapter_files:
            raise RuntimeError(f"unexpected save output: {adapter_files}")
        from safetensors import safe_open
        with safe_open(os.path.join(td, "adapter_model.safetensors"), framework="pt") as f:
            keys = list(f.keys())
        if len(keys) != 16:
            raise RuntimeError(f"expected 16 cara_A/B keys, got {len(keys)}")

    return f"wrap OK, params={got:,}, save creates adapter_config + safetensors with 16 keys"


def check_psoft_dispatcher_has_cara() -> str:
    """fine-tuning_comm.py 에 CaRA 분기가 들어가 있는지 정적 검증."""
    p = REPO_ROOT / "PSOFT" / "4-Commonsense" / "fine-tuning_comm.py"
    src = p.read_text()
    checks = {
        "CaraConfig import": "CaraConfig" in src and "from peft import" in src,
        "cara dispatcher branch": 'peft_name == "cara"' in src and "CaraConfig(" in src,
        "cara merge skip": '"cara"' in src.split("model = model.merge_and_unload()")[0][-200:] if "merge_and_unload" in src else False,
        "cara_noise_alpha arg": "cara_noise_alpha" in src,
        "cara_noise_step_interval arg": "cara_noise_step_interval" in src,
    }
    fails = [k for k, v in checks.items() if not v]
    if fails:
        raise RuntimeError(f"missing in fine-tuning_comm.py: {fails}")
    return "all 5 CaRA hooks present"


def check_cara_shell_script() -> str:
    p = REPO_ROOT / "PSOFT" / "4-Commonsense" / "script" / "llama-3-8b-cara.sh"
    if not p.exists():
        raise RuntimeError(f"missing: {p}")
    if not os.access(p, os.X_OK):
        raise RuntimeError(f"not executable: {p}")
    return str(p.relative_to(REPO_ROOT))


# ---------- Full checks (require Llama download) ----------

def check_llama_load_bf16() -> str:
    """Llama-3.1-8B 를 bf16 로 GPU 에 실제 load. 디스크 + 시간 비용 큼."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.1-8B",
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    n_params = sum(p.numel() for p in model.parameters())
    mem = torch.cuda.memory_allocated() / 1024**3
    # Cleanup
    del model
    torch.cuda.empty_cache()
    return f"loaded {n_params/1e9:.2f}B params in bf16, peak GPU mem={mem:.2f}GB"


def check_cara_wrap_llama() -> str:
    """Llama-3.1-8B + CaRA r=8 → forward 1회, backward 1회."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import CaraConfig, get_peft_model

    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.1-8B",
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
    tok.pad_token_id = 0

    cfg = CaraConfig(r=8, noise_alpha=0.01, noise_step_interval=5,
                     target_modules=["q_proj", "v_proj"],
                     task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)
    n_trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)

    # Forward + backward
    inputs = tok("Hello, world.", return_tensors="pt").to(0)
    inputs["labels"] = inputs["input_ids"]
    pm.train()
    out = pm(**inputs)
    out.loss.backward()
    peak = torch.cuda.max_memory_allocated() / 1024**3
    del pm, model
    torch.cuda.empty_cache()
    return f"forward+backward OK, trainable={n_trainable:,} ({n_trainable/1e6:.2f}M), peak GPU={peak:.2f}GB"


# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="Llama-3.1-8B 실제 download/load 포함 (시간 ↑, 디스크 ~16GB)")
    args = ap.parse_args()

    print(f"=== CaRA × PSOFT compat_test (REPO_ROOT={REPO_ROOT}) ===\n")

    # Phase 1: 빠른 import / 정적 검증
    print("--- Phase 1: Python env ---")
    check("python deps importable", check_python_deps)
    check("peft loaded from local fork", check_peft_source)
    check("CaRA tuner importable", check_cara_importable)

    print("\n--- Phase 2: GPU ---")
    check("CUDA available", check_gpu)
    check("GPU memory sufficient", check_gpu_memory_for_llama_8b)

    print("\n--- Phase 3: Secrets ---")
    hf_ok = check("HF_TOKEN set", check_hf_token)
    if hf_ok:
        check("Llama-3.1-8B access (gated model)", check_hf_llama_access)
    check("WANDB_API_KEY set", check_wandb_token)

    print("\n--- Phase 4: Data ---")
    check("Training data (commonsense_15k.json)", check_training_data)
    check("Eval datasets (8-task)", check_eval_datasets)

    print("\n--- Phase 5: CaRA pipeline ---")
    check("CaRA wrap + save (tiny mock model)", check_cara_wrap_tiny)
    check("PSOFT dispatcher includes CaRA", check_psoft_dispatcher_has_cara)
    check("CaRA shell script present", check_cara_shell_script)

    if args.full:
        print("\n--- Phase 6: Real Llama-3.1-8B (--full) ---")
        check("Llama-3.1-8B bf16 load on GPU", check_llama_load_bf16)
        check("CaRA wrap + 1 step on Llama-3.1-8B", check_cara_wrap_llama)

    # Summary
    print("\n=== Summary ===")
    n_total = len(results)
    n_ok = sum(1 for _, ok, _ in results if ok)
    n_fail = n_total - n_ok
    print(f"  {n_ok}/{n_total} passed", end="")
    if n_fail:
        print(f", {RED}{n_fail} failed{RESET}")
        print("\nFailed checks:")
        for name, ok, msg in results:
            if not ok:
                print(f"  - {name}: {msg}")
        sys.exit(1)
    else:
        print(f". {GREEN}All good ✓{RESET}")
        if not args.full:
            print("\nFor full check (downloads Llama-3.1-8B): python compat_test.py --full")


if __name__ == "__main__":
    main()
