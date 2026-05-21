#!/bin/bash
# setup_env.sh — CaRA × PSOFT 4-Commonsense 실험 환경을 새 머신에서 한 번에 세팅한다.
#
# 사전 조건:
#   - conda (또는 miniforge / micromamba) 설치되어 있음
#   - 이 저장소 디렉터리 전체가 새 머신의 어떤 경로에 복사되어 있음
#     기대 레이아웃: $REPO_ROOT/peft/ 와 $REPO_ROOT/PSOFT/ 가 sibling
#   - HF_TOKEN, WANDB_API_KEY 가 환경변수로 export 되어 있거나 ~/.bashrc 에 정의됨
#
# 사용:
#   bash setup_env.sh         # env 생성 + peft editable install
#   bash setup_env.sh --skip-env-create  # 이미 env 있을 때 deps 만 install
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="psoft"

SKIP_ENV_CREATE=0
for arg in "$@"; do
  case "$arg" in
    --skip-env-create) SKIP_ENV_CREATE=1 ;;
  esac
done

echo "=== CaRA × PSOFT 환경 setup ==="
echo "REPO_ROOT: $REPO_ROOT"
echo

# 1) conda 확인
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda 가 설치되어 있지 않습니다. miniforge 등을 먼저 설치하세요."
  exit 1
fi

# conda 함수 로드 (subshell 에서 activate 사용하기 위함)
CONDA_BASE="$(conda info --base)"
# shellcheck source=/dev/null
source "$CONDA_BASE/etc/profile.d/conda.sh"

# 2) 디렉터리 구조 검증
for d in "$REPO_ROOT/peft" "$REPO_ROOT/PSOFT" "$REPO_ROOT/PSOFT/4-Commonsense"; do
  if [ ! -d "$d" ]; then
    echo "ERROR: 필수 디렉터리가 없습니다: $d"
    exit 1
  fi
done
if [ ! -f "$REPO_ROOT/peft/setup.py" ]; then
  echo "ERROR: $REPO_ROOT/peft/setup.py 없음 (peft fork 가 손상되었거나 잘못된 위치)"
  exit 1
fi

# 3) conda env 생성 (이미 있으면 skip)
if [ "$SKIP_ENV_CREATE" = "0" ]; then
  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[1/3] conda env '$ENV_NAME' 이미 존재 — skip"
  else
    echo "[1/3] conda env '$ENV_NAME' 생성 중 (python 3.10)..."
    conda create -n "$ENV_NAME" python=3.10 -y
  fi
else
  echo "[1/3] --skip-env-create flag — env 생성 skip"
fi

# 4) 의존성 설치
conda activate "$ENV_NAME"
echo
echo "[2/3] pip dependencies 설치 (torch, transformers, ...)..."
pip install --upgrade pip
pip install \
  torch==2.9.1 \
  transformers==4.57.6 \
  accelerate==1.10.0 \
  datasets==4.0.0 \
  fire==0.7.1 \
  wandb==0.21.1 \
  bitsandbytes \
  sentencepiece \
  protobuf \
  huggingface_hub \
  safetensors

echo
echo "[3/3] 로컬 peft fork editable install..."
pip install -e "$REPO_ROOT/peft/"

# 5) 토큰 확인
echo
echo "=== 토큰 상태 ==="
if [ -n "${HF_TOKEN:-}" ]; then
  echo "  HF_TOKEN: 설정됨 (${HF_TOKEN:0:8}...)"
else
  echo "  HF_TOKEN: ✗ 미설정 — 'export HF_TOKEN=hf_xxx' 또는 ~/.bashrc 에 추가하세요"
fi
if [ -n "${WANDB_API_KEY:-}" ]; then
  echo "  WANDB_API_KEY: 설정됨 (${WANDB_API_KEY:0:8}...)"
else
  echo "  WANDB_API_KEY: ✗ 미설정 — 'export WANDB_API_KEY=xxx' 또는 ~/.bashrc 에 추가하세요"
fi

echo
echo "=== Setup 완료 ==="
echo "다음 단계:"
echo "  1) conda activate $ENV_NAME"
echo "  2) python $REPO_ROOT/compat_test.py        # 호환성 빠른 검사"
echo "  3) python $REPO_ROOT/compat_test.py --full # Llama-3.1-8B 로드 포함 전체 검사"
echo "  4) bash $REPO_ROOT/PSOFT/4-Commonsense/script/smoke-cara.sh  # smoke training"
