#!/bin/bash
# setup_env.sh — CaRA × PSOFT 4-Commonsense 실험 환경을 새 머신에서 한 번에 세팅한다.
#
# 사전 조건:
#   - conda (또는 miniforge / micromamba) 가 설치되어 있음
#     * 일반 머신: PATH 에 conda 가 있거나, 알려진 위치(~/miniforge3, ~/miniconda3, ...)에 설치
#     * HPC (모듈 시스템): CONDA_BASE 환경변수로 base 위치를 명시 가능
#   - 이 저장소 디렉터리 전체가 새 머신의 어떤 경로에 복사되어 있음
#     기대 레이아웃: $REPO_ROOT/peft/ 와 $REPO_ROOT/PSOFT/ 가 sibling
#   - HF_TOKEN, WANDB_API_KEY 가 환경변수로 export 되어 있거나 ~/.bashrc 에 정의됨
#
# 사용 (login shell 에서 함수로 정의된 bash 가 인자를 무시할 수 있으므로 /bin/bash 로 호출):
#   /bin/bash setup_env.sh                    # env 생성 + peft editable install
#   /bin/bash setup_env.sh --skip-env-create  # 이미 env 있을 때 deps 만 install
#
# env 는 'psoft' 라는 named env 로 만들어진다.
# 활성화: source $(conda info --base)/etc/profile.d/conda.sh && conda activate psoft
#
# named env 는 ~/.condarc 의 envs_dirs 위치에 저장된다. base conda 가 시스템 영역
# (/apps/...)에 있을 때는 사용자 쓰기 가능한 envs_dirs 를 설정해야 한다.
# 이 스크립트는 ~/.condarc 가 없으면 자동으로 ENVS_PARENT 를 envs_dirs 로 등록한다.
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="psoft"
# named env 가 저장될 부모 디렉터리 (~/.condarc 자동 생성 시 사용)
ENVS_PARENT="${CONDA_ENVS_PARENT:-/scratch/$USER/conda_envs}"

SKIP_ENV_CREATE=0
for arg in "$@"; do
  case "$arg" in
    --skip-env-create) SKIP_ENV_CREATE=1 ;;
  esac
done

echo "=== CaRA × PSOFT 환경 setup ==="
echo "REPO_ROOT:    $REPO_ROOT"
echo "ENV_NAME:     $ENV_NAME"
echo "ENVS_PARENT:  $ENVS_PARENT  (named env 가 들어갈 부모 디렉터리)"
echo

# 1) conda base 탐지
#    우선순위: $CONDA_BASE env var → PATH 의 conda → 알려진 위치들
detect_conda_base() {
  if [ -n "${CONDA_BASE:-}" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    echo "$CONDA_BASE"
    return 0
  fi
  if command -v conda >/dev/null 2>&1; then
    conda info --base
    return 0
  fi
  for c in \
    "$HOME/miniforge3" \
    "$HOME/miniconda3" \
    "$HOME/anaconda3" \
    "/opt/conda" \
    "/apps/applications/Miniconda/25.11.1"; do
    if [ -f "$c/etc/profile.d/conda.sh" ]; then
      echo "$c"
      return 0
    fi
  done
  return 1
}

if ! CONDA_BASE="$(detect_conda_base)"; then
  echo "ERROR: conda base 를 찾을 수 없습니다."
  echo "       miniforge/miniconda 를 설치하거나, CONDA_BASE 환경변수로 위치를 지정하세요."
  echo "       예: export CONDA_BASE=/apps/applications/Miniconda/25.11.1"
  exit 1
fi
echo "CONDA_BASE: $CONDA_BASE"

# conda 함수 로드 (이 subshell 에서 conda activate 사용하기 위함)
# shellcheck source=/dev/null
source "$CONDA_BASE/etc/profile.d/conda.sh"

# 2) ~/.condarc 에 envs_dirs 설정 (base conda 가 시스템 영역일 때 필수)
mkdir -p "$ENVS_PARENT"
if [ ! -f "$HOME/.condarc" ]; then
  echo "[note] ~/.condarc 가 없어 자동 생성합니다 (envs_dirs → $ENVS_PARENT)"
  cat > "$HOME/.condarc" <<EOF
envs_dirs:
  - $ENVS_PARENT

env_prompt: '({name})'
EOF
elif ! grep -q "$ENVS_PARENT" "$HOME/.condarc"; then
  echo "[warn] ~/.condarc 에 '$ENVS_PARENT' 가 envs_dirs 로 등록되어 있지 않습니다."
  echo "       conda activate $ENV_NAME 가 동작하지 않을 수 있으므로 ~/.condarc 를 확인하세요."
fi

# 3) 디렉터리 구조 검증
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

# 4) conda env 생성 (named env, ENVS_PARENT 아래)
ENV_PREFIX="$ENVS_PARENT/$ENV_NAME"
if [ "$SKIP_ENV_CREATE" = "0" ]; then
  if [ -d "$ENV_PREFIX" ] && [ -x "$ENV_PREFIX/bin/python" ]; then
    echo "[1/3] env '$ENV_NAME' ($ENV_PREFIX) 이미 존재 — skip"
  else
    echo "[1/3] conda env '$ENV_NAME' 생성 중 (python 3.10) → $ENV_PREFIX ..."
    conda create -n "$ENV_NAME" python=3.10 -y
  fi
else
  echo "[1/3] --skip-env-create flag — env 생성 skip"
fi

# 5) 의존성 설치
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
echo "다음 단계 (login shell 에서):"
echo "  1) source $CONDA_BASE/etc/profile.d/conda.sh"
echo "     conda activate $ENV_NAME"
echo "  2) python $REPO_ROOT/compat_test.py        # 호환성 빠른 검사"
echo "  3) python $REPO_ROOT/compat_test.py --full # Llama-3.1-8B 로드 포함 전체 검사"
echo "  4) /bin/bash $REPO_ROOT/PSOFT/4-Commonsense/script/smoke-cara.sh  # smoke training"
