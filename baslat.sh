#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1

if [ -n "${STUDIO_PY:-}" ]; then
  PY="$STUDIO_PY"
else
  PY=".venv/bin/python"
  if [ ! -x "$PY" ]; then
    echo "Python sanal ortamı oluşturuluyor..."
    if command -v python3 >/dev/null 2>&1; then
      python3 -m venv .venv
    else
      python -m venv .venv
    fi
  fi

  if [ ! -f ".venv/.installed" ]; then
    echo "Gerekli paketler kuruluyor..."
    "$PY" -m pip install --upgrade pip
    if command -v nvidia-smi >/dev/null 2>&1; then
      echo "NVIDIA GPU algılandı, CUDA PyTorch kuruluyor..."
      "$PY" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    elif [ "$(uname -s)" = "Darwin" ]; then
      "$PY" -m pip install torch torchaudio
    fi
    "$PY" -m pip install -r requirements.txt
    touch ".venv/.installed"
  fi
fi

exec "$PY" run.py
