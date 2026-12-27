@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "HF_HUB_DOWNLOAD_TIMEOUT=60"
set "HF_HUB_ETAG_TIMEOUT=30"
set "HF_HUB_DISABLE_XET=1"

if defined STUDIO_PY (
  set "PY=%STUDIO_PY%"
  goto run
)

set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Python sanal ortami olusturuluyor...
  py -3.11 -m venv ".venv"
  if errorlevel 1 (
    python -m venv ".venv"
    if errorlevel 1 (
      echo Hata: Python 3.10+ bulunamadi.
      pause
      exit /b 1
    )
  )
)

if not exist ".venv\.installed" (
  echo Gerekli paketler kuruluyor...
  "%PY%" -m pip install --upgrade pip
  where nvidia-smi >nul 2>nul
  if not errorlevel 1 (
    echo NVIDIA GPU algilandi, CUDA PyTorch kuruluyor...
    "%PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 (
      echo Hata: PyTorch kurulamadi.
      pause
      exit /b 1
    )
  )
  "%PY%" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Hata: Paketler kurulamadi.
    pause
    exit /b 1
  )
  type nul > ".venv\.installed"
)

:run
"%PY%" run.py
if errorlevel 1 (
  echo Hata: Sunucu baslatilamadi.
  pause
  exit /b 1
)
