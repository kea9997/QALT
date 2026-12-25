@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
echo QALT Glimmer 1.5 30B ^| Windows NVFP4
echo Tested on one RTX 5090 Laptop GPU with 24 GB VRAM.
where py.exe >nul 2>nul || goto :python
py -3.13 -c "import sys; sys.exit(sys.maxsize < 2**32)" || goto :python
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free,driver_version --format=csv || goto :gpu
py -3.13 -c "import subprocess,sys; cap,mb=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=compute_cap,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(',');sys.exit(cap.strip()!='12.0' or int(mb)<23000)" || goto :gpu
if /i "%~1"=="--check" goto :done
if /i "%~1"=="--prepare" goto :prepare
if not "%~1"=="" goto :usage
echo.
echo This installs Python packages and downloads about 19.3 GB of model files.
echo Target: https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored
echo Draft:  https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
echo Review the model terms above. Allow 25 GB of free disk space.
choice /C YN /N /M "Install and verify both models? [Y/N] "
if not "%ERRORLEVEL%"=="1" goto :failed
:prepare
if not exist ".venv\Scripts\python.exe" (
  py -3.13 -m venv .venv || goto :failed
)
set "v=.venv\Scripts\python.exe"
"%v%" -c "import sys;sys.exit(sys.version_info[:2]!=(3,13) or sys.prefix==sys.base_prefix)" || goto :venv
"%v%" -m pip install --only-binary=:all: numpy==2.5.5 safetensors==0.8.0 transformers==5.27.1 tokenizers==0.23.3 jinja2==3.1.6 regex==2026.12.19 pillow==13.0.0 nvidia-cuda-nvrtc==13.2.78 nvidia-cublas==13.4.1.3 || goto :failed
"%v%" -X utf8 -c "from glimmer.sm120 import GPU; from glimmer.lt_fp4 import Lt; g=GPU(); g.lt=Lt(g); g.close()" || goto :failed
if /i "%~1"=="--prepare" goto :done
"%v%" -X utf8 -m glimmer.download_nvfp4 || goto :failed
echo Ready. Run qalt-glimmer.cmd to chat. Use /exit to close.
:done
popd
exit /b 0
:usage
echo Usage: qalt-glimmer-setup.cmd [--check or --prepare]
goto :failed
:gpu
echo Expected GPU 0 with CUDA capability 12.0 and 24 GB VRAM or more.
echo Check your NVIDIA driver and CUDA device order. See docs\G16.md.
goto :failed
:python
echo Install 64-bit Python 3.13 for Windows with the py launcher.
goto :failed
:venv
echo Existing .venv is incompatible. Use a fresh QALT folder.
:failed
if "%~1"=="" pause
popd
exit /b 1
