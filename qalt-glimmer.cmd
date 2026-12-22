@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_VERBOSITY=error"
if not exist ".venv\Scripts\python.exe" (
  echo Please see docs\G16.md for the Windows NVFP4 setup.
  popd
  exit /b 1
)
if "%~1"=="" (
  ".venv\Scripts\python.exe" -X utf8 -m glimmer.nvfp4 --assistant --ctx 262144 --chat --limit 1024
) else (
  ".venv\Scripts\python.exe" -X utf8 -m glimmer.nvfp4 --assistant --ctx 262144 %*
)
set "rc=%ERRORLEVEL%"
popd
exit /b %rc%
