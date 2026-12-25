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
set "QALT_VENV=%CD%\.venv"
set "QALT_HOST=.venv\Scripts\python.exe"
if exist "bin\QALT.exe" set "QALT_HOST=bin\QALT.exe"
if "%~1"=="" (
  "%QALT_HOST%" -X utf8 -m glimmer.nvfp4 --assistant --ctx 262144 --chat
) else (
  "%QALT_HOST%" -X utf8 -m glimmer.nvfp4 --assistant --ctx 262144 %*
)
set "rc=%ERRORLEVEL%"
popd
exit /b %rc%
