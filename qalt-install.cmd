@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
if /I "%~1"=="--check" (
  call qalt-glimmer-setup.cmd --check
  if errorlevel 1 goto :failed
  popd
  exit /b 0
)
if not exist ".venv\Scripts\python.exe" (
  call qalt-glimmer-setup.cmd --prepare
  if errorlevel 1 goto :failed
)
if /I "%~1"=="--rollback" (
  ".venv\Scripts\python.exe" -X utf8 -m glimmer.releases --rollback
  if errorlevel 1 goto :failed
)
".venv\Scripts\python.exe" -X utf8 -m glimmer.releases --first-run
if errorlevel 1 goto :failed
popd
exit /b 0
:failed
echo Check the error above. No existing model files have been removed.
pause
popd
exit /b 1
