@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
where py.exe >nul 2>nul || goto :python
py -3.13 -c "import sys; sys.exit(sys.maxsize < 2**32)" || goto :python
if /i "%~1"=="--check" (
    py -3.13 -m glimmer.launch --check || goto :failed
    goto :done
)
if /i "%~1"=="--download" (
    py -3.13 -m glimmer.launch --download || goto :failed
    goto :done
)
if not exist ".venv\qalt-2-ready" (
    echo First launch installs the pinned QALT dependencies in .venv.
    echo Model downloads require a separate confirmation.
    call qalt-glimmer-setup.cmd --prepare || goto :failed
    type nul >".venv\qalt-2-ready"
)
".venv\Scripts\python.exe" -X utf8 -m glimmer.launch --first-run %* || goto :failed
:done
popd
exit /b 0
:python
echo Install 64-bit Python 3.13 with the Windows py launcher first.
:failed
popd
if "%~1"=="" pause
exit /b 1
