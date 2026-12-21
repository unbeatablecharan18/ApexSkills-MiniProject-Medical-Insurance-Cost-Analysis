@echo off
setlocal
cd /d "%~dp0"
echo InsuraLens AI - local startup
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv
  if errorlevel 1 goto fail
)
if not exist .venv\.installed (
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  if errorlevel 1 goto fail
  echo installed>.venv\.installed
)
if not exist frontend\dist\index.html (
  where npm >nul 2>nul
  if errorlevel 1 (
    echo Frontend build missing. Install Node.js and retry or use the complete release ZIP.
    goto fail
  )
  pushd frontend
  call npm ci
  if errorlevel 1 goto fail
  call npm run build
  if errorlevel 1 goto fail
  popd
)
if not exist artifacts\model.joblib (
  .venv\Scripts\python.exe -m insuralens.train
  if errorlevel 1 goto fail
)
echo Open http://127.0.0.1:8000 in your browser.
.venv\Scripts\python.exe -m insuralens.launch
pause
exit /b
:fail
echo Setup failed. See v2 README for troubleshooting.
pause
exit /b 1
