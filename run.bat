@echo off
setlocal
cd /d "%~dp0"
if not exist ".env" (
  copy ".env.example" ".env" > nul
  echo Edit .env and set the API key for your chosen provider. See README.
  exit /b 0
)
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 exit /b 1
  .venv\Scripts\python.exe -m pip install -r requirements-local.txt
  if errorlevel 1 exit /b 1
)
.venv\Scripts\python.exe -m streamlit run app.py --server.headless=true
