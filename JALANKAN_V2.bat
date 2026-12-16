@echo off
setlocal
cd /d "%~dp0"
title UHO Traffic Analytics V2
if not exist ".venv\Scripts\python.exe" (
  echo Instalasi belum dilakukan. Klik PASANG_V2.bat dahulu.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost
pause
