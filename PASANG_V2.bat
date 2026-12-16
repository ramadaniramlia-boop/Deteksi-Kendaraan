@echo off
setlocal
cd /d "%~dp0"
title UHO Traffic Analytics V2 - Instalasi
echo =======================================================
echo   UHO TRAFFIC ANALYTICS V2 - INSTALASI
echo   Model sudah tersedia. Tidak ada training ulang.
echo =======================================================
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 (
    echo Python 3.11 tidak ditemukan. Mencoba Python 3.12...
    py -3.12 -m venv .venv
    if errorlevel 1 goto gagal
  )
)
echo Menginstal PyTorch CPU versi kompatibel...
".venv\Scripts\python.exe" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto gagal
echo Menginstal dependensi aplikasi...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto gagal
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto gagal
".venv\Scripts\python.exe" check_install.py
if errorlevel 1 goto gagal
".venv\Scripts\python.exe" test_system.py
if errorlevel 1 goto gagal
echo.
echo INSTALASI SELESAI. Klik JALANKAN_V2.bat untuk membuka aplikasi.
pause
exit /b 0
:gagal
echo.
echo INSTALASI GAGAL. Salin pesan error di atas untuk diperiksa.
pause
exit /b 1
