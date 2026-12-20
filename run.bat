@echo off
setlocal
cd /d "%~dp0"
title EduMetric - Laboratorium Performa Siswa
echo ================================================
echo       EDUMETRIC - LABORATORIUM PERFORMA SISWA
echo ================================================
echo.

set "PYTHON_CMD="
set "PYTHON_ARGS="

REM Coba Python Launcher terlebih dahulu (versi Python 3 apa pun).
where py >nul 2>nul
if not errorlevel 1 (
    py -3 --version >nul 2>nul
    if not errorlevel 1 (
        set "PYTHON_CMD=py"
        set "PYTHON_ARGS=-3"
    )
)

REM Jika py tidak tersedia, coba perintah python dari PATH.
if not defined PYTHON_CMD (
    where python >nul 2>nul
    if not errorlevel 1 (
        python --version >nul 2>nul
        if not errorlevel 1 (
            set "PYTHON_CMD=python"
            set "PYTHON_ARGS="
        )
    )
)

if not defined PYTHON_CMD (
    echo [ERROR] Python tidak ditemukan.
    echo Install Python 3.11 atau lebih baru dari https://www.python.org/downloads/
    echo Saat instalasi, centang "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

echo Python terdeteksi:
%PYTHON_CMD% %PYTHON_ARGS% --version
echo.

echo [1/3] Membuat lingkungan virtual...
if not exist ".venv\Scripts\python.exe" (
    %PYTHON_CMD% %PYTHON_ARGS% -m venv .venv
    if errorlevel 1 goto :failed
)

echo.
echo [2/3] Memasang pustaka yang dibutuhkan.
echo Proses pertama kali bisa memerlukan beberapa menit.
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo [3/3] Menjalankan aplikasi Flask...
echo.
echo Buka browser secara manual: http://127.0.0.1:5000
echo Jangan tutup jendela ini selama aplikasi digunakan.
echo Tekan CTRL+C untuk menghentikan server.
echo.

".venv\Scripts\python.exe" app.py

echo.
echo Server berhenti.
pause
exit /b 0

:failed
echo.
echo [ERROR] Ada proses yang gagal.
echo Baca pesan error di atas. Pastikan koneksi internet tersedia.
echo Jika masih gagal, kirim screenshot jendela ini.
echo.
pause
exit /b 1
