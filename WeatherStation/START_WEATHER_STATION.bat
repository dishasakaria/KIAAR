@echo off
setlocal
title SMARTCANE FIELD BASE STATION

cd /d C:\WeatherStation

echo ==================================================
echo       SMARTCANE FIELD BASE STATION
echo ==================================================
echo.
echo ESP32: http://192.168.137.235/data
echo Camera: Logitech BRIO
echo Weather: every 60 seconds
echo Camera: every 10 minutes
echo.

py --version
if errorlevel 1 (
    echo ERROR: Python was not found.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -m venv .venv
    if errorlevel 1 (
        echo ERROR creating virtual environment.
        pause
        exit /b 1
    )
)

echo Installing/checking Python packages...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR installing Python packages.
    pause
    exit /b 1
)

if not exist "google_oauth_client.json" (
    echo.
    echo ==================================================
    echo FIRST-TIME GOOGLE SETUP REQUIRED
    echo ==================================================
    echo Put your Google OAuth Desktop client JSON here:
    echo C:\WeatherStation\google_oauth_client.json
    echo.
    echo Do NOT use the old service-account JSON for this file.
    echo.
    pause
    exit /b 1
)

echo.
echo Starting SmartCane...
echo.

".venv\Scripts\python.exe" main.py

echo.
echo SmartCane system stopped.
pause
endlocal
