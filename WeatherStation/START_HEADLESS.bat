@echo off
setlocal

cd /d C:\WeatherStation

if not exist "logs" mkdir "logs"

echo [%date% %time%] SMARTCANE STARTING >> logs\startup.log
echo ============================================== >> logs\startup.log

"C:\WeatherStation\.venv\Scripts\python.exe" main.py >> logs\startup.log 2>&1

echo [%date% %time%] SMARTCANE STOPPED >> logs\startup.log

endlocal