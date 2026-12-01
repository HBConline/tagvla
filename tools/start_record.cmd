@echo off
cd /d D:\sim2sim-soarm101
set PYTHONUTF8=1
netstat -ano | findstr "127.0.0.1:8790" | findstr "LISTENING" >nul
if not errorlevel 1 (
  echo Recorder already running, opening page only.
  start "" http://localhost:8790
  exit /b
)
echo Starting SO101 recorder (dataset resumes automatically)...
start "" cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8790"
.venv\Scripts\python.exe scripts\record_web_so101.py
pause
