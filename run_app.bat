@echo off
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version >nul 2>nul || (echo Python is not installed. Install Python 3.11-3.13 from python.org, tick "Add python.exe to PATH", then run this file again. & pause & exit /b 1)
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  %PY% -m venv .venv || (pause & exit /b 1)
)
echo Installing packages - first time takes a few minutes...
.venv\Scripts\python.exe -m pip install --quiet --disable-pip-version-check -r requirements.txt || (echo Package install failed. & pause & exit /b 1)
echo.
echo Open http://127.0.0.1:5000 in your browser. Keep this window open; close it to stop the app.
.venv\Scripts\python.exe app\app.py
pause
