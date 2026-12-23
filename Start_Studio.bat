@echo off
title Watermark Remover Studio
cd /d "%~dp0"

set "PY=%LocalAppData%\Programs\Python\Python312\python.exe"
if not exist "%PY%" goto nopython

"%PY%" -c "import flask, numpy, cv2, PIL, onnxruntime" >nul 2>&1
if not errorlevel 1 goto run

echo Installing required packages. This is needed only the first time...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed

:run
echo Starting the app. Keep this window open while you use it.
"%PY%" app.py
if errorlevel 1 goto failed
goto end

:nopython
echo Python was not found at:
echo "%PY%"
goto failed

:failed
echo.
echo Something went wrong. Copy the text above and send it to Claude.

:end
pause
