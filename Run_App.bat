@echo off
title Bulk Images Editor Studio (AI Erase)
cd /d "c:\logo_remover"
set "PY312=%LocalAppData%\Programs\Python\Python312\python.exe"
if exist "%PY312%" (
    "%PY312%" watermark_remover.py
) else (
    python watermark_remover.py
)
if errorlevel 1 pause
