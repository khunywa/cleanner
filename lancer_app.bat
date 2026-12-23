@echo off
title Clean SDXL
cd /d "%~dp0"
call "%~dp0trouver_python.bat" || (pause & exit /b 1)
echo Demarrage de Clean SDXL... (ne ferme pas cette fenetre pendant que tu utilises l'app)
"%CLEAN_PY%" app.py
pause
