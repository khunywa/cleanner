@echo off
title Clean Texte
cd /d "%~dp0"
call "%~dp0trouver_python.bat" || (pause & exit /b 1)
echo Demarrage de Clean Texte... (ne ferme pas cette fenetre pendant que tu utilises l'app)
"%CLEAN_PY%" app.py
pause
