@echo off
title Clean Texte
echo Demarrage de Clean Texte... (ne ferme pas cette fenetre pendant que tu utilises l'app)
cd /d "%~dp0"
"%USERPROFILE%\sdenv\.venv\Scripts\python.exe" app.py
pause
