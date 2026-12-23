@echo off
call "%~dp0trouver_python.bat" || exit /b 1
"%CLEAN_PY%" "%~dp0clean_texte.py" %*
