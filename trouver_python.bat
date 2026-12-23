@echo off
rem Python de l'app : CLEAN_PYTHON si defini, sinon .venv du projet, sinon %USERPROFILE%\sdenv\.venv
if defined CLEAN_PYTHON (set "CLEAN_PY=%CLEAN_PYTHON%" & exit /b 0)
if exist "%~dp0.venv\Scripts\python.exe" (set "CLEAN_PY=%~dp0.venv\Scripts\python.exe" & exit /b 0)
if exist "%USERPROFILE%\sdenv\.venv\Scripts\python.exe" (set "CLEAN_PY=%USERPROFILE%\sdenv\.venv\Scripts\python.exe" & exit /b 0)
echo Environnement Python introuvable : lance d'abord installer.bat
exit /b 1
