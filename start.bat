@echo off
rem Lance les trois services SoWhen? :
rem   1. llama-server (Llama 3.2 3B + LoRA)  http://127.0.0.1:8091
rem   2. API FastAPI (RAG + garde-fous)      http://127.0.0.1:8000
rem   3. interface web Angular              http://localhost:4200
rem Chaque service s'ouvre dans sa fenetre ; Ctrl+C pour l'arreter.
rem Un service deja actif est reutilise au lieu d'etre relance.
setlocal
cd /d "%~dp0"
title SoWhen? - demarrage

set "API_TOKEN=test123"
set "GGUF_HOST=127.0.0.1"
set "PYTHONUTF8=1"
set "PY=C:\Users\TAKOS-Dev\.unsloth\studio\unsloth_studio\Scripts\python.exe"
rem temporisation sans timeout.exe (refuse une entree redirigee)
set "SLEEP=%SystemRoot%\System32\ping.exe"

rem --- 1/3 : llama-server ---
call :up http://127.0.0.1:8091/health
if not errorlevel 1 goto llm_active
echo [1/3] Demarrage de llama-server (8091)...
start "SoWhen? - LLM" cmd /k "start-llm.bat"
call :wait http://127.0.0.1:8091/health llama-server
if errorlevel 1 goto fail
goto api
:llm_active
echo [1/3] llama-server deja actif sur 8091.

:api
call :up http://127.0.0.1:8000/health
if not errorlevel 1 goto api_active
echo [2/3] Demarrage de l'API (8000)...
start "SoWhen? - API" cmd /k ""%PY%" -m uvicorn deploy.api:app --host 127.0.0.1 --port 8000"
call :wait http://127.0.0.1:8000/health API
if errorlevel 1 goto fail
goto web
:api_active
echo [2/3] API deja active sur 8000.

:web
call :up http://localhost:4200/
if not errorlevel 1 goto web_active
echo [3/3] Demarrage de l'interface web (4200)...
start "SoWhen? - Web" cmd /k "cd /d "%~dp0web" && npm start"
call :wait http://localhost:4200/ "interface web"
if errorlevel 1 goto fail
goto done
:web_active
echo [3/3] interface web deja active sur 4200.

:done
start "" "http://localhost:4200"
echo.
echo   web  : http://localhost:4200
echo   API  : http://127.0.0.1:8000/docs   (jeton %API_TOKEN%)
echo   LLM  : http://127.0.0.1:8091        (interne)
echo.
echo Ferme chaque fenetre (Ctrl+C) pour arreter son service.
"%SLEEP%" -n 6 127.0.0.1 >nul
exit /b 0
:fail
echo.
echo ERREUR : un service n'a pas demarre. Regarde sa fenetre.
pause
exit /b 1

:up
curl.exe -s -m 2 -o nul "%~1" >nul 2>&1
exit /b %errorlevel%

:wait
set /a tries=0
:wait_loop
call :up %~1
if not errorlevel 1 exit /b 0
set /a tries+=1
if %tries% geq 120 (
  echo       ERREUR : %~2 ne repond pas apres 2 minutes.
  exit /b 1
)
"%SLEEP%" -n 2 127.0.0.1 >nul
goto wait_loop
