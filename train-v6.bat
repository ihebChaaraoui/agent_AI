@echo off
rem Entrainement de l'adaptateur v6 :
rem   jeu de donnees -> controle CPU -> essai a blanc -> entrainement -> export GGUF.
rem
rem Usage (double-clic possible) :
rem   train-v6.bat           preset choisi selon la VRAM (moins de 11 Go : 8gb)
rem   train-v6.bat 8gb       force le preset 8 Go (seq 2048, r 8)
rem   train-v6.bat full      force les reglages complets (seq 3072, r 16)
rem   train-v6.bat check     jeu de donnees + controle CPU seulement, sans GPU
rem   train-v6.bat nobuild   garde data\sft\train.jsonl tel quel (sinon reconstruit)
rem
rem Python : variable PYTHON, sinon Unsloth Studio, sinon "python" du PATH.
rem Voir docs\entrainement-v6.md.
setlocal EnableDelayedExpansion
cd /d %~dp0
set PYTHONUTF8=1

rem --- Python ---------------------------------------------------------------
if not defined PYTHON (
    if exist "%USERPROFILE%\.unsloth\studio\unsloth_studio\Scripts\python.exe" (
        set "PYTHON=%USERPROFILE%\.unsloth\studio\unsloth_studio\Scripts\python.exe"
    ) else (
        set PYTHON=python
    )
)
"%PYTHON%" -c "import sys" >nul 2>&1 || (
    echo Python introuvable : "%PYTHON%". Definir PYTHON=chemin\vers\python.exe
    goto :error
)
echo Python : %PYTHON%

rem --- Arguments -------------------------------------------------------------
set MODE=auto
set ONLYCHECK=0
set NOBUILD=0
for %%A in (%*) do (
    if /i "%%A"=="8gb" set MODE=8gb
    if /i "%%A"=="full" set MODE=full
    if /i "%%A"=="check" set ONLYCHECK=1
    if /i "%%A"=="nobuild" set NOBUILD=1
)

rem --- Preset selon la VRAM -------------------------------------------------
set PRESET=
if "%MODE%"=="8gb" set PRESET=--preset 8gb
if "%MODE%"=="auto" (
    set VRAM=
    for /f "usebackq tokens=1" %%M in (`nvidia-smi --query-gpu^=memory.total --format^=csv^,noheader^,nounits 2^>nul`) do (
        if not defined VRAM set VRAM=%%M
    )
    if defined VRAM (
        echo GPU : !VRAM! Mo
        if !VRAM! LSS 11000 set PRESET=--preset 8gb
    ) else (
        echo nvidia-smi introuvable : reglages complets par defaut.
    )
)
if defined PRESET (echo Reglages : preset 8 Go) else (echo Reglages : complets, seq 3072, r 16)

rem --- 0. Jeu de donnees ----------------------------------------------------
rem Reconstruit a chaque lancement depuis data\sft\answers\accepted.jsonl.
if "%NOBUILD%"=="1" (
    echo === 0/4 Jeu de donnees garde tel quel : data\sft\train.jsonl
) else (
    echo === 0/4 Assemblage du jeu de donnees
    "%PYTHON%" -m sowhen.sft.build || goto :error
)

echo === 1/4 Controle du masque des labels (CPU)
"%PYTHON%" -m sowhen.cli train %PRESET% --check-only || goto :error
if "%ONLYCHECK%"=="1" (
    echo.
    echo Controle termine. Relancer sans "check" pour entrainer.
    goto :done
)

echo === 2/4 Essai a blanc (2 pas, pic de VRAM, sauvegarde, export)
"%PYTHON%" -m sowhen.cli train %PRESET% --online --max-steps 2 --out runs\smoke-adapter || goto :error
"%PYTHON%" -m sowhen.cli export-gguf --online --adapter runs\smoke-adapter --out runs\smoke-adapter.gguf || goto :error

echo === 3/4 Entrainement
"%PYTHON%" -m sowhen.cli train %PRESET% --online || goto :error

echo === 4/4 Export GGUF
"%PYTHON%" -m sowhen.cli export-gguf --online || goto :error

echo.
echo Termine : sowhen-gguf\sowhen-lora-adapter-v6.gguf
echo Pour le servir :
echo   set SOWHEN_LORA=sowhen-lora-adapter-v6.gguf ^& start-llm.bat
echo Puis mesurer :
echo   "%PYTHON%" -m sowhen.evaluate run --file data\sft\eval_questions.jsonl --tag v6 --ja-arm both

:done
if "%NOPAUSE%"=="" pause
exit /b 0

:error
echo.
echo Echec (code %errorlevel%) : voir le message ci-dessus.
if "%NOPAUSE%"=="" pause
exit /b 1
