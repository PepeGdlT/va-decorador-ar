@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
title Decorador AR - preparacion de la exposicion

echo ============================================================
echo  Decorador AR - preparacion para la exposicion
echo  Carpeta del proyecto: %CD%
echo ============================================================
echo.

rem ---------- 1. Donde van las cosas pesadas (D: si existe) ----------
if exist D:\ (
    set "HEAVY=D:\va-decorador-ar-cache"
) else (
    set "HEAVY=%CD%\.cache-local"
)
set "VENV=%HEAVY%\venv"
set "HF_HOME=%HEAVY%\huggingface"
set "TORCH_HOME=%HEAVY%\torch"
set "PIP_CACHE_DIR=%HEAVY%\pip"
if not exist "%HEAVY%" mkdir "%HEAVY%"
set "LOGS=%CD%\results\_prep_logs"
if not exist "%LOGS%" mkdir "%LOGS%"
set "AUTO_ADE=%~1"
echo Entorno y modelos en: %HEAVY%
echo.

rem Guarda HF_HOME para que PyCharm/Jupyter usen los mismos modelos ya descargados.
setx HF_HOME "%HF_HOME%" >nul
setx TORCH_HOME "%TORCH_HOME%" >nul

rem ---------- 2. Python ----------
set "PY="
for %%V in (3.12 3.11 3.13 3.10) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,13)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [ERROR] No encuentro Python 3.10-3.13. Instala Python 3.12 desde python.org
    echo         marcando "Add python.exe to PATH" y vuelve a ejecutar este archivo.
    pause & exit /b 1
)
echo Python elegido: %PY%

rem ---------- 3. Entorno virtual + dependencias ----------
if not exist "%VENV%\Scripts\python.exe" (
    echo Creando entorno virtual...
    %PY% -m venv "%VENV%" || (echo [ERROR] venv & pause & exit /b 1)
)
set "VPY=%VENV%\Scripts\python.exe"
echo inicio %DATE% %TIME% > "%LOGS%\estado.txt"
echo Instalando dependencias (la primera vez tarda: torch pesa ~200 MB)...
"%VPY%" -m pip install --upgrade pip >nul
"%VPY%" -m pip install -r requirements-pycharm.txt > "%LOGS%\pip.txt" 2>&1 || (echo [ERROR] pip install - mira pip.txt & echo ERROR pip >> "%LOGS%\estado.txt" & pause & exit /b 1)
echo pip OK >> "%LOGS%\estado.txt"
"%VPY%" -m pip install ipykernel >nul
echo.

rem ---------- 4. Tests ----------
echo === Tests unitarios ===
set "PYTHONPATH=src"
"%VPY%" -m unittest discover -s tests -v > "%LOGS%\tests.txt" 2>&1
set "TESTS_OK=%ERRORLEVEL%"
type "%LOGS%\tests.txt" | findstr /R /C:"^Ran " /C:"^OK" /C:"FAILED"
set "PYTHONPATH="
echo tests %TESTS_OK% >> "%LOGS%\estado.txt"
echo.

rem ---------- 5. ADE20K (opcional, ~920 MB) ----------
set "ADE=data\raw\ADEChallengeData2016.zip"
if not exist "%ADE%" (
    set "WANT_ADE=0"
    if /I "%AUTO_ADE%"=="ade" (
        set "WANT_ADE=1"
    ) else (
        choice /C SN /M "Descargar ADE20K (~920 MB) para la tabla de IoU? S=si, N=no"
        if !ERRORLEVEL! EQU 1 set "WANT_ADE=1"
    )
    if "!WANT_ADE!"=="1" (
        if not exist data\raw mkdir data\raw
        echo Descargando ADE20K, paciencia...
        curl -L --fail -o "%ADE%.part" https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip && move /Y "%ADE%.part" "%ADE%" >nul
        if not exist "%ADE%" echo [AVISO] No se pudo descargar ADE20K; sigo sin la tabla de IoU.
    )
)
echo.

rem ---------- 6. Notebook completo sin abrir Jupyter ----------
echo === Ejecutando el notebook completo (descarga ZInD, SegFormer y Depth Anything) ===
"%VPY%" run_pycharm.py notebook > "%LOGS%\notebook.txt" 2>&1
set "NB_OK=%ERRORLEVEL%"
echo notebook %NB_OK% >> "%LOGS%\estado.txt"
type "%LOGS%\notebook.txt" | findstr /C:"Salida:" /C:"Error" /C:"error"
echo.

rem ---------- 7. Experimento nuevo: dos posiciones de camara ----------
echo === Experimento de traslacion (dos posiciones de camara) ===
"%VPY%" scripts\experimento_traslacion.py --masks segformer > "%LOGS%\traslacion.txt" 2>&1
set "TR_OK=%ERRORLEVEL%"
echo traslacion %TR_OK% >> "%LOGS%\estado.txt"
type "%LOGS%\traslacion.txt" | findstr /C:"Resultados" /C:"Error"
echo.

rem ---------- 8. Estudio ADE20K de 9 fotos (si esta el ZIP) ----------
if exist "%ADE%" (
    echo === Estudio ADE20K de 9 fotos ===
    "%VPY%" run_pycharm.py study > "%LOGS%\estudio.txt" 2>&1
)

rem ---------- 9. Carpeta para el grupo ----------
set "SHARE=%USERPROFILE%\Desktop\Decorador_AR_para_el_grupo"
if not exist "%SHARE%" mkdir "%SHARE%"
robocopy results "%SHARE%\results" /E /XF .gitkeep >nul
copy /Y notebooks\Decorador_AR.ipynb "%SHARE%\" >nul
copy /Y "%LOGS%\*.txt" "%SHARE%\" >nul

echo FIN %DATE% %TIME% >> "%LOGS%\estado.txt"
echo.
echo ============================================================
if "%TESTS_OK%"=="0" (echo  Tests ............ OK) else (echo  Tests ............ FALLAN - mira tests.txt)
if "%NB_OK%"=="0"    (echo  Notebook ......... OK) else (echo  Notebook ......... ERROR - mira notebook.txt)
if "%TR_OK%"=="0"    (echo  Traslacion ....... OK) else (echo  Traslacion ....... ERROR - mira traslacion.txt)
echo  Todo copiado en: %SHARE%
echo  Sube esa carpeta a la carpeta compartida del grupo.
echo ============================================================
start "" "%SHARE%"
pause
