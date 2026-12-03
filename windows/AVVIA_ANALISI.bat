@echo off
chcp 65001 >nul
setlocal
title Analisi MSI
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

rem Uso: doppio clic (si apre una finestra per scegliere la cartella dei dati)
rem      oppure trascina la cartella dei dati sopra questo file.

call :find_conda
if errorlevel 1 goto :no_conda
call "%CONDA_ROOT%\Scripts\activate.bat" msi-stats
if errorlevel 1 (
    echo.
    echo  [ERRORE] L'ambiente msi-stats non esiste: esegui prima INSTALLA.bat
    echo.
    pause
    exit /b 1
)

echo ==========================================================
echo   Analisi MSI: per pixel + per campione
echo   Non chiudere questa finestra finche' non compare "Premere un tasto"
echo ==========================================================
echo.
python -m msi_stats.cli run-all %*

echo.
echo ==========================================================
echo   Fine. Il riepilogo e' nel file run_summary.txt
echo   dentro la cartella dei risultati (si apre da sola).
echo ==========================================================
pause
exit /b 0

:find_conda
rem Cerca Miniforge / Miniconda / Anaconda nelle cartelle di installazione standard
for %%D in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\anaconda3") do (
    if exist "%%~D\Scripts\activate.bat" (
        set "CONDA_ROOT=%%~D"
        exit /b 0
    )
)
exit /b 1

:no_conda
echo.
echo  [ERRORE] Non trovo Miniforge/conda su questo computer.
echo  Installa prima Miniforge (vedi ISTRUZIONI.txt, punto 1), poi riprova.
echo.
pause
exit /b 1
