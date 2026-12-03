@echo off
chcp 65001 >nul
setlocal
title Installazione msi-stats
rem Cartella del progetto = cartella sopra a questo file
cd /d "%~dp0.."

echo ==========================================================
echo   Installazione di msi-stats (serve solo la prima volta)
echo ==========================================================
echo.

call :find_conda
if errorlevel 1 goto :no_conda
echo Trovato conda in: %CONDA_ROOT%
call "%CONDA_ROOT%\Scripts\activate.bat" "%CONDA_ROOT%"

call conda env list | findstr /b /c:"msi-stats " >nul
if %errorlevel%==0 (
    echo L'ambiente msi-stats esiste gia': lo aggiorno...
    call conda env update -n msi-stats -f environment.yml --prune
) else (
    echo Creo l'ambiente msi-stats: puo' richiedere 5-15 minuti...
    call conda env create -f environment.yml
)
if errorlevel 1 goto :fail

call conda activate msi-stats
if errorlevel 1 goto :fail
python -m pip install -e .
if errorlevel 1 goto :fail

python -m msi_stats.cli --help >nul
if errorlevel 1 goto :fail

echo.
echo ==========================================================
echo   INSTALLAZIONE COMPLETATA
echo   Ora puoi usare AVVIA_ANALISI.bat
echo ==========================================================
echo.
pause
exit /b 0

:fail
echo.
echo  [ERRORE] L'installazione non e' andata a buon fine.
echo  Fai una foto o copia il testo di questa finestra e mandalo a chi ti ha dato il programma.
echo.
pause
exit /b 1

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
