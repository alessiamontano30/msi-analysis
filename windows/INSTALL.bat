@echo off
chcp 65001 >nul
setlocal
title Installing msi-stats
rem Project folder = the folder above this file
cd /d "%~dp0.."

echo ==========================================================
echo   Installing msi-stats (only needed the first time)
echo ==========================================================
echo.

call :find_conda
if errorlevel 1 goto :no_conda
echo Found conda in: %CONDA_ROOT%
call "%CONDA_ROOT%\Scripts\activate.bat" "%CONDA_ROOT%"

call conda env list | findstr /b /c:"msi-stats " >nul
if %errorlevel%==0 (
    echo The msi-stats environment already exists: updating it...
    call conda env update -n msi-stats -f environment.yml --prune
) else (
    echo Creating the msi-stats environment: this can take 5-15 minutes...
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
echo   INSTALLATION COMPLETE
echo   You can now use RUN_ANALYSIS.bat
echo ==========================================================
echo.
pause
exit /b 0

:fail
echo.
echo  [ERROR] The installation did not complete.
echo  Take a photo or copy the text of this window and send it to whoever gave you the program.
echo.
pause
exit /b 1

:find_conda
rem Look for Miniforge / Miniconda / Anaconda in their standard install folders
for %%D in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\anaconda3") do (
    if exist "%%~D\Scripts\activate.bat" (
        set "CONDA_ROOT=%%~D"
        exit /b 0
    )
)
exit /b 1

:no_conda
echo.
echo  [ERROR] Miniforge/conda was not found on this computer.
echo  Install Miniforge first (see INSTRUCTIONS.txt, step 1), then try again.
echo.
pause
exit /b 1
