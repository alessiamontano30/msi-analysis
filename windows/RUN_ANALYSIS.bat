@echo off
chcp 65001 >nul
setlocal
title MSI analysis
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

rem Usage: double click (a window opens to choose the data folder)
rem        or drag the data folder onto this file.

call :find_conda
if errorlevel 1 goto :no_conda
call "%CONDA_ROOT%\Scripts\activate.bat" msi-stats
if errorlevel 1 (
    echo.
    echo  [ERROR] The msi-stats environment does not exist: run INSTALL.bat first
    echo.
    pause
    exit /b 1
)

echo ==========================================================
echo   MSI analysis: per pixel + per sample
echo   Do not close this window until "Press any key" appears
echo ==========================================================
echo.
python -m msi_stats.cli run-all %*

echo.
echo ==========================================================
echo   Done. The summary is in run_summary.txt
echo   inside the results folder (it opens automatically).
echo ==========================================================
pause
exit /b 0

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
