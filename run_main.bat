@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PYTHONUTF8=1"
set "MF=C:\Users\Admin\mambaforge"
set "APP_ENV=env_ultralytics"
set "APP_EXIT=2"

echo Starting CutSealant inspection
echo Press Q in the application window to quit.

if not exist "%MF%\condabin\conda.bat" (
    echo ERROR: Conda launcher not found: "%MF%\condabin\conda.bat"
    echo Update MF in this batch file if Conda has moved.
    goto :finish
)
if not exist "%~dp0main.py" (
    echo ERROR: main.py must be beside this batch file.
    goto :finish
)

call "%MF%\condabin\conda.bat" activate "%APP_ENV%"
if errorlevel 1 (
    echo ERROR: Could not activate Conda environment "%APP_ENV%".
    goto :finish
)
python -c "import sys; import cv2; import numpy; import ultralytics; import usb.core; print('Python: ' + sys.executable)"
if errorlevel 1 (
    echo ERROR: Python and the application dependencies must be available in "%APP_ENV%".
    echo Install requirements.txt in that environment before starting.
    goto :finish
)

pushd "%~dp0"
if errorlevel 1 (
    echo ERROR: Could not open the repository folder.
    goto :finish
)
python -u "%~dp0main.py" %*
set "APP_EXIT=%ERRORLEVEL%"
popd

:finish
echo.
echo Application exit code: %APP_EXIT%
echo 0 = closed normally; 1 = application error; 2 = launcher setup error
echo Configuration: "%~dp0config\config.ini"
echo Logs: "%~dp0logs"
pause
exit /b %APP_EXIT%
