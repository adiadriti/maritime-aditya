@echo off
rem ============================================================================
rem  Update_Latest_Packages_Online.bat -- 1-Click Online PyPI & PyAnsys Updater
rem  Adriti Maritime Studio v0.40.0
rem ============================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"

echo ============================================================================
echo   ADRITI MARITIME STUDIO v0.40.0 -- Download ^& Verify Online Packages
echo ============================================================================

call "%~dp0Setup_Client_And_Launch.bat" --latest --verify-only
if errorlevel 1 goto fail

if not defined UV_PROJECT_ENVIRONMENT (
    echo %CD% | findstr /i /c:"\OneDrive" /c:"\Dropbox" /c:"\Google Drive" /c:"\iCloudDrive" /c:"\Program Files" >nul && set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\hullres\.venv"
)
set "VENV=.venv"
if defined UV_PROJECT_ENVIRONMENT set "VENV=%UV_PROJECT_ENVIRONMENT%"

if exist "%~dp0wheels\*.whl" (
    echo [online-update] Refreshing local .\wheels air-gapped bundle with newly downloaded wheels...
    "%VENV%\Scripts\python.exe" tools\build_offline_wheelhouse.py --cache-only
) else if /i "%~1"=="--refresh-wheels" (
    "%VENV%\Scripts\python.exe" tools\build_offline_wheelhouse.py --cache-only
)

echo.
echo [online-update] Online package sync ^& verification complete!
if /i not "%~1"=="--no-pause" pause
exit /b 0

:fail
echo.
echo [online-update] Could not reach PyPI or upgrade packages. Existing environment was preserved.
if /i not "%~1"=="--no-pause" pause
exit /b 1
