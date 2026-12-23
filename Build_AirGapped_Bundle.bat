@echo off
rem ============================================================================
rem  Build_AirGapped_Bundle.bat -- Prepare 100% Offline Air-Gapped Shipyard Bundle
rem  Downloads/harvests all Python wheels into .\wheels and portable Python 3.12
rem  into .\tools\python so Setup_Client_And_Launch.bat runs with ZERO internet.
rem ============================================================================
setlocal
cd /d "%~dp0"
set "UV=%~dp0tools\bin\uv.exe"
if not exist "%UV%" set "UV=uv"

if exist "%LOCALAPPDATA%\hullres\.venv\Scripts\python.exe" (
    "%LOCALAPPDATA%\hullres\.venv\Scripts\python.exe" tools\build_offline_wheelhouse.py --with-python %*
) else (
    "%UV%" run python tools\build_offline_wheelhouse.py --with-python %*
)
echo.
echo [airgap] Done. Zip this folder and copy to any offline Windows workstation.
endlocal
