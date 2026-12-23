@echo off
rem ============================================================================
rem  launch_studio_internal.bat - Internal / Developer Studio Launcher (Adriti)
rem
rem    launch_studio_internal.bat             Launch Unified 5-Tab Maritime CAE Studio
rem    launch_studio_internal.bat --webview   Force Python pywebview live sidecar mode
rem    launch_studio_internal.bat --doctor    Environment, GPU & Ansys 2024..2027+ report
rem ============================================================================
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "HULLRES_ROOT=%~dp0"
if "%HULLRES_ROOT:~-1%"=="\" set "HULLRES_ROOT=%HULLRES_ROOT:~0,-1%"

if not defined UV_PROJECT_ENVIRONMENT (
    echo %CD% | findstr /i /c:"\OneDrive" /c:"\Dropbox" /c:"\Google Drive" /c:"\iCloudDrive" >nul && set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\hullres\.venv"
)
set "VENV=.venv"
if defined UV_PROJECT_ENVIRONMENT set "VENV=%UV_PROJECT_ENVIRONMENT%"

set "UV=%~dp0tools\bin\uv.exe"
if not exist "%UV%" set "UV=uv"

rem Fast incremental sync (milliseconds when environment already matches uv.lock)
"%UV%" sync --all-extras
if errorlevel 1 (
    echo [internal] uv sync encountered an issue; checking existing environment...
)

if /i "%~1"=="--doctor" (
    "%VENV%\Scripts\python.exe" -c "import json; from hullres_api.bootstrap import environment_report; print(json.dumps(environment_report(), indent=2))"
    goto end
)
if /i "%~1"=="--webview" (
    "%VENV%\Scripts\python.exe" -m hullres_api.launcher %2 %3 %4
    goto end
)

if exist "%~dp0Adriti_Propulsion_Studio.exe" (
    start "" "%~dp0Adriti_Propulsion_Studio.exe"
    goto end
)

"%VENV%\Scripts\python.exe" -m hullres_api.launcher %*
:end
endlocal
