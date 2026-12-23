@echo off
rem ============================================================================
rem  launch.bat - Adriti Maritime Studio Launcher (v0.46.0)
rem
rem    launch.bat             start the Studio (auto-installs prerequisites on first run)
rem    launch.bat --doctor    environment, system prerequisites + Ansys report
rem    launch.bat --test      scripted GUI smoke test (no mouse needed)
rem    launch.bat --cli ...   command-line pipeline, e.g. --cli config.yaml --dry-run
rem    launch.bat --offline   air-gapped machine: strict offline install from .\wheels
rem    launch.bat --online    force online PyPI + tools\vendor_wheels install
rem ============================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "HULLRES_ROOT=%~dp0"
if "%HULLRES_ROOT:~-1%"=="\" set "HULLRES_ROOT=%HULLRES_ROOT:~0,-1%"
set "EXTRAS=--all-extras"
set "MODE=gui"
set "FORCE_OFFLINE=0"
set "FORCE_ONLINE=0"
set "ARGS="

:parse
if "%~1"=="" goto run
if /i "%~1"=="--offline" (set "FORCE_OFFLINE=1" & shift & goto parse)
if /i "%~1"=="--online"  (set "FORCE_ONLINE=1" & shift & goto parse)
if /i "%~1"=="--doctor"  (set "MODE=doctor" & shift & goto parse)
if /i "%~1"=="--test"    (set "MODE=test" & shift & goto parse)
if /i "%~1"=="--cli"     (set "MODE=cli" & shift & goto parse)
set "ARGS=!ARGS! %1"
shift
goto parse

:run
if not defined UV_PROJECT_ENVIRONMENT (
    echo %CD% | findstr /i /c:"\OneDrive" /c:"\Dropbox" /c:"\Google Drive" /c:"\iCloudDrive" /c:"\Program Files" >nul && set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\hullres\.venv"
)
set "VENV=.venv"
if defined UV_PROJECT_ENVIRONMENT set "VENV=%UV_PROJECT_ENVIRONMENT%"
if not "%VENV%"==".venv" echo [launch] synced folder detected: Python environment kept in "%VENV%"

rem ---- 1. Ensure Windows VC++ Runtime & WebView2 for GUI mode ----------------
if "!MODE!"=="gui" (
    if not exist "%SystemRoot%\System32\msvcp140.dll" (
        if exist "%~dp0tools\prereqs\vc_redist.x64.exe" (
            "%~dp0tools\prereqs\vc_redist.x64.exe" /install /passive /norestart
        ) else if "!FORCE_OFFLINE!"=="0" (
            curl.exe -L -f -sS -o "%TEMP%\adriti_vc_redist.x64.exe" "https://aka.ms/vs/17/release/vc_redist.x64.exe" 2>nul
            if exist "%TEMP%\adriti_vc_redist.x64.exe" (
                "%TEMP%\adriti_vc_redist.x64.exe" /install /passive /norestart
                del /q "%TEMP%\adriti_vc_redist.x64.exe" >nul 2>nul
            )
        )
    )
    set "WV2_OK=0"
    reg query "HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv 2>nul | findstr /v "0.0.0.0" | findstr "REG_SZ" >nul && set "WV2_OK=1"
    if "!WV2_OK!"=="0" reg query "HKLM\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv 2>nul | findstr /v "0.0.0.0" | findstr "REG_SZ" >nul && set "WV2_OK=1"
    if "!WV2_OK!"=="0" reg query "HKCU\Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv 2>nul | findstr /v "0.0.0.0" | findstr "REG_SZ" >nul && set "WV2_OK=1"
    if "!WV2_OK!"=="0" (
        if exist "%~dp0tools\prereqs\MicrosoftEdgeWebview2Setup.exe" (
            "%~dp0tools\prereqs\MicrosoftEdgeWebview2Setup.exe" /silent /install
        ) else if "!FORCE_OFFLINE!"=="0" (
            curl.exe -L -f -sS -o "%TEMP%\MicrosoftEdgeWebview2Setup.exe" "https://go.microsoft.com/fwlink/p/?LinkId=2124703" 2>nul
            if exist "%TEMP%\MicrosoftEdgeWebview2Setup.exe" (
                "%TEMP%\MicrosoftEdgeWebview2Setup.exe" /silent /install
                del /q "%TEMP%\MicrosoftEdgeWebview2Setup.exe" >nul 2>nul
            )
        )
    )
)

rem ---- 2. Locate bundled uv.exe or download standalone uv.exe ----------------
set "UV=%~dp0tools\bin\uv.exe"
if exist "!UV!" goto have_uv
where uv >nul 2>nul && (set "UV=uv" & goto have_uv)
if exist "%USERPROFILE%\.local\bin\uv.exe" (set "UV=%USERPROFILE%\.local\bin\uv.exe" & goto have_uv)
if exist "%LOCALAPPDATA%\hullres\bin\uv.exe" (set "UV=%LOCALAPPDATA%\hullres\bin\uv.exe" & goto have_uv)
if "!FORCE_OFFLINE!"=="0" (
    echo [launch] downloading standalone uv environment manager ^(one-time, no admin rights^)...
    if not exist "%LOCALAPPDATA%\hullres\bin" mkdir "%LOCALAPPDATA%\hullres\bin"
    curl.exe -L -f -sS -o "%LOCALAPPDATA%\hullres\bin\uv.zip" "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" 2>nul
    if not exist "%LOCALAPPDATA%\hullres\bin\uv.zip" (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile '%LOCALAPPDATA%\hullres\bin\uv.zip'" >nul 2>nul
    )
    if exist "%LOCALAPPDATA%\hullres\bin\uv.zip" (
        tar.exe -xf "%LOCALAPPDATA%\hullres\bin\uv.zip" -C "%LOCALAPPDATA%\hullres\bin" 2>nul
        del /q "%LOCALAPPDATA%\hullres\bin\uv.zip" >nul 2>nul
    )
    if exist "%LOCALAPPDATA%\hullres\bin\uv.exe" (set "UV=%LOCALAPPDATA%\hullres\bin\uv.exe" & goto have_uv)
)
goto pip_fallback

:have_uv
set "PY_ARG=--python 3.12"
for /d %%D in ("%~dp0tools\python\cpython-3.12.*") do (
    if exist "%%~fD\python.exe" set "PY_ARG=--python ""%%~fD\python.exe"""
)
if "!PY_ARG!"=="--python 3.12" (
    if not exist "%LOCALAPPDATA%\hullres\python" mkdir "%LOCALAPPDATA%\hullres\python"
    set "UV_PYTHON_INSTALL_DIR=%LOCALAPPDATA%\hullres\python"
)

set "VENDOR_LINKS="
if exist "%~dp0tools\vendor_wheels" set "VENDOR_LINKS=--find-links ""%~dp0tools\vendor_wheels"""
set "WHEEL_COUNT=0"
if exist "%~dp0wheels\*.whl" (
    for %%W in ("%~dp0wheels\*.whl") do set /a WHEEL_COUNT+=1
)

if "!FORCE_OFFLINE!"=="1" (
    if not exist "%VENV%\Scripts\python.exe" "!UV!" venv !PY_ARG! --no-python-downloads "%VENV%" || goto fail
    "!UV!" pip install --python "%VENV%\Scripts\python.exe" --offline --no-index --find-links "%~dp0wheels" setuptools wheel || goto fail
    "!UV!" pip install --python "%VENV%\Scripts\python.exe" --offline --no-index --no-build-isolation --find-links "%~dp0wheels" !VENDOR_LINKS! -e ".[gui,studio,ansys,cad,test]" || goto fail
) else if "!FORCE_ONLINE!"=="0" if !WHEEL_COUNT! GEQ 80 (
    if not exist "%VENV%\Scripts\python.exe" "!UV!" venv !PY_ARG! --no-python-downloads "%VENV%"
    "!UV!" pip install --python "%VENV%\Scripts\python.exe" --offline --no-index --find-links "%~dp0wheels" setuptools wheel
    "!UV!" pip install --python "%VENV%\Scripts\python.exe" --offline --no-index --no-build-isolation --find-links "%~dp0wheels" !VENDOR_LINKS! -e ".[gui,studio,ansys,cad,test]"
    if errorlevel 1 "!UV!" sync %EXTRAS% !PY_ARG! !VENDOR_LINKS! --find-links "%~dp0wheels" || goto fail
) else (
    "!UV!" sync %EXTRAS% !PY_ARG! !VENDOR_LINKS! || goto fail
)

if exist "%~dp0tools\prereqs\crt_x64\*.dll" if exist "%VENV%\Scripts\" (
    for %%F in ("%~dp0tools\prereqs\crt_x64\*.dll") do (
        if not exist "%VENV%\Scripts\%%~nxF" copy /y "%%~fF" "%VENV%\Scripts\%%~nxF" >nul 2>nul
    )
)

if "!MODE!"=="doctor" ("%VENV%\Scripts\python.exe" -m hullres_gui.doctor & goto end)
if "!MODE!"=="test"   ("%VENV%\Scripts\python.exe" tests\gui_driver.py & goto end)
if "!MODE!"=="cli"    ("%VENV%\Scripts\python.exe" run_hull_resistance.py !ARGS! & goto end)
if exist "%~dp0Adriti_Maritime_Studio.exe" (
    start "" "%~dp0Adriti_Maritime_Studio.exe"
    goto end
)
"%VENV%\Scripts\python.exe" -m hullres_api.launcher !ARGS!
goto end

:pip_fallback
echo [launch] Using system Python venv + pip fallback...
if not exist "%VENV%\Scripts\python.exe" (
    py -3.12 -m venv "%VENV%" 2>nul || py -3.13 -m venv "%VENV%" 2>nul || python -m venv "%VENV%" || goto fail
)
if exist "%~dp0tools\prereqs\crt_x64\*.dll" (
    for %%F in ("%~dp0tools\prereqs\crt_x64\*.dll") do (
        if not exist "%VENV%\Scripts\%%~nxF" copy /y "%%~fF" "%VENV%\Scripts\%%~nxF" >nul 2>nul
    )
)
if "!FORCE_OFFLINE!"=="1" (
    "%VENV%\Scripts\python.exe" -m pip install --no-index --find-links "%~dp0wheels" --find-links "%~dp0tools\vendor_wheels" -r requirements.txt || goto fail
    "%VENV%\Scripts\python.exe" -m pip install --no-build-isolation --no-index --find-links "%~dp0wheels" --find-links "%~dp0tools\vendor_wheels" -e . || goto fail
) else (
    "%VENV%\Scripts\python.exe" -m pip install --upgrade pip >nul
    "%VENV%\Scripts\python.exe" -m pip install --find-links "%~dp0tools\vendor_wheels" -r requirements.txt || goto fail
    "%VENV%\Scripts\python.exe" -m pip install --find-links "%~dp0tools\vendor_wheels" -e . || goto fail
)
if "!MODE!"=="doctor" ("%VENV%\Scripts\python.exe" -m hullres_gui.doctor & goto end)
if "!MODE!"=="test"   ("%VENV%\Scripts\python.exe" tests\gui_driver.py & goto end)
if "!MODE!"=="cli"    ("%VENV%\Scripts\python.exe" run_hull_resistance.py !ARGS! & goto end)
if exist "%~dp0Adriti_Maritime_Studio.exe" (
    start "" "%~dp0Adriti_Maritime_Studio.exe"
    goto end
)
"%VENV%\Scripts\python.exe" -m hullres_api.launcher !ARGS!
goto end

:fail
echo.
echo [launch] Set-up failed. Re-run Setup_Client_And_Launch.bat or launch.bat --doctor to inspect diagnostics.
pause
exit /b 1

:end
endlocal
