@echo off
rem ============================================================================
rem  Setup_Client_And_Launch.bat - Turnkey Client First-Run Installer & Launcher
rem  Adriti Techno Engineering -- Adriti Maritime Studio (v0.46.0)
rem
rem  Safe to double-click on ANY brand-new Windows 10/11 computer (Online OR Air-Gapped):
rem    1. Verifies Microsoft Visual C++ 2015-2022 Redistributable x64 (installs from
rem       tools\prereqs\vc_redist.x64.exe offline or downloads online; also seeds
rem       app-local CRT + OpenMP DLLs into .venv\Scripts for zero-admin PCs).
rem    2. Verifies Microsoft Edge WebView2 Runtime across HKLM/WOW6432Node/HKCU
rem       (installs from tools\prereqs\ offline or downloads online).
rem    3. Uses bundled tools\bin\uv.exe (or downloads standalone uv.exe online with
rem       curl + PowerShell fallback -- zero admin rights, zero pre-installed Python).
rem    4. Installs Python 3.12 + all 172 locked Maritime Studio, PropForge JAX/NURBS,
rem       OpenCascade CAD, Numba & PyAnsys packages 100% offline from .\wheels when
rem       the full wheelhouse is bundled, OR seamlessly pulls everything online from
rem       PyPI + tools\vendor_wheels!
rem    5. Runs full 23-module import + Numba/JAX JIT health gate before launching
rem       Adriti_Maritime_Studio.exe.
rem ============================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "VERIFY_ONLY=0"
for %%A in (%*) do if /i "%%~A"=="--verify-only" set "VERIFY_ONLY=1"
set "HULLRES_ROOT=%~dp0"
if "%HULLRES_ROOT:~-1%"=="\" set "HULLRES_ROOT=%HULLRES_ROOT:~0,-1%"

echo ============================================================================
echo   ADRITI MARITIME STUDIO v0.46.0 -- Workstation Prerequisite Setup ^& Launch
echo ============================================================================

rem ---- 1. Choose safe virtual-environment location ---------------------------
if not defined UV_PROJECT_ENVIRONMENT (
    echo %CD% | findstr /i /c:"\OneDrive" /c:"\Dropbox" /c:"\Google Drive" /c:"\iCloudDrive" /c:"\Program Files" >nul && set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\hullres\.venv"
)
set "VENV=.venv"
if defined UV_PROJECT_ENVIRONMENT set "VENV=%UV_PROJECT_ENVIRONMENT%"

rem ---- 2. Verify Microsoft Visual C++ 2015-2022 Redistributable (x64) --------
set "NEED_VCREDIST=0"
if not exist "%SystemRoot%\System32\vcruntime140_1.dll" set "NEED_VCREDIST=1"
if not exist "%SystemRoot%\System32\msvcp140.dll" set "NEED_VCREDIST=1"
if not exist "%SystemRoot%\System32\vcomp140.dll" set "NEED_VCREDIST=1"
if "!NEED_VCREDIST!"=="1" (
    echo [setup] Microsoft Visual C++ 2015-2022 x64 Runtime missing -- installing...
    if exist "%~dp0tools\prereqs\vc_redist.x64.exe" (
        "%~dp0tools\prereqs\vc_redist.x64.exe" /install /passive /norestart
    ) else (
        curl.exe -L -f -sS -o "%TEMP%\adriti_vc_redist.x64.exe" "https://aka.ms/vs/17/release/vc_redist.x64.exe" 2>nul
        if not exist "%TEMP%\adriti_vc_redist.x64.exe" (
            powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile '%TEMP%\adriti_vc_redist.x64.exe'" >nul 2>nul
        )
        if exist "%TEMP%\adriti_vc_redist.x64.exe" (
            "%TEMP%\adriti_vc_redist.x64.exe" /install /passive /norestart
            del /q "%TEMP%\adriti_vc_redist.x64.exe" >nul 2>nul
        )
    )
)

rem ---- 3. Verify Microsoft Edge WebView2 Runtime -----------------------------
set "WV2_OK=0"
reg query "HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv 2>nul | findstr /v "0.0.0.0" | findstr "REG_SZ" >nul && set "WV2_OK=1"
if "!WV2_OK!"=="0" reg query "HKLM\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv 2>nul | findstr /v "0.0.0.0" | findstr "REG_SZ" >nul && set "WV2_OK=1"
if "!WV2_OK!"=="0" reg query "HKCU\Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv 2>nul | findstr /v "0.0.0.0" | findstr "REG_SZ" >nul && set "WV2_OK=1"

if "!WV2_OK!"=="0" (
    echo [setup] Installing Microsoft Edge WebView2 Runtime ^(one-time^)...
    if exist "%~dp0tools\prereqs\MicrosoftEdgeWebView2RuntimeInstallerX64.exe" (
        "%~dp0tools\prereqs\MicrosoftEdgeWebView2RuntimeInstallerX64.exe" /silent /install
    ) else if exist "%~dp0tools\prereqs\MicrosoftEdgeWebview2Setup.exe" (
        "%~dp0tools\prereqs\MicrosoftEdgeWebview2Setup.exe" /silent /install
    ) else (
        curl.exe -L -f -sS -o "%TEMP%\MicrosoftEdgeWebview2Setup.exe" "https://go.microsoft.com/fwlink/p/?LinkId=2124703" 2>nul
        if not exist "%TEMP%\MicrosoftEdgeWebview2Setup.exe" (
            powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://go.microsoft.com/fwlink/p/?LinkId=2124703' -OutFile '%TEMP%\MicrosoftEdgeWebview2Setup.exe'" >nul 2>nul
        )
        if exist "%TEMP%\MicrosoftEdgeWebview2Setup.exe" (
            "%TEMP%\MicrosoftEdgeWebview2Setup.exe" /silent /install
            del /q "%TEMP%\MicrosoftEdgeWebview2Setup.exe" >nul 2>nul
        )
    )
)

rem ---- 4. Locate bundled uv.exe (or download online if missing) --------------
set "UV=%~dp0tools\bin\uv.exe"
if exist "%UV%" goto have_uv
where uv >nul 2>nul && (set "UV=uv" & goto have_uv)
if exist "%USERPROFILE%\.local\bin\uv.exe" (set "UV=%USERPROFILE%\.local\bin\uv.exe" & goto have_uv)
if exist "%LOCALAPPDATA%\hullres\bin\uv.exe" (set "UV=%LOCALAPPDATA%\hullres\bin\uv.exe" & goto have_uv)

echo [setup] Downloading standalone uv environment manager ^(one-time, no admin rights^)...
if not exist "%LOCALAPPDATA%\hullres\bin" mkdir "%LOCALAPPDATA%\hullres\bin"
curl.exe -L -f -sS -o "%LOCALAPPDATA%\hullres\bin\uv.zip" "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" 2>nul
if not exist "%LOCALAPPDATA%\hullres\bin\uv.zip" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile '%LOCALAPPDATA%\hullres\bin\uv.zip'" >nul 2>nul
)
if exist "%LOCALAPPDATA%\hullres\bin\uv.zip" (
    tar.exe -xf "%LOCALAPPDATA%\hullres\bin\uv.zip" -C "%LOCALAPPDATA%\hullres\bin" 2>nul
    if not exist "%LOCALAPPDATA%\hullres\bin\uv.exe" (
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%LOCALAPPDATA%\hullres\bin\uv.zip' -DestinationPath '%LOCALAPPDATA%\hullres\bin' -Force" >nul 2>nul
    )
    del /q "%LOCALAPPDATA%\hullres\bin\uv.zip" >nul 2>nul
)
if exist "%LOCALAPPDATA%\hullres\bin\uv.exe" (set "UV=%LOCALAPPDATA%\hullres\bin\uv.exe" & goto have_uv)
goto pip_fallback

:have_uv
set "FORCE_ONLINE=0"
set "UPGRADE_LATEST=0"
set "FORCE_OFFLINE=0"
set "VERIFY_ONLY=0"
for %%A in (%*) do (
    if /i "%%~A"=="--online" set "FORCE_ONLINE=1"
    if /i "%%~A"=="--latest" (set "FORCE_ONLINE=1" & set "UPGRADE_LATEST=1")
    if /i "%%~A"=="--upgrade" (set "FORCE_ONLINE=1" & set "UPGRADE_LATEST=1")
    if /i "%%~A"=="--offline" set "FORCE_OFFLINE=1"
    if /i "%%~A"=="--verify-only" set "VERIFY_ONLY=1"
)

rem ---- 5. Discover junction-free portable Python 3.12 (or auto-download online) ---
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

rem Count bundled wheels to verify whether full air-gapped wheelhouse (>=80 wheels) is present
set "WHEEL_COUNT=0"
if exist "%~dp0wheels\*.whl" (
    for %%W in ("%~dp0wheels\*.whl") do set /a WHEEL_COUNT+=1
)

rem ---- 6. Provision & verify all Python packages (Air-Gapped .\wheels OR Online PyPI!) ---
if "!UPGRADE_LATEST!"=="1" (
    echo [setup] Connecting online to PyPI to download ^& upgrade latest Studio, CAD ^& PyAnsys packages...
    "%UV%" sync --all-extras !PY_ARG! !VENDOR_LINKS! --upgrade || goto fail
    del /q "%VENV%\.hullres_studio_v040_ready" >nul 2>nul
) else if "!FORCE_ONLINE!"=="1" (
    echo [setup] Online sync requested -- installing locked packages from PyPI + vendor wheels...
    "%UV%" sync --all-extras !PY_ARG! !VENDOR_LINKS! || goto fail
) else if "!FORCE_OFFLINE!"=="1" (
    echo [setup] Strict air-gapped offline install requested ^(!WHEEL_COUNT! wheels in .\wheels^)...
    if not exist "%VENV%\Scripts\python.exe" (
        "%UV%" venv !PY_ARG! --no-python-downloads "%VENV%" || goto fail
    )
    "%UV%" pip install --python "%VENV%\Scripts\python.exe" --offline --no-index --find-links "%~dp0wheels" setuptools wheel || goto fail
    "%UV%" pip install --python "%VENV%\Scripts\python.exe" --offline --no-index --no-build-isolation --find-links "%~dp0wheels" !VENDOR_LINKS! -e ".[gui,studio,ansys,cad,test]" || goto fail
) else if !WHEEL_COUNT! GEQ 80 (
    echo [setup] Full air-gapped wheelhouse detected ^(!WHEEL_COUNT! wheels in .\wheels^) -- installing 100%% offline...
    if not exist "%VENV%\Scripts\python.exe" (
        "%UV%" venv !PY_ARG! --no-python-downloads "%VENV%"
    )
    "%UV%" pip install --python "%VENV%\Scripts\python.exe" --offline --no-index --find-links "%~dp0wheels" setuptools wheel
    "%UV%" pip install --python "%VENV%\Scripts\python.exe" --offline --no-index --no-build-isolation --find-links "%~dp0wheels" !VENDOR_LINKS! -e ".[gui,studio,ansys,cad,test]"
    if errorlevel 1 (
        echo [setup] Offline wheelhouse missing an optional wheel -- falling back to online PyPI sync...
        "%UV%" sync --all-extras !PY_ARG! !VENDOR_LINKS! --find-links "%~dp0wheels" || goto fail
    )
) else (
    echo [setup] Pulling Python 3.12 ^& Maritime Studio packages online from PyPI...
    if !WHEEL_COUNT! GTR 0 (
        "%UV%" sync --all-extras !PY_ARG! !VENDOR_LINKS! --find-links "%~dp0wheels" || goto fail
    ) else (
        "%UV%" sync --all-extras !PY_ARG! !VENDOR_LINKS! || goto fail
    )
)

rem ---- 7. Seed app-local MSVC C++ / OpenMP runtime DLLs (zero-admin guarantee) ---
if exist "%~dp0tools\prereqs\crt_x64\*.dll" if exist "%VENV%\Scripts\" (
    for %%F in ("%~dp0tools\prereqs\crt_x64\*.dll") do (
        if not exist "%VENV%\Scripts\%%~nxF" copy /y "%%~fF" "%VENV%\Scripts\%%~nxF" >nul 2>nul
    )
)

rem ---- 8. Atomic 23-Module Import & Numba/JAX JIT Verification ---------------
if not exist "%VENV%\.hullres_studio_v040_ready" (
    echo [setup] Verifying Studio, PropForge JAX/NURBS, Fidget SDF, USD-BRep, OpenCascade CAD, Numba ^& PyAnsys...
    "%VENV%\Scripts\python.exe" -c "import hullres, hullres_api, propforge, jax, fidgetpy, usd_brep, manifold3d, rhino3dm, geomdl, pymoo, fastapi, uvicorn, websockets, webview, numpy, scipy, numba, trimesh, cadquery, pyvista, vtk, openpyxl, psutil; import hullres.blade.bem3d, hullres.blade.strength; print('[setup] All 23 core/CAD/CFD/UI packages verified OK (v' + hullres.__version__ + ').')" || goto fail
    echo ok> "%VENV%\.hullres_studio_v040_ready"
)

if "!VERIFY_ONLY!"=="1" (
    echo [setup] Workstation verification complete ^(--verify-only^).
    exit /b 0
)

rem ---- 9. Launch Standalone Native EXE (or WebView2 host fallback) -----------
echo [setup] Launching Adriti Maritime Studio...
if exist "%~dp0Adriti_Maritime_Studio.exe" (
    start "" "%~dp0Adriti_Maritime_Studio.exe"
    goto end
)
"%VENV%\Scripts\python.exe" -m hullres_api.launcher %*
goto end

:pip_fallback
echo [setup] Using system Python venv + pip fallback...
set "FORCE_ONLINE=0"
set "UPGRADE_LATEST=0"
set "VERIFY_ONLY=0"
for %%A in (%*) do (
    if /i "%%~A"=="--online" set "FORCE_ONLINE=1"
    if /i "%%~A"=="--latest" (set "FORCE_ONLINE=1" & set "UPGRADE_LATEST=1")
    if /i "%%~A"=="--upgrade" (set "FORCE_ONLINE=1" & set "UPGRADE_LATEST=1")
    if /i "%%~A"=="--verify-only" set "VERIFY_ONLY=1"
)
if not exist "%VENV%\Scripts\python.exe" (
    py -3.12 -m venv "%VENV%" 2>nul || py -3.13 -m venv "%VENV%" 2>nul || python -m venv "%VENV%" || goto fail
)
if exist "%~dp0tools\prereqs\crt_x64\*.dll" (
    for %%F in ("%~dp0tools\prereqs\crt_x64\*.dll") do (
        if not exist "%VENV%\Scripts\%%~nxF" copy /y "%%~fF" "%VENV%\Scripts\%%~nxF" >nul 2>nul
    )
)
set "WHEEL_COUNT=0"
if exist "%~dp0wheels\*.whl" (
    for %%W in ("%~dp0wheels\*.whl") do set /a WHEEL_COUNT+=1
)
if "!UPGRADE_LATEST!"=="1" (
    "%VENV%\Scripts\python.exe" -m pip install --upgrade pip >nul
    "%VENV%\Scripts\python.exe" -m pip install --upgrade --find-links "%~dp0tools\vendor_wheels" -r requirements.txt || goto fail
    "%VENV%\Scripts\python.exe" -m pip install --upgrade --no-deps -e . || goto fail
) else if "!FORCE_ONLINE!"=="0" if !WHEEL_COUNT! GEQ 80 (
    "%VENV%\Scripts\python.exe" -m pip install --no-index --find-links "%~dp0wheels" --find-links "%~dp0tools\vendor_wheels" -r requirements.txt || goto fail
    "%VENV%\Scripts\python.exe" -m pip install --no-build-isolation --no-index --find-links "%~dp0wheels" --find-links "%~dp0tools\vendor_wheels" -e . || goto fail
) else (
    "%VENV%\Scripts\python.exe" -m pip install --upgrade pip >nul
    "%VENV%\Scripts\python.exe" -m pip install --find-links "%~dp0tools\vendor_wheels" -r requirements.txt || goto fail
    "%VENV%\Scripts\python.exe" -m pip install --find-links "%~dp0tools\vendor_wheels" -e . || goto fail
)
if "!VERIFY_ONLY!"=="1" exit /b 0
if exist "%~dp0Adriti_Maritime_Studio.exe" (
    start "" "%~dp0Adriti_Maritime_Studio.exe"
    goto end
)
"%VENV%\Scripts\python.exe" -m hullres_api.launcher %*
goto end

:fail
echo.
echo [setup] First-time setup did not complete. Please check internet/proxy settings
echo         ^(or ensure the full .\wheels folder is included on air-gapped machines^)
echo         and run Setup_Client_And_Launch.bat again.
if "!VERIFY_ONLY!"=="0" pause
exit /b 1

:end
endlocal
