@echo off
rem make_wheelhouse.bat - on an ONLINE Windows machine, download every wheel the Studio
rem and legacy GUI need into .\wheels so an air-gapped client PC can install 100% offline.
cd /d "%~dp0\.."
if not exist wheels mkdir wheels
set "UV=%~dp0bin\uv.exe"
if not exist "%UV%" set "UV=uv"
"%UV%" export --frozen --all-extras --no-hashes --no-emit-project -o wheels\requirements.txt || exit /b 1
"%UV%" run --no-sync --with pip -- python -m pip download -r wheels\requirements.txt -d wheels || exit /b 1
echo.
echo Wheelhouse ready in .\wheels -- copy the suite folder (including .\wheels, tools\bin\uv.exe,
echo and Adriti_Maritime_Studio.exe) to the client computer and run Setup_Client_And_Launch.bat.
