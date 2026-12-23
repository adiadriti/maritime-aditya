# Build the desktop executable from this checkout. Requires Node 22, Rust MSVC,
# Windows SDK + Build Tools (or the local LLVM / xwin toolchain).
[CmdletBinding()]
param([switch]$Offline, [switch]$SkipInstall)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$tools = Join-Path $env:LOCALAPPDATA 'hullres\toolchains'
$env:Path = "$tools\node;$env:USERPROFILE\.cargo\bin;$env:Path"
if (-not $env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR = Join-Path $env:LOCALAPPDATA 'hullres\tauri_target'
}
if ((Test-Path "$tools\llvm\bin\lld-link.exe") -and (Test-Path "$tools\msvc\splat\crt\lib\x86_64")) {
    $env:Path = "$tools\llvm\bin;$env:Path"
    $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = "$tools\llvm\bin\lld-link.exe"
    $splat = "$tools\msvc\splat"
    $env:INCLUDE = "$splat\crt\include;$splat\sdk\include\ucrt;$splat\sdk\include\um;$splat\sdk\include\shared"
    $env:LIB = "$splat\crt\lib\x86_64;$splat\sdk\lib\ucrt\x86_64;$splat\sdk\lib\um\x86_64"
    $env:CC_x86_64_pc_windows_msvc = "$tools\llvm\bin\clang-cl.exe"
    $env:AR_x86_64_pc_windows_msvc = "$tools\llvm\bin\llvm-lib.exe"
}
$flags = @()
if ($Offline) { $flags += '--offline' }
Push-Location (Join-Path $root 'hullres_desktop')
try {
    if (-not $SkipInstall) {
        npm.cmd ci --no-fund --no-audit @flags
        if ($LASTEXITCODE) { throw "npm ci failed" }
    }
    npm.cmd run build
    if ($LASTEXITCODE) { throw "Web build failed" }
    # Tauri embeds assets at compile time. Rebuild when the entrypoint changes.
    Set-Location src-tauri
    cargo build --locked --release --features tauri/custom-protocol @flags
    if ($LASTEXITCODE) { throw "Native build failed" }
    $out = Join-Path $root 'Adriti_Maritime_Studio.exe'
    Copy-Item -LiteralPath "$env:CARGO_TARGET_DIR\release\adriti-maritime-studio.exe" -Destination $out -Force
    Get-FileHash -LiteralPath $out -Algorithm SHA256
}
finally { Pop-Location }
