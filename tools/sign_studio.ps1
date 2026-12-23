# Run on the controlled Windows build host. The signing key stays in the certificate store.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('App','Setup','Verify')][string]$Stage,
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{40}$')][string]$Thumbprint,
    [uri]$TimestampServer
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$output = Join-Path (Split-Path $root -Parent) 'Windows-builds'
$version = (Get-Content -Raw -LiteralPath "$root\hullres_desktop\package.json" | ConvertFrom-Json).version
$app = Join-Path $root 'Adriti_Maritime_Studio.exe'
$setups = @('offline','online') | ForEach-Object { Join-Path $output "MaritimeStudio-$version-$_-Setup.exe" }

function Assert-StudioSigner([string]$Path) {
    $sig = Get-AuthenticodeSignature -LiteralPath $Path
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Thumbprint -ne $Thumbprint -or !$sig.TimeStamperCertificate) {
        throw "No valid timestamped signature for the requested publisher on $Path"
    }
}
if ($Stage -ne 'Verify') {
    if (!$TimestampServer -or $TimestampServer.Scheme -notin @('http','https')) { throw 'Specify the publisher timestamp service.' }
    $cert = Get-ChildItem Cert:\CurrentUser\My,Cert:\LocalMachine\My -CodeSigningCert |
        Where-Object { $_.Thumbprint -eq $Thumbprint -and $_.HasPrivateKey -and $_.NotBefore -le (Get-Date) -and $_.NotAfter -gt (Get-Date) } |
        Select-Object -First 1
    if (!$cert) { throw 'Valid Windows code-signing certificate with private key required.' }
}
if ($Stage -eq 'App') {
    $null = Set-AuthenticodeSignature -LiteralPath $app -Certificate $cert -HashAlgorithm SHA256 -TimestampServer $TimestampServer.AbsoluteUri
}
Assert-StudioSigner $app
if ($Stage -eq 'App') { return }
Add-Type -AssemblyName System.IO.Compression.FileSystem
$appHash = (Get-FileHash -LiteralPath $app -Algorithm SHA256).Hash
foreach ($setup in $setups) {
    $zip = $setup.Replace('-Setup.exe','-preview.zip')
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $stream = $archive.GetEntry('MaritimeStudio/Adriti_Maritime_Studio.exe').Open()
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $packed = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-','') }
        finally { $stream.Dispose(); $sha.Dispose() }
        if ($packed -ne $appHash) { throw "Repackage $zip using the signed application." }
    } finally { $archive.Dispose() }
    if ($Stage -eq 'Setup') {
        $null = Set-AuthenticodeSignature -LiteralPath $setup -Certificate $cert -HashAlgorithm SHA256 -TimestampServer $TimestampServer.AbsoluteUri
        Assert-StudioSigner $setup
        $sum = (Get-FileHash -LiteralPath $setup -Algorithm SHA256).Hash.ToLowerInvariant()
        Set-Content -LiteralPath ([IO.Path]::ChangeExtension($setup,'sha256')) -Encoding Ascii -Value "$sum  $([IO.Path]::GetFileName($setup))"
    }
    Assert-StudioSigner $setup
    $check = Start-Process -FilePath $setup -ArgumentList '--verify' -Wait -PassThru -WindowStyle Hidden
    if ($check.ExitCode -ne 0) { throw "Archive does not match $setup" }
}
Write-Output "Verified application, both packages and both installers for publisher $Thumbprint."
