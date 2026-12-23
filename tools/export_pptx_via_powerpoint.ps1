param(
    [Parameter(Mandatory = $true)][string]$Pptx,
    [string]$PngDir = "",
    [int]$Width = 1600,
    [switch]$Pdf
)
# Export a .pptx to PDF and/or per-slide PNGs using the installed PowerPoint (COM).
$ErrorActionPreference = "Stop"
$Pptx = (Resolve-Path $Pptx).Path
$pp = New-Object -ComObject PowerPoint.Application
try {
    # ReadOnly, Untitled=false, WithWindow=false
    $pres = $pp.Presentations.Open($Pptx, $true, $false, $false)
    if ($Pdf) {
        $pdfPath = [System.IO.Path]::ChangeExtension($Pptx, ".pdf")
        $pres.SaveAs($pdfPath, 32)   # ppSaveAsPDF
        Write-Output "PDF: $pdfPath"
    }
    if ($PngDir) {
        New-Item -ItemType Directory -Force -Path $PngDir | Out-Null
        Get-ChildItem $PngDir -Filter "slide_*.png" | Remove-Item -Force
        $h = [int]($Width * 9 / 16)
        for ($i = 1; $i -le $pres.Slides.Count; $i++) {
            $f = Join-Path $PngDir ("slide_{0:D2}.png" -f $i)
            $pres.Slides.Item($i).Export($f, "PNG", $Width, $h)
        }
        Write-Output "PNG: $($pres.Slides.Count) slides -> $PngDir"
    }
    $pres.Close()
}
finally {
    $pp.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($pp) | Out-Null
}
