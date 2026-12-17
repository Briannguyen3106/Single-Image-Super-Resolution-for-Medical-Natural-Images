# LaTeX Workshop previews main.pdf. Keep report.pdf current for submission.
$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot 'main.pdf'
$destination = Join-Path $PSScriptRoot 'report.pdf'
if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
    throw "Report compilation did not produce $source"
}
Copy-Item -LiteralPath $source -Destination $destination -Force
Write-Host 'Updated report.pdf from main.pdf.'
