param([string]$Engine = 'pdflatex')
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    New-Item -ItemType Directory -Path build -Force | Out-Null
    for ($pass = 1; $pass -le 3; $pass++) {
        & $Engine -interaction=nonstopmode -halt-on-error -no-shell-escape -synctex=1 -jobname=report main.tex
        if ($LASTEXITCODE -ne 0) { throw "LaTeX pass $pass failed; inspect report.log." }
    }
    Write-Output 'Created report.pdf and report.synctex.gz'
} finally {
    Pop-Location
}
