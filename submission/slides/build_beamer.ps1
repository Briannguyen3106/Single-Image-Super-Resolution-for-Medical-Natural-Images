$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    & latexmk -norc -pdf -synctex=1 -interaction=nonstopmode `
        -halt-on-error -file-line-error -no-shell-escape project28_beamer.tex
    if ($LASTEXITCODE -ne 0) {
        throw 'Beamer compilation failed. Inspect project28_beamer.log.'
    }
    if (-not (Test-Path -LiteralPath 'project28_beamer.pdf')) {
        throw 'Compilation did not produce the PDF.'
    }
    Write-Host 'Created project28_beamer.pdf (18 main + 7 backup frames).'
    if (Test-Path -LiteralPath 'project28_beamer.log') {
        $overfull = Select-String -LiteralPath 'project28_beamer.log' -Pattern 'Overfull \\[hv]box'
        if ($overfull) {
            Write-Warning 'Layout warnings detected; inspect the following lines:'
            $overfull | ForEach-Object { Write-Host $_.Line }
        }
    }
} finally {
    Pop-Location
}
