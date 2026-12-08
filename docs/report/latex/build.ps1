# Build the SilentAssist FYP-1 final report (docs/report/latex/SilentAssist-FYP1-Final-Report.pdf).
# Prefers portable TinyTeX in tools/tex if present; falls back to pdflatex/bibtex on PATH (e.g., MiKTeX).
# Usage (PowerShell, from this folder):  .\build.ps1
# Steps: pdflatex -> bibtex -> pdflatex -> pdflatex. Auxiliary files go to build/; the PDF is copied
# next to main.tex as SilentAssist-FYP1-Final-Report.pdf.
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$tinytex = Join-Path $here '..\..\..\tools\tex\TinyTeX\bin\windows'
$tinyPdf = Join-Path $tinytex 'pdflatex.exe'
$tinyBib = Join-Path $tinytex 'bibtex.exe'

if ((Test-Path $tinyPdf) -and (Test-Path $tinyBib)) {
  $pdflatex = $tinyPdf
  $bibtex = $tinyBib
  $isMiktex = $false
} else {
  $pdfCmd = Get-Command pdflatex -ErrorAction Stop
  $bibCmd = Get-Command bibtex -ErrorAction Stop
  $pdflatex = $pdfCmd.Source
  $bibtex = $bibCmd.Source
  $isMiktex = ($pdflatex -match 'MiKTeX')
  if (-not $isMiktex) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $ver = (& $pdflatex --version 2>$null | Out-String)
    $ErrorActionPreference = $prevEap
    $isMiktex = ($ver -match 'MiKTeX')
  }
}

$pdfArgs = @('-interaction=nonstopmode', '-halt-on-error')
if ($isMiktex) {
  $pdfArgs += '--enable-installer'
}

$out = Join-Path $here 'build'
New-Item -ItemType Directory -Force -Path $out | Out-Null
Push-Location $here
try {
  $env:TEXINPUTS = "$here//;$here\..\figures//;"
  $env:BIBINPUTS = "$here//;"
  if ($isMiktex) {
    $env:TEXINPUTS = "$here;$here\chapters;$here\figures;$here\tables;$here\ThesisFigs;$here\..\figures;"
    $env:BIBINPUTS = "$here;$here\references;"
  }

  & $pdflatex @pdfArgs "-output-directory=$out" main.tex | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed (exit $LASTEXITCODE): see build\main.log" }

  $bibArgs = @()
  if ($isMiktex) {
    $bibArgs += @('-enable-installer', "-include-directory=$here")
  }
  Push-Location $out
  try {
    & $bibtex @bibArgs main | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed (exit $LASTEXITCODE): see build\main.blg" }
  } finally { Pop-Location }

  & $pdflatex @pdfArgs "-output-directory=$out" main.tex | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed (exit $LASTEXITCODE): see build\main.log" }

  & $pdflatex @pdfArgs "-output-directory=$out" main.tex | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed (exit $LASTEXITCODE): see build\main.log" }

  Copy-Item (Join-Path $out 'main.pdf') (Join-Path $here 'SilentAssist-FYP1-Final-Report.pdf') -Force
  "built: " + (Join-Path $here 'SilentAssist-FYP1-Final-Report.pdf')
} finally { Pop-Location }
