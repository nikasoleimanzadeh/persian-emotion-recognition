$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 -V *> $null
        if ($LASTEXITCODE -eq 0) { & py -3.11 -m venv .venv }
        else {
            & py -3.12 -V *> $null
            if ($LASTEXITCODE -eq 0) { & py -3.12 -m venv .venv }
            else { throw 'Install Python 3.11 or 3.12 before launching.' }
        }
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv .venv
    } else { throw 'Install Python 3.11 or 3.12 first.' }
}
if (-not (Test-Path $Python)) { throw 'Python virtual environment could not be created.' }
if (-not (Test-Path '.venv\.deps_installed')) {
    Write-Host 'Installing dependencies (first launch only)...'
    & $Python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Package installation failed.' }
    New-Item -ItemType File '.venv\.deps_installed' -Force | Out-Null
}
if (Test-Path 'Persian_Emotion_Model_Export.zip') {
    Write-Host 'Found exported model archive. Installing checkpoint...'
    & $Python install_model.py
    if ($LASTEXITCODE -ne 0) { throw 'Model archive failed validation.' }
} elseif (Test-Path 'model\config.json') {
    & $Python install_model.py
    if ($LASTEXITCODE -ne 0) { throw 'Existing checkpoint failed validation.' }
} else {
    Write-Host 'MODEL NOT YET EXPORTED: app will open, but inference requires Persian_Emotion_Model_Export.zip.'
}
Write-Host 'Starting web app at http://localhost:8501'
& $Python -m streamlit run app.py
