$ErrorActionPreference = "Stop"

Set-Location -Path (Join-Path $PSScriptRoot "SpamClassifier")

Write-Host "Current folder: $(Get-Location)"

$py = (python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null)
if (-not $py) {
  throw "Python not found on PATH. Install Python and try again."
}

Write-Host "Detected Python $py"

if ($py -ge "3.12") {
  Write-Host "Installing dependencies (Python 3.12+)..."
  pip install -r requirements-py312.txt
} else {
  Write-Host "Installing dependencies (Python 3.11 pinned versions)..."
  pip install -r requirements.txt
}

Write-Host "Training model..."
python .\src\train.py

Write-Host "Starting Streamlit app..."
streamlit run .\app.py

