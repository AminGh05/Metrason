# PowerShell setup script for Metrason AI Project
Write-Host "Setting up Metrason environment..." -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Write-Host "Setup complete! Run tests with: python -m unittest discover -s tests -v" -ForegroundColor Green
Write-Host "Run demo with: python scripts/run_demo.py --help" -ForegroundColor Green
