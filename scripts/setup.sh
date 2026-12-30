#!/usr/bin/env bash
set -euo pipefail

echo "Setting up Metrason environment..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo "Setup complete! Run tests with: python -m unittest discover -s tests -v"
echo "Run demo with: python scripts/run_demo.py --help"
