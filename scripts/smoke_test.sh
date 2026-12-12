#!/usr/bin/env bash
# Smoke test A0 : 200 itérations, même YAML que l'entraînement complet.
# Le budget officiel reste train.iterations dans configs/A0.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."
python train.py --config configs/A0.yaml --iterations 200
