"""Smoke test A0 puis A, sans bash.

Exemple : python scripts/smoke_test.py --iterations 200
"""
import argparse
import subprocess
import sys
from pathlib import Path


def lancer(config, iterations, racine):
    """Lance train.py pour une config."""
    commande = [
        sys.executable,
        str(racine / "train.py"),
        "--config",
        str(racine / config),
        "--iterations",
        str(iterations),
    ]
    print(" ".join(commande))
    subprocess.run(commande, cwd=racine, check=True)


def main():
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--iterations", type=int, default=200)
    args = analyseur.parse_args()
    racine = Path(__file__).resolve().parents[1]
    lancer("configs/A0.yaml", args.iterations, racine)
    lancer("configs/A.yaml", args.iterations, racine)


if __name__ == "__main__":
    main()
