1. Importer `kaggle/run_kaggle.ipynb` dans Kaggle.
2. Activer le GPU, puis Run All.
3. Si la session s'arrête, télécharger `checkpoints/`, l'ajouter en entrée Kaggle et relancer Run All : le pipeline reprend sur `last.pt`.
4. Télécharger `results/`, `figures/` et `checkpoints/` depuis `/kaggle/working`.
5. Les remettre dans le dépôt, puis lancer `python scripts/rebuild_report.py`.
