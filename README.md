# MedSuperRes Gen

Super-résolution x4 (32 -> 128 px) de lésions cutanées, SRGAN, DermaMNIST 128 (MedMNIST+).

Groupe : Lakhdar Oumayma, Laared Kholoud.

Les images générées sont synthétiques. Elles ne constituent pas un diagnostic.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
pip install -r requirements.txt
python scripts/prepare_data.py
```

`requirements.txt` ne porte pas de suffixe `+cpu`. Un pip trop ancien peut ne pas voir `scikit-learn==1.9.1` ; la mise à jour de pip ci-dessus suffit.

Sur Linux ou Kaggle, activer le venv avec `source .venv/bin/activate`.

## Commandes

```bash
python -m unittest discover -s tests
python scripts/smoke_test.py --iterations 200
python scripts/run_pipeline.py --budget cpu_reduit
python scripts/run_pipeline.py --budget complet
python scripts/rebuild_report.py
python scripts/check_deliverables.py
```

`run_pipeline.py` enchaîne l'entraînement A0, l'entraînement A, `evaluate_image.py`, le classifieur, `evaluate_downstream.py` et les figures. Si `checkpoints/*/last.pt` existe et que l'étape n'est pas finie, l'entraînement reprend.

Le budget est dans `configs/A0.yaml` et `configs/A.yaml` :

- `train.iterations_complet` : entraînement prévu pour un GPU (Kaggle) ;
- `train.iterations_cpu_reduit` : même nombre pour A0 et A, limite de cette machine sans GPU.

Le pipeline recopie la valeur choisie dans `train.iterations`. Les deux fichiers doivent porter le même nombre. Cette limite CPU est un raccourci de calcul, pas un résultat scientifique. `rebuild_report.py` régénère les figures, les tableaux et `report/faits_chiffres.md` sans relancer l'entraînement. Il retire le label « budget réduit (CPU) » seulement quand les deux `log.json` ont atteint `iterations_complet`.

## Budget des résultats présents

<!-- BUDGET -->
budget réduit (CPU)

Aucune différence de budget entre A0 et A (configs/A0.yaml, configs/A.yaml, checkpoints/A0/log.json, checkpoints/A/log.json) : graine, itérations cibles, batch et générateur identiques. Les temps mur ne sont pas un paramètre de budget ; ils sont dans results/timing.json.
<!-- /BUDGET -->

## Structure

- `configs/` : données, A0, A, classifieur, évaluation, figures.
- `utils/` : dégradations et dataset, non réécrits ensuite.
- `models/` : SRResNet, PatchGAN, pertes L1 et LSGAN.
- `train.py` : A0 (L1) ou A (L1 + `lambda_adv` * LSGAN).
- `classifier/` : ResNet-18 depuis zéro, trois graines, perte pondérée, puis gel.
- `scripts/` : préparation, smoke test, pipeline, figures.
- `results/` : CSV et JSON produits par les scripts.
- `figures/` : contrôles, zooms, échecs, courbes.
- `report/` : squelette d'article. Les interprétations restent à rédiger.
- `checkpoints/` : poids, ignorés par git.

## Protocole

Dégradation utilisée pour l'entraînement et l'évaluation : bicubique uniquement (HR 128 vers LR 32, antialias). Le mode `blur_noise` existe dans le code de dégradation mais n'est pas entraîné.

Variantes : bicubique (référence, sans modèle), A0 (SRResNet, L1), A (même générateur, L1 + adversariale LSGAN, `lambda_adv` dans `configs/A.yaml`). Pas de VGG. Le générateur et le discriminateur partent de zéro.

LPIPS utilise le backbone alex, seulement pour l'évaluation. Le ResNet-18 est un classifieur distinct, entraîné sur les HR du train, sélectionné sur le F1 macro de validation, puis gelé. Le déséquilibre des classes est compensé par `w_c = N / (C * n_c)` sur le train (`results/classifier_weights.json`).

Le test ne sert ni à choisir un hyperparamètre, ni un seuil, ni un checkpoint. Les checkpoints `best.pt` maximisent le PSNR de validation.

Graine d'entraînement : `seed` dans les YAML A0 et A (identique). Pour une dégradation aléatoire, graine = 1234 + indice de l'image (`noise_seed` dans `configs/data.yaml`). Le bicubique n'utilise pas cette graine.

Les temps GPU et le temps mur sont copiés depuis `checkpoints/A0/log.json` et `checkpoints/A/log.json` vers `results/timing.json` par le pipeline. Ne pas les ressaisir à la main.

## Usage d'outils d'IA

Le code a été généré avec Cursor, puis il doit être relu, testé et modifié par les membres.

## Code repris

SRGAN : https://github.com/leftthomas/SRGAN

Le générateur SRResNet et l'organisation conv / BatchNorm / LeakyReLU du discriminateur viennent de cette implémentation. Le discriminateur n'a pas de sigmoïde : la perte du mode A est une LSGAN (MSE), pas la BCE du dépôt d'origine. Aucun poids préentraîné n'est chargé pour le générateur, le discriminateur ou le classifieur.

## Limites

- Tant que les `log.json` n'ont pas `iterations_cible` égal à `iterations_complet`, les tableaux, les figures, ce README et le rapport portent le label « budget réduit (CPU) ». Ce n'est pas le résultat final.
- La dégradation bicubique est simulée.
- Plusieurs images d'une même lésion peuvent être dans train et test.
- Une seule graine pour le générateur.
- Le modèle peut halluciner des détails. Aucune prétention diagnostique.
- Si `overlap` vaut vrai dans `results/downstream.json`, les intervalles de confiance se recouvrent largement : ne pas conclure à un gain.
