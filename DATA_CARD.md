# Fiche de données — MedSuperRes Gen

## Source

| | |
|---|---|
| Jeu | DermaMNIST, résolution 128×128 |
| Distribution | MedMNIST+ (paquet `medmnist`), fichier `dermamnist_128.npz` |
| Dépôt | Zenodo, notice 10519652 |
| Images d'origine | HAM10000, dermatoscopie, 10 015 images, 7 classes |
| Taille d'origine indiquée par MedMNIST | 3×600×450, puis versions redimensionnées |
| Licence | CC BY-NC 4.0 |
| Tâche | classification multi-classes |

Les images ne sont pas redistribuées dans ce dépôt. `scripts/prepare_data.py` les télécharge. `data/` est ignoré par git.

Références : Tschandl, Rosendahl, Kittler, Scientific Data, 2018 (HAM10000) ; Yang et al., Scientific Data, 2023 (MedMNIST v2).

## Partitions

Partitions officielles MedMNIST, rapport 7:1:2, non remélangées. Indices dans `splits/train.txt`, `val.txt`, `test.txt`. Effectifs lus dans `stats.json`.

| Classe | Train | Val | Test |
|---|---:|---:|---:|
| actinic keratoses and intraepithelial carcinoma | 228 | 33 | 66 |
| basal cell carcinoma | 359 | 52 | 103 |
| benign keratosis-like lesions | 769 | 110 | 220 |
| dermatofibroma | 80 | 12 | 23 |
| melanoma | 779 | 111 | 223 |
| melanocytic nevi | 4693 | 671 | 1341 |
| vascular lesions | 99 | 14 | 29 |
| Total | 7007 | 1003 | 2005 |

Le nævus est majoritaire : 4693 images sur 7007 au train. Le classifieur compense ce déséquilibre par une perte pondérée, pas en rééchantillonnant les partitions.

## Dégradation utilisée

Entraînement et évaluation : bicubique seulement.

- HR : image DermaMNIST 128×128, tenseur float dans [0, 1].
- LR : 32×32, resize bicubique avec antialias.
- Paramètres : `configs/data.yaml` (`size_hr: 128`, `scale: 4`).

Le mode `blur_noise` n'est pas utilisé pour les modèles. S'il est appelé, graine = 1234 + indice de l'image (`noise_seed` dans `configs/data.yaml`). Le bicubique n'utilise pas cette graine.

## Limite

Les partitions officielles sont un partage d'images, pas un partage par lésion ni par patient. Limite : plusieurs images d'une même lésion peuvent être dans train et test. Ce dépôt ne corrige pas ce recouvrement et n'en publie pas un décompte, faute de l'avoir mesuré.
