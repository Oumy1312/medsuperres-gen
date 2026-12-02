# MedSuperRes Gen
Super-résolution x4 (32 -> 128 px) de lésions cutanées, SRGAN, DermaMNIST 128 (MedMNIST+).
Groupe : Lakhdar Oumayma, Laared Kholoud.

## Usage d'outils d'IA
Code généré avec l'assistance de Cursor, relu, testé et modifié par les membres.

## Code repris
SRGAN : https://github.com/leftthomas/SRGAN (si utilisé)

## Dégradations
- bicubic : HR 128 -> LR 32, resize bicubique (antialias)
- blur_noise : flou gaussien (sigma 1.2), bicubique, bruit gaussien (std 0.015), seed = 1234 + indice
Paramètres dans configs/data.yaml. Images en [0,1].
