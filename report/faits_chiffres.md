# Faits et chiffres

budget réduit (CPU)

Valeurs copiées depuis les fichiers cités. Pas d'interprétation.

## Métriques image

Source : results/image_metrics.csv

### bicubic

- n : 2005 (results/image_metrics.csv)
- psnr_mean : 36.570505808777376 (results/image_metrics.csv)
- psnr_std : 3.4286662709571205 (results/image_metrics.csv)
- ssim_mean : 0.8973533307524988 (results/image_metrics.csv)
- ssim_std : 0.054816315527827536 (results/image_metrics.csv)
- lpips_mean : 0.2727235783736902 (results/image_metrics.csv)
- lpips_std : 0.06953492660586748 (results/image_metrics.csv)

### A0

- n : 2005 (results/image_metrics.csv)
- psnr_mean : 11.524414027367754 (results/image_metrics.csv)
- psnr_std : 1.3284822542413566 (results/image_metrics.csv)
- ssim_mean : 0.34197291392935186 (results/image_metrics.csv)
- ssim_std : 0.05111943317946941 (results/image_metrics.csv)
- lpips_mean : 0.6909971718776255 (results/image_metrics.csv)
- lpips_std : 0.0691655924026115 (results/image_metrics.csv)

### A

- n : 2005 (results/image_metrics.csv)
- psnr_mean : 14.493077962557944 (results/image_metrics.csv)
- psnr_std : 1.3055935194705472 (results/image_metrics.csv)
- ssim_mean : 0.28936338121456995 (results/image_metrics.csv)
- ssim_std : 0.038371209263191264 (results/image_metrics.csv)
- lpips_mean : 0.685375053983674 (results/image_metrics.csv)
- lpips_std : 0.0752404203812092 (results/image_metrics.csv)

## Évaluation aval

Source : results/downstream.csv

### bicubic

- f1_macro_mean : 0.21360100207594113 (results/downstream.csv)
- f1_macro_std : 0.051216051322361886 (results/downstream.csv)
- precision_macro_mean : 0.24079375968145475 (results/downstream.csv)
- precision_macro_std : 0.06405545422047036 (results/downstream.csv)
- ci95_low : 0.19948380506357705 (results/downstream.csv)
- ci95_high : 0.22579802494291856 (results/downstream.csv)
- overlap : True (results/downstream.csv)
- overlap_with_hr : True (results/downstream.csv)
- overlap_with_bicubic : False (results/downstream.csv)
- recall_class_0 : 0.2626262626262626 (results/downstream.csv)
- recall_class_1 : 0.2459546925566343 (results/downstream.csv)
- recall_class_2 : 0.2636363636363636 (results/downstream.csv)
- recall_class_3 : 0.3333333333333333 (results/downstream.csv)
- recall_class_4 : 0.24813153961136025 (results/downstream.csv)
- recall_class_5 : 0.6020382798906289 (results/downstream.csv)
- recall_class_6 : 0.41379310344827586 (results/downstream.csv)

### A0

- f1_macro_mean : 0.046516377292308085 (results/downstream.csv)
- f1_macro_std : 0.017590610978293505 (results/downstream.csv)
- precision_macro_mean : 0.028741632143667695 (results/downstream.csv)
- precision_macro_std : 0.012266614672245343 (results/downstream.csv)
- ci95_low : 0.0422306863719191 (results/downstream.csv)
- ci95_high : 0.05043877313068985 (results/downstream.csv)
- overlap : False (results/downstream.csv)
- overlap_with_hr : False (results/downstream.csv)
- overlap_with_bicubic : False (results/downstream.csv)
- recall_class_0 : 0.0 (results/downstream.csv)
- recall_class_1 : 0.0 (results/downstream.csv)
- recall_class_2 : 0.6272727272727273 (results/downstream.csv)
- recall_class_3 : 0.0 (results/downstream.csv)
- recall_class_4 : 0.4648729446935725 (results/downstream.csv)
- recall_class_5 : 0.0 (results/downstream.csv)
- recall_class_6 : 0.0 (results/downstream.csv)

### A

- f1_macro_mean : 0.05875987335059016 (results/downstream.csv)
- f1_macro_std : 0.026539583346241746 (results/downstream.csv)
- precision_macro_mean : 0.07402622827092341 (results/downstream.csv)
- precision_macro_std : 0.07227997008959826 (results/downstream.csv)
- ci95_low : 0.05315807371129183 (results/downstream.csv)
- ci95_high : 0.06448646072831317 (results/downstream.csv)
- overlap : False (results/downstream.csv)
- overlap_with_hr : False (results/downstream.csv)
- overlap_with_bicubic : False (results/downstream.csv)
- recall_class_0 : 0.31313131313131315 (results/downstream.csv)
- recall_class_1 : 0.0 (results/downstream.csv)
- recall_class_2 : 0.6575757575757576 (results/downstream.csv)
- recall_class_3 : 0.17391304347826086 (results/downstream.csv)
- recall_class_4 : 0.2526158445440957 (results/downstream.csv)
- recall_class_5 : 0.002982848620432513 (results/downstream.csv)
- recall_class_6 : 0.0 (results/downstream.csv)

### hr

- f1_macro_mean : 0.21445691232336372 (results/downstream.csv)
- f1_macro_std : 0.051167858971623424 (results/downstream.csv)
- precision_macro_mean : 0.2423187149578001 (results/downstream.csv)
- precision_macro_std : 0.06768647538678728 (results/downstream.csv)
- ci95_low : 0.20014969615529232 (results/downstream.csv)
- ci95_high : 0.22659306319666753 (results/downstream.csv)
- overlap : True (results/downstream.csv)
- overlap_with_hr : False (results/downstream.csv)
- overlap_with_bicubic : True (results/downstream.csv)
- recall_class_0 : 0.25252525252525254 (results/downstream.csv)
- recall_class_1 : 0.2233009708737864 (results/downstream.csv)
- recall_class_2 : 0.26363636363636367 (results/downstream.csv)
- recall_class_3 : 0.3188405797101449 (results/downstream.csv)
- recall_class_4 : 0.24962630792227206 (results/downstream.csv)
- recall_class_5 : 0.6025354213273677 (results/downstream.csv)
- recall_class_6 : 0.41379310344827586 (results/downstream.csv)

## Phrases lues sur le champ overlap

Le F1 macro de A est 0.05875987335059016 [IC 0.05315807371129183–0.06448646072831317], celui de A0 est 0.046516377292308085 [IC 0.0422306863719191–0.05043877313068985] (source : results/downstream.csv). Le champ overlap de A vaut False ; le champ overlap de A0 vaut False.

Le F1 macro de bicubic est 0.21360100207594113 [IC 0.19948380506357705–0.22579802494291856], celui de hr est 0.21445691232336372 [IC 0.20014969615529232–0.22659306319666753] ; les intervalles se recouvrent (champ overlap_with_hr = True, source : results/downstream.csv).

Le F1 macro de A0 est 0.046516377292308085 [IC 0.0422306863719191–0.05043877313068985], celui de hr est 0.21445691232336372 [IC 0.20014969615529232–0.22659306319666753] ; les intervalles ne se recouvrent pas (champ overlap_with_hr = False, source : results/downstream.csv).

Le F1 macro de A est 0.05875987335059016 [IC 0.05315807371129183–0.06448646072831317], celui de hr est 0.21445691232336372 [IC 0.20014969615529232–0.22659306319666753] ; les intervalles ne se recouvrent pas (champ overlap_with_hr = False, source : results/downstream.csv).

Le F1 macro de A0 est 0.046516377292308085 [IC 0.0422306863719191–0.05043877313068985], celui de bicubic est 0.21360100207594113 [IC 0.19948380506357705–0.22579802494291856] ; les intervalles ne se recouvrent pas (champ overlap_with_bicubic = False, source : results/downstream.csv).

Le F1 macro de A est 0.05875987335059016 [IC 0.05315807371129183–0.06448646072831317], celui de bicubic est 0.21360100207594113 [IC 0.19948380506357705–0.22579802494291856] ; les intervalles ne se recouvrent pas (champ overlap_with_bicubic = False, source : results/downstream.csv).

Le F1 macro de hr est 0.21445691232336372 [IC 0.20014969615529232–0.22659306319666753], celui de bicubic est 0.21360100207594113 [IC 0.19948380506357705–0.22579802494291856] ; les intervalles se recouvrent (champ overlap_with_bicubic = True, source : results/downstream.csv).

Le champ overlap est l'union de overlap_with_hr et de overlap_with_bicubic. S'il vaut True, ne pas conclure à un gain.

## Temps

Source : results/timing.json

```
{
  "A0": {
    "gpu_seconds": 0.0,
    "wall_seconds": 225.34004979996826,
    "iterations_cible": 20,
    "device": "cpu",
    "source": "checkpoints/A0/log.json"
  },
  "A": {
    "gpu_seconds": 0.0,
    "wall_seconds": 384.04798479998135,
    "iterations_cible": 20,
    "device": "cpu",
    "source": "checkpoints/A/log.json"
  }
}
```
