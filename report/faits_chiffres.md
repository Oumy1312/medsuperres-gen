# Faits et chiffres

Valeurs copiées depuis les fichiers cités. Pas d'interprétation.

## Métriques image

Source : results/image_metrics.csv

### bicubic

- n : 2005 (results/image_metrics.csv)
- psnr_mean : 36.57050580940087 (results/image_metrics.csv)
- psnr_std : 3.4286662753062367 (results/image_metrics.csv)
- ssim_mean : 0.8973533350036031 (results/image_metrics.csv)
- ssim_std : 0.054816323186235756 (results/image_metrics.csv)
- lpips_mean : 0.2727237681349614 (results/image_metrics.csv)
- lpips_std : 0.06953504817590092 (results/image_metrics.csv)

### A0

- n : 2005 (results/image_metrics.csv)
- psnr_mean : 37.62924606980716 (results/image_metrics.csv)
- psnr_std : 3.197740249226858 (results/image_metrics.csv)
- ssim_mean : 0.9190679483282893 (results/image_metrics.csv)
- ssim_std : 0.038698827963203 (results/image_metrics.csv)
- lpips_mean : 0.19665729606946805 (results/image_metrics.csv)
- lpips_std : 0.058021244907600335 (results/image_metrics.csv)

### A

- n : 2005 (results/image_metrics.csv)
- psnr_mean : 36.129702447193814 (results/image_metrics.csv)
- psnr_std : 3.058536015212593 (results/image_metrics.csv)
- ssim_mean : 0.889932020287264 (results/image_metrics.csv)
- ssim_std : 0.04717561032588363 (results/image_metrics.csv)
- lpips_mean : 0.06448997666785247 (results/image_metrics.csv)
- lpips_std : 0.0256084987617515 (results/image_metrics.csv)

## Évaluation aval

Source : results/downstream.csv

### bicubic

- f1_macro_mean : 0.3920612771979352 (results/downstream.csv)
- f1_macro_std : 0.04300652377244045 (results/downstream.csv)
- precision_macro_mean : 0.38888641119828415 (results/downstream.csv)
- precision_macro_std : 0.03672139660075426 (results/downstream.csv)
- ci95_low : 0.3650492008314966 (results/downstream.csv)
- ci95_high : 0.4165685140479754 (results/downstream.csv)
- overlap : True (results/downstream.csv)
- overlap_with_hr : True (results/downstream.csv)
- overlap_with_bicubic : False (results/downstream.csv)
- recall_class_0 : 0.3333333333333333 (results/downstream.csv)
- recall_class_1 : 0.5533980582524272 (results/downstream.csv)
- recall_class_2 : 0.5136363636363637 (results/downstream.csv)
- recall_class_3 : 0.08695652173913043 (results/downstream.csv)
- recall_class_4 : 0.47085201793721976 (results/downstream.csv)
- recall_class_5 : 0.6621923937360178 (results/downstream.csv)
- recall_class_6 : 0.9310344827586207 (results/downstream.csv)

### A0

- f1_macro_mean : 0.39613132726857714 (results/downstream.csv)
- f1_macro_std : 0.036596104505866395 (results/downstream.csv)
- precision_macro_mean : 0.39384524655043074 (results/downstream.csv)
- precision_macro_std : 0.03935066871564422 (results/downstream.csv)
- ci95_low : 0.368764240566111 (results/downstream.csv)
- ci95_high : 0.41999262444260826 (results/downstream.csv)
- overlap : True (results/downstream.csv)
- overlap_with_hr : True (results/downstream.csv)
- overlap_with_bicubic : True (results/downstream.csv)
- recall_class_0 : 0.38383838383838387 (results/downstream.csv)
- recall_class_1 : 0.511326860841424 (results/downstream.csv)
- recall_class_2 : 0.5075757575757576 (results/downstream.csv)
- recall_class_3 : 0.08695652173913043 (results/downstream.csv)
- recall_class_4 : 0.4947683109118087 (results/downstream.csv)
- recall_class_5 : 0.652995277156351 (results/downstream.csv)
- recall_class_6 : 0.9310344827586207 (results/downstream.csv)

### A

- f1_macro_mean : 0.3946302807544724 (results/downstream.csv)
- f1_macro_std : 0.035937085108288296 (results/downstream.csv)
- precision_macro_mean : 0.39241451382762554 (results/downstream.csv)
- precision_macro_std : 0.03989461874186651 (results/downstream.csv)
- ci95_low : 0.36648021014125537 (results/downstream.csv)
- ci95_high : 0.4186483293674103 (results/downstream.csv)
- overlap : True (results/downstream.csv)
- overlap_with_hr : True (results/downstream.csv)
- overlap_with_bicubic : True (results/downstream.csv)
- recall_class_0 : 0.3888888888888889 (results/downstream.csv)
- recall_class_1 : 0.5145631067961165 (results/downstream.csv)
- recall_class_2 : 0.49848484848484853 (results/downstream.csv)
- recall_class_3 : 0.08695652173913043 (results/downstream.csv)
- recall_class_4 : 0.49028400597907323 (results/downstream.csv)
- recall_class_5 : 0.6534924185930898 (results/downstream.csv)
- recall_class_6 : 0.9310344827586207 (results/downstream.csv)

### hr

- f1_macro_mean : 0.39449088746637884 (results/downstream.csv)
- f1_macro_std : 0.025120154627084033 (results/downstream.csv)
- precision_macro_mean : 0.3925383303258155 (results/downstream.csv)
- precision_macro_std : 0.03522006755477628 (results/downstream.csv)
- ci95_low : 0.3662653456667196 (results/downstream.csv)
- ci95_high : 0.41797990383622274 (results/downstream.csv)
- overlap : True (results/downstream.csv)
- overlap_with_hr : False (results/downstream.csv)
- overlap_with_bicubic : True (results/downstream.csv)
- recall_class_0 : 0.398989898989899 (results/downstream.csv)
- recall_class_1 : 0.47249190938511326 (results/downstream.csv)
- recall_class_2 : 0.5075757575757577 (results/downstream.csv)
- recall_class_3 : 0.08695652173913043 (results/downstream.csv)
- recall_class_4 : 0.5067264573991032 (results/downstream.csv)
- recall_class_5 : 0.6480238627889635 (results/downstream.csv)
- recall_class_6 : 0.9310344827586207 (results/downstream.csv)

## Phrases lues sur le champ overlap

Le F1 macro de A est 0.3946302807544724 [IC 0.36648021014125537–0.4186483293674103], celui de A0 est 0.39613132726857714 [IC 0.368764240566111–0.41999262444260826] (source : results/downstream.csv). Le champ overlap de A vaut True ; le champ overlap de A0 vaut True.

Le F1 macro de bicubic est 0.3920612771979352 [IC 0.3650492008314966–0.4165685140479754], celui de hr est 0.39449088746637884 [IC 0.3662653456667196–0.41797990383622274] ; les intervalles se recouvrent (champ overlap_with_hr = True, source : results/downstream.csv).

Le F1 macro de A0 est 0.39613132726857714 [IC 0.368764240566111–0.41999262444260826], celui de hr est 0.39449088746637884 [IC 0.3662653456667196–0.41797990383622274] ; les intervalles se recouvrent (champ overlap_with_hr = True, source : results/downstream.csv).

Le F1 macro de A est 0.3946302807544724 [IC 0.36648021014125537–0.4186483293674103], celui de hr est 0.39449088746637884 [IC 0.3662653456667196–0.41797990383622274] ; les intervalles se recouvrent (champ overlap_with_hr = True, source : results/downstream.csv).

Le F1 macro de A0 est 0.39613132726857714 [IC 0.368764240566111–0.41999262444260826], celui de bicubic est 0.3920612771979352 [IC 0.3650492008314966–0.4165685140479754] ; les intervalles se recouvrent (champ overlap_with_bicubic = True, source : results/downstream.csv).

Le F1 macro de A est 0.3946302807544724 [IC 0.36648021014125537–0.4186483293674103], celui de bicubic est 0.3920612771979352 [IC 0.3650492008314966–0.4165685140479754] ; les intervalles se recouvrent (champ overlap_with_bicubic = True, source : results/downstream.csv).

Le F1 macro de hr est 0.39449088746637884 [IC 0.3662653456667196–0.41797990383622274], celui de bicubic est 0.3920612771979352 [IC 0.3650492008314966–0.4165685140479754] ; les intervalles se recouvrent (champ overlap_with_bicubic = True, source : results/downstream.csv).

Le champ overlap est l'union de overlap_with_hr et de overlap_with_bicubic. S'il vaut True, ne pas conclure à un gain.

## Temps

Source : results/timing.json

```
{
  "A0": {
    "gpu_seconds": 4246.014398880027,
    "wall_seconds": 6750.40242088701,
    "iterations_cible": 100000,
    "device": "cuda",
    "source": "checkpoints/A0/log.json"
  },
  "A": {
    "gpu_seconds": 10934.180411979567,
    "wall_seconds": 13714.033753906622,
    "iterations_cible": 100000,
    "device": "cuda",
    "source": "checkpoints/A/log.json"
  }
}
```
