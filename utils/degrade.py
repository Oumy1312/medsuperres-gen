"""HR 128 px -> LR 32 px. Tenseurs float dans [0, 1]. Paramètres dans le YAML.

Le bicubique n'utilise pas de graine.
Pour blur_noise, graine = 1234 + indice de l'image
(1234 est noise_seed dans configs/data.yaml).
"""
import math

import torch
import torch.nn.functional as F
import yaml
from torchvision.transforms.functional import gaussian_blur

DEFAULT_CONFIG = "configs/data.yaml"


def load_config(config_path=DEFAULT_CONFIG):
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _kernel_size(sigma):
    # Odd width covering about three standard deviations on each side.
    size = int(math.ceil(float(sigma) * 6))
    if size % 2 == 0:
        size += 1
    return max(size, 3)


def _bicubic(image, length):
    out = F.interpolate(
        image.unsqueeze(0),
        size=(length, length),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).squeeze(0)
    # Bicubic ringing can leave a few values outside [0, 1].
    return out.clamp(0.0, 1.0)


def degrade(hr, mode, seed=None, config_path=DEFAULT_CONFIG):
    """Downscale one HR image.

    hr: float tensor, shape 3 x size_hr x size_hr, values in [0, 1].
    mode: "bicubic" or "blur_noise".
    seed : seulement pour blur_noise.
    graine = 1234 + indice de l'image (noise_seed du YAML + index).
    """
    cfg = load_config(config_path)
    lr_size = int(cfg["size_hr"]) // int(cfg["scale"])

    if mode == "bicubic":
        return _bicubic(hr, lr_size)

    if mode == "blur_noise":
        if seed is None:
            raise ValueError("blur_noise requires seed = noise_seed + image index")
        sigma = float(cfg["blur_sigma"])
        kernel = _kernel_size(sigma)
        blurred = gaussian_blur(hr, kernel_size=[kernel, kernel], sigma=[sigma, sigma])
        lr = _bicubic(blurred, lr_size)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        noise = torch.randn(lr.shape, generator=generator, dtype=lr.dtype) * float(cfg["noise_std"])
        return (lr + noise.to(lr.device)).clamp(0.0, 1.0)

    raise ValueError(f"unknown mode: {mode}")
