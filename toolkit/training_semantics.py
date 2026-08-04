"""Small, dependency-light training semantics shared by trainer implementations.

The helpers in this module intentionally depend only on PyTorch so their
numerical behavior can be exercised on CPU without constructing a model.
"""

import math
from numbers import Real
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


MAX_MULTIRES_NOISE_ITERATIONS = 64


def validate_multires_noise_config(iterations: int, discount: float) -> Tuple[int, float]:
    """Validate and normalize the multi-resolution noise configuration.

    ``iterations == 0`` is the explicit inactive setting.  Keeping that case
    explicit lets callers preserve the pre-feature noise tensor and RNG stream
    exactly.  The upper bound prevents accidental configs from constructing an
    unbounded sequence of noise tensors.
    """

    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError("multires_noise_iterations must be an integer")
    if not 0 <= iterations <= MAX_MULTIRES_NOISE_ITERATIONS:
        raise ValueError(
            "multires_noise_iterations must be between 0 and "
            f"{MAX_MULTIRES_NOISE_ITERATIONS}, got {iterations}"
        )

    if isinstance(discount, bool) or not isinstance(discount, Real):
        raise TypeError("multires_noise_discount must be a real number")
    discount = float(discount)
    if not math.isfinite(discount):
        raise ValueError("multires_noise_discount must be finite")
    if not 0.0 <= discount <= 1.0:
        raise ValueError(
            f"multires_noise_discount must be between 0 and 1, got {discount}"
        )

    return iterations, discount


def pyramid_noise_like(
    noise: torch.Tensor,
    *,
    iterations: int,
    discount: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Add Kohya-style multi-resolution noise and normalize its variance.

    A supplied generator makes both the random pyramid ratios and noise draws
    deterministic.  It must be compatible with ``noise.device``.  With zero
    iterations the original tensor is returned without validation, allocation,
    or RNG consumption; this is the byte-equivalent inactive path.
    """

    iterations, discount = validate_multires_noise_config(iterations, discount)
    if iterations == 0:
        return noise

    if not isinstance(noise, torch.Tensor):
        raise TypeError("noise must be a torch.Tensor")
    if noise.ndim != 4:
        raise ValueError(
            "multi-resolution noise currently supports 2D latent tensors "
            f"with shape [batch, channels, height, width], got {tuple(noise.shape)}"
        )
    if not noise.is_floating_point():
        raise TypeError("noise must use a floating-point dtype")
    if any(size <= 0 for size in noise.shape):
        raise ValueError(f"noise dimensions must be positive, got {tuple(noise.shape)}")

    batch, channels, height, width = noise.shape
    result = noise.clone()
    for iteration in range(iterations):
        ratio = 2.0 + 2.0 * torch.rand(
            (), device=noise.device, generator=generator
        ).item()
        level_height = max(1, int(height / (ratio ** iteration)))
        level_width = max(1, int(width / (ratio ** iteration)))
        level_noise = torch.randn(
            (batch, channels, level_height, level_width),
            device=noise.device,
            dtype=noise.dtype,
            generator=generator,
        )
        level_noise = F.interpolate(
            level_noise,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        result.add_(level_noise, alpha=discount ** iteration)
        if level_height == 1 or level_width == 1:
            break

    std = result.float().std()
    if not torch.isfinite(std) or std.item() == 0.0:
        raise ValueError("multi-resolution noise produced a non-finite or zero standard deviation")
    return result / std.to(device=result.device, dtype=result.dtype)


def apply_differential_guidance(
    target: torch.Tensor,
    noise_prediction: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Apply differential guidance independently of classifier-free guidance."""

    return noise_prediction + scale * (target - noise_prediction)
