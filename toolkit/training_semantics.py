"""Small, dependency-light training semantics shared by trainer implementations.

The helpers in this module intentionally depend only on PyTorch so their
numerical behavior can be exercised on CPU without constructing a model.
"""

import math
from numbers import Real
import random
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F


MAX_MULTIRES_NOISE_ITERATIONS = 64


def balanced_timestep_randint_bounds(
    *,
    min_noise_steps: int,
    max_noise_steps: int,
    noise_scheduler: str,
    timestep_type: str,
) -> Tuple[int, int]:
    """Return ``torch.randint`` bounds while preserving legacy schedules.

    ``torch.randint`` excludes its upper bound. The evaluator-aligned Krea
    schedule needs every index from ``min_noise_steps`` through
    ``max_noise_steps`` so all 25 repeated sigma levels have equal support.
    Other scheduler/timestep combinations retain ai-toolkit's historical
    endpoint exclusions.
    """

    if noise_scheduler == "flowmatch":
        upper_bound = max_noise_steps
        if timestep_type == "krea2_eval_sigmas":
            upper_bound += 1
        return min_noise_steps, upper_bound
    return min_noise_steps + 1, max_noise_steps - 1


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


def resolve_multires_noise_config(
    *,
    strict_krea_fields: bool,
    iterations: int,
    discount: float,
) -> Tuple[int, float]:
    """Activate multires noise only inside the owned strict Krea contract."""

    if not strict_krea_fields:
        return 0, 0.3
    return validate_multires_noise_config(iterations, discount)


def pyramid_noise_like(
    noise: torch.Tensor,
    *,
    iterations: int,
    discount: float,
    generator: Optional[torch.Generator] = None,
    ratio_source: Optional[Callable[[], float]] = None,
) -> torch.Tensor:
    """Add Kohya-style multi-resolution noise and normalize its variance.

    The reference algorithm draws pyramid ratios from Python's RNG and tensors
    from Torch's device RNG. Keeping those streams separate also avoids six
    accelerator synchronizations per training step (which a GPU ``.item()``
    implementation would introduce). ``generator`` controls tensor draws and
    ``ratio_source`` can bind the Python-ratio stream in tests. With zero
    iterations the original tensor is returned without validation, allocation,
    or consuming either RNG; this is the byte-equivalent inactive path.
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
    draw_ratio = random.random if ratio_source is None else ratio_source
    for iteration in range(iterations):
        ratio_draw = draw_ratio()
        if (
            isinstance(ratio_draw, bool)
            or not isinstance(ratio_draw, Real)
            or not math.isfinite(float(ratio_draw))
            or not 0.0 <= float(ratio_draw) < 1.0
        ):
            raise ValueError("multi-resolution ratio source must return [0, 1)")
        ratio = 2.0 + 2.0 * float(ratio_draw)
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


def differential_guidance_is_active(
    *,
    do_differential_guidance: bool,
    do_guidance_loss: bool,
    strict_krea_fields: bool,
) -> bool:
    """Preserve legacy gating while enabling the strict Week-6 contract.

    Historically ai-toolkit only applied differential guidance inside the
    separate guidance-loss mode.  Some existing configs (including our
    immutable fallback) carry ``do_differential_guidance: true`` while relying
    on that behavior.  Only the opt-in strict Krea schema makes the flag
    independent, so repinning the runtime cannot silently change incumbents.
    """

    return bool(
        do_differential_guidance and (do_guidance_loss or strict_krea_fields)
    )
