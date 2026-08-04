"""Small, dependency-free contracts shared by LoRA model setup.

Keep these helpers importable without Torch so configuration behavior can be
tested on CPU-only control hosts.  Model-specific target declarations remain
opt-in: callers that do not provide an override retain ai-toolkit's historical
CLIP/PixArt behavior.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


DEFAULT_TEXT_ENCODER_TARGET_MODULES = ("CLIPAttention", "CLIPMLP")
PIXART_TEXT_ENCODER_TARGET_MODULES = ("T5EncoderModel",)
KREA2_TEXT_ENCODER_TARGET_MODULES = ("Qwen3VLTextModel",)


def resolve_text_encoder_target_modules(
    override: Iterable[str] | None,
    *,
    is_pixart: bool,
) -> tuple[str, ...]:
    """Return the exact parent-module classes to receive text-encoder LoRAs."""

    if override is None:
        return (
            PIXART_TEXT_ENCODER_TARGET_MODULES
            if is_pixart
            else DEFAULT_TEXT_ENCODER_TARGET_MODULES
        )

    targets = tuple(str(value).strip() for value in override)
    if not targets or any(not value for value in targets):
        raise ValueError("text-encoder LoRA target override must not be empty")
    return targets


def require_explicit_text_encoder_loras(
    *,
    train_text_encoder: bool,
    explicit_targets: Iterable[str] | None,
    created_modules: int,
) -> None:
    """Fail closed when an opt-in model target matched no trainable modules.

    The explicit-target condition preserves historical behavior for every model
    that still relies on ai-toolkit's generic CLIP/PixArt discovery.
    """

    if train_text_encoder and explicit_targets is not None and created_modules <= 0:
        targets = ", ".join(str(value) for value in explicit_targets)
        raise RuntimeError(
            "train_text_encoder was enabled, but no text-encoder LoRA modules "
            f"matched the model's explicit targets: {targets}"
        )


def lora_optimizer_lr_kwargs(train_config: Any) -> dict[str, float]:
    """Build LoRA optimizer-group LRs without collapsing them to global ``lr``."""

    return {
        "text_encoder_lr": train_config.text_encoder_lr,
        "unet_lr": train_config.unet_lr,
    }
