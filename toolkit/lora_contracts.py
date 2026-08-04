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
KREA2_INTERNAL_TEXT_ENCODER_LORA_PREFIX = "lora_te.model.language_model."
KREA2_COMFY_TEXT_ENCODER_LORA_PREFIX = (
    "text_encoders.qwen3vl_4b.transformer.model."
)


def convert_krea2_text_encoder_lora_for_comfy(
    state_dict: dict, *, enabled: bool
) -> dict:
    """Optionally export Krea TE LoRAs under the pinned Comfy keyspace.

    The public leader artifact uses ai-toolkit's native
    ``lora_te.model.language_model`` prefix. Preserve it by default so the
    positive-control arm stays exact. This explicit opt-in creates a separate
    evaluator-effective arm instead of silently changing the reference recipe.
    """

    if not enabled:
        return state_dict
    converted = {}
    for key, value in state_dict.items():
        if key.startswith(KREA2_INTERNAL_TEXT_ENCODER_LORA_PREFIX):
            key = KREA2_COMFY_TEXT_ENCODER_LORA_PREFIX + key.removeprefix(
                KREA2_INTERNAL_TEXT_ENCODER_LORA_PREFIX
            )
        if key in converted:
            raise ValueError(f"Krea LoRA export key collision: {key}")
        converted[key] = value
    return converted


def convert_krea2_text_encoder_lora_from_comfy(state_dict: dict) -> dict:
    """Map an evaluator-effective Krea TE LoRA back to ai-toolkit keys."""

    converted = {}
    for key, value in state_dict.items():
        if key.startswith(KREA2_COMFY_TEXT_ENCODER_LORA_PREFIX):
            key = KREA2_INTERNAL_TEXT_ENCODER_LORA_PREFIX + key.removeprefix(
                KREA2_COMFY_TEXT_ENCODER_LORA_PREFIX
            )
        if key in converted:
            raise ValueError(f"Krea LoRA load key collision: {key}")
        converted[key] = value
    return converted


def strict_text_encoder_targets(
    train_config: Any,
    explicit_targets: Iterable[str] | None,
) -> Iterable[str] | None:
    """Expose model-specific TE targets only to the strict Krea contract."""

    if not getattr(train_config, "sn56_strict_krea_fields", False):
        return None
    return explicit_targets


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
    """Build optimizer-group LRs with an opt-in split for strict Krea runs.

    ai-toolkit historically parsed ``unet_lr`` and ``text_encoder_lr`` but
    collapsed both LoRA groups back to the global ``lr``. Preserve that exact
    behavior for every ordinary config; only the owned strict Krea contract may
    activate separate group rates.
    """

    if not getattr(train_config, "sn56_strict_krea_fields", False):
        return {
            "text_encoder_lr": train_config.lr,
            "unet_lr": train_config.lr,
        }
    return {
        "text_encoder_lr": train_config.text_encoder_lr,
        "unet_lr": train_config.unet_lr,
    }
