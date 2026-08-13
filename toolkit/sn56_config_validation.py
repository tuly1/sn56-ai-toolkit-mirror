"""Fail-closed validation for explicitly opted-in SN56 Krea configurations.

The upstream ai-toolkit configuration objects intentionally accept unknown keys for
forward compatibility.  Tournament configurations cannot safely make that trade:
a misspelled score-critical field silently falling back to a default is worse than
rejecting the run.  This module keeps the stricter contract opt-in so existing
public configurations retain their current behaviour.
"""

from collections.abc import Mapping
import math
from typing import Any


STRICT_KREA_TRAIN_FIELDS = frozenset(
    {
        "batch_size",
        "bypass_guidance_embedding",
        "steps",
        "gradient_accumulation",
        "train_unet",
        "train_text_encoder",
        "gradient_checkpointing",
        "noise_scheduler",
        "optimizer",
        "timestep_type",
        "content_or_style",
        "optimizer_params",
        "unload_text_encoder",
        "cache_text_embeddings",
        "lr",
        "unet_lr",
        "text_encoder_lr",
        "lr_scheduler",
        "lr_scheduler_params",
        "ema_config",
        "skip_first_sample",
        "force_first_sample",
        "disable_sampling",
        "dtype",
        "diff_output_preservation",
        "diff_output_preservation_multiplier",
        "diff_output_preservation_class",
        "switch_boundary_every",
        "loss_type",
        "do_differential_guidance",
        "differential_guidance_scale",
        "multires_noise_iterations",
        "multires_noise_discount",
        "noise_offset",
        "sn56_strict_krea_fields",
        "sn56_krea_comfy_text_encoder_export",
    }
)

STRICT_KREA_TIMESTEP_TYPES = frozenset({"linear", "krea2_eval_sigmas"})
STRICT_KREA_LR_SCHEDULERS = frozenset({"constant", "cosine_by_group"})
COSINE_BY_GROUP_CONFIG_FIELDS = frozenset({"min_lr_by_initial_lr"})
EMA_CONFIG_FIELDS = frozenset(
    {"use_ema", "ema_decay", "use_feedback", "param_multiplier"}
)


def validate_strict_krea_train_fields(kwargs: Mapping[str, Any]) -> None:
    """Validate the score-critical Krea train schema when explicitly enabled.

    ``sn56_strict_krea_fields`` must be a real boolean.  When it is ``True``,
    unknown top-level train keys, unsupported bundle timestep/scheduler names,
    and unknown scheduler parameters are rejected before defaults can mask a
    typo.  Validation of scheduler parameter *values* remains in
    :func:`toolkit.scheduler.get_lr_scheduler`, where optimizer-group context is
    available.
    """

    strict = kwargs.get("sn56_strict_krea_fields", False)
    if not isinstance(strict, bool):
        raise ValueError("sn56_strict_krea_fields must be a boolean")
    if not strict:
        return

    comfy_te_export = kwargs.get("sn56_krea_comfy_text_encoder_export", False)
    if not isinstance(comfy_te_export, bool):
        raise ValueError("sn56_krea_comfy_text_encoder_export must be a boolean")

    unknown_fields = sorted(set(kwargs) - STRICT_KREA_TRAIN_FIELDS)
    if unknown_fields:
        raise ValueError(
            "Unknown score-critical Krea train field(s): "
            + ", ".join(unknown_fields)
        )

    diff_output_preservation = kwargs.get("diff_output_preservation", False)
    if not isinstance(diff_output_preservation, bool):
        raise ValueError("diff_output_preservation must be a boolean")

    diff_output_preservation_multiplier = kwargs.get(
        "diff_output_preservation_multiplier", 1.0
    )
    if isinstance(diff_output_preservation_multiplier, bool) or not isinstance(
        diff_output_preservation_multiplier, (int, float)
    ):
        raise ValueError(
            "diff_output_preservation_multiplier must be a finite non-negative number"
        )
    try:
        multiplier_is_finite = math.isfinite(diff_output_preservation_multiplier)
    except (OverflowError, TypeError):
        multiplier_is_finite = False
    if not multiplier_is_finite or diff_output_preservation_multiplier < 0:
        raise ValueError(
            "diff_output_preservation_multiplier must be a finite non-negative number"
        )

    diff_output_preservation_class = kwargs.get(
        "diff_output_preservation_class", ""
    )
    if not isinstance(diff_output_preservation_class, str):
        raise ValueError("diff_output_preservation_class must be a string")

    switch_boundary_every = kwargs.get("switch_boundary_every", 1)
    if (
        isinstance(switch_boundary_every, bool)
        or not isinstance(switch_boundary_every, int)
        or switch_boundary_every < 1
    ):
        raise ValueError("switch_boundary_every must be a positive integer")

    timestep_type = kwargs.get("timestep_type", "sigmoid")
    if timestep_type not in STRICT_KREA_TIMESTEP_TYPES:
        raise ValueError(
            f"Unsupported strict Krea timestep_type {timestep_type!r}; expected one of "
            f"{sorted(STRICT_KREA_TIMESTEP_TYPES)}"
        )

    lr_scheduler = kwargs.get("lr_scheduler", "constant")
    if lr_scheduler not in STRICT_KREA_LR_SCHEDULERS:
        raise ValueError(
            f"Unsupported strict Krea lr_scheduler {lr_scheduler!r}; expected one of "
            f"{sorted(STRICT_KREA_LR_SCHEDULERS)}"
        )

    scheduler_params = kwargs.get("lr_scheduler_params", {})
    if not isinstance(scheduler_params, Mapping):
        raise ValueError("lr_scheduler_params must be a mapping in strict Krea mode")

    if lr_scheduler == "cosine_by_group":
        unknown_scheduler_fields = sorted(
            set(scheduler_params) - COSINE_BY_GROUP_CONFIG_FIELDS
        )
        if unknown_scheduler_fields:
            raise ValueError(
                "Unknown cosine_by_group lr_scheduler_params field(s): "
                + ", ".join(unknown_scheduler_fields)
            )
        missing_scheduler_fields = sorted(
            COSINE_BY_GROUP_CONFIG_FIELDS - set(scheduler_params)
        )
        if missing_scheduler_fields:
            raise ValueError(
                "Missing cosine_by_group lr_scheduler_params field(s): "
                + ", ".join(missing_scheduler_fields)
            )
    elif scheduler_params:
        raise ValueError(
            "lr_scheduler_params must be empty for constant in strict Krea mode"
        )

    ema_config = kwargs.get("ema_config")
    if ema_config is not None:
        if not isinstance(ema_config, Mapping):
            raise ValueError("ema_config must be a mapping in strict Krea mode")
        unknown_ema_fields = sorted(set(ema_config) - EMA_CONFIG_FIELDS)
        if unknown_ema_fields:
            raise ValueError(
                "Unknown strict Krea ema_config field(s): "
                + ", ".join(unknown_ema_fields)
            )
        if "use_ema" not in ema_config or not isinstance(
            ema_config["use_ema"], bool
        ):
            raise ValueError("ema_config.use_ema must be a boolean")
        for field in ("use_feedback",):
            if field in ema_config and not isinstance(ema_config[field], bool):
                raise ValueError(f"ema_config.{field} must be a boolean")
        for field in ("ema_decay", "param_multiplier"):
            if field not in ema_config:
                continue
            value = ema_config[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"ema_config.{field} must be a finite number")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"ema_config.{field} must be a finite number")
            if field == "ema_decay" and not 0.0 <= value <= 1.0:
                raise ValueError("ema_config.ema_decay must be between 0 and 1")
            if field == "param_multiplier" and value <= 0.0:
                raise ValueError("ema_config.param_multiplier must be positive")
