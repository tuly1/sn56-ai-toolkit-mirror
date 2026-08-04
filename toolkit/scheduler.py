import math
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from numbers import Real

import torch
from typing import Optional
from diffusers.optimization import SchedulerType, TYPE_TO_SCHEDULER_FUNCTION, get_constant_schedule_with_warmup


class CosineAnnealingByGroupLR(torch.optim.lr_scheduler.LambdaLR):
    """Cosine decay with an independently configured floor per LR group."""

    def __init__(self, optimizer, total_iters, min_lrs):
        self.total_iters = total_iters
        self.min_lrs = tuple(min_lrs)

        lr_lambdas = []
        for initial_lr, min_lr in zip(
            (group["lr"] for group in optimizer.param_groups), self.min_lrs
        ):
            if initial_lr == 0.0:
                lr_lambdas.append(lambda _step: 1.0)
                continue

            def cosine_factor(step, base=initial_lr, floor=min_lr, end=total_iters):
                clamped_step = min(max(step, 0), end)
                lr = floor + (base - floor) * (
                    1.0 + math.cos(math.pi * clamped_step / end)
                ) / 2.0
                return lr / base

            lr_lambdas.append(cosine_factor)

        super().__init__(optimizer, lr_lambda=lr_lambdas)


def _as_finite_decimal(value, label):
    if isinstance(value, bool) or not isinstance(value, (str, Real)):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not result.is_finite():
        raise ValueError(f"{label} must be a finite number")
    return result


def _validate_cosine_by_group(optimizer, kwargs):
    allowed_fields = {"total_iters", "min_lr_by_initial_lr"}
    unknown_fields = sorted(set(kwargs) - allowed_fields)
    if unknown_fields:
        raise ValueError(
            "Unknown cosine_by_group parameter(s): " + ", ".join(unknown_fields)
        )

    missing_fields = sorted(allowed_fields - set(kwargs))
    if missing_fields:
        raise ValueError(
            "Missing cosine_by_group parameter(s): " + ", ".join(missing_fields)
        )

    total_iters = kwargs["total_iters"]
    if isinstance(total_iters, bool) or not isinstance(total_iters, int) or total_iters <= 0:
        raise ValueError("cosine_by_group total_iters must be a positive integer")

    floor_mapping = kwargs["min_lr_by_initial_lr"]
    if not isinstance(floor_mapping, Mapping) or not floor_mapping:
        raise ValueError(
            "cosine_by_group min_lr_by_initial_lr must be a non-empty mapping"
        )

    floors_by_initial_lr = {}
    for raw_initial_lr, raw_min_lr in floor_mapping.items():
        initial_lr = _as_finite_decimal(
            raw_initial_lr, "min_lr_by_initial_lr key"
        )
        min_lr = _as_finite_decimal(
            raw_min_lr, f"minimum LR for initial LR {raw_initial_lr!r}"
        )
        if initial_lr < 0:
            raise ValueError("min_lr_by_initial_lr keys must be non-negative")
        if min_lr < 0 or min_lr > initial_lr:
            raise ValueError(
                f"minimum LR for initial LR {raw_initial_lr!r} must be between 0 "
                "and the initial LR"
            )
        if initial_lr in floors_by_initial_lr:
            raise ValueError(
                f"Duplicate min_lr_by_initial_lr key after numeric normalization: "
                f"{raw_initial_lr!r}"
            )
        floors_by_initial_lr[initial_lr] = float(min_lr)

    group_initial_lrs = []
    min_lrs = []
    for index, group in enumerate(optimizer.param_groups):
        raw_group_lr = group.get("initial_lr", group.get("lr"))
        group_lr = _as_finite_decimal(
            raw_group_lr, f"optimizer param group {index} initial LR"
        )
        if group_lr < 0:
            raise ValueError(
                f"optimizer param group {index} initial LR must be non-negative"
            )
        if group_lr not in floors_by_initial_lr:
            raise ValueError(
                f"No min_lr_by_initial_lr entry for optimizer param group {index} "
                f"initial LR {raw_group_lr!r}"
            )
        group_initial_lrs.append(group_lr)
        min_lrs.append(floors_by_initial_lr[group_lr])

    unused_lrs = sorted(set(floors_by_initial_lr) - set(group_initial_lrs))
    if unused_lrs:
        raise ValueError(
            "Unused min_lr_by_initial_lr entr"
            + ("y: " if len(unused_lrs) == 1 else "ies: ")
            + ", ".join(str(value) for value in unused_lrs)
        )

    return total_iters, min_lrs


def get_lr_scheduler(
        name: Optional[str],
        optimizer: torch.optim.Optimizer,
        **kwargs,
):
    if name == "cosine_by_group":
        total_iters, min_lrs = _validate_cosine_by_group(optimizer, kwargs)
        return CosineAnnealingByGroupLR(
            optimizer,
            total_iters=total_iters,
            min_lrs=min_lrs,
        )
    elif name == "cosine":
        if 'total_iters' in kwargs:
            kwargs['T_max'] = kwargs.pop('total_iters')
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, **kwargs
        )
    elif name == "cosine_with_restarts":
        if 'total_iters' in kwargs:
            kwargs['T_0'] = kwargs.pop('total_iters')
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, **kwargs
        )
    elif name == "step":

        return torch.optim.lr_scheduler.StepLR(
            optimizer, **kwargs
        )
    elif name == "constant":
        if 'factor' not in kwargs:
            kwargs['factor'] = 1.0

        return torch.optim.lr_scheduler.ConstantLR(optimizer, **kwargs)
    elif name == "linear":

        return torch.optim.lr_scheduler.LinearLR(
            optimizer, **kwargs
        )
    elif name == 'constant_with_warmup':
        # see if num_warmup_steps is in kwargs
        if 'num_warmup_steps' not in kwargs:
            print(f"WARNING: num_warmup_steps not in kwargs. Using default value of 1000")
            kwargs['num_warmup_steps'] = 1000
        del kwargs['total_iters']
        return get_constant_schedule_with_warmup(optimizer, **kwargs)
    else:
        # try to use a diffusers scheduler
        print(f"Trying to use diffusers scheduler {name}")
        try:
            name = SchedulerType(name)
            schedule_func = TYPE_TO_SCHEDULER_FUNCTION[name]
            return schedule_func(optimizer, **kwargs)
        except Exception as e:
            print(e)
            pass
        raise ValueError(
            "Scheduler must be cosine_by_group, cosine, cosine_with_restarts, "
            "step, linear or constant"
        )
