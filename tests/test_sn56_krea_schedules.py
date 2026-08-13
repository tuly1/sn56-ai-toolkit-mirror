import hashlib
import importlib
import struct
import sys
import types

import pytest
import torch

from toolkit.samplers.custom_flowmatch_sampler import (
    KREA2_EVAL_SCHEDULE_PROVENANCE,
    CustomFlowMatchEulerDiscreteScheduler,
    get_krea2_eval_sigmas,
)
from toolkit.scheduler import CosineAnnealingByGroupLR, get_lr_scheduler
from toolkit.sn56_config_validation import (
    STRICT_KREA_TRAIN_FIELDS,
    validate_strict_krea_train_fields,
)
from toolkit.training_semantics import balanced_timestep_randint_bounds


def test_krea2_eval_sigmas_are_bound_to_pinned_evaluator_contract():
    assert dict(KREA2_EVAL_SCHEDULE_PROVENANCE) == {
        "god_commit": "b026da04b6179cf82945e8736590dd923114342b",
        "god_workflow": "validator/evaluation/comfy_workflows/lora_krea2.json",
        "god_constants": "validator/evaluation/constants.py",
        "comfyui_commit": "091b70edda0c062fc9338a1d7e8e2f94f4c0ad0b",
        "comfyui_scheduler": "comfy/samplers.py:simple_scheduler",
        "comfyui_model_sampling": "comfy/model_sampling.py:ModelSamplingFlux",
        "steps": 25,
        "denoise": 0.8,
        "sampler": "euler",
        "scheduler": "simple",
        "model_sampling_shift": 1.15,
        "model_sampling_grid_steps": 10_000,
    }

    sigmas = get_krea2_eval_sigmas()
    packed = struct.pack("<25f", *sigmas.tolist())

    assert sigmas.dtype == torch.float32
    assert sigmas.shape == (25,)
    assert torch.all(sigmas[:-1] > sigmas[1:])
    assert sigmas[0].item() == pytest.approx(0.9293946027755737, abs=0.0)
    assert sigmas[-1].item() == pytest.approx(0.09536197781562805, abs=0.0)
    assert hashlib.sha256(packed).hexdigest() == (
        "0b4a0d2a15b741647a59f7a19cb0d0df1d0939bdf9702f83fb997b98e01ac619"
    )


def test_krea2_eval_sigmas_expand_deterministically_over_training_grid():
    scheduler = CustomFlowMatchEulerDiscreteScheduler()
    timesteps = scheduler.set_train_timesteps(
        1000, device="cpu", timestep_type="krea2_eval_sigmas"
    )
    unique_timesteps, counts = torch.unique(timesteps, return_counts=True)

    assert timesteps.shape == (1000,)
    assert unique_timesteps.numel() == 25
    assert torch.equal(counts, torch.full_like(counts, 40))
    assert scheduler.sigmas.shape == (1001,)
    assert scheduler.sigmas[-1].item() == 0.0
    assert torch.equal(timesteps, scheduler.sigmas[:-1] * 1000.0)

    # Duplicate timetable entries are intentional and must remain lookup-safe.
    selected_sigmas = scheduler.get_sigmas(
        timesteps[:2], n_dim=4, dtype=torch.float32, device="cpu"
    )
    assert selected_sigmas.shape == (2, 1, 1, 1)
    assert torch.equal(selected_sigmas.flatten(), scheduler.sigmas[:2])


def test_krea2_eval_sigma_sampling_bounds_keep_all_levels_equally_reachable():
    scheduler = CustomFlowMatchEulerDiscreteScheduler()
    scheduler.set_train_timesteps(
        1000, device="cpu", timestep_type="krea2_eval_sigmas"
    )
    low, high = balanced_timestep_randint_bounds(
        min_noise_steps=0,
        max_noise_steps=999,
        noise_scheduler="flowmatch",
        timestep_type="krea2_eval_sigmas",
    )

    reachable_indices = torch.arange(low, high)
    _, counts = torch.unique(
        scheduler.timesteps[reachable_indices], return_counts=True
    )

    assert reachable_indices[-1].item() == 999
    assert torch.equal(counts, torch.full_like(counts, 40))


def test_krea2_eval_sigma_allocation_is_balanced_when_grid_is_not_divisible():
    scheduler = CustomFlowMatchEulerDiscreteScheduler()
    timesteps = scheduler.set_train_timesteps(
        53, device="cpu", timestep_type="krea2_eval_sigmas"
    )
    _, counts = torch.unique(timesteps, return_counts=True)

    assert counts.sum().item() == 53
    assert counts.max().item() - counts.min().item() <= 1


@pytest.mark.parametrize("num_timesteps", [0, -1, 1.5, True])
def test_krea2_eval_sigma_schedule_rejects_invalid_grid_size(num_timesteps):
    scheduler = CustomFlowMatchEulerDiscreteScheduler()
    with pytest.raises(ValueError, match="positive integer"):
        scheduler.set_train_timesteps(
            num_timesteps, device="cpu", timestep_type="krea2_eval_sigmas"
        )


def test_existing_linear_timestep_schedule_is_unchanged():
    scheduler = CustomFlowMatchEulerDiscreteScheduler()
    expected = torch.linspace(1000, 1, 7)
    actual = scheduler.set_train_timesteps(7, device="cpu", timestep_type="linear")
    assert torch.equal(actual, expected)


def _two_group_optimizer():
    unet = torch.nn.Parameter(torch.tensor(1.0))
    text_encoder = torch.nn.Parameter(torch.tensor(2.0))
    return torch.optim.SGD(
        [
            {"params": [unet], "lr": 1.0e-4},
            {"params": [text_encoder], "lr": 2.5e-7},
        ]
    )


def test_cosine_by_group_reaches_independent_floors_and_holds_them():
    optimizer = _two_group_optimizer()
    scheduler = get_lr_scheduler(
        "cosine_by_group",
        optimizer,
        total_iters=10,
        min_lr_by_initial_lr={"0.00000025": 0.0, "0.0001": 1.0e-5},
    )

    assert isinstance(scheduler, CosineAnnealingByGroupLR)
    assert [group["lr"] for group in optimizer.param_groups] == [1.0e-4, 2.5e-7]

    for _ in range(5):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(5.5e-5)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(1.25e-7)

    for _ in range(5):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-5)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.0)

    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-5)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("scheduler_kwargs", "message"),
    [
        (
            {
                "total_iters": 10,
                "min_lr_by_initial_lr": {"0.0001": 1.0e-5},
                "typo": 1,
            },
            "Unknown cosine_by_group parameter",
        ),
        ({"total_iters": 10}, "Missing cosine_by_group parameter"),
        (
            {"total_iters": 0, "min_lr_by_initial_lr": {"0.0001": 1.0e-5}},
            "positive integer",
        ),
        (
            {
                "total_iters": 10,
                "min_lr_by_initial_lr": {
                    "0.0001": 1.0e-5,
                    "1e-4": 1.0e-5,
                    "0.00000025": 0.0,
                },
            },
            "Duplicate",
        ),
        (
            {
                "total_iters": 10,
                "min_lr_by_initial_lr": {
                    "0.0001": 2.0e-4,
                    "0.00000025": 0.0,
                },
            },
            "between 0 and the initial LR",
        ),
        (
            {
                "total_iters": 10,
                "min_lr_by_initial_lr": {
                    "0.0001": 1.0e-5,
                    "0.00000025": 0.0,
                    "0.001": 0.0,
                },
            },
            "Unused",
        ),
    ],
)
def test_cosine_by_group_rejects_ambiguous_or_invalid_configuration(
    scheduler_kwargs, message
):
    optimizer = _two_group_optimizer()
    with pytest.raises(ValueError, match=message):
        get_lr_scheduler("cosine_by_group", optimizer, **scheduler_kwargs)


def test_cosine_by_group_requires_every_optimizer_group_to_be_mapped():
    optimizer = _two_group_optimizer()
    with pytest.raises(ValueError, match="param group 1"):
        get_lr_scheduler(
            "cosine_by_group",
            optimizer,
            total_iters=10,
            min_lr_by_initial_lr={"0.0001": 1.0e-5},
        )


def test_existing_cosine_scheduler_is_unchanged():
    optimizer = _two_group_optimizer()
    scheduler = get_lr_scheduler("cosine", optimizer, total_iters=10, eta_min=0.0)
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert scheduler.T_max == 10


def _strict_leader_train_config():
    return {
        "sn56_strict_krea_fields": True,
        "timestep_type": "krea2_eval_sigmas",
        "lr_scheduler": "cosine_by_group",
        "lr_scheduler_params": {
            "min_lr_by_initial_lr": {
                "0.00000025": 0.0,
                "0.0001": 1.0e-5,
            }
        },
    }


def test_strict_krea_train_field_allowlist_is_exact():
    assert STRICT_KREA_TRAIN_FIELDS == {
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


def test_strict_krea_config_rejects_top_level_and_nested_typos():
    valid = _strict_leader_train_config()
    validate_strict_krea_train_fields(valid)

    top_level_typo = {**valid, "differential_guidance_sclae": 12.0}
    with pytest.raises(ValueError, match="differential_guidance_sclae"):
        validate_strict_krea_train_fields(top_level_typo)

    nested_typo = {
        **valid,
        "lr_scheduler_params": {"min_lr_by_intial_lr": {"0.0001": 0.0}},
    }
    with pytest.raises(ValueError, match="min_lr_by_intial_lr"):
        validate_strict_krea_train_fields(nested_typo)

    value_typo = {**valid, "timestep_type": "krea2_eval_sigma"}
    with pytest.raises(ValueError, match="krea2_eval_sigma"):
        validate_strict_krea_train_fields(value_typo)

    ema_typo = {
        **valid,
        "ema_config": {"use_emaa": True, "ema_decay": 0.995},
    }
    with pytest.raises(ValueError, match="use_emaa"):
        validate_strict_krea_train_fields(ema_typo)

    validate_strict_krea_train_fields(
        {**valid, "ema_config": {"use_ema": True, "ema_decay": 0.995}}
    )


def test_strict_krea_validation_is_explicitly_opt_in():
    validate_strict_krea_train_fields({"legacy_unknown_field": True})
    with pytest.raises(ValueError, match="must be a boolean"):
        validate_strict_krea_train_fields({"sn56_strict_krea_fields": "true"})


def test_train_config_invokes_strict_krea_validation(monkeypatch):
    # config_modules has optional heavyweight imports unrelated to TrainConfig;
    # stub only those import surfaces so this remains a focused CPU unit test.
    module_stubs = {
        "torchaudio": types.ModuleType("torchaudio"),
        "torchao": types.ModuleType("torchao"),
        "torchao.quantization": types.ModuleType("torchao.quantization"),
        "torchao.quantization.quant_primitives": types.ModuleType(
            "torchao.quantization.quant_primitives"
        ),
        "toolkit.audio.album_artwork": types.ModuleType(
            "toolkit.audio.album_artwork"
        ),
        "toolkit.prompt_utils": types.ModuleType("toolkit.prompt_utils"),
    }
    module_stubs[
        "torchao.quantization.quant_primitives"
    ]._DTYPE_TO_BIT_WIDTH = {}
    module_stubs["toolkit.audio.album_artwork"].add_album_artwork = lambda *a, **k: None
    module_stubs["toolkit.prompt_utils"].PromptEmbeds = type("PromptEmbeds", (), {})
    for name, module in module_stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    sys.modules.pop("toolkit.config_modules", None)
    config_modules = importlib.import_module("toolkit.config_modules")

    bad_config = _strict_leader_train_config()
    bad_config["differential_guidance_sclae"] = 12.0
    with pytest.raises(ValueError, match="differential_guidance_sclae"):
        config_modules.TrainConfig(**bad_config)

    train_config = config_modules.TrainConfig(**_strict_leader_train_config())
    assert train_config.sn56_strict_krea_fields is True
    assert train_config.timestep_type == "krea2_eval_sigmas"
