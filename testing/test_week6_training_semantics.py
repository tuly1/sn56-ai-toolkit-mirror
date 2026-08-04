import ast
from pathlib import Path
import random

import pytest
import torch

from toolkit.training_semantics import (
    MAX_MULTIRES_NOISE_ITERATIONS,
    apply_differential_guidance,
    balanced_timestep_randint_bounds,
    differential_guidance_is_active,
    pyramid_noise_like,
    resolve_multires_noise_config,
    validate_multires_noise_config,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_krea_eval_sigma_randint_includes_last_index_without_changing_legacy():
    assert balanced_timestep_randint_bounds(
        min_noise_steps=0,
        max_noise_steps=999,
        noise_scheduler="flowmatch",
        timestep_type="krea2_eval_sigmas",
    ) == (0, 1000)
    assert balanced_timestep_randint_bounds(
        min_noise_steps=0,
        max_noise_steps=999,
        noise_scheduler="flowmatch",
        timestep_type="linear",
    ) == (0, 999)
    assert balanced_timestep_randint_bounds(
        min_noise_steps=0,
        max_noise_steps=999,
        noise_scheduler="ddpm",
        timestep_type="sigmoid",
    ) == (1, 998)


def _attribute_name(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def test_differential_guidance_math():
    target = torch.tensor([1.0, 3.0, -2.0])
    noise_prediction = torch.tensor([0.0, 1.0, 2.0])

    actual = apply_differential_guidance(target, noise_prediction, 2.5)

    torch.testing.assert_close(
        actual,
        noise_prediction + 2.5 * (target - noise_prediction),
        rtol=0,
        atol=0,
    )


def test_differential_guidance_execution_is_not_nested_under_guidance_loss():
    source_path = REPO_ROOT / "extensions_built_in" / "sd_trainer" / "SDTrainer.py"
    tree = ast.parse(source_path.read_text())
    guidance_loss_if = None
    differential_if = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        name = _attribute_name(node.test)
        if name == "self.train_config.do_guidance_loss":
            guidance_loss_if = node
        elif any(
            isinstance(child, ast.Call)
            and _attribute_name(child.func) == "differential_guidance_is_active"
            for child in ast.walk(node.test)
        ):
            differential_if = node

    assert guidance_loss_if is not None
    assert differential_if is not None
    assert differential_if not in ast.walk(guidance_loss_if)


def test_ungated_guidance_is_strict_opt_in_and_legacy_behavior_is_preserved():
    assert not differential_guidance_is_active(
        do_differential_guidance=True,
        do_guidance_loss=False,
        strict_krea_fields=False,
    )
    assert differential_guidance_is_active(
        do_differential_guidance=True,
        do_guidance_loss=False,
        strict_krea_fields=True,
    )
    assert differential_guidance_is_active(
        do_differential_guidance=True,
        do_guidance_loss=True,
        strict_krea_fields=False,
    )
    assert not differential_guidance_is_active(
        do_differential_guidance=False,
        do_guidance_loss=True,
        strict_krea_fields=True,
    )


def test_inactive_multires_noise_is_identity_and_does_not_consume_rng():
    noise = torch.zeros((1, 2, 8, 8), dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(1234)
    state_before = generator.get_state().clone()
    ratios = random.Random(888)
    ratio_state_before = ratios.getstate()

    result = pyramid_noise_like(
        noise,
        iterations=0,
        discount=0.3,
        generator=generator,
        ratio_source=ratios.random,
    )

    assert result is noise
    torch.testing.assert_close(generator.get_state(), state_before, rtol=0, atol=0)
    assert ratios.getstate() == ratio_state_before


def test_multires_config_is_inert_without_strict_krea_contract():
    assert resolve_multires_noise_config(
        strict_krea_fields=False,
        iterations=6,
        discount=0.9,
    ) == (0, 0.3)
    assert resolve_multires_noise_config(
        strict_krea_fields=True,
        iterations=6,
        discount=0.3,
    ) == (6, 0.3)


def test_multires_noise_is_cpu_deterministic_and_normalized():
    noise = torch.linspace(-1.0, 1.0, 2 * 3 * 16 * 12).reshape(2, 3, 16, 12)
    first_generator = torch.Generator(device="cpu").manual_seed(7821)
    second_generator = torch.Generator(device="cpu").manual_seed(7821)
    first_ratios = random.Random(9812)
    second_ratios = random.Random(9812)

    first = pyramid_noise_like(
        noise,
        iterations=6,
        discount=0.3,
        generator=first_generator,
        ratio_source=first_ratios.random,
    )
    second = pyramid_noise_like(
        noise,
        iterations=6,
        discount=0.3,
        generator=second_generator,
        ratio_source=second_ratios.random,
    )

    assert first.shape == noise.shape
    assert first.dtype == noise.dtype
    assert first.device == noise.device
    assert first is not noise
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(first.std(), torch.tensor(1.0), rtol=1e-6, atol=1e-6)
    assert torch.isfinite(first).all()


def test_multires_ratio_source_is_strictly_validated():
    noise = torch.zeros((1, 2, 8, 8), dtype=torch.float32)
    for invalid in (-0.1, 1.0, float("nan"), True, "0.5"):
        with pytest.raises(ValueError, match="ratio source"):
            pyramid_noise_like(
                noise,
                iterations=1,
                discount=0.3,
                ratio_source=lambda value=invalid: value,
            )


@pytest.mark.parametrize("iterations", [True, 1.5, -1, MAX_MULTIRES_NOISE_ITERATIONS + 1])
def test_multires_iterations_are_strictly_validated(iterations):
    with pytest.raises((TypeError, ValueError)):
        validate_multires_noise_config(iterations, 0.3)


@pytest.mark.parametrize("discount", [True, "0.3", -0.1, 1.1, float("nan"), float("inf")])
def test_multires_discount_is_strictly_validated(discount):
    with pytest.raises((TypeError, ValueError)):
        validate_multires_noise_config(6, discount)


@pytest.mark.parametrize(
    "noise",
    [
        torch.zeros((1, 2, 8)),
        torch.zeros((1, 2, 8, 8), dtype=torch.int64),
    ],
)
def test_active_multires_noise_rejects_unsupported_tensors(noise):
    with pytest.raises((TypeError, ValueError)):
        pyramid_noise_like(noise, iterations=1, discount=0.3)
