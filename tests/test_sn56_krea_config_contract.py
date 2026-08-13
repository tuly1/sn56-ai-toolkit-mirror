"""Dependency-light CPU contract for Forge's generated Week-7 Krea configs."""

import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

import pytest
import yaml

from toolkit.sn56_config_validation import validate_strict_krea_train_fields


GENERATED_WEEK7_CONFIGS = (
    Path(__file__).parent / "fixtures" / "week7_f731a34f_train_configs.yaml"
)


def _load_train_config(monkeypatch):
    """Import the real TrainConfig while stubbing unused accelerator surfaces."""

    torch = types.ModuleType("torch")
    torch.Tensor = type("Tensor", (), {})
    torch.Generator = type("Generator", (), {})
    torch.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    torch_nn = types.ModuleType("torch.nn")
    torch_nn_functional = types.ModuleType("torch.nn.functional")
    torch.nn = torch_nn
    torch_nn.functional = torch_nn_functional

    module_stubs = {
        "torch": torch,
        "torch.nn": torch_nn,
        "torch.nn.functional": torch_nn_functional,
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
    module_stubs["toolkit.audio.album_artwork"].add_album_artwork = (
        lambda *args, **kwargs: None
    )
    module_stubs["toolkit.prompt_utils"].PromptEmbeds = type(
        "PromptEmbeds", (), {}
    )
    for name, module in module_stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    sys.modules.pop("toolkit.config_modules", None)
    sys.modules.pop("toolkit.training_semantics", None)
    return importlib.import_module("toolkit.config_modules").TrainConfig


def _generated_week7_train_configs():
    document = yaml.safe_load(GENERATED_WEEK7_CONFIGS.read_text(encoding="utf-8"))
    assert document["source"] == {
        "forge_commit": "f731a34f460aa61f3e6abf6d5292dcec0aecbc34",
        "owned_runtime_commit": "71e133b4e73a716d1094f22355a46be07953b828",
        "base_template": "forge/templates/base_diffusion_krea2.yaml",
        "generator": "ops/experiments/week7/run_hke_factorial.py",
        "dataset_size": 10,
        "hours_to_complete": 0.75,
    }
    assert set(document["configs"]) == {"bridge-owned", "A", "B", "C", "D"}
    return document["configs"]


def _canonical_sha256(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def test_forge_generated_bridge_and_factorial_yaml_reaches_train_config(monkeypatch):
    TrainConfig = _load_train_config(monkeypatch)
    configs = _generated_week7_train_configs()

    expected_generated_yaml_sha256 = {
        "bridge-owned": (
            "24693563c69d3a0a92e0a484ecebc3f023767a131a40700c8fab67a83214ecfd"
        ),
        "A": "24693563c69d3a0a92e0a484ecebc3f023767a131a40700c8fab67a83214ecfd",
        "B": "da1e093fcd4936e509ef7e0d4ec2429fdd6abbf4f666111b5fe3a4c6d7e0ee37",
        "C": "ce3932fef53495854fd88a1f7265063f81ac9541f2b67e9868a792fb0b166c55",
        "D": "d43bbc061f5bf457fd5d2fa5fa3e5a87232c5d648334b4e818468de5d2310626",
    }
    for name, captured in configs.items():
        assert captured["generated_yaml_sha256"] == (
            expected_generated_yaml_sha256[name]
        )
        assert _canonical_sha256(captured["train"]) == captured["train_sha256"]
        validate_strict_krea_train_fields(captured["train"])
        train_config = TrainConfig(**captured["train"])
        assert train_config.diff_output_preservation is False
        assert train_config.diff_output_preservation_multiplier == 1
        assert train_config.diff_output_preservation_class == "person"
        assert train_config.switch_boundary_every == 1


def test_strict_krea_inherited_field_valid_boundaries_reach_train_config(
    monkeypatch,
):
    TrainConfig = _load_train_config(monkeypatch)
    train = _generated_week7_train_configs()["A"]["train"]
    train.update(
        {
            "diff_output_preservation": True,
            "diff_output_preservation_multiplier": 0.0,
            "diff_output_preservation_class": "",
            "switch_boundary_every": 2,
        }
    )

    train_config = TrainConfig(**train)
    assert train_config.diff_output_preservation is True
    assert train_config.diff_output_preservation_multiplier == 0.0
    assert train_config.diff_output_preservation_class == ""
    assert train_config.switch_boundary_every == 2


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("diff_output_preservation", "false", "must be a boolean"),
        ("diff_output_preservation", 0, "must be a boolean"),
        (
            "diff_output_preservation_multiplier",
            True,
            "must be a finite non-negative number",
        ),
        (
            "diff_output_preservation_multiplier",
            "1.0",
            "must be a finite non-negative number",
        ),
        (
            "diff_output_preservation_multiplier",
            float("nan"),
            "must be a finite non-negative number",
        ),
        (
            "diff_output_preservation_multiplier",
            float("inf"),
            "must be a finite non-negative number",
        ),
        pytest.param(
            "diff_output_preservation_multiplier",
            10**10_000,
            "must be a finite non-negative number",
            id="overflowing-integer-multiplier",
        ),
        (
            "diff_output_preservation_multiplier",
            -0.01,
            "must be a finite non-negative number",
        ),
        ("diff_output_preservation_class", None, "must be a string"),
        ("diff_output_preservation_class", 123, "must be a string"),
        ("switch_boundary_every", True, "must be a positive integer"),
        ("switch_boundary_every", 1.0, "must be a positive integer"),
        ("switch_boundary_every", 0, "must be a positive integer"),
        ("switch_boundary_every", -1, "must be a positive integer"),
    ],
)
def test_forge_generated_yaml_rejects_invalid_inherited_field_types(
    monkeypatch, field, bad_value, message
):
    TrainConfig = _load_train_config(monkeypatch)
    train = _generated_week7_train_configs()["C"]["train"]
    train[field] = bad_value

    with pytest.raises(ValueError, match=message):
        TrainConfig(**train)


@pytest.mark.parametrize(
    ("field", "typo"),
    [
        ("diff_output_preservation", "diff_output_preservtion"),
        (
            "diff_output_preservation_multiplier",
            "diff_output_preservation_mulitplier",
        ),
        ("diff_output_preservation_class", "diff_output_preservation_clas"),
        ("switch_boundary_every", "switch_boundry_every"),
    ],
)
def test_forge_generated_yaml_rejects_inherited_field_typos(
    monkeypatch, field, typo
):
    TrainConfig = _load_train_config(monkeypatch)
    train = _generated_week7_train_configs()["D"]["train"]
    train[typo] = train.pop(field)

    with pytest.raises(ValueError, match=typo):
        TrainConfig(**train)
