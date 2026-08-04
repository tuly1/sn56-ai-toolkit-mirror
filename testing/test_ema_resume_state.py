from pathlib import Path
from importlib.machinery import ModuleSpec
import sys
import types

import pytest
import torch

# EMA imports one optimizer utility whose optional quantization dependency is
# irrelevant to these CPU state tests.  Supply only its type marker when the
# optional package is not installed in the test environment.
try:
    import optimum.quanto  # noqa: F401
except ModuleNotFoundError:
    optimum_module = types.ModuleType("optimum")
    quanto_module = types.ModuleType("optimum.quanto")
    # Keep the optional-dependency shim importlib-compatible.  Diffusers probes
    # ``find_spec('optimum')`` during another contract module's collection; a
    # bare ModuleType in sys.modules makes that probe raise ValueError.
    optimum_module.__spec__ = ModuleSpec("optimum", loader=None, is_package=True)
    optimum_module.__path__ = []
    quanto_module.__spec__ = ModuleSpec("optimum.quanto", loader=None)
    quanto_module.QBytesTensor = type("QBytesTensor", (), {})
    optimum_module.quanto = quanto_module
    sys.modules["optimum"] = optimum_module
    sys.modules["optimum.quanto"] = quanto_module

from toolkit.ema import (
    EMA_RESUME_TRANSACTION_FILENAME,
    EMA_STATE_FORMAT_VERSION,
    ExponentialMovingAverage,
    component_consistent_ema_recovery_enabled,
    invalidate_ema_resume_transaction,
    load_ema_state,
    require_component_consistent_ema_recovery,
    resumable_ema_enabled,
    save_ema_resume_transaction,
    save_ema_state,
    validate_ema_resume_transaction,
)


def test_component_consistent_ema_recovery_is_strictly_opt_in():
    strict_config = types.SimpleNamespace(
        sn56_strict_krea_fields=True,
        ema_config=types.SimpleNamespace(use_ema=True),
    )
    assert component_consistent_ema_recovery_enabled(strict_config)
    assert resumable_ema_enabled(strict_config)
    assert not component_consistent_ema_recovery_enabled(
        types.SimpleNamespace(
            sn56_strict_krea_fields=False,
            ema_config=types.SimpleNamespace(use_ema=True),
        )
    )
    assert not component_consistent_ema_recovery_enabled(
        types.SimpleNamespace(
            sn56_strict_krea_fields=True,
            ema_config=types.SimpleNamespace(use_ema=False),
        )
    )
    assert not component_consistent_ema_recovery_enabled(types.SimpleNamespace())


def test_ema_state_round_trip_without_transient_eval_parameters(tmp_path: Path):
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    ema = ExponentialMovingAverage([parameter], decay=0.8, use_num_updates=True)
    parameter.data.copy_(torch.tensor([3.0, 4.0]))
    ema.update()
    expected_shadow = ema.shadow_params[0].clone()

    # Exercise the same eval/train swap used by checkpoint saving. The
    # collected raw weights must not leak into the persisted recovery sidecar.
    ema.eval()
    assert ema.collected_params is not None
    ema.train()

    state_path = tmp_path / "ema.pt"
    save_ema_state(ema, str(state_path))
    raw_state = torch.load(state_path, map_location="cpu", weights_only=True)

    assert raw_state["format_version"] == EMA_STATE_FORMAT_VERSION
    assert raw_state["collected_params"] is None
    torch.testing.assert_close(raw_state["training_params"][0], torch.tensor([3.0, 4.0]))
    assert not (tmp_path / "ema.pt.tmp").exists()

    restored_parameter = torch.nn.Parameter(torch.tensor([20.0, 30.0]))
    restored = ExponentialMovingAverage(
        [restored_parameter], decay=0.1, use_num_updates=True
    )
    load_ema_state(restored, str(state_path))

    assert restored.decay == ema.decay
    assert restored.num_updates == ema.num_updates
    assert restored.collected_params is None
    torch.testing.assert_close(restored.shadow_params[0], expected_shadow)
    torch.testing.assert_close(restored_parameter, torch.tensor([3.0, 4.0]))


def test_ema_resume_rejects_wrong_parameter_topology(tmp_path: Path):
    source_parameter = torch.nn.Parameter(torch.tensor([1.0]))
    source = ExponentialMovingAverage([source_parameter], decay=0.8)
    source.eval()
    source.train()
    state_path = tmp_path / "ema.pt"
    save_ema_state(source, str(state_path))

    first = torch.nn.Parameter(torch.tensor([1.0]))
    second = torch.nn.Parameter(torch.tensor([2.0]))
    target = ExponentialMovingAverage([first, second], decay=0.8)

    with pytest.raises(ValueError, match="wrong number of parameters"):
        load_ema_state(target, str(state_path))


def test_ema_resume_rejects_unknown_format_before_mutation(tmp_path: Path):
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    ema = ExponentialMovingAverage([parameter], decay=0.8)
    original_shadow = ema.shadow_params[0].clone()
    state_path = tmp_path / "ema.pt"
    torch.save(
        {
            "format_version": EMA_STATE_FORMAT_VERSION + 1,
            "decay": 0.1,
            "num_updates": None,
            "shadow_params": [torch.tensor([99.0])],
            "training_params": [torch.tensor([1.0])],
            "collected_params": None,
        },
        state_path,
    )

    with pytest.raises(ValueError, match="Unsupported EMA state format"):
        load_ema_state(ema, str(state_path))

    assert ema.decay == 0.8
    torch.testing.assert_close(ema.shadow_params[0], original_shadow)


def _write_resume_generation(tmp_path: Path, *, step: int = 25):
    checkpoint_path = tmp_path / "model_000000025.safetensors"
    optimizer_path = tmp_path / "optimizer.pt"
    ema_path = tmp_path / "ema.pt"
    transaction_path = tmp_path / EMA_RESUME_TRANSACTION_FILENAME
    checkpoint_path.write_bytes(b"checkpoint-generation-25")
    optimizer_path.write_bytes(b"optimizer-generation-25")
    ema_path.write_bytes(b"ema-generation-25")
    save_ema_resume_transaction(
        checkpoint_path=str(checkpoint_path),
        optimizer_path=str(optimizer_path),
        ema_path=str(ema_path),
        transaction_path=str(transaction_path),
        step=step,
    )
    return checkpoint_path, optimizer_path, ema_path, transaction_path


def test_ema_resume_transaction_round_trip(tmp_path: Path):
    checkpoint_path, optimizer_path, ema_path, transaction_path = (
        _write_resume_generation(tmp_path)
    )

    document = validate_ema_resume_transaction(
        checkpoint_path=str(checkpoint_path),
        optimizer_path=str(optimizer_path),
        ema_path=str(ema_path),
        transaction_path=str(transaction_path),
        expected_step=25,
    )

    assert document["step"] == 25
    assert set(document["components"]) == {"checkpoint", "optimizer", "ema"}
    assert not (tmp_path / f"{EMA_RESUME_TRANSACTION_FILENAME}.tmp").exists()


@pytest.mark.parametrize("mutated_component", ["checkpoint", "optimizer", "ema"])
def test_ema_resume_transaction_rejects_interrupted_overwrite(
    tmp_path: Path, mutated_component: str
):
    checkpoint_path, optimizer_path, ema_path, transaction_path = (
        _write_resume_generation(tmp_path)
    )
    component_paths = {
        "checkpoint": checkpoint_path,
        "optimizer": optimizer_path,
        "ema": ema_path,
    }
    component_paths[mutated_component].write_bytes(b"new-uncommitted-generation")

    with pytest.raises(ValueError, match=f"{mutated_component} digest mismatch"):
        validate_ema_resume_transaction(
            checkpoint_path=str(checkpoint_path),
            optimizer_path=str(optimizer_path),
            ema_path=str(ema_path),
            transaction_path=str(transaction_path),
            expected_step=25,
        )


def test_ema_resume_transaction_is_invalidated_before_overwrite(tmp_path: Path):
    *_, transaction_path = _write_resume_generation(tmp_path)

    invalidate_ema_resume_transaction(str(transaction_path))

    assert not transaction_path.exists()
    invalidate_ema_resume_transaction(str(transaction_path))


def test_ema_resume_transaction_rejects_wrong_checkpoint_step(tmp_path: Path):
    checkpoint_path, optimizer_path, ema_path, transaction_path = (
        _write_resume_generation(tmp_path)
    )

    with pytest.raises(ValueError, match="does not match checkpoint step"):
        validate_ema_resume_transaction(
            checkpoint_path=str(checkpoint_path),
            optimizer_path=str(optimizer_path),
            ema_path=str(ema_path),
            transaction_path=str(transaction_path),
            expected_step=26,
        )


def test_ema_resume_transaction_rejects_missing_commit_marker(tmp_path: Path):
    checkpoint_path, optimizer_path, ema_path, transaction_path = (
        _write_resume_generation(tmp_path)
    )
    transaction_path.unlink()

    with pytest.raises(FileNotFoundError):
        validate_ema_resume_transaction(
            checkpoint_path=str(checkpoint_path),
            optimizer_path=str(optimizer_path),
            ema_path=str(ema_path),
            transaction_path=str(transaction_path),
            expected_step=25,
        )


def test_ema_resume_transaction_rejects_corrupt_commit_marker(tmp_path: Path):
    checkpoint_path, optimizer_path, ema_path, transaction_path = (
        _write_resume_generation(tmp_path)
    )
    transaction_path.write_text("not-json", encoding="utf-8")

    with pytest.raises(ValueError):
        validate_ema_resume_transaction(
            checkpoint_path=str(checkpoint_path),
            optimizer_path=str(optimizer_path),
            ema_path=str(ema_path),
            transaction_path=str(transaction_path),
            expected_step=25,
        )


@pytest.mark.parametrize(
    "missing_component", ["checkpoint", "optimizer", "ema", "transaction"]
)
def test_component_consistent_recovery_aborts_on_missing_component(
    tmp_path: Path, missing_component: str
):
    checkpoint_path, optimizer_path, ema_path, transaction_path = (
        _write_resume_generation(tmp_path)
    )
    component_paths = {
        "checkpoint": checkpoint_path,
        "optimizer": optimizer_path,
        "ema": ema_path,
        "transaction": transaction_path,
    }
    component_paths[missing_component].unlink()

    with pytest.raises(
        RuntimeError,
        match="Component-consistent EMA/optimizer recovery is unavailable",
    ):
        require_component_consistent_ema_recovery(
            checkpoint_path=str(checkpoint_path),
            optimizer_path=str(optimizer_path),
            ema_path=str(ema_path),
            transaction_path=str(transaction_path),
            expected_step=25,
        )


def test_component_consistent_recovery_aborts_on_digest_mismatch(tmp_path: Path):
    checkpoint_path, optimizer_path, ema_path, transaction_path = (
        _write_resume_generation(tmp_path)
    )
    optimizer_path.write_bytes(b"mismatched optimizer generation")

    with pytest.raises(RuntimeError) as raised:
        require_component_consistent_ema_recovery(
            checkpoint_path=str(checkpoint_path),
            optimizer_path=str(optimizer_path),
            ema_path=str(ema_path),
            transaction_path=str(transaction_path),
            expected_step=25,
        )

    assert isinstance(raised.value.__cause__, ValueError)
    assert "optimizer digest mismatch" in str(raised.value.__cause__)


def test_component_consistent_recovery_aborts_on_sidecars_without_checkpoint(
    tmp_path: Path,
):
    _, optimizer_path, ema_path, transaction_path = _write_resume_generation(
        tmp_path
    )

    with pytest.raises(RuntimeError) as raised:
        require_component_consistent_ema_recovery(
            checkpoint_path=None,
            optimizer_path=str(optimizer_path),
            ema_path=str(ema_path),
            transaction_path=str(transaction_path),
            expected_step=25,
        )

    assert isinstance(raised.value.__cause__, ValueError)
    assert "checkpoint path is missing" in str(raised.value.__cause__)
