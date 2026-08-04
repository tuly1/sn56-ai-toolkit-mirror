from __future__ import division
from __future__ import unicode_literals

from typing import Iterable, Optional
import hashlib
import json
import os
import weakref
import copy
import contextlib
from toolkit.optimizers.optimizer_utils import copy_stochastic

import torch


# Partially based on:
# https://github.com/tensorflow/tensorflow/blob/r1.13/tensorflow/python/training/moving_averages.py
class ExponentialMovingAverage:
    """
    Maintains (exponential) moving average of a set of parameters.

    Args:
        parameters: Iterable of `torch.nn.Parameter` (typically from
            `model.parameters()`).
            Note that EMA is computed on *all* provided parameters,
            regardless of whether or not they have `requires_grad = True`;
            this allows a single EMA object to be consistantly used even
            if which parameters are trainable changes step to step.

            If you want to some parameters in the EMA, do not pass them
            to the object in the first place. For example:

                ExponentialMovingAverage(
                    parameters=[p for p in model.parameters() if p.requires_grad],
                    decay=0.9
                )

            will ignore parameters that do not require grad.

        decay: The exponential decay.

        use_num_updates: Whether to use number of updates when computing
            averages.
    """

    def __init__(
            self,
            parameters: Iterable[torch.nn.Parameter] = None,
            decay: float = 0.995,
            use_num_updates: bool = False,
            # feeds back the decat to the parameter
            use_feedback: bool = False,
            param_multiplier: float = 1.0
    ):
        if parameters is None:
            raise ValueError("parameters must be provided")
        if decay < 0.0 or decay > 1.0:
            raise ValueError('Decay must be between 0 and 1')
        self.decay = decay
        self.num_updates = 0 if use_num_updates else None
        self.use_feedback = use_feedback
        self.param_multiplier = param_multiplier
        parameters = list(parameters)
        self.shadow_params = [
            p.clone().detach()
            for p in parameters
        ]
        self.collected_params = None
        self._is_train_mode = True
        # By maintaining only a weakref to each parameter,
        # we maintain the old GC behaviour of ExponentialMovingAverage:
        # if the model goes out of scope but the ExponentialMovingAverage
        # is kept, no references to the model or its parameters will be
        # maintained, and the model will be cleaned up.
        self._params_refs = [weakref.ref(p) for p in parameters]

    def _get_parameters(
            self,
            parameters: Optional[Iterable[torch.nn.Parameter]]
    ) -> Iterable[torch.nn.Parameter]:
        if parameters is None:
            parameters = [p() for p in self._params_refs]
            if any(p is None for p in parameters):
                raise ValueError(
                    "(One of) the parameters with which this "
                    "ExponentialMovingAverage "
                    "was initialized no longer exists (was garbage collected);"
                    " please either provide `parameters` explicitly or keep "
                    "the model to which they belong from being garbage "
                    "collected."
                )
            return parameters
        else:
            parameters = list(parameters)
            if len(parameters) != len(self.shadow_params):
                raise ValueError(
                    "Number of parameters passed as argument is different "
                    "from number of shadow parameters maintained by this "
                    "ExponentialMovingAverage"
                )
            return parameters

    def update(
            self,
            parameters: Optional[Iterable[torch.nn.Parameter]] = None
    ) -> None:
        """
        Update currently maintained parameters.

        Call this every time the parameters are updated, such as the result of
        the `optimizer.step()` call.

        Args:
            parameters: Iterable of `torch.nn.Parameter`; usually the same set of
                parameters used to initialize this object. If `None`, the
                parameters with which this `ExponentialMovingAverage` was
                initialized will be used.
        """
        parameters = self._get_parameters(parameters)
        decay = self.decay
        if self.num_updates is not None:
            self.num_updates += 1
            decay = min(
                decay,
                (1 + self.num_updates) / (10 + self.num_updates)
            )
        one_minus_decay = 1.0 - decay
        with torch.no_grad():
            for s_param, param in zip(self.shadow_params, parameters):
                s_param_float = s_param.float()
                if s_param.dtype != torch.float32:
                    s_param_float = s_param_float.to(torch.float32)
                param_float = param
                if param.dtype != torch.float32:
                    param_float = param_float.to(torch.float32)
                tmp = (s_param_float - param_float)
                # tmp will be a new tensor so we can do in-place
                tmp.mul_(one_minus_decay)
                s_param_float.sub_(tmp)
                
                update_param = False
                if self.use_feedback:
                    # make feedback 10x decay
                    param_float.add_(tmp * 10)
                    update_param = True
                
                if self.param_multiplier != 1.0:
                    param_float.mul_(self.param_multiplier)
                    update_param = True
                
                if s_param.dtype !=  torch.float32:
                    copy_stochastic(s_param, s_param_float)
                
                if update_param and param.dtype != torch.float32:
                    copy_stochastic(param, param_float)
                

    def copy_to(
            self,
            parameters: Optional[Iterable[torch.nn.Parameter]] = None
    ) -> None:
        """
        Copy current averaged parameters into given collection of parameters.

        Args:
            parameters: Iterable of `torch.nn.Parameter`; the parameters to be
                updated with the stored moving averages. If `None`, the
                parameters with which this `ExponentialMovingAverage` was
                initialized will be used.
        """
        parameters = self._get_parameters(parameters)
        for s_param, param in zip(self.shadow_params, parameters):
            param.data.copy_(s_param.data)

    def store(
            self,
            parameters: Optional[Iterable[torch.nn.Parameter]] = None
    ) -> None:
        """
        Save the current parameters for restoring later.

        Args:
            parameters: Iterable of `torch.nn.Parameter`; the parameters to be
                temporarily stored. If `None`, the parameters of with which this
                `ExponentialMovingAverage` was initialized will be used.
        """
        parameters = self._get_parameters(parameters)
        self.collected_params = [
            param.clone()
            for param in parameters
        ]

    def restore(
            self,
            parameters: Optional[Iterable[torch.nn.Parameter]] = None
    ) -> None:
        """
        Restore the parameters stored with the `store` method.
        Useful to validate the model with EMA parameters without affecting the
        original optimization process. Store the parameters before the
        `copy_to` method. After validation (or model saving), use this to
        restore the former parameters.

        Args:
            parameters: Iterable of `torch.nn.Parameter`; the parameters to be
                updated with the stored parameters. If `None`, the
                parameters with which this `ExponentialMovingAverage` was
                initialized will be used.
        """
        if self.collected_params is None:
            raise RuntimeError(
                "This ExponentialMovingAverage has no `store()`ed weights "
                "to `restore()`"
            )
        parameters = self._get_parameters(parameters)
        for c_param, param in zip(self.collected_params, parameters):
            param.data.copy_(c_param.data)

    @contextlib.contextmanager
    def average_parameters(
            self,
            parameters: Optional[Iterable[torch.nn.Parameter]] = None
    ):
        r"""
        Context manager for validation/inference with averaged parameters.

        Equivalent to:

            ema.store()
            ema.copy_to()
            try:
                ...
            finally:
                ema.restore()

        Args:
            parameters: Iterable of `torch.nn.Parameter`; the parameters to be
                updated with the stored parameters. If `None`, the
                parameters with which this `ExponentialMovingAverage` was
                initialized will be used.
        """
        parameters = self._get_parameters(parameters)
        self.store(parameters)
        self.copy_to(parameters)
        try:
            yield
        finally:
            self.restore(parameters)

    def to(self, device=None, dtype=None) -> None:
        r"""Move internal buffers of the ExponentialMovingAverage to `device`.

        Args:
            device: like `device` argument to `torch.Tensor.to`
        """
        # .to() on the tensors handles None correctly
        self.shadow_params = [
            p.to(device=device, dtype=dtype)
            if p.is_floating_point()
            else p.to(device=device)
            for p in self.shadow_params
        ]
        if self.collected_params is not None:
            self.collected_params = [
                p.to(device=device, dtype=dtype)
                if p.is_floating_point()
                else p.to(device=device)
                for p in self.collected_params
            ]
        return

    def state_dict(self) -> dict:
        r"""Returns the state of the ExponentialMovingAverage as a dict."""
        # Following PyTorch conventions, references to tensors are returned:
        # "returns a reference to the state and not its copy!" -
        # https://pytorch.org/tutorials/beginner/saving_loading_models.html#what-is-a-state-dict
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow_params": self.shadow_params,
            "collected_params": self.collected_params
        }

    def load_state_dict(self, state_dict: dict) -> None:
        r"""Loads the ExponentialMovingAverage state.

        Args:
            state_dict (dict): EMA state. Should be an object returned
                from a call to :meth:`state_dict`.
        """
        # deepcopy, to be consistent with module API
        state_dict = copy.deepcopy(state_dict)
        self.decay = state_dict["decay"]
        if self.decay < 0.0 or self.decay > 1.0:
            raise ValueError('Decay must be between 0 and 1')
        self.num_updates = state_dict["num_updates"]
        assert self.num_updates is None or isinstance(self.num_updates, int), \
            "Invalid num_updates"

        self.shadow_params = state_dict["shadow_params"]
        assert isinstance(self.shadow_params, list), \
            "shadow_params must be a list"
        assert all(
            isinstance(p, torch.Tensor) for p in self.shadow_params
        ), "shadow_params must all be Tensors"

        self.collected_params = state_dict["collected_params"]
        if self.collected_params is not None:
            assert isinstance(self.collected_params, list), \
                "collected_params must be a list"
            assert all(
                isinstance(p, torch.Tensor) for p in self.collected_params
            ), "collected_params must all be Tensors"
            assert len(self.collected_params) == len(self.shadow_params), \
                "collected_params and shadow_params had different lengths"

        if len(self.shadow_params) == len(self._params_refs):
            # Consistant with torch.optim.Optimizer, cast things to consistant
            # device and dtype with the parameters
            params = [p() for p in self._params_refs]
            # If parameters have been garbage collected, just load the state
            # we were given without change.
            if not any(p is None for p in params):
                # ^ parameter references are still good
                for i, p in enumerate(params):
                    self.shadow_params[i] = self.shadow_params[i].to(
                        device=p.device, dtype=p.dtype
                    )
                    if self.collected_params is not None:
                        self.collected_params[i] = self.collected_params[i].to(
                            device=p.device, dtype=p.dtype
                        )
        else:
            raise ValueError(
                "Tried to `load_state_dict()` with the wrong number of "
                "parameters in the saved state."
            )

    def eval(self):
        if self._is_train_mode:
            with torch.no_grad():
                self.store()
                self.copy_to()
                self._is_train_mode = False

    def train(self):
        if not self._is_train_mode:
            with torch.no_grad():
                self.restore()
                self._is_train_mode = True


EMA_STATE_FORMAT_VERSION = 1
EMA_RESUME_TRANSACTION_FORMAT_VERSION = 1
EMA_RESUME_TRANSACTION_FILENAME = "ema_resume_transaction.json"


def component_consistent_ema_recovery_enabled(train_config) -> bool:
    """Enable component-consistent EMA/optimizer recovery for strict Krea."""

    ema_config = getattr(train_config, "ema_config", None)
    return bool(
        getattr(train_config, "sn56_strict_krea_fields", False)
        and getattr(ema_config, "use_ema", False)
    )


def resumable_ema_enabled(train_config) -> bool:
    """Backward-compatible alias for the strict Krea recovery predicate."""

    return component_consistent_ema_recovery_enabled(train_config)


def _sha256_file(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def invalidate_ema_resume_transaction(file_path: str) -> None:
    """Remove the commit marker before replacing any resume component."""

    try:
        os.remove(file_path)
    except FileNotFoundError:
        pass


def save_ema_resume_transaction(
    *,
    checkpoint_path: str,
    optimizer_path: str,
    ema_path: str,
    transaction_path: str,
    step: int,
) -> dict:
    """Commit a generation only after all three resume files are durable."""

    components = {}
    for name, path in (
        ("checkpoint", checkpoint_path),
        ("optimizer", optimizer_path),
        ("ema", ema_path),
    ):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"EMA resume {name} is missing: {path}")
        components[name] = {
            "filename": os.path.basename(path),
            "sha256": _sha256_file(path),
        }

    document = {
        "format_version": EMA_RESUME_TRANSACTION_FORMAT_VERSION,
        "step": int(step),
        "components": components,
    }
    temporary_path = f"{transaction_path}.tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(document, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, transaction_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
    return document


def validate_ema_resume_transaction(
    *,
    checkpoint_path: Optional[str],
    optimizer_path: str,
    ema_path: str,
    transaction_path: str,
    expected_step: Optional[int] = None,
) -> dict:
    """Validate that checkpoint, optimizer, and EMA belong to one generation."""

    with open(transaction_path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise ValueError("EMA resume transaction must be a dictionary")
    if document.get("format_version") != EMA_RESUME_TRANSACTION_FORMAT_VERSION:
        raise ValueError("Unsupported EMA resume transaction format")
    step = document.get("step")
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("EMA resume transaction step must be a non-negative integer")
    if expected_step is not None and step != int(expected_step):
        raise ValueError(
            f"EMA resume transaction step {step} does not match checkpoint step "
            f"{int(expected_step)}"
        )

    components = document.get("components")
    if not isinstance(components, dict) or set(components) != {
        "checkpoint",
        "optimizer",
        "ema",
    }:
        raise ValueError("EMA resume transaction components are invalid")
    for name, path in (
        ("checkpoint", checkpoint_path),
        ("optimizer", optimizer_path),
        ("ema", ema_path),
    ):
        if not path:
            raise ValueError(f"EMA resume transaction {name} path is missing")
        component = components.get(name)
        if not isinstance(component, dict) or set(component) != {
            "filename",
            "sha256",
        }:
            raise ValueError(f"EMA resume transaction {name} record is invalid")
        if component["filename"] != os.path.basename(path):
            raise ValueError(f"EMA resume transaction {name} filename mismatch")
        if not os.path.isfile(path):
            raise ValueError(f"EMA resume transaction {name} file is missing")
        actual_digest = _sha256_file(path)
        if component["sha256"] != actual_digest:
            raise ValueError(f"EMA resume transaction {name} digest mismatch")
    return document


def require_component_consistent_ema_recovery(
    *,
    checkpoint_path: Optional[str],
    optimizer_path: str,
    ema_path: str,
    transaction_path: str,
    expected_step: Optional[int] = None,
) -> dict:
    """Fail closed unless every recovery component is one committed generation."""

    try:
        return validate_ema_resume_transaction(
            checkpoint_path=checkpoint_path,
            optimizer_path=optimizer_path,
            ema_path=ema_path,
            transaction_path=transaction_path,
            expected_step=expected_step,
        )
    except Exception as error:
        raise RuntimeError(
            "Component-consistent EMA/optimizer recovery is unavailable: "
            "checkpoint, optimizer, EMA state, and transaction marker must "
            "form one complete generation"
        ) from error


def save_ema_state(ema: ExponentialMovingAverage, file_path: str) -> None:
    """Persist state for component-consistent EMA/optimizer recovery."""

    state = ema.state_dict()
    if state["collected_params"] is None:
        raise RuntimeError(
            "Component-consistent EMA/optimizer recovery state must be saved "
            "after an eval/train checkpoint swap"
        )
    recovery_state = {
        "format_version": EMA_STATE_FORMAT_VERSION,
        "decay": state["decay"],
        "num_updates": state["num_updates"],
        "shadow_params": state["shadow_params"],
        # The model checkpoint contains EMA weights.  Keep the pre-swap live
        # parameters separately so optimizer + EMA recovery uses the live
        # training parameters rather than the averaged export.
        "training_params": state["collected_params"],
        # Never restore the object in eval mode.  training_params are copied
        # directly into the live parameters during load instead.
        "collected_params": None,
    }
    temporary_path = f"{file_path}.tmp"
    try:
        torch.save(recovery_state, temporary_path)
        os.replace(temporary_path, file_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def load_ema_state(ema: ExponentialMovingAverage, file_path: str) -> None:
    """Load an EMA sidecar and validate its on-disk format before mutation."""

    state = torch.load(file_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("EMA state must be a dictionary")
    if state.get("format_version") != EMA_STATE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported EMA state format version: {state.get('format_version')}"
        )
    required_keys = {
        "decay",
        "num_updates",
        "shadow_params",
        "training_params",
        "collected_params",
    }
    missing_keys = required_keys.difference(state)
    if missing_keys:
        raise ValueError(f"EMA state is missing keys: {sorted(missing_keys)}")
    if state["collected_params"] is not None:
        raise ValueError(
            "Component-consistent EMA/optimizer recovery state must not "
            "contain transient collected_params"
        )

    shadow_params = state["shadow_params"]
    training_params = state["training_params"]
    live_params = list(ema._get_parameters(None))
    if not isinstance(shadow_params, list) or not isinstance(training_params, list):
        raise ValueError("EMA shadow_params and training_params must be lists")
    if len(shadow_params) != len(live_params) or len(training_params) != len(live_params):
        raise ValueError(
            "Tried to load EMA state with the wrong number of parameters."
        )
    for shadow_param, training_param, live_param in zip(
        shadow_params, training_params, live_params
    ):
        if not isinstance(shadow_param, torch.Tensor) or not isinstance(training_param, torch.Tensor):
            raise ValueError("EMA shadow_params and training_params must contain tensors")
        if shadow_param.shape != live_param.shape or training_param.shape != live_param.shape:
            raise ValueError("EMA state parameter shapes do not match live parameters")

    ema.load_state_dict(
        {
            "decay": state["decay"],
            "num_updates": state["num_updates"],
            "shadow_params": shadow_params,
            "collected_params": None,
        }
    )
    with torch.no_grad():
        for training_param, live_param in zip(training_params, live_params):
            live_param.copy_(
                training_param.to(device=live_param.device, dtype=live_param.dtype)
            )
