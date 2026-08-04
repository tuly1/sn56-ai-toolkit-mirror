import math
from types import MappingProxyType
from typing import Union
from torch.distributions import LogNormal
from diffusers import FlowMatchEulerDiscreteScheduler
import torch
import numpy as np
from toolkit.timestep_weighing.default_weighing_scheme import default_weighing_scheme


# Source-bound evaluator contract.  G.O.D fixes the Krea evaluator to 25 Euler
# steps, Comfy's "simple" scheduler, and denoise 0.8.  At the pinned ComfyUI
# commit, Krea2 uses ModelSamplingFlux(shift=1.15, timesteps=10_000), while
# KSampler expands partial denoise to int(25 / 0.8) == 31 steps and keeps the
# final 25 non-zero sigmas.  Keep these identities next to the implementation so
# an upstream evaluator change cannot be mistaken for the same schedule.
KREA2_EVAL_SCHEDULE_PROVENANCE = MappingProxyType({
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
})


def get_krea2_eval_sigmas(device="cpu") -> torch.Tensor:
    """Derive the exact 25 non-zero evaluator sigma levels on float32 CPU.

    The operation order mirrors the two pinned ComfyUI code paths rather than
    interpolating a hand-copied list.  Derivation happens on CPU first to keep
    the result deterministic across accelerator backends, then moves to the
    requested device.
    """

    steps = KREA2_EVAL_SCHEDULE_PROVENANCE["steps"]
    denoise = KREA2_EVAL_SCHEDULE_PROVENANCE["denoise"]
    grid_steps = KREA2_EVAL_SCHEDULE_PROVENANCE["model_sampling_grid_steps"]
    shift = KREA2_EVAL_SCHEDULE_PROVENANCE["model_sampling_shift"]

    # ComfyUI KSampler.set_steps: new_steps = int(steps / denoise).
    expanded_steps = int(steps / denoise)

    # ComfyUI ModelSamplingFlux.set_parameters and flux_time_shift.
    model_t = torch.arange(1, grid_steps + 1, dtype=torch.float32) / grid_steps
    exp_shift = math.exp(shift)
    model_sigmas = exp_shift / (exp_shift + (1.0 / model_t - 1.0))

    # ComfyUI simple_scheduler indexes the model grid with Python int/floor.
    stride = len(model_sigmas) / expanded_steps
    simple_indices = torch.tensor(
        [-(1 + int(index * stride)) for index in range(expanded_steps)],
        dtype=torch.long,
    )
    simple_sigmas = model_sigmas[simple_indices]
    simple_sigmas = torch.cat(
        [simple_sigmas, torch.zeros(1, dtype=simple_sigmas.dtype)]
    )

    # ComfyUI KSampler keeps sigmas[-(steps + 1):] for partial denoise.  The
    # final zero is an inference terminator, not a training-noise level.
    active_sigmas = simple_sigmas[-(steps + 1):-1]
    if len(active_sigmas) != steps:
        raise RuntimeError("Krea evaluator sigma derivation produced the wrong size")
    return active_sigmas.to(device=device)


def _expand_sigma_levels(sigmas: torch.Tensor, num_timesteps: int) -> torch.Tensor:
    """Repeat sigma levels as evenly as possible over a training index grid."""

    if isinstance(num_timesteps, bool) or not isinstance(num_timesteps, int):
        raise ValueError("num_timesteps must be a positive integer")
    if num_timesteps <= 0:
        raise ValueError("num_timesteps must be a positive integer")

    # Integer arithmetic makes the allocation deterministic.  For the normal
    # 1,000-index training grid, every one of the 25 evaluator levels appears
    # exactly 40 times; uniform random index sampling is therefore uniform over
    # the evaluator's active sigma levels.
    level_indices = torch.div(
        torch.arange(num_timesteps, device=sigmas.device, dtype=torch.long)
        * len(sigmas),
        num_timesteps,
        rounding_mode="floor",
    )
    return sigmas[level_indices]


def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.16,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


class CustomFlowMatchEulerDiscreteScheduler(FlowMatchEulerDiscreteScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_noise_sigma = 1.0
        self.timestep_type = "linear"

        with torch.no_grad():
            # create weights for timesteps
            num_timesteps = 1000
            # Bell-Shaped Mean-Normalized Timestep Weighting
            # bsmntw? need a better name

            x = torch.arange(num_timesteps, dtype=torch.float32)
            y = torch.exp(-2 * ((x - num_timesteps / 2) / num_timesteps) ** 2)

            # Shift minimum to 0
            y_shifted = y - y.min()

            # Scale to make mean 1
            bsmntw_weighing = y_shifted * (num_timesteps / y_shifted.sum())

            # only do half bell
            hbsmntw_weighing = y_shifted * (num_timesteps / y_shifted.sum())

            # flatten second half to max
            hbsmntw_weighing[num_timesteps //
                             2:] = hbsmntw_weighing[num_timesteps // 2:].max()

            # Create linear timesteps from 1000 to 1
            timesteps = torch.linspace(1000, 1, num_timesteps, device='cpu')

            self.linear_timesteps = timesteps
            self.linear_timesteps_weights = bsmntw_weighing
            self.linear_timesteps_weights2 = hbsmntw_weighing
            pass

    def get_weights_for_timesteps(self, timesteps: torch.Tensor, v2=False, timestep_type="linear") -> torch.Tensor:
        # Get the indices of the timesteps
        step_indices = [(self.timesteps == t).nonzero().item()
                        for t in timesteps]

        # Get the weights for the timesteps
        if timestep_type == "weighted":
            weights = torch.tensor(
                [default_weighing_scheme[i] for i in step_indices],
                device=timesteps.device,
                dtype=timesteps.dtype
            )
        elif v2:
            weights = self.linear_timesteps_weights2[step_indices].flatten()
        else:
            weights = self.linear_timesteps_weights[step_indices].flatten()

        return weights

    def get_sigmas(self, timesteps: torch.Tensor, n_dim, dtype, device) -> torch.Tensor:
        sigmas = self.sigmas.to(device=device, dtype=dtype)
        schedule_timesteps = self.timesteps.to(device)
        timesteps = timesteps.to(device)
        step_indices = []
        for timestep in timesteps:
            matches = (schedule_timesteps == timestep).nonzero().flatten()
            if matches.numel() == 0:
                raise ValueError(f"Timestep {timestep.item()} is not in the schedule")
            # krea2_eval_sigmas deliberately repeats each evaluator level.  All
            # matching entries carry the same sigma, so the first is canonical.
            step_indices.append(matches[0].item())

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)

        return sigma

    def add_noise(
            self,
            original_samples: torch.Tensor,
            noise: torch.Tensor,
            timesteps: torch.Tensor,
    ) -> torch.Tensor:
        t_01 = (timesteps / 1000).to(original_samples.device)
        # forward ODE
        noisy_model_input = (1.0 - t_01) * original_samples + t_01 * noise
        # reverse ODE
        # noisy_model_input = (1 - t_01) * noise + t_01 * original_samples
        return noisy_model_input

    def scale_model_input(self, sample: torch.Tensor, timestep: Union[float, torch.Tensor]) -> torch.Tensor:
        return sample

    def set_train_timesteps(
        self,
        num_timesteps,
        device,
        timestep_type='linear',
        latents=None,
        patch_size=1
    ):
        self.timestep_type = timestep_type
        if timestep_type == 'linear' or timestep_type == 'weighted':
            timesteps = torch.linspace(1000, 1, num_timesteps, device=device)
            self.timesteps = timesteps
            return timesteps
        elif timestep_type == 'sigmoid':
            # distribute them closer to center. Inference distributes them as a bias toward first
            # Generate values from 0 to 1
            t = torch.sigmoid(torch.randn((num_timesteps,), device=device))

            # Scale and reverse the values to go from 1000 to 0
            timesteps = ((1 - t) * 1000)

            # Sort the timesteps in descending order
            timesteps, _ = torch.sort(timesteps, descending=True)

            self.timesteps = timesteps.to(device=device)

            return timesteps
        elif timestep_type == 'krea2_eval_sigmas':
            evaluator_sigmas = get_krea2_eval_sigmas(device=device)
            sigmas = _expand_sigma_levels(evaluator_sigmas, num_timesteps)
            timesteps = sigmas * self.config.num_train_timesteps

            self.timesteps = timesteps.to(device=device)
            self.sigmas = torch.cat(
                [sigmas, torch.zeros(1, device=device, dtype=sigmas.dtype)]
            )
            return self.timesteps
        elif timestep_type in ['flux_shift', 'lumina2_shift', 'shift']:
            # matches inference dynamic shifting
            timesteps = np.linspace(
                self._sigma_to_t(self.sigma_max), self._sigma_to_t(
                    self.sigma_min), num_timesteps
            )

            sigmas = timesteps / self.config.num_train_timesteps

            if self.config.use_dynamic_shifting:
                if latents is None:
                    raise ValueError('latents is None')

                # for flux we double up the patch size before sending her to simulate the latent reduction
                h = latents.shape[2]
                w = latents.shape[3]
                image_seq_len = h * w // (patch_size**2)

                mu = calculate_shift(
                    image_seq_len,
                    self.config.get("base_image_seq_len", 256),
                    self.config.get("max_image_seq_len", 4096),
                    self.config.get("base_shift", 0.5),
                    self.config.get("max_shift", 1.16),
                )
                sigmas = self.time_shift(mu, 1.0, sigmas)
            else:
                sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)

            if self.config.shift_terminal:
                sigmas = self.stretch_shift_to_terminal(sigmas)

            if self.config.use_karras_sigmas:
                sigmas = self._convert_to_karras(
                    in_sigmas=sigmas, num_inference_steps=self.config.num_train_timesteps)
            elif self.config.use_exponential_sigmas:
                sigmas = self._convert_to_exponential(
                    in_sigmas=sigmas, num_inference_steps=self.config.num_train_timesteps)
            elif self.config.use_beta_sigmas:
                sigmas = self._convert_to_beta(
                    in_sigmas=sigmas, num_inference_steps=self.config.num_train_timesteps)

            sigmas = torch.from_numpy(sigmas).to(
                dtype=torch.float32, device=device)
            timesteps = sigmas * self.config.num_train_timesteps

            if self.config.invert_sigmas:
                sigmas = 1.0 - sigmas
                timesteps = sigmas * self.config.num_train_timesteps
                sigmas = torch.cat(
                    [sigmas, torch.ones(1, device=sigmas.device)])
            else:
                sigmas = torch.cat(
                    [sigmas, torch.zeros(1, device=sigmas.device)])

            self.timesteps = timesteps.to(device=device)
            self.sigmas = sigmas

            self.timesteps = timesteps.to(device=device)
            return timesteps

        elif timestep_type == 'lognorm_blend':
            # disgtribute timestepd to the center/early and blend in linear
            alpha = 0.75

            lognormal = LogNormal(loc=0, scale=0.333)

            # Sample from the distribution
            t1 = lognormal.sample((int(num_timesteps * alpha),)).to(device)

            # Scale and reverse the values to go from 1000 to 0
            t1 = ((1 - t1/t1.max()) * 1000)

            # add half of linear
            t2 = torch.linspace(1000, 1, int(
                num_timesteps * (1 - alpha)), device=device)
            timesteps = torch.cat((t1, t2))

            # Sort the timesteps in descending order
            timesteps, _ = torch.sort(timesteps, descending=True)

            timesteps = timesteps.to(torch.int)
            self.timesteps = timesteps.to(device=device)
            return timesteps
        else:
            raise ValueError(f"Invalid timestep type: {timestep_type}")
