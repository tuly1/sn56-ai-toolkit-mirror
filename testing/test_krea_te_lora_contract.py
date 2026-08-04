import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

_TEXT_ENCODER_PATH = (
    Path(__file__).resolve().parents[1]
    / "extensions_built_in/diffusion_models/krea2/src/text_encoder.py"
)
_TEXT_ENCODER_SPEC = importlib.util.spec_from_file_location(
    "sn56_krea_text_encoder_contract", _TEXT_ENCODER_PATH
)
_TEXT_ENCODER_MODULE = importlib.util.module_from_spec(_TEXT_ENCODER_SPEC)
assert _TEXT_ENCODER_SPEC.loader is not None
_TEXT_ENCODER_SPEC.loader.exec_module(_TEXT_ENCODER_MODULE)
encode_krea_prompt = _TEXT_ENCODER_MODULE.encode_krea_prompt

from toolkit.lora_contracts import (
    DEFAULT_TEXT_ENCODER_TARGET_MODULES,
    KREA2_COMFY_TEXT_ENCODER_LORA_PREFIX,
    KREA2_INTERNAL_TEXT_ENCODER_LORA_PREFIX,
    KREA2_TEXT_ENCODER_TARGET_MODULES,
    PIXART_TEXT_ENCODER_TARGET_MODULES,
    convert_krea2_text_encoder_lora_for_comfy,
    convert_krea2_text_encoder_lora_from_comfy,
    lora_optimizer_lr_kwargs,
    require_explicit_text_encoder_loras,
    resolve_text_encoder_target_modules,
    strict_text_encoder_targets,
)


class KreaTextEncoderLoraContractTests(unittest.TestCase):
    def test_public_leader_text_encoder_export_is_preserved_by_default(self):
        key = (
            KREA2_INTERNAL_TEXT_ENCODER_LORA_PREFIX
            + "layers.0.self_attn.q_proj.lora_A.weight"
        )
        state = {key: torch.ones(1)}

        converted = convert_krea2_text_encoder_lora_for_comfy(
            state, enabled=False
        )

        self.assertIs(converted, state)
        self.assertIn(key, converted)

    def test_explicit_comfy_text_encoder_export_round_trips(self):
        suffix = "layers.0.self_attn.q_proj.lora_A.weight"
        internal_key = KREA2_INTERNAL_TEXT_ENCODER_LORA_PREFIX + suffix
        comfy_key = KREA2_COMFY_TEXT_ENCODER_LORA_PREFIX + suffix
        state = {
            internal_key: torch.ones(1),
            "diffusion_model.blocks.0.lora_A.weight": torch.zeros(1),
        }

        exported = convert_krea2_text_encoder_lora_for_comfy(
            state, enabled=True
        )
        restored = convert_krea2_text_encoder_lora_from_comfy(exported)

        self.assertNotIn(internal_key, exported)
        self.assertIn(comfy_key, exported)
        self.assertEqual(set(restored), set(state))

    def test_all_qwen_projection_tensors_match_pinned_comfy_generic_map(self):
        projections = (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
        internal = {}
        comfy_model_keys = set()
        for layer in range(36):
            for projection in projections:
                suffix = f"layers.{layer}.{projection}"
                internal[
                    KREA2_INTERNAL_TEXT_ENCODER_LORA_PREFIX
                    + suffix
                    + ".lora_A.weight"
                ] = torch.ones(1)
                internal[
                    KREA2_INTERNAL_TEXT_ENCODER_LORA_PREFIX
                    + suffix
                    + ".lora_B.weight"
                ] = torch.ones(1)
                # model_lora_keys_clip at pinned Comfy 091b70ed maps each
                # Krea wrapper state key to this generic adapter prefix.
                comfy_model_keys.add(KREA2_COMFY_TEXT_ENCODER_LORA_PREFIX + suffix)

        exported = convert_krea2_text_encoder_lora_for_comfy(
            internal, enabled=True
        )
        adapter_prefixes = {
            key.rsplit(".lora_", 1)[0] for key in exported
        }

        self.assertEqual(len(exported), 504)
        self.assertEqual(adapter_prefixes, comfy_model_keys)

    def test_krea_override_resolves_qwen_text_model_only(self):
        self.assertEqual(
            resolve_text_encoder_target_modules(
                KREA2_TEXT_ENCODER_TARGET_MODULES,
                is_pixart=False,
            ),
            ("Qwen3VLTextModel",),
        )

    def test_krea_explicit_targets_are_strictly_opt_in(self):
        targets = KREA2_TEXT_ENCODER_TARGET_MODULES
        self.assertIsNone(
            strict_text_encoder_targets(
                SimpleNamespace(sn56_strict_krea_fields=False), targets
            )
        )
        self.assertEqual(
            strict_text_encoder_targets(
                SimpleNamespace(sn56_strict_krea_fields=True), targets
            ),
            targets,
        )

    def test_krea_prompt_forward_retains_qwen_adapter_gradient(self):
        class DeviceBatch(dict):
            def to(self, device, non_blocking=False):
                del non_blocking
                return DeviceBatch(
                    {key: value.to(device) for key, value in self.items()}
                )

        class Tokenizer:
            def __call__(self, *_args, **_kwargs):
                return DeviceBatch(
                    {
                        "input_ids": torch.tensor([[1, 2, 3]]),
                        "attention_mask": torch.ones((1, 3), dtype=torch.long),
                    }
                )

        class Processor:
            def __call__(self, *_args, **_kwargs):
                return DeviceBatch(
                    {
                        "input_ids": torch.tensor([[4, 5]]),
                        "attention_mask": torch.ones((1, 2), dtype=torch.long),
                    }
                )

        class Qwen3VLTextModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj_lora = torch.nn.Parameter(torch.tensor(0.5))

            def forward(self, input_ids):
                return input_ids.float().unsqueeze(-1) * self.q_proj_lora

        class DummyQwen(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Qwen3VLTextModel()

            @property
            def device(self):
                return self.model.q_proj_lora.device

            def forward(self, input_ids, attention_mask, output_hidden_states):
                del attention_mask, output_hidden_states
                hidden = self.model(input_ids)
                return SimpleNamespace(hidden_states=(hidden,))

        qwen = DummyQwen()
        features = encode_krea_prompt(
            qwen,
            Tokenizer(),
            Processor(),
            "gradient contract",
            select_layers=(0,),
            prefix_idx=0,
        )
        features.sum().backward()

        self.assertIsNotNone(qwen.model.q_proj_lora.grad)
        self.assertGreater(abs(qwen.model.q_proj_lora.grad.item()), 0.0)

    def test_non_krea_defaults_are_unchanged(self):
        self.assertEqual(
            resolve_text_encoder_target_modules(None, is_pixart=False),
            DEFAULT_TEXT_ENCODER_TARGET_MODULES,
        )
        self.assertEqual(
            resolve_text_encoder_target_modules(None, is_pixart=True),
            PIXART_TEXT_ENCODER_TARGET_MODULES,
        )

    def test_explicit_target_fails_closed_on_zero_modules(self):
        with self.assertRaisesRegex(RuntimeError, "no text-encoder LoRA modules"):
            require_explicit_text_encoder_loras(
                train_text_encoder=True,
                explicit_targets=KREA2_TEXT_ENCODER_TARGET_MODULES,
                created_modules=0,
            )

    def test_zero_module_guard_preserves_generic_and_disabled_paths(self):
        require_explicit_text_encoder_loras(
            train_text_encoder=True,
            explicit_targets=None,
            created_modules=0,
        )
        require_explicit_text_encoder_loras(
            train_text_encoder=False,
            explicit_targets=KREA2_TEXT_ENCODER_TARGET_MODULES,
            created_modules=0,
        )
        require_explicit_text_encoder_loras(
            train_text_encoder=True,
            explicit_targets=KREA2_TEXT_ENCODER_TARGET_MODULES,
            created_modules=504,
        )

    def test_empty_explicit_target_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            resolve_text_encoder_target_modules((), is_pixart=False)

    def test_optimizer_groups_keep_distinct_learning_rates(self):
        config = SimpleNamespace(
            lr=1e-4,
            unet_lr=1e-4,
            text_encoder_lr=2.5e-7,
            sn56_strict_krea_fields=True,
        )
        self.assertEqual(
            lora_optimizer_lr_kwargs(config),
            {"text_encoder_lr": 2.5e-7, "unet_lr": 1e-4},
        )

    def test_optimizer_groups_preserve_legacy_global_lr_when_not_strict(self):
        config = SimpleNamespace(
            lr=4e-4,
            unet_lr=1e-4,
            text_encoder_lr=2.5e-7,
            sn56_strict_krea_fields=False,
        )
        self.assertEqual(
            lora_optimizer_lr_kwargs(config),
            {"text_encoder_lr": 4e-4, "unet_lr": 4e-4},
        )


if __name__ == "__main__":
    unittest.main()
