from types import SimpleNamespace
import unittest

from toolkit.lora_contracts import (
    DEFAULT_TEXT_ENCODER_TARGET_MODULES,
    KREA2_TEXT_ENCODER_TARGET_MODULES,
    PIXART_TEXT_ENCODER_TARGET_MODULES,
    lora_optimizer_lr_kwargs,
    require_explicit_text_encoder_loras,
    resolve_text_encoder_target_modules,
    strict_text_encoder_targets,
)


class KreaTextEncoderLoraContractTests(unittest.TestCase):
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
