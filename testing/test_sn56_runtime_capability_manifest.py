import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "sn56_krea_runtime_capabilities.json"
REQUIRED = {
    "qwen3vl_text_encoder_lora",
    "optimizer_group_lr_split",
    "krea2_eval_sigmas",
    "cosine_by_group",
    "multires_noise",
    "ungated_differential_guidance",
    "ema_checkpoint_resume",
    "strict_unknown_train_field_rejection",
}


class RuntimeCapabilityManifestTests(unittest.TestCase):
    def test_manifest_is_exact_and_every_claim_names_existing_evidence(self):
        value = json.loads(MANIFEST.read_text(encoding="utf-8"))

        self.assertEqual(value["schema"], 1)
        self.assertEqual(value["runtime_contract_id"], "sn56-krea-runtime-v1")
        self.assertEqual(
            value["base_commit"],
            "99be3d96a2468d3a5228a4eb05ba67e63c586b4e",
        )
        self.assertEqual(set(value["capabilities"]), REQUIRED)
        self.assertTrue(all(item is True for item in value["capabilities"].values()))
        self.assertEqual(set(value["evidence"]), REQUIRED)
        for relative_path in value["evidence"].values():
            self.assertTrue((ROOT / relative_path).is_file(), relative_path)


if __name__ == "__main__":
    unittest.main()
