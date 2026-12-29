import json
import tempfile
import unittest
from pathlib import Path

from ada_profile import PROFILES, prepare, validate


def fixture(name):
    rule = json.loads((PROFILES / (name + ".json")).read_text())
    return rule, dict(
        model_name=rule["model_name"],
        exe="/" + rule.get("package", "") + "/" + rule["executable"],
        args=[],
        env=rule.get("required_env", {}).copy(),
    )


class Profiles(unittest.TestCase):
    def test_qwen4(self):
        rule, cfg = fixture("qwen4")
        validate(rule, cfg)
        with self.assertRaises(ValueError):
            validate(rule, dict(cfg, args=["--pcie-frac=0.3"]))
        with self.assertRaises(ValueError):
            validate(rule, dict(cfg, env={"STRATA_NV8211": "1"}))
        with self.assertRaises(ValueError):
            prepare(rule, cfg, None, True)

    def test_wrong_engine(self):
        rule, cfg = fixture("glimmer")
        with self.assertRaises(ValueError):
            validate(rule, dict(cfg, exe="/strata"))

    def test_ple(self):
        rule, cfg = fixture("qwen38")
        with self.assertRaises(ValueError):
            validate(rule, cfg)
        cfg["args"] = ["--native", "model", "--ple-gguf", "ple", "--mlock"]
        with self.assertRaises(ValueError):
            validate(rule, cfg)

    def test_expert_isolation(self):
        rule, cfg = fixture("inkling")
        with self.assertRaises(ValueError):
            validate(rule, dict(cfg, env={"STRATA_FORCE_BLOCK_DRAFT": "0"}))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "arm"
            source = Path(temp) / "original"
            source.write_bytes(b"test")
            cfg["args"] = ["--expert-profile", str(source)]
            prepare(rule, cfg, folder, False)
            dest = Path(cfg["args"][1])
            self.assertEqual(dest.read_bytes(), source.read_bytes())
            self.assertEqual(dest.parent, folder)
            with self.assertRaises(FileExistsError):
                prepare(rule, cfg, folder, False)

    def test_nemo_opt_in(self):
        rule, cfg = fixture("nemochonk")
        cfg["nemochonk_vision"] = "vision.strata"
        with tempfile.TemporaryDirectory() as temp:
            prepare(rule, cfg, Path(temp) / "control", False)
            self.assertNotIn("NCX_TMAX", cfg["env"])
            prepare(rule, cfg, Path(temp) / "trial", False, "memory")
            self.assertEqual(cfg["env"]["NCX_TMAX"], "512")
