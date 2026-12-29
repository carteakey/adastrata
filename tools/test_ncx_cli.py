"""CPU-only parser checks for a freshly built ncx."""
from pathlib import Path
import subprocess
import unittest

NCX = Path(__file__).resolve().parents[1] / "build-ncx/ncx"


@unittest.skipUnless(NCX.exists(), "build the ncx target first")
class GoldenOptions(unittest.TestCase):
    def test_missing_or_unsupported_kv_fails(self):
        for extra in ([], ["fp16"], ["--model", "missing"]):
            with self.subTest(extra=extra):
                result = subprocess.run([NCX, "golden", "--kv", *extra], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--kv requires", result.stderr)

    def test_valid_formats_and_info_manifest(self):
        # Invalid GPU count stops parsing before device or model initialization.
        args = [["golden", "--kv", kv] for kv in ("bf16", "q8_0", "q4_0")]
        for options in [*args, ["--info", "missing", "--kv"]]:
            with self.subTest(options=options):
                result = subprocess.run([NCX, *options, "--gpus", "3"], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn("requests 3 GPUs", result.stderr)
