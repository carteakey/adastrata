"""Unit tests for upstream audit and patch-coverage helpers."""

import unittest

import audit_upstream
import check_patches


class AuditUpstreamTests(unittest.TestCase):
    def test_filters_metal_only_commit(self):
        res = audit_upstream.classify_commit(
            "polystrata",
            "abc1234",
            "2026-12-29",
            "[Engine] Apple10 Metal 4 head kernel",
            ["engine/metal/src/head.mm", "engine/src/kernels/metal/foo.metal"],
        )
        self.assertTrue(res["noise"])

    def test_ranks_ada_cuda_commit_high(self):
        res = audit_upstream.classify_commit(
            "strata",
            "def5678",
            "2026-12-28",
            "ncx: fix PCIe probe warmup and IQ3 expert cache on sm_89",
            ["engine/src/nemochonk/ncx/ncx_main.cu"],
        )
        self.assertFalse(res["noise"])
        self.assertIn("ncx", res["areas"])
        self.assertGreaterEqual(res["score"], 12)

    def test_parse_git_log_handles_multiple_commits(self):
        raw = (
            "\x1e1111111\x1f2026-12-28\x1fsubject one\n"
            "engine/src/poly/engine.cpp\n\n"
            "\x1e2222222\x1f2026-12-29\x1fsubject two\n"
            "engine/src/core/native_dense.cpp\n"
            "engine/src/kernels/cuda/mmvq.cu\n"
        )
        parsed = audit_upstream.parse_git_log(raw)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0][0], "1111111")
        self.assertEqual(parsed[1][3], ["engine/src/core/native_dense.cpp", "engine/src/kernels/cuda/mmvq.cu"])

    def test_filter_env_switches_drops_non_ada_macros(self):
        raw = {
            "NCX_KV_GROW",
            "NCX_SM120_IQ",
            "STRATA_GFX906_HC_DEC",
            "STRATA_HAS_METAL_SME",
            "STRATA_CUDA_AUTOTUNE",
            "STRATA_HIP_UMA_SHARED_MIB",
        }
        self.assertEqual(
            audit_upstream.filter_env_switches(raw),
            ["NCX_KV_GROW", "STRATA_CUDA_AUTOTUNE"],
        )


class CheckPatchesTests(unittest.TestCase):
    def test_ple_split_detection_distinguishes_helper_vs_validate_split(self):
        only_helper = """
        bool ple_gguf_table_only(const GgufModel& m) { return true; }
        void validate_split(const GgufModel& m) {
            if (m.split_no != expected) throw std::runtime_error("bad shard");
        }
        """
        has_helper, in_validate = check_patches._check_ple_split_in_blob(only_helper)
        self.assertTrue(has_helper)
        self.assertFalse(in_validate)

        with_exempt = """
        void validate_split(const GgufModel& m) {
            if (ple_gguf_table_only(m)) return;
        }
        """
        has_helper2, in_validate2 = check_patches._check_ple_split_in_blob(with_exempt)
        self.assertTrue(has_helper2)
        self.assertTrue(in_validate2)

    def test_evaluate_patch_marks_missing_when_marker_false(self):
        r = check_patches.evaluate_patch(
            "demo",
            "strata",
            [("marker A", True), ("marker B", False)],
            "upstream/main",
            True,
            ("still-needed", "none"),
        )
        self.assertEqual(r["local_status"], "MISSING")
        self.assertEqual(r["missing_markers"], ["marker B"])


if __name__ == "__main__":
    unittest.main()
