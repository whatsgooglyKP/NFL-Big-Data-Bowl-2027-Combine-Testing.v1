"""Offline integrity & Kaggle Rule 2.4 guardrail tests for NFL Big Data Bowl 2027."""
from __future__ import annotations

import json
import re
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WRITEUP_PATH = REPO_ROOT / "kaggle_upload" / "writeup_v3" / "writeup_for_kaggle.md"
FIGS_DIR = REPO_ROOT / "kaggle_upload" / "writeup_v3" / "figs"
NBDB12_SUPP = REPO_ROOT / "nbdb12" / "out" / "supplement_nbdb12.json"

EXPECTED_FIGS = [
    "fig1_wr_speed_carries_over.png",
    "fig2_ngs_vs_tracked_speed.png",
    "fig3_heavy_receivers_slower.png",
    "fig4_dl_ladder.png",
    "fig5_ol_slide_reversal.png",
    "fig6_best_of_n_null.png",
    "fig7_ol_slide_adjusted.png",
]


class TestWriteupAndGuardrails(unittest.TestCase):
    def test_canonical_writeup_limits_and_rules(self) -> None:
        self.assertTrue(WRITEUP_PATH.exists(), "Canonical Kaggle writeup missing")
        md = WRITEUP_PATH.read_text(encoding="utf-8")

        strict_tokens = len(re.findall(r"\S+", md))
        self.assertLessEqual(strict_tokens, 2000, f"Writeup exceeds 2,000 strict tokens ({strict_tokens})")

        figs = len(re.findall(r"!\[Figure", md))
        tables = len(re.findall(r"^\|---", md, re.M))
        self.assertEqual(figs, 7, f"Expected 7 figures, found {figs}")
        self.assertEqual(tables, 2, f"Expected 2 tables, found {tables}")
        self.assertLess(figs + tables, 10, "Kaggle visual limit is fewer than 10")
        self.assertFalse(md.lstrip().startswith("# "), "Writeup body must not start with H1")

        # Standing rules: no draft-slot/pick/round variables, no athletic comps, explicit null labeling
        cleaned = md.replace("Draft slot, pick and round are not used", "")
        bad_draft = re.findall(r"(?i)\b(pick\w*|round\w*|slot\w*|draft capital)\b", cleaned)
        self.assertEqual(bad_draft, [], f"Disallowed draft variable terms found: {bad_draft}")
        comps = re.findall(r"(?i)\bcomps\b|athletic comp", md)
        self.assertEqual(comps, [], f"Disallowed athletic comp language found: {comps}")
        self.assertGreaterEqual(md.count("NOT DETECTED (low power)"), 4)

    def test_all_seven_live_writeup_figures_present(self) -> None:
        for fname in EXPECTED_FIGS:
            fpath = FIGS_DIR / fname
            self.assertTrue(fpath.exists(), f"Missing live writeup figure: {fname}")
            self.assertGreater(fpath.stat().st_size, 10_000, f"Figure appears empty: {fname}")

    def test_nbdb12_aggregate_outputs_consistent(self) -> None:
        self.assertTrue(NBDB12_SUPP.exists(), "Missing nbdb12 aggregate supplement JSON")
        data = json.loads(NBDB12_SUPP.read_text(encoding="utf-8"))

        # Peak burst never occurs in push-off 1 (100% later push-offs across 2023-2025)
        for yr in ("2023", "2024", "2025"):
            self.assertEqual(data["peak_location_share"][yr].get("later push-off"), 1.0)

        pooled = data["pooled_2023_24"]["whole"]
        self.assertEqual(pooled["n"], 46)
        self.assertAlmostEqual(pooled["rho"], -0.56575, places=4)

    def test_kaggle_rule_2_4_no_raw_data_tracked(self) -> None:
        tracked = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "ls-files"], text=True
        ).splitlines()
        forbidden = [
            f for f in tracked
            if f.startswith("data/") or f.endswith((".parquet", ".zip"))
        ]
        self.assertEqual(forbidden, [], f"Kaggle Rule 2.4 violation — raw data tracked: {forbidden}")

    def test_readme_has_no_local_box_paths(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("/workspace/", readme)
        self.assertNotIn("On this box", readme)


if __name__ == "__main__":
    unittest.main()
