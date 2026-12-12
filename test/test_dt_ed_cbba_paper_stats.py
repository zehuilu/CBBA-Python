"""The paper stats script reproduces Table I of the DT-ED-CBBA draft from the formal trials."""

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "dt_ed_cbba_paper_stats", ROOT / "test" / "dt_ed_cbba_paper_stats.py")
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)

# Table I as printed in the draft: valid runs, link MB, sender MB (3 d.p.).
DRAFT_TABLE1 = {
    "standard": ("50/50", "11.310", "2.238"),
    "ed": ("17/50", "1.199", "0.235"),
    "refresh": ("50/50", "3.263", "0.647"),
    "dt": ("49/50", "1.384", "0.333"),
}


class PaperStatsTest(unittest.TestCase):
    def test_table1_matches_draft(self):
        table = stats.compute(ROOT / "results/dt_ed_cbba/formal")["table1"]
        printed = {r["method"]: (f"{r['valid']}/{r['runs']}", f"{r['link_mb']:.3f}",
                                 f"{r['sender_mb']:.3f}") for r in table["rows"]}
        self.assertEqual(printed, DRAFT_TABLE1)
        self.assertEqual([r["method"] for r in table["rows"]], list(DRAFT_TABLE1))


if __name__ == "__main__":
    unittest.main()
