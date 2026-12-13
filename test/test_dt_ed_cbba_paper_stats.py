"""The paper stats script reproduces Table I of the DT-ED-CBBA draft from the formal trials."""

import importlib.util
import subprocess
import sys
import tempfile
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

    def test_figure_data_matches_draft(self):
        data = stats.compute(ROOT / "results/dt_ed_cbba/formal")
        # Fig. 2, 24 robots, sparse graph: valid runs per loss rate as plotted in the draft.
        sparse24 = next(p for p in data["fig2_validity"]["panels"]
                        if p["size"] == 24 and p["topology"] == "threshold")
        self.assertEqual(sparse24["methods"]["ed"]["valid"], [50, 38, 17, 17, 5, 0])
        self.assertEqual(sparse24["methods"]["dt"]["valid"][-1], 17)
        # Fig. 3 at the headline loss equals Table I.
        fig3 = data["fig3_link_bytes"]["panels"][0]["methods"]
        self.assertAlmostEqual(fig3["dt"][3], data["table1"]["rows"][3]["link_mb"])
        # Fig. 4 and the prose of Section IV: DT-ED at 30% and 60% loss.
        dt30, dt60 = (next(b for b in p["bars"] if b["method"] == "dt")
                      for p in data["fig4_composition"]["panels"])
        self.assertEqual(f"{dt30['state_mb']:.3f}", "1.235")
        self.assertEqual(f"{dt30['digest_mb'] + dt30['request_mb'] + dt30['repair_mb']:.3f}", "0.149")
        self.assertEqual(f"{dt30['digest_mb']:.3f}", "0.077")
        self.assertEqual(f"{dt30['repair_mb']:.3f}", "0.069")
        self.assertEqual(f"{dt60['repair_mb']:.3f}", "0.158")
        self.assertEqual((round(dt30["retries"]), round(dt60["retries"])), (52, 330))
        self.assertEqual([b["valid"] for p in data["fig4_composition"]["panels"] for b in p["bars"]],
                         [17, 50, 49, 0, 45, 17])

    def test_figure_script_writes_three_pdfs(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([sys.executable, str(ROOT / "test" / "dt_ed_cbba_paper_figures.py"),
                            str(ROOT / "results/dt_ed_cbba/formal"), out],
                           check=True, capture_output=True)
            names = sorted(p.name for p in Path(out).glob("*.pdf"))
        self.assertEqual(names, ["fig2_validity.pdf", "fig3_link_bytes.pdf", "fig4_composition.pdf"])


if __name__ == "__main__":
    unittest.main()
