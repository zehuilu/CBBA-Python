"""The paper stats script reproduces Table I and the prose numbers of the DT-ED-CBBA draft."""

import importlib.util
import json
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

    def test_prose_numbers_match_draft(self):
        # Each value is rounded the way report_2/scripts/make_tables.py prints it.
        p = stats.compute(ROOT / "results/dt_ed_cbba/formal")["prose"]

        def frac(v):
            return f"{v['valid']}/{v['runs']}"

        def pct(x, digits=1):
            return f"{100 * x:.{digits}f}"

        def pts(x):
            return f"{round(100 * x)}"

        c30, c60 = p["dt_composition"]["0.3"], p["dt_composition"]["0.6"]
        printed = {
            "method runs": f"{p['method_runs']:,}",
            "headline valid": {m: frac(v) for m, v in p["headline_valid"].items()},
            "gain vs ED": [pts(p["dt_minus_ed_valid"]["mean"]),
                           *map(pts, p["dt_minus_ed_valid"]["paired_bootstrap_95"])],
            "diff vs refresh": [pts(p["dt_minus_refresh_valid"]["mean"]),
                                *map(pts, p["dt_minus_refresh_valid"]["paired_bootstrap_95"])],
            "fewer valid than refresh": p["dt_fewer_valid_than_refresh"],
            "link saving vs refresh": [pct(p["dt_link_saving_vs_refresh"]["fraction"]),
                                       *map(pct, p["dt_link_saving_vs_refresh"]["paired_bootstrap_95"])],
            "sender saving vs refresh": pct(p["dt_sender_saving_vs_refresh"]),
            "link share of refresh": pct(p["dt_link_share_of_refresh"], 0),
            "extra link vs ED": pct(-p["dt_link_saving_vs_ed"]["fraction"]),
            "extra valid vs ED": p["dt_extra_valid_vs_ed"],
            "assigned": {f"{v:.0f}" for v in p["headline_mean_assigned"].values()},
            "score": {f"{p['headline_mean_score'][m]:,.2f}" for m in ("dt", "refresh")},
            "sparse valid": {x: {m: frac(v) for m, v in d.items()} for x, d in p["sparse_valid"].items()},
            "full min valid": frac(p["full_min_valid"]),
            "severe saving": pct(p["severe_dt_link_saving_vs_refresh"]),
            "severe gap": pts(p["severe_refresh_minus_dt_valid"]),
            "MB at 30%": [f"{c30[k]:.3f}" for k in ("state_mb", "control_mb", "digest_mb", "repair_mb")],
            "repair MB at 60%": f"{c60['repair_mb']:.3f}",
            "request+repair ratio": f"{p['dt_request_repair_ratio_severe_to_headline']:.1f}",
            "retries": [f"{c30['retries']:.0f}", f"{c60['retries']:.0f}"],
        }
        self.assertEqual(printed, {
            "method runs": "7,200",
            "headline valid": {"standard": "50/50", "ed": "17/50", "refresh": "50/50", "dt": "49/50"},
            "gain vs ED": ["64", "50", "78"],
            "diff vs refresh": ["-2", "-6", "0"],
            "fewer valid than refresh": 1,
            "link saving vs refresh": ["57.6", "55.6", "59.5"],
            "sender saving vs refresh": "48.6",
            "link share of refresh": "42",
            "extra link vs ED": "15.4",
            "extra valid vs ED": 32,
            "assigned": {"72"},
            "score": {"5,561.64"},
            "sparse valid": {"0.4": {"refresh": "50/50", "dt": "45/50"},
                             "0.6": {"refresh": "45/50", "dt": "17/50"}},
            "full min valid": "50/50",
            "severe saving": "49.6",
            "severe gap": "56",
            "MB at 30%": ["1.235", "0.149", "0.077", "0.069"],
            "repair MB at 60%": "0.158",
            "request+repair ratio": "2.4",
            "retries": ["52", "330"],
        })

    def test_bootstrap_matches_headline_json(self):
        p = stats.compute(ROOT / "results/dt_ed_cbba/formal")["prose"]
        headline = json.loads((ROOT / "results/dt_ed_cbba/formal/headline.json").read_text())
        self.assertEqual(p["dt_minus_ed_valid"], headline["dt_minus_ed_valid"])
        self.assertEqual(p["dt_minus_refresh_valid"], headline["dt_minus_refresh_valid"])
        self.assertEqual(p["dt_link_saving_vs_refresh"], headline["dt_relative_to_refresh_link_byte_saving"])
        self.assertEqual(p["dt_link_saving_vs_ed"], headline["dt_relative_to_ed_link_byte_saving"])

    def test_figure_script_writes_three_pdfs(self):
        with tempfile.TemporaryDirectory() as out:
            subprocess.run([sys.executable, str(ROOT / "test" / "dt_ed_cbba_paper_figures.py"),
                            str(ROOT / "results/dt_ed_cbba/formal"), out],
                           check=True, capture_output=True)
            names = sorted(p.name for p in Path(out).glob("*.pdf"))
        self.assertEqual(names, ["fig2_validity.pdf", "fig3_link_bytes.pdf", "fig4_composition.pdf"])


if __name__ == "__main__":
    unittest.main()
