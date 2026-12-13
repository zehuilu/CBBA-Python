"""Paper statistics for the DT-ED-CBBA report, computed from the formal trials.

Reads trials.csv in a fixed-horizon results directory (normally
results/dt_ed_cbba/formal) and writes a JSON file that the paper's tables and
figures read. Values are stored unrounded; the paper rounds them when it
typesets them.

Usage: python test/dt_ed_cbba_paper_stats.py [RESULTS_DIR] [OUT_JSON]
Defaults: RESULTS_DIR = results/dt_ed_cbba/formal, OUT_JSON = RESULTS_DIR/paper_stats.json
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = (("standard", "Standard CBBA"), ("ed", "ED-CBBA"),
           ("refresh", "Refresh/5"), ("dt", "DT-ED-CBBA"))
HEADLINE = dict(size=24, topology="threshold", loss=0.3)
MB = 1e6  # decimal megabytes


def table1(rows):
    """Table I: validity and mean link/sender bytes per method at the headline condition."""
    cell = [r for r in rows if int(r["size"]) == HEADLINE["size"]
            and r["topology"] == HEADLINE["topology"]
            and float(r["loss"]) == HEADLINE["loss"]]
    out = []
    for method, label in METHODS:
        group = [r for r in cell if r["method"] == method]
        errors = [r for r in group if r["error"]]
        if not group or errors:
            raise ValueError(f"{method}: {len(group)} runs, {len(errors)} errors at headline cell")
        n = len(group)
        out.append(dict(
            method=method, label=label, runs=n,
            valid=sum(int(r["valid"]) for r in group),
            link_mb=sum(float(r["link_bytes"]) for r in group) / n / MB,
            sender_mb=sum(float(r["sender_bytes"]) for r in group) / n / MB,
        ))
    return dict(condition=HEADLINE, rows=out)


def compute(results_dir):
    trials = Path(results_dir) / "trials.csv"
    rows = list(csv.DictReader(trials.open(newline="")))
    try:
        source = trials.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        source = str(trials)
    return dict(source=dict(trials=source,
                            sha256=hashlib.sha256(trials.read_bytes()).hexdigest(),
                            rows=len(rows)),
                table1=table1(rows))


def main(argv):
    results_dir = Path(argv[1]) if len(argv) > 1 else ROOT / "results/dt_ed_cbba/formal"
    out = Path(argv[2]) if len(argv) > 2 else results_dir / "paper_stats.json"
    stats = compute(results_dir)
    out.write_text(json.dumps(stats, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv)
