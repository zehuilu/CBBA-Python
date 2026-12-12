"""Paper statistics for the DT-ED-CBBA report, computed from the formal trials.

Reads trials.csv in a fixed-horizon results directory (normally
results/dt_ed_cbba/formal) and writes a JSON file that the paper's tables and
figures read: Table I, and the data behind Figs. 2-4 (validity grid, link bytes
against loss, link bytes by message type). test/dt_ed_cbba_paper_figures.py
draws the figures from the same data. Values are stored unrounded; the paper rounds them when it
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
SIZES = (6, 12, 24)
TOPOLOGIES = ("threshold", "full")
FIG_SIZE = 24                      # Figs. 3 and 4 show 24-robot teams
COMPOSITION_LOSSES = (0.3, 0.6)    # Fig. 4 panels
COMPOSITION_METHODS = ("ed", "refresh", "dt")
DIGEST_BYTES, REQUEST_BYTES, REPAIR_EXTRA_BYTES = 33, 37, 4


def state_bytes(row):
    """Modeled ordinary full-state size: 17 + 12T + 4N_s, with T = 3N tasks and N_s = N - 1 survivors."""
    n = int(row["size"])
    return 17 + 12 * 3 * n + 4 * (n - 1)


def link_parts(row):
    """Link-attempt bytes of one run split by message type. The parts sum to link_bytes."""
    s = state_bytes(row)
    parts = dict(state=int(row["state_attempts"]) * s,
                 digest=int(row["digest_attempts"]) * DIGEST_BYTES,
                 request=int(row["request_attempts"]) * REQUEST_BYTES,
                 repair=int(row["repair_attempts"]) * (s + REPAIR_EXTRA_BYTES))
    if sum(parts.values()) != int(row["link_bytes"]):
        raise ValueError(f"byte parts do not sum to link_bytes for {row}")
    return parts


def cells(rows):
    """Group runs by (size, topology, loss, method); refuse cells with execution errors."""
    out = {}
    for r in rows:
        out.setdefault((int(r["size"]), r["topology"], float(r["loss"]), r["method"]), []).append(r)
    for key, group in out.items():
        if any(r["error"] for r in group):
            raise ValueError(f"execution errors in cell {key}")
    return out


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


def losses(rows):
    return sorted({float(r["loss"]) for r in rows})


def validity(rows):
    """Fig. 2: valid runs per method against loss, for each team size and topology."""
    by_cell, ls = cells(rows), losses(rows)
    return dict(losses=ls, panels=[
        dict(size=n, topology=t, methods={
            m: dict(valid=[sum(int(r["valid"]) for r in by_cell[n, t, x, m]) for x in ls],
                    runs=[len(by_cell[n, t, x, m]) for x in ls])
            for m, _ in METHODS})
        for t in TOPOLOGIES for n in SIZES])


def link_bytes(rows):
    """Fig. 3: mean link-attempt MB per method against loss, 24 robots, each topology."""
    by_cell, ls = cells(rows), losses(rows)
    return dict(size=FIG_SIZE, losses=ls, panels=[
        dict(topology=t, methods={
            m: [sum(float(r["link_bytes"]) for r in by_cell[FIG_SIZE, t, x, m])
                / len(by_cell[FIG_SIZE, t, x, m]) / MB for x in ls]
            for m, _ in METHODS})
        for t in TOPOLOGIES])


def composition(rows):
    """Fig. 4: mean link-attempt MB by message type, 24 robots, sparse graph, two loss rates."""
    by_cell = cells(rows)
    panels = []
    for x in COMPOSITION_LOSSES:
        bars = []
        for m in COMPOSITION_METHODS:
            group = by_cell[FIG_SIZE, "threshold", x, m]
            parts = [link_parts(r) for r in group]
            bars.append(dict(method=m, runs=len(group),
                             valid=sum(int(r["valid"]) for r in group),
                             retries=sum(int(r["retries"]) for r in group) / len(group),
                             **{f"{k}_mb": sum(p[k] for p in parts) / len(group) / MB
                                for k in ("state", "digest", "request", "repair")}))
        panels.append(dict(loss=x, bars=bars))
    return dict(size=FIG_SIZE, topology="threshold", panels=panels)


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
                labels=dict(METHODS),
                table1=table1(rows),
                fig2_validity=validity(rows),
                fig3_link_bytes=link_bytes(rows),
                fig4_composition=composition(rows))


def main(argv):
    results_dir = Path(argv[1]) if len(argv) > 1 else ROOT / "results/dt_ed_cbba/formal"
    out = Path(argv[2]) if len(argv) > 2 else results_dir / "paper_stats.json"
    stats = compute(results_dir)
    out.write_text(json.dumps(stats, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv)
