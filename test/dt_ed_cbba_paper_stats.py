"""Paper statistics for the DT-ED-CBBA report, computed from the formal trials.

Reads trials.csv in a fixed-horizon results directory (normally
results/dt_ed_cbba/formal) and writes a JSON file that the paper's tables and
figures read: Table I, the data behind Figs. 2-4 (validity grid, link bytes
against loss, link bytes by message type) and the values quoted in the prose. test/dt_ed_cbba_paper_figures.py
draws the figures from the same data. Values are stored unrounded; the paper rounds them when it
typesets them.

Usage: python test/dt_ed_cbba_paper_stats.py [RESULTS_DIR] [OUT_JSON]
Defaults: RESULTS_DIR = results/dt_ed_cbba/formal, OUT_JSON = RESULTS_DIR/paper_stats.json
"""

import csv
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "analyse_dt_ed_cbba", ROOT / "test" / "analyse_dt_ed_cbba.py")
analyse = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analyse)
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


def _mean(group, field):
    return sum(float(r[field]) for r in group) / len(group)


def prose(rows):
    """Values quoted in the text of the paper, unrounded. The paper's macros round them.

    Paired bootstrap intervals come from analyse_dt_ed_cbba.paired_headline, with its
    seed, so they match headline.json.
    """
    by_cell = cells(rows)
    str_groups = defaultdict(list)
    for r in rows:
        str_groups[r["size"], r["topology"], r["loss"], r["method"]].append(r)
    boot = analyse.paired_headline(str_groups)

    def cell(topology, loss, method):
        return by_cell[HEADLINE["size"], topology, loss, method]

    def valid(topology, loss, method):
        group = cell(topology, loss, method)
        return dict(valid=sum(int(r["valid"]) for r in group), runs=len(group))

    head = {m: cell(HEADLINE["topology"], HEADLINE["loss"], m) for m, _ in METHODS}
    comp = {p["loss"]: next(b for b in p["bars"] if b["method"] == "dt")
            for p in composition(rows)["panels"]}
    severe = 0.6
    sparse_severe = {m: cell("threshold", severe, m) for m in ("refresh", "dt")}
    full = [valid("full", x, m) for x in losses(rows) for m, _ in METHODS]
    head_valid = {m: valid(HEADLINE["topology"], HEADLINE["loss"], m) for m, _ in METHODS}
    sparse_valid = {str(x): {m: valid("threshold", x, m) for m in ("refresh", "dt")}
                    for x in (0.4, severe)}

    def control_mb(bar):
        return bar["digest_mb"] + bar["request_mb"] + bar["repair_mb"]

    return dict(
        method_runs=len(rows),
        # Headline cell: 24 robots, sparse graph, 30% loss.
        headline_valid=head_valid,
        dt_extra_valid_vs_ed=head_valid["dt"]["valid"] - head_valid["ed"]["valid"],
        dt_fewer_valid_than_refresh=head_valid["refresh"]["valid"] - head_valid["dt"]["valid"],
        dt_minus_ed_valid=boot["dt_minus_ed_valid"],
        dt_minus_refresh_valid=boot["dt_minus_refresh_valid"],
        dt_link_saving_vs_refresh=boot["dt_relative_to_refresh_link_byte_saving"],
        dt_link_saving_vs_ed=boot["dt_relative_to_ed_link_byte_saving"],
        dt_sender_saving_vs_refresh=1 - _mean(head["dt"], "sender_bytes")
        / _mean(head["refresh"], "sender_bytes"),
        dt_link_share_of_refresh=_mean(head["dt"], "link_bytes") / _mean(head["refresh"], "link_bytes"),
        headline_mean_assigned={m: _mean(g, "assigned") for m, g in head.items()},
        headline_mean_score={m: _mean(g, "score") for m, g in head.items()},
        # Validity on the 24-robot graphs (Fig. 2).
        sparse_valid=sparse_valid,
        full_min_valid=dict(valid=min(v["valid"] for v in full), runs=max(v["runs"] for v in full)),
        # Severe loss on the sparse graph: validity gap (fraction of runs) and byte saving.
        severe_refresh_minus_dt_valid=(sparse_valid[str(severe)]["refresh"]["valid"]
                                       - sparse_valid[str(severe)]["dt"]["valid"])
        / sparse_valid[str(severe)]["dt"]["runs"],
        severe_dt_link_saving_vs_refresh=1 - _mean(sparse_severe["dt"], "link_bytes")
        / _mean(sparse_severe["refresh"], "link_bytes"),
        # DT-ED-CBBA traffic by message type (Fig. 4).
        dt_composition={str(x): dict(state_mb=b["state_mb"], control_mb=control_mb(b),
                                     digest_mb=b["digest_mb"], repair_mb=b["repair_mb"],
                                     request_repair_mb=b["request_mb"] + b["repair_mb"],
                                     retries=b["retries"])
                        for x, b in comp.items()},
        dt_request_repair_ratio_severe_to_headline=(comp[severe]["request_mb"] + comp[severe]["repair_mb"])
        / (comp[HEADLINE["loss"]]["request_mb"] + comp[HEADLINE["loss"]]["repair_mb"]),
    )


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
                fig4_composition=composition(rows),
                prose=prose(rows))


def main(argv):
    results_dir = Path(argv[1]) if len(argv) > 1 else ROOT / "results/dt_ed_cbba/formal"
    out = Path(argv[2]) if len(argv) > 2 else results_dir / "paper_stats.json"
    stats = compute(results_dir)
    out.write_text(json.dumps(stats, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv)
