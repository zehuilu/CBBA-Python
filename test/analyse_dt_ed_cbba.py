"""Summarise fixed-horizon trials and paired headline differences."""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def wilson(successes, total):
    p = successes / total
    z = 1.959963984540054
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    width = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator
    return max(0, center - width), min(1, center + width)


BOOTSTRAP_SEED = 20261207


def paired_headline(groups):
    """Paired bootstrap of DT-ED-CBBA against ED-CBBA and refresh at the headline cell.

    groups maps (size, topology, loss, method), all as CSV strings, to trial rows.
    """
    headline = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    dt = {r["seed"]: r for r in groups.get(("24", "threshold", "0.3", "dt"), [])}
    for baseline in ("ed", "refresh"):
        other = {r["seed"]: r for r in groups.get(("24", "threshold", "0.3", baseline), [])}
        if not dt or set(dt) != set(other) or any(r["error"] for r in [*dt.values(), *other.values()]):
            continue
        indices = rng.integers(len(dt), size=(10000, len(dt)))
        for metric in ("valid", "link_bytes", "assigned", "score"):
            diff = np.array([float(dt[s][metric]) - float(other[s][metric]) for s in sorted(dt)])
            headline[f"dt_minus_{baseline}_{metric}"] = {
                "mean": float(diff.mean()),
                "paired_bootstrap_95": np.percentile(diff[indices].mean(axis=1), [2.5, 97.5]).tolist(),
            }
        dt_bytes = np.array([float(dt[s]["link_bytes"]) for s in sorted(dt)])
        other_bytes = np.array([float(other[s]["link_bytes"]) for s in sorted(dt)])
        savings = 1 - dt_bytes[indices].mean(axis=1) / other_bytes[indices].mean(axis=1)
        headline[f"dt_relative_to_{baseline}_link_byte_saving"] = {
            "fraction": float(1 - dt_bytes.mean() / other_bytes.mean()),
            "paired_bootstrap_95": np.percentile(savings, [2.5, 97.5]).tolist(),
        }
    return headline


def main(root):
    rows = list(csv.DictReader((root / "trials.csv").open(newline="")))
    groups = defaultdict(list)
    for row in rows:
        groups[row["size"], row["topology"], row["loss"], row["method"]].append(row)
    summary = []
    for key, group in groups.items():
        usable = [r for r in group if not r["error"]]
        valid = sum(int(r["valid"]) for r in usable)
        lo, hi = wilson(valid, len(usable)) if usable else (None, None)
        summary.append(dict(size=key[0], topology=key[1], loss=key[2], method=key[3],
                            runs=len(group), errors=len(group) - len(usable),
                            valid=valid, wilson_low=lo, wilson_high=hi,
                            **{f"mean_{m}": float(np.mean([float(r[m]) for r in usable]))
                               if usable else None for m in ("link_bytes", "sender_bytes", "assigned", "score")}))
    with (root / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    headline = paired_headline(groups)
    (root / "headline.json").write_text(json.dumps(headline, indent=2))
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
