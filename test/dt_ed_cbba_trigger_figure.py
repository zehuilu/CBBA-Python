"""Event-trigger raster of one DT-ED-CBBA recovery for the DT-ED-CBBA paper.

Re-runs one formal trial (24 robots, minimum connected range, 30% loss, seed 7)
with a tracing subclass that records, for every round and survivor, each
ordinary state broadcast, digest broadcast, repair request and repair response.
The re-run must reproduce the committed trial row (validity and every message
count) or the script stops, so the figure shows a run from the paper's data.

  fig_triggers.pdf   column-width raster with a zoomed inset of the first rounds

Usage: python test/dt_ed_cbba_trigger_figure.py [RESULTS_DIR] [OUT_DIR]
Defaults: RESULTS_DIR = results/dt_ed_cbba/formal, OUT_DIR = RESULTS_DIR/figures
Requires Matplotlib.
"""

import csv
import hashlib
import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "test"), str(ROOT / "lib")]

from run_exp3_shared import (CONFIG_PATH, auction, build_mission, connect_threshold,  # noqa: E402
                             evaluate, load_config, trial_seed)
from DisagreementRepair import RepairCBBA  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "dt_ed_cbba_paper_figures", ROOT / "test" / "dt_ed_cbba_paper_figures.py")
style = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(style)   # shared palette and rcParams
plt = style.plt
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

SIZE, SEED, TOPOLOGY, LOSS, ROUNDS = 24, 7, "threshold", 0.3, 100
ZOOM = (0.5, 12.5)   # rounds shown in the inset


class TracingRepairCBBA(RepairCBBA):
    """RepairCBBA that logs (round, robot, kind) for every message it sends."""

    def solve(self, *args, **kwargs):
        self.events = []
        return super().solve(*args, **kwargs)

    def communicate(self, time_mat, iter_idx):
        out = super().communicate(time_mat, iter_idx)   # calls repair_links below
        self.events += [(iter_idx, k, "state") for k in self.broadcast_agents_history[-1]]
        return out

    def repair_links(self, round_no, winners, bids):
        responses = sorted(self.responses)   # (sender, receiver) answered this round
        requests = sorted(pair for pair, (_, due, _) in self.pending.items() if due <= round_no)
        links = super().repair_links(round_no, winners, bids)
        self.events += [(round_no, sender, "response") for sender, _ in responses]
        self.events += [(round_no, receiver, "request") for receiver, _ in requests]
        if round_no % self.interval == 0:
            self.events += [(round_no, i, "digest") for i in range(self.num_agents)
                            if i not in self.failed_agents]
        return links


def trace():
    """Re-run the formal DT trial and return (events, survivors, counts)."""
    config = load_config(CONFIG_PATH)
    agents, tasks, world = build_mission(config, SIZE, SEED)
    ids = [a.agent_id for a in agents]
    task_ids = {t.task_id for t in tasks}
    paths, times, _ = auction(config, agents, tasks, world, ids, task_ids, True)
    initial, _ = evaluate(config, agents, tasks, paths, times)
    owners = {t: record["agent"] for t, record in initial.items()}
    failed = random.Random(f"bp-{trial_seed(SIZE, SEED)}").choice(sorted(set(owners.values())))
    survivors = [a for a in agents if a.agent_id != failed]
    live = [a.agent_id for a in survivors]
    incumbents = {t: a for t, a in owners.items() if a != failed}
    radius = connect_threshold([(a.x, a.y) for a in survivors]) + 1e-9
    channel_seed = int.from_bytes(hashlib.blake2s(
        f"{SIZE}:{SEED}:{TOPOLOGY}:{LOSS}".encode(), digest_size=8).digest(), "big")
    paths, times, stats = auction(
        config, survivors, tasks, world, live, task_ids, True, owner=incumbents,
        comm_range=radius, round_budget=ROUNDS, packet_loss_probability=LOSS,
        communication_seed=channel_seed, solver_factory=TracingRepairCBBA)
    solver = stats["solver"]
    # Validity exactly as in test/run_dt_ed_cbba_experiment.py.
    consistent = all(z == solver.winners_list[0] and all(
        abs(a - b) <= 1e-5 for a, b in zip(y, solver.winner_bid_list[0]))
        for z, y in zip(solver.winners_list, solver.winner_bid_list))
    records, duplicates = evaluate(config, survivors, tasks, paths, times)
    expected = [live.index(records[t]["agent"]) if t in records else -1 for t in sorted(task_ids)]
    path_bids = {t: bid for path, bids in zip(solver.path_list, solver.scores_list)
                 for t, bid in zip(path, bids)}
    bid_match = all(abs(solver.winner_bid_list[0][j] - path_bids.get(t, -1)) <= 1e-5
                    for j, t in enumerate(sorted(task_ids)))
    valid = consistent and not duplicates and bid_match and expected == solver.winners_list[0]
    counts = dict(valid=int(valid), state_broadcasts=solver.total_broadcasts,
                  **{k: solver.control.get(k, 0) for k in (
                      "digest_broadcasts", "request_attempts", "repair_attempts")})
    return solver.events, len(live), counts


def formal_rows(results_dir):
    rows = {}
    with (results_dir / "trials.csv").open() as f:
        for r in csv.DictReader(f):
            if (int(r["size"]), int(r["seed"]), r["topology"], float(r["loss"])) == (
                    SIZE, SEED, TOPOLOGY, LOSS):
                rows[r["method"]] = r
    return rows


def check(events, counts, rows):
    row = rows["dt"]
    for key, value in counts.items():
        if int(row[key]) != value:
            raise ValueError(f"re-run differs from the formal trial: {key} {value} != {row[key]}")
    tally = {kind: sum(e[2] == kind for e in events)
             for kind in ("state", "digest", "request", "response")}
    if (tally["state"], tally["digest"], tally["request"], tally["response"]) != (
            counts["state_broadcasts"], counts["digest_broadcasts"],
            counts["request_attempts"], counts["repair_attempts"]):
        raise ValueError(f"event log does not match the message counts: {tally} vs {counts}")
    return tally


def draw(events, robots, tally, standard_broadcasts, out):
    fig, ax = plt.subplots(figsize=(style.COLUMN, 2.3))
    by_kind = {k: [(r, i + 1) for r, i, kind in events if kind == k]
               for k in ("state", "digest", "request", "response")}
    digest_rounds = sorted({r for r, _ in by_kind["digest"]})

    def layer(a, marker_scale=1.0):
        a.vlines(digest_rounds, 0.4, robots + 0.6, color=style.GREEN, lw=0.7, alpha=0.45,
                 zorder=1)
        if by_kind["state"]:
            x, y = zip(*by_kind["state"])
            a.scatter(x, y, marker="x", s=9 * marker_scale, lw=0.75, color=style.ORANGE,
                      zorder=3)
        if by_kind["request"]:
            x, y = zip(*by_kind["request"])
            a.scatter(x, y, marker="^", s=13 * marker_scale, color=style.BLUE,
                      edgecolor="white", lw=0.4, zorder=4)
        if by_kind["response"]:
            x, y = zip(*by_kind["response"])
            a.scatter(x, y, marker="o", s=12 * marker_scale, facecolor="white",
                      edgecolor=style.BLUE, lw=0.9, zorder=4)

    layer(ax)
    ax.set_xlim(0, ROUNDS + 1)
    ax.set_ylim(0.4, robots + 0.6)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([1, 6, 12, 18, robots])
    ax.grid(False)
    ax.spines["left"].set_visible(True)
    ax.set_xlabel("Round")
    ax.set_ylabel("Survivor")

    # Zoomed inset of the burst of state broadcasts, as in event-triggered control plots.
    ax.add_patch(Rectangle((ZOOM[0], 0.45), ZOOM[1] - ZOOM[0], robots + 0.1, fill=False,
                           ls=(0, (3, 2)), lw=0.8, ec=style.MUTED, zorder=5))
    inset = ax.inset_axes([0.42, 0.33, 0.56, 0.64])
    layer(inset, marker_scale=1.25)
    inset.set_xlim(*ZOOM)
    inset.set_ylim(0.4, robots + 0.6)
    inset.set_xticks(range(1, int(ZOOM[1]) + 1, 2))
    inset.set_yticks([1, 6, 12, 18, robots])
    inset.tick_params(labelsize=6, length=1.8, pad=1.5)
    inset.grid(False)
    for side in ("left", "right", "top", "bottom"):
        inset.spines[side].set_visible(True)
        inset.spines[side].set_color(style.MUTED)
        inset.spines[side].set_linewidth(0.7)
    inset.set_facecolor("white")

    handles = [
        Line2D([], [], ls="none", marker="x", ms=4, mew=0.9, color=style.ORANGE),
        Line2D([], [], color=style.GREEN, lw=0.9, alpha=0.7),
        Line2D([], [], ls="none", marker="^", ms=4.2, color=style.BLUE, mec="white", mew=0.4),
        Line2D([], [], ls="none", marker="o", ms=3.8, mfc="white", mec=style.BLUE, mew=0.9),
    ]
    labels = [f"State broadcast ({tally['state']}; standard CBBA {standard_broadcasts:,})",
              f"Digest round (every {digest_rounds[1] - digest_rounds[0]} rounds)",
              f"Repair request ({tally['request']})", f"Repair response ({tally['response']})"]
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.12),
               handlelength=1.4, columnspacing=0.9, fontsize=6.6)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(argv):
    results_dir = Path(argv[1]) if len(argv) > 1 else ROOT / "results/dt_ed_cbba/formal"
    out_dir = Path(argv[2]) if len(argv) > 2 else results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    events, robots, counts = trace()
    rows = formal_rows(results_dir)
    tally = check(events, counts, rows)
    path = out_dir / "fig_triggers.pdf"
    draw(events, robots, tally, int(rows["standard"]["state_broadcasts"]), path)
    print(f"wrote {path} ({tally})")


if __name__ == "__main__":
    main(sys.argv)
