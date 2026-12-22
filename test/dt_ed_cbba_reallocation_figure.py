"""Draw one reproducible post-failure task transfer from the formal trials.

Usage: python test/dt_ed_cbba_reallocation_figure.py RESULTS_DIR OUTPUT.pdf
The seed selects the example only; it is not printed in the paper.
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run_exp3_shared import (CONFIG_PATH, auction, build_mission, evaluate,  # noqa: E402
                             load_config)
from DisagreementRepair import RepairCBBA  # noqa: E402


SIZE, SEED, LOSS = 6, 12, 0.3
INK, MUTED, BLUE, GREEN, ORANGE = "#1f2430", "#858c98", "#2977d5", "#1aae79", "#ea6733"


def load_example(results_dir):
    with (results_dir / "missions.jsonl").open(encoding="utf-8") as stream:
        mission = next(m for m in map(json.loads, stream)
                       if m["size"] == SIZE and m["seed"] == SEED)
    with (results_dir / "trials.csv").open(newline="", encoding="utf-8") as stream:
        row = next(r for r in csv.DictReader(stream)
                   if int(r["size"]) == SIZE and int(r["seed"]) == SEED
                   and r["topology"] == "threshold" and float(r["loss"]) == LOSS
                   and r["method"] == "dt")
    return mission, row


def replay(mission, row):
    config = load_config(CONFIG_PATH)
    robots, tasks, world = build_mission(config, SIZE, SEED)
    ids = [robot.agent_id for robot in robots]
    task_ids = {task.task_id for task in tasks}
    initial, _, _ = auction(config, robots, tasks, world, ids, task_ids, True)
    assert initial == {int(i): path for i, path in mission["initial_paths"].items()}

    failed = mission["failed"]
    survivors = [robot for robot in robots if robot.agent_id != failed]
    live = [robot.agent_id for robot in survivors]
    before = {task_id: agent_id for agent_id, path in initial.items()
              for task_id in path}
    incumbents = {task_id: agent_id for task_id, agent_id in before.items()
                  if agent_id != failed}
    final, times, stats = auction(
        config, survivors, tasks, world, live, task_ids, True,
        owner=incumbents, comm_range=float(row["radio_range"]),
        round_budget=int(row["rounds"]), packet_loss_probability=LOSS,
        communication_seed=int(row["channel_seed"]), solver_factory=RepairCBBA)
    after = {task_id: agent_id for agent_id, path in final.items()
             for task_id in path}
    records, duplicates = evaluate(config, survivors, tasks, final, times)
    assert not duplicates and len(records) == int(row["assigned"])
    assert int(row["valid"]) == 1
    assert all(z == stats["solver"].winners_list[0]
               for z in stats["solver"].winners_list)
    released = initial[failed]
    assert len(released) == 4 and all(task_id in after for task_id in released)
    assert len({after[task_id] for task_id in released}) == 4
    return config, robots, tasks, failed, released, before, after


def draw(output, config, robots, tasks, failed, released, before, after):
    task_by_id = {task.task_id: task for task in tasks}
    robot_by_id = {robot.agent_id: robot for robot in robots}
    released_types = {task_id: config["TASK_TYPES"][task_by_id[task_id].task_type]
                      for task_id in released}
    colour = {"air_only": BLUE, "shared": GREEN}

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 7.3, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.0), sharex=True, sharey=True)
    titles = ("Before robot R1 fails", "After DT-ED-CBBA recovery")
    for panel, (ax, owners, title) in enumerate(zip(axes, (before, after), titles)):
        ax.set_title(title, fontsize=8, loc="left", pad=5)
        ax.set_xlim(-4, 104)
        ax.set_ylim(-4, 104)
        ax.set_aspect("equal")
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([0, 50, 100])
        ax.tick_params(length=2, labelsize=6.5, colors=MUTED)
        ax.grid(color="#e7e9ed", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#c3c8cf")
        ax.scatter([task.x for task in tasks if task.task_id not in released],
                   [task.y for task in tasks if task.task_id not in released],
                   s=11, color="#d0d4da", zorder=2)
        for task_id in released:
            task = task_by_id[task_id]
            owner = robot_by_id[owners[task_id]]
            ax.plot([owner.x, task.x], [owner.y, task.y],
                    color=colour[released_types[task_id]], linewidth=1.1,
                    alpha=0.8, zorder=1)
        for robot in robots:
            if robot.agent_id == failed:
                ax.scatter(robot.x, robot.y, marker="X", s=80, color=ORANGE,
                           edgecolor="white", linewidth=0.5, zorder=4,
                           alpha=1.0 if panel == 0 else 0.35)
            else:
                ax.scatter(robot.x, robot.y, marker="^", s=45, color=INK,
                           edgecolor="white", linewidth=0.5, zorder=4)
            if panel == 1 and robot.agent_id == failed:
                continue
            dx = -17 if robot.x > 80 else 4
            dy = 5 if robot.agent_id != failed else 15
            ax.annotate(f"R{robot.agent_id}", (robot.x, robot.y),
                        xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.8, color=INK)
        # These two tasks are close; place their IDs on opposite sides.
        offsets = {2: (4, 6), 13: (4, -11), 9: (4, 4), 16: (-28, -13)}
        for task_id in released:
            task = task_by_id[task_id]
            ax.scatter(task.x, task.y, s=40, color=colour[released_types[task_id]],
                       edgecolor="white", linewidth=0.5, zorder=5)
            ax.annotate(f"T{task_id}", (task.x, task.y),
                        xytext=offsets[task_id], textcoords="offset points",
                        fontsize=6.8, color=INK, zorder=6)
        ax.set_xlabel("x (m)", fontsize=7)
    axes[0].set_ylabel("y (m)", fontsize=7)
    from matplotlib.lines import Line2D
    legend = [Line2D([0], [0], marker="o", linestyle="none", color=BLUE,
                     markersize=5, label="Air-only task"),
              Line2D([0], [0], marker="o", linestyle="none", color=GREEN,
                     markersize=5, label="Shared task"),
              Line2D([0], [0], marker="^", linestyle="none", color=INK,
                     markersize=5, label="Surviving robot"),
              Line2D([0], [0], marker="X", linestyle="none", color=ORANGE,
                     markersize=6, label="Failed robot")]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False,
               fontsize=6.8, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.91, bottom=0.18, wspace=0.04)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/dt_ed_cbba/formal")
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else results / "fig5_reallocation.pdf"
    mission, trial = load_example(results)
    draw(output, *replay(mission, trial))
    print(f"wrote {output}")
