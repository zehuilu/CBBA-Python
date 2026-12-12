"""Paired fixed-horizon post-failure communication comparison."""

import argparse
import csv
import hashlib
import json
import math
import platform
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from run_exp3_shared import (CONFIG_PATH, auction, build_mission, connect_threshold,
                             evaluate, graph_stats, load_config, trial_seed)
from DisagreementRepair import RepairCBBA


def run(job):
    size, seed, topologies, losses, rounds = job
    config = load_config(CONFIG_PATH)
    agents, tasks, world = build_mission(config, size, seed)
    ids = [a.agent_id for a in agents]
    task_ids = {t.task_id for t in tasks}
    paths, times, _ = auction(config, agents, tasks, world, ids, task_ids, True)
    initial, duplicates = evaluate(config, agents, tasks, paths, times)
    assert not duplicates
    owners = {t: record["agent"] for t, record in initial.items()}
    failed = random.Random(f"bp-{trial_seed(size, seed)}").choice(sorted(set(owners.values())))
    survivors = [a for a in agents if a.agent_id != failed]
    live = [a.agent_id for a in survivors]
    incumbents = {t: a for t, a in owners.items() if a != failed}
    mission = dict(size=size, seed=seed, failed=failed,
                   robots=[vars(a) for a in agents], tasks=[vars(t) for t in tasks],
                   initial_paths=paths, initial_times=times)
    rows = []
    for topology in topologies:
        radius = (connect_threshold([(a.x, a.y) for a in survivors]) + 1e-9
                  if topology == "threshold" else None)
        for loss in losses:
            channel_seed = int.from_bytes(hashlib.blake2s(
                f"{size}:{seed}:{topology}:{loss}".encode(), digest_size=8).digest(), "big")
            for method in ("standard", "ed", "refresh", "dt"):
                row = dict(size=size, seed=seed, topology=topology, loss=loss,
                           method=method, failed=failed, channel_seed=channel_seed,
                           radio_range=radius, rounds=rounds, error="")
                try:
                    options = {"solver_factory": RepairCBBA} if method == "dt" else {}
                    paths, times, stats = auction(
                        config, survivors, tasks, world, live, task_ids, method != "standard",
                        owner=incumbents, comm_range=radius, round_budget=rounds,
                        refresh_interval=5 if method == "refresh" else None,
                        packet_loss_probability=loss, communication_seed=channel_seed, **options)
                    solver = stats["solver"]
                    assert graph_stats(solver.graph)[0]
                    states = getattr(solver, "control", {})
                    counts = {name: states.get(name, 0) for name in (
                        "digest_broadcasts", "digest_attempts", "request_attempts",
                        "repair_attempts", "digest_delivered", "request_delivered",
                        "repair_delivered", "retries")}
                    state_bytes = 17 + 12 * len(tasks) + 4 * len(live)
                    unicast_bytes = counts["request_attempts"] * 37 + counts["repair_attempts"] * (state_bytes + 4)
                    consistent = all(z == solver.winners_list[0] and all(
                        abs(a - b) <= 1e-5 for a, b in zip(y, solver.winner_bid_list[0]))
                        for z, y in zip(solver.winners_list, solver.winner_bid_list))
                    records, duplicates = evaluate(config, survivors, tasks, paths, times)
                    expected = [live.index(records[t]["agent"]) if t in records else -1
                                for t in sorted(task_ids)]
                    path_bids = {t: bid for path, bids in zip(solver.path_list, solver.scores_list)
                                 for t, bid in zip(path, bids)}
                    bid_match = all(abs(solver.winner_bid_list[0][j] - path_bids.get(t, -1)) <= 1e-5
                                    for j, t in enumerate(sorted(task_ids)))
                    valid = consistent and not duplicates and bid_match and expected == solver.winners_list[0]
                    by_task = {t.task_id: t for t in tasks}
                    score = sum(by_task[t].task_value * math.exp(-by_task[t].discount *
                                (record["start"] - by_task[t].start_time)) for t, record in records.items())
                    row.update(counts, consistent=int(consistent), valid=int(valid),
                               assigned=len(records), duplicates=duplicates, score=score,
                               state_broadcasts=solver.total_broadcasts,
                               state_attempts=solver.total_packet_attempts,
                               state_delivered=solver.total_packets_delivered,
                               last_change=solver.last_change_round,
                               sender_bytes=state_bytes * solver.total_broadcasts +
                               counts["digest_broadcasts"] * 33 + unicast_bytes,
                               link_bytes=state_bytes * solver.total_packet_attempts +
                               counts["digest_attempts"] * 33 + unicast_bytes)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
    return mission, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[6, 12, 24])
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--topologies", nargs="+", choices=["threshold", "full"],
                        default=["threshold", "full"])
    parser.add_argument("--loss-rates", nargs="+", type=float, default=[0, .1, .2, .3, .4, .6])
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    args.out_root.mkdir(parents=True, exist_ok=False)
    jobs = [(size, seed, args.topologies, args.loss_rates, args.rounds)
            for size in args.sizes for seed in range(args.start_seed, args.start_seed + args.seeds)]
    metadata = dict(vars(args), python=platform.python_version(),
                    config=load_config(CONFIG_PATH), source_hashes={
                        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        (Path(__file__), Path(__file__).parent / "run_exp3_shared.py",
                         Path(__file__).parents[1] / "lib/CBBA.py",
                         Path(__file__).parents[1] / "lib/DisagreementRepair.py")})
    (args.out_root / "metadata.json").write_text(json.dumps(metadata, default=str, indent=2))
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor, (
            args.out_root / "missions.jsonl").open("w") as missions, (
            args.out_root / "trials.jsonl").open("w") as trials:
        for i, (mission, batch) in enumerate(executor.map(run, jobs), 1):
            missions.write(json.dumps(mission) + "\n")
            for row in batch:
                trials.write(json.dumps(row) + "\n")
            missions.flush()
            trials.flush()
            rows.extend(batch)
            if i % 5 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} missions", flush=True)
    with (args.out_root / "trials.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    errors = sum(bool(row["error"]) for row in rows)
    print(f"{len(rows)} runs, {errors} errors", flush=True)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
