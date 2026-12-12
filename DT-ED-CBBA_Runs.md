# DT-ED-CBBA experiment runs

## Design and scope

The [proposal](DT-ED-CBBA_Experiment_Proposal.md) tests whether periodic
digests and targeted full-state repair improve ED-CBBA reliability without
the byte cost of periodic full-state refresh. Standard CBBA, plain ED-CBBA,
refresh every five rounds, and DT-ED-CBBA share the same initial mission,
failure and global re-auction graph. The primary matrix uses 6, 12 and 24
robots, two topologies, six loss rates (0%, 10%, 20%, 30%, 40% and 60%),
seed indices 0–49 and a common 100-round horizon. The five-seed pilot used
separate development seeds 100–104.

## Primary results

All 7,200 primary runs completed with zero recorded execution errors. At the
pre-specified headline condition (24 robots, barely connected, 30% loss):

| Method | Valid allocations | Mean modeled directed link-attempt bytes |
|---|---:|---:|
| Standard CBBA | 50/50 | 11,310,152 |
| Plain ED-CBBA | 17/50 | 1,199,495 |
| ED-CBBA with refresh | 50/50 | 3,263,092 |
| DT-ED-CBBA | 49/50 | 1,383,953 |

DT improved observed validity by 64 percentage points over plain ED-CBBA
and used 57.6% fewer modeled link-attempt bytes than refresh (paired bootstrap
95% interval 55.6–59.5%). Mean coverage and score matched refresh in this
condition. The result meets the proposed headline engineering targets.
One fewer valid run and a finite sample leave statistical non-inferiority
unestablished.

The cost advantage comes with a reliability trade-off at higher loss. At
60% loss and 24 robots on the barely connected graph, DT reached 17/50 valid
allocations versus 45/50 for refresh, while using about half its modeled
link-attempt bytes. On the fully connected graph at the same size and loss,
both reached 50/50. These observations support a claim conditioned on
topology and loss. Experiment 3B motivated the intervention using legacy
stopping and broadcast counts. The comparisons above use the new common
horizon and byte accounting.

Evidence: [trials](results/dt_ed_cbba/formal/trials.csv),
[cell summaries](results/dt_ed_cbba/formal/summary.csv),
[headline contrasts](results/dt_ed_cbba/formal/headline.json),
and [run metadata](results/dt_ed_cbba/formal/metadata.json).

## Reproduce

Run from the project root with the project's Python dependencies installed.

```powershell
$env:PYTHONPATH = (Resolve-Path lib).Path
python -m unittest discover -s test -p 'test_*.py'
python test/run_dt_ed_cbba_experiment.py --sizes 24 --topologies threshold --loss-rates .3 --seeds 5 --start-seed 100 --jobs 5 --out-root outputs/dt_pilot
python test/run_dt_ed_cbba_experiment.py --jobs 12 --out-root outputs/dt_formal
python test/analyse_dt_ed_cbba.py outputs/dt_formal
```

Use fresh output directories. The runner writes mission inputs and trial rows as JSON Lines as missions finish. It exports the complete CSV at the end. Metadata captures parameters and source hashes. The pilot uses separate seeds from the 7,200-run primary study.

The solver keeps the existing draw stream for ordinary state messages and draws control deliveries independently by class and directed link. If ordinary and repair state both arrive from one sender in a round, consensus applies their identical round-start snapshot once and the ledger charges both transmissions. Only an ordinary broadcast updates the ordinary ED send history. Byte counts use the proposal's application-layer sizing model. The transport is an in-process simulation with one episode per solve and no delayed packet delivery or replay.

Current exports cover final consistency, path ownership and bid agreement, schedule validation, coverage, score, communication counts and byte totals. The analysis script gives cell summaries and paired headline comparisons. Sensitivity sweeps, a round-by-round validity trace, wire serialization and paper figures are follow-on work.
