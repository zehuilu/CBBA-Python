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

Current exports cover final consistency, path ownership and bid agreement, schedule validation, coverage, score, communication counts and byte totals. The analysis script gives cell summaries and paired headline comparisons. Sensitivity sweeps, a round-by-round validity trace, and wire serialization are follow-on work.

## Paper statistics and figures

Three scripts turn the committed formal trials into the numbers and figures of
the DT-ED-CBBA paper. The stats and figure scripts do not rerun any trials. The
trigger script reruns one formal trial with message tracing and stops unless the
rerun reproduces that trial's row in `trials.csv`. They need Matplotlib.

```powershell
python test/dt_ed_cbba_paper_stats.py     # -> results/dt_ed_cbba/formal/paper_stats.json
python test/dt_ed_cbba_paper_figures.py   # -> results/dt_ed_cbba/formal/figures/fig{2,3,4}_*.pdf
python test/dt_ed_cbba_trigger_figure.py  # -> results/dt_ed_cbba/formal/figures/fig_triggers.pdf
```

All three take optional arguments `RESULTS_DIR OUT`. To write the figures straight
into the report repository, run
`python test/dt_ed_cbba_paper_figures.py results/dt_ed_cbba/formal ../coursework/report_2/figures`,
and the same arguments for the trigger script.
The figure PDFs are not committed here. The paper repository keeps the rendered copies.

| Figure | Contents | Parameters |
|---|---|---|
| Fig. 2 | Valid runs at round 100 (% of 50) against loss, with 95% Wilson bands | One panel per team size (6, 12 and 24 robots before failure). Solid lines show all four methods on the minimum connected range. A dashed line shows ED on the fully connected graph. The script stops if any other method is ever invalid on the fully connected graph. |
| Fig. 3 | Mean modeled directed link-attempt bytes (decimal MB, log scale) against loss | 24 robots, one panel per topology, all four methods |
| Fig. 4 | Mean link-attempt bytes split into state messages, digests, and repair requests with their responses. Each bar is labelled with its valid runs. | 24 robots, minimum connected range, 30% and 60% loss. ED, Refresh/5 and DT-ED are shown. |

The trigger script writes `fig_triggers.pdf`, a raster of every ordinary state
broadcast, digest round, repair request and repair response by survivor and round
in one DT-ED run (24 robots, minimum connected range, 30% loss, seed 7), with an
inset of rounds 1 to 12. The paper does not include it at present. All figures
share one palette, checked for colour vision deficiency: orange for
change-triggered state and ED, green for scheduled messages and Refresh/5, blue
for targeted repair and DT-ED, and dark grey for standard CBBA.

The split uses the byte model of the runner: ordinary state is
`17 + 12T + 4N_s` bytes (T = 3N tasks, N_s = N - 1 survivors), a digest 33
bytes, a request 37 bytes and a repair response state + 4 bytes. The stats
script checks that the four parts add up to `link_bytes` in every run.
The `prose` section of `paper_stats.json` holds the values the paper quotes in
its text, unrounded. Its paired bootstrap intervals come from
`paired_headline` in `test/analyse_dt_ed_cbba.py`, with the same seed, so they
equal `headline.json`. The paper repository rounds them into LaTeX macros.

`test/test_dt_ed_cbba_paper_stats.py` checks Table I, the figure data and each
prose value, rounded as the paper prints it, against the draft. It also checks
that the figure script writes all three PDFs.
