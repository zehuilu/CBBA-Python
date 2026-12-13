# Experiment 4 Proposal: Disagreement-Triggered ED-CBBA (DT-ED-CBBA)

**Module:** UCL COMP0226 — Multi-agent Systems

**Repository:** [NevinRock/CBBA-Python](https://github.com/NevinRock/CBBA-Python)

**Status:** Proposed research and implementation specification — no new experimental results claimed

**Date:** 7 December 2026

## 1. Research motivation

The Consensus-Based Bundle Algorithm (CBBA) provides decentralised multi-robot task allocation through greedy bundle construction and consensus over task winners and winning bids [1]. Event-Driven CBBA (ED-CBBA) reduces communication by broadcasting allocation information only when an agent's local state changes [2].

The existing project reproduces these approaches, introduces distance-scoped re-auction following robot failure, and evaluates heterogeneous teams, communication limitations and periodic full-state refresh. Its breaking-point experiments expose a fundamental limitation: a robot can transmit an update that is lost, subsequently stop changing its state, and never retransmit the missing information. Other robots can then retain stale allocations even though the auction appears to have terminated.

The original ED-CBBA paper identifies real-world network errors, including packet loss, as an extension for future work [2]. Retransmission and partial replanning have also been studied in other CBBA variants [3, 4]. Our contribution should therefore not be described as the invention of retransmission, hashing, or event-driven communication.

### Evidence from the existing repository

The existing [Experiment 3B findings](https://github.com/NevinRock/CBBA-Python/blob/main/research_log/findings/exp3b-breaking-points.md) report the following results for 24 robots on a barely connected network. These are historical measurements from the existing experiment's stopping rule, **not** results from the proposed fixed-horizon evaluation.

| Packet loss | Standard CBBA consistency | ED-CBBA consistency | ED-CBBA + refresh/5 consistency |
|---:|---:|---:|---:|
| 0% | 100% | 100% | 100% |
| 10% | 100% | 76% | 100% |
| 20% | 100% | 46% | 100% |
| 30% | 100% | 22% | 98% |
| 40% | 100% | 6% | 82% |
| 60% | 100% | 2% | 42% |

At 30% loss, the corresponding mean broadcast counts are 828, 237 and 369. Although periodic refresh restores much of the lost reliability, it requires substantially more state broadcasts than plain ED-CBBA.

This motivates a new question: **can agents detect persistent inconsistency through small messages and exchange full allocation information only when repair is necessary?**

## 2. Research question and hypotheses

> Can a disagreement-triggered reconciliation protocol improve the reliability of ED-CBBA under packet loss while retaining lower communication overhead than periodic full-state refresh during post-failure task reallocation?

**H1 — Reliability:** DT-ED-CBBA achieves a higher probability of valid, consistent allocation than unmodified ED-CBBA under moderate packet loss.

**H2 — Communication efficiency:** DT-ED-CBBA requires fewer transmitted application-layer bytes than periodic full-state refresh at comparable allocation reliability.

**H3 — Conditional benefit:** The trade-off depends on team size, network density and packet loss. In reliable networks, the proposed digest mechanism may incur needless overhead; at extreme loss, repeated digest and repair failures may eliminate its advantage.

**H4 — Mission quality (secondary):** When a consistent allocation is attained, DT-ED-CBBA retains comparable assignment coverage and unmodified mission score to the other approaches.

These are hypotheses, not guaranteed outcomes. Failure to support H2 would itself be an informative result.

## 3. Proposed technical contribution

### 3.1 Overview

DT-ED-CBBA preserves the existing CBBA bundle construction, bidding function, compatibility constraints and consensus update rules. It changes only the communication policy.

Every agent continues to broadcast its full allocation state when its locally recorded winners or winning bids change. At a configurable interval, it additionally advertises a compact digest of its state. Neighbours compare received digests with their own state. If a discrepancy persists after normal auction updates have had time to propagate, the agents request a state exchange to repair inconsistent beliefs.

A digest is a **detection mechanism**, not a consensus decision. A matching digest does not prove that the mission is feasible; a mismatch does not identify which robot has the correct state. Conflicts are resolved using the existing CBBA rules, not by blindly copying a neighbour's allocation.

### 3.2 Agent state and messages

Let agent $i$ maintain:

- $z_i$: vector of task winner IDs.
- $y_i$: vector of winning bids.
- $s_i$: communication timestamps required by the existing CBBA consensus rules.
- $a$: allocation episode identifier, common to all surviving agents for the core experiment.
- $v_i$: local state revision, incremented whenever $z_i$ or $y_i$ changes.
- Per-neighbour tracking: last received digest, consecutive mismatch count, last probe time and pending repair request/timeout.

Use global task-ID order and a deterministic encoding for all vectors. Encode bids consistently (e.g., IEEE-754 binary64, canonical sentinel and signed zero), rather than hashing Python object representations. Exact bid differences that fall within CBBA's numerical tolerance may produce different digests; record such unnecessary repairs and consider tolerance-compatible encoding as a sensitivity study, not as an untested claim of equivalence.

Define the digest as

$$
h_i = \operatorname{BLAKE2s}_{128}(\operatorname{encode}(a,z_i,y_i)).
$$

The digest excludes local timestamps and local revision counters, which can legitimately differ even when allocation beliefs agree. Full-state messages still carry all timestamp information needed by the consensus rules. Episode and revision fields are included in message headers for freshness and replay handling.

| Message | Contents | Trigger | Destination |
|---|---|---|---|
| STATE | Episode, sender, revision, winner vector, bid vector, consensus timestamps | Existing ED-CBBA change trigger | All current neighbours |
| DIGEST | Episode, sender, revision, 128-bit digest | Every $H$ rounds | All current neighbours |
| REPAIR_REQ | Episode, IDs, request ID, expected/requester's digest | Persistent mismatch or pending-request timeout | Relevant neighbour |
| REPAIR_STATE | Request ID and current full STATE payload | Receipt of valid repair request | Requesting neighbour |

The MVP uses a full state for targeted repair. A later task-level delta/Merkle-tree optimisation is optional and must not be conflated with the tested MVP.

### 3.3 Trigger policy and default parameters

| Parameter | Default | Meaning |
|---|---:|---|
| Digest interval $H$ | 5 rounds | Compact state advertisement frequency |
| Mismatch threshold $M$ | 2 received probes | Consecutive observed disagreements with the same neighbour |
| Retry timeout $T$ | 3 rounds | Retry if repair has not arrived |
| Request cooldown | 3 rounds | Rate-limit repeated requests to the same neighbour |
| Round budget $R$ | 100 rounds | Common observation horizon for every method |
| Digest size | 16 bytes | 128-bit BLAKE2s |

At each digest observation, compare the received digest with the receiving agent's snapshot for that round. A matching digest resets the mismatch counter. Missing probes neither count as matches nor as disagreements; a pending request is retried at timeout. If a repair arrives, apply the existing consensus rules. Clear the pending request on receipt of the corresponding response (not necessarily on agreement); subsequent mismatches can trigger another repair. Do not reset persistent disagreement merely because a response was sent.

Use one outstanding request per neighbour, with duplicate request IDs handled idempotently. A neighbour may respond again to a retried request because its previous response might have been lost. All messages, including probes, requests and repair responses, experience the simulated channel; a base STATE may also serve as an arrival that clears a pending request only if the implementation explicitly defines and tests that behaviour.

### 3.4 Round-level protocol

```text
For each synchronous round r:
    Snapshot each live agent's local state.

    For each agent i:
        Send normal ED-CBBA STATE if its state has changed.
        If r is a digest round, send DIGEST.
        If a REPAIR_REQ is due from a previous observation, send it.
        If a request timeout expires, retry subject to cooldown.
        Send REPAIR_STATE for previously received valid requests.

    Apply packet loss to every attempted directed delivery.
    Deliver only successful messages to their destinations.

    For each agent i:
        Process delivered STATE/REPAIR_STATE messages through
        existing CBBA consensus rules in a deterministic order.
        Compare delivered DIGESTs with the same-round local snapshot.
        Update per-neighbour disagreement counters.
        Queue a repair request for the next round when threshold is met.
        Queue a repair response for the next round when requested.

        Run existing bundle removal and bundle construction.

    Record local states, communication counts and evaluation diagnostics.
```

Responses and requests are scheduled for later rounds to avoid zero-delay, same-round request-response shortcuts. Agents must not inspect an undelivered message, the simulator's packet-loss mask, another agent's unreceived state or the evaluator's global consensus check.

The MVP deliberately assumes all survivors know about the failure at the start of re-auction. Delayed/missing failure notifications are a separate extension: detecting an episode mismatch alone cannot establish that a robot has failed. A separate versioned failure-event dissemination protocol would be required to test that claim.

## 4. Algorithms compared

Use the same allocation inputs, scoring function, initial assignments, failure selections and radio graph for all methods.

| ID | Method | Communication policy |
|---|---|---|
| B0 | Standard CBBA | Full-state broadcast every round |
| B1 | ED-CBBA | Full-state broadcast only after local state changes |
| B2 | ED-CBBA + refresh | Change-triggered broadcast plus unconditional full-state refresh every 5 rounds |
| P1 | DT-ED-CBBA | Change-triggered broadcast plus compact digests, persistent-disagreement detection and targeted repair |

Do not introduce capability-aware bidding, adaptive auction radius or an incumbency-bonus change in P1 alone. That would make attribution of results to disagreement-triggered reconciliation impossible. Distance-scoped ED-CBBA is a useful additional benchmark or later combination, but it should be excluded from the primary comparison because it changes auction scope.

## 5. Experimental design

### 5.1 Mission environment

Reuse the existing Experiment 3 shared-capability generator and configuration: `config_exp3_shared.json`, `test/run_exp3_shared.py`, and `test/run_breakpoints.py`.

| Parameter | Setting |
|---|---|
| Map | 100 m × 100 m, uniform positions |
| Team sizes | 6, 12, 24 robots |
| Robot population | Equal air and ground robots |
| Task population | 3N tasks, evenly split between air-only, ground-only and shared |
| Robot speed | 5 m/s |
| Bundle capacity | 4 tasks per robot |
| Task value | 100 |
| Time window | [0, 240] s (start time) |
| Score discount | 0.02 |
| Exclusive task duration | 8 s |
| Shared task duration | Air 10 s; ground 5 s |
| Incumbency bonus | 10%, applied equally during re-auction |
| Failure | One assigned robot selected by a seeded draw, before execution |
| Initial auction | Loss-free, globally connected ED-CBBA, shared across methods |
| Re-auction | Global among surviving robots on the selected radio graph |

Maintain capacity 4 to reproduce Experiment 3B. Because avoidable task losses already occur with this scoring policy, explicitly distinguish **consensus/feasibility** from **coverage**. Do not discard underlying allocation failures or select only runs in which P1 succeeds.

Use a fixed graph during each re-auction. Construct the barely connected graph from the surviving robot positions using the minimum radio range required for connectivity (with a documented numerical margin). Check connectivity independently. The primary study does not claim resilience across permanent network partitions.

### 5.2 Primary experiment

Run 50 paired seeds (0–49) per cell. Compare all four methods under a common 100-round horizon with independent erasures on each attempted directed link delivery.

| Factor | Primary values |
|---|---|
| Team size | 6, 12, 24 |
| Network topology | Barely connected (1.0× connectivity threshold); fully connected |
| Packet loss probability | 0%, 10%, 20%, 30%, 40%, 60% |
| Methods | B0, B1, B2, P1 |
| Paired seeds | 50 |

Total: **7,200 post-failure method runs** (3 × 2 × 6 × 4 × 50). The 24-robot barely connected network at 30% loss is the pre-specified headline condition; run that condition first as a pilot with separate seeds, then execute the formal study on the declared seeds.

A common fixed horizon avoids rewarding a method for terminating prematurely with incorrect allocations, or penalising it solely because a different stopping rule adds an idle tail. All methods continue according to their own communication policy throughout the horizon. Report secondary retrospective time-to-stable-valid-allocation metrics separately.

### 5.3 Sensitivity and ablation

Only after the primary protocol is frozen:

| Study | Values / comparison |
|---|---|
| Digest interval | H = 2, 5, 10 rounds |
| Mismatch threshold | M = 1, 2, 3 |
| Fixed refresh frequency | K = 2, 5, 10 rounds |
| Horizon sensitivity | R = 50, 100, 200 (same methods) |
| Ablation | DT with immediate repair vs persistent mismatch threshold |
| Optional channel robustness | Burst loss (Gilbert–Elliott), with matched mean loss and disclosed transition probabilities |

Run sensitivity studies on 24-robot barely connected graphs at 0%, 20%, 30% and 40% loss, initially with a separate development seed set (e.g., 100–119). If a tuned configuration is selected, evaluate on a fresh held-out seed set (e.g., 200–249), using the same baseline configurations and report the selection rule. Do not optimise against the formal 0–49 result set and report the tuned score as an independent test.

A delayed failure-notification experiment, partition recovery or scoped-repair extension is stretch work rather than a prerequisite.

### 5.4 Randomness and paired fairness

- Generate and save each mission, failure ID, initial assignment and graph once.
- Reuse exactly those inputs across all methods; preserve global ID mapping.
- Use independent mission and communication random seeds.
- Generate potential channel draws keyed by (seed, condition, round, sender ID, receiver ID, message class, slot). Identical potential deliveries for corresponding STATE attempts across methods must not depend on whether another method happened to send a digest or request.
- Fix degrees, radio range and packet loss for the entire re-auction. All message classes are subject to the same erasure probability in the primary abstract model.
- If multiple messages occur on one directed link in a round, use separate predetermined slots. Charge each attempt. Do not claim to model congestion, airtime or real packet-size-dependent loss.
- Record the Git commit, configuration, interpreter/dependency versions and seeds. Keep aborted/error trials in the output with reasons; never silently remove them.

## 6. Evaluation metrics

### 6.1 Primary outcomes

**Allocation consistency** at round R requires all surviving robots to agree on each task winner and winning bid (with an explicit numeric tolerance, consistent with existing tests).

**Valid allocation** additionally requires:

- Each assigned task appears in exactly one path.
- Winner beliefs match actual path ownership and winning bids.
- Failed robots hold no tasks.
- Capabilities, bundle capacities and time-window/travel constraints are respected.

Report the probability of a valid, consistent allocation as the primary reliability measure. Agreement on an incomplete allocation is possible; report coverage and quality separately. Also report full coverage where achievable, and avoidable assignment loss against the existing type-capacity bound in scenarios where time windows do not bind. Never label a capacity-infeasible problem an algorithmic consensus failure.

**Application-layer transmitted bytes** are counted over the entire common horizon for all message types, including unsuccessful transmissions, probes, requests and repair responses.

### 6.2 Communication accounting

Use one explicit binary message sizing model throughout. For example:

| Field | Model size |
|---|---:|
| Common header (type, sender, episode, revision, request ID / reserved) | 17 bytes |
| Each task winner ID | 4 bytes |
| Each winning bid | 8 bytes |
| Each agent timestamp (state vector from original CBBA) | 4 bytes |
| Digest | 16 bytes |

With $T$ tasks and $N_s$ surviving agents, a full-state packet is nominally $17 + 12T + 4N_s$ bytes; a digest is 33 bytes; a repair request includes a digest and a 4-byte destination field (37 bytes); a targeted repair state adds a 4-byte destination field ($21 + 12T + 4N_s$). Use an explicit wire schema or serializer and adapt these counts if the actual timestamp/message format differs. Record the final sizes and unit-test the ledger. Do not represent these as measured physical Wi-Fi traffic.

Report both:

1. **Sender-side bytes**: one transmission per broadcast; count unicast requests/responses individually.
2. **Directed link-attempt bytes**: multiply each broadcast by its actual recipient degree; count each unicast attempt once. This is the primary communication metric for paired comparisons, alongside sender-side bytes.

Also report total full-state broadcasts, digest broadcasts, repair requests/responses, directed packet attempts, delivered/dropped packets, repair retries and per-agent communication load. A failed transmission still consumes attempted communication cost.

### 6.3 Secondary outcomes

| Metric | Definition |
|---|---|
| Time to stable valid allocation | First round from which the allocation stays valid/consistent through R; unsuccessful trials are right-censored at R |
| False termination | Legacy quiet condition reached while allocation remains invalid or inconsistent; diagnostic only |
| Unassigned and duplicate tasks | Counts from actual robot paths, plus belief discrepancies |
| Avoidable task loss | Difference between the feasible type-capacity bound and unique tasks allocated, where the bound is attainable |
| Mission score | Existing discounted reward excluding the incumbency bonus |
| Makespan | Planned completion time, clearly distinguished from physical execution |
| Repair effectiveness | Fraction of repair episodes followed by local agreement, mismatch-to-agreement delay, retries |
| Runtime | Single-process simulator time; descriptive, not physical robot/network time |

Assess validity after both consensus and bundle updates each round. Retrospective evaluation can see global state but must not provide oracle feedback to the algorithm or influence its transmission/stopping decisions.

## 7. Statistical analysis and success criteria

- Report means, medians and distributions of communication costs across paired missions.
- Report reliability as successes / 50 with Wilson 95% confidence intervals.
- Compare method pairs using paired bootstrap intervals (resample seed indices jointly; 10,000 draws) for mean byte differences and reliability differences. McNemar's exact test may supplement the paired reliability comparison; report effect sizes rather than relying solely on p-values.
- Preserve failed runs in unconditional communication comparisons. Additionally report communication among successfully recovered runs as a clearly labelled conditional diagnostic, not as the primary result.
- Plot reliability vs communication cost to expose trade-offs. Do not infer equivalence from overlapping confidence intervals.

### Pre-specified engineering target

At 24 robots, barely connected topology, 30% loss:

1. P1 should improve reliability over B1 (paired difference with a positive 95% interval preferred).
2. P1 should achieve at least 95% observed valid-allocation reliability **or** be within 5 percentage points of B2. With 50 seeds, this is an engineering target, not sufficient evidence of statistical non-inferiority; show the uncertainty.
3. P1 should reduce mean directed link-attempt bytes relative to B2 by at least 20%, with the paired interval reported.
4. P1 should not reduce allocation coverage or unmodified mission score materially relative to B2 (report paired differences, including all feasible/consistent allocations and incomplete runs).

These thresholds are proposed before experimentation. If they are not met, identify the conditions under which P1 is beneficial and quantify the cost of repair traffic. Do not alter the target after seeing the results.

## 8. Implementation plan

### Stage A — Preflight and baseline reproduction

1. Audit the current `lib/CBBA.py` round bookkeeping. The reviewed version updates `self.last_change_round` but computes `settled_round` from a separate local variable that remains zero. Restore a single source of truth and run `test/test_settled_round.py`. Do not overwrite historic result files.
2. Run the existing unit tests and smoke cases.
3. Verify that the primary fixed-horizon harness reproduces expected baseline behaviour and that changing only communication policy leaves the scoring function unchanged.
4. Preserve original solver defaults and compatibility with the earlier experiments.

### Stage B — Add DT-ED-CBBA

Suggested files (names are proposed):

- `lib/CBBA.py`: optional disagreement-triggered communication policy, message transport/accounting hooks and unchanged baseline path.
- `lib/DisagreementRepair.py`: canonical digest encoding, per-neighbour repair state, timeout/retry and counters.
- `config_dt_ed_cbba.json`: all protocol and experiment parameters.
- `test/test_dt_ed_cbba.py`: deterministic protocol and fault-injection tests.
- `test/run_dt_ed_cbba_experiment.py`: paired mission harness, fixed horizon, CLI, raw CSV and metadata.
- `test/analyse_dt_ed_cbba.py`: reproducible tables, statistics and figures.
- `results/dt_ed_cbba/`: run metadata, trial outcomes, communication logs and generated figures.

Example proposed interface (not an existing runnable command):

```bash
python -m unittest discover -s test -p 'test_*.py' -v
python test/run_dt_ed_cbba_experiment.py --smoke
python test/run_dt_ed_cbba_experiment.py --sizes 6 12 24 --loss-rates 0 .1 .2 .3 .4 .6 --topologies threshold full --seeds 50 --rounds 100 --out-root results/dt_ed_cbba/formal
python test/analyse_dt_ed_cbba.py --input results/dt_ed_cbba/formal
```

### Stage C — Required verification

| Test | Expected behaviour |
|---|---|
| Loss-free connected graph | P1 agrees with the compatible baseline allocation, or any difference is investigated |
| Forced lost critical STATE | A neighbour observes disagreement and targeted repair can restore consistency |
| Identical digests | No unnecessary repair request |
| Transient mismatch | With M=2, one mismatched probe does not trigger repair |
| Lost digest | No oracle-based repair; subsequent delivered probe can trigger it |
| Lost request or response | Timeout and retry; bytes counted on both failed and successful attempts |
| Stale response / duplicate request | Correct episode, request and timestamp handling; no invalid rollback |
| Failed agents | No transmissions or task ownership by failed agents |
| Partition | No falsely claimed global convergence merely because a component is internally quiet |
| Accounting | All message classes, unicast/broadcast sizes and directed delivery counts reconcile |
| Baseline regression | Existing CBBA/ED/refresh outputs and tests remain valid under the same settings |

Use a deterministic three- or four-robot fixture for the forced-loss test before large Monte Carlo runs. Include negative controls in which repair is intentionally disabled and the disagreement persists.

### Stage D — Run, analyse and document

1. Pilot scripted failures and the headline condition with development seeds.
2. Freeze settings; execute the formal paired study.
3. Run sensitivity analyses separately.
4. Generate all paper figures from committed scripts and raw results.
5. Document limitations and reproducibility instructions, and provide a fault-scenario animation for the required coursework video.

## 9. Proposed figures for the IEEE paper

1. **Mechanism diagram:** stale winner information after a lost update, followed by digest mismatch and targeted repair.
2. **Reliability vs packet loss:** B0, B1, B2 and P1 with confidence intervals, especially for the 24-robot sparse graph.
3. **Communication vs reliability:** bytes per re-auction and reliability; show the trade-off across loss probabilities and refresh intervals.
4. **Repair timeline:** a seeded example illustrating the lost update, detected discrepancy, request/response and convergence.
5. **Optional appendix/repository figure:** bytes separated by full states, digests, requests and repair responses; sensitivity to H and M.

Given the 5–6 page coursework limit, use the first three as the main results and retain the broader plots and raw data in the repository.

## 10. Limitations and novelty statement

The proposed method uses known distributed-systems techniques (digests, timeout/retry and targeted reconciliation) in a specific ED-CBBA communication policy. Existing work on asynchronous CBBA and adaptive retransmission must be acknowledged. The defensible contribution is the design and empirical evaluation of a neighbour-disagreement-triggered repair policy during failure re-auction, with explicit accounting for lightweight control traffic.

A preliminary literature search did not identify an exact equivalent of this proposed protocol, but this does not establish worldwide novelty. Further related-work review is necessary before making a priority claim. Do not claim a convergence theorem: the modified protocol requires separate analysis, and no fixed finite round budget guarantees delivery under arbitrary loss. Permanent disconnection, failure-detection correctness, simultaneous failures during negotiation, burst errors and actual radio contention are outside the core experimental claim.

If P1 reliably outperforms plain ED-CBBA and achieves a favourable bytes-versus-reliability trade-off against fixed refresh, that supports the proposed extension. If it does not, the boundary conditions and additional overhead remain valid findings.

## References and existing project evidence

[1] H.-L. Choi, L. Brunet and J. P. How, “Consensus-Based Decentralized Auctions for Robust Task Allocation,” *IEEE Transactions on Robotics*, vol. 25, no. 4, pp. 912–926, 2009. [IEEE Xplore](https://ieeexplore.ieee.org/document/5072249).

[2] V. Sao, T. D. Ho, S. Bhore and P. B. Sujit, “Event Driven CBBA with Reduced Communication,” *ICUAS*, 2025, doi: 10.1109/ICUAS65942.2025.11007849. [Open preprint](https://arxiv.org/abs/2509.06481).

[3] N. Buckman, J. P. How and H.-L. Choi, “Partial Replanning for Decentralized Dynamic Task Allocation,” 2019. [Paper](https://people.csail.mit.edu/nbuckman/pdfs/aiaa2019.pdf).

[4] Y. Cao, T. Long, J. Sun and Y. Zhou, “Distributed Task Allocation Algorithm for Multiple Unmanned Aerial Vehicle Based on Information Retransmission and Package Loss Compensation,” *Binggong Xuebao*, vol. 44, no. 9, pp. 2697–2708, 2023. [Paper](https://www.co-journal.com/rc-pub/front/front-article/download/123133867/lowqualitypdf/Distributed%20Task%20Allocation%20Algorithm%20for%20Multiple%20Unmanned%20Aerial%20Vehicle%20Based%20on%20Information%20Retransmission%20and%20Package%20Loss%20Compensation.pdf).

Project sources:

- [Packet-loss experiment](https://github.com/NevinRock/CBBA-Python/blob/main/doc/packet_loss_summary.md)
- [Experiment 3 shared capabilities](https://github.com/NevinRock/CBBA-Python/blob/main/research_log/findings/exp3-baseline-and-stress.md)
- [Experiment 3B breaking points](https://github.com/NevinRock/CBBA-Python/blob/main/research_log/findings/exp3b-breaking-points.md)
- [Existing CBBA implementation](https://github.com/NevinRock/CBBA-Python/blob/main/lib/CBBA.py)

**Academic integrity:** This proposal was prepared with AI assistance. The group should verify the protocol, implement and validate the code, and declare the actual use of generative AI in its final submission as required by the coursework brief.
