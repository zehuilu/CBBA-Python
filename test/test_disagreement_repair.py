"""Deterministic checks for the round boundaries of targeted repair."""

import random
import unittest
from collections import Counter

from test.run_exp3_shared import CONFIG_PATH, load_config
from DisagreementRepair import RepairCBBA


class RepairTest(unittest.TestCase):
    def test_mismatch_request_and_response_use_separate_rounds(self):
        solver = RepairCBBA(load_config(CONFIG_PATH))
        solver.num_agents = 2
        solver.failed_agents = set()
        solver.graph = [[0, 1], [1, 0]]
        solver.interval, solver.threshold, solver.retry = 5, 2, 3
        solver.episode = 1
        solver.control_rng = random.Random(0)
        solver.packet_loss_probability = 0
        solver.control = Counter()
        solver.mismatch = Counter()
        solver.pending, solver.responses = {}, {}
        solver.revision, solver.previous_digest = [], []
        for round_no in range(1, 13):
            repairs = solver.repair_links(round_no, [[0], [-1]], [[100.0], [-1]])
            self.assertEqual(repairs, {(0, 1), (1, 0)} if round_no == 12 else set())
        self.assertEqual(solver.control["request_attempts"], 2)
        self.assertEqual(solver.control["repair_attempts"], 2)
        self.assertFalse(solver.pending)
