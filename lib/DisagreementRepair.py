"""Round-synchronous digest and repair transport for the ED-CBBA experiment."""

import hashlib
import random
import struct
from collections import Counter

from CBBA import CBBA


class RepairCBBA(CBBA):
    def solve(self, *args, digest_interval=5, mismatch_threshold=2, retry=3,
              episode=1, **kwargs):
        self.interval, self.threshold, self.retry = digest_interval, mismatch_threshold, retry
        self.episode = episode
        self.control_rng = random.Random(f"repair:{kwargs.get('communication_seed', 0)}")
        self.mismatch = Counter()
        self.pending = {}
        self.responses = {}
        self.control = Counter()
        self.revision = []
        self.previous_digest = []
        return super().solve(*args, **kwargs)

    def digest(self, winners, bids):
        payload = struct.pack(">I", self.episode)
        payload += b"".join(struct.pack(">id", winner, bid or 0.0)
                            for winner, bid in zip(winners, bids))
        return hashlib.blake2s(payload, digest_size=16).digest()

    def repair_links(self, round_no, winners, bids):
        live = [i for i in range(self.num_agents) if i not in self.failed_agents]
        digests = [self.digest(z, y) for z, y in zip(winners, bids)]
        if not self.revision:
            self.revision = [0] * self.num_agents
            self.previous_digest = digests
        for i in live:
            self.revision[i] += int(self.previous_digest[i] != digests[i])
        self.previous_digest = digests
        # Draw once per directed link and class, regardless of active traffic.
        links = [(i, j) for i in live for j in live if self.graph[i][j]]
        draws = {(kind, i, j): self.control_rng.random()
                 for kind in ("digest", "request", "repair") for i, j in links}

        def deliver(kind, i, j):
            self.control[kind + "_attempts"] += 1
            received = draws[kind, i, j] >= self.packet_loss_probability
            self.control[kind + "_delivered"] += int(received)
            return received

        due_responses, self.responses = self.responses, {}
        repairs = set()
        for (sender, receiver), request_id in sorted(due_responses.items()):
            if deliver("repair", sender, receiver):
                # Even an unsolicited current snapshot can enter consensus.
                repairs.add((sender, receiver))
                request = self.pending.get((receiver, sender))
                if request and request[0] == request_id:
                    del self.pending[receiver, sender]
        for (receiver, sender), (request_id, due, attempts) in sorted(self.pending.items()):
            if due <= round_no:
                self.control["retries"] += int(attempts > 0)
                if deliver("request", receiver, sender):
                    self.responses[sender, receiver] = request_id
                self.pending[receiver, sender] = (request_id, round_no + self.retry, attempts + 1)
        if round_no % self.interval == 0:
            self.control["digest_broadcasts"] += len(live)
            for sender, receiver in links:
                if not deliver("digest", sender, receiver):
                    continue
                pair = receiver, sender
                if digests[sender] == digests[receiver]:
                    self.mismatch[pair] = 0
                    continue
                self.mismatch[pair] += 1
                if self.mismatch[pair] >= self.threshold and pair not in self.pending:
                    self.pending[pair] = (round_no, round_no + 1, 0)
        return repairs
