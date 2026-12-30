"""Finite discrete actions, binary rewards. Only the evaluator sees probabilities."""
import json
import math
import random
from collections import deque
from pathlib import Path

DISCOUNTED = ("discounted_ucb", "discounted_thompson")
POLICIES = ("random", "ucb1", "thompson", *DISCOUNTED, "sw_ucb", "rotting_swa")
DISCOUNT = .995
WINDOW = 500
ARM_WINDOW = 100
SCENARIOS = ("stationary", "non_stationary", "depletion",
             "replenishment", "mixed_dynamics", "contextual")
BASE = (.10, .25, .40, .55, .75, .90)
AFTER = (.95, .60, .40, .30, .20, .05)
DECAY = (.0001, .0002, .0004, .0008, .0015, .003)
CHANGE = 2000
RECOVERY = .002
CONTEXTS = (BASE, BASE[2:] + BASE[:2], BASE[4:] + BASE[:4])


class Policy:
    def __init__(self, name, size, seed):
        if name not in POLICIES or size < 1:
            raise ValueError("Invalid policy or action count")
        self.name = name
        self.rng = random.Random(f"policy:{seed}")
        self.n = [0] * size
        self.wins = [0] * size

        # Lifetime totals drive the simulator even when the policy forgets.
        self.counts = [0] * size
        self.scores = [0] * size
        self.window = deque()
        self.histories = [deque() for _ in range(size)]

    def snapshot(self):
        return dict(n=self.n, wins=self.wins, counts=self.counts, scores=self.scores,
                    window=list(self.window), histories=list(map(list, self.histories)))

    def select(self):
        n, w = self.n, self.wins
        if self.name == "random":
            return self.rng.randrange(len(n))
        if self.name == "rotting_swa":
            if min(n) < ARM_WINDOW:
                return n.index(min(n))
            return max(range(len(n)), key=self.scores.__getitem__)
        if self.name in DISCOUNTED or self.name == "sw_ucb":
            n, w = self.counts, self.scores
        if self.name in ("ucb1", "discounted_ucb", "sw_ucb"):
            if 0 in n:
                return n.index(0)
            scale = 2 * math.log(sum(n))
            return max(range(len(n)), key=lambda i: w[i]/n[i] + math.sqrt(scale/n[i]))
        beta = self.rng.betavariate
        return max(range(len(n)), key=lambda i: beta(1+w[i], 1+n[i]-w[i]))

    def update(self, action, reward):
        if reward not in (0, 1):
            raise ValueError("Expected binary reward")
        self.n[action] += 1
        self.wins[action] += reward
        if self.name in DISCOUNTED:
            for i in range(len(self.n)):
                self.counts[i] *= DISCOUNT
                self.scores[i] *= DISCOUNT
        elif self.name == "sw_ucb":
            if len(self.window) == WINDOW:
                old, value = self.window.popleft()
                self.counts[old] -= 1
                self.scores[old] -= value
            self.window.append((action, reward))
        elif self.name == "rotting_swa":
            history = self.histories[action]
            if len(history) == ARM_WINDOW:
                self.scores[action] -= history.popleft()
            history.append(reward)
            self.scores[action] += reward
            return
        else:
            return
        self.counts[action] += 1
        self.scores[action] += reward


def step(policy, execute):
    action = policy.select()
    reward = execute(action)
    policy.update(action, reward)
    return action, reward


class Simulation:
    def __init__(self, scenario, name, seed):
        if scenario not in SCENARIOS:
            raise ValueError(scenario)
        self.scenario = scenario
        self.seed = seed
        self.policy = Policy(name, len(BASE), seed)
        self.streams = [random.Random(f"arm:{seed}:{i}") for i in range(len(BASE))]
        self.contexts = []
        if scenario == "contextual":
            self.context_rng = random.Random(f"context:{seed}")
            self.contexts = [Policy(name, len(BASE), f"{seed}:{c}") for c in range(len(CONTEXTS))]
        self.p = list(BASE)
        self.t = 0
        self.regret = 0.
        self.hits = 0
        self.tail = deque(maxlen=500)
        self.delay = None

    def execute(self, i):
        if self.scenario == "non_stationary" and self.t == CHANGE:
            self.p = list(AFTER)
        if self.scenario == "mixed_dynamics" and self.t == CHANGE:
            self.p = [base * math.exp(-rate * n)
                      for base, rate, n in zip(AFTER, DECAY, self.policy.n)]
        best = max(self.p)
        hit = self.p[i] == best
        self.regret += best - self.p[i]
        self.hits += hit
        self.tail.append(hit)
        reward = int(self.streams[i].random() < self.p[i])
        if self.scenario == "replenishment":
            for j, ceiling in enumerate(BASE):
                if j != i:
                    self.p[j] += RECOVERY * (ceiling - self.p[j])
            self.p[i] *= math.exp(-DECAY[i])
        elif self.scenario in ("depletion", "mixed_dynamics"):
            base = AFTER if self.scenario == "mixed_dynamics" and self.t >= CHANGE else BASE
            self.p[i] = base[i] * math.exp(-DECAY[i] * (self.policy.n[i] + 1))
        self.t += 1
        elapsed = self.t - CHANGE
        if (self.scenario == "non_stationary" and self.delay is None
                and elapsed >= 100 and elapsed % 100 == 0 and sum(list(self.tail)[-100:]) >= 80):
            self.delay = elapsed
        return reward

    def run(self, steps):
        for _ in range(steps):
            if self.contexts:
                c = self.context_rng.randrange(len(CONTEXTS))
                self.p = list(CONTEXTS[c])
                action, reward = step(self.contexts[c], self.execute)
                self.policy.n[action] += 1
                self.policy.wins[action] += reward
            else:
                step(self.policy, self.execute)

    def _generators(self):
        yield self.policy.rng
        yield from self.streams
        if self.contexts:
            yield self.context_rng
            for policy in self.contexts:
                yield policy.rng

    def save(self, path):
        target = Path(path)
        tmp = target.with_suffix(target.suffix + ".tmp")
        data = dict(scenario=self.scenario, seed=self.seed, name=self.policy.name,
                    p=self.p, t=self.t, regret=self.regret, hits=self.hits,
                    tail=list(self.tail), delay=self.delay, **self.policy.snapshot(),
                    contexts=[q.snapshot() for q in self.contexts],
                    states=[r.getstate() for r in self._generators()])
        tmp.write_text(json.dumps(data))
        tmp.replace(target)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        sim = cls(data["scenario"], data["name"], data["seed"])
        records = [data, *data.get("contexts", [])]
        for q, record in zip([sim.policy, *sim.contexts], records, strict=True):
            q.n, q.wins = record["n"], record["wins"]
            if "counts" in record:  # v0.1.0 stored lifetime totals only.
                q.counts, q.scores = record["counts"], record["scores"]
                q.window.extend(record["window"])
                q.histories = list(map(deque, record["histories"]))
        for key in ("p", "t", "regret", "hits", "delay"):
            setattr(sim, key, data[key])
        sim.tail.extend(data["tail"])
        for rng, (version, state, gauss) in zip(sim._generators(), data["states"], strict=True):
            rng.setstate((version, tuple(state), gauss))
        return sim
