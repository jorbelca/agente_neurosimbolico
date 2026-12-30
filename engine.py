"""Finite discrete actions, binary rewards. Only the evaluator sees probabilities."""
import json
import math
import random
from collections import deque
from pathlib import Path

POLICIES = ("random", "ucb1", "thompson")
SCENARIOS = ("stationary", "non_stationary", "depletion")
BASE = (.10, .25, .40, .55, .75, .90)
AFTER = (.95, .60, .40, .30, .20, .05)
DECAY = (.0001, .0002, .0004, .0008, .0015, .003)
CHANGE = 2000


class Policy:
    def __init__(self, name, size, seed):
        if name not in POLICIES or size < 1:
            raise ValueError("Invalid policy or action count")
        self.name = name
        self.rng = random.Random(f"policy:{seed}")
        self.n = [0] * size
        self.wins = [0] * size

    def select(self):
        n, w = self.n, self.wins
        if self.name == "random":
            return self.rng.randrange(len(n))
        if self.name == "ucb1":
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
        self.p = list(BASE)
        self.t = 0
        self.regret = 0.
        self.hits = 0
        self.tail = deque(maxlen=500)
        self.delay = None

    def execute(self, i):
        if self.scenario == "non_stationary" and self.t == CHANGE:
            self.p = list(AFTER)
        best = max(self.p)
        hit = self.p[i] == best
        self.regret += best - self.p[i]
        self.hits += hit
        self.tail.append(hit)
        reward = int(self.streams[i].random() < self.p[i])
        if self.scenario == "depletion":
            self.p[i] = BASE[i] * math.exp(-DECAY[i] * (self.policy.n[i] + 1))
        self.t += 1
        elapsed = self.t - CHANGE
        if (self.scenario == "non_stationary" and self.delay is None
                and elapsed >= 100 and elapsed % 100 == 0 and sum(list(self.tail)[-100:]) >= 80):
            self.delay = elapsed
        return reward

    def run(self, steps):
        for _ in range(steps):
            step(self.policy, self.execute)

    def save(self, path):
        target = Path(path)
        tmp = target.with_suffix(target.suffix + ".tmp")
        data = dict(scenario=self.scenario, seed=self.seed, name=self.policy.name,
                    n=self.policy.n, wins=self.policy.wins, p=self.p, t=self.t,
                    regret=self.regret, hits=self.hits, tail=list(self.tail), delay=self.delay,
                    states=[r.getstate() for r in [self.policy.rng, *self.streams]])
        tmp.write_text(json.dumps(data))
        tmp.replace(target)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        sim = cls(data["scenario"], data["name"], data["seed"])
        sim.policy.n, sim.policy.wins = data["n"], data["wins"]
        for key in ("p", "t", "regret", "hits", "delay"):
            setattr(sim, key, data[key])
        sim.tail.extend(data["tail"])
        for rng, (version, state, gauss) in zip([sim.policy.rng, *sim.streams], data["states"], strict=True):
            rng.setstate((version, tuple(state), gauss))
        return sim
