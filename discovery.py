"""Synthetic retrieval with shared documents, binary novelty and source attribution."""
import json
import random
from pathlib import Path
from typing import NamedTuple

from engine import Policy, step

SOURCES = ("keywords", "semantic", "citations", "authors", "recent", "counter")
# Probability of drawing from the specialist pool instead of the full index.
FOCUS = (0, .55, .85, .75, .40, .65)


class Document(NamedTuple):
    hypothesis: int
    concept: int
    against: bool
    relevant: bool
    quality: float


def corpus(seed):
    rng = random.Random(f"corpus:{seed}")
    docs = []
    for i in range(8000):
        h = i % 50
        topic = h % 20
        docs.append(Document(h, 10 * topic + rng.randrange(10), i < 120, i < 1200, rng.random()))
    rng.shuffle(docs)
    index = list(range(len(docs))) + rng.sample(range(len(docs)), 2000)
    relevant = [i for i in index if docs[i].relevant]
    pools = (index, relevant, [i for i in relevant if docs[i].quality >= .8],
             [i for i in relevant if docs[i].hypothesis < 15],
             [i for i in relevant if i >= 4000], [i for i in relevant if docs[i].against])
    return docs, pools


class KnowledgeDiscovery:
    def __init__(self, name, seed):
        self.seed = seed
        self.policy = Policy(name, len(SOURCES), seed)
        self.docs, self.pools = corpus(seed)
        self.streams = [random.Random(f"source:{seed}:{s}") for s in SOURCES]
        self.seen = {}  # Preserve discovery order when rebuilding evidence.
        self.evidence = {}

    def observe(self, doc_id):
        if doc_id in self.seen:
            return 0
        self.seen[doc_id] = None
        doc = self.docs[doc_id]
        if not doc.relevant or doc.quality < .5:
            return 0
        claim = (doc.hypothesis, doc.concept, doc.against)
        new = claim not in self.evidence
        self.evidence.setdefault(claim, []).append(doc_id)
        return int(new)

    def execute(self, source):
        rng = self.streams[source]
        pool = self.pools[source] if rng.random() < FOCUS[source] else self.pools[0]
        return self.observe(rng.choice(pool))

    def run(self, steps):
        for _ in range(steps):
            step(self.policy, self.execute)

    def metrics(self):
        claims = self.evidence
        return dict(claims=len(claims), unique_docs=len(self.seen),
                    accepted=sum(map(len, claims.values())),
                    concepts=len({c for _, c, _ in claims}),
                    topics=len({h % 20 for h, _, _ in claims}),
                    hypotheses=len({h for h, _, _ in claims}),
                    counterclaims=sum(a for _, _, a in claims),
                    conflicts=sum(a and (h, c, False) in claims for h, c, a in claims),
                    repeats=sum(self.policy.n) - len(self.seen))

    def save(self, path):
        target = Path(path)
        tmp = target.with_suffix(target.suffix + ".tmp")
        data = dict(seed=self.seed, name=self.policy.name, policy=self.policy.snapshot(),
                    seen=list(self.seen), states=[r.getstate() for r in [self.policy.rng, *self.streams]])
        tmp.write_text(json.dumps(data))
        tmp.replace(target)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        sim = cls(data["name"], data["seed"])
        sim.policy.restore(data["policy"])
        for doc_id in data["seen"]:
            sim.observe(doc_id)
        for rng, (version, state, gauss) in zip([sim.policy.rng, *sim.streams], data["states"], strict=True):
            rng.setstate((version, tuple(state), gauss))
        return sim
