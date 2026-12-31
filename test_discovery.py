import tempfile
import unittest
from pathlib import Path

from discovery import Document, KnowledgeDiscovery, SOURCES, corpus
from engine import POLICIES


class DiscoveryTests(unittest.TestCase):
    def test_population(self):
        docs, pools = corpus(0)
        self.assertEqual(len(pools[0]), 10000)
        self.assertEqual(len(set(pools[0])), 8000)
        self.assertEqual(sum(d.relevant for d in docs), 1200)
        self.assertEqual(sum(d.against and d.relevant for d in docs), 120)
        self.assertEqual(len({d.concept for d in docs}), 200)
        self.assertEqual(len({d.hypothesis for d in docs}), 50)

    def test_novelty_and_provenance(self):
        sim = KnowledgeDiscovery("random", 1)
        doc = Document(2, 20, False, True, .5)
        sim.docs = [doc, doc, doc._replace(against=True), doc._replace(quality=.49),
                    doc._replace(relevant=False), doc._replace(concept=21, against=True)]
        self.assertEqual([sim.observe(i) for i in [0, 0, 1, 2, 3, 4, 5]], [1, 0, 0, 1, 0, 0, 1])
        self.assertEqual(sim.evidence[2, 20, False], [0, 1])
        self.assertEqual(sim.metrics()["conflicts"], 1)

    def test_paired_sources(self):
        a = KnowledgeDiscovery("meta", 5)
        b = KnowledgeDiscovery("ucb1", 5)
        self.assertEqual(a.docs, b.docs)
        for i in range(len(SOURCES)):
            a.execute(i)
        for i in reversed(range(len(SOURCES))):
            b.execute(i)
        self.assertEqual(a.seen, b.seen)

    def test_resume_and_accounting(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.json"
            for name in POLICIES:
                with self.subTest(name=name):
                    a = KnowledgeDiscovery(name, 19)
                    a.run(700)
                    a.save(path)
                    b = KnowledgeDiscovery.load(path)
                    for sim in (a, b):
                        sim.run(300)
                        m = sim.metrics()
                        self.assertEqual(m["claims"], sum(sim.policy.wins))
                        self.assertEqual(m["unique_docs"] + m["repeats"], 1000)
                    self.assertEqual(list(a.seen), list(b.seen))
                    self.assertEqual(a.evidence, b.evidence)
                    self.assertEqual(a.policy.n, b.policy.n)
