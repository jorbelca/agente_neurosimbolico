import tempfile
import unittest
from pathlib import Path
from engine import ARM_WINDOW, DISCOUNT, DISCOUNTED, WINDOW
from engine import AFTER, BASE, CHANGE, POLICIES, SCENARIOS, Policy, Simulation, step


class EngineTests(unittest.TestCase):
    def test_generic_feedback(self):
        policy = Policy("ucb1", 2, 0)
        for _ in range(100):
            step(policy, lambda arm: arm)
        self.assertGreater(policy.n[1], 90)
        with self.assertRaises(ValueError):
            policy.update(0, .5)

    def test_discount_on_unselected_arm(self):
        for name in DISCOUNTED:
            policy = Policy(name, 2, 0)
            policy.update(0, 1)
            policy.update(1, 0)
            self.assertEqual(policy.counts, [DISCOUNT, 1])
            self.assertEqual(policy.scores, [DISCOUNT, 0])
            self.assertEqual(policy.n, [1, 1])

    def test_global_window(self):
        policy = Policy("sw_ucb", 2, 0)
        policy.update(0, 1)
        for _ in range(WINDOW):
            policy.update(1, 0)
        self.assertEqual(policy.counts, [0, WINDOW])
        self.assertEqual(policy.scores, [0, 0])
        self.assertEqual(policy.select(), 0)

    def test_per_arm_window(self):
        policy = Policy("rotting_swa", 2, 0)
        for _ in range(2 * ARM_WINDOW):
            step(policy, lambda arm: arm)
        self.assertEqual(policy.n, [ARM_WINDOW, ARM_WINDOW])
        self.assertEqual(policy.select(), 1)
        for _ in range(ARM_WINDOW + 1):
            policy.update(0, 1)
        self.assertEqual(policy.scores, [ARM_WINDOW, ARM_WINDOW])
        policy.update(1, 0)
        self.assertEqual(policy.select(), 0)

    def test_paired_streams(self):
        for name in POLICIES:
            sim = Simulation("stationary", name, 5)
            expected = Simulation("stationary", "random", 5)
            sim.run(200)
            for i, count in enumerate(sim.policy.n):
                wins = sum(expected.streams[i].random() < BASE[i] for _ in range(count))
                self.assertEqual(wins, sim.policy.wins[i])

    def test_change_boundary(self):
        sim = Simulation("non_stationary", "ucb1", 1)
        sim.run(CHANGE)
        self.assertEqual(tuple(sim.p), BASE)
        sim.run(1)
        self.assertEqual(tuple(sim.p), AFTER)

    def test_depletion(self):
        sim = Simulation("depletion", "ucb1", 0)
        sim.run(1)
        self.assertLess(sim.p[0], BASE[0])
        self.assertEqual(tuple(sim.p[1:]), BASE[1:])
        self.assertAlmostEqual(sim.regret, .8)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder)/"a", Path(folder)/"b"
            for scenario in SCENARIOS:
                for name in POLICIES:
                    with self.subTest(scenario=scenario, name=name):
                        sim = Simulation(scenario, name, 42)
                        sim.run(2500)
                        sim.save(a)
                        restored = Simulation.load(a)
                        sim.run(2500)
                        restored.run(2500)
                        sim.save(a)
                        restored.save(b)
                        self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_learning(self):
        for name in ("ucb1", "thompson"):
            sim = Simulation("stationary", name, 42)
            sim.run(5000)
            self.assertGreater(sum(sim.tail), 450)
            self.assertLess(sim.regret, 400)


if __name__ == "__main__":
    unittest.main()
