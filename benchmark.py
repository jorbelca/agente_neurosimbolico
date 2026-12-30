"""Paired trajectories. Policies cannot see the evaluation budgets."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean, stdev
from engine import Simulation, SCENARIOS, POLICIES, EXPERTS

BUDGETS = (100, 500, 1000, 5000)
STEPS = BUDGETS[-1]
SEEDS = 100


def estimate(values):
    return f"{mean(values):.2f} ± {1.984*stdev(values)/len(values)**.5:.2f}"


def compare_depletion(rewards):
    for name, values in rewards.items():
        if name != "ucb1":
            delta = [x-y for x, y in zip(values, rewards["ucb1"], strict=True)]
            print(name, "vs ucb1:", estimate(delta), "wins:", sum(d > 0 for d in delta))


def trajectory(scenario, name, seed):
    sim = Simulation(scenario, name, seed)
    for budget in BUDGETS:
        sim.run(budget - sim.t)
        metrics = (sum(sim.policy.wins), sim.regret, 100*sim.hits/budget,
                   100*mean(sim.tail), sim.delay)
        choices = ()
        if name == "meta":
            policies = sim.contexts or [sim.policy]
            choices = tuple(sum(q.selector.n[i] for q in policies) for i in range(len(EXPERTS)))
            choices += (sum(q.resets for q in policies),)
        yield budget, metrics, choices


def experiment(pair):
    scenario, name = pair
    return [list(trajectory(scenario, name, seed)) for seed in range(SEEDS)]


def main():
    depletion = {}
    pairs = list(product(SCENARIOS, POLICIES))
    with ProcessPoolExecutor(max_workers=4) as pool, open("results.csv", "w", newline="") as out, \
            open("budgets.csv", "w", newline="") as detail:
        writer = csv.writer(out)
        budgets = csv.writer(detail, lineterminator="\n")
        writer.writerow("scenario policy seed reward regret optimal_pct last500_pct delay".split())
        budgets.writerow(["scenario", "policy", "seed", "budget", "reward",
                          *("uses_" + e for e in EXPERTS), "resets"])
        for (scenario, name), runs in zip(pairs, pool.map(experiment, pairs), strict=True):
            rows = []
            for seed, run in enumerate(runs):
                for budget, metrics, choices in run:
                    budgets.writerow((scenario, name, seed, budget, metrics[0],
                                      *(choices or [None] * (len(EXPERTS)+1))))
                rows.append(run[-1][1])
                writer.writerow((scenario, name, seed, *rows[-1]))
            *metrics, delays = zip(*rows)
            if scenario == "depletion":
                depletion[name] = metrics[0]
            stats = [estimate(x) for x in metrics]
            observed = [d for d in delays if d is not None]
            print(scenario, name, *stats, len(observed), mean(observed) if observed else "-", flush=True)
    compare_depletion(depletion)


if __name__ == "__main__":
    main()
