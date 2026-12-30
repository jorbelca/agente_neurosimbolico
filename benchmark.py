"""Run paired simulations and export per-seed observations."""
import csv
from statistics import mean, stdev
from engine import Simulation, SCENARIOS, POLICIES

STEPS = 5000
SEEDS = 100


def estimate(values):
    return f"{mean(values):.2f} ± {1.984*stdev(values)/SEEDS**.5:.2f}"


def compare_depletion(rewards):
    for name, values in rewards.items():
        if name != "ucb1":
            delta = [x-y for x, y in zip(values, rewards["ucb1"], strict=True)]
            print(name, "vs ucb1:", estimate(delta), "wins:", sum(d > 0 for d in delta))


def main():
    depletion = {}
    with open("results.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("scenario policy seed reward regret optimal_pct last500_pct delay".split())
        for scenario in SCENARIOS:
            for name in POLICIES:
                rows = []
                for seed in range(SEEDS):
                    sim = Simulation(scenario, name, seed)
                    sim.run(STEPS)
                    row = (sum(sim.policy.wins), sim.regret, 100*sim.hits/STEPS,
                           100*mean(sim.tail), sim.delay)
                    writer.writerow((scenario, name, seed, *row))
                    rows.append(row)
                *metrics, delays = zip(*rows)
                if scenario == "depletion":
                    depletion[name] = metrics[0]
                stats = [estimate(x) for x in metrics]
                observed = [d for d in delays if d is not None]
                print(scenario, name, *stats, len(observed), mean(observed) if observed else "-", flush=True)
    compare_depletion(depletion)


if __name__ == "__main__":
    main()
