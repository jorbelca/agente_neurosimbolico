"""Run separately with python3 benchmark_discovery.py."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmark import BUDGETS, SEEDS, estimate
from discovery import KnowledgeDiscovery, SOURCES
from engine import POLICIES


def experiment(name):
    rows = []
    for seed in range(SEEDS):
        sim = KnowledgeDiscovery(name, seed)
        for budget in BUDGETS:
            sim.run(budget - sum(sim.policy.n))
            metrics = sim.metrics()
            assert metrics["claims"] == sum(sim.policy.wins)
            rows.append(dict(policy=name, seed=seed, budget=budget, **metrics,
                             **dict(zip(SOURCES, sim.policy.n, strict=True))))
    return rows


def main():
    tmp = Path("discovery.csv.tmp")
    with ProcessPoolExecutor(max_workers=4) as pool, tmp.open("w", newline="") as out:
        writer = None
        for rows in pool.map(experiment, POLICIES):
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            print(rows[0]["policy"], *(estimate([r["claims"] for r in rows if r["budget"] == b])
                                       for b in BUDGETS), flush=True)
    tmp.replace("discovery.csv")


if __name__ == "__main__":
    main()
