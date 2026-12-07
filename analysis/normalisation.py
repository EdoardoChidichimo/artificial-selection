import csv
import gzip
from collections import defaultdict
from functools import cache

import numpy as np

from artsel.evolve.fitness import select


@cache
def maximum(capacity, rate, horizon, threshold):
    values = np.zeros(capacity + 1, dtype=int)
    for _ in range(horizon):
        nxt = np.zeros_like(values)
        for stock in range(threshold, capacity + 1):
            candidates = []
            for remaining in range(stock + 1):
                future_stock = min(capacity, int(remaining + rate * remaining * (1 - remaining / capacity)))
                future = 0 if remaining < threshold else values[future_stock]
                candidates.append(stock - remaining + future)
            nxt[stock] = max(candidates)
        values = nxt
    return int(values[capacity])


def main():
    recorded = defaultdict(dict)
    with open("results_varied/export/fitness.csv") as f:
        for r in csv.DictReader(f):
            recorded[(r["arm"], int(r["seed"]), int(r["gen"]))][r["agent"]] = int(r["rank"])
    scores = defaultdict(lambda: defaultdict(list))
    with gzip.open("data/reporting/varied_selection.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            key = (r["arm"], int(r["seed"]), int(r["gen"]))
            cap, rate, horizon, threshold = int(r["capacity"]), float(r["rate"]), int(r["rounds"]), int(r["threshold"])
            numerator = float(r["total"]) if r["arm"] == "group" else 5 * float(r["own"])
            scores[key][r["agent"]].append(numerator / maximum(cap, rate, horizon, threshold))
    changed = defaultdict(int)
    counts = defaultdict(int)
    for (arm, seed, gen), agents in sorted(scores.items()):
        fitness = {k: float(np.mean(agents[k])) for k in sorted(agents)}
        _, parents, _ = select(fitness, 4, 10, np.random.default_rng([seed, gen, 31337]))
        original = sorted(recorded[(arm, seed, gen)], key=recorded[(arm, seed, gen)].get)[:10]
        changed[arm] += set(parents) != set(original)
        counts[arm] += 1
    for arm in sorted(counts):
        print(f"{arm}: parent set changed in {changed[arm]}/{counts[arm]} recorded generations")


if __name__ == "__main__":
    main()
