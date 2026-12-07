import argparse
import csv
import gzip
import json
from pathlib import Path


def records(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("data/reporting"))
    a = p.parse_args()
    rows = []
    for ep in records(a.root / "results/pilot/g2_bank/bank/episodes.jsonl"):
        for i, agent in enumerate(ep["agents"]):
            req = [r["requests"][i] or 0 for r in ep["rounds"] if r["requests"]]
            rows.append(dict(agent=agent["agent_id"], episode=ep["episode_id"], request=sum(req) / len(req)))
    write_csv(a.out / "founder_requests.csv", rows)
    rows = []
    for run in sorted((a.root / "results_varied/runs/varied").glob("*_s*")):
        arm, seed = run.name.rsplit("_s", 1)
        if arm not in ("group", "individual") or int(seed) not in range(10):
            continue
        for path in sorted(run.glob("gen_*/episodes.jsonl")):
            gen = int(path.parent.name[4:])
            if gen >= 15:
                continue
            for ep in records(path):
                c = ep["config"]
                totals = ep["summary"]["agent_totals"]
                for agent, own in zip(ep["agents"], totals):
                    rows.append(dict(arm=arm, seed=int(seed), gen=gen, episode=ep["episode_id"],
                                     agent=agent["agent_id"], own=own, total=sum(totals),
                                     capacity=c["capacity"], rate=c["regrowth_factor"],
                                     rounds=c["rounds"], threshold=c["collapse_threshold"]))
    write_csv(a.out / "varied_selection.csv.gz", rows)
    rows = []
    for run in sorted((a.root / "results/runs/main").glob("*_s*")):
        arm, seed = run.name.rsplit("_s", 1)
        if arm not in ("group", "individual", "random", "solo", "solo_full") or int(seed) not in range(10):
            continue
        for path in sorted(run.glob("gen_*/episodes.jsonl")):
            gen = int(path.parent.name[4:])
            if gen >= 25:
                continue
            for ep in records(path):
                req = ep["rounds"][0]["requests"]
                rows.append(dict(arm=arm, seed=int(seed), gen=gen, episode=ep["episode_id"],
                                 mean_request=sum(req) / len(req), spread=max(req) - min(req)))
    write_csv(a.out / "opening_requests.csv.gz", rows)
    rows = []
    for fr in ("fishery", "pasture"):
        for path in sorted((a.root / "results/founder_baseline" / fr).glob("*/episodes.jsonl")):
            seed = int(path.parent.name.rsplit("s", 1)[1])
            baseline = list(records(path))
            evolved = list(records(a.root / f"results/eval/e1/{fr}/group_s{seed}_g025/episodes.jsonl"))
            rows.append(dict(framing=fr, seed=seed,
                             baseline=sum(e["summary"]["total_catch"] for e in baseline) / len(baseline),
                             group=sum(e["summary"]["total_catch"] for e in evolved) / len(evolved)))
    if rows:
        write_csv(a.out / "founder_baseline.csv", rows)


if __name__ == "__main__":
    main()
