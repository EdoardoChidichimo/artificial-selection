import csv, glob, json, os, re

OUT = "data/figure2"
os.makedirs(OUT, exist_ok=True)
ARMS = ["group", "individual", "random", "solo", "solo_full"]

def episodes(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def cell_meta(dirname):
    base = os.path.basename(dirname)
    if base == "base":
        return "base", "", ""
    m = re.match(r"(.+)_s(\d+)_g(\d+)$", base)
    return m.group(1), m.group(2), m.group(3)

stock_rows, req_rows = [], []

def add_stock(ep, source, arm, seed):
    cap = ep["config"]["capacity"]
    stocks = {r["index"]: r["stock_start"] for r in ep["rounds"]}
    last = ep["rounds"][-1]
    end = 0 if last["collapsed"] else last["stock_after_regrowth"]
    for t in range(1, 14):
        s = stocks.get(t, end if t == len(ep["rounds"]) + 1 else 0 if t > len(ep["rounds"]) else None)
        stock_rows.append(dict(source=source, arm=arm, seed=seed, episode=ep["episode_id"], round=t,
                               stock_frac=s / cap, capacity=cap))

def add_requests(ep, source, arm, seed):
    cap = ep["config"]["capacity"]
    for r in ep["rounds"]:
        for a, q in enumerate(r["requests"]):
            req_rows.append(dict(source=source, arm=arm, seed=seed, episode=ep["episode_id"], round=r["index"],
                                 agent=a, request=q, stock=r["stock_start"], capacity=cap))


for ep in episodes("results/eval/e4/base/solo_episodes.jsonl"):
    add_stock(ep, "solo_base", "base", "")
    add_requests(ep, "solo_base", "base", "")

for d in sorted(glob.glob("results/eval/e1/fishery/*")):
    arm, seed, gen = cell_meta(d)
    if gen not in ("", "025"):
        continue
    for ep in episodes(f"{d}/episodes.jsonl"):
        add_stock(ep, "fishery", arm, seed)
        add_requests(ep, "cap100", arm, seed)

for d in sorted(glob.glob("results/eval/e6/capacity_*/*")):
    arm, seed, gen = cell_meta(d)
    if gen not in ("", "025"):
        continue
    cap = re.search(r"capacity_(\d+)", d).group(1)
    for ep in episodes(f"{d}/episodes.jsonl"):
        add_requests(ep, f"cap{int(cap)}", arm, seed)

for name, rows in (("stock", stock_rows), ("requests", req_rows)):
    with open(f"{OUT}/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(name, len(rows))
