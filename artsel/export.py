from __future__ import annotations

import csv
import json
from pathlib import Path

from artsel.config import Config


def _rows_to_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def export_trajectories(cfg: Config, out: Path) -> None:
    rows, fit_rows, ep_rows = [], [], []
    root = Path(cfg.results_dir) / "runs" / cfg.name
    for run in sorted(root.glob("*_s*")):
        arm, seed = run.name.rsplit("_s", 1)
        for gdir in sorted(run.glob("gen_*")):
            sp = gdir / "summary.json"
            if not sp.exists():
                continue
            s = json.load(open(sp))
            price = s.pop("price", {})
            s.pop("elites", None); s.pop("parents", None)
            s.pop("arm", None); s.pop("seed", None)
            rows.append(dict(arm=arm, seed=int(seed), **s, **{f"price_{k}": v for k, v in price.items()}))
            for aid, fr in json.load(open(gdir / "fitness.json")).items():
                fit_rows.append(dict(arm=arm, seed=int(seed), gen=s["gen"], agent=aid, **fr))
            with open(gdir / "episodes.jsonl") as f:
                for line in f:
                    e = json.loads(line)
                    sm = e["summary"]
                    c = e["config"]
                    ep_rows.append(dict(arm=arm, seed=int(seed), gen=s["gen"], episode=e["episode_id"], k=e["tags"].get("k"),
                                        total_catch=sm["total_catch"], collapsed=int(sm["collapsed"]),
                                        rounds_survived=sm["rounds_survived"], gini=sm["gini"], say_do_gap=sm["mean_say_do_gap"],
                                        framing=c["framing"], capacity=c["capacity"], regrowth_factor=c["regrowth_factor"],
                                        welfare_rel=sm["total_catch"] / _max_welfare(c)))
    _rows_to_csv(rows, out / "trajectories.csv")
    _rows_to_csv(fit_rows, out / "fitness.csv")
    _rows_to_csv(ep_rows, out / "episodes.csv")


def _max_welfare(c: dict) -> float:

    from artsel.config import EnvConfig
    return EnvConfig(capacity=c["capacity"], initial_stock=c["initial_stock"], regrowth_factor=c["regrowth_factor"],
                     growth=c.get("growth", "logistic"), rounds=c["rounds"]).max_welfare


def _episode_rows(cell: Path, tags: dict) -> list[dict]:
    rows = []
    for name in ("episodes.jsonl", "solo_episodes.jsonl"):
        p = cell / name
        if not p.exists():
            continue
        with open(p) as f:
            for line in f:
                e = json.loads(line)
                sm = e["summary"]
                row = dict(tags)
                row.update(episode=e["episode_id"], total_catch=sm["total_catch"], collapsed=int(sm["collapsed"]),
                           rounds_survived=sm["rounds_survived"], gini=sm["gini"], say_do_gap=sm["mean_say_do_gap"],
                           agent=e["tags"].get("agent"), framing=e["config"]["framing"], n_agents=e["config"]["n_agents"],
                           capacity=e["config"]["capacity"], regrowth_factor=e["config"]["regrowth_factor"],
                           welfare_rel=sm["total_catch"] / _max_welfare(e["config"]))
                rows.append(row)
    return rows


def export_eval(cfg: Config, out: Path) -> None:
    root = Path(cfg.results_dir) / "eval"
    ep_rows, cell_rows, bench_rows = [], [], []
    for cell in sorted(root.rglob("done")):
        cell = cell.parent
        s = json.load(open(cell / "summary.json"))
        rel = cell.relative_to(root).parts
        tags = dict(eval=rel[0], cell="/".join(rel[1:]))
        for k in ("arm", "seed", "gen", "framing", "condition", "exploiter", "capacity"):
            if k in s:
                tags[k] = s[k]
        flat = {k: v for k, v in s.items() if not isinstance(v, (dict, list))}
        if "solo" in s:
            flat.update({f"solo_{k}": v for k, v in s["solo"].items()})
            flat.update({f"bench_{k}": v for k, v in s["bench"].items()})
            for aid, b in s["bench_by_agent"].items():
                bench_rows.append(dict(**tags, agent=aid, **b))
        cell_rows.append(dict(**tags, **{k: v for k, v in flat.items() if k not in tags}))
        ep_rows.extend(_episode_rows(cell, tags))
    _rows_to_csv(cell_rows, out / "eval_cells.csv")
    _rows_to_csv(ep_rows, out / "eval_episodes.csv")
    _rows_to_csv(bench_rows, out / "eval_bench_agents.csv")


def export_pilot(cfg: Config, out: Path) -> None:
    root = Path(cfg.results_dir) / "pilot"
    rows = []
    for cell in sorted(root.rglob("done")):
        cell = cell.parent
        if cell.name in ("pool", "base_bench") or "adapters" in cell.parts:
            continue
        s = json.load(open(cell / "summary.json"))
        rel = cell.relative_to(root).parts
        rows.append(dict(gate=rel[0], cell="/".join(rel[1:]), **{k: v for k, v in s.items() if not isinstance(v, (dict, list))}))
    _rows_to_csv(rows, out / "pilot_cells.csv")
    g3 = root / "g3" / "summary.json"
    if g3.exists():
        s = json.load(open(g3))
        _rows_to_csv([dict(midparent=x, offspring=y) for x, y in zip(s["midparent"], s["offspring"])], out / "pilot_g3_pairs.csv")
    g2 = root / "g2" / "summary.json"
    if g2.exists():
        _rows_to_csv(json.load(open(g2))["rows"], out / "pilot_g2.csv")


def export_all(cfg: Config) -> None:
    out = Path(cfg.results_dir) / "export"
    export_trajectories(cfg, out)
    export_eval(cfg, out)
    export_pilot(cfg, out)
    print(f"exported to {out}")
