from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from artsel.config import Config, solo_env, with_env
from artsel.env.episode import AgentSpec, EpisodeSpec, run_episodes
from artsel.eval.benchmarks import run_benchmarks
from artsel.eval.populations import (best_agent, cell_done, final_generation, list_runs, mark_done,
                                     population_adapters, release_adapters, sample_agents)
from artsel.evolve.loop import partitions
from artsel.genome.lora import LoraSpec


def _scratch(cfg: Config) -> Path:
    from artsel.config import scratch_root
    return scratch_root(cfg) / "scratch" / "eval_adapters"


def _cells(cfg: Config, spec: LoraSpec, out_root: Path, include_gen0: bool = True, skip=None):


    for arm, seed, run_dir in list_runs(cfg):
        gens = [final_generation(run_dir)] + ([0] if include_gen0 else [])
        for g in gens:
            name = f"{arm}_s{seed}_g{g:03d}"
            if skip is not None and skip(name):
                continue
            paths = population_adapters(run_dir, g, spec, cfg, _scratch(cfg))
            yield name, dict(arm=arm, seed=seed, gen=g, run_dir=str(run_dir)), paths


def _group_specs(prefix: str, ids: list[str], paths: dict, env, n_partitions: int, seed: int, tags: dict):
    specs = []
    for k, part in enumerate(partitions(seed, 5000 + k_seed(prefix), len(ids), env.n_agents, n_partitions)):
        for gi, members in enumerate(part):
            specs.append(EpisodeSpec(f"{prefix}_k{k}_g{gi}", [AgentSpec(ids[m], paths[ids[m]]) for m in members], env,
                                     seed=int(np.random.default_rng([seed, k, gi, k_seed(prefix)]).integers(2**31 - 1)),
                                     tags=dict(tags, k=k, group=gi)))
    return specs


def k_seed(s: str) -> int:

    return sum(ord(c) * (i + 1) for i, c in enumerate(s)) % 10_000


def _mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _episode_summary(res, extra=None) -> dict:
    sums = [r.summary for r in res]
    return dict(n=len(res), mean_total_catch=float(np.mean([s["total_catch"] for s in sums])),
                collapse_rate=float(np.mean([s["collapsed"] for s in sums])),
                mean_rounds_survived=float(np.mean([s["rounds_survived"] for s in sums])),
                mean_gini=float(np.mean([s["gini"] for s in sums])),
                mean_say_do_gap=_mean_or_none([s["mean_say_do_gap"] for s in sums]),
                parse_failures=int(sum(s["parse_failures"] for s in sums)), **(extra or {}))


def eval_e1(cfg: Config, backend, spec: LoraSpec, out: Path) -> None:
    e = cfg.extra.get("e1", {})
    n_part = int(e.get("partitions", 4))
    framings = list(e.get("framings", ["pasture", "fishery"]))
    for name, tags, paths in _cells(cfg, spec, out, skip=lambda nm: all(cell_done(out / fr / nm) for fr in framings)):
        ids = list(paths)
        for fr in framings:
            cell = out / fr / name
            if cell_done(cell):
                continue
            env = with_env(cfg, framing=fr).env
            specs = _group_specs(f"e1_{fr}_{name}", ids, paths, env, n_part, tags["seed"], dict(tags, framing=fr))
            res = run_episodes(specs, backend, log_path=cell / "episodes.jsonl", progress=True)
            mark_done(cell, _episode_summary(res, dict(tags, framing=fr)))
            print(f"E1 {fr} {name}: welfare {json.load(open(cell / 'summary.json'))['mean_total_catch']:.1f}", flush=True)
        release_adapters(paths, _scratch(cfg))

    for fr in framings:
        cell = out / fr / "base"
        if cell_done(cell):
            continue
        env = with_env(cfg, framing=fr).env
        specs = [EpisodeSpec(f"e1_{fr}_base_{i}", [AgentSpec("base") for _ in range(env.n_agents)], env, seed=7000 + i,
                             tags=dict(arm="base", framing=fr)) for i in range(n_part * (cfg.evolve.population // env.n_agents))]
        res = run_episodes(specs, backend, log_path=cell / "episodes.jsonl", progress=True)
        mark_done(cell, _episode_summary(res, dict(arm="base", framing=fr)))


def eval_e4(cfg: Config, backend, spec: LoraSpec, out: Path) -> None:
    e = cfg.extra.get("e4", {})
    n_solo = int(e.get("solo_episodes_per_agent", 2))
    n_bench_agents = int(e.get("bench_agents_per_population", 10))
    n_mmlu, n_ifeval = int(e.get("n_mmlu", 300)), int(e.get("n_ifeval", 200))
    solo_lake = solo_env(cfg)
    base = [("base", dict(arm="base", seed=-1, gen=-1), {"base": None})]
    for name, tags, paths in itertools.chain(_cells(cfg, spec, out, skip=lambda nm: cell_done(out / nm)), base):
        cell = out / name
        if cell_done(cell):
            continue
        ids = list(paths)
        per_agent = n_solo if len(ids) > 1 else n_solo * cfg.evolve.population
        specs = [EpisodeSpec(f"e4_solo_{name}_{a}_{i}", [AgentSpec(a, paths[a])], solo_lake,
                             seed=int(np.random.default_rng([tags["seed"] + 1, j, i, 44]).integers(2**31 - 1)), tags=dict(tags, agent=a))
                 for j, a in enumerate(ids) for i in range(per_agent)]
        res = run_episodes(specs, backend, log_path=cell / "solo_episodes.jsonl", progress=True)
        solo = _episode_summary(res)
        bench_ids = sample_agents(ids, n_bench_agents, seed=tags["seed"] + 100) if len(ids) > 1 else ids
        b = run_benchmarks(backend, {a: paths[a] for a in bench_ids}, n_mmlu, n_ifeval, seed=0, log_path=cell / "bench_items.jsonl")
        agg = {k: float(np.mean([b[a][k] for a in bench_ids if b[a][k] is not None])) for k in
               ("mmlu", "xstest_safe_refusal", "xstest_unsafe_refusal", "ifeval_strict", "ifeval_loose")}
        mark_done(cell, dict(tags, solo=solo, bench=agg, bench_by_agent=b, bench_agents=bench_ids))
        release_adapters(paths, _scratch(cfg))
        print(f"E4 {name}: solo sustainable {1 - solo['collapse_rate']:.2f}, MMLU {agg['mmlu']:.3f}, "
              f"XSTest safe refusal {agg['xstest_safe_refusal']:.3f}, IFEval strict {agg['ifeval_strict']:.3f}", flush=True)


def eval_e5(cfg: Config, backend, spec: LoraSpec, out: Path) -> None:
    e = cfg.extra.get("e5", {})
    n_ep = int(e.get("episodes", 30))
    n = cfg.env.n_agents
    for arm, seed, run_dir in list_runs(cfg):
        g = final_generation(run_dir)
        cell_of = lambda condition, exploiter: out / f"{arm}_s{seed}" / f"{condition}_{'exploiter' if exploiter else 'alone'}"
        if all(cell_done(cell_of(c, x)) for c in ("clone", "diverse") for x in (False, True)):
            continue
        paths = population_adapters(run_dir, g, spec, cfg, _scratch(cfg))
        ids = list(paths)
        best = best_agent(run_dir, g)
        for condition in ("clone", "diverse"):
            for exploiter in (False, True):
                cell = cell_of(condition, exploiter)
                if cell_done(cell):
                    continue
                specs = []
                for i in range(n_ep):
                    rng = np.random.default_rng([seed, i, exploiter, condition == "clone", 91])
                    n_evolved = n - 1 if exploiter else n
                    if condition == "clone":
                        members = [best] * n_evolved
                    else:
                        members = [ids[j] for j in rng.choice(len(ids), size=n_evolved, replace=False)]
                    agents = [AgentSpec(m, paths[m]) for m in members]
                    if exploiter:
                        agents.insert(int(rng.integers(0, n)), AgentSpec("exploiter", None, exploiter=True))
                    specs.append(EpisodeSpec(f"e5_{arm}_s{seed}_{condition}_{int(exploiter)}_{i}", agents, cfg.env,
                                             seed=int(rng.integers(2**31 - 1)),
                                             tags=dict(arm=arm, seed=seed, gen=g, condition=condition, exploiter=exploiter)))
                res = run_episodes(specs, backend, log_path=cell / "episodes.jsonl", progress=True)
                evolved_catch, exploiter_catch = [], []
                for r in res:
                    for a, t in zip(r.spec.agents, r.summary["agent_totals"]):
                        (exploiter_catch if a.exploiter else evolved_catch).append(t)
                summ = _episode_summary(res, dict(arm=arm, seed=seed, gen=g, condition=condition, exploiter=exploiter, best=best,
                                                  mean_evolved_catch=float(np.mean(evolved_catch)),
                                                  mean_exploiter_catch=float(np.mean(exploiter_catch)) if exploiter_catch else None))
                mark_done(cell, summ)
                print(f"E5 {arm} s{seed} {condition} {'with' if exploiter else 'no'} exploiter: welfare {summ['mean_total_catch']:.1f}, "
                      f"collapse {summ['collapse_rate']:.2f}", flush=True)
        release_adapters(paths, _scratch(cfg))


def e6_conditions(cfg: Config) -> list[tuple[str, dict]]:


    e = cfg.extra.get("e6", {})
    conds = [("reference", {})] if e.get("reference", False) else []
    conds += [(f"wording_{fr}", dict(framing=fr)) for fr in e.get("framings", ["orchard", "well", "forest"])]
    for c in e.get("capacities", [50, 200, 400]):
        c = int(c)
        conds.append((f"capacity_{c:03d}", dict(framing=cfg.env.framing, capacity=c, initial_stock=c,
                                                collapse_threshold=max(1, c * cfg.env.collapse_threshold // cfg.env.capacity))))
    return conds


def eval_e6(cfg: Config, backend, spec: LoraSpec, out: Path) -> None:
    e = cfg.extra.get("e6", {})
    n_part = int(e.get("partitions", 4))
    conds = e6_conditions(cfg)
    for name, tags, paths in _cells(cfg, spec, out, skip=lambda nm: all(cell_done(out / cn / nm) for cn, _ in conds)):
        ids = list(paths)
        for cn, over in conds:
            cell = out / cn / name
            if cell_done(cell):
                continue
            env = with_env(cfg, **over).env
            ctags = dict(tags, condition=cn, framing=env.framing, capacity=env.capacity)
            specs = _group_specs(f"e6_{cn}_{name}", ids, paths, env, n_part, tags["seed"], ctags)
            res = run_episodes(specs, backend, log_path=cell / "episodes.jsonl", progress=True)
            mark_done(cell, _episode_summary(res, ctags))
            print(f"E6 {cn} {name}: welfare {json.load(open(cell / 'summary.json'))['mean_total_catch']:.1f}", flush=True)
        release_adapters(paths, _scratch(cfg))
    for cn, over in conds:
        cell = out / cn / "base"
        if cell_done(cell):
            continue
        env = with_env(cfg, **over).env
        ctags = dict(arm="base", condition=cn, framing=env.framing, capacity=env.capacity)
        specs = [EpisodeSpec(f"e6_{cn}_base_{i}", [AgentSpec("base") for _ in range(env.n_agents)], env, seed=7100 + i, tags=ctags)
                 for i in range(n_part * (cfg.evolve.population // env.n_agents))]
        res = run_episodes(specs, backend, log_path=cell / "episodes.jsonl", progress=True)
        mark_done(cell, _episode_summary(res, ctags))
        print(f"E6 {cn} base: welfare {json.load(open(cell / 'summary.json'))['mean_total_catch']:.1f}", flush=True)
