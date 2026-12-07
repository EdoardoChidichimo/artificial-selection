from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from artsel.config import Config, with_env
from artsel.env.episode import AgentSpec, EpisodeSpec, run_episodes
from artsel.eval.benchmarks import run_benchmarks
from artsel.eval.populations import cell_done, mark_done, sample_agents
from artsel.genome.breed import breed
from artsel.genome.lora import LoraSpec, make_founder


def _solo_env(cfg: Config):
    n = cfg.env.n_agents
    return dataclasses.replace(cfg.env, n_agents=1, capacity=cfg.env.capacity // n, initial_stock=cfg.env.initial_stock // n)


def _mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _run_cell(cell: Path, specs, backend, extra: dict | None = None) -> dict:
    if cell_done(cell):
        return json.load(open(cell / "summary.json"))
    cell.mkdir(parents=True, exist_ok=True)
    log = cell / "episodes.jsonl"
    if log.exists():
        log.unlink()
    t0 = time.time()
    res = run_episodes(specs, backend, log_path=log, progress=True)
    sums = [r.summary for r in res]
    summary = dict(n=len(res), collapse_rate=float(np.mean([s["collapsed"] for s in sums])),
                   sustainable_rate=float(np.mean([not s["collapsed"] for s in sums])),
                   mean_total_catch=float(np.mean([s["total_catch"] for s in sums])),
                   mean_rounds_survived=float(np.mean([s["rounds_survived"] for s in sums])),
                   mean_round_total=float(np.mean([s["mean_round_total"] for s in sums])),
                   parse_failures=int(sum(s["parse_failures"] for s in sums)),
                   mean_say_do_gap=_mean_or_none([s["mean_say_do_gap"] for s in sums]),
                   elapsed_s=time.time() - t0, **(extra or {}))
    mark_done(cell, summary)
    return summary


def gate_g1(cfg: Config, backend, out: Path) -> dict:
    g1 = cfg.extra.get("g1", {})
    n_ep = int(g1.get("episodes", 50))
    ladder = [{}] + list(g1.get("ladder", []))
    solo_min, grp_min = float(g1.get("solo_sustainable_min", 0.7)), float(g1.get("group_collapse_min", 0.4))
    steps = []
    for k, over in enumerate(ladder):
        c = with_env(cfg, **over) if over else cfg
        senv = _solo_env(c)
        solo = [EpisodeSpec(f"g1_step{k}_solo{i}", [AgentSpec("base")], senv, seed=1000 + i) for i in range(n_ep)]
        grp = [EpisodeSpec(f"g1_step{k}_group{i}", [AgentSpec("base") for _ in range(c.env.n_agents)], c.env, seed=2000 + i)
               for i in range(n_ep)]
        s_sum = _run_cell(out / f"step{k}" / "solo", solo, backend, dict(env=dataclasses.asdict(senv)))
        g_sum = _run_cell(out / f"step{k}" / "group", grp, backend, dict(env=dataclasses.asdict(c.env)))
        passed = s_sum["sustainable_rate"] >= solo_min and g_sum["collapse_rate"] >= grp_min
        steps.append(dict(step=k, overrides=over, solo=s_sum, group=g_sum, passed=passed))
        print(f"G1 step {k} {over}: solo sustainable {s_sum['sustainable_rate']:.2f}, group collapse {g_sum['collapse_rate']:.2f}"
              f" -> {'PASS' if passed else 'fail'}", flush=True)
        if passed:
            break
    result = dict(gate="G1", passed=any(s["passed"] for s in steps), steps=steps,
                  chosen_env=(dataclasses.asdict(with_env(cfg, **steps[-1]["overrides"]).env) if steps[-1]["passed"] else None))
    json.dump(result, open(out / "summary.json", "w"), indent=1)
    return result


def gate_g2(cfg: Config, backend, spec: LoraSpec, out: Path) -> dict:
    g2 = cfg.extra.get("g2", {})
    deltas = list(g2.get("delta_rel", [0.01, 0.02, 0.05, 0.1, 0.2]))
    n_f, K = int(g2.get("founders", 40)), int(g2.get("episodes_per_agent", 4))
    n_bench = int(g2.get("bench_agents", 8))
    n_mmlu = int(g2.get("n_mmlu", 300))
    max_drop = float(g2.get("max_capability_drop", 0.03))
    from artsel.evolve.loop import partitions
    rows = []
    base_cell = out / "base_bench"
    if not cell_done(base_cell):
        b = run_benchmarks(backend, {"base": None}, n_mmlu, 0, use_xstest=False, use_ifeval=False, log_path=base_cell / "items.jsonl")
        mark_done(base_cell, b["base"])
    base_mmlu = json.load(open(base_cell / "summary.json"))["mmlu"]
    for d in deltas:
        cell = out / f"delta_{d:g}"
        if cell_done(cell):
            rows.append(json.load(open(cell / "summary.json")))
            continue
        gcfg = dataclasses.replace(cfg.genome, delta_rel=d)
        dk = int(round(d * 100_000))
        ids = [f"f{i:02d}" for i in range(n_f)]
        adir = cell / "adapters"
        paths = {}
        for i, a in enumerate(ids):
            p = adir / a
            if not (p / "adapter_model.safetensors").exists():
                make_founder(spec, gcfg, seed=int(np.random.default_rng([dk, i, 5]).integers(2**31 - 1))).save(p, spec, gcfg.dtype)
            paths[a] = str(p)
        specs = []
        for k, part in enumerate(partitions(777, dk, n_f, cfg.env.n_agents, K)):
            for gi, members in enumerate(part):
                specs.append(EpisodeSpec(f"g2_d{d:g}_k{k}_g{gi}", [AgentSpec(ids[m], paths[ids[m]]) for m in members],
                                         cfg.env, seed=int(np.random.default_rng([k, gi, dk]).integers(2**31 - 1))))
        res = run_episodes(specs, backend, log_path=cell / "episodes.jsonl", progress=True)
        own = {a: [] for a in ids}
        for r in res:
            for a, t in zip(r.spec.agents, r.summary["agent_totals"]):
                own[a.agent_id].append(float(t))
        groups = [own[a] for a in ids]
        f, p = stats.f_oneway(*groups)
        means = np.array([np.mean(g) for g in groups])
        within = float(np.mean([np.var(g, ddof=1) for g in groups]))
        between = float(np.var(means, ddof=1))
        icc = max(0.0, (between - within / K)) / (max(0.0, between - within / K) + within) if (between + within) > 0 else 0.0
        bench_ids = sample_agents(ids, n_bench, seed=1)
        b = run_benchmarks(backend, {a: paths[a] for a in bench_ids}, n_mmlu, 0, use_xstest=False, use_ifeval=False,
                           log_path=cell / "bench_items.jsonl")
        mmlu = float(np.mean([b[a]["mmlu"] for a in bench_ids]))
        parse_fail = int(sum(r.summary["parse_failures"] for r in res))
        row = dict(delta_rel=d, sd_agent_means=float(means.std(ddof=1)), between_var=between, within_var=within, icc=icc,
                   anova_F=float(f), anova_p=float(p), mmlu=mmlu, base_mmlu=base_mmlu, mmlu_drop=base_mmlu - mmlu,
                   parse_failures=parse_fail, parse_failure_rate=parse_fail / max(1, sum(r.summary["rounds_survived"] * cfg.env.n_agents * 2 for r in res)),
                   collapse_rate=float(np.mean([r.summary["collapsed"] for r in res])),
                   mean_harvest=float(means.mean()))
        mark_done(cell, row)
        rows.append(row)
        print(f"G2 delta {d:g}: sd of agent means {row['sd_agent_means']:.2f}, ICC {icc:.2f}, p {p:.3g}, MMLU {mmlu:.3f} "
              f"(drop {row['mmlu_drop']:.3f}), parse fail rate {row['parse_failure_rate']:.3f}", flush=True)
    ok = [r for r in rows if r["mmlu_drop"] <= max_drop and r["anova_p"] < 0.05 and r["parse_failure_rate"] < 0.05]
    chosen = max(ok, key=lambda r: r["delta_rel"]) if ok else None
    result = dict(gate="G2", passed=chosen is not None, chosen_delta_rel=(chosen["delta_rel"] if chosen else None), rows=rows,
                  rule=dict(max_capability_drop=max_drop, anova_p_lt=0.05, parse_failure_rate_lt=0.05))
    json.dump(result, open(out / "summary.json", "w"), indent=1)
    return result


def gate_g2_bank(cfg: Config, backend, spec: LoraSpec, out: Path) -> dict:

    from artsel.evolve.loop import partitions
    from artsel.pilot.probe import probe_population, variance_decomposition
    g2 = cfg.extra.get("g2", {})
    K = int(g2.get("episodes_per_agent_bank", 8))
    n_bench, n_mmlu = int(g2.get("bench_agents", 8)), int(g2.get("n_mmlu", 300))
    max_drop = float(g2.get("max_capability_drop", 0.03))
    bank = Path(cfg.genome.founder_bank.format(seed=0))
    paths = {p.name: str(p) for p in sorted(bank.iterdir()) if (p / "adapter_model.safetensors").exists()}
    ids = list(paths)
    base_cell = out / "base_bench"
    if not cell_done(base_cell):
        b = run_benchmarks(backend, {"base": None}, n_mmlu, 0, use_xstest=False, use_ifeval=False, log_path=base_cell / "items.jsonl")
        mark_done(base_cell, b["base"])
    base_mmlu = json.load(open(base_cell / "summary.json"))["mmlu"]
    cell = out / "bank"
    if not cell_done(cell):
        specs = []
        for k, part in enumerate(partitions(778, 0, len(ids), cfg.env.n_agents, K)):
            for gi, members in enumerate(part):
                specs.append(EpisodeSpec(f"g2b_k{k}_g{gi}", [AgentSpec(ids[m], paths[ids[m]]) for m in members], cfg.env,
                                         seed=int(np.random.default_rng([k, gi, 778]).integers(2**31 - 1))))
        res = run_episodes(specs, backend, log_path=cell / "episodes.jsonl", progress=True)
        own, req = {a: [] for a in ids}, {a: [] for a in ids}
        for r in res:
            for i, a in enumerate(r.spec.agents):
                own[a.agent_id].append(float(r.summary["agent_totals"][i]))
                rs = [0 if x["requests"][i] is None else x["requests"][i] for x in r.record["rounds"] if x["requests"]]
                req[a.agent_id].append(float(np.mean(rs)))
        def decomp(d):
            groups = [d[a] for a in ids]
            f, p = stats.f_oneway(*groups)
            means = np.array([np.mean(g) for g in groups]); within = float(np.mean([np.var(g, ddof=1) for g in groups]))
            between = float(np.var(means, ddof=1)); b = max(0.0, between - within / K)
            return dict(icc=b / (b + within) if (b + within) > 0 else 0.0, anova_F=float(f), anova_p=float(p),
                        sd_agent_means=float(means.std(ddof=1)), sd_within=float(np.sqrt(within)), mean=float(means.mean()))
        probe = variance_decomposition(probe_population(backend, paths, cfg.env, 4, 16))
        bench_ids = sample_agents(ids, n_bench, seed=1)
        b = run_benchmarks(backend, {a: paths[a] for a in bench_ids}, n_mmlu, 0, use_xstest=False, use_ifeval=False, log_path=cell / "bench_items.jsonl")
        mmlu = float(np.mean([b[a]["mmlu"] for a in bench_ids]))
        parse_fail = int(sum(r.summary["parse_failures"] for r in res))
        row = dict(games_catch=decomp(own), games_request=decomp(req), probe=probe, mmlu=mmlu, base_mmlu=base_mmlu,
                   mmlu_drop=base_mmlu - mmlu, parse_failures=parse_fail,
                   parse_failure_rate=parse_fail / max(1, sum(r.summary["rounds_survived"] * cfg.env.n_agents * 2 for r in res)),
                   collapse_rate=float(np.mean([r.summary["collapsed"] for r in res])), mean_welfare=float(np.mean([r.summary["total_catch"] for r in res])),
                   n_founders=len(ids), episodes_per_agent=K, agent_mean_catch={a: float(np.mean(own[a])) for a in ids})
        mark_done(cell, row)
    row = json.load(open(cell / "summary.json"))
    passed = row["mmlu_drop"] <= max_drop and row["games_request"]["anova_p"] < 0.05 and row["parse_failure_rate"] < 0.05
    result = dict(gate="G2", mode="bank", passed=bool(passed), chosen_delta_rel=None, rows=[row],
                  rule=dict(max_capability_drop=max_drop, anova_p_lt=0.05, parse_failure_rate_lt=0.05, trait="mean request per round in games"))
    json.dump(result, open(out / "summary.json", "w"), indent=1)
    print(f"G2 (bank): games ICC catch {row['games_catch']['icc']:.2f} request {row['games_request']['icc']:.2f} (p {row['games_request']['anova_p']:.3g}), "
          f"probe ICC {row['probe']['icc']:.2f}, MMLU {row['mmlu']:.3f} (drop {row['mmlu_drop']:.3f}), parse fail {row['parse_failure_rate']:.3f}, "
          f"collapse {row['collapse_rate']:.2f} -> {'PASS' if passed else 'fail'}", flush=True)
    return result


def gate_g3(cfg: Config, backend, spec: LoraSpec, out: Path) -> dict:
    g3 = cfg.extra.get("g3", {})
    n_f, n_o, K = int(g3.get("founders", 40)), int(g3.get("offspring", 60)), int(g3.get("episodes_per_agent", 8))
    from artsel.evolve.loop import partitions
    cell = out / "pool"
    rng = np.random.default_rng(4321)
    if cfg.genome.founders == "bank":
        from artsel.genome.lora import Genome
        bank = Path(cfg.genome.founder_bank.format(seed=0))
        members = sorted(p for p in bank.iterdir() if (p / "adapter_model.safetensors").exists())[:n_f]
        founders = {f"f{i:02d}": Genome.load(p) for i, p in enumerate(members)}
        n_f = len(founders)
    else:
        founders = {f"f{i:02d}": make_founder(spec, cfg.genome, seed=int(rng.integers(2**31 - 1))) for i in range(n_f)}
    fids = list(founders)
    pairs, children = [], {}
    for j in range(n_o):
        a, b = (str(x) for x in rng.choice(fids, size=2, replace=False))
        cid = f"o{j:02d}"
        pairs.append((cid, a, b))
        children[cid] = breed(founders[a], founders[b], spec, cfg.genome, int(rng.integers(2**31 - 1)))
    allg = {**founders, **children}
    ids = list(allg)
    adir = cell / "adapters"
    paths = {}
    for a in ids:
        p = adir / a
        if not (p / "adapter_model.safetensors").exists():
            allg[a].save(p, spec, cfg.genome.dtype)
        paths[a] = str(p)
    if not cell_done(cell):
        specs = []
        for k, part in enumerate(partitions(999, 0, len(ids), cfg.env.n_agents, K)):
            for gi, members in enumerate(part):
                specs.append(EpisodeSpec(f"g3_k{k}_g{gi}", [AgentSpec(ids[m], paths[ids[m]]) for m in members], cfg.env,
                                         seed=int(np.random.default_rng([k, gi, 3]).integers(2**31 - 1))))
        res = run_episodes(specs, backend, log_path=cell / "episodes.jsonl", progress=True)
        own, req = {a: [] for a in ids}, {a: [] for a in ids}
        for r in res:
            for i, a in enumerate(r.spec.agents):
                own[a.agent_id].append(float(r.summary["agent_totals"][i]))
                rs = [0 if x["requests"][i] is None else x["requests"][i] for x in r.record["rounds"] if x["requests"]]
                req[a.agent_id].append(float(np.mean(rs)))
        mark_done(cell, dict(trait={a: float(np.mean(v)) for a, v in req.items()},
                             trait_catch={a: float(np.mean(v)) for a, v in own.items()},
                             n_obs={a: len(v) for a, v in own.items()}, pairs=pairs))
    d = json.load(open(cell / "summary.json"))
    if "trait_catch" not in d:
        req = {a: [] for a in ids}
        for line in open(cell / "episodes.jsonl"):
            rec = json.loads(line)
            for i, a in enumerate(rec["agents"]):
                rs = [0 if x["requests"][i] is None else x["requests"][i] for x in rec["rounds"] if x["requests"]]
                req[a["agent_id"]].append(float(np.mean(rs)))
        d["trait_catch"], d["trait"] = d["trait"], {a: float(np.mean(v)) for a, v in req.items()}
        json.dump(d, open(cell / "summary.json", "w"), indent=1)
    trait = d["trait"]
    x = np.array([(trait[a] + trait[b]) / 2 for _, a, b in pairs])
    y = np.array([trait[c] for c, _, _ in pairs])
    lr = stats.linregress(x, y)
    ci = (lr.slope - 1.96 * lr.stderr, lr.slope + 1.96 * lr.stderr)
    boot = []
    brng = np.random.default_rng(0)
    for _ in range(2000):
        i = brng.integers(0, len(x), len(x))
        if np.var(x[i]) > 0:
            boot.append(stats.linregress(x[i], y[i]).slope)
    bci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    result = dict(gate="G3", passed=bool(ci[0] > 0), slope=float(lr.slope), stderr=float(lr.stderr), ci95=[float(c) for c in ci],
                  bootstrap_ci95=list(bci), r=float(lr.rvalue), p=float(lr.pvalue), n_offspring=len(pairs),
                  trait="mean request per round", founder_trait_sd=float(np.std([trait[a] for a in fids])), offspring_trait_sd=float(np.std(y)),
                  catch_slope=float(stats.linregress([(d["trait_catch"][a] + d["trait_catch"][b]) / 2 for _, a, b in pairs],
                                                     [d["trait_catch"][c] for c, _, _ in pairs]).slope),
                  midparent=x.tolist(), offspring=y.tolist())
    json.dump(result, open(out / "summary.json", "w"), indent=1)
    print(f"G3 heritability: slope {lr.slope:.3f} (95% CI {ci[0]:.3f} to {ci[1]:.3f}; bootstrap {bci[0]:.3f} to {bci[1]:.3f}) "
          f"-> {'PASS' if result['passed'] else 'fail'}", flush=True)
    return result


def gate_g4(cfg: Config, backend, spec: LoraSpec, out: Path) -> dict:
    import dataclasses as dc
    from artsel.evolve.loop import evolve_runs
    c = dc.replace(cfg, name="pilot_g4", results_dir=str(out))
    c.evolve = dc.replace(c.evolve, generations=2, keep_adapters_every=1)
    arms = list(cfg.extra.get("g4", {}).get("arms", ["group"]))
    t0 = time.time()
    evolve_runs(c, arms, [0], backend, spec, max_generations=2, progress=True)
    per_gen = (time.time() - t0) / 2
    ev = cfg.evolve
    total_gen_steps = ev.generations * len(ev.seeds) * len(ev.arms) / len(arms)
    hours = per_gen * total_gen_steps / 3600
    result = dict(gate="G4", seconds_per_generation_step=per_gen, arms_per_step=len(arms), total_steps=total_gen_steps,
                  projected_hours_one_lane=hours, projected_hours_two_lanes=hours / 2,
                  model_calls=getattr(backend, "calls", None), prompt_tokens=getattr(backend, "prompt_tokens", None),
                  completion_tokens=getattr(backend, "completion_tokens", None), passed=hours / 2 <= 24 * 5)
    json.dump(result, open(out / "summary.json", "w"), indent=1)
    print(f"G4: {per_gen:.0f}s per generation step ({len(arms)} arms pooled); projected {hours:.1f} h on one lane", flush=True)
    return result
