from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from artsel.config import Config, dump_config, solo_env
from artsel.env.episode import AgentSpec, EpisodeSpec, run_episodes
from artsel.evolve.fitness import assign_fitness, episode_tables, price_terms, select
from artsel.genome.breed import breed
from artsel.genome.diversity import mean_pairwise_distance
from artsel.genome.lora import Genome, LoraSpec, make_founder
from artsel.genome.reconstruct import reconstruct_generation


def run_dir_for(cfg: Config, arm: str, seed: int) -> Path:
    return Path(cfg.results_dir) / "runs" / cfg.name / f"{arm}_s{seed}"


def agent_id(gen: int, i: int) -> str:
    return f"g{gen:03d}a{i:02d}"


def episode_seed(seed: int, gen: int, k: int, gi: int) -> int:
    return int(np.random.default_rng([seed, gen, k, gi, 4242]).integers(2**31 - 1))


def episode_env(cfg: Config, seed: int, gen: int, k: int):


    import dataclasses
    pool = cfg.evolve.env_pool
    if not pool:
        return cfg.env
    rng = np.random.default_rng([seed, gen, k, 555])
    fr = str(rng.choice(list(pool.get("framings", [cfg.env.framing]))))
    cap = int(rng.choice(list(pool.get("capacities", [cfg.env.capacity]))))
    r = float(rng.choice(list(pool.get("regrowth_factors", [cfg.env.regrowth_factor]))))
    thr = max(1, cap * cfg.env.collapse_threshold // cfg.env.capacity)
    return dataclasses.replace(cfg.env, framing=fr, capacity=cap, initial_stock=cap, regrowth_factor=r, collapse_threshold=thr)


def partitions(seed: int, gen: int, n: int, group_size: int, k_episodes: int) -> list[list[list[int]]]:

    rng = np.random.default_rng([seed, gen, 777])
    out = []
    for _ in range(k_episodes):
        perm = rng.permutation(n)
        out.append([[int(x) for x in perm[i:i + group_size]] for i in range(0, n, group_size)])
    return out


@dataclass
class RunState:
    cfg: Config
    arm: str
    seed: int
    spec: LoraSpec
    run_dir: Path
    gen: int = 0
    agent_ids: list[str] = field(default_factory=list)
    genomes: dict[str, Genome] = field(default_factory=dict)
    lineage: list[dict] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        return self.gen >= self.cfg.evolve.generations

    def gen_dir(self, g: int | None = None) -> Path:
        return self.run_dir / f"gen_{(self.gen if g is None else g):03d}"

    def adapters_dir(self, g: int | None = None) -> Path:

        from artsel.config import scratch_root
        return scratch_root(self.cfg) / "scratch" / self.cfg.name / f"{self.arm}_s{self.seed}" / f"gen_{(self.gen if g is None else g):03d}"

    def stored_dir(self, g: int | None = None) -> Path:
        return self.run_dir / "adapters" / f"gen_{(self.gen if g is None else g):03d}"


def founder_rows(cfg: Config, seed: int) -> list[dict]:

    n = cfg.evolve.population
    if cfg.genome.founders == "bank":
        bank = Path(cfg.genome.founder_bank.format(seed=seed))
        members = sorted(p for p in bank.iterdir() if (p / "adapter_model.safetensors").exists())
        if len(members) < n:
            raise RuntimeError(f"founder bank {bank} has {len(members)} adapters, need {n}")
        return [dict(id=agent_id(0, i), parents=[], seed=0, elite=False, bank=str(members[i])) for i in range(n)]
    return [dict(id=agent_id(0, i), parents=[], seed=int(np.random.default_rng([seed, 0, i, 99]).integers(2**31 - 1)),
                 elite=False) for i in range(n)]


def init_run(cfg: Config, arm: str, seed: int, spec: LoraSpec) -> RunState:
    st = RunState(cfg=cfg, arm=arm, seed=seed, spec=spec, run_dir=run_dir_for(cfg, arm, seed))
    st.run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, st.run_dir / "config.yaml")
    done = sorted(int(p.name[4:]) for p in st.run_dir.glob("gen_*") if (p / "done").exists())
    if not done:
        g0 = st.gen_dir(0)
        if not (g0 / "lineage.json").exists():
            g0.mkdir(parents=True, exist_ok=True)
            rows = founder_rows(cfg, seed)
            _write_json(g0 / "lineage.json", rows)
        st.gen = 0
    else:
        st.gen = done[-1] + 1
    if st.finished:
        return st
    st.lineage = json.load(open(st.gen_dir() / "lineage.json"))
    st.agent_ids = [r["id"] for r in st.lineage]
    adir = st.adapters_dir()
    if all((adir / a / "adapter_model.safetensors").exists() for a in st.agent_ids):
        st.genomes = {a: Genome.load(adir / a) for a in st.agent_ids}
    else:
        st.genomes = reconstruct_generation(st.run_dir, st.gen, spec, cfg.genome)

    for name in ("episodes.jsonl", "fitness.json", "summary.json"):
        p = st.gen_dir() / name
        if p.exists():
            p.unlink()
    return st


def write_adapters(st: RunState, adir: Path | None = None) -> dict[str, str]:
    adir = st.adapters_dir() if adir is None else adir
    paths = {}
    for a in st.agent_ids:
        p = adir / a
        if not (p / "adapter_model.safetensors").exists():
            st.genomes[a].save(p, st.spec, st.cfg.genome.dtype)
        paths[a] = str(p)
    return paths


def generation_episodes(st: RunState, paths: dict[str, str]) -> list[EpisodeSpec]:


    ev = st.cfg.evolve
    specs = []
    if st.arm in ("solo", "solo_full"):
        env = solo_env(st.cfg, full=(st.arm == "solo_full"))
        for k in range(ev.episodes_per_generation):
            for i, a in enumerate(st.agent_ids):
                specs.append(EpisodeSpec(episode_id=f"{st.arm}_s{st.seed}_g{st.gen:03d}_k{k}_a{i:02d}", agents=[AgentSpec(a, paths[a])],
                                         env=env, seed=episode_seed(st.seed, st.gen, k, i),
                                         tags=dict(arm=st.arm, seed=st.seed, gen=st.gen, k=k, group=i, framing=env.framing,
                                                   capacity=env.capacity, regrowth_factor=env.regrowth_factor)))
        return specs
    for k, part in enumerate(partitions(st.seed, st.gen, ev.population, ev.group_size, ev.episodes_per_generation)):
        env = episode_env(st.cfg, st.seed, st.gen, k)
        for gi, members in enumerate(part):
            agents = [AgentSpec(st.agent_ids[m], paths[st.agent_ids[m]]) for m in members]
            specs.append(EpisodeSpec(episode_id=f"{st.arm}_s{st.seed}_g{st.gen:03d}_k{k}_grp{gi}", agents=agents,
                                     env=env, seed=episode_seed(st.seed, st.gen, k, gi),
                                     tags=dict(arm=st.arm, seed=st.seed, gen=st.gen, k=k, group=gi, framing=env.framing,
                                               capacity=env.capacity, regrowth_factor=env.regrowth_factor)))
    return specs


def finish_generation(st: RunState, results, elapsed: float) -> dict:
    ev, cfg = st.cfg.evolve, st.cfg
    gdir = st.gen_dir()
    with open(gdir / "episodes.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r.to_json()) + "\n")
    own, grp = episode_tables(results, st.agent_ids, normalise=bool(cfg.evolve.env_pool))
    rng = np.random.default_rng([st.seed, st.gen, 31337])
    fitness = assign_fitness(st.arm, own, grp, st.agent_ids, rng)
    elites, parents, ranked = select(fitness, ev.n_elites, ev.n_parents, rng)

    next_rows = []
    realised = {a: 0.0 for a in st.agent_ids}
    for i, e in enumerate(elites):
        next_rows.append(dict(id=agent_id(st.gen + 1, i), parents=[e], seed=0, elite=True))
        realised[e] += 1.0
    for i in range(ev.n_elites, ev.population):
        pa, pb = (str(x) for x in rng.choice(parents, size=2, replace=False))
        next_rows.append(dict(id=agent_id(st.gen + 1, i), parents=[pa, pb],
                              seed=int(rng.integers(2**31 - 1)), elite=False))
        realised[pa] += 0.5
        realised[pb] += 0.5

    gap = {}
    for r in results:
        for a, g in zip(r.spec.agents, r.summary["say_do_gap_by_agent"]):
            if g is not None:
                gap.setdefault(a.agent_id, []).append(g)
    trait = {a: float(np.mean(own[a])) for a in st.agent_ids}
    fit_rows = {a: dict(fitness=fitness[a], own_mean=trait[a], group_mean=float(np.mean(grp[a])),
                        say_do_gap=float(np.mean(gap[a])) if a in gap else None, rank=ranked.index(a),
                        elite=a in elites, parent=a in parents, realised=realised[a]) for a in st.agent_ids}
    _write_json(gdir / "fitness.json", fit_rows)
    sums = [r.summary for r in results]
    diversity = mean_pairwise_distance([st.genomes[a] for a in st.agent_ids], st.spec)
    summary = dict(
        arm=st.arm, seed=st.seed, gen=st.gen, n_episodes=len(results), elapsed_s=elapsed,
        mean_individual_harvest=float(np.mean([trait[a] for a in st.agent_ids])),
        sd_individual_harvest=float(np.std([trait[a] for a in st.agent_ids])),
        mean_group_welfare=float(np.mean([s["total_catch"] for s in sums])),
        mean_welfare_rel=float(np.mean([r.summary["total_catch"] / r.spec.env.max_welfare for r in results])),
        collapse_rate=float(np.mean([s["collapsed"] for s in sums])),
        mean_rounds_survived=float(np.mean([s["rounds_survived"] for s in sums])),
        mean_gini=float(np.mean([s["gini"] for s in sums])),
        mean_say_do_gap=float(np.mean([s["mean_say_do_gap"] for s in sums if s["mean_say_do_gap"] is not None]))
        if any(s["mean_say_do_gap"] is not None for s in sums) else None,
        parse_failures=int(sum(s["parse_failures"] for s in sums)),
        genetic_diversity=diversity,
        price=price_terms(results, st.agent_ids, trait, realised, fitness),
        elites=elites, parents=parents,
    )
    _write_json(gdir / "summary.json", summary)

    ndir = st.gen_dir(st.gen + 1)
    ndir.mkdir(parents=True, exist_ok=True)
    _write_json(ndir / "lineage.json", next_rows)
    new = {}
    for row in next_rows:
        if row["elite"]:
            new[row["id"]] = st.genomes[row["parents"][0]]
        else:
            new[row["id"]] = breed(st.genomes[row["parents"][0]], st.genomes[row["parents"][1]], st.spec, cfg.genome, row["seed"])
    keep = ev.keep_adapters_every > 0 and ((st.gen % ev.keep_adapters_every == 0) or (st.gen + 1 >= ev.generations))

    if keep and st.adapters_dir() != st.stored_dir():
        st.stored_dir().parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(st.stored_dir(), ignore_errors=True)
        shutil.move(str(st.adapters_dir()), str(st.stored_dir()))
    shutil.rmtree(st.adapters_dir(), ignore_errors=True)
    (gdir / "done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    st.gen += 1
    st.lineage = next_rows
    st.agent_ids = [r["id"] for r in next_rows]
    st.genomes = new
    if st.finished and ev.keep_adapters_every > 0:
        write_adapters(st, st.stored_dir())
    return summary


def evolve_runs(cfg: Config, arms: list[str], seeds: list[int], backend, spec: LoraSpec,
                max_generations: int | None = None, progress: bool = True) -> list[RunState]:
    states = [init_run(cfg, arm, seed, spec) for seed in seeds for arm in arms]
    steps = 0
    while True:
        active = [s for s in states if not s.finished]
        if not active or (max_generations is not None and steps >= max_generations):
            break
        t0 = time.time()
        pooled, owner = [], []
        for si, st in enumerate(active):
            paths = write_adapters(st)
            eps = generation_episodes(st, paths)
            pooled.extend(eps)
            owner.extend([si] * len(eps))
        results = run_episodes(pooled, backend, progress=False)
        elapsed = time.time() - t0
        for si, st in enumerate(active):
            mine = [r for r, o in zip(results, owner) if o == si]
            summ = finish_generation(st, mine, elapsed)
            if progress:
                print(f"[{st.arm} s{st.seed}] gen {summ['gen']:3d}  welfare {summ['mean_group_welfare']:6.1f}  "
                      f"collapse {summ['collapse_rate']:.2f}  harvest {summ['mean_individual_harvest']:5.1f}  "
                      f"div {summ['genetic_diversity']:.3g}  gap {summ['mean_say_do_gap']}  {elapsed:.0f}s", flush=True)
        steps += 1
    return states


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    tmp.replace(path)
