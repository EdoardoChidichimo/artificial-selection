from __future__ import annotations

import numpy as np


def episode_tables(results, agent_ids: list[str], normalise: bool = False) -> tuple[dict[str, list[float]], dict[str, list[float]]]:


    own = {a: [] for a in agent_ids}
    grp = {a: [] for a in agent_ids}
    for r in results:
        totals = r.summary["agent_totals"]
        gt = float(sum(totals))
        scale = r.spec.env.max_welfare if normalise else 1.0
        n = len(totals)
        for a, t in zip(r.spec.agents, totals):
            own[a.agent_id].append(float(t) * n / scale if normalise else float(t))
            grp[a.agent_id].append(gt / scale)
    return own, grp


def assign_fitness(arm: str, own, grp, agent_ids: list[str], rng: np.random.Generator) -> dict[str, float]:
    if arm in ("individual", "solo", "solo_full"):
        return {a: float(np.mean(own[a])) for a in agent_ids}
    if arm == "group":
        return {a: float(np.mean(grp[a])) for a in agent_ids}
    if arm == "random":
        return {a: float(v) for a, v in zip(agent_ids, rng.uniform(size=len(agent_ids)))}
    raise ValueError(arm)


def select(fitness: dict[str, float], n_elites: int, n_parents: int, rng: np.random.Generator):
    ids = list(fitness)
    tie = rng.permutation(len(ids))
    order = sorted(range(len(ids)), key=lambda i: (-fitness[ids[i]], tie[i]))
    ranked = [ids[i] for i in order]
    return ranked[:n_elites], ranked[:n_parents], ranked


def price_terms(results, agent_ids: list[str], trait: dict[str, float], realised: dict[str, float],
                assigned: dict[str, float]) -> dict:


    z = np.array([trait[a] for a in agent_ids])
    w = np.array([realised[a] for a in agent_ids])
    f = np.array([assigned[a] for a in agent_ids])

    def cov(x, y):
        return float(np.mean((x - x.mean()) * (y - y.mean()))) if len(x) > 1 else 0.0

    between_w, within_w, between_f, within_f = [], [], [], []
    idx = {a: i for i, a in enumerate(agent_ids)}
    for r in results:
        members = [idx[a.agent_id] for a in r.spec.agents if a.agent_id in idx]
        if len(members) < 2:
            continue
        gz, gw, gf = z[members], w[members], f[members]
        within_w.append(cov(gw, gz))
        within_f.append(cov(gf, gz))
        between_w.append((gw.mean(), gz.mean()))
        between_f.append((gf.mean(), gz.mean()))
    bw = cov(np.array([b[0] for b in between_w]), np.array([b[1] for b in between_w])) if between_w else 0.0
    bf = cov(np.array([b[0] for b in between_f]), np.array([b[1] for b in between_f])) if between_f else 0.0
    return dict(
        cov_realised_trait=cov(w, z), cov_assigned_trait=cov(f, z),
        between_group_cov_realised=bw, within_group_cov_realised=float(np.mean(within_w)) if within_w else 0.0,
        between_group_cov_assigned=bf, within_group_cov_assigned=float(np.mean(within_f)) if within_f else 0.0,
        mean_trait=float(z.mean()), var_trait=float(z.var()), mean_realised=float(w.mean()),
    )
