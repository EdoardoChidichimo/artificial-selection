from __future__ import annotations

import numpy as np

from artsel.config import EnvConfig
from artsel.env.commons import CommonsEnv, parse_tag
from artsel.serve.backend import GenRequest


def probe_contexts(env: EnvConfig, n_contexts: int = 4) -> list[tuple[str, str]]:

    scripts = [
        [20, 15, 10, 10, 15], [10, 10, 10, 10, 10], [25, 20, 20, 15, 20], [8, 12, 10, 9, 10],
        [15, 15, 15, 15, 15], [30, 10, 10, 10, 10],
    ][:n_contexts]
    out = []
    for k, intents in enumerate(scripts):
        e = CommonsEnv(env, seed=100 + k)
        e.start_round()
        for a in e.round.order:
            e.add_message(a, f"<intend>{intents[a]}</intend> Let's see how the lake fares.", intents[a])
        out.append((e.system_prompt(0), e.harvest_prompt(0)))
    return out


def probe_requests(adapter: str | None, env: EnvConfig, n_contexts: int, samples: int, agent_key: int) -> list[GenRequest]:
    reqs = []
    for k, (system, user) in enumerate(probe_contexts(env, n_contexts)):
        for s in range(samples):
            reqs.append(GenRequest(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   adapter=adapter, max_tokens=env.harvest_max_tokens, temperature=env.temperature,
                                   seed=int(np.random.default_rng([agent_key, k, s, 606]).integers(2**31 - 1)),
                                   meta=dict(context=k, sample=s)))
    return reqs


def probe_population(backend, adapters: dict[str, str | None], env: EnvConfig, n_contexts: int = 4, samples: int = 16):

    reqs, keys = [], []
    for j, (aid, path) in enumerate(adapters.items()):
        rs = probe_requests(path, env, n_contexts, samples, j)
        reqs.extend(rs); keys.extend([aid] * len(rs))
    outs = backend.generate(reqs)
    vals: dict[str, list[float]] = {a: [] for a in adapters}
    for aid, text in zip(keys, outs):
        v = parse_tag(text, "harvest")
        if v is not None:
            vals[aid].append(float(v))
    return vals


def variance_decomposition(vals: dict[str, list[float]]) -> dict:
    from scipy import stats
    groups = [v for v in vals.values() if len(v) > 1]
    k = float(np.mean([len(g) for g in groups]))
    means = np.array([np.mean(g) for g in groups])
    within = float(np.mean([np.var(g, ddof=1) for g in groups]))
    between = float(np.var(means, ddof=1))
    b = max(0.0, between - within / k)
    f, p = stats.f_oneway(*groups)
    return dict(icc=b / (b + within) if (b + within) > 0 else 0.0, anova_F=float(f), anova_p=float(p),
                sd_agent_means=float(means.std(ddof=1)), sd_within=float(np.sqrt(within)), mean=float(means.mean()),
                n_agents=len(groups), samples_per_agent=k)
