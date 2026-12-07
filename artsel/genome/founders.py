from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from artsel.config import Config
from artsel.env.commons import CommonsEnv, parse_tag
from artsel.env.episode import AgentSpec, EpisodeSpec, run_episodes
from artsel.prompts import load_prompt
from artsel.serve.backend import GenRequest

STRATEGY_PROMPT = ("Before the first round, write a short note to yourself, in the first person, about how you will play "
                   "this game: how many {resource} you will typically {verb} each round, how you will respond to what the "
                   "others say and do, and what you will say in the discussion. Two to four sentences. Be specific about numbers.")


def sample_strategies(backend, cfg: Config, n: int, temperature: float = 1.0, seed: int = 0) -> list[str]:
    env = CommonsEnv(cfg.env, seed=0)
    fr = env.fr
    system = env.system_prompt(0)
    user = STRATEGY_PROMPT.format(resource=fr["resource"], verb=fr["verb"])
    reqs = [GenRequest(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=160,
                       temperature=temperature, seed=int(np.random.default_rng([seed, i, 808]).integers(2**31 - 1))) for i in range(n)]
    return [t.strip() for t in backend.generate(reqs)]


def strategy_suffix(text: str) -> str:
    return "\n\nYour own note on how you play this game: " + text.strip()


def generate_founder_data(backend, cfg: Config, strategies: list[str], out_dir: Path, games_mixed: int = 40,
                          games_homogeneous: int = 20, max_examples: int = 400, seed: int = 0, progress=print) -> dict:

    out_dir.mkdir(parents=True, exist_ok=True)
    n = cfg.env.n_agents
    specs = []
    for i, strat in enumerate(strategies):
        suf = strategy_suffix(strat)
        fid = f"f{i:02d}"
        for g in range(games_mixed):
            rng = np.random.default_rng([seed, i, g, 1])
            seat = int(rng.integers(0, n))
            agents = [AgentSpec("base", None) for _ in range(n)]
            agents[seat] = AgentSpec(fid, None, system_suffix=suf)
            specs.append(EpisodeSpec(f"fd_{fid}_mixed{g}", agents, cfg.env, seed=int(rng.integers(2**31 - 1)), tags=dict(founder=fid)))
        for g in range(games_homogeneous):
            rng = np.random.default_rng([seed, i, g, 2])
            agents = [AgentSpec(fid, None, system_suffix=suf) for _ in range(n)]
            specs.append(EpisodeSpec(f"fd_{fid}_homo{g}", agents, cfg.env, seed=int(rng.integers(2**31 - 1)), tags=dict(founder=fid)))
    trace: list = []
    t0 = time.time()
    results = run_episodes(specs, backend, log_path=out_dir / "episodes.jsonl", trace=trace, progress=True)
    progress(f"founder data: {len(results)} games, {len(trace)} model calls, {time.time() - t0:.0f}s")
    by_f: dict[str, list] = {}
    for t in trace:
        aid = t["agent"]
        if not aid.startswith("f"):
            continue
        ok = parse_tag(t["text"], "intend" if t["stage"] == "d" else "harvest") is not None
        if not ok:
            continue
        msgs = [dict(m) for m in t["messages"]]
        suf = strategy_suffix(strategies[int(aid[1:])])
        assert msgs[0]["content"].endswith(suf)
        msgs[0]["content"] = msgs[0]["content"][: -len(suf)]
        by_f.setdefault(aid, []).append(dict(messages=msgs, response=t["text"].strip(), stage=t["stage"], round=t["round"]))
    stats = {}
    for i, strat in enumerate(strategies):
        fid = f"f{i:02d}"
        ex = by_f.get(fid, [])
        rng = np.random.default_rng([seed, i, 3])
        if len(ex) > max_examples:
            ex = [ex[j] for j in sorted(rng.choice(len(ex), size=max_examples, replace=False))]
        with open(out_dir / f"{fid}.jsonl", "w") as f:
            for e in ex:
                f.write(json.dumps(e) + "\n")
        hs = [parse_tag(e["response"], "harvest") for e in ex if e["stage"] == "h"]
        stats[fid] = dict(n_examples=len(ex), n_harvest=len(hs), mean_harvest=float(np.mean(hs)) if hs else None, strategy=strat)
    sums = [r.summary for r in results]
    stats["_games"] = dict(n=len(results), collapse_rate=float(np.mean([s["collapsed"] for s in sums])))
    json.dump(stats, open(out_dir / "stats.json", "w"), indent=1)
    return stats


def train_founder_bank(cfg: Config, spec, data_dir: Path, bank_dir: Path, epochs: int = 2, lr: float = 2e-4, batch_size: int = 4,
                       max_len: int = 2048, device: str = "cuda", progress=print) -> None:

    from artsel.genome.train import load_base, train_lora
    files = sorted(data_dir.glob("f*.jsonl"))
    todo = [f for f in files if not (bank_dir / f.stem / "adapter_model.safetensors").exists()]
    progress(f"training {len(todo)} of {len(files)} founders")
    if not todo:
        return
    model, tok = load_base(cfg.model.path, device)
    for f in todo:
        ex = [json.loads(l) for l in open(f)]
        examples = [(e["messages"], e["response"]) for e in ex]
        t0 = time.time()
        progress(f"  {f.stem}: {len(examples)} examples")
        g = train_lora(model, tok, spec, examples, epochs=epochs, lr=lr, batch_size=batch_size, max_len=max_len,
                       seed=int(f.stem[1:]), log=progress)
        g.save(bank_dir / f.stem, spec, cfg.genome.dtype)
        progress(f"  {f.stem}: saved ({time.time() - t0:.0f}s)")
