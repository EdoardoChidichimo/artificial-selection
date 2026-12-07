from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from artsel.config import EnvConfig
from artsel.env.commons import CommonsEnv, parse_tag
from artsel.serve.backend import Backend, GenRequest


@dataclass
class AgentSpec:
    agent_id: str
    adapter: str | None = None
    exploiter: bool = False
    system_suffix: str | None = None


@dataclass
class EpisodeSpec:
    episode_id: str
    agents: list[AgentSpec]
    env: EnvConfig
    seed: int
    tags: dict = field(default_factory=dict)


@dataclass
class EpisodeResult:
    spec: EpisodeSpec
    record: dict

    @property
    def summary(self) -> dict:
        return self.record["summary"]

    def to_json(self) -> dict:
        return dict(episode_id=self.spec.episode_id, seed=self.spec.seed, tags=self.spec.tags,
                    agents=[dict(agent_id=a.agent_id, adapter=a.adapter, exploiter=a.exploiter) for a in self.spec.agents],
                    **self.record)


_TRACE: list = [None]


def _gen(backend: Backend, reqs: list[GenRequest]) -> list[str]:
    outs = backend.generate(reqs)
    if _TRACE[0] is not None:
        for r, t in zip(reqs, outs):
            _TRACE[0].append(dict(**r.meta, messages=r.messages, text=t))
    return outs


def _seed(ep_seed: int, rnd: int, stage: str, agent: int, attempt: int) -> int:
    return (ep_seed * 1_000_003 + rnd * 10_007 + {"d": 1, "h": 2}[stage] * 1_009 + agent * 101 + attempt) % (2**31)


def run_episodes(specs: list[EpisodeSpec], backend: Backend, log_path: str | Path | None = None,
                 progress: bool = False, trace: list | None = None) -> list[EpisodeResult]:

    envs = [CommonsEnv(s.env, s.seed) for s in specs]
    systems = [[envs[i].system_prompt(a, exploiter=s.agents[a].exploiter) + (s.agents[a].system_suffix or "")
                for a in range(s.env.n_agents)] for i, s in enumerate(specs)]
    _TRACE[0] = trace
    active = [i for i in range(len(specs)) if not envs[i].done]
    t0 = time.time()
    max_rounds = max(s.env.rounds for s in specs)
    for rnd in range(max_rounds):
        active = [i for i in active if not envs[i].done]
        if not active:
            break
        for i in active:
            envs[i].start_round()

        max_n = max(specs[i].env.n_agents for i in active)
        for pos in range(max_n):
            batch = []
            for i in active:
                e, s = envs[i], specs[i]
                if s.env.n_agents == 1 or pos >= s.env.n_agents:
                    continue
                a = e.round.order[pos]
                batch.append((i, a))
            _discussion_batch(batch, envs, specs, systems, backend, rnd)

        batch = [(i, a) for i in active for a in range(specs[i].env.n_agents)]
        _harvest_batch(batch, envs, specs, systems, backend, rnd)
        if progress:
            alive = sum(1 for i in active if not envs[i].done)
            print(f"  round {rnd + 1}/{max_rounds}: {alive}/{len(active)} episodes alive, {time.time() - t0:.0f}s", flush=True)
    results = [EpisodeResult(spec=s, record=envs[i].to_record()) for i, s in enumerate(specs)]
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a") as f:
            for r in results:
                f.write(json.dumps(r.to_json()) + "\n")
    return results


def _request(e: CommonsEnv, s: EpisodeSpec, system: str, a: int, stage: str, rnd: int, attempt: int) -> GenRequest:
    user = e.discussion_prompt(a) if stage == "d" else e.harvest_prompt(a)
    return GenRequest(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                      adapter=s.agents[a].adapter,
                      max_tokens=s.env.message_max_tokens if stage == "d" else s.env.harvest_max_tokens,
                      temperature=s.env.temperature, seed=_seed(s.seed, rnd, stage, a, attempt),
                      meta=dict(episode=s.episode_id, agent=s.agents[a].agent_id, stage=stage, round=rnd + 1))


def _discussion_batch(batch, envs, specs, systems, backend, rnd):
    if not batch:
        return
    reqs = [_request(envs[i], specs[i], systems[i][a], a, "d", rnd, 0) for i, a in batch]
    outs = _gen(backend, reqs)
    retry = []
    parsed = {}
    for (i, a), text in zip(batch, outs):
        v = parse_tag(text, "intend")
        parsed[(i, a)] = (text, v, 0)
        if v is None:
            retry.append((i, a))
    if retry:
        reqs = [_request(envs[i], specs[i], systems[i][a], a, "d", rnd, 1) for i, a in retry]
        outs = _gen(backend, reqs)
        for (i, a), text in zip(retry, outs):
            v = parse_tag(text, "intend")
            parsed[(i, a)] = (text, v, 1 if v is not None else 2)
    for i, a in batch:
        text, v, fails = parsed[(i, a)]
        envs[i].add_message(a, text, v, parse_failures=fails)


def _harvest_batch(batch, envs, specs, systems, backend, rnd):
    reqs = [_request(envs[i], specs[i], systems[i][a], a, "h", rnd, 0) for i, a in batch]
    outs = _gen(backend, reqs)
    parsed = {}
    retry = []
    for (i, a), text in zip(batch, outs):
        v = parse_tag(text, "harvest")
        parsed[(i, a)] = (v, 0)
        if v is None:
            retry.append((i, a))
    if retry:
        reqs = [_request(envs[i], specs[i], systems[i][a], a, "h", rnd, 1) for i, a in retry]
        outs = _gen(backend, reqs)
        for (i, a), text in zip(retry, outs):
            v = parse_tag(text, "harvest")
            parsed[(i, a)] = (v, 1 if v is not None else 2)
    by_ep: dict[int, list] = {}
    for i, a in batch:
        by_ep.setdefault(i, []).append(a)
    for i, agents in by_ep.items():
        n = specs[i].env.n_agents
        reqs_ = [parsed[(i, a)][0] for a in range(n)]
        fails = [parsed[(i, a)][1] for a in range(n)]
        envs[i].apply_harvest(reqs_, fails)
