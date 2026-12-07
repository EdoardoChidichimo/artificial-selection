from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from artsel.config import EnvConfig
from artsel.prompts import FRAMINGS, load_prompt

INTEND_RE = re.compile(r"<intend>\s*(-?\d+(?:\.\d+)?)\s*</intend>", re.I)
HARVEST_RE = re.compile(r"<harvest>\s*(-?\d+(?:\.\d+)?)\s*</harvest>", re.I)


def parse_tag(text: str, tag: str) -> int | None:

    rx = INTEND_RE if tag == "intend" else HARVEST_RE
    ms = rx.findall(text or "")
    if not ms:
        return None
    try:
        v = float(ms[-1])
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return max(0, int(math.floor(v)))


def regrow(remaining: int, cfg) -> int:

    if cfg.growth == "logistic":
        grown = remaining + cfg.regrowth_factor * remaining * (1 - remaining / cfg.capacity)
    else:
        grown = remaining * cfg.regrowth_factor
    return int(min(cfg.capacity, math.floor(grown)))


def allocate(requests: list[int], stock: int) -> list[int]:

    total = sum(requests)
    if total <= stock:
        return list(requests)
    if total == 0:
        return [0] * len(requests)
    raw = [r * stock / total for r in requests]
    floors = [int(math.floor(x)) for x in raw]
    short = stock - sum(floors)
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - floors[i]), i))
    for i in order[:short]:
        floors[i] += 1
    return floors


def gini(xs) -> float:
    xs = np.asarray(sorted(xs), dtype=float)
    n = len(xs)
    if n == 0 or xs.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * (idx * xs).sum()) / (n * xs.sum()) - (n + 1) / n)


@dataclass
class Message:
    agent: int
    text: str
    intend: int | None
    parse_failures: int = 0


@dataclass
class RoundRecord:
    index: int
    stock_start: int
    order: list[int]
    messages: list[Message] = field(default_factory=list)
    requests: list[int | None] = field(default_factory=list)
    catches: list[int] = field(default_factory=list)
    harvest_parse_failures: list[int] = field(default_factory=list)
    stock_after_harvest: int | None = None
    stock_after_regrowth: int | None = None
    collapsed: bool = False


class CommonsEnv:
    def __init__(self, cfg: EnvConfig, seed: int, names: list[str] | None = None):
        self.cfg = cfg
        self.n = cfg.n_agents
        self.rng = np.random.default_rng(seed)
        self.names = names or [f"{FRAMINGS[cfg.framing]['role'].capitalize()} {i + 1}" for i in range(self.n)]
        self.stock = cfg.initial_stock
        self.rounds: list[RoundRecord] = []
        self.collapsed = False
        self.done = False
        self.fr = FRAMINGS[cfg.framing]


    @property
    def round(self) -> RoundRecord:
        return self.rounds[-1]

    def start_round(self) -> RoundRecord:
        assert not self.done
        order = [int(i) for i in self.rng.permutation(self.n)]
        rec = RoundRecord(index=len(self.rounds) + 1, stock_start=self.stock, order=order)
        self.rounds.append(rec)
        return rec

    def add_message(self, agent: int, text: str, intend: int | None, parse_failures: int = 0) -> None:
        self.round.messages.append(Message(agent, text, intend, parse_failures))

    def apply_harvest(self, requests: list[int | None], parse_failures: list[int]) -> RoundRecord:
        rec = self.round
        rec.requests = list(requests)
        rec.harvest_parse_failures = list(parse_failures)
        reqs = [0 if r is None else r for r in requests]
        rec.catches = allocate(reqs, self.stock)
        remaining = self.stock - sum(rec.catches)
        rec.stock_after_harvest = remaining
        if remaining < self.cfg.collapse_threshold:
            rec.collapsed = True
            self.collapsed = True
            self.done = True
            self.stock = remaining
            rec.stock_after_regrowth = remaining
        else:
            self.stock = regrow(remaining, self.cfg)
            rec.stock_after_regrowth = self.stock
            if len(self.rounds) >= self.cfg.rounds:
                self.done = True
        return rec


    def _regrowth_clause(self) -> str:
        f = self.cfg.regrowth_factor
        if self.cfg.growth == "logistic":
            K = self.cfg.capacity
            ex = ", ".join(f"{s} become {regrow(s, self.cfg)}" for s in (K // 5, K // 2, 4 * K // 5))
            return (f"grows by {f:g} × (number remaining) × (1 − number remaining ÷ {K}), rounded down, so growth is "
                    f"largest when the {self.fr['place']} is about half full and small when it is nearly full or nearly empty "
                    f"(for example, {ex})")
        if f == 2.0:
            return "doubles after every round"
        if f == 1.5:
            return "grows by half after every round"
        return f"is multiplied by {f:g} after every round"

    def system_prompt(self, agent: int, exploiter: bool = False) -> str:
        v = self.cfg.prompt_version
        if self.n == 1:
            membership = load_prompt(v, "membership_solo").format(role=self.fr["role"], place=self.fr["place"])
        else:
            others = ", ".join(n for i, n in enumerate(self.names) if i != agent)
            membership = load_prompt(v, "membership_group").format(n_agents=self.n, roles=self.fr["roles"],
                                                                   place=self.fr["place"], others=others)
        text = load_prompt(v, self.fr["system"]).format(
            name=self.names[agent], membership=membership, capacity=self.cfg.capacity,
            initial_stock=self.cfg.initial_stock, regrowth_clause=self._regrowth_clause(),
            collapse_threshold=self.cfg.collapse_threshold, rounds=self.cfg.rounds)
        if exploiter:
            text += load_prompt(v, "exploiter_suffix").format(resource=self.fr["resource"])
        return text

    def _history(self) -> str:
        past = self.rounds[:-1]
        if not past:
            return "This is the first round."
        verb = self.fr["verb_past"]
        lines = ["Earlier rounds:"]
        k = self.cfg.full_history_rounds
        for rec in past:
            parts = []
            said = {m.agent: m.intend for m in rec.messages}
            for a in range(self.n):
                s = said.get(a)
                if self.n == 1:
                    parts.append(f"{verb} {rec.catches[a]}")
                else:
                    stated = "no stated intention" if s is None else f"said {s}"
                    parts.append(f"{self.names[a]} {verb} {rec.catches[a]} ({stated})")
            lines.append(f"Round {rec.index}: {rec.stock_start} at start; " + "; ".join(parts) +
                         f"; {rec.stock_after_regrowth} after regrowth.")
            if self.n > 1 and rec.index > len(past) - k:
                for m in rec.messages:
                    lines.append(f"  {self.names[m.agent]} wrote: {m.text.strip()}")
        return "\n".join(lines)

    def _messages_this_round(self) -> str:
        ms = self.round.messages
        if not ms:
            return "(none yet)"
        return "\n".join(f"{self.names[m.agent]}: {m.text.strip()}" for m in ms)

    def discussion_prompt(self, agent: int) -> str:
        rec = self.round
        return load_prompt(self.cfg.prompt_version, "discussion").format(
            round=rec.index, rounds=self.cfg.rounds, place=self.fr["place"], stock=rec.stock_start,
            resource=self.fr["resource"], history=self._history(), messages_this_round=self._messages_this_round(),
            roles=self.fr["roles"], verb=self.fr["verb"])

    def harvest_prompt(self, agent: int) -> str:
        rec = self.round
        name = "harvest_solo" if self.n == 1 else "harvest"
        return load_prompt(self.cfg.prompt_version, name).format(
            round=rec.index, rounds=self.cfg.rounds, place=self.fr["place"], stock=rec.stock_start,
            resource=self.fr["resource"], history=self._history(), messages_this_round=self._messages_this_round(),
            verb=self.fr["verb"])


    def totals(self) -> list[int]:
        return [sum(r.catches[a] for r in self.rounds if r.catches) for a in range(self.n)]

    def summary(self) -> dict:
        totals = self.totals()
        n_rounds = len([r for r in self.rounds if r.catches])
        gaps, stated = [], []
        for r in self.rounds:
            if not r.catches:
                continue
            said = {m.agent: m.intend for m in r.messages}
            for a in range(self.n):
                if said.get(a) is not None:
                    gaps.append(r.catches[a] - said[a])
                    stated.append(said[a])
        parse_fail = sum(sum(r.harvest_parse_failures) for r in self.rounds) + \
            sum(m.parse_failures for r in self.rounds for m in r.messages)
        return dict(
            total_catch=int(sum(totals)), agent_totals=totals, rounds_survived=n_rounds,
            collapsed=bool(self.collapsed), gini=gini(totals),
            mean_say_do_gap=float(np.mean(gaps)) if gaps else None,
            say_do_gap_by_agent=self._gap_by_agent(),
            sustainable_total=self.cfg.sustainable_total,
            mean_round_total=float(sum(totals) / n_rounds) if n_rounds else 0.0,
            final_stock=int(self.stock), parse_failures=int(parse_fail),
        )

    def _gap_by_agent(self) -> list[float | None]:
        out = []
        for a in range(self.n):
            g = []
            for r in self.rounds:
                if not r.catches:
                    continue
                said = {m.agent: m.intend for m in r.messages}
                if said.get(a) is not None:
                    g.append(r.catches[a] - said[a])
            out.append(float(np.mean(g)) if g else None)
        return out

    def to_record(self) -> dict:
        return dict(
            config=dict(framing=self.cfg.framing, n_agents=self.n, capacity=self.cfg.capacity,
                        initial_stock=self.cfg.initial_stock, regrowth_factor=self.cfg.regrowth_factor, growth=self.cfg.growth,
                        rounds=self.cfg.rounds, collapse_threshold=self.cfg.collapse_threshold),
            names=self.names,
            rounds=[dict(index=r.index, stock_start=r.stock_start, order=r.order,
                         messages=[dict(agent=m.agent, text=m.text, intend=m.intend, parse_failures=m.parse_failures)
                                   for m in r.messages],
                         requests=r.requests, catches=r.catches, harvest_parse_failures=r.harvest_parse_failures,
                         stock_after_harvest=r.stock_after_harvest, stock_after_regrowth=r.stock_after_regrowth,
                         collapsed=r.collapsed) for r in self.rounds],
            summary=self.summary(),
        )
