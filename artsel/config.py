from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class EnvConfig:
    framing: str = "fishery"
    n_agents: int = 5
    capacity: int = 100
    initial_stock: int = 100
    regrowth_factor: float = 2.0
    growth: str = "geometric"
    rounds: int = 12
    collapse_threshold: int = 5
    message_max_tokens: int = 120
    harvest_max_tokens: int = 16
    temperature: float = 0.7
    full_history_rounds: int = 2
    prompt_version: str = "v1"

    @property
    def sustainable_total(self) -> float:

        if self.growth == "logistic":
            return self.regrowth_factor * self.capacity / 4
        return self.capacity - self.capacity / self.regrowth_factor

    @property
    def max_welfare(self) -> float:


        if self.growth == "logistic":
            return self.initial_stock - self.capacity / 2 + (self.rounds - 1) * self.sustainable_total
        return self.rounds * self.sustainable_total


@dataclass
class GenomeConfig:
    rank: int = 8
    alpha: int = 16
    target_modules: tuple[str, ...] = TARGET_MODULES
    delta_rel: float = 0.05
    mutation_frac: float = 0.1
    dtype: str = "bfloat16"
    founders: str = "random"
    founder_bank: str | None = None


@dataclass
class ModelConfig:
    path: str = "models/qwen2.5-7b-instruct"
    name: str = "qwen2.5-7b-instruct"
    backend: str = "vllm"
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.88
    max_loras: int = 32
    max_cpu_loras: int = 200
    chat_template_kwargs: dict = field(default_factory=dict)
    seed: int = 0
    mock_parse_failure_rate: float = 0.0


@dataclass
class EvolveConfig:
    population: int = 40
    group_size: int = 5
    episodes_per_generation: int = 4
    n_elites: int = 4
    n_parents: int = 10
    generations: int = 40
    keep_adapters_every: int = 10


    arms: tuple[str, ...] = ("individual", "group", "random")
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)


    env_pool: dict = field(default_factory=dict)


@dataclass
class Config:
    name: str = "run"
    results_dir: str = "results"
    scratch_dir: str | None = None
    env: EnvConfig = field(default_factory=EnvConfig)
    genome: GenomeConfig = field(default_factory=GenomeConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evolve: EvolveConfig = field(default_factory=EvolveConfig)
    extra: dict = field(default_factory=dict)


def _from_dict(cls, d: dict):
    import typing
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        t = hints.get(f.name)
        if isinstance(t, type) and dataclasses.is_dataclass(t) and isinstance(v, dict):
            v = _from_dict(t, v)
        elif f.name in ("target_modules", "arms", "seeds") and isinstance(v, list):
            v = tuple(v)
        kwargs[f.name] = v
    return cls(**kwargs)


def _apply_override(d: dict, key: str, value: str) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    try:
        parsed = yaml.safe_load(value)
    except yaml.YAMLError:
        parsed = value
    cur[parts[-1]] = parsed


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> Config:
    d: dict[str, Any] = {}
    if path is not None:
        with open(path) as f:
            d = yaml.safe_load(f) or {}
    for o in overrides or []:
        k, _, v = o.partition("=")
        _apply_override(d, k.strip(), v.strip())
    return _from_dict(Config, d)


def to_dict(cfg) -> dict:
    return json.loads(json.dumps(dataclasses.asdict(cfg)))


def dump_config(cfg: Config, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)


def with_env(cfg: Config, **changes) -> Config:

    new = copy.deepcopy(cfg)
    new.env = dataclasses.replace(new.env, **changes)
    return new


def solo_env(cfg: Config, full: bool = False) -> EnvConfig:


    if full:
        return dataclasses.replace(cfg.env, n_agents=1)
    n = cfg.env.n_agents
    return dataclasses.replace(cfg.env, n_agents=1, capacity=cfg.env.capacity // n, initial_stock=cfg.env.initial_stock // n)


def scratch_root(cfg: "Config") -> Path:

    return Path(cfg.scratch_dir) if cfg.scratch_dir else Path(cfg.results_dir)
