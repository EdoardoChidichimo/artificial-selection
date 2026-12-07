import json
import os
from pathlib import Path

import numpy as np
import pytest

from artsel.config import Config, GenomeConfig
from artsel.genome.lora import LoraSpec, ModuleSpec


@pytest.fixture
def tiny_spec(tmp_path) -> LoraSpec:

    mods = []
    for layer in range(2):
        for proj, (i, o) in {"q_proj": (32, 32), "k_proj": (32, 8), "v_proj": (32, 8), "o_proj": (32, 32),
                             "gate_proj": (32, 64), "up_proj": (32, 64), "down_proj": (64, 32)}.items():
            block = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            mods.append(ModuleSpec(f"layers.{layer}.{block}.{proj}", i, o, 0.02))
    return LoraSpec(mods, rank=4, alpha=8, base_model="tiny", target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))


@pytest.fixture
def mock_cfg(tmp_path) -> Config:
    cfg = Config(name="test", results_dir=str(tmp_path / "results"))
    cfg.model.backend = "mock"
    cfg.genome = GenomeConfig(rank=4, alpha=8, delta_rel=0.05, mutation_frac=0.1)
    cfg.evolve.population = 10
    cfg.evolve.group_size = 5
    cfg.evolve.episodes_per_generation = 2
    cfg.evolve.n_elites = 1
    cfg.evolve.n_parents = 4
    cfg.evolve.generations = 3
    cfg.evolve.keep_adapters_every = 2
    cfg.env.rounds = 4
    return cfg
