from __future__ import annotations

import numpy as np

from artsel.config import GenomeConfig
from artsel.genome.lora import Genome, LoraSpec


def crossover(ga: Genome, gb: Genome, rng: np.random.Generator) -> Genome:

    mats = {}
    for name in ga.mats:
        src = ga if rng.random() < 0.5 else gb
        a, b = src.mats[name]
        mats[name] = (a.copy(), b.copy())
    return Genome(mats)


def mutate(g: Genome, spec: LoraSpec, cfg: GenomeConfig, rng: np.random.Generator) -> Genome:


    if cfg.mutation_frac <= 0:
        return g
    for m in spec.modules:
        a, b = g.mats[m.name]
        sa, sb = float(a.std()), float(b.std())
        if sa > 0:
            a += rng.normal(0.0, cfg.mutation_frac * sa, size=a.shape).astype(np.float32)
        if sb > 0:
            b += rng.normal(0.0, cfg.mutation_frac * sb, size=b.shape).astype(np.float32)
    return g


def breed(ga: Genome, gb: Genome, spec: LoraSpec, cfg: GenomeConfig, child_seed: int) -> Genome:
    rng = np.random.default_rng(child_seed)
    child = crossover(ga, gb, rng)
    return mutate(child, spec, cfg, rng)
