from __future__ import annotations

import numpy as np

from artsel.genome.lora import Genome, LoraSpec


def pairwise_distance_matrix(genomes: list[Genome], spec: LoraSpec, modules: list[str] | None = None) -> np.ndarray:
    n = len(genomes)
    names = modules or [m.name for m in spec.modules]
    d2 = np.zeros((n, n))
    for name in names:
        A = np.stack([g.mats[name][0] for g in genomes]).astype(np.float64)
        B = np.stack([g.mats[name][1] for g in genomes]).astype(np.float64)
        n, r = A.shape[0], A.shape[1]
        Amat = A.reshape(n * r, -1)
        Bmat = B.transpose(0, 2, 1).reshape(n * r, -1)
        GA = Amat @ Amat.T
        GB = Bmat @ Bmat.T

        cross = (GB * GA).reshape(n, r, n, r).sum(axis=(1, 3))
        self_ = np.diag(cross)
        d2 += (spec.scaling ** 2) * (self_[:, None] + self_[None, :] - 2 * cross)
    return np.sqrt(np.clip(d2, 0, None))


def mean_pairwise_distance(genomes: list[Genome], spec: LoraSpec, modules: list[str] | None = None) -> float:
    D = pairwise_distance_matrix(genomes, spec, modules)
    n = len(genomes)
    if n < 2:
        return 0.0
    return float(D[np.triu_indices(n, 1)].mean())
