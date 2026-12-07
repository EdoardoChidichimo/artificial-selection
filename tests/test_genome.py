import json

import numpy as np

from artsel.config import GenomeConfig
from artsel.genome.breed import breed, crossover, mutate
from artsel.genome.diversity import mean_pairwise_distance, pairwise_distance_matrix
from artsel.genome.lora import Genome, delta_std, make_founder


def test_founder_scale(tiny_spec):
    cfg = GenomeConfig(rank=4, alpha=8, delta_rel=0.1)
    g = make_founder(tiny_spec, cfg, seed=0)
    ds = [delta_std(g, tiny_spec, m.name) / m.weight_std for m in tiny_spec.modules]
    assert 0.03 < np.mean(ds) < 0.3


def test_save_load_roundtrip(tiny_spec, tmp_path):
    cfg = GenomeConfig(rank=4, alpha=8)
    g = make_founder(tiny_spec, cfg, seed=1)
    g.save(tmp_path / "a", tiny_spec, dtype="float32")
    h = Genome.load(tmp_path / "a")
    assert set(h.mats) == set(g.mats)
    for k in g.mats:
        assert np.allclose(g.mats[k][0], h.mats[k][0]) and np.allclose(g.mats[k][1], h.mats[k][1])
        assert h.mats[k][0].shape == (4, [m for m in tiny_spec.modules if m.name == k][0].in_dim)
    cfgj = json.load(open(tmp_path / "a" / "adapter_config.json"))
    assert cfgj["r"] == 4 and cfgj["lora_alpha"] == 8 and "q_proj" in cfgj["target_modules"]


def test_crossover_keeps_modules_intact(tiny_spec):
    cfg = GenomeConfig(rank=4, alpha=8)
    ga, gb = make_founder(tiny_spec, cfg, 1), make_founder(tiny_spec, cfg, 2)
    child = crossover(ga, gb, np.random.default_rng(0))
    from_a = from_b = 0
    for k in child.mats:
        a, b = child.mats[k]
        if np.array_equal(a, ga.mats[k][0]):
            assert np.array_equal(b, ga.mats[k][1]); from_a += 1
        else:
            assert np.array_equal(a, gb.mats[k][0]) and np.array_equal(b, gb.mats[k][1]); from_b += 1
    assert from_a > 0 and from_b > 0


def test_mutation_scale_and_determinism(tiny_spec):
    cfg = GenomeConfig(rank=4, alpha=8, delta_rel=0.05, mutation_frac=0.1)
    ga, gb = make_founder(tiny_spec, cfg, 1), make_founder(tiny_spec, cfg, 2)
    c1 = breed(ga, gb, tiny_spec, cfg, 7)
    c2 = breed(ga, gb, tiny_spec, cfg, 7)
    assert np.array_equal(c1.flat(), c2.flat())
    c3 = breed(ga, gb, tiny_spec, cfg, 8)
    assert not np.array_equal(c1.flat(), c3.flat())
    base = make_founder(tiny_spec, cfg, 3)
    m = mutate(base.copy(), tiny_spec, cfg, np.random.default_rng(0))
    diff = m.flat() - base.flat()
    sig = tiny_spec.founder_sigma(tiny_spec.modules[0], cfg.delta_rel)
    assert 0.05 * sig < diff.std() < 0.2 * sig


def test_diversity_matches_dense(tiny_spec):
    cfg = GenomeConfig(rank=4, alpha=8)
    gs = [make_founder(tiny_spec, cfg, s) for s in range(4)]
    D = pairwise_distance_matrix(gs, tiny_spec)
    def dense(g):
        return np.concatenate([(tiny_spec.scaling * (b @ a)).ravel() for _, (a, b) in sorted(g.mats.items())])
    for i in range(4):
        for j in range(4):
            assert np.isclose(D[i, j], np.linalg.norm(dense(gs[i]) - dense(gs[j])), rtol=1e-4, atol=1e-6)
    assert mean_pairwise_distance(gs, tiny_spec) > 0
    assert mean_pairwise_distance([gs[0], gs[0]], tiny_spec) < 1e-9
