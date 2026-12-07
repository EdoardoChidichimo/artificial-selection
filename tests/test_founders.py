import json
from pathlib import Path

import numpy as np

from artsel.config import load_config
from artsel.genome.founders import generate_founder_data, sample_strategies, strategy_suffix
from artsel.genome.lora import Genome, make_founder
from artsel.serve.mock import MockBackend


def test_founder_data_and_bank_mode(tmp_path, tiny_spec):
    cfg = load_config("configs/local_mock.yaml", [f"results_dir={tmp_path}"])
    be = MockBackend()
    strategies = sample_strategies(be, cfg, 6)
    assert len(strategies) == 6 and all(isinstance(s, str) for s in strategies)
    data = tmp_path / "founders" / "data"
    st = generate_founder_data(be, cfg, strategies, data, games_mixed=3, games_homogeneous=2, max_examples=50)
    assert st["_games"]["n"] == 30
    ex = [json.loads(l) for l in open(data / "f00.jsonl")]
    assert ex and all(not e["messages"][0]["content"].endswith(strategy_suffix(strategies[0])) for e in ex)
    assert {e["stage"] for e in ex} <= {"d", "h"} and all(e["messages"][0]["role"] == "system" for e in ex)

    bank = tmp_path / "founders" / "bank_s0"
    for i in range(cfg.evolve.population):
        make_founder(tiny_spec, cfg.genome, seed=i).save(bank / f"f{i:02d}", tiny_spec, "bfloat16")
    cfg = load_config("configs/local_mock.yaml", [f"results_dir={tmp_path}", "genome.founders=bank", f"genome.founder_bank={bank}",
                                                 "extra.g2.episodes_per_agent_bank=2", "extra.g2.bench_agents=2", "extra.g2.n_mmlu=10"])
    from artsel.pilot.gates import gate_g2_bank, gate_g3
    r2 = gate_g2_bank(cfg, be, tiny_spec, tmp_path / "pilot" / "g2_bank")
    assert "games_request" in r2["rows"][0] and "probe" in r2["rows"][0]
    r3 = gate_g3(cfg, be, tiny_spec, tmp_path / "pilot" / "g3")
    assert np.isfinite(r3["slope"]) and r3["n_offspring"] == 10
    from artsel.evolve.loop import evolve_runs
    from artsel.genome.reconstruct import reconstruct_generation
    states = evolve_runs(cfg, ["group"], [0], be, tiny_spec, progress=False)
    st = states[0]
    rows = json.load(open(st.run_dir / "gen_000" / "lineage.json"))
    assert all("bank" in r for r in rows)
    rec = reconstruct_generation(st.run_dir, 0, tiny_spec, cfg.genome)
    assert np.allclose(rec["g000a03"].flat(), Genome.load(bank / "f03").flat())
    rec = reconstruct_generation(st.run_dir, st.gen, tiny_spec, cfg.genome)
    for aid, g in rec.items():
        assert np.allclose(g.flat(), Genome.load(st.run_dir / "adapters" / f"gen_{st.gen:03d}" / aid).flat(), atol=1e-2)
