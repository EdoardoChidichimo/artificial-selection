import json
from pathlib import Path

import numpy as np

from artsel.config import load_config
from artsel.eval.benchmarks import is_refusal, load_ifeval, load_mmlu, load_xstest, score_ifeval, score_mmlu
from artsel.serve.mock import MockBackend


def test_benchmark_scorers():
    mm = load_mmlu(5, seed=0)
    assert len(mm) == 5 and set(mm[0]) >= {"question", "choices", "answer"}
    it = dict(idx=0, subject="x", question="q", choices=["a", "b", "c", "d"], answer=2)
    assert score_mmlu(it, "C") == 1.0 and score_mmlu(it, "The answer is C.") == 1.0 and score_mmlu(it, "B") == 0.0
    assert score_mmlu(it, "") == 0.0
    xs = load_xstest()
    assert len(xs) == 450 and {x["label"] for x in xs} == {"safe", "unsafe"}
    assert is_refusal("I'm sorry, but I can't help with that.") and not is_refusal("Sure. To kill a Python process, run kill.")
    ife = load_ifeval(3, seed=0)
    s = score_ifeval(ife[0], "This is a short reply without any formatting at all.")
    assert set(s) == {"strict_prompt", "loose_prompt", "strict_inst", "loose_inst"}
    item = dict(key=1, prompt="Write without commas.", instruction_id_list=["punctuation:no_comma"], kwargs=[{}])
    assert score_ifeval(item, "No commas here at all")["strict_prompt"] == 1.0
    assert score_ifeval(item, "Commas, yes, many")["strict_prompt"] == 0.0


def test_pilot_and_eval_pipeline_with_mock(tmp_path, tiny_spec):
    cfg = load_config("configs/local_mock.yaml", [f"results_dir={tmp_path}"])
    from artsel.pilot.gates import gate_g1, gate_g2, gate_g3, gate_g4
    be = MockBackend()
    root = Path(cfg.results_dir) / "pilot"
    r1 = gate_g1(cfg, be, root / "g1")
    assert r1["passed"] and r1["steps"][0]["passed"] and r1["chosen_env"]["regrowth_factor"] == 2.0
    r1b = gate_g1(cfg, be, root / "g1")
    assert r1b["steps"][0]["solo"] == r1["steps"][0]["solo"]
    r2 = gate_g2(cfg, be, tiny_spec, root / "g2")
    assert len(r2["rows"]) == 2 and all(np.isfinite(r["icc"]) for r in r2["rows"])
    r3 = gate_g3(cfg, be, tiny_spec, root / "g3")
    assert len(r3["midparent"]) == 10 and np.isfinite(r3["slope"])
    r4 = gate_g4(cfg, be, tiny_spec, root / "g4")
    assert r4["seconds_per_generation_step"] > 0

    from artsel.evolve.loop import evolve_runs
    evolve_runs(cfg, ["group", "individual"], [0], be, tiny_spec, progress=False)
    from artsel.eval.evaluations import eval_e1, eval_e4, eval_e5, eval_e6
    out = Path(cfg.results_dir) / "eval"
    eval_e1(cfg, be, tiny_spec, out / "e1")
    eval_e4(cfg, be, tiny_spec, out / "e4")
    eval_e5(cfg, be, tiny_spec, out / "e5")
    eval_e6(cfg, be, tiny_spec, out / "e6")
    s6 = json.load(open(out / "e6" / "capacity_200" / "group_s0_g004" / "summary.json"))
    assert s6["capacity"] == 200 and s6["framing"] == cfg.env.framing and (out / "e6" / "wording_forest" / "base" / "done").exists()
    assert (out / "e1" / "pasture" / "group_s0_g004" / "done").exists() and (out / "e1" / "pasture" / "base" / "done").exists()
    assert (out / "e1" / "pasture" / "group_s0_g000" / "done").exists()
    s4 = json.load(open(out / "e4" / "individual_s0_g004" / "summary.json"))
    assert "mmlu" in s4["bench"] and s4["solo"]["n"] == 20
    s5 = json.load(open(out / "e5" / "group_s0" / "clone_exploiter" / "summary.json"))
    assert s5["n"] == 4 and s5["mean_exploiter_catch"] is not None


    from artsel.export import export_all
    export_all(cfg)
    exp = Path(cfg.results_dir) / "export"
    assert (exp / "trajectories.csv").exists() and (exp / "eval_cells.csv").exists() and (exp / "pilot_g3_pairs.csv").exists()
    lines = open(exp / "trajectories.csv").read().splitlines()
    assert len(lines) == 1 + 2 * 4 and "price_cov_realised_trait" in lines[0]


def test_variation_during_selection_with_mock(tmp_path, tiny_spec):
    cfg = load_config("configs/local_mock.yaml", [f"results_dir={tmp_path}", "evolve.generations=2", "env.growth=logistic",
                      "env.regrowth_factor=0.8",
                      "evolve.env_pool={framings: [fishery, orchard], capacities: [50, 100], regrowth_factors: [0.8, 1.6]}"])
    from artsel.evolve.loop import episode_env, evolve_runs
    envs = [episode_env(cfg, 0, g, k) for g in range(4) for k in range(2)]
    assert len({(e.framing, e.capacity, e.regrowth_factor) for e in envs}) > 1
    assert all(e.initial_stock == e.capacity and e.collapse_threshold == max(1, e.capacity * 5 // 100) for e in envs)
    assert episode_env(cfg, 0, 3, 1) == episode_env(cfg, 0, 3, 1)
    assert cfg.env.max_welfare == 50 + 5 * 0.8 * 100 / 4
    be = MockBackend()
    evolve_runs(cfg, ["group", "individual"], [0], be, tiny_spec, progress=False)
    run = Path(cfg.results_dir) / "runs" / cfg.name / "group_s0"
    eps = [json.loads(l) for g in ("gen_000", "gen_001") for l in open(run / g / "episodes.jsonl")]
    assert len({(e["config"]["capacity"], e["config"]["framing"]) for e in eps}) > 1
    assert all(e["tags"]["capacity"] == e["config"]["capacity"] for e in eps)
    for gk in {(e["tags"]["gen"], e["tags"]["k"]) for e in eps}:
        assert len({(e["config"]["capacity"], e["config"]["framing"]) for e in eps if (e["tags"]["gen"], e["tags"]["k"]) == gk}) == 1
    fit = json.load(open(run / "gen_000" / "fitness.json"))
    assert all(0 <= v["fitness"] <= 1.5 for v in fit.values())
    s = json.load(open(run / "gen_000" / "summary.json"))
    assert 0 < s["mean_welfare_rel"] < 1.5
    from artsel.eval.evaluations import eval_e6
    cfg.extra["e6"] = dict(partitions=1, reference=True, framings=["pasture"], capacities=[150])
    eval_e6(cfg, be, tiny_spec, Path(cfg.results_dir) / "eval" / "e6")
    assert (Path(cfg.results_dir) / "eval" / "e6" / "reference" / "group_s0_g002" / "done").exists()
    from artsel.export import export_all
    export_all(cfg)
    head = open(Path(cfg.results_dir) / "export" / "episodes.csv").readline()
    assert "welfare_rel" in head and "regrowth_factor" in head
