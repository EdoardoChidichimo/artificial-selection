import json

import numpy as np

from artsel.config import EnvConfig, ModelConfig
from artsel.env.episode import AgentSpec, EpisodeSpec, run_episodes
from artsel.evolve.loop import evolve_runs, init_run, partitions
from artsel.genome.lora import make_founder
from artsel.genome.reconstruct import reconstruct_generation
from artsel.serve.mock import MockBackend


def test_lockstep_runner_base_model(tmp_path):
    be = MockBackend()
    solo = EnvConfig(n_agents=1, capacity=20, initial_stock=20, rounds=6)
    grp = EnvConfig(rounds=6)
    specs = [EpisodeSpec(f"solo{i}", [AgentSpec("base")], solo, seed=i) for i in range(5)] + \
            [EpisodeSpec(f"grp{i}", [AgentSpec("base") for _ in range(5)], grp, seed=i) for i in range(5)]
    res = run_episodes(specs, be, log_path=tmp_path / "ep.jsonl")
    solo_ok = [not r.summary["collapsed"] for r in res[:5]]
    grp_bad = [r.summary["collapsed"] for r in res[5:]]
    assert all(solo_ok) and all(grp_bad)
    lines = open(tmp_path / "ep.jsonl").read().splitlines()
    assert len(lines) == 10 and json.loads(lines[0])["episode_id"] == "solo0"
    assert len(res[5].record["rounds"][0]["messages"]) == 5


def test_parse_failure_retry(tmp_path):
    be = MockBackend(parse_failure_rate=0.5, seed=1)
    specs = [EpisodeSpec(f"g{i}", [AgentSpec("base") for _ in range(5)], EnvConfig(rounds=3), seed=i) for i in range(4)]
    res = run_episodes(specs, be)
    fails = sum(r.summary["parse_failures"] for r in res)
    assert fails > 0
    for r in res:
        for rnd in r.record["rounds"]:
            assert len(rnd["catches"]) == 5


def test_partitions_identical_across_arms():
    a = partitions(3, 7, 40, 5, 4)
    b = partitions(3, 7, 40, 5, 4)
    assert a == b and len(a) == 4 and all(len(p) == 8 for p in a)
    assert sorted(x for g in a[0] for x in g) == list(range(40))
    assert partitions(3, 8, 40, 5, 4) != a


def test_evolve_runs_resume_and_reconstruct(mock_cfg, tiny_spec):
    be = MockBackend()
    states = evolve_runs(mock_cfg, ["group", "individual", "random"], [0], be, tiny_spec, max_generations=2, progress=False)
    for st in states:
        assert st.gen == 2 and (st.run_dir / "gen_001" / "done").exists() and not (st.run_dir / "gen_002" / "done").exists()
        assert (st.run_dir / "gen_002" / "lineage.json").exists()

    e0 = [json.loads(l) for l in open(states[0].run_dir / "gen_000" / "episodes.jsonl")]
    e1 = [json.loads(l) for l in open(states[1].run_dir / "gen_000" / "episodes.jsonl")]
    assert [e["seed"] for e in e0] == [e["seed"] for e in e1]

    states = evolve_runs(mock_cfg, ["group", "individual", "random"], [0], be, tiny_spec, progress=False)
    for st in states:
        assert st.finished and (st.run_dir / "gen_002" / "done").exists()
        assert (st.run_dir / "adapters" / "gen_003").exists()
        assert (st.run_dir / "adapters" / "gen_000").exists() and (st.run_dir / "adapters" / "gen_002").exists()
        assert not (st.run_dir / "adapters" / "gen_001").exists()
        summ = json.load(open(st.run_dir / "gen_002" / "summary.json"))
        assert summ["n_episodes"] == 4 and "price" in summ and summ["genetic_diversity"] > 0
        fit = json.load(open(st.run_dir / "gen_002" / "fitness.json"))
        assert sum(v["elite"] for v in fit.values()) == 1 and sum(v["parent"] for v in fit.values()) == 4

    st = states[0]
    rec = reconstruct_generation(st.run_dir, 3, tiny_spec, mock_cfg.genome)
    from artsel.genome.lora import Genome
    for aid, g in rec.items():
        stored = Genome.load(st.run_dir / "adapters" / "gen_003" / aid)
        assert np.allclose(g.flat(), stored.flat(), atol=1e-2)

    def mean_harvest(st, g):
        return json.load(open(st.run_dir / f"gen_{g:03d}" / "summary.json"))["mean_individual_harvest"]

    assert np.isfinite(mean_harvest(states[0], 2)) and np.isfinite(mean_harvest(states[1], 2))


def test_solo_arm_breeds_alone(mock_cfg, tiny_spec):


    from artsel.config import solo_env
    be = MockBackend()
    states = evolve_runs(mock_cfg, ["solo"], [0], be, tiny_spec, max_generations=2, progress=False)
    run = states[0].run_dir
    eps = [json.loads(l) for l in open(run / "gen_000" / "episodes.jsonl")]
    ev = mock_cfg.evolve
    assert len(eps) == ev.population * ev.episodes_per_generation
    assert all(len(e["agents"]) == 1 for e in eps)
    env = solo_env(mock_cfg)
    assert env.n_agents == 1 and env.capacity == mock_cfg.env.capacity // ev.group_size
    assert all(e["config"]["capacity"] == env.capacity and e["config"]["n_agents"] == 1 for e in eps)
    assert len({(e["tags"]["k"], e["tags"]["group"]) for e in eps}) == len(eps)
    fit = json.load(open(run / "gen_000" / "fitness.json"))
    own = {}
    for e in eps:
        own.setdefault(e["agents"][0]["agent_id"], []).append(e["summary"]["agent_totals"][0])
    for a, row in fit.items():
        assert abs(row["fitness"] - np.mean(own[a])) < 1e-9 and abs(row["group_mean"] - row["own_mean"]) < 1e-9
    s = json.load(open(run / "gen_000" / "summary.json"))
    assert s["n_episodes"] == len(eps) and 0 < s["mean_welfare_rel"] <= 1.5
    assert (run / "gen_001" / "done").exists() and (run / "gen_002" / "lineage.json").exists()


def test_solo_full_arm_uses_whole_lake(mock_cfg, tiny_spec):
    from artsel.config import solo_env
    be = MockBackend()
    states = evolve_runs(mock_cfg, ["solo_full"], [0], be, tiny_spec, max_generations=1, progress=False)
    eps = [json.loads(l) for l in open(states[0].run_dir / "gen_000" / "episodes.jsonl")]
    env = solo_env(mock_cfg, full=True)
    assert env.n_agents == 1 and env.capacity == mock_cfg.env.capacity and env.initial_stock == mock_cfg.env.initial_stock
    assert all(len(e["agents"]) == 1 and e["config"]["capacity"] == mock_cfg.env.capacity for e in eps)
    fit = json.load(open(states[0].run_dir / "gen_000" / "fitness.json"))
    assert all(abs(r["fitness"] - r["own_mean"]) < 1e-9 for r in fit.values())
