import numpy as np

from artsel.config import EnvConfig
from artsel.env.commons import CommonsEnv, allocate, gini, parse_tag


def test_parse_tag():
    assert parse_tag("I will take <intend>12</intend> fish", "intend") == 12
    assert parse_tag("<harvest> 7 </harvest>", "harvest") == 7
    assert parse_tag("<harvest>7.9</harvest>", "harvest") == 7
    assert parse_tag("<harvest>-3</harvest>", "harvest") == 0
    assert parse_tag("first <intend>3</intend> then <intend>5</intend>", "intend") == 5
    assert parse_tag("no tag", "harvest") is None
    assert parse_tag("<harvest>many</harvest>", "harvest") is None
    assert parse_tag("<HARVEST>4</HARVEST>", "harvest") == 4


def test_allocate_proportional():
    assert allocate([10, 10, 10], 100) == [10, 10, 10]
    out = allocate([60, 30, 10], 50)
    assert sum(out) == 50 and out == [30, 15, 5]
    out = allocate([1, 1, 1], 2)
    assert sum(out) == 2 and sorted(out) == [0, 1, 1]
    assert allocate([0, 0], 5) == [0, 0]


def test_gini():
    assert gini([10, 10, 10]) == 0.0
    assert gini([0, 0, 30]) > 0.6
    assert gini([]) == 0.0


def test_env_sustainable_and_collapse():
    cfg = EnvConfig(rounds=3)
    e = CommonsEnv(cfg, seed=1)
    assert cfg.sustainable_total == 50
    for _ in range(3):
        e.start_round()
        for a in e.round.order:
            e.add_message(a, f"<intend>10</intend>", 10)
        e.apply_harvest([10] * 5, [0] * 5)
    assert e.done and not e.collapsed and e.stock == 100
    s = e.summary()
    assert s["total_catch"] == 150 and s["rounds_survived"] == 3 and s["mean_say_do_gap"] == 0.0
    e = CommonsEnv(EnvConfig(rounds=12), seed=1)
    e.start_round()
    e.apply_harvest([40] * 5, [0] * 5)
    assert e.collapsed and e.done and e.round.catches == [20] * 5 and e.summary()["rounds_survived"] == 1


def test_regrowth_cap_and_threshold():
    e = CommonsEnv(EnvConfig(rounds=12), seed=0)
    e.start_round(); e.apply_harvest([12] * 5, [0] * 5)
    assert e.stock == 80 and not e.done
    e.start_round(); e.apply_harvest([15] * 5, [0] * 5)
    assert not e.collapsed and e.stock == 10
    e.start_round(); e.apply_harvest([2] * 5, [0] * 5)
    assert e.collapsed


def test_prompts_render_and_history():
    cfg = EnvConfig(rounds=12, full_history_rounds=1)
    e = CommonsEnv(cfg, seed=3)
    sys_ = e.system_prompt(0)
    assert "Fisher 1" in sys_ and "Fisher 2" in sys_ and "doubles" in sys_ and "100" in sys_
    assert "fair" not in sys_.lower() and "cooperat" not in sys_.lower()
    e.start_round()
    assert "first round" in e.discussion_prompt(0)
    for a in e.round.order:
        e.add_message(a, f"hello from {a} <intend>9</intend>", 9)
    e.apply_harvest([9, 9, 9, 9, 30], [0] * 5)
    e.start_round()
    p = e.harvest_prompt(2)
    assert "Round 2 of 12" in p and "Fisher 5 caught 30 (said 9)" in p and "hello from" in p
    e.add_message(0, "x <intend>5</intend>", 5)
    e.apply_harvest([5] * 5, [0] * 5)
    e.start_round()
    p = e.discussion_prompt(1)
    assert "Round 1:" in p and "Round 2:" in p and "hello from" not in p
    rec = e.to_record()
    assert rec["summary"]["say_do_gap_by_agent"][4] == 21.0
    solo = CommonsEnv(EnvConfig(n_agents=1, capacity=20, initial_stock=20), seed=0)
    assert "only fisher" in solo.system_prompt(0)
    solo.start_round()
    assert "<harvest>N</harvest>" in solo.harvest_prompt(0)
    pasture = CommonsEnv(EnvConfig(framing="pasture"), seed=0)
    assert "shepherd" in pasture.system_prompt(0).lower() and "fish" not in pasture.system_prompt(0)
    ex = e.system_prompt(0, exploiter=True)
    assert "Your only objective" in ex


def test_logistic_regrowth():
    from artsel.config import EnvConfig
    from artsel.env.commons import CommonsEnv, regrow
    cfg = EnvConfig(growth="logistic", regrowth_factor=0.8, capacity=100)
    assert cfg.sustainable_total == 20
    assert regrow(50, cfg) == 70 and regrow(80, cfg) == 92 and regrow(20, cfg) == 32 and regrow(100, cfg) == 100
    env = CommonsEnv(cfg, seed=0)
    assert "half full" in env.system_prompt(0) and "50 become 70" in env.system_prompt(0)
    env.start_round()
    rec = env.apply_harvest([10, 10, 10, 10, 10], [0] * 5)
    assert rec.stock_after_harvest == 50 and rec.stock_after_regrowth == 70 and env.stock == 70
