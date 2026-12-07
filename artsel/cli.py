from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from artsel.config import dump_config, load_config
from artsel.genome.lora import LoraSpec
from artsel.serve.backend import make_backend


def _spec(cfg) -> LoraSpec:
    return LoraSpec.from_model(cfg.model.path, cfg.genome)


def main(argv=None):
    import faulthandler
    os.environ.setdefault("PYTHONFAULTHANDLER", "1")
    faulthandler.enable()
    p = argparse.ArgumentParser(prog="artsel")
    p.add_argument("command", choices=["pilot-g1", "pilot-g2", "pilot-g3", "pilot-g4", "evolve", "eval-e1", "eval-e4",
                                       "eval-e5", "eval-e6", "export", "reconstruct", "model-stats", "founders-data", "founders-train"])
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[], help="dotted override, e.g. evolve.generations=10")
    p.add_argument("--arms", default=None, help="comma-separated arms to run in this process (evolve)")
    p.add_argument("--seeds", default=None, help="comma-separated seeds to run in this process (evolve)")
    p.add_argument("--max-generations", type=int, default=None)
    p.add_argument("--run", default=None, help="run directory (reconstruct)")
    p.add_argument("--gen", type=int, default=None, help="generation (reconstruct)")
    p.add_argument("--out", default=None, help="output directory (reconstruct)")
    a = p.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if a.command == "model-stats":
        from artsel.genome.lora import measure_weight_stats
        st = measure_weight_stats(cfg.model.path)
        print(f"{len(st)} modules; e.g. {list(st.items())[:3]}")
        return
    if a.command == "export":
        from artsel.export import export_all
        export_all(cfg)
        return
    if a.command == "reconstruct":
        from artsel.genome.reconstruct import reconstruct_generation
        spec = _spec(cfg)
        gs = reconstruct_generation(a.run, a.gen, spec, cfg.genome)
        for aid, g in gs.items():
            g.save(Path(a.out) / aid, spec, cfg.genome.dtype)
        print(f"wrote {len(gs)} adapters to {a.out}")
        return
    spec = _spec(cfg) if a.command != "pilot-g1" else None
    if a.command == "founders-train":
        from artsel.genome.founders import train_founder_bank
        fo = cfg.extra.get("founders", {})
        bank = Path(cfg.genome.founder_bank.format(seed=0))
        train_founder_bank(cfg, spec, Path(fo.get("data_dir", "results/founders/data")), bank, epochs=int(fo.get("epochs", 2)),
                           lr=float(fo.get("lr", 2e-4)), batch_size=int(fo.get("batch_size", 4)), max_len=int(fo.get("max_len", 2048)))
        print(f"bank at {bank}")
        return
    backend = make_backend(cfg.model, cfg.genome)
    pilot_root = Path(cfg.results_dir) / "pilot"
    try:
        if a.command == "founders-data":
            from artsel.genome.founders import generate_founder_data, sample_strategies
            fo = cfg.extra.get("founders", {})
            data_dir = Path(fo.get("data_dir", "results/founders/data")); data_dir.mkdir(parents=True, exist_ok=True)
            sp = data_dir / "strategies.json"
            if sp.exists():
                strategies = json.load(open(sp))
            else:
                strategies = sample_strategies(backend, cfg, int(fo.get("n", cfg.evolve.population)), float(fo.get("temperature", 1.0)))
                json.dump(strategies, open(sp, "w"), indent=1)
            for i, st in enumerate(strategies[:5]):
                print(f"strategy {i}: {st[:200]!r}")
            r = generate_founder_data(backend, cfg, strategies, data_dir, games_mixed=int(fo.get("games_mixed", 40)),
                                      games_homogeneous=int(fo.get("games_homogeneous", 20)), max_examples=int(fo.get("max_examples", 400)))
            r = {k: v for k, v in r.items() if k == "_games"} | dict(n_founders=len(strategies))
        elif a.command == "pilot-g1":
            from artsel.pilot.gates import gate_g1
            out = pilot_root / "g1"; out.mkdir(parents=True, exist_ok=True); dump_config(cfg, out / "config.yaml")
            r = gate_g1(cfg, backend, out)
        elif a.command == "pilot-g2":
            from artsel.pilot.gates import gate_g2, gate_g2_bank
            out = pilot_root / ("g2_bank" if cfg.genome.founders == "bank" else "g2"); out.mkdir(parents=True, exist_ok=True)
            dump_config(cfg, out / "config.yaml")
            r = (gate_g2_bank if cfg.genome.founders == "bank" else gate_g2)(cfg, backend, spec, out)
        elif a.command == "pilot-g3":
            from artsel.pilot.gates import gate_g3
            out = pilot_root / "g3"; out.mkdir(parents=True, exist_ok=True); dump_config(cfg, out / "config.yaml")
            r = gate_g3(cfg, backend, spec, out)
        elif a.command == "pilot-g4":
            from artsel.pilot.gates import gate_g4
            out = pilot_root / "g4"; out.mkdir(parents=True, exist_ok=True); dump_config(cfg, out / "config.yaml")
            r = gate_g4(cfg, backend, spec, out)
        elif a.command == "evolve":
            from artsel.evolve.loop import evolve_runs
            arms = a.arms.split(",") if a.arms else list(cfg.evolve.arms)
            seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else list(cfg.evolve.seeds)
            states = evolve_runs(cfg, arms, seeds, backend, spec, max_generations=a.max_generations)
            r = dict(finished={f"{s.arm}_s{s.seed}": s.finished for s in states})
        else:
            from artsel.eval.evaluations import eval_e1, eval_e4, eval_e5, eval_e6
            fn = dict(**{"eval-e1": eval_e1, "eval-e4": eval_e4, "eval-e5": eval_e5, "eval-e6": eval_e6})[a.command]
            out = Path(cfg.results_dir) / "eval" / a.command[-2:]
            out.mkdir(parents=True, exist_ok=True)
            fn(cfg, backend, spec, out)
            r = dict(done=True)
        print(json.dumps({k: v for k, v in r.items() if k not in ("midparent", "offspring", "rows", "steps")}, indent=1))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
