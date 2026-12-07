from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from artsel.config import Config
from artsel.genome.lora import Genome, LoraSpec
from artsel.genome.reconstruct import reconstruct_generation


def list_runs(cfg: Config) -> list[tuple[str, int, Path]]:
    root = Path(cfg.results_dir) / "runs" / cfg.name
    out = []
    for p in sorted(root.glob("*_s*")):
        arm, s = p.name.rsplit("_s", 1)
        out.append((arm, int(s), p))
    return out


def final_generation(run_dir: Path) -> int:
    done = sorted(int(p.name[4:]) for p in run_dir.glob("gen_*") if (p / "done").exists())
    return done[-1] + 1 if done else 0


def population_adapters(run_dir: Path, gen: int, spec: LoraSpec, cfg: Config, out_root: Path) -> dict[str, str]:

    rows = json.load(open(run_dir / f"gen_{gen:03d}" / "lineage.json"))
    ids = [r["id"] for r in rows]
    stored = run_dir / "adapters" / f"gen_{gen:03d}"
    if all((stored / a / "adapter_model.safetensors").exists() for a in ids):
        return {a: str(stored / a) for a in ids}
    out = out_root / f"{run_dir.name}_g{gen:03d}"
    if not all((out / a / "adapter_model.safetensors").exists() for a in ids):
        genomes = reconstruct_generation(run_dir, gen, spec, cfg.genome)
        for a in ids:
            genomes[a].save(out / a, spec, cfg.genome.dtype)
    return {a: str(out / a) for a in ids}


def release_adapters(paths: dict[str, str], out_root: Path) -> None:

    for d in {Path(v).parent for v in paths.values() if v}:
        if out_root.resolve() in d.resolve().parents:
            shutil.rmtree(d, ignore_errors=True)


def best_agent(run_dir: Path, gen: int) -> str:


    fit = run_dir / f"gen_{gen:03d}" / "fitness.json"
    if fit.exists():
        rows = json.load(open(fit))
        return min(rows, key=lambda a: rows[a]["rank"])
    rows = json.load(open(run_dir / f"gen_{gen:03d}" / "lineage.json"))
    elites = [r for r in rows if r.get("elite")]
    return (elites or rows)[0]["id"]


def sample_agents(ids: list[str], n: int, seed: int) -> list[str]:
    rng = np.random.default_rng([seed, 55])
    return [ids[i] for i in sorted(rng.choice(len(ids), size=min(n, len(ids)), replace=False))]


def cell_done(cell_dir: Path) -> bool:
    return (cell_dir / "done").exists()


def mark_done(cell_dir: Path, summary: dict) -> None:
    cell_dir.mkdir(parents=True, exist_ok=True)
    with open(cell_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    (cell_dir / "done").write_text("ok")
