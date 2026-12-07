from __future__ import annotations

import json
from pathlib import Path

from artsel.config import GenomeConfig
from artsel.genome.breed import breed
from artsel.genome.lora import Genome, LoraSpec, make_founder


def load_lineage(run_dir: str | Path, gen: int) -> list[dict]:
    with open(Path(run_dir) / f"gen_{gen:03d}" / "lineage.json") as f:
        return json.load(f)


def reconstruct_generation(run_dir: str | Path, gen: int, spec: LoraSpec, cfg: GenomeConfig,
                           cache: dict[str, Genome] | None = None) -> dict[str, Genome]:

    run_dir = Path(run_dir)
    cache = {} if cache is None else cache
    out: dict[str, Genome] = {}
    for g in range(gen + 1):
        rows = load_lineage(run_dir, g)
        out = {}
        for row in rows:
            aid = row["id"]
            if aid in cache:
                out[aid] = cache[aid]
                continue
            if row["parents"] == []:
                out[aid] = Genome.load(row["bank"]) if row.get("bank") else make_founder(spec, cfg, row["seed"])
            elif len(row["parents"]) == 1:
                out[aid] = cache[row["parents"][0]]
            else:
                pa, pb = (cache[p] for p in row["parents"])
                out[aid] = breed(pa, pb, spec, cfg, row["seed"])
            cache[aid] = out[aid]

        for k in list(cache):
            if k not in out:
                del cache[k]
    return out
