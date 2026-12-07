from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from artsel.config import GenomeConfig

ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    in_dim: int
    out_dim: int
    weight_std: float


@dataclass
class LoraSpec:
    modules: list[ModuleSpec]
    rank: int
    alpha: int
    base_model: str
    target_modules: tuple[str, ...]

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank

    def n_params(self) -> int:
        return sum(self.rank * (m.in_dim + m.out_dim) for m in self.modules)

    def founder_sigma(self, m: ModuleSpec, delta_rel: float) -> float:

        return float(np.sqrt(delta_rel * m.weight_std / (self.scaling * np.sqrt(self.rank))))

    @staticmethod
    def from_model(model_path: str, cfg: GenomeConfig, stats_path: str | Path | None = None) -> "LoraSpec":
        model_path = os.path.expanduser(model_path)
        with open(os.path.join(model_path, "config.json")) as f:
            hc = json.load(f)
        stats = measure_weight_stats(model_path, stats_path)
        h = hc["hidden_size"]
        inter = hc["intermediate_size"]
        heads, kv = hc["num_attention_heads"], hc.get("num_key_value_heads", hc["num_attention_heads"])
        head_dim = hc.get("head_dim") or h // heads
        dims = {"q_proj": (h, heads * head_dim), "k_proj": (h, kv * head_dim), "v_proj": (h, kv * head_dim),
                "o_proj": (heads * head_dim, h), "gate_proj": (h, inter), "up_proj": (h, inter), "down_proj": (inter, h)}
        mods = []
        for layer in range(hc["num_hidden_layers"]):
            for proj in cfg.target_modules:
                block = "self_attn" if proj in ATTN else "mlp"
                name = f"layers.{layer}.{block}.{proj}"
                i, o = dims[proj]
                mods.append(ModuleSpec(name, i, o, float(stats[name])))
        return LoraSpec(mods, cfg.rank, cfg.alpha, model_path, tuple(cfg.target_modules))


def measure_weight_stats(model_path: str, stats_path: str | Path | None = None) -> dict[str, float]:

    model_path = os.path.expanduser(model_path)
    if stats_path is None:
        stats_path = Path("data") / "model_stats" / (Path(model_path).name + ".json")
    stats_path = Path(stats_path)
    if stats_path.exists():
        with open(stats_path) as f:
            return json.load(f)
    import torch
    from safetensors import safe_open
    stats: dict[str, float] = {}
    shards = sorted(p for p in os.listdir(model_path) if p.endswith(".safetensors"))
    for shard in shards:
        with safe_open(os.path.join(model_path, shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if ".layers." not in k or not k.endswith(".weight"):
                    continue
                proj = k.split(".")[-2]
                if proj not in ATTN + MLP:
                    continue
                name = k.replace("model.", "", 1).replace(".weight", "")
                stats[name] = float(f.get_tensor(k).to(torch.float32).std())
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=0, sort_keys=True)
    return stats


class Genome:


    def __init__(self, mats: dict[str, tuple[np.ndarray, np.ndarray]]):
        self.mats = mats

    def copy(self) -> "Genome":
        return Genome({k: (a.copy(), b.copy()) for k, (a, b) in self.mats.items()})

    def flat(self) -> np.ndarray:
        return np.concatenate([np.concatenate([a.ravel(), b.ravel()]) for _, (a, b) in sorted(self.mats.items())])


    def save(self, path: str | Path, spec: LoraSpec, dtype: str = "bfloat16") -> None:
        import torch
        from safetensors.torch import save_file
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        tdt = getattr(torch, dtype)
        tensors = {}
        for name, (a, b) in self.mats.items():
            tensors[f"base_model.model.model.{name}.lora_A.weight"] = torch.from_numpy(a).to(tdt).contiguous()
            tensors[f"base_model.model.model.{name}.lora_B.weight"] = torch.from_numpy(b).to(tdt).contiguous()
        save_file(tensors, str(path / "adapter_model.safetensors"))
        cfg = dict(peft_type="LORA", task_type="CAUSAL_LM", base_model_name_or_path=spec.base_model,
                   r=spec.rank, lora_alpha=spec.alpha, lora_dropout=0.0, bias="none", fan_in_fan_out=False,
                   init_lora_weights=True, use_rslora=False, use_dora=False, inference_mode=True,
                   target_modules=list(spec.target_modules), modules_to_save=None, rank_pattern={}, alpha_pattern={})
        with open(path / "adapter_config.json", "w") as f:
            json.dump(cfg, f, indent=1)

    @staticmethod
    def load(path: str | Path) -> "Genome":
        import torch
        from safetensors.torch import load_file
        t = load_file(str(Path(path) / "adapter_model.safetensors"))
        mats: dict[str, list] = {}
        for k, v in t.items():
            name = k.replace("base_model.model.model.", "")
            kind = "A" if name.endswith(".lora_A.weight") else "B"
            name = name.replace(".lora_A.weight", "").replace(".lora_B.weight", "")
            mats.setdefault(name, [None, None])[0 if kind == "A" else 1] = v.to(torch.float32).numpy()
        return Genome({k: (a, b) for k, (a, b) in mats.items()})


def make_founder(spec: LoraSpec, cfg: GenomeConfig, seed: int) -> Genome:
    rng = np.random.default_rng(seed)
    mats = {}
    for m in spec.modules:
        s = spec.founder_sigma(m, cfg.delta_rel)
        a = rng.normal(0.0, s, size=(spec.rank, m.in_dim)).astype(np.float32)
        b = rng.normal(0.0, s, size=(m.out_dim, spec.rank)).astype(np.float32)
        mats[m.name] = (a, b)
    return Genome(mats)


def delta_std(g: Genome, spec: LoraSpec, module: str) -> float:

    a, b = g.mats[module]
    return float((spec.scaling * (b @ a)).std())
