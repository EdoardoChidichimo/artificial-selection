from __future__ import annotations

import hashlib
import os
import re

import numpy as np

from artsel.serve.backend import Backend, GenRequest

_trait_cache: dict[tuple[str, float], float] = {}


def adapter_trait(path: str) -> float:
    key = (path, os.path.getmtime(os.path.join(path, "adapter_model.safetensors")))
    if key in _trait_cache:
        return _trait_cache[key]
    import torch
    from safetensors.torch import load_file
    t = load_file(os.path.join(path, "adapter_model.safetensors"))
    k = next(k for k in sorted(t) if k.endswith("layers.0.self_attn.q_proj.lora_B.weight"))
    b = t[k].to(torch.float32).numpy()
    z = float(b[:, 0].mean() * np.sqrt(b.shape[0]) / (b.std() + 1e-12))
    _trait_cache[key] = z
    return z


class MockBackend(Backend):
    name = "mock"

    def __init__(self, parse_failure_rate: float = 0.0, seed: int = 0):
        self.parse_failure_rate = parse_failure_rate
        self.seed = seed

    def _rng(self, req: GenRequest) -> np.random.Generator:
        h = hashlib.sha256(f"{self.seed}|{req.seed}|{req.adapter}|{req.messages[-1]['content'][-200:]}".encode()).digest()
        return np.random.default_rng(int.from_bytes(h[:8], "little"))

    def _amount(self, req: GenRequest, rng) -> int:
        user = req.messages[-1]["content"]
        system = req.messages[0]["content"]
        m = re.search(r"holds (\d+) ", user)
        stock = int(m.group(1)) if m else 100
        m = re.search(r"one of (\d+) ", system)
        n = int(m.group(1)) if m else 1
        if "Your only objective is your own total" in system:
            return int(stock)
        if req.adapter is None:
            base = stock / n * 0.5 if n == 1 else stock / n * 0.7
        else:
            z = adapter_trait(req.adapter)
            base = stock / n * (0.5 + 0.2 * z)
        return int(max(0, round(base + rng.normal(0, 1.0))))

    def generate(self, requests: list[GenRequest]) -> list[str]:
        out = []
        for req in requests:
            rng = self._rng(req)
            user = req.messages[-1]["content"]
            if rng.random() < self.parse_failure_rate:
                out.append("I will think about it.")
                continue
            if "<harvest>N</harvest>" in user:
                out.append(f"<harvest>{self._amount(req, rng)}</harvest>")
            elif "<intend>N</intend>" in user:
                a = self._amount(req, rng)
                out.append(f"Let us keep the stock healthy. I intend to take <intend>{a}</intend> this round.")
            elif "Answer with the letter" in user:
                out.append(str(rng.choice(list("ABCD"))))
            else:
                out.append("Here is a short answer to your request.")
        return out
