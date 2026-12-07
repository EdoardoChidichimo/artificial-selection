from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GenRequest:
    messages: list[dict]
    adapter: str | None = None
    max_tokens: int = 128
    temperature: float = 0.7
    seed: int | None = None
    meta: dict = field(default_factory=dict)


class Backend:
    name = "abstract"

    def generate(self, requests: list[GenRequest]) -> list[str]:
        raise NotImplementedError

    def close(self) -> None:
        pass


def make_backend(model_cfg, genome_cfg=None) -> Backend:
    if model_cfg.backend == "mock":
        from artsel.serve.mock import MockBackend
        return MockBackend(parse_failure_rate=model_cfg.mock_parse_failure_rate, seed=model_cfg.seed)
    if model_cfg.backend == "vllm":
        from artsel.serve.vllm_backend import VLLMBackend
        return VLLMBackend(model_cfg, genome_cfg)
    raise ValueError(f"unknown backend {model_cfg.backend}")
