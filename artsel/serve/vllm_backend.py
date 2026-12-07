from __future__ import annotations

import os

from artsel.serve.backend import Backend, GenRequest


class VLLMBackend(Backend):
    name = "vllm"

    def __init__(self, model_cfg, genome_cfg=None):
        from vllm import LLM
        self.cfg = model_cfg
        path = os.path.expanduser(model_cfg.path)
        rank = genome_cfg.rank if genome_cfg is not None else 8
        self.llm = LLM(model=path, tokenizer=path, dtype="bfloat16", seed=model_cfg.seed,
                       enable_lora=True, max_loras=model_cfg.max_loras, max_lora_rank=rank,
                       max_cpu_loras=model_cfg.max_cpu_loras, max_model_len=model_cfg.max_model_len,
                       gpu_memory_utilization=model_cfg.gpu_memory_utilization, enable_prefix_caching=True)
        self.tok = self.llm.get_tokenizer()
        self._ids: dict[str, int] = {}
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _lora(self, adapter: str | None):
        if adapter is None:
            return None
        from vllm.lora.request import LoRARequest
        adapter = os.path.abspath(adapter)
        if adapter not in self._ids:
            self._ids[adapter] = len(self._ids) + 1
        return LoRARequest(lora_name=f"a{self._ids[adapter]}", lora_int_id=self._ids[adapter], lora_path=adapter)

    def render(self, messages: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            **self.cfg.chat_template_kwargs)

    def generate(self, requests: list[GenRequest]) -> list[str]:
        from vllm import SamplingParams
        if not requests:
            return []
        prompts = [self.render(r.messages) for r in requests]
        sps = [SamplingParams(temperature=r.temperature, max_tokens=r.max_tokens, seed=r.seed) for r in requests]
        loras = [self._lora(r.adapter) for r in requests]
        outs = self.llm.generate(prompts, sps, lora_request=loras, use_tqdm=False)
        self.calls += len(requests)
        texts = []
        for o in outs:
            self.prompt_tokens += len(o.prompt_token_ids or [])
            self.completion_tokens += len(o.outputs[0].token_ids)
            texts.append(o.outputs[0].text)
        return texts

    def close(self) -> None:


        import gc
        try:
            eng = getattr(self.llm, "llm_engine", None)
            core = getattr(eng, "engine_core", None)
            if core is not None and hasattr(core, "shutdown"):
                core.shutdown()
        except Exception as e:
            print(f"engine shutdown: {e}", flush=True)
        self.llm = None
        gc.collect()
