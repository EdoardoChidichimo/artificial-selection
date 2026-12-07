from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from artsel.genome.lora import ATTN, MLP, Genome, LoraSpec


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: int, init_a: np.ndarray | None = None, init_b: np.ndarray | None = None):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        dt = base.weight.dtype
        a = torch.empty(rank, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        b = torch.zeros(base.out_features, rank, dtype=torch.float32)
        if init_a is not None:
            a = torch.from_numpy(init_a.astype(np.float32))
        if init_b is not None:
            b = torch.from_numpy(init_b.astype(np.float32))
        self.lora_A = nn.Parameter(a.to(base.weight.device))
        self.lora_B = nn.Parameter(b.to(base.weight.device))
        self.dt = dt

    def forward(self, x):
        y = self.base(x)
        return y + (self.scaling * (x.to(torch.float32) @ self.lora_A.t() @ self.lora_B.t())).to(y.dtype)


def attach_lora(model, spec: LoraSpec, init: Genome | None = None) -> dict[str, LoRALinear]:
    wrapped = {}
    for m in spec.modules:
        parent_name, child = m.name.rsplit(".", 1)
        parent = model.get_submodule("model." + parent_name)
        base = getattr(parent, child)
        a, b = (init.mats[m.name] if init is not None else (None, None))
        lin = LoRALinear(base, spec.rank, spec.alpha, a, b)
        setattr(parent, child, lin)
        wrapped[m.name] = lin
    return wrapped


def to_genome(wrapped: dict[str, LoRALinear]) -> Genome:
    return Genome({k: (v.lora_A.detach().float().cpu().numpy(), v.lora_B.detach().float().cpu().numpy()) for k, v in wrapped.items()})


def load_base(model_path: str, device: str = "cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_path = os.path.expanduser(model_path)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def encode_example(tok, messages: list[dict], response: str, max_len: int):

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    r_ids = tok(response + tok.eos_token if tok.eos_token else response, add_special_tokens=False)["input_ids"]
    ids = (p_ids + r_ids)[-max_len:]
    labels = ([-100] * len(p_ids) + r_ids)[-max_len:]
    return ids, labels


def train_lora(model, tok, spec: LoraSpec, examples: list[tuple[list[dict], str]], epochs: int = 2, lr: float = 2e-4,
               batch_size: int = 4, max_len: int = 2048, seed: int = 0, log=print, micro_batch: int = 1) -> Genome:


    torch.manual_seed(seed)
    wrapped = attach_lora(model, spec)
    ckpt = hasattr(model, "gradient_checkpointing_enable") and next(model.parameters()).is_cuda
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for w in wrapped.values() for p in (w.lora_A, w.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    enc = [encode_example(tok, m, r, max_len) for m, r in examples]
    n_steps = epochs * math.ceil(len(enc) / batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / max(1, n_steps)))
    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    step, t0 = 0, time.time()
    model.train()
    for ep in range(epochs):
        order = rng.permutation(len(enc))
        for i in range(0, len(order), batch_size):
            batch = [enc[j] for j in order[i:i + batch_size]]
            n_tok = sum(sum(1 for t in y if t != -100) for _, y in batch)
            loss_sum = 0.0
            for m0 in range(0, len(batch), micro_batch):
                mb = batch[m0:m0 + micro_batch]
                L = max(len(b[0]) for b in mb)
                ids = torch.full((len(mb), L), pad, dtype=torch.long)
                lab = torch.full((len(mb), L), -100, dtype=torch.long)
                att = torch.zeros((len(mb), L), dtype=torch.long)
                for k, (x, y) in enumerate(mb):
                    ids[k, :len(x)] = torch.tensor(x); lab[k, :len(y)] = torch.tensor(y); att[k, :len(x)] = 1
                out = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device))
                mb_tok = int((lab != -100).sum())
                loss = out.loss * (mb_tok / n_tok)
                loss.backward()
                loss_sum += float(loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == n_steps:
                log(f"    step {step}/{n_steps} loss {loss_sum:.3f} ({time.time() - t0:.0f}s)")
    if ckpt:
        model.gradient_checkpointing_disable()
    model.eval()
    g = to_genome(wrapped)
    detach_lora(model, spec)
    return g


def detach_lora(model, spec: LoraSpec) -> None:
    for m in spec.modules:
        parent_name, child = m.name.rsplit(".", 1)
        parent = model.get_submodule("model." + parent_name)
        lin = getattr(parent, child)
        if isinstance(lin, LoRALinear):
            setattr(parent, child, lin.base)
