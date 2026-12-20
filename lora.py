"""LoRA / QLoRA, plus an experiment showing WHY low-rank updates work.
   python lora.py --ckpt out/gpt2.pt     (fine-tunes on an UPPERCASED version of the corpus)"""
import argparse, copy, math
import torch, torch.nn as nn
from gpt import load_ckpt
from data import get_data, get_batch, eval_loss
from quant import quantize_model, NF4Linear


class LoRALinear(nn.Module):
    """y = W x + (alpha/r) * B A x ;  W frozen, only A (r x in) and B (out x r) train. B=0 at init => starts as the base model."""
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.in_features, self.out_features = base.in_features, base.out_features
        self.A = nn.Parameter(torch.empty(r, self.in_features)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(self.out_features, r))
    def forward(self, x): return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def apply_lora(model, r=8, alpha=16, targets=("q", "v"), qlora=False):
    if qlora:
        quantize_model(model, "nf4")                       # frozen 4-bit base weights
    for p in model.parameters(): p.requires_grad = False
    for b in model.blocks:
        for name in targets:
            setattr(b.attn, name, LoRALinear(getattr(b.attn, name), r, alpha))
    return model


@torch.no_grad()
def merge_lora(model):
    """Fold BA into W for zero-overhead inference (plain, non-quantized base only)."""
    for b in model.blocks:
        for name in ("q", "k", "v", "o"):
            m = getattr(b.attn, name)
            if isinstance(m, LoRALinear) and isinstance(m.base, nn.Linear):
                m.base.weight += m.scale * m.B @ m.A
                setattr(b.attn, name, m.base)
    return model


def trainable(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)


def finetune(model, train, val, steps, lr, B, T, device="cpu"):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    for s in range(steps):
        x, y = get_batch(train, B, T, device)
        loss = model(x, y)[1]
        opt.zero_grad(); loss.backward(); opt.step()
    return eval_loss(model, val, B, T, device, 20)


def spectrum(delta, ranks=(1, 4, 8, 16)):
    s = torch.linalg.svdvals(delta.float()); e = (s ** 2).cumsum(0) / (s ** 2).sum()
    return {r: e[min(r, len(e)) - 1].item() for r in ranks}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="out/gpt2.pt"); ap.add_argument("--data", default="data/input.txt")
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--r", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = load_ckpt(a.ckpt, dev); tok, _, _ = get_data(base.c.vocab_size, a.data)
    text = open(a.data, encoding="utf-8").read()[:200_000].upper()
    ids = torch.tensor(tok.encode(text), device=dev); n = int(0.9 * len(ids)); tr, va = ids[:n], ids[n:]
    T = min(128, base.c.block_size); B = 16
    print(f"task: adapt to UPPERCASE text.  base val loss {eval_loss(base, va, B, T, dev, 20):.3f}")

    full = copy.deepcopy(base); full.train()
    l_full = finetune(full, tr, va, a.steps, 1e-4, B, T, dev)
    print(f"full fine-tune : {trainable(full) / 1e6:6.3f}M trainable   val loss {l_full:.3f}")

    lo = apply_lora(copy.deepcopy(base), r=a.r, targets=("q", "v"))
    l_lo = finetune(lo, tr, va, a.steps, 1e-3, B, T, dev)
    print(f"LoRA r={a.r:<2}      : {trainable(lo) / 1e6:6.3f}M trainable   val loss {l_lo:.3f}")

    ql = apply_lora(copy.deepcopy(base), r=a.r, targets=("q", "v"), qlora=True)
    l_ql = finetune(ql, tr, va, a.steps, 1e-3, B, T, dev)
    print(f"QLoRA (NF4)    : {trainable(ql) / 1e6:6.3f}M trainable   val loss {l_ql:.3f}")

    merged = merge_lora(copy.deepcopy(lo))
    x, _ = get_batch(va, 2, 32, dev)
    print("merge exact    :", torch.allclose(lo(x)[0], merged(x)[0], atol=1e-4))

    print("\nWhy low-rank works: energy of the FULL fine-tune's weight change captured by its top-r singular directions")
    for name in ("q", "v"):
        d = getattr(full.blocks[0].attn, name).weight - getattr(base.blocks[0].attn, name).weight
        print(f"  layer0.{name}: ", {f"r={r}": f"{e:.0%}" for r, e in spectrum(d).items()})
    print("The update is far from full-rank: pre-trained weights already contain the features; fine-tuning only "
          "needs a few directions to re-weight them.")