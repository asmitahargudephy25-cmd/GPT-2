"""Scaling laws / compute-optimal training (Chinchilla) in miniature.
   For each compute budget C (FLOPs ~ 6*N*D) train several model sizes with D = C/(6N) tokens, find the size with the
   lowest loss (the compute-optimal N*), and compare D*/N* with Chinchilla's ~20 tokens per parameter.
   python scaling.py --data data/input.txt            (use --budgets 3e11 1e12 for a quick run)"""
import argparse, math
import torch
from gpt import GPT, GPTConfig
from data import get_data, get_batch, eval_loss

SIZES = [(2, 2, 64), (3, 3, 96), (4, 4, 128), (6, 6, 192)]          # (layers, heads, embd)


def train_for(steps, cfg, train, val, B, T, dev="cpu"):
    torch.manual_seed(0); m = GPT(cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    for s in range(steps):
        lr = 1e-3 * min(1, (s + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        for g in opt.param_groups: g["lr"] = lr
        x, y = get_batch(train, B, T, dev); loss = m(x, y)[1]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m.num_params(), eval_loss(m, val, B, T, dev, 20)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/input.txt"); ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--budgets", type=float, nargs="+", default=[5e11, 2e12]); ap.add_argument("--T", type=int, default=64)
    a = ap.parse_args(); B = 16
    tok, tr, va = get_data(a.vocab, a.data)
    for C in a.budgets:
        print(f"\ncompute budget C = {C:.0e} FLOPs")
        best = None
        for L, H, E in SIZES:
            cfg = GPTConfig(vocab_size=a.vocab, block_size=a.T, n_layer=L, n_head=H, n_embd=E)
            N = GPT(cfg).num_params(); steps = int(C / (6 * N * B * a.T))
            if steps < 20: continue
            N, loss = train_for(steps, cfg, tr, va, B, a.T); D = steps * B * a.T
            print(f"  N={N / 1e6:5.2f}M  D={D / 1e6:6.2f}M tokens (D/N={D / N:6.1f})  val loss {loss:.3f}")
            best = min(best or (9e9,), (loss, N, D))
        if best: print(f"  => compute-optimal here: N*={best[1] / 1e6:.2f}M, D*/N*={best[2] / best[1]:.0f}  (Chinchilla: ~20 tokens/param)")
    print("\nChinchilla rule of thumb: N* ~ sqrt(C/120), D* ~ 20 N*")
    for C in (1e18, 1e21, 1e24):
        n = math.sqrt(C / 120); print(f"  C={C:.0e}: N*={n / 1e9:8.2f}B params, D*={20 * n / 1e9:9.1f}B tokens")