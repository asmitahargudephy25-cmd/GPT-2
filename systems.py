"""Back-of-envelope systems maths: KV-cache size, ZeRO memory, tensor/pipeline parallelism, latency-throughput-cost.
   python systems.py"""
import torch
from gpt import GPTConfig


def kv_cache_bytes(c: GPTConfig, seq, batch=1, bytes_per=2):
    """2 (K and V) x layers x kv_heads x head_dim x tokens x batch x bytes.  GQA/MQA shrink n_kv_head."""
    return 2 * c.n_layer * c.n_kv_head * (c.n_embd // c.n_head) * seq * batch * bytes_per


def zero_gb(params, gpus, stage, K=12):
    """Mixed-precision Adam: 2B params + 2B grads + K=12B optimizer (fp32 master, m, v) per parameter.
    ZeRO-1 shards optimizer, -2 also grads, -3 also params (=FSDP full shard)."""
    p, g, o = 2 * params, 2 * params, K * params
    if stage >= 1: o /= gpus
    if stage >= 2: g /= gpus
    if stage >= 3: p /= gpus
    return (p + g + o) / 1e9


def tensor_parallel_mlp_demo(C=16, shards=2):
    """Megatron split: W1 by COLUMNS, W2 by ROWS. GELU is elementwise so each shard works alone; one all-reduce (sum) at the end."""
    torch.manual_seed(0); x = torch.randn(4, C); W1, W2 = torch.randn(C, 4 * C), torch.randn(4 * C, C)
    full = torch.nn.functional.gelu(x @ W1) @ W2
    parts = [torch.nn.functional.gelu(x @ a) @ b for a, b in zip(W1.chunk(shards, 1), W2.chunk(shards, 0))]
    return torch.allclose(full, sum(parts), atol=1e-4)       # sum(parts) == all-reduce


def pipeline_bubble(stages, microbatches): return (stages - 1) / (microbatches + stages - 1)


def cost_per_million(gpu_usd_per_hr, tokens_per_sec): return gpu_usd_per_hr / 3600 / tokens_per_sec * 1e6


if __name__ == "__main__":
    c = GPTConfig(vocab_size=50000, block_size=4096, n_layer=32, n_head=32, n_embd=4096)
    print("KV cache for a 7B-ish model, 4096 tokens, fp16:")
    for kv in (32, 8, 1):
        c.n_kv_head = kv; print(f"  n_kv_head={kv:>2}: {kv_cache_bytes(c, 4096) / 1e9:6.2f} GB per sequence"
                                f"   ({'MHA' if kv == 32 else 'GQA' if kv > 1 else 'MQA'}) -> batch 32 = {kv_cache_bytes(c, 4096, 32) / 1e9:6.1f} GB")
    print("\nTraining memory for a 7B model (GB per GPU, 8 GPUs, excludes activations):")
    for st in (0, 1, 2, 3): print(f"  ZeRO-{st}" if st else "  DDP    ", f"{zero_gb(7e9, 8, st):7.1f}")
    print("\ntensor-parallel MLP == full MLP:", tensor_parallel_mlp_demo())
    print("pipeline bubble fraction, 4 stages:", {m: f"{pipeline_bubble(4, m):.0%}" for m in (1, 4, 16, 64)}, "(more microbatches => smaller bubble)")
    print("\n$/1M output tokens on a $2.5/hr GPU:", {f"{t} tok/s": f"${cost_per_million(2.5, t):.2f}" for t in (50, 500, 5000)},
          "\n=> batching raises tokens/s per GPU (throughput) but each user waits longer (latency / time-per-token). Tune the trade-off.")