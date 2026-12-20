"""GPT-2 from scratch, with optional modern upgrades (all switched on by config):

    learned positions -> RoPE (+ position interpolation)      cfg.pos = "rope", cfg.rope_scale
    multi-head attn   -> grouped-query / multi-query attn     cfg.n_kv_head < cfg.n_head
    dense MLP         -> mixture of experts                   cfg.moe = True
    full attention    -> sliding-window attention             cfg.window = 128
    plus: KV cache, fused (flash) attention, gradient checkpointing

Reading order: GPTConfig -> Attention -> MLP -> Block -> GPT. Everything else is a helper.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 256        # max context length
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 0           # 0 -> same as n_head (normal attention); fewer -> GQA; 1 -> MQA
    n_embd: int = 384
    pos: str = "learned"         # "learned" (GPT-2) or "rope"
    rope_scale: float = 1.0      # >1 squeezes positions to reach longer contexts
    window: int = 0              # >0 -> each token sees only the last `window` tokens
    moe: bool = False
    n_experts: int = 4
    top_k: int = 2               # experts used per token
    aux_coef: float = 0.01       # weight of the MoE load-balancing loss
    flash: bool = True           # use torch's fused attention kernel
    grad_ckpt: bool = False      # recompute activations in backward to save memory

    def __post_init__(self):
        self.n_kv_head = self.n_kv_head or self.n_head


# =====================================================================================
# KV cache
# =====================================================================================
class KVCache:
    """Remembers every past token's Key and Value for ONE layer, so decoding never recomputes them.
    Shape of each: (batch, n_kv_head, tokens_so_far, head_dim). Memory grows linearly with context."""

    def __init__(self):
        self.k = None
        self.v = None

    @property
    def length(self):
        return 0 if self.k is None else self.k.size(2)

    def update(self, new_k, new_v):
        """Append this step's keys/values and return everything seen so far."""
        self.k = new_k if self.k is None else torch.cat([self.k, new_k], dim=2)
        self.v = new_v if self.v is None else torch.cat([self.v, new_v], dim=2)
        return self.k, self.v

    def clone(self):
        """Cheap copy (update() creates new tensors instead of editing, so sharing is safe)."""
        other = KVCache()
        other.k, other.v = self.k, self.v
        return other

    def nbytes(self):
        return 0 if self.k is None else (self.k.numel() + self.v.numel()) * self.k.element_size()


# =====================================================================================
# Position helpers
# =====================================================================================
def rope_cache(head_dim, max_len, base=10000.0, scale=1.0):
    """RoPE rotates each (even, odd) pair of query/key dims by an angle proportional to token position.
    Returns cos/sin tables of shape (max_len, head_dim/2)."""
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_len).float() / scale     # scale>1 = position interpolation
    angles = torch.outer(positions, freqs)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """x: (batch, heads, tokens, head_dim). Rotate every dim pair (x1, x2) by its angle."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return rotated.flatten(-2)


def causal_mask(n_queries, n_keys, device, window=0):
    """True where attention is allowed. Query i is at absolute position (n_keys - n_queries + i);
    it may see keys at or before that position (and, with a window, only the last `window` of them)."""
    offset = n_keys - n_queries
    allowed = torch.ones(n_queries, n_keys, dtype=torch.bool, device=device).tril(offset)
    if window:
        too_old = torch.ones(n_queries, n_keys, dtype=torch.bool, device=device).tril(offset - window)
        allowed &= ~too_old
    return allowed


# =====================================================================================
# Transformer pieces
# =====================================================================================
class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_head % cfg.n_kv_head == 0, "n_head must be a multiple of n_kv_head"
        self.n_heads, self.n_kv_heads = cfg.n_head, cfg.n_kv_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.use_rope, self.use_flash, self.window = cfg.pos == "rope", cfg.flash, cfg.window
        # Query / Key / Value / Output projections. With GQA, K and V have fewer heads than Q.
        self.q = nn.Linear(cfg.n_embd, self.n_heads * self.head_dim, bias=False)
        self.k = nn.Linear(cfg.n_embd, self.n_kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(cfg.n_embd, self.n_kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def split_heads(self, x, n_heads):
        batch, tokens, _ = x.shape
        return x.view(batch, tokens, n_heads, self.head_dim).transpose(1, 2)   # (B, heads, T, head_dim)

    def forward(self, x, rope=None, cache=None):
        batch, tokens, dim = x.shape

        # 1) project to queries, keys, values and split into heads
        q = self.split_heads(self.q(x), self.n_heads)
        k = self.split_heads(self.k(x), self.n_kv_heads)
        v = self.split_heads(self.v(x), self.n_kv_heads)

        # 2) RoPE: rotate q and k by their absolute positions (offset by what is already cached)
        if self.use_rope:
            start = 0 if cache is None else cache.length
            cos, sin = rope[0][start:start + tokens], rope[1][start:start + tokens]
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # 3) KV cache: store the new k/v, then attend over ALL past + current tokens
        if cache is not None:
            k, v = cache.update(k, v)

        # 4) GQA: each K/V head is shared by several query heads, so repeat it to match
        if self.n_kv_heads != self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)

        # 5) attention itself, 6) merge heads back and project out
        out = self.attend(q, k, v)
        return self.o(out.transpose(1, 2).reshape(batch, tokens, dim))

    def attend(self, q, k, v):
        n_q, n_k = q.size(2), k.size(2)
        # A mask is needed for multi-token inputs (causality) or when using a sliding window.
        mask = causal_mask(n_q, n_k, q.device, self.window) if (n_q > 1 or self.window) else None

        if self.use_flash:       # fused kernel: same maths, never materialises the n x n score matrix
            if mask is not None and n_q == n_k and not self.window:
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        # Textbook version: softmax(Q K^T / sqrt(d)) V  -- the (n_q x n_k) matrix is why cost is O(n^2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        return scores.softmax(dim=-1) @ v


class MLP(nn.Module):
    """Per-token feed-forward network: expand 4x, GELU, project back."""
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class MoE(nn.Module):
    """Mixture of experts: a router picks the top-k MLPs for each token and blends their outputs.
    Also computes a load-balancing loss that is 1.0 when tokens are spread evenly across experts."""
    def __init__(self, cfg):
        super().__init__()
        self.n_experts, self.top_k = cfg.n_experts, cfg.top_k
        self.router = nn.Linear(cfg.n_embd, self.n_experts, bias=False)
        self.experts = nn.ModuleList(MLP(cfg) for _ in range(self.n_experts))
        self.aux = torch.zeros(())          # filled in on every forward pass

    def forward(self, x):
        batch, tokens, dim = x.shape
        flat = x.reshape(-1, dim)                                        # (N, dim): one row per token
        probs = self.router(flat).float().softmax(dim=-1)                # (N, n_experts)
        weights, chosen = probs.topk(self.top_k, dim=-1)                 # best experts per token
        weights = weights / weights.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token_ids, slot = (chosen == e).nonzero(as_tuple=True)       # tokens routed to expert e
            if token_ids.numel():
                result = expert(flat[token_ids]) * weights[token_ids, slot, None]
                out.index_add_(0, token_ids, result.to(out.dtype))

        # load balancing: (fraction of tokens sent to e) x (mean router prob of e), summed
        fraction = F.one_hot(chosen, self.n_experts).float().sum(1).mean(0) / self.top_k
        self.aux = self.n_experts * (fraction * probs.mean(0)).sum()
        return out.view(batch, tokens, dim)


class Block(nn.Module):
    """One transformer layer: attention then MLP, each with a residual connection."""
    def __init__(self, cfg):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.n_embd), nn.LayerNorm(cfg.n_embd)
        self.attn = Attention(cfg)
        self.mlp = MoE(cfg) if cfg.moe else MLP(cfg)

    def forward(self, x, rope=None, cache=None):
        x = x + self.attn(self.ln1(x), rope, cache)
        return x + self.mlp(self.ln2(x))


# =====================================================================================
# The model
# =====================================================================================
class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert not (cfg.moe and cfg.grad_ckpt), "MoE aux loss + checkpoint recompute is not supported here"
        self.c = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)                       # token embeddings
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == "learned" else None
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.wte.weight                                        # weight tying

        if cfg.pos == "rope":
            cos, sin = rope_cache(cfg.n_embd // cfg.n_head, cfg.block_size, scale=cfg.rope_scale)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():          # GPT-2 trick: smaller init on residual outputs
            if name.endswith("o.weight") or name.endswith("proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, 0.0, 0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def extend_context(self, new_len, scale=1.0):
        """RoPE only: allow longer inputs. scale>1 = position interpolation (squeeze positions into trained range)."""
        if self.c.pos != "rope":
            raise ValueError("learned absolute positions cannot extend past block_size")
        device = self.cos.device
        self.c.block_size, self.c.rope_scale = new_len, scale
        cos, sin = rope_cache(self.c.n_embd // self.c.n_head, new_len, scale=scale)
        self.cos, self.sin = cos.to(device), sin.to(device)

    def forward(self, idx, targets=None, caches=None, last_only=False):
        """idx: (batch, tokens) of token ids.
        targets: if given, also return the training loss.
        caches: list of KVCache (one per layer) for fast decoding.
        last_only: only return logits for the final position (all you need when generating)."""
        batch, tokens = idx.shape
        past = 0 if caches is None else caches[0].length
        assert past + tokens <= self.c.block_size, f"sequence {past + tokens} > block_size {self.c.block_size}"

        x = self.wte(idx)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(past, past + tokens, device=idx.device))
        rope = (self.cos, self.sin) if self.c.pos == "rope" else None

        for i, block in enumerate(self.blocks):
            if self.c.grad_ckpt and self.training and caches is None:
                x = checkpoint(block, x, rope, None, use_reentrant=False)
            else:
                x = block(x, rope, None if caches is None else caches[i])

        x = self.ln_f(x)
        if last_only:
            x = x[:, -1:]
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
            if self.c.moe:
                loss = loss + self.c.aux_coef * sum(b.mlp.aux for b in self.blocks)
        return logits, loss


def load_ckpt(path, device="cpu"):
    """Load a model saved by train.py."""
    ck = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()