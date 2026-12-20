"""Serving-side ideas as small runnable toys.   python serving.py

  1. BlockPool / PagedSeq    PagedAttention memory: KV cache stored in fixed-size blocks, shared between sequences
  2. blockwise_attention     the online-softmax loop behind FlashAttention and PagedAttention
  3. simulate                static vs continuous batching
  4. PrefixCache             reuse the KV cache of a shared prompt prefix
  5. SemanticCache           reuse answers to near-duplicate questions
  6. cascade                 try a cheap model first, escalate only when unsure
"""
import math
import random
from collections import OrderedDict

import torch

from gpt import KVCache


# =====================================================================================
# 1. Paged KV memory
# =====================================================================================
class BlockPool:
    """A pool of fixed-size KV blocks. Instead of reserving one huge contiguous buffer per request (wasting memory
    for unused length), each sequence owns a list of block ids - its 'block table'."""

    def __init__(self, n_blocks, block_size, n_kv_heads, head_dim):
        self.keys = torch.zeros(n_blocks, block_size, n_kv_heads, head_dim)
        self.values = torch.zeros_like(self.keys)
        self.block_size = block_size
        self.free_blocks = list(range(n_blocks))
        self.ref_count = [0] * n_blocks              # how many sequences point at each block

    def allocate(self):
        if not self.free_blocks:
            raise MemoryError("out of KV blocks (a real scheduler would queue or preempt a request here)")
        block = self.free_blocks.pop()
        self.ref_count[block] = 1
        return block

    def release(self, block):
        self.ref_count[block] -= 1
        if self.ref_count[block] == 0:
            self.free_blocks.append(block)


class PagedSeq:
    """One sequence's KV cache, stored as blocks in a shared pool."""

    def __init__(self, pool):
        self.pool, self.blocks, self.length = pool, [], 0

    def append(self, keys, values):                   # keys/values: (n_tokens, n_kv_heads, head_dim)
        pool = self.pool
        for i in range(keys.size(0)):
            slot = self.length % pool.block_size
            if slot == 0:                              # current block is full (or none yet): grab a new one
                self.blocks.append(pool.allocate())
            elif pool.ref_count[self.blocks[-1]] > 1:  # copy-on-write: don't scribble on a block another sequence shares
                old = self.blocks[-1]
                new = pool.allocate()
                pool.keys[new], pool.values[new] = pool.keys[old].clone(), pool.values[old].clone()
                pool.release(old)
                self.blocks[-1] = new
            block = self.blocks[-1]
            pool.keys[block, slot], pool.values[block, slot] = keys[i], values[i]
            self.length += 1

    def fork(self):
        """New sequence that SHARES all existing blocks (e.g. several samples from the same prompt). No copying."""
        child = PagedSeq(self.pool)
        child.blocks, child.length = list(self.blocks), self.length
        for block in self.blocks:
            self.pool.ref_count[block] += 1
        return child

    def free(self):
        for block in self.blocks:
            self.pool.release(block)
        self.blocks, self.length = [], 0

    def kv_blocks(self, head=0):
        """Yield (K, V) for each block, trimmed to the tokens actually stored."""
        pool, remaining, out = self.pool, self.length, []
        for block in self.blocks:
            n = min(pool.block_size, remaining)
            out.append((pool.keys[block, :n, head], pool.values[block, :n, head]))
            remaining -= n
        return out


# =====================================================================================
# 2. Online-softmax attention (FlashAttention's trick)
# =====================================================================================
def blockwise_attention(q, kv_blocks):
    """Attention for ONE query vector, visiting K/V one block at a time.

    Plain attention needs all scores at once to normalise the softmax. Instead we keep running statistics:
      max_so_far, denominator, weighted_sum  - and rescale them whenever a bigger score appears.
    The answer equals softmax(qK^T/sqrt(d)) V exactly; only the memory access pattern changes."""
    head_dim = q.numel()
    max_so_far = torch.tensor(float("-inf"))
    denominator = torch.tensor(0.0)
    weighted_sum = torch.zeros(head_dim)
    for K, V in kv_blocks:
        scores = (K @ q) / math.sqrt(head_dim)
        new_max = torch.maximum(max_so_far, scores.max())
        rescale_old = torch.exp(max_so_far - new_max)            # shrink what we accumulated under the old max
        weights = torch.exp(scores - new_max)
        denominator = denominator * rescale_old + weights.sum()
        weighted_sum = weighted_sum * rescale_old + weights @ V
        max_so_far = new_max
    return weighted_sum / denominator


# =====================================================================================
# 3. Continuous batching
# =====================================================================================
def simulate(requests, max_batch=8, continuous=True):
    """requests: list of (arrival_step, output_tokens). One decode step takes one time unit regardless of how many
    sequences are in the batch (decode is memory-bound: weights are read once for everyone).

    static     : wait until the whole batch finishes before admitting new requests
    continuous : finished sequences leave immediately and waiting ones take their slot
    Returns (tokens produced per step, mean request latency)."""
    pending = sorted(requests)
    time, next_req = 0, 0
    waiting, active, latencies, tokens_made = [], [], [], 0

    while next_req < len(pending) or waiting or active:
        while next_req < len(pending) and pending[next_req][0] <= time:      # new arrivals join the queue
            waiting.append(pending[next_req]); next_req += 1
        if continuous or not active:                                          # admit into free slots
            while waiting and len(active) < max_batch:
                arrival, n_tokens = waiting.pop(0)
                active.append([arrival, n_tokens])
        if not active:                                                        # idle: jump to next arrival
            time = pending[next_req][0]
            continue

        time += 1                                                             # one decode step for the batch
        tokens_made += len(active)
        for req in active:
            req[1] -= 1
        latencies += [time - req[0] for req in active if req[1] == 0]
        active = [req for req in active if req[1] > 0]

    return tokens_made / time, sum(latencies) / len(latencies)


# =====================================================================================
# 4. Prefix cache
# =====================================================================================
class PrefixCache:
    """Many requests share a long prefix (system prompt, few-shot examples, a document). Prefill it once,
    keep its KV cache, and give later requests a copy so they only process their own new tokens.
    Use with:  generate(model, full_prompt, caches=prefix_cache.get(prefix_tokens))"""

    def __init__(self, model, capacity=8):
        self.model, self.capacity = model, capacity
        self.store = OrderedDict()                    # prefix tokens -> per-layer KV caches (LRU order)
        self.hits = self.misses = 0

    @torch.no_grad()
    def get(self, prefix_tokens):
        if prefix_tokens in self.store:
            self.store.move_to_end(prefix_tokens)
            self.hits += 1
        else:
            self.misses += 1
            caches = [KVCache() for _ in self.model.blocks]
            self.model(torch.tensor([prefix_tokens]), caches=caches, last_only=True)     # the expensive part, done once
            self.store[prefix_tokens] = caches
            if len(self.store) > self.capacity:
                self.store.popitem(last=False)         # evict least recently used
        return [c.clone() for c in self.store[prefix_tokens]]


# =====================================================================================
# 5. Semantic cache
# =====================================================================================
class SemanticCache:
    """If a new question is very close (in embedding space) to one we've answered, return the stored answer.
    Cheap, but a too-low threshold returns WRONG answers. Keep it high, scope it per user/tenant, and never cache
    personalised or time-sensitive answers."""

    def __init__(self, embedder, threshold=0.8):
        self.embedder, self.threshold = embedder, threshold
        self.keys, self.answers = [], []

    def get(self, question):
        if not self.keys:
            return None
        q = self.embedder.embed([question])[0]
        sims = [float(key @ q) for key in self.keys]
        best = max(range(len(sims)), key=sims.__getitem__)
        return self.answers[best] if sims[best] >= self.threshold else None

    def put(self, question, answer):
        self.keys.append(self.embedder.embed([question])[0])
        self.answers.append(answer)


# =====================================================================================
# 6. Model cascade / routing
# =====================================================================================
def cascade(tiers, prompt, threshold=0.7):
    """tiers: [(name, cost, fn)] ordered cheapest first; fn(prompt) -> (answer, confidence 0..1).
    Stop at the first tier that is confident enough; the last tier always answers.
    Confidence can come from token probabilities (inference.confidence), self-consistency, a verifier, or a router."""
    spent = 0.0
    for i, (name, cost, fn) in enumerate(tiers):
        answer, conf = fn(prompt)
        spent += cost                                   # every tier that ran costs money
        if conf >= threshold or i == len(tiers) - 1:
            return answer, name, spent


# =====================================================================================
if __name__ == "__main__":
    torch.manual_seed(0); random.seed(0)

    pool = BlockPool(n_blocks=64, block_size=4, n_kv_heads=1, head_dim=16)
    seq = PagedSeq(pool)
    K, V = torch.randn(11, 1, 16), torch.randn(11, 1, 16)
    seq.append(K, V)
    q = torch.randn(16)
    dense = torch.softmax(K[:, 0] @ q / 4, dim=0) @ V[:, 0]
    print("blockwise (paged) attention == normal attention:",
          torch.allclose(blockwise_attention(q, seq.kv_blocks()), dense, atol=1e-5))

    child = seq.fork()
    child.append(torch.randn(3, 1, 16), torch.randn(3, 1, 16))
    print(f"fork: parent {len(seq.blocks)} blocks, child {len(child.blocks)} blocks, pool uses {64 - len(pool.free_blocks)}"
          f" (7 without sharing); parent data untouched:",
          torch.equal(torch.cat([k for k, _ in seq.kv_blocks()]), K[:, 0]))
    seq.free(); child.free()
    print("all blocks returned to pool:", len(pool.free_blocks) == 64)

    requests = [(random.randint(0, 200), random.choice([5, 10, 20, 80])) for _ in range(120)]
    for name, continuous in (("static", False), ("continuous", True)):
        tps, latency = simulate(requests, 8, continuous)
        print(f"{name:<11} batching: {tps:5.2f} tokens/step, mean latency {latency:6.1f} steps")

    from gpt import GPT, GPTConfig
    from inference import generate
    model = GPT(GPTConfig(vocab_size=100, block_size=64, n_layer=2, n_head=2, n_embd=32)).eval()
    system_prompt = tuple(random.randrange(100) for _ in range(30))
    prefix_cache = PrefixCache(model)
    for _ in range(3):
        caches = prefix_cache.get(system_prompt)
        full_prompt = torch.tensor([list(system_prompt) + [1, 2, 3]])
        out = generate(model, full_prompt, 5, temperature=0, caches=caches)
    print(f"prefix cache hits/misses: {prefix_cache.hits}/{prefix_cache.misses};  same output as without cache:",
          torch.equal(out, generate(model, full_prompt, 5, temperature=0)))

    from rag import HashEmbedder
    cache = SemanticCache(HashEmbedder(), 0.7)
    cache.put("how do I reset my password", "Settings > Security > Reset.")
    print("semantic cache:", cache.get("how can I reset my password"), "|", cache.get("what is the capital of france"))

    small = lambda p: ("small-answer", 0.9 if len(p) < 20 else 0.3)
    big = lambda p: ("big-answer", 1.0)
    for p in ("2+2?", "explain the proof of the central limit theorem in detail"):
        print(f"cascade {p[:25]!r:<28}->", cascade([("small", 1, small), ("big", 20, big)], p))