"""Everything about RUNNING a trained model:

    generate()              text generation, with or without the KV cache
    speculative_generate()  draft model proposes, big model verifies (exact same output distribution)
    bench_prefill_decode()  why decode is slow (memory-bound) and prefill is fast (compute-bound)
    attention_scaling()     measure the O(n^2) cost of attention
    quant_demo()            INT8 / INT4 / NF4 accuracy vs size
    long_context_demo()     RoPE extension and its limits

For an easy command-line way to run a model, use chat.py.
"""
import argparse
import copy
import math
import time

import torch
import torch.nn.functional as F

from gpt import KVCache, causal_mask, load_ckpt
from data import get_data, eval_loss
from quant import quantize_model, model_bytes


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# =====================================================================================
# Generation
# =====================================================================================
def sample(logits, temperature=1.0, top_k=None, stats=None):
    """Pick the next token from logits of shape (batch, vocab).
    temperature=0 -> greedy. Higher temperature -> more random. top_k -> only consider the k most likely tokens."""
    if temperature == 0:
        token = logits.argmax(-1, keepdim=True)
    else:
        scaled = logits / temperature
        if top_k:
            kth_best = scaled.topk(top_k).values[:, [-1]]
            scaled = scaled.masked_fill(scaled < kth_best, float("-inf"))
        token = torch.multinomial(scaled.softmax(-1), 1)
    if stats is not None:                                  # remember how likely the chosen token was
        stats.setdefault("logp", []).append(F.log_softmax(logits.float(), -1).gather(1, token))
    return token


@torch.no_grad()
def generate(model, idx, max_new=100, temperature=1.0, top_k=None, use_cache=True, caches=None, stats=None):
    """Continue the token sequence idx (batch, tokens) by max_new tokens.

    use_cache=True : run the whole prompt once (PREFILL), then feed ONE new token per step (DECODE),
                     reusing stored keys/values. Fast.
    use_cache=False: re-run the entire sequence every step. Slow but simple - same result.
    caches         : pass pre-filled caches to skip re-processing a shared prefix (see serving.PrefixCache).
    """
    model.eval()
    window = model.c.block_size

    if use_cache:
        caches = caches if caches is not None else [KVCache() for _ in model.blocks]
        to_feed = idx[:, caches[0].length:]                # only the tokens not yet in the cache

    for _ in range(max_new):
        if use_cache:
            if caches[0].length + to_feed.size(1) > window:      # context full: restart cache on the recent half
                caches = [KVCache() for _ in model.blocks]
                to_feed = idx[:, -(window // 2):]
            logits = model(to_feed, caches=caches, last_only=True)[0][:, -1]
        else:
            logits = model(idx[:, -window:], last_only=True)[0][:, -1]

        next_token = sample(logits, temperature, top_k, stats)
        idx = torch.cat([idx, next_token], dim=1)
        to_feed = next_token
    return idx


def confidence(stats):
    """Geometric-mean probability of the generated tokens (1.0 = very sure). Useful for routing / cascades."""
    return torch.cat(stats["logp"], dim=1).mean(dim=1).exp()


# =====================================================================================
# Speculative decoding
# =====================================================================================
@torch.no_grad()
def _draft_tokens(draft, tokens, k, temperature):
    """The small model proposes k tokens one by one. Returns the proposals and its probabilities for each."""
    proposals, draft_probs = [], []
    for _ in range(k):
        probs = (draft(tokens, last_only=True)[0][:, -1] / temperature).softmax(-1)
        token = torch.multinomial(probs, 1)
        proposals.append(token.item())
        draft_probs.append(probs[0])
        tokens = torch.cat([tokens, token], dim=1)
    return proposals, draft_probs


def _verify(proposals, draft_probs, target_probs):
    """Accept/reject the proposals using the big model's probabilities (target_probs has k+1 rows).

    For each proposed token t:  accept with probability min(1, p_target(t) / p_draft(t)).
    On the first rejection, resample from the leftover distribution max(p_target - p_draft, 0), then stop.
    If everything is accepted, take one free bonus token from the target.
    This rule makes the final tokens distributed EXACTLY like sampling from the big model alone.
    Returns (new_tokens, number_accepted).
    """
    new_tokens = []
    for i, token in enumerate(proposals):
        p, q = target_probs[i], draft_probs[i]
        if torch.rand(()) < min(1.0, (p[token] / q[token]).item()):
            new_tokens.append(token)
        else:
            leftover = (p - q).clamp(min=0)
            leftover = leftover / leftover.sum() if leftover.sum() > 0 else p
            new_tokens.append(torch.multinomial(leftover, 1).item())
            return new_tokens, i
    new_tokens.append(torch.multinomial(target_probs[len(proposals)], 1).item())
    return new_tokens, len(proposals)


@torch.no_grad()
def speculative_generate(target, draft, idx, max_new=64, k=4, temperature=1.0):
    """Faster sampling from `target` using a cheaper `draft` model. Returns (tokens, acceptance_rate).
    The big model checks all k drafted tokens in ONE forward pass instead of k separate ones."""
    target.eval(); draft.eval()
    window, start_len, out = target.c.block_size, idx.size(1), idx
    proposed_total = accepted_total = 0

    while out.size(1) - start_len < max_new:
        n = out.size(1)
        k_now = min(k, window - n - 1)
        if k_now < 1:
            break
        proposals, draft_probs = _draft_tokens(draft, out, k_now, temperature)
        candidate = torch.cat([out, torch.tensor([proposals], device=out.device)], dim=1)
        target_probs = (target(candidate)[0][0, n - 1:] / temperature).softmax(-1)   # (k_now+1, vocab)

        new_tokens, n_accepted = _verify(proposals, draft_probs, target_probs)
        proposed_total += k_now
        accepted_total += n_accepted
        out = torch.cat([out, torch.tensor([new_tokens], device=out.device)], dim=1)

    return out[:, : start_len + max_new], accepted_total / max(proposed_total, 1)


@torch.no_grad()
def spec_exactness(target, draft, prompt, n=2000, k=3):
    """Empirical proof: the first token from speculative decoding follows the target's distribution.
    Compares total-variation distance to the true distribution for speculative vs plain sampling."""
    true_probs = target(prompt)[0][0, -1].softmax(-1)
    spec_counts, plain_counts = torch.zeros_like(true_probs), torch.zeros_like(true_probs)
    for _ in range(n):
        spec_counts[speculative_generate(target, draft, prompt, 1, k)[0][0, prompt.size(1)]] += 1
        plain_counts[torch.multinomial(true_probs, 1)] += 1
    tv = lambda counts: 0.5 * (counts / n - true_probs).abs().sum().item()
    print(f"TV(speculative, target)={tv(spec_counts):.3f}   TV(plain sampling, target)={tv(plain_counts):.3f}"
          "   (similar => speculative decoding is exact)")


# =====================================================================================
# Experiments
# =====================================================================================
@torch.no_grad()
def bench_prefill_decode(model, prompt_len=256, new_tokens=64, batch=1):
    """Time the two phases of generation separately."""
    model.eval()
    prompt = torch.randint(0, model.c.vocab_size, (batch, prompt_len))
    caches = [KVCache() for _ in model.blocks]

    sync(); t0 = time.perf_counter()
    logits = model(prompt, caches=caches, last_only=True)[0]                      # PREFILL: whole prompt at once
    sync(); prefill_time = time.perf_counter() - t0                               # = time to first token

    token = logits[:, -1].argmax(-1, keepdim=True)
    t0 = time.perf_counter()
    for _ in range(new_tokens):                                                   # DECODE: one token per step
        token = model(token, caches=caches, last_only=True)[0][:, -1].argmax(-1, keepdim=True)
    sync(); decode_time = time.perf_counter() - t0

    print(f"prefill : {batch * prompt_len / prefill_time:9.0f} tok/s  (time-to-first-token {prefill_time * 1e3:.1f} ms)"
          f"  - processes {prompt_len} tokens in parallel")
    print(f"decode  : {batch * new_tokens / decode_time:9.0f} tok/s  ({decode_time / new_tokens * 1e3:.2f} ms/token)"
          "  - strictly one token per step")
    print(f"KV cache after {prompt_len + new_tokens} tokens: {sum(c.nbytes() for c in caches) / 1e6:.2f} MB")
    print(f"FLOPs per byte of weights read: prefill ~{prompt_len * batch}, decode ~{batch}. GPUs need roughly 100+ to be "
          "compute-bound, so decode is limited by memory bandwidth, not math.")


@torch.no_grad()
def attention_scaling(lengths=(128, 256, 512, 1024, 2048, 4096), heads=4, head_dim=64):
    """Time attention as the sequence doubles. The score matrix is n x n, so time grows ~4x per doubling."""
    print(f"{'n':>6} {'manual ms':>10} {'vs prev':>8} {'fused ms':>9} {'score matrix MB':>16}")
    prev = None
    for n in lengths:
        q, k, v = (torch.randn(1, heads, n, head_dim) for _ in range(3))
        def manual():
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
            scores = scores.masked_fill(~causal_mask(n, n, "cpu"), float("-inf"))
            return scores.softmax(-1) @ v
        fused = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
        times = []
        for fn in (manual, fused):
            fn(); sync(); t0 = time.perf_counter(); fn(); sync()
            times.append((time.perf_counter() - t0) * 1e3)
        ratio = f"{times[0] / prev:.1f}x" if prev else "-"
        print(f"{n:>6} {times[0]:>10.1f} {ratio:>8} {times[1]:>9.1f} {heads * n * n * 4 / 1e6:>16.1f}")
        prev = times[0]
    print("The fused kernel computes the same result without ever storing the n x n matrix.")


def quant_demo(model, val, device="cpu", T=128):
    T = min(T, model.c.block_size)
    base = eval_loss(model, val, 8, T, device, 30)
    print(f"{'mode':>6} {'size MB':>9} {'val loss':>9} {'perplexity':>11}")
    print(f"{'fp16':>6} {model_bytes(model) / 1e6:>9.2f} {base:>9.4f} {math.exp(base):>11.2f}")
    for mode in ("int8", "int4", "nf4"):
        quantized = quantize_model(copy.deepcopy(model), mode)
        torch.manual_seed(0)
        loss = eval_loss(quantized, val, 8, T, device, 30)
        print(f"{mode:>6} {model_bytes(quantized) / 1e6:>9.2f} {loss:>9.4f} {math.exp(loss):>11.2f}")


def long_context_demo(model, val, device="cpu"):
    T = model.c.block_size
    print(f"trained context length = {T}")
    if model.c.pos != "rope":
        try:
            eval_loss(model, val, 4, 2 * T, device, 1)
        except Exception as e:
            print(f"learned positions at {2 * T}: FAILS ({type(e).__name__}) - no embedding exists for unseen positions")
        return
    print(f"{'setting':<40}{'val loss':>9}")
    print(f"{'inside trained range (T)':<40}{eval_loss(model, val, 4, T, device, 10):>9.3f}")
    for scale, label in ((1.0, "RoPE extrapolate, no scaling"), (2.0, "RoPE + position interpolation x2")):
        extended = copy.deepcopy(model)
        extended.extend_context(2 * T, scale)
        print(f"{label + ' @ 2T':<40}{eval_loss(extended, val, 4, 2 * T, device, 10):>9.3f}")
    print("Limits: interpolation trades position resolution for reach; compute is still O(n^2); KV memory grows "
          "linearly; models also use the middle of long prompts poorly.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["bench", "scaling", "quant", "spec", "long", "all"])
    ap.add_argument("--ckpt", default="out/gpt2.pt")
    ap.add_argument("--draft", default="out/draft.pt")
    ap.add_argument("--data", default="data/input.txt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.what in ("scaling", "all"):
        attention_scaling()
    if args.what != "scaling":
        model = load_ckpt(args.ckpt, device)
        tok, _, val = get_data(model.c.vocab_size, args.data)
        if args.what in ("bench", "all"):
            bench_prefill_decode(model, min(256, model.c.block_size - 70))
        if args.what in ("quant", "all"):
            quant_demo(model, val, device)
        if args.what in ("long", "all"):
            long_context_demo(model, val, device)
        if args.what in ("spec", "all"):
            draft = load_ckpt(args.draft, device)
            prompt = torch.tensor([tok.encode("ROMEO:")], device=device)
            t0 = time.perf_counter()
            out, acceptance = speculative_generate(model, draft, prompt, 80, 4)
            print(f"speculative decoding: acceptance rate {acceptance:.2f} ({time.perf_counter() - t0:.1f}s)")
            print(tok.decode(out[0].tolist()))
            spec_exactness(model, draft, prompt)