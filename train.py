"""Pre-training. Single process:   python train.py --steps 2000
   DDP (data parallel):           torchrun --nproc_per_node=2 train.py --steps 2000
   FSDP / ZeRO-3 style sharding:  torchrun --nproc_per_node=2 train.py --fsdp   (GPUs)
   Options: --bf16 (mixed precision)  --gckpt (gradient checkpointing)  --pos rope  --kv_heads 2 (GQA)  --moe"""
import argparse, math, os, time
from dataclasses import asdict
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from gpt import GPT, GPTConfig
from data import get_data, get_batch, eval_loss


def full_state_dict(model, fsdp):
    if not fsdp:
        return (model.module if hasattr(model, "module") else model).state_dict()
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        return model.state_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/input.txt"); ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6); ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--kv_heads", type=int, default=0); ap.add_argument("--embd", type=int, default=384)
    ap.add_argument("--block", type=int, default=256); ap.add_argument("--pos", default="learned")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--moe", action="store_true"); ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--bf16", action="store_true"); ap.add_argument("--gckpt", action="store_true")
    ap.add_argument("--fsdp", action="store_true"); ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--out", default="out/gpt2.pt")
    a = ap.parse_args()

    ddp, cuda = "RANK" in os.environ, torch.cuda.is_available()
    if ddp:
        dist.init_process_group("nccl" if cuda else "gloo")
        rank, local = dist.get_rank(), int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank = local = 0
    device = f"cuda:{local}" if cuda else "cpu"
    if cuda: torch.cuda.set_device(device)
    torch.manual_seed(1337 + rank)

    tok, train, val = get_data(a.vocab, a.data)
    cfg = GPTConfig(vocab_size=a.vocab, block_size=a.block, n_layer=a.layers, n_head=a.heads,
                    n_kv_head=a.kv_heads or a.heads, n_embd=a.embd, pos=a.pos, window=a.window,
                    moe=a.moe, n_experts=a.experts, grad_ckpt=a.gckpt)
    model = GPT(cfg).to(device)
    if rank == 0: print(f"params: {model.num_params() / 1e6:.2f}M  config: {cfg}")
    if ddp:
        if a.fsdp:
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
            model = FSDP(model)                    # shards params + grads + optimizer state across ranks (ZeRO-3)
        else:
            model = DDP(model, device_ids=[local] if cuda else None)   # replicas; all-reduce gradients
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_at(s):
        if s < a.warmup: return a.lr * (s + 1) / a.warmup
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))

    t0, tokens = time.time(), 0
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            vl = eval_loss(model, val, a.bs, a.block, device, 10, a.bf16)
            if rank == 0: print(f"step {step:5d}  val loss {vl:.4f}  ppl {math.exp(vl):.1f}")
        if step == a.steps: break
        for g in opt.param_groups: g["lr"] = lr_at(step)
        x, y = get_batch(train, a.bs, a.block, device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=a.bf16):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        model.clip_grad_norm_(1.0) if a.fsdp and ddp else torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens += a.bs * a.block
        if rank == 0 and step % 50 == 0:
            mem = f"  peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if cuda else ""
            print(f"step {step:5d}  loss {loss.item():.4f}  {tokens / (time.time() - t0):.0f} tok/s{mem}")

    sd = full_state_dict(model, a.fsdp and ddp)
    if rank == 0:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        torch.save({"model": sd, "config": asdict(cfg)}, a.out)
        tok.save(a.out.replace(".pt", ".tok.pkl"))     # chat.py needs the tokenizer
        from inference import generate
        raw = model.module if hasattr(model, "module") else model
        out = generate(raw, torch.tensor([tok.encode("ROMEO:")], device=device), 120, 0.8, 40)
        print("\n" + tok.decode(out[0].tolist()))
    if ddp: dist.destroy_process_group()


if __name__ == "__main__":
    main()