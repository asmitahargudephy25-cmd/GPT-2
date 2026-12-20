"""Data utilities: TinyShakespeare download, BPE tokenization (cached), batching, eval loss."""
import os, urllib.request
import torch
from tokenizer import BPE

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text(path="data/input.txt"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path)
    return open(path, encoding="utf-8").read()


def get_data(vocab_size=512, path="data/input.txt"):
    stem = os.path.splitext(os.path.basename(path))[0]
    tp, dp = f"data/{stem}_bpe{vocab_size}.pkl", f"data/{stem}_tokens{vocab_size}.pt"
    os.makedirs("data", exist_ok=True)
    text = load_text(path)
    if os.path.exists(tp) and os.path.exists(dp):
        tok, ids = BPE.load(tp), torch.load(dp)
    else:
        tok = BPE(); tok.train(text[:300_000], vocab_size); tok.save(tp)
        ids = torch.tensor(tok.encode(text), dtype=torch.long); torch.save(ids, dp)
    n = int(0.9 * len(ids))
    return tok, ids[:n], ids[n:]


def get_batch(data, B, T, device="cpu"):
    ix = torch.randint(len(data) - T - 1, (B,))
    x = torch.stack([data[i:i + T] for i in ix])
    y = torch.stack([data[i + 1:i + T + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def eval_loss(model, data, B, T, device="cpu", iters=20, amp=False):
    was = model.training; model.eval(); tot = 0.0
    for _ in range(iters):
        x, y = get_batch(data, B, T, device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            tot += model(x, y)[1].item()
    model.train(was)
    return tot / iters