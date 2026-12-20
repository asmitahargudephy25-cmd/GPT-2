"""Weight-only quantization. Weights are stored as tiny integers + a scale and converted back to floats on the fly.
This saves storage; it is not a fast integer kernel.

    INT8 : one scale per output row         (almost lossless)
    INT4 : one scale per group of 64 weights (visible accuracy loss)
    NF4  : 4-bit "NormalFloat" code book, denser near 0 where weights live (what QLoRA uses)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NF4_CODEBOOK = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568542, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0])


class QuantLinear(nn.Module):
    """Symmetric round-to-nearest: q = round(w / scale), w ~ q * scale, scale = max|w| / qmax."""
    def __init__(self, linear, bits=8, group=None):
        super().__init__()
        weight = linear.weight.data.float()
        out_f, in_f = weight.shape
        group = group if (group and in_f % group == 0) else in_f        # None -> one group per row
        grouped = weight.view(out_f, in_f // group, group)
        qmax = 2 ** (bits - 1) - 1                                      # 127 for int8, 7 for int4
        scale = grouped.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
        q = (grouped / scale).round().clamp(-qmax - 1, qmax).to(torch.int8)
        self.register_buffer("q", q)
        self.register_buffer("scale", scale)
        self.bits, self.in_features, self.out_features, self.bias = bits, in_f, out_f, linear.bias

    @property
    def weight(self):                                                   # de-quantized weight
        return (self.q.float() * self.scale).view(self.out_features, self.in_features)

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype), self.bias)

    def nbytes(self):                                                   # size if bits were packed
        return self.q.numel() * self.bits // 8 + self.scale.numel() * 2


class NF4Linear(nn.Module):
    """Each weight is replaced by the nearest of 16 code-book values after dividing by its block's max (block = 64)."""
    def __init__(self, linear, block=64):
        super().__init__()
        flat = linear.weight.data.float().flatten()
        self.numel, self.block = flat.numel(), block
        padded = F.pad(flat, (0, (-flat.numel()) % block)).view(-1, block)
        scale = padded.abs().amax(1, keepdim=True).clamp(min=1e-8)
        distance = (padded / scale).unsqueeze(-1) - NF4_CODEBOOK         # distance to each code value
        self.register_buffer("idx", distance.abs().argmin(-1).to(torch.uint8))
        self.register_buffer("scale", scale)
        self.register_buffer("code", NF4_CODEBOOK.clone(), persistent=False)
        self.in_features, self.out_features, self.bias = linear.in_features, linear.out_features, linear.bias

    @property
    def weight(self):
        values = (self.code[self.idx.long()] * self.scale).flatten()[: self.numel]
        return values.view(self.out_features, self.in_features)

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype), self.bias)

    def nbytes(self):
        return self.idx.numel() // 2 + self.scale.numel() * 2


def _replace_linears(module, make, skip):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name not in skip:
            setattr(module, name, make(child))
        else:
            _replace_linears(child, make, skip)


def quantize_model(model, mode="int8", skip=("router",)):
    """In place: quantize every Linear inside the transformer blocks. Embeddings / tied head / MoE router stay float."""
    makers = {"int8": lambda l: QuantLinear(l, 8), "int4": lambda l: QuantLinear(l, 4, 64), "nf4": NF4Linear}
    for block in model.blocks:
        _replace_linears(block, makers[mode], set(skip))
    return model


def model_bytes(model, float_bytes=2):
    """Deployed size: quantized layers at packed size, everything else as fp16."""
    total, quantized = 0, set()
    for m in model.modules():
        if isinstance(m, (QuantLinear, NF4Linear)):
            total += m.nbytes()
            quantized.update(id(p) for p in m.parameters())
    return total + sum(p.numel() * float_bytes for p in model.parameters() if id(p) not in quantized)