import torch
from torch import nn
from torch.nn import functional as F
from ..tokenizer.bpe import ROOT, BPE, EOS, PAD, USER, ANSWER, BOS, save_report


def config(name):
    if name not in ("micro", "v1"):
        raise ValueError(name)
    cfg = {}
    for line in (ROOT/"configs"/(name+".yaml")).read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = line.split(":")
            cfg[key] = True if value.strip() == "true" else int(value)
    size = len(BPE.load().table)
    if size > cfg["vocab_size"] or not cfg["tie_embeddings"]:
        raise ValueError("Configuration incompatible")
    cfg["vocab_size"] = size
    return cfg


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, **unused):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("Dimensions incompatibles")
        self.heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3*d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                 nn.Linear(d_ff, d_model))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(
            b, t, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attended.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg["d_model"]
        self.tokens = nn.Embedding(cfg["vocab_size"], d)
        self.pos = nn.Embedding(cfg["context_length"], d)
        self.blocks = nn.Sequential(*(Block(**cfg) for _ in range(cfg["n_layers"])))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg["vocab_size"], bias=False)
        self.apply(self.init)
        self.head.weight = self.tokens.weight

    @staticmethod
    def init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        length = ids.shape[1]
        if not 0 < length <= self.cfg["context_length"]:
            raise ValueError("Longueur hors contexte")
        x = self.tokens(ids) + self.pos(torch.arange(length, device=ids.device))
        return self.head(self.norm(self.blocks(x)))

    @torch.no_grad()
    def generate(self, prompt, limit=80, on_token=None):
        seq = list(prompt)
        context = self.cfg["context_length"]
        if not 0 < len(seq) < context:
            raise ValueError("Question trop longue ou vide")
        for _ in range(min(limit, context-len(seq))):
            scores = self(torch.tensor([seq]))[0, -1]
            scores[[PAD, USER, ANSWER, BOS]] = -torch.inf
            token = int(scores.argmax())
            if on_token:
                on_token(token)
            if token == EOS:
                break
            seq.append(token)
        return seq[len(prompt):]


if __name__ == "__main__":
    torch.manual_seed(42)
    stats = {}
    for name in ("micro", "v1"):
        model = GPT(config(name))
        stats[name] = dict(config=model.cfg, parameters=sum(p.numel() for p in model.parameters()))
    print(stats)
    save_report("models", stats)
