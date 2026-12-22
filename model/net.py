"""Core model, modules and the five arms. Everything starts from random weights.

No pretrained checkpoint, tokenizer or embedding is loaded anywhere.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tasks.gen import TASKS, TRAIN_PROFS

# arm -> (answer style, route names, item field that picks the route)
ARMS = {
    "M": ("worked", ["all"], None),
    "T": ("numeric", ["all"], None),
    "C": ("rules", ["all"], None),
    "A": ("worked", list(TRAIN_PROFS), "prof"),
    "B": ("worked", list(TASKS), "task"),
}


class Block(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.up, self.down = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class Core(nn.Module):
    """Small decoder-only transformer. Trained once per seed, then frozen."""

    def __init__(self, vocab, dim, heads, layers, hidden, max_len):
        super().__init__()
        self.max_len = max_len
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, hidden) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab)

    def features(self, tokens):
        x = self.tok(tokens) + self.pos(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, tokens):
        return self.head(self.ln(self.features(tokens)))


class Module(nn.Module):
    """One trainable block on top of the frozen core, with its own output layer."""

    def __init__(self, vocab, dim, heads, hidden):
        super().__init__()
        self.block = Block(dim, heads, hidden)
        self.ln, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab)

    def forward(self, feats):
        return self.head(self.ln(self.block(feats)))


def count(module):
    return sum(p.numel() for p in module.parameters())


def module_hidden(vocab, dim, target):
    """Width of a module's inner layer so that the module has about `target` parameters."""
    fixed = (4 * dim * dim + 4 * dim) + 4 * dim + dim + 2 * dim + (dim * vocab + vocab)
    hidden = round((target - fixed) / (2 * dim + 1))
    if hidden < 4:
        raise ValueError(f"module budget {target} is too small for dim {dim} and vocab {vocab}")
    return hidden


class Arm(nn.Module):
    """The trainable part of one arm: its modules and, for A and B, a router."""

    def __init__(self, name, vocab, dim, heads, total_params):
        super().__init__()
        self.name = name
        self.style, self.routes, self.route_field = ARMS[name]
        n = len(self.routes)
        router_params = (dim * n + n) if n > 1 else 0
        hidden = module_hidden(vocab, dim, (total_params - router_params) / n)
        self.mods = nn.ModuleList(Module(vocab, dim, heads, hidden) for _ in range(n))
        self.router = nn.Linear(dim, n) if n > 1 else None

    def route_of(self, item):
        """Gold route used in training. Exams never use this."""
        return 0 if self.route_field is None else self.routes.index(item[self.route_field])

    def logits(self, feats, route):
        """Output of one module, chosen by its index. Used in training with gold routes."""
        return self.mods[route](feats)

    def mixed_logits(self, feats, weights):
        """Test-time output: modules' logits mixed by the router's weights for each item.

        weights has one row per item and one column per module. It comes from the
        prompt alone, so the same input always gets the same mixture.
        """
        if len(self.mods) == 1:
            return self.mods[0](feats)
        stacked = torch.stack([m(feats) for m in self.mods], dim=1)  # items, modules, time, vocab
        return (weights[:, :, None, None] * stacked).sum(1)

    def route_logits(self, feats, lengths):
        mask = (torch.arange(feats.shape[1], device=feats.device)[None] < lengths[:, None]).unsqueeze(-1)
        pooled = (feats * mask).sum(1) / lengths[:, None]
        return self.router(pooled)
