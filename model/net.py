"""Core model, modules and the six arms. Everything starts from random weights.

No pretrained checkpoint, tokenizer or embedding is loaded anywhere.

Every module, and arm E, ends in a copy head (spec 20.1): its output is a
mixture, through a learned gate, of the output layer's distribution and a
distribution that copies a token already in the context. So a model can write
a word it was shown but never trained to write, such as a new rule's name.
Outputs are log-probabilities.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tasks.gen import TASKS, TRAIN_PROFS

# arm -> (answer style, route names, item field that picks the route)
ARMS = {
    "E": ("worked", ["all"], None),  # one plain model trained end to end, no frozen core (spec 20.5)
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


class CopyHead(nn.Module):
    """Mixes an output layer's distribution with copying a token from the context.

    At position t it attends over positions 0..t (causal), and the attention
    weight on each position goes to the token there. A gate decides how much
    of the output comes from copying.
    """

    def __init__(self, dim):
        super().__init__()
        self.query, self.key, self.gate = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, 1)

    def forward(self, h, tokens, gen_logits):
        b, t, d = h.shape
        scores = self.query(h) @ self.key(h).transpose(1, 2) / math.sqrt(d)
        causal = torch.ones(t, t, dtype=torch.bool, device=h.device).tril()
        attn = torch.softmax(scores.masked_fill(~causal, float("-inf")), -1)
        copy = torch.zeros(b, t, gen_logits.shape[-1], device=h.device, dtype=attn.dtype)
        copy.scatter_add_(2, tokens[:, None, :].expand(b, t, t), attn)
        g = torch.sigmoid(self.gate(h))
        mixed = g * torch.softmax(gen_logits, -1) + (1 - g) * copy
        return torch.log(mixed + 1e-9)


COPY_PARAMS = lambda dim: 2 * (dim * dim + dim) + (dim + 1)


class Module(nn.Module):
    """One trainable block on top of the frozen core, with its own output layer and copy head."""

    def __init__(self, vocab, dim, heads, hidden):
        super().__init__()
        self.block = Block(dim, heads, hidden)
        self.ln, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab)
        self.copy = CopyHead(dim)

    def forward(self, feats, tokens):
        h = self.ln(self.block(feats))
        return self.copy(h, tokens, self.head(h))


def count(module):
    return sum(p.numel() for p in module.parameters())


def module_hidden(vocab, dim, target):
    """Width of a module's inner layer so that the module has about `target` parameters."""
    fixed = (4 * dim * dim + 4 * dim) + 4 * dim + dim + 2 * dim + (dim * vocab + vocab) + COPY_PARAMS(dim)
    hidden = round((target - fixed) / (2 * dim + 1))
    if hidden < 4:
        raise ValueError(f"module budget {target} is too small for dim {dim} and vocab {vocab}")
    return hidden


class EndToEnd(nn.Module):
    """Arm E's model: the core's layers plus one module block and a copy head, all trained."""

    def __init__(self, vocab, dim, heads, layers, core_hidden, hidden, max_len):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, core_hidden) for _ in range(layers)]
                                    + [Block(dim, heads, hidden)])
        self.ln, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab)
        self.copy = CopyHead(dim)

    def forward(self, tokens):
        x = self.tok(tokens) + self.pos(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            x = block(x)
        h = self.ln(x)
        return self.copy(h, tokens, self.head(h))


class Arm(nn.Module):
    """The trainable part of one arm: its modules and, for A and B, a router.

    Arm E has no modules on a frozen core: it is one model trained end to end
    (spec 20.5), about the size of the core plus one module.
    """

    def __init__(self, name, vocab, dim, heads, total_params, core_shape=None):
        super().__init__()
        self.name = name
        self.style, self.routes, self.route_field = ARMS[name]
        self.router = None
        if name == "E":
            layers, core_hidden, max_len = core_shape
            # The core's own output layer is replaced by the module's, so the budget for the last
            # block is one module plus the core output layer and final norm it does not have.
            extra = 2 * dim + dim * vocab + vocab
            hidden = module_hidden(vocab, dim, total_params + extra)
            self.net = EndToEnd(vocab, dim, heads, layers, core_hidden, hidden, max_len)
            self.mods = nn.ModuleList()
            return
        n = len(self.routes)
        router_params = (dim * n + n) if n > 1 else 0
        hidden = module_hidden(vocab, dim, (total_params - router_params) / n)
        self.mods = nn.ModuleList(Module(vocab, dim, heads, hidden) for _ in range(n))
        self.router = nn.Linear(dim, n) if n > 1 else None

    def route_of(self, item):
        """Gold route used in training. Exams never use this."""
        return 0 if self.route_field is None else self.routes.index(item[self.route_field])

    def logits(self, core, tokens, route):
        """Log-probabilities from one module, chosen by its index. Used in training with gold routes."""
        if self.name == "E":
            return self.net(tokens)
        return self.mods[route](core.features(tokens), tokens)

    def mixed_logits(self, core, tokens, weights):
        """Test-time output: modules' log-probabilities mixed by the router's weights for each item.

        weights has one row per item and one column per module. It comes from the
        prompt alone, so the same input always gets the same mixture.
        """
        if self.name == "E":
            return self.net(tokens)
        feats = core.features(tokens)
        if len(self.mods) == 1:
            return self.mods[0](feats, tokens)
        stacked = torch.stack([m(feats, tokens) for m in self.mods], dim=1)  # items, modules, time, vocab
        return (weights[:, :, None, None] * stacked).sum(1)

    def route_logits(self, feats, lengths):
        mask = (torch.arange(feats.shape[1], device=feats.device)[None] < lengths[:, None]).unsqueeze(-1)
        pooled = (feats * mask).sum(1) / lengths[:, None]
        return self.router(pooled)
