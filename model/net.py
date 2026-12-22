"""Core model, modules and the five arms. Everything starts from random weights.

No pretrained checkpoint, tokenizer or embedding is loaded anywhere.

A module can optionally carry a built-in pointer-generator copy head (EXP-002):
at each step it mixes the ordinary vocabulary distribution with a distribution
that points back at the prompt, so a model can name a word it never generated in
training. The copy head is written from scratch here (after See et al. 2017); no
outside code or weights are used. Its parameters are paid for out of the same
fixed per-module budget, so copy-on and copy-off arms are parameter-matched.
"""
import math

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


def copy_dim(dim):
    """Width of the copy head's query/key space. A quarter of the model width, at least 8."""
    return max(8, dim // 4)


def copy_head_params(dim):
    """Parameters a copy head adds to one module: query, key and the gate."""
    c = copy_dim(dim)
    return 2 * (dim * c + c) + (dim + 1)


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
    """One trainable block on top of the frozen core, with its own output layer.

    With copy=False the module is exactly the plain EXP-001 module: forward
    returns vocabulary logits. With copy=True it also carries a pointer-generator
    copy head, and logprobs() mixes generation with pointing at the prompt.
    """

    def __init__(self, vocab, dim, heads, hidden, copy=False):
        super().__init__()
        self.vocab = vocab
        self.copy = copy
        self.block = Block(dim, heads, hidden)
        self.ln, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab)
        if copy:
            c = copy_dim(dim)
            self.q, self.k = nn.Linear(dim, c), nn.Linear(dim, c)
            self.gate = nn.Linear(dim, 1)
            self.scale = 1.0 / math.sqrt(c)

    def forward(self, feats):
        """Plain vocabulary logits (the EXP-001 output). Used on the copy-off path."""
        return self.head(self.ln(self.block(feats)))

    def logprobs(self, feats, src_feats=None, src_ids=None, src_mask=None):
        """Log-probabilities over the vocabulary.

        Copy-off: log_softmax of the plain logits. Copy-on: a pointer-generator
        mix of the generation distribution and a copy distribution that points at
        the prompt tokens (src_ids), gated per position. src_feats are the frozen
        core features of the prompt; src_mask marks real prompt positions (not
        padding). The copy source is the prompt only, never the target.
        """
        h = self.block(feats)
        gen_logits = self.head(self.ln(h))
        if not self.copy:
            return F.log_softmax(gen_logits, dim=-1)
        gen_prob = F.softmax(gen_logits, dim=-1)                            # items, time, vocab
        att = (self.q(h) @ self.k(src_feats).transpose(1, 2)) * self.scale  # items, time, src
        att = att.masked_fill(~src_mask[:, None, :], -1e9)
        copy_attn = F.softmax(att, dim=-1)                                  # items, time, src
        copy_prob = torch.zeros_like(gen_prob)
        index = src_ids[:, None, :].expand(-1, copy_attn.shape[1], -1)
        copy_prob.scatter_add_(2, index, copy_attn)                         # points back into the vocabulary
        p_gen = torch.sigmoid(self.gate(h))                                 # items, time, 1
        mixed = p_gen * gen_prob + (1.0 - p_gen) * copy_prob
        return (mixed + 1e-12).log()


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
    """The trainable part of one arm: its modules and, for A and B, a router.

    copy=True gives every module a pointer-generator copy head, paid for out of
    the same `total_params` budget so a copy-on arm has the same number of
    trainable parameters (within rounding) as its copy-off twin.
    """

    def __init__(self, name, vocab, dim, heads, total_params, copy=False):
        super().__init__()
        self.name = name
        self.copy = copy
        self.style, self.routes, self.route_field = ARMS[name]
        n = len(self.routes)
        router_params = (dim * n + n) if n > 1 else 0
        per_module = (total_params - router_params) / n - (copy_head_params(dim) if copy else 0)
        hidden = module_hidden(vocab, dim, per_module)
        self.mods = nn.ModuleList(Module(vocab, dim, heads, hidden, copy) for _ in range(n))
        self.router = nn.Linear(dim, n) if n > 1 else None

    def route_of(self, item):
        """Gold route used in training. Exams never use this."""
        return 0 if self.route_field is None else self.routes.index(item[self.route_field])

    def logits(self, feats, route):
        """Plain logits of one module, chosen by its index. Copy-off training path."""
        return self.mods[route](feats)

    def scores(self, feats, route, src_feats=None, src_ids=None, src_mask=None):
        """Log-probabilities of one module, chosen by its index. Copy-on training path."""
        return self.mods[route].logprobs(feats, src_feats, src_ids, src_mask)

    def mixed_logits(self, feats, weights):
        """Test-time output (copy-off): modules' logits mixed by the router's weights.

        weights has one row per item and one column per module. It comes from the
        prompt alone, so the same input always gets the same mixture.
        """
        if len(self.mods) == 1:
            return self.mods[0](feats)
        stacked = torch.stack([m(feats) for m in self.mods], dim=1)  # items, modules, time, vocab
        return (weights[:, :, None, None] * stacked).sum(1)

    def mixed_scores(self, feats, weights, src_feats=None, src_ids=None, src_mask=None):
        """Test-time output (copy-on): modules' probabilities mixed by the router's weights.

        The mixture is taken in probability space, because each module already
        returns a valid distribution (generation plus copy). Returns log-probs so
        the caller can argmax exactly as it does with mixed_logits.
        """
        if len(self.mods) == 1:
            return self.mods[0].logprobs(feats, src_feats, src_ids, src_mask)
        probs = torch.stack([m.logprobs(feats, src_feats, src_ids, src_mask).exp() for m in self.mods], dim=1)
        mixed = (weights[:, :, None, None] * probs).sum(1)
        return (mixed + 1e-12).log()

    def route_logits(self, feats, lengths):
        mask = (torch.arange(feats.shape[1], device=feats.device)[None] < lengths[:, None]).unsqueeze(-1)
        pooled = (feats * mask).sum(1) / lengths[:, None]
        return self.router(pooled)
