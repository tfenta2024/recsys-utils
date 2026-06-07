"""
model.py — SASRec and its building blocks.

A self-attentive sequential recommendation model (Kang & McAuley, 2018),
built from primitives: causal self-attention, Transformer blocks, and a
weight-tied prediction head.

This module is pure model code — no training or data logic — so it can be
imported and reused independently.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Scaled dot-product self-attention with causal masking.

    Each position attends only to itself and earlier positions, so the model
    never sees the future when predicting the next item.
    """

    def __init__(self, dim):
        super().__init__()
        self.W_q = nn.Linear(dim, dim)        # query projection
        self.W_k = nn.Linear(dim, dim)        # key projection
        self.W_v = nn.Linear(dim, dim)        # value projection
        self.dim = dim

    def forward(self, x):                     # x: [batch, seq_len, dim]
        seq_len = x.size(1)

        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        scores = Q @ K.transpose(-2, -1)      # [batch, seq_len, seq_len]
        scores = scores / (self.dim ** 0.5)   # scale by sqrt(d) for stability

        # causal mask: hide the future (strict upper triangle).
        # device=x.device so the mask lives on the same device as the data.
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device), diagonal=1
        ).bool()
        scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)   # [batch, seq_len, seq_len]
        return weights @ V                    # [batch, seq_len, dim]


class TransformerBlock(nn.Module):
    """One pre-norm Transformer block: causal attention + feed-forward,
    each wrapped with a residual connection and LayerNorm."""

    def __init__(self, dim, ff_dim=None):
        super().__init__()
        ff_dim = ff_dim or dim * 4            # inner FFN width (default 4x)

        self.attn = CausalSelfAttention(dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, dim),
        )

    def forward(self, x):                     # x: [batch, seq_len, dim]
        x = x + self.attn(self.norm1(x))      # sub-layer 1: norm -> attention -> residual
        x = x + self.ffn(self.norm2(x))       # sub-layer 2: norm -> FFN -> residual
        return x


class SASRec(nn.Module):
    """Self-Attentive Sequential Recommender.

    Embeds item ids and positions, passes them through a stack of causal
    Transformer blocks, and scores every item at every position via a
    weight-tied dot product against the item embedding table.
    """

    def __init__(self, num_items, max_len, dim=64, n_blocks=2, dropout=0.2):
        super().__init__()
        self.num_items = num_items
        self.dim = dim

        # +1 row for the padding id 0 (padding_idx keeps its vector at zero).
        self.item_emb = nn.Embedding(num_items + 1, dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(dim) for _ in range(n_blocks)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, item_ids):              # item_ids: [batch, seq_len]
        seq_len = item_ids.size(1)
        positions = torch.arange(seq_len, device=item_ids.device)

        x = self.item_emb(item_ids) + self.pos_emb(positions)   # [batch, seq_len, dim]
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        # weight tying: score outputs against the same item embedding table.
        item_table = self.item_emb.weight                       # [num_items+1, dim]
        logits = (x @ item_table.transpose(0, 1)) / (self.dim ** 0.5)
        return logits                                            # [batch, seq_len, num_items+1]