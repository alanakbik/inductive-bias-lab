"""
A small Llama-style transformer, written out explicitly.

    token embedding
    N x [ x = x + Attention(RMSNorm(x))      # attention with rotary positions (RoPE)
          x = x + SwiGLU_MLP(RMSNorm(x)) ]
    RMSNorm -> linear output head -> logits

The model interface is one call:

    logits = model(tokens, attn_mask, positions)

    tokens     (B, T)     integer token ids
    attn_mask  (B, T, T)  bool, attn_mask[b, i, j] = True  <=>  token i may attend to token j
    positions  (B, T)     integer position of each token (used by RoPE)
    logits     (B, T, V)  next-token logits at every position

The model knows nothing about "causal" or "bidirectional": that is decided
entirely by the attention mask (and positions) that the training loop passes in.

Module names follow Hugging Face's LlamaModel (q_proj, gate_proj, input_layernorm,
...) so that check_against_hf.py can copy weights between the two and verify
that both compute the same function.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(x.dtype)


def apply_rope(x, positions, theta=10000.0):
    """Rotary position embedding (same convention as HF Llama).
    x: (B, n_heads, T, head_dim), positions: (B, T).
    Each pair of dimensions (i, i + head_dim/2) is rotated by angle position * freq_i."""
    head_dim = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=x.device).float() / head_dim))
    angles = positions[:, None, :, None].float() * inv_freq      # (B, 1, T, head_dim/2)
    angles = torch.cat([angles, angles], dim=-1)                 # (B, 1, T, head_dim)
    x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * angles.cos() + rotated * angles.sin()


class Attention(nn.Module):
    def __init__(self, dim, n_heads):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, attn_mask, positions):
        B, T, D = x.shape
        # (B, T, D) -> (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, positions)
        k = apply_rope(k, positions)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B, n_heads, T, T)
        scores = scores.masked_fill(~attn_mask[:, None, :, :], float("-inf"))
        weights = scores.softmax(dim=-1)
        out = weights @ v                                               # (B, n_heads, T, head_dim)
        # (faster but identical alternative:
        #  out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask[:, None]))

        out = out.transpose(1, 2).reshape(B, T, D)
        return self.o_proj(out)


class MLP(nn.Module):
    """SwiGLU: down( silu(gate(x)) * up(x) )"""

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, dim, n_heads, mlp_hidden_dim):
        super().__init__()
        self.input_layernorm = RMSNorm(dim)
        self.self_attn = Attention(dim, n_heads)
        self.post_attention_layernorm = RMSNorm(dim)
        self.mlp = MLP(dim, mlp_hidden_dim)

    def forward(self, x, attn_mask, positions):
        x = x + self.self_attn(self.input_layernorm(x), attn_mask, positions)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


def llama_mlp_hidden_dim(dim, multiple_of=32):
    """Llama's rule of thumb: 8/3 * dim, rounded up to a multiple of 32."""
    hidden = int(8 * dim / 3)
    return multiple_of * math.ceil(hidden / multiple_of)


class Transformer(nn.Module):
    def __init__(self, vocab_size, dim, n_layers, n_heads):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList(
            [Block(dim, n_heads, llama_mlp_hidden_dim(dim)) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        # same initialisation as HF Llama: N(0, 0.02) for all linear and embedding weights
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens, attn_mask, positions):
        x = self.embed_tokens(tokens)
        for layer in self.layers:
            x = layer(x, attn_mask, positions)
        return self.lm_head(self.norm(x))


def pick_dim_for_target_params(target_params, vocab_size, n_layers, n_heads):
    """Return the width `dim` whose model has a parameter count closest to `target_params`.
    Models are built on the 'meta' device, so no memory is allocated."""
    best_dim, best_diff = None, float("inf")
    step = 2 * n_heads  # head_dim must be even for RoPE
    for dim in range(step, 4096 + 1, step):
        with torch.device("meta"):
            n = sum(p.numel() for p in Transformer(vocab_size, dim, n_layers, n_heads).parameters())
        if abs(n - target_params) < best_diff:
            best_dim, best_diff = dim, abs(n - target_params)
    return best_dim
