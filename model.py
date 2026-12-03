"""
The model, in two layers.

1. Transformer: the Llama network, written out explicitly. Pure computation:

       logits = network(tokens, attn_mask, positions)

       tokens     (B, T)     integer token ids
       attn_mask  (B, T, T)  bool, attn_mask[b, i, j] = True  <=>  token i may attend to token j
       positions  (B, T)     integer position of each token (used by RoPE)
       logits     (B, T, V)  next-token logits at every position

   The network knows nothing about "causal" or "bidirectional"; it just applies the
   mask it is given. Module names follow Hugging Face's LlamaModel, so
   check_against_hf.py can verify that both compute the same function.

2. TransformerLM: a language model built around the network. It owns the attention
   type, i.e. the inductive bias, and decides how a training sequence is turned into
   predictions:

       loss_sum, num_targets = lm(sequences)     # sequences: (b, n+1) raw token windows

       causal          one pass, lower-triangular mask, n predictions per sequence
       bidirectional   cut into n prefixes, packed two per row, block-diagonal mask,
                       the last token of every prefix predicts the next token

   Both modes produce exactly the same n targets per sequence, so the trainer can treat
   every model the same way. All training compute goes through forward(), so the model
   also works with DDP / accelerate / torch.compile.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from corpus import EOL, PAD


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


# ---------------------------------------------------------------------------------------
# bidirectional packing
# ---------------------------------------------------------------------------------------

def pack_bidirectional(seqs, pad_id):
    """
    Turn b sequences into the prediction tasks of a bidirectional LM, packed two per row.

    A sequence of n+1 tokens  x0 x1 ... xn  gives n prediction tasks:
        k=1:  [x0]                -> x1
        k=2:  [x0 x1]             -> x2
        ...
        k=n:  [x0 x1 ... x(n-1)]  -> xn
    (the causal LM gets exactly these n tasks from one forward pass over x0 ... x(n-1)).

    Prefix k has k tokens, so the prefixes k and n-k together fill exactly one row of n tokens:
        [prefix n]
        [prefix 1 | prefix n-1]
        [prefix 2 | prefix n-2]
        ...
        [prefix n/2 | padding]     (only if n is even)
    -> n//2 + 1 rows per sequence. The prefixes contain n(n+1)/2 tokens, so at least (n+1)/2
    rows are needed: for odd n this packing is optimal (no padding at all), for even n it
    wastes half a row per sequence. Prefixes are only ever paired within the same sequence,
    so splitting a batch into chunks of sequences never changes the packing.

    Returns, for all R = b * (n//2 + 1) rows:
        tokens       (R, n)  the packed prefixes, padded with pad_id
        segment_ids  (R, n)  1 = first prefix in the row, 2 = second prefix, 0 = padding
        positions    (R, n)  position inside its own prefix (restarts at 0 for each prefix)
    and, for all b * n predictions:
        pred_row, pred_col   where to read off the prediction (= last token of the prefix)
        pred_target          the token to predict
    """
    b, n, device = seqs.shape[0], seqs.shape[1] - 1, seqs.device

    # which prefix lengths share a row
    row_plan = [[n]] + [[k, n - k] for k in range(1, (n + 1) // 2)]
    if n % 2 == 0:
        row_plan.append([n // 2])

    R = b * len(row_plan)
    tokens = torch.full((R, n), pad_id, dtype=torch.long, device=device)
    segment_ids = torch.zeros((R, n), dtype=torch.long, device=device)
    positions = torch.zeros((R, n), dtype=torch.long, device=device)
    pred_row, pred_col, pred_target = [], [], []

    for i, prefix_lengths in enumerate(row_plan):
        rows = torch.arange(b, device=device) + i * b  # this row layout, for every sequence
        start = 0
        for segment, k in enumerate(prefix_lengths, start=1):
            tokens[rows, start:start + k] = seqs[:, :k]
            segment_ids[rows, start:start + k] = segment
            positions[rows, start:start + k] = torch.arange(k, device=device)
            pred_row.append(rows)
            pred_col.append(torch.full((b,), start + k - 1, device=device))  # last token of this prefix ...
            pred_target.append(seqs[:, k])                                    # ... predicts the token after it
            start += k

    return tokens, segment_ids, positions, torch.cat(pred_row), torch.cat(pred_col), torch.cat(pred_target)


def mask_as_text(mask, token_strings):
    """Render a (T, T) boolean attention mask as a grid: row i = query token i, '1' = may attend."""
    width = max(len(t) for t in token_strings)
    lines = []
    for i, t in enumerate(token_strings):
        cells = " ".join("1" if m else "." for m in mask[i].tolist())
        lines.append(f"  {t:>{width}} | {cells}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# the language model
# ---------------------------------------------------------------------------------------

class TransformerLM(nn.Module):
    def __init__(self, vocab, dim=128, n_layers=4, n_heads=4, attention="causal"):
        """
        vocab       list of tokens (id -> token), e.g. corpus.vocab
        dim, n_layers, n_heads
                    size of the Llama network
        attention   "causal" or "bidirectional": how the model looks at a sequence,
                    in training and in generation
        """
        super().__init__()
        assert attention in ("causal", "bidirectional"), attention
        self.vocab = list(vocab)
        self.stoi = {tok: i for i, tok in enumerate(self.vocab)}
        self.pad_id, self.eol_id = self.stoi[PAD], self.stoi[EOL]
        self.dim, self.n_layers, self.n_heads = dim, n_layers, n_heads
        self.attention = attention
        self.network = Transformer(len(self.vocab), dim, n_layers, n_heads)

    @classmethod
    def with_target_params(cls, vocab, target_params, n_layers=4, n_heads=4, attention="causal"):
        """Choose the width `dim` so that the parameter count is as close as possible to target_params."""
        best_dim, best_diff = None, float("inf")
        for dim in range(2 * n_heads, 4096 + 1, 2 * n_heads):  # head_dim must be even for RoPE
            with torch.device("meta"):  # build without allocating memory, just to count
                n = sum(p.numel() for p in Transformer(len(vocab), dim, n_layers, n_heads).parameters())
            if abs(n - target_params) < best_diff:
                best_dim, best_diff = dim, abs(n - target_params)
        return cls(vocab, best_dim, n_layers, n_heads, attention)

    def forward(self, sequences):
        """
        sequences: (b, n+1) raw token windows (the trainer samples these, identically for all models).
        Returns the SUMMED cross-entropy over all b * n targets, and the number of targets.
        """
        V = len(self.vocab)

        if self.attention == "causal":
            inputs, targets = sequences[:, :-1], sequences[:, 1:]                  # (b, n) each
            b, n = inputs.shape
            attn_mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=sequences.device))
            attn_mask = attn_mask.expand(b, n, n)                                  # i may attend to j <= i
            positions = torch.arange(n, device=sequences.device).expand(b, n)      # 0 1 2 ... n-1
            logits = self.network(inputs, attn_mask, positions)                    # (b, n, V)
            loss_sum = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), reduction="sum")
            return loss_sum, targets.numel()

        else:  # bidirectional
            tokens, segment_ids, positions, pred_row, pred_col, pred_target = \
                pack_bidirectional(sequences, self.pad_id)                         # b * (n//2+1) rows
            attn_mask = segment_ids[:, :, None] == segment_ids[:, None, :]         # attend within own prefix
            logits = self.network(tokens, attn_mask, positions)                    # (rows, n, V)
            pred_logits = logits[pred_row, pred_col]                               # (b * n, V)
            loss_sum = F.cross_entropy(pred_logits, pred_target, reduction="sum")
            return loss_sum, len(pred_target)

    @torch.no_grad()
    def generate(self, prompts, num_new_tokens):
        """
        Greedy decoding. prompts: (B, T) token ids, all of the same length.
        At every step the model runs on the whole current sequence and the LAST position
        predicts the next token. Causal: lower-triangular mask. Bidirectional: full mask --
        the current sequence is one prefix, exactly like a prefix in training.
        (No KV cache: slower, but simple and correct for both attention types.)
        """
        x = prompts
        for _ in range(num_new_tokens):
            B, T = x.shape
            if self.attention == "causal":
                attn_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
            else:
                attn_mask = torch.ones(T, T, dtype=torch.bool, device=x.device)
            positions = torch.arange(T, device=x.device).expand(B, T)
            logits = self.network(x, attn_mask.expand(B, T, T), positions)
            next_token = logits[:, -1].argmax(dim=-1)
            x = torch.cat([x, next_token[:, None]], dim=1)
        return x[:, prompts.shape[1]:]

    @torch.no_grad()
    def evaluate(self, lines, batch_size=250):
        """
        Exact-match accuracy on lines of the form "<prompt> = <answer>".
        The model gets "<eol> <prompt> =" (in training, every example follows the <eol> of the
        previous line) and must generate "<answer> <eol>".
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        # split every line at the delimiter into prompt (incl. "=") and answer, as token ids
        examples = []
        for line in lines:
            tokens = line.split()
            split = tokens.index("=") + 1
            prompt = [self.stoi[t] for t in [EOL] + tokens[:split]]
            answer = [self.stoi[t] for t in tokens[split:] + [EOL]]
            examples.append((prompt, answer))

        # batch examples of equal prompt and answer length together
        groups = {}
        for prompt, answer in examples:
            groups.setdefault((len(prompt), len(answer)), []).append((prompt, answer))

        num_correct = 0
        for (_, answer_len), group in groups.items():
            for i in range(0, len(group), batch_size):
                chunk = group[i:i + batch_size]
                prompts = torch.tensor([p for p, _ in chunk], device=device)
                answers = torch.tensor([a for _, a in chunk], device=device)
                generated = self.generate(prompts, answer_len)
                num_correct += (generated == answers).all(dim=1).sum().item()

        self.train(was_training)
        return num_correct / len(examples)

    def show_batch(self, sequence):
        """Print how ONE training sequence (n+1 token ids) is turned into inputs, masks and targets."""
        seq = sequence[None, :].cpu()  # (1, n+1)
        n = seq.shape[1] - 1
        words = [self.vocab[i] for i in seq[0].tolist()]
        print(f"\nsequence ({n + 1} tokens = context_length + 1):\n  {' '.join(words)}\n")

        if self.attention == "causal":
            print("causal LM: ONE forward pass over the first n tokens, n predictions")
            for k in range(1, n + 1):
                print(f"  position {k - 1:3d} ({words[k - 1]:>5}) predicts {words[k]}")
            attn_mask = torch.tril(torch.ones(n, n, dtype=torch.bool))
            print("\nattention mask (row = query, column = key):")
            print(mask_as_text(attn_mask, words[:n]))
            return

        tokens, segment_ids, positions, pred_row, pred_col, pred_target = pack_bidirectional(seq, self.pad_id)
        print(f"bidirectional LM: n = {n} prediction tasks, one per prefix")
        for k in range(1, n + 1):
            print(f"  [{' '.join(words[:k])}] -> {words[k]}")

        print(f"\npacked into {len(tokens)} rows (= forward-pass rows) of {n} tokens:")
        for r in range(len(tokens)):
            row_words = [self.vocab[t] for t in tokens[r].tolist()]
            targets = [self.vocab[t] for t in pred_target[pred_row == r].tolist()]
            cols = pred_col[pred_row == r].tolist()
            print(f"  row {r}: tokens    {' '.join(row_words)}")
            print(f"         segments  {' '.join(map(str, segment_ids[r].tolist()))}")
            print(f"         positions {' '.join(map(str, positions[r].tolist()))}")
            print(f"         predict   {', '.join(f'col {c} -> {t}' for c, t in zip(cols, targets))}")

        r = 1 if len(tokens) > 1 else 0
        attn_mask = segment_ids[r][:, None] == segment_ids[r][None, :]
        print(f"\nattention mask of row {r} (block diagonal: each prefix sees all of itself, not the other):")
        print(mask_as_text(attn_mask, [self.vocab[t] for t in tokens[r].tolist()]))

    def num_parameters(self, include_embeddings=True):
        n = sum(p.numel() for p in self.parameters())
        if not include_embeddings:
            n -= self.network.embed_tokens.weight.numel() + self.network.lm_head.weight.numel()
        return n

    def save(self, path):
        """Save weights together with everything needed to rebuild the model."""
        hyperparameters = dict(vocab=self.vocab, dim=self.dim, n_layers=self.n_layers,
                               n_heads=self.n_heads, attention=self.attention)
        torch.save({"hyperparameters": hyperparameters, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device)
        model = cls(**checkpoint["hyperparameters"])
        model.load_state_dict(checkpoint["state_dict"])
        return model.to(device)

    def extra_repr(self):
        return (f"attention={self.attention}, dim={self.dim}, n_layers={self.n_layers}, "
                f"n_heads={self.n_heads}, vocab_size={len(self.vocab)}, "
                f"parameters={self.num_parameters():,}")
