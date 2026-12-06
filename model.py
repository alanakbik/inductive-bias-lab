"""
The model, in two layers.

1. Transformer: the Llama network, written out explicitly. Pure computation:

       logits = network(tokens, attn_mask, positions)

       tokens     (B, T)     integer token ids
       attn_mask  (B, T, T)  bool, attn_mask[b, i, j] = True  <=>  token i may attend to token j
       positions  (B, T)     integer position of each token (used by RoPE or ALiBi)
       logits     (B, T, V)  next-token logits at every position

   The network knows nothing about "causal" or "bidirectional"; it just applies the
   mask it is given. Word order comes from the positions, in one of two ways:
       position_encoding="rope"   rotate queries and keys by their position (Llama's default)
       position_encoding="alibi"  subtract slope * distance from every attention score Module names follow Hugging Face's LlamaModel, so
   check_against_hf.py can verify that both compute the same function.

2. TransformerLM: a language model built around the network. It owns the attention
   type, i.e. the inductive bias, and decides how a training sequence is turned into
   predictions:

       loss_sum, num_targets = lm(sequences, target_mask)
           sequences    (b, n+1) raw token windows
           target_mask  (b, n) which next-token predictions are trained on
                        (all: language modelling; only answers: prefix completion)

       causal          one pass, lower-triangular mask, every target read off at its position
       bidirectional   one prefix per target, packed up to two per row, block-diagonal mask,
                       the last token of every prefix predicts the next token

   With attend_across_lines=False (document masking), every token only attends within its
   own line, and positions restart at every line.

   Both modes are trained on exactly the same targets, so the trainer can treat every
   model the same way. All training compute goes through forward(), so the model also
   works with DDP / accelerate / torch.compile.

   Evaluation: evaluate_accuracy(lines) for tasks (exact match after "="),
               evaluate_loss(lines) / evaluate_perplexity(lines) for held-out lines.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from corpus import EOL, PAD, UNK, encode_lines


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


def alibi_slopes(n_heads):
    """ALiBi (Press et al., 2022): every head subtracts slope * |distance| from its attention scores,
    with one slope per head, from steep to flat: 1/4, 1/16, 1/64, 1/256 for 4 heads. Steep heads
    look only at their neighbours, flat heads look far. Nothing is learned, and a larger distance
    is always penalised more -- also distances never seen in training."""
    return torch.tensor([2 ** (-8 * (h + 1) / n_heads) for h in range(n_heads)])


class Attention(nn.Module):
    def __init__(self, dim, n_heads, fused=False, position_encoding="rope"):
        """fused=True computes the same attention with PyTorch's fused kernel (faster, less memory);
        fused=False writes it out step by step, which is easier to read and to inspect.
        position_encoding: "rope" or "alibi" (see alibi_slopes)."""
        super().__init__()
        assert dim % n_heads == 0
        assert position_encoding in ("rope", "alibi"), position_encoding
        self.fused = fused
        self.position_encoding = position_encoding
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        if position_encoding == "alibi":  # fixed, not learned, not saved in the state_dict
            self.register_buffer("alibi_slopes", alibi_slopes(n_heads), persistent=False)

    def forward(self, x, attn_mask, positions):
        B, T, D = x.shape
        # (B, T, D) -> (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        bias = 0.0
        if self.position_encoding == "rope":
            q = apply_rope(q, positions)
            k = apply_rope(k, positions)
        else:  # alibi: penalise distance in both directions (for causal attention, only j <= i is used)
            distance = (positions[:, :, None] - positions[:, None, :]).abs()       # (B, T, T)
            bias = -self.alibi_slopes[None, :, None, None] * distance[:, None]     # (B, n_heads, T, T)

        if self.fused:  # the same computation as below, in one fused kernel
            mask = attn_mask[:, None, :, :]
            if self.position_encoding == "alibi":  # the fused kernel adds a float mask to the scores
                mask = bias.masked_fill(~mask, float("-inf")).to(q.dtype)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B, n_heads, T, T)
            scores = scores + bias
            scores = scores.masked_fill(~attn_mask[:, None, :, :], float("-inf"))
            weights = scores.softmax(dim=-1)
            out = weights @ v                                               # (B, n_heads, T, head_dim)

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
    def __init__(self, dim, n_heads, mlp_hidden_dim, fused_attention=False, position_encoding="rope"):
        super().__init__()
        self.input_layernorm = RMSNorm(dim)
        self.self_attn = Attention(dim, n_heads, fused_attention, position_encoding)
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
    def __init__(self, vocab_size, dim, n_layers, n_heads, fused_attention=False, position_encoding="rope"):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList(
            [Block(dim, n_heads, llama_mlp_hidden_dim(dim), fused_attention, position_encoding)
             for _ in range(n_layers)]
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

def line_starts(tokens, eol_id):
    """
    For every token, the index of the <eol> that starts its line (0 for tokens before the first
    <eol> of the window). tokens: (B, T) -> (B, T).
        tokens       <eol> a 4 ? a = 4 <eol> z 0 ? z = 0
        line_starts    0   0 0 0 0 0 0   7   7 7 7 7 7 7
    Used for document masking: tokens attend only within their own line, and positions
    (for RoPE / ALiBi) count from the start of the line.
    """
    index = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
    return torch.cummax(torch.where(tokens == eol_id, index, 0), dim=1).values


def pack_bidirectional(seqs, target_mask, prefix_start, pad_id):
    """
    Turn b windows into the prediction tasks of a bidirectional LM, packed at most two per row.

    A window of n+1 tokens  x0 x1 ... xn  has n possible prediction tasks:
        k=1:  [x0]                -> x1
        k=2:  [x0 x1]             -> x2
        ...
        k=n:  [x0 x1 ... x(n-1)]  -> xn
    (the causal LM gets all of these from ONE forward pass over x0 ... x(n-1)).
    target_mask (b, n) says which of them are trained on (target_mask[:, k-1] for task k):
    all of them for language modelling, only the answer tokens for prefix completion.
    prefix_start (b, n) says where the prefix of task k begins: 0 = at the start of the window;
    with document masking it begins at the start of its line, e.g. [x5 ... x(k-1)] -> xk.

    Every target prefix becomes one segment of a row of n tokens. Two segments may share a row
    if they fit, and must not see each other (block-diagonal mask, built from segment_ids).
    Rows are planned per window: sort the prefixes by length, then repeatedly put the longest
    remaining prefix into a new row, together with the shortest remaining one if both fit.
    With at most two segments per row this greedy plan needs the fewest possible rows.
    For language modelling without document masking (all n targets, all prefixes start at x0)
        [n], [n-1 | 1], [n-2 | 2], ...        -> n//2 + 1 rows; for odd n no padding at all
    Prefixes are only combined within the same window, so splitting a batch into chunks of
    windows never changes the packing.

    Returns, for all R rows:
        tokens       (R, n)  the packed prefixes, padded with pad_id
        segment_ids  (R, n)  1 = first prefix in the row, 2 = second prefix, 0 = padding
        positions    (R, n)  position inside its own prefix (restarts at 0 for each prefix)
    and, for every target:
        pred_row, pred_col   where to read off the prediction (= last token of the prefix)
        pred_target          the token to predict
    """
    b, n, device = seqs.shape[0], seqs.shape[1] - 1, seqs.device

    # 1. plan the rows: (window, start and length of the first prefix, start and length of the second)
    plan = []
    for w in range(b):
        ends = (target_mask[w].cpu().nonzero().flatten() + 1).tolist()        # task k: prefix ends before xk
        starts = prefix_start[w].cpu()
        prefixes = sorted((k - int(starts[k - 1]), int(starts[k - 1])) for k in ends)  # (length, start)
        shortest, longest = 0, len(prefixes) - 1
        while shortest <= longest:
            (len1, start1), (len2, start2) = prefixes[longest], (0, 0)
            longest -= 1
            if shortest <= longest and len1 + prefixes[shortest][0] <= n:
                len2, start2 = prefixes[shortest]
                shortest += 1
            plan.append((w, start1, len1, start2, len2))

    # 2. build all rows from the plan at once
    plan = torch.tensor(plan, dtype=torch.long, device=device).reshape(-1, 5)
    row_window = plan[:, 0]
    start1, len1, start2, len2 = (plan[:, i:i + 1] for i in range(1, 5))  # each (R, 1)
    col = torch.arange(n, device=device)[None, :]                         # (1, n)
    in_first = col < len1                                                 # (R, n)
    in_second = (col >= len1) & (col < len1 + len2)                       # (R, n)
    is_real = in_first | in_second
    positions = torch.where(in_second, col - len1, col) * is_real         # position inside the prefix
    source = torch.where(in_second, start2, start1) + positions           # where the token comes from
    tokens = seqs[row_window[:, None], source].masked_fill(~is_real, pad_id)
    segment_ids = in_first.long() + 2 * in_second.long()

    # 3. the last token of every prefix predicts the token after the prefix
    rows = torch.arange(len(plan), device=device)
    start1, len1, start2, len2 = start1[:, 0], len1[:, 0], start2[:, 0], len2[:, 0]
    has_second = len2 > 0
    pred_row = torch.cat([rows, rows[has_second]])
    pred_col = torch.cat([len1 - 1, (len1 + len2 - 1)[has_second]])
    pred_target = torch.cat([seqs[row_window, start1 + len1], seqs[row_window, start2 + len2][has_second]])

    return tokens, segment_ids, positions, pred_row, pred_col, pred_target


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
    def __init__(self, vocab, dim=128, n_layers=4, n_heads=4, attention="causal", attend_across_lines=True,
                 fused_attention=False, position_encoding="rope"):
        """
        vocab       list of tokens (id -> token), e.g. corpus.vocab
        dim, n_layers, n_heads
                    size of the Llama network
        fused_attention
                    speed only: True uses PyTorch's fused attention kernel, False the written-out
                    attention in Attention.forward (same results up to rounding)
        attention   "causal" or "bidirectional": how the model looks at a sequence,
                    in training and in generation
        attend_across_lines
                    True:  every token can attend to all earlier lines in the window
                           (plain language modelling over a token stream)
                    False: document masking -- tokens only attend within their own line, and
                           positions restart at every line (lines = examples / documents)
        position_encoding
                    "rope":  rotary embeddings (Llama's default)
                    "alibi": a fixed penalty on attention scores that grows with distance
                    (both encode only relative distances; neither has learned position embeddings)
        """
        super().__init__()
        assert attention in ("causal", "bidirectional"), attention
        self.vocab = list(vocab)
        self.stoi = {tok: i for i, tok in enumerate(self.vocab)}
        self.pad_id, self.eol_id = self.stoi[PAD], self.stoi[EOL]
        self.dim, self.n_layers, self.n_heads = dim, n_layers, n_heads
        self.attention = attention
        self.attend_across_lines = attend_across_lines
        self.fused_attention = fused_attention
        self.position_encoding = position_encoding
        self.network = Transformer(len(self.vocab), dim, n_layers, n_heads, fused_attention, position_encoding)
        # compute counter: token positions (incl. padding) processed by the network in forward(), summed
        # over all calls. Every row has the same length n, so this is proportional to the FLOPs (about
        # 6 * parameters * tokens for forward + backward, plus attention) and independent of the hardware.
        self.forward_tokens = 0

    @classmethod
    def with_target_params(cls, vocab, target_params, n_layers=4, n_heads=4, attention="causal",
                           attend_across_lines=True, fused_attention=False, position_encoding="rope"):
        """Choose the width `dim` so that the parameter count is as close as possible to target_params."""
        best_dim, best_diff = None, float("inf")
        for dim in range(2 * n_heads, 4096 + 1, 2 * n_heads):  # head_dim must be even for RoPE
            with torch.device("meta"):  # build without allocating memory, just to count
                n = sum(p.numel() for p in Transformer(len(vocab), dim, n_layers, n_heads).parameters())
            if abs(n - target_params) < best_diff:
                best_dim, best_diff = dim, abs(n - target_params)
        return cls(vocab, best_dim, n_layers, n_heads, attention, attend_across_lines, fused_attention,
                   position_encoding)

    def forward(self, sequences, target_mask=None):
        """
        sequences    (b, n+1) raw token windows (the trainer samples these, identically for all models)
        target_mask  (b, n) bool: which next-token predictions are trained on.
                     None = all of them (language modelling).
        Both may be on the CPU: the model moves them to its own device.
        Returns the SUMMED cross-entropy over all targets, and the number of targets.
        """
        device = self.network.embed_tokens.weight.device
        if target_mask is None:
            target_mask = torch.ones_like(sequences[:, 1:], dtype=torch.bool)
        num_targets = int(target_mask.sum())  # counted before moving to the GPU: no waiting for the GPU

        if self.attention == "causal":
            sequences, target_mask = sequences.to(device), target_mask.to(device)
            inputs, targets = sequences[:, :-1], sequences[:, 1:]                  # (b, n) each
            b, n = inputs.shape
            attn_mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=sequences.device))
            attn_mask = attn_mask.expand(b, n, n)                                  # i may attend to j <= i
            positions = torch.arange(n, device=sequences.device).expand(b, n)      # 0 1 2 ... n-1
            if not self.attend_across_lines:                                       # document masking:
                start = line_starts(inputs, self.eol_id)
                attn_mask = attn_mask & (start[:, :, None] == start[:, None, :])   # ... only within the line
                positions = positions - start                                      # ... positions per line
            logits = self.network(inputs, attn_mask, positions)                    # (b, n, V)
            self.forward_tokens += inputs.numel()
            targets = targets.masked_fill(~target_mask, -100)                      # -100 = not a target
            loss_sum = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum")
            return loss_sum, num_targets

        else:  # bidirectional: the rows are planned and built on the CPU, then moved to the device
            sequences, target_mask = sequences.cpu(), target_mask.cpu()
            if self.attend_across_lines:
                prefix_start = torch.zeros_like(target_mask, dtype=torch.long)     # prefixes start at x0
            else:
                prefix_start = line_starts(sequences[:, :-1], self.eol_id)         # ... or at their line start
            packed = pack_bidirectional(sequences, target_mask, prefix_start, self.pad_id)   # one prefix per target
            tokens, segment_ids, positions, pred_row, pred_col, pred_target = (t.to(device) for t in packed)
            attn_mask = segment_ids[:, :, None] == segment_ids[:, None, :]         # attend within own prefix
            logits = self.network(tokens, attn_mask, positions)                    # (rows, n, V)
            self.forward_tokens += tokens.numel()
            pred_logits = logits[pred_row, pred_col]                               # (num_targets, V)
            loss_sum = F.cross_entropy(pred_logits, pred_target, reduction="sum")
            return loss_sum, num_targets

    @torch.no_grad()
    def generate(self, prompts, num_new_tokens):
        """
        Greedy decoding. prompts: (B, T) token ids, all of the same length.
        At every step the model runs on the whole current sequence and the LAST position
        predicts the next token. Causal: lower-triangular mask. Bidirectional: full mask --
        the current sequence is one prefix, exactly like a prefix in training.
        With document masking, attention and positions are additionally restricted to lines,
        as in training. (No KV cache: slower, but simple and correct for all settings.)
        """
        x = prompts
        for _ in range(num_new_tokens):
            B, T = x.shape
            if self.attention == "causal":
                attn_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)).expand(B, T, T)
            else:
                attn_mask = torch.ones(B, T, T, dtype=torch.bool, device=x.device)
            positions = torch.arange(T, device=x.device).expand(B, T)
            if not self.attend_across_lines:
                start = line_starts(x, self.eol_id)
                attn_mask = attn_mask & (start[:, :, None] == start[:, None, :])
                positions = positions - start
            logits = self.network(x, attn_mask, positions)
            next_token = logits[:, -1].argmax(dim=-1)
            x = torch.cat([x, next_token[:, None]], dim=1)
        return x[:, prompts.shape[1]:]

    @torch.no_grad()
    def evaluate_accuracy(self, lines, batch_size=250):
        """
        Task evaluation: exact-match accuracy on lines of the form "<prompt> = <answer>".
        The model gets "<eol> <prompt> =" (training windows also start with the <eol> in front
        of a line) and must generate "<answer> <eol>".
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        # split every line at the delimiter into prompt (incl. "=") and answer, as token ids
        examples = []
        for line in lines:
            words = line.split()
            split = words.index("=") + 1
            prompt = [self.stoi.get(w, self.stoi[UNK]) for w in [EOL] + words[:split]]
            answer = [self.stoi.get(w, self.stoi[UNK]) for w in words[split:] + [EOL]]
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

    @torch.no_grad()
    def evaluate_loss(self, lines, context_length=127, loss_on="all", batch_size=8):
        """
        Mean cross-entropy per target token on held-out lines (same units as the training loss).
        The lines become one token stream (as in training), which is cut into consecutive windows
        of context_length + 1 tokens that overlap by one token, so every token except the first
        is predicted exactly once. Each window goes through forward(), exactly like in training,
        so this works for both attention types.
        loss_on="answers" only counts the tokens after "=", and only for lines that begin inside
        the window: an answer whose prompt started in the previous window can't be predicted.
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        tokens, answer_flags, _ = encode_lines(lines, self.stoi)
        n = context_length

        starts = list(range(0, len(tokens) - 1, n))                 # window covers tokens[s : s+n+1]
        full = [s for s in starts if s + n + 1 <= len(tokens)]
        last = [s for s in starts if s + n + 1 > len(tokens)]      # the shorter last window, if any
        batches = [(full[i:i + batch_size], n + 1) for i in range(0, len(full), batch_size)]
        batches += [([s], len(tokens) - s) for s in last]

        total_loss, total_targets = 0.0, 0
        for batch_starts, length in batches:
            window = torch.tensor(batch_starts)[:, None] + torch.arange(length)
            target_mask = None                                        # all targets (language modelling)
            if loss_on == "answers":
                inputs = tokens[window][:, :-1]
                start = line_starts(inputs, self.eol_id)
                line_begins_in_window = inputs.gather(1, start) == self.eol_id
                target_mask = answer_flags[window][:, 1:] & line_begins_in_window
                if not target_mask.any():
                    continue
                target_mask = target_mask.to(device)
            loss_sum, num_targets = self(tokens[window].to(device), target_mask)
            total_loss += loss_sum.item()
            total_targets += num_targets

        self.train(was_training)
        return total_loss / total_targets

    def evaluate_perplexity(self, lines, context_length=127, loss_on="all", batch_size=8):
        """Perplexity on held-out text: exp(mean cross-entropy per target token), see evaluate_loss."""
        return math.exp(self.evaluate_loss(lines, context_length, loss_on, batch_size))

    def show_batch(self, sequence, target_mask=None):
        """Print how ONE training window (n+1 token ids) is turned into inputs, masks and targets.
        target_mask (n,) bool marks the trained predictions (None = all, language modelling)."""
        seq = sequence[None, :].cpu()                                   # (1, n+1)
        n = seq.shape[1] - 1
        mask = torch.ones(1, n, dtype=torch.bool) if target_mask is None else target_mask[None, :].cpu()
        words = [self.vocab[i] for i in seq[0].tolist()]
        start = line_starts(seq[:, :-1], self.eol_id)
        print(f"\nwindow ({n + 1} tokens = context_length + 1), "
              f"{'attending across lines' if self.attend_across_lines else 'document masking: attention only within a line'}:"
              f"\n  {' '.join(words)}\n")

        if self.attention == "causal":
            print(f"causal LM: ONE forward pass over the first n tokens; {int(mask.sum())} of {n} predictions are targets")
            positions = torch.arange(n) - (0 if self.attend_across_lines else start[0])
            for k in range(1, n + 1):
                status = "target" if mask[0, k - 1] else "not trained"
                print(f"  position {int(positions[k - 1]):3d} ({words[k - 1]:>5}) predicts {words[k]:>5}   ({status})")
            attn_mask = torch.tril(torch.ones(n, n, dtype=torch.bool))
            if not self.attend_across_lines:
                attn_mask = attn_mask & (start[0][:, None] == start[0][None, :])
            print("\nattention mask (row = query, column = key):")
            print(mask_as_text(attn_mask, words[:n]))
            return

        prefix_start = torch.zeros_like(start) if self.attend_across_lines else start
        tokens, segment_ids, positions, pred_row, pred_col, pred_target = \
            pack_bidirectional(seq, mask, prefix_start, self.pad_id)
        print(f"bidirectional LM: one prefix per target, {int(mask.sum())} of {n} possible prefixes")
        for k in range(1, n + 1):
            if mask[0, k - 1]:
                print(f"  [{' '.join(words[int(prefix_start[0, k - 1]):k])}] -> {words[k]}")

        print(f"\npacked into {len(tokens)} rows (= forward-pass rows) of {n} tokens:")
        for r in range(len(tokens)):
            row_words = [self.vocab[t] for t in tokens[r].tolist()]
            targets = [self.vocab[t] for t in pred_target[pred_row == r].tolist()]
            cols = pred_col[pred_row == r].tolist()
            print(f"  row {r}: tokens    {' '.join(row_words)}")
            print(f"         segments  {' '.join(map(str, segment_ids[r].tolist()))}")
            print(f"         positions {' '.join(map(str, positions[r].tolist()))}")
            print(f"         predict   {', '.join(f'col {c} -> {t}' for c, t in zip(cols, targets))}")

        r = int(((segment_ids == 2).any(dim=1)).nonzero()[0]) if (segment_ids == 2).any() else 0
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
        hyperparameters = dict(vocab=self.vocab, dim=self.dim, n_layers=self.n_layers, n_heads=self.n_heads,
                               attention=self.attention, attend_across_lines=self.attend_across_lines,
                               fused_attention=self.fused_attention, position_encoding=self.position_encoding)
        torch.save({"hyperparameters": hyperparameters, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device)
        model = cls(**checkpoint["hyperparameters"])
        model.load_state_dict(checkpoint["state_dict"])
        return model.to(device)

    def extra_repr(self):
        return (f"attention={self.attention}, position_encoding={self.position_encoding}, "
                f"attend_across_lines={self.attend_across_lines}, "
                f"dim={self.dim}, n_layers={self.n_layers}, "
                f"n_heads={self.n_heads}, vocab_size={len(self.vocab)}, "
                f"parameters={self.num_parameters():,}")
