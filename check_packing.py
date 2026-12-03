"""
Sanity check for the bidirectional packing in train.py.

If we take the packed prefixes of the bidirectional LM but give every prefix a CAUSAL
mask (instead of a bidirectional one), the last token of prefix k sees exactly what
position k-1 of the causal LM sees. So the loss and the gradients must be identical
to those of the causal LM on the same sequences. This checks that the packing, the
positions, the prediction indices and the loss normalisation are all correct.

    python check_packing.py
"""

import torch
import torch.nn.functional as F

from model import Transformer
from train import pack_bidirectional

torch.manual_seed(0)
vocab_size, B, n, pad_id = 20, 3, 11, 0
model = Transformer(vocab_size, dim=32, n_layers=2, n_heads=2).double()
seqs = torch.randint(1, vocab_size, (B, n + 1))
num_targets = B * n

# causal LM, exactly as in train.py
inputs, targets = seqs[:, :-1], seqs[:, 1:]
attn_mask = torch.tril(torch.ones(n, n, dtype=torch.bool)).expand(B, n, n)
logits = model(inputs, attn_mask, torch.arange(n).expand(B, n))
loss_causal = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1), reduction="sum") / num_targets
model.zero_grad()
loss_causal.backward()
grads_causal = [p.grad.clone() for p in model.parameters()]

# packed prefixes, but with a causal mask inside each prefix
tokens, segment_ids, positions, pred_row, pred_col, pred_target = pack_bidirectional(seqs, pad_id)
same_segment = segment_ids[:, :, None] == segment_ids[:, None, :]
causal_within = torch.tril(torch.ones(n, n, dtype=torch.bool))
model.zero_grad()
loss_packed = 0.0
for r0 in range(0, len(tokens), 4):  # small micro-batches to also test the accumulation
    r1 = r0 + 4
    logits = model(tokens[r0:r1], same_segment[r0:r1] & causal_within, positions[r0:r1])
    sel = (pred_row >= r0) & (pred_row < r1)
    loss = F.cross_entropy(logits[pred_row[sel] - r0, pred_col[sel]], pred_target[sel], reduction="sum") / num_targets
    loss.backward()
    loss_packed += loss.item()

max_grad_diff = max((g - p.grad).abs().max().item() for g, p in zip(grads_causal, model.parameters()))
print(f"loss causal {loss_causal.item():.10f} | loss packed {loss_packed:.10f} | max grad diff {max_grad_diff:.2e}")
assert abs(loss_causal.item() - loss_packed) < 1e-6 and max_grad_diff < 1e-6  # norms and RoPE compute in float32
print("OK: packed prefixes with causal masks reproduce the causal LM exactly")
