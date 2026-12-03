"""
Sanity checks for the bidirectional packing and the gradient accumulation.

1. If we take the packed prefixes of the bidirectional LM but give every prefix a CAUSAL
   mask (instead of a bidirectional one), the last token of prefix k sees exactly what
   position k-1 of the causal LM sees. So loss and gradients must be identical to the
   causal LM on the same sequences. This checks packing, positions, prediction indices
   and loss normalisation.

2. Splitting a mini-batch into chunks (mini_batch_chunk_size in the trainer) must not
   change the gradient, for either attention type.

    python check_packing.py
"""

import torch
import torch.nn.functional as F

from corpus import EOL, PAD
from model import TransformerLM, pack_bidirectional

torch.manual_seed(0)
vocab = [PAD, EOL] + [str(i) for i in range(18)]
B, n = 3, 11
seqs = torch.randint(2, len(vocab), (B, n + 1))
num_targets = B * n


def gradients(model, seqs, chunk_size):
    """Gradient of one optimizer step, computed exactly as in Trainer.train()."""
    model.zero_grad()
    total = 0.0
    for chunk in seqs.split(chunk_size):
        loss_sum, _ = model(chunk)
        (loss_sum / num_targets).backward()
        total += loss_sum.item() / num_targets
    return total, [p.grad.clone() for p in model.parameters()]


def max_diff(grads_a, grads_b):
    return max((a - b).abs().max().item() for a, b in zip(grads_a, grads_b))


# ------------------------------------------------------------------ 1. packing
causal = TransformerLM(vocab, dim=32, n_layers=2, n_heads=2, attention="causal").double()
loss_causal, grads_causal = gradients(causal, seqs, chunk_size=B)

# packed prefixes through the same network, but with a causal mask inside each prefix
tokens, segment_ids, positions, pred_row, pred_col, pred_target = pack_bidirectional(seqs, causal.pad_id)
same_segment = segment_ids[:, :, None] == segment_ids[:, None, :]
causal_within = torch.tril(torch.ones(n, n, dtype=torch.bool))
causal.zero_grad()
logits = causal.network(tokens, same_segment & causal_within, positions)
loss_packed = F.cross_entropy(logits[pred_row, pred_col], pred_target, reduction="sum") / num_targets
loss_packed.backward()
grads_packed = [p.grad.clone() for p in causal.parameters()]

d = max_diff(grads_causal, grads_packed)
print(f"1. causal loss {loss_causal:.10f} | packed loss {loss_packed.item():.10f} | max grad diff {d:.1e}")
assert abs(loss_causal - loss_packed.item()) < 1e-6 and d < 1e-6  # norms and RoPE compute in float32

# ------------------------------------------------------------------ 2. chunking
for attention in ["causal", "bidirectional"]:
    model = TransformerLM(vocab, dim=32, n_layers=2, n_heads=2, attention=attention).double()
    loss_full, grads_full = gradients(model, seqs, chunk_size=B)
    loss_chunked, grads_chunked = gradients(model, seqs, chunk_size=1)
    d = max_diff(grads_full, grads_chunked)
    print(f"2. {attention:13s}: loss one chunk {loss_full:.10f} | one sequence per chunk "
          f"{loss_chunked:.10f} | max grad diff {d:.1e}")
    assert abs(loss_full - loss_chunked) < 1e-6 and d < 1e-6

print("OK: packing reproduces the causal LM, and the chunk size does not change the gradient")
