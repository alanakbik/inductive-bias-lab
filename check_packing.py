"""
Sanity checks for the bidirectional packing and the gradient accumulation.

1. If we take the packed prefixes of the bidirectional LM but give every prefix a CAUSAL mask
   (instead of a bidirectional one), the last token of prefix k sees exactly what position k-1
   of the causal LM sees. So loss and gradients must be identical to the causal LM on the same
   windows and targets. Checked for language modelling (all targets) and for random target
   masks (like prefix completion), with and without document masking. This checks packing,
   prefix starts, positions, prediction indices and loss normalisation.

2. For language modelling, the packing needs n//2 + 1 rows per window (no padding for odd n).

3. Splitting a mini-batch into chunks (mini_batch_chunk_size in the trainer) must not change
   the gradient, for either attention type, with and without document masking.

4. fused_attention=True (PyTorch's fused kernel) must give the same loss and gradients as the
   written-out attention.

Checks 1, 3 and 4 run for both position encodings (RoPE and ALiBi).

    python check_packing.py
"""

import torch
import torch.nn.functional as F

from corpus import EOL, PAD, UNK
from model import TransformerLM, line_starts, pack_bidirectional

torch.manual_seed(0)
vocab = [PAD, EOL, UNK] + [str(i) for i in range(17)]
B, n = 4, 11
seqs = torch.randint(3, len(vocab), (B, n + 1))
seqs[torch.rand(B, n + 1) < 0.2] = vocab.index(EOL)  # some line breaks ...
seqs[:, 0] = vocab.index(EOL)                        # ... and every window starts at a line, as in training
target_masks = {
    "all targets (language modelling)": torch.ones(B, n, dtype=torch.bool),
    "random targets (like prefix completion)": torch.rand(B, n) < 0.3,
}


def gradients(model, seqs, target_mask, chunk_size):
    """Loss and gradient of one optimizer step, computed exactly as in Trainer.train()."""
    model.zero_grad()
    num_targets = int(target_mask.sum())
    total = 0.0
    for chunk, chunk_mask in zip(seqs.split(chunk_size), target_mask.split(chunk_size)):
        if not chunk_mask.any():
            continue
        loss_sum, _ = model(chunk, chunk_mask)
        (loss_sum / num_targets).backward()
        total += loss_sum.item() / num_targets
    return total, [p.grad.clone() for p in model.parameters()]


def max_diff(grads_a, grads_b):
    return max((a - b).abs().max().item() for a, b in zip(grads_a, grads_b))


# ------------------------------------------------------------------ 1. packing
for pe in ["rope", "alibi"]:
    for across in [True, False]:
        for name, target_mask in target_masks.items():
            causal = TransformerLM(vocab, dim=32, n_layers=2, n_heads=2, attention="causal",
                                   attend_across_lines=across, position_encoding=pe).double()
            loss_causal, grads_causal = gradients(causal, seqs, target_mask, chunk_size=B)

            # packed prefixes through the same network, but with a causal mask inside each prefix
            prefix_start = torch.zeros(B, n, dtype=torch.long) if across else line_starts(seqs[:, :-1], causal.eol_id)
            tokens, segment_ids, positions, pred_row, pred_col, pred_target = \
                pack_bidirectional(seqs, target_mask, prefix_start, causal.pad_id)
            same_segment = segment_ids[:, :, None] == segment_ids[:, None, :]
            causal_within = torch.tril(torch.ones(n, n, dtype=torch.bool))
            causal.zero_grad()
            logits = causal.network(tokens, same_segment & causal_within, positions)
            loss_packed = F.cross_entropy(logits[pred_row, pred_col], pred_target, reduction="sum") / int(target_mask.sum())
            loss_packed.backward()
            grads_packed = [p.grad.clone() for p in causal.parameters()]

            d = max_diff(grads_causal, grads_packed)
            print(f"1. {pe:5s} {'across lines' if across else 'doc. masking'} | {name}: {int(target_mask.sum())} targets in "
                  f"{len(tokens)} rows | causal {loss_causal:.10f} | packed {loss_packed.item():.10f} | grad diff {d:.1e}")
            assert abs(loss_causal - loss_packed.item()) < 1e-6 and d < 1e-6  # norms and RoPE compute in float32

# ------------------------------------------------------------------ 2. number of rows for language modelling
for length in [8, 9, 127, 128]:
    window = torch.randint(3, len(vocab), (1, length + 1))
    all_targets, from_start = torch.ones(1, length, dtype=torch.bool), torch.zeros(1, length, dtype=torch.long)
    tokens, segment_ids, *_ = pack_bidirectional(window, all_targets, from_start, 0)
    padding = int((segment_ids == 0).sum())
    print(f"2. n = {length:3d}: {len(tokens)} rows (n//2 + 1 = {length // 2 + 1}), {padding} padding tokens")
    assert len(tokens) == length // 2 + 1 and (padding == 0) == (length % 2 == 1)

# ------------------------------------------------------------------ 3. chunking
for pe in ["rope", "alibi"]:
    for attention in ["causal", "bidirectional"]:
        for across in [True, False]:
            for name, target_mask in target_masks.items():
                model = TransformerLM(vocab, dim=32, n_layers=2, n_heads=2, attention=attention,
                                      attend_across_lines=across, position_encoding=pe).double()
                loss_full, grads_full = gradients(model, seqs, target_mask, chunk_size=B)
                loss_chunked, grads_chunked = gradients(model, seqs, target_mask, chunk_size=1)
                d = max_diff(grads_full, grads_chunked)
                print(f"3. {pe:5s} {attention:13s} {'across lines' if across else 'doc. masking'} | {name}: "
                      f"one chunk {loss_full:.10f} | one window per chunk {loss_chunked:.10f} | grad diff {d:.1e}")
                assert abs(loss_full - loss_chunked) < 1e-6 and d < 1e-6

# ------------------------------------------------------------------ 4. fused attention
for pe in ["rope", "alibi"]:
    for attention in ["causal", "bidirectional"]:
        for across in [True, False]:
            target_mask = target_masks["random targets (like prefix completion)"]
            written_out = TransformerLM(vocab, dim=32, n_layers=2, n_heads=2, attention=attention,
                                        attend_across_lines=across, position_encoding=pe).double()
            fused = TransformerLM(vocab, dim=32, n_layers=2, n_heads=2, attention=attention,
                                  attend_across_lines=across, fused_attention=True, position_encoding=pe).double()
            fused.load_state_dict(written_out.state_dict())  # identical weights
            loss_a, grads_a = gradients(written_out, seqs, target_mask, chunk_size=B)
            loss_b, grads_b = gradients(fused, seqs, target_mask, chunk_size=B)
            d = max_diff(grads_a, grads_b)
            print(f"4. {pe:5s} {attention:13s} {'across lines' if across else 'doc. masking'}: written-out {loss_a:.10f} | "
                  f"fused {loss_b:.10f} | grad diff {d:.1e}")
            assert abs(loss_a - loss_b) < 1e-6 and d < 1e-6

print("OK: packing reproduces the causal LM, LM packing is optimal, the chunk size does not change the gradient, "
      "and fused attention computes the same as the written-out attention")
