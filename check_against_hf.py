"""
Optional: verify that model.py computes the same function as Hugging Face's Llama.

Builds a LlamaForCausalLM with the same configuration, copies its weights into our
Transformer (the module names are the same), and compares the logits.
Needs `pip install transformers` (only for this script).

    python check_against_hf.py
"""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from model import Transformer, llama_mlp_hidden_dim  # the network inside TransformerLM

vocab_size, dim, n_layers, n_heads, T = 40, 128, 4, 4, 32

config = LlamaConfig(
    vocab_size=vocab_size, hidden_size=dim, num_hidden_layers=n_layers,
    num_attention_heads=n_heads, num_key_value_heads=n_heads,
    intermediate_size=llama_mlp_hidden_dim(dim), rms_norm_eps=1e-6, rope_theta=10000.0,
    tie_word_embeddings=False, attention_bias=False, mlp_bias=False,
)
hf = LlamaForCausalLM(config).double().eval()
ours = Transformer(vocab_size, dim, n_layers, n_heads).double().eval()

# HF names are "model.layers.0.self_attn.q_proj.weight", ours are "layers.0.self_attn.q_proj.weight"
hf_state = {k.removeprefix("model."): v for k, v in hf.state_dict().items()}
ours.load_state_dict(hf_state)

tokens = torch.randint(0, vocab_size, (2, T))
with torch.no_grad():
    logits_hf = hf(tokens).logits  # HF applies a causal mask by default
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool)).expand(2, T, T)
    logits_ours = ours(tokens, causal, torch.arange(T).expand(2, T))

diff = (logits_hf - logits_ours).abs().max().item()
print(f"max |logits_hf - logits_ours| = {diff:.2e}")
assert diff < 1e-5  # norms and RoPE compute in float32
print("OK: model.py and HF LlamaForCausalLM compute the same function")
