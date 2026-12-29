"""Assignment 02 · Single-head attention with a KV cache

Goal
    Process a prompt once, then process one new token at a time. Prove that
    every token gets the same attention output as in a full causal pass.

Run from the inference folder
    .venv/bin/python assignments/a02_kv_cache.py

Setup
    One sequence, one layer, one head. Use the supplied CPU float32 tensors.
    X contains 7 token representations, each with 12 features. The remaining
    tokens after the prompt are already given. No token sampling is needed.
    W_q, W_k and W_v are fixed bias-free projection weights. Each has shape
    (8, 12), with one row per output feature, as in torch.nn.Linear.
    Return attention outputs in the 8-dimensional head space. There is no
    output projection, positional encoding, dropout or residual connection.

Rules
    Write your own projections and cache handling using PyTorch tensor ops.
    You may use torch.softmax and your Assignment 01 causal_attention function.
    Use causal_attention only for prefill and the full-sequence reference.
    No built-in attention or cache APIs. Leave a01_causal_attention.py unchanged.
    Pass all state explicitly. Keep the inputs and previously returned caches
    unchanged. Both functions must work for different positive prompt lengths.

Complete all four tasks below. The time target is 60 minutes.
"""

import torch

if __package__:
    from .a01_causal_attention import causal_attention
else:
    from a01_causal_attention import causal_attention


def prefill(
    x: torch.Tensor,
    W_q: torch.Tensor,
    W_k: torch.Tensor,
    W_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Task 1. Process the entire prompt in one causal attention pass.

    Input x has shape (P, 12) for P prompt tokens. Return a tuple in this order:
        output    (P, 8)  final attention output for every prompt token
        k_cache   (P, 8)  projected keys in token order
        v_cache   (P, 8)  projected values in token order
    """
    q_proj = x @ W_q.T
    k_proj = x @ W_k.T
    v_proj = x @ W_v.T
    output = causal_attention(q_proj, k_proj, v_proj)
    return output, k_proj, v_proj


def decode_step(
    x_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    W_q: torch.Tensor,
    W_k: torch.Tensor,
    W_v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Task 2. Process exactly one new token with T prior tokens cached.

    x_new has shape (1, 12). Each input cache has shape (T, 8).
    Compute scaled single-head attention for the new position. The token may
    attend to all prior positions and itself. Do not recompute projections
    or attention outputs for earlier tokens. Do not read the full sequence.

    Return a tuple in this order:
        output       (1, 8)      final attention output for the new token
        new_k_cache  (T + 1, 8)  keys through the new token, in token order
        new_v_cache  (T + 1, 8)  values through the new token, in token order
    """
    q_proj = x_new @ W_q.T
    k_proj = x_new @ W_k.T
    v_proj = x_new @ W_v.T

    new_k_cache = torch.cat((k_cache, k_proj), dim=0)
    new_v_cache = torch.cat((v_cache, v_proj), dim=0)
    attention_score = q_proj @ new_k_cache.T # (1, T + 1)
    attention_score = attention_score / (new_k_cache.shape[1]**0.5)
    attention_score = torch.softmax(attention_score, dim=1)
    output = attention_score @ new_v_cache # (1, 8)
    return output, new_k_cache, new_v_cache


if __name__ == "__main__":
    torch.manual_seed(42)
    X = torch.randn(7, 12)
    W_q = torch.randn(8, 12) * 0.25
    W_k = torch.randn(8, 12) * 0.25
    W_v = torch.randn(8, 12) * 0.25

    out, k, v = prefill(X[:4], W_q, W_k, W_v)
    print(out.shape, k.shape, v.shape)

    # Task 3. Write and run your own correctness checks here.
    #
    # A. Compute a reference output of shape (7, 8) using all seven tokens,
    #    the supplied weights and Assignment 01. This reference must be
    #    independent of prefill and decode_step.

    ref_q = X @ W_q.T
    ref_k = X @ W_k.T
    ref_v = X @ W_v.T
    ref_out = causal_attention(ref_q, ref_k, ref_v)

    # B. Use the first four tokens as the prompt. Process the remaining
    #    tokens in order, one decode_step call per token. Repeat the whole
    #    test with a fresh one-token prompt and six decode steps.
    def check(actual, expected):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    # C. For both runs, check all three return shapes after every call.
    #    Assert that the prompt outputs and every decoded output match the
    #    corresponding reference rows. Also check both caches against the
    #    reference keys and values for the tokens processed so far.
    for P in (4, 1):
        out, k, v = prefill(X[:P], W_q, W_k, W_v)
        assert out.shape == (P, 8)
        assert k.shape == (P, 8)
        assert v.shape == (P, 8)
        check(out, ref_out[:P])
        check(k, ref_k[:P])
        check(v, ref_v[:P])

        for t in range(P, 7):
            out_t, k, v = decode_step(X[t:t+1], k, v, W_q, W_k, W_v)
            assert out_t.shape == (1, 8)
            assert k.shape == (t + 1, 8)
            assert v.shape == (t + 1, 8)
            check(out_t, ref_out[t:t+1])
            check(k, ref_k[:t+1])
            check(v, ref_v[:t+1])

    # D. Use torch.testing.assert_close with atol=1e-5 and rtol=1e-5 for
    #    numerical comparisons. Print a success message only after all checks
    #    pass. No particular print format is required.
    print("All KV cache checks passed for prompt lengths 4 and 1.")

    # Task 4. Write short answers in comments below.
    # 1. In this exact decode setup, is an explicit causal mask necessary?
    #    Explain which positions are available to the new query.
    # No, because there's nothing to the right of the new token.
    # 2. Which computations does the cache save? What work still grows with T?
    # The cache saves the computation of query and key projections.
    # calculating the attention still grows with T.
    # 3. With 4,096 tokens cached, how many bytes do K and V together occupy
    #    for this single head in float32? Show your arithmetic. Count only
    #    the stored tensor elements, ignoring temporary copies and overhead.
    # 4096 * 8 * 4 * 2 = 262144 bytes
