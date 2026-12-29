"""Assignment 03 · Grouped-query attention with a KV cache

Goal
    Make one attention function work for a full prompt, a single new token,
    and several new tokens arriving together. Prove that splitting the same
    sequence into different chunks leaves every token's output unchanged.

Run from the inference folder
    .venv/bin/python assignments/a03_gqa.py

Setup
    One sequence, one layer, CPU float32. Q, K and V are already projected.
    All tensors use (tokens, heads, features per head) order. There is no
    batch axis, output projection, positional encoding, dropout or padding.

    Hq is the number of query heads. Hkv is the number of key/value heads.
    Each KV head serves an equal-sized, contiguous group of query heads,
    in ascending head order. Hq is a positive multiple of Hkv. D is the
    width of each head. Each query head produces its own D-dimensional output.

    Use scaled dot-product attention independently for each query head.
    A query may attend to its own position and all earlier positions in the
    original sequence. This rule applies inside a chunk as well as across chunks.

Rules
    Complete all four tasks in this file. Time target: 75 minutes.
    Use ordinary PyTorch tensor operations. torch.softmax is allowed.
    No built-in attention, transformer or cache APIs. Leave earlier files alone.
    Support all valid head counts and positive sequence lengths and widths.
    Assume valid inputs. No error handling, GPU code or benchmarks required.
"""

import torch

if __package__:
    from .a01_causal_attention import causal_attention
else:
    from a01_causal_attention import causal_attention


def reference_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """Task 1. Write an independent full-sequence reference.

    Inputs: q (N, Hq, D), k and v (N, Hkv, D).
    Return the final attention outputs (N, Hq, D) in query-head order.

    Use your Assignment 01 causal_attention for each query head. It accepts
    two-dimensional inputs of shape (N, D). Python loops are allowed here.
    Do not call cached_gqa or share head-selection code with it.
    """
    Hq = q.shape[1] # Number of query heads
    Hkv = k.shape[1] # Number of key/value heads
    group_size = Hq // Hkv # Number of queries per KV head

    outputs = []
    for h in range(Hq):
        kv_head = h // group_size # the KV head responsible for this query
        out_h = causal_attention(q[:, h, :], k[:, kv_head, :], v[:, kv_head, :])
        outputs.append(out_h)  # attention for that query head
    return torch.stack(outputs, dim = 1)



def cached_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Task 2. Process a chunk of C new tokens after P cached tokens.

    Inputs
        q                  (C, Hq, D)    new queries only
        k, v               (C, Hkv, D)   new keys and values only
        k_cache, v_cache   (P, Hkv, D)   earlier tokens in sequence order

    Return a tuple in this order
        output             (C, Hq, D)      final outputs for the new tokens
        new_k_cache        (P + C, Hkv, D) all keys in sequence order
        new_v_cache        (P + C, Hkv, D) all values in sequence order

    P may be zero. In that case each cache is an empty tensor with shape
    (0, Hkv, D). C is always positive. Keep all inputs and old caches unchanged.
    Store only Hkv heads in each returned cache. Temporary tensors are allowed.

    Vectorize this function. No Python loops over tokens or heads. No calls
    to either reference_gqa or causal_attention. Use only the supplied inputs.
    """
    C, Hq, D = q.shape
    P, Hkv, _ = k_cache.shape
    G = Hq // Hkv  # query heads per KV head
    T = P + C
    new_k_cache = torch.cat((k_cache, k), dim=0)
    new_v_cache = torch.cat((v_cache, v), dim=0)

    # Each KV head is one batch. Its G query heads each contribute C rows.
    grouped_q = q.reshape(C, Hkv, G, D).permute(1, 2, 0, 3)  # (Hkv, G, C, D)
    q_rows = grouped_q.reshape(Hkv, G * C, D)

    # Both permutations are views of the compact caches.
    keys_t = new_k_cache.permute(1, 2, 0)  # (Hkv, D, T)
    values = new_v_cache.permute(1, 0, 2)  # (Hkv, T, D)
    scores = torch.bmm(q_rows, keys_t)     # (Hkv, G*C, T)

    # Restore the token axis so every head uses the same offset causal mask.
    scores = scores.reshape(Hq, C, T) / D**0.5
    mask = torch.ones(C, T, dtype=torch.bool, device=q.device).triu(diagonal=P + 1)
    weights = torch.softmax(scores.masked_fill(mask, -torch.inf), dim=-1)

    # Each row now mixes the values of its own KV head.
    output = torch.bmm(weights.reshape(Hkv, G * C, T), values)
    output = output.reshape(Hq, C, D).transpose(0, 1)  # (C, Hq, D)
    return output, new_k_cache, new_v_cache


def make_inputs(h_kv: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reproducible test data for seven tokens, eight query heads and width four."""
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(7, 8, 4, generator=rng)
    k = torch.randn(7, h_kv, 4, generator=rng)
    v = torch.randn(7, h_kv, 4, generator=rng)
    return q, k, v


if __name__ == "__main__":
    # Task 3. Write and run your own tests below.
    HEAD_COUNTS = (2, 8, 1)
    CHUNK_SIZES = ((7,), (4, 1, 1, 1), (3, 2, 2))

    # A. Use make_inputs for each Hkv in HEAD_COUNTS. Compute a full reference
    #    with Task 1. Run every chunk schedule for every head count (9 runs).
    #    A schedule lists consecutive chunk lengths. Start each run with fresh
    #    empty caches. Use the returned caches for the next call in that run.
    #
    # B. After every call, assert all three return shapes. Check the output
    #    against the corresponding reference rows. Check each returned cache
    #    against the original K or V prefix processed so far. Verify that the
    #    input caches still contain their original data.
    #
    # C. Add a separate causality test with Hkv=2 and schedule (3, 2, 2).
    #    Change only token 5's value vectors (one-based token numbering).
    #    Compare two runs of cached_gqa. Assert that outputs 1–4 are unchanged
    #    and token 5's output changes. Choose a perturbation that makes this
    #    observable. Do not require any particular result for tokens 6–7.
    #
    # D. Use torch.testing.assert_close with atol=1e-5 and rtol=1e-5 for
    #    numerical equality. Print a success message only after all tests pass.
    #    Loops are allowed in the tests.

    def check(actual, expected):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def run_schedule(q, k, v, schedule, ref=None):
        """Feed the sequence to cached_gqa chunk by chunk, checking every call.

        Returns all outputs joined in token order, shape (N, Hq, D).
        """
        Hq, D = q.shape[1], q.shape[2]
        Hkv = k.shape[1]
        k_cache = torch.zeros(0, Hkv, D)
        v_cache = torch.zeros(0, Hkv, D)
        outputs = []
        start = 0
        for C in schedule:
            end = start + C
            k_before, v_before = k_cache.clone(), v_cache.clone()
            out, new_k, new_v = cached_gqa(
                q[start:end], k[start:end], v[start:end], k_cache, v_cache
            )

            assert out.shape == (C, Hq, D)
            assert new_k.shape == (end, Hkv, D)
            assert new_v.shape == (end, Hkv, D)
            if ref is not None:
                check(out, ref[start:end])
            check(new_k, k[:end])
            check(new_v, v[:end])
            check(k_cache, k_before)
            check(v_cache, v_before)

            outputs.append(out)
            k_cache, v_cache = new_k, new_v
            start = end
        return torch.cat(outputs, dim=0)

    for Hkv in HEAD_COUNTS:
        q, k, v = make_inputs(Hkv)
        ref = reference_gqa(q, k, v)
        for schedule in CHUNK_SIZES:
            run_schedule(q, k, v, schedule, ref)

    q, k, v = make_inputs(2)
    v_changed = v.clone()
    v_changed[4] += 10.0  # token 5 in one-based numbering
    out_original = run_schedule(q, k, v, (3, 2, 2))
    out_changed = run_schedule(q, k, v_changed, (3, 2, 2))
    check(out_changed[:4], out_original[:4])
    assert not torch.allclose(out_changed[4], out_original[4], atol=1e-5, rtol=1e-5)

    print("All GQA checks passed: 9 chunked runs and the causality test.")

    # Task 4. Answer in comments here. Show your reasoning.
    #
    # 1. For Hq=8 and Hkv=2, which queries share each KV head? Must two
    #    query heads sharing a KV head produce identical outputs? Why?
    #    queries [0-3] share head 0, and queries [4,7] share head 1.
    #    no, it wont because the queries differ. that's the whole reason why it works

    # 2. For the second chunk of (3, 2, 2), list the token positions each
    #    new query may attend to. Use one-based numbering. Would the same
    #    causal mask you used for a fresh two-token prompt work unchanged?
    #    no, we will need diagonal = P + 1, where P is the prior tokens.

    # 3. Consider one sequence with 4,096 cached tokens across 32 layers.
    #    Each layer has 32 query heads, width 128, and uses BF16 (2 bytes
    #    per element). Calculate total K + V storage for 32, 8 and 1 KV heads
    #    per layer. Report bytes and MiB for each case and show the arithmetic.
    #    Ignore allocator overhead, padding and temporaries. 1 MiB = 2**20 bytes.
    #    2 * 32 * 128 * 2 * 4096 = 2^26 Bytes. Q does not matter, it's not cached.
