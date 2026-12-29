"""Assignment 04 · FlashAttention principles on CPU

Goal
    Compute exact scaled dot-product attention in tiles. Keep the result of
    normalizing over the entire sequence, even when a later block contains
    the largest score seen so far. This is a forward-pass exercise in PyTorch.
    You do not need CUDA, a fused kernel, a backward pass or a benchmark.

Setup
    One sequence, one head. Q, K and V are already projected. Inputs are CPU
    float32 tensors. Assume valid shapes, finite Q/K/V and positive sizes.
    All outputs must be CPU float32. Leave the caller's tensors unchanged.

Rules
    Write both functions and answer the three questions at the bottom.
    Use ordinary PyTorch tensor operations. No built-in softmax, log_softmax,
    logsumexp, attention APIs or calls to your earlier attention functions.
    No Python loops over individual rows, heads or features. Tile loops are OK.
    You may add helpers. Do not change the public signatures or input fixture.

    Run from inference/ with .venv/bin/python assignments/a04_flash_attention.py.
    The separate reviewer checks are in checks/check_04.py. No test writing required.
    Suggested time: 90 minutes. All requirements are in this file.
"""

import torch


def online_softmax_update(
    scores: torch.Tensor,
    prev_max: torch.Tensor,
    prev_denom: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Task 1. Update the statistics for a stable softmax over a stream.

    Each of R rows is an independent stream. The current scores have shape
    (R, B) and contain B new columns. Earlier columns are no longer available.
    Blocks can have different widths. The two input state tensors have shape
    (R,) and describe all preceding columns. Their initial values are -inf
    for prev_max and zero for prev_denom.

    Return (new_max, new_denom), each of shape (R,). For each row, these are
    the maximum over every column seen so far and the stable softmax denominator
    over those same columns, measured relative to that maximum. The denominator
    is the sum of the exponentials of the shifted scores, before division.

    Scores may be finite or -inf. Masked positions contribute no probability.
    If a row has never seen a finite score, its state must be (-inf, 0).
    Handle a changed maximum, a tied maximum and an entirely masked block.
    Do not retain old scores or keep state outside the returned tensors.
    """
    block_max = scores.amax(dim=1)                          # (R,)
    new_max = torch.maximum(prev_max, block_max)            # (R,) max over everything seen

    # A row that has only seen -inf would compute -inf - (-inf) = nan, so shift it by 0.
    shift = torch.where(new_max.isfinite(), new_max, 0.0)   # (R,)

    old_part = prev_denom * torch.exp(prev_max - shift)     # old sum, re-measured against the new max
    new_part = torch.exp(scores - shift.unsqueeze(1)).sum(dim=1)  # this block, measured against the new max
    new_denom = old_part + new_part
    return new_max, new_denom


def tiled_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_block_size: int,
    kv_block_size: int,
    causal: bool = True,
) -> torch.Tensor:
    """Task 2. Return the final attention output of shape (N, D).

    Each input has shape (N, D). Use standard dot-product attention scaled by
    the square root of D. Every query has one distribution over all its allowed
    keys. In causal mode position i can see positions 0 through i, inclusive.
    In noncausal mode every position can see all N keys.

    Work on at most q_block_size queries and kv_block_size key/value pairs
    at once. Use online normalization. Process each query/key tile at most
    once, without a second sweep to compute the output. You may skip fully
    masked tiles. Task 1 and Task 2 may share code or be implemented separately.

    Never build, retain or concatenate a full sequence of score, probability
    or mask tiles. Any one such matrix must fit in the requested tile bounds.
    The inputs, output and per-query running state are separate from this limit.
    A single tile may cover the whole sequence when both block sizes allow it.

    Support unequal block sizes, short final tiles, blocks larger than N and
    N = 1. Results must be finite and agree with full attention for either
    causal setting within atol=1e-5 and rtol=1e-5 on the supplied checks.
    """
    N, D = q.shape
    output = torch.empty_like(q)

    for q_start in range(0, N, q_block_size):
        q_end = min(q_start + q_block_size, N)
        q_tile = q[q_start:q_end]                          # (R, D)
        q_pos = torch.arange(q_start, q_end)               # (R,)
        R = q_end - q_start

        # Running state for this query tile, carried across key tiles.
        row_max = torch.full((R,), -torch.inf)             # (R,)
        row_denom = torch.zeros(R)                         # (R,)
        row_top = torch.zeros(R, D)                        # (R, D) running sum of weight * value

        for k_start in range(0, N, kv_block_size):
            if causal and k_start > q_end - 1:
                break                                      # this and every later key tile is in the future
            k_end = min(k_start + kv_block_size, N)
            k_tile = k[k_start:k_end]                      # (B, D)
            v_tile = v[k_start:k_end]                      # (B, D)

            scores = q_tile @ k_tile.T / D**0.5            # (R, B)
            if causal:
                k_pos = torch.arange(k_start, k_end)       # (B,)
                mask = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
                scores = scores.masked_fill(mask, -torch.inf)

            # Same update as Task 1, plus the running top of the fraction.
            new_max = torch.maximum(row_max, scores.amax(dim=1))
            shift = torch.where(new_max.isfinite(), new_max, 0.0)
            rescale = torch.exp(row_max - shift)                  # (R,)
            weights = torch.exp(scores - shift.unsqueeze(1))      # (R, B)

            row_denom = row_denom * rescale + weights.sum(dim=1)
            row_top = row_top * rescale.unsqueeze(1) + weights @ v_tile
            row_max = new_max

        output[q_start:q_end] = row_top / row_denom.unsqueeze(1)

    return output


if __name__ == "__main__":
    # Scratch inputs for Task 1. Columns arrive in the order shown.
    score_blocks = (
        torch.tensor([[3.0, -2.0], [-torch.inf, -torch.inf], [1.0, 1.0]]),
        torch.tensor([[1000.0], [-4.0], [1.0]]),
        torch.tensor([[2.0, 4.0], [-torch.inf, -torch.inf], [5.0, -3.0]]),
    )
    initial_max = torch.full((3,), -torch.inf)
    initial_denom = torch.zeros(3)

    # Scratch inputs for Task 2. Both block sizes leave a partial final tile.
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(13, 8, generator=rng)
    k = torch.randn(13, 8, generator=rng)
    v = torch.randn(13, 8, generator=rng)
    q_block_size, kv_block_size = 4, 5

    # Use this space for any experiments you want to run.
    print(f"Loaded {len(score_blocks)} score blocks and Q, K, V of shape {tuple(q.shape)}.")
    print("Run .venv/bin/python checks/check_04.py to check your work.")

    # Task 3. Answer briefly in comments. Show your reasoning.
    # 1. Why can averaging the attention outputs of two equally wide KV blocks
    #    give the wrong result? Give a concrete example.
    #    Because the values need to be weighted by the softmax of the scores,
    #    and the average of the scores will increase the lesser one and decres the greater one.
    #    so we need rescaling to avoid this and make it normalized across blocks.
    #    block A has score 10 and value 1, and block B has score 0 and value 0.
    #    Each block on its own outputs its value, so the average is 0.5.
    #    The real softmax weights are e¹⁰ versus e⁰, which is about 22,026 to 1,
    #    so the true answer is about 1. Averaging is wrong because it gives each
    #    block half the weight, no matter how large that block's scores are.
    # 2. For a causal query tile covering zero-based positions 4–7, which
    #    entries of the key tile covering 5–9 may each query attend to?
    #    4 - none, 5 - 5, 6 - [5,6], 7 - [5,7]
    # 3. For N = 8192, compare the bytes and MiB for one full float32 score
    #    matrix with one 64-by-128 score tile. Count only the scores for one
    #    head. What happens to the amount of dot-product work in noncausal
    #    attention when you use tiles? One MiB is 2**20 bytes.
    #    Full matrix: 8192 * 8192 = 67,108,864 scores * 4 B = 268,435,456 B = 256 MiB.
    #    One tile: 64 * 128 = 8,192 scores * 4 B = 32,768 B = 0.03125 MiB (8192x smaller).
    #    Dot products stay the same: 128 query tiles * 64 key tiles * 8,192 = 67,108,864,
    #    the same as the full matrix. Tiling only saves memory (plus a little rescaling work).
