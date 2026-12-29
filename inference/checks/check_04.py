"""Independent numerical checks for Assignment 04. Run from inference/ with python checks/check_04.py."""

import sys
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

# Allow direct execution from any working directory, including checks/.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __package__ == "inference.checks":
    from ..assignments.a04_flash_attention import online_softmax_update, tiled_attention
else:
    from assignments.a04_flash_attention import online_softmax_update, tiled_attention


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def unchanged(args, originals):
    for arg, original in zip(args, originals):
        torch.testing.assert_close(arg, original, atol=0, rtol=0)


def check_streams():
    rng = torch.Generator().manual_seed(89)
    cases = [
        (torch.tensor([[0.0]]), (1,)),
        (torch.tensor([[1000.0, -900.0, 1001.0, 1001.0],
                       [-torch.inf, -torch.inf, -2.0, -torch.inf],
                       [-50.0, -50.0, -torch.inf, -torch.inf],
                       [-torch.inf, -torch.inf, -torch.inf, -torch.inf]]), (2, 1, 1)),
        (torch.randn(9, 23, generator=rng), (1, 6, 2, 11, 3)),
        (torch.randn(5, 17, generator=rng) * 15, (1,) * 17),
    ]
    count = 0
    for data, widths in cases:
        maximum = torch.full((data.size(0),), -torch.inf)
        denominator = torch.zeros_like(maximum)
        end = 0
        for block in data.split(widths, dim=1):
            end += block.size(1)
            args = (block, maximum, denominator)
            originals = [x.clone() for x in args]
            maximum, denominator = online_softmax_update(*args)
            unchanged(args, originals)

            # The oracle has the entire prefix. The submitted update sees one block.
            prefix = data[:, :end].double()
            peak = prefix.amax(dim=1)
            mass = torch.logsumexp(prefix, dim=1)
            expected = torch.where(peak.isfinite(), (mass - peak).exp(), 0.0)
            close(maximum, peak.float())
            close(denominator, expected.float())
            count += 1
    return f"{count} stream updates"


def check_attention():
    rng = torch.Generator().manual_seed(123)
    cases = [
        # N, D, query tile, KV tile, input scale
        (1, 1, 1, 1, 1.0),
        (3, 7, 9, 8, 1.0),
        (7, 4, 1, 1, 1.0),
        (13, 8, 4, 5, 1.0),
        (13, 8, 5, 4, 1.0),
        (17, 3, 2, 9, 0.0),
        (19, 5, 8, 2, 1.0),
        (25, 8, 6, 7, 2.0),
        (61, 16, 11, 8, 1.0),
    ]
    count = 0
    for n, d, bq, bkv, scale in cases:
        q = torch.randn(n, d, generator=rng) * scale
        k = torch.randn(n, d, generator=rng) * scale
        v = torch.randn(n, d, generator=rng)
        for causal in (True, False):
            args = (q, k, v)
            originals = [x.clone() for x in args]
            expected = scaled_dot_product_attention(q, k, v, is_causal=causal)
            out = tiled_attention(q, k, v, bq, bkv, causal=causal)
            unchanged(args, originals)
            close(out, expected)
            count += 1
    return f"{count} attention cases"


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        for task, check in [("Task 1", check_streams), ("Task 2", check_attention)]:
            try:
                result = check()
            except NotImplementedError:
                print(f"{task} pending")
            else:
                print(f"{task} passed ({result})")
    print("Tile storage, traversal and written answers are reviewed separately.")
