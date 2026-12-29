# Inference from scratch

[Full roadmap and progress](../README.md#inference-roadmap)

These PyTorch exercises run on CPU. Each file includes its inputs and requirements.

| Exercise | Focus |
| --- | --- |
| [01 · Causal attention](attention_01.py) | Implement stable softmax and test whether a future value can affect earlier outputs. |
| [02 · KV caching](kv_cache_02.py) | Compare incremental decoding with a full causal pass. |
| [03 · Grouped-query attention](gqa_03.py) | Share KV heads and preserve causality when processing chunks. |
| [04 · FlashAttention principles](flash_attention_04.py) | Compute exact attention in tiles with online normalization. [Study guide](flash_attention_04.pdf) · [Checks](check_04.py) |

## Run locally

From the repository root, use Python 3.12 and PyTorch.

```sh
cd inference
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch
python attention_01.py
python kv_cache_02.py
python gqa_03.py
python flash_attention_04.py
python check_04.py
```

For Assignment 04, `check_04.py` checks 26 online softmax updates and 18 tiled
attention cases. It verifies that inputs stay unchanged. Tile sizes, traversal
order and the written answers are reviewed separately.
