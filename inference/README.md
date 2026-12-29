# Inference from scratch

[Full roadmap and progress](../README.md#inference-roadmap)

Each [assignment](assignments/) contains its own instructions and inputs.
Separate [checks](checks/) and [study guides](guides/) use the same exercise number.

| Assignment | Verification | Study material |
| --- | --- | --- |
| [01 · Causal self-attention](assignments/a01_causal_attention.py) | Compare printed outputs | — |
| [02 · KV caching](assignments/a02_kv_cache.py) | Built-in assertions | — |
| [03 · Grouped-query attention](assignments/a03_gqa.py) | Built-in assertions | — |
| [04 · Online softmax and tiled attention](assignments/a04_flash_attention.py) | [Numerical checks](checks/check_04.py) | [FlashAttention guide (PDF)](guides/04_flash_attention.pdf) |

## Run locally

These four exercises run on CPU. Set up Python 3.12 and PyTorch from the repository root.

```sh
cd inference
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch
```

From `inference/`, run any exercise directly.

```sh
python assignments/a01_causal_attention.py
python assignments/a02_kv_cache.py
python assignments/a03_gqa.py
python assignments/a04_flash_attention.py
```

## Check Assignment 04

```sh
python checks/check_04.py
```

The checker runs 26 online softmax updates and 18 tiled attention cases.
It also verifies that inputs stay unchanged. Tile sizes, traversal order and
the written answers are reviewed separately.
