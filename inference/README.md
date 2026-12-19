# Inference from scratch

Four PyTorch exercises on how transformers compute attention during inference.
Each file includes its inputs and requirements. The exercises run on CPU.

| Exercise | Focus |
| --- | --- |
| [01 · Causal attention](attention_01.py) | Implement stable softmax and test whether a future value can affect earlier outputs. |
| [02 · KV caching](kv_cache_02.py) | Compare incremental decoding with a full causal pass. |
| [03 · Grouped-query attention](gqa_03.py) | Share KV heads and preserve causality when processing chunks. |
| [04 · FlashAttention principles](flash_attention_04.py) | Compute exact attention in tiles with online normalization. |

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
```

For the fourth exercise, edit [flash_attention_04.py](flash_attention_04.py) and run
the separate numerical checks with `python check_04.py`. A function that still
raises `NotImplementedError` is reported as pending. The checks compare numerical
results and verify that inputs are unchanged. Review tile storage and traversal
separately.
