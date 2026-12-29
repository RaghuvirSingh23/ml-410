# ML-410

I’m building a small LLM inference server, starting with a single attention head. Each exercise pairs an implementation with a way to check correctness or measure performance.

[Inference roadmap](#inference-roadmap) · [Run locally](#run-locally) · [microgpt-fast](https://github.com/RaghuvirSingh23/microgpt-fast)

## Inference roadmap

**4 assignments complete.** The current assignment is **[05 · GPU architecture and the roofline model](a05_roofline.py)**.

### Attention fundamentals

- [x] **[01 · Causal self-attention](a01_causal_attention.py)** — Implement stable softmax and causal masking. Check that changing a future value leaves earlier outputs unchanged.
- [x] **[02 · KV caching](a02_kv_cache.py)** — Split a sequence into prefill and single-token decode steps. Compare every output and cache entry with a full pass.
- [x] **[03 · Multi-head, multi-query and grouped-query attention](a03_gqa.py)** — Share KV heads across query groups, preserve causality across chunks and eliminate repeated KV tensors. [GQA paper](https://arxiv.org/abs/2305.13245)
- [x] **[04 · Online softmax and tiled attention](a04_flash_attention.py)** — Implement tiled attention on CPU and compare causal and noncausal outputs with PyTorch. [FlashAttention paper](https://arxiv.org/abs/2205.14135)

### GPU performance engineering

- [ ] **[05 · GPU architecture and the roofline model](a05_roofline.py)** — Estimate operations and bytes moved by a dense layer during prefill and decode. Predict when the bottleneck changes, then compare predicted latencies with GPU timings. [Roofline paper](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) · [NVIDIA matrix multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
- [ ] **06 · Triton fundamentals** — Write a fused row-wise softmax kernel. Compare latency and effective bandwidth with PyTorch across row widths. [Triton tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
- [ ] **07 · FlashAttention-2** — Implement a forward kernel in Triton. Vary the tile sizes and how work is divided among thread blocks and warps. [FlashAttention-2 paper](https://arxiv.org/abs/2307.08691)
- [ ] **08 · Flash-Decoding** — Split a long KV sequence across parallel workers. Measure single-token latency as context length and split count change. [Flash-Decoding overview](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)

### Inference serving

- [ ] **09 · PagedAttention** — Build a paged KV cache and measure unused space as requests arrive, grow and finish. [PagedAttention paper](https://arxiv.org/abs/2309.06180)
- [ ] **10 · Continuous batching and chunked prefill** — Simulate a mixed workload. Measure how long prompts affect requests already decoding. [SARATHI paper](https://arxiv.org/abs/2308.16369)
- [ ] **11 · Prefix caching and routing** — Reuse shared prefixes and compare cache-aware routing with routing by queue length. [SGLang paper](https://arxiv.org/abs/2312.07104)
- [ ] **12 · Miniature inference server** — Combine the cache, scheduler and decoding loop. Report time to first token, time per output token, p50 and p99 latency, throughput and peak memory under load.

### Advanced inference engineering

- [ ] **Speculative decoding** — Implement drafting and verification. Measure acceptance rate and end-to-end latency across draft lengths. [Speculative decoding paper](https://arxiv.org/abs/2211.17192)
- [ ] **Weight and KV cache quantization** — Vary their precision independently and measure changes in memory, latency and output quality.
- [ ] **Tensor, pipeline and expert parallelism** — Compare how each strategy distributes work and how much data moves between GPUs.
- [ ] **Prefill and decode disaggregation** — Measure when separate workers justify the cost of transferring the KV cache. [DistServe paper](https://arxiv.org/abs/2401.09670)
- [ ] **FlashAttention-3 and Hopper** — Study how asynchronous data movement overlaps with computation and compare precision choices. [FlashAttention-3 paper](https://arxiv.org/abs/2407.08608)
- [ ] **CUDA Graphs** — Capture and replay a decode step. Measure CPU launch overhead and token latency.
- [ ] **Mixture-of-experts inference** — Profile routing, load imbalance and communication between experts.
- [ ] **vLLM and SGLang** — Trace one request through [vLLM](https://github.com/vllm-project/vllm) and [SGLang](https://github.com/sgl-project/sglang). Modify a serving component and measure its effect on the same workload.

### Independent research project

- [ ] **Find and optimize a bottleneck.** Publish a reproducible workload, a baseline profile, the proposed change, correctness checks and before-and-after measurements. Document where the optimization helps and where it stops helping.

## Run locally

Assignments 01–04 run on CPU. From the repository root, set up Python 3.12 and PyTorch.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch
```

Each file contains the exercise and its inputs. Run any of them directly.

```sh
python a01_causal_attention.py
python a02_kv_cache.py
python a03_gqa.py
python a04_flash_attention.py
```

Assignment 05 starts with a model that uses only the Python standard library. Implement the three functions and make predictions before timing the projection on a CUDA or Apple Metal GPU with PyTorch.

```sh
python a05_roofline.py
python a05_roofline.py --profile
```

For a separate profiler pass, run `python a05_roofline.py --trace`. On CUDA it prints a table. On Apple Silicon, record the process in Instruments to inspect the [Metal signposts](https://docs.pytorch.org/docs/2.15/generated/torch.mps.profiler.profile.html).
