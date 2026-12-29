"""Assignment 05 · GPU architecture and the roofline model

How much longer should one projection take for 32 tokens than for one?
Make a prediction first. Then measure the same operation on your GPU.

Scope
    One bias-free dense layer, Y = X @ W. X is (M, K), W is (K, N),
    Y is (M, N). During decode, M is one token per active request. During
    prefill, M is the number of prompt tokens processed together. This
    experiment isolates the projection. Exclude attention and the KV cache.

Run from the folder containing this file. Allow about 90 minutes.
    python a05_roofline.py             Model a hypothetical GPU, no GPU needed.
    python a05_roofline.py --profile   Calibrate and measure on Metal or CUDA.
    python a05_roofline.py --trace     Also emit Metal signposts or a CUDA profile.

    Finish the model and answer 4A and 4B before running --profile. Compare
    measured times with the second table, which uses local rates from a large
    matrix multiplication and a copy. These rates depend on the workload.
    GPU events measure elapsed time. They cannot identify a bottleneck alone.

Implement Tasks 1–3 using plain Python. Answer Task 4 in comments. Keep the
signatures, fixtures and supplied runner unchanged. No test writing required.
Use decimal hardware units (1 TFLOP/s = 10**12 FLOP/s, 1 GB/s = 10**9 B/s).
Keep full precision until display. Assume all dimensions and rates are positive.
"""

import argparse
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class Device:
    tflops: float         # dense FP16 throughput, TFLOP/s
    bandwidth_gbs: float  # memory bandwidth, GB/s


@dataclass(frozen=True)
class Prediction:
    intensity: float      # FLOP per byte for this operation
    ridge: float          # FLOP per byte at the device's crossover point
    compute_us: float     # time required by arithmetic alone
    memory_us: float      # time required by memory traffic alone
    latency_us: float     # ideal roofline latency in microseconds
    limit: str            # "compute", "memory" or "balanced"


K, N = 4096, 8192
ROWS = (1, 8, 32, 128, 256, 512, 1024)
PAPER_GPU = Device(tflops=300.0, bandwidth_gbs=2000.0)


def projection_work(m: int, k: int, n: int, element_bytes: int = 2) -> tuple[int, int]:
    """Task 1. Return (FLOPs, bytes transferred) for one projection.

    Count one fused multiply-add per inner dimension per output element.
    Each fused multiply-add counts as two floating-point operations.
    Model an ideal cold pass. Read X and W once each and write Y once.
    All three tensors use the same element size. Ignore intermediate storage.
    Support any positive dimensions and element size. Return two integers.
    """
    raise NotImplementedError("Implement projection_work() for Task 1.")


def predict(flops: int, traffic_bytes: int, device: Device) -> Prediction:
    """Task 2. Compute every field of Prediction for the specified device.

    Assume arithmetic and data transfer can overlap perfectly. Ignore launch
    overhead. Classify the limiting resource. Use "balanced" for an exact tie.
    No benchmarking or tensor allocations in this function.
    """
    raise NotImplementedError("Implement predict() for Task 2.")


def crossover_rows(k: int, n: int, device: Device, max_rows: int = 4096) -> int | None:
    """Task 3. Find the smallest FP16 row count where compute time is at
    least memory time. Consider all integers from 1 through max_rows inclusive,
    even if they are absent from ROWS. Return None if there is no such count.
    Use your model. Do not benchmark candidate shapes.
    """
    raise NotImplementedError("Implement crossover_rows() for Task 3.")


# Task 4. Answer in comments here. Show your numbers and reasoning.
#
# A. On PAPER_GPU, compare decode at M=1 and M=32 with prefill at M=1024.
#    Give the predicted bottleneck and latency for each. What is the predicted
#    speedup of ONE M=32 call over 32 sequential M=1 calls?
#
# B. For M=1 and M=1024, choose between twice the bandwidth and twice the
#    compute throughput. Give the predicted speedup for each upgrade.
#    Relate this to a GPU's compute units, on-chip cache and device memory.
#
# C. Run --profile. Record the backend, local crossover prediction and the
#    measured M=1, 32 and 1024 times. Compare with the LOCAL predictions.
#    Explain one gap and name a profiler measurement that could test your
#    explanation. If no GPU is available, defer part C and say so.


# Supplied measurement code. Nothing below this line needs editing.
def time_us(backend, operation):
    """Median GPU event time per call, with allocations outside the timed loop."""
    for _ in range(5):
        operation()
    backend.synchronize()
    samples = []
    for _ in range(7):
        start = backend.Event(enable_timing=True)
        end = backend.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 10)
    return median(samples)


def calibrate(torch, backend, options):
    """Two independent reference workloads give empirical rates for this run."""
    a, b, out = (torch.randn(4096, 4096, **options) for _ in range(3))
    mm_us = time_us(backend, lambda: torch.mm(a, b, out=out))
    del a, b, out
    src = torch.randn(64 * 1024**2, **options)
    dst = torch.empty_like(src)
    copy_us = time_us(backend, lambda: dst.copy_(src))
    # Calibrated work counts for this fixed square GEMM and a 128 MiB copy.
    return Device(137_438_953_472 / (mm_us * 1e6), 268_435_456 / (copy_us * 1e3))


def trace(torch, backend, options, operation):
    """Profile a separate run so tracing does not change the timing samples."""
    if options["device"] == "mps":
        print("Record this process in Instruments to inspect the Metal signposts.")
        with torch.mps.profiler.profile():
            operation()
            backend.synchronize()
    else:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=True) as prof:
            operation()
            backend.synchronize()
        print(prof.key_averages(group_by_input_shape=True).table(
            sort_by="self_cuda_time_total", row_limit=8))


def report(device, measure=None):
    print(f"{device.tflops:.2f} TFLOP/s   {device.bandwidth_gbs:.1f} GB/s")
    print(f"{'M':>5} {'FLOP/B':>10} {'compute us':>12} {'memory us':>11}"
          f" {'limit':>10} {'model us':>11} {'measured us':>13}")
    for m in ROWS:
        flops, traffic = projection_work(m, K, N)
        p = predict(flops, traffic, device)
        actual = f"{measure(m):.2f}" if measure else "—"
        print(f"{m:5d} {p.intensity:10.2f} {p.compute_us:12.2f} {p.memory_us:11.2f}"
              f" {p.limit:>10} {p.latency_us:11.2f} {actual:>13}")
    print(f"Ridge {p.ridge:.2f} FLOP/B | First compute-limited or tied M: "
          f"{crossover_rows(K, N, device)}")


def profile_local(with_trace):
    import torch

    if torch.cuda.is_available():
        name, backend = "cuda", torch.cuda
    elif torch.backends.mps.is_available():
        name, backend = "mps", torch.mps
    else:
        print("No CUDA or Metal GPU detected. Local profiling deferred.")
        return

    print(f"\nLocal GPU ({name}) · FP16 · repeated calls with the same weights")
    print("The local model uses measured rates from a large GEMM and a copy.")
    options = dict(device=name, dtype=torch.float16)
    with torch.inference_mode():
        device = calibrate(torch, backend, options)
        w = torch.randn(K, N, **options)
        x = torch.randn(max(ROWS), K, **options)
        y = torch.empty(max(ROWS), N, **options)

        def run(m):
            return torch.mm(x[:m], w, out=y[:m])

        report(device, lambda m: time_us(backend, lambda: run(m)))
        if with_trace:
            trace(torch, backend, options, lambda: [run(m) for m in ROWS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", action="store_true", help="time the local GPU")
    parser.add_argument("--trace", action="store_true", help="also collect profiler data")
    args = parser.parse_args()
    print("Hypothetical GPU · FP16 projection")
    try:
        report(PAPER_GPU)
    except NotImplementedError as pending:
        print(pending)
    else:
        if args.profile or args.trace:
            profile_local(args.trace)
