"""Reproducible before-vs-after benchmark for gardening_tools MAE/AMAES optimizations.

Usage:
    # Run and save baseline JSON (on unmodified code):
    PYTHONPATH=/home/prg/GitHub/gardening_tools python benchmarks/benchmark_pretraining.py --save baseline.json

    # Run after optimizations and compare against baseline:
    PYTHONPATH=/home/prg/GitHub/gardening_tools python benchmarks/benchmark_pretraining.py --save optimized.json --compare baseline.json
"""

import argparse
import gc
import json
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from gardening_tools.functional.transforms.blur import blur_3D, torch_blur
from gardening_tools.functional.transforms.motion_ghosting import torch_motion_ghosting
from gardening_tools.functional.transforms.ringing import torch_gibbs_ringing
from gardening_tools.functional.transforms.sampling import torch_simulate_lowres
from gardening_tools.functional.transforms.spatial import get_max_rotated_size, torch_spatial
from gardening_tools.modules.networks.components.eva import Eva
from gardening_tools.modules.networks.primus import Primus
from gardening_tools.modules.transforms.bias_field import Torch_BiasField
from gardening_tools.modules.transforms.blur import Torch_Blur
from gardening_tools.modules.transforms.copy_image_to_label import Torch_CopyImageToLabel
from gardening_tools.modules.transforms.gamma import Torch_Gamma
from gardening_tools.modules.transforms.masking import Torch_Mask
from gardening_tools.modules.transforms.motion_ghosting import Torch_MotionGhosting
from gardening_tools.modules.transforms.noise import Torch_AdditiveNoise, Torch_MultiplicativeNoise
from gardening_tools.modules.transforms.ringing import Torch_GibbsRinging
from gardening_tools.modules.transforms.sampling import Torch_SimulateLowres


def _sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_cuda_mem():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def bench_gpu(fn, setup_fn, warmup=3, iters=10, profile_syncs=True):
    """Benchmark a GPU callable with warmup, timing, peak memory, and sync/kernel counts."""
    for i in range(warmup):
        args = setup_fn(i)
        fn(args)
    _sync_cuda()

    # Profile 1 iteration for CUDA-CPU syncs and kernel launches
    sync_count = None
    kernel_count = None
    if profile_syncs and torch.cuda.is_available():
        args = setup_fn(999)
        _sync_cuda()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            fn(args)
        events = prof.events()
        # Count actual CUDA runtime syncs: cudaStreamSynchronize + cudaDeviceSynchronize
        # (profiler exit itself emits 1 cudaDeviceSynchronize, so subtract 1)
        stream_syncs = sum(1 for ev in events if ev.name == "cudaStreamSynchronize")
        dev_syncs = sum(1 for ev in events if ev.name == "cudaDeviceSynchronize")
        sync_count = stream_syncs + max(0, dev_syncs - 1)
        kernel_count = sum(
            1 for ev in events if ev.device_type == torch.profiler.DeviceType.CUDA and ev.device_time > 0
        )

    times_ms = []
    peak_alloc_mb = 0.0
    peak_delta_mb = 0.0
    for i in range(iters):
        _reset_cuda_mem()
        args = setup_fn(100 + i)
        _sync_cuda()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        _ = fn(args)
        _sync_cuda()
        t1 = time.perf_counter()

        peak_mem = torch.cuda.max_memory_allocated()
        times_ms.append((t1 - t0) * 1000.0)
        peak_alloc_mb = max(peak_alloc_mb, peak_mem / (1024**2))
        peak_delta_mb = max(peak_delta_mb, (peak_mem - base_mem) / (1024**2))

    return {
        "time_ms": float(np.median(times_ms)),
        "time_mean_ms": float(np.mean(times_ms)),
        "peak_mem_mb": round(peak_alloc_mb, 2),
        "peak_delta_mb": round(peak_delta_mb, 2),
        "sync_count": sync_count,
        "kernel_count": kernel_count,
    }


def _measure_cpu_spatial_rss_mb(pre_shape, patch_size):
    """Measure OS-level peak RSS delta (VmHWM - VmRSS_before) in a clean subprocess."""
    code = f"""
import torch
from gardening_tools.functional.transforms.spatial import torch_spatial
def mem_kb():
    d = {{}}
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith(('VmHWM:', 'VmRSS:')):
                k, v = line.split(':', 1)
                d[k] = int(v.strip().split()[0])
    return d
x = torch.randn((1, *{pre_shape}), dtype=torch.float32)
m0 = mem_kb()
out, _ = torch_spatial(
    image=x, patch_size={patch_size}, p_deform=0.0, p_rot=1.0, p_rot_per_axis=1.0,
    p_scale=1.0, alpha=0.0, sigma=1.0, x_rot=0.15, y_rot=-0.12, z_rot=0.1,
    scale_factor=1.08, clip_to_input_range=False, do_crop=True, random_crop=True, seed=42,
)
m1 = mem_kb()
print((m1['VmHWM'] - m0['VmRSS']) / 1024.0)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return float(proc.stdout.strip().splitlines()[-1])


def bench_cpu(fn, setup_fn, warmup=1, iters=5, rss_delta_mb=None):
    """Benchmark a CPU callable with warmup, median timing, and peak memory."""
    for i in range(warmup):
        args = setup_fn(i)
        fn(args)

    times_ms = []
    py_peak_mb = 0.0
    for i in range(iters):
        gc.collect()
        args = setup_fn(100 + i)
        tracemalloc.start()
        t0 = time.perf_counter()
        _ = fn(args)
        t1 = time.perf_counter()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times_ms.append((t1 - t0) * 1000.0)
        py_peak_mb = max(py_peak_mb, peak / (1024**2))

    peak_mb = rss_delta_mb if rss_delta_mb is not None else py_peak_mb
    return {
        "time_ms": float(np.median(times_ms)),
        "time_mean_ms": float(np.mean(times_ms)),
        "peak_mem_mb": round(peak_mb, 2),
        "peak_delta_mb": round(peak_mb, 2),
        "sync_count": None,
        "kernel_count": None,
    }


def run_all_benchmarks():
    import gardening_tools
    print(f"Benchmarking gardening_tools from: {list(gardening_tools.__path__)}", flush=True)
    assert torch.cuda.is_available(), "CUDA GPU required for full GPU benchmarks"
    device = torch.device("cuda")
    results = {}

    def record(name, res):
        results[name] = res
        sync_str = f" | syncs={res['sync_count']} kernels={res['kernel_count']}" if res["sync_count"] is not None else ""
        print(
            f"  {name:<48s} {res['time_ms']:8.2f} ms | peak={res['peak_mem_mb']:7.1f} MB (delta={res['peak_delta_mb']:6.1f} MB){sync_str}",
            flush=True,
        )

    print("=== 1. Individual GPU Transforms ===", flush=True)

    # 1a. Torch_Mask 3D B=16 and B=8, 2D B=128
    for label, shape in [
        ("Torch_Mask 3D (16,1,160^3)", (16, 1, 160, 160, 160)),
        ("Torch_Mask 3D (8,1,160^3)", (8, 1, 160, 160, 160)),
        ("Torch_Mask 2D (128,1,224^2)", (128, 1, 224, 224)),
    ]:
        tform = Torch_Mask(ratio=0.6, token_size=[4], batched=True)
        base = torch.randn(shape, device=device, dtype=torch.float32)

        def _setup(_i, b=base):
            return {"image": b.clone()}

        record(label, bench_gpu(lambda d, t=tform: t(d), _setup, warmup=3, iters=10))
        del base
        _reset_cuda_mem()

    # 1b. torch_gibbs_ringing (single 3D 160^3 & 2D 224^2, rect mode)
    vol3d = torch.randn((160, 160, 160), device=device, dtype=torch.float32)
    record(
        "torch_gibbs_ringing 3D (160^3, rect)",
        bench_gpu(
            lambda x: torch_gibbs_ringing(x, num_sample=112, mode="rect", axes=[1], clip_to_input_range=False),
            lambda _i: vol3d,
            warmup=3,
            iters=10,
        ),
    )
    img2d = torch.randn((224, 224), device=device, dtype=torch.float32)
    record(
        "torch_gibbs_ringing 2D (224^2, rect)",
        bench_gpu(
            lambda x: torch_gibbs_ringing(x, num_sample=112, mode="rect", axes=[1], clip_to_input_range=False),
            lambda _i: img2d,
            warmup=3,
            iters=20,
        ),
    )

    # 1c. torch_motion_ghosting (3D 160^3 & 2D 224^2)
    record(
        "torch_motion_ghosting 3D (160^3)",
        bench_gpu(
            lambda x: torch_motion_ghosting(x, alpha=0.9, num_reps=3, axis=1, clip_to_input_range=False),
            lambda _i: vol3d,
            warmup=3,
            iters=10,
        ),
    )
    record(
        "torch_motion_ghosting 2D (224^2)",
        bench_gpu(
            lambda x: torch_motion_ghosting(x, alpha=0.9, num_reps=3, axis=1, clip_to_input_range=False),
            lambda _i: img2d,
            warmup=3,
            iters=20,
        ),
    )

    # 1d. torch_simulate_lowres (3D 160^3 & 2D 224^2, clip=False and clip=True)
    record(
        "torch_simulate_lowres 3D (160^3, clip=F)",
        bench_gpu(
            lambda x: torch_simulate_lowres(x, target_shape=(100, 160, 160), clip_to_input_range=False),
            lambda _i: vol3d,
            warmup=3,
            iters=10,
        ),
    )
    record(
        "torch_simulate_lowres 3D (160^3, clip=T)",
        bench_gpu(
            lambda x: torch_simulate_lowres(x, target_shape=(100, 160, 160), clip_to_input_range=True),
            lambda _i: vol3d,
            warmup=3,
            iters=10,
        ),
    )

    # 1e. blur_3D / torch_blur (3D 160^3)
    record(
        "blur_3D (160^3, sigma=1.0)",
        bench_gpu(lambda x: blur_3D(x, sigma=1.0), lambda _i: vol3d, warmup=3, iters=10),
    )
    record(
        "torch_blur 3D (160^3, clip=F)",
        bench_gpu(
            lambda x: torch_blur(x, sigma=1.0, clip_to_input_range=False),
            lambda _i: vol3d,
            warmup=3,
            iters=10,
        ),
    )

    # 1f. Batched intensity transforms (p=1.0 to isolate kernel/batching efficiency on 2D B=128 and 3D B=16)
    print("\n=== 2. Batched GPU Intensity Transforms (p=1.0) ===", flush=True)
    batch2d = torch.randn((128, 1, 224, 224), device=device, dtype=torch.float32)
    batch3d_8 = torch.randn((8, 1, 160, 160, 160), device=device, dtype=torch.float32)

    for tag, batch_t in [("2D (128,1,224^2)", batch2d), ("3D (8,1,160^3)", batch3d_8)]:
        for tname, tform in [
            ("Torch_AdditiveNoise", Torch_AdditiveNoise(p_per_channel=1.0, clip_to_input_range=False, batched=True)),
            (
                "Torch_MultiplicativeNoise",
                Torch_MultiplicativeNoise(p_per_channel=1.0, clip_to_input_range=False, batched=True),
            ),
            ("Torch_BiasField", Torch_BiasField(p_per_channel=1.0, clip_to_input_range=False, batched=True)),
            ("Torch_Gamma", Torch_Gamma(p_all_channel=1.0, clip_to_input_range=False, batched=True)),
            ("Torch_Blur", Torch_Blur(p_per_channel=1.0, clip_to_input_range=False, batched=True)),
        ]:
            def _setup(i, b=batch_t):
                np.random.seed(42 + i)
                torch.manual_seed(42 + i)
                return {"image": b.clone()}

            record(f"{tname} {tag}", bench_gpu(lambda d, t=tform: t(d), _setup, warmup=2, iters=8))

    # 3. Full combined GPU pretraining pipelines (matching asparagus GPU_train_transforms)
    print("\n=== 3. Full Combined GPU Pretraining Pipeline ===", flush=True)

    def make_gpu_pipeline(ndim):
        axes = (0, ndim)
        return transforms.Compose(
            [
                Torch_CopyImageToLabel(copy=True),
                Torch_Blur(p_per_channel=0.1),
                Torch_BiasField(p_per_channel=0.2),
                Torch_Gamma(p_all_channel=0.2),
                Torch_MotionGhosting(p_per_channel=0.1, axes=axes),
                Torch_GibbsRinging(p_per_channel=0.1, axes=axes),
                Torch_SimulateLowres(p_per_channel=0.1, p_per_axis=0.3),
                Torch_MultiplicativeNoise(p_per_channel=0.1),
                Torch_AdditiveNoise(p_per_channel=0.1),
                Torch_Mask(ratio=0.6, token_size=[4]),
            ]
        )

    for label, shape, ndim in [
        ("Full GPU Pipeline 3D (16,1,160^3)", (16, 1, 160, 160, 160), 3),
        ("Full GPU Pipeline 3D (8,1,160^3)", (8, 1, 160, 160, 160), 3),
        ("Full GPU Pipeline 2D (128,1,224^2)", (128, 1, 224, 224), 2),
    ]:
        pipe = make_gpu_pipeline(ndim)
        base = torch.randn(shape, device=device, dtype=torch.float32)

        def _setup(i, b=base):
            np.random.seed(1234 + i)
            torch.manual_seed(1234 + i)
            return {"image": b.clone()}

        record(label, bench_gpu(lambda d, p=pipe: p(d), _setup, warmup=3, iters=10))
        del base
        _reset_cuda_mem()

    # Release large GPU tensors before network benchmark
    del batch2d, batch3d_8, vol3d, img2d
    _reset_cuda_mem()

    # 4. CPU torch_spatial affine path
    print("\n=== 4. CPU Spatial Affine Transform ===", flush=True)
    pre3d = get_max_rotated_size((160, 160, 160))
    cpu_vol3d = torch.randn((1, *pre3d), dtype=torch.float32)
    rss3d = _measure_cpu_spatial_rss_mb(pre3d, (160, 160, 160))
    record(
        f"CPU torch_spatial 3D ({pre3d} -> 160^3)",
        bench_cpu(
            lambda x: torch_spatial(
                image=x,
                patch_size=(160, 160, 160),
                p_deform=0.0,
                p_rot=1.0,
                p_rot_per_axis=1.0,
                p_scale=1.0,
                alpha=0.0,
                sigma=1.0,
                x_rot=0.15,
                y_rot=-0.12,
                z_rot=0.1,
                scale_factor=1.08,
                clip_to_input_range=False,
                do_crop=True,
                random_crop=True,
                seed=42,
            ),
            lambda _i: cpu_vol3d,
            warmup=1,
            iters=5,
            rss_delta_mb=rss3d,
        ),
    )
    pre2d = get_max_rotated_size((224, 224))
    cpu_img2d = torch.randn((1, *pre2d), dtype=torch.float32)
    rss2d = _measure_cpu_spatial_rss_mb(pre2d, (224, 224))
    record(
        f"CPU torch_spatial 2D ({pre2d} -> 224^2)",
        bench_cpu(
            lambda x: torch_spatial(
                image=x,
                patch_size=(224, 224),
                p_deform=0.0,
                p_rot=1.0,
                p_rot_per_axis=1.0,
                p_scale=1.0,
                alpha=0.0,
                sigma=1.0,
                x_rot=0.0,
                y_rot=0.0,
                z_rot=0.15,
                scale_factor=1.08,
                clip_to_input_range=False,
                do_crop=True,
                random_crop=True,
                seed=42,
            ),
            lambda _i: cpu_img2d,
            warmup=2,
            iters=15,
            rss_delta_mb=rss2d,
        ),
    )

    # 5. Network: Primus.restore_full_sequence & Eva QKV fused vs unfused
    print("\n=== 5. Network: Primus & Eva ===", flush=True)
    primus = Primus(
        input_channels=1,
        embed_dim=864,
        patch_embed_size=(8, 8, 8),
        num_classes=1,
        eva_depth=1,
        eva_numheads=12,
        input_shape=(160, 160, 160),
        patch_drop_rate=0.6,
    ).to(device)
    B, num_patches, C = 16, 20**3, 864
    num_kept = int(num_patches * 0.4)
    keep_idx = torch.stack([torch.randperm(num_patches, device=device)[:num_kept] for _ in range(B)], dim=0)

    # Benchmark fp32 (baseline-compatible) and bf16 (baseline crashes due to fp32 upcast, or autocast)
    x_kept_fp32 = torch.randn((B, num_kept, C), device=device, dtype=torch.float32)
    record(
        "Primus.restore_full_sequence (B=16,8000,864,fp32)",
        bench_gpu(
            lambda args: primus.restore_full_sequence(args[0], args[1], num_patches),
            lambda _i: (x_kept_fp32, keep_idx),
            warmup=3,
            iters=15,
        ),
    )
    del x_kept_fp32
    _reset_cuda_mem()

    x_kept_bf16 = torch.randn((B, num_kept, C), device=device, dtype=torch.bfloat16)
    try:
        primus.restore_full_sequence(x_kept_bf16, keep_idx, num_patches)
        bf16_native = True
    except RuntimeError:
        bf16_native = False

    if bf16_native:
        record(
            "Primus.restore_full_sequence (B=16,8000,864,bf16)",
            bench_gpu(
                lambda args: primus.restore_full_sequence(args[0], args[1], num_patches),
                lambda _i: (x_kept_bf16, keep_idx),
                warmup=3,
                iters=15,
            ),
        )
    else:
        # Baseline upcasts to fp32 before restore_full_sequence (as happens under autocast)
        record(
            "Primus.restore_full_sequence (B=16,8000,864,bf16)",
            bench_gpu(
                lambda args: primus.restore_full_sequence(args[0].float(), args[1], num_patches),
                lambda _i: (x_kept_bf16, keep_idx),
                warmup=3,
                iters=15,
            ),
        )
    # Also benchmark torch.compile(fullgraph=True) if supported (optimized only)
    try:
        compiled_restore = torch.compile(primus.restore_full_sequence, fullgraph=True)
        compiled_restore(x_kept_bf16, keep_idx, num_patches)
        record(
            "Primus.restore_full_sequence compiled (bf16)",
            bench_gpu(
                lambda args: compiled_restore(args[0], args[1], num_patches),
                lambda _i: (x_kept_bf16, keep_idx),
                warmup=3,
                iters=15,
            ),
        )
    except Exception as e:
        print(f"  Primus.restore_full_sequence compiled (bf16)       SKIPPED ({type(e).__name__})", flush=True)
    del primus, x_kept_bf16, keep_idx
    _reset_cuda_mem()

    # Eva qkv_fused=False vs qkv_fused=True (B=1, 20^3 patches with 60% drop -> 3200 tokens, C=864, depth=16, bf16)
    for qkv_fused in [False, True]:
        eva = Eva(
            embed_dim=864,
            depth=16,
            num_heads=12,
            qkv_fused=qkv_fused,
            ref_feat_shape=(20, 20, 20),
            patch_drop_rate=0.6,
            scale_attn_inner=True,
            init_values=0.1,
        ).to(device)
        eva.train()
        x_in = torch.randn((1, 8000, 864), device=device, dtype=torch.float32)

        def _run_eva(inp, m=eva):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out, _ = m(inp)
                loss = out.mean()
            loss.backward()
            m.zero_grad(set_to_none=True)
            return out

        record(
            f"Eva fwd+bwd (B=1,8000,864,d=16,qkv_fused={qkv_fused})",
            bench_gpu(_run_eva, lambda _i: x_in, warmup=2, iters=6, profile_syncs=False),
        )
        del eva, x_in
        _reset_cuda_mem()

    return results


def print_comparison(baseline, optimized):
    print("\n" + "=" * 125)
    print(
        f"{'Benchmark':<50s} | {'Base ms':>8s} | {'Opt ms':>8s} | {'Speedup':>9s} | "
        f"{'Base MB':>7s} | {'Opt MB':>7s} | {'Mem Δ':>8s} | {'Syncs':>9s}"
    )
    print("-" * 125)
    for name, opt in optimized.items():
        if name not in baseline:
            continue
        base = baseline[name]
        bt, ot = base["time_ms"], opt["time_ms"]
        speedup = bt / ot if ot > 0 else float("inf")
        bm, om = base["peak_delta_mb"], opt["peak_delta_mb"]
        mem_diff = om - bm
        if base["sync_count"] is not None and opt["sync_count"] is not None:
            sync_str = f"{base['sync_count']}->{opt['sync_count']}"
        else:
            sync_str = "n/a"
        print(
            f"{name:<50s} | {bt:8.2f} | {ot:8.2f} | {speedup:7.2f}x | "
            f"{bm:7.1f} | {om:7.1f} | {mem_diff:+7.1f} | {sync_str:>9s}"
        )
    print("=" * 125)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=str, default=None, help="Path to save JSON benchmark results")
    parser.add_argument("--compare", type=str, default=None, help="Path to baseline JSON to compare against")
    args = parser.parse_args()

    results = run_all_benchmarks()
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.save}")
    if args.compare:
        with open(args.compare) as f:
            baseline = json.load(f)
        print_comparison(baseline, results)


if __name__ == "__main__":
    main()
