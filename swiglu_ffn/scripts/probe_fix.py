# -*- coding: utf-8 -*-
"""找一个真能快过 torch 参考的写法：权重拼接成 [2I,K] → 一次 GEMM → 厂商 npu_swiglu → 一次 GEMM。"""
import statistics
import torch
import torch.nn.functional as F
import torch_npu


def t(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        e0 = torch.npu.Event(enable_timing=True); e1 = torch.npu.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.npu.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


if __name__ == "__main__":
    dt = torch.bfloat16
    M, K, I = 8192, 256, 1024
    x = torch.randn(M, K, device="npu", dtype=dt)
    w1 = torch.randn(I, K, device="npu", dtype=dt) * 0.05
    w3 = torch.randn(I, K, device="npu", dtype=dt) * 0.05
    w2 = torch.randn(K, I, device="npu", dtype=dt) * 0.05
    has = hasattr(torch_npu, "npu_swiglu")
    print(f"torch_npu.npu_swiglu 可用 = {has}", flush=True)
    print(f"torch 参考（3 matmul + silu*mul）  {t(lambda: (F.silu(x @ w1.T) * (x @ w3.T)) @ w2.T):8.3f} ms", flush=True)

    w13 = torch.cat([w1, w3], dim=0).contiguous()          # [2I, K]
    gu = torch.empty(M, 2 * I, device="npu", dtype=dt)
    h = torch.empty(M, I, device="npu", dtype=dt)
    out = torch.empty(M, K, device="npu", dtype=dt)
    print(f"一次 [M,2I] GEMM（W13 拼接）      {t(lambda: x @ w13.T):8.3f} ms", flush=True)

    if has:
        f = lambda: torch_npu.npu_swiglu(x @ w13.T, dim=-1)
        print(f"npu_swiglu 单算子(含前面 GEMM)    {t(f):8.3f} ms", flush=True)
        g = (x @ w13.T)
        print(f"npu_swiglu 单算子(输入预置)       {t(lambda: torch_npu.npu_swiglu(g, dim=-1)):8.3f} ms", flush=True)
        full = lambda: torch_npu.npu_swiglu(x @ w13.T, dim=-1) @ w2.T
        print(f"全链 npu_swiglu 版                {t(full):8.3f} ms", flush=True)
        a = (F.silu(x @ w1.T) * (x @ w3.T))
        b = torch_npu.npu_swiglu(x @ w13.T, dim=-1)
        print(f"数值一致性 vs torch: max|Δ| = {(a - b).abs().max().item():.3e} "
              f"scale = {a.abs().max().item():.3f}", flush=True)
