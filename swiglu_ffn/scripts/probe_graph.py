# -*- coding: utf-8 -*-
"""「只编排」的代价：量化 host 下发开销与 graph 捕获后的收益。

三个问题：
  1) python 层顺序调 3 个 vendor op，host 侧每次要花多少（不入 device 等待）；
  2) 整链用 NPUGraph 捕获后 replay 多少（launch 开销是否消失）；
  3) 与 Triton 逐元素方案对比，判断「编排层」到底值多少。
"""
import statistics
import time
import torch
import torch.nn.functional as F
import torch_npu


def dev_ms(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        e0 = torch.npu.Event(enable_timing=True); e1 = torch.npu.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.npu.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def host_us(fn, iters=50):
    """只测 host 侧下发（不 sync），单位 µs/次。"""
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    torch.npu.synchronize()
    return (t1 - t0) / iters * 1e6


if __name__ == "__main__":
    dt = torch.bfloat16
    M, K, I = 8192, 256, 1024
    x = torch.randn(M, K, device="npu", dtype=dt)
    w1 = torch.randn(I, K, device="npu", dtype=dt) * 0.05
    w3 = torch.randn(I, K, device="npu", dtype=dt) * 0.05
    w2 = torch.randn(K, I, device="npu", dtype=dt) * 0.05
    w13 = torch.cat([w1, w3], 0).contiguous()

    eager3 = lambda: (F.silu(x @ w1.T) * (x @ w3.T)) @ w2.T
    eager2 = lambda: torch_npu.npu_swiglu(x @ w13.T, dim=-1) @ w2.T

    print(f"eager 3mm+silu*mul  device {dev_ms(eager3):7.3f} ms | host {host_us(eager3):6.1f} us", flush=True)
    print(f"eager 2mm+npu_swiglu device {dev_ms(eager2):7.3f} ms | host {host_us(eager2):6.1f} us", flush=True)

    try:
        g = torch.npu.NPUGraph()
        s_x = x.clone()
        with torch.npu.graph(g):
            s_out = torch_npu.npu_swiglu(s_x @ w13.T, dim=-1) @ w2.T
        print(f"NPUGraph capture OK, replay {dev_ms(lambda: g.replay()):7.3f} ms | host {host_us(lambda: g.replay()):6.1f} us", flush=True)
        ref = eager2()
        print(f"graph 输出 vs eager: max|Δ| = {(s_out - ref).abs().max().item():.3e} "
              f"scale = {ref.abs().max().item():.3f}", flush=True)
    except Exception as e:
        print(f"NPUGraph 不可用/失败: {type(e).__name__}: {str(e)[:200]}", flush=True)
