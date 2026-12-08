# -*- coding: utf-8 -*-
"""Triton 融合到底在什么条件下能赢：跨 M 扫（大 M 看带宽，小 M 看 host 下发）。

被测元素级表达式（比 silu*mul 多两步，模拟"vendor 没有的 epilogue"）：
    out = (silu(gate) * up) * 1.7 + 0.3
torch 侧是 4 个 op（silu / mul / mul / add），Triton 侧是 1 个 kernel。
另附"vendor 已有对应算子"的对照：silu(gate)*up 两 op vs npu_swiglu 一 op。
"""
import statistics
import time
import torch
import torch.nn.functional as F
import torch_npu
import triton
import triton.language as tl


@triton.jit
def epi4(g_ptr, u_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g) * u) * 1.7 + 0.3
    tl.store(o_ptr + offs, y.to(g_ptr.dtype.element_ty), mask=m)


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
    I = 1024
    print(f"{'M':>6} {'torch 4op dev':>14} {'torch host':>11} {'triton 1k dev':>14} {'triton host':>12} "
          f"{'dev 比':>8} {'端到端(host+dev) 比':>20}", flush=True)
    for M in (16, 64, 256, 1024, 8192):
        n = M * I
        g = torch.randn(M, I, device="npu", dtype=dt)
        u = torch.randn(M, I, device="npu", dtype=dt)
        o = torch.empty_like(g)
        nblk = triton.cdiv(n, 2048)
        f_t = lambda: (F.silu(g) * u) * 1.7 + 0.3
        f_k = lambda: epi4[(nblk,)](g, u, o, n, BLOCK=2048)
        td, th = dev_ms(f_t), host_us(f_t)
        kd, kh = dev_ms(f_k), host_us(f_k)
        e2e_t, e2e_k = max(th, td * 1e3), max(kh, kd * 1e3)
        print(f"{M:>6} {td*1e3:>11.1f}us {th:>9.1f}us {kd*1e3:>11.1f}us {kh:>9.1f}us "
              f"{td/kd:>7.2f}x {e2e_t/e2e_k:>17.2f}x", flush=True)

    # 对照：vendor 已经有融合算子时（silu*up）
    M = 8192
    g = torch.randn(M, 2 * I, device="npu", dtype=dt)
    print(f"\nvendor npu_swiglu vs torch silu*mul (M={M}):", flush=True)
    f_t = lambda: F.silu(g[:, :I]) * g[:, I:]
    f_v = lambda: torch_npu.npu_swiglu(g, dim=-1)
    print(f"torch 2op dev {dev_ms(f_t)*1e3:7.1f}us host {host_us(f_t):6.1f}us | "
          f"npu_swiglu dev {dev_ms(f_v)*1e3:7.1f}us host {host_us(f_v):6.1f}us", flush=True)
