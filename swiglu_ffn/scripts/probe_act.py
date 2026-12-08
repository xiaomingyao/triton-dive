# -*- coding: utf-8 -*-
"""定位 swiglu_act 的 36 ms：clamp / 2D 指针 / grid 三选一。"""
import statistics
import torch
import triton
import triton.language as tl


@triton.jit
def k_clamp(g_ptr, u_ptr, o_ptr, n, OUT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    offs = tl.minimum(offs, n - 1)          # ← 被怀疑的这一行
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + offs, ((g * tl.sigmoid(g)) * u).to(OUT), mask=m)


@triton.jit
def k_noclamp(g_ptr, u_ptr, o_ptr, n, OUT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + offs, ((g * tl.sigmoid(g)) * u).to(OUT), mask=m)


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
    from swiglu_ffn import swiglu_act
    M, I = 8192, 1024
    n = M * I
    g2 = torch.randn(M, I, device="npu", dtype=torch.bfloat16)
    u2 = torch.randn(M, I, device="npu", dtype=torch.bfloat16)
    o2 = torch.empty_like(g2)
    print(f"numel={n} grid={triton.cdiv(n, 2048)}", flush=True)

    print(f"swiglu_act(2D, 现有实现)      {t(lambda: swiglu_act(g2, u2)):8.3f} ms", flush=True)
    print(f"k_clamp  2D ptr grid=4096     {t(lambda: k_clamp[(triton.cdiv(n,2048),)](g2, u2, o2, n, OUT=tl.bfloat16, BLOCK=2048)):8.3f} ms", flush=True)
    print(f"k_noclamp 2D ptr grid=4096    {t(lambda: k_noclamp[(triton.cdiv(n,2048),)](g2, u2, o2, n, OUT=tl.bfloat16, BLOCK=2048)):8.3f} ms", flush=True)

    g1, u1, o1 = g2.view(-1), u2.view(-1), o2.view(-1)
    print(f"k_clamp  1D ptr grid=4096     {t(lambda: k_clamp[(triton.cdiv(n,2048),)](g1, u1, o1, n, OUT=tl.bfloat16, BLOCK=2048)):8.3f} ms", flush=True)
    print(f"k_noclamp 1D ptr grid=4096    {t(lambda: k_noclamp[(triton.cdiv(n,2048),)](g1, u1, o1, n, OUT=tl.bfloat16, BLOCK=2048)):8.3f} ms", flush=True)

    for blk in (8192, 16384):
        print(f"k_noclamp 1D BLOCK={blk:<6d} grid={triton.cdiv(n,blk):<5d} "
              f"{t(lambda b=blk: k_noclamp[(triton.cdiv(n,b),)](g1, u1, o1, n, OUT=tl.bfloat16, BLOCK=b)):8.3f} ms", flush=True)
