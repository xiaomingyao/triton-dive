# -*- coding: utf-8 -*-
"""对拍拆解：同 shape 下 torch 的 matmul / 逐元素 / 融合 分别花多少，我的对应实现花多少。

用途：回答「为什么 vendor GEMM + triton act 反而比 torch 参考慢」。
所有分组同 dtype、同 shape、同一次运行，15 次取中位。
"""
import statistics
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def act_f32(g_ptr, u_ptr, o_ptr, n, OUT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + offs, ((g * tl.sigmoid(g)) * u).to(OUT), mask=m)


@triton.jit
def act_bf16(g_ptr, u_ptr, o_ptr, n, BLOCK: tl.constexpr):
    """不做 fp32 upcast：sigmoid 用 exp2 等价式（sigmoid(x)=1/(1+exp2(-1.4427x)）在 fp32 里算，
    但乘加保持 bf16 输入，减少一次往返转换。"""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(g_ptr + offs, mask=m, other=0.0)
    u = tl.load(u_ptr + offs, mask=m, other=0.0)
    s = 1.0 / (1.0 + tl.exp2(-1.4426950408889634 * g.to(tl.float32)))
    tl.store(o_ptr + offs, (g.to(tl.float32) * s * u.to(tl.float32)).to(g_ptr.dtype.element_ty), mask=m)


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
    dt = torch.bfloat16
    M, K, I = 8192, 256, 1024
    n = M * I
    x = torch.randn(M, K, device="npu", dtype=dt)
    w1 = torch.randn(I, K, device="npu", dtype=dt) * 0.05
    w3 = torch.randn(I, K, device="npu", dtype=dt) * 0.05
    w2 = torch.randn(K, I, device="npu", dtype=dt) * 0.05
    g = torch.randn(M, I, device="npu", dtype=dt)
    u = torch.randn(M, I, device="npu", dtype=dt)
    o = torch.empty_like(g)
    gb, ub, ob = g.view(-1), u.view(-1), o.view(-1)

    t_mm = t(lambda: (x @ w1.T, x @ w3.T, (g @ w2.T)))
    print(f"torch 3 matmul                      {t_mm:8.3f} ms", flush=True)
    t_silu = t(lambda: F.silu(g))
    print(f"torch F.silu 单个                   {t_silu:8.3f} ms", flush=True)
    t_fused = t(lambda: F.silu(g) * u)
    print(f"torch silu+mul（2 kernel）          {t_fused:8.3f} ms", flush=True)
    print(f"torch 全链 (3mm+silu+mul)           {t(lambda: (F.silu(x @ w1.T) * (x @ w3.T)) @ w2.T):8.3f} ms", flush=True)

    t_act = t(lambda: swiglu_act(g, u))
    print(f"我的 swiglu_act（默认 BLOCK=2048）  {t_act:8.3f} ms", flush=True)
    for blk in (2048, 8192, 16384, 32768):
        tt = t(lambda b=blk: act_f32[(triton.cdiv(n, b),)](gb, ub, ob, n, OUT=tl.bfloat16, BLOCK=b))
        print(f"act_f32  BLOCK={blk:<6d} grid={triton.cdiv(n,blk):<5d} {tt:8.3f} ms", flush=True)
    for blk in (2048, 16384):
        tt = t(lambda b=blk: act_bf16[(triton.cdiv(n, b),)](gb, ub, ob, n, BLOCK=b))
        print(f"act_bf16 BLOCK={blk:<6d} grid={triton.cdiv(n,blk):<5d} {tt:8.3f} ms", flush=True)
