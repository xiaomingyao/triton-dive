# -*- coding: utf-8 -*-
"""逐段计时：把 SwiGLU-FFN 的三段 GEMM 与元素级分开量，定位到底哪段慢。

判据：
  * 每段 GEMM 的名义 FLOPs = 2*M*K*I（三段相同），TFLOP/s 与该段 ms 互算；
  * 若 fast 路径（无掩码、形状对齐）每段能到几十~上百 TFLOP/s，说明走的是 cube；
    若仍在 0.0x TFLOP/s，说明 dot 仍然回退，必须换姿势（或走 vendor）。
"""
import statistics
import torch
import torch.nn.functional as F

from swiglu_ffn import _cores, _gemm, _pick_blocks, swiglu_act, swiglu_ffn_forward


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
    act = torch.empty(M, I, device="npu", dtype=dt)
    h = torch.empty(M, I, device="npu", dtype=dt)
    out = torch.empty(M, K, device="npu", dtype=dt)

    BM, BN, BK = _pick_blocks(dt)
    aic = _cores()[0]
    flops = 2 * M * K * I
    print(f"device={torch.npu.get_device_name(0)} aicore={aic} blocks={BM}/{BN}/{BK} "
          f"M={M} K={K} I={I} 每段 {flops/1e9:.1f} GFLOP", flush=True)

    t1 = t(lambda: _gemm(x, w1, act, act, M, I, K, BM, BN, BK, aic, epi=1))
    print(f"stage1 GEMM+silu   {t1:8.3f} ms  {flops/t1/1e9:7.2f} TFLOP/s", flush=True)
    t2 = t(lambda: _gemm(x, w3, h, act, M, I, K, BM, BN, BK, aic, epi=2))
    print(f"stage2 GEMM+mul    {t2:8.3f} ms  {flops/t2/1e9:7.2f} TFLOP/s", flush=True)
    t3 = t(lambda: _gemm(h, w2, out, out, M, K, I, BM, BN, BK, aic, epi=0))
    print(f"stage3 GEMM        {t3:8.3f} ms  {flops/t3/1e9:7.2f} TFLOP/s", flush=True)

    t_act = t(lambda: swiglu_act(x @ w1.T, x @ w3.T))
    print(f"2 matmul + act     {t_act:8.3f} ms", flush=True)
    t_fwd = t(lambda: swiglu_ffn_forward(x, w1, w3, w2))
    print(f"3 kernel 合计      {t_fwd:8.3f} ms  {3*flops/t_fwd/1e9:7.2f} TFLOP/s", flush=True)
    t_torch = t(lambda: (F.silu(x @ w1.T) * (x @ w3.T)) @ w2.T)
    print(f"torch 参考         {t_torch:8.3f} ms  {3*flops/t_torch/1e9:7.2f} TFLOP/s", flush=True)
