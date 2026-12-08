# -*- coding: utf-8 -*-
"""SwiGLU-FFN 三种实现同 shape 计时（昇腾 950 上跑）。

    source /opt/buildtools/torch_v2_pt2.7.1/bin/activate
    python bench_swiglu_ffn.py

口径（别混）：
  * 只计 device 侧同步后的墙钟（每例 warmup 后取中位），不掺 host 下发；
  * 三个实现同一 dtype、同一 shape、同一 device，**禁跨 dtype/shape 相除算收益%**；
  * TFLOPs 按 3 个 GEMM 的名义 FLOPs = 3 * 2*M*K*I 计（激活/乘法忽略），只用于横向看量级。
"""
import statistics
import sys
import time

import torch
import torch.nn.functional as F

from swiglu_ffn import swiglu_act, swiglu_ffn_forward

DEV = "npu" if (hasattr(torch, "npu") and torch.npu.is_available()) else "cpu"


def sync():
    if DEV == "npu":
        torch.npu.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(iters):
        if DEV == "npu":
            ev0, ev1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            ev0.record(); fn(); ev1.record(); sync()
            ts.append(ev0.elapsed_time(ev1))
        else:                                   # 无 NPU：仅用于接口自检，不作性能结论
            t = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def torch_ref(x, w1, w3, w2):
    return (F.silu(x @ w1.T) * (x @ w3.T)) @ w2.T


def vendor_plus_act(x, w1, w3, w2):
    return swiglu_act(x @ w1.T, x @ w3.T) @ w2.T


def main():
    shapes = [(8192, 256, 1024), (8192, 512, 2048)]
    dtypes = [torch.bfloat16, torch.float32]
    print(f"device={DEV} torch={torch.__version__}", flush=True)
    for dt in dtypes:
        for (M, K, I) in shapes:
            torch.manual_seed(0)
            x = torch.randn(M, K, device=DEV, dtype=dt)
            w1 = torch.randn(I, K, device=DEV, dtype=dt) * 0.02
            w3 = torch.randn(I, K, device=DEV, dtype=dt) * 0.02
            w2 = torch.randn(K, I, device=DEV, dtype=dt) * 0.02
            flops = 3 * 2 * M * K * I

            t_ref = bench(lambda: torch_ref(x, w1, w3, w2))
            t_vend = bench(lambda: vendor_plus_act(x, w1, w3, w2))
            t_trit = bench(lambda: swiglu_ffn_forward(x, w1, w3, w2))

            print(f"\n[{str(dt):15s}] M={M:<6d} K={K:<4d} I={I:<5d} "
                  f"nominal {flops/1e9:.1f} GFLOP", flush=True)
            for name, t in (("torch ref (3 matmul+silu)", t_ref),
                            ("vendor GEMM + triton act ", t_vend),
                            ("pure triton 3-kernel     ", t_trit)):
                print(f"   {name}: {t:.3f} ms   {flops/t/1e9:.2f} TFLOP/s", flush=True)
    print("\n注意：Ascend 上 vendor GEMM（AI Core）通常显著快于 Triton GEMM；"
          "\n      纯 Triton 三段链用于「需要单算子自包含/端到端可编译」的场景，"
          "\n      生产路径优先看第二行（vendor GEMM + 本文件的 swiglu_act）。")


if __name__ == "__main__":
    sys.exit(main())
