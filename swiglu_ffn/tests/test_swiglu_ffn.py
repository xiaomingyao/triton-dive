# -*- coding: utf-8 -*-
"""SwiGLU-FFN 正确性测试（昇腾 950 上跑）。

用法（容器内，venv 必须是训练用的那套）::

    source /opt/buildtools/torch_v2_pt2.7.1/bin/activate
    python test_swiglu_ffn.py

判据（全部 PASS 才算过）：
  1. forward：与 ``(silu(x@W1.T) * (x@W3.T)) @ W2.T`` 的 max|Δ| —— fp32 ≤ 1e-4、bf16 ≤ 2e-2（相对量级）；
  2. 纯 Triton 三段链 与「vendor GEMM + swiglu_act」两条路径互相一致（同 dtype 下 max|Δ| ≤ 1e-5/2e-2）；
  3. backward：与 torch autograd 的 dx/dW1/dW3/dW2 逐项比对；
  4. 形状矩阵含非对齐尾块（K/I/M 非 16 倍数），验证 boundary_check 与 stride 传递。
"""
import itertools
import sys

import torch
import torch.nn.functional as F

from swiglu_ffn import swiglu_act, swiglu_ffn, swiglu_ffn_forward

DEV = "npu" if (hasattr(torch, "npu") and torch.npu.is_available()) else "cpu"
TOL = {torch.float32: 1e-4, torch.bfloat16: 2e-2, torch.float16: 2e-2}   # 相对量（÷ max|ref|）


def reference(x, w1, w3, w2):
    return (F.silu(x @ w1.T) * (x @ w3.T)) @ w2.T


def vendor_then_act(x, w1, w3, w2):
    """生产常见形态：GEMM 全给 vendor，只有激活+乘走 Triton。"""
    gate = x @ w1.T
    up = x @ w3.T
    return swiglu_act(gate, up) @ w2.T


def maxdiff(a, b):
    return (a.float() - b.float()).abs().max().item()


def run_fwd_cases():
    ok = True
    cases = [
        (64, 256, 1024),      # OneTrans FFN 形状（M 小）
        (1024, 256, 1024),    # 中等
        (33, 97, 65),         # 非 16 倍数：尾块 + 非对齐
        (7, 64, 128),         # 小 M
    ]
    for dt in (torch.float32, torch.bfloat16):
        for (M, K, I) in cases:
            torch.manual_seed(0)
            x = torch.randn(M, K, device=DEV, dtype=dt)
            w1 = torch.randn(I, K, device=DEV, dtype=dt) * 0.1
            w3 = torch.randn(I, K, device=DEV, dtype=dt) * 0.1
            w2 = torch.randn(K, I, device=DEV, dtype=dt) * 0.1
            ref = reference(x, w1, w3, w2)
            # 参考的 fp32 版本：用来区分「bf16 舍入」与「逻辑错」（容差必须按相对量判）
            ref32 = reference(x.float(), w1.float(), w3.float(), w2.float())
            got, act, h = swiglu_ffn_forward(x, w1, w3, w2)
            got2 = vendor_then_act(x, w1, w3, w2)
            scale = max(1e-6, ref32.abs().max().item())
            d1, d2 = maxdiff(got, ref) / scale, maxdiff(got, got2) / scale
            dr = maxdiff(got, ref32) / scale
            tol = TOL[dt]
            flag = (d1 <= tol) and (d2 <= tol) and (dr <= tol)
            ok &= flag
            print(f"[fwd] {str(dt):15s} M={M:5d} K={K:4d} I={I:5d} "
                  f"rel|Δ| vs ref {d1:.3e} | vs fp32-ref {dr:.3e} | 两路径 {d2:.3e} "
                  f"tol {tol:.0e} scale {scale:.2f} -> {'PASS' if flag else 'FAIL'}")
    return ok


def run_bwd_cases():
    ok = True
    for (M, K, I) in [(64, 256, 1024), (33, 97, 65)]:
        for dt in (torch.float32, torch.bfloat16):
            torch.manual_seed(0)
            base = dict(device=DEV, dtype=dt)
            xr = torch.randn(M, K, **base)
            w1r = torch.randn(I, K, **base) * 0.1
            w3r = torch.randn(I, K, **base) * 0.1
            w2r = torch.randn(K, I, **base) * 0.1
            g = torch.randn(M, K, **base) * 0.05

            # 参考路径（torch autograd）
            x1, w11, w31, w21 = (t.clone().requires_grad_(True) for t in (xr, w1r, w3r, w2r))
            (reference(x1, w11, w31, w21) * g).sum().backward()

            # Triton 路径
            x2, w12, w32, w22 = (t.clone().requires_grad_(True) for t in (xr, w1r, w3r, w2r))
            (swiglu_ffn(x2, w12, w32, w22) * g).sum().backward()

            pairs = [("dx", x1.grad, x2.grad), ("dW1", w11.grad, w12.grad),
                     ("dW3", w31.grad, w32.grad), ("dW2", w21.grad, w22.grad)]
            tol = TOL[dt] * 5   # 反向容差放宽 5×（链式累积）
            for name, a, b in pairs:
                d = maxdiff(a, b)
                flag = d <= tol * max(1.0, a.abs().max().item())
                ok &= flag
                print(f"[bwd] {str(dt):15s} M={M:4d} {name:4s} |Δ| {d:.3e} "
                      f"(|g|max {a.abs().max():.3e}) -> {'PASS' if flag else 'FAIL'}")
    return ok


def run_stride_cases():
    """权重非 contiguous（.T 视图）与输入非 contiguous，验证全部靠 stride 寻址。"""
    ok = True
    M, K, I = 40, 96, 128
    torch.manual_seed(0)
    x = torch.randn(M, K, device=DEV)
    w1t = torch.randn(K, I, device=DEV) * 0.1     # 存成 [K,I]，用时转置
    w3t = torch.randn(K, I, device=DEV) * 0.1
    w2t = torch.randn(I, K, device=DEV) * 0.1
    ref = reference(x, w1t.T, w3t.T, w2t.T)
    got = swiglu_ffn_forward(x, w1t.T, w3t.T, w2t.T)[0]
    d = maxdiff(got, ref)
    flag = d <= 1e-4
    ok &= flag
    print(f"[stride] 非 contiguous 权重 |Δ| {d:.3e} -> {'PASS' if flag else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print(f"device={DEV} torch={torch.__version__}")
    results = {"fwd": run_fwd_cases(), "bwd": run_bwd_cases(), "stride": run_stride_cases()}
    print("\n==== 汇总 ====")
    for k, v in results.items():
        print(f"  {k:7s} {'PASS' if v else 'FAIL'}")
    sys.exit(0 if all(results.values()) else 1)
