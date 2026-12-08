# -*- coding: utf-8 -*-
"""探测：Ascend 上 GEMM tile 的 UB 预算边界（找出哪组 block 能编过）。

只做一件事：对若干 (BM,BN,BK) 与两种寻址（block_ptr / 手写偏移）逐一编译+执行，
打印 OK/FAIL 与失败码。用于给 swiglu_ffn 选落点，不做性能结论。
"""
import sys

import torch
import triton
import triton.language as tl


@triton.jit
def gemm_bp(a_ptr, w_ptr, c_ptr, M, N, K,
            sam, sak, swk, swn, scm, scn,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a = tl.make_block_ptr(a_ptr, (M, K), (sam, sak), (pid_m * BM, 0), (BM, BK), order=(1, 0))
    b = tl.make_block_ptr(w_ptr, (K, N), (swk, swn), (0, pid_n * BN), (BK, BN), order=(1, 0))
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        acc += tl.dot(tl.load(a, boundary_check=(0, 1)), tl.load(b, boundary_check=(0, 1)))
        a = tl.advance(a, (0, BK))
        b = tl.advance(b, (BK, 0))
    c = tl.make_block_ptr(c_ptr, (M, N), (scm, scn), (pid_m * BM, pid_n * BN), (BM, BN), order=(1, 0))
    tl.store(c, acc.to(c_ptr.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def gemm_man(a_ptr, w_ptr, c_ptr, M, N, K,
             sam, sak, swk, swn, scm, scn,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, BK)):
        kk = k0 * BK + rk
        am = (rm < M)[:, None] & (kk < K)[None, :]
        bm = (kk < K)[:, None] & (rn < N)[None, :]
        a = tl.load(a_ptr + rm[:, None] * sam + kk[None, :] * sak, mask=am, other=0.0)
        b = tl.load(w_ptr + kk[:, None] * swk + rn[None, :] * swn, mask=bm, other=0.0)
        acc += tl.dot(a, b)
    cm = (rm < M)[:, None] & (rn < N)[None, :]
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(c_ptr.dtype.element_ty), mask=cm)


def try_one(variant, BM, BN, BK, dt):
    M, N, K = 128, 256, 256
    a = torch.randn(M, K, device="npu", dtype=dt)
    w = torch.randn(N, K, device="npu", dtype=dt)      # [out=N, in=K]
    c = torch.empty(M, N, device="npu", dtype=dt)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    kern = gemm_bp if variant == "bp" else gemm_man
    kern[grid](a, w, c, M, N, K, a.stride(0), a.stride(1), w.stride(1), w.stride(0),
               c.stride(0), c.stride(1), BM=BM, BN=BN, BK=BK)
    torch.npu.synchronize()
    ref = a @ w.T
    return (c.float() - ref.float()).abs().max().item()


if __name__ == "__main__":
    print("device:", torch.npu.get_device_name(0))
    for dt in (torch.bfloat16, torch.float32):
        for variant in ("bp", "man"):
            for (BM, BN, BK) in [(64, 64, 128), (64, 64, 64), (32, 64, 64), (32, 32, 32), (16, 16, 16)]:
                tag = f"{str(dt).replace('torch.',''):9s} {variant:4s} BM{BM:<3d}BN{BN:<4d}BK{BK:<4d}"
                try:
                    d = try_one(variant, BM, BN, BK, dt)
                    tol = 2e-2 if dt == torch.bfloat16 else 1e-3
                    print(f"{tag} -> OK  max|d|={d:.2e} {'(tol ok)' if d <= tol else '(MISMATCH!)'}", flush=True)
                except Exception as e:
                    msg = str(e).splitlines()
                    key = [m for m in msg if "overflow" in m or "error:" in m][:1]
                    print(f"{tag} -> FAIL {key[0][:110] if key else type(e).__name__}", flush=True)
    sys.exit(0)
