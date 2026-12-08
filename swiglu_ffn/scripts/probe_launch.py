# -*- coding: utf-8 -*-
"""探测：Ascend 上「program 数」对同一份工作的耗时影响（验证固定 per-program 开销）。

同一 numel、同一 BLOCK：一种用少数 program + 内部循环，一种用大量 program（每 program 一块）。
"""
import statistics
import torch
import triton
import triton.language as tl


@triton.jit
def copy_few(x_ptr, y_ptr, numel, nprog, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, numel, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < numel
        v = tl.load(x_ptr + offs, mask=m, other=0.0)
        tl.store(y_ptr + offs, v, mask=m)


@triton.jit
def copy_many(x_ptr, y_ptr, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.store(y_ptr + offs, v, mask=m)


@triton.jit
def silu_mul(x_ptr, y_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    g = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(y_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, ((g * tl.sigmoid(g)) * u).to(x_ptr.dtype.element_ty), mask=m)


def t(fn, n=20):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(n):
        e0 = torch.npu.Event(enable_timing=True); e1 = torch.npu.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.npu.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


if __name__ == "__main__":
    numel = 8192 * 1024
    BLOCK = 2048
    x = torch.randn(numel, device="npu", dtype=torch.bfloat16)
    y = torch.randn(numel, device="npu", dtype=torch.bfloat16)
    o = torch.empty_like(x)
    nblk = triton.cdiv(numel, BLOCK)
    print(f"numel={numel} BLOCK={BLOCK} blocks={nblk}", flush=True)

    for nprog in (1, 8, 24, 48, 96, 192):
        ms = t(lambda p=nprog: copy_few[(p,)](x, o, numel, p, BLOCK=BLOCK))
        print(f"copy_few  grid={nprog:<5d} {ms:8.3f} ms  ({ms / nblk * 1000:6.2f} us/block)", flush=True)

    ms = t(lambda: copy_many[(nblk,)](x, o, numel, BLOCK=BLOCK))
    print(f"copy_many grid={nblk:<5d} {ms:8.3f} ms  ({ms / nblk * 1000:6.2f} us/block)", flush=True)

    for nprog, blk in ((48, 16384), (96, 8192)):
        nb = triton.cdiv(numel, blk)
        ms = t(lambda p=nprog, b=blk: silu_mul[(p,)](x, y, o, numel, BLOCK=b) if False else silu_mul[(nb,)](x, y, o, numel, BLOCK=b))
        print(f"silu_mul  many BLOCK={blk:<6d} grid={nb:<5d} {ms:8.3f} ms", flush=True)
    torch.npu.synchronize()
