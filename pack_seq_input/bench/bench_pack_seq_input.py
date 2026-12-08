# -*- coding: utf-8 -*-
"""pack_seq_input 计时：两种布局 × BR，对比 torch 的 cat+add+mul（B 小，避免 OOM）。"""
import gc
import statistics
import time

import torch
import torch_npu  # noqa: F401

from pack_seq_input import pack_seq_input, pack_seq_input_ref


def dev_ms(fn, warmup=2, iters=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        e0 = torch.npu.Event(enable_timing=True); e1 = torch.npu.Event(enable_timing=True)
        e0.record(); fn(); e1.record(); torch.npu.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def host_us(fn, iters=20):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    torch.npu.synchronize()
    return (t1 - t0) / iters * 1e6


if __name__ == "__main__":
    NSLOT, NS, S, B = 14, 64, 192, 512
    D = NSLOT * NS
    nbytes = B * S * D * 2
    print(f"B={B} S={S} D={D} 单张量 {nbytes/2**20:.0f} MiB | free "
          f"{torch.npu.mem_get_info()[0]/2**30:.1f} GiB", flush=True)

    g = torch.Generator(device="cpu").manual_seed(0)
    pos = torch.randn(S, D, generator=g).float().npu()
    past = torch.randint(1, S + 1, (B,), generator=g).int().npu()
    idx = torch.arange(S, device="npu").int().unsqueeze(0).expand(B, S).contiguous()
    valid = (idx < past.unsqueeze(-1)).contiguous()
    out = torch.empty(B, S, D, device="npu", dtype=torch.bfloat16)

    for layout, shape in (("slots", (NSLOT, B, S, NS)), ("flat", (B, S, NSLOT, NS))):
        parts = torch.randn(*shape, generator=g).bfloat16().npu()
        f_t = lambda: pack_seq_input_ref(parts, pos, valid, idx, past, layout=layout)
        a, m1 = f_t()
        td, th = dev_ms(f_t), host_us(f_t)
        print(f"[{layout}] torch   dev {td*1e3:7.1f}us host {th:6.1f}us  "
              f"{(nbytes*5)/(td*1e-3)/1e9:6.1f} GB/s", flush=True)
        del a, m1
        gc.collect(); torch.npu.empty_cache()
        for br in (4, 8, 16):
            f_k = lambda b=br: pack_seq_input(parts, pos, valid, idx, past, out=out, br=b, layout=layout)
            bout, m2 = f_k()
            ref, refm = pack_seq_input_ref(parts, pos, valid, idx, past, layout=layout)
            torch.npu.synchronize()
            rel = (bout.float() - ref.float()).abs().max().item() / max(ref.float().abs().max().item(), 1e-6)
            mask_ok = bool((m2 == refm).all().item())
            del bout, m2, ref, refm
            gc.collect(); torch.npu.empty_cache()
            kd, kh = dev_ms(f_k), host_us(f_k)
            print(f"[{layout}] triton BR={br:<3d} dev {kd*1e3:7.1f}us host {kh:6.1f}us  "
                  f"{(nbytes*2)/(kd*1e-3)/1e9:6.1f} GB/s  加速 {td/kd:5.2f}x rel={rel:.1e} mask={mask_ok}", flush=True)
        del parts
        gc.collect(); torch.npu.empty_cache()
