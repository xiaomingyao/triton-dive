# -*- coding: utf-8 -*-
"""pack_seq_input 正确性：与 torch 参考对齐（含 varlen 无效位、槽边界、非对齐尾块）。"""
import torch
import torch_npu  # noqa: F401

from pack_seq_input import pack_seq_input, pack_seq_input_ref


def case(NSLOT, B, S, NS, seed=0, varlen=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    parts = torch.randn(NSLOT, B, S, NS, generator=g).bfloat16().npu()
    pos = torch.randn(S, NSLOT * NS, generator=g).float().npu()
    if varlen:
        past = torch.randint(1, S + 1, (B,), generator=g).int().npu()
        idx = torch.arange(S, device="npu").int().unsqueeze(0).expand(B, S).contiguous()
        valid = idx < past.unsqueeze(-1)
    else:
        past = torch.full((B,), S, dtype=torch.int32, device="npu")
        idx = torch.zeros(B, S, dtype=torch.int32, device="npu")
        valid = torch.ones(B, S, dtype=torch.bool, device="npu")

    out, mask = pack_seq_input(parts, pos, valid, idx, past)
    ref, ref_mask = pack_seq_input_ref(parts, pos, valid, idx, past)
    torch.npu.synchronize()

    scale = ref.float().abs().max().item()
    d = (out.float() - ref.float()).abs().max().item()
    rel = d / max(scale, 1e-6)
    mask_ok = bool((mask == ref_mask).all().item())
    ok = rel <= 2e-2 and mask_ok
    print(f"[{'PASS' if ok else 'FAIL'}] NSLOT={NSLOT} B={B} S={S} NS={NS} "
          f"|Δ|={d:.3e} rel={rel:.2e} scale={scale:.2f} mask一致={mask_ok} "
          f"有效位占比={ref_mask.float().mean().item():.3f}", flush=True)
    return ok


if __name__ == "__main__":
    results = [
        case(14, 8, 16, 64),          # 小规模
        case(14, 4, 1, 64),           # S=1
        case(14, 3, 7, 64),           # 非对齐 S
        case(1, 5, 9, 64),            # 单槽
        case(14, 5, 12, 32),          # NS≠64
        case(14, 8, 16, 64, varlen=False),
    ]
    print(f"\n汇总: {sum(results)}/{len(results)} PASS", flush=True)
    raise SystemExit(0 if all(results) else 1)
