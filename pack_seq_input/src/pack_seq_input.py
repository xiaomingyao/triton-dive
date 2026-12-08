# -*- coding: utf-8 -*-
"""pack_seq_input 第二版：按槽位静态展开（每槽一次连续 DMA），并对照“生产端已按目标布局写”。

第一版失败原因：扁平 offset 上做 `off // D`、`off % NS` 逐元素整数除法 + 非仿射 gather，
AIV 上退化成标量搬运（11 GB/s vs torch 700 GB/s）。这里改两种数据布局：
  A) parts:[NSLOT,B,S,NS]（14 个源，槽位间步长 ROWSTRIDE）→ 每槽一次 [BR,NS] 连续段
  B) parts:[B,S,NSLOT,NS]（生产端直接写成交错布局）→ 整行 896 维一次连续
"""
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_slots(parts_ptr, pos_ptr, valid_ptr, idx_ptr, past_ptr, out_ptr, mask_ptr,
                NROWS, S, ROWSTRIDE,
                NS: tl.constexpr, NSLOT: tl.constexpr, D: tl.constexpr, BR: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = rows < NROWS
    d = tl.arange(0, NS)
    ok = tl.load(valid_ptr + rows, mask=rm, other=0).to(tl.float32)
    prow = (rows % S)[:, None] * D
    for slot in tl.static_range(NSLOT):
        src = slot * ROWSTRIDE + rows[:, None] * NS + d[None, :]
        v = tl.load(parts_ptr + src, mask=rm[:, None], other=0.0).to(tl.float32)
        p = tl.load(pos_ptr + prow + slot * NS + d[None, :], mask=rm[:, None], other=0.0)
        y = (v + p) * ok[:, None]
        tl.store(out_ptr + rows[:, None] * D + (slot * NS + d[None, :]),
                 y.to(out_ptr.dtype.element_ty), mask=rm[:, None])
    past = tl.load(past_ptr + rows // S, mask=rm, other=0)
    idxv = tl.load(idx_ptr + rows, mask=rm, other=0)
    tl.store(mask_ptr + rows, (idxv < past) & (ok > 0), mask=rm)


@triton.jit
def _pack_flat(parts_ptr, pos_ptr, valid_ptr, idx_ptr, past_ptr, out_ptr, mask_ptr,
               NROWS, S, NS: tl.constexpr, D: tl.constexpr, BR: tl.constexpr):
    """parts 已是 [B,S,NSLOT,NS] 连续布局：整行 896 维一次读写。"""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = rows < NROWS
    dims = tl.arange(0, D)
    off = rows[:, None] * D + dims[None, :]
    m2 = rm[:, None]
    v = tl.load(parts_ptr + off, mask=m2, other=0.0).to(tl.float32)
    p = tl.load(pos_ptr + (rows % S)[:, None] * D + dims[None, :], mask=m2, other=0.0)
    ok = tl.load(valid_ptr + rows, mask=rm, other=0).to(tl.float32)
    tl.store(out_ptr + off, ((v + p) * ok[:, None]).to(out_ptr.dtype.element_ty), mask=m2)
    past = tl.load(past_ptr + rows // S, mask=rm, other=0)
    idxv = tl.load(idx_ptr + rows, mask=rm, other=0)
    tl.store(mask_ptr + rows, (idxv < past) & (ok > 0), mask=rm)


def pack_seq_input(parts, pos, valid, idx, past_sum, out=None, br=8, layout="slots"):
    NSLOT, B, S, NS = parts.shape if layout == "slots" else (parts.shape[2], parts.shape[0], parts.shape[1], parts.shape[3])
    D = NSLOT * NS
    if out is None:
        out = torch.empty(B, S, D, device=parts.device, dtype=parts.dtype)
    mask = torch.empty(B, S, device=parts.device, dtype=torch.bool)
    nrows = B * S
    grid = (triton.cdiv(nrows, br),)
    if layout == "slots":
        _pack_slots[grid](parts, pos, valid, idx, past_sum, out, mask,
                          nrows, S, B * S * NS, NS=NS, NSLOT=NSLOT, D=D, BR=br)
    else:
        _pack_flat[grid](parts, pos, valid, idx, past_sum, out, mask,
                         nrows, S, NS=NS, D=D, BR=br)
    return out, mask


def pack_seq_input_ref(parts, pos, valid, idx, past_sum, layout="slots"):
    NSLOT, B, S, NS = parts.shape if layout == "slots" else (parts.shape[2], parts.shape[0], parts.shape[1], parts.shape[3])
    D = NSLOT * NS
    x = parts.permute(1, 2, 0, 3).reshape(B, S, D) if layout == "slots" else parts.reshape(B, S, D)
    x = x + pos.unsqueeze(0)
    x = x * valid.unsqueeze(-1).to(x.dtype)
    mask = valid & (idx < past_sum.unsqueeze(-1))
    return x, mask
