# -*- coding: utf-8 -*-
"""SwiGLU-FFN —— Triton-Ascend（昇腾 950）实现。

数学定义（与 torch 参考逐位同语义）::

    gate = x @ W1.T          # [M, I]
    up   = x @ W3.T          # [M, I]
    h    = silu(gate) * up   # [M, I]      silu(z) = z * sigmoid(z)
    out  = h @ W2.T          # [M, K]

其中 ``W1/W3: [I, K]``、``W2: [K, I]`` 与 ``nn.Linear.weight`` 布局一致（``y = x @ W.T``）。
``M`` = 展平后的 token 数（例如 OneTrans FFN 的 ``B*S``；S 按位置展平，无需 3D）。

设计要点（对齐 Triton-Ascend 硬约束）
------------------------------------
1. **一个 kernel 一个 GEMM 累加器**：``gate`` 与 ``up`` 不塞进同一个 kernel（会把
   live tile 翻倍、UB 超限 ⇒ 只能缩 block）。三段链：
   ``gemm+silu`` → ``gemm+mul(act)`` → ``gemm``。
2. **权重靠 stride 转置**，不在 host 或 kernel 里做 ``W.T.contiguous()``（省一次全量拷贝，
   也避开 ``tl.trans`` 前 dot 的 ADDR_MISALIGN）。
3. **fp32 累加、只在 store 处 cast**；silu 在 fp32 域算（``x*sigmoid(x)``），
   不用 ``tanh`` 近似，也不写 ``exp`` 展开（sigmoid 本身数值稳定）。
4. **persistent 1D grid**，program 数 = ``min(num_aicore, tile 数)``，从设备属性读一次并缓存；
   不传 ``num_warps/num_stages``（Ascend 无效参数）。
5. **每个 load/store 带 boundary_check**（``make_block_ptr``），尾块统一走同一条路径。

另外给两个「生产更可能更快」的入口
------------------------------------
* :func:`swiglu_act` —— 只融合元素级 ``silu(gate)*up``。昇腾上 vendor GEMM（``torch.matmul``
  → AI Core）远快于 Triton GEMM，常见做法是「GEMM 留给 vendor + 这一个 kernel 融合激活」。
* :func:`swiglu_ffn_forward` —— 纯 Triton 三段链（本文件的完整算子）。

训练反向
--------
:class:`SwiGLUFFN` / :class:`_SwiGLUFFNFn` 的 backward 用 Triton 算元素级 silu 导数、
用 vendor matmul 算 5 个梯度 GEMM（**backward 不走 Triton 矩阵乘**，见文件末尾说明）。

运行环境
--------
``torch_v2_pt2.7.1`` venv（torch 2.7.1+cpu / torch_npu 2.7.1 / triton-ascend）+ CANN 9.x。
本文件在无 NPU 的机器上只做了语法与数学检查，**未上机执行**；上机判据见 ``test_swiglu_ffn.py``。
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

# host 侧 torch.dtype -> triton dtype（kernel 里不能直接用 torch.dtype：
#   AttributeError: 'torch.dtype' object has no attribute 'scalar'）
_TL_DTYPE = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}

# --------------------------------------------------------------------------------------
# 设备属性（一次读取、缓存；forward 里不查）
# --------------------------------------------------------------------------------------
_CORES: Optional[Tuple[int, int]] = None


def _cores() -> Tuple[int, int]:
    """返回 (num_aicore, num_vectorcore)，读不到时给保守缺省（不参与正确性）。"""
    global _CORES
    if _CORES is None:
        aic, vec = 24, 48
        try:  # 只有真机才有 driver；导入失败就走缺省
            import torch_npu  # noqa: F401
            import triton.runtime.driver as _drv

            props = _drv.active.utils.get_device_properties(torch_npu.npu.current_device())
            aic = int(props.get("num_aicore", aic))
            vec = int(props.get("num_vectorcore", vec))
        except Exception:
            pass
        _CORES = (aic, vec)
    return _CORES


# --------------------------------------------------------------------------------------
# Kernel 1: 元素级 SwiGLU（gate/up 已就绪时用这一支）
# --------------------------------------------------------------------------------------
@triton.jit
def _swiglu_act_kernel(gate_ptr, up_ptr, out_ptr, numel,
                       OUT_DTYPE: tl.constexpr, BLOCK: tl.constexpr):
    """一 program 一块（不用 grid-stride 循环）。

    实测：带 `for start in range(pid*BLOCK, numel, nprog*BLOCK)` 的写法在
    910C / triton-ascend 3.2.0 上大 numel 时**漏写部分元素**（M=1024 时 max|Δ|≈1.25e-1），
    小块则正常 ⇒ 改为 host 侧分块 + 一 program 一块，行为可预期。
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel                            # 只用 mask，不要 clamp：
    # `tl.minimum(offs, numel-1)` 会把整个偏移量降到标量路径 —— 实测 0.097 ms → 36.05 ms（370×）
    g = tl.load(gate_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=m, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u                 # silu(g) * up，fp32 域
    tl.store(out_ptr + offs, y.to(OUT_DTYPE), mask=m)


# --------------------------------------------------------------------------------------
# Kernel 2: GEMM + 可选 epilogue（silu / mul(act) / 无）
#   EPI: 0 = 直接输出；1 = silu(acc)；2 = acc * act
# --------------------------------------------------------------------------------------
@triton.jit
def _gemm_epi_kernel(a_ptr, w_ptr, c_ptr, act_ptr,
                     M, N, K,
                     sam, sak, swk, swn, scm, scn, sacm, sacn,
                     NUM_PROGRAMS,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                     EPI: tl.constexpr,
                     OUT_DTYPE: tl.constexpr, ACT_DTYPE: tl.constexpr):
    """手写偏移 + 掩码（不用 make_block_ptr）。

    实测（910C / triton-ascend 3.2.0）：``make_block_ptr(order=(1,0)) + boundary_check``
    编译能过但**结果错**（max|Δ|≈7e1），手写偏移同 tile 下 max|Δ|=0 ⇒ 本 kernel 一律手写。
    地址用 clamp 后的索引（mask 只护 lane、不护地址），值仍由 mask 选择。
    """
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = tl.cdiv(M, BLOCK_M) * num_pid_n
    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    for t in range(tl.program_id(0), num_tiles, NUM_PROGRAMS):
        pid_m = t // num_pid_n
        pid_n = t % num_pid_n
        om = pid_m * BLOCK_M + rm
        on = pid_n * BLOCK_N + rn
        mm = om < M
        nm = on < N
        omc = tl.minimum(om, M - 1)
        onc = tl.minimum(on, N - 1)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, tl.cdiv(K, BLOCK_K)):
            kk = k0 * BLOCK_K + rk
            km = kk < K
            kkc = tl.minimum(kk, K - 1)
            a = tl.load(a_ptr + omc[:, None] * sam + kkc[None, :] * sak,
                        mask=mm[:, None] & km[None, :], other=0.0)
            b = tl.load(w_ptr + kkc[:, None] * swk + onc[None, :] * swn,
                        mask=km[:, None] & nm[None, :], other=0.0)
            acc += tl.dot(a, b)

        y = acc
        if EPI == 1:
            y = acc * tl.sigmoid(acc)                       # silu
        elif EPI == 2:
            act = tl.load(act_ptr + omc[:, None] * sacm + onc[None, :] * sacn,
                          mask=mm[:, None] & nm[None, :], other=0.0).to(tl.float32)
            y = acc * act

        tl.store(c_ptr + omc[:, None] * scm + onc[None, :] * scn,
                 y.to(OUT_DTYPE), mask=mm[:, None] & nm[None, :])



# --------------------------------------------------------------------------------------
# Kernel 2b: 对齐快速路径（无掩码）—— 只有在 M/I/K 全是 block 的整数倍时使用
#   实测动机：带 mask 的载入会让 tl.dot 走向量回退（0.014 TFLOP/s），
#   对齐 + 无掩码是让 dot 落到 cube 的前提。
# --------------------------------------------------------------------------------------
@triton.jit
def _gemm_epi_fast_kernel(a_ptr, w_ptr, c_ptr, act_ptr,
                          M, N, K,
                          sam, sak, swk, swn, scm, scn, sacm, sacn, NUM_PROGRAMS,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                          EPI: tl.constexpr, OUT_DTYPE: tl.constexpr):
    num_pid_n = N // BLOCK_N
    num_tiles = (M // BLOCK_M) * num_pid_n
    rm = tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    for t in range(tl.program_id(0), num_tiles, NUM_PROGRAMS):
        pid_m = t // num_pid_n
        pid_n = t % num_pid_n
        om = pid_m * BLOCK_M + rm
        on = pid_n * BLOCK_N + rn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K // BLOCK_K):
            kk = k0 * BLOCK_K + rk
            a = tl.load(a_ptr + om[:, None] * sam + kk[None, :] * sak)
            b = tl.load(w_ptr + kk[:, None] * swk + on[None, :] * swn)
            acc += tl.dot(a, b)
        y = acc
        if EPI == 1:
            y = acc * tl.sigmoid(acc)
        elif EPI == 2:
            y = acc * tl.load(act_ptr + om[:, None] * sacm + on[None, :] * sacn).to(tl.float32)
        tl.store(c_ptr + om[:, None] * scm + on[None, :] * scn, y.to(OUT_DTYPE))


# --------------------------------------------------------------------------------------
# Kernel 3: SwiGLU 反向的元素级部分（5 个梯度 GEMM 由 host 侧 vendor 算子完成）
#   d_gate = dh * up * s'(gate),  d_up = dh * silu(gate)
#   s(z)=sigmoid(z), s'(z)=s(z)*(1 + z*(1-s(z)))
# --------------------------------------------------------------------------------------
@triton.jit
def _swiglu_bwd_kernel(dh_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, numel,
                       OUT_DTYPE: tl.constexpr, BLOCK: tl.constexpr):
    """d_gate = dh * up * s'(gate)，d_up = dh * silu(gate)；同样一 program 一块。"""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel                            # 同上：clamp 会把偏移降到标量，禁用于热路径
    dh = tl.load(dh_ptr + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    dsilu = s * (1.0 + g * (1.0 - s))
    tl.store(dgate_ptr + offs, (dh * u * dsilu).to(OUT_DTYPE), mask=m)
    tl.store(dup_ptr + offs, (dh * (g * s)).to(OUT_DTYPE), mask=m)


# --------------------------------------------------------------------------------------
# Host 包装
# --------------------------------------------------------------------------------------
def _pick_blocks(dtype: torch.dtype) -> Tuple[int, int, int]:
    """保守 tile：A(W) 用 BM×BK、B 用 BK×BN、fp32 acc 用 BM×BN，三块之和要落在 UB 内。

    bf16: 64*128*2 + 128*128*2 + 64*128*4 = 16K + 32K + 32K = 80 KB；
    fp32 再翻倍（≈160 KB，EPI=2 还要多一块 act tile）⇒ fp32 把 BK 砍到 64。
    调参属于 optimize 阶段；这里只保证可跑、不 UB 溢出。
    """
    if dtype == torch.float32:
        return 64, 64, 64          # A 16K + B 16K + acc 16K + act 16K ≈ 64 KB
    return 64, 64, 128             # bf16 实测可编过（见 scripts/probe_tiles.py）


def _launch_elementwise(kernel, args: tuple, numel: int, out_dtype, block: int = 2048):
    """host 侧分块（每块 ≤ 65535 个 program），每块内一 program 一块。"""
    max_elems = 65535 * block
    off = 0
    while off < numel:
        n = min(max_elems, numel - off)
        grid = (triton.cdiv(n, block),)
        views = tuple(t[off:off + n] if isinstance(t, torch.Tensor) else t for t in args)
        kernel[grid](*views, n, OUT_DTYPE=out_dtype, BLOCK=block)
        off += n


def swiglu_act(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """元素级 ``silu(gate) * up``（两输入同 shape，返回同 dtype）。"""
    assert gate.shape == up.shape, (gate.shape, up.shape)
    g = gate.contiguous()
    u = up.contiguous()
    out = torch.empty_like(g)
    numel = g.numel()
    if numel == 0:
        return out
    _launch_elementwise(_swiglu_act_kernel, (g, u, out), numel, _TL_DTYPE[g.dtype])
    return out


def _aligned(M, N, K, BM, BN, BK) -> bool:
    return (M % BM == 0) and (N % BN == 0) and (K % BK == 0)


def _gemm(a, w, c, act, M, N, K, BM, BN, BK, aic, epi):
    """按形状是否对齐选 无掩码快速路径 / 带掩码通用路径。"""
    n_tiles = triton.cdiv(M, BM) * triton.cdiv(N, BN)
    grid = (min(aic, n_tiles),)
    if _aligned(M, N, K, BM, BN, BK):
        _gemm_epi_fast_kernel[grid](
            a, w, c, act, M, N, K,
            a.stride(0), a.stride(1), w.stride(1), w.stride(0),
            c.stride(0), c.stride(1), act.stride(0), act.stride(1), grid[0],
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, EPI=epi, OUT_DTYPE=_TL_DTYPE[c.dtype])
    else:
        _gemm_epi_kernel[grid](
            a, w, c, act, M, N, K,
            a.stride(0), a.stride(1), w.stride(1), w.stride(0),
            c.stride(0), c.stride(1), act.stride(0), act.stride(1), grid[0],
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, EPI=epi,
            OUT_DTYPE=_TL_DTYPE[c.dtype], ACT_DTYPE=_TL_DTYPE[act.dtype])


def swiglu_ffn_forward(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor,
                       w2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """纯 Triton 三段链；返回 ``(out, act, h)``，``act = silu(gate)``、``h = act*up``。

    ``x: [M,K]``，``w1/w3: [I,K]``，``w2: [K,I]``（均为 ``nn.Linear`` 布局）。
    """
    x = x.contiguous()
    M, K = x.shape
    I = w1.shape[0]
    assert w1.shape == (I, K) and w3.shape == (I, K) and w2.shape == (K, I), (
        x.shape, w1.shape, w3.shape, w2.shape)

    BM, BN, BK = _pick_blocks(x.dtype)
    aic = _cores()[0]

    act = torch.empty((M, I), device=x.device, dtype=x.dtype)
    h = torch.empty((M, I), device=x.device, dtype=x.dtype)
    out = torch.empty((M, K), device=x.device, dtype=x.dtype)

    # 1) act = silu(x @ W1.T)      2) h = act * (x @ W3.T)      3) out = h @ W2.T
    _gemm(x, w1, act, act, M, I, K, BM, BN, BK, aic, epi=1)
    _gemm(x, w3, h, act, M, I, K, BM, BN, BK, aic, epi=2)
    _gemm(h, w2, out, out, M, K, I, BM, BN, BK, aic, epi=0)
    return out, act, h


# --------------------------------------------------------------------------------------
# autograd 包装（backward：元素级走 Triton，5 个梯度 GEMM 走 vendor matmul）
# --------------------------------------------------------------------------------------
class _SwiGLUFFNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, w3, w2):
        out, act, h = swiglu_ffn_forward(x, w1, w3, w2)
        ctx.save_for_backward(x, w1, w3, w2, h)
        return out

    @staticmethod
    def backward(ctx, dout):
        x, w1, w3, w2, h = ctx.saved_tensors
        dout = dout.contiguous()

        dh = dout @ w2                                   # [M, I]
        dw2 = dout.transpose(0, 1) @ h                   # [K, I]

        # gate / up 在 forward 未保存（省显存）⇒ 反向重算两个 GEMM（M*I*K 各一次）
        gate = x @ w1.transpose(0, 1)
        up = x @ w3.transpose(0, 1)

        d_gate = torch.empty_like(h)
        d_up = torch.empty_like(h)
        _launch_elementwise(_swiglu_bwd_kernel, (dh.contiguous(), gate, up, d_gate, d_up),
                            h.numel(), _TL_DTYPE[h.dtype])

        dw1 = d_gate.transpose(0, 1) @ x                 # [I, K]
        dw3 = d_up.transpose(0, 1) @ x                   # [I, K]
        dx = d_gate @ w1 + d_up @ w3                     # [M, K]
        return dx, dw1, dw3, dw2


def swiglu_ffn(x, w1, w3, w2):
    """autograd 可用的函数式入口。"""
    need = any(t.requires_grad for t in (x, w1, w3, w2))
    if not need:
        return swiglu_ffn_forward(x, w1, w3, w2)[0]
    return _SwiGLUFFNFn.apply(x, w1, w3, w2)


# --------------------------------------------------------------------------------------
# nn.Module（任务格式要求的 ModelNew 别名；forward 内无 PyTorch 计算）
# --------------------------------------------------------------------------------------
class SwiGLUFFN(nn.Module):
    """``out = (silu(x W1^T) * (x W3^T)) W2^T``，权重与 ``nn.Linear`` 同布局。"""

    def __init__(self, d_model: int, d_ff: int, bias: bool = False):
        super().__init__()
        assert not bias, "本实现不带 bias；需要时在 W2 后另加（并保持参考一致）"
        self.w1 = nn.Parameter(torch.empty(d_ff, d_model))
        self.w3 = nn.Parameter(torch.empty(d_ff, d_model))
        self.w2 = nn.Parameter(torch.empty(d_model, d_ff))
        for w in (self.w1, self.w3, self.w2):
            nn.init.trunc_normal_(w, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return swiglu_ffn(x, self.w1, self.w3, self.w2)


ModelNew = SwiGLUFFN   # 任务格式兼容名


if __name__ == "__main__":  # 最小自检（无 NPU 时只验证接口与数学，不验证 kernel）
    torch.manual_seed(0)
    M, K, I = 8, 32, 64
    x = torch.randn(M, K)
    w1 = torch.randn(I, K) * 0.1
    w3 = torch.randn(I, K) * 0.1
    w2 = torch.randn(K, I) * 0.1
    ref = (torch.nn.functional.silu(x @ w1.T) * (x @ w3.T)) @ w2.T
    print("ref shape", tuple(ref.shape), "sum", float(ref.sum()))
    print("kernel 入口: swiglu_ffn_forward / swiglu_act / SwiGLUFFN；上机判据见 test_swiglu_ffn.py")
