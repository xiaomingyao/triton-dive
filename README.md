# triton-dive

Ascend NPU（910C / 950）上的 **Triton 算子**集合。每个算子一个子目录，自带正确性用例、
计时脚本与踩坑记录。

| 算子 | 说明 | 状态 |
|---|---|---|
| [`swiglu_ffn`](swiglu_ffn/README.md) | SwiGLU 门控 FFN：`silu(xW1ᵀ)⊙(xW3ᵀ)·W2ᵀ`，GEMM+激活融合 | PASS 24/24；生产建议用 vendor GEMM + `npu_swiglu`（Triton 版作基线与参考实现） |
| [`pack_seq_input`](pack_seq_input/README.md) | 历史段 14 槽拼装 + 位置编码 + varlen 掩码，单 kernel 融合 | PASS 6/6；vs torch **1.22×**（14 源布局）/ **2.24×**（交错布局），910C 实测 |

## 约定

- 每个算子目录：`src/`（kernel）、`tests/`（正确性）、`bench/`（计时）、`scripts/`（远端执行/探针）、`docs/`。
- 选型判据：**GEMM 占比高交给 vendor**；**memory-bound + 多算子串联 + 结构依赖数据** 才写 Triton（两篇 README 各有实测对照）。
- 判据口径：精度用**相对误差**（`max|Δ| ÷ max|ref|`）；性能只报同 dtype/同 shape 的中位 ms 与名义 TFLOP/s，
  禁跨 dtype/shape 相除算收益。
- 运行环境：`torch 2.10.0+cpu` + `torch_npu 2.10.0.post4` + `triton-ascend 3.2.0` + CANN 9.x（910C），
  或 `torch 2.7.1` + `torchrec 1.2.0`（950DT 训练栈）。
- 编译与下发链路（`.ttir → .ttadapter → .npubin → launcher .so`）见
  [`swiglu_ffn/docs/COMPILE_AND_DISPATCH.md`](swiglu_ffn/docs/COMPILE_AND_DISPATCH.md)
  与 [`pack_seq_input/README.md`](pack_seq_input/README.md) 第三节。
