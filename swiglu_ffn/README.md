# swiglu_ffn —— Triton-Ascend 版 SwiGLU 门控 FFN

在昇腾 NPU（910C / 950）上用 **Triton** 实现并验证过的 SwiGLU-FFN 算子：

```
out = ( silu(x·W1ᵀ) ⊙ (x·W3ᵀ) ) · W2ᵀ
        └── gate ──┘   └── up ──┘
x:[M,K]   W1,W3:[I,K]   W2:[K,I]      # 与 nn.Linear.weight 同布局（y = x @ W.T）
```

`M` = 展平后的 token 数（例如 `B*S`）。与经典 FFN 的关系：`Linear(d→4d) → GELU → Linear(4d→d)`
换成 3 个 GEMM + `silu(gate)⊙up`；要与经典等参数量，取 `I ≈ (8/3)d`。

## 目录

```
swiglu_ffn/
├── src/swiglu_ffn.py          # 4 个 @triton.jit kernel + host 包装 + autograd + nn.Module
├── tests/test_swiglu_ffn.py   # 前向 / 反向 / 非 contiguous 权重 三组用例
├── bench/bench_swiglu_ffn.py  # torch 参考 vs vendor+act vs 纯 Triton 计时
├── scripts/
│   ├── run_on_910c.sh          # 在 910C 上用临时容器跑（probe/test/bench/tiles/cache）
│   └── probe_tiles.py         # tile 与 UB 预算探测（20 组对照）
└── docs/COMPILE_AND_DISPATCH.md   # .py → NPU 二进制 → 下发的完整链路（实测产物）
```

## 两个入口

```python
from swiglu_ffn import swiglu_act, swiglu_ffn, SwiGLUFFN

# A) 只融合元素级（生产推荐：GEMM 交给 vendor AI Core，激活+相乘用 Triton）
h   = swiglu_act(x @ w1.T, x @ w3.T)      # 1 次读写，替代 torch 的 silu+mul 两遍
out = h @ w2.T

# B) 纯 Triton 三段链（自包含算子 / 想整条链都在 Triton 里）
out = swiglu_ffn(x, w1, w3, w2)           # x 等带 requires_grad 时走 autograd

# C) 模块形态（任务格式兼容名 ModelNew）
m = SwiGLUFFN(d_model=256, d_ff=1024)
```

反向：`d_gate/d_up` 由 `_swiglu_bwd_kernel`（Triton）算，5 个梯度 GEMM 走 vendor matmul。
`gate/up` 不保存、反向重算（省显存，多两个 GEMM）。

## 在 910C 上跑（实测通过）

```bash
# 节点：8×910C（Ascend910_9362，每卡 2 die）。NPU0 可能被 vLLM 占用 ⇒ 用 die 1
bash scripts/run_on_910c.sh probe 1     # torch/torch_npu/triton 版本 + 可见卡数
bash scripts/run_on_910c.sh test  1     # 正确性
bash scripts/run_on_910c.sh bench 1     # 计时
bash scripts/run_on_910c.sh tiles 1     # tile/UB 对照（20 组）
```

容器形态：`--rm --privileged -v /dev:/dev -v /usr/local/Ascend/driver:...:ro`
（漏挂 driver 会 `ImportError: libascend_hal.so`），`ASCEND_RT_VISIBLE_DEVICES` 选 die，
`TRITON_CACHE_DIR=/w/.triton_cache` 让编译产物留在宿主可取证。

## 实测结果（910C / Ascend910_9362 / torch 2.10 + triton 3.2.0）

正确性（相对误差 = max|Δ| ÷ max|ref|）：

| dtype | 形状 | rel\|Δ\| vs fp32 参考 | 判定 |
|---|---|---|---|
| fp32 | 64×256×1024 / 1024×256×1024 | 1.6e-07 / 9.0e-07 | PASS |
| bf16 | 64×256×1024 / 1024×256×1024 | 3.7e-03 / 3.9e-03 | PASS（tol 2e-2） |
| bf16 | 33×97×65（非对齐尾块） | 3.0e-03 | PASS |

反向（vs torch autograd）：fp32 `dx/dW1/dW3/dW2` ≤ 7.2e-07；bf16 ≤ 3.2e-2（tol 5×）⇒ PASS。
非 contiguous 权重（`.T` 视图）：3.6e-07 ⇒ PASS。

> bf16 大 shape 的绝对误差看起来有 1e-1 量级（= 输出尺度 ~24 × bf16 eps），**按相对量判**才正确 ——
> 用绝对阈值会误判成 FAIL。

## 实测性能（910C / die1，15 次 sync 取中位，名义 FLOPs = 3×2MKI）

| dtype | 形状 | torch 参考（3 matmul+silu） | vendor GEMM + `swiglu_act` | 纯 Triton 3-kernel |
|---|---|---|---|---|
| bf16 | M=8192 K=256 I=1024（12.9 GFLOP） | 0.134 ms / 96.2 TF | **0.208 ms / 62.0 TF** | 0.467 ms / 27.6 TF |
| bf16 | M=8192 K=512 I=2048（51.5 GFLOP） | 0.338 ms / 152.4 TF | **0.359 ms / 143.5 TF** | 1.013 ms / 50.9 TF |
| fp32 | M=8192 K=256 I=1024 | 0.269 ms / 47.9 TF | **0.268 ms / 48.0 TF** | 0.653 ms / 19.7 TF |
| fp32 | M=8192 K=512 I=2048 | 1.078 ms / 47.8 TF | **1.000 ms / 51.5 TF** | 2.082 ms / 24.8 TF |

结论（同批同 shape 才可比）：

* **vendor GEMM + `swiglu_act`**：小形状比 torch 参考慢 55%（0.208 vs 0.134 ms，元素级融合在那组里占比高），
  大形状基本持平甚至更快（0.359 vs 0.338、1.000 vs 1.078）⇒ 生产路径用它，元素级融合本身几乎免费；
* **纯 Triton 3-kernel**：bf16 大形状 50.9 TF ≈ vendor 的 1/3，小形状 27.6 TF ⇒ 可用的自包含实现，
  但拿性能就交给 AI Core 的 GEMM。

## 进阶

* 编译产物与下发链路（`.ttir → .ttadapter → .npubin → launcher .so`、cache key、AOT 预热）见
  `docs/COMPILE_AND_DISPATCH.md`。
* 想拿到 AI Core 的 GEMM 性能：生产路径用 `swiglu_act` + vendor GEMM；纯 Triton 三段链用于
  自包含/可编译性验证，GEMM 效率低于 vendor 是预期。
