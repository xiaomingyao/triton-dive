# 从 `.py` 到 NPU 二进制：Triton-Ascend 的编译与下发链路

> 全部产物/字段取自 **910C（Ascend910_9362）** 上本项目的实测：
> `triton 3.2.0` + `torch 2.10.0+cpu` + `torch_npu 2.10.0.post4`，容器
> `quay.io/ascend/vllm-ascend:v0.26.0rc2-a3-openeuler`。

## 一、整体链路（5 段）

```
kernel.py  ──AST──►  TTIR  ──布局/切分──►  TTAdapter  ──昇腾后端──►  BiShengIR(hivm)  ──►  .npubin  ──►  launcher .so
(@triton.jit)        .ttir                .ttadapter                  hivm.hir.*            ELF(Ascend)     pybind + ACL
```

| 段 | 产物（缓存目录内） | 实测 | 说明 |
|---|---|---|---|
| ① AST → TTIR | `_gemm_epi_kernel.ttir` | 12,135 B | 首行 `module attributes {hacc.target = #hacc.target<"Ascend910_9362">}`；constexpr 已特化成 `tensor<64x64xf32>` / `tensor<128x64xbf16>` |
| ② 布局/切分 | `_gemm_epi_kernel.ttadapter` | 14,582 B | tililing、UB 分配、blockify 决策 |
| ③ 昇腾方言（BiShengIR） | 无落盘文件，只在报错里可见 | — | `hivm.hir.store` / `hivm.hir.sync_block_wait[<VECTOR>,<PIPE_MTE2>]` / `#hivm.address_space<ub>`；UB 上限在这里比（`1572864 bits` = 192 KB） |
| ④ 目标码 | **`_gemm_epi_kernel.npubin`** | 8,512 B | `ELF 64-bit LSB executable, unknown arch 0x1029`（Ascend 机器码）——**这就是下发到 NPU 的二进制** |
| ⑤ host 封装 | `launcher_cxx11abi1.cpython-312-aarch64-linux-gnu.so` | 每 kernel 一个 | pybind 模块：算 grid/参数、调 CANN runtime |

同目录还有 `_gemm_epi_kernel.json`（元数据，3,235 B）与 `__grp___gemm_epi_kernel.json`，前者关键字段：

```json
{"target": {"backend": "npu", "arch": "Ascend910_9362", "warp_size": 0},
 "kernel_name": "_gemm_epi_kernel",
 "num_warps": 32, "num_stages": 2, "auto_blockify_size": 1,
 "enable_fp_fusion": true, "auto_tile_and_bind_subblock": true, ...}
```

⇒ `num_warps / num_stages` 由后端填；**launch 时手传是无效的**（GPU-only 参数）。

## 二、缓存：key 与落点

```
$TRITON_CACHE_DIR  (默认 ~/.triton/cache)/<hash>/{*.ttir,*.ttadapter,*.npubin,*.json}
                                              /<hash>/launcher_*.so
```

- hash = **源码 + constexpr 实参 + dtype + target(arch)**。改一个 `BLOCK_M` 就是一条新 hash，
  一次 `test` 里出现几十个目录是正常的。
- ⚠️ **容器 `--rm` 会把 cache 一起删掉**（默认在容器 root 的 `~/.triton`）。本项目统一用
  `-e TRITON_CACHE_DIR=/w/.triton_cache` 挂到宿主，产物可留档、可预热。
- 常见开关：`TRITON_ALWAYS_COMPILE=1` 强制重编（验证“改了有没有生效”）；`TRITON_KERNEL_DUMP=1`
  + `TRITON_DUMP_DIR` 导出更多 IR（不同版本变量名有差异，需实测确认）。

## 三、下发（dispatch）

```
kernel[grid](args...)                 # python：算 grid、按签名打包参数
 └─ launcher_*.so                     # host stub（pybind）
     └─ CANN runtime (ACL): aclrtLaunchKernel(kernel_bin, block_dim, args, tiling)
         └─ AI Core / Vector Core 执行 .npubin
```

- **首次调用**：编译（本次 `_gemm_epi_kernel` 单 kernel ~10–30 s）+ 下发；
  **之后同 key**：命中缓存，只付 launch + 执行。
- 没有 `opp` 编译、没有 CMake / `aclnn` 头、不产出 `.o` 给 AscendC 那套链接器 ——
  Triton 自己出 `.npubin`，用 ACL 直接下发，这是它与 AscendC 算子工程的本质区别。
- 观测：
  * kernel 名 = Triton kernel 名（带 hash），在 `msprof` 的 `kernel_details.csv` 里；
  * `Block Num` ≈ program 数 / tiling 块数，可用来判“核有没有喂满”；
  * host 侧下发开销看 `api_statistic.csv`，不要拿它反推 kernel 效率。

## 四、AOT / 预热（避免每次首跑都编译）

三条路，按可靠性排序：

1. **共享 cache**：把 `TRITON_CACHE_DIR` 指到镜像内的固定目录或持久卷，构建期跑一遍
   `probe`（把每种 dtype/shape 组合都触发一次编译），运行期直接命中。
2. **`kernel.warmup(...)`**：只编译不执行，适合在启动脚本里按 `(dtype, shape)` 列表预热。
3. **`triton.compile(...)` + `CompiledKernel`**：拿到可序列化的编译结果自行落盘/分发，
   适合把 kernel 二进制随包发布；注意它与 cache key 的绑定关系（源码一改即失效）。

## 五、排错对照（本项目真实踩到的）

| 现象 | 阶段 | 根因 / 修法 |
|---|---|---|
| `AttributeError: 'torch.dtype' object has no attribute 'scalar'` | ① TTIR 生成 | 把 `torch.bfloat16` 当 `tl.constexpr` 传了 ⇒ host 侧用 `torch.dtype → tl.dtype` 映射表 |
| `ub overflow, requires 2097152 bits while 1572864 bits available` | ③ BiShengIR | tile 的活跃集超 UB(192 KB) ⇒ 缩 `BLOCK_N/BLOCK_K`（本项目 bf16 用 64/64/128） |
| `[ConvertLinalgRToBinary] encounters error` | ③ | `BM=64,BN=64,BK=128` 的 block_ptr 变体编不过；换手写偏移可过 |
| 编译过但结果错（`max|Δ|≈68`） | 运行时 | `make_block_ptr(order=(1,0)) + boundary_check` 在该 build 上寻址错 ⇒ 手写偏移 + 掩码 |
| 大 numel 部分元素没被写 | 运行时 | grid-stride 循环漏写 ⇒ host 分块 + 一 program 一块 |
