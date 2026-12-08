# pack_seq_input —— 历史段输入的单 kernel 融合（Triton / Ascend 910C）

## 一、目的

序列类模型中，单条样本的每个位置通常由**多路特征**在特征维上拼接而成（连续特征、ID 类特征的低维向量……），
再叠加位置编码、按该位置是否有效进行清零，并同时输出供 attention 使用的掩码
（按每样本有效长度裁剪，长度随样本变化，即 varlen）：

```
out[b, s, c] = ( parts[slot, b, s, d] + pos[s, c] ) * valid[b, s]      slot 为特征路序号，d 为路内偏移
mask[b, s]   = valid[b, s] and idx[b, s] < len[b]                      len 为每样本有效长度（varlen）
```

该流程不含计算，全部为数据搬运，而框架层需 4 个算子
（`cat/permute` → `+pos` → `*valid` → 掩码），对一张 `[B,S,D]` 的大张量反复读写；
且 varlen 使形状与运行期数据相关，通用算子需拆分为多次调用，**缺少现成的融合实现**。

本算子在单条 kernel 内完成"多路源读取 + 位置编码 + 有效位清零 + 掩码产出"，
将数据访问趟数由 5 趟降至 2 趟（读源、写目标）。

为什么这类算子适合用 Triton：

* **不含 GEMM**，不依赖矩阵单元的效率，瓶颈是纯 HBM 流量，**减少趟数即直接收益**；
* 结构依赖运行期数据（每样本有效长度），厂商侧无对应融合算子；
* 需对分路布局一次性寻址，以 kernel 描述比在框架层拼装更直接。

## 二、性能收益

> 环境：910C / Ascend910_9362 / die1，B=512、S=192、D=896、bf16，10 次中位

单张量 168 MiB。两种数据布局；`BR` 为每个 program 处理的行数：

| 布局 | 实现 | device | host 下发 | 有效带宽 | 相对 torch |
|---|---|---:|---:|---:|---:|
| `slots`：`parts[14,B,S,64]`（14 条源流） | torch 4 op | 1280.1 µs | 98.2 µs | 688 GB/s | 1.00× |
| | Triton BR=4 | 1895.0 µs | 76.2 µs | 186 GB/s | 0.68× |
| | Triton BR=8 | 1108.9 µs | 76.9 µs | 318 GB/s | 1.15× |
| | **Triton BR=16** | **1048.5 µs** | 72.1 µs | 336 GB/s | **1.22×** |
| `flat`：`parts[B,S,14,64]`（生产端写成交错布局） | torch 4 op | 1005.5 µs | 82.9 µs | 876 GB/s | 1.00× |
| | Triton BR=4 | 676.8 µs | 72.1 µs | 521 GB/s | 1.49× |
| | Triton BR=8 | 502.7 µs | 70.9 µs | 701 GB/s | 2.00× |
| | **Triton BR=16** | **448.3 µs** | 70.8 µs | 786 GB/s | **2.24×** |

说明：

* **Triton 的有效带宽更低，但总时间更短**：torch 为 5 趟（`cat` 写、`add` 读写、`mul` 读写），
  Triton 为 2 趟（读源 + 写目标）。`2.24×` 来源于趟数减少，而非单趟带宽更高。
* **布局影响显著**：`slots` 布局下每个 program 需从 14 条相距 `B*S*64` 的流各取 64 个元素，DMA 仅能达到
  336 GB/s，收益降至 1.22×；`flat` 布局整行 896 维连续，786 GB/s，收益 2.24×。
  因此生产端若可直接写成交错布局（embedding 输出按 `[B,S,slot]` 落位），收益可提升至 2.24×。
* 按 B=512 → B=7168 线性外推（**推算，非实测**）：torch ≈ 14.1 ms、Triton ≈ 6.3 ms，
  **约省 7.8 ms/步**；host 侧两者均为 70–100 µs，不构成瓶颈。
* 正确性：6/6 用例 PASS，bf16 相对误差 `rel ≈ 2.0e-03`（容差 2e-2），掩码逐元素一致。

## 三、Triton 代码说明

源码：`src/pack_seq_input.py`。两个 kernel 对应两种源布局，host 侧 `pack_seq_input()` 负责选路。

| kernel | 源布局 | 适用 |
|---|---|---|
| `_pack_flat` | `parts[B,S,slot,NS]`（交错，整行连续） | 生产端可直接写交错布局时优先使用，实测 786 GB/s |
| `_pack_slots` | `parts[NSLOT,B,S,NS]`（多路独立） | 仅能获得多路独立张量时使用，336 GB/s |

### 1) `_pack_flat`

```python
rows = tl.program_id(0) * BR + tl.arange(0, BR)     # 一个 program 管 BR 行
rm   = rows < NROWS                                  # 尾块掩码（B*S 不一定整除 BR）
dims = tl.arange(0, D)                               # 整行 D 维（编译期常量）
off  = rows[:, None] * D + dims[None, :]             # 仿射索引：行步长 D、列步长 1
```

`off` 为**仿射**形式（两个方向均为常量步长），后端可直接生成连续 DMA，这是该 kernel 达到
786 GB/s 的前提。整行一次读取后，其余语义由以下语句完成：

```python
v  = tl.load(parts_ptr + off, mask=m2, other=0.0).to(tl.float32)          # 多路特征（已交错）
p  = tl.load(pos_ptr + (rows % S)[:, None] * D + dims[None, :], ...)      # 位置编码：按 s 循环
ok = tl.load(valid_ptr + rows, mask=rm, other=0).to(tl.float32)           # 每行一个有效位
tl.store(out_ptr + off, ((v + p) * ok[:, None]).to(out_ptr.dtype.element_ty), mask=m2)
```

* `pos` 用 `rows % S` 将全局行号映射回位置维，避免 host 侧再生成一张 `[B,S,D]` 的编码表；
* `ok[:, None]` 将 `[BR]` 广播到 `[BR, D]`，一次乘法完成"无效位清零"，不引入额外 pass；
* 掩码在同一 kernel 末尾写出，每行 1 字节，不增加额外带宽：

```python
past = tl.load(past_ptr + rows // S, mask=rm, other=0)     # 每样本有效长度（varlen）
idxv = tl.load(idx_ptr + rows, mask=rm, other=0)
tl.store(mask_ptr + rows, (idxv < past) & (ok > 0), mask=rm)
```

### 2) `_pack_slots`

当源为多路独立张量时，单个 program 的访存模式变为"每行从 `NSLOT` 个相距 `ROWSTRIDE` 的段各取 `NS` 个元素"：

```python
for slot in tl.static_range(NSLOT):                      # 编译期展开，不能动态取指针
    src = slot * ROWSTRIDE + rows[:, None] * NS + d[None, :]
    v   = tl.load(parts_ptr + src, mask=rm[:, None], other=0.0).to(tl.float32)
    p   = tl.load(pos_ptr + prow + slot * NS + d[None, :], ...)
    tl.store(out_ptr + rows[:, None] * D + slot * NS + d[None, :], ((v + p) * ok[:, None]).to(...), mask=rm[:, None])
```

* 需使用 `tl.static_range`：Triton 不支持在 kernel 内对指针数组做动态索引，`slot` 必须为编译期常量；
* 每段 DMA 长度为 `BR × NS`（`BR=16`、`NS=64` 时为 1 KB），段过小会使带宽降至 1/2 以下，
  这是该路径仅 336 GB/s 的直接原因；
* 输出侧仍按 `rows*D + slot*NS` 写入，与 `_pack_flat` 的目标布局完全一致，两者可互换而不需修改调用方。

### 3) 参数

| 参数 | 性质 | 说明 |
|---|---|---|
| `NS`、`NSLOT`、`D` | `tl.constexpr` | 参与编译特化；`D = NSLOT * NS` 由 host 算出，kernel 内不再除 |
| `BR` | `tl.constexpr` | 每 program 行数，实测 `4 → 16` 约 1.5–1.8×（段长增大），继续增大则 UB 占用与 program 数量不再经济 |
| `nrows`、`S`、`ROWSTRIDE` | 运行期标量 | 不触发重新编译，同一二进制可服务不同 batch |
| `layout` | host 侧分支 | `"flat"` / `"slots"` 决定走哪个 kernel |

UB 预算按 `BR × D × 4B`（fp32 中间量）估算：`BR=16, D=896` 约 57 KB，远低于 192 KB 上限，
因此该算子不受 tile 限制，仅受 DMA 效率与访存趟数约束。

### 4) host 侧封装

```python
grid = (triton.cdiv(B * S, br),)          # 每个 program 处理 br 行
out  = torch.empty(B, S, D, ...) if out is None else out   # 可由外部预分配，避免每步分配开销
mask = torch.empty(B, S, dtype=torch.bool, ...)
_kernel[grid](parts, pos, valid, idx, past_sum, out, mask, nrows, S, ROWSTRIDE, NS=NS, ...)
```

* `out` 支持外部传入：循环内复用同一块显存，避免每步的分配与回收开销（该部分未单独量化，未计入第二节的 1.22×/2.24×）；
* `mask` 用 `torch.bool`（1 字节/行），不额外做 bool→int8 转换；
* 参考实现 `pack_seq_input_ref()` 具备相同的数值语义，仅用于结果比对，不用于生产路径。

### 5) 扩展

* 增减特征路数：修改 `NSLOT`（`slots` 布局修改 `parts` 第一维），`D` 随之变化，kernel 无需修改；
* dtype 切换：`bf16/fp16/fp32` 由 `out.dtype` 与源张量 dtype 决定，kernel 内部统一按 fp32 计算；
* 变长历史：`idx`/`past_sum` 已是运行期张量，同一份二进制可服务不同 `len[b]`，无需按 batch 重新编译。

## 四、编译与执行

该路径与 AscendC 算子工程（opp / CMake / aclnn）无关，由 Triton 直接产出 NPU 二进制并通过 ACL 下发。

### 1) 编译

```
kernel.py ──AST──► TTIR ──布局/切分──► TTAdapter ──昇腾后端──► BiShengIR(hivm) ──► .npubin ──► launcher .so
(@triton.jit)      .ttir              .ttadapter              hivm.hir.*            ELF(Ascend)   pybind+ACL
```

实测产物（本 kernel）：

| 段 | 文件 | 说明 |
|---|---|---|
| ① | `<kernel>.ttir` | `module attributes {hacc.target = #hacc.target<"Ascend910_9362">}` |
| ② | `<kernel>.ttadapter` | tiling、UB 分配、blockify 决策 |
| ③ | （无文件，仅报错可见） | `hivm.func_core_type = #hivm.func_core_type<AIV>`：本 kernel 只上 **向量核**，无 cube |
| ④ | **`<kernel>.npubin`** | `ELF 64-bit LSB executable, unknown arch 0x1029` —— 真正下发到 NPU 的机器码 |
| ⑤ | `launcher_cxx11abi1.cpython-*.so` | pybind host stub：算 grid、打包参数、调 CANN runtime |

* cache key = **源码 + constexpr（`NS`/`D`/`BR`）+ dtype + arch**，落 `$TRITON_CACHE_DIR/<hash>/`
  （本项目固定 `TRITON_CACHE_DIR=<工程>/.triton_cache` 以便留档；容器 `--rm` 默认会将其删除）。
* 修改任一 `BR` 会生成新的 hash，因此一次 bench 出现多个目录属正常现象；`TRITON_ALWAYS_COMPILE=1` 可强制重新编译。
* 首次编译约 10–30 s，后续命中缓存仅支付 launch 开销。

### 2) 执行

```
pack_seq_input(...) → kernel[(grid,)](...)   # grid = cdiv(B*S, BR)
  └─ launcher_*.so                          # host stub
      └─ CANN runtime: aclrtLaunchKernel(kernel_bin, block_dim, args, tiling)
          └─ AI Vector Core 执行 .npubin
```

* `block_dim` = program 数（`cdiv(B*S, BR)`，B=512/BR=16 时 6144）；每个 program 处理 `BR` 行 × 896 维，
  内部对 14 个槽 **静态展开**（`tl.static_range(14)`），每槽一次连续 DMA。
* 观测：`msprof` 的 `kernel_details.csv` 里 kernel 名带 hash，`Block Num` 即 program 数；
  host 侧下发开销参见 `api_statistic.csv`。

### 3) 运行

```bash
# 节点侧（910C）：临时容器 + 单 die，不影响常驻容器
bash scripts/run_on_910c.sh test  1     # 正确性 6 例
bash scripts/run_on_910c.sh bench 1     # 计时（B=512，内存受限节点的安全值）
bash scripts/run_on_910c.sh probe 1     # 版本/设备
```
