# -*- coding: utf-8 -*-
"""fbgemm 是否可用来做 dense GEMM：探测安装情况 + 入口 + 与 torch.matmul 的关系。"""
import importlib
import subprocess
import torch
import torch_npu

print("torch", torch.__version__, "| torch_npu", torch_npu.__version__, flush=True)

out = subprocess.run("pip list 2>/dev/null | grep -i -E 'fbgemm|torchrec'", shell=True,
                     capture_output=True, text=True).stdout.strip()
print("pip list(fbgemm/torchrec):", out if out else "<empty —— 未安装>", flush=True)

for mod in ("fbgemm_gpu", "fbgemm_gpu.experimental", "torchrec"):
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "?")
        names = [n for n in dir(m) if any(k in n.lower() for k in ("gemm", "mm", "matmul"))][:12]
        print(f"{mod}: OK version={ver} gemm-like={names}", flush=True)
    except Exception as e:
        print(f"{mod}: {type(e).__name__}: {str(e)[:120]}", flush=True)

# torch.matmul 在 NPU 上落到哪个 aclnn 算子
try:
    x = torch.randn(8192, 256, device="npu", dtype=torch.bfloat16)
    w = torch.randn(1024, 256, device="npu", dtype=torch.bfloat16)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.NPU]) as prof:
        y = x @ w.T
        torch.npu.synchronize()
    evts = [e.key for e in prof.key_averages() if e.key]
    print("torch.matmul 触发的算子:", [k for k in evts if any(s in k.lower() for s in ("matmul", "mm", "gemm", "aclnn"))][:6], flush=True)
except Exception as e:
    print("profiler 探测失败:", type(e).__name__, str(e)[:160], flush=True)
