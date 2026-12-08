#!/bin/bash
# 在 910C（a3）上用临时容器跑 SwiGLU-FFN 的 Triton kernel。
# 不碰节点上他人的常驻容器；--rm 跑完即删。
# 用法: bash scripts/run_on_910c.sh probe|test|bench [die]
set -u
MODE="${1:-probe}"; DIE="${2:-1}"
IMG=quay.io/ascend/vllm-ascend:v0.26.0rc2-a3-openeuler
PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

case "$MODE" in
  probe) CMD='python3 -c "import torch,torch_npu,triton;print(\"torch\",torch.__version__,\"torch_npu\",torch_npu.__version__,\"triton\",triton.__version__,\"ndev\",torch.npu.device_count())"' ;;
  test)  CMD='cd /w && PYTHONPATH=/w/src python3 -u tests/test_pack_seq_input.py' ;;
  bench) CMD='cd /w && PYTHONPATH=/w/src python3 -u bench/bench_pack_seq_input.py' ;;
  cache) CMD='ls -R /w/.triton_cache 2>/dev/null | head -60' ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac

docker run --rm --privileged --ipc=host --net=host \
  -v /dev:/dev \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v "$PROJ":/w -w /w \
  -e LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver \
  -e ASCEND_RT_VISIBLE_DEVICES="$DIE" \
  -e TRITON_CACHE_DIR=/w/.triton_cache \
  "$IMG" bash -lc "$CMD"
