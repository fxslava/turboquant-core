set -eo pipefail
cd "$(dirname "$0")"
docker run --rm --name e8-golden-slot01-cpu --network none --label e8.owner=codex_e8_golden_20261214 --mount type=bind,source=/mnt/c/Ascend/turboquant-core,target=/workspace,readonly --entrypoint bash sha256:4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc -ec '
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OPENBLAS_NUM_THREADS=1
python3 -B /workspace/tests/cpu/check_semantic_goldens.py
' > cpu.log 2>&1
tail -6 cpu.log
