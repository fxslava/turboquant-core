set -eo pipefail
cd "$(dirname "$0")"
G=/home/dmin/work/e8_golden_20261214
repo=/mnt/c/Ascend/turboquant-core
mkdir -p "$G"/slot-{01,06,07}/runs slot-{01,06,07}
image=sha256:4f78ac408902e0f63baf2294da86bfde62211788492cffb8f54026d9238214bc
docker run --rm --name e8-golden-slot01-build --network none --label e8.owner=codex_e8_golden_20261214 --user "$(id -u):$(id -g)" -e HOME=/tmp --mount "type=bind,source=$repo,target=/workspace,readonly" --mount "type=bind,source=$G/slot-01,target=/job" --entrypoint bash "$image" -ec '
source /usr/local/Ascend/cann-9.2.1/set_env.sh
cmake -S /workspace -B /job/build -DTQ_BUILD_KERNELS=ON -DTQ_BUILD_E8_KERNELS=OFF -DRUN_MODE=sim -DTQ_REGISTER_DEVICE_TESTS=ON -DTQ_GOLDEN_DUMP_ROOT=/workspace/golden/dumps -DSOC_VERSION=Ascend950PR_9599
cmake --build /job/build -j4 --target test_golden_prefill_strip_sim test_golden_prefill_nz_sim test_golden_scatter_sim
' 2>&1 | tee slot-01/build.log
