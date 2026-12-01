#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
image=quay.io/ascend/vllm-ascend:v0.30.0-a5
build_root=${TQ_BUILD_ROOT:-"$HOME/.cache/turboquant/cann921"}
mkdir -p -- "$build_root"
build_root=$(cd -- "$build_root" && pwd)
model_cores=
if [[ ${1:-} == --model-cores ]]; then
    if (( $# < 3 )) || [[ ! $2 =~ ^[0-9]+$ ]]; then
        echo 'Usage: bash scripts/wsl_docker.sh [--model-cores 1..32] COMMAND [ARG...]' >&2
        exit 2
    fi
    model_cores=$((10#$2))
    if (( model_cores < 1 || model_cores > 32 )); then
        echo 'Model cores must be in [1,32]' >&2
        exit 2
    fi
    shift 2
fi
if (( $# == 0 )); then
    echo 'Usage: bash scripts/wsl_docker.sh [--model-cores 1..32] COMMAND [ARG...]' >&2
    exit 2
fi
docker_base=(docker run --pull never --rm --network none
    --user "$(id -u):$(id -g)"
    --env TORCH_DEVICE_BACKEND_AUTOLOAD=0
    --mount "type=bind,src=$root,dst=/workspace/turboquant-core,readonly"
    --mount "type=bind,src=$build_root,dst=/workspace/build"
    --workdir /workspace/build)
model_mount=()
if [[ -n $model_cores ]]; then
    "${docker_base[@]}" --entrypoint python3 "$image" /workspace/turboquant-core/scripts/camodel_config.py "$model_cores"
    model_mount=(--env "TQ_CAMODEL_AIC_CORES=$model_cores"
        --mount "type=bind,src=$build_root/camodel-config-$model_cores/config_stars.json,dst=/usr/local/Ascend/cann-9.2.1/x86_64-linux/simulator/dav_3510/lib/config_stars.json,readonly")
fi
exec "${docker_base[@]}" "${model_mount[@]}" --entrypoint bash "$image" \
    /workspace/turboquant-core/scripts/container_entrypoint.sh "$@"
