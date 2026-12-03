#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: check_e8_serving_short.sh RUNNER AIC_COUNT [ARTIFACT_ROOT] [OPTIONS]

Select the matching actual 28-AIC/56-AIV or 32-AIC/64-AIV model profile first.
For CAModel, the caller must hold the admitted exclusive simulation phase.
Each run gets a new directory under ARTIFACT_ROOT (default: e8-serving-short).

Default: one measured batch-one, context-two, split-two eager case.
  --smoke       The default single case.
  --matrix      Batch one plus batch four for the selected actual core count.
                Batch four uses context two/split one on 28 cores and the
                passing context one/split two reference on 32 cores.
  --edge        Zero context, then one-token invalid-page eager checks.
  --graph       Explicit one-token graph replay probe. The local CANN 9.2.1
                baseline currently fails SDK model execution before replay.
  --timeout N   Per-case watchdog in seconds, 1..900 (default: 900).

Modes are mutually exclusive. No graph runs occur without --graph.
All selected cases use at most one tile per sequence; the hard cap is four.
The script stops at the first failure and retains its exit code and console.
HELP
}

fail_usage() {
    echo "$1" >&2
    usage >&2
    exit 2
}

if (( $# == 1 )) && [[ $1 == --help || $1 == -h ]]; then
    usage
    exit 0
fi
(( $# >= 2 )) || fail_usage 'RUNNER and AIC_COUNT are required'
runner=$(realpath "$1")
cores=$2
shift 2
[[ -x $runner ]] || fail_usage 'RUNNER must be executable'
[[ $cores == 28 || $cores == 32 ]] || fail_usage 'AIC_COUNT must be 28 or 32'
artifact_root=e8-serving-short
artifact_set=false
mode=smoke
mode_set=false
watchdog_seconds=900
tile_rows=64
max_tiles=4
kv_heads=4

while (( $# )); do
    case $1 in
        --smoke|--matrix|--edge|--graph)
            [[ $mode_set == false ]] || fail_usage 'Select exactly one mode'
            mode=${1#--}
            mode_set=true
            shift
            ;;
        --timeout)
            (( $# >= 2 )) || fail_usage '--timeout requires seconds'
            watchdog_seconds=$2
            shift 2
            ;;
        --*) fail_usage "Unknown option: $1" ;;
        *)
            [[ $artifact_set == false ]] || fail_usage 'Only one ARTIFACT_ROOT is accepted'
            artifact_root=$1
            artifact_set=true
            shift
            ;;
    esac
done

[[ $watchdog_seconds =~ ^[1-9][0-9]*$ && ${#watchdog_seconds} -le 3 ]] ||
    fail_usage '--timeout must be an integer in 1..900'
(( watchdog_seconds <= 900 )) || fail_usage '--timeout exceeds 900 seconds'
mkdir -p "$artifact_root"
artifact_root=$(realpath "$artifact_root")
artifacts=$(mktemp -d "$artifact_root/$mode-aic$cores.XXXXXX")
sha256sum "$runner" > "$artifacts/runner.sha256"
printf 'Artifacts: %s\n' "$artifacts"

run_case() {
    local name=$1
    shift
    local batch=$1 context=$2 splits=$3
    local tiles=$(( (context + tile_rows - 1) / tile_rows ))
    local split_capacity=$(( cores / (batch * kv_heads) ))
    (( split_capacity > 0 )) || split_capacity=1
    (( context >= 0 && tiles <= max_tiles && splits >= 1 && splits <= split_capacity )) || {
        echo 'Case exceeds the tile or hardware split bound' >&2
        return 2
    }
    mkdir -p "$artifacts/$name"
    (
        cd "$artifacts/$name"
        printf '%q ' timeout --signal=TERM --kill-after=5s "${watchdog_seconds}s" "$runner" "$@" > command.txt
        printf '\n' >> command.txt
        status=0
        timeout --signal=TERM --kill-after=5s "${watchdog_seconds}s" "$runner" "$@" > stdout.log 2>&1 || status=$?
        printf '%s\n' "$status" > exit_code.txt
        tail -n 8 stdout.log
        exit "$status"
    )
}

case $mode in
    smoke) run_case batch1-attention 1 2 2 "$cores" ;;
    matrix)
        run_case batch1-attention 1 2 2 "$cores"
        if [[ $cores == 28 ]]; then
            run_case batch4-attention 4 2 1 "$cores"
        else
            run_case batch4-reference 4 1 2 "$cores"
        fi
        ;;
    edge)
        run_case zero-context 1 0 2 "$cores"
        run_case invalid-pages 1 1 2 "$cores" invalid
        ;;
    graph) run_case replay-freshness 1 1 2 "$cores" graph ;;
esac
