#!/bin/bash
# Inside the same CANN image, reuse the two serving runner link configurations.
set -eu
for variant in base final; do
    cd "/workspace/build/$variant/cmake/device"
    config=CMakeFiles/test_e8_serving_sim.dir
    flags=$(sed -n 's/^CXX_.* = //p' "$config/flags.make")
    extra=
    if [ "$variant" = final ]; then extra=-DCHECK_STATS; fi
    c++ $flags $extra -c /workspace/turboquant-core/reports/e8_stats_20261215/raw.cpp -o raw.o
    sed -E 's@CMakeFiles/[^ ]*test_e8_serving.cpp.o@raw.o@; s@bin/test_e8_serving_sim@bin/raw@' "$config/link.txt" | bash
done
