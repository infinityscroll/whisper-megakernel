#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
metrics=dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_eligible.avg.per_cycle_active
for reason in barrier membar long_scoreboard short_scoreboard; do
    metrics+=,smsp__warp_issue_stalled_${reason}_per_warp_active.pct
done
for op in ld st; do metrics+=,l1tex__t_sectors_pipe_lsu_mem_local_op_${op}.sum; done
timeout -k 15 240 ncu --clock-control none --profile-from-start off --launch-count 1 --kernel-name-base demangled \
    --kernel-name 'regex:wmk_decoder_range' --metrics "$metrics" --export "$WMK_RUN/step" \
    "$PYTHON" -m bench.device_profile --run "$WMK_RUN"
ncu --import "$WMK_RUN/step.ncu-rep" --page raw --csv --print-units base > "$WMK_RUN/counters.csv"
