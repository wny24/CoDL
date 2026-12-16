#!/usr/bin/env bash
# Run at the project root. Training never writes to the locked evaluation tree.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
unset DISPLAY WAYLAND_DISPLAY CROSS_EEF_SIM_NO_RENDER XHAND_TASK XHAND_WIDTH
F=scripts/xhand
T=.venv-act/bin/python
P=.venv-crosseef/bin/python
R=outputs/rebuild
require_new() {
    if [[ -e "$1" ]]; then
        printf 'Already exists, preserving %s\n' "$1" >&2
        exit 1
    fi
}
convert_all() {
    local task
    for task in Handover LiftTray CanSortDual LaptopCleanup; do
        if [[ ! -d datasets/data-xhand/$task ]]; then
            printf 'Missing raw task %s\n' "$task" >&2
            exit 1
        fi
        require_new "datasets/act-${task,,}"
    done
    require_new datasets/act-laptopcleanup-320
    for task in Handover LiftTray CanSortDual LaptopCleanup; do
        export XHAND_TASK="$task"
        "$P" "$F/sim.py" --workers 4
        "$T" "$F/convert.py" --clean
    done
    export XHAND_TASK=LaptopCleanup
    XHAND_WIDTH=320 "$P" "$F/sim.py" --workers 3
    XHAND_WIDTH=320 "$T" "$F/convert.py" --splits train --clean
}
train_all() {
    require_new "$R"
    export XHAND_TASK=Handover
    "$T" "$F/train.py" --steps 500 --out "$R/Handover"
    "$T" "$F/train.py" --steps 10000 --resume "$R/Handover/step_500" --out "$R/Handover"
    for task in LiftTray CanSortDual LaptopCleanup; do
        XHAND_TASK=$task "$T" "$F/train.py" --steps 10000 --out "$R/$task"
    done
    export XHAND_TASK=CanSortDual
    "$T" "$F/train.py" --steps 10000 --lr 3e-5 --out "$R/low"
    "$T" "$F/train.py" --steps 2500 --schedule 2500 --warm "$R/low/step_10000" \
        --deterministic-act --stride 50 --lr 3e-5 --out "$R/aligned"
    "$T" "$F/train.py" --steps 1200 --schedule 1200 --warm "$R/aligned/step_2500" \
        --deterministic-act --stride 50 --hold --tail 16 --terminal-anchor 30 \
        --lr 1e-5 --out "$R/anchor16"
    XHAND_TASK=LaptopCleanup XHAND_WIDTH=320 "$T" "$F/train.py" --steps 2000 --schedule 2000 \
        --warm "$R/LaptopCleanup/step_10000" --lr 3e-5 --compact-path --out "$R/wide"
}
report_all() {
    "$T" "$F/p3_results.py"
    "$T" "$F/p3_report.py"
}
case "${1:-help}" in
    data) convert_all ;;
    train) train_all ;;
    rebuild) convert_all; train_all ;;
    verify) "$T" "$F/p3.py" verify ;;
    evaluate) "$T" "$F/p3.py" run; report_all ;;
    report) report_all ;;
    combined) "$T" "$F/p3_combined.py" ;;
    *) echo 'Usage: bash scripts/xhand/pipeline.sh {data|train|rebuild|verify|evaluate|report|combined}'; exit 2 ;;
esac
