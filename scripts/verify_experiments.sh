#!/usr/bin/env bash
# runs ./verify run for the experimental study, one output folder per run
# usage: scripts/verify_experiments.sh matching|tune|validation|test
#   matching    fixed validation pairs, one matching or RANSAC option changed at a time
#   tune        validation, D=10000, C=50, one index option changed at a time
#   validation  frozen settings: every representation, method and D, C on one D, fixed pairs
#   test        the same on test
# every variable below can be set from the environment, e.g. RUNS_DIR=/tmp/runs
# DRY_RUN=1 prints the commands without running them
set -euo pipefail

phase=${1:-}
if [[ $phase != matching && $phase != tune && $phase != validation && $phase != test ]]; then
    echo "usage: $0 matching|tune|validation|test" >&2
    exit 1
fi
# paths relative to the repository root
cd "$(dirname "$0")/.."

CACHE=${CACHE:-cache}
SPLIT=${SPLIT:-split.txt}
RUNS_DIR=${RUNS_DIR:-runs}
SEED=${SEED:-1}
DEVICE=${DEVICE:-auto}
P=${P:-0.99}
DRY_RUN=${DRY_RUN:-0}

# matching: base "rho tau T adaptive", then one value changed at a time
BASE_MATCHING=${BASE_MATCHING:-"0.8 3 2000 1"}
RHO_VALUES=${RHO_VALUES-"0.7 0.75 0.85 0.9"}
TAU_VALUES=${TAU_VALUES-"1 2 5 8"}
T_VALUES=${T_VALUES-"500 1000 5000"}
# the same T without the adaptive limit, every run makes all T trials
FIXED_T_VALUES=${FIXED_T_VALUES-"500 1000 2000 5000"}

# frozen after the matching phase: highest success rate
FROZEN_MATCHING=${FROZEN_MATCHING:-"0.8 5 5000 0"}

# tune: base options of each method, then the values tried one at a time
TUNE_D=${TUNE_D:-10000}
TUNE_C=${TUNE_C:-50}
LSH_BASE=${LSH_BASE:-"k=4 L=8 w=2"}
LSH_SWEEP=${LSH_SWEEP-"k=2,6 L=4,16 w=1,4"}
HYPERCUBE_BASE=${HYPERCUBE_BASE:-"k=10 w=2 probes=20 M=2000"}
HYPERCUBE_SWEEP=${HYPERCUBE_SWEEP-"k=8,12 w=1,4 probes=10,50 M=1000,5000"}
IVFFLAT_BASE=${IVFFLAT_BASE:-"kclusters=16 nprobe=4"}
IVFFLAT_SWEEP=${IVFFLAT_SWEEP-"kclusters=8,32,64 nprobe=1,2,8"}
IVFPQ_BASE=${IVFPQ_BASE:-"kclusters=16 nprobe=4 m=16 nbits=8"}
IVFPQ_SWEEP=${IVFPQ_SWEEP-"kclusters=8,32 nprobe=2,8 m=8,32 nbits=6"}

# frozen after the tune phase: highest recall_C among those faster than exact
# methods separated by ';'
BOVW_METHODS=${BOVW_METHODS:-"-exact;-lsh -k 6 -L 8 -w 2;-hypercube -k 8 -w 2 -probes 20 -M 2000;\
-ivfflat -kclusters 16 -nprobe 4;-ivfpq -kclusters 16 -nprobe 4 -m 32 -nbits 8"}
DINO_METHODS=${DINO_METHODS:-"-exact;-lsh -k 4 -L 8 -w 2;-hypercube -k 10 -w 2 -probes 50 -M 2000;\
-ivfflat -kclusters 16 -nprobe 4;-ivfpq -kclusters 8 -nprobe 4 -m 16 -nbits 8"}
# every D with C=50, the other C values on GRID_C_D only
GRID_D_VALUES=${GRID_D_VALUES-"1000 5000 10000 25000"}
GRID_C=${GRID_C:-50}
GRID_C_D=${GRID_C_D:-10000}
GRID_C_VALUES=${GRID_C_VALUES-"20 100"}

if [[ $DRY_RUN != 1 ]]; then
    if [[ ! -x ./verify ]]; then
        echo "error: ./verify not found, build it with make" >&2
        exit 1
    fi
    # verify starts python3 from PATH for LightGlue
    if ! python3 -c "import torch, lightglue" 2> /dev/null; then
        echo "error: python3 cannot import torch and lightglue, activate their environment" >&2
        exit 1
    fi
    mkdir -p "$RUNS_DIR"
fi

# run <name> <verify run options...>
# skips a run with run.tsv, so an interrupted study can be resumed
run() {
    local name=$1
    shift
    local out="$RUNS_DIR/$name"
    # the options common to every run around the given ones
    local command=(./verify run -cache "$CACHE" -split "$SPLIT" "$@" -p "$P" -seed "$SEED"
                   -device "$DEVICE" -out "$out")
    if [[ $DRY_RUN == 1 ]]; then
        printf '%q ' "${command[@]}"
        echo
        return
    fi
    # verify writes run.tsv last
    if [[ -s $out/run.tsv ]]; then
        echo "skipped $name, run.tsv exists"
        return
    fi

    echo "running $name"
    mkdir -p "$out"
    # verify.log: the command, the output of verify, the wall time
    local start=$SECONDS status=0
    {
        printf '%q ' "${command[@]}"
        echo
    } > "$out/verify.log"
    "${command[@]}" >> "$out/verify.log" 2>&1 || status=$?
    echo "wall time: $((SECONDS - start)) s" >> "$out/verify.log"
    # a failed run stops the whole phase
    if (( status != 0 )); then
        echo "error: $name failed with status $status, see $out/verify.log" >&2
        exit "$status"
    fi
}

# matching_options <rho> <tau> <T> <adaptive>, and its name part
matching_options() {
    echo "-rho $1 -tau $2 -T $3 -adaptive $4"
}
matching_name() {
    echo "rho$1_tau$2_T$3_adaptive$4"
}

# fixed <set> <rho> <tau> <T> <adaptive>
fixed() {
    local set=$1
    shift
    # shellcheck disable=SC2046
    run "${set}_fixed_$(matching_name "$@")" -set "$set" -mode fixed $(matching_options "$@")
}

# retrieval <set> <repr> <D> <C> <method options> <rho> <tau> <T> <adaptive>
# e.g. validation_dino_ivfflat_kclusters16_nprobe4_D10000_C50_rho0.8_tau3_T2000_adaptive1
retrieval() {
    local set=$1 repr=$2 d=$3 c=$4 method=$5
    shift 5
    local method_args
    read -r -a method_args <<< "$method"
    # "-ivfflat -kclusters 16 -nprobe 4" -> ivfflat_kclusters16_nprobe4
    local method_name=${method_args[0]#-} i
    for (( i = 1; i < ${#method_args[@]}; i += 2 )); do
        method_name+="_${method_args[i]#-}${method_args[i + 1]}"
    done
    # shellcheck disable=SC2046
    run "${set}_${repr}_${method_name}_D${d}_C${c}_$(matching_name "$@")" \
        -set "$set" -mode retrieval -repr "$repr" -D "$d" -C "$c" "${method_args[@]}" \
        $(matching_options "$@")
}

# one_at_a_time <method> <base "key=value ..."> <sweep "key=v1,v2 ...">
# prints the base options, then one line per changed value
one_at_a_time() {
    local method=$1 base=$2 sweep=$3 entry key value values option
    local line="-$method"
    # key=value -> -key value
    for entry in $base; do
        line+=" -${entry%%=*} ${entry#*=}"
    done
    echo "$line"
    for option in $sweep; do
        key=${option%%=*}
        # "k=2,6" -> key k, values 2 and 6
        IFS=',' read -r -a values <<< "${option#*=}"
        for value in "${values[@]}"; do
            line="-$method"
            for entry in $base; do
                if [[ ${entry%%=*} == "$key" ]]; then
                    line+=" -$key $value"
                else
                    line+=" -${entry%%=*} ${entry#*=}"
                fi
            done
            echo "$line"
        done
    done
}

read -r frozen_rho frozen_tau frozen_t frozen_adaptive <<< "$FROZEN_MATCHING"

# matching: fixed validation pairs, base then one value changed at a time
if [[ $phase == matching ]]; then
    read -r rho tau trials adaptive <<< "$BASE_MATCHING"
    fixed validation "$rho" "$tau" "$trials" "$adaptive"
    for value in $RHO_VALUES; do fixed validation "$value" "$tau" "$trials" "$adaptive"; done
    for value in $TAU_VALUES; do fixed validation "$rho" "$value" "$trials" "$adaptive"; done
    for value in $T_VALUES; do fixed validation "$rho" "$tau" "$value" "$adaptive"; done
    # T without the adaptive limit, so its effect on time and quality shows
    for value in $FIXED_T_VALUES; do fixed validation "$rho" "$tau" "$value" 0; done
# tune: exact, then every one-at-a-time setting, for both representations
elif [[ $phase == tune ]]; then
    configs=("-exact")
    while read -r line; do configs+=("$line"); done < <(
        one_at_a_time lsh "$LSH_BASE" "$LSH_SWEEP"
        one_at_a_time hypercube "$HYPERCUBE_BASE" "$HYPERCUBE_SWEEP"
        one_at_a_time ivfflat "$IVFFLAT_BASE" "$IVFFLAT_SWEEP"
        one_at_a_time ivfpq "$IVFPQ_BASE" "$IVFPQ_SWEEP")
    for repr in bovw dino; do
        for method in "${configs[@]}"; do
            retrieval validation "$repr" "$TUNE_D" "$TUNE_C" "$method" \
                "$frozen_rho" "$frozen_tau" "$frozen_t" "$frozen_adaptive"
        done
    done
# validation, test: the fixed pairs once, then the grid of frozen settings
else
    fixed "$phase" "$frozen_rho" "$frozen_tau" "$frozen_t" "$frozen_adaptive"
    for repr in bovw dino; do
        if [[ $repr == bovw ]]; then methods=$BOVW_METHODS; else methods=$DINO_METHODS; fi
        IFS=';' read -r -a grid_methods <<< "$methods"
        for method in "${grid_methods[@]}"; do
            for d in $GRID_D_VALUES; do
                retrieval "$phase" "$repr" "$d" "$GRID_C" "$method" \
                    "$frozen_rho" "$frozen_tau" "$frozen_t" "$frozen_adaptive"
            done
            # the other C values on one D only
            for c in $GRID_C_VALUES; do
                retrieval "$phase" "$repr" "$GRID_C_D" "$c" "$method" \
                    "$frozen_rho" "$frozen_tau" "$frozen_t" "$frozen_adaptive"
            done
        done
    done
fi
