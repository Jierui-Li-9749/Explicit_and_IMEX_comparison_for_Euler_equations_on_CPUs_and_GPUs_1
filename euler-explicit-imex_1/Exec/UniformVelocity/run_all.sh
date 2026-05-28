#!/bin/bash
set -e

EXE="./main1d.gnu.MPI.ex"
OUT_BASE="output_1d"
TIMING_CSV="${OUT_BASE}/timings.csv"

if [ ! -x "$EXE" ]; then
    echo "ERROR: $EXE not found"
    exit 1
fi

mkdir -p "$OUT_BASE"
echo "test,scheme,n_cells,steps,wall_time_s,cpu_time_per_cell_update_us" > "$TIMING_CSV"

run_one () {
    local INPUTS="$1"
    local SCHEME="$2"
    local OUTDIR="$3"
    local TEST_LABEL="$4"
    echo ""
    echo "=========================================="
    echo "  Running: $INPUTS  ($SCHEME)"
    echo "  Output : $OUTDIR"
    echo "=========================================="
    rm -rf "$OUTDIR"
    mkdir -p "$OUTDIR"

    local LOG="${OUTDIR}/run.log"

    local T0 T1 WALL
    T0=$(python3 -c "import time; print(time.time())")
    "$EXE" "$INPUTS" \
        adv.scheme="$SCHEME" \
        amr.plot_file="${OUTDIR}/plt" \
        amr.plot_int=100000 \
        amr.check_int=-1 \
        | tee "$LOG"
    T1=$(python3 -c "import time; print(time.time())")
    WALL=$(python3 -c "print($T1 - $T0)")

    local N_CELLS
    N_CELLS=$(grep -E "^[[:space:]]*amr\.n_cell" "$INPUTS" | head -1 \
              | sed -E 's/.*=[[:space:]]*([0-9]+).*/\1/')

    local STEPS
    STEPS=$(ls -d "${OUTDIR}"/plt* 2>/dev/null \
            | sed -E 's/.*plt0*([0-9]+).*/\1/' \
            | sort -n | tail -1)
    if [ -z "$STEPS" ]; then STEPS=0; fi

    local US_PER_UPDATE
    if [ -n "$N_CELLS" ] && [ "$STEPS" -gt 0 ]; then
        US_PER_UPDATE=$(python3 -c "print(${WALL} * 1e6 / ${N_CELLS} / ${STEPS})")
    else
        US_PER_UPDATE="NA"
    fi

    echo "  wall_time = ${WALL} s, n_cells = ${N_CELLS}, steps = ${STEPS}, us/update = ${US_PER_UPDATE}"
    echo "${TEST_LABEL},${SCHEME},${N_CELLS},${STEPS},${WALL},${US_PER_UPDATE}" >> "$TIMING_CSV"
}

# ---------------------------------------------------------------
#  Warm-up runs (results discarded). These prime the CPU cache,
#  branch predictor, and allocator so the first *real* timed test
#  is not penalised by cold-start overhead.
# ---------------------------------------------------------------
echo ""
echo "=========================================="
echo "  Warm-up (discarded, not written to CSV)"
echo "=========================================="
for warm_scheme in godunov si_imex_dk; do
    "$EXE" "inputs_1d/sod" \
        adv.scheme="$warm_scheme" \
        amr.plot_file="${OUT_BASE}/_warmup/plt" \
        amr.plot_int=100000 \
        amr.check_int=-1 \
        > /dev/null 2>&1 || true
done
rm -rf "${OUT_BASE}/_warmup"

for test in sod lax toro3 toro4; do
    run_one "inputs_1d/${test}" "godunov"     "${OUT_BASE}/riemann/${test}_godunov1"    "${test}"
    run_one "inputs_1d/${test}" "si_imex_dk"  "${OUT_BASE}/riemann/${test}_imex_dk1"    "${test}"
    run_one "inputs_1d/${test}" "si_imex_mk"  "${OUT_BASE}/riemann/${test}_imex_mk1"    "${test}"
done

for N in 100 200 400; do
    run_one "inputs_1d/smooth_sin4_${N}" "godunov"    "${OUT_BASE}/convergence/smooth_sin4_${N}_godunov1"    "smooth_sin4_N${N}"
    run_one "inputs_1d/smooth_sin4_${N}" "si_imex_dk" "${OUT_BASE}/convergence/smooth_sin4_${N}_imex_dk1"    "smooth_sin4_N${N}"
    run_one "inputs_1d/smooth_sin4_${N}" "si_imex_mk" "${OUT_BASE}/convergence/smooth_sin4_${N}_imex_mk1"    "smooth_sin4_N${N}"
done

for eps_label in 0.01 0.0001; do
    INPUTS="inputs_1d/shock_tube_${eps_label}"
    run_one "$INPUTS" "godunov"    "${OUT_BASE}/shock_tube/eps_${eps_label}_godunov1"    "shock_tube_eps${eps_label}"
    run_one "$INPUTS" "si_imex_dk" "${OUT_BASE}/shock_tube/eps_${eps_label}_imex_dk1"    "shock_tube_eps${eps_label}"
    run_one "$INPUTS" "si_imex_mk" "${OUT_BASE}/shock_tube/eps_${eps_label}_imex_mk1"    "shock_tube_eps${eps_label}"
done

for p_label in p1 p1e3 p1e5; do
    INPUTS="inputs_1d/contact_${p_label}"
    run_one "$INPUTS" "godunov"    "${OUT_BASE}/contact/contact_${p_label}_godunov1"    "contact_${p_label}"
    run_one "$INPUTS" "si_imex_dk" "${OUT_BASE}/contact/contact_${p_label}_imex_dk1"    "contact_${p_label}"
    run_one "$INPUTS" "si_imex_mk" "${OUT_BASE}/contact/contact_${p_label}_imex_mk1"    "contact_${p_label}"
done

for stage in early late; do
    INPUTS="inputs_1d/colliding_pulses_${stage}"
    run_one "$INPUTS" "godunov"    "${OUT_BASE}/colliding_pulses/${stage}_godunov1"    "colliding_pulses_${stage}"
    run_one "$INPUTS" "si_imex_dk" "${OUT_BASE}/colliding_pulses/${stage}_imex_dk1"    "colliding_pulses_${stage}"
    run_one "$INPUTS" "si_imex_mk" "${OUT_BASE}/colliding_pulses/${stage}_imex_mk1"    "colliding_pulses_${stage}"
done

echo ""
echo "All tests done"
echo "Timing summary: $TIMING_CSV"
column -s, -t "$TIMING_CSV"