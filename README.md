# euler-explicit-imex

A 1D finite-volume solver for the all-Mach compressible Euler equations, built on AMReX. It implements three first-order schemes: an explicit Godunov method with the HLLC Riemann solver, and a pressure-based semi-implicit IMEX method in two kinetic-energy closures (DK and MK). The IMEX pressure system is solved matrix-free with GMRES inside a two-iteration Picard loop. This is the code accompanying Report 1.

## Requirements

- A C++17 compiler (GNU `g++` / `gcc`).
- GNU Make.
- An MPI implementation (Open MPI or MPICH); the default build sets `USE_MPI = TRUE`.
- Python 3 with `numpy`, `pandas`, and `matplotlib` for the plotting scripts and for the timing measured by `run_all.sh`.
- AMReX, included under `external/amrex`. The results in Report 1 were produced with AMReX commit `<COMMIT>`.

## Directory layout

```text
Source/                     solver code (Euler EOS, Riemann solvers, IMEX advance)
Exec/UniformVelocity/       build directory, input files, and plotting scripts
  inputs_1d/                1D test cases
  plot/                     plotting scripts and generated figures
external/amrex/             AMReX dependency
```

The core solver headers are `EulerEquations.H` (flux rescaling and equation of state), `RiemannSolver.H` (HLLC), and `IMEXSolverMF.H` (pressure-based IMEX advance with matrix-free GMRES). `AmrLevelAdv.cpp` drives a single time step and dispatches to the explicit or IMEX path.

## Building

The build is driven from the execution directory:

```bash
cd Exec/UniformVelocity
make -j4
```

This produces the executable `main1d.gnu.MPI.ex`. The build configuration lives in `GNUmakefile` (`DIM = 1`, `COMP = gnu`, `USE_MPI = TRUE`, double precision). If AMReX is located elsewhere, override its path:

```bash
make -j4 AMREX_HOME=/path/to/amrex
```

To clean:

```bash
make realclean
```

## Running a single case

The executable takes an input file followed by optional command-line overrides. The scheme is selected with `adv.scheme`, which accepts `godunov`, `si_imex_dk`, or `si_imex_mk`:

```bash
./main1d.gnu.MPI.ex inputs_1d/sod adv.scheme=si_imex_dk
```

Plotfiles are written according to the `amr.plot_file` and `amr.plot_int` settings in the input file; these can also be overridden on the command line, for example:

```bash
./main1d.gnu.MPI.ex inputs_1d/sod adv.scheme=godunov amr.plot_file=output_1d/sod_godunov/plt
```

## Available 1D cases

The files in `inputs_1d/` correspond to the tests in Chapter 5 of the report:

- `sod`, `lax`, `toro3`, `toro4` — standard Riemann problems.
- `smooth_sin4_100`, `smooth_sin4_200`, `smooth_sin4_400` — Toro-Titarev smooth advection convergence study.
- `contact_p1`, `contact_p1e3`, `contact_p1e5` — contact-discontinuity pressure sweep across three background pressures.
- `colliding_pulses_early`, `colliding_pulses_late` — colliding-pulses test of Iampietro et al.
- `shock_tube_0.01`, `shock_tube_0.0001` — low-Mach shock tube at two values of epsilon (Appendix A).

## Running the full suite

`run_all.sh` runs every case above with all three schemes, records timings, and writes a summary CSV. Run it from the execution directory after building:

```bash
cd Exec/UniformVelocity
./run_all.sh
```

It first performs discarded warm-up runs to remove cold-start overhead, then executes each case and writes per-run wall-clock time, step count, and CPU time per cell update to `output_1d/timings.csv`. A formatted summary is printed at the end.

## Generating figures

The plotting script reads the run outputs and reproduces the report figures:

```bash
cd Exec/UniformVelocity
python3 plot/plot_1d_scheme_results.py
```

Figures are written under `plot/result/1d_scheme/figures/`, organised by test case (`sod/`, `lax/`, `toro3/`, `toro4/`, `smooth_sin4/`, `contact/`, `colliding_pulses/`, `shock_tube/`). Reference primitive solutions used for comparison are in `plot/result/1d_scheme/data/solutions/`.

## Reproducing the report results

```bash
cd Exec/UniformVelocity
make -j4
./run_all.sh
python3 plot/plot_1d_scheme_results.py
```

This builds the code, runs the full 1D suite for all three schemes, and regenerates the figures and timing table reported in Report 1.
