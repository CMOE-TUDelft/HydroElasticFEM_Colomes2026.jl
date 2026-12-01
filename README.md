# HydroElasticFEM_Colomes2026.jl

This repository contains the scripts that generate every figure and table of the paper *Locally resonant hydroelasticity: theory and monolithic finite element formulation* by *Colomés et al.*. The numerical tests are built on the hydroelastic analysis package [HydroElasticFEM.jl](https://github.com/CMOE-TUDelft/HydroElasticFEM.jl). The test definitions and their acceptance criteria are specified in [`docs/verification_test_matrix.md`](docs/verification_test_matrix.md).

## Structure

`scripts/` and `src/` follow the sections and subsections of the paper:
`S<sec>_<name>/S<sec>_<subsec>_<name>/`. Every figure and table of the paper is the output of one script in the folder of the subsection where it appears.

| Folder | Paper | Scripts (figures, tables) |
| --- | --- | --- |
| `S3_local_theory/S3_2_homogeneous/` | §3.2 Homogeneous resonator population | `S3_2_homogeneous_figures.jl` (analytical: local branches, fluid dilution) |
| `S4_discrete_theory/S4_1_single_resonator/` | §4.1 A single resonator on an infinite plate | `S4_1_single_resonator_figures.jl` (analytical: optimal damping) |
| `S4_discrete_theory/S4_2_bloch_lattices/` | §4.2 Bloch lattices | `S4_2_lattice_figures.jl` (analytical: lattice bands, stop band vs spacing) |
| `S6_numerical_results/S6_1_verification/` | §6.1 Verification tests | one folder per subsubsection (`S6_1_1_infinite_plate/` … `S6_1_4_3D_plates/`), each with one script per test `V*_<name>.jl` (its table column, result rows and figure panels), `S6_1_<k>_tables.jl` and `S6_1_<k>_figure.jl`; run scripts `L2-2_woodbury.jl` (§6.1.3) and `L3-2_point_resonator.jl` (§6.1.4). Map of tests, tables and figures: [`S6_1_verification/README.md`](scripts/S6_numerical_results/S6_1_verification/README.md) |
| `S6_numerical_results/S6_2_single_resonator/` | §6.2 Single resonator | `L1-3_single_line_resonator.jl`, `L1-3b_damping_across_frequency.jl` |
| `S6_numerical_results/S6_3_line_arrays/` | §6.3 Line arrays | `L1-5_discrete_stop_band.jl`, `L1-6_spacing_sweep.jl`, `L1-8_fluid_dilution.jl` |
| `S6_numerical_results/S6_4_finite_arrays/` | §6.4 Finite arrays | `L1-4_finite_array_foldy.jl` |
| `S6_numerical_results/S6_5_finite_structures/` | §6.5 Finite structures | `L2-1_transfer_compliance.jl`, `L2-3_wet_resonance.jl`, `L2-4_asymmetric_absorption.jl`, `L2-5_finite_size_dilution.jl` |
| `S6_numerical_results/S6_6_graded_arrays/` | §6.6 Graded arrays | `L2-6_graded_arrays.jl` |
| `S6_numerical_results/S6_7_3D_plates/` | §6.7 Three-dimensional plates | `L3-3_single_resonator.jl` |
| `SM_supplementary/SM3_homogenised_field/` | Supplementary §3 | `L1-7_homogenised_resonators.jl` (runs in `envs/resonator_field`) |

`scripts/export_paper_assets.jl` maps each figure and table of the paper to the script output that produces it.

Each test `Lx-y` has a script `scripts/S*/S*/Lx-y_<name>.jl` (cases of the study, DrWatson records, post-processing, acceptance checks, figures) and a module `src/S*/S*/Lx_y_<name>.jl` (parameter struct, FE problem written with the HydroElasticFEM.jl API, observables of one case `run_case`). `src/references.jl` holds the analytical references of the paper (Sections 3–4), `src/solvers.jl` the METIS-ordered LU solver of the 3D runs. The module of a test sits in the folder of the subsection where it is used first: `L1_1` builds the configuration-A problem shared by L1-3, L1-4, L1-6, L1-8 and L2-4, and `L3_0` provides the 3D mesh helpers used by L3-2.

Each test module defines

- `Lx_y_Params` — every parameter of a case, grouped by comments into *variable* (swept by the study) and *fixed* (host, forcing, layout, discretisation, post-processing);
- `VARIABLE` — the names of the variable fields; they name the simulation record, and a hash of the fixed fields (`fixed_hash`) is appended, so a changed fixed value never reuses an old record;
- `run_case(p) -> Dict` — the raw observables and references of one case.

## How to reproduce a test

```bash
julia --project -O1 scripts/S6_numerical_results/S6_2_single_resonator/L1-3_single_line_resonator.jl           # full study
julia --project -O1 scripts/S6_numerical_results/S6_2_single_resonator/L1-3_single_line_resonator.jl --smoke   # one coarse case
julia --project -O1 scripts/S6_numerical_results/S6_2_single_resonator/L1-3_single_line_resonator.jl --force   # recompute
```

The outputs are stored relative to the repository root:

| Location | Content | Committed |
| --- | --- | --- |
| `data/sims/<test-id>/` | one DrWatson record per case: all parameters, git commit and patch, HydroElasticFEM pin (URL, revision, tree hash), Julia version, wall time | no |
| `data/exp_pro/<test-id>/` | processed results and `checks.csv` (pass/fail per acceptance criterion) | yes |
| `plots/<test-id>/` | figures of a test (`.pdf`, `.png`) | yes |
| `data/exp_pro/S<sec>_<subsec>/`, `plots/S<sec>_<subsec>/` | data and figures/tables of the subsection-level scripts (analytical figures, §6.1 convergence figures and tables) | yes |

HydroElasticFEM.jl is tracked from its `main` branch; the Manifest pin is stored in every record. Use `-O1`: compilation dominates the run time at the default optimisation level.

## How to reproduce the paper figures and tables

```bash
# 1. the tests (each writes data/exp_pro/<id>/ and plots/<id>/)
for s in scripts/S*/S*/L*.jl scripts/S*/S*/S*/L*.jl; do
  case "$s" in *L1-7_*) julia --project=envs/resonator_field -O1 "$s" ;; *) julia --project -O1 "$s" ;; esac
done
# 2. analytical figures, §6.1 convergence figures and tables (read data/exp_pro/)
for s in scripts/S*/S*/*_figures.jl scripts/S6_*/S6_1_*/S6_1_*/S6_1_*_{tables,figure}.jl; do julia --project -O1 "$s"; done
# 3. compare with the Overleaf project and print the copy commands
julia scripts/export_paper_assets.jl
```

## Tests of the code

```bash
julia --project -O1 -e 'using Pkg; Pkg.test(julia_args=["-O1"])'
```
