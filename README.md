# HydroElasticFEM_Colomes2026.jl

This repository contains the scripts that generate every figure and table of the paper *Locally resonant hydroelasticity: theory and monolithic finite element formulation* by *Colomés et al.*. The numerical tests are built on the hydroelastic analysis package [HydroElasticFEM.jl](https://github.com/CMOE-TUDelft/HydroElasticFEM.jl). The study and the acceptance criteria of each test are documented in the header of its script.

## Structure

`scripts/` and `src/` follow the sections and subsections of the paper:
`S<sec>_<name>/S<sec>_<subsec>_<name>/`. Every figure and table of the paper is the output of one script in the folder of the subsection where it appears.

| Folder | Paper | Scripts (figures, tables) |
| --- | --- | --- |
| `S3_local_theory/S3_2_homogeneous/` | §3.2 Homogeneous resonator population | `S3_2_homogeneous_figures.jl` (analytical: local branches, fluid dilution) |
| `S4_discrete_theory/S4_1_single_resonator/` | §4.1 A single resonator on an infinite plate | `S4_1_single_resonator_figures.jl` (analytical: optimal damping) |
| `S4_discrete_theory/S4_2_bloch_lattices/` | §4.2 Bloch lattices | `S4_2_lattice_figures.jl` (analytical: lattice bands, stop band vs spacing) |
| `S6_numerical_results/S6_1_verification/` | §6.1 Verification tests | one folder per subsubsection (`S6_1_1_infinite_plate/` … `S6_1_4_3D_plates/`), each with one script per test `V*_<name>.jl` (its table column, result rows and figure panels), `S6_1_<k>_tables.jl` and `S6_1_<k>_figure.jl`; run scripts `finite_plate_2D_woodbury_update.jl` (§6.1.3) and `finite_plate_3D_point_resonator.jl` (§6.1.4). Map of tests, tables and figures: [`S6_1_verification/README.md`](scripts/S6_numerical_results/S6_1_verification/README.md) |
| `S6_numerical_results/S6_2_single_resonator/` | §6.2 Single resonator | `infinite_plate_2D_single_resonator.jl`, `infinite_plate_2D_optimal_damping.jl` |
| `S6_numerical_results/S6_3_line_arrays/` | §6.3 Line arrays | `periodic_supercell_2D_band_edges.jl`, `periodic_supercell_2D_spacing_law.jl`, `periodic_supercell_2D_fluid_dilution.jl` |
| `S6_numerical_results/S6_4_finite_arrays/` | §6.4 Finite arrays | `infinite_plate_2D_finite_array.jl` |
| `S6_numerical_results/S6_5_finite_structures/` | §6.5 Finite structures | `finite_plate_2D_transfer_compliance.jl`, `finite_membrane_2D_wet_resonance.jl`, `finite_plate_2D_asymmetric_absorption.jl`, `finite_plate_2D_dilution_cutoff.jl` |
| `S6_numerical_results/S6_6_graded_arrays/` | §6.6 Graded arrays | `finite_plate_2D_graded_arrays.jl` |
| `S6_numerical_results/S6_7_3D_plates/` | §6.7 Three-dimensional plates | `infinite_plate_3D_single_resonator.jl` |
| `SM_supplementary/SM3_homogenised_field/` | Supplementary §3 | `infinite_plate_2D_homogenised_resonators.jl` (runs in `envs/resonator_field`) |

### Test names

A test is named after the problem it solves and what it computes: `<problem>_<dimension>_<quantity>`, where

- `<problem>` is `infinite_plate` (plate over the whole surface, waves absorbed at the ends: configuration A), `periodic_supercell` (closed periodic cell of an infinite lattice: configuration L), `finite_plate` or `finite_membrane` (free structure in open water: configuration B);
- `<dimension>` is `2D` (vertical section) or `3D` (plate on a 3D fluid);
- `<quantity>` is the result, e.g. `single_resonator`, `band_edges`, `transfer_compliance`.

| Test | Paper |
| --- | --- |
| `infinite_plate_2D_single_resonator` | V1, §6.2 |
| `infinite_plate_2D_optimal_damping` | V2, §6.2 |
| `infinite_plate_2D_finite_array` | V3, §6.4 |
| `periodic_supercell_2D_band_edges` | V4, §6.3 |
| `periodic_supercell_2D_spacing_law` | V5, §6.3 |
| `periodic_supercell_2D_fluid_dilution` | V6, §6.3 |
| `finite_plate_2D_transfer_compliance` | V7, §6.5 |
| `finite_plate_2D_woodbury_update` | V8 |
| `finite_plate_2D_asymmetric_absorption` | V9, §6.5 |
| `finite_membrane_2D_wet_resonance` | §6.5 |
| `finite_plate_2D_dilution_cutoff` | §6.5 |
| `finite_plate_2D_graded_arrays` | §6.6 |
| `finite_plate_3D_point_resonator` | V10 |
| `infinite_plate_3D_single_resonator` | V11, §6.7 |
| `infinite_plate_2D_homogenised_resonators` | Supplementary §3 |

The field figures of §6.2–§6.7 (`scripts/S6_numerical_results/field_figures/`) are named after the test they show, with the suffix `_field`. The same name is used for the run script `scripts/S*/S*/<name>.jl`, the module file `src/S*/S*/<name>.jl` (module `<Name>` in CamelCase, e.g. `InfinitePlate2DSingleResonator`), and the output folders `data/sims/<script folder>/<name>/`, `data/exp_pro/<script folder>/<name>/` and `plots/<script folder>/<name>/`.

### Scripts and modules

Each test has a script `scripts/S*/S*/<name>.jl` (cases of the study, DrWatson records, post-processing, acceptance checks, figures) and a module `src/S*/S*/<name>.jl` (parameter struct, FE problem written with the HydroElasticFEM.jl API, observables of one case `run_case`). `src/references.jl` holds the analytical references of the paper (Sections 3–4), `src/solvers.jl` the METIS-ordered LU solver of the 3D runs. The module of a test sits in the folder of the subsection where it is used first. Two modules are support code rather than tests: `InfinitePlate2DBareHost` builds the configuration-A problem shared by the `infinite_plate_2D_*` tests, `periodic_supercell_2D_spacing_law`, `periodic_supercell_2D_fluid_dilution` and `finite_plate_2D_asymmetric_absorption`; `InfinitePlate3DMeshSizing` provides the 3D mesh helpers used by `finite_plate_3D_point_resonator`.

Each test module defines

- `<Name>Params` — every parameter of a case, grouped by comments into *variable* (swept by the study) and *fixed* (host, forcing, layout, discretisation, post-processing);
- `VARIABLE` — the names of the variable fields; they name the simulation record, and a hash of the fixed fields (`fixed_hash`) is appended, so a changed fixed value never reuses an old record;
- `run_case(p) -> Dict` — the raw observables and references of one case.

## How to reproduce a test

```bash
julia --project -O1 scripts/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator.jl           # full study
julia --project -O1 scripts/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator.jl --smoke   # one coarse case
julia --project -O1 scripts/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator.jl --force   # recompute
```

The outputs are stored relative to the repository root:

| Location | Content | Committed |
| --- | --- | --- |
| `data/sims/<script folder>/<name>/` | one DrWatson record per case: all parameters, git commit and patch, HydroElasticFEM pin (URL, revision, tree hash), Julia version, wall time | no |
| `data/exp_pro/<script folder>/<name>/` | processed results and `checks.csv` (pass/fail per acceptance criterion) | yes |
| `plots/<script folder>/<name>/` | figures of a test, e.g. `plots/S6_numerical_results/S6_2_single_resonator/infinite_plate_2D_single_resonator/` (`.pdf`, `.png`) | figures used in the paper |
| `plots/<script folder>/` | figures and LaTeX tables of the subsection-level scripts, e.g. `plots/S3_local_theory/S3_2_homogeneous/` (analytical figures) and `plots/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/` (§6.1 tables and convergence figure) | figures used in the paper |
| `data/exp_pro/<script folder>/` | data of the subsection-level scripts, e.g. `data/exp_pro/S4_discrete_theory/S4_2_bloch_lattices/gap_regime.csv` (analytical §4.2 figures) | yes |

`plots/`, `data/sims/` and `data/exp_pro/` all mirror `scripts/`: `<script folder>` is the folder of the script under `scripts/`, e.g. `S6_numerical_results/S6_2_single_resonator`. A script works out its own folder from where it sits; a script that reads another test's outputs looks up that test's script with `test_datadir` (`scripts/section_paths.jl`). Moving a script therefore moves its outputs on the next run, except `data/sims/`, which is not committed and must be moved by hand.

The LaTeX tables of the paper (`*.tex`) are written into `plots/` by the scripts but are not committed; of the `plots/` contents, only the figures used in the paper are committed.

HydroElasticFEM.jl is tracked from its `main` branch; the Manifest pin is stored in every record. Use `-O1`: compilation dominates the run time at the default optimisation level.

## How to reproduce the paper figures and tables

```bash
# 1. the tests (each writes data/exp_pro/<script folder>/<name>/ and plots/<script folder>/<name>/)
shopt -s nullglob
for s in scripts/S*/S*/{infinite,periodic,finite}_*.jl scripts/S*/S*/S*/{infinite,periodic,finite}_*.jl; do
  case "$s" in *infinite_plate_2D_homogenised_resonators.jl) julia --project=envs/resonator_field -O1 "$s" ;; *) julia --project -O1 "$s" ;; esac
done
# 2. analytical figures, §6.1 convergence figures and tables (read data/exp_pro/)
for s in scripts/S*/S*/*_figures.jl scripts/S6_*/S6_1_*/S6_1_*/S6_1_*_{tables,figure}.jl; do julia --project -O1 "$s"; done
```

## Tests of the code

```bash
julia --project -O1 -e 'using Pkg; Pkg.test(julia_args=["-O1"])'
```
