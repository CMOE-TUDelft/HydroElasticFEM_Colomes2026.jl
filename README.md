# HydroElasticFEM_Colomes2026.jl

This repository contains the scripts used to generate the numerical tests of the paper *Locally resonant hydroelasticity: effective-medium, discrete-array and finite element models* by *Colomés et. al.*. The tests are built on the hydroelastic analysis package [HydroElasticFEM.jl](https://github.com/CMOE-TUDelft/HydroElasticFEM.jl). The tests definitions and their acceptance criteria are specified in
[`docs/verification_test_matrix.md`](docs/verification_test_matrix.md).

## Structure

Every test is self-contained and can be read, run and reproduced on its own. In the table below describe the nomenclature used in this repository.

| Location | Content |
| --- | --- |
| `src/Lx_y_<name>.jl` | One module per test: relation to the paper, the problem, one parameter struct (fixed and variable parameters), the FE problem written directly with the HydroElasticFEM.jl API, and the observables of one case (`run_case`). |
| `scripts/<level>/Lx-y_<name>.jl` | One script per test: the cases of the study, DrWatson records, post-processing, acceptance checks, figures and tables. |
| `src/references.jl` | The only shared code: analytical references of the paper (Sections 3–4), no FE. |
| `test/` | Tests of the references, of each test's helpers, and a smoke run of each script. |

Each test module defines

- `Lx_y_Params` — every parameter of a case, grouped by comments into
  *variable* (swept by the study) and *fixed* (host, forcing, layout,
  discretisation, post-processing);
- `VARIABLE` — the names of the variable fields; they name the simulation
  record, and a hash of the fixed fields (`fixed_hash`) is appended, so a
  changed fixed value never reuses an old record;
- `run_case(p) -> Dict` — the raw observables and references of one case.

## How to reproduce a test?

To reproduce a test from the paper, you can follow these commands:

```bash
julia --project -O1 scripts/L1-configA-vertical/L1-1_bare_host_dispersion.jl           # full study
julia --project -O1 scripts/L1-configA-vertical/L1-1_bare_host_dispersion.jl --smoke   # one coarse case
julia --project -O1 scripts/L1-configA-vertical/L1-1_bare_host_dispersion.jl --force   # recompute
```

The outputs are stored relative to the repository root. In the table below we describe what is stored and where:

| Location | Content | Committed |
| --- | --- | --- |
| `data/sims/<test-id>/` | one DrWatson record per case: all parameters, git commit and patch, HydroElasticFEM pin (URL, revision, tree hash), Julia version, wall time | no |
| `data/exp_pro/<test-id>/` | processed results and `checks.csv` (pass/fail per acceptance criterion) | yes |
| `plots/<test-id>/` | figures (`.pdf`, `.png`) and tables (`.tex`) | yes |

HydroElasticFEM.jl is tracked from its `main` branch; the Manifest pin is
stored in every record. Use `-O1`: compilation dominates the run time at the
default optimisation level.

## How to reproduce the paper figures and tables?

Most paper figures come from the test scripts (`plots/<test-id>/`). The convergence
figures, the WKB footprint figure and the theory figures come from `scripts/paper_figures/`, which reads `data/exp_pro/` and writes `plots/paper/`:

```bash
pip install numpy==1.26.4 scipy==1.14.1 matplotlib==3.10.0
for f in scripts/paper_figures/fig_*.py; do python3 "$f"; done
julia --project=envs/paper_figures -e 'using Pkg; Pkg.instantiate()'
julia --project=envs/paper_figures scripts/paper_figures/fig_dispersion.jl
```

`fig_lattice_design.py` reads `data/exp_pro/theory/gap_regime.json`, which
`scripts/paper_figures/gap_regime.py` regenerates. The verification tables come from
`julia scripts/export_verification_tables.jl`, and `scripts/export_paper_assets.jl`
maps each figure to its name in the paper.

## Tests of the code

```bash
julia --project -O1 -e 'using Pkg; Pkg.test(julia_args=["-O1"])'
```
