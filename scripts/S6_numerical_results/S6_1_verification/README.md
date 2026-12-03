# §6.1 Verification tests

One folder per subsubsection of §6.1, one script per test V1–V11. Each test script
`V<n>_<name>.jl` holds everything the paper shows of that test: its column of the
inputs table, its rows of the results table and its panels of the convergence
figure. Two scripts per folder assemble them into the paper's outputs:

- `S6_1_<k>_tables.jl` writes the inputs and results tables (Base Julia only);
- `S6_1_<k>_figure.jl` writes the convergence figure (CairoMakie).

These scripts read processed data only (`data/exp_pro/<script folder>/<run name>/`). The FE
computations are done by the run scripts `L<x>-<y>_<name>.jl` of the tests. Most of
them are in the §6.2–§6.7 folders, because the same runs also give the physics
figures there. finite_plate_2D_woodbury_update and finite_plate_3D_point_resonator appear only in §6.1, so their run scripts are here.

## Map: paper output → script

| §     | Paper output | File in `plots/S6_numerical_results/S6_1_verification/<subsubsection>/` (Overleaf) | Written by | Content from |
| ----- | --- | --- | --- | --- |
| 6.1.1 | Table `tab:verif_A_in`  | `verif_A_inputs.tex` (`tables/`) | `S6_1_1_infinite_plate/S6_1_1_tables.jl` | common rows: the tables script; columns: V1, V2, V3 |
| 6.1.1 | Table `tab:verif_A_res` | `verif_A_results.tex` (`tables/`) | `S6_1_1_infinite_plate/S6_1_1_tables.jl` | rows V1, V2, V3 |
| 6.1.1 | Figure `fig:convergence` | `fig_resonator_convergence.pdf` (`figures/`) | `S6_1_1_infinite_plate/S6_1_1_figure.jl` | (a), (b): V1; (c): V3 |
| 6.1.2 | Table `tab:verif_L_in`  | `verif_L_inputs.tex` | `S6_1_2_periodic_supercell/S6_1_2_tables.jl` | common rows: the tables script; columns: V4, V5, V6 |
| 6.1.2 | Table `tab:verif_L_res` | `verif_L_results.tex` | `S6_1_2_periodic_supercell/S6_1_2_tables.jl` | rows V4, V5, V6 |
| 6.1.2 | Figure `fig:lattice_convergence` | `fig_lattice_convergence.pdf` | `S6_1_2_periodic_supercell/S6_1_2_figure.jl` | (a), (b): V4; (c): V5 |
| 6.1.3 | Table `tab:verif_B_in`  | `verif_B_inputs.tex` | `S6_1_3_free_plate/S6_1_3_tables.jl` | common rows: the tables script; columns: V7, V8, V9 |
| 6.1.3 | Table `tab:verif_B_res` | `verif_B_results.tex` | `S6_1_3_free_plate/S6_1_3_tables.jl` | rows V7, V8, V9 |
| 6.1.3 | Figure `fig:freeplate_convergence` | `fig_freeplate_convergence.pdf` | `S6_1_3_free_plate/S6_1_3_figure.jl` | (a), (b): V7; (c): V9 |
| 6.1.4 | Table `tab:verif_3D_in`  | `verif_3D_inputs.tex` | `S6_1_4_3D_plates/S6_1_4_tables.jl` | common row: the tables script; columns: V10, V11 |
| 6.1.4 | Table `tab:verif_3D_res` | `verif_3D_results.tex` | `S6_1_4_3D_plates/S6_1_4_tables.jl` | rows V10, V11 |
| 6.1.4 | Figure `fig:3D_convergence` | `fig_3D_convergence.pdf` | `S6_1_4_3D_plates/S6_1_4_figure.jl` | (a), (b): V10; (c): V11 |

## Map: test → run → paper output

| Test | Script | FE run (reads `data/exp_pro/<script folder>/<run name>/`) | Inputs table | Results table | Figure panels |
| --- | --- | --- | --- | --- | --- |
| V1  | `S6_1_1_infinite_plate/V1_infinite_plate_2D_single_resonator.jl` | `S6_2_single_resonator/infinite_plate_2D_single_resonator.jl` | `tab:verif_A_in` | `tab:verif_A_res`, 5 rows | `fig:convergence` (a), (b) |
| V2  | `S6_1_1_infinite_plate/V2_infinite_plate_2D_optimal_damping.jl` | `S6_2_single_resonator/infinite_plate_2D_optimal_damping.jl` | `tab:verif_A_in` | `tab:verif_A_res`, 5 rows | — |
| V3  | `S6_1_1_infinite_plate/V3_infinite_plate_2D_finite_array.jl` | `S6_4_finite_arrays/infinite_plate_2D_finite_array.jl` | `tab:verif_A_in` | `tab:verif_A_res`, 4 rows | `fig:convergence` (c) |
| V4  | `S6_1_2_periodic_supercell/V4_periodic_supercell_2D_band_edges.jl` | `S6_3_line_arrays/periodic_supercell_2D_band_edges.jl` | `tab:verif_L_in` | `tab:verif_L_res`, 5 rows | `fig:lattice_convergence` (a), (b) |
| V5  | `S6_1_2_periodic_supercell/V5_periodic_supercell_2D_spacing_law.jl` | `S6_3_line_arrays/periodic_supercell_2D_spacing_law.jl` | `tab:verif_L_in` | `tab:verif_L_res`, 3 rows | `fig:lattice_convergence` (c) |
| V6  | `S6_1_2_periodic_supercell/V6_periodic_supercell_2D_fluid_dilution.jl` | `S6_3_line_arrays/periodic_supercell_2D_fluid_dilution.jl` | `tab:verif_L_in` | `tab:verif_L_res`, 4 rows | — |
| V7  | `S6_1_3_free_plate/V7_finite_plate_2D_transfer_compliance.jl` | `S6_5_finite_structures/finite_plate_2D_transfer_compliance.jl` | `tab:verif_B_in` | `tab:verif_B_res`, 2 rows | `fig:freeplate_convergence` (a), (b) |
| V8  | `S6_1_3_free_plate/V8_finite_plate_2D_woodbury_update.jl` | `S6_1_verification/S6_1_3_free_plate/finite_plate_2D_woodbury_update.jl` | `tab:verif_B_in` | `tab:verif_B_res`, 2 rows | — |
| V9  | `S6_1_3_free_plate/V9_finite_plate_2D_asymmetric_absorption.jl` | `S6_5_finite_structures/finite_plate_2D_asymmetric_absorption.jl` | `tab:verif_B_in` | `tab:verif_B_res`, 4 rows | `fig:freeplate_convergence` (c) |
| V10 | `S6_1_4_3D_plates/V10_finite_plate_3D_point_resonator.jl` | `S6_1_verification/S6_1_4_3D_plates/finite_plate_3D_point_resonator.jl` | `tab:verif_3D_in` | `tab:verif_3D_res`, 2 rows | `fig:3D_convergence` (a), (b) |
| V11 | `S6_1_4_3D_plates/V11_infinite_plate_3D_single_resonator.jl` | `S6_7_3D_plates/infinite_plate_3D_single_resonator.jl` | `tab:verif_3D_in` | `tab:verif_3D_res`, 4 rows | `fig:3D_convergence` (c) |

Run-script paths are relative to `scripts/S6_numerical_results/`.

## Running

```bash
# one test alone: prints its inputs column and its result rows (Base Julia)
julia scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/V1_infinite_plate_2D_single_resonator.jl

# the tables and the figure of one subsubsection
julia scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/S6_1_1_tables.jl [--out DIR]
julia --project -O1 scripts/S6_numerical_results/S6_1_verification/S6_1_1_infinite_plate/S6_1_1_figure.jl

# all of §6.1
for s in scripts/S6_*/S6_1_*/S6_1_*/S6_1_*_{tables,figure}.jl; do julia --project -O1 "$s"; done
```

Shared code: `tables_common.jl` (reading `checks.csv` and the parameter defaults in
`src/`, number formats, `tabular` writers) and `figures_common.jl` (style, axes,
reference slopes, saving). The V scripts use `tex(raw"…")` instead of `L"…"` for
LaTeX labels so that the table scripts can include them without loading CairoMakie.
