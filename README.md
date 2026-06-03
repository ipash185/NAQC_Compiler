Qiskit-style Neutral-Atom Compiler — Quick README

Overview
- This repository contains a neutral-atom-style compiler toolkit plus scripts to benchmark, plot, and visualize results.

Key files (purpose)
- `src/compiler_core.py`: core compiler implementation. Defines `CompilerOptions` and the `generate_hardware_instructions(...)` pipeline.
- `src/benchmark_runner.py`: runs the compiler over a folder of QASM circuits for multiple “ladder” variants and writes per-variant CSVs + hardware instruction logs.
- `src/final_plot.py`: makes per-feature line plots (and optional interactive HTML via Plotly) from CSV inputs. Supports plotting ladder results, legacy CSV sets, or both.
- `src/ladder_plot.py`: makes ladder boxplots and mean-by-variant plots from ladder CSVs.
- `src/generate_visualizations.py`: consumes instruction logs (`*_instructions.txt`) and generates per-circuit movement plots, heatmaps, and GIF animations, plus an HTML index.
- `src/dasatom_instruction_converter.py`: runs DasAtom’s own routing/embedding pipeline and converts its output into the same `*_instructions.txt` format used by our visualizers.

Prerequisites
- Python 3.8+ and a project virtual environment.
- Typical Python packages: `qiskit`, `numpy`, `pandas`, `scipy`, `matplotlib`, `plotly` (optional).

Setup (PowerShell)
```powershell
# Activate the repo virtualenv
.\.venv\Scripts\Activate.ps1

# Install required packages (if not already installed)
pip install -r requirements.txt
```

Running benchmarks (generate CSVs)
- `src/benchmark_runner.py`:
  - Reads `.qasm` files from `--folder`.
  - Runs all variants defined in `ladder_variants()` (filterable via `--variants`).
  - Writes CSVs into `results/{dataset}_ladder_rint{r_int}/`.
  - Writes instruction logs into `instruction_logs/{dataset}_ladder_rint{r_int}/{variant}/`.

Example
```powershell
python ./src/benchmark_runner.py --dataset tetris --folder ".\dasatom\DasAtom-main\Data\Q_Tetris\"
```

Plotting results

Example
```powershell
python ./src/final_plot.py --mode ladder --datasets tetris --output-dir .\plots\test_plot_tetris --csv-dir results/tetris_ladder_rint2
```

Example
```powershell
python ./src/ladder_plot.py --dataset qft --csv-dir .\results\qft_ladder_rint2\ --out-dir .\plots\test_qft_box_plot\
```

Variant configuration and toggles
- Ladder variants are defined inside `benchmark_runner.py` in the `ladder_variants()` function. Edit or add variants there by constructing `CompilerOptions(...)`.
- Notable toggles available on `CompilerOptions` in `compiler_core.py`:
  - `enable_rft_hungarian_bias` (bool): enables RFT-based future-bias in Hungarian assignment.
  - `rft_hungarian_bias_weight` (float): bias weight used when enabled.
  - `rft_hungarian_bias_max_time_dist` (int): max time distance considered for RFT bias.
  - `evicted_park_closest_to_partner` (bool): alternative placement heuristic for evicted qubits.

Files and outputs
- Bench CSVs (per variant): `results/{dataset}_ladder_rint{r_int}/{dataset}_ladder_{variant}.csv`
- Instruction logs (per circuit): `instruction_logs/{dataset}_ladder_rint{r_int}/{variant}/{circuit}_instructions.txt`
- Plots:
  - `src/ladder_plot.py`: PDFs written to `--out-dir`
  - `src/final_plot.py`: PDFs written to `--output-dir` and optional HTMLs to `{output-dir}/interactive/`

DasAtom series on line plots (Excel summary placement)
- To include a "DasAtom" series in `src/final_plot.py` line plots, place these files in the ladder results folders:
  - `results/qft_ladder_rint2/qft_summary.xlsx`
  - `results/tetris_ladder_rint2/tetris_summary.xlsx`

  `final_plot.py` looks for those files inside the `--csv-dir` folder it is given.

Input / Output directories
- Input circuits: `--folder` for `src/benchmark_runner.py` (must be a folder containing `.qasm` files).
- Output CSVs: always written under `results/{dataset}_ladder_rint{r_int}/` by `src/benchmark_runner.py`.
- Instruction logs: written under `instruction_logs/{dataset}_ladder_rint{r_int}/{variant}/` by `src/benchmark_runner.py`.

CLI Flags and Defaults (complete)

`src/benchmark_runner.py`
- `--folder` (str): folder containing `.qasm` files.
  - Default: `dasatom/DasAtom-main/Data/qiskit-bench/qft/qft_small`
- `--dataset` (str): dataset name used in output paths and filenames.
  - Default: `qft`
- `--limit` (int or None): limit number of `.qasm` files processed.
  - Default: `None` (process all)
- `--r-ints` (str or None): comma-separated list of `r_int` values (interaction radius) to sweep. Each value produces a separate `results/{dataset}_ladder_rint{r_int}/` folder.
  - Default: `None` (uses the script's built-in default of `2`)
- `--variants` (str or None): comma-separated list of variant names to run; runs all defined in `ladder_variants()` if omitted.
  - Default: `None`
- `--r-blk` (int): blockade/restriction radius used for compatibility checks.
  - Default: `4`
- `--grid-size` (int or None): override layout grid size (single integer N for an NxN grid).
  - Default: `None` (uses `R=C=15`)
- `--dynamic-grid` (flag): use `sqrt(n)xsqrt(n)` grid sized to each circuit's qubit count instead of a fixed grid.
  - Default: off

- Notable `CompilerOptions` toggles in `compiler_core.py` (defaults shown where set):
  - `enable_rft_hungarian_bias` (bool): default `False`. When `True`, biases Hungarian assignment using RFT future-partner info.
  - `rft_hungarian_bias_weight` (float): default `0.3`. Weight multiplier applied to the future-bias term.
  - `rft_hungarian_bias_max_time_dist` (int): default `3`. Maximum time distance (in future-partner steps) considered for bias.
  - `evicted_park_closest_to_partner` (bool): default `False`. When `True`, evicted qubits park at the idle spot closest to their future partner.
  - `assignment_mode` (enum `AssignmentMode`): default set in `CompilerOptions()`; common values are `HUNGARIAN`, `RANDOM`.
  - `idle_parking_mode` (enum `IdleParkingMode`): default set in `CompilerOptions()`; values include `GREEDY_NEAREST`, `RFT_GREEDY`, `RANDOM`.
  - `candidate_slots_mode` (enum `CandidateSlotsMode`): default in `CompilerOptions()`; controls how compatible slots are chosen.

Notes about flags vs. options
- CLI flags (like `--folder`, `--dataset`, `--limit`) control what files are processed and how many. The compiler behavior is controlled by `CompilerOptions` constructed in `ladder_variants()` inside `benchmark_runner.py` — modify or add variants there to change toggles and then re-run the runner to produce new CSVs.

`src/final_plot.py`
- `--csv-dir` (str): base directory used to locate CSVs and the optional `{dataset}_summary.xlsx`.
  - Default: `results/qft_ladder_rint2`
- `--mode` (str): what to plot.
  - Allowed: `legacy`, `ladder`, `both`
  - Default: `both`
- `--datasets` (str): which dataset(s) to plot.
  - Allowed: `qft`, `tetris`, `both`
  - Default: `both`
- `--output-dir` (str or None): output directory.
  - Default: `plots/plots_ladder` when `--mode ladder`, otherwise `plots/plots_right_filled_dynamic_layout2`

`src/ladder_plot.py`
- `--dataset` (str): dataset prefix used to find `{dataset}_ladder_*.csv`.
  - Required (no default)
- `--csv-dir` (str): directory containing ladder CSVs.
  - Default: `results/qft_ladder_rint2`
- `--out-dir` (str or None): output directory for plot PDFs.
  - Default: `plots/{dataset}_ladder`

`src/generate_visualizations.py`
- `--qasm-folder` (str): folder containing the `.qasm` files (used to render circuit diagrams).
  - Default: `../dasatom/DasAtom-main/Data/qiskit-bench/qft/qft_small`
- `--instructions-dir` (str): directory containing `*_instructions.txt` files.
  - Default: `instruction_logs`
- `--output-dir` (str): base directory to write generated images, GIFs, and the HTML index.
  - Default: `visualization_outputs`

Example
```powershell
python ./src/generate_visualizations.py --instructions-dir instruction_logs --output-dir visualization_outputs --qasm-folder "\dasatom\DasAtom-main\Data\qiskit-bench\qft\qft_small"
```

`src/dasatom_instruction_converter.py`
- `--qasm-folder` (str): folder containing `.qasm` files.
  - Default: `../dasatom/DasAtom-main/Data/qiskit-bench/qft/qft_small`
- `--output-dir` (str): output directory for `*_instructions.txt` files.
  - Default: `dasatom_instruction_logs`

Example
```powershell
python ./src/dasatom_instruction_converter.py --qasm-folder ".\dasatom\DasAtom-main\Data\Q_Tetris\" --output-dir dasatom_instruction_logs
```

Examples (explicit csv-dir and out-dir)
```powershell
# Plot ladder CSVs that live in ./results_csvs and write output into ./plots_qft_ladder
python .\src\ladder_plot.py --dataset qft --csv-dir .\results_csvs --out-dir .\plots_qft_ladder

# Generate final plots (both modes) reading CSVs from ./results_csvs and saving to ./plots_all
python .\src\final_plot.py --csv-dir .\results_csvs --mode both --datasets both --output-dir .\plots_all
```

Troubleshooting
- If plots do not show a variant, confirm the corresponding `{dataset}_ladder_{variant}.csv` exists.

Next steps
- To generate plots, first run `benchmark_runner.py` to produce the CSV files, then run the plotting scripts above.


## QFT Scaling Analysis Plot

To generate per-variant PDF plots comparing different grid configurations (11x11 / 20x20 / 35x35) of DasAtom and Our Approach across QFT step-5 circuits, use:

```powershell
python .\src\qft_grid_comparison_plot_final.py --results-dir .\results --plots-dir .\plots
```

CLI flags:
- `--results-dir` (default `results`): directory containing the per-variant CSV folders (e.g. `qft_step5_ladder_rint2/dasatom_qft_step5_results.csv`).
- `--plots-dir` (default `plots`): directory under which `{variant}/qft_grid_comparison_OPTIMIZED/qft_*.pdf` files are written.
- `--variants` (default `9_perimeter_staging 10_asap_packager 11_auto_tuning`): variant subdirectory names to process.
  NOTE: those defaults match the `optimizations_april` branch's variant lineage. On the
  `claude` branch the corresponding variants are `9_dynamic_phase3`, `10_v9_plus_rft_bias`,
  `11_lookahead_partition` (see the Ladder variants section below).

## Comprehensive Tables

To generate the fully formatted comparative paper tables covering Enola (static dataset) against the DasAtom implementations (11x11, 35x35) and Method B:

```powershell
python .\src\qft_comparison_table.py --results-dir .\results
python .\src\qtetris_comparison_table.py --results-dir .\results
```

CLI flags:
- `--results-dir` (default `results`): directory containing the per-variant CSV folders. The QFT script writes `{results-dir}/qft_step5_comparison_full.csv`; the Q_Tetris script writes `{results-dir}/{variant}/qtetris_comparison_full.csv` for each variant.
- `--output` (QFT only): override the output CSV path.
- `--variants` (Q_Tetris only): variant subdirectory names to process.

These commands parse `qtetris_enola_results.csv` and the ladder variants to spit out the master comparison CSVs formatted to the standard paper requirements.


## Ladder variants on this branch (`claude`)

Variants live in `ladder_variants()` inside `src/benchmark_runner.py`. Names 1–8 are stable
across branches. Names 9–11 differ — `claude` carries:

- `9_dynamic_phase3` — Phase-3 picks interaction slots dynamically near each pair's midpoint
  instead of from a precomputed static layout. Cuts per-move distance because qubits stop
  chasing scattered static slots.
- `10_v9_plus_rft_bias` — v9 + future-aware (RFT) bias in the greedy slot picker. Prefers
  slots that also put each qubit near its next future partner; trades almost no compile time
  for less ping-pong between consecutive timesteps.
- `11_lookahead_partition` — v10 + multi-partner future scoring + a partition-extension that
  absorbs trivially-satisfied follow-up timesteps into the same movement op. Closer in spirit
  to DasAtom's partition-based compilation.

The `main` (and `origin/main`) branches stop at v8. The `optimizations_april` branch carries
a different v9/v10/v11 set (`9_perimeter_staging`, `10_asap_packager`, `11_auto_tuning`).


## Where numpy is used, and when it actually helps

Two commits introduce numpy into the compiler core. Both live on `claude` (merged from
`main` in this session) and on `main`. Neither is on `origin/main` yet.

- `9739ce5` — vectorize the Hungarian cost-matrix construction with broadcasting and
  `np.einsum`. Replaces a Python double loop over movers × candidate slots. Byte-identical
  output vs the loop.
- `12a7f7f` is two distinct changes bundled in one commit:
  - **(a) Schedule refactor (inside the compile timer).** `analyze_qasm_file` no longer
    materializes the n×(n−1)/2-row Pandas DataFrame; it returns a sparse
    `(timestamp, edges)` list. `build_right_filled_table` and the per-timestep loop in
    `generate_hardware_instructions` switch from DataFrame column indexing to `bisect`
    over that list. This call lives at `benchmark_runner.py:73`, inside
    `start_time..end_time`, so the win lands in the reported `Elapsed Time (s)` column.
  - **(b) `sample_max_parallel` vectorization (NOT inside the compile timer).**
    `sample_max_parallel` is called from `main_experiment` (`benchmark_runner.py:312`,
    `:323`, `:345`) *before* `run_benchmark` and *before* `start_time` is set. Its
    runtime is a separate wall the user waits on per dataset (or per circuit with
    `--dynamic-grid`); it does not show up in `Elapsed Time (s)`. At 100×100+ grids the
    pre-vectorization Python double-loop made this wall block for a very long time —
    that is the wall that turned the 10k-qubit run from "doesn't start in any
    reasonable time" into "runs".

When numpy helps:

- `12a7f7f` (a) is load-bearing for the reported compile time at large n. The Pandas
  DataFrame it removed grows as n×(n−1)/2 rows; at 10k qubits that's ~50M rows.
- `12a7f7f` (b) is load-bearing for whether the layout-sampling pre-step finishes at
  all on big grids. It is *not* visible in `Elapsed Time (s)`.
- `9739ce5` was reported as a 12.49 s → 8.44 s (1.48×) speedup on the 1000-qubit /
  1500-CZ 3-regular graph in its commit message. The original-session CSVs that
  produced those numbers are preserved at:
  - `D:/Quantum/Qiskit/test_1k/results/rand3reg1k_ladder_rint2/rand3reg1k_ladder_4_CoM_subset.csv` — pre-numpy: `Elapsed Time (s) = 12.489402770996094`
  - `D:/Quantum/Qiskit/test_1k/results/rand3reg1k_vec_ladder_rint2/rand3reg1k_vec_ladder_4_CoM_subset.csv` — after `9739ce5`: `Elapsed Time (s) = 8.437162399291992`
  - `D:/Quantum/Qiskit/test_1k/results/rand3reg1k_sparse_ladder_rint2/rand3reg1k_sparse_ladder_4_CoM_subset.csv` — after `12a7f7f`: `Elapsed Time (s) = 0.6975059509277344`

  All three CSVs are byte-identical on every algorithm metric (move ops 3294,
  total distance 85057.69, fidelity 0.7567, etc.) — confirming both commits are
  pure speedups with no algorithm drift. Stacked savings from raw baseline are
  12.49 s → 0.70 s, i.e. **17.9× cumulative**, with the sparse-schedule commit
  doing 12.1× of that.

  Re-running these same circuits today produces near-identical *algorithm*
  output but different *timing* (today's pre-numpy v4 on the same circuit took
  9.95 s instead of 12.49 s — likely a faster CPU state or different turbo
  / thermal conditions). The original CSVs above are the authoritative record
  of the commit's claim; my contemporaneous re-runs do not refute them.

- On today's small-circuit benchmarks (5-101 qubit QFT and 200/500/1000-qubit
  3-regular under variant 8 + dynamic grid) the Hungarian-numpy commit no
  longer surfaces a clean win above noise — the bottleneck has moved elsewhere
  (see "Remaining hot paths" below).

When numpy does not help, or hurts:

- At 5–101 qubit circuits (current `filtered_qft_step5` and `Q_Tetris` benchmarks),
  the Hungarian cost matrices per timestep are tiny (single-digit to low-hundreds of
  cells). Numpy's per-call setup cost (array construction, four broadcast
  intermediates per `_pairwise_dist` call) exceeds the savings. Measured ratio
  `no-numpy / numpy` is 0.78–1.06 across the suite — broadly noise band with a slight
  lean toward the Python loop.
- On the current post-`12a7f7f` baseline a 1000-qubit 3-regular run completes in
  ~1 s end-to-end, so even the Hungarian-numpy regime its commit was tuned for no
  longer surfaces visibly: the bottleneck moved elsewhere (see "Remaining hot
  paths" below).

For a reproducible comparison see the crossover plot and CSV at
`D:/Quantum/Qiskit/plots_numpy/crossover*` and the per-dataset overlays in
`D:/Quantum/Qiskit/plots_numpy/overlay/`. The clean "without Hungarian numpy"
baseline lives on the `claude-no-hung-numpy` branch (commit `9739ce5` reverted, nothing
else changed).


## Verifying generated instruction logs

`verify_instructions.py` (kept outside the repo at `D:/Quantum/Qiskit/test_10k/`)
audits a `*_instructions.txt` log produced by `benchmark_runner.py`. It checks:

- positions stay inside the grid;
- positions are unique per timestep;
- every SHUTTLE moves the qubit from the expected source to the stated target;
- every emitted CZ pair has Euclidean distance `≤ r_int`;
- active-vs-active blockade: no two pairs firing at the same EXECUTE are within
  `r_blk` via `is_slot_compatible` slot-matching (matches DasAtom's blockade model;
  see `dasatom/DasAtom-main/DasAtom_fun.py::check_intersect_ver2`).

`--strict` adds active-vs-idle blockade enforcement (which DasAtom does not enforce
either).

Run:

```powershell
python D:\Quantum\Qiskit\test_10k\verify_instructions.py --logs <dir of *_instructions.txt> [--strict]
```

Both the 10k v4 and v8 instruction logs from this session pass in default mode.


## Remaining hot paths (next-optimization targets)

Based on the 10k v4 profile saved at `D:/Quantum/Qiskit/test_10k/profile_10k_v4.pstats`
(captured pre-numpy-commits — so the Hungarian cost-matrix entries are no longer
representative; everything else still is):

- `generate_safe_shuttle_instructions` (Dijkstra path planning per shuttle move) —
  builds a NetworkX `Graph` per call, very large `add_edge` cost. Candidate: replace
  with a custom adjacency-dict or `scipy.sparse.csgraph.dijkstra` against a precomputed
  grid sparsity pattern.
- `_pick_idle_position` — repeats nearly identical queries across consecutive
  timesteps. Candidate: memoize per `(occupied_set_hash, partner_pos)`.
- `compatible_2D` — called inside tight loops, easy SIMD candidate.
- `networkx.add_edge` — ~108M calls in the captured profile. Either build the graph
  once and reuse, or skip NetworkX entirely.

These dominate at ≥1000 qubits; sub-100-qubit runs do not see them.
