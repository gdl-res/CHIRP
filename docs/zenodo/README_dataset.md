# CHIRP: simulated forest acoustic surveys by static stations, UAVs and UGVs

Simulation outputs, analysis tables, figures and source code behind the
comparison of three forest acoustic-monitoring architectures: static acoustic
stations, unmanned aerial vehicles (UAVs) and unmanned ground vehicles (UGVs).

All data in this deposit are **synthetic**. They were produced by the
`forest-acoustics` simulator, which runs a forest environment, animal occurrence,
call emission, acoustic propagation and platform observation as one coupled
generative process. The deposit contains no field recordings, animal locations
or other observational data.

<!-- TODO(owner): add the citation and DOI of the associated article once available. -->

## Contents

| File | What it holds |
|---|---|
| `CHIRP_simulation_results_paper_v1.zip` | Raw outputs of the `paper_v1` experiment programme: 20 batches, 2,040 scenario cells, 62,160 Monte Carlo replications (61,328 completed, 832 operationally infeasible, 0 failed). |
| `CHIRP_analysis_paper_v1.zip` | Analysis tables derived from the raw outputs (`data/*.csv`), supplementary tables S1–S12 (`tables/`, CSV and LaTeX), the analysis plan, quality-control record (52/52 checks passed), results summary and per-batch run manifest. |
| `CHIRP_manuscript_figures.zip` | The figures that appear in the manuscript (PDF, SVG, PNG), with the exact values plotted in each one (`figures/paper_v2/data/*.csv`). `figures/FIGURE_MAP.csv` maps manuscript figure numbers to files, and `figures/paper_v2/figure_validation_report.txt` records the anchor checks run before drawing. |
| `{{SOURCE_ARCHIVE}}` | Source code of the simulator, the experiment configurations, the analysis and figure scripts, the tests and the documentation, at commit `{{GIT_COMMIT}}`. No results or figures; those are in the archives above. |
| `FILE_INVENTORY.csv` | Every file inside every archive, with its size and SHA-256. |
| `SHA256SUMS.txt` | SHA-256 of each top-level file. Verify with `sha256sum -c SHA256SUMS.txt`. |

## Experiment programme

Each batch is one experiment manifest (`configs/experiments/paper_*.yaml` in the
source archive), expanded into a factorial grid of scenario cells. Each cell is
run for a fixed number of seeded replications.

| Batch | Purpose | Cells | Reps/cell | Master seed |
|---|---|---:|---:|---:|
| `paper_b_comparison` | Core static / UAV / UGV / UGV-array comparison across context × attenuation × survey duration | 324 | 30 | 20260902 |
| `paper_c_reference`, `paper_c_mobile_reference`, `paper_c_static_mics` | Microphone-count ladder (sensor quality vs. mobility) | 32 / 32 / 160 | 30 | 20260902 |
| `paper_d_reference`, `paper_d_ugv_opportunity` | UGV waypoint allocation: spatial coverage vs. temporal replication | 24 / 324 | 30 | 20260902 |
| `paper_a_reference_d{1,7,30}`, `paper_a_attrition_d{1,7,30}`, `paper_a_refine_*` | Static-station attrition thresholds at 1-, 7- and 30-day surveys | 12–36 each | 30 | 20260903 |
| `paper_e_feasibility_stress` | Operational feasibility under stress | 48 | 50 | 20260903 |
| `paper_f_seed_stability` | Repeat of the core comparison on an independent master seed | 324 | 30 | 20260904 |
| `paper_g_disturbance` | Behavioural disturbance vs. acoustic masking | 216 | 30 | 20260903 |
| `paper_h_propagation` | Robustness of the platform ordering to the propagation formulation | 352 | 30 | 20260903 |

`analysis/paper_v1/run_manifest.csv` lists, for every batch, the git commit it
was run at, its master seed, wall-clock time and completed, infeasible and
failed counts. Batches were run at several commits as the programme progressed.
All of them are ancestors of the commit in the source archive.

## Manuscript figures

| Manuscript | File (under `figures/`) | Source batches |
|---|---|---|
| Figure 1 | conceptual illustration, not produced by this code | — |
| Figure 2 | `fig02ab_realization_and_sampling` | one seeded realisation (`scripts/figures/paper_v2/fig01_schematic.py`) |
| Figure 3 | `paper_v2/fig02_static_ugv_duration` | `paper_b_comparison` |
| Figure 4 | `paper_v2/fig04_space_time_allocation` (+ `_row` layout) | `paper_d_*` |
| Figure 5 | `paper_v2/fig06_deployability` | `paper_b_comparison`, `paper_e_feasibility_stress` |
| Figure 6 | `paper_v2/fig05_masking_behaviour` | `paper_g_disturbance` |
| Figure 7 | `chirp_figure08_qualitative_radars` | qualitative synthesis, no plotted data |
| Figure C1 | `paper_v2/figS3_tolerance_sensitivity` | `paper_b_comparison` |
| Figure D2 | `paper_v2/figS1_metric_saturation` | `paper_b_comparison` |
| Figure D3 | `paper_v2/figS5_route_policy` (+ `_row` layout) | `paper_d_*` |
| Figure D4 | `paper_v2/figS2_attrition_thresholds` | `paper_a_*` |
| Figure D5 | `paper_v2/figS7_propagation_robustness` (+ `_row` layout) | `paper_h_propagation` |

Results reported only in the text or tables (microphone inventory,
`paper_c_*`; master-seed robustness, `paper_f_seed_stability`) are in the
analysis tables and raw results.

## Layout of the raw results

```
results/paper_v1/<batch>/
  manifest.json                 experiment manifest, factors and levels as run
  resolved_manifest.yaml        fully resolved manifest
  checkpoint.json               completion state (batches are resumable)
  scenario_table.parquet        one row per scenario cell and its factor values
  replication_metrics.parquet   one row per replication × platform: ecological and operational metrics
  aggregated_metrics.parquet    per-cell summaries across replications
  platform_comparison.parquet   pairwise platform contrasts per cell
  failures.parquet              failed or infeasible runs with diagnostics (never silently dropped)
  cells/<scenario_id>/          per-cell outputs: resolved_config.yaml, manifest.json,
                                software_environment.txt and the per-cell parquet tables
```

The full column-level schema is documented in `docs/output_schema.md` in the
source archive. Two points matter when reading the tables:

- Group platforms on the manifest factor (`factor_platform`), not on the engine
  column `platform`. The engine column reports both UGV arms as `ugv`.
- Every row carries the scenario id, replication id, seed, platform, policy,
  budget type and simulator version, so it can be traced to its configuration.

Units are SI throughout (m, s, Hz, J, W). Sound levels are in dB, and
probabilities lie in [0, 1].

## Reproducing

Each archive keeps repository-relative paths (`results/paper_v1/`,
`analysis/paper_v1/`, `figures/`). Unpacking the data archives into the
unpacked source directory therefore restores the layout the scripts expect:

```bash
unzip {{SOURCE_ARCHIVE}} && cd CHIRP-*/
for z in ../CHIRP_simulation_results_paper_v1.zip ../CHIRP_analysis_paper_v1.zip ../CHIRP_manuscript_figures.zip; do unzip -q "$z"; done
```

Requires Python ≥ 3.11. Then:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q                                  # full test suite
python scripts/validate_paper_v1_manifests.py        # pre-flight manifest checks
forest-acoustics run-experiment configs/experiments/paper_b_comparison.yaml -j 8   # one batch
bash scripts/run_paper_v1.sh                         # the whole programme, in stage order
python scripts/analyze_paper_v1.py                   # rebuild analysis tables
python scripts/make_paper_v2_figures.py              # rebuild figures (checks anchors first)
```

Simulation is deterministic for a given code version, configuration and seed.
To check the analysis and figures without re-running roughly 60 hours of
simulation, run only the last two commands on the unpacked results. The versions of the software used for each cell are
recorded in `cells/<scenario_id>/software_environment.txt`.

The model, its assumptions and its verification are documented in the source
archive under `docs/` (`architecture.md`, `assumptions.md`,
`corrected_model_report.md`, `verification.md`, `reproducibility.md`) and in
`forest_robotic_acoustics_mathematical_model.pdf`.

## License

- **Data, analysis tables and figures** (`CHIRP_simulation_results_paper_v1.zip`,
  `CHIRP_analysis_paper_v1.zip`, `CHIRP_manuscript_figures.zip`, and this README):
  [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
  You may share and adapt them for any purpose, provided you give appropriate credit
  by citing this deposit.
- **Source code** (`{{SOURCE_ARCHIVE}}`):
  [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The full text
  is in `LICENSE` inside the archive.
