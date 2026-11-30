# Attribution granularity and the fidelity of model explanations for physiological waveforms

Code and archived results for the study; the article itself is submitted
separately and is not part of this repository.

Repository: <https://github.com/ccartermices/attribution-granularity-fidelity>
(replace `OWNER` with the account the repository is published under, and point
the *Code availability* statement of the article at the same URL).

## The question

Attribution maps for waveform models are computed over units — windows, tokens,
patches — that are chosen *before* training and rarely reported. This repository
holds the code and archived results for a study that makes the unit the
experimental variable: on a benchmark whose generative factors are known and
whose exact Shapley values are computable, varying only the partition shows that
fidelity follows **alignment**, not resolution.

## What is here

```
bench/       the benchmark, the criteria, the external validation and the
             readout-substitution experiments (28 modules)
scripts/     waveform loading and feature extraction (2 modules)
paper/       table and figure rendering, Markdown-to-LaTeX conversion, and the
             number registry builder
data/        archived result tables (CSV) and the small derived artefacts
             needed to rebuild every number in the article
registry/    numbers.yaml (source of the clinical-figure registry) and the
             built numbers.json
figures/     the four rendered figures
reports/     the analysis reports whose numbers are harvested by the registry
```

## Reproduce the numbers (no raw waveforms required)

```bash
python bench/build_paper_registry.py
```

This rebuilds `paper/registry_paper.json` — **23,713 numbers**, each bound to the
result table or rendered table it came from. The build is deterministic: two runs
produce byte-identical output (`sha256` prefix `caec431371cb2c48`).

Every number in the article's body traces back into this file. To check that
yourself, pick any value and search for it:

```bash
python - <<'PY'
import json
reg = json.load(open("paper/registry_paper.json", encoding="utf-8"))
print(len(reg["entries"]), "numbers registered")
PY
```

The five table renderers can be run individually and print the exact table
text that goes into the article:

```bash
python bench/render_gen_tables.py        --print   # Table P1, P2
python bench/render_bounds_tables.py     --print   # Table P3, decomposition
python bench/render_faith_tables.py      --print
python bench/render_law_tables.py        --print
python bench/render_kladder_tables.py    --print
```

## Regenerating the experiments from raw data

The raw waveforms are **not** redistributed here — they are large and publicly
available (see *Data* below). With the raw data in `data/`, the experiments
regenerate with:

```bash
python bench/run_bench.py                 # benchmark + fidelity ladder
python bench/k_ladder.py                  # unit-count ladder, exact Shapley
python bench/faith_baselines.py           # deletion / insertion / ROAR / KAR / randomization
python bench/seed_sweep.py                # multi-seed robustness
python bench/external_validation.py --source all --seeds 0,1,2,3,4
python bench/readout_substitution.py      # readout and preprocessing substitution
python bench/mimic_residual_task.py       # MIMIC residual target is non-trivial
```

Each writes its result table into `data/`, so the registry rebuild picks up the
new values.

## Data

All recordings are public and are **not** redistributed here:

| Source | What it provides |
|---|---|
| Pulse Wave Database (PWDB) | radial, brachial, carotid and photoplethysmographic pulse; 3,833 single-cycle records per channel with ground-truth generative parameters |
| VitalDB | intraoperative arterial pressure; 2,052 waveform segments from 98 cases |
| MIMIC-III Waveform Database Matched Subset | ICU arterial pressure; 12,750 waveform segments from 425 patients |

The registry keeps only the small derived facts extracted from those
recordings, so every number in the article re-derives without a multi-gigabyte
download.

## Requirements

Python 3.10+ with `numpy`, `pandas`, `scipy`, `matplotlib`, `torch` (for the
neural baselines) and `pyyaml`. The LaTeX build additionally needs `pdflatex`
and `bibtex`.

## Citation

If you use this code or the archived results, please cite the article. The
analysis reports under `reports/` document how each figure and each number was
produced.

## License

Code and committed data are released under the MIT License; see `LICENSE`.
