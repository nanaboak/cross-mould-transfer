# Cross-mould transfer of quality prediction models in injection moulding

Code for the paper

> Boakye PN, Hafizh H, Lohar P, Abdul Majeed APP. *Benchmarking Cross-Mould Transferability of Quality Prediction Models in Injection Moulding: A Zero-Shot and Few-Shot Study.* Journal of Manufacturing Systems (submitted).

Kolmogorov-Arnold networks (KAN) and multilayer perceptrons (MLP) are trained on one mould (A) to predict gear diameter, solution viscosity and tensile force from process data. The frozen models are then applied to three further, nominally identical moulds (B, C, D) without new labels (zero-shot) and with 5, 10 or 20 labelled shots (few-shot). Each transfer is judged against two references of mould A: unseen shots from the same production runs and production periods withheld from training.

## Contents

| File | Stage | What it does |
|---|---|---|
| `run_pipeline.py` | – | Runs all stages, or one, and collects tables and figures |
| `p7_common.py` | – | Data preparation, KAN and MLP ensembles, grid coverage, statistics |
| `P7_Train_MouldA.py` | 1 | Nested shot-grouped CV, feature selection and final ensembles on mould A |
| `P7_Test_CrossMould.py` | 2 | Zero-shot test on moulds B, C and D, shift analysis, controlled shift sweep |
| `P7_FewShot.py` | 3 | Offset calibration and L2-SP fine-tuning with 5, 10 and 20 labelled shots |
| `P7_TemporalReference.py` | 4 | Shot, day and period splits of mould A and the period limit |
| `P7_Compare_FeatureSets.py` | 5 | Tables 1 and 3–8 and Figs. 1–3 and 5–10 of the paper |



## Data

The production data belong to the industrial partner and are not included. They are available from the corresponding author on reasonable request. See `data/README.md` for the file names and columns the code expects.

## Installation

Python 3.10 or newer.

```
pip install -r requirements.txt
```

Everything runs on the CPU. No GPU is needed.

## Usage

```
python run_pipeline.py check --folder path/to/data      # check the data files
python run_pipeline.py --folder path/to/data --jobs 4   # all five stages
python run_pipeline.py fewshot --folder path/to/data    # a single stage
```

For a quick trial on one characteristic and one feature space:

```
python run_pipeline.py --folder path/to/data --chars Viscosity --spaces raw --draws 2
```

The full study takes several hours on a desktop computer. Finished work is checkpointed, so an interrupted run continues where it stopped. Seeds are fixed, so the results do not depend on `--jobs`.

Results are written to `path/to/data/P7_outputs/`:

- `Tables/` – csv files named after the tables of the paper
- `Figures/` – png (300 dpi) and pdf files named after the figures of the paper
- `P7_Results/` – intermediate results of every stage, including the frozen model bundles
- `Paper7_pipeline.log` – the run log



## Citation

If you use this code, please cite the paper above (see `CITATION.cff`).

## Licence

MIT, see `LICENSE`.
