# DFRF – experiments on the NIDS datasets (binary)

The four experiments of the paper on the six network intrusion detection (NIDS) datasets, for attack detection (normal vs. attack). The peers (called *clients* in the code) are defined by the value of a network feature, so their data distributions are different (non-IID). `../NIDS_Multiclass` contains the same experiments with a multiclass target. `RandomForest.py` is the same as in the root folder.

## Datasets and clients

| Dataset | Clients defined by | No. of clients |
|---|---|---|
| `kdd` | protocol | 3 |
| `nsl_kdd` | protocol | 3 |
| `unsw_nb15` | service | 6 |
| `cic_ids_2017` | destination port | 14 |
| `westermo` | network segment | 3 |
| `5G-NIDD` | protocol | 3 |

The pre-processing notebooks are in `data/` (`KDD.ipynb`, `NSL-KDD.ipynb`, …; run them from that folder, with the raw CSV files in `data/folder_with_raw_data/`). They create `data/<dataset>_subsets.pbz2`, the input of the experiments. These files are included for all datasets except CIC-IDS-2017, which is over GitHub's 100 MB limit (create it with `data/CIC-IDS-2017.ipynb`). Datasets and settings are in `common.py`.

## Files

```
├── data/                             # Pre-processing notebooks, <dataset>_subsets.pbz2,
│                                     #   and the fixed split and clients (<dataset>_split / _clients.pbz2, created by DataPreparation)
├── common.py                         # Settings (datasets, runs, paths) and helper functions
├── RandomForest.py                   # Same as in the root folder
├── DataPreparation.ipynb             # Fixed 70 / 10 / 20 % split + clients → data/
├── Experiment1.ipynb                 # Exp. 1 – centralized RF (CRF): selection of the RF configuration
├── Experiment1_CreateResults.ipynb   #   → Experiments 1/best_params.csv (used by Exp. 2–4)
├── Experiment2.ipynb                 # Exp. 2 – local RFs (LRF): an independent RF per client
├── Experiment2_CreateResults.ipynb
├── Experiment3.ipynb                 # Exp. 3 – centralized federated RF (FRF): 4 aggregation methods
├── Experiment3_CreateResults.ipynb
├── Experiment4.ipynb                 # Exp. 4 – decentralized federated RF (DFRF): sequential aggregation
├── Experiment4_CreateResults.ipynb
└── ImportPreviousResults.ipynb       # Only used once, to convert the results of the earlier version of the code (not needed)
```

## How to run

Run the notebooks **from this folder, in this order**:

`DataPreparation` → `Experiment1` → `Experiment1_CreateResults` → `Experiment2` → `Experiment2_CreateResults` → `Experiment3` → `Experiment3_CreateResults` → `Experiment4` → `Experiment4_CreateResults`.

- **Running only some datasets:** change `datasets = list(C.DATASETS)` at the top of a notebook.
- **Stopping and restarting:** every run is saved as soon as it finishes, and finished runs are skipped.
- **Outputs** go directly to `Experiments N/<dataset>/`. Only the summaries and plots are uploaded to the repository (see `.gitignore`).
- **Running time:** CIC-IDS-2017 and 5G-NIDD are by far the largest datasets and take the longest in every experiment.

`ImportPreviousResults` converted the split, Experiment 1 and Experiment 2 of the earlier version of the code (`RF_FL-main`) into this format, so that they did not have to be run again. It was checked that the converted split is identical to the one created by `DataPreparation`, and that re-running the experiments gives identical results. It is not needed to reproduce the results.

## Experiments

| Exp. | What it does | Main output |
|---|---|---|
| 1 | Centralized RF: {gini, entropy} × {SV, WV} × 1, 3, …, 99 trees, 5 runs | `Experiments 1/best_params.csv`, `summary.csv` |
| 2 | One RF per client, tested on the client's own test data (2.1) and on the whole test set (2.2) | `Experiments 2/summary.csv` |
| 3 | Client RFs merged with `A_All`, `WA_All`, `A`, `WA` (= `mergeMethod1–4`), for every number of trees, evaluated on the validation and on the test set | `Experiments 3/summary_validation.csv`, `summary.csv` |
| 4 | `FederatedLearning.decentralized` with orderings 4.1 (size), 4.2 (share of attacks) and 4.3 (random) | `Experiments 4/summary.csv`, accuracy per merging step |

**Validation set and measures.** All decisions use the accuracy on the common validation set: the configuration in Exp. 1, the ranking of the trees (A / WA) and the WV weights in Exp. 3 and 4, and the number of trees in Exp. 3 and 4. The weighted F1 (as `Statistics.f1` in `RandomForest.py`) is reported next to accuracy.

**Experiment 3.** `summary_validation.csv` selects, in every run, the number of trees with the highest validation accuracy (the same as DFRF; these are the FRF results in the paper). `summary.csv` reports the number of trees with the highest mean test accuracy (an upper bound).

**Parameter ties:** if several configurations have the same validation accuracy, `Experiment1_CreateResults` takes the one with the fewest trees.

**Standard deviations** are sample standard deviations (pandas, `ddof=1`).

## Requirements

`numpy pandas scikit-learn matplotlib jupyter` (see the README in the root folder).
