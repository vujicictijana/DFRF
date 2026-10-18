# DFRF – experiments on network intrusion detection (NIDS) datasets

The four experiments for attack detection (normal vs. attack) on the six NIDS datasets, in the same format as `../Synthetic_Toy`. Every notebook loops over all datasets, Experiments 2–4 read the RF parameters automatically, and finished runs are skipped. Uses the same `RandomForest.py`.

## Datasets and clients

| Dataset | Clients defined by | No. of clients |
|---|---|---|
| `kdd` | protocol | 3 |
| `nsl_kdd` | protocol | 3 |
| `unsw_nb15` | service | 6 |
| `cic_ids_2017` | destination port | 14 |
| `westermo` | network segment | 3 |
| `5G-NIDD` | protocol | 3 |

The pre-processed data is in `data/<dataset>_subsets.pbz2`, created by the pre-processing notebooks in `data/` (run them from that folder; the raw CSV files go to `data/folder_with_raw_data/`). Datasets and settings are in `common.py`.

## Files

```
├── data/                             # Pre-processing notebooks (KDD.ipynb, …), <dataset>_subsets.pbz2,
│                                     #   and the fixed split and clients (<dataset>_split / _clients.pbz2)
├── common.py                         # Settings (datasets, runs, paths) and helper functions
├── RandomForest.py                   # Same as in the IDS experiments (unchanged)
├── ImportPreviousResults.ipynb       # One-time import of the earlier results from ../../RF_FL-main
├── DataPreparation.ipynb             # Fixed 70/10/20 split + clients → data/ (not needed after the import)
├── Experiment1.ipynb                 # Exp. 1 – RF hyper-parameter selection (centralised)
├── Experiment1_CreateResults.ipynb   #   → Experiments 1/best_params.csv (used by Exp. 2–4)
├── Experiment2.ipynb                 # Exp. 2 – independent RF per client
├── Experiment2_CreateResults.ipynb
├── Experiment3.ipynb                 # Exp. 3 – global RF, 4 merging methods
├── Experiment3_CreateResults.ipynb
├── Experiment4.ipynb                 # Exp. 4 – decentralised (sequential) merging
└── Experiment4_CreateResults.ipynb
```

## How to run

Run the notebooks **from this folder, in this order**.

### Reusing the earlier results (recommended)

1. **`ImportPreviousResults`**: imports the split, Experiment 1, Experiment 2 and Experiment 4 from `RF_FL-main` (expected next to `RF_FL`; otherwise set `OLD_DIR`). Experiment 1 reads all the old RF models (about 17 GB), so this takes a few hours. It can be stopped and started again.
2. `Experiment1_CreateResults`
3. `Experiment2_CreateResults`. `Experiment2` itself has nothing left to do, because all runs are imported.
4. **`Experiment3`**, then `Experiment3_CreateResults`. Experiment 3 is not imported, because the old results have no F1 and come in two formats. Re-running it uses the imported Experiment 2 models, so it gives the same accuracies plus F1, and all 5 runs for CIC-IDS-2017 instead of 4.
5. `Experiment4_CreateResults`. `Experiment4` has nothing left to do, because all runs are imported.

### Running from scratch

`DataPreparation` → `Experiment1` → `Experiment1_CreateResults` → `Experiment2` → … → `Experiment4_CreateResults`.

Notes:
- **Running only some datasets:** change `datasets = list(C.DATASETS)` at the top of a notebook.
- **Stopping and restarting:** every run is saved as soon as it finishes, and finished runs are skipped.
- **No files to move:** outputs go directly to `Experiments N/<dataset>/`.

## What was checked

The import and the notebooks were tested on the real results of KDD, NSL-KDD and Westermo:
- **Split:** the imported split and the one from `DataPreparation` are identical.
- **Experiment 1:** the imported results give the same best parameters and accuracies as `Experiments 1/results/output_<ds>_AD.txt`.
- **Experiment 3:** the accuracies are identical to the old results for every method, run and number of trees (600 values for KDD).
- **Experiment 4:** re-running gives step-by-step identical results to the imported ones.

## Accuracy and F1

All decisions use accuracy, as in the IDS experiments: parameter selection, tree ordering (A / WA), the best number of trees, and the Exp. 4 tree selection. The weighted F1 (as `Statistics.f1` in `RandomForest.py`) is reported next to accuracy.

**Experiment 4:** the imported results have no F1, so `Experiments 4/summary.csv` shows it as empty for them. To get F1 for a dataset, delete `Experiments 4/<dataset>` and run `Experiment4` again. The accuracies come out identical. NSL-KDD with one ordering took about 2 minutes; the large datasets (CIC-IDS-2017, 5G-NIDD) take much longer.

**Parameter ties:** if several combinations have the same validation accuracy, `Experiment1_CreateResults` takes the one with the fewest trees. This reproduces the parameters used before, for example 15 trees, gini, WV for KDD. `Experiment2` checks that existing models match `best_params.csv`.

**Standard deviations** are sample std (pandas, `ddof=1`). The earlier IDS summaries used `np.std` (`ddof=0`), so the ± values are slightly larger than in the old `output_*.txt` files. The means are the same.

## Requirements

Same as the IDS experiments: `numpy pandas scikit-learn matplotlib pyenchant jupyter`.
