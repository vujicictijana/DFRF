# DFRF – additional experiments on synthetic datasets

The four experiments of the paper on four synthetic binary datasets, with up to 50 peers (called *clients* in the code). **These experiments are not reported in the paper**; they show the behaviour of the methods on controlled IID data with many peers. The folder is self-contained; `RandomForest.py` is the same as in the root folder.

**Status of the results:** Experiments 1, 2 and 4 are complete. Experiment 3 has to be run again with the current code (it now also saves the validation curve, see below); the older Experiment 3 results without it are kept as `exp3_results_test_only.csv` when `Experiment3` is run.

## Datasets and clients

| Dataset | Instances | Class 1 | Numbers of clients K |
|---|---|---|---|
| `syn_small_bal` | 5,000 | 50 % | 2, 5, 10 |
| `syn_small_imbal` | 5,000 | 30 % | 2, 5, 10 |
| `syn_big_bal` | 50,000 | 50 % | 2, 5, 10, 20, 50 |
| `syn_big_imbal` | 50,000 | 30 % | 2, 5, 10, 20, 50 |

- **Normalisation:** all features are min-max normalised to [0, 1].
- **Split:** each dataset gets one fixed 70 / 10 / 20 % train / validation / test split.
- **Clients:** for every K, the train, validation and test parts are divided among the clients **randomly, equally and stratified (IID)**. Every client gets the same number of instances (± 1) and the same class ratio. `data/clients_table.csv` shows the sizes per client.
- **Generation:** scikit-learn `make_classification` with 20 features (2 informative, 2 redundant) and `random_state = 42`. The prepared data (`data/*.pbz2`) is included.

**Datasets, K values and the number of runs are set in one place: `common.py`.** To add a dataset or a K, change `DATASETS` there.

## Files

```
├── common.py                         # Settings (datasets, K, runs, paths) and helper functions
├── RandomForest.py                   # Same as in the root folder
├── `DataPreparation.ipynb`             # Generates the data and creates the split and the client divisions → data/
├── Experiment1.ipynb                 # Exp. 1 – centralized RF (CRF): selection of the RF configuration
├── Experiment1_CreateResults.ipynb   #   → Experiments 1/best_params.csv (used by Exp. 2–4)
├── Experiment2.ipynb                 # Exp. 2 – local RFs (LRF): an independent RF per client
├── Experiment2_CreateResults.ipynb
├── Experiment3.ipynb                 # Exp. 3 – centralized federated RF (FRF): 4 aggregation methods
├── Experiment3_CreateResults.ipynb
├── Experiment4.ipynb                 # Exp. 4 – decentralized federated RF (DFRF): sequential aggregation
└── Experiment4_CreateResults.ipynb
```

## How to run

Run the notebooks **from this folder, in this order**:

1. `DataPreparation`
2. `Experiment1` → `Experiment1_CreateResults`
3. `Experiment2` → `Experiment2_CreateResults`
4. `Experiment3` → `Experiment3_CreateResults`
5. `Experiment4` → `Experiment4_CreateResults`

- **No parameters to set by hand.** Every notebook loops over all datasets and all K. Experiments 2–4 read the RF configuration (number of trees, criterion, ensemble method) from `Experiments 1/best_params.csv`.
- **Running only some datasets:** change `datasets = list(C.DATASETS)` at the top of a notebook, e.g. `datasets = ["syn_small_bal"]`.
- **Stopping and restarting:** every run is saved as soon as it finishes, and finished runs are skipped.
- **Outputs** are written directly to `Experiments N/<dataset>/K<K>/`, where the next step reads them. Only the summaries and plots are uploaded to the repository (see `.gitignore`).

## Experiments

| Exp. | What it does | Main output |
|---|---|---|
| 1 | Centralized RF: {gini, entropy} × {SV, WV} × 1, 3, …, 99 trees, 5 runs. Runs once per dataset, because the configuration does not depend on K. | `Experiments 1/best_params.csv`, `summary.csv`, validation plots |
| 2 | One RF per client. **2.1:** tested on the client's own test data. **2.2:** tested on the whole test set. | `Experiments 2/summary.csv`, accuracy / F1 vs. K plots |
| 3 | Client RFs merged with `A_All`, `WA_All`, `A`, `WA` (= `mergeMethod1–4`), for every possible number of trees, evaluated on the validation and on the test set. | `Experiments 3/summary_validation.csv`, `summary.csv`, accuracy vs. number of trees |
| 4 | `FederatedLearning.decentralized` with orderings 4.1 (size), 4.2 (share of class 1) and 4.3 (random). | `Experiments 4/summary.csv`, accuracy per merging step, `Experiments 4/fig_exp4_synthetic.tex` |

**Validation set and measures.** All decisions use the accuracy on the common validation set: the configuration in Exp. 1, the ranking of the trees (A / WA) and the WV weights in Exp. 3 and 4, and the number of trees in Exp. 3 and 4. The weighted F1 (`f1_score(average="weighted")`) is reported next to accuracy in all summaries.

**Experiment 3.** `summary_validation.csv` selects, in every run, the number of trees with the highest validation accuracy (the same as DFRF; these are the FRF results in the paper). `summary.csv` reports the number of trees with the highest mean test accuracy (an upper bound). The trees and the voting are the same as in `FederatedLearning.mergeMethod1–4` + `predict`, but every tree predicts the data only once and the votes are added tree by tree (`common.merged_curve`), which makes every number of trees feasible.

**Experiment 4 and IID clients:** with the IID split all clients have the same size and class ratio, so the three orderings give practically the same results.

## Running time

Experiment 1 is the slowest step: for the 50,000-instance datasets it takes several hours per dataset. The small datasets take minutes. Experiments 2–4 are much faster.

## Requirements

`numpy pandas scikit-learn matplotlib jupyter` (see the README in the root folder).
