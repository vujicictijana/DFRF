# DFRF – experiments on synthetic and toy datasets

The same four experiments as for the intrusion detection datasets, run on binary synthetic and toy (benchmark) datasets with different numbers of clients. It uses the same `RandomForest.py`. The folder is self-contained.

## Datasets and clients

| Dataset | Source | Instances | Class 1 | Numbers of clients K |
|---|---|---|---|---|
| `syn_small_bal` | `make_classification` | 5,000 | 50 % | 2, 5, 10 |
| `syn_small_imbal` | `make_classification` | 5,000 | 30 % | 2, 5, 10 |
| `syn_big_bal` | `make_classification` | 50,000 | 50 % | 2, 5, 10, 20, 50 |
| `syn_big_imbal` | `make_classification` | 50,000 | 30 % | 2, 5, 10, 20, 50 |
| `breast_cancer` | sklearn (1 = malignant) | 569 | 37 % | 2, 3 |
| `spambase` | OpenML (1 = spam) | 4,601 | 39 % | 2, 5, 10 |
| `adult` | OpenML (1 = income > 50K) | 48,842 | 24 % | 2, 5, 10, 20 |

- **Synthetic data:** 20 features, 2 informative, 2 redundant (same as DT_KNN), `random_state = 42`.
- **Adult:** `fnlwgt` and `education` are dropped. The other categorical features are one-hot encoded.
- **Normalisation:** all features are min-max normalised to [0, 1].
- **Split:** each dataset gets one fixed 70 / 10 / 20 % train / validation / test split.
- **Clients:** for every K, the train, validation and test parts are divided among the clients **randomly, equally and stratified (IID)**. Every client gets the same number of instances (± 1) and the same class ratio. `data/clients_table.csv` shows the sizes per client.

**Datasets, K values and the number of runs are set in one place: `common.py`.** To add a dataset or a K, change `DATASETS` there.

## Files

```
├── common.py                         # Settings (datasets, K, runs, paths) and helper functions
├── RandomForest.py                   # Same as in the IDS experiments (unchanged)
├── DataPreparation.ipynb             # Creates the data and the client divisions → data/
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

Run the notebooks **from this folder, in this order**:

1. `DataPreparation`
2. `Experiment1` → `Experiment1_CreateResults`
3. `Experiment2` → `Experiment2_CreateResults`
4. `Experiment3` → `Experiment3_CreateResults`
5. `Experiment4` → `Experiment4_CreateResults`

Things that work differently from the IDS notebooks:
- **No parameters to set by hand.** Every notebook loops over all datasets and all K. Experiments 2–4 read the RF parameters (number of trees, criterion, ensemble method) automatically from `Experiments 1/best_params.csv`.
- **Running only some datasets:** change `datasets = list(C.DATASETS)` at the top of a notebook, e.g. `datasets = ["breast_cancer"]`.
- **Stopping and restarting:** every run is saved as soon as it finishes, and finished runs are skipped. A notebook can be stopped and started again at any time.
- **No files to move:** outputs are written directly to `Experiments N/<dataset>/K<K>/`, where the next step reads them.
- **Downloads:** Spambase and Adult are downloaded from OpenML the first time `DataPreparation` runs, so it needs internet. They are cached in `data/openml_cache/`.

## Experiments

| Exp. | What it does | Main output |
|---|---|---|
| 1 | Centralised RF: {gini, entropy} × {SV, WV} × 1, 3, …, 99 trees, 5 runs. Runs once per dataset, because the parameters do not depend on K. | `Experiments 1/best_params.csv`, `summary.csv`, validation plots |
| 2 | One RF per client. **2.1:** tested on the client's own test data. **2.2:** tested on the whole test set. | `Experiments 2/summary.csv`, accuracy vs. K plots, client models |
| 3 | Client RFs merged with `A_All`, `WA_All`, `A`, `WA` (= `mergeMethod1–4`), for every possible number of trees. Tested on the whole test set. | `Experiments 3/summary.csv`, accuracy vs. trees per K, best accuracy vs. K |
| 4 | `FederatedLearning.decentralized` with orderings 4.1 (size), 4.2 (share of class 1) and 4.3 (random). | `Experiments 4/summary.csv`, accuracy per merging step, final accuracy vs. K |

**Accuracy and F1:** all decisions use accuracy, as in the IDS experiments. These are the parameter selection in Exp. 1, the ordering of the trees in the merging methods (A / WA), the best number of trees in Exp. 3 and the tree selection in Exp. 4. The weighted F1 (`f1_score(average="weighted")`, as in `Statistics` in `RandomForest.py`) is reported next to accuracy in all summaries, with separate F1 plots.

**Experiment 3 implementation:** the trees and the voting are the same as in `FederatedLearning.mergeMethod1–4` + `predict`, but every tree predicts the test set only once and the votes are added tree by tree (`common.merged_accuracy_curve`). This makes every number of trees feasible, even for K = 50. It was checked against `FederatedLearning` (SV and WV, all 4 methods) and gives identical accuracies.

**Experiment 4 and IID clients:** with the IID split all clients have the same size and class ratio, so the three orderings give practically the same results. To save time, set `options = ["4.3"]` in `Experiment4`.

## Running time

Experiment 1 is by far the slowest step. For the 50,000-instance datasets, it trains 50 RFs (2,500 trees) for every criterion × ensemble method × run. That is several hours per dataset, and Adult is the slowest. The small datasets take minutes. Experiments 2–4 are much faster.

## Requirements

Same as the IDS experiments: `numpy pandas scikit-learn matplotlib pyenchant jupyter`.
