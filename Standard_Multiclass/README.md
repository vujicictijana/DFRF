# DFRF – experiments on standard multiclass datasets

The same four experiments as in `../Synthetic_Toy`, run on three standard **multiclass** datasets from scikit-learn, with different numbers of clients. It uses the same `RandomForest.py` (it already supports any number of classes). The folder is self-contained.

## Datasets and clients

| Dataset | Source | Instances | Features | Classes | Numbers of clients K |
|---|---|---|---|---|---|
| `iris` | `sklearn.datasets.load_iris` | 150 | 4 | 3 | 2, 3 |
| `wine` | `sklearn.datasets.load_wine` | 178 | 13 | 3 | 2, 3 |
| `digits` | `sklearn.datasets.load_digits` | 1,797 | 64 | 10 | 2, 5, 10 |

- **Normalisation:** all features are min-max normalised to [0, 1].
- **Split:** each dataset gets one fixed 70 / 10 / 20 % train / validation / test split, **stratified by class**. Unlike the binary datasets, the split is stratified because these datasets are small and have several classes; this way every class appears in the validation and test part of every client.
- **Clients:** for every K, the train, validation and test parts are divided among the clients **randomly, equally and stratified (IID)**, as in `../Synthetic_Toy`. `data/clients_table.csv` shows the sizes per client and the smallest number of instances of a class at a client (always at least 1).
- **No download needed:** the datasets come with scikit-learn.

**Datasets, K values and the number of runs are set in one place: `common.py`.** To add a dataset or a K, change `DATASETS` there (and `LOADERS` in `DataPreparation`).

## Files

```
├── common.py                         # Settings (datasets, K, runs, paths) and helper functions
├── RandomForest.py                   # Same as in the other folders (unchanged)
├── DataPreparation.ipynb             # Loads the data and creates the split and the client divisions → data/
├── Experiment1.ipynb                 # Exp. 1 – RF hyper-parameter selection (centralised)
├── Experiment1_CreateResults.ipynb   #   → Experiments 1/best_params.csv (used by Exp. 2–4)
├── Experiment2.ipynb                 # Exp. 2 – independent RF per client
├── Experiment2_CreateResults.ipynb
├── Experiment3.ipynb                 # Exp. 3 – global RF, 4 merging methods
├── Experiment3_CreateResults.ipynb
├── Experiment4.ipynb                 # Exp. 4 – decentralised (sequential) merging
└── Experiment4_CreateResults.ipynb   #   → also Experiments 4/fig_exp4_multiclass.tex (figure for the paper)
```

## How to run

Run the notebooks **from this folder, in this order**:

1. `DataPreparation`
2. `Experiment1` → `Experiment1_CreateResults`
3. `Experiment2` → `Experiment2_CreateResults`
4. `Experiment3` → `Experiment3_CreateResults`
5. `Experiment4` → `Experiment4_CreateResults`

As in `../Synthetic_Toy`: every notebook loops over all datasets and all K, Experiments 2–4 read the RF parameters automatically from `Experiments 1/best_params.csv`, finished runs are skipped (a notebook can be stopped and started again), and outputs are written directly to `Experiments N/<dataset>/K<K>/`. To run only some datasets, change `datasets = list(C.DATASETS)` at the top of a notebook.

## Experiments

The experiments, outputs, merging methods and measures are the same as in `../Synthetic_Toy` (see its README):

| Exp. | What it does |
|---|---|
| 1 | Centralised RF: {gini, entropy} × {SV, WV} × 1, 3, …, 99 trees, 5 runs |
| 2 | One RF per client, tested on the client's own test data (2.1) and on the whole test set (2.2) |
| 3 | Client RFs merged with `A_All`, `WA_All`, `A`, `WA` (= `mergeMethod1–4`), for every number of trees |
| 4 | `FederatedLearning.decentralized` with orderings 4.1 (size), 4.2 (share of class 1) and 4.3 (random) |

**Multiclass notes:**
- **Accuracy and F1:** all decisions use accuracy, as in the other experiments. The F1 is the weighted F1 over all classes (`f1_score(average="weighted")`). The `WA` measure (accuracy × mean per-class accuracy) and the weighted voting (`WV`) use the accuracy of every class.
- **Ordering 4.2:** `RandomForest.py` orders the clients by the share of class 1, as for the binary datasets. With the IID split all clients have the same size and class ratios, so the three orderings give practically the same results, as for the binary datasets.

## Running time

All three datasets are small: the whole pipeline takes under an hour (Experiment 1 takes about half an hour, most of it on Digits; Experiment 4 about 15 minutes).

## Requirements

Same as the other experiments: `numpy pandas scikit-learn matplotlib pyenchant jupyter`.
