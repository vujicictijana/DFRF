#  Federated Learning Framework Based on Random Forests

Each client trains its own Random Forest (RF) on its local data, and only the trained decision trees are shared, never the raw data. The framework supports two ways of combining the local models into one global RF:

- **Centralized federated RF (FRF):** a central server collects the trees from all clients and selects the best ones by validation accuracy, either from all trees together (`Global`) or from each client separately (`Per-RF`).
- **Decentralized federated RF (DFRF):** there is no central server. The model is passed from peer to peer in a sequence. Each peer adds its own trees to the received model, keeps the best subset on its validation data, and forwards the result to the next peer.

Both approaches are evaluated against a centralized RF trained on all pooled data and against local RFs trained on each client alone. The datasets are six network intrusion detection datasets (KDD99, NSL-KDD, UNSW-NB15, CIC-IDS-2017, Westermo and 5G-NIDD) for attack detection (normal vs. attack), plus binary synthetic and standard benchmark datasets, and standard multiclass datasets.

## Repository structure

```
├── RandomForest.py      # Core library: RF, metrics, merging methods
├── NIDS/                # Experiments 1–4 on the six intrusion detection datasets
│   └── data/            #   pre-processing notebooks and pre-processed data
├── NIDS_Multiclass/     # The same NIDS experiments with the multiclass target (attack classification)
├── Synthetic_Toy/       # Experiments 1–4 on synthetic and standard datasets, with different numbers of clients
├── Standard_Multiclass/ # Experiments 1–4 on standard multiclass datasets (Iris, Wine, Digits)
└── old/                 # Earlier notebooks with manual parameters (kept for reference)
```

`NIDS/`, `NIDS_Multiclass/`, `Synthetic_Toy/` and `Standard_Multiclass/` each have their own README with instructions. In all of them, every notebook loops over all datasets, and Experiments 2–4 read the RF parameters from Experiment 1 automatically. Finished runs are skipped, so the notebooks can be stopped and restarted.

### Main classes in `RandomForest.py`
- `RandomForest`: an RF built from scikit-learn decision trees, with simple voting (`SV`) or weighted voting (`WV`).
- `FederatedLearning`: merges client RFs into one global RF.
  - `mergeMethod1`–`4`: the four merging strategies (`S_DTs_A_All`, `S_DTs_WA_All`, `S_DTs_A`, `S_DTs_WA`).
  - `decentralized()`: merges clients one by one (used in Exp. 4).

`NIDS/`, `NIDS_Multiclass/`, `Synthetic_Toy/` and `Standard_Multiclass/` contain identical copies of `RandomForest.py`, so each folder runs on its own.

## The four experiments

| Exp. | What it does |
|---|---|
| 1 | Centralised RF: selects the number of trees, the split criterion (gini / entropy) and the ensemble method (SV / WV) on the validation set |
| 2 | One independent RF per client, tested on the client's own data and on the whole test set |
| 3 | Global RF from the client RFs with the four merging methods, for every number of trees |
| 4 | Decentralised merging: clients are added one by one, ordered by size, by share of attacks or randomly |

## Requirements

Python 3 and Jupyter:

```bash
pip install numpy pandas scikit-learn matplotlib pyenchant jupyter
```

`pyenchant` needs the Enchant system library (`brew install enchant` on macOS). It is only used by an unused experimental method, so you can also comment out `import enchant` in `RandomForest.py`.

## Datasets

The datasets are split into four groups: three binary groups (class 0 vs. class 1), as in the paper, and a multiclass group. Every dataset gets one fixed 70 / 10 / 20 % train / validation / test split.

### Synthetic datasets (`Synthetic_Toy/`)

Generated with scikit-learn `make_classification` (20 features, 2 informative, 2 redundant). The data is divided among $K$ clients randomly, in equal and stratified parts.

| Dataset | Instances | Features | Clients $K$ | % positive |
|---|---|---|---|---|
| Small balance | 5 000 | 20 | 2, 5, 10 | 50 |
| Small imbalance | 5 000 | 20 | 2, 5, 10 | 30 |
| Big balance | 50 000 | 20 | 2, 5, 10, 20, 50 | 50 |
| Big imbalance | 50 000 | 20 | 2, 5, 10, 20, 50 | 30 |

### Standard datasets (`Synthetic_Toy/`)

Divided among $K$ clients in the same way as the synthetic datasets. Spambase and Adult are downloaded from OpenML the first time `Synthetic_Toy/DataPreparation` runs.

| Dataset | Positive class | Instances | Features | Clients $K$ | % positive |
|---|---|---|---|---|---|
| Breast Cancer | malignant | 569 | 30 | 2, 3 | 37.3 |
| Spambase | spam | 4 601 | 57 | 2, 5, 10 | 39.4 |
| Adult | income > 50K | 48 842 | 14 (95 after one-hot encoding) | 2, 5, 10, 20 | 23.9 |

### Standard multiclass datasets (`Standard_Multiclass/`)

From scikit-learn, divided among $K$ clients in the same way as the synthetic and standard datasets (the 70 / 10 / 20 % split is also stratified by class).

| Dataset | Instances | Features | Classes | Clients $K$ |
|---|---|---|---|---|
| Iris | 150 | 4 | 3 | 2, 3 |
| Wine | 178 | 13 | 3 | 2, 3 |
| Digits | 1 797 | 64 | 10 | 2, 5, 10 |

### Network intrusion detection (NIDS) datasets (`NIDS/`)

Attack detection: normal traffic is class 0 and every attack is class 1. The clients are defined by the value of one feature, so their data distributions are different (non-IID).

| Dataset | Clients defined by | No. of clients | % attacks |
|---|---|---|---|
| KDD99 | protocol | 3 | 80.3 |
| NSL-KDD | protocol | 3 | 46.4 |
| UNSW-NB15 | service | 6 | 53.7 |
| CIC-IDS-2017 | destination port | 14 | 25.9 |
| Westermo | network segment | 3 | 24.6 |
| 5G-NIDD | protocol | 3 | 60.9 |

The pre-processing notebooks are in `NIDS/data/` (run them from that folder). They create `NIDS/data/<dataset>_subsets.pbz2`, which are the input of the NIDS experiments. The files for KDD99, NSL-KDD, UNSW-NB15, Westermo and 5G-NIDD are included.

**Not included in the repository** (too large for GitHub):
- `NIDS/data/cic_ids_2017_subsets.pbz2`: create it by running `NIDS/data/CIC-IDS-2017.ipynb`.
- `NIDS/data/folder_with_raw_data/`: download the raw datasets from their official websites and put the CSV files in this folder before running the pre-processing notebooks.

## Related work

Markovic, T., Vannella, F., Diego, F., Elbamby, M., Alvare, F., & Kanta, A. (2026). Decentralized Federated Random Forests for Network Intrusion Detection. *European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases (ECML PKDD)*. Springer.

Markovic, T., Leon, M., Buffoni, D., & Punnekkat, S. (2022). [Random forest based on federated learning for intrusion detection](https://link.springer.com/chapter/10.1007/978-3-031-08333-4_11). *AIAI 2022*, 132–144.

Markovic, T., Leon, M., Buffoni, D., & Punnekkat, S. (2024). [Random forest with differential privacy in federated learning framework for network attack detection and classification](https://link.springer.com/article/10.1007/s10489-024-05589-6). *Applied Intelligence*.

License: GNU GPL v3 (see `LICENSE`).
