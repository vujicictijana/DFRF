#  Federated Learning Framework Based on Random Forests

Each client trains its own Random Forest (RF) on its local data, and only the trained decision trees are shared, never the raw data. The framework supports two ways of combining the local models into one global RF:

- **Centralized federated RF (FRF):** a central server collects the trees from all clients and selects the best ones by validation accuracy, either from all trees together (`Global`) or from each client separately (`Per-RF`).
- **Decentralized federated RF (DFRF):** there is no central server. The model is passed from peer to peer in a sequence. Each peer adds its own trees to the received model, keeps the best subset on its validation data, and forwards the result to the next peer.

Both approaches are evaluated against a centralized RF trained on all pooled data and against local RFs trained on each client alone. The datasets are six network intrusion detection datasets (KDD99, NSL-KDD, UNSW-NB15, CIC-IDS-2017, Westermo and 5G-NIDD) for attack detection (normal vs. attack), plus binary synthetic and standard benchmark datasets.

## Repository structure

```
├── RandomForest.py      # Core library: RF, metrics, merging methods
├── NIDS/                # Experiments 1–4 on the six intrusion detection datasets
├── Synthetic_Toy/       # Experiments 1–4 on synthetic and toy datasets, with different numbers of clients
├── data/                # Pre-processing of the intrusion detection datasets (used by NIDS/)
└── old/                 # Earlier notebooks with manual parameters (kept for reference)
```

`NIDS/` and `Synthetic_Toy/` each have their own README with instructions. In both folders, every notebook loops over all datasets, and Experiments 2–4 read the RF parameters from Experiment 1 automatically. Finished runs are skipped, so the notebooks can be stopped and restarted.

### Main classes in `RandomForest.py`
- `RandomForest`: an RF built from scikit-learn decision trees, with simple voting (`SV`) or weighted voting (`WV`).
- `FederatedLearning`: merges client RFs into one global RF.
  - `mergeMethod1`–`4`: the four merging strategies (`S_DTs_A_All`, `S_DTs_WA_All`, `S_DTs_A`, `S_DTs_WA`).
  - `decentralized()`: merges clients one by one (used in Exp. 4).

`NIDS/` and `Synthetic_Toy/` contain identical copies of `RandomForest.py`, so each folder runs on its own.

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

## Data

The pre-processing notebooks are in `data/` (run them from `data/`). They create `data/<dataset>_subsets.pbz2`, which are the input of `NIDS/`. The files for KDD, NSL-KDD, UNSW-NB15, Westermo and 5G-NIDD are included.

**Not included in the repository** (too large for GitHub):
- `data/cic_ids_2017_subsets.pbz2`: create it by running `data/CIC-IDS-2017.ipynb`.
- `data/folder_with_raw_data/`: download the raw datasets from their official websites and put the CSV files in this folder before running the pre-processing notebooks.

## Datasets and client split

| Dataset | Clients defined by | No. of clients |
|---|---|---|
| KDD | protocol | 3 |
| NSL-KDD | protocol | 3 |
| UNSW-NB15 | service | 6 |
| CIC-IDS-2017 | destination port | 14 |
| Westermo | network segment | 3 |
| 5G-NIDD | protocol | 3 |

## Related work

Markovic, T., Vannella, F., Diego, F., Elbamby, M., Alvare, F., & Kanta, A. (2026). Decentralized Federated Random Forests for Network Intrusion Detection. *European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases (ECML PKDD)*. Springer.

Markovic, T., Leon, M., Buffoni, D., & Punnekkat, S. (2022). [Random forest based on federated learning for intrusion detection](https://link.springer.com/chapter/10.1007/978-3-031-08333-4_11). *AIAI 2022*, 132–144.

Markovic, T., Leon, M., Buffoni, D., & Punnekkat, S. (2024). [Random forest with differential privacy in federated learning framework for network attack detection and classification](https://link.springer.com/article/10.1007/s10489-024-05589-6). *Applied Intelligence*.

License: GNU GPL v3 (see `LICENSE`).
