# DFRF: Peer-to-Peer Decentralized Federated Learning Framework Based on Random Forests

This repository contains the code and the results of the experiments in the paper *Peer-to-Peer Decentralized Federated Learning Framework Based on Random Forests* (see [Citation](#citation)).

In Decentralized Federated Random Forests (DFRF), every peer trains a Random Forest (RF) on its local data, and only decision trees (DTs) are shared, never the raw data. There is no central server: the RF is propagated sequentially from peer to peer. Each peer merges the received RF with its own RF, keeps the best-performing DTs, and forwards the result to the next peer. The final model is obtained in a single pass through all peers.

DFRF is compared with three reference settings:

| Setting | Description | Experiment |
|---|---|---|
| Centralized RF (CRF) | One RF trained on the pooled training data of all peers | 1 |
| Local RFs (LRF) | Every peer trains its own RF, without collaboration | 2 |
| Centralized federated RF (FRF) | A central server collects the local RFs and selects the best DTs | 3 |
| Decentralized federated RF (DFRF) | Sequential peer-to-peer propagation (proposed framework) | 4 |

In the code, peers are called *clients*.

## Repository structure

```
├── RandomForest.py        # Core library: RF, SV / WV voting, merging methods, decentralized aggregation
├── Standard_Binary/       # Standard binary datasets (Breast Cancer, Spambase, Adult), IID peers
├── Standard_Multiclass/   # Standard multiclass datasets (Iris, Wine, Digits), IID peers
├── NIDS/                  # Six network intrusion detection (NIDS) datasets, binary (attack detection), non-IID peers
├── NIDS_Multiclass/       # The same NIDS datasets, multiclass (attack classification)
├── Synthetic/             # Additional experiments on four synthetic binary datasets (not reported in the paper)
└── old/                   # Notebooks of the earlier version of the code (kept for reference only)
```

Every experiment folder is self-contained: it has its own copy of `RandomForest.py` (identical to the one in the root folder), a `common.py` with all settings (datasets, numbers of peers, number of runs, paths), its own README, and the notebooks:

```
DataPreparation.ipynb               # fixed 70 / 10 / 20 % split and division of the data among the peers → data/
Experiment1.ipynb  (+ _CreateResults)   # CRF: selection of the RF configuration
Experiment2.ipynb  (+ _CreateResults)   # LRF
Experiment3.ipynb  (+ _CreateResults)   # FRF
Experiment4.ipynb  (+ _CreateResults)   # DFRF
```

## How to run

Run the notebooks **from the experiment folder, in this order**: `DataPreparation`, then `Experiment1` → `Experiment1_CreateResults`, …, `Experiment4` → `Experiment4_CreateResults`.

- **No parameters to set by hand:** every notebook loops over all datasets (and all numbers of peers) defined in `common.py`, and Experiments 2–4 read the RF configuration selected in Experiment 1 from `Experiments 1/best_params.csv`.
- **Running only some datasets:** change `datasets = list(C.DATASETS)` at the top of a notebook, e.g. `datasets = ["breast_cancer"]`.
- **Stopping and restarting:** every run is saved as soon as it finishes, and finished runs are skipped.
- **Outputs:** written to `Experiments N/<dataset>/` (`Experiments N/<dataset>/K<K>/` for the standard and synthetic datasets). The `_CreateResults` notebooks create the summary tables (`summary*.csv`) and the plots.

The repository contains the summary tables and plots of all experiments. The trained models and the detailed per-run results are not included (they are large); they are created again when the notebooks are run.

## The four experiments

| Exp. | What it does |
|---|---|
| 1 | **CRF.** An RF is trained on the complete training set, with 1, 3, …, 99 DTs, Gini or entropy, and simple (SV) or weighted (WV) voting. The configuration with the highest validation accuracy is used by all peers in Experiments 2–4. |
| 2 | **LRF.** Every peer trains an RF on its local training data; it is tested on the peer's own test data (2.1) and on the complete test set (2.2, reported in the paper). |
| 3 | **FRF.** The local RFs are merged on a server with four aggregation methods: `A_All` / `WA_All` (global sorting: best DTs of all peers) and `A` / `WA` (per-RF sorting: best DTs of every peer), ranked by accuracy (A) or accuracy × mean per-class accuracy (WA). All numbers of DTs are evaluated. |
| 4 | **DFRF.** `FederatedLearning.decentralized` in `RandomForest.py`. The peers are ordered by training-set size (4.1), share of the positive class / attacks (4.2) or randomly (4.3). At every peer, the number of DTs of the propagated RF (2 … all DTs) is selected on the validation set. |

**Validation set.** All decisions are based on the accuracy on a common validation set: the RF configuration (Exp. 1), the ranking of the DTs and the WV weights (Exp. 3 and 4), and the number of DTs (Exp. 3 and 4). The final models are evaluated on the test set.

**Experiment 3 results.** For every aggregation method and number of DTs, both the validation and the test accuracy / F1 are saved, so two summaries are created:
- `Experiments 3/summary_validation.csv`: in every run, the number of DTs with the highest validation accuracy is selected, as in DFRF. **These are the FRF results reported in the paper.**
- `Experiments 3/summary.csv`: the number of DTs with the highest mean test accuracy (an upper bound of FRF).

**Measures.** Since several datasets are highly imbalanced, the paper reports the weighted F1-score (`f1_score(average="weighted")`). All summaries report both accuracy and weighted F1 (mean ± sample standard deviation over 5 runs).

## Datasets

Every dataset has one fixed 70 / 10 / 20 % train / validation / test split, used in all experiments.

**Standard datasets (`Standard_Binary/`, `Standard_Multiclass/`).** The data is divided among K peers randomly, in equal and stratified parts (IID). Breast Cancer, Iris, Wine and Digits come with scikit-learn; Spambase and Adult are downloaded from OpenML by `DataPreparation`. The prepared data is included in `data/`.

| Dataset | Classes | Instances | Features | Peers K |
|---|---|---|---|---|
| Breast Cancer | 2 | 569 | 30 | 2, 3 |
| Spambase | 2 | 4,601 | 57 | 2, 5, 10 |
| Adult | 2 | 48,842 | 14 (95 after one-hot encoding) | 2, 5, 10, 20 |
| Iris | 3 | 150 | 4 | 2, 3 |
| Wine | 3 | 178 | 13 | 2, 3 |
| Digits | 10 | 1,797 | 64 | 2, 5, 10 |

**NIDS datasets (`NIDS/`, `NIDS_Multiclass/`).** The peers are defined by the value of a network feature, so their data distributions are different (non-IID). The binary variant (`NIDS/`) separates normal traffic from attacks; the multiclass variant (`NIDS_Multiclass/`) also distinguishes the attack types.

| Dataset | Peers defined by | Peers |
|---|---|---|
| KDD99 | protocol | 3 |
| NSL-KDD | protocol | 3 |
| UNSW-NB15 | service | 6 |
| CIC-IDS-2017 | destination port | 14 |
| Westermo | network segment | 3 |
| 5G-NIDD | protocol | 3 |

The pre-processing notebooks are in `NIDS/data/` (run them from that folder). They create `NIDS/data/<dataset>_subsets.pbz2`, the input of both NIDS folders. These files are included for KDD99, NSL-KDD, UNSW-NB15, Westermo and 5G-NIDD. **Not included** (too large for GitHub): `NIDS/data/cic_ids_2017_subsets.pbz2` (create it with `NIDS/data/CIC-IDS-2017.ipynb`) and the raw data (download the datasets from their official websites into `NIDS/data/folder_with_raw_data/`).

**Synthetic datasets (`Synthetic/`).** Four binary datasets generated with `make_classification`, with 2–50 IID peers. These additional experiments are not reported in the paper; see `Synthetic/README.md`.

## Requirements

Python 3 and Jupyter:

```bash
pip install numpy pandas scikit-learn matplotlib jupyter
```

`RandomForest.py` imports `pyenchant` only if it is installed; it is needed only by an experimental method that is not used in the experiments (`mergeMethod5`). On macOS, the OpenML download in `Standard_Binary/DataPreparation` may need `pip install certifi`.

## Citation

Markovic, T., Vannella, F., Diego, F., Elbamby, M., Alvarez, F., & Kanta, A. Peer-to-Peer Decentralized Federated Learning Framework Based on Random Forests. *(under review)*

Markovic, T., Vannella, F., Diego, F., Elbamby, M., Alvarez, F., & Kanta, A. (2026). Decentralized Federated Random Forests for Network Intrusion Detection. *European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases (ECML PKDD)*. Springer.

### Related work

Markovic, T., Leon, M., Buffoni, D., & Punnekkat, S. (2022). [Random forest based on federated learning for intrusion detection](https://link.springer.com/chapter/10.1007/978-3-031-08333-4_11). *AIAI 2022*, 132–144.

Markovic, T., Leon, M., Buffoni, D., & Punnekkat, S. (2024). [Random forest with differential privacy in federated learning framework for network attack detection and classification](https://link.springer.com/article/10.1007/s10489-024-05589-6). *Applied Intelligence*.

## License

GNU GPL v3 (see `LICENSE`).
