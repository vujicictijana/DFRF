# DFRF – NIDS experiments, multiclass (attack classification)

The four experiments of the paper on the six NIDS datasets, with the same peers (called *clients* in the code; defined by protocol, service, …) as in `../NIDS`, but with a **multiclass** target: normal traffic and every attack type are separate classes. `../NIDS` is the binary variant (normal vs. attack). `RandomForest.py` is the same as in the root folder.

## Data

The pre-processed data is read from `../NIDS/data/<dataset>_subsets.pbz2` (nothing is copied). The 70 / 10 / 20 % split uses the same random permutation (seed 42) as `../NIDS`, so the instances in the training, validation and test parts are the same; only the target is different.

| Dataset | Multiclass label | Normal class | Clients defined by |
|---|---|---|---|
| `kdd` | label of the subsets file | 3 | protocol |
| `nsl_kdd` | label of the subsets file | 4 | protocol |
| `unsw_nb15` | label of the subsets file | 4 | service |
| `cic_ids_2017` | label of the subsets file | 0 | destination port |
| `westermo` | `NST_M_Label` (binary: `NST_B_Label`) | 6 | network segment |
| `5G-NIDD` | `Attack Type` (binary: `Label`) | 0 | protocol |

The classes are numbered 0, 1, …, C-1 in the order of the original labels; `class_values` in the split file keeps the original label of every class.

**Check of the classes:** `DataPreparation` writes
- `data/classes_table.csv` – number of classes per dataset, the share of every class and of the attacks,
- `data/clients_table.csv` – for every client: instances, % of attacks and the number of classes present (e.g. `5 / 9`), also separately for the training, validation and test part.

The same tables are printed at the end of the notebook.

## How to run

Run the notebooks **from this folder, in this order**:

1. `DataPreparation`
2. `Experiment1` → `Experiment1_CreateResults`
3. `Experiment2` → `Experiment2_CreateResults`
4. `Experiment3` → `Experiment3_CreateResults`
5. `Experiment4` → `Experiment4_CreateResults`

As in `../NIDS`: every notebook loops over all datasets, Experiments 2–4 read the RF parameters from `Experiments 1/best_params.csv`, finished runs are skipped, and outputs go to `Experiments N/<dataset>/`. To run only some datasets, change `datasets = list(C.DATASETS)` at the top of a notebook. CIC-IDS-2017 needs `../NIDS/data/cic_ids_2017_subsets.pbz2` (create it with `../NIDS/data/CIC-IDS-2017.ipynb`); without it the dataset is skipped in `DataPreparation`.

**Running time:** Experiment 1 trains, for every run and criterion, one RF with 99 trees and evaluates it with its first 1, 3, …, 99 trees, with SV and WV (the trees are independent, so the first *k* trees are an RF with *k* trees; the WV weight of a tree depends only on that tree). This gives exactly the result of an RF trained with those *k* trees, but needs 99 trees instead of 2 × 2 500, so it is about 50× faster than training a new RF for every number of trees. CIC-IDS-2017 and 5G-NIDD still take the longest.

## Multiclass details

- **Number of classes:** every RF uses the number of classes of the whole dataset, also when a client has no instances of some attack types.
- **Missing classes:** a client often has no instances of some attack types in its validation part, so the accuracy of that class would be 0/0. `common.py` gives such a class the overall accuracy instead (a neutral value), so the WV weights and the WA measure stay defined. `RandomForest.py` is not changed: `common.py` replaces `RandomForest.Statistics` with this version.
- **Measures:** all decisions use the accuracy on the common validation set, as in `../NIDS`. The F1 is the weighted F1 over all classes.
- **Experiment 3:** `Experiments 3/summary_validation.csv` selects the number of trees on the validation set, as in DFRF (the FRF results in the paper); `summary.csv` reports the best number of trees on the test set (an upper bound).
- **Ordering 4.2:** the clients are ordered by their share of attacks (all attack types together), the same as in `../NIDS`.

## Files

```
├── common.py                         # Settings, datasets, multiclass target, helper functions
├── RandomForest.py                   # Same as in the root folder
├── DataPreparation.ipynb             # Multiclass target, split and clients → data/ (+ classes_table.csv, clients_table.csv)
├── Experiment1.ipynb                 # Exp. 1 – RF hyper-parameter selection (centralised)
├── Experiment1_CreateResults.ipynb   #   → Experiments 1/best_params.csv (used by Exp. 2–4)
├── Experiment2.ipynb                 # Exp. 2 – independent RF per client
├── Experiment2_CreateResults.ipynb
├── Experiment3.ipynb                 # Exp. 3 – global RF, 4 merging methods
├── Experiment3_CreateResults.ipynb
├── Experiment4.ipynb                 # Exp. 4 – decentralised (sequential) merging
└── Experiment4_CreateResults.ipynb   #   → also Experiments 4/fig_exp4_nids_multiclass.tex (figure for the paper)
```

## Requirements

`numpy pandas scikit-learn matplotlib jupyter` (see the README in the root folder).
