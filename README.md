# Random Forest in a Federated Learning Framework for Network Attack Detection

Each client trains its own Random Forest (RF) on local data. The decision trees from these local models are then merged into a single global RF. The framework is evaluated on network attack detection (normal vs. attack) using six datasets: KDD, NSL-KDD, UNSW-NB15, CIC-IDS-2017, Westermo and 5G-NIDD.

## Repository structure

```
├── RandomForest.py                       # Core library: RF, metrics, merging methods
├── Experiment1.ipynb                     # Exp. 1 – RF hyper-parameter selection
├── Experiment1_CreateResults.ipynb
├── Experiment2.ipynb                     # Exp. 2 – independent RF per client
├── Experiment2_CreateResults.ipynb
├── Experiment3.ipynb                     # Exp. 3 – global RF (centralised merging)
├── Experiment3_CreateResults.ipynb
├── Experiment4.ipynb                     # Exp. 4 – sequential (decentralised) merging
├── Experiment4_CreateResultsTable.ipynb
├── Experiment4_CreateResultsChart.ipynb
└── data/
    ├── <Dataset>.ipynb                   # Pre-processing notebook for each dataset
    ├── checkDataset.ipynb                # Creates subset_percentages_table.csv
    ├── subset_percentages_table.csv      # Share of instances per client, per dataset
    ├── <dataset>_subsets.pbz2            # Pre-processed data (input for Exp. 1)
    └── folder_with_raw_data/             # Raw CSV files
```

### Main classes in `RandomForest.py`
- `RandomForest`: an RF built from scikit-learn decision trees, with simple voting (`SV`) or weighted voting (`WV`).
- `FederatedLearning`: merges client RFs into one global RF.
  - `mergeMethod1`–`4`: the four merging strategies (`S_DTs_A_All`, `S_DTs_WA_All`, `S_DTs_A`, `S_DTs_WA`).
  - `decentralized()`: merges clients one by one (used in Exp. 4).

## Requirements

Python 3 and Jupyter:

```bash
pip install numpy pandas scikit-learn matplotlib pyenchant jupyter
```

`pyenchant` needs the Enchant system library (`brew install enchant` on macOS). It is only used by an unused experimental method, so you can also comment out `import enchant` in `RandomForest.py`.

## How to run

Run the notebooks from this folder, in the order below.

> ### ⚠️ Set the dataset and parameters in EVERY notebook before running it
> No notebook reads its settings from another one. At the top of **each** experiment notebook, and of each `_CreateResults` notebook, you have to set:
> - `dataset`: one of `kdd`, `nsl_kdd`, `unsw_nb15`, `cic_ids_2017`, `westermo`, `5G-NIDD`
> - the RF parameters for that dataset: `num_trees`, `criterion_input`, `ensemble_method`
> - `my_os = "mac"` or `"win"`, which sets the path separator
> - in `Experiment4.ipynb` also `option` (`"4.1"`, `"4.2"` or `"4.3"`)
>
> Experiments 2–4 contain a ready-made parameter block for every dataset, and all but one are **commented out**. **Uncomment the block for your dataset and comment out the active one.** The same dataset and parameters must be used in every step.
>
> Parameters selected in Experiment 1, already written in the blocks:
>
> | Dataset | `num_trees` | `criterion_input` | `ensemble_method` |
> |---|---|---|---|
> | `kdd` | 15 | gini | WV |
> | `nsl_kdd` | 17 | entropy | WV |
> | `unsw_nb15` | 73 | entropy | SV |
> | `cic_ids_2017` | 59 | entropy | SV |
> | `westermo` | 43 | entropy | WV |
> | `5G-NIDD` | 23 | entropy | WV |

| Step | Notebook | What it does | Output |
|---|---|---|---|
| 0 *(optional)* | `data/<Dataset>.ipynb` (run from `data/`) | Cleans, encodes and normalises raw data. Assigns each instance to a client. | `data/<dataset>_subsets.pbz2` |
| 1 | `Experiment1.ipynb` | Creates a fixed 70/10/20 train/validation/test split. Tests gini/entropy × SV/WV with 1–99 trees (5 runs). | `Experiments 1/<dataset>/` |
|   | `Experiment1_CreateResults.ipynb` | Finds the best hyper-parameters. | `Experiments 1/results/` |
| 2 | `Experiment2.ipynb` | Trains one RF per client. Tests it on the client's own data and on the full test set. | `Experiments 2/<dataset>/` |
|   | `Experiment2_CreateResults.ipynb` | Summary table (mean ± std). | `Experiments 2/summary_results.csv` |
| 3 | `Experiment3.ipynb` | Merges client RFs with 4 methods and every possible number of trees. | `Experiments 3 <timestamp>/` |
|   | `Experiment3_CreateResults.ipynb` | Accuracy-vs-trees plot and best result per method. | `Experiments 3/<dataset>/` |
| 4 | `Experiment4.ipynb` | Merges clients sequentially. Run it 3 times, with `option = "4.1"` (order by client size), `"4.2"` (by share of attacks) and `"4.3"` (random). | `Experiments 4 <timestamp>/` |
|   | `Experiment4_CreateResultsTable.ipynb`, `..._Chart.ipynb` | Summary table and plots. | `Experiments 4/<dataset>/` |

The pre-processed `*_subsets.pbz2` files for KDD, NSL-KDD, UNSW-NB15, Westermo and 5G-NIDD are included, so for these datasets you can start from step 1.

**Not included in the repository** (too large for GitHub):
- `data/cic_ids_2017_subsets.pbz2`: create it by running `data/CIC-IDS-2017.ipynb`.
- `data/folder_with_raw_data/`: download the raw datasets from their official websites and put the CSV files in this folder before running the pre-processing notebooks.

### Important: output locations
Each step reads the output of the previous step from `Experiments N/<dataset>/`. Some notebooks save their output elsewhere, so move the files manually before you run the next step:

- `Experiment1`: move the split file (saved in `Experiments 1a/`) and the RF model files (saved in `Experiments 1/`) into `Experiments 1/<dataset>/`.
- `Experiment3` / `Experiment4`: move the files from the timestamped folder into `Experiments 3/<dataset>/` or `Experiments 4/<dataset>/`.

## Datasets and client split

| Dataset | Clients defined by | No. of clients |
|---|---|---|
| KDD | protocol | 3 |
| NSL-KDD | protocol | 3 |
| UNSW-NB15 | service | 6 |
| CIC-IDS-2017 | destination port | 14 |
| Westermo | network segment | 3 |
| 5G-NIDD | protocol | 3 |

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{markovic26ecml,
  title={{Decentralized Federated Random Forests for Network Intrusion Detection}},
  author={Markovic, Tijana and Vannella, Filippo and Diego, Ferran and Elbamby, Mohammed and Alvare, Francisco and Kanta, Aikaterini},
  booktitle={European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases (ECML PKDD)},
  year={2026},
  organization={Springer}
}
```

## Related work

Markovic, T., Leon, M., Buffoni, D., & Punnekkat, S. (2022). [Random forest based on federated learning for intrusion detection](https://link.springer.com/chapter/10.1007/978-3-031-08333-4_11). *AIAI 2022*, 132–144.

Markovic, T., Leon, M., Buffoni, D., & Punnekkat, S. (2024). [Random forest with differential privacy in federated learning framework for network attack detection and classification](https://link.springer.com/article/10.1007/s10489-024-05589-6). *Applied Intelligence*.

License: GNU GPL v3 (see `LICENSE`).
