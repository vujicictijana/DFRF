"""
Shared settings and helper functions for the network intrusion detection
(NIDS) experiments – MULTICLASS variant (attack classification: normal and every
attack type are separate classes).

All notebooks in this folder import this file, so the datasets, the number
of runs and the paths are set in ONE place.
"""

import os
import io
import contextlib
import bz2
import _pickle as cPickle
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import RandomForest as RF

# =========================================================
# CLASSES THAT ARE MISSING IN A VALIDATION / TEST PART
# =========================================================
# RandomForest.Statistics computes the accuracy of every class. In the multiclass
# case a client often has no instances of some attack types, so the accuracy of
# that class is 0/0 = NaN. The per-class accuracies are used for the WV voting
# weights and for the WA measure, so a NaN would break them. Here a class
# without instances gets the overall accuracy instead (a neutral value).
# RandomForest.py itself is not changed.

class Statistics(RF.Statistics):
    def __init__(self, prediction, target, num_classes):
        with np.errstate(divide="ignore", invalid="ignore"):
            super().__init__(prediction, target, num_classes)
        missing = np.isnan(self.accuracyClass)
        self.accuracyClass[missing] = self.accuracy
        self.missing_classes = int(missing.sum())


RF.Statistics = Statistics

# =========================================================
# GENERAL SETTINGS
# =========================================================

SEED = 42

TRAINING_PERCENTAGE = 0.7
VALIDATION_PERCENTAGE = 0.1
TESTING_PERCENTAGE = 0.2

NO_RUNS = 5

PROBLEM = "AC"                              # attack classification (normal + every attack type)

RAW_DATA_DIR = os.path.join("..", "NIDS", "data")   # <dataset>_subsets.pbz2 (same pre-processed data as ../NIDS)
DATA_DIR = "data"                           # fixed split and clients (created by DataPreparation)
EXP_DIR = {
    1: "Experiments 1",
    2: "Experiments 2",
    3: "Experiments 3",
    4: "Experiments 4",
}

# =========================================================
# DATASETS
# =========================================================
# file:              pre-processed data in RAW_DATA_DIR: (data, target, subsets)
# label_for_normal:  label of the normal class (all other labels = attack types)
# target_column:     multiclass label column (Westermo, 5G-NIDD have several label columns)
# clients:           feature that defines the clients (subsets)

DATASETS = {
    "kdd": {
        "file": "kdd_subsets.pbz2",
        "label_for_normal": 3,
        "clients": "protocol",
    },
    "nsl_kdd": {
        "file": "nsl_kdd_subsets.pbz2",
        "label_for_normal": 4,
        "clients": "protocol",
    },
    "unsw_nb15": {
        "file": "unsw_nb15_subsets.pbz2",
        "label_for_normal": 4,
        "clients": "service",
    },
    "cic_ids_2017": {
        "file": "cic_ids_2017_subsets.pbz2",
        "label_for_normal": 0,
        "clients": "destination port",
    },
    "westermo": {
        "file": "westermo_subsets.pbz2",
        "target_column": "NST_M_Label",          # 7 classes (binary: NST_B_Label)
        "label_for_normal": 6,
        "clients": "network segment",
    },
    "5G-NIDD": {
        "file": "5G-NIDD_subsets.pbz2",
        "target_column": "Attack Type",          # 9 classes (binary: Label)
        "label_for_normal": 0,
        "clients": "protocol",
    },
}

# Merging methods (same names as in the IDS experiments)
EXP3_METHODS = ["A_All", "WA_All", "A", "WA"]
EXP4_METHODS = ["S_DTs_A", "S_DTs_WA", "S_DTs_A_All", "S_DTs_WA_All"]


def quiet():
    """Hide the progress prints of RandomForest.fit ('Training finished', ...)."""
    return contextlib.redirect_stdout(io.StringIO())


def prepared_datasets():
    """Datasets prepared by DataPreparation (a dataset without pre-processed data is skipped)."""
    return [ds for ds in DATASETS if os.path.exists(split_file(ds))]


def configurations(datasets=None):
    """
    List of (dataset, K) pairs. In the NIDS experiments the clients are
    defined by a feature of the data, so there is one configuration per
    dataset and K is None (kept so the code is the same as for the
    standard and synthetic datasets).
    """
    if datasets is None:
        datasets = list(DATASETS)
    return [(ds, None) for ds in datasets]


# =========================================================
# FILE HELPERS
# =========================================================

def save_pbz2(path, obj):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with bz2.BZ2File(path, "wb") as f:
        cPickle.dump(obj, f)


def load_pbz2(path):
    with bz2.BZ2File(path, "rb") as f:
        return cPickle.load(f)


def split_file(dataset):
    return os.path.join(DATA_DIR, f"{dataset}_split.pbz2")


def clients_file(dataset):
    return os.path.join(DATA_DIR, f"{dataset}_clients.pbz2")


def config_folder(exp, dataset, K=None):
    """e.g. 'Experiments 2/kdd' (created if missing)."""
    parts = [EXP_DIR[exp], dataset]
    if K is not None:
        parts.append(f"K{K}")
    folder = os.path.join(*parts)
    os.makedirs(folder, exist_ok=True)
    return folder


def models_file(dataset, K, run):
    """RF models of all clients from Experiment 2 (one file per run)."""
    return os.path.join(config_folder(2, dataset, K), f"RF_models_run{run}.pbz2")


def best_params_file():
    return os.path.join(EXP_DIR[1], "best_params.csv")


# =========================================================
# LOADING DATA
# =========================================================

def multiclass_target(dataset, target):
    """
    Attack classification labels 0, 1, ..., C-1 (in the order of the original label values)
    and the original label values (class_values[i] = original label of class i).
    """
    cfg = DATASETS[dataset]
    if "target_column" in cfg:
        target = target[cfg["target_column"]]
    original = np.asarray(target).ravel()
    class_values, labels = np.unique(original, return_inverse=True)
    return labels.astype(int), class_values


def normal_class(dataset, split):
    """Class id (0..C-1) of the normal traffic."""
    values = list(np.asarray(split["class_values"]).tolist())
    return values.index(DATASETS[dataset]["label_for_normal"])


def attack_target(dataset, split, target):
    """0 = normal, 1 = attack (used only to order the clients by their share of attacks in Exp. 4.2)."""
    return (np.asarray(target) != normal_class(dataset, split)).astype(int)


def num_classes(split):
    """Number of classes of the whole dataset (also classes that a client or a part does not contain)."""
    return len(split["class_values"])


def load_split(dataset):
    """Fixed 70/10/20 split of a dataset (created in DataPreparation)."""
    return load_pbz2(split_file(dataset))


def load_clients(dataset, K=None):
    """
    Client id (0, 1, ...) of every training, validation and testing instance,
    and the client names (protocol, service, ...): keys train, val, test, names.
    """
    return load_pbz2(clients_file(dataset))


def make_clients(subsetsTraining, subsetsValidation, subsetsTesting):
    """
    Client ids from the subset values. Clients are numbered in the order of
    np.unique(subsetsTraining), the same order as in the IDS Experiment 2.
    """
    # (Westermo stores the subsets as a column, shape (n, 1) -> flatten)
    subsetsTraining = np.asarray(subsetsTraining).ravel()
    names = np.unique(subsetsTraining)
    def ids(values):
        values = np.asarray(values).ravel()
        idx = np.searchsorted(names, values)
        idx[idx >= len(names)] = 0
        found = names[idx] == values
        return np.where(found, idx, -1)
    clients = {
        "train": ids(subsetsTraining),
        "val": ids(subsetsValidation),
        "test": ids(subsetsTesting),
        "names": [str(n) for n in names],
    }
    for part in ["val", "test"]:
        counts = np.bincount(clients[part][clients[part] >= 0], minlength=len(names))
        if (counts == 0).any():
            raise ValueError(f"Some clients have no {part} instances: "
                             f"{[clients['names'][i] for i in np.where(counts == 0)[0]]}")
    return clients


def load_best_params(dataset):
    """Best RF parameters selected in Experiment 1."""
    path = best_params_file()
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run Experiment1 and Experiment1_CreateResults first."
        )
    df = pd.read_csv(path)
    row = df[df["dataset"] == dataset]
    if row.empty:
        raise ValueError(f"No parameters for '{dataset}' in {path}.")
    row = row.iloc[0]
    return int(row["num_trees"]), row["criterion"], row["ensemble_method"]


# =========================================================
# FAST EVALUATION OF THE MERGING METHODS (Experiment 3)
# =========================================================
# FederatedLearning.mergeMethod1..4 select the best trees by a
# validation measure and FederatedLearning.predict re-predicts every
# tree for every number of trees. Here every tree predicts the test set
# only once, and the votes are accumulated tree by tree in the same order
# in which the merge methods select them. The selected trees, the votes
# and the weights are the same as in RandomForest.py, so the accuracy and
# F1 are the same (tested against FederatedLearning).
# The ordering of the trees (methods A / WA) is part of the merging method
# and stays based on the trees' validation accuracy, as in the IDS experiments.

def tree_measure(stat, weighted):
    """A: accuracy; WA: accuracy * mean per-class accuracy (as in mergeMethod2/4)."""
    if weighted:
        return stat.accuracy * np.average(stat.accuracyClass)
    return stat.accuracy


def tree_vote_weights(stat, ensemble_method, num_classes):
    """Weight of a tree's vote for each predicted class (SV or WV, as in predict)."""
    if ensemble_method == "WV":
        return stat.accuracyClass * np.average(stat.accuracyClass)
    return np.ones(num_classes)


def merge_order(RFs, method):
    """
    Order in which the trees enter the global RF, and the global RF sizes
    that correspond to mergeMethod1..4 with num_input = 1, 2, ...

    Returns (order, sizes): order is a list of (client, tree) pairs,
    sizes is the list of global RF sizes to evaluate.
    """
    weighted = method.startswith("WA")
    K = len(RFs)

    if method.endswith("_All"):
        # mergeMethod1 / mergeMethod2: best n trees over all clients
        all_trees = [(c, t) for c in range(K) for t in range(RFs[c].size)]
        measure = [tree_measure(RFs[c].statisticsTreesValidation[t], weighted)
                   for c, t in all_trees]
        # same as heapq.nlargest (stable, descending)
        idx = sorted(range(len(all_trees)), key=lambda i: measure[i], reverse=True)
        order = [all_trees[i] for i in idx]
        sizes = list(range(1, len(order) + 1))
    else:
        # mergeMethod3 / mergeMethod4: best n trees of every client
        per_client = []
        for c in range(K):
            measure = [tree_measure(s, weighted) for s in RFs[c].statisticsTreesValidation]
            idx = sorted(range(RFs[c].size), key=lambda i: measure[i], reverse=True)
            per_client.append([(c, t) for t in idx])
        n_max = RFs[0].size
        order = []
        sizes = []
        for n in range(n_max):
            for c in range(K):
                order.append(per_client[c][n])
            sizes.append(len(order))
    return order, sizes


def merged_curve(RFs, method, test_predictions, target, num_classes):
    """
    Accuracy and weighted F1 (both in %) of the global RF for every
    size of the given method, on the data whose labels are `target`
    (the test set, or the common validation set to select the number of trees).
    test_predictions[c][t] = predictions of tree t of client c on that data.
    Returns a list of (num_trees, accuracy, f1).
    """
    ensemble_method = RFs[0].ensemble_method
    order, sizes = merge_order(RFs, method)
    sizes = set(sizes)

    n = len(target)
    rows = np.arange(n)
    scores = np.zeros((n, num_classes))
    curve = []
    for step, (c, t) in enumerate(order, start=1):
        pred = test_predictions[c][t]
        w = tree_vote_weights(RFs[c].statisticsTreesValidation[t], ensemble_method, num_classes)
        scores[rows, pred] += w[pred]
        if step in sizes:
            prediction = np.argmax(scores, axis=1)
            curve.append((step,
                          float(np.mean(prediction == target) * 100),
                          float(f1_score(target, prediction, average="weighted") * 100)))
    return curve
