"""
Shared settings and helper functions for the synthetic and toy experiments.

All notebooks in this folder import this file, so dataset definitions,
numbers of clients, paths and the number of runs are set in ONE place.
"""

import os
import io
import contextlib
import bz2
import _pickle as cPickle
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

# =========================================================
# GENERAL SETTINGS
# =========================================================

SEED = 42

TRAINING_PERCENTAGE = 0.7
VALIDATION_PERCENTAGE = 0.1
TESTING_PERCENTAGE = 0.2

NO_RUNS = 5

DATA_DIR = "data"
EXP_DIR = {
    1: "Experiments 1",
    2: "Experiments 2",
    3: "Experiments 3",
    4: "Experiments 4",
}

# =========================================================
# DATASETS AND NUMBER OF CLIENTS
# =========================================================
# type "synthetic": generated with sklearn make_classification
# type "toy":       real benchmark dataset (sklearn / OpenML)
# clients:          list of K values (number of clients) to test
#
# All datasets are binary (0 = normal / negative, 1 = positive).
# Clients are created by a random, equal and stratified split (IID).

DATASETS = {
    # ---------- synthetic ----------
    "syn_small_bal": {
        "type": "synthetic",
        "n_samples": 5000,
        "weights": None,        # 50 / 50
        "clients": [2, 5, 10],
    },
    "syn_small_imbal": {
        "type": "synthetic",
        "n_samples": 5000,
        "weights": [0.7],       # 70 % class 0, 30 % class 1
        "clients": [2, 5, 10],
    },
    "syn_big_bal": {
        "type": "synthetic",
        "n_samples": 50000,
        "weights": None,
        "clients": [2, 5, 10, 20, 50],
    },
    "syn_big_imbal": {
        "type": "synthetic",
        "n_samples": 50000,
        "weights": [0.7],
        "clients": [2, 5, 10, 20, 50],
    },
    # ---------- toy ----------
    "breast_cancer": {
        "type": "toy",
        "clients": [2, 3],
    },
    "spambase": {
        "type": "toy",
        "clients": [2, 5, 10],
    },
    "adult": {
        "type": "toy",
        "clients": [2, 5, 10, 20],
    },
}

# Same settings for every synthetic dataset (same as in DT_KNN)
SYNTHETIC_SETTINGS = {
    "n_features": 20,
    "n_informative": 2,
    "n_redundant": 2,
    "n_classes": 2,
}

# Merging methods (same names as in the IDS experiments)
EXP3_METHODS = ["A_All", "WA_All", "A", "WA"]
EXP4_METHODS = ["S_DTs_A", "S_DTs_WA", "S_DTs_A_All", "S_DTs_WA_All"]


def quiet():
    """Hide the progress prints of RandomForest.fit ('Training finished', ...)."""
    return contextlib.redirect_stdout(io.StringIO())


def configurations(datasets=None):
    """List of (dataset, K) pairs for the selected datasets."""
    if datasets is None:
        datasets = list(DATASETS)
    return [(ds, K) for ds in datasets for K in DATASETS[ds]["clients"]]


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
    """e.g. 'Experiments 2/syn_small_bal/K5' (created if missing)."""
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

def load_split(dataset):
    """Fixed 70/10/20 split of a dataset (created in DataPreparation)."""
    return load_pbz2(split_file(dataset))


def load_clients(dataset, K):
    """Client id of every training, validation and testing instance."""
    return load_pbz2(clients_file(dataset))[K]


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
    Test accuracy and weighted F1 (both in %) of the global RF for every
    size of the given method.
    test_predictions[c][t] = predictions of tree t of client c on the test set.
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
