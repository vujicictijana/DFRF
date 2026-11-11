from sklearn import tree
from sklearn.ensemble import VotingClassifier
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import random
import math
import numpy as np
import time
import heapq
try:
    import enchant          # only needed by the experimental mergeMethod5 (not used in the experiments)
except ImportError:
    enchant = None
from sklearn.metrics import precision_score, recall_score, f1_score
import copy

class Statistics:

    def __init__(self, prediction, target, num_classes):
        self.prediction = prediction
        self.confusionMatrix = np.zeros((num_classes, num_classes))
        for i in range(len(prediction)):
            self.confusionMatrix[target[i], prediction[i]] += 1
        self.accuracy = (np.trace(self.confusionMatrix)/np.sum(self.confusionMatrix))*100
        self.accuracyClass = np.zeros(num_classes)
        for i in range(num_classes):
            self.accuracyClass[i] = (self.confusionMatrix[i,i]/np.sum(self.confusionMatrix[i,:]))*100
        self.f1 = f1_score(target, prediction,average='weighted')
        self.precision = precision_score(target, prediction,average='weighted')
        self.recall = recall_score(target, prediction,average='weighted')


class RandomForest:

    def __init__(self, numberOfTrees, criterion_input, parameter, numClasses):
        self.size = numberOfTrees
        self.num_classes = numClasses
        self.ensemble_method = parameter
        self.criterion = criterion_input
        self.trees = []
        self.statisticsTreesValidation = []
        self.statisticsRFValidation = []
        self.statisticsTrees = []
        self.statisticsRF = []
        self.timeTraining = 0
        self.timeValidation = 0
        self.timeTesting = 0

        for i in range(self.size):
            self.trees.append(tree.DecisionTreeClassifier(criterion = criterion_input))

    def fit(self, Data, target, percentage):

        start = time.time()

        print("training 0%", end = "\r")
        for i in range(self.size):
            indexes = range(len(Data))
            indexes = random.sample(indexes, round(percentage * len(Data)))
            self.trees[i].fit(Data[indexes,:], target[indexes])
            print("training "+str(math.ceil(i/self.size))+"%", end = "\r")

        print("Training finished")

        end = time.time()
        self.timeTraining = end - start

    def validate(self, Data, target):

        start = time.time()

        self.statisticsTreesValidation = []
        for i in range(self.size):
            prediction = self.trees[i].predict(Data)
            self.statisticsTreesValidation.append(Statistics(prediction, target, self.num_classes))

        if self.ensemble_method == "SV":
            results = np.zeros((len(target),self.num_classes))
            for i in range(self.size):
                for j in range(len(self.statisticsTreesValidation[i].prediction)):
                    results[j,self.statisticsTreesValidation[i].prediction[j]] += 1

            prediction = np.argmax(results, axis = 1)
            self.statisticsRFValidation = Statistics(prediction, target, self.num_classes)


        if self.ensemble_method == "WV":
            results = np.zeros((len(target),self.num_classes))
            for i in range(self.size):
                for j in range(len(self.statisticsTreesValidation[i].prediction)):

                    results[j,self.statisticsTreesValidation[i].prediction[j]] += self.statisticsTreesValidation[i].accuracyClass[self.statisticsTreesValidation[i].prediction[j]] * np.average(self.statisticsTreesValidation[i].accuracyClass)

            prediction = np.argmax(results, axis = 1)
            self.statisticsRFValidation = Statistics(prediction, target, self.num_classes)


        #TODO: if self.ensemble_method == "DSTheory":

        end = time.time()
        self.timeValidation = end - start

    def predict(self, Data, target):

        start = time.time()

        self.statisticsTrees = []

        for i in range(self.size):
            prediction = self.trees[i].predict(Data)
            self.statisticsTrees.append(Statistics(prediction, target, self.num_classes))

        if self.ensemble_method == "SV":
            results = np.zeros((len(target),self.num_classes))
            for i in range(self.size):
                for j in range(len(self.statisticsTrees[i].prediction)):
                    results[j,self.statisticsTrees[i].prediction[j]] += 1

            prediction = np.argmax(results, axis = 1)
            self.statisticsRF = Statistics(prediction, target, self.num_classes)


        if self.ensemble_method == "WV":
            results = np.zeros((len(target),self.num_classes))
            for i in range(self.size):
                for j in range(len(self.statisticsTrees[i].prediction)):

                    results[j,self.statisticsTrees[i].prediction[j]] += self.statisticsTreesValidation[i].accuracyClass[self.statisticsTrees[i].prediction[j]] * np.average(self.statisticsTreesValidation[i].accuracyClass)

            prediction = np.argmax(results, axis = 1)
            self.statisticsRF = Statistics(prediction, target, self.num_classes)



        #TODO: if self.ensemble_method == "DSTheory":

        end = time.time()
        self.timeTesting = end - start

    def plot(self, columns, name):

        rows = math.ceil(self.size/columns)
        fig, axs = plt.subplots(rows, columns, dpi=3000)
        #fig.set_size_inches(20,16)
        printedTrees = 0
        for i in range(rows):
            for j in range(columns):
                if printedTrees < self.size:
                    plot_tree(RF.trees[printedTrees], filled=True, ax = axs[i, j])
                    printedTrees = printedTrees + 1
                    axs[i, j].set_title('Tree: ' + str(printedTrees), fontsize = 7)

        fig.savefig(name)
        #plt.show()



# def tree2StringV2(node):
#     children_left = tree.tree_.children_left
#     children_right = tree.tree_.children_right
#     feature = tree.tree_.feature
#     threshold = tree.tree_.threshold
#
#     stack = [(0,0,0)]
#     result = ""
#
#     while len(stack) > 0:
#
#         node_id, depth, side = stack.pop()
#         if depth != 0:
#             result = result + "("
#         result = result + str(node_id)
#         if children_left[node_id] != children_right[node_id]:
#             result = result + "("
#             stack.append((children_right[node_id], depth + 1,side+1))
#             stack.append((children_left[node_id], depth + 1,side))
#         else:
#             result = result + ")"
#             if side > 0:
#                 for i in range(0,side):
#                     for j in range(i):
#                         result = result + ")"
#     return result

def tree2String(tree, node_id, result):
    children_left = tree.tree_.children_left
    children_right = tree.tree_.children_right
    feature = tree.tree_.feature
    threshold = tree.tree_.threshold

    result = result + str(node_id)

    if children_left[node_id] != children_right[node_id]:
        result = result + "("
        result = tree2String(tree, children_left[node_id], result)
        result = result + ")"
        if children_right[node_id] > 0:
            result = result + "("
            result = tree2String(tree, children_right[node_id], result)
            result = result + ")"
    else:
        return result
    return result


class FederatedLearning:

    def __init__(self):
        self.size = 0
        self.num_classes = 0
        self.ensemble_method = 0
        self.criterion = 0
        self.trees = []
        self.statisticsTreesValidation = []
        self.statisticsRFTreeBelong = []
        self.statisticsRFValidation = []
        self.statisticsTrees = []
        self.statisticsRF = []
        self.timeM1 = 0
        self.timeM2 = 0
        self.timeM3 = 0
        self.timeM4 = 0
        self.timeTesting = 0

    # Method that add all trees from all RFs.
    def mergeMethod1(self, RFs, num_input):

        start = time.time()

        for i in range(len(RFs)):
            if i == 0:
                self.num_classes = RFs[i].num_classes
                self.ensemble_method = RFs[i].ensemble_method
                self.criterion = RFs[i].criterion
            self.size += RFs[i].size
            for j in range(RFs[i].size):
                self.trees.append(RFs[i].trees[j])
                self.statisticsTreesValidation.append(RFs[i].statisticsTreesValidation[j])
                self.statisticsRFTreeBelong.append(i)

        measure = []
        for j in range(self.size):
            measure.append(self.statisticsTreesValidation[j].accuracy)

        #idx = map(measure.index, heapq.nlargest(num_input, measure))
        best = heapq.nlargest(num_input, enumerate(measure), key=lambda x: x[1])

        auxsize = 0
        auxtrees = []
        auxstatisticsTreesValidation = []
        auxstatisticsRFTreeBelong = []
        for idx in best:
            auxsize += 1
            auxtrees.append(self.trees[idx[0]])
            auxstatisticsTreesValidation.append(self.statisticsTreesValidation[idx[0]])
            auxstatisticsRFTreeBelong.append(self.statisticsRFTreeBelong[idx[0]])

        self.size = auxsize
        self.trees = auxtrees
        self.statisticsTreesValidation = auxstatisticsTreesValidation
        self.statisticsRFTreeBelong = auxstatisticsRFTreeBelong

        end = time.time()
        self.timeM1 = end - start


    def mergeMethod2(self, RFs, num_input):

        start = time.time()

        for i in range(len(RFs)):
            if i == 0:
                self.num_classes = RFs[i].num_classes
                self.ensemble_method = RFs[i].ensemble_method
                self.criterion = RFs[i].criterion
            self.size += RFs[i].size
            for j in range(RFs[i].size):
                self.trees.append(RFs[i].trees[j])
                self.statisticsTreesValidation.append(RFs[i].statisticsTreesValidation[j])
                self.statisticsRFTreeBelong.append(i)

        measure = []
        for j in range(self.size):
            measure.append(self.statisticsTreesValidation[j].accuracy * np.average(self.statisticsTreesValidation[j].accuracyClass))

        #idx = map(measure.index, heapq.nlargest(num_input, measure))
        best = heapq.nlargest(num_input, enumerate(measure), key=lambda x: x[1])

        auxsize = 0
        auxtrees = []
        auxstatisticsTreesValidation = []
        auxstatisticsRFTreeBelong = []
        for idx in best:
            auxsize += 1
            auxtrees.append(self.trees[idx[0]])
            auxstatisticsTreesValidation.append(self.statisticsTreesValidation[idx[0]])
            auxstatisticsRFTreeBelong.append(self.statisticsRFTreeBelong[idx[0]])

        self.size = auxsize
        self.trees = auxtrees
        self.statisticsTreesValidation = auxstatisticsTreesValidation
        self.statisticsRFTreeBelong = auxstatisticsRFTreeBelong

        end = time.time()
        self.timeM2 = end - start

    def mergeMethod3(self, RFs, num_input):
        start = time.time()
        keepTreesIdx = []
        for i in range(len(RFs)):
            if i == 0:
                self.num_classes = RFs[i].num_classes
                self.ensemble_method = RFs[i].ensemble_method
                self.criterion = RFs[i].criterion
            measure = []
            for j in range(RFs[i].size):
                measure.append(RFs[i].statisticsTreesValidation[j].accuracy)

            #idx = map(measure.index, heapq.nlargest(num_input, measure))
            best = heapq.nlargest(num_input, enumerate(measure), key=lambda x: x[1])

            for idx in best:
                self.size += 1
                self.trees.append(RFs[i].trees[idx[0]])
                self.statisticsTreesValidation.append(RFs[i].statisticsTreesValidation[idx[0]])
                self.statisticsRFTreeBelong.append(i)

        end = time.time()
        self.timeM3 = end - start


    def mergeMethod4(self, RFs, num_input):
        start = time.time()
        keepTreesIdx = []
        for i in range(len(RFs)):
            if i == 0:
                self.num_classes = RFs[i].num_classes
                self.ensemble_method = RFs[i].ensemble_method
                self.criterion = RFs[i].criterion
            measure = []
            for j in range(RFs[i].size):
                measure.append(RFs[i].statisticsTreesValidation[j].accuracy * np.average(RFs[i].statisticsTreesValidation[j].accuracyClass))

            #idx = map(measure.index, heapq.nlargest(num_input, measure))
            best = heapq.nlargest(num_input, enumerate(measure), key=lambda x: x[1])

            for idx in best:
                self.size += 1
                self.trees.append(RFs[i].trees[idx[0]])
                self.statisticsTreesValidation.append(RFs[i].statisticsTreesValidation[idx[0]])
                self.statisticsRFTreeBelong.append(i)

        end = time.time()
        self.timeM4 = end - start

    def mergeMethod5(self, RFs):
        start = time.time()
        tree1 = tree2String(RFs[0].trees[0],0,"")
        tree2 = tree2String(RFs[0].trees[30],0,"")
        print(len(tree1))
        print(len(tree2))
        print(print(enchant.utils.levenshtein(tree1, tree2)))

        end = time.time()
        self.timeM5 = end - start
        print(self.timeM5)

    def predict(self, Data, target):

            start = time.time()
            self.statisticsTrees = []
            for i in range(self.size):
                prediction = self.trees[i].predict(Data)
                self.statisticsTrees.append(Statistics(prediction, target, self.num_classes))

            if self.ensemble_method == "SV":
                results = np.zeros((len(target),self.num_classes))
                for i in range(self.size):
                    for j in range(len(self.statisticsTrees[i].prediction)):
                        results[j,self.statisticsTrees[i].prediction[j]] += 1

                prediction = np.argmax(results, axis = 1)
                self.statisticsRF = Statistics(prediction, target, self.num_classes)


            if self.ensemble_method == "WV":
                results = np.zeros((len(target),self.num_classes))
                for i in range(self.size):
                    for j in range(len(self.statisticsTrees[i].prediction)):

                        results[j,self.statisticsTrees[i].prediction[j]] += self.statisticsTreesValidation[i].accuracyClass[self.statisticsTrees[i].prediction[j]] * np.average(self.statisticsTreesValidation[i].accuracyClass)

                prediction = np.argmax(results, axis = 1)
                self.statisticsRF = Statistics(prediction, target, self.num_classes)

    def select_trees(self, trees, stats, method, k):

        if method == "S_DTs_A":
            scores = [s.accuracy for s in stats]

        elif method == "S_DTs_WA":
            scores = [s.accuracy * np.mean(s.accuracyClass) for s in stats]

        elif method == "S_DTs_A_All":
            scores = [s.accuracy for s in stats]

        elif method == "S_DTs_WA_All":
            scores = [s.accuracy * np.mean(s.accuracyClass) for s in stats]

        best_idx = heapq.nlargest(k, range(len(scores)), key=lambda i: scores[i])

        return [trees[i] for i in best_idx]
    
    def compute_client_statistics(self, subsetsTraining, targetTraining=None):

        self.client_stats = {}

        unique_clients = np.unique(subsetsTraining)

        for cid in unique_clients:

            idx = np.where(subsetsTraining == cid)[0]

            stats = {
                "n_instances": len(idx),
                "train_indices": idx
            }

            # -------- MALICIOUS RATIO (optional) --------
            if targetTraining is not None:

                labels = targetTraining[idx]

                malicious_count = np.sum(labels == 1)

                stats["malicious_ratio"] = (
                    malicious_count / len(idx) if len(idx) > 0 else 0.0
                )
            else:
                stats["malicious_ratio"] = None

            self.client_stats[cid] = stats

        # -------- PRINT --------
        print("\n================ CLIENT STATISTICS ================\n")

        for cid, stats in self.client_stats.items():
            print(f"Client {cid}:")
            print(f"  Instances: {stats['n_instances']}")
            if stats["malicious_ratio"] is not None:
                print(f"  Malicious ratio: {stats['malicious_ratio']:.4f}")

        return self.client_stats
    
    def decentralized(self,
                    algorithms,
                    dataValidation,
                    targetValidation,
                    dataTesting,
                    targetTesting,
                    subsetsTraining,
                    targetTraining,
                    method,
                    option="4.1"):

            # -------------------- CLIENT STATS --------------------
            self.compute_client_statistics(subsetsTraining, targetTraining)

            acc_progress = []
            tree_progress = []

            # -------------------- BASELINE --------------------
            print("\n================ CLIENT BASELINE ACCURACY (FULL VALIDATION) ================\n")

            for i, client in enumerate(algorithms):

                fl = FederatedLearning()
                fl.trees = client.trees
                fl.size = len(client.trees)
                fl.num_classes = client.num_classes
                fl.ensemble_method = "SV"

                fl.predict_decentralized(dataValidation, targetValidation)

                print(f"Client {i}: {fl.statisticsRF.accuracy:.4f}")

            # -------------------- BUILD CLIENT LIST --------------------
            clients = []

            for i, rf in enumerate(algorithms):

                # IMPORTANT: map safely
                cid = list(self.client_stats.keys())[i]

                clients.append((cid, rf))

            # -------------------- OPTION 4.1 --------------------
            if option == "4.1":

                clients = sorted(
                    clients,
                    key=lambda x: self.client_stats[x[0]]["n_instances"],
                    reverse=True
                )

                print("\n================ CLIENT ORDER (BY INSTANCES) ================\n")
                for cid, _ in clients:
                    print(f"Client {cid}: {self.client_stats[cid]['n_instances']} instances")

                first_id, first_client = clients[0]

                self.num_classes = first_client.num_classes
                self.ensemble_method = first_client.ensemble_method
                self.criterion = first_client.criterion

                merged_trees = copy.deepcopy(first_client.trees)

                self.trees = merged_trees
                self.size = len(merged_trees)

                self.validate_decentralized(dataValidation, targetValidation)

                acc_progress.append(self.statisticsRFValidation.accuracy)
                tree_progress.append(len(merged_trees))

                print(f"\nStart from client {first_id}")

            elif option == "4.2":

                # -------------------- SORT CLIENTS BY MALICIOUS RATIO --------------------
                clients = []

                for i, rf in enumerate(algorithms):

                    cid = list(self.client_stats.keys())[i]

                    clients.append((cid, rf))

                # sort by malicious ratio (HIGH → LOW)
                clients = sorted(
                    clients,
                    key=lambda x: self.client_stats[x[0]]["malicious_ratio"],
                    reverse=True
                )

                print("\n================ CLIENT ORDER (BY MALICIOUS RATIO) ================\n")
                for cid, _ in clients:
                    print(f"Client {cid}: {self.client_stats[cid]['malicious_ratio']:.4f}")

                # -------------------- INIT FROM MOST MALICIOUS CLIENT --------------------
                first_id, first_client = clients[0]

                self.num_classes = first_client.num_classes
                self.ensemble_method = first_client.ensemble_method
                self.criterion = first_client.criterion

                merged_trees = copy.deepcopy(first_client.trees)

                self.trees = merged_trees
                self.size = len(merged_trees)

                self.validate_decentralized(dataValidation, targetValidation)

                acc_progress.append(self.statisticsRFValidation.accuracy)
                tree_progress.append(len(merged_trees))

                print(f"\nStart from client {first_id} (malicious={self.client_stats[first_id]['malicious_ratio']:.4f})")
            elif option == "4.3":

                # -------------------- REPRODUCIBILITY --------------------
                random.seed(42)   # or replace with 42 if you want fixed order

                # -------------------- BUILD CLIENT LIST --------------------
                clients = []

                for i, rf in enumerate(algorithms):

                    cid = list(self.client_stats.keys())[i]
                    clients.append((cid, rf))

                # -------------------- RANDOM SHUFFLE --------------------
                random.shuffle(clients)

                print("\n================ CLIENT ORDER (RANDOM) ================\n")
                for cid, _ in clients:
                    print(f"Client {cid}")

                # -------------------- INIT FROM FIRST RANDOM CLIENT --------------------
                first_id, first_client = clients[0]

                self.num_classes = first_client.num_classes
                self.ensemble_method = first_client.ensemble_method
                self.criterion = first_client.criterion

                merged_trees = copy.deepcopy(first_client.trees)

                self.trees = merged_trees
                self.size = len(merged_trees)

                # -------------------- VALIDATION --------------------
                self.validate_decentralized(dataValidation, targetValidation)

                acc_progress.append(self.statisticsRFValidation.accuracy)
                tree_progress.append(len(merged_trees))

                print(f"\nStart from random client {first_id}")
                
            # -------------------- MERGING LOOP --------------------
            for idx in range(1, len(clients)):

                client_id, client_model = clients[idx]

                print(f"\n--- Merging client {client_id} ---")

                merged_trees += copy.deepcopy(client_model.trees)

                stats = [
                    Statistics(t.predict(dataValidation),
                            targetValidation,
                            self.num_classes)
                    for t in merged_trees
                ]

                best_model = None
                best_acc = -1
                patience = 5
                no_improve = 0

                for k in range(2, len(merged_trees) + 1):

                    selected = self.select_trees(
                        merged_trees,
                        stats,
                        method,
                        k
                    )

                    self.trees = selected
                    self.size = len(selected)

                    self.validate_decentralized(dataValidation, targetValidation)

                    acc = self.statisticsRFValidation.accuracy

                    if acc > best_acc:
                        best_acc = acc
                        best_model = copy.deepcopy(selected)
                        no_improve = 0
                    else:
                        no_improve += 1

                    if no_improve >= patience:
                        break

                merged_trees = best_model

                acc_progress.append(best_acc)
                tree_progress.append(len(merged_trees))

                print(f"Selected size: {len(merged_trees)} | Acc: {best_acc}")

            # -------------------- FINAL --------------------
            self.trees = merged_trees
            self.size = len(merged_trees)

            # FIX (2026-10-28): recompute the validation statistics of the FINAL trees,
            # so that the WV weights used on the test set belong to these trees.
            # (Before, the statistics of the last evaluated subset were left over, the
            # lengths did not match and the test prediction fell back to equal weights = SV.)
            self.validate_decentralized(dataValidation, targetValidation)

            self.predict_decentralized(dataTesting, targetTesting)

            print(f"\nFINAL TEST ACCURACY ({method}): {self.statisticsRF.accuracy}")

            return self.statisticsRF.accuracy, acc_progress, tree_progress

    def predict_decentralized(self, Data, target):

        start = time.time()

        self.statisticsTrees = []

        # -------------------- TREE PREDICTIONS --------------------
        for i in range(self.size):
            pred = self.trees[i].predict(Data)
            self.statisticsTrees.append(
                Statistics(pred, target, self.num_classes)
            )

        results = np.zeros((len(target), self.num_classes))

        rows = np.arange(len(target))

        # -------------------- SV --------------------
        if self.ensemble_method == "SV":

            for i in range(self.size):
                results[rows, np.asarray(self.statisticsTrees[i].prediction, dtype=int)] += 1

        # -------------------- WV --------------------
        elif self.ensemble_method == "WV":

            if len(self.statisticsTreesValidation) == self.size:
                weights = np.array([
                    stat.accuracy if stat.accuracy > 0 else 1.0
                    for stat in self.statisticsTreesValidation
                ])
            else:
                weights = np.ones(self.size)

            for i in range(self.size):
                results[rows, np.asarray(self.statisticsTrees[i].prediction, dtype=int)] += weights[i]

        prediction = np.argmax(results, axis=1)
        self.statisticsRF = Statistics(prediction, target, self.num_classes)

        end = time.time()
        self.timeTesting = end - start

    def validate_decentralized(self, Data, target):

        start = time.time()

        self.statisticsTreesValidation = []

        # -------------------- TREE LEVEL STATS --------------------
        for i in range(self.size):
            pred = self.trees[i].predict(Data)
            self.statisticsTreesValidation.append(
                Statistics(pred, target, self.num_classes)
            )

        results = np.zeros((len(target), self.num_classes))

        rows = np.arange(len(target))

        # -------------------- SV --------------------
        if self.ensemble_method == "SV":

            for i in range(self.size):
                results[rows, np.asarray(self.statisticsTreesValidation[i].prediction, dtype=int)] += 1

        # -------------------- WV (stable version) --------------------
        elif self.ensemble_method == "WV":

            weights = np.array([
                stat.accuracy if stat.accuracy > 0 else 1.0
                for stat in self.statisticsTreesValidation
            ])

            for i in range(self.size):
                results[rows, np.asarray(self.statisticsTreesValidation[i].prediction, dtype=int)] += weights[i]

        prediction = np.argmax(results, axis=1)
        self.statisticsRFValidation = Statistics(prediction, target, self.num_classes)

        end = time.time()
        self.timeValidation = end - start
