import numpy as np
from sklearn.metrics import (roc_auc_score, f1_score, recall_score,
                             precision_score, accuracy_score)


def gain(model):
    # Снижение неопределённости после первого разделения
    tree = model.tree_
    left, right = tree.children_left[0], tree.children_right[0]
    w = tree.weighted_n_node_samples / tree.weighted_n_node_samples[0]
    return tree.impurity[0] - w[left]*tree.impurity[left] - w[right]*tree.impurity[right]


def evaluate(y, prob):
    pred = (prob > 0.5).astype(int)
    recall = recall_score(y, pred)
    specificity = recall_score(y, pred, pos_label=0)
    return {"Test AUC": roc_auc_score(y, prob), "F1": f1_score(y, pred),
            "Recall": recall, "Precision": precision_score(y, pred),
            "Accuracy": accuracy_score(y, pred),
            "G-mean": np.sqrt(recall * specificity)}


def oob(model, y):
    if hasattr(model, "oob_decision_function_"):
        return roc_auc_score(y, model.oob_decision_function_[:, 1])
    return np.nan
