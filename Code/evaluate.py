"""
Quality measures for all models (logistic regression, tree and the CNN), and a common format
for saving test-set predictions
"""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (auc, confusion_matrix, precision_recall_fscore_support, roc_curve)

from data_utils import PRED_DIR



def accuracy_with_se(y_true, y_pred):
    """
    Accuracy p and its standard error sqrt (p(1-p)/n)\
    
    The standard error treats each test image as an independent trial
    """

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    p = float(np.mean(y_true == y_pred))
    return p, float(np.sqrt(p * (1 - p) / n))


def confusion(y_true, y_pred, n_classes, normalize = None):
    """
    Confusion matrix: rows = true class, columns = predicted class
    normalize = True gives the fraction of each true class (sums to 1)
    """

    return confusion_matrix(y_true, y_pred, labels=np.arange(n_classes), normalize=normalize)


def per_class_report(y_true, y_pred, class_names):
    """
    Precision, recall, F1 and support per class, plus macro averages
    """

    labels = np.arange(len(class_names))
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    df = pd.DataFrame({"precision": p, "recall": r, "f1": f1, "support": s},
                      index=class_names)
    df.loc["macro avg"] = [p.mean(), r.mean(), f1.mean(), s.sum()]
    df["support"] = df["support"].astype(int)
    return df


def roc_ovr(y_true, y_proba, class_names):
    """
    One-vs-rest ROC curve for each class
    
    Returns a dict {class name: (fpr, tpr, auc)} and the macro-average AUC
    y_proba has shape (n, n_classes): the predicted probability of each class
    """

    y_true = np.asarray(y_true)
    curves = {}
    for k, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true == k, y_proba[:, k])
        curves[name] = (fpr, tpr, auc(fpr, tpr))
    macro_auc = float(np.mean([c[2] for c in curves.values()]))
    return curves, macro_auc


def mcnemar_test(y_true, pred_a, pred_b):
    """
    Is the difference between two models on the same test set larger
    than chance? Exact McNemar test on the images where exactly one of the
    two models is right

    Returns: 
    (n_only_a_right, n_only_b_right, p_value)
    """

    y_true = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y_true
    b_ok = np.asarray(pred_b) == y_true
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, float(binomtest(n01, n01 + n10, 0.5).pvalue)


def summary_row(name, y_true, y_pred, y_proba, class_names, n_params=None, train_time=None):
    """
    One row of the method-comparison table
    """

    acc, se = accuracy_with_se(y_true, y_pred)
    rep = per_class_report(y_true, y_pred, class_names)
    _, macro_auc = roc_ovr(y_true, y_proba, class_names)
    return {"model": name, "accuracy": acc, "acc_se": se,
            "macro_f1": rep.loc["macro avg", "f1"], "macro_auc": macro_auc,
            "n_params": n_params, "train_time_s": train_time}


#Saving and loading predictions 
def save_predictions(name, y_true, y_pred, y_proba, class_names, n_params = None, train_time = None, test_files = None):
    """
    Save test-set predictions to results/predictions/<name>.npz
    
    test_files (optional): the image paths in the same order, so that misclassified photos can be shown later
    """

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    y_proba = np.asarray(y_proba, dtype=np.float32)
    if y_proba.shape != (len(y_true), len(class_names)):
        raise ValueError(f"y_proba should have shape (n_test, n_classes), "
                         f"got {y_proba.shape}")
    np.savez(PRED_DIR / f"{name}.npz",
             y_true=np.asarray(y_true), y_pred=np.asarray(y_pred),
             y_proba=y_proba,
             class_names=np.array([str(c) for c in class_names], dtype=str),
             n_params=np.nan if n_params is None else n_params,
             train_time=np.nan if train_time is None else train_time,
             test_files=np.array([] if test_files is None
                                 else [str(f) for f in test_files], dtype=str))
    print(f"Saved {PRED_DIR / f'{name}.npz'}")

def load_predictions(name):
    """
    Load one model's predictions as a dict
    """

    d = np.load(PRED_DIR / f"{name}.npz", allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["class_names"] = [str(c) for c in out["class_names"]]
    for k in ("n_params", "train_time"):
        v = float(out[k])
        out[k] = None if np.isnan(v) else v
    return out


def load_all_predictions():
    """
    All saved models as {name: dict}, checking they share the test set
    """

    preds = {p.stem: load_predictions(p.stem)
             for p in sorted(PRED_DIR.glob("*.npz"))}
    names = list(preds)
    for n in names[1:]:
        if not np.array_equal(preds[n]["y_true"], preds[names[0]]["y_true"]):
            raise ValueError(f"'{n}' and '{names[0]}' were not evaluated on "
                             "the same test set (same images, same order)")
    return preds


def comparison_table(preds):
    """
    Comparison table of all loaded models, best accuracy first
    """
    
    rows = [summary_row(n, d["y_true"], d["y_pred"], d["y_proba"],
                        d["class_names"], d["n_params"], d["train_time"])
            for n, d in preds.items()]
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False) \
                             .reset_index(drop=True)


# Readable model names for tables and figures
MODEL_NAMES = {
    "logreg_pixels": "Logistic regression (pixels)",
    "logreg_hog": "Logistic regression (HOG)",
    "forest_pixels": "Random forest (pixels)",
    "forest_hog": "Random forest (HOG)",
    "forest_colour": "Random forest (colour)",
    "forest_hog_colour": "Random forest (HOG + colour)",
    "boosting_hog": "Gradient boosting (HOG)",
    "boosting_colour": "Gradient boosting (colour)",
    "cnn": "CNN",
    "resnet18": "Pretrained CNN (ResNet-18)",
}


# Kind of model, from the start of the saved name
FAMILIES = [("logreg", "Logistic regression"), ("forest", "Random forest"),
            ("boosting", "Gradient boosting"), ("cnn", "CNN"),
            ("resnet", "Pretrained CNN"), ("pretrained", "Pretrained CNN")]


# LLM-assisted (Claude): generated, reviewed and tested by the group
def model_family(name):
    """Kind of model of a saved name: 'forest_hog' -> 'Random forest', 'cnn_128px' -> 'CNN'"""
    for prefix, family in FAMILIES:
        if name.lower().startswith(prefix):
            return family
    return name


# LLM-assisted (Claude): generated, reviewed and tested by the group
def pretty_name(name):
    """
    Readable name of a saved model, e.g. 'forest_hog' -> 'Random forest (HOG)',
    'cnn_128px' -> 'CNN (128px)', 'cnn' -> 'CNN'
    """
    if name in MODEL_NAMES:
        return MODEL_NAMES[name]
    family = model_family(name)
    if family != name:
        prefix = next(p for p, f in FAMILIES if name.lower().startswith(p))
        rest = name[len(prefix):].strip("_- ").replace("_", " ")
        return f"{family} ({rest})" if rest else family
    return name.replace("_", " ").capitalize()
