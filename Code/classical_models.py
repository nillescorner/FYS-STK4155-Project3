"""
Logistic regression and tree-based ensembles, plus a hyperparameter search on a validation set
"""

import itertools
import time
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from data_utils import SEED


#Model constructors: one function per method, hyperparameters as arguments
def make_logreg(C = 1.0, max_iter = 2000): 
    """
    Multinomial (softmax) logistic regression with L2 penalty

    C is the inverse regularisation stregnth: small C = stron penalty
    In the notation of the lecture notes, lambda = 1 / (C * n_samples)
    Expects flattened and standardised inputs (flatten_and_scale)
    """

    return LogisticRegression(C = C, max_iter = max_iter, random_state=SEED)


def make_forest(n_trees = 200, max_depth = None, max_features = "sqrt", criterion = "gini", min_samples_leaf = 1, oob_score = False):
    """
    Random forest: bagging of trees + a random feature subset per split

    max_features = "sqrt" means sqrt(p) features a tried at each split
    citerion is "gini" or "entropy"
    oob_score = True: also estimate the accuracy on the out-of-bag samples
    (the training images each tree did not see), stored in model.oob_score_
    n_jobs = -1 trains the trees on all CPU cores (same result, faster)
    """

    return RandomForestClassifier(n_estimators = n_trees, max_depth = max_depth, max_features = max_features, criterion = criterion, min_samples_leaf = min_samples_leaf, oob_score = oob_score, n_jobs = -1, random_state=SEED)


def make_boosting(n_estimators = 200, learning_rate = 0.1, max_depth = None, max_leaf_nodes = 31, l2_regularzation = 0.0):
    """
    Gradient boosting with histogram-binned features (fast on many features) 
    Each new tree fits the gradient of the nultinomial cross-entropy, learning_rate shrinks each tree's contribution. 

    Early stopping is switched off so that n_estimators means exactly what it says in the hyperparameter search
    """

    return HistGradientBoostingClassifier(max_iter = n_estimators, learning_rate=learning_rate, max_depth=max_depth, max_leaf_nodes=max_leaf_nodes, l2_regularization=l2_regularzation, early_stopping=False, random_state=SEED)


#Training helpers
def fit_timed(model, X, y): 
    """
    Fit the model and return (model, training time in seconds)
    """

    t0 = time.perf_counter()
    model.fit(X, y)

    return model, time.perf_counter() - t0

def count_parameters(model):
    """
    Number of fitted parameters, for the table of the model size
    
    Logistic regression: weights + intercepts
    Forests and boosing: total number of tree nodes (each node stores a split feature and threshold, or a leaf value)
    """

    if isinstance(model, LogisticRegression):
        return int(model.coef_.size + model.intercept_.size)
    if isinstance(model, RandomForestClassifier):
        return int(sum(est.tree_.node_count for est in model.estimators_))
    if isinstance(model, HistGradientBoostingClassifier):
        #_predictors: one list per iteration, one tree per class
        return int(sum(len(tree.nodes) for it in model._predictors for tree in it))

    raise TypeError(f"Don't know how to count parameters of {type(model)}")


def grid_search(make_model, param_grid, X_train, y_train, X_val, y_val, verbose = True):
    """
    Train one model per combination of hyperparameters and score it on the validation set, the test set is never touched here

    Parameters:
    make_model: a constructor such as make_forest
    param_grid: dict {argument name: list of values}

    Returns:
    DataFrame with one row per combination: the hyperparameters, train_acc, val_acc, train_time and n_params
    """

    names = list(param_grid)
    combos = list(itertools.product(*param_grid.values()))
    rows = []
    for k, values in enumerate(combos, 1):
        params = dict(zip(names, values))
        model, t = fit_timed(make_model(**params), X_train, y_train)
        row = {**params,
               "train_acc": float(np.mean(model.predict(X_train) == y_train)),
               "val_acc": float(np.mean(model.predict(X_val) == y_val)),
               "train_time": t,
               "n_params": count_parameters(model)}
        rows.append(row)
        if verbose:
            print(f"[{k}/{len(combos)}] {params}  val_acc={row['val_acc']:.3f}  "
                  f"({t:.1f} s)")
    return pd.DataFrame(rows)


def best_params(results, score="val_acc"):
    """
    The hyperparameters of the best row in a grid_search result
    """

    meta = {"train_acc", "val_acc", "train_time", "n_params", "val_se"}
    best = results.loc[results[score].idxmax()]
    params = {}
    for k, v in best.items():
        if k in meta:
            continue
        if pd.isna(v):                      #max_depth=None
            v = None
        elif isinstance(v, float) and v.is_integer() and k != "learning_rate" \
                and k != "C":
            v = int(v)                      #pandas may turn ints into floats
        params[k] = v
    return params


def to_grid(results, row, col, value="val_acc"):
    """
    Pivot a two-parameter grid_search result into a table for a heat map
    None values (e.g. max_depth=None) are shown as the string 'None'
    """

    def label(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "None"
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v

    r = results.copy()
    for c in (row, col):
        r[c] = [label(v) for v in r[c]]
    return r.pivot(index=row, columns=col, values=value)


def final_fit_predict(make_model, params, X_fit, y_fit, X_test):
    """
    Train the final model with the chosen hyperparameters and predict the
    test set once

    Returns: model, training time (s), y_pred, y_proba
    """

    model, t = fit_timed(make_model(**params), X_fit, y_fit)
    return model, t, model.predict(X_test), model.predict_proba(X_test)


def learning_curve(make_model, params, X_train, y_train, X_val, y_val,
                   fractions=(0.1, 0.25, 0.5, 0.75, 1.0), n_repeats=5,
                   standardize=False):
    """
    Validation accuracy when the model is trained on only a fraction of the
    training images. Each fraction is drawn n_repeats times (stratified by
    class, different seed each time), so the spread shows how much the result
    depends on which images were drawn

    standardize = True fits a StandardScaler on the drawn subset first
    (needed for logistic regression, not for trees)

    Returns: DataFrame with columns fraction, n_train, repeat, train_acc, val_acc
    """

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    rows = []
    for frac in fractions:
        for r in range(n_repeats):
            if frac < 1.0:
                Xs, _, ys, _ = train_test_split(X_train, y_train, train_size=frac,
                                                stratify=y_train, random_state=SEED + r)
            else:
                Xs, ys = X_train, y_train
            Xv = X_val
            if standardize:
                scaler = StandardScaler().fit(Xs)
                Xs, Xv = scaler.transform(Xs), scaler.transform(X_val)
            model = make_model(**params).fit(Xs, ys)
            rows.append({"fraction": frac, "n_train": len(ys), "repeat": r,
                         "train_acc": float(np.mean(model.predict(Xs) == ys)),
                         "val_acc": float(np.mean(model.predict(Xv) == y_val))})
    return pd.DataFrame(rows)