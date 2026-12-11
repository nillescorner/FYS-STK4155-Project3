"""
All photos for the project in the same style and color palete (pink)
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from data_utils import FIG_DIR

#colors
PINK = "#d6336c"            #main colour
PINK_DARK = "#a61e55"       #emphasis (best value, baseline text)
PINK_LIGHT = "#f8bbd0"      #backgrounds, training curves
GREY = "#8c8c8c"            #reference lines (chance, baseline)
TEXT = "#333333"
GRID = "#ececec"

#Categorical palette: pink, blue, amber, plum, teal (fixed order, never cycled)
PALETTE = ["#d6336c", "#3a7bd5", "#c8741c", "#7b3fa0", "#2a9d8f"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]
#Sequential pink ramp for heat maps and confusion matrices
PINK_RAMP = ["#fff5f8", "#fce4ec", "#f8bbd0", "#f48fb1", "#ec5f95",
             "#d6336c", "#a61e55", "#6e0f37"]
PINK_CMAP = LinearSegmentedColormap.from_list("pink_ramp", PINK_RAMP)
try:
    mpl.colormaps.register(PINK_CMAP)
except ValueError:                       #already registered (notebook re-run)
    pass


def set_style():
    """
    Common style for all figures, call once at the top of each notebook
    """

    plt.rcParams.update({
        "figure.figsize": (6.4, 4.2),
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "image.cmap": "pink_ramp",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
    })


def save(fig, name):
    """
    Save a figure as PDF (for the report) and PNG (for README/notebooks) in results/figures/
    """

    if fig is None:                      # e.g. no misclassified images to show
        print(f"Nothing to save for {name}")
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    print(f"Saved {FIG_DIR / name}.pdf/.png")


def _text_color(rgba):
    """
    Dark text on light cells, white text on dark cells
    """

    r, g, b = to_rgb(rgba)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else TEXT


def _new_ax(ax, figsize=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


#Plotting the data
def show_examples(X, y, class_names, n_per_class=5, seed=2026):
    """
    Grid of example photos: one row per class
    """

    rng = np.random.default_rng(seed)
    k = len(class_names)
    fig, axes = plt.subplots(k, n_per_class,
                             figsize=(1.6 * n_per_class, 1.7 * k))
    axes = np.atleast_2d(axes)
    for c, name in enumerate(class_names):
        idx = rng.choice(np.flatnonzero(y == c), n_per_class, replace=False)
        for j, i in enumerate(idx):
            ax = axes[c, j]
            ax.imshow(X[i].squeeze(), cmap="gray" if X.shape[-1] == 1 else None)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[c, 0].set_ylabel(name, rotation=0, ha="right", va="center")
    fig.tight_layout()
    return fig

def plot_class_counts(counts, title="Images per class and split"):
    """
    Horizontal bars of class sizes
    `counts` is class_counts(df) from data_utils (rows = classes, columns = train/val/test/All)
    """

    c = counts.drop(index="All", errors="ignore")
    parts = [s for s in ("train", "val", "test") if s in c.columns]
    colors = [PINK, "#ec5f95", PINK_LIGHT]
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(c) + 1.2))
    left = np.zeros(len(c))
    for p, col in zip(parts, colors):
        ax.barh(c.index, c[p], left=left, color=col, label=p,
                edgecolor="white", linewidth=2, height=0.6)
        left += c[p].to_numpy()
    for i, total in enumerate(left):
        ax.text(total + left.max() * 0.01, i, f"{int(total)}", va="center",
                color=TEXT, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Number of images")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=len(parts), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title(title, pad=28)
    return fig


#Hyperparameter search
def plot_heatmap(table, title="", xlabel=None, ylabel=None, fmt=".3f", 
                 cbar_label="Validation accuracy", mark_best=True, ax=None, se_table=None):
    """
    Heatmap search of two-parameter search, eg. depth and trees
    Darkest color gives best parameter
    """

    fig, ax = _new_ax(ax, figsize=(1.0 * table.shape[1] + 2.6,
                                   0.6 * table.shape[0] + 1.8))
    vals = table.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap=PINK_CMAP, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(vals.shape[1]), [str(c) for c in table.columns])
    ax.set_yticks(range(vals.shape[0]), [str(r) for r in table.index])
    ax.set_xlabel(xlabel if xlabel is not None else table.columns.name)
    ax.set_ylabel(ylabel if ylabel is not None else table.index.name)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if np.isfinite(vals[i, j]):
                label = format(vals[i, j], fmt)
                if se_table is not None:
                    label += f"\n± {se_table.to_numpy(dtype=float)[i, j]:{fmt}}"
                ax.text(j, i, label, ha="center", va="center",
                        fontsize=9, color=_text_color(im.cmap(im.norm(vals[i, j]))))
    if mark_best and np.isfinite(vals).any():
        i, j = np.unravel_index(np.nanargmax(vals), vals.shape)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor=TEXT, linewidth=2.2))
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)
    ax.set_title(title)
    return fig


def plot_search_curve(results, param, title="", xlabel=None, logx=True, ylabel="Accuracy", ax=None):
    """
    Training and validation accuracy against one hyperparameter (e.g. C for logistic regression), from a grid_search result
    The gap between the two curves shows over-/underfitting; the best value is marked
    """

    fig, ax = _new_ax(ax)
    r = results.sort_values(param)
    ax.plot(r[param], r["train_acc"], color=PINK_LIGHT, marker="o",
            linestyle="--", label="training")
    ax.plot(r[param], r["val_acc"], color=PINK, marker="o", label="validation")
    best = r.loc[r["val_acc"].idxmax()]
    ax.plot(best[param], best["val_acc"], marker="o", markersize=11,
            markerfacecolor="none", markeredgecolor=TEXT, markeredgewidth=1.8,
            linestyle="none")
    ax.annotate(f"best: {best['val_acc']:.3f}", (best[param], best["val_acc"]),
                textcoords="offset points", xytext=(8, -16), color=TEXT,
                fontsize=10)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or param)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.set_title(title)
    return fig


def plot_training_curves(history, title="", ax=None):
    """
    Loss (and accuracy, if given) per epoch for a network.

    history: dict with lists 'train_loss', 'val_loss' and optionally 'train_acc', 'val_acc'
    """

    has_acc = "val_acc" in history
    if ax is None:
        fig, axes = plt.subplots(1, 2 if has_acc else 1,
                                 figsize=(10, 3.8) if has_acc else (6.4, 4.2))
        axes = np.atleast_1d(axes)
    else:
        fig, axes = ax.figure, np.atleast_1d(ax)
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    pairs = [("loss", "Cross-entropy loss")] + ([("acc", "Accuracy")] if has_acc else [])
    for a, (key, label) in zip(axes, pairs):
        a.plot(epochs, history[f"train_{key}"], color=PINK_LIGHT,
               linestyle="--", label="training")
        a.plot(epochs, history[f"val_{key}"], color=PINK, label="validation")
        a.set_xlabel("Epoch")
        a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        a.set_ylabel(label)
        a.legend()
    fig.suptitle(title, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return fig


#results on the test set
def plot_confusion(cm, class_names, title="", normalize=True, ax=None):
    """
    Confusion matrix (rows = true class, columns = predicted class)

    With normalize=True each row is divided by its total, so the diagonal is
    the recall of each class; the counts are shown in brackets
    """

    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(axis=1, keepdims=True) if normalize else cm
    k = len(class_names)
    fig, ax = _new_ax(ax, figsize=(0.9 * k + 2.8, 0.8 * k + 1.8))
    im = ax.imshow(shown, cmap=PINK_CMAP, vmin=0, vmax=1 if normalize else None)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(range(k), class_names, rotation=35, ha="right")
    ax.set_yticks(range(k), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for i in range(k):
        for j in range(k):
            txt = (f"{shown[i, j]:.2f}\n({int(cm[i, j])})" if normalize
                   else f"{int(cm[i, j])}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                    color=_text_color(im.cmap(im.norm(shown[i, j]))))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Fraction of true class" if normalize else "Count")
    cb.outline.set_visible(False)
    ax.set_title(title)
    return fig


def plot_roc(curves, macro_auc=None, title="", ax=None):
    """
    One-versus-rest ROC curves, one per class, from evaluate.roc_ovr
    Each class gets its own colour AND line style; AUC is in the legend
    """

    fig, ax = _new_ax(ax, figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=1, linestyle=":",
            label="chance")
    for k, (name, (fpr, tpr, a)) in enumerate(curves.items()):
        ax.plot(fpr, tpr, color=PALETTE[k % len(PALETTE)],
                linestyle=LINESTYLES[k % len(LINESTYLES)],
                label=f"{name} (AUC {a:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", fontsize=9)
    if macro_auc is not None:
        title = f"{title}  (macro AUC {macro_auc:.3f})".strip()
    ax.set_title(title)
    return fig

def plot_comparison(table, metric="accuracy", se="acc_se", chance=None, title="Test accuracy of all methods", ax=None):
    """
    Bar chart of one metric for all models, with error bars of one standard error
    `table` is evaluate.comparison_table(...)

    chance: draw a dashed line at e.g. 1/n_classes or the majority class
    """

    t = table.sort_values(metric)
    fig, ax = _new_ax(ax, figsize=(6.4, 0.6 * len(t) + 1.4))
    y = np.arange(len(t))
    err = t[se] if se in t.columns else None
    ax.barh(y, t[metric], xerr=err, color=PINK, height=0.55,
            error_kw={"ecolor": TEXT, "capsize": 4, "elinewidth": 1.4})
    for i, (v, e) in enumerate(zip(t[metric], err if err is not None else [0] * len(t))):
        ax.text(v + e + 0.01, i, f"{v:.3f}" + (f" ± {e:.3f}" if e else ""),
                va="center", color=TEXT, fontsize=10)
    ax.set_yticks(y, t["model"])
    ax.grid(axis="y", visible=False)
    if chance is not None:
        ax.axvline(chance, color=GREY, linestyle="--", linewidth=1.2)
        ax.text(chance, -0.55, " chance", color=GREY, fontsize=9,
                va="bottom", ha="left")
    ax.set_xlim(0, min(1.0, (t[metric] + (err if err is not None else 0)).max() + 0.15))
    ax.set_xlabel(metric.replace("_", " ").capitalize())
    ax.set_title(title)
    return fig


def plot_per_class_f1(reports, class_names, title="F1 score per class"):
    """
    Grouped bars: F1 per class for several models
    reports: dict {model name: evaluate.per_class_report(...)}
    """

    names = list(reports)
    k = len(class_names)
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(max(6.4, 1.3 * k + 1.5), 4.2))
    x = np.arange(k)
    for m, name in enumerate(names):
        f1 = reports[name].loc[class_names, "f1"].to_numpy()
        ax.bar(x + (m - (len(names) - 1) / 2) * w, f1, width=w * 0.92,
               color=PALETTE[m % len(PALETTE)], label=name)
    ax.set_xticks(x, class_names, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 score")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(names), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title(title, pad=28)
    return fig


def plot_cost_vs_accuracy(table, title="Accuracy against training time"):
    """
    Each model as a point: training time (log scale) against test
    accuracy with its standard error
    Shows what each gain costs. All points are pink; the label names the
    model. Labels that would overlap are moved down
    """

    t = table.dropna(subset=["train_time_s"]).sort_values("accuracy", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for _, row in t.iterrows():
        ax.errorbar(row["train_time_s"], row["accuracy"], yerr=row["acc_se"], fmt="o",
                    color=PINK, markersize=9, capsize=4, markeredgecolor="white",
                    markeredgewidth=1.5, ecolor=PINK_LIGHT, elinewidth=2)
    ax.set_xscale("log")
    lo, hi = t["train_time_s"].min(), t["train_time_s"].max()
    ax.set_xlim(lo / 3, hi * 30)                  # room for the labels on the right
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed = []                                   # text boxes already drawn
    for _, row in t.iterrows():
        ann = ax.annotate(row["model"], (row["train_time_s"], row["accuracy"]),
                          textcoords="offset points", xytext=(10, 0), color=TEXT,
                          fontsize=9.5, va="center")
        for dy in [0, -11, 11, -22, 22, -33, 33, -44, 44]:
            ann.xyann = (10, dy)
            box = ann.get_window_extent(renderer).expanded(1.02, 1.1)
            if not any(box.overlaps(b) for b in placed):
                break
        placed.append(box)
    ax.set_xlabel("Training time of the final model (s)")
    ax.set_ylabel("Test accuracy")
    ax.set_title(title)
    return fig


#what the models have learned
def plot_feature_importance(importances, names=None, top=20, title="Feature importance", ax=None):
    """
    The `top` most important features as horizontal bars
    (model.feature_importances_ for a forest)
    """

    imp = np.asarray(importances)
    names = names if names is not None else [f"feature {i}" for i in range(len(imp))]
    order = np.argsort(imp)[::-1][:top][::-1]
    fig, ax = _new_ax(ax, figsize=(6.4, 0.28 * len(order) + 1.2))
    ax.barh(range(len(order)), imp[order], color=PINK, height=0.65)
    ax.set_yticks(range(len(order)), [names[i] for i in order], fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_title(title)
    return fig


def plot_importance_image(importances, image_shape, title="Pixel importance"):
    """
    For models trained on raw pixels: the importance of each pixel drawn
    as an image (summed over colour channels)
    Shows where in the photo the model looks
    """
    imp = np.asarray(importances).reshape(image_shape)
    if imp.ndim == 3:
        imp = imp.sum(axis=-1)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(imp, cmap=PINK_CMAP)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Importance")
    cb.outline.set_visible(False)
    ax.set_title(title)
    return fig


def show_misclassified(X, y_true, y_pred, class_names, n=12, seed=2026, y_proba=None, title="Misclassified test images"):
    """
    Grid of misclassified test images, captioned 'true -> predicted'
    (and the predicted probability if y_proba is given)
    """
    
    wrong = np.flatnonzero(np.asarray(y_true) != np.asarray(y_pred))
    if len(wrong) == 0:
        print("No misclassified images.")
        return None
    rng = np.random.default_rng(seed)
    idx = rng.choice(wrong, min(n, len(wrong)), replace=False)
    cols = min(6, len(idx))
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.7 * rows),
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, idx):
        ax.imshow(X[i].squeeze(), cmap="gray" if X.shape[-1] == 1 else None)
        cap = f"{class_names[y_true[i]]}\n→ {class_names[y_pred[i]]}"
        if y_proba is not None:
            cap += f" ({y_proba[i, y_pred[i]]:.2f})"
        ax.set_title(cap, fontsize=8, fontweight="normal", color=TEXT)
    fig.suptitle(title, fontweight="bold", color=TEXT)
    return fig

#The data: extra figures for 01_data_overview
def plot_aspect_ratios(sizes, title="Shape of the original photos"):
    """
    Histogram of height / width of the original photos (from
    data_utils.image_sizes). Values above 1 are portrait photos; the dashed
    line marks a square
    """

    fig, ax = plt.subplots()
    a = sizes["aspect"].clip(0.4, 2.0)
    ax.hist(a, bins=np.arange(0.4, 2.05, 0.05), color=PINK,
            edgecolor="white", linewidth=1)
    ax.axvline(1.0, color=GREY, linestyle="--", linewidth=1.2)
    ax.text(1.0, ax.get_ylim()[1] * 0.95, " square", color=GREY, fontsize=9,
            va="top")
    ax.set_xlabel("Height / width")
    ax.set_ylabel("Number of photos")
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    return fig



def show_preprocessing(path, size=64, title="From photo to input"):
    """
    One photo as downloaded and after the centre crop, at the resolution
    the models see (size x size pixels)
    """

    from PIL import Image, ImageOps
    from data_utils import load_image
    original = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    panels = [(np.asarray(original), f"original\n{original.width}×{original.height}"),
              (load_image(path, size, crop="center"), f"centre crop\n{size}×{size}")]
    aspect = original.width / original.height
    fig, axes = plt.subplots(1, 2, figsize=(2.9 * (aspect + 1) + 0.3, 3.6),
                             gridspec_kw={"width_ratios": [aspect, 1]},
                             layout="constrained")
    for ax, (img, cap) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(cap, fontsize=10, fontweight="normal", color=TEXT)
        ax.axis("off")
    fig.canvas.draw()
    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    fig.suptitle(title, fontweight="bold", color=TEXT, x=(left + right) / 2)
    return fig



def plot_mean_images(X, y, class_names, title="Average image of each class"):
    """
    The pixel-wise mean of all images of each class. If the classes differ
    only in what the photos have in common (pose, framing, colour), it shows
    up here
    """

    k = len(class_names)
    fig, axes = plt.subplots(1, k, figsize=(2.1 * k, 2.7), layout="constrained")
    for c, ax in enumerate(np.atleast_1d(axes)):
        mean = X[y == c].astype(np.float32).mean(axis=0) / 255.0
        ax.imshow(mean.squeeze(), cmap="gray" if X.shape[-1] == 1 else None)
        ax.set_title(f"{class_names[c]}\n(n = {int(np.sum(y == c))})",
                     fontsize=9, fontweight="normal", color=TEXT)
        ax.axis("off")
    fig.suptitle(title, fontweight="bold", color=TEXT)
    return fig



def show_hog(image, pixels_per_cell=8, title="HOG features of one photo"):
    """
    One photo in grey scale next to its HOG description: in each cell of
    pixels_per_cell x pixels_per_cell pixels, the strength of the edges in
    each direction. This is what the trees see when trained on HOG features
    """

    from skimage.feature import hog
    gray = image.mean(axis=-1) if image.shape[-1] == 3 else image[..., 0]
    _, vis = hog(gray, orientations=9,
                 pixels_per_cell=(pixels_per_cell, pixels_per_cell),
                 cells_per_block=(2, 2), visualize=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), layout="constrained")
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("grey scale", fontsize=10, fontweight="normal", color=TEXT)
    axes[1].imshow(vis, cmap=PINK_CMAP)
    axes[1].set_title(f"HOG, {pixels_per_cell}×{pixels_per_cell} cells",
                      fontsize=10, fontweight="normal", color=TEXT)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontweight="bold", color=TEXT)
    return fig


# Diverging map for signed values: blue (negative) - light grey - pink (positive)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "blue_grey_pink", ["#1f4e99", "#3a7bd5", "#a9c4ec", "#f0f0f0",
                       "#f48fb1", "#d6336c", "#8f1747"])



def plot_weight_images(coef, image_shape, class_names,
                       title="Logistic-regression weights per class"):
    """
    The weights of a linear model on raw pixels, drawn as one image per class
    (summed over the colour channels). Pink pixels push the prediction
    towards the class, blue pixels away from it, grey pixels do not matter.
    All panels share one colour scale, symmetric around zero
    """

    W = np.asarray(coef).reshape(len(class_names), *image_shape)
    if W.ndim == 4:
        W = W.sum(axis=-1)
    lim = np.abs(W).max()
    k = len(class_names)
    fig, axes = plt.subplots(1, k, figsize=(2.1 * k + 0.8, 2.8), layout="constrained")
    for c, ax in enumerate(np.atleast_1d(axes)):
        im = ax.imshow(W[c], cmap=DIVERGING_CMAP, vmin=-lim, vmax=lim)
        ax.set_title(class_names[c], fontsize=9, fontweight="normal", color=TEXT)
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Weight")
    cb.outline.set_visible(False)
    fig.suptitle(title, fontweight="bold", color=TEXT)
    return fig



def plot_hog_importance(importances, layout, example_image=None,
                        title="Where the trees find information (HOG)"):
    """
    Feature importances of a tree model trained on HOG features, summed
    (a) over edge directions, giving a map of the image: which areas matter;
    (b) over positions, giving the importance of each edge direction.
    `layout` is data_utils.hog_layout(...). If example_image is given, the
    map is drawn on top of it
    """

    imp = np.asarray(importances)
    nb, no = layout["n_blocks"], layout["orientations"]
    spatial = np.zeros((nb, nb))
    np.add.at(spatial, (layout["row"], layout["col"]), imp)
    by_dir = np.bincount(layout["orientation"], weights=imp, minlength=no)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    if example_image is not None:
        ax.imshow(example_image.squeeze(), extent=(0, nb, nb, 0),
                  cmap="gray" if example_image.shape[-1] == 1 else None)
        im = ax.imshow(spatial, cmap=PINK_CMAP, alpha=0.75, extent=(0, nb, nb, 0))
    else:
        im = ax.imshow(spatial, cmap=PINK_CMAP)
    ax.axis("off")
    ax.set_title("importance per image area", fontsize=10, fontweight="normal",
                 color=TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)

    ax = axes[1]
    angles = np.arange(no) * 180 / no
    ax.bar(angles, by_dir, width=180 / no * 0.8, color=PINK, align="edge")
    ax.set_xticks(np.arange(0, 181, 45),
                  ["0°\n(vertical edge)", "45°", "90°\n(horizontal edge)", "135°", "180°"])
    ax.set_xlabel("Gradient direction")
    ax.set_ylabel("Summed importance")
    ax.grid(axis="x", visible=False)
    ax.set_title("importance per edge direction", fontsize=10,
                 fontweight="normal", color=TEXT)
    fig.suptitle(title, fontweight="bold", color=TEXT)
    return fig



def plot_learning_curve(curves, title="Accuracy against number of training images",
                        chance=None, ax=None):
    """
    Learning curves from classical_models.learning_curve.
    curves: dict {model name: DataFrame}. Validation accuracy is the solid
    line (mean over repeats, band = one standard deviation); training
    accuracy is dashed, in the same colour
    """

    fig, ax = _new_ax(ax)
    for k, (name, df) in enumerate(curves.items()):
        g = df.groupby("n_train")
        col = PALETTE[k % len(PALETTE)]
        n = np.array(list(g.groups))
        v_mean, v_std = g["val_acc"].mean().to_numpy(), g["val_acc"].std().fillna(0).to_numpy()
        ax.plot(n, g["train_acc"].mean(), color=col, linestyle="--", linewidth=1.5,
                alpha=0.8)
        ax.plot(n, v_mean, color=col, marker="o", label=name)
        ax.fill_between(n, v_mean - v_std, v_mean + v_std, color=col, alpha=0.15,
                        linewidth=0)
    if chance is not None:
        ax.axhline(chance, color=GREY, linestyle=":", linewidth=1.2)
    ax.plot([], [], color=TEXT, linestyle="--", linewidth=1.5, label="training (dashed)")
    ax.set_xlabel("Number of training images")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right")
    ax.set_title(title)
    return fig



def show_image_grid(X, idx, captions, title="", cols=6):
    """
    Any set of images X[idx] in a grid, each with its own caption
    """

    idx = list(idx)
    if len(idx) == 0:
        print("No images to show.")
        return None
    cols = min(cols, len(idx))
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.7 * rows),
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i, cap in zip(axes, idx, captions):
        ax.imshow(X[i].squeeze(), cmap="gray" if X.shape[-1] == 1 else None)
        ax.set_title(cap, fontsize=8, fontweight="normal", color=TEXT)
    fig.suptitle(title, fontweight="bold", color=TEXT)
    return fig
