"""
All figures of the project, in one common style with a pink palette, sized
for the two-column report (revtex).

LLM-assisted (Claude, code generation): every function in this file was
written with an LLM and then tested by the group. Adjust these tags to the
exact format in the course's LLM_Usage_Declaration_Guidelines.md.

Figures are made at the size they are printed, so the text in them has the
same size as the text of the report:

    COL_W  = 3.4 in   one column   -> \\includegraphics[width=\\columnwidth]{...}   in figure
    PAGE_W = 7.0 in   both columns -> \\includegraphics[width=\\textwidth]{...}     in figure*

Use in every notebook (both of us, also for the CNN):

    from plotting import *
    set_style()                       # once, at the top of the notebook
    fig = plot_confusion(cm, class_names, title="Random forest")
    save(fig, "confusion_forest")     # -> results/figures/confusion_forest.pdf/.png

For figures with several panels made in a notebook, use page_subplots
instead of plt.subplots(..., figsize=(17, 4)), and keep fig.tight_layout():

    fig, axes = page_subplots(1, 3, height=2.4)

Colour rules used throughout
----------------------------
* PINK is the main colour: a single series (one model, one curve) is pink.
* PINK_CMAP (white -> dark pink) is used for every heat map and confusion
  matrix, so "darker = larger" means the same thing in all figures.
* PALETTE is used when several series are shown together (classes in the ROC
  plot, models side by side). It starts with pink; the other colours keep
  neighbouring colours distinguishable for readers with red-green colour
  blindness. Several lines in one plot also get different line styles.
"""

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from data_utils import FIG_DIR

# --------------------------------------------------------------------------
# Sizes of the report (revtex4-2, two columns)
# --------------------------------------------------------------------------
COL_W = 3.4        # inches, \columnwidth
PAGE_W = 7.0       # inches, \textwidth
FONT = 8           # pt, base font size in the figures (report body text is 10 pt)

# --------------------------------------------------------------------------
# Colours
# --------------------------------------------------------------------------
PINK = "#d6336c"            # main colour
PINK_DARK = "#a61e55"       # emphasis
PINK_LIGHT = "#f8bbd0"      # training curves, error bars
GREY = "#8c8c8c"            # reference lines (chance, baseline)
TEXT = "#333333"
GRID = "#ececec"

# Categorical palette: pink, blue, amber, plum, teal (fixed order, never cycled)
PALETTE = ["#d6336c", "#3a7bd5", "#c8741c", "#7b3fa0", "#2a9d8f"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]

# Sequential pink ramp for heat maps and confusion matrices
PINK_RAMP = ["#fff5f8", "#fce4ec", "#f8bbd0", "#f48fb1", "#ec5f95",
             "#d6336c", "#a61e55", "#6e0f37"]
PINK_CMAP = LinearSegmentedColormap.from_list("pink_ramp", PINK_RAMP)

# Diverging map for signed values: blue (negative) - light grey - pink (positive)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "blue_grey_pink", ["#1f4e99", "#3a7bd5", "#a9c4ec", "#f0f0f0",
                       "#f48fb1", "#d6336c", "#8f1747"])

for _cmap in (PINK_CMAP, DIVERGING_CMAP):
    try:
        mpl.colormaps.register(_cmap)
    except ValueError:                   # already registered (notebook re-run)
        pass


# LLM-assisted (Claude): generated, reviewed and tested by the group
def set_style(font=FONT):
    """
    Common look for all figures, sized for the report. Call once at the top
    of each notebook. font is the base font size in points
    """

    plt.rcParams.update({
        "figure.figsize": (COL_W, 2.4),
        "figure.dpi": 150,              # on screen in the notebook
        "savefig.dpi": 300,             # the PNG files
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "font.size": font,
        "axes.titlesize": font + 0.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 4,
        "axes.labelsize": font,
        "axes.labelpad": 2,
        "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.6,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.labelsize": font - 1,
        "ytick.labelsize": font - 1,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "legend.frameon": False,
        "legend.fontsize": font - 1,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "patch.linewidth": 0.5,
        "figure.titlesize": font + 1,
        "figure.titleweight": "bold",
        "image.cmap": "pink_ramp",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
    })


# LLM-assisted (Claude): generated, reviewed and tested by the group
def _fs(delta=0):
    """Font size relative to the base font size of set_style"""
    return plt.rcParams["font.size"] + delta


# LLM-assisted (Claude): generated, reviewed and tested by the group
def short_name(name):
    """
    Readable class name for figures: 'ingrid-sweater-3' -> 'Ingrid',
    'no-frills-sweater' -> 'No Frills'
    """

    s = re.sub(r"[-_]?sweater([-_]?\d+)?$", "", str(name))
    s = re.sub(r"[-_]\d+$", "", s)
    return s.replace("-", " ").replace("_", " ").title()


# LLM-assisted (Claude): generated, reviewed and tested by the group
def page_subplots(nrows=1, ncols=1, height=None, width=PAGE_W, **kwargs):
    """
    plt.subplots at the width of the report page (both columns). Use for
    figures with several panels side by side; include with figure* in LaTeX.
    height defaults to 2.3 in per row
    """

    height = height if height is not None else 2.3 * nrows
    return plt.subplots(nrows, ncols, figsize=(width, height), **kwargs)


# LLM-assisted (Claude): generated, reviewed and tested by the group
def save(fig, name):
    """
    Save a figure as PDF (for the report) in results/figures/
    """

    if fig is None:                      # e.g. no misclassified images to show
        print(f"Nothing to save for {name}")
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    w, h = fig.get_size_inches()
    print(f"Saved {FIG_DIR / name}.pdf  ({w:.1f} x {h:.1f} in: "
          f"{'one column' if w <= COL_W + 0.3 else 'full page width'})")


# LLM-assisted (Claude): generated, reviewed and tested by the group
def _text_color(rgba):
    """Dark text on light cells, white text on dark cells"""
    r, g, b = to_rgb(rgba)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else TEXT


# LLM-assisted (Claude): generated, reviewed and tested by the group
def _new_ax(ax, figsize=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        fig = ax.figure
    return fig, ax


# LLM-assisted (Claude): generated, reviewed and tested by the group
def _image_axes(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# --------------------------------------------------------------------------
# The data
# --------------------------------------------------------------------------
# LLM-assisted (Claude): generated, reviewed and tested by the group
def show_examples(X, y, class_names, n_per_class=5, seed=2026, width=COL_W):
    """Grid of example photos: one row per class"""

    rng = np.random.default_rng(seed)
    k = len(class_names)
    cell = (width - 0.6) / n_per_class
    fig, axes = plt.subplots(k, n_per_class, figsize=(width, cell * k + 0.05),
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.04, hspace=0.04)
    axes = np.atleast_2d(axes)
    for c, name in enumerate(class_names):
        idx = rng.choice(np.flatnonzero(y == c), n_per_class, replace=False)
        for j, i in enumerate(idx):
            axes[c, j].imshow(X[i].squeeze(), cmap="gray" if X.shape[-1] == 1 else None)
            _image_axes(axes[c, j])
        axes[c, 0].set_ylabel(short_name(name), rotation=0, ha="right", va="center",
                              fontsize=_fs(-0.5))
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_class_counts(counts, title="Images per class and split"):
    """
    Horizontal bars of class sizes. `counts` is class_counts(df) from
    data_utils (rows = classes, columns = train/val/test/All)
    """

    c = counts.drop(index="All", errors="ignore")
    parts = [s for s in ("train", "val", "test") if s in c.columns]
    colors = [PINK, "#ec5f95", PINK_LIGHT]
    fig, ax = plt.subplots(figsize=(COL_W, 0.3 * len(c) + 0.9), layout="constrained")
    left = np.zeros(len(c))
    labels = [short_name(n) for n in c.index]
    for p, col in zip(parts, colors):
        ax.barh(labels, c[p], left=left, color=col, label=p,
                edgecolor="white", linewidth=1, height=0.6)
        left += c[p].to_numpy()
    for i, total in enumerate(left):
        ax.text(total + left.max() * 0.01, i, f"{int(total)}", va="center",
                color=TEXT, fontsize=_fs(-1))
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.12)
    ax.set_xlabel("Number of images")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=len(parts), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_title(title, pad=16)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_aspect_ratios(sizes, title="Shape of the original photos"):
    """
    Histogram of height / width of the original photos (from
    data_utils.image_sizes). Values above 1 are portrait photos; the dashed
    line marks a square
    """

    fig, ax = plt.subplots(figsize=(COL_W, 2.2), layout="constrained")
    a = sizes["aspect"].clip(0.4, 2.0)
    ax.hist(a, bins=np.arange(0.4, 2.05, 0.05), color=PINK,
            edgecolor="white", linewidth=0.5)
    ax.axvline(1.0, color=GREY, linestyle="--", linewidth=1)
    ax.text(1.0, ax.get_ylim()[1] * 0.95, " square", color=GREY, fontsize=_fs(-1),
            va="top")
    ax.set_xlabel("Height / width")
    ax.set_ylabel("Number of photos")
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def show_preprocessing(path, size=64, title="From photo to input"):
    """
    One photo as downloaded and after the centre crop, at the resolution
    the models see (size x size pixels)
    """

    from PIL import Image, ImageOps
    from data_utils import load_image
    original = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    panels = [(np.asarray(original), f"original, {original.width}×{original.height}"),
              (load_image(path, size, crop="center"), f"centre crop, {size}×{size}")]
    aspect = original.width / original.height
    img_h = (COL_W - 0.1) / (aspect + 1)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, img_h + 0.45),
                             gridspec_kw={"width_ratios": [aspect, 1]},
                             layout="constrained")
    for ax, (img, cap) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(cap, fontsize=_fs(-1), fontweight="normal", color=TEXT)
        ax.axis("off")
    fig.canvas.draw()
    left = min(ax.get_position().x0 for ax in axes)
    right = max(ax.get_position().x1 for ax in axes)
    fig.suptitle(title, x=(left + right) / 2)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_mean_images(X, y, class_names, title="Average image of each class"):
    """
    The pixel-wise mean of all images of each class. If the classes differ
    only in what the photos have in common (pose, framing, colour), it shows
    up here
    """

    k = len(class_names)
    cell = (COL_W - 0.1) / k
    fig, axes = plt.subplots(1, k, figsize=(COL_W, cell + 0.55), layout="constrained")
    for c, ax in enumerate(np.atleast_1d(axes)):
        mean = X[y == c].astype(np.float32).mean(axis=0) / 255.0
        ax.imshow(mean.squeeze(), cmap="gray" if X.shape[-1] == 1 else None)
        ax.set_title(f"{short_name(class_names[c])}\nn = {int(np.sum(y == c))}",
                     fontsize=_fs(-1.5), fontweight="normal", color=TEXT)
        ax.axis("off")
    fig.suptitle(title)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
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
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.95), layout="constrained")
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("grey scale", fontsize=_fs(-1), fontweight="normal", color=TEXT)
    axes[1].imshow(vis, cmap=PINK_CMAP)
    axes[1].set_title(f"HOG, {pixels_per_cell}×{pixels_per_cell} cells",
                      fontsize=_fs(-1), fontweight="normal", color=TEXT)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    return fig


# --------------------------------------------------------------------------
# Hyperparameter search
# --------------------------------------------------------------------------
# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_heatmap(table, title="", xlabel=None, ylabel=None, fmt=".3f",
                 cbar_label="Validation accuracy", mark_best=True, ax=None,
                 width=None, se_table=None, vmin=None, vmax=None):
    """
    Heat map of a two-parameter search, e.g. to_grid(res, 'max_depth',
    'n_trees'). The best cell gets a dark outline.
    The figure is one column wide, or the full page for more than 5 columns
    (or set width yourself). vmin/vmax fix the colour scale, e.g. to make
    several heat maps comparable
    """
    vals = table.to_numpy(dtype=float)
    nr, nc = vals.shape
    if width is None:
        width = COL_W if nc <= 5 else PAGE_W
    fig, ax = _new_ax(ax, figsize=(width, min(0.45 * nr + 1.0, 0.85 * width)))
    im = ax.imshow(vals, cmap=PINK_CMAP, aspect="auto", vmin=vmin, vmax=vmax)

    # White lines between the cells
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, nc, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nr, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    ax.set_xticks(range(nc), [str(c) for c in table.columns])
    ax.set_yticks(range(nr), [str(r) for r in table.index])
    ax.tick_params(length=0, labelsize=_fs(0.5))
    ax.set_xlabel(xlabel if xlabel is not None else table.columns.name, fontsize=_fs(1))
    ax.set_ylabel(ylabel if ylabel is not None else table.index.name, fontsize=_fs(1))

    # Values in the cells
    se_vals = se_table.to_numpy(dtype=float) if se_table is not None else None
    for i in range(nr):
        for j in range(nc):
            if np.isfinite(vals[i, j]):
                label = format(vals[i, j], fmt)
                if se_vals is not None:
                    label += "\n± " + format(se_vals[i, j], fmt)
                ax.text(j, i, label, ha="center", va="center",
                        fontsize=_fs(0), linespacing=1.1,
                        color=_text_color(im.cmap(im.norm(vals[i, j]))))

    # Dark frame around the best cell
    if mark_best and np.isfinite(vals).any():
        i, j = np.unravel_index(np.nanargmax(vals), vals.shape)
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor="#2b0a1a", linewidth=1.8, zorder=3))

    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
    cb.set_label(cbar_label, fontsize=_fs(0))
    cb.ax.tick_params(labelsize=_fs(-1), length=2)
    cb.outline.set_visible(False)
    ax.set_title(title, fontsize=_fs(1.5), fontweight="bold")
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_search_curve(results, param, title="", xlabel=None, logx=True,
                      ylabel="Accuracy", chance=None, ax=None):
    """
    Training and validation accuracy against one hyperparameter (e.g. C
    for logistic regression), from a grid_search result. The gap between the
    two curves shows over-/underfitting; the best value is marked.
    chance: if given, draws a dotted line at that accuracy (e.g. 1/K).
    """
    fig, ax = _new_ax(ax, figsize=(COL_W, COL_W * 0.75))
    r = results.sort_values(param)
    ax.plot(r[param], r["train_acc"], color=PINK_LIGHT, marker="o",
            linestyle="--", linewidth=1.8, markersize=5, label="Training")
    ax.plot(r[param], r["val_acc"], color=PINK, marker="o",
            linewidth=1.8, markersize=5, label="Validation")
    if chance is not None:
        ax.axhline(chance, color=GREY, linestyle=":", linewidth=1.4,
                   label="Chance level")

    best = r.loc[r["val_acc"].idxmax()]
    ax.plot(best[param], best["val_acc"], marker="o", markersize=10,
            markerfacecolor="none", markeredgecolor=TEXT, markeredgewidth=1.5,
            linestyle="none")
    ax.annotate(f"best: {best['val_acc']:.3f}", (best[param], best["val_acc"]),
                textcoords="offset points", xytext=(8, -14), color=TEXT,
                fontsize=_fs(1))

    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or param, fontsize=_fs(2))
    ax.set_ylabel(ylabel, fontsize=_fs(2))
    ax.tick_params(labelsize=_fs(1))
    ax.legend(fontsize=_fs(1))
    ax.set_title(title, fontsize=_fs(2), fontweight="bold")
    fig.tight_layout()
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_training_curves(history, title="", ax=None):
    """
    Loss (and accuracy, if given) per epoch for a network.

    history: dict with lists 'train_loss', 'val_loss' and optionally
    'train_acc', 'val_acc'. With accuracy the figure is two panels, full page
    width; without it one column
    """

    has_acc = "val_acc" in history
    if ax is None:
        if has_acc:
            fig, axes = page_subplots(1, 2, height=2.2, layout="constrained")
        else:
            fig, axes = plt.subplots(figsize=(COL_W, 2.3), layout="constrained")
        axes = np.atleast_1d(axes)
    else:
        fig, axes = ax.figure, np.atleast_1d(ax)
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    pairs = [("loss", "Cross-entropy loss")] + ([("acc", "Accuracy")] if has_acc else [])
    for a, (key, label) in zip(axes, pairs):
        a.plot(epochs, history[f"train_{key}"], color=PINK_LIGHT,
               linestyle="--", label="training")
        a.plot(epochs, history[f"val_{key}"], color=PINK, label="validation")
        if "best_epoch" in history:
            a.axvline(history["best_epoch"], color=GREY, linestyle=":", linewidth=1)
        a.set_xlabel("Epoch")
        a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        a.set_ylabel(label)
        a.legend()
    if title:
        fig.suptitle(title)
    return fig


# --------------------------------------------------------------------------
# Results on the test set
# --------------------------------------------------------------------------
# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_confusion(cm, class_names, title="", normalize=True, ax=None):
    """
    Confusion matrix (rows = true class, columns = predicted class).

    With normalize=True each row is divided by its total, so the diagonal is
    the recall of each class; the counts are shown in brackets.
    The diagonal (correct predictions) is outlined.
    """
    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(axis=1, keepdims=True) if normalize else cm
    k = len(class_names)
    labels = [short_name(c) for c in class_names]
    fig, ax = _new_ax(ax, figsize=(COL_W, COL_W * 0.86))

    im = ax.imshow(shown, cmap=PINK_CMAP, vmin=0, vmax=1 if normalize else None)

    # White lines between the cells, as in the CNN heatmap
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    ax.set_xticks(range(k), labels)
    ax.set_yticks(range(k), labels)
    ax.tick_params(length=0)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    # Text in the cells
    for i in range(k):
        for j in range(k):
            txt = (f"{shown[i, j]:.2f}\n({int(cm[i, j])})" if normalize
                   else f"{int(cm[i, j])}")
            ax.text(j, i, txt, ha="center", va="center", fontsize=_fs(-0.5),
                    linespacing=1.1,
                    color=_text_color(im.cmap(im.norm(shown[i, j]))))

    # Dark frame around the diagonal (correct predictions)
    for i in range(k):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor="#2b0a1a", linewidth=1.8, zorder=3))

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Fraction of true class" if normalize else "Count", fontsize=_fs(-1))
    cb.ax.tick_params(labelsize=_fs(-1.5), length=2)
    cb.outline.set_visible(False)
    ax.set_title(title, fontweight="bold")
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_roc(curves, macro_auc=None, title="", ax=None):
    """
    One-versus-rest ROC curves, one per class, from evaluate.roc_ovr.
    Each class gets its own colour AND line style; AUC is in the legend
    """
    fig, ax = _new_ax(ax, figsize=(COL_W, COL_W * 1.02))
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=1.2, linestyle=":",
            label="Chance")
    for k, (name, (fpr, tpr, a)) in enumerate(curves.items()):
        ax.plot(fpr, tpr, color=PALETTE[k % len(PALETTE)],
                linestyle=LINESTYLES[k % len(LINESTYLES)], linewidth=1.8,
                label=f"{short_name(name)} ({a:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate", fontsize=_fs(2))
    ax.set_ylabel("True positive rate", fontsize=_fs(2))
    ax.tick_params(labelsize=_fs(1))
    ax.legend(loc="lower right", title="Class (AUC)",
              fontsize=_fs(0.5), title_fontsize=_fs(0.5))
    if macro_auc is not None:
        title = f"{title}\n(macro AUC {macro_auc:.3f})".strip()
    ax.set_title(title, fontsize=_fs(2), fontweight="bold")
    fig.tight_layout()
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_comparison(table, metric="accuracy", se="acc_se", chance=None,
                    title="Test accuracy of all methods", ax=None):
    """
    Bar chart of one metric for all models, with error bars of one standard
    error. `table` is evaluate.comparison_table(...).
    chance: draw a dashed line at e.g. 1/n_classes
    """

    t = table.sort_values(metric)
    fig, ax = _new_ax(ax, figsize=(COL_W, 0.26 * len(t) + 0.8))
    y = np.arange(len(t))
    err = t[se] if se in t.columns else None
    ax.barh(y, t[metric], xerr=err, color=PINK, height=0.6,
            error_kw={"ecolor": TEXT, "capsize": 2, "elinewidth": 0.8, "capthick": 0.8})
    for i, (v, e) in enumerate(zip(t[metric], err if err is not None else [0] * len(t))):
        ax.text(v + e + 0.025, i, f"{v:.3f}" + (f" ± {e:.3f}" if e else ""),
                va="center", color=TEXT, fontsize=_fs(-1.5))
    ax.set_yticks(y, t["model"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    if chance is not None:
        ax.axvline(chance, color=GREY, linestyle="--", linewidth=0.8)
        ax.text(chance, -0.6, " chance", color=GREY, fontsize=_fs(-1.5),
                va="bottom", ha="left")
    top = (t[metric] + (err if err is not None else 0)).max()
    ax.set_xlim(0, min(1.25, top + 0.3))
    ax.set_xticks([x for x in np.arange(0, 1.01, 0.2) if x <= top + 0.3])
    ax.set_xlabel(metric.replace("_", " ").capitalize())
    ax.set_title(title)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_per_class_f1(reports, class_names, title="F1 score per class", width=COL_W):
    """
    Grouped bars: F1 per class for several models.
    reports: dict {model name: evaluate.per_class_report(...)}
    """

    names = list(reports)
    k = len(class_names)
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(width, 2.5), layout="constrained")
    x = np.arange(k)
    for m, name in enumerate(names):
        f1 = reports[name].loc[class_names, "f1"].to_numpy()
        ax.bar(x + (m - (len(names) - 1) / 2) * w, f1, width=w * 0.9,
               color=PALETTE[m % len(PALETTE)], label=name)
    ax.set_xticks(x, [short_name(c) for c in class_names])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 score")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              columnspacing=1.0, handlelength=1.0)
    ax.set_title(title, pad=4 + 9 * int(np.ceil(len(names) / 2)) * 1.25)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_cost_vs_accuracy(table, title="Accuracy against training time"):
    """
    Each model as a point: training time (log scale) against test accuracy
    with its standard error. Shows what each gain costs. Labels are placed
    so they do not overlap each other or the points; the label of the
    slowest model goes to its left
    """
    t = table.dropna(subset=["train_time_s"]).sort_values("accuracy", ascending=False)
    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.8), layout="constrained")
    for _, row in t.iterrows():
        ax.errorbar(row["train_time_s"], row["accuracy"], yerr=row["acc_se"], fmt="o",
                    color=PINK, markersize=6.5, capsize=3, capthick=1.2,
                    markeredgecolor="white", markeredgewidth=0.8,
                    ecolor="#ec5f95", elinewidth=1.4, zorder=3)
    ax.set_xscale("log")
    lo, hi = t["train_time_s"].min(), t["train_time_s"].max()
    ax.set_xlim(lo / 4, hi * 4)
    ax.set_xlabel("Training time of the final model (s)", fontsize=_fs(1))
    ax.set_ylabel("Test accuracy", fontsize=_fs(1))
    ax.tick_params(labelsize=_fs(0.5))
    ax.set_title(title, fontsize=_fs(1.5), fontweight="bold")

    # Place the labels: not on top of each other, and not on the points
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    r = 5 * fig.dpi / 72                                    # point radius in pixels
    placed = []
    for _, row in t.iterrows():
        x, y = ax.transData.transform((row["train_time_s"], row["accuracy"]))
        placed.append(Bbox.from_extents(x - r, y - r, x + r, y + r))

    step = _fs(0) + 2                                       # one line of text, in points
    for _, row in t.iterrows():
        left = row["train_time_s"] == hi                    # the slowest model
        ann = ax.annotate(row["model"], (row["train_time_s"], row["accuracy"]),
                          textcoords="offset points", color=TEXT, fontsize=_fs(0),
                          va="center", ha="right" if left else "left")
        dx = -8 if left else 8
        for dy in [0, -1, 1, -2, 2, -3, 3]:
            ann.xyann = (dx, dy * step)
            box = ann.get_window_extent(renderer).expanded(1.02, 1.15)
            if not any(box.overlaps(b) for b in placed):
                break
        placed.append(box)
    return fig


# --------------------------------------------------------------------------
# What the models have learned
# --------------------------------------------------------------------------
# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_feature_importance(importances, names=None, top=15,
                            title="Feature importance", ax=None):
    """
    The `top` most important features as horizontal bars
    (model.feature_importances_ for a forest)
    """

    imp = np.asarray(importances)
    names = names if names is not None else [f"feature {i}" for i in range(len(imp))]
    order = np.argsort(imp)[::-1][:top][::-1]
    fig, ax = _new_ax(ax, figsize=(COL_W, 0.17 * len(order) + 0.8))
    ax.barh(range(len(order)), imp[order], color=PINK, height=0.65)
    ax.set_yticks(range(len(order)), [names[i] for i in order], fontsize=_fs(-1.5))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_title(title)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_importance_image(importances, image_shape, title="Pixel importance"):
    """
    For models trained on raw pixels: the importance of each pixel drawn as
    an image (summed over colour channels). Shows where in the photo the
    model looks
    """

    imp = np.asarray(importances).reshape(image_shape)
    if imp.ndim == 3:
        imp = imp.sum(axis=-1)
    fig, ax = plt.subplots(figsize=(COL_W * 0.75, COL_W * 0.65), layout="constrained")
    im = ax.imshow(imp, cmap=PINK_CMAP)
    _image_axes(ax)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Importance", fontsize=_fs(-1))
    cb.ax.tick_params(labelsize=_fs(-1.5), length=2)
    cb.outline.set_visible(False)
    ax.set_title(title)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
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
    cell = (PAGE_W - 0.8) / k
    fig, axes = plt.subplots(1, k, figsize=(PAGE_W, cell + 0.45), layout="constrained")
    for c, ax in enumerate(np.atleast_1d(axes)):
        im = ax.imshow(W[c], cmap=DIVERGING_CMAP, vmin=-lim, vmax=lim)
        ax.set_title(short_name(class_names[c]), fontsize=_fs(-0.5),
                     fontweight="normal", color=TEXT)
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("Weight", fontsize=_fs(-1))
    cb.ax.tick_params(labelsize=_fs(-1.5), length=2)
    cb.outline.set_visible(False)
    fig.suptitle(title)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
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

    fig, axes = page_subplots(1, 2, height=2.5, layout="constrained",
                              gridspec_kw={"width_ratios": [1, 1.4]})
    ax = axes[0]
    if example_image is not None:
        ax.imshow(example_image.squeeze(), extent=(0, nb, nb, 0),
                  cmap="gray" if example_image.shape[-1] == 1 else None)
        im = ax.imshow(spatial, cmap=PINK_CMAP, alpha=0.75, extent=(0, nb, nb, 0))
    else:
        im = ax.imshow(spatial, cmap=PINK_CMAP)
    ax.axis("off")
    ax.set_title("importance per image area", fontsize=_fs(), fontweight="normal",
                 color=TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=_fs(-1.5), length=2)
    cb.outline.set_visible(False)

    ax = axes[1]
    angles = np.arange(no) * 180 / no
    ax.bar(angles, by_dir, width=180 / no * 0.8, color=PINK, align="edge")
    ax.set_xticks(np.arange(0, 181, 45),
                  ["0°\n(vertical edge)", "45°", "90°\n(horizontal edge)", "135°", "180°"])
    ax.set_xlabel("Gradient direction")
    ax.set_ylabel("Summed importance")
    ax.grid(axis="x", visible=False)
    ax.set_title("importance per edge direction", fontsize=_fs(),
                 fontweight="normal", color=TEXT)
    fig.suptitle(title)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def plot_learning_curve(curves, title="Accuracy against number of training images",
                        chance=None, ax=None):
    """
    Learning curves from classical_models.learning_curve.
    curves: dict {model name: DataFrame}. Validation accuracy is the solid
    line (mean over repeats, band = one standard deviation); training
    accuracy is dashed, in the same colour
    """

    fig, ax = _new_ax(ax, figsize=(COL_W, 2.5))
    for k, (name, df) in enumerate(curves.items()):
        g = df.groupby("n_train")
        col = PALETTE[k % len(PALETTE)]
        n = np.array(list(g.groups))
        v_mean, v_std = g["val_acc"].mean().to_numpy(), g["val_acc"].std().fillna(0).to_numpy()
        ax.plot(n, g["train_acc"].mean(), color=col, linestyle="--", linewidth=1.1,
                alpha=0.8)
        ax.plot(n, v_mean, color=col, marker="o", label=name)
        ax.fill_between(n, v_mean - v_std, v_mean + v_std, color=col, alpha=0.15,
                        linewidth=0)
    if chance is not None:
        ax.axhline(chance, color=GREY, linestyle=":", linewidth=1)
    ax.plot([], [], color=TEXT, linestyle="--", linewidth=1.1, label="training (dashed)")
    ax.set_xlabel("Number of training images")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              columnspacing=1.0, handlelength=1.4)
    ax.set_title(title, pad=4 + 2 * 9 * 1.25)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def show_image_grid(X, idx, captions, title="", cols=6, width=PAGE_W):
    """Any set of images X[idx] in a grid, each with its own caption"""

    idx = list(idx)
    if len(idx) == 0:
        print("No images to show.")
        return None
    cols = min(cols, len(idx))
    rows = int(np.ceil(len(idx) / cols))
    cell = width / cols
    fig, axes = plt.subplots(rows, cols, figsize=(width, rows * (cell + 0.3) + 0.25),
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i, cap in zip(axes, idx, captions):
        ax.imshow(X[i].squeeze(), cmap="gray" if X.shape[-1] == 1 else None)
        ax.set_title(cap, fontsize=_fs(-1.5), fontweight="normal", color=TEXT,
                     linespacing=1.0)
    if title:
        fig.suptitle(title)
    return fig


# LLM-assisted (Claude): generated, reviewed and tested by the group
def show_misclassified(X, y_true, y_pred, class_names, n=12, seed=2026,
                       y_proba=None, title="Misclassified test images", cols=6):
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
    captions = []
    for i in idx:
        cap = f"{short_name(class_names[y_true[i]])}\n→ {short_name(class_names[y_pred[i]])}"
        if y_proba is not None:
            cap += f" ({y_proba[i, y_pred[i]]:.2f})"
        captions.append(cap)
    return show_image_grid(X, idx, captions, title=title, cols=cols)
