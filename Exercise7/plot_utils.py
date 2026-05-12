"""
plot_utils.py — Visualization Utilities for Physiological ML Exercise
=====================================================================
Aula 9 – Machine Learning for Physiological Signal Classification

Provides ready-to-use plotting functions so students can focus on
ML decisions rather than matplotlib boilerplate.

Usage:
    from plot_utils import *
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

# ──────────────────────────────────────────────────────────────────────
# Style Configuration
# ──────────────────────────────────────────────────────────────────────
PALETTE = {
    "primary": "#2C3E50",
    "secondary": "#E74C3C",
    "accent": "#3498DB",
    "success": "#27AE60",
    "warning": "#F39C12",
    "light": "#ECF0F1",
    "muted": "#95A5A6",
    "bg": "#FAFAFA",
}

MODEL_COLORS = ["#3498DB", "#E74C3C", "#27AE60", "#F39C12", "#9B59B6", "#1ABC9C"]

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
    }
)


# ──────────────────────────────────────────────────────────────────────
# 1. Class Distribution
# ──────────────────────────────────────────────────────────────────────
def plot_class_distribution(y, labels=None, title="Class Distribution"):
    """
    Bar chart showing the count of each class in the label array.

    Parameters
    ----------
    y : array-like
        Binary (or multi-class) label array.
    labels : list of str, optional
        Human-readable class names.  Defaults to ["No Scare", "Scare"].
    title : str
        Plot title.
    """
    classes, counts = np.unique(y, return_counts=True)
    if labels is None:
        labels = ["No Scare", "Scare"] if len(classes) == 2 else [str(c) for c in classes]

    colors = [PALETTE["accent"], PALETTE["secondary"]] + MODEL_COLORS[2:]
    colors = colors[: len(classes)]

    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(labels, counts, color=colors, edgecolor="white", width=0.5)

    for bar, count in zip(bars, counts):
        pct = count / counts.sum() * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + counts.max() * 0.02,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylabel("Number of Windows")
    ax.set_title(title)
    ax.set_ylim(0, counts.max() * 1.20)
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 2. Confusion Matrix
# ──────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", labels=None):
    """
    Heatmap-style confusion matrix with counts and percentages.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground truth and predicted labels.
    title : str
        Plot title.
    labels : list of str, optional
        Class names. Defaults to ["No Scare", "Scare"].
    """
    cm = confusion_matrix(y_true, y_pred)
    if labels is None:
        labels = ["No Scare", "Scare"] if cm.shape[0] == 2 else [str(i) for i in range(cm.shape[0])]

    cm_pct = cm.astype(float) / cm.sum() * 100

    fig, ax = plt.subplots(figsize=(5, 4))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "custom", ["#FFFFFF", PALETTE["accent"]]
    )
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() * 0.6 else PALETTE["primary"]
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=color,
            )

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("Actual", fontweight="bold")
    ax.set_title(title)
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 3. Classification Report (visual)
# ──────────────────────────────────────────────────────────────────────
def plot_classification_report(y_true, y_pred, title="Classification Report", labels=None):
    """
    Visual bar-chart version of sklearn's classification_report.

    Shows precision, recall, and F1-score per class plus the weighted
    average, so the numbers are immediately visible rather than buried
    in printed text.
    """
    if labels is None:
        labels = ["No Scare", "Scare"]

    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)

    classes = labels + ["weighted avg"]
    precision = [report[c]["precision"] for c in classes]
    recall = [report[c]["recall"] for c in classes]
    f1 = [report[c]["f1-score"] for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width, precision, width, label="Precision", color=PALETTE["accent"])
    ax.bar(x, recall, width, label="Recall", color=PALETTE["secondary"])
    ax.bar(x + width, f1, width, label="F1-Score", color=PALETTE["success"])

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(loc="upper right")

    # Annotate F1 values
    for i, v in enumerate(f1):
        ax.text(i + width, v + 0.03, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 4. Feature Importance
# ──────────────────────────────────────────────────────────────────────
def plot_feature_importance(importances, feature_names, top_n=15, title="Feature Importance"):
    """
    Horizontal bar chart of feature importances (e.g. from Random Forest).

    Parameters
    ----------
    importances : array-like
        Importance values (e.g. model.feature_importances_).
    feature_names : list of str
        Corresponding feature names.
    top_n : int
        Number of top features to display.
    title : str
        Plot title.
    """
    importances = np.asarray(importances)
    feature_names = np.asarray(feature_names)

    idx = np.argsort(importances)[::-1][:top_n]
    top_imp = importances[idx][::-1]
    top_names = feature_names[idx][::-1]

    colors = [PALETTE["accent"] if v < top_imp.max() * 0.8 else PALETTE["secondary"] for v in top_imp]

    fig, ax = plt.subplots(figsize=(7, max(3, top_n * 0.35)))
    ax.barh(range(len(top_imp)), top_imp, color=colors, edgecolor="white")
    ax.set_yticks(range(len(top_imp)))
    ax.set_yticklabels(top_names, fontsize=10)
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 5. Model Comparison
# ──────────────────────────────────────────────────────────────────────
def plot_model_comparison(results_dict, metric_name="F1-Score", title="Model Comparison"):
    """
    Grouped bar chart comparing models on one or more metrics.

    Parameters
    ----------
    results_dict : dict
        If values are floats:  {"Model A": 0.72, "Model B": 0.85}
        If values are dicts:   {"Model A": {"Precision": .7, "Recall": .6, "F1": .65}, ...}
    metric_name : str
        Y-axis label when values are simple floats.
    title : str
        Plot title.
    """
    models = list(results_dict.keys())
    first_val = list(results_dict.values())[0]

    fig, ax = plt.subplots(figsize=(max(5, len(models) * 1.5), 4))

    if isinstance(first_val, dict):
        # Multi-metric comparison
        metrics = list(first_val.keys())
        x = np.arange(len(models))
        width = 0.8 / len(metrics)
        for i, metric in enumerate(metrics):
            vals = [results_dict[m][metric] for m in models]
            offset = (i - len(metrics) / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width, label=metric, color=MODEL_COLORS[i % len(MODEL_COLORS)])
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                        ha="center", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.legend()
        ax.set_ylabel("Score")
    else:
        # Single metric
        vals = list(results_dict.values())
        colors = MODEL_COLORS[: len(models)]
        bars = ax.bar(models, vals, color=colors, edgecolor="white", width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                    ha="center", fontsize=11, fontweight="bold")
        ax.set_ylabel(metric_name)

    ax.set_ylim(0, 1.15)
    ax.set_title(title)
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 6. Cross-Player Validation Results
# ──────────────────────────────────────────────────────────────────────
def plot_cross_player_results(player_ids, scores, metric_name="F1-Score",
                              title="Leave-One-Player-Out Cross-Validation"):
    """
    Bar chart showing per-player held-out performance, with the mean
    overlaid as a dashed horizontal line.

    Parameters
    ----------
    player_ids : list
        Player identifiers (e.g. ["P01", "P02", ...]).
    scores : list of float
        Performance score for each held-out player.
    metric_name : str
        Name of the metric displayed.
    title : str
        Plot title.
    """
    player_ids = [str(p) for p in player_ids]
    scores = np.asarray(scores, dtype=float)
    mean_score = scores.mean()

    colors = [PALETTE["secondary"] if s < mean_score * 0.7 else PALETTE["accent"] for s in scores]

    fig, ax = plt.subplots(figsize=(max(6, len(player_ids) * 0.7), 4))
    bars = ax.bar(player_ids, scores, color=colors, edgecolor="white", width=0.6)
    ax.axhline(mean_score, color=PALETTE["primary"], linestyle="--", linewidth=1.5,
               label=f"Mean {metric_name}: {mean_score:.2f}")

    for bar, s in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, s + 0.02, f"{s:.2f}",
                ha="center", fontsize=9, fontweight="bold")

    ax.set_xlabel("Player (held out)")
    ax.set_ylabel(metric_name)
    ax.set_ylim(0, 1.15)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 7. ROC Curve
# ──────────────────────────────────────────────────────────────────────
def plot_roc_curve(y_true, y_prob, title="ROC Curve"):
    """
    ROC curve with AUC annotation.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_prob : array-like
        Predicted probabilities for the positive class.
    title : str
        Plot title.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, color=PALETTE["secondary"], linewidth=2.5,
            label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color=PALETTE["muted"], linestyle="--", linewidth=1)
    ax.fill_between(fpr, tpr, alpha=0.1, color=PALETTE["secondary"])

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=12)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 8. Feature Matrix Overview (bonus)
# ──────────────────────────────────────────────────────────────────────
def plot_feature_matrix_overview(X, feature_names, title="Feature Distributions"):
    """
    Grid of histograms showing the distribution of each feature,
    useful for a quick sanity-check of the feature matrix.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        The feature matrix.
    feature_names : list of str
        Feature names.
    title : str
        Super-title for the figure.
    """
    n_features = X.shape[1]
    n_cols = 4
    n_rows = int(np.ceil(n_features / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 2.5))
    axes = axes.flatten()

    for i in range(n_features):
        ax = axes[i]
        ax.hist(X[:, i], bins=25, color=PALETTE["accent"], edgecolor="white", alpha=0.85)
        ax.set_title(feature_names[i], fontsize=9)
        ax.tick_params(labelsize=8)

    # Hide unused axes
    for j in range(n_features, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 9. Feature Correlation Heatmap
# ──────────────────────────────────────────────────────────────────────
def plot_correlation_matrix(X, feature_names, title="Feature Correlation Matrix"):
    """
    Heatmap of pairwise Pearson correlations between features.
    Useful for spotting redundant features or multicollinearity.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
    feature_names : list of str
    title : str
    """
    corr = np.corrcoef(X, rowvar=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.cm.RdBu_r
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xticks(range(len(feature_names)))
    ax.set_yticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(feature_names, fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 10. Class Comparison — Feature distributions by label
# ──────────────────────────────────────────────────────────────────────
def plot_class_comparison(X, y, feature_names, features_to_plot=None,
                          labels=None, title="Feature Distributions by Class"):
    """
    Overlapping histograms comparing feature distributions between classes.
    Useful for exploring which features separate classes visually.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
    y : np.ndarray of shape (n_samples,)
    feature_names : list of str
    features_to_plot : list of str or int, optional
        Subset of features to display (names or indices).
        Defaults to all features.
    labels : list of str, optional
        Class names. Defaults to ["Class 0", "Class 1"].
    title : str
    """
    if labels is None:
        labels = ["Class 0", "Class 1"]

    if features_to_plot is None:
        indices = list(range(X.shape[1]))
    else:
        indices = []
        for f in features_to_plot:
            if isinstance(f, int):
                indices.append(f)
            else:
                indices.append(list(feature_names).index(f))

    n = len(indices)
    n_cols = min(4, n)
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 2.8 * n_rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    classes = np.unique(y)
    colors = [PALETTE["accent"], PALETTE["secondary"]] + MODEL_COLORS[2:]

    for plot_i, feat_i in enumerate(indices):
        ax = axes[plot_i]
        for ci, cls in enumerate(classes):
            mask = y == cls
            ax.hist(X[mask, feat_i], bins=20, alpha=0.6,
                    color=colors[ci % len(colors)],
                    label=labels[ci] if ci < len(labels) else f"Class {cls}",
                    edgecolor="white")
        ax.set_title(feature_names[feat_i], fontsize=9)
        ax.tick_params(labelsize=8)
        if plot_i == 0:
            ax.legend(fontsize=7)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 11. Signal Timeline — plot any time series with event markers
# ──────────────────────────────────────────────────────────────────────
def plot_signal_timeline(time, signals, signal_names=None, events=None,
                         event_labels=None, title="Signal Over Time"):
    """
    Plot one or more time series on the same or stacked axes,
    optionally marking events with vertical lines.

    Parameters
    ----------
    time : array-like
        Time axis in seconds.
    signals : array-like or list of array-like
        One signal (1-D) or a list of signals to plot on stacked axes.
    signal_names : list of str, optional
        Y-axis labels for each signal.
    events : dict or list of float, optional
        Event times. If dict, keys are used as labels.
        If list, events are drawn as unlabelled markers.
    event_labels : list of str, optional
        Labels for events when passed as a list.
    title : str
    """
    # Normalise signals to list-of-arrays
    if isinstance(signals, np.ndarray) and signals.ndim == 1:
        signals = [signals]
    if not isinstance(signals, list):
        signals = [signals]

    n_signals = len(signals)
    if signal_names is None:
        signal_names = [f"Signal {i+1}" for i in range(n_signals)]

    fig, axes = plt.subplots(n_signals, 1, figsize=(12, 2.5 * n_signals), sharex=True)
    if n_signals == 1:
        axes = [axes]

    ev_times = []
    ev_labels = []
    if events is not None:
        if isinstance(events, dict):
            ev_times = list(events.values())
            ev_labels = list(events.keys())
        else:
            ev_times = list(events)
            ev_labels = event_labels or [None] * len(ev_times)

    event_colors = [PALETTE["secondary"], PALETTE["success"], PALETTE["warning"],
                    PALETTE["accent"], "#9B59B6"]

    for i, (ax, sig, name) in enumerate(zip(axes, signals, signal_names)):
        ax.plot(time[:len(sig)], sig, color=PALETTE["primary"], linewidth=0.6, alpha=0.85)
        ax.set_ylabel(name, fontsize=10)
        ax.tick_params(labelsize=8)

        for j, (et, el) in enumerate(zip(ev_times, ev_labels)):
            color = event_colors[j % len(event_colors)]
            ax.axvline(et, color=color, linestyle="--", linewidth=1.2, alpha=0.8)
            if i == 0 and el:
                ax.text(et + 2, ax.get_ylim()[1] * 0.95, el,
                        fontsize=7, color=color, va="top")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    plt.show()


# ──────────────────────────────────────────────────────────────────────
# 12. Generic Scatter — 2D feature scatter coloured by class
# ──────────────────────────────────────────────────────────────────────
def plot_feature_scatter(X, y, feat_x, feat_y, feature_names,
                         labels=None, title="Feature Scatter"):
    """
    2-D scatter plot of two features, coloured by class label.

    Parameters
    ----------
    X : np.ndarray
    y : np.ndarray
    feat_x, feat_y : int or str
        Feature index or name for x and y axes.
    feature_names : list of str
    labels : list of str, optional
    title : str
    """
    if labels is None:
        labels = ["Class 0", "Class 1"]

    def _idx(f):
        return f if isinstance(f, int) else list(feature_names).index(f)

    ix, iy = _idx(feat_x), _idx(feat_y)
    colors = [PALETTE["accent"], PALETTE["secondary"]]

    fig, ax = plt.subplots(figsize=(6, 5))
    for ci, cls in enumerate(np.unique(y)):
        mask = y == cls
        ax.scatter(X[mask, ix], X[mask, iy], c=colors[ci % 2],
                   label=labels[ci] if ci < len(labels) else f"Class {cls}",
                   alpha=0.5, s=18, edgecolor="none")

    ax.set_xlabel(feature_names[ix])
    ax.set_ylabel(feature_names[iy])
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    plt.show()

