"""Plot helpers. Every function returns the figure and can save a PNG for the slides."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import LABEL_COLORS
from .evaluation import LABELS

plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
})


def _save(fig, save_to: Path | None):
    if save_to:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, bbox_inches="tight", dpi=200)
    return fig


def label_distribution(df: pd.DataFrame, save_to: Path | None = None):
    counts = df.groupby(["split", "label_name"]).size().unstack(fill_value=0)[LABELS]
    counts = counts.loc[[s for s in ("train", "validation", "test") if s in counts.index]]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    left = np.zeros(len(counts))
    for lab in LABELS:
        ax.barh(counts.index, counts[lab], left=left, color=LABEL_COLORS[lab], label=lab)
        for y, (l, v) in enumerate(zip(left, counts[lab])):
            if v / counts.sum(axis=1).iloc[y] > 0.08:
                ax.text(l + v / 2, y, f"{v:,}", ha="center", va="center", color="white", fontsize=9)
        left += counts[lab].values
    ax.invert_yaxis()
    ax.set_xlabel("samples")
    ax.set_title("Sentiment label distribution per split")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    return _save(fig, save_to)


def script_distribution(df: pd.DataFrame, save_to: Path | None = None):
    counts = df["script"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(counts.index, counts.values, color="#3b6fb6")
    for y, v in enumerate(counts.values):
        ax.text(v, y, f" {v:,}", va="center", fontsize=9)
    ax.set_xlabel("samples")
    ax.set_title("Writing systems in the dataset (proxy for language coverage)")
    return _save(fig, save_to)


def script_by_label(df: pd.DataFrame, save_to: Path | None = None):
    tab = pd.crosstab(df["script"], df["label_name"], normalize="index")[LABELS]
    tab = tab.loc[df["script"].value_counts().index]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    left = np.zeros(len(tab))
    for lab in LABELS:
        ax.barh(tab.index, tab[lab], left=left, color=LABEL_COLORS[lab], label=lab)
        left += tab[lab].values
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of samples")
    ax.set_title("Label balance within each script")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    return _save(fig, save_to)


def length_histogram(lengths: pd.Series, title: str, xlabel: str, cutoff: int | None = None,
                     save_to: Path | None = None):
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.hist(lengths.clip(upper=lengths.quantile(0.995)), bins=60, color="#3b6fb6")
    if cutoff:
        ax.axvline(cutoff, color="#d0473b", ls="--", lw=1.5)
        share = (lengths > cutoff).mean()
        ax.text(cutoff, ax.get_ylim()[1] * 0.9, f"  max_length={cutoff}\n  {share:.2%} truncated",
                color="#d0473b", fontsize=9, va="top")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("samples")
    ax.set_title(title)
    return _save(fig, save_to)


def training_curves(logs: pd.DataFrame, save_to: Path | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    tr = logs[logs.tag == "train/loss"].drop_duplicates("step")
    ev_loss = logs[logs.tag == "eval/loss"].drop_duplicates("step")
    axes[0].plot(tr.step, tr.value, color="#3b6fb6", lw=1, alpha=0.8, label="training loss")
    axes[0].plot(ev_loss.step, ev_loss.value, "o-", color="#d0473b", label="validation loss")
    axes[0].set_xlabel("step")
    axes[0].set_title("Loss")
    axes[0].legend(frameon=False)
    for tag, color, name in (("eval/accuracy", "#2e9d5b", "accuracy"), ("eval/f", "#e69b2c", "F1")):
        ev = logs[logs.tag == tag].drop_duplicates("step")
        axes[1].plot(ev.step, ev.value, "o-", color=color, label=f"validation {name}")
        for s, v in zip(ev.step, ev.value):
            axes[1].annotate(f"{v:.4f}", (s, v), textcoords="offset points", xytext=(0, 7),
                             ha="center", fontsize=8)
    axes[1].set_xlabel("step")
    axes[1].set_title("Validation metrics per epoch")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return _save(fig, save_to)


def demo_vs_final(demo_curve: list[tuple[int, float]], final_curve: list[tuple[int, float]],
                   save_to: Path | None = None):
    """Validation accuracy: the live demo run next to the full training run.

    Each curve is a list of (training samples seen, validation accuracy).
    The x-axis is logarithmic so 800 samples and 314,000 samples fit on one chart.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for curve, color, name in ((demo_curve, "#e69b2c", "demo (laptop)"),
                               (final_curve, "#2e9d5b", "final model (Colab)")):
        if curve:
            xs, ys = zip(*curve)
            ax.plot(xs, ys, "o-", color=color, label=name)
            ax.annotate(f"{ys[-1]:.1%}", (xs[-1], ys[-1]), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9, color=color)
    ax.set_xscale("log")
    ax.axhline(1 / 3, color="#7b8794", ls=":", lw=1)
    # x in axes fraction, y in data units: stays put whatever the x scale is
    ax.text(0.01, 1 / 3 + 0.015, "random guess (33%)", transform=ax.get_yaxis_transform(),
            color="#7b8794", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("training samples seen (log scale)")
    ax.set_ylabel("validation accuracy")
    ax.set_title("Accuracy grows with the amount of training data")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    names = ["demo\n(laptop)", "final model\n(Colab)"]
    vals = [demo_curve[-1][1] if demo_curve else 0, final_curve[-1][1] if final_curve else 0]
    bars = ax.bar(names, vals, color=["#e69b2c", "#2e9d5b"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2%}", ha="center", fontsize=10,
                fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_title("Final validation accuracy")
    fig.tight_layout()
    return _save(fig, save_to)


def confusion_heatmap(cm: np.ndarray, title: str, normalized: bool = False,
                      save_to: Path | None = None):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{cm[i, j]:.2%}" if normalized else f"{int(cm[i, j]):,}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=10)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.spines[:].set_visible(False)
    return _save(fig, save_to)


def confidence_histogram(conf: np.ndarray, correct: np.ndarray, save_to: Path | None = None):
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    bins = np.linspace(0.33, 1, 35)
    ax.hist(conf[correct], bins=bins, color="#2e9d5b", alpha=0.85, label="correct")
    ax.hist(conf[~correct], bins=bins, color="#d0473b", alpha=0.85, label="wrong")
    ax.set_yscale("log")
    ax.set_xlabel("model confidence (max probability)")
    ax.set_ylabel("samples (log scale)")
    ax.set_title("Confidence of correct vs wrong predictions")
    ax.legend(frameon=False)
    return _save(fig, save_to)


def accuracy_by_group(series: pd.Series, title: str, save_to: Path | None = None):
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 0.35 * len(s) + 1.2))
    ax.barh(s.index, s.values, color="#3b6fb6")
    for y, v in enumerate(s.values):
        ax.text(v, y, f" {v:.2%}", va="center", fontsize=9)
    ax.set_xlim(max(0, s.min() - 0.1), 1.02)
    ax.set_xlabel("accuracy")
    ax.set_title(title)
    return _save(fig, save_to)
