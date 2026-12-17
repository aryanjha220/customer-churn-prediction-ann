"""Chart functions used by both train.py and app.py."""
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GRAY = "#6b6b6b"


def _tidy(ax, title, xlabel="", ylabel=""):
    """Common styling: left-aligned title, light grid, no box around the chart."""
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_history(history, best_epoch):
    """Accuracy and loss for training vs. validation data, per epoch."""
    epochs = range(1, len(history["loss"]) + 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key, title in ((left, "accuracy", "Accuracy"), (right, "loss", "Loss")):
        ax.plot(epochs, history[key], color=BLUE, linewidth=2, label="Training")
        ax.plot(epochs, history[f"val_{key}"], color=ORANGE, linewidth=2, label="Validation")
        ax.axvline(best_epoch, color=GRAY, linestyle="--", linewidth=1, label="Saved model")
        _tidy(ax, title, "Epoch")
        ax.legend(frameon=False)
    left.yaxis.set_major_formatter(PercentFormatter(1.0))
    return fig


def plot_dropout_comparison(with_dropout, without_dropout):
    """Training vs. validation loss, side by side, with and without Dropout."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, history, title in (
        (axes[0], without_dropout, "Without Dropout"),
        (axes[1], with_dropout, "With Dropout"),
    ):
        epochs = range(1, len(history["loss"]) + 1)
        ax.plot(epochs, history["loss"], color=BLUE, linewidth=2, label="Training loss")
        ax.plot(epochs, history["val_loss"], color=ORANGE, linewidth=2, label="Validation loss")
        _tidy(ax, title, "Epoch", "Loss" if ax is axes[0] else "")
        ax.legend(frameon=False)
    return fig


def plot_churn_rate(rates, title, overall_rate):
    """Bar chart of churn rate per group. `rates` is a Series: group -> rate (0..1)."""
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    labels = [str(label) for label in rates.index]
    sns.barplot(x=labels, y=rates.values, color=BLUE, width=0.55, ax=ax)
    ax.bar_label(ax.containers[0], labels=[f"{v:.1%}" for v in rates.values], padding=3)
    ax.axhline(overall_rate, color=GRAY, linestyle="--", linewidth=1,
               label=f"Overall: {overall_rate:.1%}")
    ax.set_ylim(0, max(rates.max(), overall_rate) * 1.25)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _tidy(ax, title, ylabel="Churn rate")
    ax.legend(frameon=False)
    return fig
