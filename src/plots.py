"""Plots for the baseline and fusion notebooks."""

import matplotlib.pyplot as plt
import seaborn as sns


def plot_baseline(results, title, path):
    """Plot the four metrics for each baseline split."""
    results.plot(kind="bar", figsize=(12, 5), colormap="Set2", width=0.8, rot=0)

    plt.title(title)
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.show()


def plot_training(history, best_epoch, path):
    """Mark the restored epoch on each adaptive training curve."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    plots = [
        ("train_loss", "val_loss", "BCE Loss"),
        ("train_f1", "val_f1", "F1-score"),
        ("train_accuracy", "val_accuracy", "Accuracy"),
    ]

    for ax, (train_key, val_key, title) in zip(axes, plots):

        ax.plot(epochs, history[train_key], label="Train", color="#5276A7", linewidth=2)

        ax.plot(
            epochs, history[val_key], label="Validation", color="#D97991", linewidth=2
        )

        ax.axvline(best_epoch, color="gray", linestyle="--", label="Best epoch")

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()

    plt.suptitle("Adaptive Bidirectional RoBERTa Training", fontsize=15)

    plt.tight_layout()

    plt.savefig(path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_alpha(alpha_grid, alpha_scores, best_alpha, path):
    """Show grid search sensitivity on validation data."""
    plt.figure(figsize=(9, 5))

    plt.plot(alpha_grid, alpha_scores, color="#5276A7", linewidth=2)

    plt.axvline(
        best_alpha,
        color="#D97991",
        linestyle="--",
        label=f"Best alpha = {best_alpha:.2f}",
    )

    plt.axvline(0.5, color="gray", linestyle=":", label="Mean pooling")

    plt.xlabel("Forward weight")
    plt.ylabel("Validation F1")
    plt.title("Effect of Static Fusion Weight")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.show()


def plot_comparison(test_results, custom_results, path):
    """Compare all fusion rules on the two evaluation sets."""
    fig, axes = plt.subplots(1, 2, figsize=(19, 6))

    for ax, results, title in [
        (axes[0], test_results, "MNLI Mismatched"),
        (axes[1], custom_results, "Custom Test Dataset"),
    ]:

        results[["Accuracy", "Precision", "Recall", "F1"]].plot(
            kind="bar", ax=ax, colormap="Set2", width=0.8
        )

        ax.set_title(title)
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_weights(custom_weights, path):
    """Summarize how much weight the gate gives the forward direction."""
    print("Mean forward weight:", custom_weights[:, 0].mean())
    print("Mean backward weight:", custom_weights[:, 1].mean())
    print("Forward weight standard deviation:", custom_weights[:, 0].std())
    print("Forward preferred:", (custom_weights[:, 0] > 0.5).mean())
    print("Backward preferred:", (custom_weights[:, 1] > 0.5).mean())

    plt.figure(figsize=(10, 5))

    sns.histplot(custom_weights[:, 0], bins=30, color="#D97991", kde=True)

    plt.axvline(0.5, color="black", linestyle="--", label="Equal weighting")

    plt.xlabel("Forward weight")
    plt.ylabel("Number of examples")
    plt.title("Distribution of Learned Fusion Weights")
    plt.xlim(0, 1)
    plt.legend()

    plt.tight_layout()

    plt.savefig(path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_global(global_history, best_alpha, path):
    """Track global mixing weight, binary loss and validation F1."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(global_history["train_loss"], label="Train")

    axes[0].plot(global_history["val_loss"], label="Validation")

    axes[0].set_title("BCE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(global_history["alpha"], color="#5276A7", label="Learned alpha")

    axes[1].axhline(
        best_alpha, color="#D97991", linestyle="--", label="Grid Search alpha"
    )

    axes[1].axhline(0.5, color="gray", linestyle=":", label="Mean Pooling")

    axes[1].set_title("Alpha Convergence")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(global_history["val_f1"], color="#D97991")

    axes[2].set_title("Validation F1")
    axes[2].set_xlabel("Epoch")

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.show()
