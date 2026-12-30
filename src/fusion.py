"""Fit and compare bidirectional fusion methods using cached NLI probabilities."""

from copy import deepcopy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from .experiment import calculate_metrics


def calculate_entropy(probs):
    """Compute Shannon entropy in nats for each probability vector."""
    probs = np.clip(probs, 1e-8, 1.0)

    return -np.sum(probs * np.log(probs), axis=1, keepdims=True)


def build_features(forward_probs, backward_probs):
    """Build two mirrored nine-dimensional vectors for a shared scoring network."""
    forward_entropy = calculate_entropy(forward_probs)
    backward_entropy = calculate_entropy(backward_probs)
    difference = np.abs(forward_probs[:, 0:1] - backward_probs[:, 0:1])
    forward_features = np.hstack(
        [forward_probs, forward_entropy, backward_probs, backward_entropy, difference]
    )
    backward_features = np.hstack(
        [backward_probs, backward_entropy, forward_probs, forward_entropy, difference]
    )
    return (forward_features.astype(np.float32), backward_features.astype(np.float32))


def load_features(path, seed=42):
    """Split only matched MNLI by premise. Keep both evaluation sets intact."""
    with np.load(path, allow_pickle=False) as data:
        parts = {}
        for key in ("val", "test", "custom"):
            forward, backward = build_features(
                data[key + "_forward"], data[key + "_backward"]
            )
            parts[key] = (forward, backward, data[key + "_labels"])
        groups = data["val_groups"]
    matched = parts.pop("val")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train, valid = next(splitter.split(matched[0], matched[2], groups=groups))
    for key, idx in (("train", train), ("valid", valid)):
        parts[key] = tuple(arr[idx] for arr in matched)
    return parts


def create_loader(
    X_forward, X_backward, labels, batch_size=128, shuffle=False, seed=42
):
    """Use an independent seeded generator for reproducible batch order."""
    dataset = TensorDataset(
        torch.tensor(X_forward, dtype=torch.float32),
        torch.tensor(X_backward, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
    )


class AdaptiveBidirectionalModel(nn.Module):
    """Score both directions with one shared MLP and normalize their weights."""

    def __init__(self, input_dim=9, hidden_dim=32, dropout=0.1):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_forward, x_backward):
        """Return the fused probability and two weights for each pair."""
        score_forward = self.gate(x_forward)
        score_backward = self.gate(x_backward)
        scores = torch.cat([score_forward, score_backward], dim=1)
        weights = torch.softmax(scores, dim=1)
        prob_forward = x_forward[:, 0]
        prob_backward = x_backward[:, 0]
        final_prob = weights[:, 0] * prob_forward + weights[:, 1] * prob_backward
        return final_prob, weights


class LearnableGlobalFusion(nn.Module):
    """Learn one sigmoid-constrained forward weight for the entire dataset."""

    def __init__(self):
        super().__init__()

        self.theta = nn.Parameter(torch.zeros(1))

    def forward(self, forward_probs, backward_probs):
        """Mix both directions using the same scalar for every pair."""
        alpha = torch.sigmoid(self.theta)

        probs = alpha * forward_probs + (1 - alpha) * backward_probs

        return probs


@torch.no_grad()
def evaluate_model(model, loader):
    """Return average BCE, binary metrics, probabilities and direction weights."""
    gate_device = next(model.parameters()).device
    criterion = nn.BCELoss()
    model.eval()
    all_probs = []
    all_labels = []
    all_weights = []
    total_loss = 0
    for x_f, x_b, labels in loader:
        x_f = x_f.to(gate_device)
        x_b = x_b.to(gate_device)
        labels = labels.to(gate_device)
        probs, weights = model(x_f, x_b)
        loss = criterion(probs.clamp(1e-7, 1 - 1e-7), labels)
        total_loss += loss.item() * len(labels)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_weights.append(weights.cpu().numpy())
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_weights = np.concatenate(all_weights)
    avg_loss = total_loss / len(loader.dataset)
    metrics = calculate_metrics(all_labels, all_probs)
    return avg_loss, metrics, all_probs, all_weights


def train_adaptive(our_model, train_loader, valid_loader, epochs=50, patience=7):
    """Minimize BCE with AdamW and restore the best validation checkpoint."""
    gate_device = next(our_model.parameters()).device
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(our_model.parameters(), lr=0.001, weight_decay=0.001)
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_f1": [],
        "val_f1": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(epochs):

        our_model.train()

        for x_f, x_b, labels in train_loader:
            x_f = x_f.to(gate_device)
            x_b = x_b.to(gate_device)
            labels = labels.to(gate_device)
            optimizer.zero_grad()
            probs, weights = our_model(x_f, x_b)
            loss = criterion(probs.clamp(1e-7, 1 - 1e-7), labels)
            loss.backward()
            optimizer.step()
        train_loss, train_metrics, _, _ = evaluate_model(our_model, train_loader)
        val_loss, val_metrics, _, _ = evaluate_model(our_model, valid_loader)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        history["train_f1"].append(train_metrics["F1"])
        history["val_f1"].append(val_metrics["F1"])

        history["train_accuracy"].append(train_metrics["Accuracy"])
        history["val_accuracy"].append(val_metrics["Accuracy"])

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {val_loss:.5f} | "
            f"Train F1: {train_metrics['F1']:.4f} | "
            f"Val F1: {val_metrics['F1']:.4f}"
        )

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = deepcopy(our_model.state_dict())
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping")
            break

    our_model.load_state_dict(best_state)

    print("Best epoch:", best_epoch)
    print("Best validation loss:", best_val_loss)
    return history, best_epoch


def search_alpha(X_valid_f, X_valid_b, y_valid):
    """Maximize validation F1 on the original 101-point grid."""
    alpha_grid = np.linspace(0, 1, 101)
    alpha_scores = []
    for alpha in alpha_grid:
        probs = alpha * X_valid_f[:, 0] + (1 - alpha) * X_valid_b[:, 0]
        pred = (probs >= 0.5).astype(int)
        score = f1_score(y_valid, pred, zero_division=0)
        alpha_scores.append(score)
    best_alpha = alpha_grid[np.argmax(alpha_scores)]

    print("Best forward weight:", round(best_alpha, 3))
    print("Best backward weight:", round(1 - best_alpha, 3))
    print("Best validation F1:", round(max(alpha_scores), 4))
    return best_alpha, alpha_grid, alpha_scores


def train_global(train, valid, epochs=300):
    """Optimize one global mixing weight on CPU and restore the lowest validation BCE."""
    X_train_f, X_train_b, y_train = train
    X_valid_f, X_valid_b, y_valid = valid
    global_train_f = torch.tensor(X_train_f[:, 0], dtype=torch.float32)

    global_train_b = torch.tensor(X_train_b[:, 0], dtype=torch.float32)

    global_y_train = torch.tensor(y_train, dtype=torch.float32)

    global_valid_f = torch.tensor(X_valid_f[:, 0], dtype=torch.float32)

    global_valid_b = torch.tensor(X_valid_b[:, 0], dtype=torch.float32)

    global_y_valid = torch.tensor(y_valid, dtype=torch.float32)
    global_model = LearnableGlobalFusion()

    optimizer_global = torch.optim.Adam(global_model.parameters(), lr=0.05)

    criterion_global = nn.BCELoss()

    global_history = {"train_loss": [], "val_loss": [], "val_f1": [], "alpha": []}

    best_global_loss = float("inf")
    best_global_state = None

    for epoch in range(epochs):

        global_model.train()

        optimizer_global.zero_grad()

        probs = global_model(global_train_f, global_train_b)

        loss = criterion_global(probs.clamp(1e-7, 1 - 1e-7), global_y_train)

        loss.backward()

        optimizer_global.step()

        global_model.eval()

        with torch.no_grad():

            valid_probs_global = global_model(global_valid_f, global_valid_b)

            val_loss = criterion_global(
                valid_probs_global.clamp(1e-7, 1 - 1e-7), global_y_valid
            )

            alpha = torch.sigmoid(global_model.theta).item()

            val_pred_global = (valid_probs_global.numpy() >= 0.5).astype(int)

            val_f1 = f1_score(y_valid, val_pred_global)

        global_history["train_loss"].append(loss.item())
        global_history["val_loss"].append(val_loss.item())
        global_history["val_f1"].append(val_f1)
        global_history["alpha"].append(alpha)

        if val_loss.item() < best_global_loss:

            best_global_loss = val_loss.item()

            best_global_state = deepcopy(global_model.state_dict())

        if (epoch + 1) % 20 == 0:

            print(
                f"Epoch {epoch + 1:03d} | "
                f"Alpha: {alpha:.5f} | "
                f"Train Loss: {loss.item():.5f} | "
                f"Val Loss: {val_loss.item():.5f} | "
                f"Val F1: {val_f1:.4f}"
            )

    global_model.load_state_dict(best_global_state)

    learned_alpha = torch.sigmoid(global_model.theta).item()

    print("Forward weight:", learned_alpha)
    print("Backward weight:", 1 - learned_alpha)
    return learned_alpha, global_history


def compare_methods(
    y_true, forward, backward, adaptive, alpha, learned_alpha, threshold=0.5
):
    """Compare all eight methods at the same decision threshold."""

    methods = {
        "RoBERTa": forward,
        "Reverse RoBERTa": backward,
        "Mean Pooling": (forward + backward) / 2,
        "Max Pooling": np.maximum(forward, backward),
        "Min Pooling": np.minimum(forward, backward),
        "Static Weighted Fusion": (alpha * forward + (1 - alpha) * backward),
        "Adaptive Fusion (Ours)": adaptive,
        "Learnable Global Fusion": learned_alpha * forward
        + (1 - learned_alpha) * backward,
    }

    results = {}

    for name, probs in methods.items():

        results[name] = calculate_metrics(y_true, probs, threshold)

    return pd.DataFrame(results).T


def compare_split(model, loader, part, alpha, learned_alpha):
    """Evaluate an unshuffled split and return metrics and per-example weights."""
    forward, backward, labels = part
    _, _, adaptive, weights = evaluate_model(model, loader)
    results = compare_methods(
        labels, forward[:, 0], backward[:, 0], adaptive, alpha, learned_alpha
    )
    return results, adaptive, weights


def check_symmetry(our_model, X_custom_f, X_custom_b):
    """Measure the change in probability after swapping the two directions."""
    gate_device = next(our_model.parameters()).device
    our_model.eval()

    with torch.no_grad():

        x_f = torch.tensor(X_custom_f, dtype=torch.float32).to(gate_device)

        x_b = torch.tensor(X_custom_b, dtype=torch.float32).to(gate_device)

        original_probs, _ = our_model(x_f, x_b)

        swapped_probs, _ = our_model(x_b, x_f)

        symmetry_error = torch.abs(original_probs - swapped_probs)

    print("Mean symmetry error:", symmetry_error.mean().item())

    print("Maximum symmetry error:", symmetry_error.max().item())


def report_errors(custom_forward, our_custom_probs, y_custom):
    """Count mistakes fixed or introduced relative to forward RoBERTa."""
    baseline_pred = (custom_forward[:, 0] >= 0.5).astype(int)

    our_pred = (our_custom_probs >= 0.5).astype(int)

    corrected = (baseline_pred != y_custom) & (our_pred == y_custom)

    new_errors = (baseline_pred == y_custom) & (our_pred != y_custom)

    both_wrong = (baseline_pred != y_custom) & (our_pred != y_custom)

    print("Baseline errors:", (baseline_pred != y_custom).sum())

    print("Our model errors:", (our_pred != y_custom).sum())

    print("Corrected errors:", corrected.sum())
    print("New errors:", new_errors.sum())
    print("Both wrong:", both_wrong.sum())


def save_fusion(
    path, our_model, best_epoch, best_alpha, learned_alpha, seed, checkpoint
):
    """Save the trained gate and both scalar weights for later inference."""
    torch.save(
        {
            "model_state_dict": our_model.state_dict(),
            "input_dim": our_model.gate[0].in_features,
            "hidden_dim": our_model.gate[0].out_features,
            "dropout": our_model.gate[2].p,
            "best_epoch": best_epoch,
            "best_alpha": float(best_alpha),
            "roberta_checkpoint": checkpoint,
            "threshold": 0.5,
            "learned_alpha": float(learned_alpha),
            "seed": seed,
        },
        path,
    )
