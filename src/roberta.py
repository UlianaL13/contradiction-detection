"""Batched inference with a frozen three-class MNLI checkpoint."""

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

CHECKPOINT = "FacebookAI/roberta-large-mnli"


def load_roberta(checkpoint=CHECKPOINT, device=None):
    """Return a frozen evaluation model and its matching tokenizer."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
    model.requires_grad_(False)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def predict_all_probs(df, model, tokenizer, batch_size=16):
    """Return columns in contradiction, neutral, entailment order for every pair."""
    ids = {label.lower(): int(idx) for idx, label in model.config.id2label.items()}
    order = [ids[key] for key in ("contradiction", "neutral", "entailment")]
    probabilities = []
    for i in tqdm(range(0, len(df), batch_size)):
        batch = df.iloc[i : i + batch_size]
        inputs = tokenizer(
            batch.premise.tolist(),
            batch.hypothesis.tolist(),
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(model.device)
        probs = torch.softmax(model(**inputs).logits, dim=-1)
        probabilities.append(probs[:, order].cpu().numpy())
    return np.concatenate(probabilities)


def predict_nli(df, model, tokenizer, batch_size=16):
    """Return the forward contradiction probability used by the baseline."""
    return predict_all_probs(df, model, tokenizer, batch_size)[:, 0]


def predict_bidirectional(df, model, tokenizer, batch_size=16):
    """Score both sentence orders without changing the order of examples."""
    reverse = df.rename(columns={"premise": "hypothesis", "hypothesis": "premise"})
    return (
        predict_all_probs(df, model, tokenizer, batch_size),
        predict_all_probs(reverse, model, tokenizer, batch_size),
    )


def cache_predictions(splits, model, tokenizer, path, batch_size=16):
    """Store both directions, labels and premise group IDs for CPU training."""
    arrays = {}
    for key in ("val", "test", "custom"):
        frame = splits[key]
        f, b = predict_bidirectional(frame, model, tokenizer, batch_size)
        arrays[key + "_forward"] = f
        arrays[key + "_backward"] = b
        arrays[key + "_labels"] = frame.label.to_numpy(dtype=np.int64)
        print(key, f.shape, b.shape)
    arrays["val_groups"] = pd.factorize(splits["val"].premise)[0]
    np.savez_compressed(path, **arrays)
