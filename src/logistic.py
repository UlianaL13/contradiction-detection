"""TF-IDF baseline with a shared vocabulary and separate sentence positions."""

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def extract_features(df, vectorizer):
    """Concatenate premise and hypothesis vectors without densifying them."""
    return hstack(
        [vectorizer.transform(df[col]) for col in ("premise", "hypothesis")],
        format="csr",
    )


def fit_logistic(train, seed=42):
    """Fit vocabulary and classifier exclusively on MNLI training examples."""
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=30000, sublinear_tf=True
    )
    vectorizer.fit(train.premise.tolist() + train.hypothesis.tolist())
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(extract_features(train, vectorizer), train.label)
    return vectorizer, model


def predict_logistic(splits, vectorizer, model):
    """Return labels and probabilities, processing one sparse matrix at a time."""
    predictions, probabilities = {}, {}
    for key, frame in splits.items():
        features = extract_features(frame, vectorizer)
        predictions[key] = model.predict(features)
        probabilities[key] = model.predict_proba(features)[:, 1]
    return predictions, probabilities
