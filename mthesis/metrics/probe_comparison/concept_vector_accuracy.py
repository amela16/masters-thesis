"""Concept vectors scored as pos-vs-neg classifiers: ``pred = X @ v.T + b > 0``."""

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import roc_auc_score

from mthesis.transfer.concept_vectors import ConceptVector


class ConceptAccuracyRow(BaseModel):
    concept: str
    run: int
    model: str
    vector: str
    condition: str
    accuracy: float
    neg_as_pos: float
    pos_as_neg: float
    roc_auc: float


def scored_on(vector: str) -> str:
    """The model whose activations a vector reads: ``*_S`` the source's, all others the target's."""
    return "source" if vector.endswith("_S") else "target"


def midpoint_bias(v: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bias that puts the boundary halfway between the projected class means."""
    scores = (X @ v.T).ravel()
    return np.array([-0.5 * (scores[y].mean() + scores[~y].mean())])


def calibrate(
    vectors: dict[str, ConceptVector], acts: dict[str, np.ndarray], y: np.ndarray
) -> dict[str, ConceptVector]:
    """Diff-of-means vectors (bias 0 by construction) get the midpoint bias; logistic ones keep theirs."""
    return {
        name: (v, midpoint_bias(v, acts[scored_on(name)], y))
        if name.startswith("vmean")
        else (v, b)
        for name, (v, b) in vectors.items()
    }


def classifier_metrics(
    X: np.ndarray, y: np.ndarray, v: np.ndarray, b: np.ndarray
) -> tuple[float, float, float, float]:
    """Accuracy, share of negatives read as positive, share of positives read as negative, ROC-AUC."""
    logits = (X @ v.T + b).ravel()
    pred = logits > 0
    return (
        float((pred == y).mean()),
        float(pred[~y].mean()),
        float((~pred[y]).mean()),
        float(roc_auc_score(y, logits)),
    )
