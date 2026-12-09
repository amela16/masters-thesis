from pathlib import Path

import numpy as np
import torch

from mthesis.utils.loaders import load_classifier


def make_symmetric_alphas(hi: float, n_alphas: int) -> np.ndarray:
    """Log-spaced steering magnitudes, symmetric around 0 in `[-hi+1, hi-1]`."""
    v = np.logspace(0, np.log10(hi), n_alphas) - 1
    return np.r_[-v[:0:-1], v]


def compute_probe_steering(
    concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]],
    tgt_acts_loaders_binarylabels: dict,
    tgt_clf_path: Path,
    device: torch.device,
    n_alphas: int = 19,
) -> dict:
    """Move test activations along unit length concept direction, measure how often target classifier predict class 1"""
    # Extract test activations + labels from the loader.
    XT_test, yT_test = map(
        torch.cat,
        zip(
            *[
                (X.to(device), y.to(device))
                for X, y in tgt_acts_loaders_binarylabels["test"]
            ],
            strict=False,
        ),
    )
    XT_test_np = XT_test.detach().cpu().numpy()
    yT_test_np = yT_test.detach().cpu().numpy()

    # Load Target Classifier
    tgt_clf = load_classifier(classifier_path=tgt_clf_path)

    # Alpha range: log-spaced, symmetric around 0.
    alphas = make_symmetric_alphas(hi=101.0, n_alphas=n_alphas)

    # Iterate over concept vectors
    curves: dict[str, list[float]] = {}
    for vec_name, concept_param in concept_vectors.items():
        v = concept_param[0]  # shape: (1, dim)
        b = concept_param[1]  # shape: (1,)

        if (
            type(v) is not np.ndarray
            or type(b) is not np.ndarray
            or v.shape[0] != b.shape[0]
        ):
            raise ValueError(
                f"Malformed concept vector for {vec_name!r} in compute_probe_steering"
            )

        # unit lenght direction
        direction = v / (np.linalg.norm(v) + 1e-8)

        preds = []
        for alpha in alphas:
            # Steer activation
            X_steered = XT_test_np + alpha * direction
            # Fraction of test examples classified as posiitve after steering
            frac_pos = np.mean(tgt_clf.predict(X_steered) == 1)
            preds.append(float(frac_pos))
        curves[vec_name] = preds

    return {
        "alphas": alphas,
        "baseline": float(yT_test_np.mean()),
        "curves": curves,
    }
