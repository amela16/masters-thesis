import numpy as np
from jaxtyping import Float, Real
from sklearn.linear_model import LogisticRegression


def train_classifier(
    X_train: Float[np.ndarray, "n d"],
    y_train: Real[np.ndarray, " n"],
    with_bias: bool,
    C: float = np.inf,
    tol: float = 1e-4,
) -> LogisticRegression:
    """Balanced logistic probe, unregularized by default.

    On separable data the unregularized fit has no optimum and the solver stops
    wherever its float path takes it; a finite ``C`` with a tight ``tol`` makes
    the result reproducible across machines.
    """
    classifier = LogisticRegression(
        C=C,
        random_state=42,
        fit_intercept=with_bias,
        class_weight="balanced",
        max_iter=1000,
        tol=tol,
    )
    classifier.fit(X_train, y_train)

    if classifier.coef_.shape[1] != X_train.shape[1]:
        raise ValueError(
            f"Classifier must be shape (1, {X_train.shape[1]}), but is of shape {classifier.coef_.shape}"
        )
    return classifier
