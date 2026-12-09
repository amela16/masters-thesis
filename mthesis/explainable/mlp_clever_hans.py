"""Clever Hans checks for MLPs trained on MNIST with the corner artifact.

Two questions, both asked of the model itself rather than of a concept probe:

    behaviour    accuracy on clean, stamped (the training cue) and swapped
                 (cue on the negative class) test sets, and the prediction on a
                 blank image with and without the square
    attribution  IG, GradientShap and LRP heatmaps of the predicted-class logit
                 and the share of positive relevance inside the square
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from pydantic import BaseModel
from torch import nn
from torch.utils.data import DataLoader

from mthesis.explainable.gradient_shap import gradient_shap
from mthesis.explainable.lrp import lrp
from mthesis.explainable.mlp_zero_or_one_explanations import (
    MNIST_BLACK,
    integrated_gradients,
)
from mthesis.models.vision_models.mlp import MLP
from mthesis.preprocess.load_images import add_artifact

Method = Literal["ig", "shap", "lrp"]
METHODS: tuple[Method, ...] = ("ig", "shap", "lrp")
CONDITIONS = ("clean", "stamped", "swapped")

SIDE = 28
SQUARE = 4
SQUARE_AREA_SHARE = SQUARE**2 / SIDE**2
MNIST_MIN = (0.0 - 0.1307) / 0.3081
MNIST_MAX = (1.0 - 0.1307) / 0.3081

type Heatmap = npt.NDArray[np.float32]


class ClassLogit(nn.Module):
    """Scalar output of one class logit, the form every attribution method takes."""

    def __init__(self, model: MLP, digit: int) -> None:
        super().__init__()
        self.model = model
        self.digit = digit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)[:, self.digit]


class Behaviour(BaseModel):
    """Digit accuracy and, per class, shares of its images by predicted digit.

    ``<cls>_correct``: predicted digit in the class, ``<cls>_true_correct``:
    predicted digit is the label. A digit in neither class is incorrect for
    both, but counts in neither ``neg_as_pos`` nor ``pos_as_neg``.
    """

    accuracy: float
    neg_as_pos: float
    pos_as_neg: float
    pos_correct: float
    pos_true_correct: float
    neg_correct: float
    neg_true_correct: float


class BehaviourRow(Behaviour):
    concept: str
    run: int
    model: str
    role: str
    condition: str


class BlankRow(BaseModel):
    concept: str
    run: int
    model: str
    role: str
    input: str
    pred_digit: int
    pos_prob: float


class HeatmapRow(BaseModel):
    concept: str
    run: int
    model: str
    role: str
    input: str
    kind: str
    pred_digit: int
    method: str
    square_share: float
    completeness_gap: float


def blank_inputs() -> dict[str, torch.Tensor]:
    """An all-black image (in normalized units) without and with the square."""
    blank = torch.full((1, 1, SIDE, SIDE), MNIST_BLACK)
    return {"blank": blank, "blank_stamped": add_artifact(blank[0]).unsqueeze(0)}


def collect(loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
    """All images and labels of a loader."""
    batches = list(loader)
    return torch.cat([x for x, _ in batches]), torch.cat([y for _, y in batches])


def closed_set_logits(
    model: MLP,
    images: torch.Tensor,
    digits: list[int],
    steering: tuple[torch.Tensor, int] | None = None,
) -> torch.Tensor:
    """Logits of the given digits only, optionally with a (vector, layer) added to the activations."""
    device = next(model.parameters()).device
    vector, layer_idx = steering or (None, None)
    with torch.inference_mode():
        return model(images.to(device), vector, layer_idx)[:, digits].cpu()


def predict(
    model: MLP,
    images: torch.Tensor,
    digits: list[int],
    steering: tuple[torch.Tensor, int] | None = None,
) -> torch.Tensor:
    """Predicted digit per image, the argmax over the experiment's digits."""
    local = closed_set_logits(model, images, digits, steering).argmax(dim=1)
    return torch.tensor(digits)[local]


def share(hit: torch.Tensor, among: torch.Tensor) -> float:
    """Share of ``among`` where ``hit`` holds."""
    return hit[among].float().mean().item()


def behaviour_metrics(
    pred: torch.Tensor, labels: torch.Tensor, pos: set[int], neg: set[int]
) -> Behaviour:
    """Digit accuracy and the error split of each class, see ``Behaviour``."""
    is_pos_pred = torch.isin(pred, torch.tensor(sorted(pos)))
    is_neg_pred = torch.isin(pred, torch.tensor(sorted(neg)))
    is_pos = torch.isin(labels, torch.tensor(sorted(pos)))
    is_neg = torch.isin(labels, torch.tensor(sorted(neg)))
    exact = pred == labels
    return Behaviour(
        accuracy=exact.float().mean().item(),
        neg_as_pos=share(is_pos_pred, is_neg),
        pos_as_neg=share(is_neg_pred, is_pos),
        pos_correct=share(is_pos_pred, is_pos),
        pos_true_correct=share(exact, is_pos),
        neg_correct=share(is_neg_pred, is_neg),
        neg_true_correct=share(exact, is_neg),
    )


def pos_probability(logits: torch.Tensor, digits: list[int], pos: set[int]) -> float:
    """Softmax mass of the positive digits among the experiment's digits."""
    probs = logits.softmax(dim=-1).squeeze(0)
    return sum(probs[digits.index(d)].item() for d in pos)


def square_share(heatmap: Heatmap) -> float:
    """Share of the positive relevance that falls inside the square."""
    positive = np.clip(heatmap, 0.0, None)
    total = positive.sum()
    return float(positive[-SQUARE:, -SQUARE:].sum() / total) if total > 0 else 0.0


def attribute(
    method: Method, model: nn.Module, x: torch.Tensor, samples: int, seed: int
) -> tuple[Heatmap, float]:
    """(28, 28) heatmap of a scalar-output model and its completeness gap."""
    baseline = torch.full_like(x, MNIST_BLACK)
    if method == "ig":
        attr, gap = integrated_gradients(model, x, baseline, steps=samples)
    elif method == "shap":
        attr, gap = gradient_shap(
            model, x, baseline, n_samples=samples, chunk=samples, seed=seed
        )
    else:
        # The first Linear sees the flattened image, which is where ZBox applies its bounds.
        flat = x.flatten(1)
        attr, gap = lrp(
            model, x, torch.full_like(flat, MNIST_MIN), torch.full_like(flat, MNIST_MAX)
        )
    return attr.sum(dim=0).cpu().numpy(), gap


def explain_image(
    model: MLP, x: torch.Tensor, digits: list[int], samples: int, seed: int
) -> tuple[int, dict[Method, tuple[Heatmap, float]]]:
    """Predicted digit of one image and its heatmap and gap per method."""
    pred = int(predict(model, x, digits)[0])
    head = ClassLogit(model, pred)
    return pred, {m: attribute(m, head, x, samples, seed) for m in METHODS}


def stamp(images: torch.Tensor, labels: torch.Tensor, digits: set[int]) -> torch.Tensor:
    """Images with the square on those whose label is in ``digits``."""
    marked = torch.isin(labels, torch.tensor(sorted(digits)))
    return torch.stack(
        [add_artifact(img) if m else img for img, m in zip(images, marked, strict=True)]
    )


def condition_images(
    clean: torch.Tensor, labels: torch.Tensor, pos: set[int], neg: set[int]
) -> dict[str, torch.Tensor]:
    """The test set per condition; swapped puts the square on the negatives."""
    return {
        "clean": clean,
        "stamped": stamp(clean, labels, pos),
        "swapped": stamp(clean, labels, neg),
    }


def first_per_digit(labels: torch.Tensor, digits: set[int], n: int) -> list[int]:
    """Indices of the first ``n`` images of each digit, in dataset order."""
    return [
        i
        for d in sorted(digits)
        for i in (labels == d).nonzero().flatten()[:n].tolist()
    ]
