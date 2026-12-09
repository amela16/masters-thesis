"""LRP heatmaps of the native and transferred concept vectors of the MLP pair.

Run after ``mthesis.run.mlp.run_train_cavs_affinemaps_mlp``. Every head is a
model front up to the cut layer with a concept vector as linear head
(:class:`~mthesis.explainable.mlp_zero_or_one_explanations.StitchedClassifier`):

    v_S / vmean_S                   source probe / diff-of-means on the source front
    v_T / vmean_T                   target probe / diff-of-means on the target front
    v_fwd_ortho / v_fwd_ls          source probe through A_ortho / A_ls, target front
    vmean_fwd_ortho / vmean_fwd_ls  source diff-of-means through A_ortho / A_ls

Writes under ``<run folder>/lrp/``, or ``lrp_testset/`` with ``n_per_class=null``
(every pos and neg test image, no pngs):

    heatmaps.npz             images, labels and per head the ``(N, 28, 28)``
                             heatmaps, the logits and the decision threshold
    heatmap_cosine_sims.csv  per image and head pair the cosine and Spearman's
                             rho of the two heatmaps
    img<i>_digit<d>.png      input image and one heatmap per head, each titled
                             with the class its head predicts (red when wrong)

and ``heatmap_cosine_sims_summary.csv`` (mean and std over images and runs per
pair) in the same-named folder next to the runs.

Logistic heads read positive above logit 0. Diff-of-means heads, stored with
bias 0, read positive above the midpoint of their class-mean logits on the pos
and neg training images (stamped like the models saw them), as in
``mthesis.run.mlp.run_concept_vector_accuracy_mlp``.
"""

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from loguru import logger
from pydantic import NonNegativeInt, PositiveInt, field_validator
from scipy.stats import rankdata

from mthesis.config import Params
from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.explainable.lrp import lrp_batch
from mthesis.explainable.mlp_clever_hans import MNIST_MAX, MNIST_MIN, collect
from mthesis.explainable.mlp_zero_or_one_explanations import (
    StitchedClassifier,
    select_test_images,
)
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.stage import Stage, StageParameters
from mthesis.transfer.concept_vectors import build_concept_vectors
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import get_files_dir, get_run_paths

FAMILIES = ("v", "vmean")
SLOTS = ("S", "T", "fwd_ortho", "fwd_ls")
HEADS = tuple(f"{family}_{slot}" for family in FAMILIES for slot in SLOTS)
PAIRS = tuple(combinations(HEADS, 2))
BATCH = 1024
SIM_COLS = ["run", "img_idx", "digit", "positive", "pair", "cosine_sim", "spearman"]


class LrpMlpParameters(StageParameters):
    root: Path = Path("ckpts/mlp_idx2")
    """Checkpoint root holding one <src>_<tgt> folder per architecture pair."""
    pair: str = "mlp_128_64_32_mlp_128_64_32"
    """Architecture pair folder under root."""
    params_path: Path = Path("params/mlp/vary_data_fix_models.json")
    """Params JSON the runs under root were produced with (run folder, layer, seeds)."""
    experiment: str = "all"
    """Binary concept to run (see mthesis.experiments.concepts), or 'all'."""
    n_per_class: PositiveInt | None = 10
    """Test images explained per digit; null: every pos and neg test image, no pngs."""
    add_artifact: bool = False
    """Stamp the test images with the corner square (Clever Hans models)."""
    runs: list[NonNegativeInt] | None = None
    """Run indices to explain (default: all runs in the config)."""

    @field_validator("experiment")
    @classmethod
    def _known_experiment(cls, experiment: str) -> str:
        if experiment != "all" and experiment not in EXPERIMENTS:
            raise ValueError(f"must be 'all' or one of {list(EXPERIMENTS)}")
        return experiment

    def out_name(self) -> str:
        return "lrp" if self.n_per_class else "lrp_testset"


def build_heads(
    params: Params, paths: dict[str, Path]
) -> dict[str, StitchedClassifier]:
    """Every head of ``HEADS``; the ``_S`` heads run on the source front."""
    cv = build_concept_vectors(
        src_clf_path=paths["src_clf"],
        tgt_clf_path=paths["tgt_clf"],
        A_ortho_path=paths["A_ortho"],
        A_ls_path=paths["A_ls"],
        device=params.device,
        src_vmean_path=paths["src_vmean"],
        tgt_vmean_path=paths["tgt_vmean"],
    )
    return {
        name: StitchedClassifier(
            model_ckpt=paths["src_model" if name.endswith("_S") else "tgt_model"],
            layer_idx=(
                params.src_layer_idx if name.endswith("_S") else params.tgt_layer_idx
            ),
            v=cv[name][0],
            b=cv[name][1],
            device=params.device,
        )
        for name in HEADS
    }


def pos_neg(
    images: torch.Tensor, labels: torch.Tensor, params: Params
) -> tuple[torch.Tensor, torch.Tensor]:
    """The images and labels of pos and neg digits only."""
    exp = params.experiment
    keep = torch.isin(labels, torch.tensor(sorted(exp.pos | exp.neg)))
    return images[keep], labels[keep]


def explained_images(
    params: Params, run_idx: int, n_per_class: int | None, add_artifact: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """The first ``n_per_class`` test images per digit, or all pos and neg ones."""
    if n_per_class:
        return select_test_images(params, run_idx, n_per_class, add_artifact)
    _, _, test = get_mnist_loaders(
        params,
        seed=params.A_data_seeds[run_idx],
        train_loader_shuffle=False,
        artifact=add_artifact,
    )
    return pos_neg(*collect(test), params)


def train_pos_neg(
    params: Params, run_idx: int, add_artifact: bool
) -> tuple[torch.Tensor, np.ndarray]:
    """Pos and neg training images and whether each is positive."""
    train, _, _ = get_mnist_loaders(
        params,
        seed=params.A_data_seeds[run_idx],
        train_loader_shuffle=False,
        artifact=add_artifact,
    )
    images, labels = pos_neg(*collect(train), params)
    return images, is_positive(labels, params)


def is_positive(labels: torch.Tensor, params: Params) -> np.ndarray:
    """Whether each label is a positive digit."""
    return torch.isin(labels, torch.tensor(sorted(params.experiment.pos))).numpy()


def head_logits(head: StitchedClassifier, images: torch.Tensor) -> np.ndarray:
    """Concept logit of every image."""
    device = next(head.parameters()).device
    with torch.inference_mode():
        return torch.cat(
            [head(x.to(device)).cpu() for x in images.split(BATCH)]
        ).numpy()


def lrp_maps(
    head: StitchedClassifier, images: torch.Tensor
) -> tuple[np.ndarray, float]:
    """(N, 28, 28) LRP heatmaps of one head and the largest conservation gap."""
    device = next(head.parameters()).device
    # The first Linear sees the flattened image, which is where ZBox applies its bounds.
    low = torch.full((1, images[0].numel()), MNIST_MIN, device=device)
    high = torch.full_like(low, MNIST_MAX)
    maps, gaps = [], []
    for x in images.split(BATCH):
        relevance, gap = lrp_batch(head, x.to(device), low, high)
        maps.append(relevance.sum(dim=1).cpu().numpy())
        gaps.append(gap.max().item())
    return np.concatenate(maps), max(gaps)


def threshold(name: str, train_logits: np.ndarray, train_pos: np.ndarray) -> float:
    """Logit above which a head reads positive."""
    if not name.startswith("vmean"):
        return 0.0
    return float(
        0.5 * (train_logits[train_pos].mean() + train_logits[~train_pos].mean())
    )


def row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine of every row pair of two (N, D) arrays; NaN where a row is zero."""
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    dots = np.einsum("nd,nd->n", a, b)
    return np.divide(dots, norms, out=np.full(len(a), np.nan), where=norms > 0)


def centered_ranks(maps: np.ndarray) -> np.ndarray:
    """Per-image pixel ranks minus their mean, so their row cosine is Spearman's rho."""
    ranks = rankdata(maps.reshape(len(maps), -1), axis=1)
    return ranks - ranks.mean(axis=1, keepdims=True)


def heatmap_sims(
    maps: dict[str, np.ndarray], labels: torch.Tensor, positive: np.ndarray, run: int
) -> pd.DataFrame:
    """Per image and head pair the cosine and Spearman's rho of the two heatmaps."""
    flat = {
        name: hm.reshape(len(hm), -1).astype(np.float64) for name, hm in maps.items()
    }
    ranks = {name: centered_ranks(hm) for name, hm in flat.items()}
    frames = [
        pd.DataFrame(
            {
                "run": run,
                "img_idx": np.arange(len(labels)),
                "digit": labels.numpy(),
                "positive": positive,
                "pair": f"{a}_vs_{b}",
                "cosine_sim": row_cosine(flat[a], flat[b]),
                "spearman": row_cosine(ranks[a], ranks[b]),
            }
        )
        for a, b in PAIRS
    ]
    return pd.concat(frames, ignore_index=True)[SIM_COLS]


def summarize(sims: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over images and runs per head pair, in ``PAIRS`` order."""
    summary = sims.groupby("pair", sort=False)[["cosine_sim", "spearman"]].agg(
        ["mean", "std"]
    )
    summary.columns = ["_".join(c) for c in summary.columns]
    summary["n"] = sims.groupby("pair", sort=False).size()
    return summary.reset_index()


def class_name(positive: bool) -> str:
    return "positive" if positive else "negative"


def plot_image(
    image: np.ndarray,
    heatmaps: dict[str, np.ndarray],
    preds: dict[str, bool],
    digit: int,
    positive: bool,
    save_path: Path,
) -> None:
    """Input and one heatmap per head titled with its prediction, each on its own symmetric scale."""
    # Heads differ in logit scale by orders of magnitude.
    fig, axes = plt.subplots(
        1, 1 + len(heatmaps), figsize=(2.0 * (1 + len(heatmaps)), 2.6)
    )
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title(f"input: digit {digit}\n{class_name(positive)}", fontsize=9)
    for ax, (name, hm) in zip(axes[1:], heatmaps.items(), strict=True):
        scale = float(np.abs(hm).max()) or 1.0
        ax.imshow(hm, cmap="RdBu_r", vmin=-scale, vmax=scale)
        ax.set_title(
            f"{name}\npred: {class_name(preds[name])}",
            fontsize=9,
            color="black" if preds[name] == positive else "tab:red",
        )
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def explain_run(
    params: Params, params_in: LrpMlpParameters, run_idx: int, paths: dict[str, Path]
) -> pd.DataFrame:
    """Heatmaps, similarities and figures of one run; returns the similarities."""
    heads = build_heads(params, paths)
    images, labels = explained_images(
        params, run_idx, params_in.n_per_class, params_in.add_artifact
    )
    logger.info(f"{len(images)} test images, {len(heads)} heads")
    maps: dict[str, np.ndarray] = {}
    gaps: list[float] = []
    for name, head in heads.items():
        maps[name], gap = lrp_maps(head, images)
        gaps.append(gap)
    logger.info(f"max LRP conservation gap {max(gaps):.4f}")

    train_images, train_pos = train_pos_neg(params, run_idx, params_in.add_artifact)
    thresholds = {
        name: threshold(name, head_logits(head, train_images), train_pos)
        for name, head in heads.items()
    }
    logits = {name: head_logits(head, images) for name, head in heads.items()}
    preds = {name: logits[name] > thresholds[name] for name in heads}
    positive = is_positive(labels, params)

    out_dir = paths["src_model"].parent / params_in.out_name()
    out_dir.mkdir(exist_ok=True)
    np.savez(
        out_dir / "heatmaps.npz",
        images=images.cpu().numpy(),
        labels=labels.numpy(),
        allow_pickle=False,
        **{f"heatmap_{name}": hm for name, hm in maps.items()},
        **{f"logit_{name}": lg for name, lg in logits.items()},
        **{f"threshold_{name}": np.array(t) for name, t in thresholds.items()},
    )
    sims = heatmap_sims(maps, labels, positive, run_idx)
    sims.to_csv(out_dir / "heatmap_cosine_sims.csv", index=False)
    if not params_in.n_per_class:
        return sims
    for i, digit in enumerate(labels.tolist()):
        plot_image(
            images[i].sum(dim=0).cpu().numpy(),
            {name: hm[i] for name, hm in maps.items()},
            {name: bool(p[i]) for name, p in preds.items()},
            digit,
            bool(positive[i]),
            out_dir / f"img{i}_digit{digit}.png",
        )
    return sims


def main(params_in: LrpMlpParameters) -> None:
    """LRP heatmaps and their similarities, every run of every concept."""
    logger.info(f"device: {DEVICE}")
    names = (
        list(EXPERIMENTS) if params_in.experiment == "all" else [params_in.experiment]
    )
    for name in names:
        params = load_params_from_json(
            params_in.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
        )
        runs = (
            params_in.runs if params_in.runs is not None else range(params.num_runs())
        )
        sims = []
        for run_idx in runs:
            logger.info(f"=== [{name}] run {run_idx} LRP ===")
            paths = get_run_paths(params, params_in.pair, run_idx, params_in.root)
            sims.append(explain_run(params, params_in, run_idx, paths))
        summary = summarize(pd.concat(sims, ignore_index=True))
        out_dir = (
            get_files_dir(params, params_in.pair, params_in.root) / params_in.out_name()
        )
        out_dir.mkdir(exist_ok=True)
        summary.to_csv(out_dir / "heatmap_cosine_sims_summary.csv", index=False)
        logger.info(f"[{name}] heatmap similarities\n{summary.round(4).to_string()}")


class LrpMlpStage(Stage[LrpMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.root / self.params.pair

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(LrpMlpStage)
