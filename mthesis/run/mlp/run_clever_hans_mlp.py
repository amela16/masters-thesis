"""Clever Hans check of the MLPs trained with the corner artifact.

Run after ``mthesis.run.mlp.run_train_mlp add_artifact=true``. Compares the
Clever Hans source/target models with the clean ones, which are read from
another run folder and never retrained. Layer indices do not matter here, so
the layer 2 and layer 3 configs share these results. Writes under
``<run folder>/clever_hans/``:

    behaviour.csv        accuracy and per-class error split (``Behaviour``) on
                         the clean, stamped and swapped test sets
    blank.csv            prediction on a blank image with and without the square
    heatmap_square.csv   share of positive relevance inside the square per image
    heatmap_summary.csv  that share averaged per model, method and input kind
    run_<i>_heatmaps.npz heatmaps of every model and method
    run_<i>_heatmaps.png one positive, one negative and the blank stamped image
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from loguru import logger
from matplotlib.patches import Rectangle
from pydantic import BaseModel, PositiveInt

from mthesis.config import Params
from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.explainable.mlp_clever_hans import (
    METHODS,
    SIDE,
    SQUARE,
    BehaviourRow,
    BlankRow,
    Heatmap,
    HeatmapRow,
    behaviour_metrics,
    blank_inputs,
    closed_set_logits,
    collect,
    condition_images,
    explain_image,
    first_per_digit,
    pos_probability,
    predict,
    square_share,
)
from mthesis.models.vision_models.mlp import MLP
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import CleanReferenceParameters
from mthesis.run.common.stage import Stage
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import get_files_dir, get_run_paths
from mthesis.utils.save import save_table
from mthesis.utils.tables import table_text


class CleverHansMlpParameters(CleanReferenceParameters):
    n_per_digit: PositiveInt = 3
    """Stamped test images explained per digit."""
    samples: PositiveInt = 256
    """Integrated-gradients steps and GradientShap samples per heatmap."""


@dataclass
class NamedModel:
    variant: str
    role: str
    model: MLP


def load_models(
    params: Params, params_in: CleverHansMlpParameters, run_idx: int
) -> list[NamedModel]:
    """The Clever Hans and the clean source/target MLPs of one run."""
    ckpts = get_run_paths(params, params_in.arch_key(), run_idx, params_in.ckpts_root)
    clean_dir = params_in.clean_run_dir(params.experiment.name, run_idx)
    paths = {
        ("clever_hans", "source"): ckpts["src_model"],
        ("clever_hans", "target"): ckpts["tgt_model"],
        ("clean", "source"): clean_dir / f"run_{run_idx}_source.pth",
        ("clean", "target"): clean_dir / f"run_{run_idx}_target.pth",
    }
    return [
        NamedModel(variant, role, MLP.load_from_ckpt(path, device=DEVICE))
        for (variant, role), path in paths.items()
    ]


def behaviour_rows(
    params: Params, run_idx: int, models: list[NamedModel]
) -> list[BehaviourRow]:
    """Metrics per model on the clean, stamped and swapped test sets."""
    exp = params.experiment
    digits = sorted(exp.model_digits)
    _, _, test = get_mnist_loaders(params, seed=params.A_data_seeds[run_idx])
    clean, labels = collect(test)
    rows = []
    for condition, images in condition_images(clean, labels, exp.pos, exp.neg).items():
        for m in models:
            metrics = behaviour_metrics(
                predict(m.model, images, digits), labels, exp.pos, exp.neg
            )
            rows.append(
                BehaviourRow(
                    concept=exp.name,
                    run=run_idx,
                    model=m.variant,
                    role=m.role,
                    condition=condition,
                    **metrics.model_dump(),
                )
            )
    return rows


def blank_rows(
    params: Params, run_idx: int, models: list[NamedModel]
) -> list[BlankRow]:
    """Prediction per model on the blank image with and without the square."""
    exp = params.experiment
    digits = sorted(exp.model_digits)
    rows = []
    for m in models:
        for name, image in blank_inputs().items():
            logits = closed_set_logits(m.model, image, digits)
            rows.append(
                BlankRow(
                    concept=exp.name,
                    run=run_idx,
                    model=m.variant,
                    role=m.role,
                    input=name,
                    pred_digit=digits[int(logits.argmax())],
                    pos_prob=pos_probability(logits, digits, exp.pos),
                )
            )
    return rows


def explanation_inputs(
    params: Params, run_idx: int, n_per_digit: int
) -> tuple[torch.Tensor, list[str], list[str]]:
    """Stamped test images and the blank stamped one, with an id and a kind (pos, neg, blank) each."""
    exp = params.experiment
    _, _, test = get_mnist_loaders(params, seed=params.A_data_seeds[run_idx])
    clean, labels = collect(test)
    stamped = condition_images(clean, labels, exp.pos, exp.neg)["stamped"]
    picked = first_per_digit(labels, exp.pos | exp.neg, n_per_digit)
    blank = blank_inputs()["blank_stamped"]
    images = torch.cat([stamped[picked], blank])
    ids = [f"test{i}" for i in picked] + ["blank_stamped"]
    kinds = ["pos" if int(labels[i]) in exp.pos else "neg" for i in picked] + ["blank"]
    return images, ids, kinds


def heatmap_rows(
    params: Params,
    run_idx: int,
    models: list[NamedModel],
    params_in: CleverHansMlpParameters,
) -> tuple[list[HeatmapRow], dict[str, np.ndarray], torch.Tensor, list[str]]:
    """Square share per image, model and method, plus the heatmaps themselves."""
    digits = sorted(params.experiment.model_digits)
    images, ids, kinds = explanation_inputs(params, run_idx, params_in.n_per_digit)
    rows: list[HeatmapRow] = []
    maps: dict[str, list[Heatmap]] = {}
    for m in models:
        for img, input_id, kind in zip(images, ids, kinds, strict=True):
            pred, explained = explain_image(
                m.model, img.unsqueeze(0).to(DEVICE), digits, params_in.samples, run_idx
            )
            for method, (heatmap, gap) in explained.items():
                maps.setdefault(f"{m.variant}_{m.role}_{method}", []).append(heatmap)
                rows.append(
                    HeatmapRow(
                        concept=params.experiment.name,
                        run=run_idx,
                        model=m.variant,
                        role=m.role,
                        input=input_id,
                        kind=kind,
                        pred_digit=pred,
                        method=method,
                        square_share=square_share(heatmap),
                        completeness_gap=gap,
                    )
                )
    return rows, {k: np.stack(v) for k, v in maps.items()}, images, kinds


def plot_heatmaps(
    images: torch.Tensor,
    kinds: list[str],
    maps: dict[str, np.ndarray],
    save_path: Path,
) -> None:
    """One row per input kind, a column per model and method; one symmetric scale per row and method."""
    first = [kinds.index(k) for k in ("pos", "neg", "blank") if k in kinds]
    keys = list(maps)
    fig, axes = plt.subplots(
        len(first),
        1 + len(keys),
        figsize=(1.7 * (1 + len(keys)), 1.9 * len(first)),
        squeeze=False,
    )
    for row, idx in enumerate(first):
        axes[row, 0].imshow(images[idx, 0].numpy(), cmap="gray")
        axes[row, 0].set_ylabel(kinds[idx])
        for method in METHODS:
            scale = (
                max(
                    float(np.abs(maps[k][idx]).max())
                    for k in keys
                    if k.endswith(method)
                )
                or 1.0
            )
            for col, key in enumerate(keys, start=1):
                if key.endswith(method):
                    axes[row, col].imshow(
                        maps[key][idx], cmap="RdBu_r", vmin=-scale, vmax=scale
                    )
                    if row == 0:
                        axes[row, col].set_title(key.replace("_", "\n"), fontsize=7)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.add_patch(
                Rectangle(
                    (SIDE - SQUARE - 0.5, SIDE - SQUARE - 0.5),
                    SQUARE,
                    SQUARE,
                    fill=False,
                    ec="k",
                    lw=0.6,
                )
            )
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_concept(name: str, params_in: CleverHansMlpParameters) -> None:
    """Behaviour, blank-image and heatmap results of one concept."""
    params = load_params_from_json(
        params_in.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
    )
    out_dir = (
        get_files_dir(params, params_in.arch_key(), params_in.ckpts_root)
        / "clever_hans"
    )
    runs = params_in.runs if params_in.runs is not None else range(params.num_runs())

    out_dir.mkdir(parents=True, exist_ok=True)
    behaviour, blank, heat = [], [], []
    for run_idx in runs:
        models = load_models(params, params_in, run_idx)
        behaviour += behaviour_rows(params, run_idx, models)
        blank += blank_rows(params, run_idx, models)
        rows, maps, images, kinds = heatmap_rows(params, run_idx, models, params_in)
        heat += rows
        np.savez(
            out_dir / f"run_{run_idx}_heatmaps.npz",
            images=images.numpy(),
            allow_pickle=False,
            **maps,
        )
        plot_heatmaps(images, kinds, maps, out_dir / f"run_{run_idx}_heatmaps.png")

    tables: dict[str, Sequence[BaseModel]] = {
        "behaviour": behaviour,
        "blank": blank,
        "heatmap_square": heat,
    }
    for stem, table in tables.items():
        frame = pd.DataFrame([r.model_dump() for r in table])
        save_table(frame, out_dir / f"{stem}.csv", stem)
        if stem != "heatmap_square":
            logger.info(table_text(frame, f"[{name}] {stem}"))

    heat_frame = pd.DataFrame([r.model_dump() for r in heat])
    summary = (
        heat_frame.groupby(["model", "role", "method", "kind"])[
            ["square_share", "completeness_gap"]
        ]
        .mean()
        .reset_index()
    )
    save_table(summary, out_dir / "heatmap_summary.csv", "heatmap summary")
    logger.info(
        table_text(summary, f"[{name}] square share (chance {SQUARE**2 / SIDE**2:.3f})")
    )


def main(params: CleverHansMlpParameters) -> None:
    """MLP Clever Hans stage: behaviour, blank-image and heatmap checks."""
    logger.info(f"device: {DEVICE}")
    for name in params.experiment_names():
        logger.info(f"=== [{name}] clever hans ===")
        evaluate_concept(name, params)


class CleverHansMlpStage(Stage[CleverHansMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(CleverHansMlpStage)
