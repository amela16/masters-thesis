"""Heatmaps of diff-of-means probes stitched onto the source and target MLPs.

Run after ``mthesis.run.mlp.run_train_cavs_affinemaps_mlp``. Every head is the
front of a model up to the cut layer with a concept vector as linear head
(:class:`~mthesis.explainable.mlp_zero_or_one_explanations.StitchedClassifier`):

    src        source front + vmean_S
    tgt        target front + vmean_T
    fwd_<map>  target front + vmean_S forward-transferred through A_<map>
    geo_<map>  target front + vmean_S geometry-transferred through A_<map>

IG, GradientShap and LRP explain each head's logit on stamped test images and
the blank stamped image. Writes under ``<run folder>/stitched_classifier/``:

    run_<i>_heatmaps.npz             images, kinds and one heatmap array per
                                     head and method (``<head>_<method>``)
    run_<i>_<transfer>_<method>.png  one positive, one negative and the blank
                                     image; src, tgt and a column per map
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from loguru import logger
from matplotlib.patches import Rectangle
from pydantic import NonNegativeInt, PositiveInt

from mthesis.config import Params
from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.explainable.mlp_clever_hans import METHODS, SIDE, SQUARE, attribute
from mthesis.explainable.mlp_zero_or_one_explanations import StitchedClassifier
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import MlpStageParameters
from mthesis.run.common.stage import Stage
from mthesis.run.mlp.run_clever_hans_mlp import explanation_inputs
from mthesis.transfer.concept_vectors import build_concept_vectors
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import extra_map_paths, get_files_dir, get_run_paths

TRANSFERS = ("fwd", "geo")
TRANSFER_TITLES = {"fwd": "forward", "geo": "geometric"}


class StitchedClassifierMlpParameters(MlpStageParameters):
    params_path: Path = Path("params/mlp/clever_hans_idx2.json")
    n_per_digit: PositiveInt = 3
    """Stamped test images explained per digit."""
    samples: PositiveInt = 256
    """Integrated-gradients steps and GradientShap samples per heatmap."""
    runs: list[NonNegativeInt] | None = None
    """Run indices to explain (default: all runs in the config)."""


def map_names(paths: dict[str, Path]) -> list[str]:
    """Every affine map of the run, ortho and ls first."""
    return ["ortho", "ls", *extra_map_paths(paths)]


def build_heads(
    params: Params, paths: dict[str, Path]
) -> dict[str, StitchedClassifier]:
    """vmean_S on the source front, vmean_T and every transferred vmean_S on the target front."""
    cv = build_concept_vectors(
        src_clf_path=paths["src_clf"],
        tgt_clf_path=paths["tgt_clf"],
        A_ortho_path=paths["A_ortho"],
        A_ls_path=paths["A_ls"],
        device=params.device,
        src_vmean_path=paths["src_vmean"],
        tgt_vmean_path=paths["tgt_vmean"],
        extra_map_paths=extra_map_paths(paths) or None,
    )
    vectors = {"src": cv["vmean_S"], "tgt": cv["vmean_T"]} | {
        f"{kind}_{m}": cv[f"vmean_{kind}_{m}"]
        for kind in TRANSFERS
        for m in map_names(paths)
    }
    return {
        name: StitchedClassifier(
            model_ckpt=paths["src_model" if name == "src" else "tgt_model"],
            layer_idx=params.src_layer_idx if name == "src" else params.tgt_layer_idx,
            v=v,
            b=b,
            device=params.device,
        )
        for name, (v, b) in vectors.items()
    }


def explain_heads(
    heads: dict[str, StitchedClassifier],
    images: torch.Tensor,
    samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """``{<head>_<method>: (N, 28, 28)}`` heatmaps of every head, method and image."""
    return {
        f"{name}_{method}": np.stack(
            [
                attribute(method, head, img.unsqueeze(0).to(DEVICE), samples, seed)[0]
                for img in images
            ]
        )
        for name, head in heads.items()
        for method in METHODS
    }


def plot_transfer(
    images: torch.Tensor,
    kinds: list[str],
    maps: dict[str, np.ndarray],
    columns: list[str],
    title: str,
    save_path: Path,
) -> None:
    """One row per input kind, a column per head; each panel on its own symmetric scale."""
    # Transferred heads differ in logit scale by orders of magnitude, so a shared
    # scale would blank out the weak ones.
    first = [kinds.index(k) for k in ("pos", "neg", "blank") if k in kinds]
    fig, axes = plt.subplots(
        len(first),
        1 + len(columns),
        figsize=(1.7 * (1 + len(columns)), 1.9 * len(first)),
        squeeze=False,
    )
    for row, idx in enumerate(first):
        axes[row, 0].imshow(images[idx, 0].numpy(), cmap="gray")
        axes[row, 0].set_ylabel(kinds[idx])
        for ax, key in zip(axes[row, 1:], columns, strict=True):
            heatmap = maps[key][idx]
            scale = float(np.abs(heatmap).max()) or 1.0
            ax.imshow(heatmap, cmap="RdBu_r", vmin=-scale, vmax=scale)
            if row == 0:
                ax.set_title(key.rsplit("_", 1)[0], fontsize=8)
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
    fig.suptitle(title, fontsize=9)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_run(
    out_dir: Path,
    run_idx: int,
    images: torch.Tensor,
    kinds: list[str],
    maps: dict[str, np.ndarray],
    names: list[str],
) -> None:
    """One figure per transfer and method."""
    for transfer in TRANSFERS:
        for method in METHODS:
            columns = [f"{h}_{method}" for h in ("src", "tgt")] + [
                f"{transfer}_{m}_{method}" for m in names
            ]
            plot_transfer(
                images,
                kinds,
                maps,
                columns,
                f"{TRANSFER_TITLES[transfer]} transfer of vmean_S, {method}",
                out_dir / f"run_{run_idx}_{transfer}_{method}.png",
            )


def explain_concept(name: str, params_in: StitchedClassifierMlpParameters) -> None:
    """Heatmaps and figures of every run of one concept."""
    params = load_params_from_json(
        params_in.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
    )
    out_dir = (
        get_files_dir(params, params_in.arch_key(), params_in.ckpts_root)
        / "stitched_classifier"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = params_in.runs if params_in.runs is not None else range(params.num_runs())
    for run_idx in runs:
        paths = get_run_paths(
            params, params_in.arch_key(), run_idx, params_in.ckpts_root
        )
        heads = build_heads(params, paths)
        images, _, kinds = explanation_inputs(params, run_idx, params_in.n_per_digit)
        maps = explain_heads(heads, images, params_in.samples, seed=run_idx)
        np.savez(
            out_dir / f"run_{run_idx}_heatmaps.npz",
            images=images.numpy(),
            kinds=np.array(kinds),
            allow_pickle=False,
            **maps,
        )
        plot_run(out_dir, run_idx, images, kinds, maps, map_names(paths))
        logger.info(f"[{name}] run {run_idx}: heatmaps in {out_dir}")


def main(params: StitchedClassifierMlpParameters) -> None:
    """IG, GradientShap and LRP heatmaps of stitched diff-of-means heads."""
    logger.info(f"device: {DEVICE}")
    for name in params.experiment_names():
        logger.info(f"=== [{name}] stitched classifier heatmaps ===")
        explain_concept(name, params)


class StitchedClassifierMlpStage(Stage[StitchedClassifierMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(StitchedClassifierMlpStage)
