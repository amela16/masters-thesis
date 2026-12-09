"""Integrated-gradients pixel explanations for the MLP zero-vs-one experiment.

Source and target model get the *same* MNIST image. A linear concept probe is
stitched onto the cut layer (front part of the MLP via
:func:`~mthesis.models.vision_models.stitched_mlp.extract_part_mlp` + the probe as
a linear head), and integrated gradients attribute the concept logit back to
the input pixels. This shows which pixels the trained source classifier (on
source activations) focuses on, compared with the pixels the transferred
classifiers (on target activations) focus on.

Stitched heads compared per run:

    src         source front + trained source probe ``v_S``
    tgt         target front + trained target probe ``v_T`` (reference)
    fwd_ortho   target front + forward-transferred ``v_S`` through ``A_ortho``
    geo_ortho   target front + geometry-transferred ``v_S`` through ``A_ortho``
    fwd_ls      same as fwd_ortho with the least-squares map
    geo_ls      same as geo_ortho with the least-squares map
    rand        target front + norm-matched random vector (negative control:
                the noise floor every transferred head must beat)

Outputs (under ``<run_dir>/explanations/`` per run):

    heatmaps.npz                 images, labels + one ``(N, 28, 28)`` heatmap
                                 array per head
    heatmap_cosine_sims.csv      per-image cosine similarity + Spearman rank
                                 correlation between the src heatmap and every
                                 other head's heatmap
    faithfulness.csv             per image/head: deletion/insertion AUC of the
                                 head's own IG heatmap (see
                                 :mod:`mthesis.explainable.faithfulness`)
    faithfulness_curves.npz      the raw deletion/insertion logit curves
    img<i>_digit<d>.png          input image + all heatmaps side by side

plus aggregated CSVs across runs under ``<files_dir>/explanations/``.

Needs the run artifacts from the main pipeline (models, probes, affine maps);
invoked via ``mthesis.run.mlp.run_explainmethods_mlp`` (pipeline stage 5).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loguru import logger

from mthesis.config import Experiment, Params
from mthesis.explainable.faithfulness import (
    faithfulness_curves,
    faithfulness_metrics,
    save_run_faithfulness,
    summarize_faithfulness,
)
from mthesis.explainable.heatmap_metrics import spearman_corr
from mthesis.models.vision_models.stitched_mlp import extract_part_mlp
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.transfer.concept_vectors import build_concept_vectors, random_probe_like
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import get_files_dir, get_run_paths
from mthesis.utils.save import save_table
from mthesis.utils.tables import table_text

ARCH = "mlp"  # overwritten in run_mlp_explanations() once arch is known

# An all-black image after the MNIST normalization used in
# mthesis.preprocess.load_images.get_mnist_loaders -- the IG baseline.
MNIST_BLACK = (0.0 - 0.1307) / 0.3081

# Logistic-probe concept vectors from build_concept_vectors, in plot order,
# plus the "rand" negative control (norm-matched random vector on the target).
# vmean_* probes are skipped here; add them if the diff-of-means view is needed.
HEAD_NAMES = ("src", "tgt", "fwd_ortho", "geo_ortho", "fwd_ls", "geo_ls", "rand")


def head_names(paths: dict[str, Path]) -> tuple[str, ...]:
    """``HEAD_NAMES`` extended with fwd/geo heads of the run's extra maps
    (e.g. cond-banded, identity), matching the ResNet explanation script.
    """
    from mthesis.utils.paths import extra_map_paths

    extra = [
        f"{kind}_{name}" for name in extra_map_paths(paths) for kind in ("fwd", "geo")
    ]
    return HEAD_NAMES[:-1] + tuple(extra) + HEAD_NAMES[-1:]


# Occlusion block side length for the faithfulness curves (per-pixel on MNIST).
FAITH_CELL = 1
FAITH_COLS = [
    "run",
    "img_idx",
    "digit",
    "head",
    "logit_full",
    "logit_base",
    "deletion_auc",
    "insertion_auc",
]


# ---------------------------------------------------------------------------
# Stitched classifier + integrated gradients
# ---------------------------------------------------------------------------


class StitchedClassifier(nn.Module):
    """Front part of an MLP up to the cut layer with a probe stitched on top.

    Maps an input image to the scalar concept logit ``act @ v.T + b``, where
    ``act`` is the post-ReLU activation at the cut layer -- the same raw
    activations the probes were fit on (their intercepts are rebased to raw
    activations in create_model_files).
    """

    def __init__(
        self,
        model_ckpt: Path,
        layer_idx: int,
        v: np.ndarray,
        b: np.ndarray,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.front = extract_part_mlp(
            checkpoint=model_ckpt, start=True, layer_idx=layer_idx, device=device
        )
        v_t = torch.as_tensor(v, dtype=torch.float32).reshape(1, -1)
        b_t = torch.as_tensor(b, dtype=torch.float32).reshape(1)
        self.head = nn.Linear(v_t.shape[1], 1)
        with torch.no_grad():
            self.head.weight.copy_(v_t)
            self.head.bias.copy_(b_t)
        self.to(device)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.front(x)).squeeze(-1)  # (B,) concept logit


def integrated_gradients(
    model: nn.Module,
    x: torch.Tensor,
    baseline: torch.Tensor,
    steps: int = 64,
    chunk: int | None = None,
) -> tuple[torch.Tensor, float]:
    """Integrated gradients of a scalar-output model for one image.

    Args:
        model: maps a batch of images to a ``(B,)`` scalar logit.
        x: one image, shape ``(1, C, H, W)``.
        baseline: same shape as ``x``.
        steps: Riemann-midpoint interpolation steps.
        chunk: interpolation points per forward/backward batch (memory bound
            for large inputs, e.g. 224x224 ResNet). ``None`` -> all at once.

    Returns:
        ``(attr, completeness_err)`` -- attributions with the shape of ``x[0]``
        and the absolute gap between ``attr.sum()`` and ``f(x) - f(baseline)``
        (should be ~0; large values mean ``steps`` is too small).
    """
    alphas = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps
    delta = x - baseline
    view = (-1,) + (1,) * (x.dim() - 1)

    grad_sum = torch.zeros_like(x)
    for alpha_chunk in alphas.split(chunk or steps):
        points = (baseline + alpha_chunk.view(view) * delta).requires_grad_(True)
        grads = torch.autograd.grad(model(points).sum(), points)[0]
        grad_sum += grads.sum(dim=0, keepdim=True)
    attr = (delta * grad_sum / steps).squeeze(0)

    with torch.no_grad():
        gap = attr.sum() - (model(x) - model(baseline)).squeeze()
    return attr.detach(), gap.abs().item()


# ---------------------------------------------------------------------------
# Per-run pieces
# ---------------------------------------------------------------------------


def build_stitched_heads(
    params: Params,
    paths: dict[str, Path],
    rand_seed: int,
) -> dict[str, StitchedClassifier]:
    """One stitched classifier per concept vector, keyed by ``HEAD_NAMES``.

    ``src`` runs on the source model's front part, everything else on the
    target model's front part. ``rand`` is the negative control: a random
    direction with ``v_T``'s norm and bias, seeded per run.
    """
    from mthesis.utils.paths import extra_map_paths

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
    vector_keys = {"src": "v_S", "tgt": "v_T"}
    for name in head_names(paths):
        if name.startswith(("fwd_", "geo_")):
            vector_keys[name] = f"v_{name}"

    heads: dict[str, StitchedClassifier] = {}
    for name in head_names(paths):
        on_source = name == "src"
        if name == "rand":
            v, b = random_probe_like(*cv["v_T"], seed=rand_seed)
        else:
            v, b = cv[vector_keys[name]]
        heads[name] = StitchedClassifier(
            model_ckpt=paths["src_model" if on_source else "tgt_model"],
            layer_idx=params.src_layer_idx if on_source else params.tgt_layer_idx,
            v=v,
            b=b,
            device=params.device,
        )
    return heads


def select_test_images(
    params: Params, run_idx: int, n_per_class: int, add_artifact: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """First ``n_per_class`` test images per digit, in loader order.

    The test loader is deterministic (no shuffle, fixed class filter), so the
    same images are picked on every machine.
    """
    _, _, test_loader = get_mnist_loaders(
        params=params,
        seed=params.A_data_seeds[run_idx],
        train_loader_shuffle=False,
        artifact=add_artifact,
    )
    wanted = sorted(params.experiment.pos | params.experiment.neg)
    images: list[torch.Tensor] = []
    labels: list[int] = []
    counts = {c: 0 for c in wanted}
    for batch_x, batch_y in test_loader:
        for img, y in zip(batch_x, batch_y, strict=False):
            y = int(y)
            if y in counts and counts[y] < n_per_class:
                counts[y] += 1
                images.append(img)
                labels.append(y)
        if all(counts[c] >= n_per_class for c in wanted):
            break
    return torch.stack(images).to(params.device), torch.tensor(labels)


def plot_heatmap_row(
    image: np.ndarray,
    heatmaps: dict[str, np.ndarray],
    digit: int,
    save_path: Path,
) -> None:
    """Input image + one IG heatmap per head, on a shared symmetric scale."""
    ncols = 1 + len(heatmaps)
    fig, axes = plt.subplots(1, ncols, figsize=(2.0 * ncols, 2.5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title(f"input (digit {digit})", fontsize=9)

    # One symmetric scale across all heads so panels are comparable; RdBu_r
    # is a CVD-safe diverging map with a neutral midpoint at 0 attribution.
    vmax = max(float(np.abs(hm).max()) for hm in heatmaps.values()) or 1.0
    for ax, (name, hm) in zip(axes[1:], heatmaps.items(), strict=False):
        im = ax.imshow(hm, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(name, fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.colorbar(im, ax=axes, shrink=0.8, label="IG attribution")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def explain_run(
    run_idx: int,
    params: Params,
    ckpts_root: Path,
    n_per_class: int,
    ig_steps: int,
    faith_steps: int,
    add_artifact: bool = False,
) -> tuple[list[dict], list[dict]]:
    """One run's heatmaps + metrics: (cosine rows, faithfulness rows)."""
    paths = get_run_paths(params, ARCH, run_idx, ckpts_root)
    from mthesis.utils.paths import extra_map_paths

    required = [
        "src_model",
        "tgt_model",
        "src_clf",
        "tgt_clf",
        "src_vmean",
        "tgt_vmean",
        "A_ortho",
        "A_ls",
    ]
    required += [f"A_{m}" for m in extra_map_paths(paths)]
    missing = [str(paths[k]) for k in required if not paths[k].exists()]
    if missing:
        raise FileNotFoundError(
            f"Run {run_idx} artifacts missing (run mthesis.experiments.run_exp_mlp "
            f"first): {missing}"
        )

    out_dir = paths["src_model"].parent / "explanations"
    out_dir.mkdir(parents=True, exist_ok=True)

    heads = build_stitched_heads(params, paths, rand_seed=run_idx)
    images, labels = select_test_images(params, run_idx, n_per_class, add_artifact)
    baseline = torch.full_like(images[:1], MNIST_BLACK)

    # heatmaps[name][i] = (28, 28) signed IG attribution of image i for head name
    heatmaps: dict[str, list[np.ndarray]] = {name: [] for name in heads}
    faith_rows: list[dict] = []
    del_curves: dict[str, list[np.ndarray]] = {name: [] for name in heads}
    ins_curves: dict[str, list[np.ndarray]] = {name: [] for name in heads}
    fractions = np.empty(0)
    max_gap = 0.0
    for i, img in enumerate(images):
        x = img.unsqueeze(0)
        for name, model in heads.items():
            attr, gap = integrated_gradients(model, x, baseline, steps=ig_steps)
            hm = attr.sum(dim=0)
            heatmaps[name].append(hm.cpu().numpy())
            max_gap = max(max_gap, gap)

            curves = faithfulness_curves(
                model, x, baseline, hm, n_steps=faith_steps, cell=FAITH_CELL
            )
            fractions = curves["fractions"].numpy()
            del_curves[name].append(curves["deletion"].numpy())
            ins_curves[name].append(curves["insertion"].numpy())
            faith_rows.append(
                {
                    "run": run_idx,
                    "img_idx": i,
                    "digit": int(labels[i]),
                    "head": name,
                    **faithfulness_metrics(curves),
                }
            )
    heatmap_arrays = {name: np.stack(hms) for name, hms in heatmaps.items()}
    logger.info(f"run {run_idx}: max IG completeness gap {max_gap:.4f}")

    np.savez(
        out_dir / "heatmaps.npz",
        images=images.cpu().numpy(),
        labels=labels.numpy(),
        allow_pickle=False,
        **{f"heatmap_{name}": arr for name, arr in heatmap_arrays.items()},
    )
    logger.info(f"Saved heatmaps to {out_dir / 'heatmaps.npz'}")

    # Per-image cosine similarity of the source heatmap vs. every other head.
    rows: list[dict] = []
    names = head_names(paths)
    for i, digit in enumerate(labels.tolist()):
        h_src = torch.from_numpy(heatmap_arrays["src"][i]).reshape(1, -1)
        for name in names[1:]:
            h_other = torch.from_numpy(heatmap_arrays[name][i]).reshape(1, -1)
            rows.append(
                {
                    "run": run_idx,
                    "img_idx": i,
                    "digit": digit,
                    "pair": f"src_vs_{name}",
                    "cosine_sim": nn.functional.cosine_similarity(
                        h_src, h_other
                    ).item(),
                    "spearman": spearman_corr(
                        heatmap_arrays["src"][i], heatmap_arrays[name][i]
                    ),
                }
            )
        plot_heatmap_row(
            image=images[i].sum(dim=0).cpu().numpy(),
            heatmaps={name: heatmap_arrays[name][i] for name in names},
            digit=digit,
            save_path=out_dir / f"img{i}_digit{digit}.png",
        )

    df = pd.DataFrame(
        rows, columns=["run", "img_idx", "digit", "pair", "cosine_sim", "spearman"]
    )
    save_table(df, out_dir / "heatmap_cosine_sims.csv", "heatmap cosine sims")
    save_run_faithfulness(
        out_dir, faith_rows, FAITH_COLS, fractions, del_curves, ins_curves
    )
    return rows, faith_rows


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run_mlp_explanations(
    params_json: str | Path,
    experiment: Experiment,
    device: torch.device,
    ckpts_root: Path = Path("ckpts"),
    n_per_class: int = 5,
    ig_steps: int = 128,
    faith_steps: int = 48,
    runs: list[int] | None = None,
    add_artifact: bool = False,
    arch: str = "mlp",
) -> Path:
    """IG heatmaps + heatmap cosine sims + faithfulness AUCs for every run.

    Returns the directory holding the aggregated CSVs.
    """
    global ARCH
    ARCH = arch

    params = load_params_from_json(params_json, device=device, experiment=experiment)
    run_indices = runs if runs is not None else list(range(params.num_runs()))

    all_rows: list[dict] = []
    all_faith: list[dict] = []
    for run_idx in run_indices:
        logger.info(f"=== [{experiment.name}] explanations run {run_idx} ===")
        cos_rows, faith_rows = explain_run(
            run_idx=run_idx,
            params=params,
            ckpts_root=ckpts_root,
            n_per_class=n_per_class,
            ig_steps=ig_steps,
            faith_steps=faith_steps,
            add_artifact=add_artifact,
        )
        all_rows += cos_rows
        all_faith += faith_rows

    agg_dir = get_files_dir(params, ARCH, ckpts_root) / "explanations"
    df = pd.DataFrame(
        all_rows,
        columns=["run", "img_idx", "digit", "pair", "cosine_sim", "spearman"],
    )
    save_table(
        df, agg_dir / "heatmap_cosine_sims_all_runs.csv", "all-runs heatmap cosine sims"
    )

    summary = (
        df.groupby("pair")[["cosine_sim", "spearman"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(c).rstrip("_") for c in summary.columns]
    save_table(
        summary, agg_dir / "heatmap_cosine_sims_summary.csv", "heatmap cosine summary"
    )
    logger.info(table_text(summary, "heatmap cosine summary"))

    faith_df = pd.DataFrame(all_faith, columns=FAITH_COLS)
    save_table(faith_df, agg_dir / "faithfulness_all_runs.csv", "all-runs faithfulness")
    faith_summary = summarize_faithfulness(faith_df, ["digit", "head"])
    save_table(
        faith_summary, agg_dir / "faithfulness_summary.csv", "faithfulness summary"
    )
    logger.info(table_text(faith_summary, "faithfulness summary"))
    return agg_dir
