"""Deletion/insertion faithfulness curves for stitched concept heads.

Shared by the MLP and ResNet explanation scripts: a stitched head maps an
input image to a scalar concept logit, and an attribution heatmap (e.g.
integrated gradients) claims which pixels carry that logit. The curves test
the claim directly on the model:

    deletion    replace pixels with the baseline in order of decreasing
                attribution and record the logit -- a faithful heatmap drives
                the logit to the baseline value quickly (low AUC).
    insertion   start from the baseline and paste pixels back in the same
                order -- a faithful heatmap recovers the full-image logit
                quickly (high AUC).

Pixels are removed in square ``cell x cell`` blocks (the attribution map is
avg-pooled onto the cell grid first); ``cell=1`` is plain per-pixel removal.
Ranking is by signed attribution *toward the total evidence*: when
``f(x) < f(baseline)`` (negative examples) the sign is flipped so "deletion"
still removes the strongest evidence for the current reading first.

Both AUCs are computed on the curve rescaled so that the full-image logit
maps to 1 and the baseline logit to 0. This makes them comparable across
heads whose probe scales differ (e.g. a forward-transferred vector vs. the
natively trained target probe). When the two endpoint logits (almost)
coincide the normalization is undefined and the AUCs are NaN.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from matplotlib.lines import Line2D

from mthesis.utils.save import save_table

# Endpoint logit gaps below this yield NaN AUCs instead of a blown-up curve.
MIN_LOGIT_GAP = 1e-6

FAITH_METRIC_COLS = ["logit_full", "logit_base", "deletion_auc", "insertion_auc"]


@torch.no_grad()
def faithfulness_curves(
    model: nn.Module,
    x: torch.Tensor,
    baseline: torch.Tensor,
    attribution: torch.Tensor,
    n_steps: int = 48,
    cell: int = 1,
    chunk: int | None = None,
) -> dict[str, torch.Tensor]:
    """Deletion and insertion logit curves for one image and one head.

    Args:
        model: maps a batch of images to a ``(B,)`` scalar concept logit.
        x: one image, shape ``(1, C, H, W)``.
        baseline: same shape as ``x`` (the attribution reference input).
        attribution: ``(H, W)`` signed heatmap in the input-tensor frame.
        n_steps: number of occlusion fractions between 0 and 1 (the curves
            have at most ``n_steps + 1`` points; exact duplicates from
            rounding to whole cells are dropped).
        cell: side length of the square pixel blocks removed together.
        chunk: images per forward batch (memory bound for large inputs).

    Returns:
        ``{"fractions", "deletion", "insertion"}`` -- CPU tensors of equal
        length. ``deletion[0]``/``insertion[-1]`` equal the full-image logit
        and ``deletion[-1]``/``insertion[0]`` the baseline logit exactly.
    """
    _, _, height, width = x.shape
    f_full = float(model(x)[0])
    f_base = float(model(baseline)[0])
    sign = 1.0 if f_full >= f_base else -1.0

    attr = attribution.to(device=x.device, dtype=x.dtype)
    pooled = F.avg_pool2d((sign * attr)[None, None], cell, ceil_mode=True)[0, 0]
    grid_h, grid_w = pooled.shape
    n_cells = grid_h * grid_w

    order = pooled.flatten().argsort(descending=True)
    ranks = torch.empty(n_cells, dtype=torch.long, device=x.device)
    ranks[order] = torch.arange(n_cells, device=x.device)

    ks = torch.linspace(0, n_cells, n_steps + 1, device=x.device)
    ks = ks.round().long().unique()  # sorted ascending, 0 and n_cells included

    # masks[s] is 1 on the pixels of the ks[s] highest-ranked cells.
    masks = (ranks.view(1, -1) < ks.view(-1, 1)).to(x.dtype)
    masks = masks.view(len(ks), 1, grid_h, grid_w)
    masks = masks.repeat_interleave(cell, dim=2)[:, :, :height]
    masks = masks.repeat_interleave(cell, dim=3)[:, :, :, :width]

    def scores(batch: torch.Tensor) -> torch.Tensor:
        outs = [model(b) for b in batch.split(chunk or len(batch))]
        return torch.cat(outs).cpu()

    return {
        "fractions": (ks.to(torch.float32) / n_cells).cpu(),
        "deletion": scores(x * (1 - masks) + baseline * masks),
        "insertion": scores(baseline + (x - baseline) * masks),
    }


def faithfulness_metrics(
    curves: dict[str, torch.Tensor], min_rel_gap: float = 0.0
) -> dict[str, float]:
    """Normalized AUCs + endpoint logits of one curve pair (``FAITH_METRIC_COLS``).

    Curves are rescaled so the full-image logit is 1 and the baseline logit 0;
    faithful heatmaps give a LOW ``deletion_auc`` and a HIGH ``insertion_auc``.
    Values can leave [0, 1] when a curve overshoots its endpoints. AUCs are NaN
    when the endpoint gap is below ``MIN_LOGIT_GAP`` or below ``min_rel_gap``
    times the curves' largest excursion from the baseline logit, where the
    rescaling would only amplify noise.
    """
    fractions = curves["fractions"]
    deletion, insertion = curves["deletion"], curves["insertion"]
    f_full, f_base = float(deletion[0]), float(deletion[-1])
    gap = f_full - f_base
    excursion = float(torch.cat([deletion, insertion]).sub(f_base).abs().max())
    if abs(gap) < max(MIN_LOGIT_GAP, min_rel_gap * excursion):
        del_auc = ins_auc = float("nan")
    else:
        del_auc = float(torch.trapezoid((deletion - f_base) / gap, fractions))
        ins_auc = float(torch.trapezoid((insertion - f_base) / gap, fractions))
    return {
        "logit_full": f_full,
        "logit_base": f_base,
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
    }


def save_run_faithfulness(
    out_dir: Path,
    rows: list[dict],
    columns: list[str],
    fractions: np.ndarray,
    deletion: dict[str, list[np.ndarray]],
    insertion: dict[str, list[np.ndarray]],
) -> None:
    """Per-run outputs: ``faithfulness.csv`` + raw curves in ``faithfulness_curves.npz``.

    ``deletion``/``insertion`` map head name -> per-image ``(S,)`` logit
    curves, in the same image order as the run's heatmap arrays.
    """
    npz_path = out_dir / "faithfulness_curves.npz"
    np.savez(
        npz_path,
        allow_pickle=False,
        fractions=fractions,
        **{f"deletion_{name}": np.stack(c) for name, c in deletion.items()},
        **{f"insertion_{name}": np.stack(c) for name, c in insertion.items()},
    )
    logger.info(f"Saved faithfulness curves to {npz_path}")
    save_table(
        pd.DataFrame(rows, columns=columns),
        out_dir / "faithfulness.csv",
        "faithfulness metrics",
    )


def summarize_faithfulness(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Mean/std of both AUCs per group, with flattened column names."""
    summary = (
        df.groupby(group_cols)[["deletion_auc", "insertion_auc"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(c).rstrip("_") for c in summary.columns]
    return summary


def plot_faithfulness_curves(npz_path: Path, out_dir: Path | None = None) -> None:
    """Plot every head's raw deletion/insertion logit curves from a saved
    ``faithfulness_curves.npz``, one figure per ordering.

    Curves are plotted un-normalized (raw logits, not the [0, 1]-rescaled
    curve the AUC is computed on) so a head whose full-vs-baseline logit gap
    is tiny but whose curve is just noisy (e.g. the ``rand``/``fwd_random``
    negative controls) shows up as visibly flat/noisy here, instead of
    hiding behind the misleadingly huge normalized AUC that gap produces
    (see :func:`faithfulness_metrics`).

    Heads and orderings are discovered from the ``deletion_<head>__<order>``
    / ``insertion_<head>__<order>`` key naming :func:`save_run_faithfulness`
    writes, so this works standalone on any saved ``faithfulness_curves.npz``
    without needing the head list passed back in.
    """
    out_dir = out_dir or npz_path.parent
    data = np.load(npz_path)
    fractions = data["fractions"]

    heads_by_order: dict[str, list[str]] = {}
    for key in data.files:
        if not key.startswith("deletion_"):
            continue
        name, _, order = key[len("deletion_") :].rpartition("__")
        heads_by_order.setdefault(order, []).append(name)

    for order, names in heads_by_order.items():
        names = sorted(names)
        fig, axes = plt.subplots(1, len(names), figsize=(2.2 * len(names), 2.6))
        axes = np.atleast_1d(axes)
        for ax, name in zip(axes, names, strict=False):
            for row in data[f"deletion_{name}__{order}"]:
                ax.plot(fractions, row, color="#d62728", alpha=0.5, linewidth=1)
            for row in data[f"insertion_{name}__{order}"]:
                ax.plot(fractions, row, color="#1f77b4", alpha=0.5, linewidth=1)
            ax.set_title(name, fontsize=9)
            ax.set_xlabel("fraction", fontsize=7)
            ax.tick_params(labelsize=7)
        axes[0].set_ylabel("logit", fontsize=8)

        handles = [
            Line2D([], [], color="#d62728", label="deletion"),
            Line2D([], [], color="#1f77b4", label="insertion"),
        ]
        fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=8)
        fig.suptitle(f"order={order}", fontsize=10, y=1.08)

        save_path = out_dir / f"faithfulness_curves_{order}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved {save_path}")
