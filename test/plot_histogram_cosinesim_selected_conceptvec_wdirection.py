r"""Truck-direction cosine histograms for a reduced set of concept vectors.

Same figures and CSVs as ``plot_histogram_cosinesim_conceptvec_wdirection.py``
(target-fc panels per pair, the all-pairs grid and the source-fc grid with the
a1-vs-tv column), but the target-fc panels only show

    v_T, vmean_T, v_fwd_ortho, v_fwd_ls, v_fwd_cond1, v_fwd_specfloor_f0p1_lam10

i.e. the target-native vectors plus the forward-transferred logistic probe under
four maps (no transferred diff-of-means vectors). The source figure is
unchanged (v_S / vmean_S against the source fc).

On top of that, the cosine between the two source-native concept vectors,
cos(v_S, vmean_S) -- logistic probe vs diff-of-means within the source model's
layer-4 space -- is computed for every vision model and written as

    cos_probe_vs_vmean_source.png   one panel per vision model (rows =
                                    architecture, columns = a1->tv / tv->a1),
                                    one bar each
    cos_probe_vs_vmean_source.csv   the plotted numbers, one row per model

Written into ``ckpts/resnet/fc_cosine/truck_direction_histograms_selected`` by
default so the full-set outputs are not overwritten.

Run from the repo root::

    python -m test.plot_histogram_cosinesim_selected_conceptvec_wdirection
    python -m test.plot_histogram_cosinesim_selected_conceptvec_wdirection \
        --vision-model resnet18
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import test.plot_histogram_cosinesim_conceptvec_wdirection as base
from mthesis.models.vision_models.resnet import load_vision_model_config
from mthesis.utils.save import save_table

SELECTED_MAPS = ["ortho", "ls", "cond1", "specfloor_f0p1_lam10"]
TARGET_NATIVE_KEYS = ["v_T", "vmean_T"]

OUT_DIR = base.OUT_DIR.with_name("truck_direction_histograms_selected")
SELF_PNG = "cos_probe_vs_vmean_source.png"
SELF_CSV = "cos_probe_vs_vmean_source.csv"
SELF_COLOR = "#1b7837"

# cos(v_S, vmean_S) rows, one per vision model, filled while base.main() runs.
_self_rows: list[dict] = []
_last_vectors: dict = {}


def ordered_keys(concept_vectors: dict, maps: list[str]) -> list[str]:
    """v_T, vmean_T, then only the forward-transferred probe per map."""
    keys = TARGET_NATIVE_KEYS + [f"v_fwd_{name}" for name in maps]
    return [k for k in keys if k in concept_vectors]


# ---------------------------------------------------------------------------
# cos(v_S, vmean_S)
# ---------------------------------------------------------------------------
def probe_vs_vmean_cosine(concept_vectors: dict) -> float:
    """Cosine between the source logistic probe and the source diff-of-means."""
    u = np.asarray(concept_vectors["v_S"][0], dtype=np.float64).reshape(-1)
    w = np.asarray(concept_vectors["vmean_S"][0], dtype=np.float64).reshape(-1)
    return float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)))


_build_concept_vectors = base.build_concept_vectors
_run_vision_model = base.run_vision_model
_plot_source_grid = base.plot_source_grid


def build_concept_vectors(*args, **kwargs):
    """Keeps the pair's vectors so run_vision_model can read v_S / vmean_S."""
    vectors = _build_concept_vectors(*args, **kwargs)
    _last_vectors.clear()
    _last_vectors.update(vectors)
    return vectors


def run_vision_model(vision_model: str, args):
    _last_vectors.clear()
    df, cross = _run_vision_model(vision_model, args)
    if df.empty or not {"v_S", "vmean_S"} <= set(_last_vectors):
        return df, cross

    cfg = load_vision_model_config(vision_model)
    src_model_name = cfg["source"]["model_name"]
    cos = probe_vs_vmean_cosine(_last_vectors)
    _self_rows.append(
        {
            "vision_model": vision_model,
            "arch_label": base.architecture(vision_model),
            "source_model": src_model_name,
            "target_model": cfg["target"]["model_name"],
            "panel_label": base.model_label(src_model_name),
            "cut_layer": base.CUT_LAYER,
            "cos_sim": cos,
        }
    )
    print(f"cos(v_S, vmean_S) = {cos:+.3f}")
    return df, cross


def plot_probe_vs_vmean_grid(self_df: pd.DataFrame, out: Path) -> None:
    """One row per architecture, one panel (a single bar) per vision model."""
    archs = list(dict.fromkeys(self_df.arch_label))
    by_arch = {a: self_df[self_df.arch_label == a] for a in archs}
    ncols = max(len(d) for d in by_arch.values())
    lim = max(1.25 * self_df.cos_sim.abs().max(), 0.1)

    fig, axes = plt.subplots(
        len(archs),
        ncols,
        figsize=(ncols * 2.8, 2.9 * len(archs)),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    for row, arch in enumerate(archs):
        arch_df = by_arch[arch]
        for col, r in enumerate(arch_df.itertuples()):
            ax = axes[row, col]
            bars = ax.bar([0], [r.cos_sim], 0.5, color=SELF_COLOR)
            ax.bar_label(bars, fmt="%+.3f", fontsize=9, padding=2)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks([0], [r"cos($v_S$, $\bar{v}_S$)"], fontsize=9)
            ax.set_xlim(-0.6, 0.6)
            ax.set_ylim(-lim, lim)
            ax.set_title(r.panel_label, fontsize=10)
            ax.tick_params(labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if col == 0:
                ax.set_ylabel("cosine similarity", fontsize=9)
        for col in range(len(arch_df), ncols):
            axes[row, col].set_visible(False)

    fig.suptitle(
        "Logistic probe vs diff-of-means in the source model\n"
        rf"cos($v_S$, $\bar{{v}}_S$) (layer {base.CUT_LAYER})",
        fontsize=11,
    )
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def plot_source_grid(source_df, cross_df, out: Path, lim: float) -> None:
    """The base source figure, then the cos(v_S, vmean_S) grid next to it."""
    _plot_source_grid(source_df, cross_df, out, lim)
    if not _self_rows:
        print("WARNING: no cos(v_S, vmean_S) values computed; grid not plotted.")
        return
    self_df = pd.DataFrame(_self_rows)
    save_table(self_df, out.parent / SELF_CSV, msg="cos(v_S, vmean_S)")
    plot_probe_vs_vmean_grid(self_df, out.parent / SELF_PNG)


def main():
    # The base script looks these up as module globals at call time, so
    # swapping them narrows the vector set, default maps and output folder
    # and hooks in the cos(v_S, vmean_S) grid while every other plot and CSV
    # is produced by the same code.
    base.ordered_keys = ordered_keys
    base.DEFAULT_MAPS = SELECTED_MAPS
    base.OUT_DIR = OUT_DIR
    base.build_concept_vectors = build_concept_vectors
    base.run_vision_model = run_vision_model
    base.plot_source_grid = plot_source_grid
    base.__doc__ = __doc__
    base.main()


if __name__ == "__main__":
    main()
