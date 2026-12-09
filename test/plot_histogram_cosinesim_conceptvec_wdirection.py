r"""Histogram of cos(concept vector, w_<truck class>) for the a1 <-> tv pairs.

For resnet18, resnet34 and resnet50 with training recipe a1 and tv
(``resnet{18,34,50}`` = a1 -> tv and ``resnet{18,34,50}_robustness`` = tv -> a1)
and these layer-4 concept vectors

    v_T, vmean_T, v_fwd_<map>, vmean_fwd_<map>   for <map> in ortho,ls,cond1,cond5,cond10,cond30,random

the cosine similarity against five rows of the TARGET model's classifier
``fc.weight`` (1000 x C) is computed:

    cos(v, W[garbage truck]), cos(v, W[tow truck]), cos(v, W[fire engine]),
    cos(v, W[pickup]),        cos(v, W[moving van])

The source-native vectors v_S and vmean_S get the same five cosines against the
SOURCE model's own ``fc.weight``, as a reference for how the concept is aligned
before any transfer.

The source figure gets a third column per architecture holding the cosine
between the a1 and the tv concept vector themselves -- cos(v_S, v_T) for the
logistic probes and cos(vmean_S, vmean_T) for the diff-of-means vectors, one
bar each (the a1->tv and tv->a1 configs measure the same number, so they are
averaged into that one bar).

``run_fc_cosine_garbage_truck`` only records the garbage-truck cosine plus
ranks; the per-truck cosines are recomputed here from the same checkpoints, so
this script needs the layer-4 probes/maps and the pretrained timm weights (it
runs on the cluster, see ``apptainer/resnet/histogram_cosinesim_trucks.slurm``).

Written into one output folder (default
``ckpts/resnet/fc_cosine/truck_direction_histograms``):

    cos_trucks_<vision_model>.png   grouped bars, one group per concept vector,
                                    five bars (one truck class each) per group
    cos_trucks_all_pairs.png        the same panels for every pair in one figure
    cos_trucks_source.png           v_S / vmean_S against the SOURCE model's fc,
                                    one panel per pair
    cos_trucks_long.csv             the plotted numbers, one row per
                                    (pair, concept vector, truck class); the
                                    ``fc_space`` column says whether the row was
                                    measured against the target or the source fc
    cos_a1_tv_concept_vectors.csv   the third column's numbers, one row per
                                    (pair, vector kind)

Run from the repo root::

    python -m test.plot_histogram_cosinesim_conceptvec_wdirection
    python -m test.plot_histogram_cosinesim_conceptvec_wdirection \
        --vision-model resnet18 --maps ortho,ls
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    TRUCK_CLASSES_WNID,
    load_vision_model_config,
)
from mthesis.run.config import (
    PROBE_POOLS,
    check_files_exist,
    extra_map_files,
    load_extra_map_specs,
    model_files,
)
from mthesis.run.resnet.run_fc_cosine_garbage_truck import (
    BASE_MAPS,
    CUT_LAYER,
    DEFAULT_CLEAN_NEG_FRAC,
    DEFAULT_MAPS,
    load_fc_weight,
)
from mthesis.run.resnet.run_negative_steering import resolve_output_dir, resolve_params
from mthesis.transfer.concept_vectors import build_concept_vectors
from mthesis.utils.paths import get_git_root
from mthesis.utils.save import save_table

# a1 <-> tv only: the base configs are a1 -> tv, the _robustness ones tv -> a1.
DEFAULT_VISION_MODELS = [
    "resnet18",
    "resnet18_robustness",
    "resnet34",
    "resnet34_robustness",
    "resnet50",
    "resnet50_robustness",
]
# Pretty names for the five fc rows, in the TRUCK_CLASSES_WNID order.
TRUCK_LABELS = {
    "garbage_truck": "garbage truck",
    "tow_truck": "tow truck",
    "fire_engine": "fire engine",
    "pickup": "pickup",
    "moving_van": "moving van",
}
TRUCK_COLORS = ["#c0392b", "#e08214", "#7f8c8d", "#2c7fb8", "#5e3c99"]

SOURCE_KEYS = ["v_S", "vmean_S"]  # compared against the SOURCE model's fc

# Third column of the source figure: the source-native vector against the
# target-native one of the SAME kind, i.e. a1's concept vector vs tv's.
CROSS_PAIRS = {"probe": ("v_S", "v_T"), "diff_of_means": ("vmean_S", "vmean_T")}
CROSS_LABELS = {
    "probe": "logistic probe\n" + r"cos($v^{a1}$, $v^{tv}$)",
    "diff_of_means": "diff-of-means\n" + r"cos($\bar{v}^{a1}$, $\bar{v}^{tv}$)",
}
CROSS_COLORS = ["#1b7837", "#762a83"]

OUT_DIR = (
    get_git_root() / "ckpts" / "resnet" / "fc_cosine" / "truck_direction_histograms"
)
LONG_CSV = "cos_trucks_long.csv"
CROSS_CSV = "cos_a1_tv_concept_vectors.csv"
ALL_PAIRS_PNG = "cos_trucks_all_pairs.png"
SOURCE_PNG = "cos_trucks_source.png"


def short_ckpt(name: str) -> str:
    """'resnet18.a1_in1k' -> 'a1'."""
    return name.split(".", 1)[1].split("_", 1)[0]


def model_label(name: str) -> str:
    """'resnet18.a1_in1k' -> 'resnet18: a1' -- the model the vectors come from."""
    return f"{name.split('.', 1)[0]}: {short_ckpt(name)}"


def architecture(vision_model: str) -> str:
    """'resnet18_robustness' -> 'resnet18' -- the two configs sharing a row."""
    return vision_model.removesuffix("_robustness")


def ordered_keys(concept_vectors: dict, maps: list[str]) -> list[str]:
    """v_T, vmean_T, then the forward-transferred probe/diff-of-means per map."""
    keys = ["v_T", "vmean_T"]
    for name in maps:
        keys += [f"v_fwd_{name}", f"vmean_fwd_{name}"]
    return [k for k in keys if k in concept_vectors]


# ---------------------------------------------------------------------------
# Cosines
# ---------------------------------------------------------------------------
def truck_cosine_rows(
    concept_vectors: dict, keys: list[str], fc_weight: np.ndarray
) -> pd.DataFrame:
    """Long table: one row per (concept vector, truck class) with its cosine.

    Both the fc rows and the concept vectors are unit-normalised first, so the
    cosine only compares directions (the same convention as
    ``run_fc_cosine_garbage_truck.fc_cosine_rows``).
    """
    W = np.asarray(fc_weight, dtype=np.float64)  # (1000, C)
    W_unit = W / np.linalg.norm(W, axis=1, keepdims=True)

    rows = []
    for key in keys:
        v = np.asarray(concept_vectors[key][0], dtype=np.float64).reshape(-1)
        if v.shape[0] != W.shape[1]:
            raise ValueError(
                f"{key} has dim {v.shape[0]} but fc expects {W.shape[1]} -- "
                "were these probes fitted at a cut layer other than 4?"
            )
        v_unit = v / float(np.linalg.norm(v))
        for truck, (class_idx, wnid) in TRUCK_CLASSES_WNID.items():
            rows.append(
                {
                    "concept_vector": key,
                    "truck_class": truck,
                    "class_idx": class_idx,
                    "wnid": wnid,
                    "cos_sim": float(W_unit[class_idx] @ v_unit),
                }
            )
    return pd.DataFrame(rows)


def cross_model_cosine_rows(concept_vectors: dict) -> pd.DataFrame:
    """cos(source-native vector, target-native vector) per vector kind.

    The two vectors live in the layer-4 spaces of two different models, so this
    is not an inner product within one representation -- it only says how much
    the a1 and the tv concept direction agree coordinate-for-coordinate, which
    is the quantity the third column of the source figure reports.
    """
    rows = []
    for kind, (src_key, tgt_key) in CROSS_PAIRS.items():
        if src_key not in concept_vectors or tgt_key not in concept_vectors:
            continue
        u = np.asarray(concept_vectors[src_key][0], dtype=np.float64).reshape(-1)
        w = np.asarray(concept_vectors[tgt_key][0], dtype=np.float64).reshape(-1)
        if u.shape != w.shape:
            raise ValueError(
                f"{src_key} has dim {u.shape[0]} but {tgt_key} has {w.shape[0]} -- "
                "the two models must share the layer-4 width."
            )
        cos = float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w)))
        rows.append(
            {
                "vector_kind": kind,
                "src_key": src_key,
                "tgt_key": tgt_key,
                "cos_sim": cos,
            }
        )
    return pd.DataFrame(rows)


def run_vision_model(vision_model: str, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-truck cosines for one ``params/resnet/vision_model/<name>.yaml`` pair.

    Returns the per-truck cosines and the a1-vs-tv concept-vector cosines, both
    empty (after printing why) when the pair's layer-4 probes or ls/ortho maps
    are missing; a missing cond/random map only drops that map's vectors.
    """
    cfg = load_vision_model_config(vision_model)
    src_model_name = cfg["source"]["model_name"]
    tgt_model_name = cfg["target"]["model_name"]
    print(f"\n=== {vision_model}: {src_model_name} -> {tgt_model_name} ===")

    output_dir = resolve_output_dir(src_model_name, tgt_model_name, args)
    model_paths = model_files(output_dir)
    try:
        check_files_exist(model_paths, produced_by="run_train_cavs_affinemaps_resnet")
    except FileNotFoundError as err:
        print(f"[{vision_model}] SKIPPED -- {err}")
        return pd.DataFrame(), pd.DataFrame()

    params_path = resolve_params(vision_model, args)
    specs = load_extra_map_specs(params_path)
    all_map_paths = extra_map_files(output_dir, specs)
    extra_map_paths, maps = {}, []
    for name in args.maps:
        if name in BASE_MAPS:
            maps.append(name)
        elif name not in specs:
            print(f"[{vision_model}] map {name!r} not in {params_path}; dropped")
        elif not all_map_paths[f"A_{name}"].exists():
            print(
                f"[{vision_model}] map {name!r} missing: {all_map_paths[f'A_{name}']}; dropped"
            )
        else:
            extra_map_paths[name] = all_map_paths[f"A_{name}"]
            maps.append(name)

    concept_vectors = build_concept_vectors(
        src_clf_path=model_paths["source_clf"],
        tgt_clf_path=model_paths["target_clf"],
        A_ortho_path=model_paths["A_ortho"],
        A_ls_path=model_paths["A_ls"],
        device=torch.device("cpu"),
        src_vmean_path=model_paths["source_vmean"],
        tgt_vmean_path=model_paths["target_vmean"],
        extra_map_paths=extra_map_paths,
    )

    # Transferred / target-native vectors against the TARGET fc, and the
    # source-native ones against the SOURCE model's own fc.
    df = truck_cosine_rows(
        concept_vectors,
        ordered_keys(concept_vectors, maps),
        load_fc_weight(tgt_model_name),
    )
    df["fc_space"], df["fc_model"] = "target", tgt_model_name
    src_df = truck_cosine_rows(
        concept_vectors, SOURCE_KEYS, load_fc_weight(src_model_name)
    )
    src_df["fc_space"], src_df["fc_model"] = "source", src_model_name

    df = pd.concat([df, src_df], ignore_index=True)
    df.insert(0, "cut_layer", CUT_LAYER)
    df.insert(0, "target_model", tgt_model_name)
    df.insert(0, "source_model", src_model_name)
    df.insert(0, "vision_model", vision_model)
    df.insert(
        0,
        "pair_label",
        f"{vision_model}: {short_ckpt(src_model_name)}→{short_ckpt(tgt_model_name)}",
    )
    # Source-native panels live entirely in the source model, so they are titled
    # with that model and its training recipe instead of the a1→tv arrow.
    df.insert(
        1,
        "panel_label",
        np.where(df.fc_space == "source", model_label(src_model_name), df.pair_label),
    )
    print(
        df.pivot(index="concept_vector", columns="truck_class", values="cos_sim")
        .reindex(index=ordered_keys(concept_vectors, maps) + SOURCE_KEYS)
        .round(3)
        .to_string()
    )

    cross = cross_model_cosine_rows(concept_vectors)
    cross.insert(0, "arch_label", architecture(vision_model))
    cross.insert(
        0,
        "config_label",
        f"{short_ckpt(src_model_name)}\N{RIGHTWARDS ARROW}{short_ckpt(tgt_model_name)}",
    )
    cross.insert(0, "target_model", tgt_model_name)
    cross.insert(0, "source_model", src_model_name)
    cross.insert(0, "vision_model", vision_model)
    print(
        "a1 vs tv concept vectors: "
        + ", ".join(f"{r.vector_kind}={r.cos_sim:+.3f}" for r in cross.itertuples())  # type: ignore
    )
    return df, cross


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def draw_panel(ax, pair_df: pd.DataFrame, lim: float, legend: bool = True) -> None:
    """Grouped bars: one group per concept vector, one bar per truck class."""
    trucks = list(TRUCK_CLASSES_WNID)
    keys = list(dict.fromkeys(pair_df.concept_vector))  # keeps the row order
    cos = pair_df.pivot(index="concept_vector", columns="truck_class", values="cos_sim")
    cos = cos.reindex(index=keys, columns=trucks)

    x = np.arange(len(keys))
    width = 0.8 / len(trucks)
    for i, truck in enumerate(trucks):
        ax.bar(
            x + (i - (len(trucks) - 1) / 2) * width,
            cos[truck].values,
            width,
            label=TRUCK_LABELS[truck],
            color=TRUCK_COLORS[i],
        )

    ax.axhline(0, color="black", linewidth=0.8)
    for edge in x[:-1] + 0.5:
        ax.axvline(edge, color="0.85", linewidth=0.6, zorder=0)
    ax.set_xticks(x, keys, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(-lim, lim)
    ax.set_ylabel(r"cos($v$, $w_{\mathrm{class}}$)", fontsize=9)
    ax.set_title(pair_df.panel_label.iloc[0], fontsize=10)
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend:
        ax.legend(fontsize=8, ncol=len(trucks), loc="best", framealpha=0.9)


def plot_per_pair(df: pd.DataFrame, out_dir: Path, lim: float) -> None:
    for vision_model, pair_df in df.groupby("vision_model", sort=False):
        n_keys = pair_df.concept_vector.nunique()
        fig, ax = plt.subplots(figsize=(0.95 * n_keys + 2.5, 4.2), layout="constrained")
        draw_panel(ax, pair_df, lim)
        fig.suptitle(
            "Concept-vector alignment with the truck classifier directions "
            f"(layer {CUT_LAYER}, target fc)",
            fontsize=10,
        )
        out = out_dir / f"cos_trucks_{vision_model}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"wrote {out}")


def draw_cross_panel(ax, arch_df: pd.DataFrame, lim: float) -> None:
    """One bar per vector kind: the probe cosine and the diff-of-means one.

    The architecture's two configs measure the same pair of models, only with
    probes fitted in separate runs, so their cosines agree and are averaged
    into a single bar per kind.
    """
    kinds = [k for k in CROSS_PAIRS if k in set(arch_df.vector_kind)]
    cos = arch_df.groupby("vector_kind").cos_sim.mean().reindex(kinds)

    x = np.arange(len(kinds))
    bars = ax.bar(
        x,
        cos.values,
        0.5,
        color=[CROSS_COLORS[i % len(CROSS_COLORS)] for i in range(len(kinds))],
    )
    ax.bar_label(bars, fmt="%+.2f", fontsize=8, padding=2)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, [CROSS_LABELS[k] for k in kinds], fontsize=8)
    ax.set_xlim(-0.6, len(kinds) - 0.4)
    ax.set_ylim(-lim, lim)
    ax.set_ylabel(r"cos($v^{a1}$, $v^{tv}$)", fontsize=9)
    ax.set_title(f"{arch_df.arch_label.iloc[0]}: a1 vs tv", fontsize=10)
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_source_grid(
    source_df: pd.DataFrame, cross_df: pd.DataFrame, out: Path, lim: float
) -> None:
    """One row per architecture: the a1 panel, the tv panel, then a1-vs-tv.

    The first columns keep the shared truck-cosine y range; the third column has
    its own, since the two concept vectors sit in different models and their
    cosine is typically far smaller than the fc ones.
    """
    archs = list(dict.fromkeys(source_df.vision_model.map(architecture)))
    by_arch = {
        a: source_df[source_df.vision_model.map(architecture) == a] for a in archs
    }
    ncols = max(d.vision_model.nunique() for d in by_arch.values()) + 1
    cross_lim = (
        max(1.25 * cross_df.cos_sim.abs().max(), 1e-3) if not cross_df.empty else lim
    )

    fig, axes = plt.subplots(
        len(archs),
        ncols,
        figsize=(ncols * 3.9, 3.7 * len(archs)),
        squeeze=False,
        layout="constrained",
    )
    for row, arch in enumerate(archs):
        arch_df = by_arch[arch]
        pairs = list(dict.fromkeys(arch_df.vision_model))
        for col, vision_model in enumerate(pairs):
            draw_panel(
                axes[row, col],
                arch_df[arch_df.vision_model == vision_model],  # type: ignore
                lim,
                legend=False,
            )
        for col in range(len(pairs), ncols - 1):
            axes[row, col].set_visible(False)

        arch_cross = cross_df[cross_df.arch_label == arch]
        if arch_cross.empty:
            print(
                f"WARNING: no a1-vs-tv rows for {arch}; third column left empty "
                f"(arch labels present: {sorted(set(cross_df.arch_label))})"
            )
            ax = axes[row, -1]
            ax.text(
                0.5,
                0.5,
                f"no a1-vs-tv rows\nfor {arch}",
                ha="center",
                va="center",
                fontsize=10,
                color="0.4",
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{arch}: a1 vs tv", fontsize=10)
        else:
            draw_cross_panel(axes[row, -1], arch_cross, cross_lim)  # type: ignore

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9)
    fig.suptitle(
        "cos(source-native vector, truck fc rows) in Source Model"
        f" (layer {CUT_LAYER}, SOURCE model's own fc)\n"
        "rightmost column: the a1 and the tv concept vector against each other",
        fontsize=11,
    )
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def plot_grid(df: pd.DataFrame, out: Path, lim: float, suptitle: str) -> None:
    """One panel per pair in a single figure."""
    pairs = list(dict.fromkeys(df.vision_model))
    ncols = 2 if len(pairs) > 1 else 1
    nrows = -(-len(pairs) // ncols)
    n_keys = df.concept_vector.nunique()
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * (0.9 * n_keys + 2.2), 3.6 * nrows),
        squeeze=False,
        layout="constrained",
    )
    for ax, vision_model in zip(axes.ravel(), pairs, strict=False):
        draw_panel(ax, df[df.vision_model == vision_model], lim, legend=False)  # type: ignore
    for ax in axes.ravel()[len(pairs) :]:
        ax.set_visible(False)

    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9)
    fig.suptitle(suptitle, fontsize=11)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__.strip().splitlines()[0],  # type: ignore[union-attr]
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--vision-model",
        type=_csv_list,
        default=DEFAULT_VISION_MODELS,
        help="Comma-separated params/resnet/vision_model/<name>.yaml names "
        f"(default: {','.join(DEFAULT_VISION_MODELS)}).",
    )
    parser.add_argument(
        "--maps",
        type=_csv_list,
        default=DEFAULT_MAPS,
        help=f"Comma-separated map names (default: {','.join(DEFAULT_MAPS)}).",
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=None,
        help="extra_maps config JSON (default: params/resnet/vary_data_fix_models.json).",
    )
    parser.add_argument(
        "--normalize-a",
        action="store_true",
        help="Read the '..._normalized' ckpts subtree.",
    )
    parser.add_argument(
        "--probe-pool",
        choices=PROBE_POOLS,
        default="coverage",
        help="Probe training pool -- selects the ckpts subtree read here.",
    )
    parser.add_argument(
        "--clean-neg-frac",
        type=float,
        default=DEFAULT_CLEAN_NEG_FRAC,
        help="Clean-negative share of the probe pool "
        f"(default {DEFAULT_CLEAN_NEG_FRAC:g} = the '_cleanneg1' layer-4 runs).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help=f"Folder for the CSV and every PNG (default {OUT_DIR}).",
    )
    args = parser.parse_args()
    # resolve_output_dir / resolve_params read the cut layer off args.
    args.cut_layer = CUT_LAYER
    assert CUT_LAYER_BY_IDX[CUT_LAYER] == "layer4"

    frames, cross_frames, skipped = [], [], []
    for vision_model in args.vision_model:
        df, cross = run_vision_model(vision_model, args)
        if df.empty:
            skipped.append(vision_model)
        else:
            frames.append(df)
            cross_frames.append(cross)
    if not frames:
        raise SystemExit("No vision model produced rows; nothing plotted.")

    combined = pd.concat(frames, ignore_index=True)
    cross_combined = pd.concat(cross_frames, ignore_index=True)
    if cross_combined.empty:
        print(
            "WARNING: no a1-vs-tv concept-vector cosines were computed; the "
            "third column of the source figure will be empty."
        )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_table(combined, out_dir / LONG_CSV, msg="truck-direction cosines")
    save_table(
        cross_combined, out_dir / CROSS_CSV, msg="a1-vs-tv concept-vector cosines"
    )

    lim = 1.05 * combined.cos_sim.abs().max()  # shared y range across all panels
    target_df = combined[combined.fc_space == "target"]
    source_df = combined[combined.fc_space == "source"]
    plot_per_pair(target_df, out_dir, lim)  # type: ignore
    plot_grid(
        target_df,  # type: ignore
        out_dir / ALL_PAIRS_PNG,
        lim,
        "cos(concept vector, truck fc rows) in Target Model"
        f"(layer {CUT_LAYER}, target fc)",
    )
    plot_source_grid(source_df, cross_combined, out_dir / SOURCE_PNG, lim)  # type:ignore
    if skipped:
        print(f"\nSkipped (missing layer-4 checkpoints): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
