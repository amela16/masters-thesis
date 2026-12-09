"""Summary bar chart + heatmap for the ResNet target-model steering sweeps.

Both existing steering scripts (``plot_resnet_model_steering.py`` and
``plot_target_model_steering.py``) draw the full alpha sweep -- good for
seeing the narrow signal band and the off-manifold decay, cluttered for
comparing many directions across the ResNet pairs. This script
collapses every sweep to two scalars,

  - peak fraction predicted garbage truck   (max over 0 < alpha <= PEAK_ALPHA_MAX)
  - min mean garbage-truck rank             (min over the same window)

per steer class, then aggregates (mean +- std) over the watermark-
confusable steer classes, and writes two figures:

``steering_summary_bars.png``
    One row per ResNet pair, two columns (fraction | rank). Bars grouped
    into: real target probes (``v_T`` / ``vmean_T`` / ``v_T_random``),
    transferred ``vmean_fwd_<map>`` for the structured maps, the
    ``vmean_fwd`` control maps (random-A, identity), and -- when
    ``INCLUDE_VFWD`` -- the transferred raw probe ``v_fwd_<map>`` (hatched).
    Dotted line = unsteered baseline; grey band = random-direction floor
    (``v_T_random`` +-1 std).

``steering_summary_heatmap_frac.png`` / ``steering_summary_heatmap_rank.png``
    One standalone figure per metric. Rows = concept directions
    (references + the fwd/geo transferred families in
    ``HEATMAP_FAMILIES``), columns = the ResNet experiments in
    ``RESNET_CONFIGS``. ``_frac`` = peak fraction minus the unsteered
    baseline, ``_rank`` = mean rank minus the unsteered baseline. Both
    diverge about 0, red = stronger steering (more garbage-truck
    predictions / lower rank).

Consumes ``ckpts/resnet/<pair>/model_steering_<steer_class>.npz`` written
by ``mthesis/metrics/steering/model_steering_resnet.save_steering_npz`` (keys
``alphas``, ``curve__<key>``, ``rank__<key>``).

``--subset`` redraws both figures in the restricted label space -- garbage
truck against tow truck / fire engine / pickup / moving van only, instead of
against all 1000 ImageNet classes -- as ``*_truck_subset.png``. That view is
read from ``model_steering_truck_subset.csv`` (same directory, written by the
same metrics stage), whose rows are already the per-steer-class collapsed
scalars over the same alpha window, so only the mean/std over steer classes
is left to do. ``--from-csv`` reads that file for the 1000-class view too,
for pairs where only the CSVs were copied off the cluster.

Run from the repo root::

    python test/plot_steering_summary.py            # 1000-class, from npz
    python test/plot_steering_summary.py --subset   # 5-class, from CSV
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.layout_engine import ConstrainedLayoutEngine

# Collapse window: positive alpha only (the sign that promotes garbage
# truck) and below the far tail where activations go off-manifold. Scanning
# alpha < 0 too would let a direction's peak fraction and its min rank land
# at unrelated, opposite-sign alphas -- an artefact for the non-steering
# directions (v_T, v_T_random). Matches the alpha>0 convention of
# results_steering_final.tex / plot_resnet_model_steering.py.
PEAK_ALPHA_MIN = 0.0
PEAK_ALPHA_MAX = 50.0

# Draw the transferred raw-probe (v_fwd) group in the bar chart too.
INCLUDE_VFWD = True

# (config dir, human-readable label, filename slug)
RESNET_CONFIGS = [
    (
        "ckpts/resnet/resnet18.a1_in1k_resnet18.tv_in1k_3_3",
        "resnet 18 tv",
        "resnet18_tv",
    ),
    (
        "ckpts/resnet/resnet18.tv_in1k_resnet18.a1_in1k_3_3",
        "resnet 18 a1",
        "resnet18_a1",
    ),
    (
        "ckpts/resnet/resnet34.a1_in1k_resnet34.tv_in1k_3_3",
        "resnet 34 tv",
        "resnet34_tv",
    ),
    (
        "ckpts/resnet/resnet34.tv_in1k_resnet34.a1_in1k_3_3",
        "resnet 34 a1",
        "resnet34_a1",
    ),
    (
        "ckpts/resnet/resnet50.a1_in1k_resnet50.tv_in1k_3_3",
        "resnet 50 tv",
        "resnet50_tv",
    ),
    (
        "ckpts/resnet/resnet50.tv_in1k_resnet50.a1_in1k_3_3",
        "resnet 50 a1",
        "resnet50_a1",
    ),
]

# Real target-model probes, drawn first in every bar panel.
REFERENCES = ["v_T", "vmean_T", "v_T_random"]
REF_LABELS = {"v_T": "v_T", "vmean_T": "vmean_T", "v_T_random": "random"}
REF_COLORS = {"v_T": "#111111", "vmean_T": "#8A8F98", "v_T_random": "#C0C0C0"}

STRUCTURED_MAPS = ["ortho", "ls", "cond", "fullrank", "specfloor"]
CONTROL_MAPS = ["random", "identity"]
CONTROL_LABELS = {"random": "rand-A", "identity": "identity"}

# Categorical palette shared with test/plot_target_model_steering.py.
MAP_COLORS = {
    "ortho": "#1f77b4",
    "ls": "#ff7f0e",
    "cond": "#2ca02c",
    "fullrank": "#9467bd",
    "specfloor": "#9467bd",  # same A-rank slot as fullrank, never both present
    "random": "#d62728",
    "identity": "#8c564b",
}

# Heatmap row blocks: (concept-family prefix, [maps]). Reference rows are
# prepended. Trim this list to shrink the figure.
HEATMAP_FAMILIES = [
    ("vmean_fwd", STRUCTURED_MAPS + CONTROL_MAPS),
    ("vmean_geo", STRUCTURED_MAPS),
    ("v_fwd", STRUCTURED_MAPS),
    ("v_geo", STRUCTURED_MAPS),
]

METRICS = [
    ("frac", "peak fraction predicted garbage truck"),
    ("rank", "min mean garbage-truck rank  (lower = better)"),
]

# (title, cmap, value format) per heatmap column.
HEATMAP_GRID_SPECS = [
    ("peak fraction garbage truck  -  baseline", "RdBu_r", "%+.2f"),
    ("mean garbage-truck rank  -  baseline", "RdBu", "%+.0f"),
]

# --- restricted label space -----------------------------------------------
# The same two scalars asked inside TRUCK_CLASSES_WNID only: "does the
# target model rank garbage truck above tow truck / fire engine / pickup /
# moving van", instead of above all 1000 ImageNet classes. Written per
# (steer class, direction) by mthesis.metrics.steering.model_steering_resnet.
# subset_summary_table -- already collapsed over the same alpha window this
# script uses, so load_pair_summary_csv only has to aggregate over classes.
SUBSET_CSV = "model_steering_truck_subset.csv"

METRICS_SUBSET = [
    ("frac", "peak fraction garbage truck beats the 4 neighbours"),
    ("rank", "min mean garbage-truck rank among the 5  (lower = better)"),
]

# Rank spans 1..5 here, so the rank grid needs decimals where the
# 1000-class one printed whole ranks.
HEATMAP_GRID_SPECS_SUBSET = [
    (
        "peak fraction garbage truck beats the 4 neighbours  -  baseline",
        "RdBu_r",
        "%+.2f",
    ),
    ("mean garbage-truck rank among the 5  -  baseline", "RdBu", "%+.2f"),
]


# -------------------------------------------------------------------------
# Loading / aggregation
# -------------------------------------------------------------------------


def _collapse_sweep(z, key, win):
    """(peak fraction, min mean rank) for ``key`` inside the alpha window."""
    ck, rk = f"curve__{key}", f"rank__{key}"
    if ck not in z.files or rk not in z.files:
        return None
    curve = np.asarray(z[ck], dtype=np.float64)[win]
    rank = np.asarray(z[rk], dtype=np.float64)[win]
    if curve.size == 0:
        return None
    return float(curve.max()), float(rank.min())


def load_pair_summary(cfg_dir):
    """Collapse every ``model_steering_*.npz`` under ``cfg_dir``.

    Returns ``{'directions': {key: {frac_mean, frac_std, rank_mean,
    rank_std, n}}, 'baseline_frac': float, 'baseline_rank': float}`` or
    ``None`` when no usable npz is present. Aggregation is mean/std over
    the steer classes (one npz each).
    """
    paths = sorted(glob.glob(os.path.join(cfg_dir, "model_steering_*.npz")))
    if not paths:
        return None

    per_class = {}  # key -> {"frac": [...], "rank": [...]}
    base_frac, base_rank = [], []

    for path in paths:
        z = np.load(path, allow_pickle=True)
        if "alphas" not in z:
            continue
        alphas = np.asarray(z["alphas"], dtype=np.float64)
        win = (alphas > PEAK_ALPHA_MIN) & (alphas <= PEAK_ALPHA_MAX)
        a0 = int(np.argmin(np.abs(alphas)))

        keys = [k[len("curve__") :] for k in z.files if k.startswith("curve__")]
        cls_base = []
        for key in keys:
            collapsed = _collapse_sweep(z, key, win)
            if collapsed is None:
                continue
            frac, rank = collapsed
            slot = per_class.setdefault(key, {"frac": [], "rank": []})
            slot["frac"].append(frac)
            slot["rank"].append(rank)
            # unsteered value = the sweep at alpha ~ 0 (same for every key
            # bar float noise); average across keys for a stable baseline.
            cls_base.append(
                (float(z[f"curve__{key}"][a0]), float(z[f"rank__{key}"][a0]))
            )
        if cls_base:
            bf, br = np.mean(cls_base, axis=0)
            base_frac.append(float(bf))
            base_rank.append(float(br))

    if not per_class:
        return None

    directions = {}
    for key, slot in per_class.items():
        f = np.asarray(slot["frac"])
        r = np.asarray(slot["rank"])
        directions[key] = {
            "frac_mean": float(f.mean()),
            "frac_std": float(f.std()),
            "rank_mean": float(r.mean()),
            "rank_std": float(r.std()),
            "n": int(f.size),
        }
    return {
        "directions": directions,
        "baseline_frac": float(np.mean(base_frac)) if base_frac else 0.0,
        "baseline_rank": float(np.mean(base_rank)) if base_rank else float("nan"),
    }


def load_pair_summary_csv(cfg_dir, subset=True):
    """Same summary dict as :func:`load_pair_summary`, from the subset CSV.

    ``subset=True`` reads the restricted-label-space columns (garbage truck
    against its four neighbours), ``subset=False`` the 1000-class ones that
    ride along in the same file. The CSV's rows *are* the per-steer-class
    collapsed scalars ``load_pair_summary`` computes from the npz -- same
    alpha window, same peak/min -- so this only has to take the mean/std
    over steer classes. Useful when only the CSVs were copied off the
    cluster, and required for the subset view, which the npz sweeps carry
    (``subset_curve__`` / ``subset_rank__``) but this script's npz path
    does not read.
    """
    path = os.path.join(cfg_dir, SUBSET_CSV)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    suffix = "subset" if subset else "full"
    peak_c, base_fc = f"peak_frac_{suffix}", f"base_frac_{suffix}"
    rank_c, base_rc = f"min_rank_{suffix}", f"base_rank_{suffix}"
    missing = [c for c in (peak_c, base_fc, rank_c, base_rc) if c not in df]
    if missing:
        raise KeyError(
            f"{path} is missing {missing}; re-run mthesis.run.resnet.run_metrics_resnet"
        )

    directions = {}
    for key, grp in df.groupby("direction"):
        f = grp[peak_c].to_numpy(dtype=np.float64)
        r = grp[rank_c].to_numpy(dtype=np.float64)
        directions[str(key)] = {
            # ddof=0, matching load_pair_summary's np.std.
            "frac_mean": float(f.mean()),
            "frac_std": float(f.std()),
            "rank_mean": float(r.mean()),
            "rank_std": float(r.std()),
            "n": int(f.size),
        }
    # The alpha ~ 0 value is the same for every direction of a steer class,
    # so collapse per class first and then average -- load_pair_summary's
    # "mean over keys, then over classes".
    per_class = df.groupby("steer_class")[[base_fc, base_rc]].mean()
    return {
        "directions": directions,
        "baseline_frac": float(per_class[base_fc].mean()),  # type: ignore
        "baseline_rank": float(per_class[base_rc].mean()),  # type: ignore
    }


def _print_pair_table(label, summary):
    d = summary["directions"]
    print(
        f"\n=== {label} ===  baseline frac={summary['baseline_frac']:.3f} "
        f"rank={summary['baseline_rank']:.1f}"
    )
    print(f"  {'direction':24s} {'peak frac':>16s} {'min rank':>16s}   n")
    for key in sorted(d):
        v = d[key]
        print(
            f"  {key:24s} {v['frac_mean']:.3f} +- {v['frac_std']:.3f}   "
            f"{v['rank_mean']:6.1f} +- {v['rank_std']:4.1f}   {v['n']}"
        )


# -------------------------------------------------------------------------
# Bar chart
# -------------------------------------------------------------------------


def _bar_spec(directions):
    """Ordered ``[(group_name, [(key, label, color, hatch), ...]), ...]``."""
    struct = [m for m in STRUCTURED_MAPS if f"vmean_fwd_{m}" in directions]
    groups = [
        (
            "target probes",
            [
                (k, REF_LABELS[k], REF_COLORS[k], None)
                for k in REFERENCES
                if k in directions
            ],
        ),
        ("vmean_fwd", [(f"vmean_fwd_{m}", m, MAP_COLORS[m], None) for m in struct]),
        (
            "vmean_fwd ctrl",
            [
                (f"vmean_fwd_{m}", CONTROL_LABELS[m], MAP_COLORS[m], None)
                for m in CONTROL_MAPS
                if f"vmean_fwd_{m}" in directions
            ],
        ),
    ]
    if INCLUDE_VFWD:
        groups.append(
            (
                "v_fwd",  # type:ignore
                [
                    (f"v_fwd_{m}", m, MAP_COLORS[m], "//")
                    for m in struct
                    if f"v_fwd_{m}" in directions
                ],
            )
        )
    return [(name, items) for name, items in groups if items]


def _draw_bar_panel(ax, directions, metric, baseline, rand_stats):
    spec = _bar_spec(directions)
    xs, heights, errs, colors, hatches, ticks, centers = [], [], [], [], [], [], []
    x = 0.0
    for gi, (gname, items) in enumerate(spec):
        start = x
        for key, label, color, hatch in items:
            d = directions[key]
            xs.append(x)
            heights.append(d[f"{metric}_mean"])
            errs.append(d[f"{metric}_std"])
            colors.append(color)
            hatches.append(hatch)
            ticks.append(label)
            x += 1.0
        centers.append((gname, (start + x - 1.0) / 2.0))
        if gi < len(spec) - 1:
            ax.axvline(x - 0.1, color="0.85", lw=1.0, zorder=0)
        x += 0.8

    bars = ax.bar(
        xs,
        heights,
        width=0.8,
        color=colors,
        yerr=errs,
        error_kw=dict(lw=1.0, ecolor="0.35"),
        zorder=3,
    )
    for b, h in zip(bars, hatches, strict=False):
        if h:
            b.set_hatch(h)
            b.set_edgecolor("white")

    ax.axhline(baseline, color="0.4", ls=":", lw=1.2, zorder=2, label="no steering")
    if rand_stats is not None:
        lo, hi = rand_stats
        ax.axhspan(
            lo, hi, color="0.6", alpha=0.15, zorder=1, label=r"random dir. $\pm1\sigma$"
        )

    ax.set_xticks(xs)
    ax.set_xticklabels(ticks, rotation=40, ha="right", fontsize=8)
    ax.margins(x=0.02)
    ax.grid(True, axis="y", color="0.92", lw=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    blended = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for gname, cx in centers:
        ax.text(
            cx,
            1.008,
            gname,
            transform=blended,
            ha="center",
            va="bottom",
            fontsize=7,
            style="italic",
            color="0.3",
        )


def plot_summary_bars(
    summaries,
    save_path="steering_summary_bars.png",
    metrics=METRICS,
    label_space="1000 ImageNet classes",
):
    rows = [(slug, label) for (_c, label, slug) in RESNET_CONFIGS if slug in summaries]
    n = len(rows)
    fig, axes = plt.subplots(
        n,
        len(metrics),
        figsize=(7.4 * len(metrics), 3.8 * n),
        squeeze=False,
        layout=ConstrainedLayoutEngine(h_pad=0.3611),
    )
    for r, (slug, label) in enumerate(rows):
        s = summaries[slug]
        dirs = s["directions"]
        rand = dirs.get("v_T_random")
        for c, (metric, mlabel) in enumerate(metrics):
            ax = axes[r, c]
            base = s["baseline_frac"] if metric == "frac" else s["baseline_rank"]
            rstat = None
            if rand is not None:
                m, sd = rand[f"{metric}_mean"], rand[f"{metric}_std"]
                rstat = (m - sd, m + sd)
            _draw_bar_panel(ax, dirs, metric, base, rstat)
            ax.set_ylabel(mlabel, fontsize=9)
            if c == 0:
                ax.set_title(label, fontsize=11, loc="left", fontweight="bold", pad=24)
            if metric == "frac":
                ax.set_ylim(0, None)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    dedup = dict(zip(labels, handles, strict=False))
    fig.legend(
        dedup.values(),
        dedup.keys(),
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.suptitle(
        f"ResNet steering summary: strength per concept direction ({label_space})\n"
        "(bars = mean over the watermark-confusable steer classes, error bars = +-1 std; "
        f"collapsed over 0 < alpha <= {PEAK_ALPHA_MAX:g})\n"
        "groups: target probes | vmean_fwd = transferred mean-diff | ctrl = random-A / identity map | v_fwd = transferred probe",
        fontsize=11,
        fontweight="bold",
        y=1.025,
    )
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"Saved {save_path}")
    return fig


# -------------------------------------------------------------------------
# Heatmap
# -------------------------------------------------------------------------


def _heatmap_map_groups(maps):
    """Collapse ``fullrank`` / ``specfloor`` onto one slot, keep the rest.

    Both maps land in the same A-rank slot and a given pair only ever
    carries one of them, so the heatmap shows a single ``specfloor`` row
    that reads from whichever key is present per column. Returns
    ``[(map_keys_tuple, label), ...]`` in the original order.
    """
    groups, seen_arank = [], False
    for m in maps:
        if m in ("fullrank", "specfloor"):
            if not seen_arank:
                groups.append((("fullrank", "specfloor"), "specfloor"))
                seen_arank = True
        else:
            groups.append(((m,), m))
    return groups


def _heatmap_rows(summaries):
    """Ordered ``[(row_keys, label, block_start), ...]`` over present rows.

    ``row_keys`` is a tuple of candidate direction keys; a cell's value is
    taken from the first key present in that pair's summary (see
    ``_heatmap_map_groups`` for the fullrank/specfloor merge onto the
    ``specfloor`` row).
    """
    rows = [((k,), k, i == 0) for i, k in enumerate(REFERENCES)]
    for prefix, maps in HEATMAP_FAMILIES:
        first = True
        for map_keys, label in _heatmap_map_groups(maps):
            keys = tuple(f"{prefix}_{m}" for m in map_keys)
            if any(k in summaries[s]["directions"] for s in summaries for k in keys):
                rows.append((keys, f"{prefix}_{label}", first))  # type: ignore
                first = False
    return rows


def _draw_heatmap_grid(ax, grid, rows, labels, cmap_name, fmt, title, fig):
    """One delta grid: rows = directions, columns = ResNet experiments."""
    n_row, n_col = grid.shape
    finite = grid[np.isfinite(grid)]
    vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
    vmax = max(vmax, 1e-6)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("0.9")

    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(n_col))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(n_row))
    ax.set_yticklabels([r[1] for r in rows], fontsize=8)
    ax.set_title(title, fontsize=10)

    for i in range(n_row):
        for j in range(n_col):
            if not np.isfinite(grid[i, j]):
                continue
            far = abs(norm(grid[i, j]) - 0.5) > 0.32
            ax.text(
                j,
                i,
                fmt % grid[i, j],
                ha="center",
                va="center",
                fontsize=7,
                color="white" if far else "0.15",
            )

    for i, (_k, _l, block_start) in enumerate(rows):
        if block_start and i > 0:
            ax.axhline(i - 0.5, color="0.15", lw=1.2)
    ax.set_xticks(np.arange(-0.5, n_col, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_row, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)


def plot_summary_heatmaps(
    summaries,
    save_prefix="steering_summary_heatmap",
    save_suffix="",
    grid_specs=HEATMAP_GRID_SPECS,
    metrics=METRICS,
    label_space="1000 ImageNet classes",
):
    """One standalone figure per metric: ``<prefix>_<metric><suffix>.png``.

    Both grids share the rows (concept directions) and the columns (the
    ResNet experiments present in ``summaries``); only the scored scalar
    differs -- peak fraction vs mean rank, each minus that experiment's
    unsteered baseline.
    """
    slugs = [slug for (_c, _l, slug) in RESNET_CONFIGS if slug in summaries]
    labels = [lab for (_c, lab, slug) in RESNET_CONFIGS if slug in summaries]
    rows = _heatmap_rows(summaries)
    row_keysets = [r[0] for r in rows]
    n_row, n_col = len(rows), len(slugs)

    dfrac = np.full((n_row, n_col), np.nan)
    drank = np.full((n_row, n_col), np.nan)
    for j, slug in enumerate(slugs):
        s = summaries[slug]
        bf, br = s["baseline_frac"], s["baseline_rank"]
        for i, keys in enumerate(row_keysets):
            d = next((s["directions"][k] for k in keys if k in s["directions"]), None)
            if d is None:
                continue
            dfrac[i, j] = d["frac_mean"] - bf
            drank[i, j] = d["rank_mean"] - br

    grids = {"frac": dfrac, "rank": drank}
    reading = {
        "frac": "red = stronger steering (more garbage-truck predictions)",
        "rank": "red = stronger steering (lower garbage-truck rank)",
    }
    figs = {}
    for (metric, _mlabel), (title, cmap_name, fmt) in zip(
        metrics, grid_specs, strict=False
    ):
        fig, ax = plt.subplots(
            figsize=(1.05 * n_col + 4.2, 0.44 * n_row + 2.0), layout="constrained"
        )
        _draw_heatmap_grid(ax, grids[metric], rows, labels, cmap_name, fmt, title, fig)
        fig.suptitle(
            "Transferred vs real target-probe steering, delta over baseline "
            f"({label_space})\n{reading[metric]}",
            fontsize=12,
            fontweight="bold",
            y=1.02,
        )
        save_path = f"{save_prefix}_{metric}{save_suffix}.png"
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved {save_path}")
        figs[metric] = fig
    return figs


# -------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])  # type: ignore
    parser.add_argument(
        "--subset",
        action="store_true",
        help="Score inside the truck-confusion classes only (garbage truck vs "
        "tow truck / fire engine / pickup / moving van) instead of all 1000 "
        f"ImageNet classes. Reads {SUBSET_CSV} and writes '..._truck_subset.png'.",
    )
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help=f"Read {SUBSET_CSV} instead of the model_steering_*.npz sweeps, "
        "for pairs where only the CSVs were copied off the cluster. Implied "
        "by --subset (the npz path does not read the subset sweeps).",
    )
    parser.add_argument(
        "--out-suffix", default=None, help="Override the figure filename suffix."
    )
    args = parser.parse_args()

    from_csv = args.from_csv or args.subset
    suffix = (
        args.out_suffix
        if args.out_suffix is not None
        else ("_truck_subset" if args.subset else "")
    )
    metrics = METRICS_SUBSET if args.subset else METRICS
    grid_specs = HEATMAP_GRID_SPECS_SUBSET if args.subset else HEATMAP_GRID_SPECS
    label_space = (
        "garbage truck vs its 4 neighbours" if args.subset else "1000 ImageNet classes"
    )

    summaries = {}
    for cfg_dir, label, slug in RESNET_CONFIGS:
        s = (
            load_pair_summary_csv(cfg_dir, subset=args.subset)
            if from_csv
            else load_pair_summary(cfg_dir)
        )
        if s is None:
            what = SUBSET_CSV if from_csv else "model_steering_*.npz"
            print(f"[skip] no {what} under {cfg_dir}")
            continue
        summaries[slug] = s
        _print_pair_table(label, s)

    if not summaries:
        print("nothing to plot")
        return

    plot_summary_bars(
        summaries,
        f"steering_summary_bars{suffix}.png",
        metrics=metrics,
        label_space=label_space,
    )
    plot_summary_heatmaps(
        summaries,
        "steering_summary_heatmap",
        save_suffix=suffix,
        grid_specs=grid_specs,
        metrics=metrics,
        label_space=label_space,
    )


if __name__ == "__main__":
    main()
