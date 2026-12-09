import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D


def plot_roc_auc(
    csv_path,
    split="test",
    save_path=None,
    ax=None,
    title=None,
    show_legend=True,
):

    # ---------------------------------------------------------
    # Load CSV
    # ---------------------------------------------------------
    df = pd.read_csv(csv_path)

    if "mean" not in df.columns:
        df = df.rename(columns={"roc_auc": "mean"})
        df["std"] = 0.0

    if "split" in df.columns:
        d = df[df["split"] == split].copy()
    else:
        d = df.copy()

    methods = [
        # plot name, classifier suffix, vT transfer suffix
        ("ortho", "ortho", "ortho"),
        ("non-ortho", "ls", "non-ortho"),
        ("specfloor", "specfloor", "specfloor"),
        ("cond", "cond", "cond"),
        ("random", "random", "random"),
    ]

    # ---------------------------------------------------------
    # Figure layout
    # ---------------------------------------------------------
    groups = ["baseline"] + [m[0] for m in methods]

    baseline_lines = [
        "v_S",
        "vmean_S",
        "v_T",
        "vmean_T",
    ]

    method_lines = [
        "v_fwd",
        "v_geo",
        "vmean_fwd",
        "vmean_geo",
    ]

    row_gap = 0.75
    group_gap = 1.0

    y_positions = {}
    group_centers = {}

    y = 0

    for group in groups:
        if group == "baseline":
            lines = baseline_lines
        else:
            lines = method_lines

        first_y = y

        for line in lines:
            y_positions[(group, line)] = y
            y += row_gap

        group_centers[group] = (first_y + y - row_gap) / 2

        y += group_gap

    # ---------------------------------------------------------
    # Colors
    # ---------------------------------------------------------
    yellow = "#E9A700"
    blue = "#1769E0"
    grey = "#8A8F98"

    if ax is None:
        fig, ax = plt.subplots(figsize=(11, 8))
        owns_fig = True
    else:
        fig = ax.figure
        owns_fig = False

    # ---------------------------------------------------------
    # Horizontal lines
    # ---------------------------------------------------------
    for ypos in y_positions.values():
        ax.hlines(
            ypos,
            xmin=0,
            xmax=1,
            color="0.35",
            linewidth=0.8,
            zorder=1,
        )

    # =========================================================
    # BASELINE
    # =========================================================

    baseline = [
        # classifier, data, line, color
        ("v_S", "source data", "v_S", yellow),
        ("vmean_S", "source data", "vmean_S", yellow),
        ("v_T", "target data", "v_T", blue),
        ("vmean_T", "target data", "vmean_T", blue),
    ]

    for classifier, data_type, line, color in baseline:
        row = d[(d["classifier"] == classifier) & (d["data"] == data_type)].iloc[0]  # type: ignore

        ax.errorbar(
            row["mean"],
            y_positions[("baseline", line)],
            xerr=row["std"],
            fmt="o",
            color=color,
            markersize=6,
            capsize=2,
            zorder=5,
        )

    # =========================================================
    # TRANSFER METHODS
    # =========================================================

    def _row(classifier, data_label):
        return d[(d["classifier"] == classifier) & (d["data"] == data_label)]

    for group, classifier_suffix, transfer_suffix in methods:
        # -----------------------------------------------------
        # Reference values
        #
        # v_T      -> grey diamond for v_fwd / v_geo
        # vmean_T  -> grey diamond for vmean_fwd / vmean_geo
        #
        # The MLP pipeline labels the transferred-data row with a name that
        # differs from the classifier suffix (e.g. suffix "ls" but label
        # "non-ortho"); the ResNet pipeline uses the same name for both. Try
        # the MLP-style label first, then fall back to the classifier suffix.
        # -----------------------------------------------------

        vT_matches = _row("v_T", f"transferred source data ({transfer_suffix})")
        if vT_matches.empty:  # type: ignore
            vT_matches = _row("v_T", f"transferred source data ({classifier_suffix})")
        vT = vT_matches.iloc[0]  # type: ignore

        vmeanT_matches = _row("vmean_T", f"transferred source data ({transfer_suffix})")
        if vmeanT_matches.empty:  # type: ignore
            vmeanT_matches = _row(
                "vmean_T", f"transferred source data ({classifier_suffix})"
            )
        vmeanT = vmeanT_matches.iloc[0]  # type: ignore

        # -----------------------------------------------------
        # V_S based classifiers
        # -----------------------------------------------------

        for line in ["v_fwd", "v_geo"]:
            classifier = f"{line}_{classifier_suffix}"

            # BLUE:
            # classifier evaluated on target data
            target = d[
                (d["classifier"] == classifier) & (d["data"] == "target data")
            ].iloc[0]  # type: ignore

            # YELLOW:
            # classifier evaluated on transferred source data
            transferred = d[
                (d["classifier"] == classifier)
                & (d["data"] == "transferred source data")
            ].iloc[0]  # type: ignore

            ypos = y_positions[(group, line)]

            ax.errorbar(
                target["mean"],
                ypos,
                xerr=target["std"],
                fmt="o",
                color=blue,
                markersize=6,
                capsize=2,
                zorder=5,
            )

            ax.errorbar(
                transferred["mean"],
                ypos,
                xerr=transferred["std"],
                fmt="o",
                color=yellow,
                markersize=6,
                capsize=2,
                zorder=5,
            )

            # GREY DIAMOND = V_T
            ax.errorbar(
                vT["mean"],
                ypos,
                xerr=vT["std"],
                fmt="D",
                color=grey,
                markersize=6,
                capsize=2,
                zorder=6,
            )

        # -----------------------------------------------------
        # V_mean based classifiers
        # -----------------------------------------------------

        for line in ["vmean_fwd", "vmean_geo"]:
            classifier = f"{line}_{classifier_suffix}"

            target = d[
                (d["classifier"] == classifier) & (d["data"] == "target data")
            ].iloc[0]  # type: ignore

            transferred = d[
                (d["classifier"] == classifier)
                & (d["data"] == "transferred source data")
            ].iloc[0]  # type: ignore

            ypos = y_positions[(group, line)]

            # BLUE
            ax.errorbar(
                target["mean"],
                ypos,
                xerr=target["std"],
                fmt="o",
                color=blue,
                markersize=6,
                capsize=2,
                zorder=5,
            )

            # YELLOW
            ax.errorbar(
                transferred["mean"],
                ypos,
                xerr=transferred["std"],
                fmt="o",
                color=yellow,
                markersize=6,
                capsize=2,
                zorder=5,
            )

            # GREY DIAMOND = V_mean,T
            ax.errorbar(
                vmeanT["mean"],
                ypos,
                xerr=vmeanT["std"],
                fmt="D",
                color=grey,
                markersize=6,
                capsize=2,
                zorder=6,
            )

    # =========================================================
    # LABELS
    # =========================================================

    baseline_labels = {
        "v_S": r"$V_S$",
        "vmean_S": r"$V_{\mathrm{mean},S}$",
        "v_T": r"$V_T$",
        "vmean_T": r"$V_{\mathrm{mean},T}$",
    }

    method_labels = {
        "v_fwd": r"$V_{S,\mathrm{fwd}}$",
        "v_geo": r"$V_{S,\mathrm{geo}}$",
        "vmean_fwd": r"$V_{\mathrm{mean,fwd}}$",
        "vmean_geo": r"$V_{\mathrm{mean,geo}}$",
    }

    # right-side labels
    for (group, line), ypos in y_positions.items():
        if group == "baseline":
            label = baseline_labels[line]
        else:
            label = method_labels[line]

        ax.text(
            1.02,
            ypos,
            label,
            va="center",
            ha="left",
            clip_on=False,
        )

    # left-side group names
    for group in groups:
        ax.text(
            -0.10,
            group_centers[group],
            group,
            ha="right",
            va="center",
            fontweight="bold" if group == "baseline" else "normal",
            clip_on=False,
        )

    # ---------------------------------------------------------
    # Axes
    # ---------------------------------------------------------

    ax.set_xlim(0, 1)

    ax.set_xticks(
        [
            0,
            0.25,
            0.50,
            0.75,
            1.00,
        ]
    )

    ax.set_xlabel("ROC–AUC")

    ax.set_yticks([])

    ax.invert_yaxis()

    ax.set_title(title if title is not None else f"ROC–AUC on {split} split")

    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    # ---------------------------------------------------------
    # Legend
    # ---------------------------------------------------------

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=yellow,
            markersize=7,
            label="Transferred source / source",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=blue,
            markersize=7,
            label="Target data",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            color=grey,
            markersize=7,
            label=r"$V_T$ / $V_{\mathrm{mean},T}$ on transfered data",
        ),
    ]

    if show_legend:
        ax.legend(
            handles=legend,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.08),
            ncol=3,
            frameon=False,
        )

    if owns_fig:
        plt.subplots_adjust(
            left=0.20,
            right=0.82,
            top=0.87,
            bottom=0.10,
        )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    if save_path is not None and owns_fig:
        fig.savefig(
            save_path,
            dpi=300,
        )
    return fig, ax


def plot_roc_auc_grid(entries, split="val", save_path=None):
    """Draw several ROC-AUC panels side by side in one figure.

    entries: list of (csv_path, title) pairs, one per subplot.
    """
    n = len(entries)

    fig, axes = plt.subplots(
        1,
        n,
        figsize=(7.5 * n, 8),
        squeeze=False,
    )
    axes = axes[0]

    for i, (csv_path, title) in enumerate(entries):
        plot_roc_auc(
            csv_path,
            split=split,
            ax=axes[i],
            title=title,
            show_legend=False,
        )

    yellow = "#E9A700"
    blue = "#1769E0"
    grey = "#8A8F98"

    shared_legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=yellow,
            markersize=7,
            label="Transferred source / source",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=blue,
            markersize=7,
            label="Target data",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            color=grey,
            markersize=7,
            label=r"$V_T$ / $V_{\mathrm{mean},T}$ on transfered data",
        ),
    ]

    fig.legend(
        handles=shared_legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=False,
    )

    fig.subplots_adjust(
        left=0.055,
        right=0.965,
        top=0.82,
        bottom=0.09,
        wspace=0.55,
    )

    if save_path is not None:
        fig.savefig(save_path, dpi=300)

    return fig, axes


def plot_roc_auc_heatmap(
    entries,
    split="val",
    maps=("ortho", "specfloor", "cond", "ls"),
    vectors=("v", "vmean"),
    methods=("fwd", "geo"),
    normalize=None,  # None -> raw ROC-AUC ; "ceiling" -> divide by v_T
    annot=True,
    title=None,
    save_path=None,
):
    """One heatmap of the transferred concept vector's ROC-AUC on target data.

    The only informative transfer number is the transferred classifier
    (``{vector}_{method}_{map}``) evaluated on ``"target data"``.  The
    ``"transferred source data"`` rows are an artefact (the same map is applied
    to probe and activations, so it cancels) and are deliberately dropped here.

    Row order is fixed (not sorted): three baseline rows on top
    (``v_T``, ``vmean_T``, ``v_T_random`` on target data), then one block per
    map in ``maps`` order, each block being ``method`` x ``vector`` (fwd/v,
    fwd/vmean, geo/v, geo/vmean).  White rules separate the blocks.
    Cols  = runs, one per ``entries`` pair ``(csv_path, short_title)``.
    Cell  = ROC-AUC, or ROC-AUC / (that run's ``{vector}_T`` ceiling) when
            ``normalize="ceiling"`` so the runs become directly comparable.
    """
    col_labels = [t for _, t in entries]

    pretty_vec = {"v": r"$v$", "vmean": r"$v_{\mathrm{mean}}$"}

    # -- fixed row spec: (label, classifier, ceiling_key) --------------------
    rows = [
        (r"$v_T$   (target)", "v_T", "v"),
        (r"$v_{\mathrm{mean},T}$   (target)", "vmean_T", "vmean"),
        (r"$v_{\mathrm{rand}}$   (target)", "v_T_random", "v"),
    ]
    n_baseline = len(rows)

    for m in maps:
        for meth in methods:
            for vec in vectors:
                rows.append(
                    (
                        f"{m}  ·  {pretty_vec[vec]}  ·  {meth}",
                        f"{vec}_{meth}_{m}",
                        vec,
                    )
                )

    row_labels = [r[0] for r in rows]

    mat = np.full((len(rows), len(entries)), np.nan)

    for j, (csv_path, _) in enumerate(entries):
        df = pd.read_csv(csv_path)
        if "split" in df.columns:
            df = df[df["split"] == split]

        def val(classifier, data="target data", df=df):
            hit = df[(df["classifier"] == classifier) & (df["data"] == data)]
            return float(hit["roc_auc"].iloc[0]) if len(hit) else np.nan  # type: ignore

        ceiling = {
            "v": val("v_T", "target data"),
            "vmean": val("vmean_T", "target data"),
        }

        for i, (_, classifier, ceil_key) in enumerate(rows):
            x = val(classifier, "target data")
            if normalize == "ceiling":
                x = x / ceiling[ceil_key]
            mat[i, j] = x

    # -- colour scaling ------------------------------------------------------
    if normalize == "ceiling":
        # sequential: 1.0 (full ceiling) -> green, 0.5 (chance) -> red
        from matplotlib.colors import Normalize

        norm = Normalize(vmin=0.5, vmax=1.0)
        cbar_label = r"ROC-AUC  /  $v_T$ ceiling"
    else:
        norm = TwoSlopeNorm(vmin=0.4, vcenter=0.5, vmax=1.0)
        cbar_label = "ROC-AUC  (transferred vector on target data)"

    fig_h = 0.42 * len(rows) + 1.8
    fig_w = 1.5 * len(entries) + 4.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), layout="constrained")

    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", norm=norm)

    ax.set_xticks(range(len(entries)))
    ax.set_xticklabels(col_labels, rotation=20, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(row_labels)
    ax.tick_params(length=0)

    # white rules: after the baseline block, then between per-map blocks
    block = len(vectors) * len(methods)
    for b in range(n_baseline, len(rows), block):
        ax.axhline(b - 0.5, color="white", linewidth=2)

    if annot:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if np.isnan(v):
                    continue
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(cbar_label)

    ax.set_title(
        title
        if title is not None
        else "Transferred concept vector -- ROC-AUC on target data"
    )

    if save_path is not None:
        fig.savefig(save_path, dpi=300)

    return fig, ax


def plot_roc_auc_transferred_heatmap(
    entries,
    split="val",
    maps=("ortho", "specfloor", "cond", "ls", "random"),
    vectors=("v", "vmean"),
    normalize=None,  # None -> raw ROC-AUC ; "ceiling" -> divide by {vec}_T
    annot=True,
    title=None,
    save_path=None,
):
    """Heatmap of the frozen target probe scored on *transferred source* data.

    Companion to :func:`plot_roc_auc_heatmap`.  That plot refits a probe on the
    mapped source vector and evaluates it on genuine target activations.  This
    one keeps the target-model probe fixed (``v_T`` / ``vmean_T``) and instead
    feeds it source activations pushed through the affine map ``m`` -- the CSV
    rows

        ``{vec}_T``  /  ``transferred source data (m)``

    (the grey diamonds in :func:`plot_roc_auc`).  A value near the ceiling means
    the mapped source activations sit in the target probe's decision geometry
    the same way real target activations do, which is a probe-free read on
    transfer quality.

    Row order is fixed (not sorted): two baseline rows on top (``v_T`` and
    ``vmean_T`` on genuine ``"target data"`` -- the ceiling), then one block per
    map in ``maps`` order, each block being ``vector`` (v, vmean).  White rules
    separate the blocks.
    Cols  = runs, one per ``entries`` pair ``(csv_path, short_title)``.
    Cell  = ROC-AUC, or ROC-AUC / (that run's ``{vec}_T`` on target data) when
            ``normalize="ceiling"`` so the runs become directly comparable.
    """
    # MLP aggregate CSVs label the least-squares map "non-ortho" in the
    # "transferred source data (...)" rows while ResNet uses "ls"; try the map
    # name verbatim first, then these aliases.
    map_aliases = {
        "ls": ["ls", "non-ortho"],
    }

    col_labels = [t for _, t in entries]

    pretty_vec = {"v": r"$v$", "vmean": r"$v_{\mathrm{mean}}$"}

    # -- fixed row spec: (label, classifier, data, ceiling_key) -------------
    rows = [
        (r"$v_T$   (target)", "v_T", "target data", "v"),
        (r"$v_{\mathrm{mean},T}$   (target)", "vmean_T", "target data", "vmean"),
    ]
    n_baseline = len(rows)

    for m in maps:
        for vec in vectors:
            rows.append(
                (
                    f"{m}  ·  {pretty_vec[vec]}",
                    f"{vec}_T",
                    m,  # resolved to a data label per-CSV below
                    vec,
                )
            )

    row_labels = [r[0] for r in rows]

    mat = np.full((len(rows), len(entries)), np.nan)

    for j, (csv_path, _) in enumerate(entries):
        df = pd.read_csv(csv_path)
        value_col = "roc_auc" if "roc_auc" in df.columns else "mean"
        if "split" in df.columns:
            df = df[df["split"] == split]

        def val(classifier, data, df=df, value_col=value_col):
            hit = df[(df["classifier"] == classifier) & (df["data"] == data)]
            return float(hit[value_col].iloc[0]) if len(hit) else np.nan  # type: ignore

        def transferred_val(classifier, map_name):
            for alias in map_aliases.get(map_name, [map_name]):
                x = val(classifier, f"transferred source data ({alias})")
                if not np.isnan(x):
                    return x
            return np.nan

        ceiling = {
            "v": val("v_T", "target data"),
            "vmean": val("vmean_T", "target data"),
        }

        for i, (_, classifier, data, ceil_key) in enumerate(rows):
            if i < n_baseline:
                x = val(classifier, data)
            else:
                x = transferred_val(classifier, data)
            if normalize == "ceiling":
                x = x / ceiling[ceil_key]
            mat[i, j] = x

    # -- colour scaling ----------------------------------------------------
    if normalize == "ceiling":
        from matplotlib.colors import Normalize

        norm = Normalize(vmin=0.5, vmax=1.0)
        cbar_label = r"ROC-AUC  /  $v_T$ ceiling"
    else:
        norm = TwoSlopeNorm(vmin=0.4, vcenter=0.5, vmax=1.0)
        cbar_label = "ROC-AUC  (target probe on transferred source data)"

    fig_h = 0.42 * len(rows) + 1.8
    fig_w = 1.5 * len(entries) + 4.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), layout="constrained")

    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", norm=norm)

    ax.set_xticks(range(len(entries)))
    ax.set_xticklabels(col_labels, rotation=20, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(row_labels)
    ax.tick_params(length=0)

    # white rules: after the baseline block, then between per-map blocks
    block = len(vectors)
    for b in range(n_baseline, len(rows), block):
        ax.axhline(b - 0.5, color="white", linewidth=2)

    if annot:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if np.isnan(v):
                    continue
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(cbar_label)

    ax.set_title(
        title
        if title is not None
        else "Target probe on transferred source data -- ROC-AUC"
    )

    if save_path is not None:
        fig.savefig(save_path, dpi=300)

    return fig, ax


def main():
    # MLP Paths

    # ResNet Paths: one combined figure, one panel per model
    resnet_entries = [
        (
            "ckpts/resnet/resnet18.a1_in1k_resnet18.tv_in1k_3_3/rocauc_val.csv",
            "resnet18 (a1 → tv)",
        ),
        (
            "ckpts/resnet/resnet18.tv_in1k_resnet18.a1_in1k_3_3/rocauc_val.csv",
            "resnet18 (tv → a1)",
        ),
        (
            "ckpts/resnet/resnet34.a1_in1k_resnet34.tv_in1k_3_3/rocauc_val.csv",
            "resnet34 (a1 → tv)",
        ),
        (
            "ckpts/resnet/resnet34.tv_in1k_resnet34.a1_in1k_3_3/rocauc_val.csv",
            "resnet34 (tv → a1)",
        ),
        (
            "ckpts/resnet/resnet50.a1_in1k_resnet50.tv_in1k_3_3/rocauc_val.csv",
            "resnet50 (a1 → tv)",
        ),
        (
            "ckpts/resnet/resnet50.tv_in1k_resnet50.a1_in1k_3_3/rocauc_val.csv",
            "resnet50 (tv → a1)",
        ),
    ]

    plot_roc_auc_grid(
        resnet_entries,
        split="val",
        save_path="resnet_roc_auc_val_all_models_3_3.png",
    )

    plot_roc_auc_heatmap(
        resnet_entries,
        split="val",
        save_path="resnet_roc_auc_heatmap_3_3.png",
    )

    plot_roc_auc_heatmap(
        resnet_entries,
        split="val",
        normalize="ceiling",
        title="Transferred concept vector -- fraction of $v_T$ ceiling recovered",
        save_path="resnet_roc_auc_heatmap_ceiling_3_3.png",
    )

    plot_roc_auc_transferred_heatmap(
        resnet_entries,
        split="val",
        save_path="resnet_roc_auc_transferred_heatmap_3_3.png",
    )

    plot_roc_auc_transferred_heatmap(
        resnet_entries,
        split="val",
        normalize="ceiling",
        title="Target probe on transferred source data -- fraction of $v_T$ ceiling",
        save_path="resnet_roc_auc_transferred_heatmap_ceiling_3_3.png",
    )


if __name__ == "__main__":
    main()
