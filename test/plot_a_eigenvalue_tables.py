"""Tabulate spectral diagnostics of the A-maps for the ResNet transfer pairs.

Draws a single figure with two tables, both indexed by the four ResNet
transfer configurations:

  ResNet18  a1 -> tv
  ResNet18  tv -> a1
  ResNet34  a1 -> tv
  ResNet50  a1 -> tv

Table 1: smallest / largest eigenvalue magnitude (|lambda|_min, |lambda|_max)
         of A_ortho, A_ls, A_specfloor, A_cond.
Table 2: condition number of the same four maps.

All numbers are read straight from the per-(architecture, cut-layer)
diagnostics CSV that test/run_a_diagnostics_extended.py writes into each
config dir -- `ckpts/resnet/<config>/a_diagnostics_<arch>_layer<cut>.csv`
(columns `eig_abs_min`, `eig_abs_max`, `condition_number`, keyed by
`map_type`).  The legacy shared `a_diagnostics_extended.csv` is still read
as a fallback if the tagged file is absent.

Run from the repo root: `python test/plot_a_eigenvalue_tables.py`
"""

import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

# config dir -> row label
RESNET_CONFIGS = [
    ("ckpts/resnet/resnet18.a1_in1k_resnet18.tv_in1k_3_3", "ResNet18  a1 → tv"),
    ("ckpts/resnet/resnet18.tv_in1k_resnet18.a1_in1k_3_3", "ResNet18  tv → a1"),
    ("ckpts/resnet/resnet34.a1_in1k_resnet34.tv_in1k_3_3", "ResNet34  a1 → tv"),
    ("ckpts/resnet/resnet50.a1_in1k_resnet50.tv_in1k_3_3", "ResNet50  a1 → tv"),
]

MAP_ORDER = ["ortho", "ls", "specfloor", "cond"]

MAP_LABELS = {
    "ortho": "A ortho",
    "ls": "A ls",
    "specfloor": "A specfloor",
    "cond": "A cond",
}

MAP_COLORS = {
    "ortho": "#1769E0",
    "ls": "#E9A700",
    "specfloor": "#B24C9E",
    "cond": "#3FAE49",
}

LEGACY_DIAG_CSV = "a_diagnostics_extended.csv"


def _diagnostics_csv(cfg_dir):
    """Locate the per-(arch, cut-layer) diagnostics CSV for a config dir.

    Prefers ``a_diagnostics_<arch>_layer<cut>.csv`` (one per architecture x
    cut-layer, overwritten each run); falls back to the legacy shared
    ``a_diagnostics_extended.csv``.
    """
    tagged = sorted(
        glob.glob(os.path.join(cfg_dir, "a_diagnostics_resnet*_layer*.csv"))
    )
    if tagged:
        return tagged[0]
    return os.path.join(cfg_dir, LEGACY_DIAG_CSV)


def _fmt(x):
    """Compact fixed/scientific formatting that stays readable across the
    ~1e-4 .. ~3e4 range these diagnostics span.
    """
    if x is None or pd.isna(x):
        return "--"
    ax = abs(x)
    if ax != 0 and (ax < 1e-3 or ax >= 1e5):
        return f"{x:.2e}"
    if ax < 1:
        return f"{x:.4f}"
    if ax < 100:
        return f"{x:.3f}"
    return f"{x:,.1f}"


def load_diagnostics():
    """Return {config_label: {map_type: {'eig_abs_min','eig_abs_max',
    'condition_number'}}}.
    """
    out = {}
    for cfg_dir, label in RESNET_CONFIGS:
        path = _diagnostics_csv(cfg_dir)
        if not os.path.exists(path):
            print(f"WARNING: missing {path}")
            out[label] = {}
            continue
        df = pd.read_csv(path)
        per_map = {}
        for map_type in MAP_ORDER:
            match = df[df["map_type"] == map_type]
            if match.empty:
                print(f"WARNING: no '{map_type}' row in {path}")
                continue
            row = match.iloc[0]
            per_map[map_type] = {
                "eig_abs_min": row["eig_abs_min"],
                "eig_abs_max": row["eig_abs_max"],
                "condition_number": row["condition_number"],
            }
        out[label] = per_map
    return out


def _render_table(ax, col_labels, col_group_colors, row_labels, cell_text, title):
    ax.axis("off")
    ax.set_title(title, fontweight="bold", fontsize=11, pad=14, loc="left")

    table = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=col_labels,
        cellLoc="center",
        rowLoc="center",
        loc="upper center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        if r == 0:  # header row
            cell.set_facecolor(col_group_colors.get(c, "#F0F0F0"))
            cell.set_text_props(
                color="white" if c in col_group_colors else "black", fontweight="bold"
            )
        elif c == -1:  # row-label column
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#F7F7F7")
        else:
            tint = col_group_colors.get(c)
            if tint is not None:
                cell.set_facecolor(_tint(tint))
            elif r % 2 == 0:
                cell.set_facecolor("#FBFBFB")
    return table


def _tint(hex_color, alpha=0.12):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    r = int(r + (255 - r) * (1 - alpha))
    g = int(g + (255 - g) * (1 - alpha))
    b = int(b + (255 - b) * (1 - alpha))
    return f"#{r:02x}{g:02x}{b:02x}"


def plot_tables(save_path=None):
    diag = load_diagnostics()
    row_labels = [label for _, label in RESNET_CONFIGS]

    # ---- Table 1: eigenvalue magnitudes (two sub-columns per map) ----
    eig_col_labels = []
    eig_group_colors = {}
    col_idx = 0
    for map_type in MAP_ORDER:
        for stat in ("|λ|min", "|λ|max"):
            eig_col_labels.append(f"{MAP_LABELS[map_type]}\n{stat}")
            eig_group_colors[col_idx] = MAP_COLORS[map_type]
            col_idx += 1

    eig_text = []
    for label in row_labels:
        row = []
        for map_type in MAP_ORDER:
            entry = diag.get(label, {}).get(map_type)
            if entry is None:
                row += ["--", "--"]
            else:
                row += [_fmt(entry["eig_abs_min"]), _fmt(entry["eig_abs_max"])]
        eig_text.append(row)

    # ---- Table 2: condition numbers (one column per map) ----
    cond_col_labels = [MAP_LABELS[m] for m in MAP_ORDER]
    cond_group_colors = {i: MAP_COLORS[m] for i, m in enumerate(MAP_ORDER)}
    cond_text = []
    for label in row_labels:
        row = []
        for map_type in MAP_ORDER:
            entry = diag.get(label, {}).get(map_type)
            row.append("--" if entry is None else _fmt(entry["condition_number"]))
        cond_text.append(row)

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(13, 7),
        gridspec_kw={"height_ratios": [1.35, 1]},
        layout="constrained",
    )

    _render_table(
        ax1,
        eig_col_labels,
        eig_group_colors,
        row_labels,
        eig_text,
        "Eigenvalue magnitude of A  (smallest / largest |λ|)",
    )
    _render_table(
        ax2,
        cond_col_labels,
        cond_group_colors,
        row_labels,
        cond_text,
        "Condition number of A",
    )

    fig.suptitle(
        "ResNet A-map spectral diagnostics",
        fontsize=13,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    fig.text(
        0.02,
        0.02,
        "Source: ckpts/resnet/<config>/a_diagnostics_<arch>_layer<cut>.csv "
        "(eig_abs_min, eig_abs_max, condition_number).",
        fontsize=8,
        color="0.4",
    )

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"wrote {save_path}")
    return fig, (ax1, ax2)


def main():
    plot_tables(save_path="resnet_a_eigenvalue_tables.png")


if __name__ == "__main__":
    main()
