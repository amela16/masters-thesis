import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# Canonical top-to-bottom ordering when present; any other A_type found in
# the (filtered) CSV is appended afterwards in sorted order.
A_TYPE_ORDER = ["ls", "ortho", "specfloor", "cond", "random"]


def plot_pearson_transfer(
    csv_path,
    experiment,
    source_model,
    target_model,
    split="val",
    run=0,
    save_path=None,
):
    """Slope plot: one row per A_type, raw vs. transferred Pearson r (Fisher mean).

    Filters the shared pearson_correlations.csv down to a single
    (experiment, source_model, target_model, split, run) combo -- the same
    key columns used to upsert rows in pearson_transfer_table.py -- then
    draws one horizontal line per A_type connecting
    pearson_raw_fisher_mean -> pearson_transferred_fisher_mean.
    """
    # ---------------------------------------------------------
    # Load + filter
    # ---------------------------------------------------------
    df = pd.read_csv(csv_path)

    d = df[
        (df["experiment"] == experiment)
        & (df["source_model"] == source_model)
        & (df["target_model"] == target_model)
        & (df["split"] == split)
        & (df["run"] == run)
    ].copy()

    if d.empty:
        raise ValueError(
            f"No rows in {csv_path} for experiment={experiment!r}, "
            f"source_model={source_model!r}, target_model={target_model!r}, "
            f"split={split!r}, run={run!r}"
        )

    present = list(d["A_type"])
    a_types = [a for a in A_TYPE_ORDER if a in present]
    a_types += sorted(a for a in present if a not in A_TYPE_ORDER)

    d = d.set_index("A_type").loc[a_types]

    # ---------------------------------------------------------
    # Colors
    # ---------------------------------------------------------
    grey = "#8A8F98"
    yellow = "#E9A700"
    blue = "#1769E0"

    # ---------------------------------------------------------
    # Figure layout
    # ---------------------------------------------------------
    y_positions = {a_type: i for i, a_type in enumerate(a_types)}

    fig, ax = plt.subplots(figsize=(8, 0.9 * len(a_types) + 2), layout="constrained")

    for a_type in a_types:
        row = d.loc[a_type]
        ypos = y_positions[a_type]
        raw = row["pearson_raw_fisher_mean"]
        transferred = row["pearson_transferred_fisher_mean"]

        ax.plot(
            [raw, transferred],
            [ypos, ypos],
            color=grey,
            linewidth=1.5,
            zorder=1,
        )

        ax.plot(
            raw,
            ypos,
            marker="o",
            color=yellow,
            markersize=8,
            zorder=5,
        )

        ax.plot(
            transferred,
            ypos,
            marker="o",
            color=blue,
            markersize=8,
            zorder=5,
        )

    # ---------------------------------------------------------
    # Axes
    # ---------------------------------------------------------
    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels(list(y_positions.keys()))
    ax.set_ylabel("A_type")
    ax.invert_yaxis()

    ax.set_xlabel("Pearson correlation (Fisher-z mean)")
    ax.set_xlim(-1, 1)
    ax.axvline(0, color="0.85", linewidth=0.8, zorder=0)

    ax.set_title(
        f"Pearson raw vs. transferred -- {source_model} -> {target_model}\n"
        f"{experiment}, {split} split, run {run}"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=yellow,
            markersize=8,
            label="raw (Fisher mean)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=blue,
            markersize=8,
            label="transferred (Fisher mean)",
        ),
    ]
    ax.legend(handles=legend, loc="best", frameon=False)

    if save_path is not None:
        fig.savefig(save_path, dpi=300)
    return fig, ax


def main():
    csv_path = "ckpts/pearson_correlations.csv"

    # ResNet example
    # plot_pearson_transfer(
    #     csv_path,
    #     experiment="watermark",
    #     source_model="resnet18.a1_in1k",
    #     target_model="resnet18.tv_in1k",
    #     split="val",
    #     run=0,
    #     save_path="pearson_transfer_resnet18a1_in1k_resnet18tv_in1k.png",
    # )

    # plot_pearson_transfer(
    #     csv_path,
    #     experiment="watermark",
    #     source_model="resnet34.a1_in1k",
    #     target_model="resnet34.tv_in1k",
    #     split="val",
    #     run=0,
    #     save_path="pearson_transfer_resnet34a1_in1k_resnet34tv_in1k.png",
    # )

    plot_pearson_transfer(
        csv_path,
        experiment="watermark",
        source_model="resnet50.a1_in1k",
        target_model="resnet50.tv_in1k",
        split="val",
        run=0,
        save_path="pearson_transfer_resnet50a1_in1k_resnet50tv_in1k.png",
    )

    # MLP example (loop_vs_noloop has runs 0-3; run is a seed index, not a split).
    # MLP pipeline now evaluates Pearson on the held-out test split -- rerun
    # mthesis.run.mlp.run_train_cavs_affinemaps_mlp to populate split="test" rows;
    # any pre-existing split="val" rows in the CSV are old and won't match.
    # plot_pearson_transfer(
    #     csv_path,
    #     experiment="loop_vs_noloop",
    #     source_model="mlp_128_64_32",
    #     target_model="mlp_128_64_32",
    #     split="test",
    #     run=0,
    #     save_path="pearson_transfer_mlp_128_64_32_loop_run0.png",
    # )


if __name__ == "__main__":
    main()
