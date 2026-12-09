import csv
import os

import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Configuration
# -----------------------------
OUTPUT_DIR = "affine_point_plots"
NUM_MAPPINGS = 100
RANDOM_SEED = 42  # Change or set to None for different results every run

# Three 2D source points on one line: y = x
SOURCE_POINTS = np.array(
    [
        [0.0, 0.0],
        [1.0, 1.0],
        [2.0, 2.0],
    ]
)

POINT_COLORS = ["red", "green", "blue"]
POINT_LABELS = ["P1", "P2", "P3"]


# -----------------------------
# Helper functions
# -----------------------------
def make_output_folder(folder: str) -> None:
    os.makedirs(folder, exist_ok=True)


def random_non_orthogonal_affine(rng: np.random.Generator):
    """Creates a random affine map:

        x_transformed = A @ x + b

    A may be invertible or non-invertible.
    It is generally non-orthogonal because its entries are sampled freely.
    """
    A = rng.uniform(-2.0, 2.0, size=(2, 2))
    b = rng.uniform(0, 0, size=2)

    return A, b


def apply_affine(points: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Applies x -> A @ x + b to all points.

    points shape: (N, 2)
    A shape:      (2, 2)
    b shape:      (2,)
    """
    return points @ A.T + b


def set_equal_plot_limits(ax, points_a, points_b, padding=0.75):
    """Sets equal axis limits for two sets of 2D points."""
    all_points = np.vstack([points_a, points_b])

    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)

    center_x = 0.5 * (min_x + max_x)
    center_y = 0.5 * (min_y + max_y)

    span = max(max_x - min_x, max_y - min_y)
    span = max(span, 1.0) + padding

    ax.set_xlim(center_x - span / 2, center_x + span / 2)
    ax.set_ylim(center_y - span / 2, center_y + span / 2)
    ax.set_aspect("equal", adjustable="box")


def plot_source_and_transformed(
    source_points: np.ndarray,
    transformed_points: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    index: int,
    output_path: str,
):
    """Creates and saves one plot showing source and transformed points."""
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")

    # Connect points with lines so collinearity is visually clear
    ax.plot(
        source_points[:, 0],
        source_points[:, 1],
        linestyle="--",
        linewidth=1.5,
        label="Source line",
    )

    ax.plot(
        transformed_points[:, 0],
        transformed_points[:, 1],
        linestyle="-",
        linewidth=1.5,
        label="Transformed line",
    )

    # Plot individual colored points
    for i, color in enumerate(POINT_COLORS):
        ax.scatter(
            source_points[i, 0],
            source_points[i, 1],
            color=color,
            s=90,
            marker="o",
            edgecolor="black",
            label=f"Source {POINT_LABELS[i]}" if index == 0 else None,
        )

        ax.scatter(
            transformed_points[i, 0],
            transformed_points[i, 1],
            color=color,
            s=110,
            marker="x",
            linewidths=3,
            label=f"Transformed {POINT_LABELS[i]}" if index == 0 else None,
        )

        ax.text(
            source_points[i, 0],
            source_points[i, 1],
            f"  {POINT_LABELS[i]}",
            fontsize=10,
        )

        ax.text(
            transformed_points[i, 0],
            transformed_points[i, 1],
            f"  {POINT_LABELS[i]}'",
            fontsize=10,
        )

    title = (
        f"Affine Mapping {index + 1:03d}\n"
        f"A = [[{A[0, 0]:.2f}, {A[0, 1]:.2f}], "
        f"[{A[1, 0]:.2f}, {A[1, 1]:.2f}]], "
        f"b = [{b[0]:.2f}, {b[1]:.2f}]"
    )

    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.legend(loc="best")

    set_equal_plot_limits(ax, source_points, transformed_points)

    plt.savefig(output_path, dpi=150)
    plt.close(fig)


# -----------------------------
# Main script
# -----------------------------
def main():
    make_output_folder(OUTPUT_DIR)

    rng = np.random.default_rng(RANDOM_SEED)

    metadata_path = os.path.join(OUTPUT_DIR, "affine_mappings.csv")

    with open(metadata_path, mode="w", newline="") as csv_file:
        writer = csv.writer(csv_file)

        writer.writerow(
            [
                "index",
                "a11",
                "a12",
                "a21",
                "a22",
                "b1",
                "b2",
                "determinant",
                "image_file",
            ]
        )

        for i in range(NUM_MAPPINGS):
            A, b = random_non_orthogonal_affine(rng)
            transformed_points = apply_affine(SOURCE_POINTS, A, b)

            image_filename = f"affine_mapping_{i + 1:03d}.png"
            image_path = os.path.join(OUTPUT_DIR, image_filename)

            plot_source_and_transformed(
                source_points=SOURCE_POINTS,
                transformed_points=transformed_points,
                A=A,
                b=b,
                index=i,
                output_path=image_path,
            )

            writer.writerow(
                [
                    i + 1,
                    A[0, 0],
                    A[0, 1],
                    A[1, 0],
                    A[1, 1],
                    b[0],
                    b[1],
                    np.linalg.det(A),
                    image_filename,
                ]
            )

    print(f"Done. Saved {NUM_MAPPINGS} plots in: {OUTPUT_DIR}")
    print(f"Mapping metadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()
