"""Unit tests for mthesis.metrics.pearson_transfer_table.

Standalone script (no pytest in this repo's dependencies -- see
test/test_temp_io.py for the same convention). Run as a module (needed so
``src`` resolves) from the repo root:

    python -m test.test_pearson_transfer_table
"""

import math

import numpy as np
import pytest
import torch

from mthesis.metrics.pearson_transfer_table import (
    append_pearson_rows,
    compute_pearson_transfer_row,
)

RNG = np.random.default_rng(0)


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(a, dtype=torch.float32)


def test_perfect_correlation() -> None:
    """Y_src == X_src identically -> raw and transferred r == 1 everywhere."""
    X = _t(RNG.normal(size=(500, 4)))
    Y = X.clone()
    A = torch.eye(4)
    b = torch.zeros(4)

    row = compute_pearson_transfer_row(
        "identity", "exp", "src", "tgt", "val", 0, X, Y, A, b
    )
    assert math.isclose(row["pearson_raw_mean"], 1.0, abs_tol=1e-5), row
    assert math.isclose(row["pearson_transferred_mean"], 1.0, abs_tol=1e-5), row
    assert math.isclose(row["pearson_transferred_fisher_mean"], 1.0, abs_tol=1e-4), row
    assert math.isclose(row["pearson_transferred_median"], 1.0, abs_tol=1e-5), row
    assert math.isclose(row["pearson_transferred_std"], 0.0, abs_tol=1e-4), row
    assert row["valid_dimensions"] == 4
    assert row["excluded_dimensions"] == 0
    print("PASS: test_perfect_correlation")


def test_negative_correlation() -> None:
    """Y_src == -X_src -> r == -1, and it must NOT be reported as +1 (no abs())."""
    X = _t(RNG.normal(size=(500, 3)))
    Y = -X
    A = torch.eye(3)
    b = torch.zeros(3)

    row = compute_pearson_transfer_row("neg", "exp", "src", "tgt", "val", 0, X, Y, A, b)
    assert row["pearson_raw_mean"] < -0.99, row
    assert row["pearson_transferred_mean"] < -0.99, row
    assert row["pearson_transferred_fisher_mean"] < -0.99, row
    print("PASS: test_negative_correlation")


def test_constant_dimensions_excluded() -> None:
    """A constant column on either side is excluded, never coerced to r=0."""
    n, d = 400, 5
    X = _t(RNG.normal(size=(n, d)))
    Y = X.clone()
    # Column 2: constant on the Y side. Column 4: constant on the X side.
    Y[:, 2] = 3.7
    X[:, 4] = -1.2

    A = torch.eye(d)
    b = torch.zeros(d)
    row = compute_pearson_transfer_row(
        "const", "exp", "src", "tgt", "val", 0, X, Y, A, b
    )

    assert row["excluded_dimensions"] == 2, row
    assert row["valid_dimensions"] == 3, row
    # The remaining 3 (identity map on non-constant, identical columns) are r=1.
    assert math.isclose(row["pearson_transferred_mean"], 1.0, abs_tol=1e-5), row
    print("PASS: test_constant_dimensions_excluded")


def test_shuffled_row_order_changes_result() -> None:
    """Breaking row alignment (shuffling Y_src only) must change the correlation --
    proves the metric is computed per-example, not just per-dimension summary stats
    that happen to ignore row order.
    """
    n, d = 300, 3
    X = _t(RNG.normal(size=(n, d)))
    Y = X.clone() + _t(0.01 * RNG.normal(size=(n, d)))  # near-perfectly correlated
    A = torch.eye(d)
    b = torch.zeros(d)

    aligned = compute_pearson_transfer_row(
        "aligned", "exp", "src", "tgt", "val", 0, X, Y, A, b
    )

    perm = RNG.permutation(n)
    Y_shuffled = Y[torch.as_tensor(perm)]
    shuffled = compute_pearson_transfer_row(
        "shuffled", "exp", "src", "tgt", "val", 0, X, Y_shuffled, A, b
    )

    assert aligned["pearson_transferred_mean"] > 0.99, aligned
    assert shuffled["pearson_transferred_mean"] < 0.5, shuffled
    print("PASS: test_shuffled_row_order_changes_result")


def test_exact_affine_recovery() -> None:
    """When Y_src is EXACTLY A @ X_src + b, the transferred correlation is 1
    (up to fp error) even though the raw (untransformed) correlation is not,
    because A mixes/rescales dimensions that don't individually line up.
    """
    n, d_src, d_tgt = 1000, 6, 6
    X = _t(RNG.normal(size=(n, d_src)))
    A_true = _t(RNG.uniform(-2, 2, size=(d_tgt, d_src)))
    b_true = _t(RNG.uniform(-1, 1, size=(d_tgt,)))
    Y = X @ A_true.T + b_true

    row = compute_pearson_transfer_row(
        "exact", "exp", "src", "tgt", "val", 0, X, Y, A_true, b_true
    )
    assert math.isclose(row["pearson_transferred_mean"], 1.0, abs_tol=1e-4), row
    assert math.isclose(row["pearson_transferred_fisher_mean"], 1.0, abs_tol=1e-3), row
    assert math.isclose(row["pearson_transferred_std"], 0.0, abs_tol=1e-3), row
    assert row["valid_dimensions"] == d_tgt
    assert row["excluded_dimensions"] == 0
    print("PASS: test_exact_affine_recovery")


def test_row_count_assertion() -> None:
    X = _t(RNG.normal(size=(100, 3)))
    Y = _t(RNG.normal(size=(99, 3)))
    A = torch.eye(3)
    b = torch.zeros(3)
    try:
        compute_pearson_transfer_row("x", "exp", "src", "tgt", "val", 0, X, Y, A, b)
    except AssertionError:
        print("PASS: test_row_count_assertion")
        return
    raise AssertionError("expected an AssertionError for mismatched row counts")


def test_transferred_shape_assertion() -> None:
    X = _t(RNG.normal(size=(100, 3)))
    Y = _t(RNG.normal(size=(100, 3)))
    A = torch.eye(4, 3)  # maps into 4 dims, mismatching Y_src's 3
    b = torch.zeros(4)
    try:
        compute_pearson_transfer_row("x", "exp", "src", "tgt", "val", 0, X, Y, A, b)
    except AssertionError:
        print("PASS: test_transferred_shape_assertion")
        return
    raise AssertionError(
        "expected an AssertionError for Transferred_X_src/Y_src shape mismatch"
    )


def test_upsert_prevents_duplicate_rows() -> None:
    import tempfile
    from pathlib import Path

    import pandas as pd

    csv_path = Path(tempfile.mktemp(suffix=".csv"))
    row_v1 = {
        "A_type": "ls",
        "experiment": "watermark",
        "source_model": "s",
        "target_model": "t",
        "split": "val",
        "run": 0,
        "pearson_raw_mean": 0.1,
        "pearson_raw_fisher_mean": 0.1,
        "pearson_transferred_mean": 0.5,
        "pearson_transferred_fisher_mean": 0.5,
        "pearson_transferred_std": 0.05,
        "pearson_transferred_median": 0.5,
        "valid_dimensions": 10,
        "excluded_dimensions": 0,
    }
    row_v2 = dict(
        row_v1, pearson_transferred_mean=0.9, pearson_transferred_fisher_mean=0.9
    )
    other_split = dict(row_v1, split="test")

    append_pearson_rows([row_v1], csv_path)
    append_pearson_rows(
        [row_v2], csv_path
    )  # same key (incl. run) -> replaces, not appends
    append_pearson_rows([other_split], csv_path)  # different key -> appended

    df = pd.read_csv(csv_path)
    assert len(df) == 2, df
    val_row = df[df["split"] == "val"].iloc[0]
    assert math.isclose(val_row["pearson_transferred_mean"], 0.9), df
    csv_path.unlink()
    print("PASS: test_upsert_prevents_duplicate_rows")


def test_different_runs_kept_as_separate_rows() -> None:
    """Reruns of the SAME run index upsert; DIFFERENT run indices (e.g. MLP's
    per-seed runs of the same model pair/experiment) must both be kept.
    """
    import tempfile
    from pathlib import Path

    import pandas as pd

    csv_path = Path(tempfile.mktemp(suffix=".csv"))
    base = {
        "A_type": "ls",
        "experiment": "zero_vs_one",
        "source_model": "mlp_128_64_32",
        "target_model": "mlp_128_64_32",
        "split": "val",
        "pearson_raw_mean": 0.1,
        "pearson_raw_fisher_mean": 0.1,
        "pearson_transferred_mean": 0.5,
        "pearson_transferred_fisher_mean": 0.5,
        "pearson_transferred_std": 0.05,
        "pearson_transferred_median": 0.5,
        "valid_dimensions": 10,
        "excluded_dimensions": 0,
    }
    run0 = dict(base, run=0, pearson_transferred_mean=0.5)
    run1 = dict(base, run=1, pearson_transferred_mean=0.7)
    run0_rerun = dict(base, run=0, pearson_transferred_mean=0.55)

    append_pearson_rows([run0], csv_path)
    append_pearson_rows([run1], csv_path)
    append_pearson_rows(
        [run0_rerun], csv_path
    )  # same (key, run=0) -> replaces run0 only

    df = pd.read_csv(csv_path).set_index("run")
    assert len(df) == 2, df
    means = df.sort_index()["pearson_transferred_mean"].tolist()
    assert means == pytest.approx([0.55, 0.7]), df
    csv_path.unlink()
    print("PASS: test_different_runs_kept_as_separate_rows")


def main() -> None:
    test_perfect_correlation()
    test_negative_correlation()
    test_constant_dimensions_excluded()
    test_shuffled_row_order_changes_result()
    test_exact_affine_recovery()
    test_row_count_assertion()
    test_transferred_shape_assertion()
    test_upsert_prevents_duplicate_rows()
    test_different_runs_kept_as_separate_rows()
    print("PASS: all pearson_transfer_table tests")


if __name__ == "__main__":
    main()
