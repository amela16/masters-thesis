"""diagnose_A must keep working on A after computing its eigenvalues."""

import numpy as np
import pytest
import torch

from mthesis.metrics.a_diagnostics import diagnose_A


def test_diagnose_a_survives_eigvals_overwriting_its_input(tmp_path, monkeypatch):
    """Simulate on any device what eigvals does to an orthogonal A on GPU."""
    path = tmp_path / "A.npz"
    np.savez(path, A=np.eye(3, dtype=np.float32)[[1, 2, 0]], b=np.zeros(3))
    real_eigvals = torch.linalg.eigvals

    def overwriting_eigvals(matrix: torch.Tensor) -> torch.Tensor:
        values = real_eigvals(matrix)
        matrix.zero_()
        return values

    monkeypatch.setattr(torch.linalg, "eigvals", overwriting_eigvals)
    missing = tmp_path / "missing.h5"
    row = diagnose_A(path, missing, missing, 0, 0, device=torch.device("cpu")).iloc[0]
    assert row["ATA_minus_I_fro"] == pytest.approx(0.0, abs=1e-6)
