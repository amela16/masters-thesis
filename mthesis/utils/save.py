from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from loguru import logger


def save_table(df: pd.DataFrame, save_path: Path, msg: str = "table") -> Path:
    """Write a metrics DataFrame to CSV, creating parent dirs. Returns the path.

    Replaces the ``save_path.parent.mkdir(...) -> to_csv -> print`` epilogue
    repeated across the probe-comparison tables.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    logger.info(f"Saved {msg} to {save_path}")
    return save_path


def save_classifier(classifier: object, output_dir: Path, filename: str) -> None:
    """Saves the classifier using joblib."""
    save_path = output_dir / filename
    joblib.dump(classifier, save_path)
    logger.info(f"Saved classifier to {save_path}")


def save_affine_mapping(
    A: torch.Tensor,
    b: torch.Tensor,
    filename: Path,
    mu_x: torch.Tensor | None = None,
    mu_y: torch.Tensor | None = None,
) -> None:
    """Saves A and b as a numpy compressed file."""
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    if mu_x is not None and mu_y is not None:
        np.savez(
            filename,
            A=A.cpu().numpy(),
            b=b.cpu().numpy(),
            mu_x=mu_x.cpu().numpy(),
            mu_y=mu_y.cpu().numpy(),
        )
    else:
        np.savez(filename, A=A.cpu().numpy(), b=b.cpu().numpy())
    logger.info(f"Weights saved to {filename}")
