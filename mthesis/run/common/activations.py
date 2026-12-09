"""The activation .h5 layout every generate stage writes: one group per split, one dataset per column."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from mthesis.config import Split


class SplitH5Writer:
    """Appends rows to ``<split>/<column>`` datasets, growing each as rows arrive."""

    def __init__(self, file: h5py.File, splits: tuple[str, ...]) -> None:
        self.attrs = file.attrs
        self._groups = {split: file.create_group(split) for split in splits}
        self._datasets: dict[tuple[str, str], h5py.Dataset] = {}

    def append(self, split: Split, columns: dict[str, np.ndarray]) -> None:
        """Append one batch of rows; the first batch fixes every column's row shape and dtype."""
        if not self._datasets:
            # Created for every split at once, so a split that never gets rows still has empty datasets.
            for name, group in self._groups.items():
                for column, rows in columns.items():
                    self._datasets[name, column] = group.create_dataset(
                        column,
                        shape=(0, *rows.shape[1:]),
                        maxshape=(None, *rows.shape[1:]),
                        dtype=rows.dtype,
                        chunks=True,
                    )
        for column, rows in columns.items():
            if rows.shape[0] == 0:
                continue
            dataset = self._datasets[split, column]
            start = dataset.shape[0]
            dataset.resize(start + rows.shape[0], axis=0)
            dataset[start:] = rows


@contextmanager
def split_h5(
    path: Path, splits: tuple[str, ...], attrs: dict[str, Any] | None = None
) -> Iterator[SplitH5Writer]:
    """Create (or replace) ``path`` and yield a writer for its ``splits``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.attrs.update(attrs or {})
        yield SplitH5Writer(file, splits)
