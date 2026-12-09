"""Progress bars for long loops."""

import sys
from collections.abc import Iterable

from rich.progress import track as rich_track


def track[T](sequence: Iterable[T], description: str) -> Iterable[T]:
    """A rich bar that vanishes when done; off when stdout is not a terminal, so slurm logs stay clean."""
    return rich_track(
        sequence, description, transient=True, disable=not sys.stdout.isatty()
    )
