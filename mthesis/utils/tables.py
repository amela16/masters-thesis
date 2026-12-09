"""DataFrames as boxed text tables for the log."""

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table


def _cell(value: object) -> str:
    return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)


def table_text(df: pd.DataFrame, title: str) -> str:
    """``title:`` followed by ``df`` as a boxed table: numbers right-aligned to 4 decimals, the rest left."""
    table = Table(box=box.SQUARE)
    for column in df.columns:
        table.add_column(
            str(column),
            justify="right" if pd.api.types.is_numeric_dtype(df[column]) else "left",
        )
    for row in df.itertuples(index=False):
        table.add_row(*map(_cell, row))
    # Wide enough that rich never squeezes a column; plain text, so it reads the same in slurm logs.
    console = Console(width=1000, color_system=None)
    with console.capture() as capture:
        console.print(table)
    return f"{title}:\n{capture.get().rstrip()}"
