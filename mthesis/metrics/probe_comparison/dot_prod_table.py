from pathlib import Path

import pandas as pd
import torch

from mthesis.utils.loaders import concept_vectors_to_tensors
from mthesis.utils.save import save_table


def compute_dot_prod(
    concept_vectors: dict,
    save_path: Path,
    device: torch.device,
    extra_map_names: list | None = None,
) -> pd.DataFrame:
    cv = concept_vectors_to_tensors(concept_vectors, device)
    v_T, _ = cv["v_T"]
    vmean_T, _ = cv.get("vmean_T", (None, None))

    targets = [
        "v_fwd_ortho",
        "v_fwd_ls",
        "v_geo_ls",
        "v_geo_ortho",
        "vmean_fwd_ls",
        "vmean_geo_ls",
        "vmean_fwd_ortho",
        "vmean_geo_ortho",
    ]
    # Extra full-rank, non-orthogonal maps (e.g. spectral floor): same four
    # transferred-vector rows the ls/ortho maps get. None -> original output.
    for name in extra_map_names or []:
        targets += [
            f"v_fwd_{name}",
            f"v_geo_{name}",
            f"vmean_fwd_{name}",
            f"vmean_geo_{name}",
        ]

    rows = []
    for name in targets:
        v_other, _ = cv[name]
        dot = torch.dot(v_T.flatten(), v_other.flatten() / v_other.norm()).item()
        rows.append({"vec1": "v_T", "vec2": name, "dot_prod": dot})
        dot = torch.dot(vmean_T.flatten(), v_other.flatten() / v_other.norm()).item()  # type:ignore
        rows.append({"vec1": "vmean_T", "vec2": name, "dot_prod": dot})

    df = pd.DataFrame(rows, columns=["vec1", "vec2", "dot_prod"])  # type: ignore
    save_table(df, save_path, "dot-product table")
    return df
