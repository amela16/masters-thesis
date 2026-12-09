from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch.utils.data import DataLoader

from mthesis.utils.loaders import (
    concept_vectors_to_tensors,
    gather_xy,
    load_affine_mapping,
)
from mthesis.utils.save import save_table


def cos_sim_vectors(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine similarity between two flattened vectors."""
    return F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()


def avg_cos_sim_loaders(
    loader1: DataLoader, loader2: DataLoader, device: torch.device
) -> float:
    acts1, _ = gather_xy(loader1, device)
    acts2, _ = gather_xy(loader2, device)
    acts1, acts2 = acts1.float(), acts2.float()
    n = min(len(acts1), len(acts2))
    return F.cosine_similarity(acts1[:n], acts2[:n], dim=1).mean().item()


def transfer_and_avg_cos_sim(
    loader1: DataLoader,
    loader2: DataLoader,
    A: Float[torch.Tensor, "d_tgt d_src"],
    bA: Float[torch.Tensor, " d_tgt"],
    device: torch.device,
) -> float:
    acts1, _ = gather_xy(loader1, device)
    acts2, _ = gather_xy(loader2, device)
    x = acts1[: min(len(acts1), len(acts2))].float()
    y = acts2[: min(len(acts1), len(acts2))].float()
    transferred = x @ A.T + bA
    return F.cosine_similarity(transferred, y, dim=1).mean().item()


def compute_cosine_sim_table(
    concept_vectors: dict,
    src_acts_loaders: dict,
    tgt_acts_loaders: dict,
    A_ortho_path: Path,
    A_ls_path: Path,
    save_path: Path,
    device: torch.device,
    extra_map_paths: dict | None = None,
) -> pd.DataFrame:

    cv = concept_vectors_to_tensors(concept_vectors, device)

    # Load affine mappings once. The vector-vs-v_T / vmean_T cosines below loop
    # over every cv key, so any extra-map vectors (v_geo_<name> etc.) are picked
    # up automatically; extra_map_paths only adds the activation-transfer rows.
    A_ortho, bA_ortho, _, _ = load_affine_mapping(filename=A_ortho_path, device=device)
    A_ls, bA_ls, _, _ = load_affine_mapping(filename=A_ls_path, device=device)
    extra_transforms = [
        (name, load_affine_mapping(filename=path, device=device)[:2])
        for name, path in (extra_map_paths or {}).items()
    ]

    v_S, _ = cv["v_S"]
    v_T, _ = cv["v_T"]
    vmean_T, _ = cv.get("vmean_T", (None, None))

    rows = []

    # ------------------------------------------------------------------ #
    # 1. Cosine sim between v_T and all other concept vectors except v_S  #
    # ------------------------------------------------------------------ #
    for name, (v, _) in cv.items():
        if name in ("_T", "_S"):
            continue
        rows.append(
            {"vec1": "v_T", "vec2": name, "cosine_sim": cos_sim_vectors(v_T, v)}  # type: ignore
        )

    # ------------------------------------------------------------------ #
    # 1b. Cosine sim between vmean_T and every transferred concept vector #
    # ------------------------------------------------------------------ #
    if vmean_T is not None:
        for name, (v, _) in cv.items():
            if name in ("_T", "_S"):
                continue
            rows.append(
                {
                    "vec1": "vmean_T",
                    "vec2": name,
                    "cosine_sim": cos_sim_vectors(vmean_T, v),  # type: ignore
                }
            )
        rows.append(
            {
                "vec1": "v_T",
                "vec2": "vmean_T",
                "cosine_sim": cos_sim_vectors(v_T, vmean_T),  # type: ignore
            }
        )

    # ------------------------------------------------------------------ #
    # 2. Average cos sim between transferred m1 acts and m2 acts          #
    # ------------------------------------------------------------------ #
    for transform, (A, bA) in (
        ("ortho", (A_ortho, bA_ortho)),
        ("ls", (A_ls, bA_ls)),
        *extra_transforms,
    ):
        for split in ("train", "val", "test"):
            if split not in src_acts_loaders or split not in tgt_acts_loaders:
                continue
            sim = transfer_and_avg_cos_sim(
                loader1=src_acts_loaders[split],
                loader2=tgt_acts_loaders[split],
                A=A,
                bA=bA,
                device=device,
            )
            rows.append(
                {
                    "vec1": f"transferred_{transform}_m1_{split}",
                    "vec2": f"m2_{split}",
                    "cosine_sim": sim,
                }
            )
    # ------------------------------------------------------------------ #
    # 3. If v_S and v_T have the same shape: extra comparisons            #
    # ------------------------------------------------------------------ #
    if v_S.shape == v_T.shape:  # type: ignore
        rows.append(
            {"vec1": "v_S", "vec2": "v_T", "cosine_sim": cos_sim_vectors(v_S, v_T)}  # type: ignore
        )
        rows.append(
            {
                "vec1": "v_S",
                "vec2": "vmean_T",
                "cosine_sim": cos_sim_vectors(v_S, vmean_T),  # type:ignore
            }  # type: ignore
        )
        for split in ("train", "val", "test"):
            if split not in src_acts_loaders or split not in tgt_acts_loaders:
                continue
            sim = avg_cos_sim_loaders(
                loader1=src_acts_loaders[split],
                loader2=tgt_acts_loaders[split],
                device=device,
            )
            rows.append(
                {"vec1": f"m1_{split}", "vec2": f"m2_{split}", "cosine_sim": sim}
            )

    # ------------------------------------------------------------------ #
    # 4. Save and return                                                   #
    # ------------------------------------------------------------------ #
    df = pd.DataFrame(rows, columns=["vec1", "vec2", "cosine_sim"])  # type: ignore
    save_table(df, save_path, "cosine similarity table")
    return df
