from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float

from mthesis.transfer.forward_transfer import forward_transfer
from mthesis.transfer.geometric_transfer import geometric_transfer, invert_affine_map
from mthesis.utils.loaders import load_affine_mapping, load_classifier

# (weight, bias) pair. "_d" is unchecked: one dict holds source and target vectors.
ConceptVector = tuple[Float[np.ndarray, "1 _d"], Float[np.ndarray, " 1"]]


def random_transfer(
    A_random_path: Path, src_vmean_path: Path, device: torch.device
) -> ConceptVector:
    """``vmean_S`` forward-pushed through a random map, same as ``vmean_fwd_random``."""
    vmean_S = np.load(src_vmean_path)["v"]
    A_random, _ = _load_map_numpy(A_random_path, device)
    return forward_transfer(vmean_S, np.zeros(1, dtype=vmean_S.dtype), A_random)


def random_probe_like(
    v: Float[np.ndarray, "1 d"], b: Float[np.ndarray, " 1"], seed: int
) -> tuple[Float[np.ndarray, "1 d"], Float[np.ndarray, " 1"]]:
    """Norm-matched random direction with the same bias -- a negative control.

    Draws an isotropic gaussian direction of ``v``'s shape and rescales it to
    ``||v||``. Stitched onto a model it provides the noise floor for the
    per-head explanation metrics (heatmap similarity, faithfulness, ...): a
    transferred vector is only meaningfully similar to the source vector if it
    beats this baseline.
    """
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(v.shape)
    r *= np.linalg.norm(v) / np.linalg.norm(r)
    return r.astype(v.dtype, copy=False), b.copy()


def _load_map_numpy(
    path: Path, device: torch.device
) -> tuple[Float[np.ndarray, "d_out d_in"], Float[np.ndarray, " d_out"]]:
    """Load an affine map's ``(A, b)`` as numpy arrays."""
    A, b, _, _ = load_affine_mapping(filename=path, device=device)
    return A.cpu().detach().numpy(), b.cpu().detach().numpy()


def build_concept_vectors(
    src_clf_path: Path,
    tgt_clf_path: Path,
    A_ortho_path: Path,
    A_ls_path: Path,
    device: torch.device,
    src_vmean_path: Path | None = None,
    tgt_vmean_path: Path | None = None,
    extra_map_paths: dict[str, Path] | None = None,
) -> dict[str, ConceptVector]:
    """Concept vectors:
    - v_S
    - v_T
    - vmean_S
    - v_fwd_{name}
    - v_geo_{name}
    - vmean_fwd_{name}
    - vmean_geo_{name}
    """
    # Load trained classifier
    src_clf = load_classifier(classifier_path=src_clf_path)
    tgt_clf = load_classifier(classifier_path=tgt_clf_path)

    # Extract Concept Vector and Bias
    vS, bS = src_clf.coef_, np.asarray(src_clf.intercept_)  # (1, d_src), (1,)
    vT, bT = tgt_clf.coef_, np.asarray(tgt_clf.intercept_)  # (1, d_tgt), (1,)

    if not (vS.shape[0] == vT.shape[0] == bS.shape[0] == bT.shape[0]):
        raise ValueError(
            f"Probe shapes disagree: vS {vS.shape}, vT {vT.shape}, "
            f"bS {bS.shape}, bT {bT.shape} (all should be row (1, dim) / (1,))."
        )

    # add trained baseline concept vectors to concept_vectors
    concept_vectors: dict[str, ConceptVector] = {
        "v_S": (vS, bS),
        "v_T": (vT, bT),
    }

    # add computed concept vectors to concept_vectors
    if src_vmean_path is not None:
        npz = np.load(src_vmean_path)
        vmean_S = npz["v"]
        bmean_S = np.zeros(shape=bS.shape)
        concept_vectors["vmean_S"] = (vmean_S, npz["b"])
    else:
        raise ValueError("src_vmean_path is None")

    if tgt_vmean_path is not None:
        npz = np.load(tgt_vmean_path)
        concept_vectors["vmean_T"] = (npz["v"], npz["b"])
    else:
        raise ValueError("tgt_vmean_path is None")

    # Load affine mappings
    A_ortho, bA_ortho = _load_map_numpy(A_ortho_path, device)
    A_ls, bA_ls = _load_map_numpy(A_ls_path, device)

    maps: dict[
        str, tuple[Float[np.ndarray, "_o _i"], Float[np.ndarray, " _o"], bool]
    ] = {
        "ortho": (A_ortho, bA_ortho, True),
        "ls": (A_ls, bA_ls, False),
    }

    for name, path in (extra_map_paths or {}).items():
        A_extra, bA_extra = _load_map_numpy(path, device)
        maps[name] = (A_extra, bA_extra, False)

    for name, (A, bA, ortho) in maps.items():
        A_inv = invert_affine_map(A, ortho=ortho)

        concept_vectors[f"v_fwd_{name}"] = forward_transfer(vS, bS, A)
        concept_vectors[f"v_geo_{name}"] = geometric_transfer(vS, bS, A_inv, bA)
        concept_vectors[f"vmean_fwd_{name}"] = forward_transfer(vmean_S, bmean_S, A)
        concept_vectors[f"vmean_geo_{name}"] = geometric_transfer(
            vmean_S, bmean_S, A_inv, bA
        )

    return concept_vectors
