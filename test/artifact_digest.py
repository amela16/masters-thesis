"""Content records and manifests for pipeline outputs.

Each file is stored as readable text of its decoded content, since raw bytes
are unstable (HDF5, zip-based ``.npz`` and torch checkpoints embed write
timestamps). Arrays up to ``INLINE_LIMIT`` elements are listed in full, larger
ones as min, max, mean and std. Text files are stored verbatim. Absolute
paths under the per-test tmp dir become ``<root>``.
"""

from pathlib import Path

import h5py
import joblib
import numpy as np
import torch
from PIL import Image
from pydantic import BaseModel, ConfigDict

from mthesis.run.common.stage import CACHE_DIR_NAME

INLINE_LIMIT = 64


class FileManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    files: dict[str, list[str]]  # relative path -> content lines


def _array_text(arr: np.ndarray) -> str:
    # "4x5" stays readable to the structure check, which masks numbers.
    shape = "x".join(map(str, arr.shape)) or "scalar"
    head = f"array({arr.dtype}, {shape})"
    if arr.size <= INLINE_LIMIT:
        return f"{head} {arr.ravel().tolist()}"
    x = arr.astype(np.float64)
    return f"{head} min={x.min()} max={x.max()} mean={x.mean()} std={x.std()}"


def _canonical(obj: object, scrub: Path) -> str:
    """A deterministic, readable text form of ``obj``."""
    match obj:
        case torch.Tensor():
            return _canonical(obj.detach().cpu().numpy(), scrub)
        case np.ndarray() if obj.dtype.kind in "OUS":
            return _canonical(obj.tolist(), scrub)
        case np.ndarray():
            return _array_text(obj)
        case str():
            return obj.replace(str(scrub), "<root>")
        case dict():
            items = sorted(obj.items(), key=lambda kv: str(kv[0]))
            return (
                "{\n"
                + "".join(f"  {k}: {_canonical(v, scrub)}\n" for k, v in items)
                + "}"
            )
        case list() | tuple():
            return "[" + ", ".join(_canonical(v, scrub) for v in obj) + "]"
        case _ if hasattr(obj, "__dict__"):
            # Solver iteration counts vary with rounding even when the fit does not.
            state = {k: v for k, v in vars(obj).items() if k != "n_iter_"}
            return f"{type(obj).__name__}{_canonical(state, scrub)}"
        case _:
            return repr(obj)


def _h5_canonical(path: Path, scrub: Path) -> str:
    def walk(node: h5py.Group | h5py.Dataset | h5py.Datatype, name: str) -> list[str]:
        if isinstance(node, h5py.Dataset):
            return [f"{name}: {_canonical(node[()], scrub)}"]
        if isinstance(node, h5py.Datatype):
            return [f"datatype {name}: {node.dtype}"]
        parts = [f"group {name}"]
        for child in sorted(node.keys()):
            parts += walk(node[child], f"{name}/{child}")
        return parts

    with h5py.File(path, "r") as f:
        attrs = [f"attr {k}: {v!r}" for k, v in sorted(f.attrs.items())]
        return "\n".join(
            attrs + [line for key in sorted(f.keys()) for line in walk(f[key], key)]
        )


def _file_text(path: Path, scrub: Path) -> str:
    match path.suffix:
        case ".csv" | ".json":
            return _canonical(path.read_text(), scrub)
        case ".npz":
            with np.load(path) as data:
                return _canonical(dict(data), scrub)
        case ".h5":
            return _h5_canonical(path, scrub)
        case ".joblib":
            return _canonical(joblib.load(path), scrub)
        case ".pth":
            return _canonical(
                torch.load(path, map_location="cpu", weights_only=False), scrub
            )
        case ".png":
            # Tight bounding boxes follow font rendering, which varies by machine.
            return f"image({Image.open(path).mode})"
        case _:
            raise ValueError(f"no digest rule for {path}")


def manifest_of(root: Path, scrub: Path) -> FileManifest:
    """Digest every stage output under ``root``; ``scrub`` is the per-test tmp dir."""
    return FileManifest(
        files={
            str(p.relative_to(root)): _file_text(p, scrub).splitlines()
            for p in sorted(root.rglob("*"))
            if p.is_file() and CACHE_DIR_NAME not in p.parts
        }
    )
