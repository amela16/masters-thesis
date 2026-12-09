from pathlib import Path

from mthesis.config import Params


def get_git_root() -> Path:
    current = Path(__file__).parent
    while True:
        if (current / ".git").exists():
            return current
        parent = current.parent
        if parent == current:
            raise ValueError("No git root found")
        current = parent


# ---------------------------------------------------------------------------
# Paths (shared with create_metrics_files / create_metrics_plots)
# ---------------------------------------------------------------------------
def mlp_arch_key(src_arch: str, tgt_arch: str, normalized: bool = False) -> str:
    """Path segment identifying an MLP src/tgt architecture pair.

    The default architecture (both src and tgt = DEFAULT_MLP_ARCH) keeps the
    bare "mlp" key so pre-existing ckpts/mlp/... runs stay valid at their
    current paths; any other pairing gets its own "mlp/<src>_<tgt>" subtree.

    ``normalized`` (normalize_a) gets its own "..._normalized" subtree --
    a full parallel run (retrained models/activations included, cheap for
    MNIST-scale MLPs) so nothing from a normalized run can collide with or
    silently overwrite its raw-scale counterpart.
    """
    suffix = "_normalized" if normalized else ""
    return f"mlp/{src_arch}_{tgt_arch}{suffix}"


def get_files_dir(params: Params, arch: str, ckpts_root: Path) -> Path:
    """Directory holding all runs of one experiment configuration."""
    return ckpts_root / arch / params.experiment.name / params.folder_name


def get_run_dir(params: Params, arch: str, run_idx: int, ckpts_root: Path) -> Path:
    return get_files_dir(params, arch, ckpts_root) / f"run_{run_idx}"


def get_run_paths(
    params: Params,
    arch: str,
    run_idx: int,
    ckpts_root: Path = Path("ckpts"),
) -> dict[str, Path]:
    """Canonical filenames for every artifact of one run.

    Keys: ``src_model``, ``tgt_model``, ``src_h5``, ``tgt_h5``, ``src_clf``,
    ``tgt_clf``, ``src_vmean``, ``tgt_vmean``, ``A_ortho``, ``A_ls``, one ``A_<name>`` per configured extra
    map (``params.extra_maps``, e.g. ``A_specfloor`` / ``A_cond1_10``),
    plus a ``stitched_model_<map>`` per affine map.
    """
    run_dir = get_run_dir(params, arch, run_idx, ckpts_root)
    c = "_centered" if params.centered else ""
    s, t = params.src_layer_idx, params.tgt_layer_idx
    stem = f"run_{run_idx}"
    exp = params.experiment.name

    paths: dict[str, Path] = {
        "src_model": run_dir / f"{stem}_source.pth",
        "tgt_model": run_dir / f"{stem}_target.pth",
        "src_h5": run_dir / f"{stem}_source_idx{s}.h5",
        "tgt_h5": run_dir / f"{stem}_target_idx{t}.h5",
        "src_clf": run_dir / f"{stem}_source_{exp}{c}.joblib",
        "tgt_clf": run_dir / f"{stem}_target_{exp}{c}.joblib",
        "src_vmean": run_dir / f"{stem}_source_vmean{c}.npz",
        "tgt_vmean": run_dir / f"{stem}_target_vmean{c}.npz",
        "A_ortho": run_dir / f"{stem}_A_ortho_idx{s}_to_idx{t}{c}.npz",
        "A_ls": run_dir / f"{stem}_A_ls_idx{s}_to_idx{t}{c}.npz",
    }
    mapping_types = ["A_ortho", "A_ls"]
    for name in params.extra_maps:
        paths[f"A_{name}"] = run_dir / f"{stem}_A_{name}_idx{s}_to_idx{t}{c}.npz"
        mapping_types.append(f"A_{name}")
    for m in mapping_types:
        paths[f"stitched_model_{m}"] = run_dir / f"{stem}_stitched_model_{m}{c}.pth"
    return paths


def extra_map_paths(paths: dict[str, Path]) -> dict[str, Path]:
    """{name: path} of the extra maps beyond ortho/ls (specfloor, cond bands, ...)."""
    return {
        k.removeprefix("A_"): v
        for k, v in paths.items()
        if k.startswith("A_") and k not in ("A_ortho", "A_ls")
    }
