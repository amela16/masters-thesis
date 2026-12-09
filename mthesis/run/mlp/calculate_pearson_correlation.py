"""Standalone Pearson-correlation table for already-fitted MLP runs.

Recomputes the raw vs. transferred per-dimension Pearson correlation (see
``mthesis.metrics.pearson_transfer_table``) from files stage 3 already left on
disk -- no refitting. For every ``<model-dir>/<experiment>/<folder>/run_<i>/``
it reads ``run_<i>_config.json`` (layer indices), the activation files
``run_<i>_{source,target}_idx<L>.h5`` and every fitted map
``run_<i>_A_<name>_idx<s>_to_idx<t>.npz``, and upserts one row per map into
``out_csv``.

Needs: ``mthesis.run.mlp.run_train_cavs_affinemaps_mlp`` already run for each
model dir (activation .h5 + A_*.npz on disk).
"""

import json
import re
from pathlib import Path

import torch
from loguru import logger

from mthesis.config import Split
from mthesis.metrics.pearson_transfer_table import (
    append_pearson_rows,
    pearson_transfer_rows,
)
from mthesis.preprocess.load_activations import affine_loader
from mthesis.run.common.cli import CliParameters, run_cli
from mthesis.utils.loaders import gather_xy, load_affine_mapping

DEFAULT_MODEL_DIRS = [
    "mlp_128_64_32_mlp_128_64_32",
    "mlp_256_128_64_robustness_mlp_256_128_64_robustness",
    "mlp_64_32_16_robustness_mlp_64_32_16_robustness",
]


class PearsonCorrelationParameters(CliParameters):
    model_dirs: list[str] = DEFAULT_MODEL_DIRS
    """Directories under mlp_root, one per src/tgt architecture pair."""
    mlp_root: Path = Path("ckpts/mlp")
    out_csv: Path = Path("ckpts/mlp/pearson_correlations.csv")
    split: Split = "test"
    """Held-out split of the .h5 files to score on (maps are fit on 'train')."""


def _split_arch_pair(model_dir_name: str) -> tuple[str, str]:
    """``"<src>_<tgt>"`` -> ``(src, tgt)``; see ``mlp_arch_key``.

    Only a symmetric pair (src == tgt) can be split unambiguously; otherwise
    the full directory name is used for both.
    """
    name = model_dir_name.removesuffix("_normalized")
    half = len(name) // 2
    if len(name) % 2 == 1 and name[half] == "_" and name[:half] == name[half + 1 :]:
        return name[:half], name[half + 1 :]
    return model_dir_name, model_dir_name


def _run_rows(
    run_dir: Path,
    source_model: str,
    target_model: str,
    split: Split,
    device: torch.device,
) -> list[dict]:
    """One Pearson row per fitted map of one run directory."""
    run_idx = int(run_dir.name.removeprefix("run_"))
    stem = f"run_{run_idx}"
    config = json.loads((run_dir / f"{stem}_config.json").read_text())
    s, t = config["src_layer_idx"], config["tgt_layer_idx"]

    src_h5 = run_dir / f"{stem}_source_idx{s}.h5"
    tgt_h5 = run_dir / f"{stem}_target_idx{t}.h5"
    for p in (src_h5, tgt_h5):
        if not p.exists():
            raise FileNotFoundError(f"Missing activation file {p}")

    map_re = re.compile(rf"^{stem}_A_(.+)_idx{s}_to_idx{t}\.npz$")
    maps = {}
    for p in sorted(run_dir.glob(f"{stem}_A_*_idx{s}_to_idx{t}.npz")):
        m = map_re.match(p.name)
        if m is None:
            continue
        A, b, *_ = load_affine_mapping(filename=p, device=device)
        maps[m.group(1)] = (A, b)
    if not maps:
        raise FileNotFoundError(f"No A_*_idx{s}_to_idx{t}.npz maps in {run_dir}")

    loader = affine_loader(src_h5, tgt_h5, device, src_idx=s, tgt_idx=t, split=split)
    X_src, Y_src = gather_xy(loader, device)
    return pearson_transfer_rows(
        experiment=config["experiment_name"],
        source_model=source_model,
        target_model=target_model,
        split=split,
        run=run_idx,
        X_src=X_src,
        Y_src=Y_src,
        maps=maps,
    )


def main(args: PearsonCorrelationParameters) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"device: {device}")

    rows: list[dict] = []
    for model_dir_name in args.model_dirs:
        model_dir = args.mlp_root / model_dir_name
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Missing model directory {model_dir}")
        source_model, target_model = _split_arch_pair(model_dir_name)
        run_dirs = sorted(
            p.parent for p in model_dir.glob("*/*/run_*/run_*_config.json")
        )
        if not run_dirs:
            raise FileNotFoundError(f"No run_*/run_*_config.json under {model_dir}")
        for run_dir in run_dirs:
            logger.info(f"=== {run_dir} ===")
            rows.extend(
                _run_rows(run_dir, source_model, target_model, args.split, device)
            )

    append_pearson_rows(rows, csv_path=args.out_csv)


if __name__ == "__main__":
    run_cli(main, PearsonCorrelationParameters)
