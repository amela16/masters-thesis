"""Read/write experiment configuration.

A single experiment configuration is one JSON file under ``params/`` (e.g.
``params/mlp/vary_data_fix_models.json``). It lists the per-run seeds; the
number of runs is the length of those seed lists, which must all match.
``load_params_from_json`` turns that file into a :class:`Params`, and
``save_run_config`` dumps the resolved per-run values next to the checkpoints
as an audit trail.
"""

import json
from pathlib import Path

import torch
from loguru import logger

from mthesis.config import Experiment, Params
from mthesis.models.affine_mappings.specs import (
    AFitSpec,
    dump_extra_maps,
    parse_extra_maps,
)


def load_params_from_json(
    json_path: str | Path,
    device: torch.device,
    experiment: Experiment,
) -> Params:
    """Load a ``params/*.json`` config into a :class:`Params`.

    ``device`` and ``experiment`` are supplied by the caller rather than read
    from the file, so the same config can be run on different hardware and for
    different binary concepts (e.g. zero-vs-one) without editing the JSON.
    """
    json_path = Path(json_path)
    with json_path.open() as f:
        cfg = json.load(f)

    return Params(
        folder_name=cfg["folder_dir"],
        src_layer_idx=cfg["src_layer_idx"],
        tgt_layer_idx=cfg["tgt_layer_idx"],
        centered=cfg["centered"],
        device=device,
        experiment=experiment,
        src_model_data_seeds=cfg["src_model_data_seeds"],
        tgt_model_data_seeds=cfg["tgt_model_data_seeds"],
        A_data_seeds=cfg["A_data_seeds"],
        src_clf_data_seeds=cfg["src_clf_data_seeds"],
        tgt_clf_data_seeds=cfg["tgt_clf_data_seeds"],
        # Optional: the ResNet pipeline uses fixed pretrained models, so its
        # configs omit model-training seeds. MLP configs still provide them.
        src_model_seeds=cfg.get("src_model_seeds", []),
        tgt_model_seeds=cfg.get("tgt_model_seeds", []),
        extra_maps=parse_extra_maps(cfg.get("extra_maps")),
        a_fit=AFitSpec.model_validate(cfg["a_fit"]) if cfg.get("a_fit") else None,
        models_from=cfg.get("models_from"),
    )


def save_run_config(
    params: Params,
    run_idx: int,
    folder_dir: Path,
    filename: str = "run_config.json",
) -> None:
    """Dump the resolved per-run seeds/config as JSON for later auditing."""
    data = {
        "src_layer_idx": params.src_layer_idx,
        "tgt_layer_idx": params.tgt_layer_idx,
        "device": str(params.device),
        "run_idx": run_idx,
        "src_model_data_seed": params.src_model_data_seeds[run_idx],
        "tgt_model_data_seed": params.tgt_model_data_seeds[run_idx],
        "A_seed": params.A_data_seeds[run_idx],
        "src_clf_data_seed": params.src_clf_data_seeds[run_idx],
        "tgt_clf_data_seed": params.tgt_clf_data_seeds[run_idx],
        "experiment_name": params.experiment.name,
        "experiment_pos": sorted(params.experiment.pos),
        "experiment_neg": sorted(params.experiment.neg),
    }
    # Model-training seeds only exist for the self-trained MLP pipeline.
    if params.src_model_seeds:
        data["src_model_seed"] = params.src_model_seeds[run_idx]
    if params.tgt_model_seeds:
        data["tgt_model_seed"] = params.tgt_model_seeds[run_idx]
    # Extra affine maps + their hyperparameters (reproducibility audit trail).
    if params.extra_maps:
        data["extra_maps"] = dump_extra_maps(params.extra_maps)
    # Non-default A-fit image source (reproducibility audit trail).
    if params.a_fit:
        data["a_fit"] = params.a_fit.model_dump(exclude_unset=True)
    if params.models_from:
        data["models_from"] = params.models_from

    folder_dir.mkdir(parents=True, exist_ok=True)
    file_path = folder_dir / filename
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)
    logger.info(f"Saved config to: {file_path}")
