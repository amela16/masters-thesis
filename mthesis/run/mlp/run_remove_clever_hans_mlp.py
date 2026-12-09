"""Remove the Clever Hans effect from the Clever Hans target MLP by steering.

Run after the transfer pipeline of a Clever Hans config. A diff-of-means square
probe (same images with vs without the square) is fitted on the Clever Hans
source and on the clean source, pushed forward through an affine map into the
Clever Hans target's layer and added there with strength alpha. Reference
vectors: the square probe fitted on the target itself and a random direction.
Also steers with the pipeline's concept diff-of-means (``vmean_T`` and
``vmean_fwd_<map>`` for ``CONCEPT_MAPS``). Writes under
``<run folder>/clever_hans/``:

    removal.csv           accuracy and per-class error split (``Behaviour``)
                          on the clean, stamped and swapped val and test
                          sets, per vector and alpha (alpha < 0 removes the
                          square, or for a vmean steers towards the negative
                          class)
    removal_selected.csv  per vector and condition the alpha with the best
                          val accuracy and the test rows there
"""

from pathlib import Path

import pandas as pd
import torch
from loguru import logger

from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.explainable.mlp_clever_hans import collect, condition_images, stamp
from mthesis.metrics.steering.clever_hans_removal import (
    fit_maps,
    layer_activations,
    removal_rows,
    select_alpha,
    square_probe,
    transfer_probe,
)
from mthesis.metrics.steering.probe_steering import make_symmetric_alphas
from mthesis.models.vision_models.mlp import MLP
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import CleanReferenceParameters
from mthesis.run.common.stage import Stage
from mthesis.transfer.concept_vectors import (
    ConceptVector,
    build_concept_vectors,
    random_probe_like,
)
from mthesis.utils.params_io import Params, load_params_from_json
from mthesis.utils.paths import extra_map_paths, get_files_dir, get_run_paths
from mthesis.utils.save import save_table
from mthesis.utils.tables import table_text

ALPHA_MAX = 150.0
N_ALPHAS = 80
CONCEPT_MAPS = ("ortho", "ls", "identity", "random")


class RemoveCleverHansMlpParameters(CleanReferenceParameters):
    pass


def removal_vectors(
    params: Params,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    sources: dict[str, MLP],
    target: MLP,
) -> dict[str, ConceptVector]:
    """Square probes of each source transferred to the target, plus the target's own and a random one."""
    exp = params.experiment
    stamped = stamp(train_images, train_labels, exp.model_digits)
    # The maps see what the Clever Hans models were trained on, the square on the positives only.
    trained_on = stamp(train_images, train_labels, exp.pos)
    tgt_idx = params.tgt_layer_idx

    target_probe = square_probe(
        layer_activations(target, train_images, tgt_idx),
        layer_activations(target, stamped, tgt_idx),
    )
    tgt_acts = layer_activations(target, trained_on, tgt_idx)
    vectors = {
        "target_dom": target_probe,
        "random": random_probe_like(*target_probe, seed=0),
    }

    for name, source in sources.items():
        src_idx = params.src_layer_idx
        probe = square_probe(
            layer_activations(source, train_images, src_idx),
            layer_activations(source, stamped, src_idx),
        )
        maps = fit_maps(
            layer_activations(source, trained_on, src_idx), tgt_acts, DEVICE
        )
        vectors |= {
            f"{name}_dom_{k}": v for k, v in transfer_probe(probe, maps).items()
        }
    return vectors


def concept_vmeans(paths: dict[str, Path]) -> dict[str, ConceptVector]:
    """The pipeline's concept diff-of-means: the target's own and the source's pushed forward."""
    vectors = build_concept_vectors(
        src_clf_path=paths["src_clf"],
        tgt_clf_path=paths["tgt_clf"],
        A_ortho_path=paths["A_ortho"],
        A_ls_path=paths["A_ls"],
        device=DEVICE,
        src_vmean_path=paths["src_vmean"],
        tgt_vmean_path=paths["tgt_vmean"],
        extra_map_paths=extra_map_paths(paths) or None,
    )
    names = ["vmean_T", *(f"vmean_fwd_{m}" for m in CONCEPT_MAPS)]
    return {k: vectors[k] for k in names}


def evaluate_run(
    params: Params, params_in: RemoveCleverHansMlpParameters, run_idx: int
) -> pd.DataFrame:
    """Removal sweep of one run on the val and the test split."""
    exp = params.experiment
    ckpts = get_run_paths(params, params_in.arch_key(), run_idx, params_in.ckpts_root)
    clean_dir = params_in.clean_run_dir(exp.name, run_idx)
    sources = {
        "hans": MLP.load_from_ckpt(ckpts["src_model"], device=DEVICE),
        "clean": MLP.load_from_ckpt(clean_dir / f"run_{run_idx}_source.pth", DEVICE),
    }
    target = MLP.load_from_ckpt(ckpts["tgt_model"], device=DEVICE)

    train, val, test = get_mnist_loaders(params, seed=params.A_data_seeds[run_idx])
    train_images, train_labels = collect(train)
    vectors = removal_vectors(
        params, train_images, train_labels, sources, target
    ) | concept_vmeans(ckpts)

    frames = []
    for split, loader in (("val", val), ("test", test)):
        images, labels = collect(loader)
        conditions = {
            k: v.to(DEVICE)
            for k, v in condition_images(images, labels, exp.pos, exp.neg).items()
        }
        rows = removal_rows(
            target,
            conditions,
            labels,
            vectors,
            make_symmetric_alphas(ALPHA_MAX, N_ALPHAS),
            params.tgt_layer_idx,
            sorted(exp.model_digits),
            exp.pos,
            exp.neg,
            (exp.name, run_idx),
        )
        frames.append(pd.DataFrame([r.model_dump() for r in rows]).assign(split=split))
    return pd.concat(frames)


def evaluate_concept(name: str, params_in: RemoveCleverHansMlpParameters) -> None:
    """Removal sweep of all runs of one concept."""
    params = load_params_from_json(
        params_in.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
    )
    runs = params_in.runs if params_in.runs is not None else range(params.num_runs())
    frame = pd.concat([evaluate_run(params, params_in, i) for i in runs])
    out_dir = (
        get_files_dir(params, params_in.arch_key(), params_in.ckpts_root)
        / "clever_hans"
    )
    save_table(frame, out_dir / "removal.csv", "removal")
    selected = select_alpha(frame)
    save_table(selected, out_dir / "removal_selected.csv", "val-selected alpha")
    logger.info(
        table_text(
            selected.pivot_table(
                index="vector", columns="condition", values="accuracy"
            ).reset_index(),
            f"[{name}] test accuracy at the val-selected alpha",
        )
    )


def main(params: RemoveCleverHansMlpParameters) -> None:
    """MLP Clever Hans removal stage."""
    logger.info(f"device: {DEVICE}")
    for name in params.experiment_names():
        logger.info(f"=== [{name}] remove clever hans ===")
        evaluate_concept(name, params)


class RemoveCleverHansMlpStage(Stage[RemoveCleverHansMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(RemoveCleverHansMlpStage)
