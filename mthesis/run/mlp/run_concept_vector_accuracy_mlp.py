"""Accuracy of the concept vectors on the clean, stamped and swapped MNIST test sets.

Run after the transfer pipeline of a Clever Hans config. Scores the concept
vectors of the Clever Hans run folder and of the clean one (``clean_models_from``)
as pos-vs-neg classifiers on the pos and neg test digits: ``*_S`` on the
source's activations, every other vector on the target's. Logistic probes keep
their fitted bias; diff-of-means probes, stored with bias 0, get the midpoint
between the projected class means of the training split their model saw (the
square on the positives for Clever Hans, no square for clean). Writes under
``<run folder>/clever_hans/``:

    concept_accuracy.csv  accuracy, negatives read as positive, positives read
                          as negative and ROC-AUC per model, vector and test set
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger

from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.explainable.mlp_clever_hans import collect, condition_images, stamp
from mthesis.metrics.probe_comparison.concept_vector_accuracy import (
    ConceptAccuracyRow,
    calibrate,
    classifier_metrics,
    scored_on,
)
from mthesis.metrics.steering.clever_hans_removal import layer_activations
from mthesis.models.vision_models.mlp import MLP
from mthesis.preprocess.load_images import get_mnist_loaders
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import CleanReferenceParameters
from mthesis.run.common.stage import Stage
from mthesis.transfer.concept_vectors import build_concept_vectors
from mthesis.utils.params_io import Params, load_params_from_json
from mthesis.utils.paths import extra_map_paths, get_files_dir, get_run_paths
from mthesis.utils.save import save_table
from mthesis.utils.tables import table_text


class ConceptVectorAccuracyMlpParameters(CleanReferenceParameters):
    pass


def pos_neg(
    images: torch.Tensor, labels: torch.Tensor, params: Params
) -> tuple[torch.Tensor, torch.Tensor]:
    """The images of the pos and neg digits only."""
    exp = params.experiment
    keep = torch.isin(labels, torch.tensor(sorted(exp.pos | exp.neg)))
    return images[keep], labels[keep]


def evaluate_model(
    params: Params,
    paths: dict[str, Path],
    train_images: torch.Tensor,
    y_train: np.ndarray,
    conditions: dict[str, torch.Tensor],
    y_test: np.ndarray,
) -> list[tuple[str, str, tuple[float, float, float, float]]]:
    """(vector, condition, metrics) of every concept vector of one run folder."""
    models = {
        "source": (
            MLP.load_from_ckpt(paths["src_model"], DEVICE),
            params.src_layer_idx,
        ),
        "target": (
            MLP.load_from_ckpt(paths["tgt_model"], DEVICE),
            params.tgt_layer_idx,
        ),
    }

    def acts(images: torch.Tensor) -> dict[str, np.ndarray]:
        return {
            role: layer_activations(model, images, idx)
            for role, (model, idx) in models.items()
        }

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
    vectors = calibrate(vectors, acts(train_images), y_train)
    results = []
    for condition, images in conditions.items():
        X = acts(images)
        for name, (v, b) in vectors.items():
            results.append(
                (name, condition, classifier_metrics(X[scored_on(name)], y_test, v, b))
            )
    return results


def evaluate_run(
    params: Params, params_in: ConceptVectorAccuracyMlpParameters, run_idx: int
) -> list[ConceptAccuracyRow]:
    """Every concept vector of the Clever Hans and the clean run folder on every test set."""
    exp = params.experiment
    ckpts = get_run_paths(params, params_in.arch_key(), run_idx, params_in.ckpts_root)
    clean_dir = params_in.clean_run_dir(exp.name, run_idx)
    train, _, test = get_mnist_loaders(params, seed=params.A_data_seeds[run_idx])
    train_images, train_labels = pos_neg(*collect(train), params)
    test_images, test_labels = pos_neg(*collect(test), params)
    y_train = torch.isin(train_labels, torch.tensor(sorted(exp.pos))).numpy()
    y_test = torch.isin(test_labels, torch.tensor(sorted(exp.pos))).numpy()
    conditions = condition_images(test_images, test_labels, exp.pos, exp.neg)

    folders = {
        "clever_hans": (ckpts, stamp(train_images, train_labels, exp.pos)),
        "clean": ({k: clean_dir / p.name for k, p in ckpts.items()}, train_images),
    }
    return [
        ConceptAccuracyRow(
            concept=exp.name,
            run=run_idx,
            model=model,
            vector=vector,
            condition=condition,
            accuracy=accuracy,
            neg_as_pos=neg_as_pos,
            pos_as_neg=pos_as_neg,
            roc_auc=roc_auc,
        )
        for model, (paths, trained_on) in folders.items()
        for vector, condition, (accuracy, neg_as_pos, pos_as_neg, roc_auc) in (
            evaluate_model(params, paths, trained_on, y_train, conditions, y_test)
        )
    ]


def evaluate_concept(name: str, params_in: ConceptVectorAccuracyMlpParameters) -> None:
    """Concept-vector accuracy of all runs of one concept."""
    params = load_params_from_json(
        params_in.params_path, device=DEVICE, experiment=EXPERIMENTS[name]
    )
    runs = params_in.runs if params_in.runs is not None else range(params.num_runs())
    frame = pd.DataFrame(
        [r.model_dump() for i in runs for r in evaluate_run(params, params_in, i)]
    )
    out_dir = (
        get_files_dir(params, params_in.arch_key(), params_in.ckpts_root)
        / "clever_hans"
    )
    save_table(frame, out_dir / "concept_accuracy.csv", "concept accuracy")
    summary = frame.pivot_table(
        index=["model", "vector"], columns="condition", values="accuracy"
    ).reset_index()
    logger.info(table_text(summary, f"[{name}] concept-vector accuracy"))


def main(params: ConceptVectorAccuracyMlpParameters) -> None:
    """MLP Clever Hans stage: concept-vector accuracy on clean, stamped and swapped test sets."""
    logger.info(f"device: {DEVICE}")
    for name in params.experiment_names():
        logger.info(f"=== [{name}] concept-vector accuracy ===")
        evaluate_concept(name, params)


class ConceptVectorAccuracyMlpStage(Stage[ConceptVectorAccuracyMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(ConceptVectorAccuracyMlpStage)
