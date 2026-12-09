"""Testbed:
- MLP
- ResNet

Same pipeline for each Testbed:
1. generate activations
2. fit CAVs/ Transfer map
3. metrics: ROC, Steering,
4. explanations
5. plots
"""

import sys
from pathlib import Path
from typing import Any, Literal, Self

from loguru import logger
from pydantic import PositiveFloat, model_validator

from mthesis.experiments.concepts import CONCEPTS_BY_ARCH
from mthesis.run.common.cli import run_cli
from mthesis.run.common.parameters import CutLayer, UnitFloat
from mthesis.run.common.stage import Stage, StageParameters
from mthesis.run.config import CvClasses, ProbePool
from mthesis.run.mlp.run_explainmethods_mlp import ExplainMethodsMlpStage
from mthesis.run.mlp.run_generate_activation_files_mlp import (
    GenerateActivationsMlpStage,
)
from mthesis.run.mlp.run_metrics_mlp import MetricsMlpStage
from mthesis.run.mlp.run_metrics_plots_mlp import MetricsPlotsMlpStage
from mthesis.run.mlp.run_train_cavs_affinemaps_mlp import TrainCavsAffineMapsMlpStage
from mthesis.run.mlp.run_train_mlp import TrainMlpStage
from mthesis.run.resnet.run_explainmethods_resnet import ExplainMethodsResnetStage
from mthesis.run.resnet.run_generate_activation_files_resnet import (
    GenerateActivationsResnetStage,
)
from mthesis.run.resnet.run_metrics_resnet import MetricsResnetStage
from mthesis.run.resnet.run_train_cavs_affinemaps_resnet import (
    TrainCavsAffineMapsResnetStage,
)

DEFAULT_VARIANT = {"mlp": "mlp_128_64_32", "resnet": "resnet18"}
DEFAULT_CONCEPT = {"mlp": "all", "resnet": "watermark"}
DEFAULT_PARAMS = {
    "mlp": "params/mlp/vary_data_fix_models.json",
    "resnet": "params/resnet/vary_data_fix_models.json",
}

MLP_STAGES: list[type[Stage]] = [
    TrainMlpStage,
    GenerateActivationsMlpStage,
    TrainCavsAffineMapsMlpStage,
    MetricsMlpStage,  # TODO: Unify with resnet
    ExplainMethodsMlpStage,  # TODO: Unify with resnet
    MetricsPlotsMlpStage,
]

RESNET_STAGES: list[type[Stage]] = [
    GenerateActivationsResnetStage,
    TrainCavsAffineMapsResnetStage,
    MetricsResnetStage,
    ExplainMethodsResnetStage,
]

RESNET_ONLY_FIELDS = (
    "probe_pool",
    "clean_neg_frac",
    "eval_probe_pool",
    "eval_clean_neg_frac",
    "cv_classes",
    "steer_maps",
    "explain_maps",
    "explain_rules",
    "explain_refs",
    "alpha_max",
    "force_regen_a",
)


class PipelineParameters(StageParameters):
    arch: Literal["mlp", "resnet"]
    model_variant: str | None = None
    """params/<arch>/vision_model/<name>.yaml (default per arch); MLP also accepts src:tgt."""
    concept: str | None = None
    """Concept name (see mthesis.experiments.concepts; default per arch); MLP also accepts 'all'."""
    params_path: Path | None = None
    """Config JSON (default per arch): seeds/layers for MLP, extra_maps hyperparameters for ResNet."""
    add_artifact: bool = False
    """MLP only."""
    cut_layer: CutLayer = 3
    """ResNet only: stage to cut source and graft onto target at. Baked into every activation/ckpts path,
    so runs at different cut layers never overwrite each other."""
    normalize_a: bool = False
    """Fit A on L2-row-normalized activations. Only the map-fitting stage changes; later stages just read
    the '..._normalized' ckpts subtree."""
    probe_pool: ProbePool = "coverage"
    """ResNet only: which concept the probe's two classes encode (see ResnetStageParameters)."""
    clean_neg_frac: UnitFloat | None = None
    """ResNet only, probe_pool coverage only: share of negatives drawn from the CLEAN image (default 1.0)."""
    eval_probe_pool: ProbePool | None = None
    """ResNet only: pool for the held-out eval activations (default: probe_pool). Give every probe variant
    the same eval pool so their ROC-AUCs stay comparable."""
    eval_clean_neg_frac: UnitFloat | None = None
    """ResNet only: clean-negative share for the eval activations (default: clean_neg_frac)."""
    cv_classes: CvClasses = "garbage_truck"
    """ResNet only: probe training and eval images from garbage truck alone or every truck class ('trucks')."""
    steer_maps: list[str] | None = None
    """ResNet only: maps whose transferred vectors get the causal alpha sweep (default: every fitted map).
    A long extra_maps list multiplies that sweep's cost; the detection tables cover every map anyway."""
    explain_maps: list[str] | None = None
    """ResNet only: maps the explain stage explains (default: every fitted map)."""
    explain_rules: list[str] | None = None
    """ResNet only: transfer rules (fwd, geo) the explain stage explains (default: both)."""
    explain_refs: list[str] | None = None
    """ResNet only: reference heads (src, tgt, identity, rand) explained next to the transferred ones;
    [] for none (default: all four)."""
    alpha_max: PositiveFloat | None = None
    """ResNet only: largest |alpha| of the target-model steering sweep (default: the stage's own)."""
    force_regen_a: bool = False
    """ResNet only: re-extract the A activations even when this node already holds a complete file."""
    only: str | None = None
    """Run only stages whose module name contains this substring."""

    @model_validator(mode="after")
    def _resolve(self) -> Self:
        self.model_variant = self.model_variant or DEFAULT_VARIANT[self.arch]
        self.concept = self.concept or DEFAULT_CONCEPT[self.arch]
        self.params_path = self.params_path or Path(DEFAULT_PARAMS[self.arch])
        valid = CONCEPTS_BY_ARCH[self.arch] + (("all",) if self.arch == "mlp" else ())
        if self.concept not in valid:
            raise ValueError(
                f"concept {self.concept!r} invalid for {self.arch}: {valid}"
            )
        if self.arch != "resnet":
            fields = type(self).model_fields
            set_fields = [
                f for f in RESNET_ONLY_FIELDS if getattr(self, f) != fields[f].default
            ]
            if set_fields:
                raise ValueError(f"ResNet only: {', '.join(set_fields)}")
        if not self.stages():
            raise ValueError(f"only {self.only!r} matches no {self.arch} stage")
        if self.clean_neg_frac is None:
            self.clean_neg_frac = 1.0
        return self

    def stages(self) -> list[type[Stage]]:
        """Stage types to run, in order."""
        stages = MLP_STAGES if self.arch == "mlp" else RESNET_STAGES
        return [s for s in stages if self.only is None or self.only in s.__module__]

    def stage_values(self) -> dict[str, Any]:
        """Every value a stage may take from this run, under the stage's field names."""
        if self.arch == "mlp":
            src_arch, _, tgt_arch = str(self.model_variant).partition(":")
            values: dict[str, Any] = {
                "params_path": self.params_path,
                "experiment": self.concept,
                "src_arch": src_arch,
                "tgt_arch": tgt_arch or src_arch,
                "add_artifact": self.add_artifact,
                "normalize_a": self.normalize_a,
            }
        else:
            values = {
                "vision_model": self.model_variant,
                "cut_layer": self.cut_layer,
                "params_path": self.params_path,
                "normalize_a": self.normalize_a,
                "probe_pool": self.probe_pool,
                "clean_neg_frac": self.clean_neg_frac,
                "eval_probe_pool": self.eval_probe_pool,
                "eval_clean_neg_frac": self.eval_clean_neg_frac,
                "cv_classes": self.cv_classes,
                "force_regen_a": self.force_regen_a,
                "steer_maps": self.steer_maps,
                "maps": self.explain_maps,
                "rules": self.explain_rules,
                "refs": self.explain_refs,
                "alpha_max": self.alpha_max,
            }
        return {k: v for k, v in values.items() if v is not None}


def build_stage(
    stage_type: type[Stage], params: PipelineParameters, overwrite: bool
) -> Stage:
    """The stage configured from the subset of the pipeline's values it declares."""
    parameters_type = stage_type.parameters_type()
    values = {
        k: v
        for k, v in params.stage_values().items()
        if k in parameters_type.model_fields
    }
    return stage_type(params=parameters_type(**values, overwrite=overwrite))


def main(params: PipelineParameters) -> None:
    """Run every selected stage of the ``params.arch`` pipeline in order."""
    stages = params.stages()
    overwrite = params.overwrite
    for i, stage_type in enumerate(stages, start=1):
        logger.info("[{}/{}] {}", i, len(stages), stage_type.__name__)
        result = build_stage(stage_type, params, overwrite).run()
        if not result.ok:
            sys.exit(f"Stage {stage_type.__name__} failed: {result.message.message}")
        # Fresh outputs make every later stage's cache stale.
        overwrite = overwrite or not result.cached
    logger.info("Pipeline done")


if __name__ == "__main__":
    run_cli(main, PipelineParameters)
