"""Parameters shared by the MLP stages and by the ResNet stages."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt, field_validator

from mthesis.experiments.concepts import MLP_CONCEPTS
from mthesis.models.vision_models.resnet import load_vision_model_config
from mthesis.run.common.cli import CliParameters
from mthesis.run.common.stage import StageParameters
from mthesis.run.config import CvClasses, ProbePool, ckpts_output_dir
from mthesis.utils.paths import mlp_arch_key

UnitFloat = Annotated[float, Field(ge=0.0, le=1.0)]
CutLayer = Literal[2, 3, 4]  # keys of CUT_LAYER_BY_IDX


class MlpStageParameters(StageParameters):
    params_path: Path = Path("params/mlp/vary_data_fix_models.json")
    """Params JSON (seeds, layer indices, extra_maps config)."""
    experiment: str = "all"
    """Binary concept to run (see mthesis.experiments.concepts), or 'all'."""
    src_arch: str = "mlp_128_64_32"
    """Source architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages."""
    tgt_arch: str = "mlp_128_64_32"
    """Target architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages."""
    ckpts_root: Path = Path("ckpts")
    normalize_a: bool = False
    """Fit A on L2-row-normalized activations; every stage then uses the '..._normalized' ckpts subtree."""

    @field_validator("experiment")
    @classmethod
    def _known_experiment(cls, experiment: str) -> str:
        if experiment != "all" and experiment not in MLP_CONCEPTS:
            raise ValueError(f"must be 'all' or one of {list(MLP_CONCEPTS)}")
        return experiment

    def experiment_names(self) -> list[str]:
        """The concepts this run covers."""
        return list(MLP_CONCEPTS) if self.experiment == "all" else [self.experiment]

    def arch_key(self) -> str:
        """The ckpts subtree name for this source/target pair."""
        return mlp_arch_key(self.src_arch, self.tgt_arch, normalized=self.normalize_a)

    def output_dir(self) -> Path:
        """Root of every file the MLP stages write for this source/target pair."""
        return self.ckpts_root / self.arch_key()


class CleanReferenceParameters(MlpStageParameters):
    """Stages that compare the Clever Hans MLPs with clean ones, which are read and never retrained."""

    params_path: Path = Path("params/mlp/clever_hans_idx2.json")
    clean_models_from: str = "ckpts/mlp_idx2/{pair}/{experiment}/vary_data_fix_models"
    """Run folder of the clean reference models; '{pair}' and '{experiment}' expand as in models_from."""
    runs: list[NonNegativeInt] | None = None
    """Run indices to evaluate (default: all runs in the config)."""

    def clean_run_dir(self, experiment: str, run_idx: int) -> Path:
        """Folder of the clean models of one run."""
        folder = self.clean_models_from.format(
            experiment=experiment, pair=Path(self.arch_key()).name
        )
        return Path(folder) / f"run_{run_idx}"


class ResnetStageParameters(StageParameters):
    vision_model: str = "resnet18"
    """Name of a params/resnet/vision_model/<name>.yaml file."""
    cut_layer: CutLayer = 3
    """ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path."""
    probe_pool: ProbePool = "coverage"
    """Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
    'image': random tokens of the stamped image vs random tokens of the clean image."""
    clean_neg_frac: UnitFloat = 0.0
    """probe_pool coverage only: share of negatives drawn from random positions of the CLEAN image
    instead of uncovered positions of the stamped image."""
    cv_classes: CvClasses = "garbage_truck"
    """ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
    'trucks' writes to '<pool>_trucks' activation files and ckpts folders."""

    def model_names(self) -> tuple[str, str]:
        """Source and target model names of vision_model."""
        cfg = load_vision_model_config(self.vision_model)
        return cfg["source"]["model_name"], cfg["target"]["model_name"]

    def ckpts_dir(self, normalized: bool) -> Path:
        """The ckpts subtree the probe/map stages share for this model pair and probe pool."""
        src_model, tgt_model = self.model_names()
        return ckpts_output_dir(
            src_model=src_model,
            tgt_model=tgt_model,
            src_idx=self.cut_layer,
            tgt_idx=self.cut_layer,
            normalized=normalized,
            clean_neg_frac=self.clean_neg_frac,
            probe_pool=self.probe_pool,
            cv_classes=self.cv_classes,
        )


class ResnetEvalStageParameters(ResnetStageParameters):
    eval_probe_pool: ProbePool | None = None
    """Pool of the held-out eval (val) activations (default: probe_pool). Share it across probe variants
    so their ROC-AUCs stay comparable."""
    eval_clean_neg_frac: UnitFloat | None = None
    """Clean-negative share of the eval activations (default: clean_neg_frac)."""


class ProbeSubtreeParameters(CliParameters):
    """The options that pick which fitted ResNet probe/map ckpts subtree an analysis reads."""

    cut_layer: CutLayer = 3
    """Layer the probes and maps were fitted at."""
    params: Path | None = None
    """extra_maps config JSON (default: params/resnet/vary_data_fix_models.json)."""
    normalize_a: bool = False
    """Read the '..._normalized' ckpts subtree."""
    probe_pool: ProbePool = "coverage"
    """Probe training pool; selects the ckpts subtree read."""
    clean_neg_frac: UnitFloat = 0.0
    """Clean-negative share of the probe pool (selects '_cleanneg<frac>')."""
