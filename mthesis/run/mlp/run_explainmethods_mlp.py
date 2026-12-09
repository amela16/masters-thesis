"""Pipeline stage 5: explanation methods (integrated-gradients heatmaps).

Run after ``mthesis.run.mlp.run_metrics_mlp``. For every experiment, delegates to
:func:`mthesis.explainable.mlp_zero_or_one_explanations.run_mlp_explanations`
(the shared IG-heatmap / cosine-sim / faithfulness engine), writing per-run
heatmaps + aggregated CSVs under ``<run_dir>/explanations/``.
"""

from pathlib import Path

from loguru import logger
from pydantic import NonNegativeInt, PositiveInt

from mthesis.experiments.concepts import MLP_CONCEPTS as EXPERIMENTS
from mthesis.explainable.mlp_zero_or_one_explanations import run_mlp_explanations
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import MlpStageParameters
from mthesis.run.common.stage import Stage


class ExplainMethodsMlpParameters(MlpStageParameters):
    add_artifact: bool = False
    n_per_class: PositiveInt = 5
    ig_steps: PositiveInt = 128
    faith_steps: PositiveInt = 48
    """Occlusion fractions per deletion/insertion faithfulness curve."""
    runs: list[NonNegativeInt] | None = None
    """Run indices to explain (default: all runs in the config)."""


def main(params: ExplainMethodsMlpParameters) -> None:
    """MLP pipeline stage 5: explanation methods (IG heatmaps)."""
    logger.info(f"device: {DEVICE}")

    for name in params.experiment_names():
        logger.info(f"=== [{name}] explanations ===")
        run_mlp_explanations(
            params_json=params.params_path,
            experiment=EXPERIMENTS[name],
            device=DEVICE,
            ckpts_root=params.ckpts_root,
            n_per_class=params.n_per_class,
            ig_steps=params.ig_steps,
            faith_steps=params.faith_steps,
            runs=params.runs,
            add_artifact=params.add_artifact,
            arch=params.arch_key(),
        )


class ExplainMethodsMlpStage(Stage[ExplainMethodsMlpParameters]):
    def output_dir(self) -> Path:
        return self.params.output_dir()

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(ExplainMethodsMlpStage)
