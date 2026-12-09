"""Golden-file tests pinning mthesis.run.run_pipeline's observable behaviour.

Two contracts are recorded per parameter combination:

* orchestration: the stages the pipeline runs, in order, with their exact
  parameters, plus its stdout, stderr and exit code.
* paths: the checkpoint and activation paths the stages derive from the same
  arguments, so a refactor cannot silently relocate an artifact.

Stage.run is stubbed, so nothing is computed and no cluster data is
needed. From the repo root:

    pytest test/test_pipeline_contract.py --record   # before refactoring
    pytest test/test_pipeline_contract.py            # after every step

--record merges into the existing golden file, so a filtered run updates only
the cases it ran. Delete the file to drop stale entries.
"""

import io
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import pytest
import torch
from loguru import logger
from pydantic import BaseModel, ConfigDict

from mthesis.experiments.concepts import MLP_CONCEPTS
from mthesis.models.vision_models.resnet import load_vision_model_config
from mthesis.run import run_pipeline
from mthesis.run.common.cli import run_cli
from mthesis.run.common.stage import (
    ExceptionMessage,
    Stage,
    StageResult,
    SuccessMessage,
)
from mthesis.run.config import (
    ACTIVATIONS_ROOT_RESNET,
    ProbePool,
    activation_files,
    ckpts_output_dir,
    extra_map_files,
    extra_maps_signature,
    load_extra_map_specs,
    model_files,
)
from mthesis.utils.params_io import load_params_from_json
from mthesis.utils.paths import get_git_root, get_run_paths, mlp_arch_key
from test.golden_contract import GOLDEN_DIR, GoldenStore

ORCHESTRATION_GOLDEN = GOLDEN_DIR / "pipeline_orchestration.json"
PATHS_GOLDEN = GOLDEN_DIR / "pipeline_paths.json"
REPO_ROOT = get_git_root()
PROG = "run_pipeline.py"
MLP_PARAMS = Path("params/mlp/vary_data_fix_models.json")
RESNET_PARAMS = Path("params/resnet/vary_data_fix_models.json")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Invocation(Frozen):
    """One command line to record, as given to mthesis.run.run_pipeline."""

    name: str
    argv: tuple[str, ...]
    # Stage module whose stubbed run fails.
    fail_at: str | None = None


class StageCall(Frozen):
    stage: str
    params: dict[str, Any]


class Orchestration(Frozen):
    name: str
    argv: tuple[str, ...]
    exit_code: int
    stages: tuple[StageCall, ...]
    stdout: tuple[str, ...]
    stderr: tuple[str, ...]


class PathCase(Frozen):
    name: str
    paths: dict[str, str]


@pytest.fixture(scope="session")
def orchestrations(pytestconfig: pytest.Config) -> Iterator[GoldenStore[Orchestration]]:
    store = GoldenStore(
        ORCHESTRATION_GOLDEN, Orchestration, bool(pytestconfig.getoption("--record"))
    )
    yield store
    store.flush()


@pytest.fixture(scope="session")
def paths_store(pytestconfig: pytest.Config) -> Iterator[GoldenStore[PathCase]]:
    store = GoldenStore(
        PATHS_GOLDEN, PathCase, bool(pytestconfig.getoption("--record"))
    )
    yield store
    store.flush()


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------
def _normalize(text: str) -> str:
    """Strip the machine-specific interpreter and repo-root prefixes."""
    return text.replace(sys.executable, "python").replace(str(REPO_ROOT), "<repo>")


def _lines(text: str) -> tuple[str, ...]:
    return tuple(_normalize(text).splitlines())


def _error_lines(text: str) -> tuple[str, ...]:
    """Drop traceback frames and pydantic doc URLs, which shift with unrelated edits and versions."""
    return tuple(
        line
        for line in _lines(text)
        if not line.startswith(("Traceback", "  File ", "    "))
    )


@contextmanager
def _stub_stages(fail_at: str | None) -> Iterator[list[Stage]]:
    """Collect the stages instead of running them; each reports a cache hit. Logging is off."""
    calls: list[Stage] = []

    def run(stage: Stage) -> StageResult:
        calls.append(stage)
        error = RuntimeError("stub failure")
        failed = type(stage).__module__ == fail_at
        message = (
            ExceptionMessage(exception=error, message=str(error))
            if failed
            else SuccessMessage(message="stub")
        )
        return StageResult(file_paths=[], message=message, runtime_s=0.0, cached=True)

    # Logs carry timestamps; the contract is the stages, exit code and errors.
    logger.disable("mthesis")
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Stage, "run", run)
            yield calls
    finally:
        logger.enable("mthesis")


@contextmanager
def _pinned_cli(argv: tuple[str, ...]) -> Iterator[None]:
    """Hand ``argv`` to hydra the way a command line would."""
    old_argv = sys.argv
    sys.argv = [PROG, *argv]
    try:
        yield
    finally:
        sys.argv = old_argv


def _exit_code(stop: SystemExit, stderr: io.StringIO) -> int:
    """Mirror the interpreter: a string exit code is printed and exits 1."""
    if stop.code is None:
        return 0
    if isinstance(stop.code, str):
        print(stop.code, file=stderr)
        return 1
    return stop.code


def record_invocation(invocation: Invocation) -> Orchestration:
    out, err = io.StringIO(), io.StringIO()
    exit_code = 0
    with _pinned_cli(invocation.argv), _stub_stages(invocation.fail_at) as calls:
        with redirect_stdout(out), redirect_stderr(err):
            try:
                run_cli(run_pipeline.main, run_pipeline.PipelineParameters)
            except SystemExit as stop:
                exit_code = _exit_code(stop, err)
    return Orchestration(
        name=invocation.name,
        argv=invocation.argv,
        exit_code=exit_code,
        stages=tuple(
            StageCall(stage=stage.name, params=stage.params.model_dump(mode="json"))
            for stage in calls
        ),
        stdout=_lines(out.getvalue()),
        stderr=_error_lines(err.getvalue()),
    )


def resnet_path_case(
    name: str,
    vision_model: str = "resnet18",
    cut_layer: int = 3,
    probe_pool: ProbePool = "coverage",
    clean_neg_frac: float = 1.0,
    eval_probe_pool: ProbePool | None = None,
    eval_clean_neg_frac: float | None = None,
    normalize_a: bool = False,
    params: Path = RESNET_PARAMS,
) -> PathCase:
    """Every path the ResNet stages derive from one parameter combination."""
    cfg = load_vision_model_config(vision_model)
    src, tgt = cfg["source"]["model_name"], cfg["target"]["model_name"]
    output_dir = ckpts_output_dir(
        src_model=src,
        tgt_model=tgt,
        src_idx=cut_layer,
        tgt_idx=cut_layer,
        normalized=normalize_a,
        clean_neg_frac=clean_neg_frac,
        probe_pool=probe_pool,
    )
    specs = load_extra_map_specs(params)
    paths: dict[str, object] = {
        **activation_files(
            activation_root=ACTIVATIONS_ROOT_RESNET,
            src_model=src,
            tgt_model=tgt,
            src_idx=cut_layer,
            tgt_idx=cut_layer,
            clean_neg_frac=clean_neg_frac,
            probe_pool=probe_pool,
            eval_clean_neg_frac=eval_clean_neg_frac,
            eval_probe_pool=eval_probe_pool,
        ),
        **model_files(output_dir),
        **extra_map_files(output_dir, specs),
        "extra_maps_signature": extra_maps_signature(specs),
        "output_dir": output_dir,
    }
    return PathCase(
        name=name, paths={k: _normalize(str(v)) for k, v in sorted(paths.items())}
    )


def mlp_path_case(
    name: str,
    concept: str = "zero_vs_one",
    src_arch: str = "mlp_128_64_32",
    tgt_arch: str = "mlp_128_64_32",
    normalize_a: bool = False,
    run_idx: int = 0,
    params: Path = MLP_PARAMS,
) -> PathCase:
    """Every path one MLP run's artifacts are written to."""
    loaded = load_params_from_json(
        params, device=torch.device("cpu"), experiment=MLP_CONCEPTS[concept]
    )
    arch = mlp_arch_key(src_arch, tgt_arch, normalized=normalize_a)
    paths = get_run_paths(loaded, arch, run_idx, Path("ckpts"))
    return PathCase(
        name=name, paths={k: _normalize(str(v)) for k, v in sorted(paths.items())}
    )


# ---------------------------------------------------------------------------
# Cases: the shortest command line that reaches each distinct behaviour.
# ---------------------------------------------------------------------------
def inv(name: str, *argv: str, fail_at: str | None = None) -> Invocation:
    return Invocation(name=name, argv=argv, fail_at=fail_at)


INVOCATIONS: tuple[Invocation, ...] = (
    # Every default resolved, every optional flag off.
    inv("mlp-defaults", "arch=mlp"),
    # Every MLP flag on at once: the src:tgt split, the add_artifact
    # exclusion for the two stages that reject it, and normalize_a.
    inv(
        "mlp-all-flags",
        "arch=mlp",
        "model_variant=mlp_64_32_16_robustness:mlp_256_128_64_robustness",
        "concept=zero_vs_one",
        "params_path=params/mlp/fix_data_vary_models.json",
        "add_artifact=true",
        "normalize_a=true",
    ),
    # only is a substring match, so this keeps two of the six stages.
    inv("mlp-only-metrics", "arch=mlp", "only=metrics"),
    inv("mlp-stage-failure", "arch=mlp", fail_at="mthesis.run.mlp.run_metrics_mlp"),
    inv("resnet-defaults", "arch=resnet"),
    # Every ResNet flag on at once: each stage receives only the subset it
    # accepts, so one run pins all four stages' argument lists.
    inv(
        "resnet-all-flags",
        "arch=resnet",
        "cut_layer=4",
        "normalize_a=true",
        "probe_pool=image",
        "clean_neg_frac=0.75",
        "eval_probe_pool=coverage",
        "eval_clean_neg_frac=1.0",
        "cv_classes=trucks",
        "steer_maps=[ls]",
        "explain_maps=[ls]",
        "explain_rules=[fwd]",
        "explain_refs=[tgt]",
        "alpha_max=149",
        "force_regen_a=true",
    ),
    # Rejected command lines, one per guard.
    inv("err-no-arch"),
    inv("err-bad-arch", "arch=cnn"),
    inv("err-bad-cut-layer", "arch=resnet", "cut_layer=5"),
    inv("err-bad-probe-pool", "arch=resnet", "probe_pool=token"),
    inv("err-concept-unknown-mlp", "arch=mlp", "concept=watermark"),
    inv("err-concept-all-resnet", "arch=resnet", "concept=all"),
    inv("err-clean-neg-frac-range", "arch=resnet", "clean_neg_frac=2"),
    inv("err-eval-clean-neg-frac-range", "arch=resnet", "eval_clean_neg_frac=2"),
    inv("err-force-regen-a-mlp", "arch=mlp", "force_regen_a=true"),
    inv("err-bad-cv-classes", "arch=resnet", "cv_classes=cars"),
    inv("err-cv-classes-mlp", "arch=mlp", "cv_classes=trucks"),
    inv("err-steer-maps-mlp", "arch=mlp", "steer_maps=[ls]"),
    inv("err-explain-maps-mlp", "arch=mlp", "explain_maps=[ls]"),
    inv("err-explain-rules-mlp", "arch=mlp", "explain_rules=[fwd]"),
    inv("err-explain-refs-mlp", "arch=mlp", "explain_refs=[src]"),
    inv("err-alpha-max-mlp", "arch=mlp", "alpha_max=1"),
    inv("err-alpha-max-not-positive", "arch=resnet", "alpha_max=0"),
    # One per clause of the pool-args guard.
    inv("err-clean-neg-frac-mlp", "arch=mlp", "clean_neg_frac=0"),
    inv("err-probe-pool-mlp", "arch=mlp", "probe_pool=image"),
    inv("err-eval-probe-pool-mlp", "arch=mlp", "eval_probe_pool=image"),
    inv("err-eval-clean-neg-frac-mlp", "arch=mlp", "eval_clean_neg_frac=0"),
    inv("err-only-no-match", "arch=mlp", "only=nope"),
    # Guard order: reordering the checks would change which message wins.
    inv("err-guard-order", "arch=mlp", "steer_maps=[ls]", "alpha_max=-1"),
)

PATH_CASES: tuple[PathCase, ...] = (
    resnet_path_case("resnet-defaults"),
    resnet_path_case("resnet-cut-layer-4", cut_layer=4),
    resnet_path_case("resnet-clean-neg-frac-0", clean_neg_frac=0.0),
    resnet_path_case("resnet-clean-neg-frac-half", clean_neg_frac=0.5),
    resnet_path_case("resnet-probe-pool-image", probe_pool="image"),
    resnet_path_case(
        "resnet-eval-pool-independent",
        probe_pool="image",
        eval_probe_pool="coverage",
        eval_clean_neg_frac=0.25,
    ),
    resnet_path_case("resnet-normalized", normalize_a=True),
    resnet_path_case("resnet-variant-resnet50", vision_model="resnet50"),
    resnet_path_case("resnet-variant-robustness", vision_model="resnet18_robustness"),
    mlp_path_case("mlp-run0"),
    mlp_path_case("mlp-run3", run_idx=3),
    mlp_path_case("mlp-loop-vs-noloop", concept="loop_vs_noloop"),
    mlp_path_case(
        "mlp-cross-arch-normalized",
        src_arch="mlp_64_32_16_robustness",
        tgt_arch="mlp_256_128_64_robustness",
        normalize_a=True,
    ),
    mlp_path_case(
        "mlp-fix-data-vary-models", params=Path("params/mlp/fix_data_vary_models.json")
    ),
)


@pytest.mark.parametrize("invocation", INVOCATIONS, ids=lambda i: i.name)
def test_orchestration(
    invocation: Invocation, orchestrations: GoldenStore[Orchestration]
) -> None:
    orchestrations.check(invocation.name, record_invocation(invocation))


@pytest.mark.parametrize("case", PATH_CASES, ids=lambda c: c.name)
def test_paths(case: PathCase, paths_store: GoldenStore[PathCase]) -> None:
    paths_store.check(case.name, case)
