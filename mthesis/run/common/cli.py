"""Command-line entry points: hydra parses ``key=value`` overrides into a pydantic model."""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union, get_args, get_origin

import hydra
from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore
from loguru import logger
from omegaconf import MISSING, DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict
from pydantic.fields import FieldInfo

if TYPE_CHECKING:
    from mthesis.run.common.stage import Stage


class CliParameters(BaseModel):
    """Command-line parameters: unknown keys are errors and attribute docstrings become the --help text."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)


# Absolute, because hydra resolves relative paths as packages.
# The configs themselves live in the ConfigStore, not in this directory.
CONFIG_DIR = str(Path(__file__).parent)

# Runs log to stdout and write nothing next to the outputs the stages produce.
HYDRA_QUIET: dict[str, Any] = {
    "defaults": [
        "_self_",
        {"override hydra/job_logging": "none"},
        {"override hydra/hydra_logging": "none"},
    ],
    "hydra": {"output_subdir": None, "run": {"dir": "."}},
}


def _write_stdout(message: str) -> None:
    sys.stdout.write(message)


def configure_logging() -> None:
    """Timestamped INFO logs on stdout, where slurm's job log collects them."""
    logger.remove()
    # Looked up per message, so lines land above a rich progress bar, which swaps sys.stdout while drawn.
    # No diagnose: it would print the values of every frame's locals, tensors included.
    logger.add(
        _write_stdout,
        level="INFO",
        format="{time:HH:mm:ss} {level} {name} | {message}",
        diagnose=False,
    )


def _store_config(parameters_type: type[BaseModel]) -> str:
    """Register the model's defaults as a hydra config and return its name."""
    name = parameters_type.__name__
    defaults = parameters_type.model_construct().model_dump(mode="json", warnings=False)
    fields = {
        field: defaults.get(field, MISSING) for field in parameters_type.model_fields
    }
    hydra_config = {
        **HYDRA_QUIET["hydra"],
        "help": {"template": _help(parameters_type, defaults)},
    }
    ConfigStore.instance().store(
        name=name, node={**HYDRA_QUIET, "hydra": hydra_config, **fields}
    )
    return name


def _expected(annotation: object) -> str:
    """The values an annotation accepts, as a user would type them."""
    origin = get_origin(annotation)
    if origin is Literal:
        return "|".join(str(value) for value in get_args(annotation))
    if origin is Annotated:
        return _expected(get_args(annotation)[0])
    if origin in (Union, UnionType):
        return "|".join(
            _expected(arg) for arg in get_args(annotation) if arg is not NoneType
        )
    if origin is list:
        return f"[{_expected(get_args(annotation)[0])},...]"
    return getattr(annotation, "__name__", str(annotation))


def _help_entry(key: str, field: FieldInfo, defaults: dict[str, Any]) -> str:
    default = (
        f"default {json.dumps(defaults[key]).strip('"')}"
        if key in defaults
        else "required"
    )
    entry = f"  {key}=<{_expected(field.annotation)}>  ({default})"
    if field.description:
        entry += "\n      " + " ".join(field.description.split())
    return entry


def _help(parameters_type: type[BaseModel], defaults: dict[str, Any]) -> str:
    """Hydra's --help text: every key with the values it accepts, its default and its docstring."""
    entries = "\n".join(
        _help_entry(key, field, defaults)
        for key, field in parameters_type.model_fields.items()
    )
    text = f"Overrides, as key=value:\n\n{entries.replace('$', '$$')}\n\n"
    return (
        text
        + "Hydra flags: --cfg job prints the resolved config, --hydra-help lists the rest.\n"
    )


def _validate[P: BaseModel](parameters_type: type[P], config: DictConfig) -> P:
    # Hydra's own missing-value error names the key but not what it accepts.
    if missing := sorted(OmegaConf.missing_keys(config)):
        fields = parameters_type.model_fields
        required = " ".join(
            f"{key}=<{_expected(fields[key].annotation)}>" for key in missing
        )
        raise ValueError(
            f"Missing required overrides: {required} (--help lists every key)"
        )
    return parameters_type.model_validate(OmegaConf.to_container(config))


def parse_overrides[P: BaseModel](parameters_type: type[P], overrides: list[str]) -> P:
    """Compose hydra ``key=value`` overrides onto the model's defaults and validate."""
    with initialize_config_dir(config_dir=CONFIG_DIR):
        config = compose(
            config_name=_store_config(parameters_type), overrides=overrides
        )
    return _validate(parameters_type, config)


def run_cli[P: BaseModel](main: Callable[[P], None], parameters_type: type[P]) -> None:
    """Run ``main`` with parameters parsed by hydra from the command line."""

    @hydra.main(config_path=CONFIG_DIR, config_name=_store_config(parameters_type))
    def _run(config: DictConfig) -> None:
        configure_logging()
        main(_validate(parameters_type, config))

    _run()


def run_stage_cli(stage_type: type[Stage]) -> None:
    """Run one stage from the command line, exiting non-zero if it fails."""

    def main(params: BaseModel) -> None:
        if not stage_type(params=params).run().ok:
            sys.exit(1)

    run_cli(main, stage_type.parameters_type())
