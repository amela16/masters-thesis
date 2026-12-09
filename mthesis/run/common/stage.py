"""A pipeline stage: typed parameters, a cached run, and a result naming what it wrote."""

import hashlib
import time
from abc import ABC, abstractmethod
from enum import StrEnum
from pathlib import Path

from loguru import logger
from pydantic import BaseModel, ConfigDict, FilePath, NonNegativeFloat, ValidationError

from mthesis.run.common.cli import CliParameters

CACHE_DIR_NAME = ".stage_cache"


class EndState(StrEnum):
    SUCCESS = "SUCCESS"
    EXCEPTION = "EXCEPTION"


class ExceptionMessage(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)  # Required for Exception
    state: EndState = EndState.EXCEPTION
    exception: Exception
    message: str


class SuccessMessage(BaseModel):
    state: EndState = EndState.SUCCESS
    message: str


class StageResult(BaseModel):
    file_paths: list[FilePath]
    message: ExceptionMessage | SuccessMessage
    runtime_s: NonNegativeFloat
    cached: bool = False

    @property
    def ok(self) -> bool:
        return self.message.state is EndState.SUCCESS


class StageParameters(CliParameters):
    overwrite: bool = False
    """Rerun even when a cached result for these parameters exists."""

    def cache_key(self) -> str:
        """Hash of every parameter that shapes the outputs."""
        dump = self.model_dump_json(exclude={"overwrite"})
        return hashlib.sha256(dump.encode()).hexdigest()[:16]


class Stage[P: StageParameters](BaseModel, ABC):
    params: P

    @classmethod
    def parameters_type(cls) -> type[P]:
        return cls.model_fields["params"].annotation  # type: ignore[return-value]

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def id(self) -> str:
        return f"{self.name}-{self.params.cache_key()}"

    @abstractmethod
    def output_dir(self) -> Path:
        """Directory every file this stage writes lands under."""

    @abstractmethod
    def execute(self) -> None: ...

    def cache_path(self) -> Path:
        return self.output_dir() / CACHE_DIR_NAME / f"{self.id}.json"

    def run(self) -> StageResult:
        """Execute, or reuse the cached result when its files all still exist."""
        cached = None if self.params.overwrite else _load_result(self.cache_path())
        if cached is not None:
            logger.info(
                "{}: cached, skipping ({} files)", self.name, len(cached.file_paths)
            )
            return cached.model_copy(update={"cached": True})

        logger.info("{}: running", self.name)
        before = _mtimes(self.output_dir())
        clock = time.perf_counter()
        try:
            self.execute()
        except Exception as error:
            logger.exception("{}: failed", self.name)
            message = ExceptionMessage(exception=error, message=str(error))
            return StageResult(
                file_paths=[], message=message, runtime_s=time.perf_counter() - clock
            )

        result = StageResult(
            file_paths=_files_written_since(self.output_dir(), before),
            message=SuccessMessage(message="done"),
            runtime_s=time.perf_counter() - clock,
        )
        self.cache_path().parent.mkdir(parents=True, exist_ok=True)
        self.cache_path().write_text(result.model_dump_json(indent=2))
        logger.info(
            "{}: done in {:.1f}s ({} files)",
            self.name,
            result.runtime_s,
            len(result.file_paths),
        )
        return result


def _load_result(path: Path) -> StageResult | None:
    """The cached result, or None when it is absent or names a file that is gone."""
    try:
        return StageResult.model_validate_json(path.read_text())
    except FileNotFoundError, ValidationError:
        return None


def _mtimes(root: Path) -> dict[Path, int]:
    """Nanosecond modification time of every file under ``root``, outside the cache."""
    if not root.exists():
        return {}
    return {
        path: path.stat().st_mtime_ns
        for path in root.rglob("*")
        if path.is_file() and CACHE_DIR_NAME not in path.parts
    }


def _files_written_since(root: Path, before: dict[Path, int]) -> list[Path]:
    """Files new or rewritten since the ``before`` snapshot; a start time would also catch the previous stage's last writes."""
    return sorted(
        path for path, mtime in _mtimes(root).items() if before.get(path) != mtime
    )
