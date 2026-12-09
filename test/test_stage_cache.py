"""Stage.run caching: reuse a result while its files exist, rerun on overwrite or change."""

from pathlib import Path

import pytest

from mthesis.run import run_pipeline
from mthesis.run.common.cli import parse_overrides
from mthesis.run.common.stage import Stage, StageParameters, StageResult, SuccessMessage


class WriteParameters(StageParameters):
    root: Path
    text: str = "a"
    filename: str = "out.txt"


class WriteStage(Stage[WriteParameters]):
    """Writes ``text`` to ``root/<filename>``; the text 'fail' raises instead."""

    def output_dir(self) -> Path:
        return self.params.root

    def execute(self) -> None:
        if self.params.text == "fail":
            raise RuntimeError("asked to fail")
        self.params.root.mkdir(parents=True, exist_ok=True)
        (self.params.root / self.params.filename).write_text(self.params.text)


def run(root: Path, text: str = "a", overwrite: bool = False) -> StageResult:
    return WriteStage(
        params=WriteParameters(root=root, text=text, overwrite=overwrite)
    ).run()


def test_first_run_executes_and_records_its_files(tmp_path: Path) -> None:
    result = run(tmp_path)
    assert result.ok and not result.cached
    assert result.file_paths == [tmp_path / "out.txt"]


def test_second_run_is_cached(tmp_path: Path) -> None:
    run(tmp_path)
    (tmp_path / "out.txt").write_text("untouched by a cached run")
    result = run(tmp_path)
    assert result.cached
    assert (tmp_path / "out.txt").read_text() == "untouched by a cached run"


def test_overwrite_reruns(tmp_path: Path) -> None:
    run(tmp_path)
    (tmp_path / "out.txt").write_text("stale")
    result = run(tmp_path, overwrite=True)
    assert not result.cached
    assert result.file_paths == [tmp_path / "out.txt"]
    assert (tmp_path / "out.txt").read_text() == "a"


def test_back_to_back_stages_record_only_their_own_files(tmp_path: Path) -> None:
    run(tmp_path)
    second = WriteStage(
        params=WriteParameters(root=tmp_path, filename="next.txt")
    ).run()
    assert second.file_paths == [tmp_path / "next.txt"]


def test_deleted_output_reruns(tmp_path: Path) -> None:
    run(tmp_path)
    (tmp_path / "out.txt").unlink()
    assert not run(tmp_path).cached


def test_changed_parameters_rerun(tmp_path: Path) -> None:
    run(tmp_path)
    assert not run(tmp_path, text="b").cached
    assert run(tmp_path, text="a").cached


def test_failure_is_reported_and_not_cached(tmp_path: Path) -> None:
    result = run(tmp_path, text="fail")
    assert not result.ok
    assert not run(tmp_path, text="fail").cached


def test_pipeline_reruns_every_stage_after_a_fresh_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overwrites: list[bool] = []

    def stub_run(stage: Stage) -> StageResult:
        overwrites.append(stage.params.overwrite)
        # Only the second stage finds no cache.
        return StageResult(
            file_paths=[],
            message=SuccessMessage(message="stub"),
            runtime_s=0.0,
            cached=len(overwrites) != 2,
        )

    monkeypatch.setattr(Stage, "run", stub_run)
    run_pipeline.main(parse_overrides(run_pipeline.PipelineParameters, ["arch=mlp"]))
    assert overwrites == [False, False, True, True, True, True]
