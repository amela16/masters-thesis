"""RESNET_PREPROCESSING selects the shared tv transform and keeps its outputs apart."""

from pathlib import Path

import pytest

from mthesis.models.vision_models.resnet import PREPROCESSING_ENV, resnet_preprocessing
from mthesis.run.config import activation_files, ckpts_output_dir

PAIR = ("resnet18.a1_in1k", "resnet18.tv_in1k", 3, 3)


@pytest.mark.parametrize(
    ("value", "ckpts_root", "acts_suffix"),
    [
        (None, "resnet", ""),
        ("native", "resnet", ""),
        ("tv", "resnet_tvprep", "_tvprep"),
    ],
)
def test_paths_follow_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    ckpts_root: str,
    acts_suffix: str,
) -> None:
    if value is None:
        monkeypatch.delenv(PREPROCESSING_ENV, raising=False)
    else:
        monkeypatch.setenv(PREPROCESSING_ENV, value)
    ckpts = ckpts_output_dir(*PAIR, clean_neg_frac=1.0)
    acts = activation_files(Path("/temp"), *PAIR, clean_neg_frac=1.0)["source_A"]
    assert ckpts.parent.parent.name == ckpts_root
    assert acts.parent.name.endswith(f"src3_tgt3{acts_suffix}")


def test_unknown_preprocessing_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(PREPROCESSING_ENV, "a1")
    with pytest.raises(ValueError, match=PREPROCESSING_ENV):
        resnet_preprocessing()
