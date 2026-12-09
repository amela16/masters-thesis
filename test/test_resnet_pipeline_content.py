"""Content-level regression test for the four ResNet pipeline stages.

Runs ``run_generate_activation_files_resnet`` -> ``run_train_cavs_affinemaps_resnet``
-> ``run_metrics_resnet`` -> ``run_explainmethods_resnet`` for real, on a
downscaled ResNet pair (:mod:`test.resnet_fixtures`) and a synthetic image
tree, then hashes every file the run produced and pins those hashes in a
golden file. A refactor that changes a single number in any output CSV/NPZ
changes that file's hash and fails the matching case here.

No cluster, no pretrained weights, no network access. From the repo root:

    pytest test/test_resnet_pipeline_content.py --record
    pytest test/test_resnet_pipeline_content.py
"""

import functools
import hashlib
from pathlib import Path

import pytest
import torch

import mthesis.run.run_stitching as stitching_mod
from test.artifact_digest import FileManifest, manifest_of
from test.golden_contract import GOLDEN_DIR, GoldenStore
from test.resnet_fixtures import SyntheticImagenet, pattern_image, tiny_load_resnet
from test.stable_numerics import use_stable_numerics

GOLDEN_PATH = GOLDEN_DIR / "resnet_pipeline_content.json"
VISION_MODEL = "resnet18"  # only used to resolve model *names*; weights are tiny
CUT_LAYER = 3
PARAMS_JSON = '{"extra_maps": {}}'  # skip the cond/random extras; keep the run small


@pytest.fixture
def resnet_env(tmp_path, monkeypatch):
    """Wire every stage module onto tmp-local activations/ckpts/images and a
    tiny ResNet pair instead of the cluster's.
    """
    use_stable_numerics(monkeypatch)
    imagenet = SyntheticImagenet(tmp_path / "imagenet")
    imagenet.build()
    activations_root = tmp_path / "temp"
    params_path = tmp_path / "params.json"
    params_path.write_text(PARAMS_JSON)

    import mthesis.run.config as config_mod
    import mthesis.run.resnet.run_explainmethods_resnet as explain_mod
    import mthesis.run.resnet.run_generate_activation_files_resnet as generate_mod
    import mthesis.run.resnet.run_metrics_resnet as metrics_mod
    import mthesis.run.resnet.run_train_cavs_affinemaps_resnet as cavs_mod
    from mthesis.models.vision_models.resnet import GARBAGE_TRUCK_WNID

    monkeypatch.setattr(config_mod, "get_git_root", lambda: tmp_path)

    monkeypatch.setattr(generate_mod, "ACTIVATIONS_ROOT_RESNET", activations_root)
    monkeypatch.setattr(generate_mod, "load_resnet", tiny_load_resnet)
    monkeypatch.setattr(generate_mod, "WATERMARK_PATH", imagenet.watermark_path)
    monkeypatch.setattr(generate_mod, "CV_TRAIN_DATA", imagenet.cv_train_dir)
    monkeypatch.setattr(
        generate_mod, "IMAGENET_TRAIN_DATA", imagenet.imagenet_train_dir
    )
    monkeypatch.setattr(generate_mod, "IMAGENET_VAL_DATA", imagenet.imagenet_val_dir)
    monkeypatch.setattr(
        generate_mod,
        "VAL_GARBAGE_TRUCK_DATA",
        imagenet.imagenet_val_dir / GARBAGE_TRUCK_WNID,
    )

    monkeypatch.setattr(cavs_mod, "ACTIVATIONS_ROOT_RESNET", activations_root)
    # The Pearson CSV's default path is bound at import time, so redirect the call.
    pearson_csv = tmp_path / "pearson_correlations.csv"
    monkeypatch.setattr(
        cavs_mod,
        "append_pearson_rows",
        functools.partial(cavs_mod.append_pearson_rows, csv_path=pearson_csv),
    )

    monkeypatch.setattr(metrics_mod, "ACTIVATIONS_ROOT_RESNET", activations_root)
    monkeypatch.setattr(metrics_mod, "load_resnet", tiny_load_resnet)
    monkeypatch.setattr(metrics_mod, "IMAGENET_VAL_DATA", imagenet.imagenet_val_dir)
    for name in ("compute_model_steering", "compute_source_model_steering"):
        monkeypatch.setattr(
            metrics_mod, name, functools.partial(getattr(metrics_mod, name), n_alphas=2)
        )

    monkeypatch.setattr(explain_mod, "load_resnet", tiny_load_resnet)
    monkeypatch.setattr(explain_mod, "WATERMARK_PATH", imagenet.watermark_path)
    monkeypatch.setattr(explain_mod, "CV_TRAIN_DATA", imagenet.cv_train_dir)
    # Shrink the explanation workload: fewer images, fewer IG/faithfulness steps.
    monkeypatch.setattr(explain_mod, "N_IMAGES", 2)
    monkeypatch.setattr(explain_mod, "IG_STEPS", 4)
    monkeypatch.setattr(explain_mod, "IG_CHUNK", 4)
    monkeypatch.setattr(explain_mod, "FAITH_STEPS", 4)
    monkeypatch.setattr(explain_mod, "FAITH_CELL", 8)

    return {
        "generate": generate_mod,
        "cavs": cavs_mod,
        "metrics": metrics_mod,
        "explain": explain_mod,
        "tmp": tmp_path,
        "activations_root": activations_root,
        "ckpts_root": tmp_path / "ckpts",
        "params_path": params_path,
    }


@pytest.fixture(scope="session")
def manifest_store(pytestconfig: pytest.Config):
    store = GoldenStore(
        GOLDEN_PATH,
        FileManifest,
        bool(pytestconfig.getoption("--record")),
        tolerant=True,
    )
    yield store
    store.flush()


@pytest.mark.xdist_group("resnet")
def test_resnet_stages_content(resnet_env, manifest_store, monkeypatch) -> None:
    torch.manual_seed(0)
    common = {
        "vision_model": VISION_MODEL,
        "cut_layer": CUT_LAYER,
        "clean_neg_frac": 1.0,
    }
    params_path = resnet_env["params_path"]
    generate, cavs = resnet_env["generate"], resnet_env["cavs"]
    metrics, explain = resnet_env["metrics"], resnet_env["explain"]

    generate_stage = generate.GenerateActivationsResnetStage(
        params=generate.GenerateActivationsResnetParameters(**common)
    )
    assert generate_stage.run().ok
    manifest_store.check(
        "generate-activations",
        manifest_of(resnet_env["activations_root"], resnet_env["tmp"]),
    )

    stages = [
        generate_stage,
        cavs.TrainCavsAffineMapsResnetStage(
            params=cavs.TrainCavsAffineMapsResnetParameters(
                **common, params_path=params_path
            )
        ),
        metrics.MetricsResnetStage(
            params=metrics.MetricsResnetParameters(**common, params_path=params_path)
        ),
        explain.ExplainMethodsResnetStage(
            params=explain.ExplainMethodsResnetParameters(
                **common, params_path=params_path, maps=["ls"], rules=["fwd"], refs=[]
            )
        ),
    ]
    assert all(stage.run().ok for stage in stages[1:])
    assert all(stage.run().cached for stage in stages)
    manifest_store.check(
        "ckpts-after-full-run",
        manifest_of(resnet_env["ckpts_root"], resnet_env["tmp"]),
    )

    # The standalone stitching run reproduces the metrics stage's table.
    pool_dir = resnet_env["ckpts_root"] / "resnet" / "cleanneg1"
    (run_dir,) = [d for d in pool_dir.iterdir() if d.is_dir()]
    expected = (run_dir / "stitching.csv").read_text()
    monkeypatch.setattr(stitching_mod, "load_resnet", tiny_load_resnet)
    stitching_mod.main(
        stitching_mod.StitchingParameters(
            mlp_roots=[],
            resnet_roots=[pool_dir],
            resnet_params=params_path,
            output_dir=resnet_env["tmp"] / "stitching",
        )
    )
    assert (run_dir / "stitching.csv").read_text() == expected
    assert (resnet_env["tmp"] / "stitching" / "stitching_resnet.csv").exists()


def _stat_snapshot(root: Path) -> dict[Path, tuple[int, str]]:
    """Modification time and content hash of every file under ``root``."""
    return {
        p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in root.rglob("*")
        if p.is_file()
    }


@pytest.mark.xdist_group("resnet")
def test_trucks_run_leaves_garbage_truck_outputs_alone(resnet_env) -> None:
    from mthesis.models.vision_models.resnet import (
        GARBAGE_TRUCK_WNID,
        TRUCK_CLASSES_WNID,
    )

    generate, cavs = resnet_env["generate"], resnet_env["cavs"]
    metrics, explain = resnet_env["metrics"], resnet_env["explain"]
    others = [w for _i, w in TRUCK_CLASSES_WNID.values() if w != GARBAGE_TRUCK_WNID]
    # 12 images per class, more than the 10 garbage-truck ones, to exercise the cap.
    for k, wnid in enumerate(others):
        for i in range(12):
            pattern_image(
                generate.IMAGENET_TRAIN_DATA / wnid / f"t_{i}.jpg",
                seed=400 + 20 * k + i,
            )

    def run(cv_classes: str) -> None:
        torch.manual_seed(0)
        common = {
            "vision_model": VISION_MODEL,
            "cut_layer": CUT_LAYER,
            "clean_neg_frac": 1.0,
            "cv_classes": cv_classes,
        }
        # model_files pins A_random to this file's extra_maps hash.
        params_path = Path("params/resnet/vary_data_fix_models.json")
        stages = [
            generate.GenerateActivationsResnetStage(
                params=generate.GenerateActivationsResnetParameters(**common)
            ),
            cavs.TrainCavsAffineMapsResnetStage(
                params=cavs.TrainCavsAffineMapsResnetParameters(
                    **common, params_path=params_path
                )
            ),
            metrics.MetricsResnetStage(
                params=metrics.MetricsResnetParameters(
                    **common, params_path=params_path
                )
            ),
            explain.ExplainMethodsResnetStage(
                params=explain.ExplainMethodsResnetParameters(
                    **common,
                    params_path=params_path,
                    maps=["ls"],
                    rules=["fwd"],
                    refs=[],
                )
            ),
        ]
        assert all(stage.run().ok for stage in stages)

    run("garbage_truck")
    # The A-map Pearson rows are keyed by model pair, not probe pool, by design.
    pearson_csv = resnet_env["tmp"] / "pearson_correlations.csv"
    before = {
        p: s for p, s in _stat_snapshot(resnet_env["tmp"]).items() if p != pearson_csv
    }
    run("trucks")
    after = _stat_snapshot(resnet_env["tmp"])
    assert {p: after.get(p) for p in before} == before

    cv_paths, split = generate.cv_paths_and_split("trucks")
    assert len(cv_paths) == 10 * (1 + len(others))
    assert split[:10].tolist() == generate.split_assignment(10, seed=0).tolist()
    val_paths, val_split = generate.val_paths_and_split("trucks")
    assert len(val_paths) == 2 * (1 + len(others))
    # One val and one test image per class: the split is stratified by class.
    assert val_split.reshape(-1, 2).sum(axis=1).tolist() == [3] * (1 + len(others))
    pool_dir = resnet_env["ckpts_root"] / "resnet" / "cleanneg1_trucks"
    (run_dir,) = [d for d in pool_dir.iterdir() if d.is_dir()]
    assert run_dir.name.endswith("_cleanneg1_trucks")
    assert (run_dir / "stitching.csv").exists()
