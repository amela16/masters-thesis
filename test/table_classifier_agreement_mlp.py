r"""Per-image agreement between native and transferred MLP concept classifiers.

For every run under the given checkpoint roots, each classifier is applied to
the same images (pos|neg digits of the concept, i.e. the digits the probes were
trained on) and the share of images on which both make the same call is
reported:

  v_T     on target acts  vs  v_{fwd,geo}_<map>     on target acts
  vmean_T on target acts  vs  vmean_{fwd,geo}_<map> on target acts
  v_S     on source acts  vs  v_{fwd,geo}_<map>     on target acts
  vmean_S on source acts  vs  vmean_{fwd,geo}_<map> on target acts

plus the native pair (v_S vs v_T, vmean_S vs vmean_T) as the ceiling.

Thresholds: probes keep their trained bias. Diff-of-means vectors are stored
with b = 0, so they get the class midpoint of their own train split. A
transferred vector gets the bias that makes its logit equal to the source
classifier's at the source class midpoint pushed through the map, so only
source labels are used. For geo under an invertible map this is the pipeline's
b_geo. The pipeline's fwd bias (b_S unchanged) ignores the map's translation.

Needs the activation .h5 and probe .joblib files, so it runs where stages 1-3
ran (the cluster).
"""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel

from mthesis.config import Split
from mthesis.preprocess.load_activations import generate_binary_activations
from mthesis.transfer.concept_vectors import build_concept_vectors

DEFAULT_ROOTS = [Path("ckpts/mlp_idx2"), Path("ckpts/mlp_idx3")]
DEFAULT_VARIANTS = ["vary_data_fix_models", "vary_data_fix_models_idx3"]
SIDES = ("S", "T")


class RunConfig(BaseModel):
    """The fields of run_<i>_config.json this script needs."""

    run_idx: int
    src_layer_idx: int
    tgt_layer_idx: int
    experiment_name: str
    experiment_pos: list[int]
    experiment_neg: list[int]
    extra_maps: dict[str, dict[str, float | int | str]] = {}


@dataclass(frozen=True)
class Acts:
    X: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Row:
    arch: str
    layer: int
    concept: str
    run: int
    split: str
    reference: str
    map: str
    kind: str
    agreement: float
    acc_reference: float
    acc_transferred: float
    logit_r: float
    n: int


def arch_label(arch_dir: str) -> str:
    """mlp_64_32_16_robustness_mlp_64_32_16_robustness -> mlp_64_32_16."""
    return arch_dir.split("_mlp_")[0].removesuffix("_robustness")


def midpoint(acts: Acts) -> np.ndarray:
    return (acts.X[acts.y == 1].mean(0) + acts.X[acts.y == 0].mean(0)) / 2


def run_rows(run_dir: Path, arch: str, split: Split) -> list[Row]:
    cfg = RunConfig.model_validate_json(
        next(run_dir.glob("run_*_config.json")).read_text()
    )
    stem, s, t = f"run_{cfg.run_idx}", cfg.src_layer_idx, cfg.tgt_layer_idx
    pos, neg = set(cfg.experiment_pos), set(cfg.experiment_neg)
    layer = {"S": s, "T": t}
    h5 = {"S": f"{stem}_source_idx{s}.h5", "T": f"{stem}_target_idx{t}.h5"}

    def load(side: str, sp: Split) -> Acts:
        X, y, _ = generate_binary_activations(
            pos, neg, run_dir / h5[side], sp, layer[side]
        )
        return Acts(X.astype(np.float64), y)

    def map_path(name: str) -> Path:
        return run_dir / f"{stem}_A_{name}_idx{s}_to_idx{t}.npz"

    maps = ["ortho", "ls", *cfg.extra_maps]
    cv = build_concept_vectors(
        src_clf_path=run_dir / f"{stem}_source_{cfg.experiment_name}.joblib",
        tgt_clf_path=run_dir / f"{stem}_target_{cfg.experiment_name}.joblib",
        A_ortho_path=map_path("ortho"),
        A_ls_path=map_path("ls"),
        device=torch.device("cpu"),
        src_vmean_path=run_dir / f"{stem}_source_vmean.npz",
        tgt_vmean_path=run_dir / f"{stem}_target_vmean.npz",
        extra_map_paths={name: map_path(name) for name in cfg.extra_maps},
    )
    acts = {side: load(side, split) for side in SIDES}
    if not np.array_equal(acts["S"].y, acts["T"].y):
        raise ValueError(f"{run_dir}: source and target rows differ")
    y = acts["T"].y
    mid = {side: midpoint(load(side, "train")) for side in SIDES}

    def vec(name: str) -> np.ndarray:
        return cv[name][0].ravel().astype(np.float64)

    def native_bias(vector: str, side: str) -> float:
        # vmean is stored with b = 0, which is no decision threshold.
        if vector == "vmean":
            return -float(vec(f"vmean_{side}") @ mid[side])
        return float(cv[f"v_{side}"][1][0])

    def row(
        ref: np.ndarray, other: np.ndarray, reference: str, name: str, kind: str
    ) -> Row:
        p_ref, p_other = ref > 0, other > 0
        return Row(
            arch=arch,
            layer=s,
            concept=cfg.experiment_name,
            run=cfg.run_idx,
            split=split,
            reference=reference,
            map=name,
            kind=kind,
            agreement=float((p_ref == p_other).mean()),
            acc_reference=float((p_ref == y).mean()),
            acc_transferred=float((p_other == y).mean()),
            logit_r=float(np.corrcoef(ref, other)[0, 1]),
            n=len(y),
        )

    rows = []
    for vector in ("v", "vmean"):
        logit = {
            side: acts[side].X @ vec(f"{vector}_{side}") + native_bias(vector, side)
            for side in SIDES
        }
        anchor = vec(f"{vector}_S") @ mid["S"] + native_bias(vector, "S")
        transferred = {}
        for name in maps:
            A = np.load(map_path(name))
            mid_pushed = A["A"] @ mid["S"] + A["b"]
            for kind in ("fwd", "geo"):
                v_tr = vec(f"{vector}_{kind}_{name}")
                transferred[name, kind] = (
                    acts["T"].X @ v_tr + anchor - v_tr @ mid_pushed
                )
        for side in SIDES:
            ref = f"{vector}_{side}"
            other_side = "T" if side == "S" else "S"
            rows.append(row(logit[side], logit[other_side], ref, "native", "native"))
            rows += [
                row(logit[side], other, ref, name, kind)
                for (name, kind), other in transferred.items()
            ]
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Median [min] agreement over archs x runs, one column per layer."""
    stats = df.groupby(["concept", "reference", "map", "kind", "layer"], sort=False)[
        "agreement"
    ].agg(["median", "min", "count"])
    cells = stats.apply(
        lambda r: f"{r['median']:.3f} [{r['min']:.3f}] n={int(r['count'])}", axis=1
    )
    return cells.unstack("layer")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-image agreement of native and transferred MLP classifiers."
    )
    parser.add_argument("roots", nargs="*", type=Path, default=DEFAULT_ROOTS)
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--out", type=Path, default=Path("ckpts/mlp_classifier_agreement")
    )
    args = parser.parse_args()

    run_dirs = sorted(
        cfg.parent
        for root in args.roots
        for cfg in root.glob("*/*/*/run_*/run_*_config.json")
        # _normalized runs predate the model_digits change and the current maps.
        if cfg.parents[1].name in args.variants
        and not cfg.parents[3].name.endswith("_normalized")
    )
    if not run_dirs:
        raise SystemExit(f"No runs under {[str(r) for r in args.roots]}")
    rows = [
        row
        for run_dir in run_dirs
        for row in run_rows(run_dir, arch_label(run_dir.parents[2].name), args.split)
    ]
    df = pd.DataFrame([asdict(r) for r in rows])
    summary = summarize(df)

    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / f"agreement_{args.split}.csv", index=False)
    summary.to_csv(args.out / f"agreement_{args.split}_summary.csv")
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(summary)


if __name__ == "__main__":
    main()
