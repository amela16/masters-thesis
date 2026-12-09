"""Heatmap similarities against a reference head, from saved heatmaps.npz.

run_explainmethods_resnet only writes src_vs_<head> (heatmap_cosine_sims.csv)
and run_shap_resnet / run_lrp_resnet write no scores at all. This computes the same four scores
(per-pixel and 16x16-pooled cosine and Spearman, identical to the pipeline)
with each reference head against every other head:

  --method ig    (explanations_<maps>/)
    tgt_cosinesims_heatmaps.csv   tgt_vs_<head>
    rand_cosinesims_heatmaps.csv  rand_vs_<head>
  --method shap  (shap_<maps>/)
    src_cosinesim_shap.csv        src_vs_<head>
    tgt_cosinesim_shap.csv        tgt_vs_<head>
    random_cosinesim_shap.csv     rand_vs_<head>
  --method lrp   (lrp_<maps>/)
    src_cosinesim_lrp.csv         src_vs_<head>
    tgt_cosinesim_lrp.csv         tgt_vs_<head>
    random_cosinesim_lrp.csv      rand_vs_<head>

<head> runs over src, tgt, rand, identity, fwd_<map>, geo_<map> -- whatever
the npz holds. The CSVs are written next to each heatmaps.npz, with the
columns of heatmap_cosine_sims.csv.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from mthesis.explainable.heatmap_metrics import spearman_corr

DEFAULT_ROOT = "ckpts/resnet/cleanneg1"
MAPS = "ls-ortho-cond1-cond5-cond10-cond30"
EXPL_DIRS = {
    "ig": f"explanations_{MAPS}",
    "shap": f"shap_{MAPS}",
    "lrp": f"lrp_{MAPS}",
}
# reference head -> output CSV, per method; the keys are the default references
CSV_NAMES = {
    "ig": {
        "tgt": "tgt_cosinesims_heatmaps.csv",
        "rand": "rand_cosinesims_heatmaps.csv",
    },
    "shap": {
        "src": "src_cosinesim_shap.csv",
        "tgt": "tgt_cosinesim_shap.csv",
        "rand": "random_cosinesim_shap.csv",
    },
    "lrp": {
        "src": "src_cosinesim_lrp.csv",
        "tgt": "tgt_cosinesim_lrp.csv",
        "rand": "random_cosinesim_lrp.csv",
    },
}
FAMILIES = ["v", "vmean"]
POOL = 16  # avg-pool kernel of the pooled scores (POOL in run_explainmethods_resnet)
COS_COLS = [
    "family",
    "img_idx",
    "variant",
    "pair",
    "cosine_sim",
    "cosine_sim_pooled",
    "spearman",
    "spearman_pooled",
]


def _pooled(hm: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(hm[None, None], kernel_size=POOL)[0, 0]


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()


def reference_sims(data, family: str, ref: str) -> pd.DataFrame:
    """<ref>_vs_<head> scores for every image row and every other saved head."""
    heads = [k.removeprefix("heatmap_") for k in data.files if k.startswith("heatmap_")]
    if ref not in heads:
        raise KeyError(f"no heatmap_{ref} in npz (heads: {heads})")
    others = [h for h in heads if h != ref]
    maps = {h: torch.from_numpy(data[f"heatmap_{h}"]) for h in heads}

    rows = []
    for i, (img_id, variant) in enumerate(
        zip(data["img_ids"], data["variants"], strict=True)
    ):
        h_ref = maps[ref][i]
        h_ref_pooled = _pooled(h_ref)
        for name in others:
            h_other = maps[name][i]
            h_other_pooled = _pooled(h_other)
            rows.append(
                {
                    "family": family,
                    "img_idx": int(img_id),
                    "variant": str(variant),
                    "pair": f"{ref}_vs_{name}",
                    "cosine_sim": _cosine(h_ref, h_other),
                    "cosine_sim_pooled": _cosine(h_ref_pooled, h_other_pooled),
                    "spearman": spearman_corr(h_ref, h_other),
                    "spearman_pooled": spearman_corr(h_ref_pooled, h_other_pooled),
                }
            )
    return pd.DataFrame(rows, columns=COS_COLS)


def process_npz(path: str, csv_names: dict[str, str]) -> None:
    family = os.path.basename(os.path.dirname(path))
    data = np.load(path)
    for ref, csv_name in csv_names.items():
        df = reference_sims(data, family, ref)
        out = os.path.join(os.path.dirname(path), csv_name)
        df.to_csv(out, index=False)
        summary = df.groupby("pair", sort=False)[
            ["cosine_sim", "cosine_sim_pooled"]
        ].mean()
        print(f"\n{out} ({len(df)} rows), mean over images:")
        print(summary.round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "npz",
        nargs="*",
        help="heatmaps.npz files; default: every run under --root/--expl-dir",
    )
    parser.add_argument("--method", choices=list(CSV_NAMES), default="ig")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--expl-dir", help="default: per --method")
    parser.add_argument("--families", nargs="+", default=FAMILIES)
    parser.add_argument("--refs", nargs="+", help="default: all of --method")
    args = parser.parse_args()

    names = CSV_NAMES[args.method]
    unknown = sorted(set(args.refs or []) - set(names))
    if unknown:
        parser.error(
            f"--refs {unknown} not in {list(names)} for --method {args.method}"
        )
    csv_names = {r: n for r, n in names.items() if r in (args.refs or names)}
    expl_dir = args.expl_dir or EXPL_DIRS[args.method]
    paths = args.npz or sorted(
        p
        for fam in args.families
        for p in glob.glob(os.path.join(args.root, "*", expl_dir, fam, "heatmaps.npz"))
    )
    if not paths:
        parser.error("no heatmaps.npz found")
    print(f"{len(paths)} heatmaps.npz file(s)")
    for path in paths:
        process_npz(path, csv_names)


if __name__ == "__main__":
    main()
