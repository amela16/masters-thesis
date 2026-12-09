from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from pydantic import Field
from torchvision.datasets.folder import default_loader

from mthesis.explainable.faithfulness import (
    faithfulness_curves,
    faithfulness_metrics,
    plot_faithfulness_curves,
    save_run_faithfulness,
    summarize_faithfulness,
)
from mthesis.explainable.heatmap_metrics import spearman_corr
from mthesis.explainable.mlp_zero_or_one_explanations import integrated_gradients
from mthesis.explainable.resnet_watermark_explanations import (
    StitchedResnetClassifier,
    heatmap_to_common_frame,
    image_to_common_frame,
    plot_heatmap_row,
    watermark_box_common,
    watermark_mass_fraction,
)
from mthesis.models.affine_mappings.specs import ExtraMapSpecs
from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    Transform,
    load_resnet,
    load_vision_model_config,
)
from mthesis.preprocess.apply_watermark import (
    apply_watermark,
    load_watermark,
    stamp_args,
)
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.parameters import ResnetStageParameters, UnitFloat
from mthesis.run.common.stage import Stage
from mthesis.run.config import (
    check_files_exist,
    ckpts_output_dir,
    extra_map_files,
    load_extra_map_specs,
    model_files,
    split_assignment,
)
from mthesis.transfer.concept_vectors import build_concept_vectors, random_probe_like
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track
from mthesis.utils.save import save_table
from mthesis.utils.tables import table_text

CV_TRAIN_DATA = Path("data/images/ImageNet/imagenet_train/nologo/n03417042")
CV_SPLIT_SEED = 0
RANDOM_BASELINE_SEED = 0
WATERMARK_PATH = (
    get_git_root()
    / "data"
    / "images"
    / "ImageNet"
    / "watermarks"
    / "watermark_garbagetruck.png"
)
WATERMARK_ARGS = stamp_args(scale=0.90, opacity=0.50, position="center", margin=0.00)
DEFAULT_PARAMS = Path("params/resnet/vary_data_fix_models.json")
VECTOR_FAMILIES = ("v", "vmean")
TransferRule = Literal["fwd", "geo"]
ReferenceHead = Literal["src", "tgt", "identity", "rand"]
FaithOrder = Literal["morf", "lerf", "random"]
TRANSFER_RULES: tuple[TransferRule, ...] = get_args(TransferRule)
REFERENCE_HEADS: tuple[ReferenceHead, ...] = get_args(ReferenceHead)

N_IMAGES = 20  # each clean and watermarked
IG_STEPS = 64
IG_CHUNK = (
    32  # interpolation points per IG forward/backward batch (memory bound at 224x224)
)
FAITH_STEPS = 24
FAITH_CELL = (
    16  # occlusion block side length; per-pixel removal is meaningless at 224x224
)
POOL = 16  # avg-pool kernel for the coarse (region-level) cosine similarity
TAU = 1.0  # soft-max-pooling temperature of the stitched heads (see StitchedResnetClassifier)

RANDOM_ORDER_SEED = (
    0  # faithfulness "random order" negative control (per image/variant)
)
FAITH_ORDERS: tuple[FaithOrder, ...] = ("morf", "random")
FAITH_COLS = [
    "family",
    "img_idx",
    "variant",
    "head",
    "order",
    "logit_full",
    "logit_base",
    "deletion_auc",
    "insertion_auc",
]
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
FOCUS_COLS = ["family", "img_idx", "variant", "head", "wm_mass_frac"]


def _cv_test_paths(n_images: int) -> list[Path]:
    """First ``n_images`` garbage-truck images from the CV split's held-out TEST fold."""
    cv_paths = list_class_image_paths(CV_TRAIN_DATA)
    split = split_assignment(len(cv_paths), seed=CV_SPLIT_SEED)
    test_paths = [p for p, s in zip(cv_paths, split, strict=False) if s == 2]
    if len(test_paths) < n_images:
        raise ValueError(
            f"Only {len(test_paths)} CV test images available under {CV_TRAIN_DATA}, "
            f"need {n_images}."
        )
    return test_paths[:n_images]


def _model_files(extra_map_specs: ExtraMapSpecs, output_dir: Path) -> dict[str, Path]:
    """Stage 2's outputs plus the identity baseline stage 3 writes as a side effect."""
    files = model_files(output_dir) | extra_map_files(output_dir, extra_map_specs)
    identity_path = output_dir / "A_identity.npz"
    if "identity" not in extra_map_specs and identity_path.exists():
        files["A_identity"] = identity_path
    return files


def build_stitched_heads(
    family: str,  # v (logistic probe direction), vmean (difference-of-means direction)
    concept_vectors: dict,
    src_model: torch.nn.Module,
    tgt_model: torch.nn.Module,
    map_names: list[str],
    cut_layer: str,
    device: torch.device,
    rand_seed: int,
    tau: float | None,
    rules: tuple[str, ...] = TRANSFER_RULES,
    refs: tuple[str, ...] = REFERENCE_HEADS,
) -> dict[str, StitchedResnetClassifier]:
    """One stitched classifier per concept vector of one family ('v' or 'vmean').
    head:   - src: concept vector on source model space
            - tgt: concept vector on target model space
            - fwd_<map>: src transferred with <map> using forward transfer rule
            - geo_<map>: src transferred with <map> using geometric transfer rule
            - identity: src concept vector used unchanged on target model space (A = I)
            - rand: random vector on target model space
    """

    def stitch(
        model: torch.nn.Module, v: np.ndarray, b: np.ndarray
    ) -> StitchedResnetClassifier:
        return StitchedResnetClassifier(model, cut_layer, v, b, device, tau)

    v_tgt, b_tgt = concept_vectors[f"{family}_T"]
    heads = {
        "src": stitch(src_model, *concept_vectors[f"{family}_S"]),
        "tgt": stitch(tgt_model, v_tgt, b_tgt),
        "identity": stitch(tgt_model, *concept_vectors[f"{family}_S"]),
    }
    for m in map_names:
        for rule in rules:
            heads[f"{rule}_{m}"] = stitch(
                tgt_model, *concept_vectors[f"{family}_{rule}_{m}"]
            )
    heads["rand"] = stitch(tgt_model, *random_probe_like(v_tgt, b_tgt, seed=rand_seed))
    return {
        name: h
        for name, h in heads.items()
        if name in refs or name.split("_")[0] in rules
    }


def _model_input(
    img: Image.Image, transform: Transform, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """(input tensor, black-image baseline) for one PIL image and model."""
    x = transform(img).unsqueeze(0).to(device)
    baseline = transform(Image.new("RGB", img.size, 0)).unsqueeze(0).to(device)
    return x, baseline


def _pooled(hm: torch.Tensor, pool: int = POOL) -> torch.Tensor:
    """Region-level view of a heatmap (avg-pool), for the coarse cosine."""
    return F.avg_pool2d(hm[None, None], kernel_size=pool)[0, 0]


def _random_heatmap(
    height: int, width: int, seed: int, device: torch.device
) -> torch.Tensor:
    """IID noise heatmap -- the 'random order' negative-control baseline."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(height, width, generator=gen).to(device)


def _order_attribution(
    order: FaithOrder, attr2d: torch.Tensor, rand_hm: torch.Tensor
) -> torch.Tensor:
    """Signed heatmap that reproduces one of the 3 orderings via
    faithfulness_curves' ranking (descending signed attribution).

    morf: the real IG heatmap, unchanged.
    lerf: the real heatmap negated -- reverses the ranking, so cells are
        removed lowest-to-highest relevance instead of highest-to-lowest.
    random: iid noise, uncorrelated with the real attribution.
    """
    match order:
        case "morf":
            return attr2d
        case "lerf":
            return -attr2d
        case "random":
            return rand_hm


def explain_family(
    family: str,
    heads: dict[str, StitchedResnetClassifier],
    src_transform: Transform,
    tgt_transform: Transform,
    base_paths: list[Path],
    watermark: Image.Image,
    device: torch.device,
    out_dir: Path,
) -> None:
    """IG heatmaps + cosine/spearman table + watermark focus + 3-order
    faithfulness curves, for one concept-vector family ('v' or 'vmean').
    src -> source ResNet
    tgt -> target ResNet
    fwd_* -> target ResNet
    geo_* -> target ResNet
    rand -> target ResNet

    positive -> pixel supports the concepts
    negative -> pixel works against the concept
    near zero -> little influence
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    head_names = list(
        heads
    )  # src, tgt, fwd_ls, geo_ls, fwd_ortho, geo_ortho, ... rand (only the requested rules)

    # result initialization
    inputs: list[np.ndarray] = []
    variants: list[str] = []
    img_ids: list[int] = []
    boxes: list[tuple[int, int, int, int]] = []
    heatmaps: dict[str, list[np.ndarray]] = {name: [] for name in head_names}
    faith_rows: list[dict] = []
    curve_keys = [f"{name}__{order}" for name in head_names for order in FAITH_ORDERS]
    del_curves: dict[str, list[np.ndarray]] = {k: [] for k in curve_keys}
    ins_curves: dict[str, list[np.ndarray]] = {k: [] for k in curve_keys}
    fractions = None
    max_gap = 0.0

    # loop over images
    for img_id, path in enumerate(track(base_paths, "Explaining images")):
        # image with and without watermark
        clean = default_loader(str(path))
        stamped = apply_watermark(clean, watermark, **vars(WATERMARK_ARGS))
        box = watermark_box_common(
            clean.width, clean.height, watermark, args=WATERMARK_ARGS
        )  # pixel coordinates occupied by the watermark

        # evaluate source image with and without watermark
        for variant, img in (("clean", clean), ("wm", stamped)):
            inputs.append(image_to_common_frame(img))
            variants.append(variant)
            img_ids.append(img_id)
            boxes.append(box)
            rand_hm: torch.Tensor | None = None

            # run every concept vector
            for name, head in heads.items():
                transform = src_transform if name == "src" else tgt_transform
                x, baseline = _model_input(
                    img, transform, device
                )  # x: actual image, baseline: black image
                # Compute Integrated Gradients
                attr, gap = integrated_gradients(
                    head, x, baseline, steps=IG_STEPS, chunk=IG_CHUNK
                )
                max_gap = max(max_gap, gap)
                attr2d = attr.sum(dim=0)  # input-tensor frame
                hm = heatmap_to_common_frame(attr2d, img.width, img.height, transform)
                heatmaps[name].append(hm.cpu().numpy())

                # generate random heatmap (all heads are tested against the same random image)
                if rand_hm is None:
                    seed = RANDOM_ORDER_SEED + 2 * img_id + (variant != "clean")
                    height, width = attr2d.shape
                    rand_hm = _random_heatmap(
                        height, width, seed=seed, device=attr2d.device
                    )

                for order in FAITH_ORDERS:
                    curves = faithfulness_curves(
                        head,
                        x,
                        baseline,
                        _order_attribution(order, attr2d, rand_hm),
                        n_steps=FAITH_STEPS,
                        cell=FAITH_CELL,
                        chunk=IG_CHUNK,
                    )
                    fractions = curves["fractions"].numpy()
                    key = f"{name}__{order}"
                    del_curves[key].append(curves["deletion"].numpy())
                    ins_curves[key].append(curves["insertion"].numpy())
                    faith_rows.append(
                        {
                            "family": family,
                            "img_idx": img_id,
                            "variant": variant,
                            "head": name,
                            "order": order,
                            **faithfulness_metrics(curves),
                        }
                    )

    heatmap_arrays = {name: np.stack(hms) for name, hms in heatmaps.items()}
    logger.info(f"[{family}] max IG completeness gap {max_gap:.4f}")

    np.savez(
        out_dir / "heatmaps.npz",
        images=np.stack(inputs),
        img_ids=np.array(img_ids),
        variants=np.array(variants),
        image_paths=np.array([str(p) for p in base_paths]),
        wm_boxes=np.array(boxes),
        **{f"heatmap_{name}": arr for name, arr in heatmap_arrays.items()},  # type: ignore
    )
    logger.info(f"[{family}] Saved heatmaps to {out_dir / 'heatmaps.npz'}")

    cos_rows: list[dict] = []
    focus_rows: list[dict] = []
    for i, (img_id, variant, box) in enumerate(
        zip(img_ids, variants, boxes, strict=False)
    ):
        # the src-vs-<head> similarity table needs the src head
        h_src = (
            torch.from_numpy(heatmap_arrays["src"][i])
            if "src" in heatmap_arrays
            else None
        )
        for name in head_names:
            hm = heatmap_arrays[name][i]
            focus_rows.append(
                {
                    "family": family,
                    "img_idx": img_id,
                    "variant": variant,
                    "head": name,
                    "wm_mass_frac": watermark_mass_fraction(hm, box),
                }
            )
            if h_src is None or name == "src":
                continue
            h_other = torch.from_numpy(hm)
            cos_rows.append(
                {
                    "family": family,
                    "img_idx": img_id,
                    "variant": variant,
                    "pair": f"src_vs_{name}",
                    "cosine_sim": F.cosine_similarity(
                        h_src.reshape(1, -1), h_other.reshape(1, -1)
                    ).item(),
                    "cosine_sim_pooled": F.cosine_similarity(
                        _pooled(h_src).reshape(1, -1), _pooled(h_other).reshape(1, -1)
                    ).item(),
                    "spearman": spearman_corr(h_src, h_other),
                    "spearman_pooled": spearman_corr(_pooled(h_src), _pooled(h_other)),
                }
            )
        plot_heatmap_row(
            image=inputs[i],
            heatmaps={name: heatmap_arrays[name][i] for name in head_names},
            title=f"[{family}] img {img_id} ({variant})",
            save_path=out_dir / f"img{img_id}_{variant}.png",
        )

    save_table(
        pd.DataFrame(cos_rows, columns=COS_COLS),
        out_dir / "heatmap_cosine_sims.csv",
        f"[{family}] heatmap cosine sims",
    )
    save_table(
        pd.DataFrame(focus_rows, columns=FOCUS_COLS),
        out_dir / "watermark_focus.csv",
        f"[{family}] watermark focus",
    )
    save_run_faithfulness(
        out_dir,
        faith_rows,
        FAITH_COLS,
        fractions,  # type: ignore
        del_curves,
        ins_curves,  # type: ignore
    )  # type: ignore
    plot_faithfulness_curves(out_dir / "faithfulness_curves.npz", out_dir)

    faith_df = pd.DataFrame(faith_rows, columns=FAITH_COLS)
    faith_summary = summarize_faithfulness(faith_df, ["head", "order", "variant"])
    save_table(
        faith_summary,
        out_dir / "faithfulness_summary.csv",
        f"[{family}] faithfulness summary",
    )
    logger.info(table_text(faith_summary, f"[{family}] faithfulness summary"))


class ExplainMethodsResnetParameters(ResnetStageParameters):
    params_path: Path = DEFAULT_PARAMS
    normalize_a: bool = False
    clean_neg_frac: UnitFloat = 1.0
    maps: list[str] | None = None
    """Map names to explain (default: every fitted map). Output then goes to explanations_<maps>/."""
    rules: list[TransferRule] = Field(default=list(TRANSFER_RULES), min_length=1)
    refs: list[ReferenceHead] = list(REFERENCE_HEADS)
    """Reference heads explained next to the transferred ones; [] for none."""


def main(params: ExplainMethodsResnetParameters) -> None:
    """ResNet pipeline stage 4: explanation methods."""
    refs = tuple(params.refs)
    rules = tuple(params.rules)

    device = DEVICE
    cut_layer = CUT_LAYER_BY_IDX[
        params.cut_layer
    ]  # source and target cut at the same stage

    # load source and target model, watermark
    cfg = load_vision_model_config(params.vision_model)
    source_model = cfg["source"]["model_name"]
    target_model = cfg["target"]["model_name"]
    src_model, src_transform = load_resnet(source_model, device)
    tgt_model, tgt_transform = load_resnet(target_model, device)
    watermark = load_watermark(WATERMARK_PATH)

    logger.info(f"source model: {source_model}, target model: {target_model}")
    output_dir = ckpts_output_dir(
        src_model=source_model,
        tgt_model=target_model,
        src_idx=params.cut_layer,
        tgt_idx=params.cut_layer,
        normalized=params.normalize_a,
        clean_neg_frac=params.clean_neg_frac,
        probe_pool=params.probe_pool,
        cv_classes=params.cv_classes,
    )

    # load affine mappings
    extra_map_specs = load_extra_map_specs(params.params_path)
    files = _model_files(extra_map_specs, output_dir)
    check_files_exist(
        files,
        produced_by="the first three pipeline stages (A_identity.npz "
        "is only written as a side effect of run_metrics_resnet)",
    )

    extra_maps = {name: files[f"A_{name}"] for name in extra_map_specs}
    if "A_identity" in files:
        extra_maps["identity"] = files["A_identity"]
    map_names = ["ls", "ortho", *extra_maps.keys()]
    explanations_dir = output_dir / "explanations"
    if params.maps:
        selected = params.maps
        unknown = sorted(set(selected) - set(map_names))
        if unknown:
            raise SystemExit(
                f"maps: unknown map(s) {unknown}; fitted maps: {map_names}"
            )
        map_names = [m for m in map_names if m in selected]
        extra_maps = {m: path for m, path in extra_maps.items() if m in selected}
        explanations_dir = output_dir / f"explanations_{'-'.join(map_names)}"
    # A = I transfers v_S unchanged under both rules, so fwd_identity and
    # geo_identity would duplicate the identity reference head.
    if "identity" in refs and "identity" in map_names:
        logger.info("identity reference head is on: skipping the identity map heads")
        map_names = [m for m in map_names if m != "identity"]
        extra_maps.pop("identity", None)
    if set(rules) != set(TRANSFER_RULES):
        suffix = "-".join(rules)
        explanations_dir = explanations_dir.with_name(
            f"{explanations_dir.name}_{suffix}"
        )
    if set(refs) != set(REFERENCE_HEADS):
        suffix = "-".join(refs) or "norefs"
        explanations_dir = explanations_dir.with_name(
            f"{explanations_dir.name}_{suffix}"
        )

    # load concept vectors
    concept_vectors = build_concept_vectors(
        src_clf_path=files["source_clf"],
        tgt_clf_path=files["target_clf"],
        A_ortho_path=files["A_ortho"],
        A_ls_path=files["A_ls"],
        device=device,
        src_vmean_path=files["source_vmean"],
        tgt_vmean_path=files["target_vmean"],
        extra_map_paths=extra_maps,
    )

    base_paths = _cv_test_paths(N_IMAGES)
    logger.info(
        f"Explaining {len(base_paths)} garbage-truck test images (clean + "
        f"watermarked) from {CV_TRAIN_DATA}"
    )

    for family in VECTOR_FAMILIES:
        logger.info(f"=== family={family} ===")
        # Source Concept Vector, Target Concept Vector, Transfered Concept vectors, random Target Vector
        heads = build_stitched_heads(
            family,
            concept_vectors,
            src_model,
            tgt_model,
            map_names,
            cut_layer=cut_layer,
            device=device,
            rand_seed=RANDOM_BASELINE_SEED,
            tau=TAU,
            rules=rules,
            refs=refs,
        )
        out_dir = explanations_dir / family
        explain_family(
            family,
            heads,
            src_transform,
            tgt_transform,
            base_paths,
            watermark,
            device,
            out_dir,
        )

    logger.info(f"Done. Explanation files written under {explanations_dir}")


class ExplainMethodsResnetStage(Stage[ExplainMethodsResnetParameters]):
    def output_dir(self) -> Path:
        return self.params.ckpts_dir(self.params.normalize_a)

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(ExplainMethodsResnetStage)
