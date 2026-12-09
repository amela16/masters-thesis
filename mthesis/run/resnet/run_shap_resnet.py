"""GradientShap heatmaps of the stitched concept heads, same inputs as the IG stage."""

from pathlib import Path

import numpy as np
from loguru import logger
from torchvision.datasets.folder import default_loader

from mthesis.explainable.gradient_shap import gradient_shap
from mthesis.explainable.resnet_watermark_explanations import (
    StitchedResnetClassifier,
    heatmap_to_common_frame,
    image_to_common_frame,
    plot_heatmap_row,
    watermark_box_common,
)
from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    Transform,
    load_resnet,
    load_vision_model_config,
)
from mthesis.preprocess.apply_watermark import apply_watermark, load_watermark
from mthesis.run.common.cli import run_stage_cli
from mthesis.run.common.device import DEVICE
from mthesis.run.common.stage import Stage
from mthesis.run.config import check_files_exist, load_extra_map_specs
from mthesis.run.resnet.run_explainmethods_resnet import (
    CV_TRAIN_DATA,
    N_IMAGES,
    RANDOM_BASELINE_SEED,
    TAU,
    VECTOR_FAMILIES,
    WATERMARK_ARGS,
    WATERMARK_PATH,
    ExplainMethodsResnetParameters,
    _cv_test_paths,
    _model_files,
    _model_input,
    build_stitched_heads,
)
from mthesis.transfer.concept_vectors import build_concept_vectors
from mthesis.utils.progress import track

N_SAMPLES = 256
CHUNK = 32  # interpolation points per forward/backward batch (memory bound at 224x224)
DEFAULT_MAPS = ["ls", "ortho", "cond1", "cond5", "cond10", "cond30"]


class ShapResnetParameters(ExplainMethodsResnetParameters):
    maps: list[str] | None = DEFAULT_MAPS
    n_samples: int = N_SAMPLES
    """Noisy baseline/interpolation draws per image and head."""


def explain_family(
    family: str,
    heads: dict[str, StitchedResnetClassifier],
    src_transform: Transform,
    tgt_transform: Transform,
    base_paths: list[Path],
    n_samples: int,
    out_dir: Path,
) -> None:
    """Write heatmaps.npz and one png per clean/watermarked image."""
    out_dir.mkdir(parents=True, exist_ok=True)
    watermark = load_watermark(WATERMARK_PATH)
    images, variants, img_ids, boxes = [], [], [], []
    heatmaps: dict[str, list[np.ndarray]] = {name: [] for name in heads}
    max_gap = 0.0
    for img_id, path in enumerate(track(base_paths, f"SHAP {family}")):
        clean = default_loader(str(path))
        stamped = apply_watermark(clean, watermark, **vars(WATERMARK_ARGS))
        box = watermark_box_common(
            clean.width, clean.height, watermark, args=WATERMARK_ARGS
        )
        for variant, img in (("clean", clean), ("wm", stamped)):
            images.append(image_to_common_frame(img))
            variants.append(variant)
            img_ids.append(img_id)
            boxes.append(box)
            for name, head in heads.items():
                transform = src_transform if name == "src" else tgt_transform
                x, baseline = _model_input(img, transform, DEVICE)
                attr, gap = gradient_shap(
                    head,
                    x,
                    baseline,
                    n_samples,
                    CHUNK,
                    seed=2 * img_id + (variant != "clean"),
                )
                max_gap = max(max_gap, gap)
                hm = heatmap_to_common_frame(
                    attr.sum(dim=0), img.width, img.height, transform
                )
                heatmaps[name].append(hm.cpu().numpy())
            plot_heatmap_row(
                image=images[-1],
                heatmaps={name: hms[-1] for name, hms in heatmaps.items()},
                title=f"[{family}] img {img_id} ({variant})",
                save_path=out_dir / f"img{img_id}_{variant}.png",
            )
    logger.info(f"[{family}] max completeness gap {max_gap:.4f}")
    np.savez(
        out_dir / "heatmaps.npz",
        images=np.stack(images),
        img_ids=np.array(img_ids),
        variants=np.array(variants),
        image_paths=np.array([str(p) for p in base_paths]),
        wm_boxes=np.array(boxes),
        **{f"heatmap_{name}": np.stack(hms) for name, hms in heatmaps.items()},  # type: ignore
    )


def main(params: ShapResnetParameters) -> None:
    """Explain the IG stage's heads with GradientShap."""
    cut_layer = CUT_LAYER_BY_IDX[params.cut_layer]
    cfg = load_vision_model_config(params.vision_model)
    src_model, src_transform = load_resnet(cfg["source"]["model_name"], DEVICE)
    tgt_model, tgt_transform = load_resnet(cfg["target"]["model_name"], DEVICE)

    output_dir = params.ckpts_dir(params.normalize_a)
    specs = load_extra_map_specs(params.params_path)
    files = _model_files(specs, output_dir)
    check_files_exist(files, produced_by="the first three pipeline stages")
    map_names = ["ls", "ortho", *specs]
    unknown = sorted(set(params.maps or []) - set(map_names))
    if unknown:
        raise SystemExit(f"maps: unknown {unknown}; fitted maps: {map_names}")
    map_names = [m for m in map_names if m in (params.maps or map_names)]
    extra_maps = {m: files[f"A_{m}"] for m in map_names if m in specs}

    concept_vectors = build_concept_vectors(
        src_clf_path=files["source_clf"],
        tgt_clf_path=files["target_clf"],
        A_ortho_path=files["A_ortho"],
        A_ls_path=files["A_ls"],
        device=DEVICE,
        src_vmean_path=files["source_vmean"],
        tgt_vmean_path=files["target_vmean"],
        extra_map_paths=extra_maps,
    )
    base_paths = _cv_test_paths(N_IMAGES)
    logger.info(f"{len(base_paths)} test images from {CV_TRAIN_DATA}")
    out_root = output_dir / f"shap_{'-'.join(map_names)}"
    for family in VECTOR_FAMILIES:
        heads = build_stitched_heads(
            family,
            concept_vectors,
            src_model,
            tgt_model,
            map_names,
            cut_layer=cut_layer,
            device=DEVICE,
            rand_seed=RANDOM_BASELINE_SEED,
            tau=TAU,
            rules=tuple(params.rules),
            refs=tuple(params.refs),
        )
        explain_family(
            family,
            heads,
            src_transform,
            tgt_transform,
            base_paths,
            params.n_samples,
            out_root / family,
        )
    logger.info(f"Done. Written under {out_root}")


class ShapResnetStage(Stage[ShapResnetParameters]):
    def output_dir(self) -> Path:
        return self.params.ckpts_dir(self.params.normalize_a)

    def execute(self) -> None:
        main(self.params)


if __name__ == "__main__":
    run_stage_cli(ShapResnetStage)
