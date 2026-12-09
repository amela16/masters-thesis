r"""1. Run image through an ResNet
2. Steer at layer x:
    h' = h + \alpha concept vector (concept vector unit length)
3. Does the Prediction/ Ranking changes?
4. How does steering influence the amount of

alphas: -8, -7, ..., 0, ... 7, 8

If we add or subtract a learned concept direction inside a ResNet how do the network's activations and garbage-truck predicitons change?
How does steering interact with ReLU: how many activations become negative before the next ReLU?
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger
from pydantic import PositiveFloat, PositiveInt, field_validator
from torch.utils.hooks import RemovableHandle
from torchvision.datasets.folder import default_loader

from mthesis.metrics.resnet_eval import filter_steer_keys, steer_keys
from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    GARBAGE_TRUCK_IDX,
    TRUCK_CLASSES_WNID,
    TRUCK_SUBSET_IDX,
    Transform,
    gtruck_rank_from_logits,
    load_resnet,
    load_vision_model_config,
    run_stages,
    stages_after,
    stages_upto,
    subset_rank_from_logits,
)
from mthesis.preprocess.load_images import list_class_image_paths
from mthesis.run.common.cli import run_cli
from mthesis.run.common.parameters import ProbeSubtreeParameters
from mthesis.run.config import (
    RANDOM_BASELINE_SEED,
    check_files_exist,
    ckpts_output_dir,
    extra_map_files,
    load_extra_map_specs,
    model_files,
    probe_pool_suffix,
)
from mthesis.transfer.concept_vectors import build_concept_vectors, random_probe_like
from mthesis.utils.paths import get_git_root
from mthesis.utils.progress import track
from mthesis.utils.save import save_table

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_PARAMS = Path("params/resnet/vary_data_fix_models.json")
IMAGENET_VAL_DATA = Path("/home/space/datasets/imagenet_torchvision/data/val")

# Models I want to steer
DEFAULT_VISION_MODELS = [
    "resnet18",
    "resnet18_robustness",
    "resnet18_robustness1",
    "resnet18_robustness2",
    "resnet18_robustness3",
    "resnet18_robustness4",
    "resnet34",
    "resnet34_robustness",
    "resnet34_robustness1",
    "resnet34_robustness2",
    "resnet34_robustness3",
    "resnet34_robustness4",
    "resnet50",
    "resnet50_robustness",
    "resnet50_robustness1",
    "resnet50_robustness2",
    "resnet50_robustness3",
    "resnet50_robustness4",
]

# Alpha values
DEFAULT_ALPHA_MAX = 8.0
DEFAULT_ALPHA_STEP = 1.0
DEFAULT_BATCH_SIZE = 100

# Result Storing Place
COMBINED_DIR = get_git_root() / "ckpts" / "resnet" / "negative_steering"
PER_PAIR_CSV = "negative_steering.csv"


class NegativeSteeringParameters(ProbeSubtreeParameters):
    vision_model: list[str] = DEFAULT_VISION_MODELS
    """params/resnet/vision_model/<name>.yaml names to steer."""
    steer_maps: list[str] | None = None
    """Maps whose transferred vectors are swept (default: every fitted map). Base keys (v_T / vmean_T /
    v_T_random) are always kept."""
    directions: list[str] | None = None
    """Explicit concept-vector keys to sweep (e.g. [v_T,v_geo_ortho]), overriding steer_maps."""
    steer_classes: list[str] = list(TRUCK_CLASSES_WNID)
    """ImageNet val classes to steer, from the truck-confusion set."""
    max_images: PositiveInt | None = None
    """Cap on images per steer class (default: all 50 val images)."""
    alpha_max: PositiveFloat = DEFAULT_ALPHA_MAX
    """Sweep -alpha_max .. +alpha_max."""
    alpha_step: PositiveFloat = DEFAULT_ALPHA_STEP
    """Alpha grid spacing."""
    batch_size: PositiveInt = DEFAULT_BATCH_SIZE
    """Images per forward batch."""
    output_dir: Path = COMBINED_DIR
    """Where the per-vision-model and combined CSVs go."""

    @field_validator("steer_classes")
    @classmethod
    def _known_classes(cls, steer_classes: list[str]) -> list[str]:
        unknown = [c for c in steer_classes if c not in TRUCK_CLASSES_WNID]
        if unknown:
            raise ValueError(
                f"unknown class(es) {unknown}; known: {list(TRUCK_CLASSES_WNID)}"
            )
        return steer_classes


# ---------------------------------------------------------------------------
# ReLU probe
# ---------------------------------------------------------------------------
class ReLUProbe:
    """Captures the pre- and post-activation of a residual block's first ReLU.

    timm's ResNet blocks use ``nn.ReLU(inplace=True)``,
    ReLU overwrittes pre-ReLU tensor.
    """

    def __init__(self, block: torch.nn.Module) -> None:
        act = getattr(block, "act1", None)
        if not isinstance(act, torch.nn.Module):
            raise AttributeError(
                f"{type(block).__name__} has no act1 module; cannot locate the "
                "first ReLU of the stage after the cut layer."
            )
        self.act = act
        self.pre: torch.Tensor | None = None
        self.post: torch.Tensor | None = None
        self._handles: list[RemovableHandle] = []

    def __enter__(self) -> ReLUProbe:
        self._handles = [
            self.act.register_forward_pre_hook(self._pre_hook),  # tensor before relu
            self.act.register_forward_hook(self._post_hook),  # tensor after relu
        ]
        return self

    def __exit__(self, *exc: object) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _pre_hook(
        self, module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]
    ) -> None:
        self.pre = inputs[0].detach().clone()

    def _post_hook(
        self,
        module: torch.nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self.post = output.detach().clone()


def neg_fraction(x: torch.Tensor) -> np.ndarray:
    """Per-image share of strictly negative entries (over channels x H x W)."""
    return (x < 0).flatten(1).float().mean(dim=1).cpu().numpy()


def zero_fraction(x: torch.Tensor) -> np.ndarray:
    """Per-image share of exactly-zero entries (over channels x H x W)."""
    return (x == 0).flatten(1).float().mean(dim=1).cpu().numpy()


def next_stage(cut_layer: str) -> str:
    """The residual stage whose first ReLU sees the steered activations."""
    following = stages_after(cut_layer)
    if not following or not following[0].startswith("layer"):
        raise ValueError(
            f"cut_layer={cut_layer} has no residual stage after it "
            f"(next is {following[0] if following else 'nothing'}); the ReLU "
            "saturation this stage measures does not exist there."
        )
    return following[0]


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------
@torch.no_grad()
def negative_steering_rows(
    model: torch.nn.Module,
    transform: Transform,
    concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]],
    keys: list[str],
    image_paths: list[Path],
    cut_layer: str,
    alphas: np.ndarray,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> pd.DataFrame:
    """One row per (image, direction, alpha): ReLU sparsity + steering metrics.

    The unsteered pass is run once per batch and rides along on every row as
    the ``*_baseline`` columns, so a row carries its own reference point. It
    is the alpha = 0 row by construction, which makes those columns a
    consistency check as well.
    """
    part1, part2 = stages_upto(cut_layer), stages_after(cut_layer)
    nxt = next_stage(cut_layer)
    block = getattr(model, nxt)[0]

    # Column names follow the actual stages: at the default cut layer these
    # read layer3_neg_fraction / layer4_pre_relu_neg_fraction / ...
    cut_neg = f"{cut_layer}_neg_fraction"
    cut_zero = f"{cut_layer}_zero_fraction"
    pre_neg = f"{nxt}_pre_relu_neg_fraction"
    post_zero = f"{nxt}_post_relu_zero_fraction"
    cut_neg_base = f"{cut_layer}_neg_baseline"
    cut_zero_base = f"{cut_layer}_zero_baseline"
    pre_neg_base = f"{nxt}_pre_relu_neg_baseline"
    post_zero_base = f"{nxt}_post_relu_zero_baseline"

    frames = []
    for start in track(range(0, len(image_paths), batch_size), "Steering batches"):
        chunk = image_paths[start : start + batch_size]
        images = torch.stack([transform(default_loader(str(p))) for p in chunk]).to(
            device
        )
        image_ids = [p.name for p in chunk]
        # run images through the network up to cutlayer
        tensor_act = run_stages(
            model, images, part1
        )  # post-ReLU cut-layer output, non-negative, (B,C,H,W)

        with ReLUProbe(block) as probe:
            run_stages(model, tensor_act, part2)
            baseline = {
                cut_neg_base: neg_fraction(tensor_act),
                cut_zero_base: zero_fraction(tensor_act),
                pre_neg_base: neg_fraction(probe.pre),  # type: ignore
                post_zero_base: zero_fraction(probe.post),  # type: ignore
            }

            # Iterate over concept vectors
            for key in keys:
                # normalize concept vector
                vec = np.asarray(concept_vectors[key][0]).reshape(-1)  # (C,)
                vec = vec / (np.linalg.norm(vec) + 1e-8)  # unit L2
                v = torch.tensor(vec, dtype=torch.float32, device=device).view(
                    1, -1, 1, 1
                )  # (1, C, 1, 1)

                # Iterate over alphase
                for alpha in alphas:
                    steered = tensor_act + float(alpha) * v  # (B,C,H,W)
                    # Model Prediciton with steering
                    logits = run_stages(model, steered, part2)
                    # garbage-truck rank among the full ImageNet classes
                    rank_full = (
                        gtruck_rank_from_logits(logits, GARBAGE_TRUCK_IDX).cpu().numpy()
                    )
                    # garbage-truck rank amonng a ImageNet class subset
                    rank_subset = (
                        subset_rank_from_logits(
                            logits, TRUCK_SUBSET_IDX, GARBAGE_TRUCK_IDX
                        )
                        .cpu()
                        .numpy()
                    )
                    preds = logits.argmax(dim=1).cpu().numpy()
                    frames.append(
                        pd.DataFrame(
                            {
                                "image": image_ids,
                                "direction": key,
                                "alpha": float(alpha),
                                cut_neg: neg_fraction(steered),  # #(h' < 0)/ #h'
                                cut_zero: zero_fraction(steered),  # #(h' = 0)/ #h'
                                pre_neg: neg_fraction(probe.pre),  # type: ignore
                                post_zero: zero_fraction(probe.post),  # type: ignore
                                "rank_full": rank_full.astype(np.float64),
                                "frac_full": (preds == GARBAGE_TRUCK_IDX).astype(
                                    np.float64
                                ),  # whether garbage truck is the top-1 pediciton
                                "rank_subset": rank_subset.astype(
                                    np.float64
                                ),  # garbage-truck rank within a subset
                                "frac_subset": (rank_subset == 1).astype(
                                    np.float64
                                ),  # whether garbage truck is top-1 pediction in that subset
                                **baseline,
                            }
                        )
                    )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# One model pair
# ---------------------------------------------------------------------------
def resolve_output_dir(
    src_model: str, tgt_model: str, args: ProbeSubtreeParameters
) -> Path:
    """This pair's ckpts directory, falling back to the pre-suffix layout.

    ``ckpts_output_dir`` names the probe's training pool in the directory
    (``..._3_3_coverage``), but the runs that produced the a1 <-> tv layer-3
    checkpoints predate that suffix and live under the bare
    ``<src>_<tgt>_<s>_<t>`` name -- see ``probe_pool_suffix``'s note. Those
    directories hold exactly the default coverage pool, so falling back to
    them is only correct while the pool knobs are at their defaults; any other
    pool must use the suffixed path or it would silently read another probe's
    maps.
    """
    output_dir = ckpts_output_dir(
        src_model=src_model,
        tgt_model=tgt_model,
        src_idx=args.cut_layer,
        tgt_idx=args.cut_layer,
        normalized=args.normalize_a,
        clean_neg_frac=args.clean_neg_frac,
        probe_pool=args.probe_pool,
    )
    is_default_pool = args.probe_pool == "coverage" and args.clean_neg_frac == 0.0
    if output_dir.is_dir() or not is_default_pool:
        return output_dir
    legacy_name = f"{src_model}_{tgt_model}_{args.cut_layer}_{args.cut_layer}"
    legacy_name += "_normalized" if args.normalize_a else ""
    # output_dir sits in the pool folder (ckpts/resnet/coverage/); legacy runs
    # predate both that folder and the suffix, so they live in ckpts/resnet/.
    legacy = output_dir.parent.parent / legacy_name
    if legacy.is_dir():
        logger.info(
            f"  {output_dir.name} does not exist; reading the pre-suffix "
            f"directory {legacy.name} instead"
        )
        return legacy
    return output_dir


def resolve_params(vision_model: str, args: ProbeSubtreeParameters) -> Path:
    """``params`` if given, else the default params file the pipeline uses.

    Its ``extra_maps`` block is what ``extra_map_files`` hashes the map
    directory by, so it must match the file run_pipeline fitted with.
    ``vision_model`` is unused since calibration was dropped; kept so callers
    need no change.
    """
    return Path(args.params) if args.params is not None else DEFAULT_PARAMS


def run_vision_model(
    vision_model: str, args: NegativeSteeringParameters, device: torch.device
) -> pd.DataFrame:
    """Sweep one ``params/resnet/vision_model/<name>.yaml`` pair's target model.

    Returns an empty frame (after printing why) when stage 2's outputs for the
    pair are missing, so a batch over all six pairs is not lost to one that
    has not been run yet.
    """
    # Source and Target Model name
    cfg = load_vision_model_config(vision_model)
    src_model_name = cfg["source"]["model_name"]
    tgt_model_name = cfg["target"]["model_name"]
    cut_layer = CUT_LAYER_BY_IDX[args.cut_layer]
    logger.info(
        f"=== {vision_model}: {src_model_name} -> {tgt_model_name} "
        f"(steering the target at {cut_layer}) ==="
    )

    output_dir = resolve_output_dir(src_model_name, tgt_model_name, args)
    params_path = resolve_params(vision_model, args)
    extra_map_specs = load_extra_map_specs(params_path)
    model_paths = model_files(output_dir)

    # The map directory is hashed from the WHOLE extra_maps block, so the paths
    # must be built from the full spec -- but only the maps actually swept are
    # required to exist. Without that, a steer_maps=[ortho] run still dies on a
    # pair whose cond/random maps were never fitted.
    all_map_paths = extra_map_files(output_dir, extra_map_specs)
    swept_specs = (
        extra_map_specs
        if args.steer_maps is None
        else {n: spec for n, spec in extra_map_specs.items() if n in args.steer_maps}
    )
    swept_map_paths = {f"A_{name}": all_map_paths[f"A_{name}"] for name in swept_specs}
    if args.steer_maps is not None:
        # A misspelled name is silent otherwise: it matches no key and just
        # drops that map's directions from the sweep.
        fitted = ["ls", "ortho", *extra_map_specs]
        unknown = [m for m in args.steer_maps if m not in fitted]
        if unknown:
            raise SystemExit(
                f"steer_maps: unknown map name(s) {unknown}; {vision_model} "
                f"fits {fitted} (from {params_path})"
            )
    try:
        check_files_exist(
            {**model_paths, **swept_map_paths},
            produced_by="run_train_cavs_affinemaps_resnet",
        )
    except FileNotFoundError as err:
        logger.warning(f"[{vision_model}] SKIPPED -- {err}")
        return pd.DataFrame()

    #  concept vectors: v_S, v_T, vmean_S, v_fwd_{mapA}, v_geo_{mapA}, vmean_fwd_{mapA}, vmean_geo_{mapA}
    concept_vectors = build_concept_vectors(
        src_clf_path=model_paths["source_clf"],
        tgt_clf_path=model_paths["target_clf"],
        A_ortho_path=model_paths["A_ortho"],
        A_ls_path=model_paths["A_ls"],
        device=device,
        src_vmean_path=model_paths["source_vmean"],
        tgt_vmean_path=model_paths["target_vmean"],
        extra_map_paths={name: swept_map_paths[f"A_{name}"] for name in swept_specs},
    )
    v_T, b_T = concept_vectors["v_T"]
    concept_vectors["v_T_random"] = random_probe_like(
        v_T,
        b_T,
        seed=RANDOM_BASELINE_SEED + 1,  # same seed run_metrics_resnet uses
    )

    keys = select_directions(concept_vectors, args)
    logger.info(f"[{vision_model}] {len(keys)} direction(s): {', '.join(keys)}")

    # Load Target Model
    model, transform = load_resnet(tgt_model_name, device)

    alphas = np.arange(
        -args.alpha_max, args.alpha_max + 0.5 * args.alpha_step, args.alpha_step
    )

    frames = []
    for steer_class in args.steer_classes:
        _idx, wnid = TRUCK_CLASSES_WNID[steer_class]
        class_dir = IMAGENET_VAL_DATA / wnid
        paths = list_class_image_paths(class_dir)
        if args.max_images is not None:
            paths = paths[: args.max_images]
        if not paths:
            logger.warning(
                f"[{vision_model}] no images for {steer_class} under {class_dir}"
            )
            continue
        logger.info(
            f"[{vision_model}] {steer_class}: {len(paths)} images x {len(keys)} "
            f"directions x {len(alphas)} alphas"
        )
        # for all concept vectors
        df = negative_steering_rows(
            model=model,
            transform=transform,
            concept_vectors=concept_vectors,
            keys=keys,
            image_paths=paths,
            cut_layer=cut_layer,
            alphas=alphas,
            device=device,
            batch_size=args.batch_size,
        )
        df.insert(0, "steer_class", steer_class)
        frames.append(df)

    if not frames:
        logger.warning(
            f"[{vision_model}] SKIPPED -- no images found under {IMAGENET_VAL_DATA}"
        )
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "cut_layer", args.cut_layer)
    out.insert(0, "target_model", tgt_model_name)
    out.insert(0, "source_model", src_model_name)
    out.insert(0, "vision_model", vision_model)
    save_table(out, output_dir / PER_PAIR_CSV, msg=f"{vision_model} negative steering")
    return out


def select_directions(
    concept_vectors: dict, args: NegativeSteeringParameters
) -> list[str]:
    """Target-space keys to sweep: ``directions`` verbatim, else ``steer_maps``."""
    available = steer_keys(concept_vectors)
    if args.directions:
        unknown = [k for k in args.directions if k not in concept_vectors]
        if unknown:
            raise SystemExit(
                f"directions: unknown key(s) {unknown}; this run builds {available}"
            )
        return list(args.directions)
    return filter_steer_keys(available, args.steer_maps)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-image rows to a mean per (pair, class, direction, alpha)."""
    group = [
        "vision_model",
        "source_model",
        "target_model",
        "cut_layer",
        "steer_class",
        "direction",
        "alpha",
    ]
    value_cols = [
        c for c in df.columns if c not in group and pd.api.types.is_numeric_dtype(df[c])
    ]
    summary = df.groupby(group, as_index=False)[value_cols].mean()
    counts = df.groupby(group, as_index=False)["image"].nunique()
    counts = counts.rename(columns={"image": "n_images"})  # type: ignore
    return summary.merge(counts, on=group, how="left")  # type: ignore


def output_stem(args: NegativeSteeringParameters) -> str:
    """Filename stem for the tables in ``output_dir``: cut layer + subtree."""
    suffix = "_normalized" if args.normalize_a else ""
    suffix += probe_pool_suffix(args.probe_pool, args.clean_neg_frac)
    return f"negative_steering_layer{args.cut_layer}{suffix}"


def main(args: NegativeSteeringParameters) -> None:
    # Fail before torch touches the GPU rather than after the first pair.
    try:
        next_stage(CUT_LAYER_BY_IDX[args.cut_layer])
    except ValueError as err:
        raise SystemExit(str(err)) from err
    if not IMAGENET_VAL_DATA.is_dir():
        raise SystemExit(f"ImageNet val set not found: {IMAGENET_VAL_DATA}")

    logger.info(f"device: {DEVICE}")
    stem = output_stem(args)
    frames, skipped = [], []
    for vision_model in args.vision_model:
        df = run_vision_model(vision_model, args, DEVICE)
        if df.empty:
            skipped.append(vision_model)
            continue
        # Each vision model also gets its own pair of tables next to the
        # combined ones. The pair's ckpts copy (PER_PAIR_CSV) is keyed by
        # source/target model names and buried in the probe subtree, so it is
        # awkward to find and says nothing about which config produced it;
        # these are named by the vision_model that was asked for. Written as
        # the sweep goes, so a job that dies on a later pair still leaves the
        # finished ones behind.
        save_table(
            df,
            args.output_dir / f"{stem}_{vision_model}.csv",
            msg=f"{vision_model} negative steering (per image)",
        )
        save_table(
            summary_table(df),
            args.output_dir / f"{stem}_{vision_model}_summary.csv",
            msg=f"{vision_model} negative steering (mean per alpha)",
        )
        frames.append(df)

    if not frames:
        raise SystemExit("No vision model produced rows; nothing written.")

    combined = pd.concat(frames, ignore_index=True)
    save_table(
        combined, args.output_dir / f"{stem}.csv", msg="negative steering (per image)"
    )
    save_table(
        summary_table(combined),
        args.output_dir / f"{stem}_summary.csv",
        msg="negative steering (mean per alpha)",
    )
    logger.warning(
        f"\nDone: {len(args.vision_model) - len(skipped)}/{len(args.vision_model)} "
        f"vision model(s)" + (f"; skipped {', '.join(skipped)}" if skipped else "")
    )


if __name__ == "__main__":
    run_cli(main, NegativeSteeringParameters)
