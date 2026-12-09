from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.datasets.folder import default_loader

from mthesis.config import Params, ResnetBundle
from mthesis.models.affine_mappings.specs import AFitSpec
from mthesis.models.vision_models.resnet import (
    CUT_LAYER_BY_IDX,
    RESNET18_STAGES,
    SOURCE_MODEL,
    TARGET_MODEL,
    Transform,
    gtruck_rank_from_logits,
    load_resnet,
)
from mthesis.preprocess.apply_watermark import (
    apply_watermark,
    build_watermark_token_masks,
    load_watermark,
    stamp_args,
    watermark_path,
)
from mthesis.preprocess.load_images import (
    a_fit_multiclass_paths,
    a_fit_train_paths,
    garbage_truck_train_paths,
    tow_truck_val_paths,
)

# Ridge regularization grid for the per-run alpha selection (half-decade steps).
RIDGE_ALPHAS = np.logspace(-3, 4, 15)


# ===========================================================================
# MLP
# ===========================================================================
# ===========================================================================
# ResNet: image/activation primitives
# ===========================================================================
def build_samples(paths: list[Path]) -> tuple[list[tuple[Path, bool]], np.ndarray]:
    """Clean + watermarked copy of each image; labels 0 = clean, 1 = watermark."""
    samples = [(p, False) for p in paths] + [(p, True) for p in paths]
    labels = np.array([0] * len(paths) + [1] * len(paths), dtype=np.int64)
    return samples, labels


def stratified_split(
    labels: np.ndarray, seed: int, frac_train: float = 0.6, frac_val: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class (stratified) train/val/test index split.

    With fixed pretrained models the only run-to-run variance is this split, so
    each run passes a different ``seed``.
    """
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(frac_train * n))
        n_va = int(round(frac_val * n))
        tr.extend(idx[:n_tr])
        va.extend(idx[n_tr : n_tr + n_va])
        te.extend(idx[n_tr + n_va :])
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))


def _load_batch(
    samples: list[tuple[Path, bool]],
    watermark: Image.Image,
    transform: Transform,
    args: SimpleNamespace,
    device: torch.device,
) -> torch.Tensor:
    """Load + optionally watermark + transform a batch of ``(path, do_stamp)``."""
    tensors = []
    for path, do_stamp in samples:
        img = default_loader(str(path))
        if do_stamp:
            img = apply_watermark(
                img, watermark, args.scale, args.opacity, args.position, args.margin
            )
        tensors.append(transform(img))
    return torch.stack(tensors).to(device)


def token_grid_hw(n_tokens: int) -> tuple[int, int]:
    """``(H, W)`` of the square cut-layer token grid behind an ``H*W`` axis."""
    side = int(round(n_tokens**0.5))
    if side * side != n_tokens:
        raise ValueError(f"Expected a square token grid, got {n_tokens} tokens.")
    return side, side


def sample_token_probe_set(
    mask_pos: np.ndarray,
    mask_neg: np.ndarray,
    seed: int,
    clean_frac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """K positive and k negative activations from image
    Per image: watermark: pos class -> label 1, no watermark: neg class -> label 0
    """
    if mask_pos.shape != mask_neg.shape:
        raise ValueError(f"Mask shapes differ: {mask_pos.shape} vs {mask_neg.shape}.")
    if not 0.0 <= clean_frac <= 1.0:
        raise ValueError(f"clean_frac must be in [0, 1], got {clean_frac}.")
    rng = np.random.default_rng(seed)
    img_idx, tok_idx, ys, from_clean = [], [], [], []
    n_tokens = mask_pos.shape[1]
    for i in range(mask_pos.shape[0]):
        pos = np.flatnonzero(mask_pos[i])  # watermarked indices
        pool = np.flatnonzero(mask_neg[i])  # clean indices

        k = len(pos)  # k = sample size
        if clean_frac < 1.0:  # we use clean_frac = 1 now
            k = min(k, int(len(pool) / (1.0 - clean_frac)))
        n_clean = int(round(clean_frac * k))
        n_wm = min(k - n_clean, len(pool))
        k = n_clean + n_wm
        if k == 0:
            continue
        if len(pos) > k:
            pos = np.sort(rng.choice(pos, size=k, replace=False))

        # Clean negatives: uniform over the whole token grid, independent of
        # both the watermark mask and the positives picked above.

        # random spatial positions from the grid
        neg_clean = (
            np.sort(rng.choice(n_tokens, size=n_clean, replace=False))
            if n_clean
            else np.empty(0, dtype=np.int64)
        )
        neg_wm = (
            np.sort(rng.choice(pool, size=n_wm, replace=False))
            if n_wm
            else np.empty(0, dtype=np.int64)
        )
        img_idx.append(np.full(2 * k, i, dtype=np.int64))
        tok_idx.append(np.concatenate([pos, neg_clean, neg_wm]))
        ys.append(np.r_[np.ones(k, dtype=np.int64), np.zeros(k, dtype=np.int64)])
        from_clean.append(
            np.r_[
                np.zeros(k, dtype=bool),
                np.ones(n_clean, dtype=bool),
                np.zeros(n_wm, dtype=bool),
            ]
        )
    if not img_idx:
        raise ValueError("No image yielded both positive and negative tokens.")
    return (
        np.concatenate(img_idx),
        np.concatenate(tok_idx),
        np.concatenate(ys),
        np.concatenate(from_clean),
    )


def sample_image_level_probe_set(
    mask_pos: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Balanced token set for the *image-level* watermark concept.

    The concept here is "this token comes from a watermarked image", not "this
    token sits under the stamp". Per image, ``k`` tokens drawn uniformly from
    the whole grid of the STAMPED copy enter with label 1 and ``k`` tokens drawn
    uniformly from the whole grid of the CLEAN copy enter with label 0. Both
    draws are independent and span every position, so the two classes have the
    same spatial distribution and the only systematic difference between them is
    the watermark -- a probe cannot score on token position at all.

    ``k`` is the image's watermark-covered token count, which is the only thing
    ``mask_pos`` is used for; it keeps the dataset the same size as the
    coverage-based construction so the two stay comparable. Images the stamp
    misses entirely are skipped.

    Returns ``(img_idx, tok_idx, y, from_clean)`` with the same contract as
    :func:`sample_token_probe_set`: ``from_clean`` marks the rows to read from
    the clean-image token tensor, here exactly the negatives.
    """
    rng = np.random.default_rng(seed)
    n_img, n_tokens = mask_pos.shape
    img_idx, tok_idx, ys, from_clean = [], [], [], []
    for i in range(n_img):
        k = int(mask_pos[i].sum())
        if k == 0:
            continue
        pos_tok = np.sort(rng.choice(n_tokens, size=k, replace=False))
        neg_tok = np.sort(rng.choice(n_tokens, size=k, replace=False))
        img_idx.append(np.full(2 * k, i, dtype=np.int64))
        tok_idx.append(np.concatenate([pos_tok, neg_tok]))
        ys.append(np.r_[np.ones(k, dtype=np.int64), np.zeros(k, dtype=np.int64)])
        from_clean.append(np.r_[np.zeros(k, dtype=bool), np.ones(k, dtype=bool)])
    if not img_idx:
        raise ValueError("No image had any watermark-covered token.")
    return (
        np.concatenate(img_idx),
        np.concatenate(tok_idx),
        np.concatenate(ys),
        np.concatenate(from_clean),
    )


def token_probe_splits(
    img_of_token: np.ndarray,
    n_images: int,
    seed: int,
    frac_train: float = 0.6,
    frac_val: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Image-level train/val/test split mapped onto token rows.

    Splitting at the image level keeps every token of one image in a single
    split (no leakage of an image's watermark texture across splits). Labels
    stay balanced because each image contributes equally many pos/neg tokens.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_images)
    n_tr = int(round(frac_train * n_images))
    n_va = int(round(frac_val * n_images))
    split_of_img = np.empty(n_images, dtype=np.int64)
    split_of_img[perm[:n_tr]] = 0
    split_of_img[perm[n_tr : n_tr + n_va]] = 1
    split_of_img[perm[n_tr + n_va :]] = 2
    s = split_of_img[img_of_token]
    return tuple(np.flatnonzero(s == k) for k in range(3))  # type: ignore[return-value]


@torch.no_grad()
def extract_token_acts(
    model: nn.Module,
    transform: Transform,
    samples: list[tuple[Path, bool]],
    watermark: Image.Image,
    cut_idxs: list[int],
    device: torch.device,
    batch_size: int = 32,
    args: SimpleNamespace | None = None,
) -> dict[int, torch.Tensor]:
    """Per-position (token) activations at the cut layers, idx -> (N, H*W, C).

    A is fitted on these tokens because ``StitchedResNet`` applies it as a 1x1
    conv (one affine map per spatial position). Stops at the deepest cut layer.
    """
    args = args or stamp_args()
    snapshot = {CUT_LAYER_BY_IDX[idx]: idx for idx in cut_idxs}
    deepest = max(RESNET18_STAGES.index(name) for name in snapshot)
    stages = RESNET18_STAGES[: deepest + 1]

    tokens: dict[int, list[torch.Tensor]] = {idx: [] for idx in cut_idxs}
    for start in range(0, len(samples), batch_size):
        x = _load_batch(
            samples[start : start + batch_size], watermark, transform, args, device
        )
        for name in stages:
            x = getattr(model, name)(x)
            if name in snapshot:
                # (B, C, H, W) -> (B, H*W, C): one C-dim token per position.
                tokens[snapshot[name]].append(x.flatten(2).transpose(1, 2).cpu())
    return {idx: torch.cat(chunks) for idx, chunks in tokens.items()}


@torch.no_grad()
def predict_on_samples(
    model: nn.Module,
    samples: list[tuple[Path, bool]],
    watermark: Image.Image,
    transform: Transform,
    device: torch.device,
    batch_size: int = 32,
    args: SimpleNamespace | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-model top-1 class + garbage-truck rank per sample (both (N,) CPU)."""
    args = args or stamp_args()
    preds, ranks = [], []
    for start in range(0, len(samples), batch_size):
        batch = _load_batch(
            samples[start : start + batch_size], watermark, transform, args, device
        )
        logits = model(batch)
        preds.append(logits.argmax(dim=1).cpu())
        ranks.append(gtruck_rank_from_logits(logits).cpu())
    return torch.cat(preds), torch.cat(ranks)


class ImageList(Dataset[torch.Tensor]):
    """Transformed images, in path order."""

    def __init__(self, paths: list[Path], transform: Transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.transform(default_loader(str(self.paths[i])))


@torch.no_grad()
def predict_labels(
    models: dict[str, nn.Module],
    transform: Transform,
    paths: list[Path],
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 4,
) -> dict[str, torch.Tensor]:
    """Top-1 class index per image for every model, no watermark stamping (CPU tensors, N)."""
    # One decode per image for all models: decoding dominates on full ImageNet.
    # Python 3.14's default forkserver workers die on the cluster; the workers only decode on the CPU,
    # so forking the CUDA parent is safe.
    loader = DataLoader(
        ImageList(paths, transform),
        batch_size=batch_size,
        num_workers=num_workers,
        multiprocessing_context="fork" if num_workers else None,
    )
    preds: dict[str, list[torch.Tensor]] = {name: [] for name in models}
    for batch in loader:
        batch = batch.to(device)
        for name, model in models.items():
            preds[name].append(model(batch).argmax(dim=1).cpu())
    return {name: torch.cat(p) for name, p in preds.items()}


def binary_loader(
    acts: torch.Tensor, labels: np.ndarray, device: torch.device, batch_size: int = 64
) -> DataLoader:
    """(X, y) loader of per-image features + 0/1 labels, as the metric code wants."""
    X = acts.to(device=device, dtype=torch.float32)
    y = torch.as_tensor(labels, device=device, dtype=torch.long)
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)


def write_run_h5(
    path: Path,
    layer_idx: int,
    acts: torch.Tensor,
    labels: np.ndarray,
    splits: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Write one model's per-split features to ``.h5`` (shared MLP/ResNet schema)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for split_name, idx in zip(("train", "val", "test"), splits, strict=False):
            group = f.create_group(split_name)
            group.create_dataset(
                f"layer_{layer_idx}", data=acts[torch.as_tensor(idx)].numpy()
            )
            group.create_dataset("y", data=labels[idx])


# ===========================================================================
# ResNet: precomputed bundle (shared across every run) + backend
# ===========================================================================
# One bundle per process, keyed by (cut layer, A-fit source) -- the models are
# fixed pretrained, but the A-fit token set depends on the params' a_fit block.
_BUNDLE_CACHE: dict[tuple[int, AFitSpec | None], ResnetBundle] = {}


def precompute(params: Params, device: torch.device) -> ResnetBundle:
    """Load both ResNets once and extract every activation the runs reuse.

    Memoised on the cut layer: the first run pays the cost, later runs reuse it.
    """
    cut_idx = params.src_layer_idx
    afit_spec = params.a_fit
    cache_key = (cut_idx, afit_spec)
    if cache_key in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[cache_key]

    logger.info(
        f"[resnet] precompute at cut idx {cut_idx} (loading models + activations)..."
    )
    cut_idxs = [cut_idx]
    src_model, src_tf = load_resnet(SOURCE_MODEL, device)
    tgt_model, tgt_tf = load_resnet(TARGET_MODEL, device)
    watermark = load_watermark(watermark_path())

    # Probe data: cut-layer tokens of the WATERMARKED garbage-truck images.
    # Positives are watermark-covered tokens, negatives same-image uncovered
    # tokens (per-run sampling in generate_resnet_run). The clean + watermarked
    # image pairs are kept only for the model-accuracy metrics.
    gtruck_paths = garbage_truck_train_paths()
    samples, labels = build_samples(gtruck_paths)
    wm_samples = [(p, True) for p in gtruck_paths]
    tok_probe_src = extract_token_acts(
        src_model, src_tf, wm_samples, watermark, cut_idxs, device
    )[cut_idx]
    tok_probe_tgt = extract_token_acts(
        tgt_model, tgt_tf, wm_samples, watermark, cut_idxs, device
    )[cut_idx]

    # Coverage masks under each model's Resize+CenterCrop geometry. A token
    # counts positive only if covered under BOTH transforms and enters the
    # negative pool only if covered under NEITHER, so the boundary ring where
    # the two geometries disagree is never labelled.
    grid_hw = token_grid_hw(tok_probe_src.shape[1])
    mask_src = build_watermark_token_masks(wm_samples, watermark, src_tf, grid_hw)
    mask_tgt = build_watermark_token_masks(wm_samples, watermark, tgt_tf, grid_hw)
    wm_mask_pos = mask_src & mask_tgt
    wm_mask_neg = ~(mask_src | mask_tgt)

    # Full-model predictions on the clean + watermarked pairs (accuracy metrics).
    preds_src, rank_src = predict_on_samples(
        src_model, samples, watermark, src_tf, device
    )
    preds_tgt, rank_tgt = predict_on_samples(
        tgt_model, samples, watermark, tgt_tf, device
    )

    # A-fit data: clean ImageNet tokens. Default is the concept-class union;
    # an a_fit block of mode "multiclass" swaps in the staged multi-class
    # TRAIN sample from cluster scratch instead.
    afit_paths = a_fit_multiclass_paths(afit_spec) if afit_spec else a_fit_train_paths()
    afit = [(p, False) for p in afit_paths]
    tok_afit_src = extract_token_acts(
        src_model, src_tf, afit, watermark, cut_idxs, device
    )
    tok_afit_tgt = extract_token_acts(
        tgt_model, tgt_tf, afit, watermark, cut_idxs, device
    )

    # Steering data: tow-truck validation tokens (clean + watermarked), target model.
    steer_paths = tow_truck_val_paths()
    tok_tow_tgt = tok_tow_tgt_wm = None
    if steer_paths:
        tok_tow_tgt = extract_token_acts(
            tgt_model,
            tgt_tf,
            [(p, False) for p in steer_paths],
            watermark,
            cut_idxs,
            device,
        )[cut_idx]
        tok_tow_tgt_wm = extract_token_acts(
            tgt_model,
            tgt_tf,
            [(p, True) for p in steer_paths],
            watermark,
            cut_idxs,
            device,
        )[cut_idx]
    else:
        logger.warning("[resnet] no tow-truck steering images found")

    bundle = ResnetBundle(
        cut_idx=cut_idx,
        samples=samples,
        labels=labels,
        tok_probe_src=tok_probe_src,
        tok_probe_tgt=tok_probe_tgt,
        wm_mask_pos=wm_mask_pos,
        wm_mask_neg=wm_mask_neg,
        tok_afit_src=tok_afit_src[cut_idx],
        tok_afit_tgt=tok_afit_tgt[cut_idx],
        preds_src=preds_src,
        preds_tgt=preds_tgt,
        rank_src=rank_src,
        rank_tgt=rank_tgt,
        src_model=src_model,
        tgt_model=tgt_model,
        src_transform=src_tf,
        tgt_transform=tgt_tf,
        watermark=watermark,
        steer_paths=steer_paths,
        tok_tow_tgt=tok_tow_tgt,
        tok_tow_tgt_wm=tok_tow_tgt_wm,
    )
    _BUNDLE_CACHE[cache_key] = bundle
    return bundle


def run_splits(
    params: Params, run_idx: int, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The run's stratified train/val/test split (recomputed identically per stage)."""
    return stratified_split(labels, seed=int(params.src_model_data_seeds[run_idx]))


def _a_fit_split(
    n: int, seed: int, frac_train: float = 0.8
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded image-level train/val split of the A-fit samples for one run."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(round(frac_train * n))
    return np.sort(perm[:n_tr]), np.sort(perm[n_tr:])


def _ridge_centered(
    X: torch.Tensor, Y: torch.Tensor, alpha: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Centered closed-form ridge (intercept unpenalized), folded into ``b``.

    Matches the thesis ``train_affine_mapping_with_ridge(center=True)`` used for
    the ResNet A_ls: centering X before adding the ones column decouples the
    intercept from the slope in XtX, so the L2 penalty does not shrink the bias
    (unlike the center-less MLP variant). Returns (A, b) for ``y = x @ A.T + b``.
    """
    mu_x = X.mean(dim=0)
    Xc = X - mu_x
    ones = torch.ones((Xc.shape[0], 1), device=X.device)
    Xa = torch.cat([Xc, ones], dim=1)
    XtX_ridge = Xa.T @ Xa + alpha * torch.eye(Xa.shape[1], device=X.device)
    sol = torch.linalg.solve(XtX_ridge, Xa.T @ Y)
    A = sol[:-1, :].T
    b = sol[-1, :] - mu_x @ A.T
    return A, b


def _fit_ridge_select_alpha(
    train_loader: DataLoader, X_va: torch.Tensor, Y_va: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit centered ridge per alpha, keep the lowest val-MSE solution."""
    X_tr = torch.cat([b[0] for b in train_loader], dim=0)
    Y_tr = torch.cat([b[1] for b in train_loader], dim=0)

    best = None
    for alpha in RIDGE_ALPHAS:
        A, b = _ridge_centered(X_tr, Y_tr, float(alpha))
        mse = float(((X_va @ A.T + b - Y_va) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, float(alpha), A, b)
    if best is None:
        raise ValueError("no ridge alpha candidates")
    logger.info(f"[resnet] ridge alpha={best[1]:g} (val MSE {best[0]:.5f})")
    return best[2], best[3]
