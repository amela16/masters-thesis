## `mthesis`

### `mthesis.config`

#### `mthesis.config.Experiment`

```python
Experiment(name: str, pos: set[int], neg: set[int], model_digits: set[int] = set()) -> None
```

A binary concept: which MNIST classes count as positive vs negative.

``pos``/``neg`` are the probe digits (CAV probes, ROC-AUC, classifier
steering). ``model_digits`` are the digits the MLPs are trained on and
that the affine map, stitched-model accuracy and model steering use
(default, when empty: ``pos | neg``); it must contain ``pos | neg``.

### `mthesis.experiments`

#### `mthesis.experiments.concepts`

Registry of the concepts each architecture's pipeline can run on.

Single source of truth for concept selection: the MLP stages look their
experiment name up in MLP_CONCEPTS; RESNET_CONCEPTS lists the concepts the
ResNet stages implement (the watermark pos/neg token split is computed inside
those stages, so there is no Experiment object for it).

### `mthesis.explainable`

#### `mthesis.explainable.faithfulness`

Deletion/insertion faithfulness curves for stitched concept heads.

Shared by the MLP and ResNet explanation scripts: a stitched head maps an
input image to a scalar concept logit, and an attribution heatmap (e.g.
integrated gradients) claims which pixels carry that logit. The curves test
the claim directly on the model:

    deletion    replace pixels with the baseline in order of decreasing
                attribution and record the logit -- a faithful heatmap drives
                the logit to the baseline value quickly (low AUC).
    insertion   start from the baseline and paste pixels back in the same
                order -- a faithful heatmap recovers the full-image logit
                quickly (high AUC).

Pixels are removed in square ``cell x cell`` blocks (the attribution map is
avg-pooled onto the cell grid first); ``cell=1`` is plain per-pixel removal.
Ranking is by signed attribution *toward the total evidence*: when
``f(x) < f(baseline)`` (negative examples) the sign is flipped so "deletion"
still removes the strongest evidence for the current reading first.

Both AUCs are computed on the curve rescaled so that the full-image logit
maps to 1 and the baseline logit to 0. This makes them comparable across
heads whose probe scales differ (e.g. a forward-transferred vector vs. the
natively trained target probe). When the two endpoint logits (almost)
coincide the normalization is undefined and the AUCs are NaN.

##### `mthesis.explainable.faithfulness.faithfulness_curves`

```python
faithfulness_curves(model: nn.Module, x: torch.Tensor, baseline: torch.Tensor, attribution: torch.Tensor, n_steps: int = 48, cell: int = 1, chunk: int | None = None) -> dict[str, torch.Tensor]
```

Deletion and insertion logit curves for one image and one head.

**Parameters:**

- **model** (<code>[Module](#torch.nn.Module)</code>) – maps a batch of images to a ``(B,)`` scalar concept logit.
- **x** (<code>[Tensor](#torch.Tensor)</code>) – one image, shape ``(1, C, H, W)``.
- **baseline** (<code>[Tensor](#torch.Tensor)</code>) – same shape as ``x`` (the attribution reference input).
- **attribution** (<code>[Tensor](#torch.Tensor)</code>) – ``(H, W)`` signed heatmap in the input-tensor frame.
- **n_steps** (<code>[int](#int)</code>) – number of occlusion fractions between 0 and 1 (the curves
have at most ``n_steps + 1`` points; exact duplicates from
rounding to whole cells are dropped).
- **cell** (<code>[int](#int)</code>) – side length of the square pixel blocks removed together.
- **chunk** (<code>[int](#int) | None</code>) – images per forward batch (memory bound for large inputs).

**Returns:**

- <code>[dict](#dict)[[str](#str), [Tensor](#torch.Tensor)]</code> – ``{"fractions", "deletion", "insertion"}`` -- CPU tensors of equal
- <code>[dict](#dict)[[str](#str), [Tensor](#torch.Tensor)]</code> – length. ``deletion[0]``/``insertion[-1]`` equal the full-image logit
- <code>[dict](#dict)[[str](#str), [Tensor](#torch.Tensor)]</code> – and ``deletion[-1]``/``insertion[0]`` the baseline logit exactly.

##### `mthesis.explainable.faithfulness.faithfulness_metrics`

```python
faithfulness_metrics(curves: dict[str, torch.Tensor], min_rel_gap: float = 0.0) -> dict[str, float]
```

Normalized AUCs + endpoint logits of one curve pair (``FAITH_METRIC_COLS``).

Curves are rescaled so the full-image logit is 1 and the baseline logit 0;
faithful heatmaps give a LOW ``deletion_auc`` and a HIGH ``insertion_auc``.
Values can leave [0, 1] when a curve overshoots its endpoints. AUCs are NaN
when the endpoint gap is below ``MIN_LOGIT_GAP`` or below ``min_rel_gap``
times the curves' largest excursion from the baseline logit, where the
rescaling would only amplify noise.

##### `mthesis.explainable.faithfulness.plot_faithfulness_curves`

```python
plot_faithfulness_curves(npz_path: Path, out_dir: Path | None = None) -> None
```

Plot every head's raw deletion/insertion logit curves from a saved
``faithfulness_curves.npz``, one figure per ordering.

Curves are plotted un-normalized (raw logits, not the [0, 1]-rescaled
curve the AUC is computed on) so a head whose full-vs-baseline logit gap
is tiny but whose curve is just noisy (e.g. the ``rand``/``fwd_random``
negative controls) shows up as visibly flat/noisy here, instead of
hiding behind the misleadingly huge normalized AUC that gap produces
(see :func:`faithfulness_metrics`).

Heads and orderings are discovered from the ``deletion_<head>__<order>``
/ ``insertion_<head>__<order>`` key naming :func:`save_run_faithfulness`
writes, so this works standalone on any saved ``faithfulness_curves.npz``
without needing the head list passed back in.

##### `mthesis.explainable.faithfulness.save_run_faithfulness`

```python
save_run_faithfulness(out_dir: Path, rows: list[dict], columns: list[str], fractions: np.ndarray, deletion: dict[str, list[np.ndarray]], insertion: dict[str, list[np.ndarray]]) -> None
```

Per-run outputs: ``faithfulness.csv`` + raw curves in ``faithfulness_curves.npz``.

``deletion``/``insertion`` map head name -> per-image ``(S,)`` logit
curves, in the same image order as the run's heatmap arrays.

##### `mthesis.explainable.faithfulness.summarize_faithfulness`

```python
summarize_faithfulness(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame
```

Mean/std of both AUCs per group, with flattened column names.

#### `mthesis.explainable.gradient_shap`

GradientShap (expected gradients) pixel attributions for a scalar-output model.

##### `mthesis.explainable.gradient_shap.gradient_shap`

```python
gradient_shap(model: nn.Module, x: torch.Tensor, baseline: torch.Tensor, n_samples: int, chunk: int, seed: int) -> tuple[torch.Tensor, float]
```

Mean of (x - b) * grad f(b + a (x - b)) over noisy baselines b, a ~ U(0, 1).

Returns the (C, H, W) attribution and its completeness gap
|sum(attr) - (f(x) - f(baseline))|, which shrinks as n_samples grows.

#### `mthesis.explainable.heatmap_metrics`

Shared heatmap-comparison metrics for the MLP and ResNet explanation scripts.

Complements the cosine similarity computed inline in the explanation scripts:
Spearman compares only the *ranking* of pixels, so it is invariant to any
monotone rescaling of the attributions and less dominated by the few
highest-magnitude pixels than cosine.

##### `mthesis.explainable.heatmap_metrics.spearman_corr`

```python
spearman_corr(a: np.ndarray | torch.Tensor, b: np.ndarray | torch.Tensor) -> float
```

Spearman rank correlation between two heatmaps (any equal shape).

Accepts numpy arrays or CPU torch tensors; both are flattened. Ties get
average ranks (relevant for the zero-padded regions of the ResNet
common-frame heatmaps). Returns NaN when either heatmap is constant, where
rank correlation is undefined.

#### `mthesis.explainable.lrp`

LRP pixel attributions for scalar-output models on timm ResNet backbones.

##### `mthesis.explainable.lrp.TimmResNetBlockCanonizer`

```python
TimmResNetBlockCanonizer() -> None
```

Bases: <code>[AttributeCanonizer](#zennit.canonizers.AttributeCanonizer)</code>

Routes the in-place residual add of timm blocks through a hookable Sum.

Without it the add passes the full relevance to both branches, doubling it
at every block. Assumes plain (no SE) blocks in eval mode.

##### `mthesis.explainable.lrp.TimmResNetCanonizer`

```python
TimmResNetCanonizer() -> None
```

Bases: <code>[CompositeCanonizer](#zennit.canonizers.CompositeCanonizer)</code>

zennit's ResNetCanonizer for timm instead of torchvision ResNets.

##### `mthesis.explainable.lrp.lrp`

```python
lrp(model: nn.Module, x: torch.Tensor, low: torch.Tensor, high: torch.Tensor, layer_map: Sequence[tuple[tuple[type[nn.Module], ...], Hook]] = ()) -> tuple[torch.Tensor, float]
```

EpsilonGammaBox LRP of the scalar output, seeded with the output itself.

``low``/``high`` are the per-pixel input bounds of the ZBox input rule;
``layer_map`` rules take precedence over the composite's own.
Returns the (C, H, W) relevance and its conservation gap
|sum(relevance) - f(x)|, the share absorbed by biases and stabilizers.

##### `mthesis.explainable.lrp.lrp_batch`

```python
lrp_batch(model: nn.Module, x: torch.Tensor, low: torch.Tensor, high: torch.Tensor, layer_map: Sequence[tuple[tuple[type[nn.Module], ...], Hook]] = ()) -> tuple[torch.Tensor, torch.Tensor]
```

:func:`lrp` of every sample of a batch: (B, C, H, W) relevance and (B,) gaps.

Each sample's relevance depends only on its own forward pass, as long as
the model mixes no samples (eval mode).

#### `mthesis.explainable.mlp_clever_hans`

Clever Hans checks for MLPs trained on MNIST with the corner artifact.

Two questions, both asked of the model itself rather than of a concept probe:

    behaviour    accuracy on clean, stamped (the training cue) and swapped
                 (cue on the negative class) test sets, and the prediction on a
                 blank image with and without the square
    attribution  IG, GradientShap and LRP heatmaps of the predicted-class logit
                 and the share of positive relevance inside the square

##### `mthesis.explainable.mlp_clever_hans.Behaviour`

Bases: <code>[BaseModel](#pydantic.BaseModel)</code>

Digit accuracy and, per class, shares of its images by predicted digit.

``<cls>_correct``: predicted digit in the class, ``<cls>_true_correct``:
predicted digit is the label. A digit in neither class is incorrect for
both, but counts in neither ``neg_as_pos`` nor ``pos_as_neg``.

##### `mthesis.explainable.mlp_clever_hans.ClassLogit`

```python
ClassLogit(model: MLP, digit: int) -> None
```

Bases: <code>[Module](#torch.nn.Module)</code>

Scalar output of one class logit, the form every attribution method takes.

##### `mthesis.explainable.mlp_clever_hans.attribute`

```python
attribute(method: Method, model: nn.Module, x: torch.Tensor, samples: int, seed: int) -> tuple[Heatmap, float]
```

(28, 28) heatmap of a scalar-output model and its completeness gap.

##### `mthesis.explainable.mlp_clever_hans.behaviour_metrics`

```python
behaviour_metrics(pred: torch.Tensor, labels: torch.Tensor, pos: set[int], neg: set[int]) -> Behaviour
```

Digit accuracy and the error split of each class, see ``Behaviour``.

##### `mthesis.explainable.mlp_clever_hans.blank_inputs`

```python
blank_inputs() -> dict[str, torch.Tensor]
```

An all-black image (in normalized units) without and with the square.

##### `mthesis.explainable.mlp_clever_hans.closed_set_logits`

```python
closed_set_logits(model: MLP, images: torch.Tensor, digits: list[int], steering: tuple[torch.Tensor, int] | None = None) -> torch.Tensor
```

Logits of the given digits only, optionally with a (vector, layer) added to the activations.

##### `mthesis.explainable.mlp_clever_hans.collect`

```python
collect(loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]
```

All images and labels of a loader.

##### `mthesis.explainable.mlp_clever_hans.condition_images`

```python
condition_images(clean: torch.Tensor, labels: torch.Tensor, pos: set[int], neg: set[int]) -> dict[str, torch.Tensor]
```

The test set per condition; swapped puts the square on the negatives.

##### `mthesis.explainable.mlp_clever_hans.explain_image`

```python
explain_image(model: MLP, x: torch.Tensor, digits: list[int], samples: int, seed: int) -> tuple[int, dict[Method, tuple[Heatmap, float]]]
```

Predicted digit of one image and its heatmap and gap per method.

##### `mthesis.explainable.mlp_clever_hans.first_per_digit`

```python
first_per_digit(labels: torch.Tensor, digits: set[int], n: int) -> list[int]
```

Indices of the first ``n`` images of each digit, in dataset order.

##### `mthesis.explainable.mlp_clever_hans.pos_probability`

```python
pos_probability(logits: torch.Tensor, digits: list[int], pos: set[int]) -> float
```

Softmax mass of the positive digits among the experiment's digits.

##### `mthesis.explainable.mlp_clever_hans.predict`

```python
predict(model: MLP, images: torch.Tensor, digits: list[int], steering: tuple[torch.Tensor, int] | None = None) -> torch.Tensor
```

Predicted digit per image, the argmax over the experiment's digits.

##### `mthesis.explainable.mlp_clever_hans.share`

```python
share(hit: torch.Tensor, among: torch.Tensor) -> float
```

Share of ``among`` where ``hit`` holds.

##### `mthesis.explainable.mlp_clever_hans.square_share`

```python
square_share(heatmap: Heatmap) -> float
```

Share of the positive relevance that falls inside the square.

##### `mthesis.explainable.mlp_clever_hans.stamp`

```python
stamp(images: torch.Tensor, labels: torch.Tensor, digits: set[int]) -> torch.Tensor
```

Images with the square on those whose label is in ``digits``.

#### `mthesis.explainable.mlp_zero_or_one_explanations`

Integrated-gradients pixel explanations for the MLP zero-vs-one experiment.

Source and target model get the *same* MNIST image. A linear concept probe is
stitched onto the cut layer (front part of the MLP via
:func:`~mthesis.models.vision_models.stitched_mlp.extract_part_mlp` + the probe as
a linear head), and integrated gradients attribute the concept logit back to
the input pixels. This shows which pixels the trained source classifier (on
source activations) focuses on, compared with the pixels the transferred
classifiers (on target activations) focus on.

Stitched heads compared per run:

    src         source front + trained source probe ``v_S``
    tgt         target front + trained target probe ``v_T`` (reference)
    fwd_ortho   target front + forward-transferred ``v_S`` through ``A_ortho``
    geo_ortho   target front + geometry-transferred ``v_S`` through ``A_ortho``
    fwd_ls      same as fwd_ortho with the least-squares map
    geo_ls      same as geo_ortho with the least-squares map
    rand        target front + norm-matched random vector (negative control:
                the noise floor every transferred head must beat)

Outputs (under ``<run_dir>/explanations/`` per run):

    heatmaps.npz                 images, labels + one ``(N, 28, 28)`` heatmap
                                 array per head
    heatmap_cosine_sims.csv      per-image cosine similarity + Spearman rank
                                 correlation between the src heatmap and every
                                 other head's heatmap
    faithfulness.csv             per image/head: deletion/insertion AUC of the
                                 head's own IG heatmap (see
                                 :mod:`mthesis.explainable.faithfulness`)
    faithfulness_curves.npz      the raw deletion/insertion logit curves
    img<i>_digit<d>.png          input image + all heatmaps side by side

plus aggregated CSVs across runs under ``<files_dir>/explanations/``.

Needs the run artifacts from the main pipeline (models, probes, affine maps);
invoked via ``mthesis.run.mlp.run_explainmethods_mlp`` (pipeline stage 5).

##### `mthesis.explainable.mlp_zero_or_one_explanations.StitchedClassifier`

```python
StitchedClassifier(model_ckpt: Path, layer_idx: int, v: np.ndarray, b: np.ndarray, device: torch.device) -> None
```

Bases: <code>[Module](#torch.nn.Module)</code>

Front part of an MLP up to the cut layer with a probe stitched on top.

Maps an input image to the scalar concept logit ``act @ v.T + b``, where
``act`` is the post-ReLU activation at the cut layer -- the same raw
activations the probes were fit on (their intercepts are rebased to raw
activations in create_model_files).

##### `mthesis.explainable.mlp_zero_or_one_explanations.build_stitched_heads`

```python
build_stitched_heads(params: Params, paths: dict[str, Path], rand_seed: int) -> dict[str, StitchedClassifier]
```

One stitched classifier per concept vector, keyed by ``HEAD_NAMES``.

``src`` runs on the source model's front part, everything else on the
target model's front part. ``rand`` is the negative control: a random
direction with ``v_T``'s norm and bias, seeded per run.

##### `mthesis.explainable.mlp_zero_or_one_explanations.explain_run`

```python
explain_run(run_idx: int, params: Params, ckpts_root: Path, n_per_class: int, ig_steps: int, faith_steps: int, add_artifact: bool = False) -> tuple[list[dict], list[dict]]
```

One run's heatmaps + metrics: (cosine rows, faithfulness rows).

##### `mthesis.explainable.mlp_zero_or_one_explanations.head_names`

```python
head_names(paths: dict[str, Path]) -> tuple[str, ...]
```

``HEAD_NAMES`` extended with fwd/geo heads of the run's extra maps
(e.g. cond-banded, identity), matching the ResNet explanation script.

##### `mthesis.explainable.mlp_zero_or_one_explanations.integrated_gradients`

```python
integrated_gradients(model: nn.Module, x: torch.Tensor, baseline: torch.Tensor, steps: int = 64, chunk: int | None = None) -> tuple[torch.Tensor, float]
```

Integrated gradients of a scalar-output model for one image.

**Parameters:**

- **model** (<code>[Module](#torch.nn.Module)</code>) – maps a batch of images to a ``(B,)`` scalar logit.
- **x** (<code>[Tensor](#torch.Tensor)</code>) – one image, shape ``(1, C, H, W)``.
- **baseline** (<code>[Tensor](#torch.Tensor)</code>) – same shape as ``x``.
- **steps** (<code>[int](#int)</code>) – Riemann-midpoint interpolation steps.
- **chunk** (<code>[int](#int) | None</code>) – interpolation points per forward/backward batch (memory bound
for large inputs, e.g. 224x224 ResNet). ``None`` -> all at once.

**Returns:**

- <code>[Tensor](#torch.Tensor)</code> – ``(attr, completeness_err)`` -- attributions with the shape of ``x[0]``
- <code>[float](#float)</code> – and the absolute gap between ``attr.sum()`` and ``f(x) - f(baseline)``
- <code>[tuple](#tuple)[[Tensor](#torch.Tensor), [float](#float)]</code> – (should be ~0; large values mean ``steps`` is too small).

##### `mthesis.explainable.mlp_zero_or_one_explanations.plot_heatmap_row`

```python
plot_heatmap_row(image: np.ndarray, heatmaps: dict[str, np.ndarray], digit: int, save_path: Path) -> None
```

Input image + one IG heatmap per head, on a shared symmetric scale.

##### `mthesis.explainable.mlp_zero_or_one_explanations.run_mlp_explanations`

```python
run_mlp_explanations(params_json: str | Path, experiment: Experiment, device: torch.device, ckpts_root: Path = Path('ckpts'), n_per_class: int = 5, ig_steps: int = 128, faith_steps: int = 48, runs: list[int] | None = None, add_artifact: bool = False, arch: str = 'mlp') -> Path
```

IG heatmaps + heatmap cosine sims + faithfulness AUCs for every run.

Returns the directory holding the aggregated CSVs.

##### `mthesis.explainable.mlp_zero_or_one_explanations.select_test_images`

```python
select_test_images(params: Params, run_idx: int, n_per_class: int, add_artifact: bool = False) -> tuple[torch.Tensor, torch.Tensor]
```

First ``n_per_class`` test images per digit, in loader order.

The test loader is deterministic (no shuffle, fixed class filter), so the
same images are picked on every machine.

#### `mthesis.explainable.resnet_watermark_explanations`

Reusable primitives for ResNet integrated-gradients explanations.

Used by mthesis.run.resnet.run_explainmethods_resnet (the pipeline's explanation
stage): a stitched probe-on-backbone classifier, original-image-frame
alignment of heatmaps across models with different eval preprocessing,
watermark-box bookkeeping, and the side-by-side heatmap panel plot.

The two timm models use different eval preprocessing (crop_pct 0.95 vs 0.875),
so raw input-tensor heatmaps are spatially misaligned between source and
target. Every heatmap is therefore mapped back through its model's
Resize+CenterCrop geometry into the ORIGINAL image frame and resampled onto a
common ``COMMON_HW`` grid before anything is compared or saved.

##### `mthesis.explainable.resnet_watermark_explanations.StitchedResnetClassifier`

```python
StitchedResnetClassifier(model: nn.Module, cut_layer: str, v: np.ndarray, b: np.ndarray, device: torch.device, tau: float | None = None) -> None
```

Bases: <code>[Module](#torch.nn.Module)</code>

ResNet front stages up to the cut layer with a probe stitched on top.

Maps an input image to a scalar concept logit pooled over the per-token
probe logits ``token_p(front(x)) @ v.T + b`` -- the probes are fit on
individual cut-layer tokens (watermark-covered vs uncovered), so the
image-level score answers "is any token watermarked?".

Pooling: with ``tau=None`` the hard maximum (the scoring rule used
elsewhere in the pipeline); with a float ``tau`` the smooth relaxation
``tau * logsumexp(logits / tau)``. Integrated gradients NEEDS the smooth
version: the gradient of a hard max flows through exactly one token, and
the argmax switches constantly along the IG path, so the 128-step Riemann
sum cannot integrate it (completeness gaps in the thousands). The
relaxation upper-bounds the max by at most ``tau * log(n_tokens)`` and
converges to it as ``tau -> 0``. The backbone is shared (referenced, not
copied) across the heads of one model.

###### `mthesis.explainable.resnet_watermark_explanations.StitchedResnetClassifier.token_logits`

```python
token_logits(x: torch.Tensor) -> torch.Tensor
```

Per-token probe logits, shape ``(B, H*W)``.

##### `mthesis.explainable.resnet_watermark_explanations.heatmap_to_common_frame`

```python
heatmap_to_common_frame(hm: torch.Tensor, img_w: int, img_h: int, transform: Transform, common: int = COMMON_HW) -> torch.Tensor
```

Map an input-tensor heatmap back to the original image frame.

Undoes the model's ``Resize(shorter=resize_size) -> CenterCrop(crop_size)``
geometry: the ``(crop, crop)`` heatmap is pasted at the crop offset inside
the resized-image canvas (pixels outside the crop carry zero attribution),
then the canvas is resampled to a ``(common, common)`` grid. The aspect
distortion of that last resize is identical for source and target on the
same image, so common-frame heatmaps are pixel-aligned across models.

##### `mthesis.explainable.resnet_watermark_explanations.image_to_common_frame`

```python
image_to_common_frame(img: Image.Image, common: int = COMMON_HW) -> np.ndarray
```

Original image resampled onto the common grid (for the input panels).

##### `mthesis.explainable.resnet_watermark_explanations.plot_heatmap_row`

```python
plot_heatmap_row(image: np.ndarray, heatmaps: dict[str, np.ndarray], title: str, save_path: Path) -> None
```

Input image + one common-frame IG heatmap per head, per-panel scale.

Each head gets its own symmetric vmin/vmax and colorbar: heads like the
geo-transferred maps through ill-conditioned ``A`` can be 100-1000x
larger in magnitude than src/tgt, and a shared scale washes those out to
near-white. Per-panel scaling trades cross-head magnitude comparability
for actually seeing structure in every panel.

##### `mthesis.explainable.resnet_watermark_explanations.watermark_box_common`

```python
watermark_box_common(img_w: int, img_h: int, watermark: Image.Image, common: int = COMMON_HW, args: SimpleNamespace | None = None) -> tuple[int, int, int, int]
```

Watermark box ``(x0, y0, x1, y1)`` on the common grid.

``args`` must match whatever stamp params were actually used to produce
the watermarked image (``stamp_args()`` default otherwise), or the box
won't line up with where the watermark actually landed.

##### `mthesis.explainable.resnet_watermark_explanations.watermark_mass_fraction`

```python
watermark_mass_fraction(hm: np.ndarray, box: tuple[int, int, int, int]) -> float
```

Share of total |attribution| that falls inside the watermark box.

### `mthesis.metrics`

#### `mthesis.metrics.a_diagnostics`

##### `mthesis.metrics.a_diagnostics.aggregate_a_diagnostics`

```python
aggregate_a_diagnostics(folder_dir: Path, all_rows: list[dict]) -> pd.DataFrame | None
```

Write ``aggregated_A_diagnostics.csv`` + a per (map_type, centered) summary.

##### `mthesis.metrics.a_diagnostics.diagnose_A`

```python
diagnose_A(A_path: Path, src_h5_path: Path, tgt_h5_path: Path, src_layer_idx: int, tgt_layer_idx: int, save_path: Path | None = None, src_clf_path: Path | None = None, tgt_clf_path: Path | None = None, delta: float | None = None, cond_target: float | None = None, device: torch.device | None = None, decile_tie_tol: float | None = None, geo_rtol: float | None = None) -> pd.DataFrame
```

Spectral, residual and concept-vector diagnostics of one affine map.

With ``decile_tie_tol`` set, ``v_S_energy_frac_bottom_decile`` is NaN when
the singular values at the decile edge differ by less than that fraction of
the largest (e.g. an orthogonal A), where the bottom subspace is arbitrary.
``geo_rtol`` is the singular-value cutoff of the pseudo-inverse behind
``v_geo`` (default: torch's).

#### `mthesis.metrics.pearson_transfer_table`

##### `mthesis.metrics.pearson_transfer_table.append_pearson_rows`

```python
append_pearson_rows(rows: list[dict], csv_path: Path = DEFAULT_PEARSON_CSV_PATH) -> Path
```

Upsert ``rows`` into the shared Pearson-correlation CSV.

Keyed on :data:`PEARSON_CSV_KEY_COLUMNS`: a row whose key already exists
in the file is replaced by the new one (re-running a stage refreshes its
numbers instead of piling up stale duplicates); new keys are appended.
The header is written once, on first creation.

##### `mthesis.metrics.pearson_transfer_table.compute_pearson_transfer_row`

```python
compute_pearson_transfer_row(A_type: str, experiment: str, source_model: str, target_model: str, split: Split, run: int | str, X_src: torch.Tensor, Y_src: torch.Tensor, A: torch.Tensor, b: torch.Tensor, var_tol: float = DEFAULT_VAR_TOL, fisher_eps: float = DEFAULT_FISHER_EPS) -> dict
```

One CSV row: raw + post-transfer Pearson stats for one fitted map.

``X_src``/``Y_src`` must be row-aligned (same N examples, same order --
only the row *count* is checked here, ordering is the caller's contract)
held-out activations, i.e. **not** the rows ``A``/``b`` were fit on.
``run`` identifies which fit produced ``A``/``b`` (e.g. a seed/run index);
pass a constant (e.g. ``0``) for pipelines with a single fixed model pair.

##### `mthesis.metrics.pearson_transfer_table.pearson_transfer_rows`

```python
pearson_transfer_rows(experiment: str, source_model: str, target_model: str, split: Split, run: int | str, X_src: torch.Tensor, Y_src: torch.Tensor, maps: dict[str, tuple[torch.Tensor, torch.Tensor]], var_tol: float = DEFAULT_VAR_TOL, fisher_eps: float = DEFAULT_FISHER_EPS) -> list[dict]
```

One row per ``maps`` entry (``{A_type: (A, b)}``), all scored against the
same held-out, row-aligned ``(X_src, Y_src)`` pair.

#### `mthesis.metrics.probe_comparison`

##### `mthesis.metrics.probe_comparison.acc_table`

###### `mthesis.metrics.probe_comparison.acc_table.calculate_model_accuracies`

```python
calculate_model_accuracies(model_path: Path, data_loaders: tuple[DataLoader, DataLoader, DataLoader], save_path: Path, device: torch.device, model_name: str, stitched_mlp: bool = False, splits: tuple[str, ...] = ('Train', 'Val', 'Test')) -> list
```

@param model: MLP model, StitchedMLP model
@param test_loader: test loader, MNIST
@param device: device
@return: accuracy

###### `mthesis.metrics.probe_comparison.acc_table.stitching_table`

```python
stitching_table(preds: dict[str, torch.Tensor], labels: torch.Tensor, target: str = 'Target') -> pd.DataFrame
```

Top-1 accuracy and agreement with ``target`` per model, from predictions on the same images.

##### `mthesis.metrics.probe_comparison.concept_vector_accuracy`

Concept vectors scored as pos-vs-neg classifiers: ``pred = X @ v.T + b > 0``.

###### `mthesis.metrics.probe_comparison.concept_vector_accuracy.calibrate`

```python
calibrate(vectors: dict[str, ConceptVector], acts: dict[str, np.ndarray], y: np.ndarray) -> dict[str, ConceptVector]
```

Diff-of-means vectors (bias 0 by construction) get the midpoint bias; logistic ones keep theirs.

###### `mthesis.metrics.probe_comparison.concept_vector_accuracy.classifier_metrics`

```python
classifier_metrics(X: np.ndarray, y: np.ndarray, v: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]
```

Accuracy, share of negatives read as positive, share of positives read as negative, ROC-AUC.

###### `mthesis.metrics.probe_comparison.concept_vector_accuracy.midpoint_bias`

```python
midpoint_bias(v: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray
```

Bias that puts the boundary halfway between the projected class means.

###### `mthesis.metrics.probe_comparison.concept_vector_accuracy.scored_on`

```python
scored_on(vector: str) -> str
```

The model whose activations a vector reads: ``*_S`` the source's, all others the target's.

##### `mthesis.metrics.probe_comparison.cosine_sim_table`

###### `mthesis.metrics.probe_comparison.cosine_sim_table.cos_sim_vectors`

```python
cos_sim_vectors(a: torch.Tensor, b: torch.Tensor) -> float
```

Cosine similarity between two flattened vectors.

##### `mthesis.metrics.probe_comparison.roc_auc_table`

###### `mthesis.metrics.probe_comparison.roc_auc_table.compute_auc`

```python
compute_auc(y_true: torch.Tensor, X: torch.Tensor, v: torch.Tensor, b: torch.Tensor) -> float
```

y_true: [num_samples]
X:  [num_samples, dim]
v:  [1, dim]
b : [1]

#### `mthesis.metrics.representation_alignment`

#### `mthesis.metrics.resnet_eval`

##### `mthesis.metrics.resnet_eval.filter_steer_keys`

```python
filter_steer_keys(keys: list[str], maps: list[str] | None) -> list[str]
```

Keep only the transferred vectors of ``maps`` (``None`` -> keep everything).

The alpha sweep costs one forward pass per (key, alpha, image), so it is
the stage that a long ``extra_maps`` list -- a cond_target sweep -- makes
expensive. Restricting it lets the sweep answer the detection question
(ROC-AUC of the pullback vs cond(A), which is where cond_target actually
moves anything) without paying for causal sweeps along maps that only
differ in conditioning. Base keys are always kept: they are the
target-native ceiling and the random control every panel is read against.

##### `mthesis.metrics.resnet_eval.resnet_clf_steering`

```python
resnet_clf_steering(params: Params, paths: dict[str, Path], concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict
```

Probe steering on the tow-truck target tokens (entanglement probe).

##### `mthesis.metrics.resnet_eval.resnet_model_steering`

```python
resnet_model_steering(params: Params, paths: dict[str, Path], concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict
```

Inject ``alpha * v`` at the cut layer of the target ResNet on tow-truck imgs.

Returns ``{"alphas", "curves", "tow_acc", "gtruck_rank"}`` where ``curves``
is the fraction driven to garbage truck per concept vector (the quantity the
overview's ``model_steering.npz`` plots).

##### `mthesis.metrics.resnet_eval.steer_keys`

```python
steer_keys(concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]]) -> list[str]
```

Remove v_S and vmean_S from concept vectors

#### `mthesis.metrics.steering`

##### `mthesis.metrics.steering.clever_hans_removal`

Steer the Clever Hans square out of a target MLP with a square probe fitted on a source MLP.

The square probe is the diff-of-means of the same images with and without the
square, so it encodes the artifact alone. It is fitted on a source model's
activations, pushed forward through an affine map into the target's layer and
added there, as in model steering: ``h' = h + alpha * v / |v|``, so alpha < 0
removes the square and alpha > 0 adds it.

###### `mthesis.metrics.steering.clever_hans_removal.fit_maps`

```python
fit_maps(src_acts: np.ndarray, tgt_acts: np.ndarray, device: torch.device) -> dict[str, np.ndarray]
```

Linear part A of the orthogonal, least-squares and identity map from source to target activations.

###### `mthesis.metrics.steering.clever_hans_removal.layer_activations`

```python
layer_activations(model: MLP, images: torch.Tensor, layer_idx: int) -> np.ndarray
```

Post-ReLU activations of ``layer_idx`` for all images.

###### `mthesis.metrics.steering.clever_hans_removal.removal_rows`

```python
removal_rows(model: MLP, conditions: dict[str, torch.Tensor], labels: torch.Tensor, vectors: dict[str, ConceptVector], alphas: np.ndarray, layer_idx: int, digits: list[int], pos: set[int], neg: set[int], meta: tuple[str, int]) -> list[RemovalRow]
```

Behaviour of the steered model per vector, alpha and test condition; ``meta`` is (concept, run).

###### `mthesis.metrics.steering.clever_hans_removal.select_alpha`

```python
select_alpha(frame: pd.DataFrame) -> pd.DataFrame
```

Test rows at the alpha with the best validation accuracy per vector and condition; ties go to the smallest |alpha|.

###### `mthesis.metrics.steering.clever_hans_removal.square_probe`

```python
square_probe(clean_acts: np.ndarray, stamped_acts: np.ndarray) -> ConceptVector
```

Diff-of-means probe for 'has the square' on paired activations.

###### `mthesis.metrics.steering.clever_hans_removal.transfer_probe`

```python
transfer_probe(probe: ConceptVector, maps: dict[str, np.ndarray]) -> dict[str, ConceptVector]
```

The probe pushed forward through every map, named fwd_<map>.

##### `mthesis.metrics.steering.model_steering`

###### `mthesis.metrics.steering.model_steering.compute_model_steering`

```python
compute_model_steering(concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]], model_path: Path, mnist_loaders: tuple[DataLoader, DataLoader, DataLoader], experiment: Experiment, layer_idx: int, n_alphas: int = 80, device: torch.device = torch.device('cuda'), restrict_to_experiment: bool = True) -> dict
```

baseline: #example.pos / (#example.pos / #example.neg)
Steer the model on MNIST test images along each unit-length
concept direction, scaled by alpha, at the specified layer.

##### `mthesis.metrics.steering.model_steering_resnet`

###### `mthesis.metrics.steering.model_steering_resnet.compute_model_steering`

```python
compute_model_steering(concept_vectors: dict, tgt_model: torch.nn.Module, tgt_transform: Transform, steer_classes: dict[str, tuple[int, str]], imagenet_val_dir: Path, cut_layer: str, n_alphas: int = 80, device: torch.device = torch.device('cuda'), keys: list[str] | None = None, alpha_max: float = DEFAULT_ALPHA_MAX) -> dict[str, dict]
```

{class_name: {alphas, curves, gtruck_rank}}, one entry per steer_classes class.

Steer the target model on ImageNet val images along each unit-length
concept direction, scaled by alpha, at the specified target layer.

``keys`` is forwarded to ``_model_steering_for_paths``: leave it unset for
the target-space directions, or pass ``SOURCE_STEER_KEYS`` together with
the source model/transform to sweep the source model instead.

###### `mthesis.metrics.steering.model_steering_resnet.compute_source_model_steering`

```python
compute_source_model_steering(concept_vectors: dict, src_model: torch.nn.Module, src_transform: Transform, steer_classes: dict[str, tuple[int, str]], imagenet_val_dir: Path, cut_layer: str, n_alphas: int = 80, device: torch.device = torch.device('cuda'), alpha_max: float = DEFAULT_ALPHA_MAX) -> dict[str, dict]
```

Same sweep as ``compute_model_steering``, run on the *source* model.

Uses the source-space directions (``SOURCE_STEER_KEYS``) added at the
source cut layer, so no A-map is involved: this is the own-model
reference the transferred target curves are compared against.

###### `mthesis.metrics.steering.model_steering_resnet.load_steering_npz`

```python
load_steering_npz(path: Path, n_images: float = np.nan) -> dict
```

Inverse of :func:`save_steering_npz`, as a ``compute_model_steering`` result.

Lets the collapsed tables be rebuilt from an already-written sweep --
``steering_long_table(load_steering_npz(p))`` -- without re-running the
forward passes. ``n_images`` is not part of the payload, so it is passed
in (the tables carry it as a column).

###### `mthesis.metrics.steering.model_steering_resnet.steering_long_table`

```python
steering_long_table(results: dict[str, dict]) -> pd.DataFrame
```

The uncollapsed sweeps as one long table: a row per (class, direction, alpha).

Columns: the fraction of the steer class' images predicted garbage truck
and the mean garbage-truck rank over all 1000 ImageNet classes
(``frac_full`` / ``rank_full``), plus the same two quantities in the
restricted five-class label space of ``TRUCK_CLASSES_WNID``
(``frac_subset`` / ``rank_subset``) -- there ``frac_subset`` is the
fraction whose restricted argmax is garbage truck, i.e. the ``rank_subset
== 1`` share.

###### `mthesis.metrics.steering.model_steering_resnet.subset_summary_table`

```python
subset_summary_table(results: dict[str, dict]) -> pd.DataFrame
```

Collapse every sweep to the truck-subset scalars, one row per (class, direction).

For each steer class and concept direction: the unsteered (alpha ~ 0)
values, the peak restricted garbage-truck fraction and the minimum mean
restricted rank over ``PEAK_ALPHA_MIN < alpha <= PEAK_ALPHA_MAX``, and the
alphas where those occur. The 1000-class fraction/rank at the same alphas
ride along so the restricted and unrestricted views sit side by side.

##### `mthesis.metrics.steering.probe_steering`

###### `mthesis.metrics.steering.probe_steering.compute_probe_steering`

```python
compute_probe_steering(concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]], tgt_acts_loaders_binarylabels: dict, tgt_clf_path: Path, device: torch.device, n_alphas: int = 19) -> dict
```

Move test activations along unit length concept direction, measure how often target classifier predict class 1

###### `mthesis.metrics.steering.probe_steering.make_symmetric_alphas`

```python
make_symmetric_alphas(hi: float, n_alphas: int) -> np.ndarray
```

Log-spaced steering magnitudes, symmetric around 0 in `[-hi+1, hi-1]`.

#### `mthesis.metrics.tow_truck_wm_ranks`

Clean vs. watermarked predictions on the tow-truck VALIDATION images.

Runs the pretrained source (``resnet18.a1_in1k``) and target
(``resnet18.tv_in1k``) models on every clean tow-truck validation image
(``data/images/ImageNet/imagenet_val/nologo/n04461696``) and on its watermarked
variant (default stamp: center, scale 0.35, opacity 0.5), then reports how the
predicted ranking moves:

* per image / model / condition: the top-10 predicted classes (rank 1..10, no
  probabilities) plus the ranks of the tow-truck (864) and garbage-truck (569)
  classes -> ``tow_truck_val_top10_ranks.csv``;
* per model / condition: the mean tow-truck and garbage-truck rank over all
  images -> ``tow_truck_val_mean_ranks.csv`` (also printed).

Run from the repo root::

    python -m mthesis.metrics.tow_truck_wm_ranks

##### `mthesis.metrics.tow_truck_wm_ranks.predict_rank_rows`

```python
predict_rank_rows(model_role: ModelRole, model: torch.nn.Module, transform: Transform, paths: list[Path], do_stamp: bool, watermark: Image.Image, info: ImageNetInfo, device: torch.device, batch_size: int = 32) -> list[dict]
```

One row per image: top-10 classes + tow/garbage-truck rank.

### `mthesis.models`

#### `mthesis.models.affine_mappings`

##### `mthesis.models.affine_mappings.fit_extra_maps`

Fits and validates optional extra affine maps (cond, random, identity)
configured under `extra_maps` alongside default LS and Ortho maps.
Supports L2 row-normalization and validates all matrices before saving.

###### `mthesis.models.affine_mappings.fit_extra_maps.constraints_for_spec`

```python
constraints_for_spec(spec: ExtraMapSpec, cond_ls: float | None = None) -> MapConstraints
```

Declared constraints implied by one ``extra_maps`` entry.
* ``cond``: ``cond == projected_cond(cond_target, cond_ls)`` -- the clip
  is exact, so the map is checked against the number it lands on.
  ``cond_ls`` is the plain condition number of the LS map being
  projected; without it only ``cond_target`` is required as an upper
  bound. ``cond_target=1`` yields a scaled orthogonal matrix, so
  (non-)orthogonality is left unchecked for cond maps.

``SPECTRAL_REL_TOL`` is the slack allowed, covering float32 storage of a
float64 projection.

###### `mthesis.models.affine_mappings.fit_extra_maps.fit_and_save_extra_maps`

```python
fit_and_save_extra_maps(specs: ExtraMapSpecs, train_loader: DataLoader, paths: dict[str, Path], device: torch.device, A_ls: torch.Tensor | None = None, normalized: bool = False) -> dict[str, SpectralStats]
```

Fit, validate and save every configured extra map of one run.

###### `mthesis.models.affine_mappings.fit_extra_maps.fit_extra_map`

```python
fit_extra_map(name: str, spec: ExtraMapSpec, train_loader: DataLoader, device: torch.device, A_ls: torch.Tensor | None = None, normalized: bool = False) -> tuple[torch.Tensor, torch.Tensor, SpectralStats]
```

Fit one configured extra map (cond starts from ``A_ls``).

##### `mthesis.models.affine_mappings.map_validation`

Validates spectral constraints on trained affine maps post-fit.

Fails loudly if matrices violate orthogonality, rank, or condition number limits.
Acts as the single source of truth for numerical SVD thresholds (ortho Frobenius
residuals, rank cutoff, absolute singularity guard, and condition slack).

###### `mthesis.models.affine_mappings.map_validation.MapConstraints`

```python
MapConstraints(orthogonal: bool | None = None, full_rank: bool | None = None, cond_min: float | None = None, cond_max: float | None = None, sigma_min_min: float | None = None) -> None
```

Declared constraints of one map type; ``None`` fields are unchecked.

###### `mthesis.models.affine_mappings.map_validation.MapValidationError`

Bases: <code>[RuntimeError](#RuntimeError)</code>

A trained/constructed affine map violates its declared constraints.

###### `mthesis.models.affine_mappings.map_validation.SpectralStats`

```python
SpectralStats(d_tgt: int, d_src: int, sigma_min: float, sigma_max: float, rank: int, is_full_rank: bool, condition_number: float, ortho_residual: float) -> None
```

SVD-derived facts about one map, as reported in the experiment summary.

###### `mthesis.models.affine_mappings.map_validation.effective_condition_number`

```python
effective_condition_number(A: torch.Tensor, rel_tol: float = RANK_REL_TOL) -> float
```

Condition number of ``A`` ignoring numerically-zero directions.

When ``A`` is rank-deficient ``sigma_min == 0`` and the plain condition
number ``sigma_max / sigma_min`` is infinite. This drops singular values
``<= rel_tol * sigma_max`` before taking the ratio, so a rank-deficient LS
map still yields a finite number to calibrate or compare against.

###### `mthesis.models.affine_mappings.map_validation.spectral_stats`

```python
spectral_stats(A: torch.Tensor) -> SpectralStats
```

Compute the summary spectrum of ``A`` (shape (d_tgt, d_src)).

Runs in float64 so the check measures the *stored matrix*, not float32
round-off of the check itself (the float32 storage floor is ~3e-7
normalized at d = 2048, far below every tolerance).

###### `mthesis.models.affine_mappings.map_validation.validate_map`

```python
validate_map(A: torch.Tensor, constraints: MapConstraints, name: str) -> SpectralStats
```

Check ``A`` against ``constraints``; raise :class:`MapValidationError`.

Returns the computed :class:`SpectralStats` so callers can log/persist them
without a second SVD.

##### `mthesis.models.affine_mappings.specs`

Config models for the optional extra affine maps and the ResNet A-fit data.

###### `mthesis.models.affine_mappings.specs.AFitSpec`

Bases: <code>[_Spec](#mthesis.models.affine_mappings.specs._Spec)</code>

A staged multi-class ImageNet train sample as A-fit data.

###### `mthesis.models.affine_mappings.specs.CondMap`

Bases: <code>[_Spec](#mthesis.models.affine_mappings.specs._Spec)</code>

Map projected from LS onto condition number ``cond_target``.

###### `mthesis.models.affine_mappings.specs.IdentityMap`

Bases: <code>[_Spec](#mthesis.models.affine_mappings.specs._Spec)</code>

The identity, for models with matching widths.

###### `mthesis.models.affine_mappings.specs.RandomMap`

Bases: <code>[_Spec](#mthesis.models.affine_mappings.specs._Spec)</code>

Seeded Gaussian map, a negative control.

###### `mthesis.models.affine_mappings.specs.dump_extra_maps`

```python
dump_extra_maps(specs: ExtraMapSpecs) -> dict[str, dict[str, object]]
```

JSON form with only the keys the config set, so hashes of it are stable.

###### `mthesis.models.affine_mappings.specs.parse_extra_maps`

```python
parse_extra_maps(raw: object) -> ExtraMapSpecs
```

Validate an ``extra_maps`` config block: names and per-type keys.

##### `mthesis.models.affine_mappings.train_cond_bounded_mapping`

###### `mthesis.models.affine_mappings.train_cond_bounded_mapping.project_to_cond_target`

```python
project_to_cond_target(A: Float[torch.Tensor, 'm n'], cond_target: float) -> Float[torch.Tensor, 'm n']
```

Return the spectral projection of ``A`` with ``cond <= cond_target``.

Singular values are clipped into ``[sigma_max / cond_target, sigma_max]``:

    sigma'_j = clip(sigma_j, sigma_max / kappa, sigma_max),
    A' = U diag(sigma') V^T.

When ``A`` is worse-conditioned than the target (always the case for a
rank-deficient LS map) the result lands exactly at ``cond_target``; when
``A`` is already better-conditioned the clip is a no-op. ``cond_target=1``
lifts every singular value to ``sigma_max``, i.e. ``sigma_max`` times the
polar factor ``U V^T`` of ``A``.

###### `mthesis.models.affine_mappings.train_cond_bounded_mapping.projected_cond`

```python
projected_cond(cond_target: float, cond_ls: float) -> float
```

Condition number :func:`project_to_cond_target` produces from ``A_ls``.

``cond_ls`` is the plain ``sigma_max / sigma_min`` of the LS map (``inf``
when rank-deficient). Shared by the trainer's docstring contract and by
``fit_extra_maps.constraints_for_spec`` so validation checks the number
the clip actually lands on.

###### `mthesis.models.affine_mappings.train_cond_bounded_mapping.refit_bias`

```python
refit_bias(train_loader: DataLoader, A: Float[torch.Tensor, 'd_tgt d_src'], device: torch.device, normalized: bool = False) -> Float[torch.Tensor, ' d_tgt']
```

``b = mean(Y) - A @ mean(X)`` over the map-fitting training set.

###### `mthesis.models.affine_mappings.train_cond_bounded_mapping.train_affine_mapping_cond_bounded`

```python
train_affine_mapping_cond_bounded(train_loader: DataLoader, cond_target: float, A_ls: Float[torch.Tensor, 'd_tgt d_src'] | None = None, device: torch.device | None = None, normalized: bool = False) -> tuple[Float[torch.Tensor, 'd_tgt d_src'], Float[torch.Tensor, ' d_tgt']]
```

Hard projection of the LS map onto ``cond_target``, then refit ``b``.

**Parameters:**

- **train_loader** (<code>[DataLoader](#torch.utils.data.DataLoader)</code>) – yields (X, Y) activation batches, same loader the other
maps of the run are fit on.
- **cond_target** (<code>[float](#float)</code>) – target condition number kappa >= 1 of the returned map.
- **A_ls** (<code>[Float](#jaxtyping.Float)[[Tensor](#torch.Tensor), 'd_tgt d_src'] | None</code>) – optional pre-fitted LS matrix to project. ``None`` -> fit the
default ridge map here.
- **device** (<code>[device](#torch.device) | None</code>) – override device; default is the LS matrix's device.
- **normalized** (<code>[bool](#bool)</code>) – when ``A_ls`` is None, fit it on L2-row-normalized
activations; the bias refit always matches.

**Returns:**

- <code>([A](#A), [b](#b))</code> – A of shape (d_tgt, d_src) with
- <code>[Float](#jaxtyping.Float)[[Tensor](#torch.Tensor), ' d_tgt']</code> – ``cond(A) == projected_cond(cond_target, cond(A_ls))``,
- <code>[tuple](#tuple)[[Float](#jaxtyping.Float)[[Tensor](#torch.Tensor), 'd_tgt d_src'], [Float](#jaxtyping.Float)[[Tensor](#torch.Tensor), ' d_tgt']]</code> – b of shape (d_tgt,), both detached.

##### `mthesis.models.affine_mappings.train_ridge_regression_mapping`

###### `mthesis.models.affine_mappings.train_ridge_regression_mapping.train_affine_mapping_with_ridge`

```python
train_affine_mapping_with_ridge(train_loader: DataLoader, alpha: float = 0.01, normalized: bool = False) -> tuple[Float[torch.Tensor, 'd_tgt d_src'], Float[torch.Tensor, ' d_tgt']]
```

Also regulizes the Bias

#### `mthesis.models.probes`

##### `mthesis.models.probes.diff_means_probes`

Difference-of-means concept probe.

v_mean = mean(X[y == 1]) - mean(X[y == 0])              (shape (1, dim))

###### `mthesis.models.probes.diff_means_probes.diff_of_means`

```python
diff_of_means(X: Float[np.ndarray, 'n d'], y: Real[np.ndarray, 'n ...']) -> Float[np.ndarray, '1 d']
```

Class-mean-difference direction.

**Parameters:**

- **X** (<code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), 'n d']</code>) – activations, shape ``(N, dim)``.
- **y** (<code>[Real](#jaxtyping.Real)[[ndarray](#numpy.ndarray), 'n ...']</code>) – binary labels in ``{0, 1}``, shape ``(N,)``.

**Returns:**

- <code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), '1 d']</code> – ``v_mean`` of shape ``(1, dim)`` (row vector, matching the logistic
- <code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), '1 d']</code> – probe's ``coef_``).

###### `mthesis.models.probes.diff_means_probes.train_diff_means_probe`

```python
train_diff_means_probe(X: Float[np.ndarray, 'n d'], y: Real[np.ndarray, 'n ...']) -> tuple[Float[np.ndarray, '1 d'], Float[np.ndarray, ' 1']]
```

Fit a difference-of-means probe.

Returns ``(v, b)`` where ``v`` is the class-mean-difference direction of
shape ``(1, dim)`` and ``b`` is a zero bias of shape ``(1,)`` -- the
``v``/``b`` pair persisted to the ``*_vmean.npz`` files.

##### `mthesis.models.probes.logistic_probes`

###### `mthesis.models.probes.logistic_probes.train_classifier`

```python
train_classifier(X_train: Float[np.ndarray, 'n d'], y_train: Real[np.ndarray, ' n'], with_bias: bool, C: float = np.inf, tol: float = 0.0001) -> LogisticRegression
```

Balanced logistic probe, unregularized by default.

On separable data the unregularized fit has no optimum and the solver stops
wherever its float path takes it; a finite ``C`` with a tight ``tol`` makes
the result reproducible across machines.

#### `mthesis.models.vision_models`

##### `mthesis.models.vision_models.mlp`

Main experiment:
784 -> 128 -> 64  -> 32 -> 10 (default), file: params/mlp/mlp_128_64_32.yaml

Architecture robustness:
784 -> 64  -> 32  -> 16 -> 10,           file: params/mlp/mlp_64_32_16_robustness.yaml
784 -> 256 -> 128 -> 64 -> 10,           file: params/mlp/mlp_256_128_64_robustness.yaml

###### `mthesis.models.vision_models.mlp.train_mlp`

```python
train_mlp(train_loader: DataLoader, val_loader: DataLoader, device: torch.device, model_name: str, save_path: Path, epochs: int = 5, lr: float = 0.001, hidden_dims: tuple[int, int, int] = (128, 64, 32)) -> MLP
```

Train a fresh MLP, saving the best-val checkpoint to ``save_path``.

Faithful port of the thesis ``two_models.train_model`` (Adam + StepLR,
best-val checkpointing).

##### `mthesis.models.vision_models.resnet`

Main experiment:
ResNet-18 A1 -> ResNet-18 TV, file: params/resnet/vision_model/resnet18.yaml

Architecture robustness:
ResNet-18 TV -> ResNet-18 A1, file: params/resnet/vision_model/resnet18_robustness.yaml
ResNet-34 A1 -> ResNet-34 TV, file: params/resnet/vision_model/resnet34_robustness.yaml
ResNet-50 A1 -> ResNet-50 TV, file: params/resnet/vision_model/resnet50_robustness.yaml

###### `mthesis.models.vision_models.resnet.gtruck_rank_from_logits`

```python
gtruck_rank_from_logits(logits: torch.Tensor, target_idx: int = GARBAGE_TRUCK_IDX) -> torch.Tensor
```

1-based rank of the ``target_idx`` class in each row of ``logits``.

###### `mthesis.models.vision_models.resnet.load_resnet`

```python
load_resnet(name: str, device: torch.device, input_size: int = RESNET_INPUT_SIZE) -> tuple[nn.Module, Transform]
```

Load a pretrained timm ResNet (eval mode) with its inference transform.

The transform is the checkpoint's own (or tv's, see
:func:`resnet_preprocessing`), except for the input resolution, which is
forced to ``input_size`` -- see :data:`RESNET_INPUT_SIZE`.

###### `mthesis.models.vision_models.resnet.load_vision_model_config`

```python
load_vision_model_config(name: str) -> dict
```

Read one ``params/resnet/vision_model/<name>.yaml`` source/target config.

###### `mthesis.models.vision_models.resnet.preprocessing_suffix`

```python
preprocessing_suffix() -> str
```

Path suffix that keeps activations and ckpts of the two preprocessings apart.

###### `mthesis.models.vision_models.resnet.resnet_preprocessing`

```python
resnet_preprocessing() -> ResnetPreprocessing
```

Inference transform of every ResNet: each checkpoint's own, or tv's for all, from $RESNET_PREPROCESSING.

###### `mthesis.models.vision_models.resnet.run_stages`

```python
run_stages(model: nn.Module, x: torch.Tensor, stages: list[str]) -> torch.Tensor
```

Run `x` through the named ResNet stages, in order.

Flattens before `fc` so the classifier head works whether or not timm's
`global_pool` already flattened its output.

###### `mthesis.models.vision_models.resnet.stages_after`

```python
stages_after(cut_layer: str) -> list[str]
```

Stages strictly after `cut_layer`, ending with global_pool + fc (= part 2).

###### `mthesis.models.vision_models.resnet.stages_upto`

```python
stages_upto(cut_layer: str) -> list[str]
```

Stages from the input up to and including `cut_layer` (= part 1).

###### `mthesis.models.vision_models.resnet.subset_rank_from_logits`

```python
subset_rank_from_logits(logits: torch.Tensor, subset_idx: list[int] = TRUCK_SUBSET_IDX, target_idx: int = GARBAGE_TRUCK_IDX) -> torch.Tensor
```

1-based rank of ``target_idx`` among ``subset_idx`` only (1 .. len(subset)).

``subset_idx`` must contain ``target_idx``. Rank 1 means garbage truck
beats every other class in the subset, i.e. it is the restricted-argmax
prediction; the 1000-class rank of ``gtruck_rank_from_logits`` can be far
worse at the same time.

###### `mthesis.models.vision_models.resnet.transform_input_size`

```python
transform_input_size(transform: Transform) -> int
```

The square input resolution a timm inference ``transform`` crops to.

##### `mthesis.models.vision_models.stitched_mlp`

###### `mthesis.models.vision_models.stitched_mlp.extract_part_mlp`

```python
extract_part_mlp(checkpoint: Path, start: bool, layer_idx: int, device: str | torch.device) -> nn.Sequential
```

Extracts part of the MLP based on the N-th ReLU occurrence.

**Parameters:**

- **checkpoint** (<code>[Path](#pathlib.Path)</code>) – MLP checkpoint to load.
- **start** (<code>[bool](#bool)</code>) – keep the part before the cut instead of the part after it.
- **layer_idx** (<code>[int](#int)</code>) – after the layer_idx-th ReLU the second part starts.
- **device** (<code>[str](#str) | [device](#torch.device)</code>) – device to load the model onto.

##### `mthesis.models.vision_models.stitched_resnet`

###### `mthesis.models.vision_models.stitched_resnet.StitchedResNet`

```python
StitchedResNet(src_model: nn.Module, tgt_model: nn.Module, A_ckpt: Path, cut_layer: str, device: torch.device) -> None
```

Bases: <code>[Module](#torch.nn.Module)</code>

tgt_model:  timm model
A_ckpt:     .npz affine map (source-space -> target-space)
cut_layer:  layer on which we stitch the Resnet together

### `mthesis.preprocess`

#### `mthesis.preprocess.apply_watermark`

Watermark loading, stamping, and cut-layer token-coverage geometry.

The ResNet concept is "watermark present". This module:

* loads the watermark PNG, which already carries its own alpha channel
  (:func:`load_watermark`);
* stamps it onto an image (:func:`apply_watermark`), matching the sizing /
  placement used everywhere in the experiment;
* replays the timm ``Resize`` + ``CenterCrop`` geometry to work out which
  cut-layer tokens the stamp covers (:func:`build_watermark_token_masks` and
  helpers) -- the labels for the token-level probe.

Ported from the thesis ``src/resnet/{add_logo_image,watermark_accuracy}.py`` and
the geometry half of ``src/resnet/resnet_utils.py``.

##### `mthesis.preprocess.apply_watermark.apply_watermark`

```python
apply_watermark(img: Image.Image, watermark: Image.Image, scale: float = DEFAULT_SCALE, opacity: float = DEFAULT_OPACITY, position: WatermarkPosition = DEFAULT_POSITION, margin: float = DEFAULT_MARGIN) -> Image.Image
```

Stamp ``watermark`` onto a copy of ``img`` and return it.

The watermark is resized to ``scale * img_width`` (aspect preserved), placed
at ``position`` with a ``margin`` inset, and alpha-composited at ``opacity``.

##### `mthesis.preprocess.apply_watermark.build_watermark_token_masks`

```python
build_watermark_token_masks(samples: list[tuple[Path, bool]], watermark: Image.Image, transform: Transform, grid_hw: tuple[int, int], args: SimpleNamespace | None = None, min_overlap: float = 0.0) -> np.ndarray
```

Per-sample token coverage mask, ``(N, grid_h*grid_w)`` bool.

Clean samples (``do_stamp=False``) get an all-False row. Image sizes are
read from the file header (no pixel decode).

##### `mthesis.preprocess.apply_watermark.load_watermark`

```python
load_watermark(path: Path) -> Image.Image
```

Load a watermark PNG that already carries its own alpha channel.

##### `mthesis.preprocess.apply_watermark.stamp_args`

```python
stamp_args(scale: float = DEFAULT_SCALE, opacity: float = DEFAULT_OPACITY, position: WatermarkPosition = DEFAULT_POSITION, margin: float = DEFAULT_MARGIN) -> SimpleNamespace
```

Bundle the stamp parameters (shared default across the ResNet pipeline).

##### `mthesis.preprocess.apply_watermark.transform_resize_crop`

```python
transform_resize_crop(transform: Transform, default_resize: int = 256, default_crop: int = 224) -> tuple[int, int]
```

Read ``(resize_shorter_side, crop_size)`` off a timm eval transform.

timm's inference transform is ``Resize(size) -> CenterCrop(size) -> ToTensor
-> Normalize``; falls back to the resnet18 defaults (256 / 224).

##### `mthesis.preprocess.apply_watermark.watermark_box`

```python
watermark_box(img_w: int, img_h: int, wm_w: int, wm_h: int, scale: float, position: WatermarkPosition, margin: float) -> tuple[float, float, float, float]
```

Watermark pixel box ``(x0, y0, x1, y1)`` in ORIGINAL image coordinates.

Mirrors :func:`apply_watermark`'s sizing and placement exactly.

##### `mthesis.preprocess.apply_watermark.watermark_token_mask`

```python
watermark_token_mask(img_w: int, img_h: int, wm_w: int, wm_h: int, grid_h: int, grid_w: int, resize_size: int, crop_size: int, scale: float, position: WatermarkPosition, margin: float, min_overlap: float = 0.0) -> np.ndarray
```

``(grid_h*grid_w,)`` bool mask of tokens the watermark overlaps.

Token order matches ``extract_token_acts`` (``(B, C, H, W).flatten(2)``):
index = row * grid_w + col, row-major. A token is marked when its overlap
with the box exceeds ``min_overlap * token_area`` (0 -> any overlap).

#### `mthesis.preprocess.compute_activations`

##### `mthesis.preprocess.compute_activations.ImageList`

```python
ImageList(paths: list[Path], transform: Transform) -> None
```

Bases: <code>[Dataset](#torch.utils.data.Dataset)[[Tensor](#torch.Tensor)]</code>

Transformed images, in path order.

##### `mthesis.preprocess.compute_activations.binary_loader`

```python
binary_loader(acts: torch.Tensor, labels: np.ndarray, device: torch.device, batch_size: int = 64) -> DataLoader
```

(X, y) loader of per-image features + 0/1 labels, as the metric code wants.

##### `mthesis.preprocess.compute_activations.build_samples`

```python
build_samples(paths: list[Path]) -> tuple[list[tuple[Path, bool]], np.ndarray]
```

Clean + watermarked copy of each image; labels 0 = clean, 1 = watermark.

##### `mthesis.preprocess.compute_activations.extract_token_acts`

```python
extract_token_acts(model: nn.Module, transform: Transform, samples: list[tuple[Path, bool]], watermark: Image.Image, cut_idxs: list[int], device: torch.device, batch_size: int = 32, args: SimpleNamespace | None = None) -> dict[int, torch.Tensor]
```

Per-position (token) activations at the cut layers, idx -> (N, H*W, C).

A is fitted on these tokens because ``StitchedResNet`` applies it as a 1x1
conv (one affine map per spatial position). Stops at the deepest cut layer.

##### `mthesis.preprocess.compute_activations.precompute`

```python
precompute(params: Params, device: torch.device) -> ResnetBundle
```

Load both ResNets once and extract every activation the runs reuse.

Memoised on the cut layer: the first run pays the cost, later runs reuse it.

##### `mthesis.preprocess.compute_activations.predict_labels`

```python
predict_labels(models: dict[str, nn.Module], transform: Transform, paths: list[Path], device: torch.device, batch_size: int = 64, num_workers: int = 4) -> dict[str, torch.Tensor]
```

Top-1 class index per image for every model, no watermark stamping (CPU tensors, N).

##### `mthesis.preprocess.compute_activations.predict_on_samples`

```python
predict_on_samples(model: nn.Module, samples: list[tuple[Path, bool]], watermark: Image.Image, transform: Transform, device: torch.device, batch_size: int = 32, args: SimpleNamespace | None = None) -> tuple[torch.Tensor, torch.Tensor]
```

Full-model top-1 class + garbage-truck rank per sample (both (N,) CPU).

##### `mthesis.preprocess.compute_activations.run_splits`

```python
run_splits(params: Params, run_idx: int, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

The run's stratified train/val/test split (recomputed identically per stage).

##### `mthesis.preprocess.compute_activations.sample_image_level_probe_set`

```python
sample_image_level_probe_set(mask_pos: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

Balanced token set for the *image-level* watermark concept.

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

##### `mthesis.preprocess.compute_activations.sample_token_probe_set`

```python
sample_token_probe_set(mask_pos: np.ndarray, mask_neg: np.ndarray, seed: int, clean_frac: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

K positive and k negative activations from image
Per image: watermark: pos class -> label 1, no watermark: neg class -> label 0

##### `mthesis.preprocess.compute_activations.stratified_split`

```python
stratified_split(labels: np.ndarray, seed: int, frac_train: float = 0.6, frac_val: float = 0.2) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

Per-class (stratified) train/val/test index split.

With fixed pretrained models the only run-to-run variance is this split, so
each run passes a different ``seed``.

##### `mthesis.preprocess.compute_activations.token_grid_hw`

```python
token_grid_hw(n_tokens: int) -> tuple[int, int]
```

``(H, W)`` of the square cut-layer token grid behind an ``H*W`` axis.

##### `mthesis.preprocess.compute_activations.token_probe_splits`

```python
token_probe_splits(img_of_token: np.ndarray, n_images: int, seed: int, frac_train: float = 0.6, frac_val: float = 0.2) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

Image-level train/val/test split mapped onto token rows.

Splitting at the image level keeps every token of one image in a single
split (no leakage of an image's watermark texture across splits). Labels
stay balanced because each image contributes equally many pos/neg tokens.

##### `mthesis.preprocess.compute_activations.write_run_h5`

```python
write_run_h5(path: Path, layer_idx: int, acts: torch.Tensor, labels: np.ndarray, splits: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None
```

Write one model's per-split features to ``.h5`` (shared MLP/ResNet schema).

#### `mthesis.preprocess.convert_watermark_to_rgba`

One-off: turn the raw watermark photo into a keyed RGBA PNG.

The ResNet experiment stamps ``data/images/ImageNet/watermarks/watermark_rgba.png`` onto clean
garbage-truck images. This script builds that PNG from the raw
``data/images/ImageNet/watermarks/watermark.jpg`` by keeping only the yellow->green pixels of
the logo (the recycling arrows) and making everything else transparent, so the
stamp is the logo shape rather than a rectangle.

Run once before the ResNet experiment::

    python -m mthesis.preprocess.convert_watermark_to_rgba

Ported from the thesis ``src/preprocess/watermark_to_rgba.py``. At runtime the
alpha is further keyed by luminance in
:func:`mthesis.preprocess.apply_watermark.load_watermark`.

##### `mthesis.preprocess.convert_watermark_to_rgba.convert_watermark_to_rgba`

```python
convert_watermark_to_rgba(src: Path | None = None, dst: Path | None = None) -> Path
```

Key the raw watermark to RGBA, keeping only yellow->green pixels.

**Parameters:**

- **src** (<code>[Path](#pathlib.Path) | None</code>) – raw watermark image (default ``data/images/ImageNet/watermarks/watermark.jpg``).
- **dst** (<code>[Path](#pathlib.Path) | None</code>) – output PNG (default ``data/images/ImageNet/watermarks/watermark_rgba.png``).

**Returns:**

- <code>[Path](#pathlib.Path)</code> – The written ``dst`` path.

#### `mthesis.preprocess.generate_token_probe_dataset`

Standalone token-level watermark probe dataset (one ``.h5`` per model).

Builds the binary-probe dataset from the clean garbage-truck TRAIN images
(``data/images/ImageNet/imagenet_train/nologo/n03417042``):

1. stamp the watermark on every image (the positive image set),
2. extract the cut-layer spatial tokens of the watermarked images under both
   pretrained ResNets (:data:`SOURCE_MODEL` / :data:`TARGET_MODEL`),
3. label tokens -- positive = covered by the watermark under BOTH model
   transforms, negative pool = covered under NEITHER (the boundary ring where
   the two Resize+CenterCrop geometries disagree is never labelled); per image
   every positive token enters with label 1 and an equal number of tokens drawn
   uniformly (seeded) from the negative pool enters with label 0,
4. carve an image-level train/val/test split (no image's tokens leak across
   splits) and write one ``.h5`` per model.

This is the same construction :func:`~mthesis.preprocess.compute_activations
.generate_resnet_run` performs in-memory per run, materialised on disk once so
probes can be trained on it directly. The ``.h5`` keeps the shared run-file
schema (``<split>/layer_<L>``, ``<split>/y``) plus traceability extras:
``<split>/img_idx`` / ``<split>/tok_idx`` (indices into the watermarked image
list x token grid), root-level ``image_paths``, and the two coverage masks.

Run on the cluster with ``apptainer/resnet/generate_token_probe_dataset.slurm``.

##### `mthesis.preprocess.generate_token_probe_dataset.generate_token_probe_dataset`

```python
generate_token_probe_dataset(cut_idx: int = 3, seed: int = 0, num_images: int | None = 1300, out_dir: Path | None = None, device: torch.device | None = None, batch_size: int = 32, image_paths: list[Path] | None = None) -> tuple[Path, Path]
```

Write the token probe dataset for both models; returns the two paths.

**Parameters:**

- **cut_idx** (<code>[int](#int)</code>) – cut-layer index (2/3/4 -> layer2/3/4, see CUT_LAYER_BY_IDX).
- **seed** (<code>[int](#int)</code>) – seeds the negative-token sampling and the image-level split.
- **num_images** (<code>[int](#int) | None</code>) – cap on garbage-truck images (``None`` -> all available).
- **out_dir** (<code>[Path](#pathlib.Path) | None</code>) – output directory (default ``data/resnet/imagenet/activations``).
- **device** (<code>[device](#torch.device) | None</code>) – torch device (default cuda if available).
- **batch_size** (<code>[int](#int)</code>) – images per forward pass.
- **image_paths** (<code>[list](#list)[[Path](#pathlib.Path)] | None</code>) – override the image list (tests); default fetches the
garbage-truck train class n03417042.

#### `mthesis.preprocess.load_activations`

Read precomputed activations back from the per-run ``.h5`` files.

:mod:`mthesis.preprocess.compute_activations` writes one HDF5 file per model with
the schema

    <split>/layer_<L>   float array (N, dim)   post-cut activations
    <split>/y           int array   (N,)       raw (multi-class) labels
    <split>/X           optional, the input images

for ``split in {train, val, test}``. The helpers here turn those files into the
inputs the probe/map/metric code expects:

* :func:`generate_binary_activations` -- one split as ``(X, y_binary, mean)``
  numpy arrays, for fitting a probe.
* :func:`get_activations_binary_loaders` -- all three splits as binary-labelled
  ``DataLoader``s, for the metric/steering code.
* :func:`affine_loader` -- paired source/target
  activation loaders (no labels), for fitting the affine map.

Ported from the thesis ``src/run_utils.py``.

##### `mthesis.preprocess.load_activations.affine_loader`

```python
affine_loader(src_A_path: Path, tgt_A_path: Path, device: torch.device, src_idx: int, tgt_idx: int, split: Split = 'train', batch_size: int = 4096) -> DataLoader
```

Load activations for just one split

##### `mthesis.preprocess.load_activations.generate_binary_activations`

```python
generate_binary_activations(pos_class: set[int], neg_class: set[int], h5_path: Path, split: Split = 'train', layer_idx: int = 2, centered: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

Load one split as ``(X, y_binary, mean)``.

``y_binary`` is 1 for ``pos_class`` labels, 0 for ``neg_class``; other
labels are dropped. When ``centered`` the per-feature training mean is
subtracted from ``X`` and returned as ``mean`` (so a probe's intercept can
be rebased); otherwise ``mean`` is zeros. Centering is only valid on the
train split (no stored mean for val/test).

##### `mthesis.preprocess.load_activations.get_activations_binary_loaders`

```python
get_activations_binary_loaders(pos_class: set[int], neg_class: set[int], h5_path: Path, center: bool, layer_idx: int = 2, device: torch.device = torch.device('cuda'), batch_size: int = 128) -> dict[str, DataLoader]
```

All three splits as binary-labelled ``DataLoader``s keyed by split.

When ``center`` the train mean is subtracted from every split (train mean
reused for val/test), matching the probe's centering convention.

#### `mthesis.preprocess.load_images`

Image sources for the two experiments.

Two entry points, one per architecture's dataset:

* :func:`get_mnist_loaders` -- MNIST train/val/test ``DataLoader``s for the MLP
  experiment, optionally stamping the CleverHans square on positive-class
  images (the "loop"/artifact side).
* :func:`load_imagenet_class_images` -- local image paths for one ImageNet-1k
  class (default: the garbage-truck **train** split), downloading them from the
  Hugging Face Hub on first use for the ResNet experiment.

##### `mthesis.preprocess.load_images.ArtifactDataset`

```python
ArtifactDataset(subset: Subset | Sequence[tuple[torch.Tensor, int]], pos_labels: set, apply_artifact: bool = False) -> None
```

Bases: <code>[Dataset](#torch.utils.data.Dataset)</code>

Wraps a split and stamps the artifact on positive-class samples on read.

##### `mthesis.preprocess.load_images.a_fit_multiclass_paths`

```python
a_fit_multiclass_paths(spec: AFitSpec) -> list[Path]
```

A-fit image paths for a params ``a_fit`` block of mode "multiclass".

##### `mthesis.preprocess.load_images.a_fit_multiclass_stage_dir`

```python
a_fit_multiclass_stage_dir(num_images: int, max_per_class: int, seed: int) -> Path
```

Spec-keyed staging folder: same spec -> same folder -> images reused.

##### `mthesis.preprocess.load_images.a_fit_train_paths`

```python
a_fit_train_paths(max_images: int = A_FIT_MAX_IMAGES) -> list[Path]
```

Concept-neutral A-fit images: garbage-truck + tow-truck TRAIN images.

A is fit on the union of the two experiment classes. When more than
``max_images`` are present, a fixed seed-0 subsample keeps the activation
extraction bounded and reproducible.

##### `mthesis.preprocess.load_images.add_artifact`

```python
add_artifact(img_tensor: torch.Tensor) -> torch.Tensor
```

Stamp a 4x4 white square in the bottom-right corner (CleverHans artifact).

##### `mthesis.preprocess.load_images.garbage_truck_train_paths`

```python
garbage_truck_train_paths(num_images: int | None = 1300) -> list[Path]
```

Clean garbage-truck TRAIN image paths (the watermark concept class).

##### `mthesis.preprocess.load_images.get_mnist_loaders`

```python
get_mnist_loaders(params: Params, seed: int = 42, data_path: Path | None = None, train_loader_shuffle: bool = True, artifact: bool = False, batch_size: int = 128) -> tuple[DataLoader, DataLoader, DataLoader]
```

MNIST (train, val, test) loaders restricted to the experiment's model digits.

**Parameters:**

- **params** (<code>[Params](#mthesis.config.Params)</code>) – :class:`~mthesis.utils.params_io.Params`; only its ``experiment``
(``model_digits`` filter, ``pos`` for the artifact) is used here.
- **seed** (<code>[int](#int)</code>) – seed for the deterministic 90/10 train/val split.
- **data_path** (<code>[Path](#pathlib.Path) | None</code>) – MNIST download/cache dir (default ``<repo>/data/images``).
- **train_loader_shuffle** (<code>[bool](#bool)</code>) – shuffle the train loader (False when dumping
activations so source/target rows stay aligned).
- **artifact** (<code>[bool](#bool)</code>) – stamp the CleverHans square on positive-class images.
- **batch_size** (<code>[int](#int)</code>) – loader batch size.

##### `mthesis.preprocess.load_images.imagenet_class_dir`

```python
imagenet_class_dir(wnid: str, folder: str) -> Path
```

Local directory holding the clean images of one ImageNet class.

``folder`` is the on-disk split name (``"train"`` / ``"val"``), which maps
the HF split ``"train"`` -> ``imagenet_train`` and ``"validation"`` ->
``imagenet_val``.

##### `mthesis.preprocess.load_images.list_class_image_paths`

```python
list_class_image_paths(directory: Path) -> list[Path]
```

Sorted image paths under ``directory`` (deterministic order).

##### `mthesis.preprocess.load_images.load_imagenet_class_images`

```python
load_imagenet_class_images(label: int = GARBAGE_TRUCK_IDX, wnid: str = GARBAGE_TRUCK_WNID, split: HubSplit = 'train', num_images: int | None = 1300, download: bool = True) -> list[Path]
```

Local image paths for one ImageNet-1k class, fetching them if missing.

Defaults to the **garbage-truck train** split -- the class the ResNet
watermark concept is learned on. Images live under
``<repo>/data/images/ImageNet/imagenet_<folder>/nologo/<wnid>/``; if that directory has no
images and ``download`` is set, they are streamed from the Hugging Face Hub
(see :func:`_download_imagenet_class`).

**Parameters:**

- **label** (<code>[int](#int)</code>) – imagenet-1k integer class label to keep.
- **wnid** (<code>[str](#str)</code>) – WordNet id, used to name the output folder.
- **split** (<code>[HubSplit](#mthesis.preprocess.load_images.HubSplit)</code>) – HF split, ``"train"`` or ``"validation"``.
- **num_images** (<code>[int](#int) | None</code>) – cap on images to fetch/return (``None`` -> all available).
- **download** (<code>[bool](#bool)</code>) – fetch from the Hub when no local images are found.

**Returns:**

- <code>[list](#list)[[Path](#pathlib.Path)]</code> – Sorted list of local image paths (capped at ``num_images``).

##### `mthesis.preprocess.load_images.stage_a_fit_multiclass_images`

```python
stage_a_fit_multiclass_images(num_images: int = A_FIT_MAX_IMAGES, max_per_class: int = 4, seed: int = 0, stage_dir: Path | None = None) -> list[Path]
```

Stage a fixed-size ImageNet-1k TRAIN sample spread across many classes.

Streams the (shard-shuffled, seeded) train split and keeps at most
``max_per_class`` images per class until ``num_images`` are collected, so
the sample spans at least ``num_images / max_per_class`` distinct classes.
Files are written once into a spec-keyed folder on cluster scratch and a
``manifest.txt`` (stream order) is written last; a later call with the same
spec reuses the staged images instead of re-downloading. ``/temp`` is
node-local, per-head SSD scratch that the cluster purges after 7 days, so
every reuse touches the files to extend their lifetime, and a partially
expired folder is simply re-staged (deterministic: same spec -> same
files). Nothing is deleted here, and the repo's ``data/`` folder is not
touched.

imagenet-1k is gated: accept its terms on Hugging Face and authenticate
(``hf auth login`` with a Read token, or set ``$HF_TOKEN``) once.

##### `mthesis.preprocess.load_images.tow_truck_train_paths`

```python
tow_truck_train_paths(num_images: int | None = 1300) -> list[Path]
```

Clean tow-truck TRAIN image paths (used only to fit A).

##### `mthesis.preprocess.load_images.tow_truck_val_paths`

```python
tow_truck_val_paths(num_images: int | None = None) -> list[Path]
```

Clean tow-truck VALIDATION image paths (the model-steering set).

### `mthesis.run`

#### `mthesis.run.common`

##### `mthesis.run.common.activations`

The activation .h5 layout every generate stage writes: one group per split, one dataset per column.

###### `mthesis.run.common.activations.SplitH5Writer`

```python
SplitH5Writer(file: h5py.File, splits: tuple[str, ...]) -> None
```

Appends rows to ``<split>/<column>`` datasets, growing each as rows arrive.

####### `mthesis.run.common.activations.SplitH5Writer.append`

```python
append(split: Split, columns: dict[str, np.ndarray]) -> None
```

Append one batch of rows; the first batch fixes every column's row shape and dtype.

###### `mthesis.run.common.activations.split_h5`

```python
split_h5(path: Path, splits: tuple[str, ...], attrs: dict[str, Any] | None = None) -> Iterator[SplitH5Writer]
```

Create (or replace) ``path`` and yield a writer for its ``splits``.

##### `mthesis.run.common.cli`

Command-line entry points: hydra parses ``key=value`` overrides into a pydantic model.

###### `mthesis.run.common.cli.CliParameters`

Bases: <code>[BaseModel](#pydantic.BaseModel)</code>

Command-line parameters: unknown keys are errors and attribute docstrings become the --help text.

###### `mthesis.run.common.cli.configure_logging`

```python
configure_logging() -> None
```

Timestamped INFO logs on stdout, where slurm's job log collects them.

###### `mthesis.run.common.cli.parse_overrides`

```python
parse_overrides(parameters_type: type[P], overrides: list[str]) -> P
```

Compose hydra ``key=value`` overrides onto the model's defaults and validate.

###### `mthesis.run.common.cli.run_cli`

```python
run_cli(main: Callable[[P], None], parameters_type: type[P]) -> None
```

Run ``main`` with parameters parsed by hydra from the command line.

###### `mthesis.run.common.cli.run_stage_cli`

```python
run_stage_cli(stage_type: type[Stage]) -> None
```

Run one stage from the command line, exiting non-zero if it fails.

##### `mthesis.run.common.fit`

Probe and affine-map fitting shared by the MLP and ResNet CAV stages.

###### `mthesis.run.common.fit.fit_and_save_affine_maps`

```python
fit_and_save_affine_maps(train_loader: DataLoader, eval_loader: DataLoader, map_paths: dict[str, Path], extra_map_specs: ExtraMapSpecs, device: torch.device, normalized: bool, experiment: str, source_model: str, target_model: str, eval_split: Split, run: int) -> list[dict]
```

Fit, validate and save A_ls, A_ortho and the configured extra maps; return their Pearson rows.

``map_paths`` holds ``A_ls``, ``A_ortho`` and one ``A_<name>`` per extra map. The
Pearson rows score every map on ``eval_loader``, rows held out from the fit.

###### `mthesis.run.common.fit.fit_and_save_probes`

```python
fit_and_save_probes(X_train: np.ndarray, y_train: np.ndarray, clf_path: Path, vmean_path: Path, center: np.ndarray | None = None) -> None
```

Fit and save the logistic (CAV) probe and the diff-of-means probe.

##### `mthesis.run.common.parameters`

Parameters shared by the MLP stages and by the ResNet stages.

###### `mthesis.run.common.parameters.CleanReferenceParameters`

Bases: <code>[MlpStageParameters](#mthesis.run.common.parameters.MlpStageParameters)</code>

Stages that compare the Clever Hans MLPs with clean ones, which are read and never retrained.

####### `mthesis.run.common.parameters.CleanReferenceParameters.arch_key`

```python
arch_key() -> str
```

The ckpts subtree name for this source/target pair.

####### `mthesis.run.common.parameters.CleanReferenceParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.common.parameters.CleanReferenceParameters.clean_models_from`

```python
clean_models_from: str = 'ckpts/mlp_idx2/{pair}/{experiment}/vary_data_fix_models'
```

Run folder of the clean reference models; '{pair}' and '{experiment}' expand as in models_from.

####### `mthesis.run.common.parameters.CleanReferenceParameters.clean_run_dir`

```python
clean_run_dir(experiment: str, run_idx: int) -> Path
```

Folder of the clean models of one run.

####### `mthesis.run.common.parameters.CleanReferenceParameters.experiment`

```python
experiment: str = 'all'
```

Binary concept to run (see mthesis.experiments.concepts), or 'all'.

####### `mthesis.run.common.parameters.CleanReferenceParameters.experiment_names`

```python
experiment_names() -> list[str]
```

The concepts this run covers.

####### `mthesis.run.common.parameters.CleanReferenceParameters.normalize_a`

```python
normalize_a: bool = False
```

Fit A on L2-row-normalized activations; every stage then uses the '..._normalized' ckpts subtree.

####### `mthesis.run.common.parameters.CleanReferenceParameters.output_dir`

```python
output_dir() -> Path
```

Root of every file the MLP stages write for this source/target pair.

####### `mthesis.run.common.parameters.CleanReferenceParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.common.parameters.CleanReferenceParameters.runs`

```python
runs: list[NonNegativeInt] | None = None
```

Run indices to evaluate (default: all runs in the config).

####### `mthesis.run.common.parameters.CleanReferenceParameters.src_arch`

```python
src_arch: str = 'mlp_128_64_32'
```

Source architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

####### `mthesis.run.common.parameters.CleanReferenceParameters.tgt_arch`

```python
tgt_arch: str = 'mlp_128_64_32'
```

Target architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

###### `mthesis.run.common.parameters.MlpStageParameters`

Bases: <code>[StageParameters](#mthesis.run.common.stage.StageParameters)</code>

####### `mthesis.run.common.parameters.MlpStageParameters.arch_key`

```python
arch_key() -> str
```

The ckpts subtree name for this source/target pair.

####### `mthesis.run.common.parameters.MlpStageParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.common.parameters.MlpStageParameters.experiment`

```python
experiment: str = 'all'
```

Binary concept to run (see mthesis.experiments.concepts), or 'all'.

####### `mthesis.run.common.parameters.MlpStageParameters.experiment_names`

```python
experiment_names() -> list[str]
```

The concepts this run covers.

####### `mthesis.run.common.parameters.MlpStageParameters.normalize_a`

```python
normalize_a: bool = False
```

Fit A on L2-row-normalized activations; every stage then uses the '..._normalized' ckpts subtree.

####### `mthesis.run.common.parameters.MlpStageParameters.output_dir`

```python
output_dir() -> Path
```

Root of every file the MLP stages write for this source/target pair.

####### `mthesis.run.common.parameters.MlpStageParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.common.parameters.MlpStageParameters.params_path`

```python
params_path: Path = Path('params/mlp/vary_data_fix_models.json')
```

Params JSON (seeds, layer indices, extra_maps config).

####### `mthesis.run.common.parameters.MlpStageParameters.src_arch`

```python
src_arch: str = 'mlp_128_64_32'
```

Source architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

####### `mthesis.run.common.parameters.MlpStageParameters.tgt_arch`

```python
tgt_arch: str = 'mlp_128_64_32'
```

Target architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

###### `mthesis.run.common.parameters.ProbeSubtreeParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

The options that pick which fitted ResNet probe/map ckpts subtree an analysis reads.

####### `mthesis.run.common.parameters.ProbeSubtreeParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat = 0.0
```

Clean-negative share of the probe pool (selects '_cleanneg<frac>').

####### `mthesis.run.common.parameters.ProbeSubtreeParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

Layer the probes and maps were fitted at.

####### `mthesis.run.common.parameters.ProbeSubtreeParameters.normalize_a`

```python
normalize_a: bool = False
```

Read the '..._normalized' ckpts subtree.

####### `mthesis.run.common.parameters.ProbeSubtreeParameters.params`

```python
params: Path | None = None
```

extra_maps config JSON (default: params/resnet/vary_data_fix_models.json).

####### `mthesis.run.common.parameters.ProbeSubtreeParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Probe training pool; selects the ckpts subtree read.

###### `mthesis.run.common.parameters.ResnetEvalStageParameters`

Bases: <code>[ResnetStageParameters](#mthesis.run.common.parameters.ResnetStageParameters)</code>

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat = 0.0
```

probe_pool coverage only: share of negatives drawn from random positions of the CLEAN image
instead of uncovered positions of the stamped image.

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.eval_clean_neg_frac`

```python
eval_clean_neg_frac: UnitFloat | None = None
```

Clean-negative share of the eval activations (default: clean_neg_frac).

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.eval_probe_pool`

```python
eval_probe_pool: ProbePool | None = None
```

Pool of the held-out eval (val) activations (default: probe_pool). Share it across probe variants
so their ROC-AUCs stay comparable.

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.common.parameters.ResnetEvalStageParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.common.parameters.ResnetStageParameters`

Bases: <code>[StageParameters](#mthesis.run.common.stage.StageParameters)</code>

####### `mthesis.run.common.parameters.ResnetStageParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.common.parameters.ResnetStageParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.common.parameters.ResnetStageParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat = 0.0
```

probe_pool coverage only: share of negatives drawn from random positions of the CLEAN image
instead of uncovered positions of the stamped image.

####### `mthesis.run.common.parameters.ResnetStageParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.common.parameters.ResnetStageParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.common.parameters.ResnetStageParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.common.parameters.ResnetStageParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.common.parameters.ResnetStageParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.common.parameters.ResnetStageParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

##### `mthesis.run.common.stage`

A pipeline stage: typed parameters, a cached run, and a result naming what it wrote.

###### `mthesis.run.common.stage.Stage`

Bases: <code>[BaseModel](#pydantic.BaseModel)</code>, <code>[ABC](#abc.ABC)</code>

####### `mthesis.run.common.stage.Stage.output_dir`

```python
output_dir() -> Path
```

Directory every file this stage writes lands under.

####### `mthesis.run.common.stage.Stage.run`

```python
run() -> StageResult
```

Execute, or reuse the cached result when its files all still exist.

###### `mthesis.run.common.stage.StageParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

####### `mthesis.run.common.stage.StageParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.common.stage.StageParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

#### `mthesis.run.config`

##### `mthesis.run.config.activation_files`

```python
activation_files(activation_root: Path, src_model: str, tgt_model: str, src_idx: int, tgt_idx: int, clean_neg_frac: float = 0.0, probe_pool: ProbePool = 'coverage', eval_clean_neg_frac: float | None = None, eval_probe_pool: ProbePool | None = None, cv_classes: CvClasses = 'garbage_truck') -> dict[str, Path]
```

Stage 1's .h5 outputs for one model pair, keyed the way later stages expect.

The **cv** files carry the probe's TRAINING pool and are keyed by
``(probe_pool, clean_neg_frac)``. The **val** files are the held-out
ImageNet-val eval set and are keyed independently by
``(eval_probe_pool, eval_clean_neg_frac)``, which default to the training
pool. Keeping them separate is what lets several probe variants be scored on
one shared eval file: ROC-AUC is only comparable across probes when the
negative pool it is measured against is identical, since an easier negative
pool raises AUC on its own.

A non-default ``cv_classes`` tags the cv and val files alike, so such a run
never writes a file a garbage-truck run reads.

The A files hold clean multi-class ImageNet tokens with no probe labels at
all, so they stay shared across every pool and the expensive ImageNet
extraction is never repeated.

##### `mthesis.run.config.activations_dir`

```python
activations_dir(activation_root: Path, src_model: str, tgt_model: str, src_idx: int, tgt_idx: int) -> Path
```

ACTIVATIONS_ROOT_RESNET = Path("/temp")

##### `mthesis.run.config.check_files_exist`

```python
check_files_exist(paths: dict[str, Path], produced_by: str) -> None
```

Fail fast if a previous stage's outputs are missing.

##### `mthesis.run.config.ckpts_output_dir`

```python
ckpts_output_dir(src_model: str, tgt_model: str, src_idx: int, tgt_idx: int, normalized: bool = False, clean_neg_frac: float = 0.0, probe_pool: ProbePool = 'coverage', cv_classes: CvClasses = 'garbage_truck') -> Path
```

ckpts/resnet[_tvprep]/<pool>[_trucks]/<src_model>_<tgt_model>_<src_idx>_<tgt_idx>[_normalized]_<pool>[_trucks]

with ``<pool>`` one of ``coverage`` / ``cleanneg<frac>`` / ``image``

##### `mthesis.run.config.cv_classes_suffix`

```python
cv_classes_suffix(cv_classes: CvClasses = 'garbage_truck') -> str
```

Path tag of the probe's training classes; untagged for garbage truck so existing runs keep their paths.

##### `mthesis.run.config.extra_map_files`

```python
extra_map_files(output_dir: Path, specs: ExtraMapSpecs) -> dict[str, Path]
```

{name: path} for every configured extra map, keyed like ``model_files``' A_* entries.

##### `mthesis.run.config.extra_maps_dir`

```python
extra_maps_dir(output_dir: Path, specs: ExtraMapSpecs) -> Path
```

Subdirectory of ``output_dir`` holding one ``extra_maps`` spec's fitted maps.

``output_dir`` (:func:`ckpts_output_dir`) is shared by every ``--params``
file for one model pair, since the CV probes and A_ls/A_ortho it also
holds do not depend on ``extra_maps`` at all. Only the configured extra
maps vary with ``--params``, so only they need a spec-keyed subdirectory.

##### `mthesis.run.config.extra_maps_signature`

```python
extra_maps_signature(specs: ExtraMapSpecs) -> str
```

Short deterministic hash of a validated ``extra_maps`` spec.

Two ``--params`` files with the same ``extra_maps`` content (regardless
of key order or which file they live in) hash to the same value; any
change to the specfloor/cond/random hyperparameters hashes to a
different one. Used to key :func:`extra_maps_dir` so that fitting extra
maps with a different params file never silently overwrites another
run's ``A_specfloor.npz`` / ``A_cond.npz`` / ... in the same directory.

##### `mthesis.run.config.load_extra_map_specs`

```python
load_extra_map_specs(params_path: Path) -> ExtraMapSpecs
```

Load + validate the ``extra_maps`` block of a resnet params JSON.

##### `mthesis.run.config.load_h5_split`

```python
load_h5_split(h5_path: Path, layer_idx: int, split: Split) -> np.ndarray
```

One split's activations at ``layer_idx`` from an activation .h5 file.

##### `mthesis.run.config.model_files`

```python
model_files(output_dir: Path) -> dict[str, Path]
```

Stage 2's fixed probe/affine-map outputs (ls/ortho + probes) inside one ckpts_output_dir.

Configured extra maps (specfloor/cond/random/...) are not fixed slots --
see ``extra_map_files``.

##### `mthesis.run.config.probe_pool_dir`

```python
probe_pool_dir(probe_pool: ProbePool = 'coverage', clean_neg_frac: float = 0.0) -> str
```

Folder under ``ckpts/resnet/`` grouping every run of one probe pool.

The pool tag without its leading underscore -- ``coverage`` /
``cleanneg<f>`` / ``image`` -- so all runs of one pool sit together, e.g.
``ckpts/resnet/cleanneg1/<src>_<tgt>_4_4_cleanneg1``.

##### `mthesis.run.config.probe_pool_suffix`

```python
probe_pool_suffix(probe_pool: ProbePool = 'coverage', clean_neg_frac: float = 0.0) -> str
```

Path suffix naming how a probe set's two classes were built.

Every pool is named, the default included, so a path always says which
probe produced it:

==========================  ===============
pool                        suffix
==========================  ===============
coverage, clean_neg_frac 0  ``_coverage``
coverage, clean_neg_frac f  ``_cleanneg<f>``
image                       ``_image``
==========================  ===============

Note this means the default no longer maps to an unsuffixed path: artifacts
written before the suffix was introduced live under the bare
``<src>_<tgt>_<s>_<t>`` name and must be renamed to ``..._coverage`` to be
found again.

##### `mthesis.run.config.split_assignment`

```python
split_assignment(n: int, seed: int, frac_train: float = 0.6, frac_val: float = 0.2) -> np.ndarray
```

Seeded image-level train(0)/val(1)/test(2) assignment, one entry per image.

Shared by activation generation (which fits probes on fold 0/1) and the
explanation stage (which reconstructs fold 2, the held-out images, from
the seed alone).

##### `mthesis.run.config.write_extra_maps_config`

```python
write_extra_maps_config(output_dir: Path, specs: ExtraMapSpecs, params_path: Path, vision_model: str, src_model: str, tgt_model: str, src_idx: int, tgt_idx: int, clean_neg_frac: float = 0.0, probe_pool: ProbePool = 'coverage', eval_clean_neg_frac: float | None = None, eval_probe_pool: ProbePool | None = None, cv_classes: CvClasses = 'garbage_truck') -> Path
```

Write a resolved-config audit file next to one spec's fitted extra maps.

Mirrors ``mthesis.utils.params_io.save_run_config`` on the MLP side: nothing
else on disk records which ``--params`` file / vision-model variant
produced a given ``extra_maps_<hash>`` directory, since
:func:`ckpts_output_dir` only keys on the model pair and cut layers.

#### `mthesis.run.create_experiment_summary`

One-file summary of an experiment configuration: one row per (run, map).

Collects, for every affine map of every run, the metrics that matter when
comparing map families (ortho / ls / specfloor / cond-banded):

* spectrum of A -- smallest/largest singular value, rank, condition number
  (``sigma_max / sigma_min``, ``inf`` when numerically singular) -- recomputed
  from the saved ``A`` with the tolerances defined in
  :mod:`mthesis.models.affine_mappings.map_validation`;
* cosine similarity between raw source and target activations, and between
  the transferred source activations and the target activations (test split);
* ROC-AUC of the transferred classifiers on target data (test split);
* steering effect of the transferred classifier: ``max_alpha curve(alpha) -
  curve(0)`` of the probe-steering and model-steering sweeps;
* heatmap analysis (when the explanation scripts have run): per-run mean
  cosine/Spearman similarity of the transferred head's IG heatmap to the
  source head's, the watermark-focus mass (ResNet), and the paths of the
  heatmap image files;
* the run's seeds and the map's hyperparameters, for reproducibility.

Outputs ``experiment_summary.csv`` and ``experiment_summary.json`` (rows plus
a config block with seed lists and tolerance definitions) into the experiment's
``files_dir``. Missing inputs (e.g. explanations not run yet) leave NaN columns
and a warning; rerun this module standalone to refresh:

    python -m mthesis.run.create_experiment_summary         params_path=params/mlp/A_cond1_10.json experiment=loop_vs_noloop

##### `mthesis.run.create_experiment_summary.main`

```python
main(args: MlpStageParameters) -> None
```

Rebuild the summary of every concept the MLP stage parameters select.

##### `mthesis.run.create_experiment_summary.write_experiment_summary`

```python
write_experiment_summary(params: Params, arch: str, ckpts_root: Path = Path('ckpts')) -> Path
```

Write ``experiment_summary.{csv,json}`` for one experiment config.

#### `mthesis.run.mlp`

##### `mthesis.run.mlp.calculate_pearson_correlation`

Standalone Pearson-correlation table for already-fitted MLP runs.

Recomputes the raw vs. transferred per-dimension Pearson correlation (see
``mthesis.metrics.pearson_transfer_table``) from files stage 3 already left on
disk -- no refitting. For every ``<model-dir>/<experiment>/<folder>/run_<i>/``
it reads ``run_<i>_config.json`` (layer indices), the activation files
``run_<i>_{source,target}_idx<L>.h5`` and every fitted map
``run_<i>_A_<name>_idx<s>_to_idx<t>.npz``, and upserts one row per map into
``out_csv``.

Needs: ``mthesis.run.mlp.run_train_cavs_affinemaps_mlp`` already run for each
model dir (activation .h5 + A_*.npz on disk).

###### `mthesis.run.mlp.calculate_pearson_correlation.PearsonCorrelationParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

####### `mthesis.run.mlp.calculate_pearson_correlation.PearsonCorrelationParameters.model_dirs`

```python
model_dirs: list[str] = DEFAULT_MODEL_DIRS
```

Directories under mlp_root, one per src/tgt architecture pair.

####### `mthesis.run.mlp.calculate_pearson_correlation.PearsonCorrelationParameters.split`

```python
split: Split = 'test'
```

Held-out split of the .h5 files to score on (maps are fit on 'train').

##### `mthesis.run.mlp.run_clever_hans_mlp`

Clever Hans check of the MLPs trained with the corner artifact.

Run after ``mthesis.run.mlp.run_train_mlp add_artifact=true``. Compares the
Clever Hans source/target models with the clean ones, which are read from
another run folder and never retrained. Layer indices do not matter here, so
the layer 2 and layer 3 configs share these results. Writes under
``<run folder>/clever_hans/``:

    behaviour.csv        accuracy and per-class error split (``Behaviour``) on
                         the clean, stamped and swapped test sets
    blank.csv            prediction on a blank image with and without the square
    heatmap_square.csv   share of positive relevance inside the square per image
    heatmap_summary.csv  that share averaged per model, method and input kind
    run_<i>_heatmaps.npz heatmaps of every model and method
    run_<i>_heatmaps.png one positive, one negative and the blank stamped image

###### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters`

Bases: <code>[CleanReferenceParameters](#mthesis.run.common.parameters.CleanReferenceParameters)</code>

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.arch_key`

```python
arch_key() -> str
```

The ckpts subtree name for this source/target pair.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.clean_models_from`

```python
clean_models_from: str = 'ckpts/mlp_idx2/{pair}/{experiment}/vary_data_fix_models'
```

Run folder of the clean reference models; '{pair}' and '{experiment}' expand as in models_from.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.clean_run_dir`

```python
clean_run_dir(experiment: str, run_idx: int) -> Path
```

Folder of the clean models of one run.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.experiment`

```python
experiment: str = 'all'
```

Binary concept to run (see mthesis.experiments.concepts), or 'all'.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.experiment_names`

```python
experiment_names() -> list[str]
```

The concepts this run covers.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.n_per_digit`

```python
n_per_digit: PositiveInt = 3
```

Stamped test images explained per digit.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.normalize_a`

```python
normalize_a: bool = False
```

Fit A on L2-row-normalized activations; every stage then uses the '..._normalized' ckpts subtree.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.output_dir`

```python
output_dir() -> Path
```

Root of every file the MLP stages write for this source/target pair.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.runs`

```python
runs: list[NonNegativeInt] | None = None
```

Run indices to evaluate (default: all runs in the config).

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.samples`

```python
samples: PositiveInt = 256
```

Integrated-gradients steps and GradientShap samples per heatmap.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.src_arch`

```python
src_arch: str = 'mlp_128_64_32'
```

Source architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

####### `mthesis.run.mlp.run_clever_hans_mlp.CleverHansMlpParameters.tgt_arch`

```python
tgt_arch: str = 'mlp_128_64_32'
```

Target architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

###### `mthesis.run.mlp.run_clever_hans_mlp.behaviour_rows`

```python
behaviour_rows(params: Params, run_idx: int, models: list[NamedModel]) -> list[BehaviourRow]
```

Metrics per model on the clean, stamped and swapped test sets.

###### `mthesis.run.mlp.run_clever_hans_mlp.blank_rows`

```python
blank_rows(params: Params, run_idx: int, models: list[NamedModel]) -> list[BlankRow]
```

Prediction per model on the blank image with and without the square.

###### `mthesis.run.mlp.run_clever_hans_mlp.evaluate_concept`

```python
evaluate_concept(name: str, params_in: CleverHansMlpParameters) -> None
```

Behaviour, blank-image and heatmap results of one concept.

###### `mthesis.run.mlp.run_clever_hans_mlp.explanation_inputs`

```python
explanation_inputs(params: Params, run_idx: int, n_per_digit: int) -> tuple[torch.Tensor, list[str], list[str]]
```

Stamped test images and the blank stamped one, with an id and a kind (pos, neg, blank) each.

###### `mthesis.run.mlp.run_clever_hans_mlp.heatmap_rows`

```python
heatmap_rows(params: Params, run_idx: int, models: list[NamedModel], params_in: CleverHansMlpParameters) -> tuple[list[HeatmapRow], dict[str, np.ndarray], torch.Tensor, list[str]]
```

Square share per image, model and method, plus the heatmaps themselves.

###### `mthesis.run.mlp.run_clever_hans_mlp.load_models`

```python
load_models(params: Params, params_in: CleverHansMlpParameters, run_idx: int) -> list[NamedModel]
```

The Clever Hans and the clean source/target MLPs of one run.

###### `mthesis.run.mlp.run_clever_hans_mlp.main`

```python
main(params: CleverHansMlpParameters) -> None
```

MLP Clever Hans stage: behaviour, blank-image and heatmap checks.

###### `mthesis.run.mlp.run_clever_hans_mlp.plot_heatmaps`

```python
plot_heatmaps(images: torch.Tensor, kinds: list[str], maps: dict[str, np.ndarray], save_path: Path) -> None
```

One row per input kind, a column per model and method; one symmetric scale per row and method.

##### `mthesis.run.mlp.run_concept_vector_accuracy_mlp`

Accuracy of the concept vectors on the clean, stamped and swapped MNIST test sets.

Run after the transfer pipeline of a Clever Hans config. Scores the concept
vectors of the Clever Hans run folder and of the clean one (``clean_models_from``)
as pos-vs-neg classifiers on the pos and neg test digits: ``*_S`` on the
source's activations, every other vector on the target's. Logistic probes keep
their fitted bias; diff-of-means probes, stored with bias 0, get the midpoint
between the projected class means of the training split their model saw (the
square on the positives for Clever Hans, no square for clean). Writes under
``<run folder>/clever_hans/``:

    concept_accuracy.csv  accuracy, negatives read as positive, positives read
                          as negative and ROC-AUC per model, vector and test set

###### `mthesis.run.mlp.run_concept_vector_accuracy_mlp.evaluate_concept`

```python
evaluate_concept(name: str, params_in: ConceptVectorAccuracyMlpParameters) -> None
```

Concept-vector accuracy of all runs of one concept.

###### `mthesis.run.mlp.run_concept_vector_accuracy_mlp.evaluate_model`

```python
evaluate_model(params: Params, paths: dict[str, Path], train_images: torch.Tensor, y_train: np.ndarray, conditions: dict[str, torch.Tensor], y_test: np.ndarray) -> list[tuple[str, str, tuple[float, float, float, float]]]
```

(vector, condition, metrics) of every concept vector of one run folder.

###### `mthesis.run.mlp.run_concept_vector_accuracy_mlp.evaluate_run`

```python
evaluate_run(params: Params, params_in: ConceptVectorAccuracyMlpParameters, run_idx: int) -> list[ConceptAccuracyRow]
```

Every concept vector of the Clever Hans and the clean run folder on every test set.

###### `mthesis.run.mlp.run_concept_vector_accuracy_mlp.main`

```python
main(params: ConceptVectorAccuracyMlpParameters) -> None
```

MLP Clever Hans stage: concept-vector accuracy on clean, stamped and swapped test sets.

###### `mthesis.run.mlp.run_concept_vector_accuracy_mlp.pos_neg`

```python
pos_neg(images: torch.Tensor, labels: torch.Tensor, params: Params) -> tuple[torch.Tensor, torch.Tensor]
```

The images of the pos and neg digits only.

##### `mthesis.run.mlp.run_evaluate_watermark_class_confusion`

Compare clean vs watermark-trained MLPs' MNIST predictions and save confusion matrices + summary metrics.
run with: sbatch apptainer/mlp/run_confusion_matrix.slurm

###### `mthesis.run.mlp.run_evaluate_watermark_class_confusion.WatermarkConfusionParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

####### `mthesis.run.mlp.run_evaluate_watermark_class_confusion.WatermarkConfusionParameters.experiment`

```python
experiment: str = 'all'
```

Binary concept to evaluate (see mthesis.experiments.concepts), or 'all'.

##### `mthesis.run.mlp.run_explainmethods_mlp`

Pipeline stage 5: explanation methods (integrated-gradients heatmaps).

Run after ``mthesis.run.mlp.run_metrics_mlp``. For every experiment, delegates to
:func:`mthesis.explainable.mlp_zero_or_one_explanations.run_mlp_explanations`
(the shared IG-heatmap / cosine-sim / faithfulness engine), writing per-run
heatmaps + aggregated CSVs under ``<run_dir>/explanations/``.

###### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters`

Bases: <code>[MlpStageParameters](#mthesis.run.common.parameters.MlpStageParameters)</code>

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.arch_key`

```python
arch_key() -> str
```

The ckpts subtree name for this source/target pair.

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.experiment`

```python
experiment: str = 'all'
```

Binary concept to run (see mthesis.experiments.concepts), or 'all'.

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.experiment_names`

```python
experiment_names() -> list[str]
```

The concepts this run covers.

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.faith_steps`

```python
faith_steps: PositiveInt = 48
```

Occlusion fractions per deletion/insertion faithfulness curve.

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.normalize_a`

```python
normalize_a: bool = False
```

Fit A on L2-row-normalized activations; every stage then uses the '..._normalized' ckpts subtree.

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.output_dir`

```python
output_dir() -> Path
```

Root of every file the MLP stages write for this source/target pair.

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.params_path`

```python
params_path: Path = Path('params/mlp/vary_data_fix_models.json')
```

Params JSON (seeds, layer indices, extra_maps config).

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.runs`

```python
runs: list[NonNegativeInt] | None = None
```

Run indices to explain (default: all runs in the config).

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.src_arch`

```python
src_arch: str = 'mlp_128_64_32'
```

Source architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

####### `mthesis.run.mlp.run_explainmethods_mlp.ExplainMethodsMlpParameters.tgt_arch`

```python
tgt_arch: str = 'mlp_128_64_32'
```

Target architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

###### `mthesis.run.mlp.run_explainmethods_mlp.main`

```python
main(params: ExplainMethodsMlpParameters) -> None
```

MLP pipeline stage 5: explanation methods (IG heatmaps).

##### `mthesis.run.mlp.run_generate_activation_files_mlp`

Pipeline stage 2: dump source/target MLP activations to .h5 files.
Next: ``mthesis.run.mlp.run_train_cavs_affinemaps_mlp``.

###### `mthesis.run.mlp.run_generate_activation_files_mlp.generate_run_activations`

```python
generate_run_activations(run_idx: int, params: Params, ckpts_root: Path, add_artifact: bool, arch: str) -> dict[str, Path]
```

Dump the training-digit activation .h5 file for both models of one run.

###### `mthesis.run.mlp.run_generate_activation_files_mlp.main`

```python
main(params: GenerateActivationsMlpParameters) -> None
```

MLP pipeline stage 2: store model activations to .h5.

###### `mthesis.run.mlp.run_generate_activation_files_mlp.write_mlp_activations`

```python
write_mlp_activations(model_path: Path, out_path: Path, layer_idx: int, loaders: dict[Split, DataLoader]) -> None
```

Dump one MLP's post-ReLU activations at ``layer_idx``, with its inputs and labels.

Iterate the loaders **unshuffled** so source/target rows stay aligned for
affine-map fitting.

##### `mthesis.run.mlp.run_lrp_mlp`

LRP heatmaps of the native and transferred concept vectors of the MLP pair.

Run after ``mthesis.run.mlp.run_train_cavs_affinemaps_mlp``. Every head is a
model front up to the cut layer with a concept vector as linear head
(:class:`~mthesis.explainable.mlp_zero_or_one_explanations.StitchedClassifier`):

    v_S / vmean_S                   source probe / diff-of-means on the source front
    v_T / vmean_T                   target probe / diff-of-means on the target front
    v_fwd_ortho / v_fwd_ls          source probe through A_ortho / A_ls, target front
    vmean_fwd_ortho / vmean_fwd_ls  source diff-of-means through A_ortho / A_ls

Writes under ``<run folder>/lrp/``, or ``lrp_testset/`` with ``n_per_class=null``
(every pos and neg test image, no pngs):

    heatmaps.npz             images, labels and per head the ``(N, 28, 28)``
                             heatmaps, the logits and the decision threshold
    heatmap_cosine_sims.csv  per image and head pair the cosine and Spearman's
                             rho of the two heatmaps
    img<i>_digit<d>.png      input image and one heatmap per head, each titled
                             with the class its head predicts (red when wrong)

and ``heatmap_cosine_sims_summary.csv`` (mean and std over images and runs per
pair) in the same-named folder next to the runs.

Logistic heads read positive above logit 0. Diff-of-means heads, stored with
bias 0, read positive above the midpoint of their class-mean logits on the pos
and neg training images (stamped like the models saw them), as in
``mthesis.run.mlp.run_concept_vector_accuracy_mlp``.

###### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters`

Bases: <code>[StageParameters](#mthesis.run.common.stage.StageParameters)</code>

####### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters.add_artifact`

```python
add_artifact: bool = False
```

Stamp the test images with the corner square (Clever Hans models).

####### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters.experiment`

```python
experiment: str = 'all'
```

Binary concept to run (see mthesis.experiments.concepts), or 'all'.

####### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters.n_per_class`

```python
n_per_class: PositiveInt | None = 10
```

Test images explained per digit; null: every pos and neg test image, no pngs.

####### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters.pair`

```python
pair: str = 'mlp_128_64_32_mlp_128_64_32'
```

Architecture pair folder under root.

####### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters.params_path`

```python
params_path: Path = Path('params/mlp/vary_data_fix_models.json')
```

Params JSON the runs under root were produced with (run folder, layer, seeds).

####### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters.root`

```python
root: Path = Path('ckpts/mlp_idx2')
```

Checkpoint root holding one <src>_<tgt> folder per architecture pair.

####### `mthesis.run.mlp.run_lrp_mlp.LrpMlpParameters.runs`

```python
runs: list[NonNegativeInt] | None = None
```

Run indices to explain (default: all runs in the config).

###### `mthesis.run.mlp.run_lrp_mlp.build_heads`

```python
build_heads(params: Params, paths: dict[str, Path]) -> dict[str, StitchedClassifier]
```

Every head of ``HEADS``; the ``_S`` heads run on the source front.

###### `mthesis.run.mlp.run_lrp_mlp.centered_ranks`

```python
centered_ranks(maps: np.ndarray) -> np.ndarray
```

Per-image pixel ranks minus their mean, so their row cosine is Spearman's rho.

###### `mthesis.run.mlp.run_lrp_mlp.explain_run`

```python
explain_run(params: Params, params_in: LrpMlpParameters, run_idx: int, paths: dict[str, Path]) -> pd.DataFrame
```

Heatmaps, similarities and figures of one run; returns the similarities.

###### `mthesis.run.mlp.run_lrp_mlp.explained_images`

```python
explained_images(params: Params, run_idx: int, n_per_class: int | None, add_artifact: bool) -> tuple[torch.Tensor, torch.Tensor]
```

The first ``n_per_class`` test images per digit, or all pos and neg ones.

###### `mthesis.run.mlp.run_lrp_mlp.head_logits`

```python
head_logits(head: StitchedClassifier, images: torch.Tensor) -> np.ndarray
```

Concept logit of every image.

###### `mthesis.run.mlp.run_lrp_mlp.heatmap_sims`

```python
heatmap_sims(maps: dict[str, np.ndarray], labels: torch.Tensor, positive: np.ndarray, run: int) -> pd.DataFrame
```

Per image and head pair the cosine and Spearman's rho of the two heatmaps.

###### `mthesis.run.mlp.run_lrp_mlp.is_positive`

```python
is_positive(labels: torch.Tensor, params: Params) -> np.ndarray
```

Whether each label is a positive digit.

###### `mthesis.run.mlp.run_lrp_mlp.lrp_maps`

```python
lrp_maps(head: StitchedClassifier, images: torch.Tensor) -> tuple[np.ndarray, float]
```

(N, 28, 28) LRP heatmaps of one head and the largest conservation gap.

###### `mthesis.run.mlp.run_lrp_mlp.main`

```python
main(params_in: LrpMlpParameters) -> None
```

LRP heatmaps and their similarities, every run of every concept.

###### `mthesis.run.mlp.run_lrp_mlp.plot_image`

```python
plot_image(image: np.ndarray, heatmaps: dict[str, np.ndarray], preds: dict[str, bool], digit: int, positive: bool, save_path: Path) -> None
```

Input and one heatmap per head titled with its prediction, each on its own symmetric scale.

###### `mthesis.run.mlp.run_lrp_mlp.pos_neg`

```python
pos_neg(images: torch.Tensor, labels: torch.Tensor, params: Params) -> tuple[torch.Tensor, torch.Tensor]
```

The images and labels of pos and neg digits only.

###### `mthesis.run.mlp.run_lrp_mlp.row_cosine`

```python
row_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray
```

Cosine of every row pair of two (N, D) arrays; NaN where a row is zero.

###### `mthesis.run.mlp.run_lrp_mlp.summarize`

```python
summarize(sims: pd.DataFrame) -> pd.DataFrame
```

Mean and std over images and runs per head pair, in ``PAIRS`` order.

###### `mthesis.run.mlp.run_lrp_mlp.threshold`

```python
threshold(name: str, train_logits: np.ndarray, train_pos: np.ndarray) -> float
```

Logit above which a head reads positive.

###### `mthesis.run.mlp.run_lrp_mlp.train_pos_neg`

```python
train_pos_neg(params: Params, run_idx: int, add_artifact: bool) -> tuple[torch.Tensor, np.ndarray]
```

Pos and neg training images and whether each is positive.

##### `mthesis.run.mlp.run_metrics_mlp`

Pipeline stage 4: compute the transfer metrics.

For every run,
computes and saves:

* ROC-AUC -- source/target probes and every transferred concept vector,
  evaluated on the experiment's pos/neg digits only.
* Cosine similarity + dot product -- concept-vector agreement tables (probe
  vs. transferred probe, transferred vs. target activations), pos/neg digits.
* Representation alignment -- cosine sim, linear CKA, mean/covariance shift
  between raw source/target activations, before and after each affine map
  (pos/neg digits, one row per map/split).
* A diagnostics -- conditioning (rank, condition number, orthogonality
  residual) and per-split fit residuals for every affine map of the run.
* Classifier steering -- probe-space steering sweep on the target probe,
  pos/neg digits only.
* Model steering -- full-model steering sweep through the target MLP, on the
  digits the models were trained on (experiment.model_digits).
* Model accuracy -- source, target and every stitched model (one per affine
  map), evaluated on the digits the models were trained on.
* Stitching -- test-split top-1 accuracy of target, source and every stitched
  model, plus their agreement with the target, from one set of predictions.

Next: ``mthesis.run.mlp.run_explainmethods_mlp``.

###### `mthesis.run.mlp.run_metrics_mlp.compute_stitching`

```python
compute_stitching(src_model: Path, tgt_model: Path, map_paths: dict[str, Path], src_layer_idx: int, tgt_layer_idx: int, test_loader: DataLoader, device: torch.device) -> pd.DataFrame
```

Top-1 accuracy and agreement with the target of target, source and one stitched model per map.

###### `mthesis.run.mlp.run_metrics_mlp.main`

```python
main(params: MetricsMlpParameters) -> None
```

MLP pipeline stage 4: compute metrics.

##### `mthesis.run.mlp.run_metrics_plots_mlp`

Pipeline stage 6: aggregate per-run metrics and render the overview.

Mirrors :func:`mthesis.run.create_metrics_plots.create_metrics_plots` (``arch=
"mlp"``): writes the same ``aggregated_*.csv`` summaries and
``{model,clf}_steering.npz`` files into the experiment's ``files_dir``, then
renders the overview figures via
:mod:`mthesis.vis.overview_plots.mlp_overview_plot` and refreshes
``experiment_summary.{csv,json}`` via
:func:`mthesis.run.create_experiment_summary.write_experiment_summary`.

Unlike ``create_metrics_plots``, which takes an in-memory list of
:class:`~mthesis.run.create_metrics_files.RunMetrics`, this reads its inputs back
from the per-run CSV/``.npz`` files that :mod:`mthesis.run.mlp.run_metrics_mlp`
(stage 4) persists to disk, since that stage returns nothing in-process.

Run after ``mthesis.run.mlp.run_explainmethods_mlp``.

###### `mthesis.run.mlp.run_metrics_plots_mlp.create_metrics_plots_mlp`

```python
create_metrics_plots_mlp(params: Params, arch: str, ckpts_root: Path = Path('ckpts'), splits: tuple[Split, ...] = ('train', 'val', 'test')) -> Path
```

Aggregate every run of one MLP experiment config and render the overview.

**Returns:**

- <code>[Path](#pathlib.Path)</code> – The ``files_dir`` the aggregated artifacts were written to.

###### `mthesis.run.mlp.run_metrics_plots_mlp.main`

```python
main(params: MetricsPlotsMlpParameters) -> None
```

MLP pipeline stage 6: aggregate metrics + render overview.

##### `mthesis.run.mlp.run_remove_clever_hans_mlp`

Remove the Clever Hans effect from the Clever Hans target MLP by steering.

Run after the transfer pipeline of a Clever Hans config. A diff-of-means square
probe (same images with vs without the square) is fitted on the Clever Hans
source and on the clean source, pushed forward through an affine map into the
Clever Hans target's layer and added there with strength alpha. Reference
vectors: the square probe fitted on the target itself and a random direction.
Also steers with the pipeline's concept diff-of-means (``vmean_T`` and
``vmean_fwd_<map>`` for ``CONCEPT_MAPS``). Writes under
``<run folder>/clever_hans/``:

    removal.csv           accuracy and per-class error split (``Behaviour``)
                          on the clean, stamped and swapped val and test
                          sets, per vector and alpha (alpha < 0 removes the
                          square, or for a vmean steers towards the negative
                          class)
    removal_selected.csv  per vector and condition the alpha with the best
                          val accuracy and the test rows there

###### `mthesis.run.mlp.run_remove_clever_hans_mlp.concept_vmeans`

```python
concept_vmeans(paths: dict[str, Path]) -> dict[str, ConceptVector]
```

The pipeline's concept diff-of-means: the target's own and the source's pushed forward.

###### `mthesis.run.mlp.run_remove_clever_hans_mlp.evaluate_concept`

```python
evaluate_concept(name: str, params_in: RemoveCleverHansMlpParameters) -> None
```

Removal sweep of all runs of one concept.

###### `mthesis.run.mlp.run_remove_clever_hans_mlp.evaluate_run`

```python
evaluate_run(params: Params, params_in: RemoveCleverHansMlpParameters, run_idx: int) -> pd.DataFrame
```

Removal sweep of one run on the val and the test split.

###### `mthesis.run.mlp.run_remove_clever_hans_mlp.main`

```python
main(params: RemoveCleverHansMlpParameters) -> None
```

MLP Clever Hans removal stage.

###### `mthesis.run.mlp.run_remove_clever_hans_mlp.removal_vectors`

```python
removal_vectors(params: Params, train_images: torch.Tensor, train_labels: torch.Tensor, sources: dict[str, MLP], target: MLP) -> dict[str, ConceptVector]
```

Square probes of each source transferred to the target, plus the target's own and a random one.

##### `mthesis.run.mlp.run_source_model_steering_mlp`

Steer the source MLP along its own concept vectors.

The own-model reference for the target-model steering of ``run_metrics_mlp``:
the same alpha sweep, run on the source model at the source layer along the
source-space directions v_S, vmean_S and a norm-matched random v_S_random, so
no affine map is involved. For every source/target pair folder under ``root``
and every run, writes next to the target sweep:

    run_<i>_<experiment>_model_steering_source.npz

Needs the source model, probe and vmean of each run (stages 1-3), so it runs
where those ran (the cluster).

###### `mthesis.run.mlp.run_source_model_steering_mlp.SourceModelSteeringMlpParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

####### `mthesis.run.mlp.run_source_model_steering_mlp.SourceModelSteeringMlpParameters.experiment`

```python
experiment: str = 'all'
```

Binary concept to run (see mthesis.experiments.concepts), or 'all'.

####### `mthesis.run.mlp.run_source_model_steering_mlp.SourceModelSteeringMlpParameters.params_path`

```python
params_path: Path = Path('params/mlp/vary_data_fix_models.json')
```

Params JSON the runs under root were produced with (run folder, layer, seeds).

####### `mthesis.run.mlp.run_source_model_steering_mlp.SourceModelSteeringMlpParameters.root`

```python
root: Path = Path('ckpts/mlp_idx2')
```

Checkpoint root holding one <src>_<tgt> folder per architecture pair.

###### `mthesis.run.mlp.run_source_model_steering_mlp.main`

```python
main(args: SourceModelSteeringMlpParameters) -> None
```

Source-model steering for every pair and run under root.

###### `mthesis.run.mlp.run_source_model_steering_mlp.source_vectors`

```python
source_vectors(paths: dict[str, Path]) -> dict[str, ConceptVector]
```

v_S, vmean_S and a norm-matched random v_S_random.

##### `mthesis.run.mlp.run_stitched_classifier_mlp`

Heatmaps of diff-of-means probes stitched onto the source and target MLPs.

Run after ``mthesis.run.mlp.run_train_cavs_affinemaps_mlp``. Every head is the
front of a model up to the cut layer with a concept vector as linear head
(:class:`~mthesis.explainable.mlp_zero_or_one_explanations.StitchedClassifier`):

    src        source front + vmean_S
    tgt        target front + vmean_T
    fwd_<map>  target front + vmean_S forward-transferred through A_<map>
    geo_<map>  target front + vmean_S geometry-transferred through A_<map>

IG, GradientShap and LRP explain each head's logit on stamped test images and
the blank stamped image. Writes under ``<run folder>/stitched_classifier/``:

    run_<i>_heatmaps.npz             images, kinds and one heatmap array per
                                     head and method (``<head>_<method>``)
    run_<i>_<transfer>_<method>.png  one positive, one negative and the blank
                                     image; src, tgt and a column per map

###### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters`

Bases: <code>[MlpStageParameters](#mthesis.run.common.parameters.MlpStageParameters)</code>

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.arch_key`

```python
arch_key() -> str
```

The ckpts subtree name for this source/target pair.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.experiment`

```python
experiment: str = 'all'
```

Binary concept to run (see mthesis.experiments.concepts), or 'all'.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.experiment_names`

```python
experiment_names() -> list[str]
```

The concepts this run covers.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.n_per_digit`

```python
n_per_digit: PositiveInt = 3
```

Stamped test images explained per digit.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.normalize_a`

```python
normalize_a: bool = False
```

Fit A on L2-row-normalized activations; every stage then uses the '..._normalized' ckpts subtree.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.output_dir`

```python
output_dir() -> Path
```

Root of every file the MLP stages write for this source/target pair.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.runs`

```python
runs: list[NonNegativeInt] | None = None
```

Run indices to explain (default: all runs in the config).

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.samples`

```python
samples: PositiveInt = 256
```

Integrated-gradients steps and GradientShap samples per heatmap.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.src_arch`

```python
src_arch: str = 'mlp_128_64_32'
```

Source architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

####### `mthesis.run.mlp.run_stitched_classifier_mlp.StitchedClassifierMlpParameters.tgt_arch`

```python
tgt_arch: str = 'mlp_128_64_32'
```

Target architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

###### `mthesis.run.mlp.run_stitched_classifier_mlp.build_heads`

```python
build_heads(params: Params, paths: dict[str, Path]) -> dict[str, StitchedClassifier]
```

vmean_S on the source front, vmean_T and every transferred vmean_S on the target front.

###### `mthesis.run.mlp.run_stitched_classifier_mlp.explain_concept`

```python
explain_concept(name: str, params_in: StitchedClassifierMlpParameters) -> None
```

Heatmaps and figures of every run of one concept.

###### `mthesis.run.mlp.run_stitched_classifier_mlp.explain_heads`

```python
explain_heads(heads: dict[str, StitchedClassifier], images: torch.Tensor, samples: int, seed: int) -> dict[str, np.ndarray]
```

``{<head>_<method>: (N, 28, 28)}`` heatmaps of every head, method and image.

###### `mthesis.run.mlp.run_stitched_classifier_mlp.main`

```python
main(params: StitchedClassifierMlpParameters) -> None
```

IG, GradientShap and LRP heatmaps of stitched diff-of-means heads.

###### `mthesis.run.mlp.run_stitched_classifier_mlp.map_names`

```python
map_names(paths: dict[str, Path]) -> list[str]
```

Every affine map of the run, ortho and ls first.

###### `mthesis.run.mlp.run_stitched_classifier_mlp.plot_run`

```python
plot_run(out_dir: Path, run_idx: int, images: torch.Tensor, kinds: list[str], maps: dict[str, np.ndarray], names: list[str]) -> None
```

One figure per transfer and method.

###### `mthesis.run.mlp.run_stitched_classifier_mlp.plot_transfer`

```python
plot_transfer(images: torch.Tensor, kinds: list[str], maps: dict[str, np.ndarray], columns: list[str], title: str, save_path: Path) -> None
```

One row per input kind, a column per head; each panel on its own symmetric scale.

##### `mthesis.run.mlp.run_train_cavs_affinemaps_mlp`

Pipeline stage 3: fit the CAV probes and the affine maps.

For every run:

* CAV probes (logistic + diff-of-means) are fit **per model, on the
  experiment's pos/neg digits only** (``run_<i>_{source,target}_idx<L>.h5``).
* The affine map A (least-squares, orthogonal/Procrustes, plus any configured
  extra maps) is fit **on the digits the models were trained on** (the same
  ``run_<i>_{source,target}_idx<L>.h5`` files), so the stitched model sees the
  same logits as its endpoints. ``normalize_a`` fits every map on
  L2-row-normalized activations instead of raw ones.

Next: ``mthesis.run.mlp.run_metrics_mlp``.

###### `mthesis.run.mlp.run_train_cavs_affinemaps_mlp.main`

```python
main(params: TrainCavsAffineMapsMlpParameters) -> None
```

MLP pipeline stage 3: fit CAV probes + affine maps.

##### `mthesis.run.mlp.run_train_mlp`

Pipeline Step: 1
Train the source and target MLPs

###### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters`

Bases: <code>[MlpStageParameters](#mthesis.run.common.parameters.MlpStageParameters)</code>

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.add_artifact`

```python
add_artifact: bool = False
```

Stamp the CleverHans square on positive-class images.

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.arch_key`

```python
arch_key() -> str
```

The ckpts subtree name for this source/target pair.

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.experiment`

```python
experiment: str = 'all'
```

Binary concept to run (see mthesis.experiments.concepts), or 'all'.

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.experiment_names`

```python
experiment_names() -> list[str]
```

The concepts this run covers.

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.normalize_a`

```python
normalize_a: bool = False
```

Fit A on L2-row-normalized activations; every stage then uses the '..._normalized' ckpts subtree.

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.output_dir`

```python
output_dir() -> Path
```

Root of every file the MLP stages write for this source/target pair.

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.params_path`

```python
params_path: Path = Path('params/mlp/vary_data_fix_models.json')
```

Params JSON (seeds, layer indices, extra_maps config).

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.src_arch`

```python
src_arch: str = 'mlp_128_64_32'
```

Source architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

####### `mthesis.run.mlp.run_train_mlp.TrainMlpParameters.tgt_arch`

```python
tgt_arch: str = 'mlp_128_64_32'
```

Target architecture: name of a params/mlp/vision_model/<name>.yaml file. Must match across stages.

###### `mthesis.run.mlp.run_train_mlp.copy_run_models`

```python
copy_run_models(models_from: str, params: Params, pair: str, run_idx: int, paths: dict[str, Path], hidden_dims: dict[str, tuple[int, int, int]]) -> None
```

Copy one run's source and target models from ``models_from`` instead of training them.

###### `mthesis.run.mlp.run_train_mlp.load_mlp_arch`

```python
load_mlp_arch(name: str) -> dict
```

Read one ``params/mlp/vision_model/<name>.yaml`` architecture config.

###### `mthesis.run.mlp.run_train_mlp.main`

```python
main(params: TrainMlpParameters) -> None
```

MLP pipeline stage 1: train models.

###### `mthesis.run.mlp.run_train_mlp.train_run`

```python
train_run(run_idx: int, params: Params, src_hidden_dims: tuple[int, int, int], tgt_hidden_dims: tuple[int, int, int], ckpts_root: Path, add_artifact: bool, arch: str) -> dict[str, Path]
```

Train (or copy, see ``Params.models_from``) both MLPs of one run; returns the run's canonical artifact paths.

#### `mthesis.run.resnet`

##### `mthesis.run.resnet.run_activation_size`

Runs 9 ResNet models over layer 3/4

Resnet Models: ResNet-18, ResNet-34, ResNet50, three training recipes: a1, a3, tv
resnet18.a1_in1k
resnet18.a3_in1k
resnet18.tv_in1k
resnet34.a1_in1k
...
resnet50.tv_in1k

Cut Layer Idx: 3/4

Images: Val Images Truck Classes ImageNet
Measure magnitude of intermediate activations in several ResNet models
Activations live at different scales, to compare the steering (alpha * v, where v is unit length)
across different models we measure the scale as follow:

For every model and layer, the scale is taken over the per-position channel
vectors ``f = feat[i, :, h, w]`` (the vectors the steering shifts):

    rms_norm              sqrt(E ||f||^2)
                          alpha / rms_norm = relative perturbation

Images: by default the validation images of the five truck-confusion classes,
i.e. exactly the images the steering sweeps run on. ``image_set=val`` uses
``images_per_class`` images of every ImageNet val class instead.

Every model runs at the pinned 224px resolution with its own inference
transform (``load_resnet``), as in the steering runs.

Run from the repo root::

    python -m mthesis.run.resnet.run_activation_size
    python -m mthesis.run.resnet.run_activation_size image_set=val images_per_class=5

###### `mthesis.run.resnet.run_activation_size.ActivationSizeParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

####### `mthesis.run.resnet.run_activation_size.ActivationSizeParameters.image_root`

```python
image_root: Path = IMAGENET_VAL_DATA
```

ImageNet val directory holding one folder per class wnid.

####### `mthesis.run.resnet.run_activation_size.ActivationSizeParameters.image_set`

```python
image_set: Literal['truck', 'val'] = 'truck'
```

truck: val images of the five truck-confusion classes (the steering images); val: images_per_class
images of every val class.

####### `mthesis.run.resnet.run_activation_size.ActivationSizeParameters.images_per_class`

```python
images_per_class: PositiveInt | None = None
```

Cap on images per class (default: all; set it for image_set=val).

####### `mthesis.run.resnet.run_activation_size.ActivationSizeParameters.layers`

```python
layers: list[CutLayer] = DEFAULT_LAYERS
```

Cut-layer indices to measure.

####### `mthesis.run.resnet.run_activation_size.ActivationSizeParameters.models`

```python
models: list[str] = DEFAULT_MODELS
```

timm model names (default: resnet{18,34,50}.{a1,a3,tv}_in1k).

####### `mthesis.run.resnet.run_activation_size.ActivationSizeParameters.output`

```python
output: Path = DEFAULT_OUTPUT
```

CSV the rows are written to.

###### `mthesis.run.resnet.run_activation_size.LayerStats`

```python
LayerStats() -> None
```

Running RMS norm of the per-position channel vectors of one layer.

###### `mthesis.run.resnet.run_activation_size.image_paths`

```python
image_paths(image_root: Path, image_set: str, images_per_class: int | None) -> list[Path]
```

Sorted image paths of the requested set (deterministic across models).

##### `mthesis.run.resnet.run_evaluate_watermark_class_confusion`

Compare pretrained ResNeT models ImageNet predictions with/without a watermark and save confusion matrices + summary metrics.
run with: sbatch apptainer/resnet/run_confusion_matrix.slurm

###### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.SelectedImageDataset`

```python
SelectedImageDataset(samples: list[Sample]) -> None
```

Bases: <code>[Dataset](#torch.utils.data.Dataset)[[Item](#mthesis.run.resnet.run_evaluate_watermark_class_confusion.Item)]</code>

samples: list of (image_path, global_class_index, local_class_index).

###### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.WatermarkConfusionParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

####### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.WatermarkConfusionParameters.output_dir`

```python
output_dir: Path | None = None
```

Directory to write outputs to (default: OUTPUT_DIR_BASE/<vision_model>).

####### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.WatermarkConfusionParameters.output_tag`

```python
output_tag: str = ''
```

Suffix inserted before the extension of every output filename.

####### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.WatermarkConfusionParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

####### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.WatermarkConfusionParameters.watermark_scale`

```python
watermark_scale: PositiveFloat = WATERMARK_SCALE
```

Watermark scale passed to apply_watermark.

###### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.extract_logits`

```python
extract_logits(model_output: ModelOutput) -> torch.Tensor
```

Pull a logits tensor out of common model output structures.

###### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.get_imagenet_class_names`

```python
get_imagenet_class_names() -> list[str]
```

Standard 1,000 ImageNet class names, in the order model logits use.

###### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.predict_images`

```python
predict_images(model: nn.Module, transform: Transform, images: list[Image.Image], selected_global_indices: list[int]) -> tuple[list[int], list[int]]
```

Closed-set prediction: argmax restricted to the selected ImageNet classes.

###### `mthesis.run.resnet.run_evaluate_watermark_class_confusion.resolve_class_selector`

```python
resolve_class_selector(selector: str | int, imagenet_class_names: list[str], wnids: list[str]) -> int
```

Resolve a class via integer index, WNID (e.g. n04461696), exact name, or unique substring.

##### `mthesis.run.resnet.run_explainmethods_resnet`

###### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters`

Bases: <code>[ResnetStageParameters](#mthesis.run.common.parameters.ResnetStageParameters)</code>

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.maps`

```python
maps: list[str] | None = None
```

Map names to explain (default: every fitted map). Output then goes to explanations_<maps>/.

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.refs`

```python
refs: list[ReferenceHead] = list(REFERENCE_HEADS)
```

Reference heads explained next to the transferred ones; [] for none.

####### `mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.resnet.run_explainmethods_resnet.build_stitched_heads`

```python
build_stitched_heads(family: str, concept_vectors: dict, src_model: torch.nn.Module, tgt_model: torch.nn.Module, map_names: list[str], cut_layer: str, device: torch.device, rand_seed: int, tau: float | None, rules: tuple[str, ...] = TRANSFER_RULES, refs: tuple[str, ...] = REFERENCE_HEADS) -> dict[str, StitchedResnetClassifier]
```

One stitched classifier per concept vector of one family ('v' or 'vmean').
head:   - src: concept vector on source model space
        - tgt: concept vector on target model space
        - fwd_<map>: src transferred with <map> using forward transfer rule
        - geo_<map>: src transferred with <map> using geometric transfer rule
        - identity: src concept vector used unchanged on target model space (A = I)
        - rand: random vector on target model space

###### `mthesis.run.resnet.run_explainmethods_resnet.explain_family`

```python
explain_family(family: str, heads: dict[str, StitchedResnetClassifier], src_transform: Transform, tgt_transform: Transform, base_paths: list[Path], watermark: Image.Image, device: torch.device, out_dir: Path) -> None
```

IG heatmaps + cosine/spearman table + watermark focus + 3-order
faithfulness curves, for one concept-vector family ('v' or 'vmean').
src -> source ResNet
tgt -> target ResNet
fwd_* -> target ResNet
geo_* -> target ResNet
rand -> target ResNet

positive -> pixel supports the concepts
negative -> pixel works against the concept
near zero -> little influence

###### `mthesis.run.resnet.run_explainmethods_resnet.main`

```python
main(params: ExplainMethodsResnetParameters) -> None
```

ResNet pipeline stage 4: explanation methods.

##### `mthesis.run.resnet.run_fc_cosine_garbage_truck`

Cosine similarity between the layer-4 concept vectors and the garbage-truck
row of the TARGET model's classifier.

Activation \sigma_4(x) is a Tensor of shape 512 x 7 x 7.

The ResNet head after the last layer4 ReLU is

    f(x) = W * GAP(sigma_4(x)) + b,    W in R^{1000 x C}  (C = 512 / 2048)

and the layer-4 probes live in the same C-dim per-position space as the input
of W, so cos(v, W[569]) says how much a concept direction points towards the
garbage-truck logit (569 = n03417042 "garbage truck, dustcart").

Concept vectors (all in the target model's layer-4 space):
    v_T, vmean_T,
    v_fwd_<map>, vmean_fwd_<map>, v_geo_<map>, vmean_geo_<map>
        for <map> in ortho, ls, cond1, cond5, cond10, cond30, random
    v_T_random

Besides the signed cosine to row 569, each row records where 569 ranks among
all 1000 classes by that cosine (1 = the class the vector is most aligned with)
and which class is the most aligned one, so a small cosine can be read against
what the vector does point at. ``subset_rank`` repeats the rank among the five
truck classes only (TRUCK_SUBSET_IDX).

A second table compares the SOURCE-native vectors v_S, vmean_S with the
source model's own fc.weight row 569 (same columns), as a reference for how
aligned the concept is before any transfer.

###### `mthesis.run.resnet.run_fc_cosine_garbage_truck.FcCosineParameters`

Bases: <code>[ProbeSubtreeParameters](#mthesis.run.common.parameters.ProbeSubtreeParameters)</code>

####### `mthesis.run.resnet.run_fc_cosine_garbage_truck.FcCosineParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat = DEFAULT_CLEAN_NEG_FRAC
```

Clean-negative share of the probe pool (default: the '_cleanneg1' layer-4 runs).

####### `mthesis.run.resnet.run_fc_cosine_garbage_truck.FcCosineParameters.cut_layer`

```python
cut_layer: Literal[4] = CUT_LAYER
```

Fixed: the classifier weight W only exists for the pooled layer4 output.

####### `mthesis.run.resnet.run_fc_cosine_garbage_truck.FcCosineParameters.maps`

```python
maps: list[str] = DEFAULT_MAPS
```

Map names whose transferred vectors are compared.

####### `mthesis.run.resnet.run_fc_cosine_garbage_truck.FcCosineParameters.normalize_a`

```python
normalize_a: bool = False
```

Read the '..._normalized' ckpts subtree.

####### `mthesis.run.resnet.run_fc_cosine_garbage_truck.FcCosineParameters.output_dir`

```python
output_dir: Path = COMBINED_DIR
```

Where the combined CSVs go.

####### `mthesis.run.resnet.run_fc_cosine_garbage_truck.FcCosineParameters.params`

```python
params: Path | None = None
```

extra_maps config JSON (default: params/resnet/vary_data_fix_models.json).

####### `mthesis.run.resnet.run_fc_cosine_garbage_truck.FcCosineParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Probe training pool; selects the ckpts subtree read.

####### `mthesis.run.resnet.run_fc_cosine_garbage_truck.FcCosineParameters.vision_model`

```python
vision_model: list[str] = DEFAULT_VISION_MODELS
```

params/resnet/vision_model/<name>.yaml names (default: all 18 a1/a3/tv pairs of ResNet-18/34/50).

###### `mthesis.run.resnet.run_fc_cosine_garbage_truck.fc_cosine_rows`

```python
fc_cosine_rows(concept_vectors: dict, keys: list[str], fc_weight: np.ndarray, class_idx: int = GARBAGE_TRUCK_IDX, subset_idx: list[int] = TRUCK_SUBSET_IDX) -> pd.DataFrame
```

One row per concept vector: cos(v, W[class_idx]) plus its class rank.

``subset_rank`` is the same rank restricted to the truck classes
``subset_idx`` (1 = garbage truck is the most aligned truck class).

###### `mthesis.run.resnet.run_fc_cosine_garbage_truck.ordered_keys`

```python
ordered_keys(concept_vectors: dict, maps: list[str]) -> list[str]
```

v_T, vmean_T, then the four transferred vectors per map, then random.

###### `mthesis.run.resnet.run_fc_cosine_garbage_truck.run_vision_model`

```python
run_vision_model(vision_model: str, args: FcCosineParameters) -> tuple[pd.DataFrame, pd.DataFrame]
```

Cosine tables for one ``params/resnet/vision_model/<name>.yaml`` pair.

Returns (target table, source table): the target-space vectors against
the target fc, and v_S / vmean_S against the source fc. Both are empty
(after printing why) when the pair's layer-4 probes or ls/ortho maps are
missing. A missing cond/random map only drops that map's vectors.

##### `mthesis.run.resnet.run_generate_activation_files_resnet`

ResNet pipeline stage 1 (see apptainer/run_pipeline.slurm / mthesis.run.run_pipeline).
Generates activation files (2 for cv, 2 for A, 2 for val) and stores them in temp folder

###### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters`

Bases: <code>[ResnetEvalStageParameters](#mthesis.run.common.parameters.ResnetEvalStageParameters)</code>

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat = 0.0
```

probe_pool coverage only: share of negatives drawn from random positions of the CLEAN image
instead of uncovered positions of the stamped image.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.eval_clean_neg_frac`

```python
eval_clean_neg_frac: UnitFloat | None = None
```

Clean-negative share of the eval activations (default: clean_neg_frac).

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.eval_probe_pool`

```python
eval_probe_pool: ProbePool | None = None
```

Pool of the held-out eval (val) activations (default: probe_pool). Share it across probe variants
so their ROC-AUCs stay comparable.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.force_regen_a`

```python
force_regen_a: bool = False
```

Re-extract the affine-map (A) activations even when a complete file for this model pair and cut
layer is already on this node. A does not depend on the probe pool, so it is reused by default.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.resnet.run_generate_activation_files_resnet.GenerateActivationsResnetParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.resnet.run_generate_activation_files_resnet.a_activations`

```python
a_activations(src_model: str, tgt_model: str, cut_idx: int) -> tuple[Path, Path]
```

Return one pair's source and target A files, extracting any not on this node.

###### `mthesis.run.resnet.run_generate_activation_files_resnet.cv_paths_and_split`

```python
cv_paths_and_split(cv_classes: CvClasses) -> tuple[list[Path], np.ndarray]
```

Probe training images and their train/val/test folds.

###### `mthesis.run.resnet.run_generate_activation_files_resnet.main`

```python
main(params: GenerateActivationsResnetParameters) -> None
```

ResNet pipeline stage 1: generate activation files.

###### `mthesis.run.resnet.run_generate_activation_files_resnet.val_paths_and_split`

```python
val_paths_and_split(cv_classes: CvClasses) -> tuple[list[Path], np.ndarray]
```

Held-out ImageNet-val eval images and their val/test folds.

##### `mthesis.run.resnet.run_lrp_resnet`

LRP heatmaps of the stitched concept heads, same inputs as the SHAP stage.

###### `mthesis.run.resnet.run_lrp_resnet.explain_family`

```python
explain_family(family: str, heads: dict[str, StitchedResnetClassifier], src_transform: Transform, tgt_transform: Transform, base_paths: list[Path], out_dir: Path) -> None
```

Write heatmaps.npz and one png per clean/watermarked image.

###### `mthesis.run.resnet.run_lrp_resnet.main`

```python
main(params: LrpResnetParameters) -> None
```

Explain the IG stage's heads with EpsilonGammaBox LRP.

##### `mthesis.run.resnet.run_metrics_resnet`

###### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters`

Bases: <code>[ResnetEvalStageParameters](#mthesis.run.common.parameters.ResnetEvalStageParameters)</code>

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.alpha_max`

```python
alpha_max: PositiveFloat = DEFAULT_ALPHA_MAX
```

Largest |alpha| of the target-model steering sweep, a raw distance in the target's activation space.
The source-model sweep keeps the default grid.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat = 0.0
```

probe_pool coverage only: share of negatives drawn from random positions of the CLEAN image
instead of uncovered positions of the stamped image.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.eval_clean_neg_frac`

```python
eval_clean_neg_frac: UnitFloat | None = None
```

Clean-negative share of the eval activations (default: clean_neg_frac).

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.eval_probe_pool`

```python
eval_probe_pool: ProbePool | None = None
```

Pool of the held-out eval (val) activations (default: probe_pool). Share it across probe variants
so their ROC-AUCs stay comparable.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.normalize_a`

```python
normalize_a: bool = False
```

Match a normalize_a fitting run: reads the '..._normalized' ckpts subtree.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.params_path`

```python
params_path: Path = DEFAULT_PARAMS
```

extra_maps config JSON (must match the one run_train_cavs_affinemaps_resnet used).

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.steer_maps`

```python
steer_maps: list[str] | None = None
```

Map names whose transferred vectors get a causal alpha sweep (default: every fitted map). The sweep
costs one forward pass per (vector, alpha, image), so restrict it to the maps whose steering you plot.
The ROC-AUC / cosine / A-diagnostics tables always cover every map.

####### `mthesis.run.resnet.run_metrics_resnet.MetricsResnetParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.resnet.run_metrics_resnet.compute_roc_table_val`

```python
compute_roc_table_val(concept_vectors: dict, source_val_h5: Path, target_val_h5: Path, A_ortho_path: Path, A_ls_path: Path, device: torch.device, save_path: Path, extra_map_paths: dict[str, Path] | None = None) -> pd.DataFrame
```

ROC-AUC on the imagenet garbage-truck val/test splits (with and without watermark on it).

###### `mthesis.run.resnet.run_metrics_resnet.compute_stitching`

```python
compute_stitching(src_model: torch.nn.Module, src_transform: Transform, tgt_model: torch.nn.Module, tgt_transform: Transform, map_paths: dict[str, Path], cut_layer: str, device: torch.device, save_path: Path) -> pd.DataFrame
```

Top-1 accuracy and agreement with the target of source, target and every
stitched model (one per map, incl. baselines), on one class-stratified
sample of the labelled ImageNet VAL split (A is fitted on TRAIN).

###### `mthesis.run.resnet.run_metrics_resnet.main`

```python
main(params: MetricsResnetParameters) -> None
```

ResNet pipeline stage 3: compute metrics.

##### `mthesis.run.resnet.run_negative_steering`

1. Run image through an ResNet
2. Steer at layer x:
    h' = h + \alpha concept vector (concept vector unit length)
3. Does the Prediction/ Ranking changes?
4. How does steering influence the amount of

alphas: -8, -7, ..., 0, ... 7, 8

If we add or subtract a learned concept direction inside a ResNet how do the network's activations and garbage-truck predicitons change?
How does steering interact with ReLU: how many activations become negative before the next ReLU?

###### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters`

Bases: <code>[ProbeSubtreeParameters](#mthesis.run.common.parameters.ProbeSubtreeParameters)</code>

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.alpha_max`

```python
alpha_max: PositiveFloat = DEFAULT_ALPHA_MAX
```

Sweep -alpha_max .. +alpha_max.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.alpha_step`

```python
alpha_step: PositiveFloat = DEFAULT_ALPHA_STEP
```

Alpha grid spacing.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.batch_size`

```python
batch_size: PositiveInt = DEFAULT_BATCH_SIZE
```

Images per forward batch.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat = 0.0
```

Clean-negative share of the probe pool (selects '_cleanneg<frac>').

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

Layer the probes and maps were fitted at.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.directions`

```python
directions: list[str] | None = None
```

Explicit concept-vector keys to sweep (e.g. [v_T,v_geo_ortho]), overriding steer_maps.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.max_images`

```python
max_images: PositiveInt | None = None
```

Cap on images per steer class (default: all 50 val images).

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.normalize_a`

```python
normalize_a: bool = False
```

Read the '..._normalized' ckpts subtree.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.output_dir`

```python
output_dir: Path = COMBINED_DIR
```

Where the per-vision-model and combined CSVs go.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.params`

```python
params: Path | None = None
```

extra_maps config JSON (default: params/resnet/vary_data_fix_models.json).

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Probe training pool; selects the ckpts subtree read.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.steer_classes`

```python
steer_classes: list[str] = list(TRUCK_CLASSES_WNID)
```

ImageNet val classes to steer, from the truck-confusion set.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.steer_maps`

```python
steer_maps: list[str] | None = None
```

Maps whose transferred vectors are swept (default: every fitted map). Base keys (v_T / vmean_T /
v_T_random) are always kept.

####### `mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters.vision_model`

```python
vision_model: list[str] = DEFAULT_VISION_MODELS
```

params/resnet/vision_model/<name>.yaml names to steer.

###### `mthesis.run.resnet.run_negative_steering.ReLUProbe`

```python
ReLUProbe(block: torch.nn.Module) -> None
```

Captures the pre- and post-activation of a residual block's first ReLU.

timm's ResNet blocks use ``nn.ReLU(inplace=True)``,
ReLU overwrittes pre-ReLU tensor.

###### `mthesis.run.resnet.run_negative_steering.neg_fraction`

```python
neg_fraction(x: torch.Tensor) -> np.ndarray
```

Per-image share of strictly negative entries (over channels x H x W).

###### `mthesis.run.resnet.run_negative_steering.negative_steering_rows`

```python
negative_steering_rows(model: torch.nn.Module, transform: Transform, concept_vectors: dict[str, tuple[np.ndarray, np.ndarray]], keys: list[str], image_paths: list[Path], cut_layer: str, alphas: np.ndarray, device: torch.device, batch_size: int = DEFAULT_BATCH_SIZE) -> pd.DataFrame
```

One row per (image, direction, alpha): ReLU sparsity + steering metrics.

The unsteered pass is run once per batch and rides along on every row as
the ``*_baseline`` columns, so a row carries its own reference point. It
is the alpha = 0 row by construction, which makes those columns a
consistency check as well.

###### `mthesis.run.resnet.run_negative_steering.next_stage`

```python
next_stage(cut_layer: str) -> str
```

The residual stage whose first ReLU sees the steered activations.

###### `mthesis.run.resnet.run_negative_steering.output_stem`

```python
output_stem(args: NegativeSteeringParameters) -> str
```

Filename stem for the tables in ``output_dir``: cut layer + subtree.

###### `mthesis.run.resnet.run_negative_steering.resolve_output_dir`

```python
resolve_output_dir(src_model: str, tgt_model: str, args: ProbeSubtreeParameters) -> Path
```

This pair's ckpts directory, falling back to the pre-suffix layout.

``ckpts_output_dir`` names the probe's training pool in the directory
(``..._3_3_coverage``), but the runs that produced the a1 <-> tv layer-3
checkpoints predate that suffix and live under the bare
``<src>_<tgt>_<s>_<t>`` name -- see ``probe_pool_suffix``'s note. Those
directories hold exactly the default coverage pool, so falling back to
them is only correct while the pool knobs are at their defaults; any other
pool must use the suffixed path or it would silently read another probe's
maps.

###### `mthesis.run.resnet.run_negative_steering.resolve_params`

```python
resolve_params(vision_model: str, args: ProbeSubtreeParameters) -> Path
```

``params`` if given, else the default params file the pipeline uses.

Its ``extra_maps`` block is what ``extra_map_files`` hashes the map
directory by, so it must match the file run_pipeline fitted with.
``vision_model`` is unused since calibration was dropped; kept so callers
need no change.

###### `mthesis.run.resnet.run_negative_steering.run_vision_model`

```python
run_vision_model(vision_model: str, args: NegativeSteeringParameters, device: torch.device) -> pd.DataFrame
```

Sweep one ``params/resnet/vision_model/<name>.yaml`` pair's target model.

Returns an empty frame (after printing why) when stage 2's outputs for the
pair are missing, so a batch over all six pairs is not lost to one that
has not been run yet.

###### `mthesis.run.resnet.run_negative_steering.select_directions`

```python
select_directions(concept_vectors: dict, args: NegativeSteeringParameters) -> list[str]
```

Target-space keys to sweep: ``directions`` verbatim, else ``steer_maps``.

###### `mthesis.run.resnet.run_negative_steering.summary_table`

```python
summary_table(df: pd.DataFrame) -> pd.DataFrame
```

Collapse the per-image rows to a mean per (pair, class, direction, alpha).

###### `mthesis.run.resnet.run_negative_steering.zero_fraction`

```python
zero_fraction(x: torch.Tensor) -> np.ndarray
```

Per-image share of exactly-zero entries (over channels x H x W).

##### `mthesis.run.resnet.run_preprocessing_accuracy_resnet`

ImageNet validation accuracy of the a1 and tv ResNets under each other's preprocessing.

The a1 and tv checkpoints ship different inference transforms (a1: resize 235
bicubic, tv: resize 256 bilinear, both centre crop 224), so the same token
position covers different image content in source and target. Scoring every
model under both transforms shows what a shared preprocessing would cost.

run with: sbatch apptainer/resnet/run_preprocessing_accuracy_resnet.slurm

###### `mthesis.run.resnet.run_preprocessing_accuracy_resnet.MultiTransformDataset`

```python
MultiTransformDataset(samples: list[tuple[Path, int]], transforms: dict[str, Transform]) -> None
```

Bases: <code>[Dataset](#torch.utils.data.Dataset)[[tuple](#tuple)[[dict](#dict)[[str](#str), [Tensor](#torch.Tensor)], [int](#int)]]</code>

Each image decoded once and transformed by every preprocessing, in the workers.

###### `mthesis.run.resnet.run_preprocessing_accuracy_resnet.PreprocessingAccuracyParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

####### `mthesis.run.resnet.run_preprocessing_accuracy_resnet.PreprocessingAccuracyParameters.max_per_class`

```python
max_per_class: PositiveInt | None = None
```

Cap on images per class, for quick checks; None scores the full split.

####### `mthesis.run.resnet.run_preprocessing_accuracy_resnet.PreprocessingAccuracyParameters.split_dir`

```python
split_dir: Path = DATA_ROOT
```

ImageNet split directory holding one folder per class wnid.

###### `mthesis.run.resnet.run_preprocessing_accuracy_resnet.count_hits`

```python
count_hits(loader: DataLoader, models: dict[str, torch.nn.Module], device: torch.device) -> dict[tuple[str, str], tuple[int, int]]
```

Top-1 and top-5 hit counts per (model, preprocessing).

###### `mthesis.run.resnet.run_preprocessing_accuracy_resnet.native_preprocessing`

```python
native_preprocessing(transform: Transform, preprocessings: dict[str, Transform]) -> str
```

Name of the preprocessing identical to ``transform``.

##### `mthesis.run.resnet.run_shap_resnet`

GradientShap heatmaps of the stitched concept heads, same inputs as the IG stage.

###### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters`

Bases: <code>[ExplainMethodsResnetParameters](#mthesis.run.resnet.run_explainmethods_resnet.ExplainMethodsResnetParameters)</code>

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.n_samples`

```python
n_samples: int = N_SAMPLES
```

Noisy baseline/interpolation draws per image and head.

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.refs`

```python
refs: list[ReferenceHead] = list(REFERENCE_HEADS)
```

Reference heads explained next to the transferred ones; [] for none.

####### `mthesis.run.resnet.run_shap_resnet.ShapResnetParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.resnet.run_shap_resnet.explain_family`

```python
explain_family(family: str, heads: dict[str, StitchedResnetClassifier], src_transform: Transform, tgt_transform: Transform, base_paths: list[Path], n_samples: int, out_dir: Path) -> None
```

Write heatmaps.npz and one png per clean/watermarked image.

###### `mthesis.run.resnet.run_shap_resnet.main`

```python
main(params: ShapResnetParameters) -> None
```

Explain the IG stage's heads with GradientShap.

##### `mthesis.run.resnet.run_steered_heatmaps_resnet`

Heatmaps of class logits of the target ResNet, unsteered vs steered.

Every val image of the image classes is explained, clean and watermarked, once
with the plain target model and once per alpha and direction u with

    f_alpha(x) = part2(part1(x) + alpha * u / |u|)[explain_class]

u being a target-space concept vector (default vmean_T, vmean_fwd_ortho,
vmean_fwd_ls) added after the cut layer, as in the model-steering sweeps, or
the isotropic random control v_T_random of those sweeps.
Clean images are steered with +alpha (adding the watermark), watermarked ones
with -alpha (removing it), so each steered row is read against the unsteered
other variant. The steering offset gets LRP's epsilon rule, so like any bias
it keeps its own share of the relevance instead of pushing it onto the pixels.

Writes ckpts/resnet/<subtree>/steered_heatmaps_<method>/<explain_class>/:
heatmaps.npz and <direction>/<image_class>_<image>.png.

###### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredClassLogit`

```python
SteeredClassLogit(model: nn.Module, cut_layer: str, offset: torch.Tensor, class_idx: int) -> None
```

Bases: <code>[Module](#torch.nn.Module)</code>

One class logit of a ResNet whose cut-layer activations are shifted by ``offset``.

###### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters`

Bases: <code>[ResnetStageParameters](#mthesis.run.common.parameters.ResnetStageParameters)</code>

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.alphas`

```python
alphas: list[PositiveFloat] = Field(default=[0.25, 0.5, 0.75, 1.0], min_length=1)
```

Steering strengths along the unit-normalised direction: +alpha on clean, -alpha on watermarked images.
The unsteered model is always explained too. ResNet-18 layer-3 tokens have norm ~3, so alpha >= 2
already leaves the activation manifold.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.directions`

```python
directions: list[str] = Field(default=DIRECTIONS, min_length=1)
```

Target-space concept vectors to steer along, e.g. vmean_T, vmean_fwd_ortho, v_T, v_T_random (control).

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.explain_classes`

```python
explain_classes: list[TruckClass] = Field(default=['tow_truck', 'garbage_truck', 'fire_engine', 'pickup', 'moving_van'], min_length=1)
```

ImageNet classes whose logits are explained, each into its own folder.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.image_classes`

```python
image_classes: list[TruckClass] = Field(default=IMAGE_CLASSES, min_length=1)
```

ImageNet val classes whose images are explained.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.image_root`

```python
image_root: Path = IMAGENET_VAL_DATA
```

ImageNet val directory holding one folder per class wnid.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.max_images`

```python
max_images: PositiveInt = 10
```

Val images per image class.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.method`

```python
method: Method = 'lrp'
```

Attribution method.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.variants`

```python
variants: list[Variant] = Field(default=['clean', 'wm'], min_length=1)
```

Image variants: clean (steered to add the watermark) and wm (steered to remove it).

####### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeredHeatmapsResnetParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.resnet.run_steered_heatmaps_resnet.SteeringShift`

```python
SteeringShift(offset: torch.Tensor) -> None
```

Bases: <code>[Module](#torch.nn.Module)</code>

Adds a fixed offset to the cut-layer activations.

###### `mthesis.run.resnet.run_steered_heatmaps_resnet.explain`

```python
explain(head: SteeredClassLogit, img: Image.Image, transform: Transform, method: Method, seed: int) -> Explanation
```

Heatmap, explained logit and top-1 class of ``head`` on ``img``.

###### `mthesis.run.resnet.run_steered_heatmaps_resnet.explain_images`

```python
explain_images(model: nn.Module, transform: Transform, directions: dict[str, np.ndarray], alphas: list[float], images: list[tuple[TruckClass, Path]], variants: list[Variant], cut_layer: str, explain_class: TruckClass, method: Method, watermark: Image.Image, out_dir: Path) -> None
```

Write one plot per (image, direction) and all heatmaps to heatmaps.npz, one row per (image, variant).

###### `mthesis.run.resnet.run_steered_heatmaps_resnet.main`

```python
main(params: SteeredHeatmapsResnetParameters) -> None
```

Explain the target model's class logit with and without steering.

###### `mthesis.run.resnet.run_steered_heatmaps_resnet.plot_steered_grid`

```python
plot_steered_grid(rows: list[SteeredRow], explained: str, title: str, save_path: Path) -> None
```

One row per variant: input image, unsteered heatmap, one heatmap per alpha, all on one scale.

###### `mthesis.run.resnet.run_steered_heatmaps_resnet.steering_offset`

```python
steering_offset(direction: np.ndarray, alpha: float) -> torch.Tensor
```

``alpha`` times the unit-normalised direction, as in the steering sweeps.

###### `mthesis.run.resnet.run_steered_heatmaps_resnet.val_images`

```python
val_images(root: Path, classes: list[TruckClass], max_images: int) -> list[tuple[TruckClass, Path]]
```

(class, path) of the first ``max_images`` val images of every class.

##### `mthesis.run.resnet.run_steering_logit_delta`

Garbage-truck logit before vs after steering the target model at layer 3.

For every a1 <-> tv pair of ResNet-18/34/50 (the TARGET model is steered),
every truck-confusion val image x, concept direction v (unit length) and alpha:

    model.eval(), torch.no_grad()
    logits_before = model(x)                          # no steering
    logits_after  = part2(part1(x) + alpha * v)       # v added after layer3
    delta_logit   = logits_after[:, 569] - logits_before[:, 569]

569 = n03417042 "garbage truck, dustcart". Besides the garbage-truck logit
each row keeps the maximum logit over all 1000 classes (before/after), so a
positive delta can be read against how much every other class moved too.

Run from the repo root::

    python -m mthesis.run.resnet.run_steering_logit_delta
    python -m mthesis.run.resnet.run_steering_logit_delta 'vision_model=[resnet18]' \
        'directions=[vmean_T,vmean_fwd_ortho]' max_images=10

###### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters`

Bases: <code>[NegativeSteeringParameters](#mthesis.run.resnet.run_negative_steering.NegativeSteeringParameters)</code>

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.alpha_max`

```python
alpha_max: PositiveFloat = DEFAULT_ALPHA_MAX
```

Sweep -alpha_max .. +alpha_max.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.alpha_step`

```python
alpha_step: PositiveFloat = DEFAULT_ALPHA_STEP
```

Alpha grid spacing.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.batch_size`

```python
batch_size: PositiveInt = DEFAULT_BATCH_SIZE
```

Images per forward batch.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat = 0.0
```

Clean-negative share of the probe pool (selects '_cleanneg<frac>').

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

Layer the probes and maps were fitted at.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.directions`

```python
directions: list[str] | None = None
```

Explicit concept-vector keys to sweep (e.g. [v_T,v_geo_ortho]), overriding steer_maps.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.image_root`

```python
image_root: Path = negsteer.IMAGENET_VAL_DATA
```

ImageNet val directory holding one folder per class wnid.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.max_images`

```python
max_images: PositiveInt | None = None
```

Cap on images per steer class (default: all 50 val images).

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.normalize_a`

```python
normalize_a: bool = False
```

Read the '..._normalized' ckpts subtree.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.output_dir`

```python
output_dir: Path = COMBINED_DIR
```

Where the per-vision-model and combined CSVs go.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.params`

```python
params: Path | None = None
```

extra_maps config JSON (default: params/resnet/vary_data_fix_models.json).

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Probe training pool; selects the ckpts subtree read.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.steer_classes`

```python
steer_classes: list[str] = list(TRUCK_CLASSES_WNID)
```

ImageNet val classes to steer, from the truck-confusion set.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.steer_maps`

```python
steer_maps: list[str] | None = None
```

Maps whose transferred vectors are swept (default: every fitted map). Base keys (v_T / vmean_T /
v_T_random) are always kept.

####### `mthesis.run.resnet.run_steering_logit_delta.SteeringLogitDeltaParameters.vision_model`

```python
vision_model: list[str] = DEFAULT_VISION_MODELS
```

params/resnet/vision_model/<name>.yaml names whose target model is steered.

###### `mthesis.run.resnet.run_steering_logit_delta.logit_delta_rows`

```python
logit_delta_rows(model: nn.Module, transform: Transform, concept_vectors: dict, keys: list[str], image_paths: list[Path], cut_layer: str, alphas: np.ndarray, device: torch.device, batch_size: int = DEFAULT_BATCH_SIZE, class_idx: int = GARBAGE_TRUCK_IDX) -> pd.DataFrame
```

One row per (image, direction, alpha): garbage-truck logit before/after.

###### `mthesis.run.resnet.run_steering_logit_delta.run_vision_model`

```python
run_vision_model(vision_model: str, args: SteeringLogitDeltaParameters, device: torch.device) -> pd.DataFrame
```

Sweep one ``params/resnet/vision_model/<name>.yaml`` pair's target model.

###### `mthesis.run.resnet.run_steering_logit_delta.summary_table`

```python
summary_table(df: pd.DataFrame) -> pd.DataFrame
```

Mean / std / n of delta_logit per (pair, class, direction, alpha).

##### `mthesis.run.resnet.run_steering_sensitivity_resnet`

Own-class rank of the target ResNet as the watermark concept is steered out or in.

On the ImageNet val images of class j, a unit target-space concept direction u
is added to the cut-layer tokens with strength s, and the rank of class j among
the target model's logits of the five truck classes (1 .. 5) is recorded:

    s < 0, watermarked images:  h_wm    + s * m * u
    s >= 0, clean images:       h_clean + s * m * u

m is 1 on the tokens the watermark covers (tokens=covered) or on every token
(tokens=all). s = 0 is scored on the watermarked images as well, as the
reference the negative strengths start from.

Run from the repo root::

    python -m mthesis.run.resnet.run_steering_sensitivity_resnet vision_model=resnet18
    python -m mthesis.run.resnet.run_steering_sensitivity_resnet tokens=all

Writes ckpts/resnet/<subtree>/model_steering_sensitivity[_alltokens].{csv,png}
(mean rank per class) and model_steering_sensitivity[_alltokens]_top1.png
(fraction of images whose own class ranks first).

###### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters`

Bases: <code>[ResnetStageParameters](#mthesis.run.common.parameters.ResnetStageParameters)</code>

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.directions`

```python
directions: list[str] = Field(default=DIRECTIONS, min_length=1)
```

Target-space concept vectors, one panel each (e.g. vmean_T, vmean_fwd_<map>, v_T).

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.image_classes`

```python
image_classes: list[TruckClass] = Field(default=TRUCK_CLASSES, min_length=1)
```

ImageNet val classes; each is scored on the rank of its own class.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.image_root`

```python
image_root: Path = IMAGENET_VAL_DATA
```

ImageNet val directory holding one folder per class wnid.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.max_images`

```python
max_images: PositiveInt = 50
```

Val images per class (ImageNet has 50).

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.params`

```python
params: Path = DEFAULT_PARAMS
```

extra_maps config JSON the maps were fitted with (locates e.g. A_random).

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.strengths`

```python
strengths: list[float] = Field(default=DEFAULT_STRENGTHS, min_length=1)
```

Steering strengths: negative ones act on watermarked images, the others on clean images.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.tokens`

```python
tokens: Tokens = 'covered'
```

Cut-layer tokens steered: the ones the watermark covers, or all of them.

####### `mthesis.run.resnet.run_steering_sensitivity_resnet.SteeringSensitivityResnetParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.resnet.run_steering_sensitivity_resnet.coverage_mask`

```python
coverage_mask(img: Image.Image, watermark: Image.Image, transform: Transform, grid_hw: tuple[int, int]) -> torch.Tensor
```

(H, W) float mask of the cut-layer tokens the watermark overlaps, as the probe labels them.

###### `mthesis.run.resnet.run_steering_sensitivity_resnet.main`

```python
main(params: SteeringSensitivityResnetParameters) -> None
```

Steer the target model along every direction and rank each image's own class.

###### `mthesis.run.resnet.run_steering_sensitivity_resnet.plot_steering_sensitivity`

```python
plot_steering_sensitivity(df: pd.DataFrame, y: str, ylabel: str, ylim: tuple[float, float], title: str, save_path: Path) -> None
```

One panel per direction: mean of ``y`` per class against the steering strength.

The line runs over the requested strengths (watermarked below 0, clean from 0 on).

###### `mthesis.run.resnet.run_steering_sensitivity_resnet.steering_rows`

```python
steering_rows(model: nn.Module, transform: Transform, directions: dict[str, np.ndarray], strengths: list[float], images: list[tuple[TruckClass, Path]], cut_layer: str, tokens: Tokens, watermark: Image.Image, device: torch.device) -> pd.DataFrame
```

One row per (image, direction, strength, variant): 5-truck rank of the image's own class.

###### `mthesis.run.resnet.run_steering_sensitivity_resnet.target_directions`

```python
target_directions(params: SteeringSensitivityResnetParameters) -> dict[str, np.ndarray]
```

The requested concept vectors of the fitted pair, as flat arrays.

###### `mthesis.run.resnet.run_steering_sensitivity_resnet.token_mask`

```python
token_mask(img: Image.Image, watermark: Image.Image, transform: Transform, grid_hw: tuple[int, int], tokens: Tokens) -> torch.Tensor
```

(H, W) float mask of the steered cut-layer tokens.

###### `mthesis.run.resnet.run_steering_sensitivity_resnet.unit`

```python
unit(direction: np.ndarray) -> torch.Tensor
```

The direction as a unit-length float tensor, as in the steering sweeps.

###### `mthesis.run.resnet.run_steering_sensitivity_resnet.variants`

```python
variants(strength: float) -> list[Variant]
```

Images a strength acts on; 0 is scored on both.

##### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet`

ResNet pipeline stage 2 (see apptainer/run_pipeline.slurm / mthesis.run.run_pipeline).
Reads model files (2 for cv, 2 for A generated by run_generate_model_activation_files.py) and stores them in ckpt folder

###### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters`

Bases: <code>[ResnetEvalStageParameters](#mthesis.run.common.parameters.ResnetEvalStageParameters)</code>

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat = 0.0
```

probe_pool coverage only: share of negatives drawn from random positions of the CLEAN image
instead of uncovered positions of the stamped image.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.eval_clean_neg_frac`

```python
eval_clean_neg_frac: UnitFloat | None = None
```

Clean-negative share of the eval activations (default: clean_neg_frac).

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.eval_probe_pool`

```python
eval_probe_pool: ProbePool | None = None
```

Pool of the held-out eval (val) activations (default: probe_pool). Share it across probe variants
so their ROC-AUCs stay comparable.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.normalize_a`

```python
normalize_a: bool = False
```

Fit A (ls/ortho/cond) on L2-row-normalized activations instead of raw ones.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.params_path`

```python
params_path: Path = DEFAULT_PARAMS
```

extra_maps config JSON (cond/random hyperparameters).

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.TrainCavsAffineMapsResnetParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.resnet.run_train_cavs_affinemaps_resnet.main`

```python
main(params: TrainCavsAffineMapsResnetParameters) -> None
```

ResNet pipeline stage 2: train CAV probes and affine maps.

##### `mthesis.run.resnet.run_watermark_all_classes`

How the garbage-truck watermark shifts ResNet predictions over all 1000 ImageNet classes.

Every ImageNet val image (all 1000 classes) is classified by the full 1000-way
argmax of the source and target model of one vision-model pair, clean and with
the watermark stamped at each scale s. For every class j:

    delta p_j(s) = p_j^wm(s) - p_j^clean

with p_j the fraction of all images predicted as j, and likewise for the mean
softmax probability of j. If the watermark carries the garbage-truck concept,
garbage truck is the class that gains the most.

Run from the repo root::

    python -m mthesis.run.resnet.run_watermark_all_classes vision_model=resnet18

Writes ckpts/resnet[_tvprep]/test/watermark_all_classes/<vision_model>/
class_shift.csv (one row per model, scale and class) and per_image_predictions.csv
(1000-way argmax per image, model and variant).

run: sbatch apptainer/resnet/watermark_all_classes.slurm
plot: python -m mthesis.vis.confusion.plot_watermark_all_classes

###### `mthesis.run.resnet.run_watermark_all_classes.StampedImages`

```python
StampedImages(paths: list[Path], transforms: dict[str, Transform], watermark: Image.Image, scales: list[float]) -> None
```

Bases: <code>[Dataset](#torch.utils.data.Dataset)[[dict](#dict)[[str](#str), [Tensor](#torch.Tensor)]]</code>

Per image and model: the clean then every watermarked variant, transformed.

###### `mthesis.run.resnet.run_watermark_all_classes.WatermarkAllClassesParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

####### `mthesis.run.resnet.run_watermark_all_classes.WatermarkAllClassesParameters.batch_size`

```python
batch_size: PositiveInt = 32
```

Images per forward batch.

####### `mthesis.run.resnet.run_watermark_all_classes.WatermarkAllClassesParameters.image_root`

```python
image_root: Path = IMAGENET_VAL_DATA
```

ImageNet val directory holding one folder per class wnid.

####### `mthesis.run.resnet.run_watermark_all_classes.WatermarkAllClassesParameters.max_images`

```python
max_images: PositiveInt = 50
```

Val images per class (ImageNet has 50).

####### `mthesis.run.resnet.run_watermark_all_classes.WatermarkAllClassesParameters.num_workers`

```python
num_workers: NonNegativeInt = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
```

Data-loader processes that decode and stamp the images.

####### `mthesis.run.resnet.run_watermark_all_classes.WatermarkAllClassesParameters.output_dir`

```python
output_dir: Path | None = None
```

Directory to write to (default: sweep_dir()/<vision_model>).

####### `mthesis.run.resnet.run_watermark_all_classes.WatermarkAllClassesParameters.scales`

```python
scales: list[PositiveFloat] = Field(default=WATERMARK_SCALES, min_length=1)
```

Watermark scales (fraction of the image width) to stamp.

####### `mthesis.run.resnet.run_watermark_all_classes.WatermarkAllClassesParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.resnet.run_watermark_all_classes.class_shift`

```python
class_shift(preds: npt.NDArray[np.int64], prob_sums: npt.NDArray[np.float64], scales: list[float], class_names: list[str]) -> pd.DataFrame
```

Per (scale, class): share of images predicted as it and its mean softmax, clean and watermarked.

###### `mthesis.run.resnet.run_watermark_all_classes.main`

```python
main(params: WatermarkAllClassesParameters) -> None
```

Classify clean and watermarked val images of all classes with source and target.

###### `mthesis.run.resnet.run_watermark_all_classes.predict`

```python
predict(models: dict[str, torch.nn.Module], loader: DataLoader, n_variants: int) -> tuple[dict[str, npt.NDArray[np.int64]], dict[str, npt.NDArray[np.float64]]]
```

Per model: 1000-way argmax (images x variants) and summed softmax (variants x classes).

###### `mthesis.run.resnet.run_watermark_all_classes.sweep_dir`

```python
sweep_dir() -> Path
```

Folder holding one subfolder per vision model, apart per preprocessing.

###### `mthesis.run.resnet.run_watermark_all_classes.val_paths`

```python
val_paths(root: Path, max_images: int) -> list[Path]
```

The first ``max_images`` val images of every class folder under ``root``.

##### `mthesis.run.resnet.run_watermark_sensitivity_resnet`

How the watermark shifts the target ResNet's predictions among the truck classes.

Every image of every requested class is classified by the argmax over the logits
of those classes only, clean and with the watermark stamped at scale s. For every
class j:

    delta p_j(s) = p_j^wm(s) - p_j^clean

with p_j the fraction of all images predicted as j, so a class gains when images
of other classes flip into it. This is the quantity of
mthesis/vis/confusion/plot_delta_prediction_frequency.py, for the target model of
one vision-model pair.

Run from the repo root::

    python -m mthesis.run.resnet.run_watermark_sensitivity_resnet vision_model=resnet18

Writes ckpts/resnet/<subtree>/delta_prediction_frequency_scale_sweep.csv (one row
per image and scale) and .png.

###### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters`

Bases: <code>[ResnetStageParameters](#mthesis.run.common.parameters.ResnetStageParameters)</code>

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.batch_size`

```python
batch_size: PositiveInt = 25
```

Images per forward batch.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.ckpts_dir`

```python
ckpts_dir(normalized: bool) -> Path
```

The ckpts subtree the probe/map stages share for this model pair and probe pool.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet stage to cut source and graft onto target at. Baked into every activation/ckpts path.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ImageNet classes of the probe's training and eval images: 'garbage_truck' or 'trucks' (all truck classes).
'trucks' writes to '<pool>_trucks' activation files and ckpts folders.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.image_classes`

```python
image_classes: list[TruckClass] = Field(default=TRUCK_CLASSES, min_length=1)
```

ImageNet val classes; also the classes the argmax runs over.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.image_root`

```python
image_root: Path = IMAGENET_VAL_DATA
```

ImageNet val directory holding one folder per class wnid.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.max_images`

```python
max_images: PositiveInt = 50
```

Val images per class (ImageNet has 50).

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.model_names`

```python
model_names() -> tuple[str, str]
```

Source and target model names of vision_model.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

Which concept the probe's two classes encode. 'coverage': watermark-covered vs uncovered tokens.
'image': random tokens of the stamped image vs random tokens of the clean image.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.scales`

```python
scales: list[PositiveFloat] = Field(default=DEFAULT_SCALES, min_length=1)
```

Watermark scales (fraction of the image width) to stamp.

####### `mthesis.run.resnet.run_watermark_sensitivity_resnet.WatermarkSensitivityResnetParameters.vision_model`

```python
vision_model: str = 'resnet18'
```

Name of a params/resnet/vision_model/<name>.yaml file.

###### `mthesis.run.resnet.run_watermark_sensitivity_resnet.delta_frequencies`

```python
delta_frequencies(df: pd.DataFrame, classes: list[TruckClass]) -> pd.DataFrame
```

Per (scale, class j): share of all images predicted as j watermarked minus clean.

###### `mthesis.run.resnet.run_watermark_sensitivity_resnet.main`

```python
main(params: WatermarkSensitivityResnetParameters) -> None
```

Classify clean and watermarked val images with the target model.

###### `mthesis.run.resnet.run_watermark_sensitivity_resnet.plot_class_curves`

```python
plot_class_curves(ax: Axes, df: pd.DataFrame, x: str, y: str) -> None
```

Mean of ``y`` per (image class, ``x``): one line per class with a +-1 SEM band.

###### `mthesis.run.resnet.run_watermark_sensitivity_resnet.plot_delta_frequency`

```python
plot_delta_frequency(df: pd.DataFrame, classes: list[TruckClass], save_path: Path) -> None
```

Delta p_j of the target model against the watermark scale.

###### `mthesis.run.resnet.run_watermark_sensitivity_resnet.prediction_rows`

```python
prediction_rows(model: nn.Module, transform: Transform, images: list[tuple[TruckClass, Path]], classes: list[TruckClass], scales: list[float], watermark: Image.Image, batch_size: int, device: torch.device) -> pd.DataFrame
```

One row per (image, scale): predicted class clean and watermarked.

###### `mthesis.run.resnet.run_watermark_sensitivity_resnet.subset_predictions`

```python
subset_predictions(model: nn.Module, transform: Transform, images: list[Image.Image], classes: list[TruckClass], device: torch.device) -> list[TruckClass]
```

Class of the highest logit among ``classes``, per image.

#### `mthesis.run.run_model_alignment`

Model-alignment evaluation of the fitted affine maps.

Scores every requested map of the MLP and ResNet runs on reconstruction error
and cosine similarity (test activations) and on the accuracy and agreement with
the target of the stitched model. Writes one CSV per metric and dataset into
``output_dir``. Finished runs stay in ``output_dir/parts`` until every CSV is
written, so resubmitting a job that hit its time limit resumes it.

Run from the repo root::

    python -m mthesis.run.run_model_alignment

##### `mthesis.run.run_model_alignment.ModelAlignmentParameters`

Bases: <code>[StitchingParameters](#mthesis.run.run_stitching.StitchingParameters)</code>

###### `mthesis.run.run_model_alignment.ModelAlignmentParameters.maps`

```python
maps: list[str] = ['ortho', 'ls', 'cond1', 'cond5', 'cond10', 'cond30', 'random', 'identity']
```

Affine maps to evaluate; every run must have all of them.

###### `mthesis.run.run_model_alignment.ModelAlignmentParameters.mlp_roots`

```python
mlp_roots: list[Path] = [Path('ckpts/mlp_idx2'), Path('ckpts/mlp_idx3')]
```

MLP checkpoint roots holding <pair>/<concept>/<variant>/run_<i> folders.

###### `mthesis.run.run_model_alignment.ModelAlignmentParameters.mlp_variants`

```python
mlp_variants: list[str] = ['vary_data_fix_models', 'vary_data_fix_models_idx3']
```

Run folders (<variant>) to include.

###### `mthesis.run.run_model_alignment.ModelAlignmentParameters.output_dir`

```python
output_dir: Path = Path('ckpts/evaluation')
```

Folder for the CSV tables, created if missing.

###### `mthesis.run.run_model_alignment.ModelAlignmentParameters.resnet_params`

```python
resnet_params: Path = Path('params/resnet/vary_data_fix_models.json')
```

Params JSON whose extra_maps block names the ResNet extra maps.

###### `mthesis.run.run_model_alignment.ModelAlignmentParameters.resnet_roots`

```python
resnet_roots: list[Path] = [Path('ckpts/resnet/cleanneg1')]
```

ResNet probe-pool folders holding <src>_<tgt>_<cut>_<cut>_<pool> folders.

##### `mthesis.run.run_model_alignment.alignment`

```python
alignment(src_h5: Path, src_layer: int, tgt_h5: Path, tgt_layer: int, map_paths: dict[str, Path], maps: list[str]) -> pd.DataFrame
```

Return the test-split RMSE and cosine similarity of every requested map.

##### `mthesis.run.run_model_alignment.evaluate_mlp_run`

```python
evaluate_mlp_run(run_dir: Path, maps: list[str]) -> pd.DataFrame
```

Return every metric of one MLP run.

##### `mthesis.run.run_model_alignment.evaluate_resnet_run`

```python
evaluate_resnet_run(run_dir: Path, params_path: Path, maps: list[str]) -> pd.DataFrame
```

Return every metric of one ResNet run.

##### `mthesis.run.run_model_alignment.join_run`

```python
join_run(stitching: pd.DataFrame, aligned: pd.DataFrame, maps: list[str], dataset: str) -> pd.DataFrame
```

Join one run's stitching and alignment rows on the map name.

##### `mthesis.run.run_model_alignment.main`

```python
main(args: ModelAlignmentParameters) -> None
```

Evaluate every run and write the CSV tables.

##### `mthesis.run.run_model_alignment.mlp_h5_paths`

```python
mlp_h5_paths(run_dir: Path, cfg: MlpRunConfig) -> tuple[Path, Path]
```

Return the source and target activation files of one MLP run.

##### `mthesis.run.run_model_alignment.save_part`

```python
save_part(run_dir: Path, parts: Path, evaluate: Callable[[Path], pd.DataFrame]) -> None
```

Evaluate one run unless an earlier job already finished it.

##### `mthesis.run.run_model_alignment.write_tables`

```python
write_tables(parts: Path, output_dir: Path) -> None
```

Write one CSV per metric and dataset from the per-run parts.

#### `mthesis.run.run_pipeline`

Testbed:
- MLP
- ResNet

Same pipeline for each Testbed:
1. generate activations
2. fit CAVs/ Transfer map
3. metrics: ROC, Steering,
4. explanations
5. plots

##### `mthesis.run.run_pipeline.PipelineParameters`

Bases: <code>[StageParameters](#mthesis.run.common.stage.StageParameters)</code>

###### `mthesis.run.run_pipeline.PipelineParameters.add_artifact`

```python
add_artifact: bool = False
```

MLP only.

###### `mthesis.run.run_pipeline.PipelineParameters.alpha_max`

```python
alpha_max: PositiveFloat | None = None
```

ResNet only: largest |alpha| of the target-model steering sweep (default: the stage's own).

###### `mthesis.run.run_pipeline.PipelineParameters.cache_key`

```python
cache_key() -> str
```

Hash of every parameter that shapes the outputs.

###### `mthesis.run.run_pipeline.PipelineParameters.clean_neg_frac`

```python
clean_neg_frac: UnitFloat | None = None
```

ResNet only, probe_pool coverage only: share of negatives drawn from the CLEAN image (default 1.0).

###### `mthesis.run.run_pipeline.PipelineParameters.concept`

```python
concept: str | None = None
```

Concept name (see mthesis.experiments.concepts; default per arch); MLP also accepts 'all'.

###### `mthesis.run.run_pipeline.PipelineParameters.cut_layer`

```python
cut_layer: CutLayer = 3
```

ResNet only: stage to cut source and graft onto target at. Baked into every activation/ckpts path,
so runs at different cut layers never overwrite each other.

###### `mthesis.run.run_pipeline.PipelineParameters.cv_classes`

```python
cv_classes: CvClasses = 'garbage_truck'
```

ResNet only: probe training and eval images from garbage truck alone or every truck class ('trucks').

###### `mthesis.run.run_pipeline.PipelineParameters.eval_clean_neg_frac`

```python
eval_clean_neg_frac: UnitFloat | None = None
```

ResNet only: clean-negative share for the eval activations (default: clean_neg_frac).

###### `mthesis.run.run_pipeline.PipelineParameters.eval_probe_pool`

```python
eval_probe_pool: ProbePool | None = None
```

ResNet only: pool for the held-out eval activations (default: probe_pool). Give every probe variant
the same eval pool so their ROC-AUCs stay comparable.

###### `mthesis.run.run_pipeline.PipelineParameters.explain_maps`

```python
explain_maps: list[str] | None = None
```

ResNet only: maps the explain stage explains (default: every fitted map).

###### `mthesis.run.run_pipeline.PipelineParameters.explain_refs`

```python
explain_refs: list[str] | None = None
```

ResNet only: reference heads (src, tgt, identity, rand) explained next to the transferred ones;
[] for none (default: all four).

###### `mthesis.run.run_pipeline.PipelineParameters.explain_rules`

```python
explain_rules: list[str] | None = None
```

ResNet only: transfer rules (fwd, geo) the explain stage explains (default: both).

###### `mthesis.run.run_pipeline.PipelineParameters.force_regen_a`

```python
force_regen_a: bool = False
```

ResNet only: re-extract the A activations even when this node already holds a complete file.

###### `mthesis.run.run_pipeline.PipelineParameters.model_variant`

```python
model_variant: str | None = None
```

params/<arch>/vision_model/<name>.yaml (default per arch); MLP also accepts src:tgt.

###### `mthesis.run.run_pipeline.PipelineParameters.normalize_a`

```python
normalize_a: bool = False
```

Fit A on L2-row-normalized activations. Only the map-fitting stage changes; later stages just read
the '..._normalized' ckpts subtree.

###### `mthesis.run.run_pipeline.PipelineParameters.only`

```python
only: str | None = None
```

Run only stages whose module name contains this substring.

###### `mthesis.run.run_pipeline.PipelineParameters.overwrite`

```python
overwrite: bool = False
```

Rerun even when a cached result for these parameters exists.

###### `mthesis.run.run_pipeline.PipelineParameters.params_path`

```python
params_path: Path | None = None
```

Config JSON (default per arch): seeds/layers for MLP, extra_maps hyperparameters for ResNet.

###### `mthesis.run.run_pipeline.PipelineParameters.probe_pool`

```python
probe_pool: ProbePool = 'coverage'
```

ResNet only: which concept the probe's two classes encode (see ResnetStageParameters).

###### `mthesis.run.run_pipeline.PipelineParameters.stage_values`

```python
stage_values() -> dict[str, Any]
```

Every value a stage may take from this run, under the stage's field names.

###### `mthesis.run.run_pipeline.PipelineParameters.stages`

```python
stages() -> list[type[Stage]]
```

Stage types to run, in order.

###### `mthesis.run.run_pipeline.PipelineParameters.steer_maps`

```python
steer_maps: list[str] | None = None
```

ResNet only: maps whose transferred vectors get the causal alpha sweep (default: every fitted map).
A long extra_maps list multiplies that sweep's cost; the detection tables cover every map anyway.

##### `mthesis.run.run_pipeline.build_stage`

```python
build_stage(stage_type: type[Stage], params: PipelineParameters, overwrite: bool) -> Stage
```

The stage configured from the subset of the pipeline's values it declares.

##### `mthesis.run.run_pipeline.main`

```python
main(params: PipelineParameters) -> None
```

Run every selected stage of the ``params.arch`` pipeline in order.

#### `mthesis.run.run_rank_garbage_truck_confusions`

Rank ImageNet classes by how often they get mistaken for a target class.

For the ImageNet validation set, runs the pretrained source
(``resnet18.a1_in1k``) and target (``resnet18.tv_in1k``) ResNets over every
image of every class and counts how often each predicts TARGET_IDX (default:
garbage truck, 569). Classes are ranked by that count, descending, and
written to two CSVs (one per model) under OUTPUT_DIR -- the classes a model
most often confuses for the target sit at the top.

run with: sbatch apptainer/resnet/run_rank_garbage_truck_confusions.slurm

##### `mthesis.run.run_rank_garbage_truck_confusions.RankConfusionsParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

###### `mthesis.run.run_rank_garbage_truck_confusions.RankConfusionsParameters.split_dir`

```python
split_dir: Path = DATA_ROOT
```

ImageNet split directory holding one folder per class wnid.

##### `mthesis.run.run_rank_garbage_truck_confusions.WnidFolderDataset`

```python
WnidFolderDataset(samples: list[tuple[Path, int]]) -> None
```

Bases: <code>[Dataset](#torch.utils.data.Dataset)[[tuple](#tuple)[[Image](#PIL.Image.Image), [int](#int)]]</code>

One row per image: PIL image (untransformed) + its true class index.

Left untransformed here since the source/target models each need their
own resize/crop transform -- decoding once and transforming per-model in
the prediction loop avoids reading every image off disk twice.

##### `mthesis.run.run_rank_garbage_truck_confusions.build_rank_table`

```python
build_rank_table(samples: list[tuple[Path, int]], counts: np.ndarray, idx_to_wnid: dict[int, str], info: ImageNetInfo) -> pd.DataFrame
```

Per-class confusion count/fraction, sorted most- to least-confused.

##### `mthesis.run.run_rank_garbage_truck_confusions.count_target_predictions`

```python
count_target_predictions(loader: DataLoader, models: dict[str, tuple[torch.nn.Module, Transform]], target_idx: int, device: torch.device) -> dict[str, np.ndarray]
```

{model_name: per-true-class count of images predicted as ``target_idx``}.

Each array has shape ``(NUM_CLASSES,)``, indexed by the image's TRUE
class. Both models are evaluated per batch so every image is decoded off
disk exactly once.

##### `mthesis.run.run_rank_garbage_truck_confusions.gather_samples`

```python
gather_samples(split_dir: Path, class_to_idx: dict[str, int], max_per_class: int | None) -> list[tuple[Path, int]]
```

Every (image_path, class_idx) under ``split_dir`` (one subdir per WNID).

##### `mthesis.run.run_rank_garbage_truck_confusions.wnid_to_idx`

```python
wnid_to_idx() -> dict[str, int]
```

WNID -> canonical ImageNet-1k class index (matches pretrained model logits).

#### `mthesis.run.run_stitching`

Stitching accuracy and agreement with the target for already fitted runs.

Recomputes only the stitching table of the MLP and ResNet metrics stages from
the models and affine maps on disk:

* MLP: every ``<root>/<pair>/<concept>/<variant>/run_<i>`` with ``<variant>``
  in ``mlp_variants``, on the MNIST test digits the models were trained on.
  Stitches with A_ortho, A_ls and the extra maps of ``run_<i>_config.json``
  and writes ``run_<i>_stitching.csv`` into the run folder.
* ResNet: every ``<root>/<src>_<tgt>_<cut>_<cut>_<pool>`` folder, on the
  class-stratified ImageNet val sample. Stitches with A_ls, A_ortho and the
  extra maps of ``resnet_params`` and writes ``stitching.csv`` into the folder.

Both are also collected into ``<output_dir>/stitching_{mlp,resnet}.csv``.

Run from the repo root::

    python -m mthesis.run.run_stitching
    python -m mthesis.run.run_stitching resnet_roots=[]

##### `mthesis.run.run_stitching.MlpRunConfig`

Bases: <code>[BaseModel](#pydantic.BaseModel)</code>

The fields of run_<i>_config.json stitching needs.

##### `mthesis.run.run_stitching.ResnetRunConfig`

Bases: <code>[BaseModel](#pydantic.BaseModel)</code>

The fields of extra_maps_config.json stitching needs.

##### `mthesis.run.run_stitching.StitchingParameters`

Bases: <code>[CliParameters](#mthesis.run.common.cli.CliParameters)</code>

###### `mthesis.run.run_stitching.StitchingParameters.mlp_roots`

```python
mlp_roots: list[Path] = [Path('ckpts/mlp_idx2'), Path('ckpts/mlp_idx3')]
```

MLP checkpoint roots holding <pair>/<concept>/<variant>/run_<i> folders.

###### `mthesis.run.run_stitching.StitchingParameters.mlp_variants`

```python
mlp_variants: list[str] = ['vary_data_fix_models', 'vary_data_fix_models_idx3']
```

Run folders (<variant>) to include.

###### `mthesis.run.run_stitching.StitchingParameters.output_dir`

```python
output_dir: Path = DEFAULT_OUTPUT_DIR
```

Folder for the collected stitching_{mlp,resnet}.csv tables.

###### `mthesis.run.run_stitching.StitchingParameters.resnet_params`

```python
resnet_params: Path = Path('params/resnet/vary_data_fix_models.json')
```

Params JSON whose extra_maps block names the ResNet extra maps.

###### `mthesis.run.run_stitching.StitchingParameters.resnet_roots`

```python
resnet_roots: list[Path] = [Path('ckpts/resnet/cleanneg1')]
```

ResNet probe-pool folders holding <src>_<tgt>_<cut>_<cut>_<pool> folders.

##### `mthesis.run.run_stitching.mlp_config`

```python
mlp_config(run_dir: Path) -> MlpRunConfig
```

Load the config of one MLP run.

##### `mthesis.run.run_stitching.mlp_map_paths`

```python
mlp_map_paths(run_dir: Path, cfg: MlpRunConfig) -> dict[str, Path]
```

Return {A_<name>: path} of the maps of one MLP run.

##### `mthesis.run.run_stitching.mnist_test_loader`

```python
mnist_test_loader(experiment: Experiment) -> DataLoader
```

MNIST test images of the digits the models were trained on, as in get_mnist_loaders.

##### `mthesis.run.run_stitching.resnet_config`

```python
resnet_config(run_dir: Path, params_path: Path) -> ResnetRunConfig
```

Load the config of one ResNet run, which must have equal cut layers.

##### `mthesis.run.run_stitching.resnet_map_paths`

```python
resnet_map_paths(run_dir: Path, params_path: Path) -> dict[str, Path]
```

Return {name: path} of the maps of one ResNet run.

##### `mthesis.run.run_stitching.resnet_run_dirs`

```python
resnet_run_dirs(roots: list[Path]) -> list[Path]
```

Every ResNet run folder under the given pool folders.

### `mthesis.transfer`

#### `mthesis.transfer.concept_vectors`

##### `mthesis.transfer.concept_vectors.build_concept_vectors`

```python
build_concept_vectors(src_clf_path: Path, tgt_clf_path: Path, A_ortho_path: Path, A_ls_path: Path, device: torch.device, src_vmean_path: Path | None = None, tgt_vmean_path: Path | None = None, extra_map_paths: dict[str, Path] | None = None) -> dict[str, ConceptVector]
```

Concept vectors:
- v_S
- v_T
- vmean_S
- v_fwd_{name}
- v_geo_{name}
- vmean_fwd_{name}
- vmean_geo_{name}

##### `mthesis.transfer.concept_vectors.random_probe_like`

```python
random_probe_like(v: Float[np.ndarray, '1 d'], b: Float[np.ndarray, ' 1'], seed: int) -> tuple[Float[np.ndarray, '1 d'], Float[np.ndarray, ' 1']]
```

Norm-matched random direction with the same bias -- a negative control.

Draws an isotropic gaussian direction of ``v``'s shape and rescales it to
``||v||``. Stitched onto a model it provides the noise floor for the
per-head explanation metrics (heatmap similarity, faithfulness, ...): a
transferred vector is only meaningfully similar to the source vector if it
beats this baseline.

##### `mthesis.transfer.concept_vectors.random_transfer`

```python
random_transfer(A_random_path: Path, src_vmean_path: Path, device: torch.device) -> ConceptVector
```

``vmean_S`` forward-pushed through a random map, same as ``vmean_fwd_random``.

#### `mthesis.transfer.forward_transfer`

##### `mthesis.transfer.forward_transfer.forward_transfer`

```python
forward_transfer(v: Float[np.ndarray, '1 d_src'], b: Float[np.ndarray, ' 1'], A: Float[np.ndarray, 'd_tgt d_src']) -> tuple[Float[np.ndarray, '1 d_tgt'], Float[np.ndarray, ' 1']]
```

Forward-push concept vector ``v`` through affine map ``A``.

**Parameters:**

- **v** (<code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), '1 d_src']</code>) – source concept weight, shape ``(1, d_src)``.
- **b** (<code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), ' 1']</code>) – source decision bias, shape ``(1,)``. Returned unchanged.
- **A** (<code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), 'd_tgt d_src']</code>) – affine map, shape ``(d_tgt, d_src)`` (``x @ A.T + b_A`` convention).

**Returns:**

- <code>[tuple](#tuple)[[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), '1 d_tgt'], [Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), ' 1']]</code> – ``(v_fwd, b)`` with ``v_fwd`` of shape ``(1, d_tgt)``.

#### `mthesis.transfer.geometric_transfer`

##### `mthesis.transfer.geometric_transfer.geometric_transfer`

```python
geometric_transfer(v: Float[np.ndarray, '1 d_src'], b: Float[np.ndarray, ' 1'], A_inv: Float[np.ndarray, 'd_src d_tgt'], b_A: Float[np.ndarray, '*one d_tgt']) -> tuple[Float[np.ndarray, '1 d_tgt'], Float[np.ndarray, ' 1']]
```

Geometry-push concept vector ``v`` through the inverse map ``A_inv``.

**Parameters:**

- **v** (<code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), '1 d_src']</code>) – source concept weight, shape ``(1, d_src)``.
- **b** (<code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), ' 1']</code>) – source decision bias, shape ``(1,)``.
- **A_inv** (<code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), 'd_src d_tgt']</code>) – inverse affine map from :func:`invert_affine_map`,
shape ``(d_src, d_tgt)``.
- **b_A** (<code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), '*one d_tgt']</code>) – translation of the forward affine map, shape ``(d_tgt,)`` or
``(1, d_tgt)``.

**Returns:**

- <code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), '1 d_tgt']</code> – ``(v_geo, b_geo)`` with ``v_geo`` of shape ``(1, d_tgt)`` and the bias
- <code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), ' 1']</code> – adjusted to cancel the map's translation.

##### `mthesis.transfer.geometric_transfer.invert_affine_map`

```python
invert_affine_map(A: Float[np.ndarray, 'd_tgt d_src'], ortho: bool = False, rcond: float | None = None) -> Float[np.ndarray, 'd_src d_tgt']
```

Return the inverse of affine map ``A`` used for the geometric push.

**Parameters:**

- **A** (<code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), 'd_tgt d_src']</code>) – affine map, shape ``(d_tgt, d_src)``.
- **ortho** (<code>[bool](#bool)</code>) – if ``True``, ``A`` is orthogonal and the exact inverse is its
transpose ``A.T`` -- cheaper and numerically exact, matching how the
orthogonal Procrustes map is inverted throughout the pipeline. If
``False``, use ``np.linalg.inv`` with a ``pinv`` fallback when ``A``
is singular.
- **rcond** (<code>[float](#float) | None</code>) – if set, the pseudo-inverse dropping singular values below
``rcond`` times the largest, which the exact inverse would amplify
noise along.

**Returns:**

- <code>[Float](#jaxtyping.Float)[[ndarray](#numpy.ndarray), 'd_src d_tgt']</code> – ``A_inv`` of shape ``(d_src, d_tgt)``.

### `mthesis.utils`

#### `mthesis.utils.evaluate`

##### `mthesis.utils.evaluate.evaluate_classifier`

```python
evaluate_classifier(classifier: LogisticRegression, X: np.ndarray, y: np.ndarray) -> float
```

Predicts classes and returns accuracy score.

#### `mthesis.utils.loaders`

##### `mthesis.utils.loaders.concept_vectors_to_tensors`

```python
concept_vectors_to_tensors(concept_vectors: dict, device: torch.device) -> dict[str, tuple[torch.Tensor, torch.Tensor]]
```

Convert a ``{name: (v, b)}`` concept-vector dict to float32 device tensors.

##### `mthesis.utils.loaders.gather_xy`

```python
gather_xy(loader: DataLoader, device: torch.device | None = None) -> tuple[Shaped[torch.Tensor, 'n ...'], Shaped[torch.Tensor, 'n ...']]
```

Concatenate a loader's (X, Y) batches into two tensors.

Replaces the ``torch.cat([b[0] for b in loader])`` / ``map(torch.cat, zip(*...))``
idiom repeated across the affine-mapping trainers and metric tables. When
``device`` is given both tensors are moved there.

##### `mthesis.utils.loaders.load_affine_mapping`

```python
load_affine_mapping(filename: Path, device: torch.device) -> tuple[Float[torch.Tensor, 'd_out d_in'], Float[torch.Tensor, ' d_out'], Float[torch.Tensor, ' d_in'], Float[torch.Tensor, ' d_out']]
```

Load ``(A, b, mu_x, mu_y)`` from a numpy compressed file as torch tensors.

##### `mthesis.utils.loaders.load_classifier`

```python
load_classifier(classifier_path: Path) -> LogisticRegression
```

@param classifier_path: path to the classifier
@return: classifier
w = classifier.coef_[0]
b = classifier.intercept_[0]

##### `mthesis.utils.loaders.load_resnet`

```python
load_resnet(name: str, device: torch.device) -> tuple[nn.Module, Transform]
```

Deprecated alias for :func:`mthesis.models.vision_models.resnet.load_resnet`.

Kept only so an external caller does not break. Do not use it in new code
and do not reinstate a local copy: this one used to resolve the transform
from the checkpoint's own ``input_size``, which silently runs a 160px
checkpoint (a3_in1k) against a 224px one and leaves their token grids
unpairable. The canonical loader pins a shared resolution.

##### `mthesis.utils.loaders.normalize_rows`

```python
normalize_rows(X: Float[torch.Tensor, 'n d']) -> Float[torch.Tensor, 'n d']
```

L2-normalize each row (sample) of X to unit norm.

#### `mthesis.utils.params_io`

Read/write experiment configuration.

A single experiment configuration is one JSON file under ``params/`` (e.g.
``params/mlp/vary_data_fix_models.json``). It lists the per-run seeds; the
number of runs is the length of those seed lists, which must all match.
``load_params_from_json`` turns that file into a :class:`Params`, and
``save_run_config`` dumps the resolved per-run values next to the checkpoints
as an audit trail.

##### `mthesis.utils.params_io.load_params_from_json`

```python
load_params_from_json(json_path: str | Path, device: torch.device, experiment: Experiment) -> Params
```

Load a ``params/*.json`` config into a :class:`Params`.

``device`` and ``experiment`` are supplied by the caller rather than read
from the file, so the same config can be run on different hardware and for
different binary concepts (e.g. zero-vs-one) without editing the JSON.

##### `mthesis.utils.params_io.save_run_config`

```python
save_run_config(params: Params, run_idx: int, folder_dir: Path, filename: str = 'run_config.json') -> None
```

Dump the resolved per-run seeds/config as JSON for later auditing.

#### `mthesis.utils.paths`

##### `mthesis.utils.paths.extra_map_paths`

```python
extra_map_paths(paths: dict[str, Path]) -> dict[str, Path]
```

{name: path} of the extra maps beyond ortho/ls (specfloor, cond bands, ...).

##### `mthesis.utils.paths.get_files_dir`

```python
get_files_dir(params: Params, arch: str, ckpts_root: Path) -> Path
```

Directory holding all runs of one experiment configuration.

##### `mthesis.utils.paths.get_run_paths`

```python
get_run_paths(params: Params, arch: str, run_idx: int, ckpts_root: Path = Path('ckpts')) -> dict[str, Path]
```

Canonical filenames for every artifact of one run.

Keys: ``src_model``, ``tgt_model``, ``src_h5``, ``tgt_h5``, ``src_clf``,
``tgt_clf``, ``src_vmean``, ``tgt_vmean``, ``A_ortho``, ``A_ls``, one ``A_<name>`` per configured extra
map (``params.extra_maps``, e.g. ``A_specfloor`` / ``A_cond1_10``),
plus a ``stitched_model_<map>`` per affine map.

##### `mthesis.utils.paths.mlp_arch_key`

```python
mlp_arch_key(src_arch: str, tgt_arch: str, normalized: bool = False) -> str
```

Path segment identifying an MLP src/tgt architecture pair.

The default architecture (both src and tgt = DEFAULT_MLP_ARCH) keeps the
bare "mlp" key so pre-existing ckpts/mlp/... runs stay valid at their
current paths; any other pairing gets its own "mlp/<src>_<tgt>" subtree.

``normalized`` (normalize_a) gets its own "..._normalized" subtree --
a full parallel run (retrained models/activations included, cheap for
MNIST-scale MLPs) so nothing from a normalized run can collide with or
silently overwrite its raw-scale counterpart.

#### `mthesis.utils.progress`

Progress bars for long loops.

##### `mthesis.utils.progress.track`

```python
track(sequence: Iterable[T], description: str) -> Iterable[T]
```

A rich bar that vanishes when done; off when stdout is not a terminal, so slurm logs stay clean.

#### `mthesis.utils.save`

##### `mthesis.utils.save.save_affine_mapping`

```python
save_affine_mapping(A: torch.Tensor, b: torch.Tensor, filename: Path, mu_x: torch.Tensor | None = None, mu_y: torch.Tensor | None = None) -> None
```

Saves A and b as a numpy compressed file.

##### `mthesis.utils.save.save_classifier`

```python
save_classifier(classifier: object, output_dir: Path, filename: str) -> None
```

Saves the classifier using joblib.

##### `mthesis.utils.save.save_table`

```python
save_table(df: pd.DataFrame, save_path: Path, msg: str = 'table') -> Path
```

Write a metrics DataFrame to CSV, creating parent dirs. Returns the path.

Replaces the ``save_path.parent.mkdir(...) -> to_csv -> print`` epilogue
repeated across the probe-comparison tables.

#### `mthesis.utils.tables`

DataFrames as boxed text tables for the log.

##### `mthesis.utils.tables.table_text`

```python
table_text(df: pd.DataFrame, title: str) -> str
```

``title:`` followed by ``df`` as a boxed table: numbers right-aligned to 4 decimals, the rest left.

### `mthesis.vis`

#### `mthesis.vis.confusion`

##### `mthesis.vis.confusion.plot_delta_prediction_frequency`

###### `mthesis.vis.confusion.plot_delta_prediction_frequency.compute_delta_frequencies`

```python
compute_delta_frequencies(sweep_dir: str, vision_model: str) -> tuple[list[str], str, dict[str, str], dict[str, dict[str, list[float]]]]
```

Returns (class_names, arch_label, model_labels, delta_by_model[model_key][class_name] -> list over scales).

###### `mthesis.vis.confusion.plot_delta_prediction_frequency.format_architecture`

```python
format_architecture(architecture: str) -> str
```

Timm architecture like 'resnet18' -> readable label like 'ResNet-18'.

###### `mthesis.vis.confusion.plot_delta_prediction_frequency.format_model_name`

```python
format_model_name(model_name: str) -> str
```

Timm name like 'resnet18.a1_in1k' -> readable label like 'ResNet-18 A1'.

##### `mthesis.vis.confusion.plot_prediction_frequency`

Plot per-class prediction frequency vs. watermark scale, for source and target models.

Reads per_image_predictions_scale*.csv written by
mthesis/run/resnet/run_evaluate_watermark_class_confusion.py (via test/confusion_resnet_matrix.py)
and plots, for each class, the fraction of images predicted as that class as the
watermark scale increases. The clean-data frequency (scale-independent) is drawn
as a dashed reference line for comparison.

run: python -m mthesis.vis.confusion.plot_prediction_frequency

###### `mthesis.vis.confusion.plot_prediction_frequency.format_model_name`

```python
format_model_name(model_name: str) -> str
```

Timm name like 'resnet18.a1_in1k' -> readable label like 'ResNet-18 A1'.

##### `mthesis.vis.confusion.plot_watermark_all_classes`

Does the watermark shift ResNet predictions towards garbage truck more than towards any other of the 1000 classes?

Rows are vision models, columns source and target. Every panel draws delta p_j(s)
of all 1000 classes against the watermark scale in grey, garbage truck in red,
labels the classes that gain the most at the largest scale, and gives garbage
truck's rank among all classes per scale in the title.

    RESNET_PREPROCESSING=tv uv run python -m mthesis.vis.confusion.plot_watermark_all_classes

Reads class_shift.csv from mthesis/run/resnet/run_watermark_all_classes.py.

###### `mthesis.vis.confusion.plot_watermark_all_classes.garbage_ranks`

```python
garbage_ranks(deltas: pd.DataFrame) -> pd.Series
```

Per scale (column): rank of garbage truck among all classes by delta, 1 = largest gain.

###### `mthesis.vis.confusion.plot_watermark_all_classes.plot_panel`

```python
plot_panel(ax: Axes, shift: pd.DataFrame, metric: Metric, top: int, gap: float) -> pd.Series
```

Every class's delta against the scale; returns garbage truck's rank per scale.

###### `mthesis.vis.confusion.plot_watermark_all_classes.plot_watermark_all_classes`

```python
plot_watermark_all_classes(vision_models: list[str], metric: Metric, top: int, base_dir: Path) -> Path
```

One row per vision model, one column per source/target model.

###### `mthesis.vis.confusion.plot_watermark_all_classes.spread`

```python
spread(values: list[float], gap: float) -> list[float]
```

Push sorted label positions at least ``gap`` apart, keeping their order.

#### `mthesis.vis.explanation_plots`

Figures for the explanation outputs of one experiment configuration.

Reads the files written by the explanation scripts under one config directory
(``files_dir``, e.g. ``ckpts/mlp/zero_vs_one/vary_data_fix_models``):

    explanations/heatmap_cosine_sims_all_runs.csv  -> heatmap_similarity.png
    run_*/explanations/faithfulness_curves.npz     -> faithfulness_curves.png
      (+ faithfulness.csv for sample labels)          faithfulness_auc.png
    explanations/watermark_focus_all_runs.csv      -> watermark_focus.png

Figures land in ``<files_dir>/explanations/``. Every plot function skips itself
when its inputs are missing, so the same CLI serves both architectures:

    python -m mthesis.vis.explanation_plots --files-dir ckpts/mlp/zero_vs_one/vary_data_fix_models

Faithfulness is recomputed from the RAW curves in faithfulness_curves.npz, not
read from faithfulness.csv: the normalized AUC divides by the endpoint logit
gap, so images where the probe sits near its decision boundary (gap ~ 0 while
the curve still swings) produce arbitrarily large values. Curves whose gap is
below ``MIN_GAP_FRACTION`` of their total excursion are therefore dropped, and
the AUC panel shows median/IQR boxes. The per-image CSVs stay untouched; this
filter exists only here, at presentation time.

##### `mthesis.vis.explanation_plots.plot_all_explanations`

```python
plot_all_explanations(files_dir: Path) -> None
```

Render every explanation figure whose inputs exist under files_dir.

##### `mthesis.vis.explanation_plots.plot_faithfulness_auc`

```python
plot_faithfulness_auc(files_dir: Path, save_path: Path | None = None) -> Figure | None
```

Median/IQR boxes of the normalized deletion/insertion AUC per head.

Same validity filter as the curve figure; whisker fliers hidden (the
filtered per-image values remain available in faithfulness_all_runs.csv).
Low deletion AUC and high insertion AUC = faithful.

##### `mthesis.vis.explanation_plots.plot_faithfulness_curves`

```python
plot_faithfulness_curves(files_dir: Path, save_path: Path | None = None) -> Figure | None
```

Mean normalized deletion/insertion curve per head.

1 = full-image logit, 0 = baseline logit. Faithful heatmaps drop fast
under deletion and rise fast under insertion. Curves failing the endpoint
gap filter are excluded (count reported on the figure).

##### `mthesis.vis.explanation_plots.plot_heatmap_similarity`

```python
plot_heatmap_similarity(files_dir: Path, save_path: Path | None = None) -> Figure | None
```

Dot plot of src-vs-other heatmap similarity per head.

Small dots: one per run (mean over that run's images). Large marker:
grand mean +- std across all images. Rows facet by variant when present
(ResNet clean/wm); columns are the metrics found in the CSV.

##### `mthesis.vis.explanation_plots.plot_watermark_focus`

```python
plot_watermark_focus(files_dir: Path, save_path: Path | None = None) -> Figure | None
```

Share of |attribution| inside the watermark box, per head and variant.

The ``rand`` row is the chance level (its heatmap has no reason to prefer
the box beyond its area fraction).

#### `mthesis.vis.lookup_utils`

Shared "find a (vec1, vec2) row" helpers for the vis/ plotting modules.

Every metric table (cosine-sim, dot-prod, ...) is keyed by an unordered pair
of vector names in columns "vec1"/"vec2", so a lookup has to try both column
orders. This one primitive backs the handful of call sites that used to
reimplement it with slightly different fallback conventions.

##### `mthesis.vis.lookup_utils.find_row`

```python
find_row(df: pd.DataFrame, anchor: str, other: str) -> pd.Series | None
```

Row for the (anchor, other) pair, trying both column orders.

Returns the matching pandas Series, or None if neither order is present.

##### `mthesis.vis.lookup_utils.lookup_mean_std`

```python
lookup_mean_std(df: pd.DataFrame | None, anchor: str, other: str, mean_col: str = 'mean', std_col: str = 'std', default_mean: float = 0.0) -> tuple[float, float]
```

(mean, std) for the (anchor, other) pair in an aggregated table.

`df` may be None (table missing on disk). std is NaN when only one run
was aggregated (pandas ddof=1); that's treated as 0 so error bars and
ylim padding stay finite. Returns `(default_mean, 0.0)` if the table is
missing or the pair isn't present.

##### `mthesis.vis.lookup_utils.lookup_value`

```python
lookup_value(df: pd.DataFrame, anchor: str, other: str, value_col: str, default: float = 0.0) -> float
```

Single value for the (anchor, other) pair, or `default` if absent.

#### `mthesis.vis.overview_plots`

##### `mthesis.vis.overview_plots.mlp_overview_plot`

MLP metric-overview figure (multi-run mean +/- std).

Ported from the thesis `src/vis/plot_merics_overview.py`. This is the aggregated
counterpart of the per-run plots in `mthesis/vis/single_plots/`: it reads the
`aggregated_*.csv` tables (columns include `mean` / `std`) and the per-run
steering `.npz` files, and lays every metric out as a 6-row x 2-col grid
(non-orthogonal `ls` | orthogonal `ortho` map).

This module also owns the shared row builders, colours and linestyles reused by
`resnet_overview_plot.py`.

NOTE: the `aggregated_*.csv` / `*.npz` inputs come from a per-run aggregation
step (thesis `evaluate_runs`) that is not yet ported into mthesis; until it is,
call these functions on directories that already contain those files.

###### `mthesis.vis.overview_plots.mlp_overview_plot.concept_color`

```python
concept_color(key: str) -> str | None
```

Colour for a concept-vector key, ignoring the map suffix (_ls, _ortho,
any extra-map name).

###### `mthesis.vis.overview_plots.mlp_overview_plot.concept_linestyle`

```python
concept_linestyle(key: str) -> LineStyle
```

Linestyle for a concept-vector key, ignoring the map suffix.

###### `mthesis.vis.overview_plots.mlp_overview_plot.plot_metric_overview`

```python
plot_metric_overview(split: Split, files_dir: Path, figsize: tuple[float, float] | None = None, save_path_bool: bool = False, col_titles: tuple[str, ...] = ('Non-ortho. A', 'Ortho. A'), suffixes: tuple[str, ...] = ('ls', 'ortho')) -> Figure
```

Generate a metric-overview figure for one data split.

One metric column per map suffix; `col_titles` must line up with
`suffixes`. Saved as `metric_overview1_{split}.png` for the default
(ls, ortho) suffixes; any other combination is joined into the filename
(e.g. `metric_overview1_identity_ortho_{split}.png`) so the variants
don't overwrite each other.

##### `mthesis.vis.overview_plots.resnet_overview_plot`

Overview figure for the ResNet concept-transfer experiment.

Ported from the thesis `src/vis/plot_metrics_overview_resnet.py`. It reuses the
row builders in `mlp_overview_plot` (`_acc_models_row`, `_roc_auc_row`,
`_steering_row`) unchanged -- they only read the aggregated CSV / npz files,
which the ResNet pipeline writes in the same format -- and adds three
ResNet-specific panels:

  * a cosine-similarity *table* (each transferred vector vs v_T and vmean_T),
  * a garbage-truck accuracy + rank *table* (per model),
  * the two tow-truck steering metrics (accuracy and garbage-truck rank vs alpha).

The "Model Accuracy" bars (section 3) plot full 1000-way ImageNet top-1
accuracy, not garbage-truck recognition -- that narrower clean/watermark
breakdown is its own table.

The figure is organised into the four sections of the experiment:

  1. NO DATA           -- A diagnostics table, cosine-sim table.
  2. ACTIVATION DATA   -- ROC-AUC (garbage-truck val acts), classifier steering
                          (tow-truck val acts).
  3. IMAGENET, garbage -- model accuracy bars (1000-way ImageNet test),
                          garbage accuracy + garbage-rank table.
  4. IMAGENET, tow     -- model steering (frac garbage truck), tow accuracy and
                          garbage-truck rank vs alpha.

Run with:  python -m mthesis.vis.overview_plots.resnet_overview_plot

NOTE: the aggregated CSV / npz inputs come from a per-run aggregation step
(thesis `evaluate_runs`) not yet ported into mthesis; the functions read those
files when present and skip / raise otherwise.

###### `mthesis.vis.overview_plots.resnet_overview_plot.plot_a_diagnostics`

```python
plot_a_diagnostics(files_dir: Path, save_path_bool: bool = True) -> Figure | None
```

Standalone A-diagnostics table figure (split-independent).

###### `mthesis.vis.overview_plots.resnet_overview_plot.plot_clf_steer_watermark`

```python
plot_clf_steer_watermark(files_dir: Path, save_path_bool: bool = True, col_titles: tuple[str, ...] = ('Non-ortho. A', 'Ortho. A'), title_suffix: str = '', suffixes: tuple[str, ...] = ('ls', 'ortho')) -> Figure | None
```

Standalone classifier-steering figure on the WATERMARKED tow-truck val
activations (one panel per A-map). The clean-image counterpart is the
"Classifier Steering" row of the overview; this reads clf_steering_wm.npz,
written by evaluate_runs from the watermark-stamped sweep.

###### `mthesis.vis.overview_plots.resnet_overview_plot.plot_cosim_table`

```python
plot_cosim_table(files_dir: Path, save_path_bool: bool = True) -> Figure | None
```

Standalone cosine-sim table figure (split-independent).

###### `mthesis.vis.overview_plots.resnet_overview_plot.plot_metric_overview`

```python
plot_metric_overview(split: Split, files_dir: Path, save_path_bool: bool = True, col_titles: tuple[str, ...] = ('Non-ortho. A', 'Ortho. A'), title_suffix: str = '', suffixes: tuple[str, ...] = ('ls', 'ortho')) -> Figure | None
```

Build the 4-section ResNet overview for one split (one cut layer).

One metric column per map suffix. `col_titles` relabels them (e.g.
("Random A", "Identity A") for the baseline figure, or a third
"Spectral-floor A" column for the fitted experiment); `suffixes` must line
up with `col_titles`. `title_suffix` is appended to the figure title.

Saved as `resnet_metric_overview_{split}.png` for the default (ls, ortho)
suffixes; any other suffix combination is joined into the filename (e.g.
`resnet_metric_overview_specfloor_ortho_{split}.png`) so the variants
don't overwrite each other.

###### `mthesis.vis.overview_plots.resnet_overview_plot.plot_tow_truck_acc`

```python
plot_tow_truck_acc(files_dir: Path, save_path_bool: bool = True, col_titles: tuple[str, ...] = ('Non-ortho. A', 'Ortho. A'), title_suffix: str = '', suffixes: tuple[str, ...] = ('ls', 'ortho')) -> Figure | None
```

Standalone tow-truck-accuracy figure: one panel per A-map, each showing
the fraction of tow-truck val images still predicted as tow truck vs alpha.
Split out of the overview's last row so it reads on its own.

#### `mthesis.vis.single_plots`

##### `mthesis.vis.single_plots.acc_plot`

Single-metric plot: model accuracy (source / stitched / target).

Reads the table written by `mthesis/metrics/probe_comparison/acc_table.py`
(columns model, split, acc) and draws one bar per model for a chosen split.
Ported from the `_acc_models_row` helper of the thesis metric overview; the
multi-run mean/std version belongs in `mthesis/vis/overview_plots/`.

###### `mthesis.vis.single_plots.acc_plot.plot_model_accuracy`

```python
plot_model_accuracy(acc_df: pd.DataFrame | str | Path, split: Split = 'test', save_path: Path | None = None, value_col: str = 'acc') -> Figure
```

Bar plot of accuracy per model for one split.

**Parameters:**

- **acc_df** (<code>[DataFrame](#pandas.DataFrame) | [str](#str) | [Path](#pathlib.Path)</code>) – DataFrame or path to the accuracy table.
- **split** (<code>[Split](#mthesis.config.Split)</code>) – which split to plot (table labels match case-insensitively).
- **save_path** (<code>[Path](#pathlib.Path) | None</code>) – if given, the figure is written here (dirs created).
- **value_col** (<code>[str](#str)</code>) – column holding the value; falls back to "mean" if absent.

##### `mthesis.vis.single_plots.cosine_sim_plot`

Single-metric plot: cosine similarity of transferred concept vectors against
the target probe vectors (v_T, vmean_T).

Reads the table written by `mthesis/metrics/probe_comparison/cosine_sim_table.py`
(columns vec1, vec2, cosine_sim) and draws two panels -- non-orthogonal (ls)
and orthogonal (ortho) maps. Ported from the `_cosim_row` helper of the thesis
metric overview; the multi-run mean/std version belongs in
`mthesis/vis/overview_plots/`.

Shares its bar-plot core (`_plot_vector_alignment`) with
`mthesis/vis/single_plots/dot_prod_plot.py` -- both read a vec1/vec2-keyed table
and draw the same v_T/vmean_T grouped-bar layout.

###### `mthesis.vis.single_plots.cosine_sim_plot.plot_cosine_sim`

```python
plot_cosine_sim(cosim_df: pd.DataFrame | str | Path, save_path: Path | None = None, value_col: str = 'cosine_sim') -> Figure
```

Bar plot of cosine similarity vs v_T / vmean_T, one panel per map.

**Parameters:**

- **cosim_df** (<code>[DataFrame](#pandas.DataFrame) | [str](#str) | [Path](#pathlib.Path)</code>) – DataFrame or path to the cosine-sim table.
- **save_path** (<code>[Path](#pathlib.Path) | None</code>) – if given, the figure is written here (dirs created).
- **value_col** (<code>[str](#str)</code>) – column holding the value; falls back to "mean" if absent
(so an aggregated table still renders).

##### `mthesis.vis.single_plots.dot_prod_plot`

Single-metric plot: dot product of transferred concept vectors with the
target probe vectors (v_T, vmean_T).

Reads the table written by `mthesis/metrics/probe_comparison/dot_prod_table.py`
(columns vec1, vec2, dot_prod) and draws two panels -- non-orthogonal (ls) and
orthogonal (ortho) maps. Ported from the `_dotprod_row` helper of the thesis
metric overview; the multi-run mean/std version belongs in
`mthesis/vis/overview_plots/`.

Thin wrapper around `_plot_vector_alignment` in
`mthesis/vis/single_plots/cosine_sim_plot.py`, which holds the shared bar-plot
core; dot product only adds y-limit padding since (unlike cosine sim) it's
unbounded.

###### `mthesis.vis.single_plots.dot_prod_plot.plot_dot_prod`

```python
plot_dot_prod(dot_df: pd.DataFrame | str | Path, save_path: Path | None = None, value_col: str = 'dot_prod') -> Figure
```

Bar plot of dot product vs v_T / vmean_T, one panel per map.

**Parameters:**

- **dot_df** (<code>[DataFrame](#pandas.DataFrame) | [str](#str) | [Path](#pathlib.Path)</code>) – DataFrame or path to the dot-product table.
- **save_path** (<code>[Path](#pathlib.Path) | None</code>) – if given, the figure is written here (dirs created).
- **value_col** (<code>[str](#str)</code>) – column holding the value; falls back to "mean" if absent.

##### `mthesis.vis.single_plots.model_steering_plot`

Single-metric plot: full-model steering sweep.

Consumes the sweep dict returned by
`mthesis/metrics/steering/model_steering.compute_model_steering`
(keys: "alphas", "baseline", "curves") and draws two panels -- non-orthogonal
(ls) and orthogonal (ortho) maps. Colours/linestyles follow the thesis metric
overview so a vector keeps the same look across figures.

Shares its plotting core (`plot_steering_curve`) with
`mthesis/vis/single_plots/probe_steering_plot.py` -- the two sweeps have the same
"fraction positive vs alpha" shape, differing only in title and data source.

###### `mthesis.vis.single_plots.model_steering_plot.concept_color`

```python
concept_color(key: str) -> str | None
```

Colour for a concept-vector key, ignoring any _ls/_ortho/_specfloor suffix.

###### `mthesis.vis.single_plots.model_steering_plot.plot_model_steering`

```python
plot_model_steering(result: dict, save_path: Path | None = None, title: str = 'Model Steering') -> Figure
```

Plot the fraction of positive model predictions vs steering alpha.

###### `mthesis.vis.single_plots.model_steering_plot.plot_steering_curve`

```python
plot_steering_curve(result: dict, save_path: Path | None = None, title: str = 'Steering') -> Figure
```

Plot the fraction of positive predictions vs steering magnitude alpha.

Shared core for `plot_model_steering` and (via `probe_steering_plot.py`)
`plot_probe_steering` -- both sweeps have this same shape.

**Parameters:**

- **result** (<code>[dict](#dict)</code>) – output of `compute_model_steering`/`compute_probe_steering`
with "alphas", "baseline", "curves" ({vec_name: [fraction
positive per alpha]}).
- **save_path** (<code>[Path](#pathlib.Path) | None</code>) – if given, the figure is written here (dirs created).
- **title** (<code>[str](#str)</code>) – figure/panel title prefix.

##### `mthesis.vis.single_plots.probe_steering_plot`

Single-metric plot: probe (linear-classifier) steering sweep.

Consumes the sweep dict returned by
`mthesis/metrics/steering/probe_steering.compute_probe_steering`
(keys: "alphas", "baseline", "curves") and draws two panels -- non-orthogonal
(ls) and orthogonal (ortho) maps. Colours/linestyles follow the thesis metric
overview so a vector keeps the same look across figures.

Thin wrapper around `plot_steering_curve` in
`mthesis/vis/single_plots/model_steering_plot.py`, which holds the shared
plotting core.

###### `mthesis.vis.single_plots.probe_steering_plot.plot_probe_steering`

```python
plot_probe_steering(result: dict, save_path: Path | None = None, title: str = 'Probe Steering') -> Figure
```

Plot the fraction of positive probe predictions vs steering magnitude alpha.

**Parameters:**

- **result** (<code>[dict](#dict)</code>) – output of `compute_probe_steering` with "alphas", "baseline",
"curves" ({vec_name: [fraction positive per alpha]}).
- **save_path** (<code>[Path](#pathlib.Path) | None</code>) – if given, the figure is written here (dirs created).
- **title** (<code>[str](#str)</code>) – figure/panel title prefix.

##### `mthesis.vis.single_plots.roc_auc_plot`

Single-metric plot: ROC-AUC of each probe on target vs transferred data.

Reads the table written by `mthesis/metrics/probe_comparison/roc_auc_table.py`
(columns split, classifier, data, roc_auc) and draws, for one split, two panels
-- non-orthogonal (ls) and orthogonal (ortho) maps. Ported from the
`_roc_auc_row` helper of the thesis metric overview; the multi-run mean/std
version belongs in `mthesis/vis/overview_plots/`.

###### `mthesis.vis.single_plots.roc_auc_plot.plot_roc_auc`

```python
plot_roc_auc(roc_df: pd.DataFrame | str | Path, split: Split = 'test', save_path: Path | None = None, value_col: str = 'roc_auc') -> Figure
```

ROC-AUC bar plot for one split, one panel per map (ls / ortho).

**Parameters:**

- **roc_df** (<code>[DataFrame](#pandas.DataFrame) | [str](#str) | [Path](#pathlib.Path)</code>) – DataFrame or path to the ROC-AUC table.
- **split** (<code>[Split](#mthesis.config.Split)</code>) – which split to plot ("train" / "val" / "test").
- **save_path** (<code>[Path](#pathlib.Path) | None</code>) – if given, the figure is written here (dirs created).
- **value_col** (<code>[str](#str)</code>) – column holding the value; falls back to "mean" if absent.

### `mthesis.watermark_influence`

#### `mthesis.watermark_influence.confusion_matrix`

Compare pretrained ResNeT models ImageNet predictions with/without a watermark and save confusion matrices + summary metrics.

##### `mthesis.watermark_influence.confusion_matrix.SelectedImageDataset`

```python
SelectedImageDataset(samples: list[Sample]) -> None
```

Bases: <code>[Dataset](#torch.utils.data.Dataset)[[Item](#mthesis.watermark_influence.confusion_matrix.Item)]</code>

samples: list of (image_path, global_class_index, local_class_index).

##### `mthesis.watermark_influence.confusion_matrix.clean_state_dict_keys`

```python
clean_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]
```

Strip DataParallel/torch.compile prefixes from state_dict keys.

##### `mthesis.watermark_influence.confusion_matrix.extract_logits`

```python
extract_logits(model_output: ModelOutput) -> torch.Tensor
```

Pull a logits tensor out of common model output structures.

##### `mthesis.watermark_influence.confusion_matrix.get_imagenet_class_names`

```python
get_imagenet_class_names() -> list[str]
```

Standard 1,000 ImageNet class names, in the order model logits use.

##### `mthesis.watermark_influence.confusion_matrix.get_state_dict`

```python
get_state_dict(checkpoint: object) -> dict[str, torch.Tensor]
```

Extract a raw state_dict from common checkpoint container formats.

##### `mthesis.watermark_influence.confusion_matrix.load_resnet`

```python
load_resnet(name: str, checkpoint_path: Path | None, device: torch.device) -> tuple[nn.Module, Transform]
```

Load a timm ResNet (eval mode) plus its matching inference transform.

If checkpoint_path is given, its weights replace the public pretrained
ones (the architecture still comes from `name`/timm).

##### `mthesis.watermark_influence.confusion_matrix.load_watermark`

```python
load_watermark(path: Path) -> Image.Image
```

Load a watermark PNG that already carries its own alpha channel.

##### `mthesis.watermark_influence.confusion_matrix.predict_images`

```python
predict_images(model: nn.Module, transform: Transform, images: list[Image.Image], selected_global_indices: list[int]) -> tuple[list[int], list[int]]
```

Closed-set prediction: argmax restricted to the selected ImageNet classes.

##### `mthesis.watermark_influence.confusion_matrix.resolve_class_selector`

```python
resolve_class_selector(selector: str | int, imagenet_class_names: list[str], wnids: list[str]) -> int
```

Resolve a class via integer index, WNID (e.g. n04461696), exact name, or unique substring.

