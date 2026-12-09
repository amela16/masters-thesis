"""Registry of the concepts each architecture's pipeline can run on.

Single source of truth for concept selection: the MLP stages look their
experiment name up in MLP_CONCEPTS; RESNET_CONCEPTS lists the concepts the
ResNet stages implement (the watermark pos/neg token split is computed inside
those stages, so there is no Experiment object for it).
"""

from mthesis.config import Experiment

# MNIST class splits (pos vs. neg probe digits) for the MLP pipeline.
# model_digits: digits the MLPs are trained on and that the affine map,
# stitched-model accuracy and model steering use (default pos | neg).
MLP_CONCEPTS: dict[str, Experiment] = {
    "zero_vs_one": Experiment(name="zero_vs_one", pos={1}, neg={0}),
    "loop_vs_noloop": Experiment(
        name="loop_vs_noloop",
        pos={0, 6, 8, 9},
        neg={1, 2, 3, 5, 7},
        model_digits=set(range(10)),
    ),
}

RESNET_CONCEPTS: tuple[str, ...] = ("watermark",)

CONCEPTS_BY_ARCH: dict[str, tuple[str, ...]] = {
    "mlp": tuple(MLP_CONCEPTS),
    "resnet": RESNET_CONCEPTS,
}
