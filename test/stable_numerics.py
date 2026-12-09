"""Opt into the numerically stable variants of the pipeline's fits and metrics.

The defaults reproduce the thesis setup, but amplify last-bit float
differences between CPUs: unregularized probes on separable data stop wherever
the solver's path takes them, ties in a spectrum make subspace metrics
arbitrary, and tiny logit gaps blow up normalized AUCs, and inverting an ill-conditioned
least-squares map amplifies noise along its weakest directions. With these variants the
content goldens agree across machines within a rounding tolerance.
"""

import functools

import pytest

import mthesis.explainable.mlp_zero_or_one_explanations as mlp_explain
import mthesis.run.common.fit as fit_mod
import mthesis.run.mlp.run_metrics_mlp as mlp_metrics
import mthesis.run.resnet.run_explainmethods_resnet as resnet_explain
import mthesis.run.resnet.run_metrics_resnet as resnet_metrics
import mthesis.transfer.concept_vectors as concept_vectors
from mthesis.models.affine_mappings.map_validation import SPECTRAL_REL_TOL

PROBE_C = 1.0
PROBE_TOL = 1e-10
MIN_REL_GAP = 0.1  # caps normalized AUCs at about 10
INVERSE_RCOND = 1e-2


def use_stable_numerics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        concept_vectors,
        "invert_affine_map",
        functools.partial(concept_vectors.invert_affine_map, rcond=INVERSE_RCOND),
    )
    monkeypatch.setattr(
        fit_mod,
        "train_classifier",
        functools.partial(fit_mod.train_classifier, C=PROBE_C, tol=PROBE_TOL),
    )
    for module in (mlp_metrics, resnet_metrics):
        monkeypatch.setattr(
            module,
            "diagnose_A",
            functools.partial(
                module.diagnose_A,
                decile_tie_tol=SPECTRAL_REL_TOL,
                geo_rtol=INVERSE_RCOND,
            ),
        )
    for module in (mlp_explain, resnet_explain):
        monkeypatch.setattr(
            module,
            "faithfulness_metrics",
            functools.partial(module.faithfulness_metrics, min_rel_gap=MIN_REL_GAP),
        )
