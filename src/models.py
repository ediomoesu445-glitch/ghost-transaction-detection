"""Model construction and fitting for the fraud / ghost transaction project.

This module *builds and fits* things. Every metric lives in `src/evaluate.py`,
so a supervised classifier and a label-free anomaly detector are scored by
exactly the same code and their numbers stay comparable. See METHODOLOGY.md.

Two commitments are encoded here rather than left to the caller:

1. **Splits are chronological.** :func:`time_split` is the only splitter
   provided. There is deliberately no random-split helper to reach for.
2. **Thresholds are tuned on validation, never on test.** :func:`fit_evaluate`
   fits on train, chooses an operating point on val, and applies it unchanged
   to test.

Model output is a ranking of transactions for human review - an investigative
lead, not a determination that anything improper occurred.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Works whether the caller has the project root on sys.path (notebooks do
# `from src import models`) or src/ itself (pytest puts the test's own
# directory there).
try:
    from src import evaluate as E
except ImportError:  # pragma: no cover
    import evaluate as E

RANDOM_STATE = 42
DEFAULT_TARGET_PRECISION = E.DEFAULT_TARGET_PRECISION


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

@dataclass
class TimeSplit:
    """Index masks for a chronological three-way split."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    train_end: int
    val_end: int
    step_col: str = "step"

    def describe(self, y: pd.Series) -> pd.DataFrame:
        rows = []
        for name, mask in (("train", self.train), ("val", self.val), ("test", self.test)):
            yy = y[mask]
            rows.append({
                "slice": name,
                "rows": int(mask.sum()),
                "positives": int(yy.sum()),
                "positive_rate": float(yy.mean()) if len(yy) else np.nan,
            })
        return pd.DataFrame(rows).set_index("slice")


def time_split(
    X: pd.DataFrame,
    step_col: str = "step",
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> TimeSplit:
    """Split chronologically on ``step``: earliest rows train, latest rows test.

    The middle slice exists so the decision threshold can be tuned without
    touching test. Boundaries are drawn on *step values*, not row counts, so a
    single step never straddles two slices - otherwise the same hour's activity
    would appear on both sides of the boundary and the split would leak.

    A random split is not offered. On this data it would place an account's
    later behaviour in train and its earlier behaviour in test, inflating every
    metric, which is exactly what METHODOLOGY.md forbids.
    """
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("train_frac and val_frac must be positive and sum to < 1")

    steps = X[step_col]
    train_end = int(steps.quantile(train_frac))
    val_end = int(steps.quantile(train_frac + val_frac))

    if not train_end < val_end < steps.max():
        raise ValueError(
            f"degenerate split: step boundaries {train_end}/{val_end} "
            f"in range {steps.min()}-{steps.max()}"
        )

    return TimeSplit(
        train=(steps <= train_end).to_numpy(),
        val=((steps > train_end) & (steps <= val_end)).to_numpy(),
        test=(steps > val_end).to_numpy(),
        train_end=train_end,
        val_end=val_end,
        step_col=step_col,
    )


# ---------------------------------------------------------------------------
# Supervised estimators
# ---------------------------------------------------------------------------

def make_models(
    scale_pos_weight: float,
    random_state: int = RANDOM_STATE,
    rf_n_estimators: int = 100,
    rf_min_samples_leaf: int = 50,
) -> dict[str, Any]:
    """Build the three candidate estimators.

    Each handles the class imbalance by reweighting rather than resampling, so
    the ranking stays calibrated against the real base rate.

    Logistic regression and random forest sit behind imputers:
    ``amount_to_oldbalance_ratio`` is deliberately NaN where there was no
    opening balance to take a ratio of, and neither estimator accepts NaN.
    XGBoost gets the raw matrix because it splits on missingness natively,
    preserving that distinction.
    """
    from xgboost import XGBClassifier

    return {
        "Logistic Regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=2000, random_state=random_state,
            )),
        ]),
        "Random Forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=rf_n_estimators,
                min_samples_leaf=rf_min_samples_leaf,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            )),
        ]),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist", eval_metric="aucpr",
            n_jobs=-1, random_state=random_state,
        ),
    }


def pos_weight(y: pd.Series | np.ndarray) -> float:
    """neg/pos ratio, for XGBoost's ``scale_pos_weight``."""
    y = np.asarray(y)
    pos = int(y.sum())
    if pos == 0:
        raise ValueError("no positives in the training slice")
    return float((len(y) - pos) / pos)


def score_of(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Positive-class score, whichever interface the estimator exposes."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def fit_evaluate(
    models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    split: TimeSplit,
    feature_cols: list[str],
    target_precision: float = DEFAULT_TARGET_PRECISION,
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, E.OperatingPoint], dict[str, Any]]:
    """Fit on train, choose an operating point on val, score test.

    Returns ``(test_scores, operating_points, fitted_models)``. Scoring and
    tabulation are left to :mod:`src.evaluate` so that supervised and
    unsupervised detectors go through identical measurement code.
    """
    Xtr, ytr = X.loc[split.train, feature_cols], y[split.train]
    Xva, yva = X.loc[split.val, feature_cols], y[split.val]
    Xte = X.loc[split.test, feature_cols]

    scores: dict[str, np.ndarray] = {}
    points: dict[str, E.OperatingPoint] = {}
    fitted: dict[str, Any] = {}

    for name, model in models.items():
        if verbose:
            print(f"[{name}] fitting on {len(Xtr):,} rows ...", flush=True)
        model.fit(Xtr, ytr)
        fitted[name] = model

        point = E.recall_at_precision(
            yva.to_numpy(), score_of(model, Xva), target_precision
        )
        points[name] = point
        scores[name] = score_of(model, Xte)

        if verbose:
            status = "met" if point.achieved else "NOT met"
            print(f"[{name}] val threshold {point.threshold:.6g} "
                  f"(precision {point.precision:.4f}, target {status})", flush=True)
            if point.note:
                print(f"[{name}] {point.note}", flush=True)
            print(f"[{name}] test PR-AUC "
                  f"{E.pr_auc(y[split.test].to_numpy(), scores[name]):.4f}\n", flush=True)

    return scores, points, fitted


# ---------------------------------------------------------------------------
# Unsupervised detectors
# ---------------------------------------------------------------------------
#
# These score transactions WITHOUT reading a label. Labels are applied
# afterwards, once, to check whether the ranking is any good - the only way to
# earn confidence in a method destined for unlabelled NMDPRA data.
#
# The caveat, stated where it cannot be lost: these are label-free at SCORING
# time, not at DESIGN time. Which features exist, and the weights below, were
# chosen after reading labelled results in notebook 01. On genuinely unlabelled
# data that loop is unavailable and the design would come from domain knowledge
# instead. Read the numbers as an optimistic bound, not a forecast.

# Weights for the explainable rule. Chosen to reflect notebook 01's measured
# lifts, not fitted. Each is a deliberate, arguable judgement - which is the
# point of a rule you can explain to an investigator.
DEFAULT_RULE_WEIGHTS: dict[str, float] = {
    # Destination ledger never acknowledges the incoming money. The clearest
    # single sign of a payment that went nowhere real.
    "dest_gap": 1.0,
    # Origin side closes to the cent. Counter-intuitive until notebook 01:
    # fraud drains an account exactly, so its arithmetic balances.
    "orig_closes": 1.0,
    # Account emptied completely by this one movement. NOTE: on PaySim this is
    # a generator artefact with 100% precision on its own - see notebook 03's
    # ablation. Weighted like the others rather than boosted, precisely so the
    # rule does not quietly become a one-feature detector.
    "full_drain": 1.0,
    # Amount parked just under a reporting threshold.
    "structuring": 1.0,
    # Destination receives but never sends, AND its balance never moves.
    "ghost_dest": 3.0,
    # Destination merely never sends. Near-useless on PaySim (fires on 99.7% of
    # everything) but retained at low weight because real reconciliation data
    # has genuine outflow histories and the concept is sound there.
    "orphan_dest": 0.25,
}


def rule_based_score(
    X: pd.DataFrame,
    weights: dict[str, float] | None = None,
    balance_tol: float = 0.01,
    return_components: bool = False,
):
    """A fully explainable anomaly score built from named, inspectable rules.

    Every alert decomposes into which conditions fired and what each
    contributed, which makes this the only detector here that could be handed
    to an investigator as-is. An Isolation Forest score of 0.71 tells a reviewer
    nothing; "destination never acknowledged the funds, account emptied exactly,
    paid into an account with no history" tells them where to look.

    On the brief's "balance-error above tolerance": that is applied to the
    destination side only. Notebook 01 shows fraud's origin-side error is *zero*
    far more often than legitimate activity's, so requiring an origin-side error
    would invert the signal. The origin side contributes ``orig_closes``
    instead - the rule keys on the asymmetry between the two sides, which is
    where the information actually is.
    """
    w = {**DEFAULT_RULE_WEIGHTS, **(weights or {})}

    comp = pd.DataFrame(index=X.index)
    comp["dest_gap"] = (X["errorBalanceDest"].abs() > balance_tol).astype(float)
    comp["orig_closes"] = (X["errorBalanceOrig"].abs() <= balance_tol).astype(float)
    comp["full_drain"] = X["is_full_drain"].astype(float)
    comp["structuring"] = X["structuring_score"].astype(float)
    comp["ghost_dest"] = X["dest_is_ghost"].astype(float)
    comp["orphan_dest"] = X["dest_orphan_flag"].astype(float)

    weighted = comp.mul(pd.Series(w))
    score = weighted.sum(axis=1).to_numpy()
    return (score, weighted) if return_components else score


def anomaly_scores(model: Any, X: np.ndarray) -> np.ndarray:
    """Convert a scikit-learn outlier detector's output to "higher = stranger".

    ``score_samples`` returns higher values for *more normal* points, the
    opposite of what a ranked alert queue needs. Getting this sign wrong yields
    a detector that ranks the most ordinary transactions first while still
    reporting a plausible-looking PR-AUC, so it is centralised here.
    """
    return -model.score_samples(X)


# ---------------------------------------------------------------------------
# Explainability plumbing
# ---------------------------------------------------------------------------

def unwrap_pipeline(model: Any) -> tuple[Any | None, Any]:
    """Split a fitted estimator into ``(preprocessor_or_None, final_estimator)``.

    SHAP's tree and linear explainers need the bare estimator and data already
    in the space that estimator was fitted on. For the pipeline-wrapped models
    here, that means applying the imputer and scaler first and explaining the
    classifier alone.
    """
    if isinstance(model, Pipeline):
        return model[:-1], model[-1]
    return None, model


def transform_for(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    """Put ``X`` into the space the model's final estimator sees.

    Column names are preserved so SHAP plots stay readable - the whole point of
    the exercise is a human-legible feature name on every bar.
    """
    pre, _ = unwrap_pipeline(model)
    if pre is None:
        return X
    return pd.DataFrame(pre.transform(X), columns=X.columns, index=X.index)


def shap_explanation(model: Any, X: pd.DataFrame, background: pd.DataFrame | None = None):
    """SHAP values for a tree or linear model, pipeline-aware.

    Returns a SHAP ``Explanation`` for the positive class. Binary tree models
    return per-class values of shape ``(rows, features, 2)`` in current SHAP
    versions; only the positive-class slice is meaningful for a ranked alert
    queue, so it is selected here rather than in every calling notebook.

    SHAP is a *post-hoc approximation of a model*, not a statement about the
    world. It says what moved this model's score, which is not the same as
    saying what happened in the transaction. That distinction is why the
    rule-based detector remains the auditor-verifiable path.
    """
    import shap

    _, estimator = unwrap_pipeline(model)
    Xt = transform_for(model, X)

    if hasattr(estimator, "coef_"):
        if background is None:
            raise ValueError("linear models need a background sample")
        explainer = shap.LinearExplainer(estimator, transform_for(model, background))
    else:
        explainer = shap.TreeExplainer(estimator)

    sv = explainer(Xt)
    if sv.values.ndim == 3:          # (rows, features, classes)
        sv = sv[..., 1]
    return sv
