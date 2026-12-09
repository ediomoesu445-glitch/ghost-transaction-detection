"""Evaluation metrics for the whole project - supervised and unsupervised alike.

Every metric lives here. `src/models.py` fits things; this module measures them.
Keeping the two apart means a supervised classifier and a label-free anomaly
detector are scored by literally the same code, so their numbers are comparable
without anyone having to check that two notebooks computed recall the same way.

**What this module reports, and what it refuses to.**

Headline metrics are PR-AUC, recall at a fixed precision, precision at a fixed
recall, and investigator workload. These are all rank-based or
capacity-based, which is what a ranked alert queue at a 0.13% base rate
actually calls for.

ROC-AUC and accuracy are *not* headline numbers here and are excluded from the
default comparison table:

* **Accuracy** - a model that flags nothing scores 99.87% on this data. METHODOLOGY.md
  permits it in a table for completeness, never in a summary.
* **ROC-AUC** - the false-positive rate has 2.7M negatives in its denominator, so
  tens of thousands of false alerts move it barely at all. Every model looks
  excellent and the metric cannot distinguish between them. It says nothing
  about whether an investigator's queue is worth working.

Both are available via ``include_diagnostics=True``, labelled as diagnostics.
That is a deliberate speed bump, not a hiding place.

All outputs describe a **ranking of transactions for human review**. A high score
means a record is unusual and someone should look at it - not that anything
improper occurred.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

DEFAULT_TARGET_PRECISION = 0.90
DEFAULT_TARGET_RECALL = 0.50
DEFAULT_KS: tuple[int, ...] = (100, 500, 1_000, 5_000, 10_000)


def _as_labels(y_true) -> np.ndarray:
    return np.asarray(y_true).astype(int).ravel()


# ---------------------------------------------------------------------------
# Threshold-free
# ---------------------------------------------------------------------------

def pr_auc(y_true, scores) -> float:
    """Area under the precision-recall curve (average precision).

    The headline number for this project. Unlike ROC-AUC it is sensitive to the
    positive class, so it degrades honestly when a model floods the queue with
    false alerts.
    """
    return float(average_precision_score(_as_labels(y_true), np.asarray(scores)))


# ---------------------------------------------------------------------------
# Operating points
# ---------------------------------------------------------------------------

@dataclass
class OperatingPoint:
    """A chosen cut-off, and an honest record of whether the target was met."""

    threshold: float
    precision: float
    recall: float
    target: float
    target_kind: str          # "precision" or "recall"
    achieved: bool
    note: str = ""

    @property
    def alerts_per_find(self) -> float:
        """How many records a reviewer opens per genuine one found."""
        return 1.0 / self.precision if self.precision > 0 else np.inf


def recall_at_precision(
    y_true,
    scores,
    target_precision: float = DEFAULT_TARGET_PRECISION,
) -> OperatingPoint:
    """Maximum recall attainable while holding precision at or above a floor.

    Tune this on a validation slice and apply the threshold to test. Choosing
    the operating point on the same rows you report makes the recall optimistic
    by construction.

    0.5 is never used as a cut-off in this project: at a 0.13% base rate it is
    an arbitrary point that reflects nothing about reviewer capacity.

    If the floor is unreachable, returns the most precise available point with
    ``achieved=False`` rather than quietly pretending otherwise.
    """
    y = _as_labels(y_true)
    precision, recall, thresholds = precision_recall_curve(y, np.asarray(scores))
    # precision_recall_curve returns one extra point - the (1.0, 0.0) sentinel
    # with no corresponding threshold.
    precision, recall = precision[:-1], recall[:-1]

    meets = precision >= target_precision
    if meets.any():
        i = int(np.argmax(np.where(meets, recall, -1.0)))
        return OperatingPoint(
            threshold=float(thresholds[i]), precision=float(precision[i]),
            recall=float(recall[i]), target=target_precision,
            target_kind="precision", achieved=True,
        )

    i = int(np.argmax(precision))
    return OperatingPoint(
        threshold=float(thresholds[i]), precision=float(precision[i]),
        recall=float(recall[i]), target=target_precision,
        target_kind="precision", achieved=False,
        note=(f"precision {target_precision:.2f} unreachable; "
              f"best attainable is {precision[i]:.4f}"),
    )


def precision_at_recall(
    y_true,
    scores,
    target_recall: float = DEFAULT_TARGET_RECALL,
) -> OperatingPoint:
    """Best precision attainable while catching at least ``target_recall``.

    The mirror of :func:`recall_at_precision`, and the more natural question
    when the requirement is coverage - "we must not miss more than half of it,
    what does the queue cost?"
    """
    y = _as_labels(y_true)
    precision, recall, thresholds = precision_recall_curve(y, np.asarray(scores))
    precision, recall = precision[:-1], recall[:-1]

    meets = recall >= target_recall
    if meets.any():
        i = int(np.argmax(np.where(meets, precision, -1.0)))
        return OperatingPoint(
            threshold=float(thresholds[i]), precision=float(precision[i]),
            recall=float(recall[i]), target=target_recall,
            target_kind="recall", achieved=True,
        )

    i = int(np.argmax(recall))
    return OperatingPoint(
        threshold=float(thresholds[i]), precision=float(precision[i]),
        recall=float(recall[i]), target=target_recall,
        target_kind="recall", achieved=False,
        note=(f"recall {target_recall:.2f} unreachable; "
              f"best attainable is {recall[i]:.4f}"),
    )


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def confusion_at_threshold(y_true, scores, threshold: float) -> pd.DataFrame:
    """Confusion matrix at a cut-off, labelled in review language.

    Deliberately not "predicted fraud" / "predicted legitimate". The system
    produces leads, and the column headings should not imply a verdict the
    model is not entitled to reach.
    """
    y = _as_labels(y_true)
    flagged = (np.asarray(scores) >= threshold).astype(int)
    cm = confusion_matrix(y, flagged, labels=[0, 1])
    return pd.DataFrame(
        cm,
        index=pd.Index(["actually not fraud", "actually fraud"], name="ground truth"),
        columns=pd.Index(["not flagged", "flagged for review"], name="model output"),
    )


@dataclass
class Result:
    """Everything reported for one scored model on one slice."""

    name: str
    pr_auc: float
    threshold: float
    precision: float
    recall: float
    confusion: np.ndarray
    n_flagged: int
    accuracy: float           # table-only; never a headline. See METHODOLOGY.md.
    base_rate: float
    scores: np.ndarray = field(repr=False, default=None)

    @property
    def lift(self) -> float:
        return self.precision / self.base_rate if self.base_rate else np.nan

    @property
    def alerts_per_find(self) -> float:
        return 1.0 / self.precision if self.precision > 0 else np.inf


def evaluate_at_threshold(name: str, y_true, scores, threshold: float) -> Result:
    """Score one model at a fixed cut-off."""
    y = _as_labels(y_true)
    scores = np.asarray(scores)
    flagged = (scores >= threshold).astype(int)
    cm = confusion_matrix(y, flagged, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    return Result(
        name=name,
        pr_auc=pr_auc(y, scores),
        threshold=float(threshold),
        precision=float(tp / (tp + fp)) if (tp + fp) else 0.0,
        recall=float(tp / (tp + fn)) if (tp + fn) else 0.0,
        confusion=cm,
        n_flagged=int(flagged.sum()),
        accuracy=float((tp + tn) / len(y)),
        base_rate=float(y.mean()),
        scores=scores,
    )


def confusion_frame(result: Result) -> pd.DataFrame:
    """Confusion matrix of an existing :class:`Result`, in review language."""
    return pd.DataFrame(
        result.confusion,
        index=pd.Index(["actually not fraud", "actually fraud"], name="ground truth"),
        columns=pd.Index(["not flagged", "flagged for review"], name="model output"),
    )


# ---------------------------------------------------------------------------
# Rank-based / capacity-based
# ---------------------------------------------------------------------------

def precision_recall_at_k(y_true, scores, k: int) -> tuple[float, float]:
    """Precision and recall within the top-k highest-scoring transactions.

    This matches how the system gets used: an investigator works down a ranked
    queue and stops when time runs out. k is their capacity, not a statistical
    choice.
    """
    y = _as_labels(y_true)
    scores = np.asarray(scores)
    k = min(int(k), len(scores))
    if k <= 0:
        return 0.0, 0.0
    top = np.argpartition(-scores, k - 1)[:k]
    hits = int(y[top].sum())
    total = int(y.sum())
    return hits / k, (hits / total if total else np.nan)


def r_precision(y_true, scores) -> float:
    """Precision at k = the number of positives actually present.

    Threshold-free and self-scaling, so it stays comparable across slices with
    different base rates.
    """
    y = _as_labels(y_true)
    return precision_recall_at_k(y, scores, int(y.sum()))[0]


def workload_table(
    y_true,
    scores,
    ks: Sequence[int] = DEFAULT_KS,
) -> pd.DataFrame:
    """Investigator workload: what a queue of each depth costs and returns.

    The operational question is never "what is the F1". It is "if my team can
    review 500 cases this month, how many real ones do we find, and how many
    dead ends do we open to get them?" That is what this table answers.

    ``alerts per true find`` is the column to read: 1.4 means roughly three
    records opened for every two that were worth opening. Above about 20 the
    queue is mostly noise and reviewers stop trusting it - which is a real
    failure mode, not just an inefficiency.
    """
    y = _as_labels(y_true)
    scores = np.asarray(scores)
    order = np.argsort(-scores)
    cumulative_hits = np.cumsum(y[order])
    total = int(y.sum())

    rows = []
    for k in ks:
        k = int(min(k, len(scores)))
        if k <= 0:
            continue
        hits = int(cumulative_hits[k - 1])
        precision = hits / k
        rows.append({
            "alerts reviewed": k,
            "true fraud found": hits,
            "precision": precision,
            "alerts per true find": (1.0 / precision) if precision > 0 else np.inf,
            "share of known fraud found": hits / total if total else np.nan,
        })
    return pd.DataFrame(rows).set_index("alerts reviewed")


def headline(name: str, y_true, scores, k: int) -> str:
    """The one-line statement of what a label-free detector achieved."""
    y = _as_labels(y_true)
    p, r = precision_recall_at_k(y, scores, k)
    k_eff = min(int(k), len(np.asarray(scores)))
    hits = int(round(p * k_eff))
    base = y.mean()
    return (
        f"Using no labels, {name} recovers {r:.1%} of known fraud "
        f"({hits:,} of {int(y.sum()):,}) in the top {k_eff:,} alerts "
        f"- {p:.1%} of that queue is real, against a {base:.4%} base rate "
        f"({p / base:,.0f}x lift, about {1 / p:.1f} records opened per true find)."
    )


# ---------------------------------------------------------------------------
# The single comparison entry point
# ---------------------------------------------------------------------------

def compare(
    scored: Mapping[str, np.ndarray],
    y_true,
    target_precision: float = DEFAULT_TARGET_PRECISION,
    target_recall: float = DEFAULT_TARGET_RECALL,
    ks: Sequence[int] = DEFAULT_KS,
    include_diagnostics: bool = False,
    sort_by: str = "PR-AUC",
) -> pd.DataFrame:
    """One tidy table comparing any set of scored models on one slice.

    Takes ``{model name: scores}`` plus the labels and returns a row per model.
    Works for supervised probabilities and unsupervised anomaly scores together:
    every column here is rank-based or derived from a per-model operating point,
    so scores never need to be on a common scale.

    Columns, in reading order:

    * ``PR-AUC`` - threshold-free ranking quality, the headline.
    * ``recall @ p>=<target>`` - operational coverage at an acceptable precision.
    * ``precision @ r>=<target>`` - what the queue costs to reach that coverage.
    * ``alerts per find @ p>=<target>`` - investigator workload at that point.
    * ``P@k`` / ``R@k`` - precision and recall at fixed queue depths.
    * ``R-precision``, ``base rate``.

    ``include_diagnostics=True`` appends ROC-AUC and accuracy, prefixed
    ``(diag)`` so they cannot be mistaken for headline numbers. Both are
    misleading at this base rate - see the module docstring.
    """
    y = _as_labels(y_true)
    prec_key = f"recall @ p>={target_precision:.2f}"
    rec_key = f"precision @ r>={target_recall:.2f}"
    work_key = f"alerts per find @ p>={target_precision:.2f}"

    rows = []
    for name, scores in scored.items():
        scores = np.asarray(scores)
        at_p = recall_at_precision(y, scores, target_precision)
        at_r = precision_at_recall(y, scores, target_recall)

        row: dict[str, Any] = {
            "model": name,
            "PR-AUC": pr_auc(y, scores),
            prec_key: at_p.recall if at_p.achieved else np.nan,
            rec_key: at_r.precision if at_r.achieved else np.nan,
            work_key: at_p.alerts_per_find if at_p.achieved else np.nan,
        }
        for k in ks:
            p, r = precision_recall_at_k(y, scores, k)
            row[f"P@{k:,}"] = p
            row[f"R@{k:,}"] = r
        row["R-precision"] = r_precision(y, scores)
        row["base rate"] = float(y.mean())

        if include_diagnostics:
            # Labelled and last on purpose. See the module docstring.
            row["(diag) ROC-AUC"] = float(roc_auc_score(y, scores))
            flagged = (scores >= at_p.threshold).astype(int)
            row["(diag) accuracy"] = float((flagged == y).mean())

        rows.append(row)

    table = pd.DataFrame(rows).set_index("model")
    if sort_by in table.columns:
        table = table.sort_values(sort_by, ascending=False)
    return table


def unreachable_targets(
    scored: Mapping[str, np.ndarray],
    y_true,
    target_precision: float = DEFAULT_TARGET_PRECISION,
    target_recall: float = DEFAULT_TARGET_RECALL,
) -> list[str]:
    """Models that could not reach a target, as explicit notes.

    :func:`compare` writes NaN where a target is unreachable. NaN in a table is
    easy to skim past, so this spells out what it means.
    """
    y = _as_labels(y_true)
    notes = []
    for name, scores in scored.items():
        for point in (recall_at_precision(y, scores, target_precision),
                      precision_at_recall(y, scores, target_recall)):
            if not point.achieved:
                notes.append(f"{name}: {point.note}")
    return notes


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_pr_curves(
    scored: Mapping[str, np.ndarray],
    y_true,
    path=None,
    target_precision: float | None = None,
    operating_points: Mapping[str, tuple[float, float]] | None = None,
    title: str = "Ranking quality on held-out later steps",
):
    """Precision-recall curves for any set of scored models.

    PR rather than ROC: at a 0.13% base rate ROC is dominated by the negative
    class and every model looks excellent. The no-skill reference is the base
    rate, where a random ranker sits.
    """
    import matplotlib.pyplot as plt

    y = _as_labels(y_true)
    base = y.mean()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for name, scores in scored.items():
        precision, recall, _ = precision_recall_curve(y, np.asarray(scores))
        ap = pr_auc(y, scores)
        for ax in axes:
            ax.plot(recall, precision, lw=1.8, label=f"{name} (PR-AUC {ap:.3f})")

    for ax in axes:
        ax.axhline(base, color="grey", ls=":", lw=1.2, label=f"no skill ({base:.4%})")
        if target_precision is not None:
            ax.axhline(target_precision, color="black", ls="--", lw=1.0,
                       label=f"target precision {target_precision:.2f}")
        if operating_points:
            for _, (rec, prec) in operating_points.items():
                ax.plot(rec, prec, "o", ms=7, mfc="white", mew=1.6, color="black")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.grid(True, alpha=0.3)

    axes[0].set_title("Precision-recall", fontsize=10)
    axes[0].legend(loc="best", fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_title("Same curves, log precision - shows the low-recall tail", fontsize=10)

    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_workload_curves(
    scored: Mapping[str, np.ndarray],
    y_true,
    path=None,
    max_k: int = 20_000,
    title: str = "Detectors scored against held-out labels",
):
    """Recall and workload as a function of alert-queue depth.

    Plotted against k rather than a threshold, because queue depth is the
    quantity an investigations team actually controls.
    """
    import matplotlib.pyplot as plt

    y = _as_labels(y_true)
    base = y.mean()
    ks = np.unique(np.logspace(1, np.log10(max_k), 40).astype(int))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for name, scores in scored.items():
        order = np.argsort(-np.asarray(scores))
        hits = np.cumsum(y[order])
        k_eff = ks[ks <= len(order)]
        recall = hits[k_eff - 1] / max(int(y.sum()), 1)
        precision = hits[k_eff - 1] / k_eff
        axes[0].plot(k_eff, recall, lw=1.8, marker="o", ms=3, label=name)
        with np.errstate(divide="ignore"):
            axes[1].plot(k_eff, np.where(precision > 0, 1 / precision, np.nan),
                         lw=1.8, marker="o", ms=3, label=name)

    axes[0].set_ylabel("recall (share of known fraud found)")
    axes[0].set_title("How much known fraud a queue of depth k recovers", fontsize=10)
    axes[1].set_ylabel("alerts opened per true find")
    axes[1].set_yscale("log")
    axes[1].axhline(1 / base, color="grey", ls=":", lw=1.2,
                    label=f"random review ({1 / base:,.0f} per find)")
    axes[1].set_title("What each find costs the reviewer", fontsize=10)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("k  (alerts reviewed)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
