"""Streamlit review queue for ghost / fraudulent transaction detection.

Upload a PaySim-format CSV, score every row, and work down a ranked queue where
each alert carries its own reason.

Run from the project root:

    .venv/Scripts/python.exe -m streamlit run app.py

All feature logic is imported from ``src/features.py`` and all model logic from
``src/models.py`` - the app defines no transformation of its own, so what it
scores is exactly what was validated in the notebooks (see METHODOLOGY.md).

The detector is the **artefact-free** model: ``is_full_drain`` and
``amount_to_oldbalance_ratio`` are excluded, because on PaySim those two columns
encode the simulator's own generator signature and produce a fictional 0.9995
PR-AUC. See notebook 03 section 8 and LIMITATIONS.md section 2.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import evaluate as E          # noqa: E402
from src import features as F          # noqa: E402
from src import models as M            # noqa: E402

MODELDIR = ROOT / "data" / "processed" / "models"

#: Full cache from notebook 05, every fitted model. Gitignored, so it exists
#: only on a machine that has run the notebook. Preferred when present.
MODEL_CACHE = MODELDIR / "ablated_models_v2.joblib"

#: XGBoost-only export, tracked so a deployed copy still has a detector
#: instead of silently falling back to the rule. See src/export_detector.py.
MODEL_SHIPPED = ROOT / "models" / "detector.joblib"

#: Fabricated file offered when there is nothing to upload, so a deployed copy
#: is not a dead end. Not PaySim and not labelled. See samples/README.md.
SAMPLE_FILE = ROOT / "samples" / "sample_transactions.csv"

#: Excluded from scoring. These are the PaySim generator artefact - see module
#: docstring. Keeping them would inflate every number the app displays.
ARTEFACT_COLS = ["is_full_drain", "amount_to_oldbalance_ratio"]

#: Rows above this are refused rather than silently truncated.
MAX_ROWS = 2_000_000

REQUIRED_COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest",
]

#: Plain-English reason per feature, for the "why flagged" column. Written for
#: someone who will open the underlying record, not for a modeller.
REASONS: dict[str, str] = {
    "errorBalanceOrig": "payer's balance change does not match the amount",
    "errorBalanceDest": "destination never recorded the incoming funds",
    "dest_is_ghost": "paid into an account with no outflow history whose balance never moves",
    "dest_orphan_flag": "destination has no outflow history",
    "structuring_score": "amount sits just below the reporting threshold",
    "amount": "amount is unusual for this population",
    "velocity_1h_count": "several movements from this originator within the hour",
    "velocity_1h_sum": "high value from this originator within the hour",
    "velocity_24h_count": "several movements from this originator within 24h",
    "velocity_24h_sum": "high value from this originator within 24h",
    "is_type_TRANSFER": "movement type (transfer)",
    "is_type_CASH_OUT": "movement type (cash-out)",
}

#: Reason per rule condition - the auditor-verifiable explanation.
RULE_REASONS: dict[str, str] = {
    "dest_gap": "destination did not record the funds",
    "orig_closes": "payer's books close exactly",
    "full_drain": "account emptied completely",
    "structuring": "amount just below the threshold",
    "ghost_dest": "destination has no operating history",
    "orphan_dest": "destination never sends",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_detector():
    """Load the cached artefact-free model, or fall back to the rule.

    The fallback is not a degraded mode in any important sense: the rule needs
    no fitting, no stored model and no library, and its explanation *is* its
    computation. It is the auditor-verifiable path.
    """
    import joblib

    # Notebook 05's full cache if this machine has it, otherwise the tracked
    # export. Both hold the same fitted XGBoost, so local and deployed runs
    # score identically.
    path = MODEL_CACHE if MODEL_CACHE.exists() else MODEL_SHIPPED
    if not path.exists():
        return None, None, None

    _, points, fitted = joblib.load(path)
    # XGBoost was the best artefact-free model by PR-AUC (0.8619, notebook 05).
    # Sorted fallback keeps the choice deterministic if the cache changes shape.
    name = "XGBoost" if "XGBoost" in fitted else sorted(fitted)[0]
    return fitted[name], points.get(name), name


@st.cache_data(show_spinner=False, max_entries=2)
def score_upload(raw_bytes: bytes, _model_name: str):
    """Build features for an uploaded CSV and score every in-scope row.

    Features are built on the **whole** upload before any filtering, because
    ``dest_is_ghost``, ``dest_orphan_flag`` and the velocity windows are defined
    over an account's complete history. Filtering first would hide activity and
    mislabel accounts that do in fact originate transactions.
    """
    import io

    df = pd.read_csv(io.BytesIO(raw_bytes))
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return {"error": f"Missing required column(s): {', '.join(missing)}"}
    if len(df) > MAX_ROWS:
        return {"error": f"{len(df):,} rows exceeds the {MAX_ROWS:,} row limit."}

    X_all = F.build_features(df)
    in_scope = X_all["is_type_TRANSFER"] | X_all["is_type_CASH_OUT"]

    return {
        "raw": df,
        "features": X_all,
        "in_scope": in_scope.to_numpy(),
        "n_rows": len(df),
        "n_scope": int(in_scope.sum()),
        "has_labels": "isFraud" in df.columns,
    }


# ---------------------------------------------------------------------------
# Reason building
# ---------------------------------------------------------------------------

def why_flagged_from_shap(sv_values: np.ndarray, cols: list[str], top_n: int = 3) -> list[str]:
    """Turn each row's SHAP values into a short human-readable reason.

    Only contributions that push the score *up* are reported: a reviewer needs
    to know why a record surfaced, not why it nearly did not.
    """
    out = []
    for row in sv_values:
        order = np.argsort(-row)
        parts = []
        for j in order[:top_n]:
            if row[j] <= 0:
                break
            parts.append(REASONS.get(cols[j], cols[j]))
        out.append("; ".join(parts) if parts else "no single dominant factor")
    return out


def why_flagged_from_rule(components: pd.DataFrame) -> list[str]:
    """Reasons from the rule detector - exact, not approximated."""
    out = []
    for _, row in components.iterrows():
        fired = [RULE_REASONS.get(c, c) for c, v in row.items() if v > 0]
        out.append("; ".join(fired) if fired else "no conditions fired")
    return out


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Transaction Review Queue",
    page_icon="🔎",
    layout="wide",
    # Expanded explicitly. Under the default "auto", Streamlit 1.62 does not
    # mount the sidebar at all until it is opened, so the k slider and the
    # explanation toggle - the app's two primary controls - are invisible on
    # first load and the widgets silently fall back to their defaults.
    initial_sidebar_state="expanded",
)

st.title("Transaction Review Queue")
st.caption("Ghost / fraudulent transaction detection for energy-sector finance, "
           "method validated on synthetic proxy data")

st.warning(
    "**Flags are investigative leads, not verdicts.** A high anomaly score means a "
    "record is unusual relative to learned patterns and a human should examine it. "
    "It is **not** a finding that fraud occurred, and it is not evidence against any "
    "operator, agency, or individual. Every flagged record requires independent "
    "verification against source documentation before any conclusion is drawn.",
    icon="⚠️",
)

model, point, model_name = load_detector()

with st.sidebar:
    st.header("Queue settings")
    k = st.slider("Alerts to review (k)", min_value=10, max_value=5_000,
                  value=100, step=10,
                  help="Queue depth. In deployment this is set by how many "
                       "records your team can actually review, not by a metric. "
                       "There are no labels to optimise against.")
    explainer_choice = st.radio(
        "Explanation source",
        ["Model (SHAP)", "Rule (auditor-verifiable)"],
        help="SHAP explains what moved the fitted model's score, a post-hoc "
             "approximation. The rule's explanation IS its computation: six named "
             "conditions and arithmetic, reproducible by hand.",
    )
    st.divider()
    if model is None:
        st.error("No trained model cached. Running rule-only.")
    else:
        st.success(f"Detector: **{model_name}** (artefact-free)")
        if point is not None:
            st.caption(f"Validation-tuned threshold: `{point.threshold:.6g}` "
                       f"(precision {point.precision:.3f} on validation)")
    st.caption("Excluded from scoring: " + ", ".join(f"`{c}`" for c in ARTEFACT_COLS)
               + " (PaySim generator artefact, see LIMITATIONS.md §2).")

uploaded = st.file_uploader(
    "Upload a PaySim-format CSV",
    type=["csv"],
    help="Required columns: " + ", ".join(REQUIRED_COLUMNS),
)

if uploaded is not None:
    source_bytes, source_label = uploaded.getvalue(), uploaded.name
else:
    st.info(
        "Upload a CSV to begin. Expected columns:\n\n"
        + "\n".join(f"- `{c}`" for c in REQUIRED_COLUMNS)
        + "\n\n`isFraud` is optional. If present it is used **only** to show "
        "retrospective metrics, never for scoring. Real reconciliation data will "
        "not have it, which is why the method works without labels."
    )
    if not SAMPLE_FILE.exists():
        st.stop()

    # Nothing to upload is the commonest way a visitor meets this app, so it
    # offers the bundled file rather than leaving them at a dead end.
    if st.button("Score the bundled sample", type="primary"):
        st.session_state["use_sample"] = True
    if not st.session_state.get("use_sample"):
        st.caption(
            f"`{SAMPLE_FILE.name}` is fabricated, not PaySim, and carries no "
            "labels. See `samples/README.md`."
        )
        st.stop()

    source_bytes, source_label = SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name
    st.caption(f"Scoring the bundled sample, `{source_label}`. It is fabricated "
               "rather than drawn from PaySim, and carries no labels, so the "
               "retrospective panel below stays hidden.")

with st.spinner("Building features and scoring…"):
    result = score_upload(source_bytes, model_name or "rule")

if "error" in result:
    st.error(result["error"])
    st.stop()

X_all, in_scope = result["features"], result["in_scope"]
raw = result["raw"]

c1, c2, c3 = st.columns(3)
c1.metric("Rows uploaded", f"{result['n_rows']:,}")
c2.metric("In scope for scoring", f"{result['n_scope']:,}")
c3.metric("Out of scope", f"{result['n_rows'] - result['n_scope']:,}")

if result["n_scope"] == 0:
    st.error("No rows are of type TRANSFER or CASH_OUT, so nothing can be scored. "
             "In PaySim, all observed fraud is confined to those two types.")
    st.stop()

st.caption(
    "Only TRANSFER and CASH_OUT rows are scored, because in PaySim all labelled fraud is "
    "confined to those two types (notebook 01). Features were built on the full "
    "upload before filtering, so account history is complete."
)

# ---- score -------------------------------------------------------------
X = X_all.loc[in_scope]
feature_cols = [c for c in F.FEATURE_COLUMNS
                if c in X.columns and c not in ARTEFACT_COLS]

rule_scores, rule_components = M.rule_based_score(X, return_components=True)

if model is not None:
    model_scores = M.score_of(model, X[feature_cols])
    scores = model_scores
    score_label = f"{model_name} anomaly score"
else:
    scores = rule_scores
    score_label = "rule score"

k_eff = min(k, len(X))
top_idx = np.argsort(-scores)[:k_eff]

# ---- explanations for the displayed rows only ---------------------------
if explainer_choice == "Model (SHAP)" and model is not None:
    with st.spinner(f"Explaining the top {k_eff:,} alerts…"):
        try:
            sv = M.shap_explanation(model, X[feature_cols].iloc[top_idx])
            reasons = why_flagged_from_shap(sv.values, feature_cols)
        except Exception as exc:      # noqa: BLE001 - surfaced to the user
            st.warning(f"SHAP unavailable ({type(exc).__name__}); showing rule "
                       f"reasons instead.")
            reasons = why_flagged_from_rule(rule_components.iloc[top_idx])
else:
    reasons = why_flagged_from_rule(rule_components.iloc[top_idx])

# ---- the queue ---------------------------------------------------------
st.subheader(f"Top {k_eff:,} records flagged for review")

queue = pd.DataFrame({
    "priority": np.arange(1, k_eff + 1),
    "type": raw.loc[in_scope, "type"].to_numpy()[top_idx],
    "amount": X["amount"].to_numpy()[top_idx],
    score_label: scores[top_idx],
    "rule score": rule_scores[top_idx],
    "why flagged": reasons,
    "errorBalanceOrig": X["errorBalanceOrig"].to_numpy()[top_idx],
    "errorBalanceDest": X["errorBalanceDest"].to_numpy()[top_idx],
    "dest_is_ghost": X["dest_is_ghost"].to_numpy()[top_idx],
    "step": X["step"].to_numpy()[top_idx],
})
if point is not None and model is not None:
    queue.insert(4, "above tuned threshold", scores[top_idx] >= point.threshold)

st.dataframe(
    queue,
    hide_index=True,
    width="stretch",
    column_config={
        "amount": st.column_config.NumberColumn(format="%.2f"),
        score_label: st.column_config.NumberColumn(format="%.6f"),
        "rule score": st.column_config.NumberColumn(format="%.2f"),
        "errorBalanceOrig": st.column_config.NumberColumn(format="%.2f"),
        "errorBalanceDest": st.column_config.NumberColumn(format="%.2f"),
        "why flagged": st.column_config.TextColumn(width="large"),
    },
)

st.caption(
    "`why flagged` lists the factors that pushed this record up the ranking. "
    + ("SHAP attributions explain the **model's score**, which is not the same as "
       "explaining the transaction: where a model has learned an artefact, SHAP "
       "faithfully explains the artefact."
       if explainer_choice == "Model (SHAP)" and model is not None else
       "Rule conditions are exact and reproducible by hand. This is the "
       "explanation an auditor can verify against source documents.")
)

# ---- one alert in full -------------------------------------------------
with st.expander("Inspect a single alert"):
    pick = st.number_input("Priority rank", min_value=1, max_value=k_eff, value=1)
    i = top_idx[int(pick) - 1]
    left, right = st.columns(2)
    with left:
        st.markdown("**Rule decomposition** (exact)")
        fired = rule_components.iloc[i]
        fired = fired[fired > 0]
        if len(fired):
            st.dataframe(fired.rename("contribution").to_frame(),
                         width="stretch")
        else:
            st.write("No rule conditions fired for this record.")
        st.metric("Rule score", f"{rule_scores[i]:.2f}")
    with right:
        st.markdown("**Underlying values**")
        st.dataframe(
            X[feature_cols].iloc[i].rename("value").to_frame(),
            width="stretch",
        )

# ---- retrospective metrics, only if labels happen to be present --------
if result["has_labels"]:
    st.divider()
    st.subheader("Retrospective check (labels were present in the upload)")
    st.info(
        "These metrics exist only because this file happens to carry `isFraud`. "
        "**Real reconciliation data does not**, and none of this can be computed "
        "at the deployment target, which is precisely why the method has to work "
        "without labels. Treat these as synthetic-proxy performance.",
        icon="ℹ️",
    )
    y = raw.loc[in_scope, "isFraud"].astype(int).to_numpy()
    if y.sum() == 0:
        st.write("No positive labels in scope, so nothing to measure.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        p_at_k, r_at_k = E.precision_recall_at_k(y, scores, k_eff)
        m1.metric("PR-AUC", f"{E.pr_auc(y, scores):.4f}")
        m2.metric(f"Precision @ {k_eff:,}", f"{p_at_k:.4f}")
        m3.metric(f"Recall @ {k_eff:,}", f"{r_at_k:.4f}")
        m4.metric("Alerts per true find",
                  f"{1 / p_at_k:.2f}" if p_at_k > 0 else "n/a")
        st.markdown("**Investigator workload**")
        ks = [x for x in (100, 500, 1_000, 5_000, 10_000) if x <= len(X)]
        if ks:
            st.dataframe(E.workload_table(y, scores, ks=ks),
                         width="stretch")
        st.caption(
            "Accuracy is deliberately absent. At this base rate a model that "
            "flags nothing scores above 99.8%, so it measures nothing here."
        )

st.divider()
st.caption(
    "Method validated on PaySim, a synthetic mobile-money simulator, **not** "
    "energy-sector data. Real fraud adapts; treat these figures as an upper bound. "
    "See `LIMITATIONS.md` for the full caveats, and `reports/REPORT.md` for results."
)
