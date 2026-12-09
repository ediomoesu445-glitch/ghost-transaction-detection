"""Bridge from the PaySim-validated method to real reconciliation records.

This module contains **no real data and no fitted model**. It is the written-down
answer to one question: given a real payment/receipt reconciliation record of the
kind NMDPRA holds, how would each engineered feature in `src/features.py`
actually be computed - and which ones cannot be computed at all?

Three things it provides:

* :data:`RECONCILIATION_SCHEMA` - the canonical field set a real reconciliation
  record needs, derived from what NEITI's Table 52 publishes plus what the
  method requires and the audit does not carry.
* :data:`FEATURE_MAPPING` - one entry per engineered feature: the real-world
  formula, the source fields it needs, its transfer status, and the risk in
  porting it.
* :func:`illustrative_records` - hypothetical rows for exercising the pipeline.

**On the illustrative records.** They are invented. The entity names are
fictional placeholders, the amounts are made up, and nothing in them is drawn
from the NEITI report or any real filing. They exist to show the mechanics end
to end. There are no true fraud labels for reconciliation data - not in NEITI,
not at NMDPRA - so nothing here can be scored, and no output about a fictional
operator says anything about a real one.

Grounding for every claim about what NEITI does and does not publish is in
``data/processed/neiti_schema.json``, anchored to the table it came from.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    from src import features as F
except ImportError:  # pragma: no cover - when src/ itself is on sys.path
    import features as F

# Every record produced or consumed here is hypothetical. Kept as a module
# constant so a caller can assert on it before letting output near a report.
ILLUSTRATIVE_ONLY = True


# ---------------------------------------------------------------------------
# What a real reconciliation record would have to contain
# ---------------------------------------------------------------------------

#: Canonical schema for one reconciliation record.
#:
#: Fields marked ``in_neiti_table_52=True`` already exist in the published audit
#: at stream-x-year granularity. The rest are what a per-record pipeline needs
#: and the audit does not carry - see the ``absent_for_methodology`` notes in
#: ``neiti_schema.json``.
RECONCILIATION_SCHEMA: list[dict[str, Any]] = [
    {"field": "record_id", "dtype": "string", "in_neiti_table_52": False,
     "note": "stable per-record key; NEITI has no record identifier at all"},
    {"field": "period_start", "dtype": "date", "in_neiti_table_52": False,
     "note": "NEITI is annual only; a sub-annual date is required for the "
             "time-based split METHODOLOGY.md mandates"},
    {"field": "period_end", "dtype": "date", "in_neiti_table_52": False,
     "note": "as above"},
    {"field": "entity_id", "dtype": "string", "in_neiti_table_52": False,
     "note": "stable payer ID. NEITI matches on name strings only, and the same "
             "operator appears under multiple forms"},
    {"field": "entity_name", "dtype": "string", "in_neiti_table_52": False,
     "note": "payer name; present in Table 10 but not joined to stream-level "
             "reconciliation"},
    {"field": "collecting_agency", "dtype": "string", "in_neiti_table_52": True,
     "note": "NUPRC / FIRS / NMDPRA / NDDC / NCDMB / SIRS / FMF"},
    {"field": "revenue_stream", "dtype": "string", "in_neiti_table_52": True,
     "note": "Royalty (Oil), PPT, Gas Flare Penalty, NESS, ... (Table 7)"},
    {"field": "flow_class", "dtype": "category", "in_neiti_table_52": False,
     "note": "cash | in-kind. Separable in Table 51/41 but not carried on the "
             "reconciliation rows themselves"},
    {"field": "currency", "dtype": "string", "in_neiti_table_52": False,
     "note": "Table 52 is US$-only; section 5.5 is dual US$/Naira. A real "
             "pipeline needs an explicit currency dimension"},
    {"field": "company_declared", "dtype": "float", "in_neiti_table_52": True,
     "note": "Initial Reconciliation / Company"},
    {"field": "government_recorded", "dtype": "float", "in_neiti_table_52": True,
     "note": "Initial Reconciliation / Government"},
    {"field": "adjustment_company", "dtype": "float", "in_neiti_table_52": True,
     "note": "Adjustment / Company"},
    {"field": "adjustment_government", "dtype": "float", "in_neiti_table_52": True,
     "note": "Adjustment / Government"},
    {"field": "final_company", "dtype": "float", "in_neiti_table_52": True,
     "note": "Final Reconciliation / Company"},
    {"field": "final_government", "dtype": "float", "in_neiti_table_52": True,
     "note": "Final Reconciliation / Government"},
    {"field": "paid_to_designated_account", "dtype": "bool",
     "in_neiti_table_52": False,
     "note": "NUPRC observation 6 (Table 84) records payments into "
             "non-designated collection accounts as a finding, but the report "
             "carries no such flag as a field"},
    {"field": "counterparty_has_outflow_history", "dtype": "bool",
     "in_neiti_table_52": False,
     "note": "requires a payer-to-collector transaction graph. NEITI publishes "
             "payers and collectors separately and never an edge between them"},
    {"field": "opening_balance", "dtype": "float", "in_neiti_table_52": False,
     "note": "no balance positions anywhere in the audit - only differences"},
    {"field": "closing_balance", "dtype": "float", "in_neiti_table_52": False,
     "note": "as above"},
]


# ---------------------------------------------------------------------------
# Derived reconciliation quantities
# ---------------------------------------------------------------------------

def add_reconciliation_residuals(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the residuals a real reconciliation record supports.

    ``residual_initial``
        ``company_declared - government_recorded``. The gap before anyone
        investigates - the raw disagreement between the two parties.

    ``residual_final``
        ``final_company - final_government``. The gap that survives the
        reconciliation workshop. This is the important one: NEITI's Table 52
        shows these do *not* all close to zero, and a residual that survives
        adjustment is the closest published thing to an unexplained gap.

    ``restatement_company`` / ``restatement_government``
        How far each side had to move from its own opening position. A party
        that restates heavily is a party whose books did not close, which is
        the reconciliation analogue of a non-zero origin-side balance error.
    """
    out = df.copy()
    out["residual_initial"] = out["company_declared"] - out["government_recorded"]
    out["residual_final"] = out["final_company"] - out["final_government"]
    out["restatement_company"] = out["company_declared"] - out["final_company"]
    out["restatement_government"] = (
        out["government_recorded"] - out["final_government"]
    )
    return out


# ---------------------------------------------------------------------------
# The feature mapping table
# ---------------------------------------------------------------------------

# Transfer status vocabulary:
#   direct        - computable now from fields the audit already publishes
#   reformulate   - the concept transfers but the formula must change
#   needs_data    - needs fields the published audit does not carry
#   do_not_port   - the PaySim measurement is an artefact; do not carry it over
FEATURE_MAPPING: list[dict[str, str]] = [
    {
        "feature": "errorBalanceDest",
        "paysim_formula": "oldbalanceDest + amount - newbalanceDest",
        "real_world_formula": "final_company - final_government, per revenue "
                              "stream per entity per period",
        "plain_english": "The company says it paid this; the agency says it "
                         "received that. The difference that survives "
                         "reconciliation is money one side cannot account for.",
        "source_fields": "final_company, final_government",
        "status": "direct",
        "neiti_evidence": "Table 52, Final Reconciliation / Difference column; "
                          "TOTAL row carries a non-zero residual",
        "risk": "Timing differences produce the same signature as a genuine "
                "shortfall. Without a settlement date the two cannot be "
                "separated, and NEITI has no sub-annual date.",
    },
    {
        "feature": "errorBalanceOrig",
        "paysim_formula": "oldbalanceOrg - amount - newbalanceOrig",
        "real_world_formula": "company_declared - final_company (how far the "
                              "payer had to restate its own figure)",
        "plain_english": "Did the payer's own books close, or did it have to "
                         "move its position during the audit?",
        "source_fields": "company_declared, final_company",
        "status": "reformulate",
        "neiti_evidence": "Table 52, Adjustment / Company column",
        "risk": "In PaySim this residual is near-zero for fraud because the "
                "generator drains accounts exactly. That relationship is a "
                "simulator artefact and there is no reason to expect its sign "
                "or direction to hold in real data. Re-estimate; do not assume.",
    },
    {
        "feature": "is_full_drain",
        "paysim_formula": "amount == oldbalanceOrg and newbalanceOrig == 0",
        "real_world_formula": "NOT PORTABLE as measured. Nearest real concept: "
                              "a revenue account or escrow swept to nil in one "
                              "movement, which needs opening/closing balances.",
        "plain_english": "An account emptied completely in a single movement.",
        "source_fields": "opening_balance, closing_balance (absent from NEITI)",
        "status": "do_not_port",
        "neiti_evidence": "none - the audit publishes differences, never balance "
                          "positions",
        "risk": "THIS IS THE PAYSIM ARTEFACT. It fires on 8,008 of 8,213 "
                "labelled fraud cases and 0 of 2,762,196 legitimate ones, giving "
                "100% precision alone. That separation is the simulator's "
                "construction. Real ledgers empty accounts to the cent routinely "
                "- final settlements, closures, sweeps. Porting any learned "
                "weight for this feature would import a fiction.",
    },
    {
        "feature": "amount_to_oldbalance_ratio",
        "paysim_formula": "amount / oldbalanceOrg",
        "real_world_formula": "NOT PORTABLE as measured; needs opening_balance.",
        "plain_english": "What share of the available position this movement took.",
        "source_fields": "opening_balance (absent from NEITI)",
        "status": "do_not_port",
        "neiti_evidence": "none",
        "risk": "Carries the same artefact as is_full_drain: the exact value 1.0 "
                "occurs on 97.63% of PaySim fraud and 0.000000% of legitimate "
                "rows. Removing is_full_drain alone left tree models unchanged "
                "because they switched to this column.",
    },
    {
        "feature": "structuring_score",
        "paysim_formula": "proximity of amount to a fixed threshold, from below",
        "real_world_formula": "proximity of a payment to the applicable "
                              "DISCLOSURE / tender / approval threshold, from "
                              "below - which must be supplied per regime and per "
                              "period by a domain expert",
        "plain_english": "A payment parked just under the line that would have "
                         "triggered disclosure or approval.",
        "source_fields": "amount, external threshold register",
        "status": "reformulate",
        "neiti_evidence": "Table 6 publishes a MATERIALITY threshold (0.5% of "
                          "total payment, revised from 1.5%) but no disclosure, "
                          "tender or approval threshold anywhere",
        "risk": "Two distinct problems. First, materiality is relative (a share "
                "of a period total known only afterwards) while the feature "
                "takes an absolute amount, so the formula must change. Second, "
                "materiality is an audit-scoping threshold, not one an actor has "
                "motive to stay under - pointing the feature at it would measure "
                "the wrong thing. The real thresholds are not published.",
    },
    {
        "feature": "dest_is_ghost",
        "paysim_formula": "destination never originates AND its balance never "
                          "moves despite receiving funds",
        "real_world_formula": "counterparty receives value, has no outgoing "
                              "settlement history, and its own records never "
                              "acknowledge the receipt",
        "plain_english": "A payee with no operational footprint - collects "
                         "revenue, never settles onward, books never move.",
        "source_fields": "counterparty_has_outflow_history, "
                         "government_recorded, entity_id",
        "status": "needs_data",
        "neiti_evidence": "Table 11 rationale vocabulary is the closest published "
                          "analogue: entities marked Non-Responsive or License "
                          "Revoked that nonetheless recorded payments (six of "
                          "sixteen, US$107.63m). Table 84 observation 6 records "
                          "payment into non-designated collection accounts.",
        "risk": "Strongest label-free signal on PaySim (93.7% account-level "
                "precision) and the most likely to transfer - but it needs a "
                "payer-to-collector graph. NEITI publishes payers and collectors "
                "separately and never an edge, so this cannot be built from the "
                "audit at all. It depends entirely on NMDPRA's own records.",
    },
    {
        "feature": "dest_orphan_flag",
        "paysim_formula": "destination never appears as an originator",
        "real_world_formula": "counterparty has no outgoing settlement history "
                              "over the observation window",
        "plain_english": "A payee that only ever receives.",
        "source_fields": "counterparty_has_outflow_history",
        "status": "needs_data",
        "neiti_evidence": "none directly; Table 12/13 list collectors but with no "
                          "flow history",
        "risk": "Near-constant on PaySim (fires on 99.7% of everything) for a "
                "structural reason - the simulator draws payers and payees from "
                "populations that barely overlap. Untested by any of this work. "
                "In real data collecting agencies DO have outflow histories, so "
                "the feature may behave completely differently. Validate before "
                "trusting.",
    },
    {
        "feature": "velocity_1h_count / _sum, velocity_24h_count / _sum",
        "paysim_formula": "per-originator rolling count and sum over a step window",
        "real_world_formula": "per-entity rolling count and value of payments "
                              "within a window ending at the record's date, e.g. "
                              "30 days before a reporting cut-off",
        "plain_english": "A burst of liftings or payments from one entity "
                         "clustered around a deadline.",
        "source_fields": "entity_id, period_end, amount",
        "status": "needs_data",
        "neiti_evidence": "none - NEITI is annual, one row per entity per stream "
                          "per year, so no window exists",
        "risk": "Untestable on PaySim: 6,344,009 of 6,353,307 originators "
                "transact exactly once, so the 24h count is 1 for 99.98% of "
                "rows. Zero evidence either way. The concept is sound for real "
                "data with recurring counterparties, but it arrives unvalidated.",
    },
    {
        "feature": "is_type_TRANSFER / is_type_CASH_OUT",
        "paysim_formula": "one-hot of the mobile-money transaction type",
        "real_world_formula": "one-hot of the movement class - cash versus "
                              "in-kind, and revenue stream category",
        "plain_english": "What kind of movement this is.",
        "source_fields": "flow_class, revenue_stream",
        "status": "reformulate",
        "neiti_evidence": "Table 7 (34 revenue streams); Table 51 and Table 41 "
                          "separate in-kind from cash flows",
        "risk": "The categories have no correspondence at all - a mobile-money "
                "TRANSFER is not a royalty lifting. Only the ROLE of the feature "
                "transfers (condition the model on movement class); the encoding "
                "must be rebuilt from the real stream taxonomy.",
    },
    {
        "feature": "amount",
        "paysim_formula": "transaction amount",
        "real_world_formula": "final_company (or the declared payment amount), "
                              "with explicit currency",
        "plain_english": "How much moved.",
        "source_fields": "final_company, currency",
        "status": "direct",
        "neiti_evidence": "Table 52 amount columns; Table 10 per-company payments",
        "risk": "Scale and distribution differ by orders of magnitude, and NEITI "
                "mixes US$ and Naira in section 5.5. Any scale-sensitive model "
                "must be refitted, and currency normalised with a dated FX rate.",
    },
]


def mapping_table() -> pd.DataFrame:
    """The feature mapping as a DataFrame, ordered by transfer status."""
    order = {"direct": 0, "reformulate": 1, "needs_data": 2, "do_not_port": 3}
    df = pd.DataFrame(FEATURE_MAPPING)
    return (df.assign(_o=df["status"].map(order))
              .sort_values(["_o", "feature"])
              .drop(columns="_o")
              .set_index("feature"))


def schema_table() -> pd.DataFrame:
    """The canonical reconciliation record schema as a DataFrame."""
    return pd.DataFrame(RECONCILIATION_SCHEMA).set_index("field")


def transfer_summary() -> pd.DataFrame:
    """How many engineered features fall into each transfer status."""
    df = pd.DataFrame(FEATURE_MAPPING)
    counts = df["status"].value_counts()
    meaning = {
        "direct": "computable now from what the audit already publishes",
        "reformulate": "concept transfers, formula must change",
        "needs_data": "needs fields the published audit does not carry",
        "do_not_port": "PaySim measurement is an artefact - do not carry over",
    }
    return pd.DataFrame({
        "features": counts,
        "meaning": pd.Series(meaning),
    }).dropna(subset=["features"]).astype({"features": int})


# ---------------------------------------------------------------------------
# Adapting reconciliation rows into the detector's expected columns
# ---------------------------------------------------------------------------

def to_detector_frame(
    records: pd.DataFrame,
    disclosure_threshold: float | None = None,
    structuring_band: float = F.DEFAULT_STRUCTURING_BAND,
) -> pd.DataFrame:
    """Adapt reconciliation records into the columns the rule detector reads.

    The rule in ``models.rule_based_score`` expects PaySim's column names. This
    translates a reconciliation record into that vocabulary using the mapping in
    :data:`FEATURE_MAPPING`, and - importantly - **neutralises the features that
    do not transfer** rather than faking them:

    * ``is_full_drain`` is set to ``False`` for every row. NEITI carries no
      balance positions, and the PaySim measurement is an artefact. Fabricating
      a value would import the artefact into real work.
    * ``amount_to_oldbalance_ratio`` is set to NaN for the same reason.
    * ``structuring_score`` is 0.0 unless a real ``disclosure_threshold`` is
      supplied. The PaySim default of 200,000 is that simulator's internal
      transfer limit and has no authority here.

    Parameters
    ----------
    records
        Rows following :data:`RECONCILIATION_SCHEMA`.
    disclosure_threshold
        The real reporting / approval threshold in force. Required for
        ``structuring_score`` to be anything other than zero; there is no
        defensible default.
    """
    r = add_reconciliation_residuals(records)
    out = pd.DataFrame(index=r.index)

    # Direct mappings.
    out["amount"] = r["final_company"]
    out["errorBalanceDest"] = r["residual_final"]
    out["errorBalanceOrig"] = r["restatement_company"]

    # Ghost / orphan: available only when the record carries counterparty history.
    has_history = r.get("counterparty_has_outflow_history")
    if has_history is None:
        out["dest_orphan_flag"] = False
        out["dest_is_ghost"] = False
    else:
        no_history = ~has_history.astype(bool)
        out["dest_orphan_flag"] = no_history
        # Ghost = no outflow history AND the receiving side never recorded it.
        out["dest_is_ghost"] = no_history & (
            r["final_government"].abs() < F.BALANCE_TOL
        )

    # Structuring: only with a real threshold.
    if disclosure_threshold is None:
        out["structuring_score"] = 0.0
    else:
        out["structuring_score"] = F.structuring_score(
            r["final_company"], threshold=disclosure_threshold,
            band=structuring_band,
        )

    # Deliberately neutralised - see docstring.
    out["is_full_drain"] = False
    out["amount_to_oldbalance_ratio"] = np.nan

    # Movement class, in the detector's vocabulary. The names are PaySim's; only
    # the role transfers.
    flow = r.get("flow_class")
    if flow is None:
        out["is_type_TRANSFER"] = True
        out["is_type_CASH_OUT"] = False
    else:
        out["is_type_TRANSFER"] = (flow.astype(str) == "cash")
        out["is_type_CASH_OUT"] = (flow.astype(str) == "in-kind")

    for col in ("velocity_1h_count", "velocity_1h_sum",
                "velocity_24h_count", "velocity_24h_sum"):
        out[col] = np.nan     # needs sub-annual dates; absent from the audit

    return out


# ---------------------------------------------------------------------------
# Rule weights re-derived for reconciliation data
# ---------------------------------------------------------------------------

#: Weights for ``models.rule_based_score`` when it is pointed at reconciliation
#: records rather than PaySim.
#:
#: Two conditions are zeroed, and the reason matters more than the numbers.
#:
#: ``orig_closes`` was worth 1.0 on PaySim because fraud there drains an account
#: to the cent, so the payer's arithmetic closes *perfectly* on fraudulent rows
#: (99.45% of fraud versus 9.49% of legitimate activity). That inversion is a
#: property of the simulator's generator, not of financial misconduct. Carried
#: into reconciliation data it is actively harmful: a clean record - both sides
#: agreeing, nothing restated - scores a point for being clean, which is
#: backwards. Notebook 06 demonstrates exactly this failure, where a clean row
#: and a row with an unexplained surviving residual both score 1.00.
#:
#: ``full_drain`` is zeroed because it is the PaySim artefact and
#: :func:`to_detector_frame` cannot compute it from reconciliation fields anyway.
#:
#: ``structuring`` is retained at weight 1.0 but contributes nothing unless a
#: real disclosure threshold is supplied to :func:`to_detector_frame`.
#:
#: These weights are a starting hypothesis, not a validated configuration. With
#: no labels at the deployment target, they cannot be fitted - they have to be
#: agreed with people who audit these flows.
NEITI_RULE_WEIGHTS: dict[str, float] = {
    "dest_gap": 1.0,       # residual survives reconciliation: the core signal
    "orig_closes": 0.0,    # PaySim inversion; does not transfer - see above
    "full_drain": 0.0,     # PaySim artefact; not computable from these fields
    "structuring": 1.0,    # inert until a real threshold is supplied
    "ghost_dest": 3.0,     # strongest transferable signal
    "orphan_dest": 0.25,   # weak and unvalidated; kept low deliberately
}


# ---------------------------------------------------------------------------
# Illustrative records - INVENTED, for demonstration only
# ---------------------------------------------------------------------------

def illustrative_records() -> pd.DataFrame:
    """Three hypothetical reconciliation rows, for exercising the pipeline.

    **These are fabricated.** The operator names are fictional placeholders,
    every amount is invented, and none of it is drawn from the NEITI report or
    any real filing. Real agency and revenue-stream names are used so the shape
    is realistic, but no real entity is described, alleged against, or implied.

    The rows are built to exercise different rule conditions:

    1. **Clean** - both sides agree, counterparty has normal history. Should
       score near zero.
    2. **Surviving residual** - the two sides disagree and the gap is not closed
       by adjustment. Should trigger the destination-gap condition.
    3. **Inert counterparty** - value is declared paid to a counterparty with no
       outflow history whose records never acknowledge receipt. Should trigger
       the ghost conditions and score highest.

    There are no fraud labels for any of this - not here, not in NEITI, not at
    NMDPRA. Scores are illustrative of the mechanism, not evidence of anything.
    """
    return pd.DataFrame([
        {
            "record_id": "ILLUSTRATIVE-001",
            "scenario": "clean reconciliation",
            "period_start": "2023-01-01", "period_end": "2023-03-31",
            "entity_id": "ILL-A", "entity_name": "Illustrative Operator A (fictional)",
            "collecting_agency": "NUPRC", "revenue_stream": "Royalty (Oil)",
            "flow_class": "cash", "currency": "USD",
            "company_declared": 412_500_000.00,
            "government_recorded": 412_500_000.00,
            "adjustment_company": 0.0, "adjustment_government": 0.0,
            "final_company": 412_500_000.00, "final_government": 412_500_000.00,
            "paid_to_designated_account": True,
            "counterparty_has_outflow_history": True,
        },
        {
            "record_id": "ILLUSTRATIVE-002",
            "scenario": "residual survives adjustment",
            "period_start": "2023-01-01", "period_end": "2023-03-31",
            "entity_id": "ILL-B", "entity_name": "Illustrative Operator B (fictional)",
            "collecting_agency": "FIRS", "revenue_stream": "Petroleum Profit Tax",
            "flow_class": "cash", "currency": "USD",
            "company_declared": 188_400_000.00,
            "government_recorded": 171_950_000.00,
            "adjustment_company": -12_000_000.00,
            "adjustment_government": 3_800_000.00,
            "final_company": 176_400_000.00, "final_government": 175_750_000.00,
            "paid_to_designated_account": True,
            "counterparty_has_outflow_history": True,
        },
        {
            "record_id": "ILLUSTRATIVE-003",
            "scenario": "inert counterparty, receipt never acknowledged",
            "period_start": "2023-01-01", "period_end": "2023-03-31",
            "entity_id": "ILL-C", "entity_name": "Illustrative Operator C (fictional)",
            "collecting_agency": "NMDPRA",
            "revenue_stream": "0.5% Midstream and Downstream Gas Infrastructure Fund",
            "flow_class": "cash", "currency": "USD",
            "company_declared": 24_600_000.00,
            "government_recorded": 0.0,
            "adjustment_company": 0.0, "adjustment_government": 0.0,
            "final_company": 24_600_000.00, "final_government": 0.0,
            "paid_to_designated_account": False,
            "counterparty_has_outflow_history": False,
        },
    ]).set_index("record_id")
