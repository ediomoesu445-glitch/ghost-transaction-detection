"""Feature logic for ghost / fraudulent transaction detection.

This module is the single source of truth for every derived column in the
project. Notebooks and scripts import from here; they never redefine a
transformation locally. See METHODOLOGY.md.

Nothing here fits a model or reads a label. Every feature describes a
transaction, so it runs unchanged on unlabelled data - which is the situation at
the real deployment target (NMDPRA reconciliation records).

Each feature carries a comment naming its oil-and-gas reconciliation analogue.
That mapping is the whole reason PaySim is being used: the point is not to
detect mobile-money fraud, it is to develop signals whose *shape* survives the
move to energy-sector revenue flows. A feature with no plausible analogue is a
feature that will not transfer, however well it scores here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Schema and constants
# ---------------------------------------------------------------------------

# Transaction types that can move value out of an originating account. In
# PaySim, observed fraud is confined to these two; see notebook 01.
FRAUD_PRONE_TYPES: tuple[str, ...] = ("TRANSFER", "CASH_OUT")

# Compact dtypes for loading PaySim. Balances and amounts stay float64 on
# purpose: balances reach ~5.9e10, well past the ~1.7e7 that float32 can
# represent exactly, and the balance-error features are differences of large
# numbers where rounding noise would swamp the signal.
PAYSIM_DTYPES: dict[str, str] = {
    "step": "int16",            # max 743 in the published file
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}

# Tolerance for treating a balance discrepancy as zero. Amounts are given to two
# decimals, so anything under a hundredth of a currency unit is rounding noise.
BALANCE_TOL: float = 0.01

# Default reporting threshold for the structuring feature. 200,000 is PaySim's
# own internal transfer limit (the value its isFlaggedFraud rule keys on), which
# makes it the defensible default here. For NMDPRA work this MUST be replaced
# with the real disclosure or approval threshold in force - the feature is only
# meaningful when the threshold is one an actor has a motive to stay under.
DEFAULT_STRUCTURING_THRESHOLD: float = 200_000.0

# Width of the "just below" band, as a fraction of the threshold. 0.10 means an
# amount at 90% of the threshold scores 0 and one exactly at it scores 1.
DEFAULT_STRUCTURING_BAND: float = 0.10

# Columns the model may consume. Kept explicit so that `step` (the time-split
# key) and any label column can travel in the same frame without ever being
# mistaken for predictors.
FEATURE_COLUMNS: tuple[str, ...] = (
    "amount",
    "errorBalanceOrig",
    "errorBalanceDest",
    "amount_to_oldbalance_ratio",
    "is_full_drain",
    "structuring_score",
    "dest_orphan_flag",
    "dest_is_ghost",
    "velocity_1h_count",
    "velocity_1h_sum",
    "velocity_24h_count",
    "velocity_24h_sum",
    "is_type_TRANSFER",
    "is_type_CASH_OUT",
)

LABEL_COLUMNS: tuple[str, ...] = ("isFraud", "isFlaggedFraud")


def load_paysim(path, dtypes: dict[str, str] | None = None) -> pd.DataFrame:
    """Load the PaySim CSV with explicit compact dtypes.

    Passing dtypes up front avoids the type inference pass and the transient
    memory spike that comes with it.
    """
    return pd.read_csv(path, dtype=dtypes or PAYSIM_DTYPES)


# ---------------------------------------------------------------------------
# Reconciliation error features
# ---------------------------------------------------------------------------

def add_balance_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Add double-entry reconciliation residuals.

    For a transaction recorded consistently, the ledger closes on both sides:

        errorBalanceOrig = oldbalanceOrg  - amount - newbalanceOrig
        errorBalanceDest = oldbalanceDest + amount - newbalanceDest

    Both should be zero. A non-zero residual means the stated amount does not
    reconcile with the stated balance change - the record claims a movement the
    balances do not account for.
    """
    out = df.copy()
    out["errorBalanceOrig"] = (
        out["oldbalanceOrg"] - out["amount"] - out["newbalanceOrig"]
    )
    out["errorBalanceDest"] = (
        out["oldbalanceDest"] + out["amount"] - out["newbalanceDest"]
    )
    out["origReconciles"] = out["errorBalanceOrig"].abs() < BALANCE_TOL
    out["destReconciles"] = out["errorBalanceDest"].abs() < BALANCE_TOL
    return out


def add_drain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features describing how completely an account is emptied."""
    out = df.copy()
    out["drainRatio"] = (
        out["amount"] / out["oldbalanceOrg"].where(out["oldbalanceOrg"] > 0)
    )
    out["fullDrain"] = (
        (out["oldbalanceOrg"] > 0)
        & ((out["oldbalanceOrg"] - out["amount"]).abs() < BALANCE_TOL)
        & (out["newbalanceOrig"].abs() < BALANCE_TOL)
    )
    out["origEmptied"] = out["newbalanceOrig"].abs() < BALANCE_TOL
    return out


# ---------------------------------------------------------------------------
# Ghost / orphan destination features
# ---------------------------------------------------------------------------

def add_account_kinds(df: pd.DataFrame) -> pd.DataFrame:
    """Tag the account class encoded in the PaySim name prefixes.

    A leading C is a customer account, M a merchant. Merchants never originate
    transactions in PaySim, so they must be excluded from any "receives but
    never sends" test or the test degenerates.
    """
    out = df.copy()
    out["origKind"] = out["nameOrig"].str[0]
    out["destKind"] = out["nameDest"].str[0]
    return out


def add_destination_inertness(df: pd.DataFrame) -> pd.DataFrame:
    """Flag transactions whose destination absorbs funds without recording them."""
    out = df.copy()
    out["destInert"] = (
        (out["amount"] > 0)
        & (out["oldbalanceDest"].abs() < BALANCE_TOL)
        & (out["newbalanceDest"].abs() < BALANCE_TOL)
    )
    return out


def orphan_destinations(df: pd.DataFrame) -> pd.Index:
    """Destination accounts with no outflow history at all.

    "No legitimate outflow history" operationalised literally: the account
    receives value and is never once observed sending any.

    On PaySim this is close to universal (~99.9% of destinations), because the
    simulator draws originators and destinations from populations that barely
    overlap and merchant accounts never originate. It is retained because the
    concept is the right one for real data, but see notebook 01: on PaySim it
    has essentially no discriminative power on its own. `ghost_destinations`
    is the variant that works.
    """
    senders = pd.Index(df["nameOrig"].unique())
    receivers = pd.Index(df["nameDest"].unique())
    return receivers.difference(senders)


def ghost_destinations(
    df: pd.DataFrame,
    types: tuple[str, ...] = FRAUD_PRONE_TYPES,
    dest_kind: str = "C",
) -> pd.Index:
    """Identify ghost destination accounts.

    A ghost account receives value yet shows no sign of being a real economic
    participant: it never originates a transaction, and its recorded balance
    never moves despite funds arriving.

    Merchant destinations are excluded, since merchants never originate in
    PaySim and would otherwise dominate the result for a structural reason
    rather than a behavioural one.

    Uses no labels, so it transfers directly to unlabelled reconciliation data.
    """
    sub = df[df["type"].isin(types)]
    sub = sub[sub["nameDest"].str[0] == dest_kind]

    ever_moved = (
        (sub["oldbalanceDest"] != 0) | (sub["newbalanceDest"] != 0)
    ).groupby(sub["nameDest"], observed=True).any()

    inert = ever_moved[~ever_moved].index
    senders = pd.Index(df["nameOrig"].unique())
    return pd.Index(inert).difference(senders)


def add_ghost_flag(
    df: pd.DataFrame,
    types: tuple[str, ...] = FRAUD_PRONE_TYPES,
    dest_kind: str = "C",
) -> pd.DataFrame:
    """Add destIsGhost, marking transactions paid into a ghost account."""
    ghosts = ghost_destinations(df, types=types, dest_kind=dest_kind)
    out = df.copy()
    out["destIsGhost"] = out["nameDest"].isin(ghosts)
    return out


# ---------------------------------------------------------------------------
# Structuring
# ---------------------------------------------------------------------------

def structuring_score(
    amount: pd.Series,
    threshold: float = DEFAULT_STRUCTURING_THRESHOLD,
    band: float = DEFAULT_STRUCTURING_BAND,
) -> pd.Series:
    """Score how suspiciously close an amount sits *below* a reporting threshold.

    Returns 1.0 for an amount sitting exactly at the threshold, falling
    linearly to 0.0 at ``threshold * (1 - band)``, and 0.0 both for anything
    further below and for anything at or above the threshold.

    The asymmetry is the entire point. An amount over the threshold gets
    reported and is not evidence of avoidance; an amount deliberately parked
    just under it is. A symmetric "distance from threshold" feature would
    conflate the two and learn nothing.
    """
    a = pd.to_numeric(amount, errors="coerce").astype("float64")
    lower = threshold * (1.0 - band)
    width = threshold - lower

    score = (a - lower) / width          # 0 at the band's lower edge, 1 at the threshold
    score = score.clip(lower=0.0, upper=1.0)
    score = score.where(a < threshold, 0.0)   # at or above the threshold: not avoidance
    return score.fillna(0.0)


# ---------------------------------------------------------------------------
# Velocity
# ---------------------------------------------------------------------------

def _rolling_origin_stats(
    codes: np.ndarray,
    step: np.ndarray,
    amount: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-origin rolling count and sum over a backward window of `window` steps.

    Vectorised, and deliberately not a groupby: PaySim has ~6.35M distinct
    originators, so any per-group Python call is hopeless. Instead the
    (origin, step) pair is packed into a single sortable integer key, and the
    window's lower bound is found with one binary search per row.

    The window is inclusive of the current row and looks back ``window - 1``
    further steps. It is strictly causal: only rows at or before the current
    row in (origin, step, file-order) are counted, so a transaction can never
    see its own future. That matters because METHODOLOGY.md mandates time-based
    splits, and a leaky velocity feature would defeat them regardless of how
    the split is drawn.
    """
    step = step.astype(np.int64, copy=False)
    codes = codes.astype(np.int64, copy=False)

    # Pack (origin, step) into one monotonic key. Multiplier must exceed the
    # step range so keys never collide across originators.
    span = int(step.max()) + window + 2
    key = codes * span + step

    order = np.argsort(key, kind="stable")   # stable => ties keep file order
    key_sorted = key[order]
    csum = np.concatenate(([0.0], np.cumsum(amount[order].astype("float64"))))

    # Each row's own position in the sorted order.
    pos = np.empty(key.shape[0], dtype=np.int64)
    pos[order] = np.arange(key.shape[0], dtype=np.int64)

    # Lower edge of the window, clamped so it cannot spill into the previous
    # originator's key range.
    lo_step = np.maximum(step - window + 1, 0)
    left = np.searchsorted(key_sorted, codes * span + lo_step, side="left")

    count = (pos - left + 1).astype(np.int32)
    total = csum[pos + 1] - csum[left]
    return count, total


def add_velocity_features(
    df: pd.DataFrame,
    windows: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Add per-origin rolling transaction count and value for each window.

    ``windows`` maps a column suffix to a width in steps. PaySim's ``step`` is
    one hour, so the defaults are a 1-hour and a 24-hour look-back.
    """
    windows = windows or {"1h": 1, "24h": 24}
    codes, _ = pd.factorize(df["nameOrig"], sort=False)
    step = df["step"].to_numpy()
    amount = df["amount"].to_numpy()

    out = df.copy()
    for label, width in windows.items():
        count, total = _rolling_origin_stats(codes, step, amount, width)
        out[f"velocity_{label}_count"] = count
        out[f"velocity_{label}_sum"] = total
    return out


# ---------------------------------------------------------------------------
# The feature matrix
# ---------------------------------------------------------------------------

def build_features(
    df: pd.DataFrame,
    structuring_threshold: float = DEFAULT_STRUCTURING_THRESHOLD,
    structuring_band: float = DEFAULT_STRUCTURING_BAND,
    velocity_windows: dict[str, int] | None = None,
    keep_labels: bool = True,
    with_ghost: bool = True,
) -> pd.DataFrame:
    """Build the engineered feature matrix for modelling.

    Parameters
    ----------
    df
        Raw transaction frame with the PaySim column names.
    structuring_threshold, structuring_band
        Reporting threshold to test proximity to, and the width of the "just
        below" band as a fraction of it. Configurable because the meaningful
        threshold is jurisdiction- and regime-specific; the PaySim default has
        no authority outside PaySim.
    velocity_windows
        Mapping of suffix to window width in steps. Defaults to 1h and 24h.
    keep_labels
        Pass ``isFraud`` / ``isFlaggedFraud`` through if present, for
        convenience when evaluating. They are excluded from
        ``FEATURE_COLUMNS`` and must never be fed to a model.
    with_ghost
        Compute ``dest_is_ghost``. Requires a full pass over the frame to
        establish account histories.

    Returns
    -------
    DataFrame
        Engineered features, plus ``step`` (the key for time-based splits, not a
        predictor) and optionally the label columns. ``nameOrig`` and
        ``nameDest`` are **dropped**: the account-history features that need
        them are computed first, then the raw identifiers are discarded. They
        are high-cardinality near-unique strings, so a model would memorise
        individual accounts rather than learn transferable behaviour, and
        carrying real account identifiers into a feature store is exactly the
        kind of sensitive-data leak METHODOLOGY.md prohibits.

    Notes
    -----
    Two features are near-constant on PaySim and are built anyway, because the
    deployment target is different in precisely the way that matters:

    * ``dest_orphan_flag`` fires on ~99.9% of PaySim destinations (see notebook
      01). ``dest_is_ghost`` is the discriminative refinement.
    * ``velocity_*`` is ~1 for 99.85% of rows, because 6.34M of PaySim's 6.35M
      originators transact exactly once. Real reconciliation data has recurring
      counterparties, so these features cannot be validated here - but they
      also cannot be omitted from a pipeline meant to run there.
    """
    n = len(df)
    feat: dict[str, np.ndarray | pd.Series] = {}

    # ---- Reconciliation residuals -------------------------------------
    # Oil & gas analogue: the core reconciliation gap NEITI reports document -
    # volume or value declared by an operator against the receipt recorded by
    # the regulator or revenue agency. A non-zero residual is a barrel or a
    # naira that one side says moved and the other side never recorded.
    err_orig = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    err_dest = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    feat["errorBalanceOrig"] = err_orig.to_numpy()
    feat["errorBalanceDest"] = err_dest.to_numpy()

    # ---- Drain features ------------------------------------------------
    # Oil & gas analogue: an account, facility or escrow swept to nil in a
    # single movement. The audit parallel is a revenue account emptied in one
    # transfer just before a reporting cut-off, or a terminal's recorded stock
    # taken to zero by one lifting that leaves no carry-over.
    old_org = df["oldbalanceOrg"].to_numpy()
    amount = df["amount"].to_numpy()
    new_org = df["newbalanceOrig"].to_numpy()

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(old_org > 0, amount / old_org, np.nan)
    # NaN is left in place rather than filled: it means "no opening balance to
    # take a ratio of", which is different from a ratio of zero. XGBoost splits
    # on missingness natively, so encoding it honestly beats inventing a value.
    feat["amount_to_oldbalance_ratio"] = ratio

    feat["is_full_drain"] = (
        (old_org > 0)
        & (np.abs(old_org - amount) < BALANCE_TOL)
        & (np.abs(new_org) < BALANCE_TOL)
    )

    # ---- Structuring ---------------------------------------------------
    # Oil & gas analogue: splitting one payment, lifting or contract award into
    # tranches that each sit just under the value triggering mandatory
    # disclosure, competitive tender, or board and ministerial approval. The
    # amount is legitimate; the choice to keep it a hair under the line is the
    # signal.
    feat["structuring_score"] = structuring_score(
        df["amount"], threshold=structuring_threshold, band=structuring_band
    ).to_numpy()

    # ---- Destination history (needs nameDest - computed before the drop) ---
    # Oil & gas analogue: a payee, vendor or trading counterparty that receives
    # revenue but shows no operational footprint - no outgoing settlements, no
    # onward remittance, no evidence of being a going concern. The shell
    # intermediary that appears only on the receiving side of the ledger.
    orphans = orphan_destinations(df)
    feat["dest_orphan_flag"] = df["nameDest"].isin(orphans).to_numpy()

    if with_ghost:
        # Refined variant from notebook 01: receives funds, never originates,
        # and its recorded balance never moves. Analogue: a counterparty that
        # is paid but whose own books never acknowledge the receipt.
        ghosts = ghost_destinations(df)
        feat["dest_is_ghost"] = df["nameDest"].isin(ghosts).to_numpy()
    else:
        feat["dest_is_ghost"] = np.zeros(n, dtype=bool)

    # ---- Velocity (needs nameOrig - computed before the drop) -------------
    # Oil & gas analogue: bursts of activity from one entity inside a short
    # window - several liftings, transfers or invoices from the same operator
    # clustered just before a reporting deadline or an audit cut-off. Pace and
    # concentration, not size, is what these capture.
    windows = velocity_windows or {"1h": 1, "24h": 24}
    codes, _ = pd.factorize(df["nameOrig"], sort=False)
    step_arr = df["step"].to_numpy()
    for label, width in windows.items():
        count, total = _rolling_origin_stats(codes, step_arr, amount, width)
        feat[f"velocity_{label}_count"] = count
        feat[f"velocity_{label}_sum"] = total

    # ---- Transaction type one-hots ---------------------------------------
    # Oil & gas analogue: the movement class - domestic crude allocation versus
    # export lifting versus cash call versus royalty settlement. Only the value
    # -moving classes can hide a ghost payment, which is why just these two are
    # encoded rather than the full set: PAYMENT, DEBIT and CASH_IN carry no
    # labelled fraud at all (notebook 01) and would add width with no signal.
    type_str = df["type"].astype("string")
    feat["is_type_TRANSFER"] = (type_str == "TRANSFER").to_numpy()
    feat["is_type_CASH_OUT"] = (type_str == "CASH_OUT").to_numpy()

    # ---- Assemble --------------------------------------------------------
    feat["amount"] = amount
    X = pd.DataFrame(feat, index=df.index)

    # step is carried for time-based splitting only - it is the split key, not
    # a predictor, and is excluded from FEATURE_COLUMNS.
    X["step"] = df["step"].to_numpy()

    if keep_labels:
        for col in LABEL_COLUMNS:
            if col in df.columns:
                X[col] = df[col].to_numpy()

    # nameOrig / nameDest are deliberately absent: every feature that needed
    # them has already been built above.
    ordered = [c for c in FEATURE_COLUMNS if c in X.columns]
    tail = [c for c in X.columns if c not in ordered]
    return X[ordered + tail]
