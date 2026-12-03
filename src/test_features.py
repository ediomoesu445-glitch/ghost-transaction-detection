"""Tests for the balance-error arithmetic in features.py.

The two residuals are the load-bearing features of this project, and they are
easy to get subtly wrong: the origin side subtracts the amount, the destination
side adds it. A sign slip would still produce plausible-looking distributions
and would quietly destroy the signal. Hence a hand-computed example.

Run from the project root:

    .venv/Scripts/python.exe -m pytest src/ -v
"""

import numpy as np
import pandas as pd
import pytest

from features import (
    BALANCE_TOL,
    add_balance_errors,
    build_features,
    structuring_score,
)


@pytest.fixture
def tiny() -> pd.DataFrame:
    """Four hand-built transactions with residuals worked out by hand.

    row 0  clean            both sides reconcile exactly
    row 1  origin stale     origin balance not debited -> origin residual -200
    row 2  dest never credited  destination ignores the money -> dest residual +200
    row 3  full drain       account emptied to the cent, both sides reconcile
    """
    return pd.DataFrame(
        {
            "step": [1, 1, 2, 3],
            "type": ["TRANSFER", "TRANSFER", "TRANSFER", "CASH_OUT"],
            "amount": [200.0, 200.0, 200.0, 500.0],
            "nameOrig": ["C1", "C2", "C3", "C4"],
            "oldbalanceOrg": [1000.0, 1000.0, 1000.0, 500.0],
            "newbalanceOrig": [800.0, 1000.0, 800.0, 0.0],
            "nameDest": ["C9", "C9", "C8", "C7"],
            "oldbalanceDest": [500.0, 500.0, 0.0, 300.0],
            "newbalanceDest": [700.0, 700.0, 0.0, 800.0],
            "isFraud": [0, 0, 1, 1],
            "isFlaggedFraud": [0, 0, 0, 0],
        }
    )


def test_balance_error_math(tiny):
    """errorBalanceOrig = old - amount - new; errorBalanceDest = old + amount - new."""
    out = add_balance_errors(tiny)

    # Origin side: 1000 - 200 - 800 = 0 | 1000 - 200 - 1000 = -200
    #              1000 - 200 - 800 = 0 |  500 - 500 -    0 = 0
    expected_orig = np.array([0.0, -200.0, 0.0, 0.0])
    # Dest side:    500 + 200 - 700 = 0 |  500 + 200 - 700 = 0
    #                 0 + 200 -   0 = 200 | 300 + 500 - 800 = 0
    expected_dest = np.array([0.0, 0.0, 200.0, 0.0])

    np.testing.assert_allclose(out["errorBalanceOrig"].to_numpy(), expected_orig)
    np.testing.assert_allclose(out["errorBalanceDest"].to_numpy(), expected_dest)


def test_signs_are_not_interchangeable(tiny):
    """Guard the sign convention itself.

    A stale origin balance must give a NEGATIVE origin residual (money left the
    account on paper but the balance still shows it), while an uncredited
    destination must give a POSITIVE one. If these ever agree in sign, the
    formulas have been transposed.
    """
    out = add_balance_errors(tiny)
    assert out.loc[1, "errorBalanceOrig"] < 0
    assert out.loc[2, "errorBalanceDest"] > 0


def test_reconciliation_flags(tiny):
    out = add_balance_errors(tiny)
    assert out["origReconciles"].tolist() == [True, False, True, True]
    assert out["destReconciles"].tolist() == [True, True, False, True]


def test_build_features_matches_direct_math(tiny):
    """The matrix builder must not drift from add_balance_errors."""
    direct = add_balance_errors(tiny)
    X = build_features(tiny)
    for col in ("errorBalanceOrig", "errorBalanceDest"):
        np.testing.assert_allclose(X[col].to_numpy(), direct[col].to_numpy())


def test_full_drain_and_ratio(tiny):
    X = build_features(tiny)
    # Only row 3 takes the entire opening balance and leaves nothing.
    assert X["is_full_drain"].tolist() == [False, False, False, True]
    np.testing.assert_allclose(
        X["amount_to_oldbalance_ratio"].to_numpy(),
        np.array([0.2, 0.2, 0.2, 1.0]),
    )


def test_ratio_is_nan_without_opening_balance():
    """No opening balance means the ratio is undefined, not zero."""
    df = pd.DataFrame(
        {
            "step": [1], "type": ["TRANSFER"], "amount": [100.0],
            "nameOrig": ["C1"], "oldbalanceOrg": [0.0], "newbalanceOrig": [0.0],
            "nameDest": ["C2"], "oldbalanceDest": [0.0], "newbalanceDest": [0.0],
        }
    )
    assert np.isnan(build_features(df)["amount_to_oldbalance_ratio"].iloc[0])


def test_raw_identifiers_are_dropped(tiny):
    """Account names must not survive into the feature matrix."""
    X = build_features(tiny)
    assert "nameOrig" not in X.columns
    assert "nameDest" not in X.columns
    # ...but the features that needed them were still built.
    assert "dest_orphan_flag" in X.columns
    assert "velocity_24h_count" in X.columns


def test_structuring_is_asymmetric_about_the_threshold():
    """Just under the threshold scores high; at or over it scores zero."""
    amounts = pd.Series([100_000.0, 180_000.0, 199_999.0, 200_000.0, 250_000.0])
    s = structuring_score(amounts, threshold=200_000.0, band=0.10)

    assert s.iloc[0] == 0.0                  # far below the band
    assert s.iloc[1] == pytest.approx(0.0)   # exactly at the band's lower edge
    assert s.iloc[2] > 0.99                  # parked just under
    assert s.iloc[3] == 0.0                  # at the threshold: gets reported
    assert s.iloc[4] == 0.0                  # over it: nothing to avoid


def test_velocity_is_causal_and_per_origin():
    """A row may never see its own future, and counts must not cross accounts."""
    df = pd.DataFrame(
        {
            "step": [1, 1, 2, 40, 1],
            "type": ["TRANSFER"] * 5,
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
            "nameOrig": ["C1", "C1", "C1", "C1", "C2"],
            "oldbalanceOrg": [100.0] * 5,
            "newbalanceOrig": [90.0] * 5,
            "nameDest": ["C9"] * 5,
            "oldbalanceDest": [0.0] * 5,
            "newbalanceDest": [0.0] * 5,
        }
    )
    X = build_features(df)

    # 1-hour window == same step only. C1 has two rows at step 1: the first
    # sees only itself, the second sees both. The future never leaks backwards.
    assert X["velocity_1h_count"].tolist() == [1, 2, 1, 1, 1]
    np.testing.assert_allclose(
        X["velocity_1h_sum"].to_numpy(), [10.0, 30.0, 30.0, 40.0, 50.0]
    )

    # 24-hour window: C1's step-2 row also picks up both step-1 rows. Its
    # step-40 row is outside the window and stands alone. C2 is untouched by
    # C1's activity.
    assert X["velocity_24h_count"].tolist() == [1, 2, 3, 1, 1]
    np.testing.assert_allclose(
        X["velocity_24h_sum"].to_numpy(), [10.0, 30.0, 60.0, 40.0, 50.0]
    )


def test_type_one_hots(tiny):
    X = build_features(tiny)
    assert X["is_type_TRANSFER"].tolist() == [True, True, True, False]
    assert X["is_type_CASH_OUT"].tolist() == [False, False, False, True]


def test_tolerance_treats_sub_cent_noise_as_reconciled():
    """Float noise below BALANCE_TOL must not read as a reconciliation gap."""
    df = pd.DataFrame(
        {
            "step": [1], "type": ["TRANSFER"], "amount": [200.0],
            "nameOrig": ["C1"], "oldbalanceOrg": [1000.0],
            "newbalanceOrig": [800.0 + BALANCE_TOL / 2],
            "nameDest": ["C2"], "oldbalanceDest": [0.0], "newbalanceDest": [200.0],
        }
    )
    assert bool(add_balance_errors(df)["origReconciles"].iloc[0]) is True
