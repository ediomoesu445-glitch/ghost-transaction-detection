"""Generate the fabricated sample transaction file the app ships with.

Nothing here comes from PaySim. Every row is invented, so the file carries no
Kaggle licensing question and no real records, and it is small enough to track.
What it reproduces is the *shape* PaySim has in feature space, because a sample
with no structure would make the detector look broken:

* A reconciliation residual on one side but not the other. The payer's books
  close (``errorBalanceOrig`` is 0) while the destination never records the
  receipt (``errorBalanceDest`` equals the amount). Notebook 01 measures that
  asymmetry as the single strongest honest signal.
* Inert destination accounts that receive value, never originate, and whose
  balance never moves, which is what ``ghost_destinations`` looks for.
* Amounts parked just under the 200,000 reporting threshold.
* Bursts from one originator inside an hour, so the velocity windows fire.

Deliberately, some ordinary rows share each of those traits. If only the
anomalous rows ever looked unusual the queue would be a single block of
identical reasons, which is not what a reviewer meets in practice.

**No `isFraud` column.** The retrospective metrics panel stays hidden, which is
the honest outcome: a PR-AUC computed against anomalies that were planted here
would measure this generator, not the method, and it would sit on a public page
next to the real 0.8619. It also matches the deployment case the project is
built for, where no labels exist.

Run from the project root:

    .venv/Scripts/python.exe -m src.make_sample
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "samples" / "sample_transactions.csv"

SEED = 20260101
N_ROWS = 4_000
N_STEPS = 240

#: Matches features.DEFAULT_STRUCTURING_THRESHOLD. Amounts are parked below it.
THRESHOLD = 200_000.0

COLUMNS = [
    "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest",
]

#: Roughly PaySim's mix. Only TRANSFER and CASH_OUT are in scope for scoring,
#: so the rest exist to give the "out of scope" count something to report.
TYPE_MIX = {
    "PAYMENT": 0.33,
    "CASH_OUT": 0.34,
    "CASH_IN": 0.22,
    "TRANSFER": 0.09,
    "DEBIT": 0.02,
}


def _money(rng: np.random.Generator, n: int) -> np.ndarray:
    """Heavy-tailed amounts, rounded to the cent."""
    return np.round(rng.lognormal(mean=9.6, sigma=1.5, size=n), 2)


def build(rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict] = []

    def orig_name() -> str:
        return f"C{rng.integers(10**8, 10**9)}"

    # Destinations are drawn from fixed pools so that "never originates" and
    # "balance never moves" are properties of an account across the whole file,
    # not of one row. ghost_destinations aggregates per account.
    active_dests = [f"C{rng.integers(10**8, 10**9)}" for _ in range(220)]
    inert_dests = [f"C{rng.integers(10**8, 10**9)}" for _ in range(90)]
    shell_dests = [f"C{rng.integers(10**8, 10**9)}" for _ in range(40)]
    merchants = [f"M{rng.integers(10**8, 10**9)}" for _ in range(300)]

    types = rng.choice(list(TYPE_MIX), size=N_ROWS, p=list(TYPE_MIX.values()))
    steps = np.sort(rng.integers(1, N_STEPS + 1, size=N_ROWS))

    # Originators who move several times inside one hour, so velocity fires.
    # Each is pinned to a home step: without that the rows scatter across the
    # whole file and the velocity windows never see more than one movement.
    burst_origs = [orig_name() for _ in range(25)]
    burst_home = {name: int(rng.integers(1, N_STEPS + 1)) for name in burst_origs}

    for i in range(N_ROWS):
        ttype = str(types[i])
        step = int(steps[i])
        amount = float(_money(rng, 1)[0])

        # ~6% of amounts sit in the band just under the reporting threshold.
        if rng.random() < 0.06:
            amount = round(float(rng.uniform(THRESHOLD * 0.91, THRESHOLD - 1)), 2)

        if rng.random() < 0.10:
            name_orig = str(rng.choice(burst_origs))
            # Same hour, or the next one, so both windows have something to see.
            step = min(burst_home[name_orig] + int(rng.integers(0, 2)), N_STEPS)
        else:
            name_orig = orig_name()

        if ttype == "PAYMENT":
            # Merchant destinations, balances not tracked. Out of scope.
            old_org = round(float(rng.uniform(0, 250_000)), 2)
            rows.append(dict(
                step=step, type=ttype, amount=amount, nameOrig=name_orig,
                oldbalanceOrg=old_org,
                newbalanceOrig=round(max(old_org - amount, 0.0), 2),
                nameDest=str(rng.choice(merchants)),
                oldbalanceDest=0.0, newbalanceDest=0.0))
            continue

        if ttype == "CASH_IN":
            old_org = round(float(rng.uniform(0, 200_000)), 2)
            rows.append(dict(
                step=step, type=ttype, amount=amount, nameOrig=name_orig,
                oldbalanceOrg=old_org,
                newbalanceOrig=round(old_org + amount, 2),
                nameDest=str(rng.choice(active_dests)),
                oldbalanceDest=round(float(rng.uniform(0, 500_000)), 2),
                newbalanceDest=round(float(rng.uniform(0, 500_000)), 2)))
            continue

        if ttype == "DEBIT":
            old_org = round(float(rng.uniform(0, 40_000)), 2)
            amount = round(min(amount, max(old_org, 1.0)), 2)
            rows.append(dict(
                step=step, type=ttype, amount=amount, nameOrig=name_orig,
                oldbalanceOrg=old_org,
                newbalanceOrig=round(old_org - amount, 2),
                nameDest=str(rng.choice(active_dests)),
                oldbalanceDest=0.0, newbalanceDest=0.0))
            continue

        # ---- In scope: TRANSFER and CASH_OUT ---------------------------
        anomalous = rng.random() < 0.025

        if anomalous:
            # Payer's books close exactly and the account is swept to nil,
            # while the destination never acknowledges the funds.
            old_org = amount
            new_org = 0.0
            dest = str(rng.choice(shell_dests))
            old_dest = new_dest = 0.0
        else:
            roll = rng.random()
            if roll < 0.68:
                # The commonest ordinary record: balances simply not carried,
                # which leaves a residual of -amount on the payer's side.
                old_org = new_org = 0.0
            elif roll < 0.90:
                # Balances present and slightly out, as ordinary records are.
                old_org = round(amount + float(rng.uniform(500, 400_000)), 2)
                new_org = round(old_org - amount
                                + float(rng.normal(0, 180)), 2)
            else:
                # Ordinary records whose payer side does reconcile. These are
                # the plausible false positives a reviewer has to rule out.
                old_org = round(amount + float(rng.uniform(0, 300_000)), 2)
                new_org = round(old_org - amount, 2)

            if rng.random() < 0.22:
                # Paid into an account that never moves: ghost by the
                # definition, ordinary by intent.
                dest = str(rng.choice(inert_dests))
                old_dest = new_dest = 0.0
            else:
                dest = str(rng.choice(active_dests))
                old_dest = round(float(rng.uniform(0, 900_000)), 2)
                new_dest = round(old_dest + amount, 2)

        rows.append(dict(
            step=step, type=ttype, amount=amount, nameOrig=name_orig,
            oldbalanceOrg=round(old_org, 2), newbalanceOrig=round(new_org, 2),
            nameDest=dest,
            oldbalanceDest=round(old_dest, 2),
            newbalanceDest=round(new_dest, 2)))

    # Pinning the bursts moved those rows off the sorted step sequence, so
    # restore chronological order. Feature building does not require it, but a
    # transaction file that is not in time order looks wrong to a reader.
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out.sort_values("step", kind="stable").reset_index(drop=True)


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = build(rng)

    TARGET.parent.mkdir(exist_ok=True)
    df.to_csv(TARGET, index=False, lineterminator="\n")

    in_scope = df["type"].isin(["TRANSFER", "CASH_OUT"]).sum()
    print(f"wrote {TARGET.relative_to(ROOT)}")
    print(f"  rows      {len(df):,}")
    print(f"  in scope  {in_scope:,}")
    print(f"  steps     {df.step.min()} to {df.step.max()}")
    print(f"  size      {TARGET.stat().st_size / 1024:.0f} KB")
    print(f"  columns   {', '.join(df.columns)}")


if __name__ == "__main__":
    main()
