# AI-Based Fraud / Ghost Transaction Detection for Energy-Sector Finance

Detecting fraudulent and "ghost" transactions in energy-sector financial flows, with the
detection method developed and validated on labelled synthetic data and designed to run
unsupervised on the real, unlabelled deployment target.

**[Try the live app](https://ghost-transaction-detection-esu.streamlit.app/).** Upload a
PaySim-format CSV, or press *Score the bundled sample* to see a ranked queue straight away.
The sample is fabricated rather than drawn from PaySim and carries no labels, so the app
demonstrates the unlabelled case it is actually built for.

> **Read [LIMITATIONS.md](LIMITATIONS.md) before citing any result from this project.**
> Outputs are investigative leads for human review, not determinations of fraud.

## Status

Method built and evaluated on the synthetic proxy. Transfer to real reconciliation data not yet
attempted.

In place: `src/features.py` as the feature source of truth, alongside `models.py`, `evaluate.py`
and `neiti_adapter.py`; six notebooks (EDA, feature engineering, supervised, unsupervised,
explainability, NEITI mapping); the Streamlit review queue in `app.py`; and the full write-up in
[reports/REPORT.md](reports/REPORT.md).

Headline results, all **synthetic-proxy performance on PaySim**, an upper bound and not a claim
about energy-sector data:

| Track | Result |
|---|---|
| Supervised, artefact-free XGBoost | PR-AUC **0.8619**, recall **0.7811** at precision ≥ 0.90 |
| Ghost-destination rule, no labels used | precision **93.63%**, recall **29.51%** |

The supervised figure is deliberately the lower one. An earlier PR-AUC of 0.9995 came almost
entirely from `is_full_drain`, which encodes the simulator's own generator signature rather than
fraudulent behaviour; removing it and its collinear twin costs 0.1376 PR-AUC. That deletion is
the single most important result in the project; see [LIMITATIONS.md](LIMITATIONS.md) §2 and
`reports/REPORT.md` §3.4.

The label-free ghost-destination result is the most transferable one, because the deployment
target has no labels to train against.

Not done: NMDPRA transfer, and any validation against real energy-sector records.

## The problem

Energy-sector revenue flows pass through a reconciliation chain: operator declarations,
regulator records, remittances to government. Gaps in that chain can be benign (timing,
classification, exchange-rate treatment) or can indicate transactions that never corresponded
to real economic activity. The aim is to rank reconciliation records so that limited
investigative capacity is pointed at the records most worth examining.

## Data sources and their roles

| Source | Role | Labels | Used for |
|---|---|---|---|
| PaySim (Kaggle) | Labelled proxy | Yes | Method development, supervised training, all reported metrics |
| NEITI oil & gas audit reports | Domain grounding | No | Feature design, threat framing, contextual interpretation |
| NMDPRA reconciliation data | Deployment target | No | Unsupervised scoring in production |

PaySim is synthetic mobile-money data. It is not energy-sector data and does not become
energy-sector data by being used here. It is present because it is the only source in this
project with ground truth, which makes honest evaluation possible at all.

NEITI reports are aggregate PDFs. They contain no transaction-level records and no fraud
labels, and are never used to train or score a model.

NMDPRA data is unlabelled, which is why the method must work without labels.

## Approach

1. **Supervised track (PaySim).** Establish that engineered features separate fraud from
   non-fraud, with time-based splits and rare-event metrics.
2. **Unsupervised track (PaySim, labels withheld).** Run anomaly detection blind, then score it
   against the held-back labels. This is the load-bearing experiment: it estimates how well the
   method will do where no labels exist.
3. **Transfer.** Map the validated feature families onto NMDPRA reconciliation records, guided
   by NEITI-documented failure modes.

## Evaluation

Primary metrics are **PR-AUC** and **recall at a fixed precision**. Accuracy is not reported as
a headline figure, because under extreme class imbalance it is uninformative. Splits are time-based
throughout; random splits leak future information and inflate results.

## Repository layout

```
data/raw/           Source data (gitignored)
data/processed/     Derived datasets (gitignored)
models/             Tracked detector the app falls back to
notebooks/          Exploration and narrative
samples/            Fabricated sample the app offers when nothing is uploaded
src/                Importable project code
  features.py       Single source of truth for all feature logic
reports/figures/    Generated figures
METHODOLOGY.md      Working rules for this project
LIMITATIONS.md      Scope, caveats, and what the outputs do not mean
```

## Setup

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

`requirements.txt` is the app's runtime set, pinned because `models/detector.joblib`
is a pickled estimator and those do not reliably unpickle across library versions. To
rerun the notebooks or the tests, install the extras as well:

```bash
pip install -r requirements-dev.txt
```

## Data setup

Source files are not committed. Place them as:

```
data/raw/paysim.csv
data/raw/neiti_oga_2023.pdf
```

## Running the review app

`app.py` is a Streamlit review queue: upload a PaySim-format CSV, score every row, and work down
a ranked list where each alert carries a plain-English "why flagged" reason.

```bash
.venv/Scripts/python.exe -m streamlit run app.py
```

Then open <http://localhost:8501>.

The app expects the PaySim columns: `step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`,
`newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`. `isFraud` is optional; if
present it is used **only** to show retrospective metrics, never for scoring.

What it does:

- Builds features via `src/features.py` on the whole upload, then scores the TRANSFER and
  CASH_OUT rows (the only types carrying labelled fraud).
- Scores with the cached artefact-free XGBoost model, falling back to the rule-based detector if
  no model is cached. `is_full_drain` and `amount_to_oldbalance_ratio` are **excluded**, because on
  PaySim they encode the simulator's generator signature (see `LIMITATIONS.md` §2).
- Explains each alert two ways, switchable in the sidebar: SHAP attributions for the model, or
  the rule's exact condition decomposition, the auditor-verifiable path.
- Slider for queue depth `k`. In deployment this is a capacity decision, not a metric one.

The app looks for a detector in two places, in order:

1. `data/processed/models/ablated_models_v2.joblib`, the full cache produced by notebook 05.
   It holds every fitted model and is gitignored, so it exists only on a machine that has run
   the notebook.
2. `models/detector.joblib`, the tracked XGBoost-only export. Regenerate it with
   `python -m src.export_detector`.

Both hold the same fitted XGBoost, so a local run and a deployed one score identically. With
neither present the app runs rule-only, which needs no fitting at all.

Flags are investigative leads, not verdicts, and the app states this on screen.

## Deployment

The live instance runs at
[ghost-transaction-detection-esu.streamlit.app](https://ghost-transaction-detection-esu.streamlit.app/).

The app deploys to [Streamlit Community Cloud](https://share.streamlit.io) straight from this
repository: point it at `main` and `app.py`, and it installs `requirements.txt` and serves the
review queue. `models/detector.joblib` is tracked precisely so a hosted copy runs the real
detector rather than falling back to the rule. Set the Python version to 3.12 in the advanced
settings, because the detector is a pickled estimator and a different interpreter resolves
different wheels.

One caveat worth knowing before sharing a link. Feature building is vectorised but holds the
whole upload in memory, and the app accepts files up to Streamlit's 200 MB default. A hosted
instance on a free tier has far less headroom than a workstation, so a large upload can exhaust
it. Lower `MAX_ROWS` in `app.py` if the deployed copy needs a hard ceiling.

## Conventions

- Feature logic lives in `src/features.py` and is imported, never copy-pasted into notebooks.
- Time-based splits only.
- No real or sensitive data in commits.
- Model output language is "flagged for review", never "fraudulent".

## Related project

[ghost-txn-dbt](https://github.com/ediomoesu445-glitch/ghost-txn-dbt) is the data-engineering
side of the same problem: a dbt + DuckDB pipeline that turns the PaySim transactions into tested
staging, feature and review-queue tables. Its [hosted dbt docs](https://ediomoesu445-glitch.github.io/ghost-txn-dbt/)
show every model, column and test, with the lineage graph.

## License

Released under the MIT License. See [LICENSE](LICENSE).
