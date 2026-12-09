# Methodology

Project guidance for AI-Based Fraud / Ghost Transaction Detection for Energy-Sector Finance.

## Project context

The goal is a detection method for fraudulent and "ghost" transactions in energy-sector
financial flows. Three data sources play three distinct roles, and conflating them is the
single most damaging mistake this project can make.

**PaySim (Kaggle synthetic transactions): labelled proxy.**
Used to develop and validate the detection method. It is synthetic mobile-money data, not
energy-sector data. It carries ground-truth fraud labels, which makes it the only source
where supervised training and honest evaluation are possible. Every performance number this
project reports comes from here, and every such number must be described as synthetic-proxy
performance.

**NEITI Nigerian oil & gas audit reports: domain grounding only.**
Aggregate figures published in PDF form. There are no transaction-level records and no fraud
labels. NEITI is used to justify which behaviours are worth detecting (unremitted revenue,
under-reported liftings, reconciliation gaps between operator and regulator figures) and to
shape feature design. It is never a training set, never a test set, and never a source of
labels. Do not compute model metrics against NEITI data.

**NMDPRA reconciliation data: the real deployment target.**
Unlabelled. This is where the method actually has to work. Because no labels will exist at
deployment time, the method must also function unsupervised: anomaly scoring and ranking that
do not depend on a fraud column existing. Treat the supervised PaySim path as a way to
validate that the unsupervised signals are picking up real structure, not as the final product.

## Rules

**Never headline accuracy.** Fraud is a rare-event problem; a model that predicts "not fraud"
for everything scores above 99% accuracy and is worthless. Report PR-AUC and recall at a fixed
precision as the primary metrics. Accuracy may appear in a table for completeness, never in a
summary, abstract, headline, or plot title.

**All feature logic lives in `src/features.py`.** Notebooks and scripts import from it; they do
not redefine it. Never copy-paste a transformation from `src/features.py` into a notebook cell,
and never let a notebook cell become the source of truth for a feature. If a feature needs to
change, change it in `src/features.py` so every consumer picks up the change at once. This is
what keeps training and scoring from silently drifting apart.

**Use time-based train/test splits.** Split chronologically: train on earlier periods, test on
later ones. Random or stratified splits leak future information into training and inflate every
metric. PaySim has a `step` column (hours since simulation start), so split on it. Any real
reconciliation data must be split on its own transaction or period date.

**Model outputs are investigative leads, not verdicts.** The system ranks transactions for human
review. It does not determine that fraud occurred and it does not accuse any operator, entity,
or individual. Language in code, notebooks, plots, and reports must reflect this: "flagged for
review", "anomaly score", "priority rank", not "fraudulent", "guilty", "confirmed".

**Keep sensitive and real data out of commits.** `data/` is gitignored in full. Never commit raw
or processed datasets, extracts, credentials, or any real reconciliation records. Do not paste
real records into notebooks, markdown, or commit messages. When an example is needed, use a
synthetic or fabricated row.

## Layout

```
data/raw/          source data, never edited in place, never committed
data/processed/    derived datasets, never committed
notebooks/         exploration and narrative; import from src/, define nothing reusable
src/               importable project code; features.py is the feature source of truth
reports/figures/   generated figures
```
