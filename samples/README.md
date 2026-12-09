# Sample data

`sample_transactions.csv` exists so the deployed app has something to score. A
visitor who lands on an empty file uploader with no PaySim-format CSV to hand
can press **Score the bundled sample** and see a real ranked queue.

## It is fabricated, not PaySim

Every row is invented by `src/make_sample.py`, which is seeded and reproducible:

```bash
python -m src.make_sample
```

No row is copied or derived from PaySim. That keeps the Kaggle licence out of
the question and keeps the repository free of datasets, per `METHODOLOGY.md`.

What the generator does reproduce is the *shape* PaySim has in feature space,
because a sample with no structure would make the detector look broken:

- a reconciliation residual on one side of the ledger but not the other, which
  notebook 01 measures as the strongest honest signal
- inert destination accounts that receive value, never originate, and whose
  balance never moves, which is what `ghost_destinations` looks for
- amounts parked just under the 200,000 reporting threshold
- bursts from a single originator inside an hour, so the velocity windows fire

Ordinary rows deliberately share each of those traits too. If only the
anomalous rows ever looked unusual, the queue would be one block of identical
reasons, which is not what a reviewer meets in practice.

## There is no `isFraud` column

This is deliberate, and it has two reasons.

A PR-AUC computed against anomalies planted by the generator would measure the
generator, not the method. Published next to the real figure of 0.8619 it would
be actively misleading, and the app would display it with the same confidence
it displays a genuine result.

It is also the honest demonstration. The deployment target carries no labels,
which is the constraint the whole method is built around. Scoring an unlabelled
file is the real task, not a reduced version of it.

The consequence is that the retrospective metrics panel stays hidden when the
sample is scored. That panel appears only when an upload happens to carry
labels. To exercise it, score a labelled PaySim extract of your own.
