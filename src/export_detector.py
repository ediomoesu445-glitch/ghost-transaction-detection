"""Repackage the notebook-05 model cache into the small file the app ships with.

Notebook 05 writes every fitted model to ``data/processed/models/``, which is
gitignored and about 8.7 MB. A deployed copy of the app needs only the
artefact-free XGBoost detector and its operating point, which compresses to
roughly 340 KB and is small enough to track.

The tuple shape written here matches what notebook 05 writes, so
``app.load_detector`` reads either file without knowing which it has.

Run from the project root:

    .venv/Scripts/python.exe -m src.export_detector
"""

from __future__ import annotations

from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]

#: Full cache from notebook 05. Not committed.
SOURCE = ROOT / "data" / "processed" / "models" / "ablated_models_v2.joblib"

#: Tracked export the deployed app falls back to.
TARGET = ROOT / "models" / "detector.joblib"

#: Best artefact-free model by PR-AUC (0.8619, notebook 05).
MODEL = "XGBoost"


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"No model cache at {SOURCE}. Run notebook 05 first.")

    _, points, fitted = joblib.load(SOURCE)
    if MODEL not in fitted:
        raise SystemExit(f"{MODEL} is not in the cache; found {sorted(fitted)}.")

    TARGET.parent.mkdir(exist_ok=True)
    # Scores are the first element in notebook 05's tuple. They are test-set
    # predictions, not needed to score anything new, so they are dropped.
    joblib.dump((None, {MODEL: points[MODEL]}, {MODEL: fitted[MODEL]}),
                TARGET, compress=3)

    print(f"wrote {TARGET.relative_to(ROOT)} "
          f"({TARGET.stat().st_size / 1e6:.2f} MB), threshold "
          f"{points[MODEL].threshold:.6g}")


if __name__ == "__main__":
    main()
