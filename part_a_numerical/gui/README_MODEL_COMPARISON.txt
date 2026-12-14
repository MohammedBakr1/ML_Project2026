# Model Comparison GUI update

## What changed
- Kept the existing Price Prediction page.
- Added a Model Comparison tab for Linear Regression and KNN only.
- Metrics and plots are calculated from the supplied trained models on the same test split used by `V3.ipynb`.
- Added paired bootstrap confidence intervals, train/test R² comparison, conclusions, limitations, and CSV export.

## Run
From this `gui` folder, run:

```bat
run.bat
```

Or from a terminal:

```bash
python -m streamlit run app.py
```

The project should retain this structure:

```text
part_a_numerical/
  data/
    Egypt_Houses_Price.csv
    linear_regression.joblib
    knn.joblib
  gui/
    app.py
    model_comparison.py
    run.bat
```

The app imports `model_comparison.py`, so keep both Python files in the same `gui` folder.
