# ML Project 2026

Machine learning course project covering tabular regression (**Part A**), image classification and clustering (**Part B**), Egyptian Arabic sentiment analysis (**Part C**), and a unified Streamlit GUI.

## Repository Structure

```text
ML_Project2026/
├── gui/                          # Unified multipage Streamlit application
│   ├── app.py                    # Navigation entrypoint
│   ├── home.py                   # Home page
│   └── run.bat                   # Windows launcher
├── models/                       # Saved trained models (Part A & Part B)
├── part_a_numerical/             # Part A: Egypt house price prediction
│   ├── data/                     # Dataset (Egypt_Houses_Price.csv) & Part A models
│   ├── gui/                      # Standalone Part A Streamlit page
│   ├── V2part_a_regression.ipynb # Earlier exploration notebook
│   └── V3.ipynb                  # Final cleaning, tuning, and test evaluation
├── part_b_images/                # Part B: Egyptian banknote classification
│   ├── experiments/              # Validation experiment logs (group-aware split)
│   ├── experiments_random_split_v1/ # Earlier random-split baseline logs
│   ├── gui/                      # Standalone Part B Streamlit page (image_tab.py)
│   ├── later_experiments/        # Near-duplicate leakage & extra tuning checks
│   ├── models/                   # Saved Part B models
│   ├── notebooks/                # Notebooks 01–05 & splits_part_b.csv
│   └── results/                  # Final test metrics, confusion matrices & error plots
├── part_c_text/                  # Part C: Egyptian customer reviews sentiment analysis
│   ├── Dataset/                  # Dataset, TF-IDF/model artifacts & test reports
│   ├── gui/                      # Streamlit page & Arabic dialect preprocessing module
│   └── Model/                    # Training & evaluation notebook
├── tests/                        # Unit and project integrity tests (unittest)
├── pyproject.toml                # Project metadata & dependencies (Python >= 3.13)
└── uv.lock                       # Locked dependency versions
```

## Project Summary & Test Results

### Part A — House Price Prediction (Regression)
* **Dataset:** `part_a_numerical/data/Egypt_Houses_Price.csv` (27,361 raw listings → 23,475 cleaned rows; 70% train / 15% validation / 15% test).
* **Preprocessing:** Median imputation with missingness indicators + `StandardScaler` for numeric features (`Bedrooms`, `Bathrooms`, `Area`), and `OneHotEncoder(min_frequency=10)` for categorical features (`Type`, `Furnished`, `Level`, `Compound`, `Payment_Option`, `Delivery_Date`, `Delivery_Term`, `City`).
* **Test Set Results (`V3.ipynb`):**
  * **Linear Regression:** MAE = `1,637,334` EGP | RMSE = `2,657,460` EGP | R² = `0.724`
  * **KNN Regressor (`k=5`):** MAE = `1,474,015` EGP | RMSE = `2,585,675` EGP | R² = `0.739`

### Part B — Egyptian Banknote Classification (Images)
* **Classes:** `5`, `10`, `20`, `50`, `100` EGP (1,955 deduplicated images; group-aware stratified split across 74 capture sessions: 1,362 train / 299 val / 294 test to prevent burst-shot leakage).
* **Features Evaluated:** Flattened `64×64` raw pixels (`12,288` dims), `8×8×8` joint RGB color histogram (`512` dims), and PCA explaining 95% variance (`304` dims).
* **Test Set Results (`hist` features):**
  * **Logistic Regression (`C=10`):** Accuracy = `30.61%` | Macro-F1 = `0.3018`
  * **K-Means (`n_clusters=5`, mapped):** Accuracy = `29.93%` | Macro-F1 = `0.2427` | Silhouette = `0.1687`
  * **KNN (`k=1, uniform`):** Accuracy = `26.87%` | Macro-F1 = `0.2607`
  *(Note: raw image folders under `part_b_images/data/` and `part_b_images/cache/` are excluded in `.gitignore`, while saved models and evaluation outputs are included for the GUI.)*

### Part C — Egyptian Arabic Sentiment Analysis (Text)
* **Dataset:** `part_c_text/Dataset/Arabic_Egypt_Customer_Reviews.csv` (40,046 raw reviews → 36,233 binary deduplicated positive/negative rows; 25,363 train / 5,435 val / 5,435 test).
* **Preprocessing & Features:** Custom Egyptian dialect normalizer in `part_c_text/gui/preprocessing.py` (Arabic normalization, emoji token encoding, dialect lexicon mapping, circumfix negation `ما...ش`, verb prefix normalization, and light stemming) + TF-IDF (`1–2` grams, `max_features=20,000`).
* **Test Set Results (`egy_test_results_summary.csv`):**
  * **MSA baseline - Logistic Regression:** Accuracy = `88.15%` | Macro-F1 = `0.8732`
  * **MSA baseline - Linear SVM:** Accuracy = `88.28%` | Macro-F1 = `0.8745`
  * **Egyptian - Logistic Regression (sklearn):** Accuracy = `88.61%` | Macro-F1 = `0.8782`
  * **Egyptian - Linear SVM:** Accuracy = `88.65%` | Macro-F1 = `0.8786`
  * **Egyptian - Voting (LR + SVM + NB):** Accuracy = `88.76%` | Macro-F1 = `0.8798`
  * **Egyptian - Logistic Regression (NumPy scratch):** Accuracy = `88.57%` | Macro-F1 = `0.8776`

## Setup & Usage

Requires **Python >= 3.13** and [`uv`](https://docs.astral.sh/uv/) (recommended to match `uv.lock`).

1. **Install dependencies:**
   ```bash
   uv sync
   ```
   *(If using `pip` instead of `uv`, install the packages listed in `pyproject.toml`: `joblib`, `jupyter`, `matplotlib`, `numpy`, `pandas`, `pillow`, `scikit-learn`, `scipy`, `seaborn`, `streamlit`.)*

2. **Run the unified Streamlit GUI:**
   ```bash
   uv run streamlit run gui/app.py
   ```
   Or run an individual part directly:
   ```bash
   uv run streamlit run part_a_numerical/gui/app.py
   uv run streamlit run part_b_images/gui/app.py
   uv run streamlit run part_c_text/gui/app.py
   ```

3. **Run unit & integrity tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```
