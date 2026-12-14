
# Project Overview & Part A — Numerical Data (Regression)

## Project Overview

This project implements three end-to-end machine learning pipelines—tabular regression (**Part A**), image classification and unsupervised clustering (**Part B**), and Egyptian Arabic sentiment classification (**Part C**)—integrated into a unified multipage Streamlit web application (**Part D**).

Across all three parts, datasets are partitioned into **70% training / 15% validation / 15% test** splits with fixed random seeds (`42` for Parts A and C; `12` for Part B).

All imputers, scalers, encoders, vectorizers, and dimensionality reducers are fit strictly on the training set, hyperparameters are selected exclusively on the validation set, and the test set is evaluated once at the end.

## Part A: House Price Prediction (Numerical Regression)

### 1. Dataset Information

- **Dataset Name & Source:** Egypt Houses Price (`part_a_numerical/data/Egypt_Houses_Price.csv`, sourced from Kaggle).
- **Target Variable:** `Price` (continuous property listing price in EGP).
- **Raw vs. Cleaned Sample Count:** `27,361` raw records $\rightarrow$ `23,475` cleaned records (`3,886` rows removed).
- **Input Features (11 raw columns):**
  - **Numeric (3):** `Bedrooms`, `Bathrooms`, `Area` ($m^2$).
  - **Categorical (8):** `Type`, `Furnished`, `Level`, `Compound`, `Payment_Option`, `Delivery_Date`, `Delivery_Term`, `City`.
- **Dataset Split (`random_state=42`):**
  - **Training Set (70%):** `16,432` samples
  - **Validation Set (15%):** `3,521` samples
  - **Test Set (15%):** `3,522` samples

<div style="page-break-after: always;"></div>

### 2. Data Cleaning & Outlier Removal Log

Every row removal followed an explicit, deterministic rule applied before splitting:

| **Cleaning Step** | **Rows Removed** | **Remaining Rows** | **Justification** |
| --- | --- | --- | --- |
| Raw dataset loaded (whitespace stripped) | — | 27,361 | Initial scraped real-estate listings |
| `Price == "Unknown"` | 37 | 27,324 | 36 empty scraper rows and 1 listing without price |
| `Price` is `NaN` | 2 | 27,322 | Missing target value cannot be used for supervised learning |
| Exact duplicates (after format standardization) | 1,896 | 25,426 | Standardized `"10+"` $\rightarrow$ `10` and `Type` casing prior to deduplication |
| `Price < 100,000` EGP | 56 | 25,370 | Implausible total property prices (down-payment/scraping artifacts) |
| `Area < 20` $m^2$ (keeping `NaN` areas) | 4 | 25,366 | Implausible floor areas; missing areas retained for imputation |
| Price per $m^2$ outside $1.5 \times \text{IQR}$ on $\log_{10}$ scale per `Type` | 995 | 24,371 | Removes size-price mismatches relative to property type |
| `Price` above upper fence ($Q_3 + 1.5 \times \text{IQR}$) per `Type` | 896 | 23,475 | Removes extreme luxury outliers (e.g., apartments $> 5.5\text{M}$, villas $> 31.8\text{M}$ EGP) |

### 3. Exploratory Data Analysis (EDA) Summary

- **Target Distribution:** `Price` is strongly right-skewed (median = `2.80M` EGP, mean = `4.40M` EGP) and becomes approximately bell-shaped under a $\log_{10}$ transformation.
- **Feature Distributions:** `Area` is right-skewed up to `998` $m^2$; most listings contain `2` to `4` bedrooms and `2` to `3` bathrooms.
- **Linear Correlations with `Price`:** `Area` exhibits the strongest positive correlation (`r = 0.74`), followed by `Bathrooms` (`r = 0.66`) and `Bedrooms` (`r = 0.57`).

  Strong inter-feature correlations (`0.73` to `0.82`) confirm multicollinearity among size attributes, while median price varies substantially across `Type` (from `~1.0M` EGP for Studios to `~9.7M` EGP for Standalone Villas).


<div style="page-break-after: always;"></div>

# Part A — Preprocessing, Tuning, Test Results & Discussion

### 4. Preprocessing & Feature Extraction

All transformations are encapsulated inside a `scikit-learn` `ColumnTransformer` fit exclusively on `X_train`:

- **Numeric Pipeline (`Bedrooms`, `Bathrooms`, `Area` → 6 features):**
  1. `SimpleImputer(strategy="median", add_indicator=True)`: fills missing values with training medians and appends 3 binary missingness indicators (`missingindicator_Bedrooms`, `missingindicator_Bathrooms`, `missingindicator_Area`), preserving the signal that missing `Area` entries occur disproportionately in high-value villas.
  2. `StandardScaler()`: standardizes all numeric columns to zero mean and unit variance so distance calculations in KNN are not dominated by `Area`.

- **Categorical Pipeline (`Type`, `Furnished`, `Level`, `Compound`, `Payment_Option`, `Delivery_Date`, `Delivery_Term`, `City` → 285 features):**
  - `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10)`: encodes nominal categories into binary indicators while grouping rare compounds and cities with fewer than 10 training listings into a shared `infrequent_sklearn` column.

- **Final Feature Dimension:** `291` features (increased from `121` features at the initial `min_frequency=50` baseline).

### 5. Models & Hyperparameter Tuning (Validation Set)

- **Linear Regression:** Ordinary Least Squares (`LinearRegression()`) has no model hyperparameters; it was evaluated across categorical frequency thresholds `min_frequency ∈ {50, 20, 10, 5, 3, 2}`.

- **KNN Regressor:** Tuned over `k ∈ {1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 51}` and `min_frequency ∈ {50, 20, 10, 5, 3, 2}` using validation RMSE as the primary selection criterion:

| **Experiment Stage** | **Linear Regression Val RMSE (EGP)** | **Linear Regression Val R2** | **KNN Best k** | **KNN Val RMSE (EGP)** | **KNN Val R2** |
| --- | --- | --- | --- | --- | --- |
| Initial (`min_frequency=50`, 121 cols) | 2,819,303 | 0.686 | $k = 7$ | 2,641,059 | 0.725 |
| Refined (`min_frequency=10`, 291 cols) | 2,658,501 | 0.721 | $k = 5$ | 2,549,843 | 0.743 |

- **Selected Final Configuration:** `min_frequency = 10` for both pipelines and `n_neighbors = 5` for KNN Regressor (validation MAE = `1,468,368` EGP, RMSE = `2,549,843` EGP, $R^2 = 0.743$).

<div style="page-break-after: always;"></div>

### 6. Test Set Evaluation (`n = 3,522`)

| **Model** | **MAE (EGP)** | **RMSE (EGP)** | **R2** | **Saved Artifact** |
| --- | --- | --- | --- | --- |
| Linear Regression | 1,637,334 | 2,657,460 | 0.724 | `models/part_a_linear_regression.joblib` |
| **KNN Regressor ($k = 5$)** | **1,474,015** | **2,585,675** | **0.739** | `models/part_a_knn.joblib` |

*(Visual Deliverable: Predicted vs. Actual scatter plots in `part_a_numerical/V3.ipynb` compare predicted values against the $y = x$ identity line up to `32M` EGP.)*

### 7. Comparison & Discussion

- **Why KNN Outperformed Linear Regression:** KNN Regressor achieved a `10.0%` lower MAE (`1.47M` vs. `1.64M` EGP) and higher $R^2$ (`0.739` vs. `0.724`) because Egyptian real-estate pricing exhibits strong non-linear interactions between `Area`, `Type`, `Compound`, and `City`. Linear Regression assigns global additive weights across all property types, which even produced `79` negative price predictions on the validation set (`2.2%`), whereas KNN averages comparable local properties in feature space.

- **Error Analysis:** Validation residual inspection showed that both models slightly over-predict inexpensive listings (bottom quartile mean error `+0.79M` EGP) and under-predict high-end villas (top 1% mean error `-10.9M` EGP for KNN and `-13.7M` EGP for Linear Regression). The top 5% most expensive listings generate `44%` of KNN's total squared error, and listings with missing `Area` (`60` validation rows, average price `14.3M` EGP) incur a `4.8M` EGP mean absolute error compared to `1.46M` EGP for rows with known area.


<div style="page-break-after: always;"></div>


# Part B — Image Data (Classification & Clustering): Dataset & Features

## Part B: Egyptian Banknote Classification & Clustering

### 1. Dataset Information

- **Dataset Name & Source:** Egyptian Banknote Image Dataset (`part_b_images/data/`, pooled from pre-existing `train`, `valid`, and `test` class folders and re-split from scratch).
- **Classes Selected (5 balanced denominations):** `5`, `10`, `20`, `50`, and `100` EGP (excluded `1` EGP due to insufficient sample count of `86` unique images, and excluded `200` and `10 (new)` / `20 (new)` to maintain 5 distinct classes).
- **Sample Counts & Deduplication:** `3,687` raw images → `3,235` unique images after removing `452` exact MD5 byte duplicates → `1,955` images across the 5 target classes:

| **Class Label** | **Total Unique Images** | **Train (69.7%)** | **Validation (15.3%)** | **Test (15.0%)** |
| --- | --- | --- | --- | --- |
| `5` EGP | 393 | 270 | 64 | 59 |
| `10` EGP | 389 | 280 | 49 | 60 |
| `20` EGP | 385 | 260 | 65 | 60 |
| `50` EGP | 392 | 272 | 60 | 60 |
| `100` EGP | 396 | 280 | 61 | 55 |
| **Total** | **1,955** | **1,362** | **299** | **294** |

- **Image Dimensions:** Original resolutions ranged from `189 x 86` to `4160 x 6000` pixels (mean `909 x 830` pixels, RGB/RGBA). All images were EXIF-orientation corrected (`ImageOps.exif_transpose`), converted to 3-channel RGB, and resized to **`64 x 64` pixels**.
- **Group-Aware Stratified Splitting (`SEED = 12`):** Burst photos captured sequentially in the same session share identical backgrounds and lighting. Images were grouped into `74` capture sessions (median `37` images/group, capped at `MAX_GROUP = 40`) using filename timestamps (≤ `60 s` gap) and WhatsApp sequence numbers (≤ `2` jump), then assigned whole-group per class to `train`, `val`, and `test`. This reduced same-class validation-to-train burst leakage (≤ `10 s`) from **`91.6%`** under a naive random split to **`3.0%`**.

<div style="page-break-after: always;"></div>


### 2. Preprocessing & Feature Extraction

Three feature representations were extracted from the `64 x 64 x 3` resized images (`part_b_02_features.ipynb`):

| **Feature Set** | **Extraction Method** | **Normalization / Fitting Rule** | **Final Feature Dimension** |
| --- | --- | --- | --- |
| **A. Raw Pixels** | Flattened `64 x 64 x 3` RGB tensor | Scaled to $[0, 1]$ by dividing by `255.0` (stateless) | `12,288` |
| **B. Color Histogram** | Joint 3D RGB histogram quantized to `8` bins per channel ($8^3$ bins) | Normalized by total pixel count so each vector sums to `1.0` (stateless) | `512` |
| **C. PCA on Pixels** | Principal Component Analysis retaining `95%` cumulative variance | Fit strictly on training raw pixels (`1,362 x 12,288`), then transformed val/test | `304` |





# Part B — Models, Tuning, Test Results & Discussion

### 3. Models & Hyperparameter Tuning (Validation Set)

All three models were tuned across the three feature sets (`raw`, `hist`, `pca`) on the `299` validation images (`part_b_03_experiments.ipynb` and `part_b_04_kmeans.ipynb`):

- **Logistic Regression:** `StandardScaler` (fit on train only) + multinomial `LogisticRegression(max_iter=2000, random_state=12)` tuned over `C ∈ {0.0001, 0.001, 0.01, 0.1, 1, 10, 100}`. Best validation setting: **`hist` with `C = 10`** (`val_acc = 0.3478`, `val_macro_f1 = 0.3448`; vs. `pca` `C = 0.0001` at `0.2709` and `raw` `C = 0.001` at `0.1873`).

- **KNN Classifier:** `KNeighborsClassifier` tuned over `k ∈ {1, 3, 5, 7, 9, 11, 15, 21}` and `weights ∈ {"uniform", "distance"}`. Best validation setting: **`hist` with `k = 1, weights = "uniform"`** (`val_acc = 0.3177`, `val_macro_f1 = 0.3177`; vs. `pca` `k = 1` at `0.1672` and `raw` `k = 1` at `0.1672`).

- **K-Means Clustering (Unsupervised):** `KMeans(n_init=10, random_state=12)` evaluated across `n_clusters ∈ {5, 10, 15, 20}`. **`n_clusters = 5`** on `hist` features was selected to match the 5 true classes without artificial sub-cluster fragmentation (`val_acc = 0.1472`, `val_silhouette = 0.1533`). Each cluster was mapped to the most frequent true class among its training members.

<div style="page-break-after: always;"></div>


### 4. Test Set Evaluation (`n = 294`)

#### Overall Model Comparison on Test Set (`hist` features)

| **Model** | **Selected Setting** | **Test Accuracy** | **Test Macro-F1** | **Test Silhouette Score** |
| --- | --- | --- | --- | --- |
| **Logistic Regression** | `features = hist, C = 10` | **30.61%** | **0.3018** | — |
| **K-Means (mapped)** | `features = hist, n_clusters = 5` | **29.93%** | **0.2427** | **0.1687** |
| **KNN Classifier** | `features = hist, k = 1, weights = uniform` | **26.87%** | **0.2607** | — |

#### Per-Class Precision, Recall & F1-Score on Test Set

| **Class (Support)** | **LogReg P / R / F1** | **KNN (k=1) P / R / F1** | **K-Means (k=5) P / R / F1** |
| --- | --- | --- | --- |
| `5` EGP (59) | 0.360 / 0.525 / 0.428 | 0.368 / 0.424 / 0.394 | 0.441 / 0.441 / 0.441 |
| `10` EGP (60) | 0.218 / 0.200 / 0.209 | 0.333 / 0.350 / 0.341 | 0.452 / 0.633 / 0.528 |
| `20` EGP (60) | 0.159 / 0.167 / 0.163 | 0.103 / 0.100 / 0.102 | 0.000 / 0.000 / 0.000 |
| `50` EGP (60) | 0.231 / 0.150 / 0.182 | 0.158 / 0.100 / 0.122 | 0.000 / 0.000 / 0.000 |
| `100` EGP (55) | 0.549 / 0.509 / 0.528 | 0.313 / 0.382 / 0.344 | 0.170 / 0.436 / 0.245 |
| **Macro Avg (294)** | **0.303 / 0.310 / 0.302** | **0.255 / 0.271 / 0.261** | **0.213 / 0.302 / 0.243** |

#### Test Set Confusion Matrices (`rows = true [5, 10, 20, 50, 100]`, `cols = predicted`)

**Logistic Regression (`C = 10`, `hist`)**

```text
[[31, 10,  7,  4,  7],
 [11, 12, 17, 16,  4],
 [28,  9, 10,  6,  7],
 [ 8, 16, 23,  9,  4],
 [ 8,  8,  6,  5, 28]]
```

<div style="page-break-after: always;"></div>


**KNN Classifier (`k = 1`, `hist`)**

```text
[[25,  6,  5,  8, 15],
 [ 8, 21, 21,  6,  4],
 [13, 14,  6,  9, 18],
 [17, 11, 19,  6,  7],
 [ 5, 11, 13,  5, 21]]
```

**K-Means (`n_clusters = 5`, `hist`) — Cluster-to-Label Mapping: `{0: '100', 1: '10', 2: '10', 3: '20', 4: '5'}` (covers 4 of 5 classes)**

```text
[[26,  3,  0,  0, 30],
 [ 0, 38,  0,  0, 22],
 [10,  5,  0,  0, 45],
 [ 2, 38,  0,  0, 20],
 [ 0,  0,  0,  0, 55]]
```

### 5. Comparison & Discussion

- **Why Color Histograms Outperform Raw Pixels and PCA:** Under the session-grouped split, banknotes appear at varying scales, rotations, folded states, and cluttered backgrounds. Pixel-aligned representations (`raw` and `pca`) fail when notes shift spatially (`16.7%`–`27.1%` val accuracy), whereas `8x8x8` RGB color histograms provide translation- and rotation-invariant color distributions (`34.8%` val accuracy), outperforming the `20.0%` random-chance baseline across all models.

- **Class Confusion Patterns:** Logistic Regression achieves its strongest F1-scores on `100` EGP (`0.528`) and `5` EGP (`0.428`), which possess distinctive color palettes, while struggling on `20` EGP (`0.163`) and `50` EGP (`0.182`), frequently confusing `20` → `5` (`28` test errors) and `50` → `20` (`23` test errors) under warm indoor lighting.

- **Supervised Classifiers vs. Unsupervised K-Means:** K-Means groups images purely by Euclidean variance in color space without label supervision (`test silhouette = 0.1687`). Consequently, two clusters (`1` and `2`) both map to `10` EGP and zero clusters map to `50` EGP (`0.000` F1 on `20` and `50` EGP), demonstrating why supervised discriminative boundaries (Logistic Regression) yield superior balanced Macro-F1 (`0.3018` vs. `0.2427`).


<div style="page-break-after: always;"></div>


# Part C — Text Data (Sentiment Classification): Dataset, Preprocessing & Tuning

## Part C: Egyptian Arabic Customer Reviews Sentiment Classification

### 1. Dataset Information

- **Dataset Name & Source:** Arabic Egypt Customer Reviews (`part_c_text/Dataset/Arabic_Egypt_Customer_Reviews.csv`).
- **Raw vs. Cleaned Sample Count:** `40,046` raw customer reviews → `36,233` unique binary reviews after excluding neutral ratings, null/non-word entries, and exact normalized text duplicates (preventing train/test leakage).
- **Classes & Class Balance (Binary Classification):**
  - **Class `1` — Satisfied (Positive):** `22,428` reviews (`61.9%`)
  - **Class `0` — Not satisfied (Negative):** `13,805` reviews (`38.1%`)
- **Stratified Dataset Split (`random_state=42`):**
  - **Training Set (70%):** `25,363` reviews
  - **Validation Set (15%):** `5,435` reviews
  - **Test Set (15%):** `5,435` reviews

### 2. Preprocessing & Feature Extraction

Two text-cleaning pipelines were built and compared in `part_c_text/gui/preprocessing.py` and `Arabic_Egypt_Customer_Reviews.ipynb`:

- **MSA Baseline Pipeline:** Lowercases Latin characters, strips HTML tags, URLs, Arabic diacritics (*Tashkeel*), and *Tatweel* (`ـ`), removes punctuation and Latin/Arabic-Indic digits, collapses character elongations (`رااائع` → `رائع`), normalizes Alef (`أ/إ/آ` → `ا`), Ya (`ى` → `ي`), and Ta-Marbuta (`ة` → `ه`), and removes standard MSA stopwords while retaining negation and intensifier tokens (`لا`, `مش`, `مفيش`, `جدا`, `اوي`, `خالص`).



- **Egyptian Dialect Pipeline (Full):** Applies all MSA baseline steps plus **7 dialect-specific normalization steps**:

  1. **Egyptian Stopwords (`egy_stop`):** Removes high-frequency dialect function words (`ده`, `دي`, `كده`, `ازاي`, `عشان`, `دلوقتي`, `بتاع`).
  2. **Emoji Token Encoding (`emoji`):** Converts sentiment-bearing emojis into explicit ASCII tokens (`emo...`, e.g., `👍` → `emohvkkt`, `👎` → `emohvkku`) before punctuation stripping.
  3. **Dialect Lexicon Mapping (`lex`):** Unifies Egyptian spelling variants (`عاوز/عايزة` → `عايز`, `مافيش/مفيهوش` → `مفيش`, `قوي/اووي` → `اوي`, `علشان` → `عشان`).
  4. **Phonetic Letter Normalization (`letters`):** Maps colloquial consonant substitutions (`ث` → `ت`, `ذ` → `د`, `ظ` → `ض`, `ؤ` → `و`, `ڤ` → `ف`, `چ/گ` → `ج`).
  5. **Circumfix Negation Splitting (`neg`):** Splits Egyptian `ما...ش` / `مـ...ش` verb negations into explicit negation + verb stem (`مبيفتحش` → `مش يفتح`).
  6. **Dialect Verb Prefix Normalization (`prefix`):** Strips progressive/future prefixes (`بيـ/هيـ` → `يـ`, `بتـ/هتـ` → `تـ`, `بنـ/هنـ` → `نـ`, `باـ/هاـ` → `اـ`).
  7. **Light Stemming (`stem`):** Strips definite/conjunction prefixes (`ال`, `وال`, `بال`, `لل`, leading `و`) and trailing `ه`.

- **Feature Extraction (TF-IDF):** `TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2, sublinear_tf=True)` fit exclusively on `X_train`, yielding a **final feature dimension of `20,000` unigram and bigram features** for both pipelines.

### 3. Validation Ablation & Hyperparameter Tuning

- **Dialect Preprocessing Ablation (Logistic Regression `C = 3.0` on Validation Set):**
  - MSA baseline (all dialect steps off): `Val Macro-F1 = 0.8727`, `Val Accuracy = 0.8813`
  - Full Egyptian pipeline (all 7 dialect steps active): `Val Macro-F1 = 0.8776`, `Val Accuracy = 0.8857` (`+0.0049` Macro-F1 gain).

- **Regularization Grid Search (`C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100}` on Validation Set):**

| **Model / Pipeline** | **Grid Searched** | **Selected Hyperparameter** | **Validation Accuracy** | **Validation Macro-F1** |
| --- | --- | --- | --- | --- |
| Egyptian — Logistic Regression (`sklearn`) | `C ∈ [0.01, 100]` | **`C = 3.0`** | 0.8857 | 0.8776 |
| Egyptian — Linear SVM (`LinearSVC`) | `C ∈ [0.01, 100]` | **`C = 0.3`** | 0.8848 | 0.8766 |
| MSA Baseline — Logistic Regression | `C ∈ [0.01, 100]` | **`C = 3.0`** | 0.8813 | 0.8727 |
| MSA Baseline — Linear SVM | `C ∈ [0.01, 100]` | **`C = 0.3`** | 0.8782 | 0.8693 |
| **Bonus 1:** Egyptian — Hard Voting (LR + SVM + MultinomialNB) | `alpha ∈ [0.01, 1.0]` | **`alpha = 0.3`** (`LR C=3.0`, `SVM C=0.3`) | — | — |
| **Bonus 2:** Egyptian — Logistic Regression (NumPy scratch) | `lr ∈ {0.1, 0.5, 1.0}`, `l2 ∈ {1e-6, 1e-5, 1e-4}` | **`lr = 1.0, l2 = 1e-06`** (`epochs=60, batch=256, mom=0.9`) | — | 0.8768 |


<div style="page-break-after: always;"></div>


# Part C — Test Set Results, Confusion Matrices & Discussion

### 4. Test Set Evaluation (`n = 5,435`: `2,071` Not Satisfied / `3,364` Satisfied)

#### Overall & Per-Class Test Metrics (`egy_test_results_summary.csv`)

| **Model** | **Accuracy** | **Macro-F1** | **Precision (0)** | **Recall (0)** | **F1 (0)** | **Precision (1)** | **Recall (1)** | **F1 (1)** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MSA baseline — LR (`C=3.0`) | 88.15% | 0.8732 | 0.8620 | 0.8204 | 0.8407 | 0.8926 | 0.9191 | 0.9057 |
| MSA baseline — Linear SVM (`C=0.3`) | 88.28% | 0.8745 | 0.8643 | 0.8213 | 0.8423 | 0.8933 | 0.9206 | 0.9067 |
| Egyptian — LR (`sklearn`, `C=3.0`) | 88.61% | 0.8782 | 0.8663 | 0.8291 | 0.8473 | 0.8975 | 0.9212 | 0.9092 |
| Egyptian — Linear SVM (`C=0.3`) | 88.65% | 0.8786 | 0.8672 | 0.8291 | 0.8477 | 0.8975 | 0.9218 | 0.9095 |
| **Egyptian — Voting (`LR+SVM+NB`)** | **88.76%** | **0.8798** | **0.8679** | **0.8315** | **0.8493** | **0.8989** | **0.9221** | **0.9103** |
| Egyptian — LR (`NumPy` scratch) | 88.57% | 0.8776 | 0.8691 | 0.8242 | 0.8461 | 0.8951 | 0.9236 | 0.9091 |

<div style="page-break-after: always;"></div>


#### Test Set Confusion Matrices (`rows = [True 0, True 1]`, `cols = [Pred 0, Pred 1]`)

| **Model** | **True 0 → Pred 0 (TN)** | **True 0 → Pred 1 (FP)** | **True 1 → Pred 0 (FN)** | **True 1 → Pred 1 (TP)** |
| --- | --- | --- | --- | --- |
| MSA baseline — LR | 1,699 | 372 | 272 | 3,092 |
| MSA baseline — Linear SVM | 1,701 | 370 | 267 | 3,097 |
| Egyptian — LR (`sklearn`) | 1,717 | 354 | 265 | 3,099 |
| Egyptian — Linear SVM | 1,717 | 354 | 263 | 3,101 |
| **Egyptian — Voting (`LR+SVM+NB`)** | **1,722** | **349** | **262** | **3,102** |
| Egyptian — LR (`NumPy` scratch) | 1,707 | 364 | 257 | 3,107 |

<div style="page-break-after: always;"></div>


### 5. Comparison & Discussion

- **Impact of Dialectal Preprocessing:** Enabling Egyptian dialect normalization improved test performance across every classifier compared to the MSA baseline (`+0.46%` accuracy and `+0.0050` Macro-F1 for Logistic Regression; `+0.37%` accuracy and `+0.0041` Macro-F1 for Linear SVM), primarily by recovering negated dialect verbs (`مبيفتحش` → `مش يفتح`), collapsing orthographic variants, and preserving emoji tokens (`emohvkku` ranks among the top negative features alongside `سيء`, `فاشل`, `زبال`, `زفت`, and `حرامي`).

- **Bonus 1 — Ensemble Improvement:** The Hard Voting classifier combining `LogisticRegression`, `LinearSVC`, and `MultinomialNB` achieved the highest overall test accuracy (**`88.76%`**) and Macro-F1 (**`0.8798`**), reducing total test misclassifications from `619` (sklearn LR) and `617` (Linear SVM) down to `611` by combining linear margin classifiers with generative multinomial word-count probabilities.

- **Bonus 2 — From-Scratch NumPy Validation:** The custom mini-batch momentum Logistic Regression implemented purely in NumPy achieved **`88.57%`** test accuracy (`0.8776` Macro-F1) and matched `scikit-learn`'s `LogisticRegression` predictions on **`99.26%`** of test samples (`5,395 / 5,435`), verifying gradient and L2 regularization correctness.

- **Error Pattern Analysis:** Across all models, False Positives (`349`–`372` negative reviews predicted as positive) outnumber False Negatives (`257`–`272` positive reviews predicted as negative). This asymmetry reflects both the `61.9%` positive class prior and sarcastic or mixed-sentiment customer complaints that contain positive words alongside negative context.




# Part D — Unified GUI

## Part D: Unified Streamlit Graphical User Interface

### 1. GUI Architecture & Inference Workflow

- **Unified Entrypoint (`gui/app.py`):** Uses `st.navigation` and `st.Page` to integrate all three project modules alongside a central landing page (`gui/home.py`):
  1. **Numerical Tab (`part_a_numerical/gui/app.py`):** Accepts property location (`City`, `Compound`), structure (`Type`, `Level`, `Furnished`, `Area`, `Bedrooms`, `Bathrooms`), and payment/delivery terms; lets the user switch between the saved `Linear Regression` and `KNN` pipelines and outputs the estimated price in EGP.
  2. **Image Tab (`part_b_images/gui/image_tab.py`):** Accepts uploaded banknote images (`.jpg`, `.png`, `.webp`, `.bmp`), displays both the original upload and the `64 x 64` preprocessed input, runs side-by-side inference using `part_b_logreg.joblib`, `part_b_knn.joblib`, and `part_b_kmeans.joblib`, and displays class probabilities and test metrics.
  3. **Text Tab (`part_c_text/gui/app.py`):** Allows selecting between the `Egyptian` and `MSA` pipelines and any of the 6 trained models (`LR`, `Linear SVM`, `Voting`, `NumPy scratch`), applies `make_cleaner()` and the saved TF-IDF vectorizer in real time, and displays sentiment predictions, per-class evaluation tables, and confusion matrices.
- **No Retraining in GUI:** All serialized `.joblib` and `.npz` artifacts are loaded once via `@st.cache_resource` for instant inference.
