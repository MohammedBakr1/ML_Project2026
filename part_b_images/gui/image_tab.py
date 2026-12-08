
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
RESULTS_CSV = REPO_ROOT / "results" / "test_results_part_b.csv"

IMG_SIZE = (64, 64) 
BINS = 8             

MODEL_FILES = {
    "Logistic Regression": "part_b_logreg.joblib",
    "KNN": "part_b_knn.joblib",
    "K-Means (mapped)": "part_b_kmeans.joblib",
}


@st.cache_resource
def load_models():
    """Load every saved bundle once. A missing file gives None instead of crashing."""
    bundles = {}
    for name, fname in MODEL_FILES.items():
        path = MODELS_DIR / fname
        bundles[name] = joblib.load(path) if path.exists() else None
    return bundles



def preprocess(image: Image.Image) -> np.ndarray:
    """Photo -> uint8 array (64, 64, 3), exactly like notebook 02."""
    image = ImageOps.exif_transpose(image).convert("RGB").resize(IMG_SIZE)
    return np.asarray(image, dtype=np.uint8)


def hist_features(arr: np.ndarray) -> np.ndarray:
    """Joint RGB histogram, BINS bins per channel, normalized to sum 1 -> shape (1, BINS**3)."""
    q = (arr // (256 // BINS)).astype(np.int64)
    idx = q[..., 0] * BINS * BINS + q[..., 1] * BINS + q[..., 2]
    h = np.bincount(idx.ravel(), minlength=BINS ** 3).astype(np.float32)
    return (h / h.sum())[None, :]


def raw_features(arr: np.ndarray) -> np.ndarray:
    return (arr.reshape(1, -1).astype(np.float32)) / 255.0


def features_for(kind: str, arr: np.ndarray) -> np.ndarray:
    if kind == "hist":
        return hist_features(arr)
    if kind == "raw":
        return raw_features(arr)
    raise ValueError(f"Feature type '{kind}' is not supported in this tab")



def label_name(classes, index: int) -> str:
    return f"{classes[index]} EGP" if 0 <= index < len(classes) else "no label"


def predict_logreg(bundle, arr):
    X = features_for(bundle["features"], arr)
    proba = bundle["model"].predict_proba(X)[0]
    classes = bundle["classes"]
    best = int(np.argmax(proba))
    return label_name(classes, best), f"confidence {proba[best]:.0%}", pd.Series(proba, index=[str(c) for c in classes])


def predict_knn(bundle, arr):
    X = features_for(bundle["features"], arr)
    model, classes = bundle["model"], bundle["classes"]
    pred = int(model.predict(X)[0])
    dist, _ = model.kneighbors(X, n_neighbors=1)
    return label_name(classes, pred), f"distance to nearest training photo {dist[0, 0]:.3f}", None


def predict_kmeans(bundle, arr):
    X = features_for(bundle["features"], arr)
    km, mapping, classes = bundle["kmeans"], bundle["mapping"], bundle["classes"]
    cluster = int(km.predict(X)[0])
    label = int(mapping.get(cluster, -1))
    return label_name(classes, label), f"cluster {cluster}", None


PREDICTORS = {
    "Logistic Regression": predict_logreg,
    "KNN": predict_knn,
    "K-Means (mapped)": predict_kmeans,
}


def predict_all(models, arr):
    rows, logreg_proba = [], None
    for name, predictor in PREDICTORS.items():
        bundle = models.get(name)
        if bundle is None:
            rows.append({"Model": name, "Prediction": "model file not found", "Detail": ""})
            continue
        label, detail, proba = predictor(bundle, arr)
        rows.append({"Model": name, "Prediction": label, "Detail": detail})
        if proba is not None:
            logreg_proba = proba
    return pd.DataFrame(rows), logreg_proba



def render():
    st.header("Egyptian banknote classifier (Part B)")
    st.caption("Upload a photo of a 5, 10, 20, 50 or 100 pound note. The saved models predict its denomination.")

    models = load_models()
    if all(b is None for b in models.values()):
        st.error(f"No saved model found in `{MODELS_DIR}`. Run notebook 05 first.")
        return

    file = st.file_uploader("Photo of a banknote", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if file is None:
        st.info("Upload a photo to get predictions.")
        _show_reliability()
        return

    try:
        image = Image.open(file)
        image.load()
        arr = preprocess(image)
    except Exception as e:
        st.error(f"Could not read this image: {e}")
        return

    left, right = st.columns(2)
    left.image(image, caption="Uploaded photo", width=320)
    right.image(arr, caption="What the models see (64 x 64)", width=192)

    table, proba = predict_all(models, arr)
    st.subheader("Predictions")
    st.dataframe(table, hide_index=True)

    if proba is not None:
        st.subheader("Logistic Regression: probability per class")
        st.bar_chart(proba.rename("probability"))

    _show_reliability()


def _show_reliability():
    st.warning(
        "These models are weak: on unseen photo sessions their test accuracy is only about 27 to 31% "
        "(chance is 20%). Treat the predictions as a demo, not as a reliable answer."
    )
    if RESULTS_CSV.exists():
        res = pd.read_csv(RESULTS_CSV)
        cols = [c for c in ["model", "features", "setting", "accuracy", "macro_f1"] if c in res.columns]
        with st.expander("Test results from notebook 05"):
            st.dataframe(res[cols], hide_index=True)
