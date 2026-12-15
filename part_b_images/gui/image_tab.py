from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_CSV = RESULTS_DIR / "test_results_part_b.csv"

IMG_SIZE = (64, 64)
BINS = 8

MODEL_FILES = {
    "Logistic Regression": "part_b_logreg.joblib",
    "KNN": "part_b_knn.joblib",
    "K-Means (mapped)": "part_b_kmeans.joblib",
}

PER_CLASS_FILES = {
    "Logistic Regression": "per_class_logreg.csv",
    "KNN": "per_class_knn.csv",
    "K-Means (mapped)": "per_class_kmeans.csv",
}

CM_FILES = {
    "Logistic Regression": "cm_logreg.png",
    "KNN": "cm_knn.png",
    "K-Means (mapped)": "cm_kmeans.png",
}


@st.cache_resource
def load_models():
    bundles = {}
    for name, fname in MODEL_FILES.items():
        path = MODELS_DIR / fname
        bundles[name] = joblib.load(path) if path.exists() else None
    return bundles


def preprocess(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB").resize(IMG_SIZE)
    return np.asarray(image, dtype=np.uint8)


def hist_features(arr: np.ndarray) -> np.ndarray:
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
    return (
        label_name(classes, best),
        f"Confidence: {proba[best]:.1%}",
        pd.Series(proba, index=[f"{c} EGP" for c in classes]),
    )


def predict_knn(bundle, arr):
    X = features_for(bundle["features"], arr)
    model, classes = bundle["model"], bundle["classes"]
    pred = int(model.predict(X)[0])
    dist, _ = model.kneighbors(X, n_neighbors=1)
    return (
        label_name(classes, pred),
        f"Nearest neighbor distance: {dist[0, 0]:.3f}",
        None,
    )


def predict_kmeans(bundle, arr):
    X = features_for(bundle["features"], arr)
    km, mapping, classes = bundle["kmeans"], bundle["mapping"], bundle["classes"]
    cluster = int(km.predict(X)[0])
    label = int(mapping.get(cluster, -1))
    return (
        label_name(classes, label),
        f"Assigned cluster: {cluster}",
        None,
    )


PREDICTORS = {
    "Logistic Regression": predict_logreg,
    "KNN": predict_knn,
    "K-Means (mapped)": predict_kmeans,
}


def predict_all(models, arr):
    rows = []
    for name, predictor in PREDICTORS.items():
        bundle = models.get(name)
        if bundle is None:
            rows.append({"Algorithm": name, "Prediction": "Model file not found", "Details": "-"})
            continue
        label, detail, _ = predictor(bundle, arr)
        rows.append(
            {
                "Algorithm": name,
                "Features": bundle.get("features", "-"),
                "Prediction": label,
                "Details": detail,
            }
        )
    return pd.DataFrame(rows)


def _render_image_preview(image: Image.Image, arr: np.ndarray):
    left, right = st.columns(2)
    left.image(image, caption="Uploaded photo", width=300)
    right.image(arr, caption="Preprocessed input (64 x 64)", width=180)


def _render_single_model_tab(models, image: Image.Image | None, arr: np.ndarray | None):
    available_models = [name for name, b in models.items() if b is not None]
    if not available_models:
        st.error(f"No saved models found in `{MODELS_DIR}`.")
        return

    selected_model = st.selectbox("Select Algorithm", available_models)
    bundle = models[selected_model]
    st.caption(f"Feature representation: `{bundle.get('features', 'unknown')}`")

    if image is None or arr is None:
        st.info("Upload a banknote image above to run prediction with the selected model.")
        return

    _render_image_preview(image, arr)

    label, detail, proba = PREDICTORS[selected_model](bundle, arr)
    c1, c2 = st.columns(2)
    c1.metric("Predicted Denomination", label)
    c2.metric("Model Output Detail", detail)

    if proba is not None:
        st.subheader("Class Probabilities")
        st.bar_chart(proba.rename("Probability"))


def _render_comparison_tab(models, image: Image.Image | None, arr: np.ndarray | None):
    st.subheader("1. Live Prediction Comparison")
    if image is not None and arr is not None:
        _render_image_preview(image, arr)
        comparison_df = predict_all(models, arr)
        st.dataframe(comparison_df, hide_index=True, use_container_width=True)
    else:
        st.info("Upload a banknote image above to compare live predictions across all three algorithms.")

    st.divider()
    st.subheader("2. Test Set Benchmark Comparison")

    if RESULTS_CSV.exists():
        res = pd.read_csv(RESULTS_CSV)
        cols = [c for c in ["model", "features", "setting", "accuracy", "macro_f1"] if c in res.columns]
        st.dataframe(res[cols], hide_index=True, use_container_width=True)

        if "model" in res.columns and "accuracy" in res.columns:
            chart_cols = [c for c in ["accuracy", "macro_f1"] if c in res.columns]
            chart_df = res.set_index("model")[chart_cols]
            st.bar_chart(chart_df)
    else:
        st.warning(f"Results file not found at `{RESULTS_CSV}`.")

    acc_plot = RESULTS_DIR / "test_accuracy_comparison.png"
    if acc_plot.exists():
        with st.expander("Saved Accuracy Comparison Plot"):
            st.image(str(acc_plot), use_container_width=True)

    available_per_class = {
        name: RESULTS_DIR / fname
        for name, fname in PER_CLASS_FILES.items()
        if (RESULTS_DIR / fname).exists()
    }
    if available_per_class:
        with st.expander("Per-Class Metrics (Precision, Recall, F1)"):
            chosen = st.selectbox("Model for per-class breakdown", list(available_per_class.keys()))
            per_class_df = pd.read_csv(available_per_class[chosen]).rename(columns={"Unnamed: 0": "Class"})
            st.dataframe(per_class_df, hide_index=True, use_container_width=True)

    available_cms = {
        name: RESULTS_DIR / fname
        for name, fname in CM_FILES.items()
        if (RESULTS_DIR / fname).exists()
    }
    if available_cms:
        with st.expander("Confusion Matrices"):
            cols = st.columns(len(available_cms))
            for col, (name, cm_path) in zip(cols, available_cms.items()):
                col.image(str(cm_path), caption=name, use_container_width=True)


def render():
    st.header("Egyptian Banknote Classifier (Part B)")
    st.caption("Upload a photo of a 5, 10, 20, 50, or 100 EGP note.")

    models = load_models()
    if all(b is None for b in models.values()):
        st.error(f"No saved model found in `{MODELS_DIR}`. Run notebook 05 first.")
        return

    file = st.file_uploader("Upload banknote image", type=["jpg", "jpeg", "png", "webp", "bmp"])
    image, arr = None, None
    if file is not None:
        try:
            image = Image.open(file)
            image.load()
            arr = preprocess(image)
        except Exception as e:
            st.error(f"Could not read this image: {e}")
            return

    tab_single, tab_compare = st.tabs(["Single Model Prediction", "Algorithms Comparison"])

    with tab_single:
        _render_single_model_tab(models, image, arr)

    with tab_compare:
        _render_comparison_tab(models, image, arr)

    st.warning(
        "These models are weak: on unseen photo sessions their test accuracy is only "
        "~27-31% (random guess = 20%) because the RGB histogram ignores digits and patterns. "
        "Treat the predictions as a demo, not as a reliable answer."
    )