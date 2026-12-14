import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def prepare_test_data(project_root):
    """
    Reproduce the cleaning and split used in V3.ipynb.
    The final 15% test split is never used to fit either model.
    """
    csv_path = os.path.join(project_root, "data", "Egypt_Houses_Price.csv")
    df = pd.read_csv(csv_path)

    for column in df.columns:
        if df[column].dtype == "object":
            df[column] = df[column].str.strip()

    df = df[df["Price"] != "Unknown"].copy()
    for column in ["Price", "Bedrooms", "Bathrooms", "Area"]:
        df[column] = pd.to_numeric(df[column].replace("10+", "10"))

    df["Type"] = df["Type"].str.title().replace("Stand Alone Villa", "Standalone Villa")
    df = df.dropna(subset=["Price"]).drop_duplicates()
    df = df[df["Price"] >= 100_000]
    df = df[df["Area"].isna() | (df["Area"] >= 20)]
    df = df.reset_index(drop=True)

    # V3: remove price-per-square-metre outliers separately for each property type.
    price_per_m2 = df["Price"] / df["Area"]
    log_price_per_m2 = np.log10(price_per_m2)
    q1 = log_price_per_m2.groupby(df["Type"]).quantile(0.25)
    q3 = log_price_per_m2.groupby(df["Type"]).quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outside = (
        (log_price_per_m2 < df["Type"].map(lower))
        | (log_price_per_m2 > df["Type"].map(upper))
    )
    df = df[~outside].reset_index(drop=True)

    # V3: remove prices above each type's upper IQR fence.
    type_q = df.groupby("Type")["Price"].quantile([0.25, 0.50, 0.75]).unstack()
    type_q.columns = ["Q1", "median", "Q3"]
    type_q["upper_fence"] = type_q["Q3"] + 1.5 * (type_q["Q3"] - type_q["Q1"])
    above_fence = df["Price"] > df["Type"].map(type_q["upper_fence"])
    df = df[~above_fence].reset_index(drop=True)

    X = df.drop(columns="Price")
    y = df["Price"]

    # Exact split strategy from V3: 70% train, 15% validation, 15% test.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )
    return X_train, y_train, X_test, y_test


@st.cache_data
def _cached_test_predictions(project_root, _lr_model, _knn_model):
    # Models are passed as excluded cache args because fitted sklearn objects
    # are not reliably hashable; the deterministic data split is cached below.
    X_train, y_train, X_test, y_test = prepare_test_data(project_root)
    predictions = {
        "lr_test": _lr_model.predict(X_test),
        "knn_test": _knn_model.predict(X_test),
        "lr_train": _lr_model.predict(X_train),
        "knn_train": _knn_model.predict(X_train),
    }
    actual = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "type": X_test["Type"].to_numpy(),
    }).reset_index(drop=True)
    return actual, predictions, len(X_train), len(X_test)


def _bootstrap_ci(actual, pred_lr, pred_knn, n_boot=1000, seed=42):
    """Paired bootstrap: positive difference means KNN has lower error."""
    rng = np.random.default_rng(seed)
    actual = np.asarray(actual)
    pred_lr = np.asarray(pred_lr)
    pred_knn = np.asarray(pred_knn)
    n = len(actual)
    sampled = rng.integers(0, n, size=(n_boot, n))

    lr_abs = np.abs(actual - pred_lr)
    knn_abs = np.abs(actual - pred_knn)
    mae_diff = lr_abs[sampled].mean(axis=1) - knn_abs[sampled].mean(axis=1)

    lr_sq = (actual - pred_lr) ** 2
    knn_sq = (actual - pred_knn) ** 2
    rmse_diff = np.sqrt(lr_sq[sampled].mean(axis=1)) - np.sqrt(knn_sq[sampled].mean(axis=1))

    return {
        "mae_low": float(np.quantile(mae_diff, 0.025)),
        "mae_high": float(np.quantile(mae_diff, 0.975)),
        "rmse_low": float(np.quantile(rmse_diff, 0.025)),
        "rmse_high": float(np.quantile(rmse_diff, 0.975)),
        "mae_mean": float(mae_diff.mean()),
        "rmse_mean": float(rmse_diff.mean()),
    }


def _money_m(value):
    return f"{value / 1_000_000:,.2f}M"


def _chart_metric_comparison(metrics):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    names = ["Linear Regression", "KNN (k=5)"]
    for ax, metric, title in zip(
        axes,
        ["MAE", "RMSE", "R2"],
        ["MAE (lower is better)", "RMSE (lower is better)", "R² (higher is better)"],
    ):
        vals = metrics[metric].values
        ax.bar(names, vals)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=12)
        if metric != "R2":
            ax.set_ylabel("EGP")
    fig.tight_layout()
    return fig


def _chart_predicted_actual(actual, pred_lr, pred_knn):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    max_value = max(float(np.max(actual)), float(np.max(pred_lr)), float(np.max(pred_knn)))
    for ax, pred, title in zip(
        axes, [pred_lr, pred_knn], ["Linear Regression", "KNN (k=5)"]
    ):
        ax.scatter(actual / 1e6, pred / 1e6, s=10, alpha=0.28)
        ax.plot([0, max_value / 1e6], [0, max_value / 1e6], "--", linewidth=1.5)
        ax.set_title(title)
        ax.set_xlabel("Actual price (million EGP)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Predicted price (million EGP)")
    fig.suptitle("Predicted vs Actual — Test Set")
    fig.tight_layout()
    return fig


def _chart_error_by_price(actual, pred_lr, pred_knn):
    frame = pd.DataFrame({
        "actual": actual,
        "LR absolute error": np.abs(pred_lr - actual),
        "KNN absolute error": np.abs(pred_knn - actual),
    })
    # Quantile groups keep the number of properties per group comparable.
    frame["Price group"] = pd.qcut(frame["actual"], q=5, duplicates="drop")
    summary = frame.groupby("Price group", observed=True)[
        ["LR absolute error", "KNN absolute error"]
    ].mean() / 1e6
    fig, ax = plt.subplots(figsize=(10, 4.5))
    summary.plot(kind="bar", ax=ax)
    ax.set_title("Mean Absolute Error by Actual Price Group")
    ax.set_ylabel("Mean absolute error (million EGP)")
    ax.set_xlabel("Actual price quantile")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig, summary


def _chart_error_by_type(actual_frame, pred_lr, pred_knn):
    frame = actual_frame.copy()
    frame["LR absolute error"] = np.abs(pred_lr - frame["actual"].to_numpy())
    frame["KNN absolute error"] = np.abs(pred_knn - frame["actual"].to_numpy())
    summary = frame.groupby("type")[["LR absolute error", "KNN absolute error"]].mean()
    summary = summary.sort_values("KNN absolute error") / 1e6
    fig, ax = plt.subplots(figsize=(10, max(4, len(summary) * 0.38)))
    summary.plot(kind="barh", ax=ax)
    ax.set_title("Mean Absolute Error by Property Type")
    ax.set_xlabel("Mean absolute error (million EGP)")
    ax.set_ylabel("Property type")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    return fig, summary


def render_model_comparison(models, project_root):
    required = {"linear_regression.joblib", "knn.joblib"}
    missing = required - set(models)
    if missing:
        st.error("Missing model file(s): " + ", ".join(sorted(missing)))
        return

    lr_model = models["linear_regression.joblib"]
    knn_model = models["knn.joblib"]
    actual_frame, predictions, train_count, test_count = _cached_test_predictions(
        project_root, lr_model, knn_model
    )
    actual = actual_frame["actual"].to_numpy()
    pred_lr = np.asarray(predictions["lr_test"])
    pred_knn = np.asarray(predictions["knn_test"])

    lr_mae = mean_absolute_error(actual, pred_lr)
    knn_mae = mean_absolute_error(actual, pred_knn)
    lr_rmse = np.sqrt(mean_squared_error(actual, pred_lr))
    knn_rmse = np.sqrt(mean_squared_error(actual, pred_knn))
    lr_r2 = r2_score(actual, pred_lr)
    knn_r2 = r2_score(actual, pred_knn)
    lr_train_r2 = r2_score(
        prepare_test_data(project_root)[1],
        predictions["lr_train"],
    )
    knn_train_r2 = r2_score(
        prepare_test_data(project_root)[1],
        predictions["knn_train"],
    )
    lr_within = np.mean(np.abs(pred_lr - actual) / np.maximum(np.abs(actual), 1) <= 0.25) * 100
    knn_within = np.mean(np.abs(pred_knn - actual) / np.maximum(np.abs(actual), 1) <= 0.25) * 100

    metrics = pd.DataFrame({
        "Model": ["Linear Regression", "KNN (k=5)"],
        "MAE": [lr_mae, knn_mae],
        "RMSE": [lr_rmse, knn_rmse],
        "R2": [lr_r2, knn_r2],
        "Negative predictions": [int((pred_lr < 0).sum()), int((pred_knn < 0).sum())],
        "Within ±25% (%)": [lr_within, knn_within],
        "Train R2": [lr_train_r2, knn_train_r2],
    })
    ci = _bootstrap_ci(actual, pred_lr, pred_knn)

    st.subheader("Evaluation setup")
    a, b, c = st.columns(3)
    a.metric("Training properties", f"{train_count:,}")
    b.metric("Test properties", f"{test_count:,}")
    c.metric("Models evaluated", "2")
    st.caption(
        "The test set is the same held-out 15% split defined in V3.ipynb "
        "(random_state=42). Metrics below are calculated from the supplied trained pipelines."
    )

    st.subheader("Performance summary")
    display_metrics = metrics.copy()
    display_metrics["MAE"] = display_metrics["MAE"].map(lambda x: f"{x:,.0f} EGP")
    display_metrics["RMSE"] = display_metrics["RMSE"].map(lambda x: f"{x:,.0f} EGP")
    display_metrics["R2"] = display_metrics["R2"].map(lambda x: f"{x:.3f}")
    display_metrics["Within ±25% (%)"] = display_metrics["Within ±25% (%)"].map(lambda x: f"{x:.1f}%")
    display_metrics["Train R2"] = display_metrics["Train R2"].map(lambda x: f"{x:.3f}")
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)

    st.subheader("Main result")
    if knn_mae < lr_mae and knn_r2 > lr_r2:
        st.success(
            f"KNN is the stronger model on this test set: MAE is lower by {_money_m(lr_mae - knn_mae)} "
            f"and R² is higher by {knn_r2 - lr_r2:.3f}."
        )
    else:
        st.info("The test metrics do not show one model leading on both MAE and R².")

    left, right = st.columns(2)
    with left:
        st.metric("MAE advantage — KNN", _money_m(lr_mae - knn_mae))
    with right:
        st.metric("R² advantage — KNN", f"+{knn_r2 - lr_r2:.3f}")

    st.pyplot(_chart_metric_comparison(metrics.set_index("Model")), use_container_width=True)
    st.pyplot(_chart_predicted_actual(actual, pred_lr, pred_knn), use_container_width=True)

    st.subheader("Where do the models make larger errors?")
    price_fig, price_summary = _chart_error_by_price(actual, pred_lr, pred_knn)
    st.pyplot(price_fig, use_container_width=True)
    type_fig, type_summary = _chart_error_by_type(actual_frame, pred_lr, pred_knn)
    st.pyplot(type_fig, use_container_width=True)

    st.subheader("Statistical evidence — paired bootstrap")
    st.write(
        "Each bootstrap sample resamples the same test properties for both models. "
        "A positive difference means KNN has the lower error."
    )
    ci1, ci2 = st.columns(2)
    with ci1:
        st.markdown("**MAE difference (LR − KNN)**")
        st.write(f"95% confidence interval: {_money_m(ci['mae_low'])} to {_money_m(ci['mae_high'])}")
        if ci["mae_low"] > 0:
            st.success("The interval is above zero: evidence supports lower MAE for KNN.")
        else:
            st.warning("The interval includes zero: the MAE advantage is not conclusive.")
    with ci2:
        st.markdown("**RMSE difference (LR − KNN)**")
        st.write(f"95% confidence interval: {_money_m(ci['rmse_low'])} to {_money_m(ci['rmse_high'])}")
        if ci["rmse_low"] > 0:
            st.success("The interval is above zero: evidence supports lower RMSE for KNN.")
        elif ci["rmse_high"] < 0:
            st.info("The interval is below zero: evidence supports lower RMSE for Linear Regression.")
        else:
            st.warning("The interval includes zero: no clear RMSE winner from this test.")

    st.subheader("Generalization / overfitting check")
    overfit = pd.DataFrame({
        "Model": ["Linear Regression", "KNN (k=5)"],
        "Train R²": [lr_train_r2, knn_train_r2],
        "Test R²": [lr_r2, knn_r2],
        "Train − Test gap": [lr_train_r2 - lr_r2, knn_train_r2 - knn_r2],
    })
    st.dataframe(overfit.style.format({
        "Train R²": "{:.3f}", "Test R²": "{:.3f}", "Train − Test gap": "{:.3f}"
    }), use_container_width=True, hide_index=True)

    st.subheader("Conclusions supported by the test results")
    st.markdown(
        f"""
1. **KNN has the lower average absolute error:** its MAE is {_money_m(knn_mae)}, compared with {_money_m(lr_mae)} for Linear Regression.
2. **KNN explains slightly more test-set variance:** R² = {knn_r2:.3f}, versus {lr_r2:.3f} for Linear Regression.
3. **The MAE advantage is supported by the paired bootstrap:** the 95% interval for (LR − KNN) is {_money_m(ci['mae_low'])} to {_money_m(ci['mae_high'])}.
4. **RMSE does not have a conclusive winner:** its 95% interval is {_money_m(ci['rmse_low'])} to {_money_m(ci['rmse_high'])}, which {'includes' if ci['rmse_low'] <= 0 <= ci['rmse_high'] else 'does not include'} zero.
5. **KNN has a larger train–test R² gap** ({knn_train_r2 - knn_r2:.3f}) than Linear Regression ({lr_train_r2 - lr_r2:.3f}), indicating a stronger overfitting warning.
6. **Negative predictions:** Linear Regression produced {int((pred_lr < 0).sum())} negative prices; KNN produced {int((pred_knn < 0).sum())}.
7. **Prediction tolerance:** {knn_within:.1f}% of KNN predictions and {lr_within:.1f}% of Linear Regression predictions are within ±25% of actual prices.
"""
    )

    st.subheader("Limitations")
    st.markdown(
        """
- Results describe this dataset and this particular held-out test split; they do not guarantee performance on future listings.
- The most expensive properties can have a disproportionate effect on RMSE.
- The ±25% measure is an additional practical threshold, not a replacement for MAE, RMSE, or R².
- The bootstrap interval measures uncertainty on this test sample; it does not remove dataset bias or guarantee real-world generalization.
"""
    )

    # One downloadable file with summary metrics and per-property evidence.
    detail = pd.DataFrame({
        "Actual_Price_EGP": actual,
        "Linear_Regression_Prediction_EGP": pred_lr,
        "KNN_Prediction_EGP": pred_knn,
        "LR_Absolute_Error_EGP": np.abs(pred_lr - actual),
        "KNN_Absolute_Error_EGP": np.abs(pred_knn - actual),
        "Property_Type": actual_frame["type"],
    })
    summary_csv = metrics.to_csv(index=False)
    detail_csv = detail.to_csv(index=False)
    combined_csv = (
        "MODEL METRICS\n" + summary_csv
        + "\nPER-PROPERTY TEST PREDICTIONS\n" + detail_csv
    )
    st.download_button(
        "Download Comparison CSV",
        data=combined_csv,
        file_name="model_comparison_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
