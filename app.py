import streamlit as st
import pandas as pd
from pathlib import Path

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Melanoma Detection - AI Research Dashboard",
    page_icon="🩺",
    layout="wide"
)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

MASTER_FILE = RESULTS_DIR / "master_results.csv"
AVERAGE_FILE = RESULTS_DIR / "overall_model_averages.csv"


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_master_results():
    if MASTER_FILE.exists():
        return pd.read_csv(MASTER_FILE)
    return pd.DataFrame()


@st.cache_data
def load_average_results():
    if AVERAGE_FILE.exists():
        return pd.read_csv(AVERAGE_FILE)
    return pd.DataFrame()


master_df = load_master_results()
average_df = load_average_results()


# ============================================================
# HEADER
# ============================================================

st.title("🩺 AI-Based Melanoma Detection")
st.subheader("Clinically Validated, Explainable and Fair AI for Dermoscopic Images")

st.markdown(
    """
    ### Project Objective

    This project investigates deep learning models for melanoma detection
    using multiple dermoscopic image datasets.

    **Datasets used:**
    - Dataset 1 — ISIC2018
    - Dataset 2 — HAM10000
    - Dataset 3 — PH2

    **Models evaluated:**
    - DenseNet121
    - ResNet101
    - EfficientNetV2
    - ConvNeXt
    - Swin Transformer
    - Proposed Model
    """
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "🏠 Project Overview",
        "📊 Dataset Results",
        "🤖 Model Comparison",
        "🏆 Best Models",
        "📈 Overall Model Averages",
        "🔬 Proposed Model",
        "📋 Master Table"
    ]
)


# ============================================================
# PROJECT OVERVIEW
# ============================================================

if page == "🏠 Project Overview":

    st.header("🏠 Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Datasets", "3")

    with col2:
        st.metric("Model Types", "6")

    with col3:
        st.metric("Task", "Melanoma Detection")

    st.divider()

    st.subheader("Experimental Workflow")

    st.markdown(
        """
        **Dermoscopic Images**
        ↓

        **Image Preprocessing**
        ↓

        **Artifact / Hair Removal**
        ↓

        **Illumination & Color Normalization**
        ↓

        **CLAHE / Image Enhancement**
        ↓

        **Lesion Segmentation / ROI Extraction**
        ↓

        **Train / Validation / Test Split**
        ↓

        **Deep Learning Models**
        ↓

        **Performance Evaluation**
        ↓

        **Proposed Model**
        ↓

        **Explainability / Fairness / Uncertainty Analysis**
        """
    )

    st.info(
        "This dashboard displays the experimental results already generated "
        "by the project. Opening this dashboard does not retrain the models."
    )


# ============================================================
# DATASET RESULTS
# ============================================================

elif page == "📊 Dataset Results":

    st.header("📊 Dataset Results")

    if master_df.empty:
        st.error("master_results.csv was not found.")
    else:

        dataset = st.selectbox(
            "Select Dataset",
            ["Dataset 1", "Dataset 2", "Dataset 3"]
        )

        dataset_map = {
            "Dataset 1": "ISIC2018",
            "Dataset 2": "HAM10000",
            "Dataset 3": "PH2"
        }

        selected_dataset = dataset_map[dataset]

        df = master_df[
            master_df["Dataset"] == selected_dataset
        ].copy()

        st.subheader(f"{dataset} — {selected_dataset}")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        if not df.empty:

            metrics = [
                "Accuracy (%)",
                "Precision (%)",
                "Sensitivity (%)",
                "Specificity (%)",
                "F1-Score (%)",
                "ROC-AUC (%)"
            ]

            available_metrics = [
                m for m in metrics if m in df.columns
            ]

            selected_metric = st.selectbox(
                "Select Performance Metric",
                available_metrics
            )

            chart_df = df[
                ["Model", selected_metric]
            ].set_index("Model")

            st.bar_chart(chart_df)


# ============================================================
# MODEL COMPARISON
# ============================================================

elif page == "🤖 Model Comparison":

    st.header("🤖 Model Comparison Across Datasets")

    if master_df.empty:
        st.error("Master results file not found.")

    else:

        metric = st.selectbox(
            "Select Metric",
            [
                "Accuracy (%)",
                "Precision (%)",
                "Sensitivity (%)",
                "Specificity (%)",
                "F1-Score (%)",
                "ROC-AUC (%)"
            ]
        )

        comparison = master_df[
            ["Dataset", "Model", metric]
        ].copy()

        pivot = comparison.pivot(
            index="Model",
            columns="Dataset",
            values=metric
        )

        st.dataframe(
            pivot.round(4),
            use_container_width=True
        )

        st.subheader(f"{metric} Comparison")

        st.bar_chart(pivot)


# ============================================================
# BEST MODELS
# ============================================================

elif page == "🏆 Best Models":

    st.header("🏆 Best Performing Models")

    if master_df.empty:
        st.error("Master results file not found.")

    else:

        metrics = [
            "Accuracy (%)",
            "Precision (%)",
            "Sensitivity (%)",
            "Specificity (%)",
            "F1-Score (%)",
            "ROC-AUC (%)"
        ]

        selected_metric = st.selectbox(
            "Choose Metric",
            metrics
        )

        best_rows = []

        for dataset in master_df["Dataset"].unique():

            subset = master_df[
                master_df["Dataset"] == dataset
            ]

            idx = subset[selected_metric].idxmax()

            row = subset.loc[idx]

            best_rows.append(
                {
                    "Dataset": dataset,
                    "Best Model": row["Model"],
                    selected_metric: row[selected_metric]
                }
            )

        best_df = pd.DataFrame(best_rows)

        st.dataframe(
            best_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.success(
            "The table shows the highest-performing model for each dataset "
            "according to the selected metric."
        )


# ============================================================
# OVERALL MODEL AVERAGES
# ============================================================

elif page == "📈 Overall Model Averages":

    st.header("📈 Overall Model Averages")

    if average_df.empty:

        st.warning(
            "overall_model_averages.csv was not found."
        )

        st.info(
            "You can generate it from master_results.csv using your "
            "existing calculation command."
        )

    else:

        st.dataframe(
            average_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        metric = st.selectbox(
            "Select Average Metric",
            [
                "Accuracy (%)",
                "Precision (%)",
                "Sensitivity (%)",
                "Specificity (%)",
                "F1-Score (%)",
                "ROC-AUC (%)"
            ]
        )

        chart_df = average_df[
            ["Model", metric]
        ].set_index("Model")

        st.subheader(f"Average {metric}")

        st.bar_chart(chart_df)


# ============================================================
# PROPOSED MODEL
# ============================================================

elif page == "🔬 Proposed Model":

    st.header("🔬 Proposed Model")

    st.markdown(
        """
        ### Proposed Model Concept

        The proposed approach is intended to provide a more comprehensive
        melanoma detection framework rather than relying only on a single
        classification model.

        The overall research framework includes:

        - Image preprocessing
        - Lesion segmentation / ROI extraction
        - Deep learning classification
        - Explainable AI (XAI)
        - Fairness analysis
        - Uncertainty estimation
        - Ablation analysis
        - Statistical validation
        """
    )

    st.divider()

    st.subheader("Proposed Model Performance")

    if not master_df.empty:

        proposed = master_df[
            master_df["Model"].isin(
                ["ProposedModel", "ProposedModelV3"]
            )
        ].copy()

        if not proposed.empty:

            st.dataframe(
                proposed.round(4),
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning(
                "No Proposed Model rows found in master_results.csv."
            )

    st.divider()

    st.subheader("Why the Proposed Model?")

    st.markdown(
        """
        The proposed model is evaluated against established deep learning
        architectures to determine whether the proposed research framework
        provides competitive performance across different melanoma datasets.

        Importantly, performance should be interpreted using multiple metrics,
        not accuracy alone. Sensitivity, specificity, F1-score and ROC-AUC are
        particularly important when evaluating medical classification systems.
        """
    )


# ============================================================
# MASTER TABLE
# ============================================================

elif page == "📋 Master Table":

    st.header("📋 Final Master Results")

    if master_df.empty:

        st.error(
            "results/master_results.csv was not found."
        )

    else:

        st.markdown(
            """
            ### Overall Comparative Performance

            Comparative performance of benchmark and proposed models
            across the three melanoma datasets.
            """
        )

        display_columns = [
            "Model",
            "Dataset",
            "Accuracy (%)",
            "Precision (%)",
            "Sensitivity (%)",
            "F1-Score (%)",
            "ROC-AUC (%)"
        ]

        available_columns = [
            c for c in display_columns
            if c in master_df.columns
        ]

        final_table = master_df[
            available_columns
        ].copy()

        st.dataframe(
            final_table.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Download Master Table")

        csv_data = final_table.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Master Table CSV",
            data=csv_data,
            file_name="Final_Master_Table.csv",
            mime="text/csv"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Melanoma Detection Research Project | Deep Learning | "
    "ISIC2018 | HAM10000 | PH2"
)