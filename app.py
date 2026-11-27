"""Streamlit UI for Loan Eligibility Prediction."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from model import (
    FEATURE_COLUMNS,
    MODEL_NAMES,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    ModelBundle,
    load_dataset,
    predict_batch,
    predict_single,
    train_and_evaluate,
)

st.set_page_config(
    page_title="Loan Eligibility Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .result-card {
        padding: 1.25rem 1.5rem;
        border-radius: 0.75rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .result-approved {
        background-color: rgba(16, 185, 129, 0.12);
        border-left-color: #10b981;
    }
    .result-rejected {
        background-color: rgba(239, 68, 68, 0.12);
        border-left-color: #ef4444;
    }
    .result-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .result-subtitle {
        font-size: 0.95rem;
        opacity: 0.9;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training loan prediction models...")
def get_model_bundle(use_pca: bool) -> ModelBundle:
    """Cache trained pipelines and evaluation metrics per preprocessing mode."""
    return train_and_evaluate(TRAIN_CSV_PATH, use_pca=use_pca)


@st.cache_data
def get_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test datasets."""
    return load_dataset(TRAIN_CSV_PATH), load_dataset(TEST_CSV_PATH)


DEFAULTS = {
    "gender": "Male",
    "married": "Yes",
    "dependents": "0",
    "education": "Graduate",
    "self_employed": "No",
    "property_area": "Semiurban",
    "applicant_income": 5000.0,
    "coapplicant_income": 1500.0,
    "loan_amount": 130.0,
    "loan_term": 360,
    "credit_history": 1.0,
}

SAMPLE_APPROVED = {
    "gender": "Male",
    "married": "Yes",
    "dependents": "1",
    "education": "Graduate",
    "self_employed": "No",
    "property_area": "Semiurban",
    "applicant_income": 6500.0,
    "coapplicant_income": 2000.0,
    "loan_amount": 140.0,
    "loan_term": 360,
    "credit_history": 1.0,
}

SAMPLE_REJECTED = {
    "gender": "Male",
    "married": "No",
    "dependents": "0",
    "education": "Not Graduate",
    "self_employed": "No",
    "property_area": "Rural",
    "applicant_income": 2400.0,
    "coapplicant_income": 0.0,
    "loan_amount": 180.0,
    "loan_term": 360,
    "credit_history": 0.0,
}

TERM_OPTIONS = [12, 36, 60, 84, 120, 180, 240, 300, 360, 480]


def _init_session_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _apply_preset(preset: dict) -> None:
    for key, value in preset.items():
        st.session_state[key] = value


def _load_test_row(test_df: pd.DataFrame) -> None:
    loan_id = st.session_state.get("selected_test_id")
    if not loan_id:
        return
    row = test_df.loc[test_df["Loan_ID"] == loan_id].iloc[0]

    def _safe_str(val, valid_choices, fallback):
        if pd.isna(val) or str(val).strip() not in valid_choices:
            return fallback
        return str(val).strip()

    def _safe_num(val, fallback):
        if pd.isna(val):
            return fallback
        return float(val)

    st.session_state["gender"] = _safe_str(row["Gender"], ["Male", "Female"], "Male")
    st.session_state["married"] = _safe_str(row["Married"], ["Yes", "No"], "Yes")
    st.session_state["dependents"] = _safe_str(
        row["Dependents"], ["0", "1", "2", "3+"], "0"
    )
    st.session_state["education"] = _safe_str(
        row["Education"], ["Graduate", "Not Graduate"], "Graduate"
    )
    st.session_state["self_employed"] = _safe_str(
        row["Self_Employed"], ["No", "Yes"], "No"
    )
    st.session_state["property_area"] = _safe_str(
        row["Property_Area"], ["Urban", "Semiurban", "Rural"], "Urban"
    )
    st.session_state["applicant_income"] = _safe_num(row["ApplicantIncome"], 4000.0)
    st.session_state["coapplicant_income"] = _safe_num(row["CoapplicantIncome"], 0.0)
    st.session_state["loan_amount"] = _safe_num(row["LoanAmount"], 130.0)

    term_val = int(_safe_num(row["Loan_Amount_Term"], 360))
    st.session_state["loan_term"] = (
        term_val if term_val in TERM_OPTIONS else min(TERM_OPTIONS, key=lambda x: abs(x - term_val))
    )
    credit_val = _safe_num(row["Credit_History"], 1.0)
    st.session_state["credit_history"] = 1.0 if credit_val >= 0.5 else 0.0


def main() -> None:
    _init_session_state()
    train_df, test_df = get_datasets()

    # Sidebar configuration
    with st.sidebar:
        st.title("🏦 Loan Prediction")
        st.caption(
            "Built from `LoanPrediction.ipynb` with scikit-learn pipelines trained on `train.csv`."
        )

        prep_mode = st.radio(
            "Preprocessing Mode",
            options=[
                "Full Features Pipeline (Recommended)",
                "2D PCA (Notebook Mode)",
            ],
            index=0,
            help=(
                "Full Features preserves all encoded attributes (including Credit History). "
                "2D PCA compresses features to 2 principal components as in LoanPrediction.ipynb."
            ),
        )
        use_pca = prep_mode == "2D PCA (Notebook Mode)"
        bundle = get_model_bundle(use_pca=use_pca)

        default_idx = MODEL_NAMES.index(bundle.best_model_name)
        selected_model = st.selectbox(
            "Classification Model",
            options=MODEL_NAMES,
            index=default_idx,
        )

        selected_row = bundle.metrics_df.loc[
            bundle.metrics_df["Model"] == selected_model
        ].iloc[0]

        st.subheader("Selected Model Metrics")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{selected_row['Accuracy (%)']:.1f}%")
        c2.metric("F1 Score", f"{selected_row['F1 Score (%)']:.1f}%")
        c3, c4 = st.columns(2)
        c3.metric("Precision", f"{selected_row['Precision (%)']:.1f}%")
        c4.metric("Recall", f"{selected_row['Recall (%)']:.1f}%")

        st.divider()
        st.caption(
            f"Training samples: **{len(train_df)}** | Test samples: **{len(test_df)}**"
        )
        if selected_model == bundle.best_model_name:
            st.success(f"Top performing model: {bundle.best_model_name}")

    st.title("Loan Eligibility Prediction System")
    st.write(
        "Predict whether a home loan application will be **Approved (`Y`)** or **Not Approved (`N`)** "
        "using the six classifiers from your notebook."
    )

    tab_single, tab_batch, tab_insights = st.tabs(
        [
            "Single Applicant Prediction",
            "Batch Prediction (CSV / test.csv)",
            "Model Comparison & Data Insights",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Single Applicant Prediction
    # ------------------------------------------------------------------
    with tab_single:
        st.subheader("Quick-Fill Presets")
        p_col1, p_col2, p_col3, p_col4 = st.columns([1.2, 1.2, 1.8, 1.2])
        with p_col1:
            st.button(
                "Load Sample Approved",
                on_click=_apply_preset,
                args=(SAMPLE_APPROVED,),
                width="stretch",
            )
        with p_col2:
            st.button(
                "Load Sample Rejected",
                on_click=_apply_preset,
                args=(SAMPLE_REJECTED,),
                width="stretch",
            )
        with p_col3:
            st.selectbox(
                "Pick Loan_ID from test.csv",
                options=test_df["Loan_ID"].tolist(),
                key="selected_test_id",
                label_visibility="collapsed",
            )
        with p_col4:
            st.button(
                "Load Test Row",
                on_click=_load_test_row,
                args=(test_df,),
                width="stretch",
            )

        st.divider()

        with st.form("loan_prediction_form"):
            col_left, col_right = st.columns(2)

            with col_left:
                st.markdown("**Applicant Profile**")
                gender = st.selectbox("Gender", ["Male", "Female"], key="gender")
                married = st.selectbox("Married", ["Yes", "No"], key="married")
                dependents = st.selectbox(
                    "Dependents", ["0", "1", "2", "3+"], key="dependents"
                )
                education = st.selectbox(
                    "Education", ["Graduate", "Not Graduate"], key="education"
                )
                self_employed = st.selectbox(
                    "Self Employed", ["No", "Yes"], key="self_employed"
                )
                property_area = st.selectbox(
                    "Property Area",
                    ["Urban", "Semiurban", "Rural"],
                    key="property_area",
                )

            with col_right:
                st.markdown("**Financial & Credit Details**")
                applicant_income = st.number_input(
                    "Applicant Monthly Income",
                    min_value=0.0,
                    max_value=200000.0,
                    step=250.0,
                    key="applicant_income",
                )
                coapplicant_income = st.number_input(
                    "Coapplicant Monthly Income",
                    min_value=0.0,
                    max_value=200000.0,
                    step=250.0,
                    key="coapplicant_income",
                )
                loan_amount = st.number_input(
                    "Loan Amount (in thousands)",
                    min_value=1.0,
                    max_value=2000.0,
                    step=5.0,
                    key="loan_amount",
                    help="Dataset stores loan amount in thousands (e.g., 130 = 130,000).",
                )
                loan_term = st.selectbox(
                    "Loan Amount Term (months)",
                    options=TERM_OPTIONS,
                    key="loan_term",
                )
                credit_history = st.selectbox(
                    "Credit History",
                    options=[1.0, 0.0],
                    format_func=lambda x: (
                        "1.0 — Meets Credit Guidelines"
                        if x == 1.0
                        else "0.0 — No / Poor Credit History"
                    ),
                    key="credit_history",
                )

            submitted = st.form_submit_button(
                "Predict Loan Eligibility", type="primary", width="stretch"
            )

        if submitted or "last_result" in st.session_state:
            applicant_payload = {
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": float(loan_term),
                "Credit_History": float(credit_history),
                "Property_Area": property_area,
            }
            if submitted or st.session_state.get("last_model") != selected_model or st.session_state.get("last_pca") != use_pca:
                st.session_state["last_result"] = predict_single(
                    bundle, selected_model, applicant_payload
                )
                st.session_state["last_model"] = selected_model
                st.session_state["last_pca"] = use_pca

            result = st.session_state["last_result"]
            prob = result["approval_probability"]
            prob_text = (
                f"Estimated Approval Probability: **{prob * 100:.1f}%**"
                if prob is not None
                else "Probability estimate unavailable for this classifier."
            )

            if result["approved"]:
                st.markdown(
                    f"""
                    <div class="result-card result-approved">
                        <p class="result-title">✅ Loan Approved (Loan_Status = Y)</p>
                        <p class="result-subtitle">Model: <strong>{selected_model}</strong> &nbsp;|&nbsp; {prob_text}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-card result-rejected">
                        <p class="result-title">❌ Loan Not Approved (Loan_Status = N)</p>
                        <p class="result-subtitle">Model: <strong>{selected_model}</strong> &nbsp;|&nbsp; {prob_text}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if prob is not None:
                st.progress(min(max(prob, 0.0), 1.0))

            # Financial snapshot metrics
            total_income = applicant_income + coapplicant_income
            annual_income = total_income * 12.0
            loan_full = loan_amount * 1000.0
            monthly_installment = loan_full / loan_term if loan_term > 0 else 0.0
            income_ratio = (loan_full / annual_income) if annual_income > 0 else 0.0

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Monthly Income", f"{total_income:,.0f}")
            m2.metric("Loan / Annual Income", f"{income_ratio:.2f}x")
            m3.metric("Base Monthly Principal", f"{monthly_installment:,.0f}")

            with st.expander("Cross-Model Consensus (All 6 Classifiers)", expanded=True):
                st.dataframe(
                    result["consensus_df"],
                    width="stretch",
                    hide_index=True,
                )

    # ------------------------------------------------------------------
    # Tab 2: Batch Prediction
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Loan Prediction")
        source_choice = st.radio(
            "Choose Input Dataset",
            options=["Provided test.csv (367 applicants)", "Upload Custom CSV"],
            horizontal=True,
        )

        batch_df = None
        if source_choice == "Provided test.csv (367 applicants)":
            batch_df = test_df
        else:
            uploaded = st.file_uploader(
                "Upload CSV containing applicant features",
                type=["csv"],
                help=f"Required columns: {', '.join(FEATURE_COLUMNS)}",
            )
            if uploaded is not None:
                batch_df = pd.read_csv(uploaded)

        if batch_df is not None:
            try:
                preds_df = predict_batch(bundle, selected_model, batch_df)
            except ValueError as exc:
                st.error(f"Invalid CSV format: {exc}")
            else:
                total_rows = len(preds_df)
                approved_count = int((preds_df["Predicted_Loan_Status"] == "Y").sum())
                rejected_count = total_rows - approved_count
                approval_rate = (approved_count / total_rows * 100) if total_rows else 0.0

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Applicants", total_rows)
                k2.metric("Predicted Approved (Y)", approved_count)
                k3.metric("Predicted Rejected (N)", rejected_count)
                k4.metric("Approval Rate", f"{approval_rate:.1f}%")

                filter_opt = st.selectbox(
                    "Filter Results",
                    options=["All", "Approved (Y)", "Not Approved (N)"],
                )
                view_df = preds_df
                if filter_opt == "Approved (Y)":
                    view_df = preds_df[preds_df["Predicted_Loan_Status"] == "Y"]
                elif filter_opt == "Not Approved (N)":
                    view_df = preds_df[preds_df["Predicted_Loan_Status"] == "N"]

                st.dataframe(view_df, width="stretch", hide_index=True)

                csv_bytes = preds_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Predictions as CSV",
                    data=csv_bytes,
                    file_name="loan_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )

    # ------------------------------------------------------------------
    # Tab 3: Model Comparison & Data Insights
    # ------------------------------------------------------------------
    with tab_insights:
        st.subheader("Classifier Benchmark (Stratified 1/3 Test Split)")
        col_tbl, col_cm = st.columns([1.6, 1.0])

        with col_tbl:
            st.dataframe(
                bundle.metrics_df,
                width="stretch",
                hide_index=True,
            )
            chart_df = bundle.metrics_df.set_index("Model")[
                ["Accuracy (%)", "F1 Score (%)"]
            ]
            st.bar_chart(chart_df)

        with col_cm:
            st.markdown(f"**Confusion Matrix — {selected_model}**")
            cm = bundle.confusion_matrices[selected_model]
            cm_df = pd.DataFrame(
                cm,
                index=["Actual: N (0)", "Actual: Y (1)"],
                columns=["Predicted: N (0)", "Predicted: Y (1)"],
            )
            st.dataframe(cm_df, width="stretch")
            st.caption(
                "Evaluated on 205 held-out records from `train.csv` (`test_size=1/3`, `random_state=0`)."
            )

        st.divider()
        st.subheader("Training Dataset Insights (`train.csv`)")

        approved_total = int((train_df["Loan_Status"] == "Y").sum())
        d1, d2, d3 = st.columns(3)
        d1.metric("Total Training Records", len(train_df))
        d2.metric("Historical Approval Rate", f"{approved_total / len(train_df) * 100:.1f}%")
        d3.metric("Median Loan Amount", f"{train_df['LoanAmount'].median():.0f}k")

        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown("**Approval Rate by Credit History (%)**")
            ch_rate = (
                train_df.assign(Approved=(train_df["Loan_Status"] == "Y").astype(int))
                .dropna(subset=["Credit_History"])
                .groupby("Credit_History")["Approved"]
                .mean()
                * 100
            )
            ch_rate.index = [f"Credit={idx}" for idx in ch_rate.index]
            st.bar_chart(ch_rate)

        with e2:
            st.markdown("**Approval Rate by Property Area (%)**")
            pa_rate = (
                train_df.assign(Approved=(train_df["Loan_Status"] == "Y").astype(int))
                .groupby("Property_Area")["Approved"]
                .mean()
                * 100
            )
            st.bar_chart(pa_rate)

        with e3:
            st.markdown("**Approval Rate by Education (%)**")
            ed_rate = (
                train_df.assign(Approved=(train_df["Loan_Status"] == "Y").astype(int))
                .groupby("Education")["Approved"]
                .mean()
                * 100
            )
            st.bar_chart(ed_rate)


if __name__ == "__main__":
    main()
