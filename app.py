import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bank Marketing Predictor", page_icon="📊", layout="wide")

NUMERIC_LABELS = {
    "age": "Age",
    "campaign": "Contacts This Campaign",
    "pdays": "Days Since Last Contact",
    "previous": "Previous Contacts",
    "emp.var.rate": "Employment Variation Rate",
    "cons.price.idx": "Consumer Price Index",
    "cons.conf.idx": "Consumer Confidence Index",
    "euribor3m": "Euribor 3-Month Rate",
    "nr.employed": "Number of Employees",
}

CATEGORY_LABELS = {
    "job": "Job",
    "marital": "Marital Status",
    "education": "Education",
    "default": "Credit in Default",
    "housing": "Housing Loan",
    "loan": "Personal Loan",
    "contact": "Contact Type",
    "month": "Contact Month",
    "day_of_week": "Day of Week",
    "poutcome": "Previous Campaign Outcome",
}

CHARTS = [
    (
        "01_target_class_balance.png",
        "Target Class Imbalance",
        "Class distribution before modelling: 36,548 'no' (88.73%) vs. 4,640 'yes' (11.27%).",
    ),
    (
        "02_model_comparison.png",
        "Model Comparison: Overfitting vs. Pruning vs. Class Balancing",
        "Verified train/test accuracy, precision, recall and F1 for the three decision tree variants (no 'duration').",
    ),
    (
        "03_confusion_matrix_balanced.png",
        "Confusion Matrix - Balanced Decision Tree (depth=5)",
        "Held-out test set predictions from the deployed model, tuned to capture more potential subscribers.",
    ),
    (
        "04_feature_importance.png",
        "Top 10 Feature Importances",
        "Impurity-based importances from the deployed balanced tree; macroeconomic indicators dominate.",
    ),
    (
        "05_decision_tree_top3.png",
        "Balanced Decision Tree - Top 3 Decision Levels",
        "The first three levels of the deployed tree; 'nr.employed' is the root split.",
    ),
]

METRICS_TABLE = pd.DataFrame(
    [
        ["Baseline (No Limit)", 99.52, 84.11, 31.63, 35.34, 33.38],
        ["Pruned (max_depth=5)", 90.32, 90.09, 65.22, 25.86, 37.04],
        ["Balanced (max_depth=5, class_weight='balanced')", 84.56, 84.82, 39.18, 62.82, 48.26],
    ],
    columns=["Model", "Train Acc (%)", "Test Acc (%)", "Precision yes (%)", "Recall yes (%)", "F1 yes (%)"],
)

PRESETS = {
    "Likely Subscriber Example": {
        "age": 41,
        "job": "admin.",
        "marital": "divorced",
        "education": "high.school",
        "default": "no",
        "housing": "no",
        "loan": "no",
        "contact": "telephone",
        "month": "apr",
        "day_of_week": "thu",
        "campaign": 2,
        "pdays": 999,
        "previous": 0,
        "poutcome": "nonexistent",
        "emp.var.rate": -1.8,
        "cons.price.idx": 93.749,
        "cons.conf.idx": -34.6,
        "euribor3m": 0.635,
        "nr.employed": 5008.7,
    },
    "Unlikely Subscriber Example": {
        "age": 38,
        "job": "services",
        "marital": "married",
        "education": "basic.9y",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "apr",
        "day_of_week": "thu",
        "campaign": 1,
        "pdays": 999,
        "previous": 1,
        "poutcome": "failure",
        "emp.var.rate": -1.8,
        "cons.price.idx": 93.075,
        "cons.conf.idx": -47.1,
        "euribor3m": 1.483,
        "nr.employed": 5099.1,
    },
}


@st.cache_resource
def load_bundle():
    return joblib.load("model_bundle.joblib")


bundle = load_bundle()
model = bundle["model"]
feature_columns = bundle["feature_columns"]
cat_options = bundle["cat_options"]
num_medians = bundle["num_medians"]

DEFAULT_PROFILE = {col: float(num_medians[col]) for col in num_medians}
DEFAULT_PROFILE.update({col: options[0] for col, options in cat_options.items()})


def init_state():
    for key, value in DEFAULT_PROFILE.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_preset(profile):
    for key, value in profile.items():
        st.session_state[key] = value


def format_number(value):
    return f"{value:,.3f}".rstrip("0").rstrip(".") if abs(value) < 1000 else f"{value:,.1f}"


def build_decision_path(encoded_row):
    tree = model.tree_
    values = encoded_row.astype(float).to_numpy()
    node = 0
    steps = []
    while tree.children_left[node] != -1:
        feature_name = feature_columns[tree.feature[node]]
        threshold = float(tree.threshold[node])
        customer_value = float(values[tree.feature[node]])
        goes_left = customer_value <= threshold
        if feature_name in NUMERIC_LABELS:
            label = NUMERIC_LABELS[feature_name]
            rule = f"{label} {'≤' if goes_left else '>'} {format_number(threshold)}"
            shown_value = format_number(customer_value)
        else:
            prefix, category = feature_name.split("_", 1)
            label = CATEGORY_LABELS.get(prefix, prefix)
            rule = f"{label} {'≠' if goes_left else '='} {category}"
            shown_value = "No" if goes_left else "Yes"
        steps.append(
            {
                "Step": len(steps) + 1,
                "Decision Rule": rule,
                "Customer Value": shown_value,
                "Branch": "Left" if goes_left else "Right",
            }
        )
        node = tree.children_left[node] if goes_left else tree.children_right[node]
    leaf_weights = tree.value[node][0].astype(float)
    leaf_share = leaf_weights / leaf_weights.sum()
    return pd.DataFrame(steps), float(leaf_share[1]), node


init_state()

st.title("Bank Term Deposit Predictor")
st.caption(
    "Decision Tree Classifier on the UCI Bank Marketing dataset | "
    "Balanced model (max_depth=5, class_weight='balanced') | "
    "Test Accuracy 84.82% | Recall (yes) 62.82% | F1 (yes) 48.26% | "
    "'duration' excluded to prevent data leakage"
)

tab_predict, tab_insights, tab_about = st.tabs(
    ["Single Prediction", "Model Insights & Charts", "About / Methodology"]
)

with tab_predict:
    st.subheader("Try a Preset Customer")
    preset_cols = st.columns([1, 1, 1])
    with preset_cols[0]:
        st.button(
            "Likely Subscriber Example",
            on_click=apply_preset,
            args=(PRESETS["Likely Subscriber Example"],),
            width="stretch",
        )
    with preset_cols[1]:
        st.button(
            "Unlikely Subscriber Example",
            on_click=apply_preset,
            args=(PRESETS["Unlikely Subscriber Example"],),
            width="stretch",
        )
    with preset_cols[2]:
        st.button(
            "Reset to Dataset Medians",
            on_click=apply_preset,
            args=(DEFAULT_PROFILE,),
            width="stretch",
        )
    st.caption("Presets are real customer rows from the dataset used for verification.")

    with st.form("prediction_form"):
        st.subheader("Customer Profile")
        col1, col2 = st.columns(2)
        with col1:
            st.number_input("Age", min_value=18, max_value=95, step=1, key="age")
            st.selectbox("Job", cat_options["job"], key="job")
            st.selectbox("Marital Status", cat_options["marital"], key="marital")
            st.selectbox("Education", cat_options["education"], key="education")
        with col2:
            st.selectbox("Credit in Default?", cat_options["default"], key="default")
            st.selectbox("Housing Loan?", cat_options["housing"], key="housing")
            st.selectbox("Personal Loan?", cat_options["loan"], key="loan")

        st.subheader("Campaign Details")
        col3, col4 = st.columns(2)
        with col3:
            st.selectbox("Contact Type", cat_options["contact"], key="contact")
            st.selectbox("Contact Month", cat_options["month"], key="month")
            st.selectbox("Day of Week", cat_options["day_of_week"], key="day_of_week")
        with col4:
            st.number_input("Contacts This Campaign", min_value=1, max_value=50, step=1, key="campaign")
            st.number_input("Previous Contacts", min_value=0, max_value=20, step=1, key="previous")
            st.number_input("Days Since Last Contact (999 = never)", min_value=0, max_value=999, step=1, key="pdays")
            st.selectbox("Previous Campaign Outcome", cat_options["poutcome"], key="poutcome")

        with st.expander("Macroeconomic Indicators (Pre-filled with Dataset Medians)"):
            m1, m2 = st.columns(2)
            with m1:
                st.number_input("Employment Variation Rate", format="%.2f", key="emp.var.rate")
                st.number_input("Consumer Price Index", format="%.3f", key="cons.price.idx")
                st.number_input("Consumer Confidence Index", format="%.1f", key="cons.conf.idx")
            with m2:
                st.number_input("Euribor 3-Month Rate", format="%.3f", key="euribor3m")
                st.number_input("Number of Employees", format="%.1f", key="nr.employed")

        submitted = st.form_submit_button("Predict Subscription", type="primary", width="stretch")

    if submitted:
        row = {col: st.session_state[col] for col in DEFAULT_PROFILE}
        input_df = pd.DataFrame([row])
        input_encoded = pd.get_dummies(input_df)
        input_aligned = input_encoded.reindex(columns=feature_columns, fill_value=0)

        pred = int(model.predict(input_aligned)[0])
        prob_yes = float(model.predict_proba(input_aligned)[0][1])
        path_df, leaf_yes_share, leaf_node = build_decision_path(input_aligned.iloc[0])

        st.divider()
        st.subheader("Prediction Result")
        res1, res2, res3 = st.columns(3)
        res1.metric("Outcome", "Likely to Subscribe" if pred == 1 else "Unlikely to Subscribe")
        res2.metric("Estimated P(Yes)", f"{prob_yes * 100:.1f}%")
        res3.metric("Tree Depth Reached", f"{len(path_df)} splits (leaf #{leaf_node})")
        st.progress(prob_yes)
        st.caption(
            "Because class_weight='balanced' was used, probabilities reflect balanced training "
            "to maximize recall of potential buyers rather than raw campaign conversion rates."
        )

        st.subheader("Why the Model Decided This")
        st.markdown("**Decision path taken by this customer through the tree:**")
        st.table(path_df)
        st.markdown("**Key factors along this path:**")
        for _, step in path_df.iterrows():
            st.markdown(
                f"- Step {step['Step']}: `{step['Decision Rule']}` "
                f"(customer value: **{step['Customer Value']}** → {step['Branch']} branch)"
            )
        st.info(
            f"This customer landed in a leaf where {leaf_yes_share * 100:.1f}% of the "
            "weighted training samples belong to the 'yes' class."
        )

        with st.expander("Global Top 5 Features (computed from the deployed model)"):
            importance = pd.Series(model.feature_importances_, index=feature_columns)
            importance = importance.sort_values(ascending=False).head(5)
            top_df = pd.DataFrame(
                {
                    "Feature": importance.index,
                    "Importance (%)": (importance.values * 100).round(2),
                }
            )
            st.table(top_df)
            st.caption(
                "The root split is 'nr.employed', a macroeconomic proxy for the campaign period; "
                "see the About / Methodology tab for why this matters."
            )

with tab_insights:
    st.subheader("Model Insights & Charts")
    st.write(
        "All charts below were generated from the cleaned dataset and the three trained "
        "decision tree variants in `task_03_decision_tree.ipynb`."
    )
    for filename, title, caption in CHARTS:
        st.markdown(f"### {title}")
        st.image(f"charts/{filename}", caption=caption, width="stretch")
        st.divider()

with tab_about:
    st.subheader("About / Methodology")

    st.markdown("### Objective")
    st.write(
        "Predict whether a bank marketing contact will result in a term deposit subscription "
        "(`y = yes`) using only demographic, behavioral and macroeconomic information available "
        "before the call, via a Decision Tree Classifier."
    )

    st.markdown("### Dataset & Cleaning")
    st.markdown(
        "- Source: UCI Bank Marketing (`bank-additional-full.csv`), semicolon-separated; "
        "41,188 rows x 21 columns.\n"
        "- Removed 12 duplicate rows → **41,176 rows**; **0 missing NaN values**.\n"
        "- Hidden `'unknown'` categories retained as their own levels: "
        "job=330, marital=80, education=1,730, default=8,596, housing=990, loan=990.\n"
        "- Target balance: `no` = 36,548 (88.73%), `yes` = 4,640 (11.27%).\n"
        "- One-hot encoding with `pd.get_dummies(..., drop_first=False)` → **62 features**.\n"
        "- Stratified 80/20 train-test split (`random_state=42`)."
    )

    st.markdown("### Data Leakage Prevention")
    st.warning(
        "The `duration` column (last call duration in seconds) is DROPPED before training. "
        "It is only known after the call finishes, so including it would leak the outcome and "
        "produce unrealistically high accuracy that cannot be used to plan a campaign."
    )

    st.markdown("### Class Imbalance & Model Selection")
    st.write(
        "With only 11.27% positive cases, an unpruned tree memorizes the training data "
        "(99.52% train vs. 84.11% test accuracy) and misses most buyers. Limiting depth to 5 "
        "removes overfitting, and `class_weight='balanced'` raises recall of potential "
        "subscribers at a modest precision cost — the best F1 (yes) of the three candidates."
    )
    st.table(METRICS_TABLE)
    st.caption("All metrics computed on the held-out 20% stratified test set (no 'duration').")

    st.markdown("### Interpretation & Limitations")
    st.markdown(
        "- Each prediction is explained by the exact sequence of tree splits for that customer.\n"
        "- `nr.employed` and `cons.conf.idx` dominate because they proxy the macroeconomic "
        "environment and campaign period rather than individual traits.\n"
        "- Balanced class weights shift predicted probabilities upward; treat them as relative "
        "rankings, not literal campaign conversion rates.\n"
        "- `pdays = 999` means the customer had not been contacted in a previous campaign."
    )

    st.markdown("### Running Locally")
    st.code(
        "pip install -r requirements.txt\n"
        "jupyter notebook task_03_decision_tree.ipynb\n"
        "streamlit run app.py",
        language="bash",
    )
