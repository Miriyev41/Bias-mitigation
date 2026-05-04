import streamlit as st
import pandas as pd

# --- IMPORT OUR BACKEND MODULES ---
from utils.data_loader import load_and_prep_data
from utils.models import train_baseline
from utils.mitigation import apply_mitigation
from utils.visualizer import create_fairness_graphs

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Fairness Pipeline | Master's Thesis",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- SIDEBAR CONTROLS ---
st.sidebar.title("⚙️ Pipeline Controls")

# 1. Protected Attribute
st.sidebar.subheader("1. Target Attribute")
attribute = st.sidebar.selectbox(
    "Select the demographic to test:", 
    ["Sex (Male vs Female)", "Age (Old vs Young)"]
)

# 2. Mitigation Strategy Category
st.sidebar.subheader("2. Mitigation Strategy")
strategy_category = st.sidebar.selectbox(
    "Select Pipeline Stage:",
    ["Pre-processing", "In-processing", "Post-processing"]
)

# 3. Specific Algorithm & Approach Mapping
if strategy_category == "Pre-processing":
    algorithm = st.sidebar.selectbox("Select Algorithm:", ["Reweighing"])
    approach_name = "Data Rebalancing (Reweighing)"
elif strategy_category == "In-processing":
    algorithm = st.sidebar.selectbox("Select Algorithm:", ["Regularization (Prejudice Remover)"])
    approach_name = "Algorithmic Regularization (Prejudice Remover)"
else:
    algorithm = st.sidebar.selectbox("Select Algorithm:", ["Thresholding (Calibrated Equalized Odds)"])
    approach_name = "Decision Thresholding (Calibrated Equalized Odds)"

st.sidebar.markdown("---")

# --- DATA AUDIT SECTION (PROOF OF DATA SIZE) ---
dataset_train, dataset_test, priv_groups, unpriv_groups = load_and_prep_data(attribute)

train_n = len(dataset_train.features)
test_n = len(dataset_test.features)
total_n = train_n + test_n

st.sidebar.subheader("📊 Dataset Audit")
st.sidebar.markdown(f"**Total Records Found:** {total_n}")

# Create a small bar chart in the sidebar to show the split visually
audit_data = pd.DataFrame({
    "Category": ["Training Set", "Test Set"],
    "Count": [train_n, test_n]
})
st.sidebar.bar_chart(audit_data.set_index("Category"))

st.sidebar.info(f"The model trains on **{train_n}** samples and validates on **{test_n}** unseen samples.")

run_button = st.sidebar.button("Run Fairness Pipeline 🚀", type="primary", use_container_width=True)


# --- MAIN DASHBOARD UI ---
st.title("Bias Detection & Mitigation Dashboard")
st.markdown(f"### End-to-End Fairness Pipeline: {attribute}")

tab1, tab2, tab3 = st.tabs([
    "📊 1. Dataset Overview", 
    "🚨 2. Baseline Detection", 
    "✅ 3. Mitigation & Graphs"
])

# --- TAB 1: DATA TABLES ---
with tab1:
    st.subheader("Dataset Demographics & Summary")
    st.info(f"Note: This table shows a preview of the first 100 rows. The calculations use all **{total_n}** records.")
    st.write(f"Currently isolating the **{attribute.split(' ')[0]}** attribute.")
    df_train, _ = dataset_train.convert_to_dataframe()
    st.dataframe(df_train.head(100), width="stretch")

# --- TAB 2 & 3 EXECUTION LOGIC ---
if run_button:
    # 1. Run Baseline
    baseline_results = train_baseline(dataset_train, dataset_test, priv_groups, unpriv_groups)
    
    # 2. Run Mitigation
    mitigated_results = apply_mitigation(
        algorithm, dataset_train, dataset_test, priv_groups, unpriv_groups, baseline_results['scaler']
    )

    with tab2:
        st.subheader("Phase 1: Baseline Model Analysis")
        st.write(f"✅ Baseline model trained on **{train_n}** instances and validated on **{test_n}** instances.")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Baseline Accuracy", f"{baseline_results['accuracy'] * 100:.2f}%")
        col2.metric("Statistical Parity", f"{baseline_results['stat_parity']:.4f}")
        col3.metric("Equal Opportunity", f"{baseline_results['equal_opp']:.4f}")
        col4.metric("Disparate Impact", f"{baseline_results['disp_impact']:.4f}")
        st.warning("**Detection Result:** The model has absorbed historical bias. The evaluation was performed on unseen test data to ensure statistical validity.")

    with tab3:
        st.subheader(f"Phase 2: Mitigation Strategy")
        st.success(f"**Applied Strategy:** {approach_name}")
        
        col1, col2, col3, col4 = st.columns(4)
        acc_delta = mitigated_results['accuracy'] - baseline_results['accuracy']
        
        col1.metric("Mitigated Accuracy", f"{mitigated_results['accuracy'] * 100:.2f}%", f"{acc_delta * 100:.2f}% (Trade-off)")
        col2.metric("New Statistical Parity", f"{mitigated_results['stat_parity']:.4f}")
        col3.metric("New Equal Opportunity", f"{mitigated_results['equal_opp']:.4f}")
        col4.metric("New Disparate Impact", f"{mitigated_results['disp_impact']:.4f}")
        
        st.markdown("---")
        st.subheader("Visual Performance Comparison")
        create_fairness_graphs(baseline_results, mitigated_results)

else:
    with tab2:
        st.info("👈 Click **'Run Fairness Pipeline 🚀'** to begin the automated training process.")
    with tab3:
        st.info("👈 Click **'Run Fairness Pipeline 🚀'** to view the comparative fairness analysis.")