import streamlit as st
import numpy as np
import sys
import subprocess
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.inprocessing.prejudice_remover import PrejudiceRemover
from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing
from aif360.metrics import ClassificationMetric

# Ignore the harmless scikit-learn FutureWarnings to keep your terminal clean!
warnings.filterwarnings("ignore", category=FutureWarning)

# --- AIF360 WINDOWS VIRTUAL ENVIRONMENT PATCH ---
def _patch_args(args):
    if isinstance(args, list) and len(args) > 0 and args[0] == 'python':
        args[0] = sys.executable
    return args

_orig_call = subprocess.call
def _patched_call(args, *vargs, **kwargs):
    return _orig_call(_patch_args(args), *vargs, **kwargs)
subprocess.call = _patched_call

_orig_check_output = subprocess.check_output
def _patched_check_output(args, *vargs, **kwargs):
    return _orig_check_output(_patch_args(args), *vargs, **kwargs)
subprocess.check_output = _patched_check_output
# -------------------------------------------------


def apply_mitigation(algorithm_name, dataset_train, dataset_test, priv_groups, unpriv_groups, scaler):
    """
    Applies the selected fairness algorithm and returns the new metrics.
    """
    if algorithm_name == "Reweighing":
        # --- PRE-PROCESSING: Fix the Data ---
        reweighing_algo = Reweighing(unprivileged_groups=unpriv_groups, privileged_groups=priv_groups)
        dataset_transf_train = reweighing_algo.fit_transform(dataset_train)

        X_transf_train_scaled = scaler.transform(dataset_transf_train.features)
        y_transf_train = dataset_transf_train.labels.ravel()

        mitigated_model = LogisticRegression(solver='liblinear', random_state=42)
        mitigated_model.fit(X_transf_train_scaled, y_transf_train, sample_weight=dataset_transf_train.instance_weights)

        test_preds_mitigated = mitigated_model.predict(scaler.transform(dataset_test.features))
        mitigated_accuracy = accuracy_score(dataset_test.labels.ravel(), test_preds_mitigated)

        dataset_test_preds_mitigated = dataset_test.copy()
        dataset_test_preds_mitigated.labels = test_preds_mitigated.reshape(-1, 1)

    elif algorithm_name == "Regularization (Prejudice Remover)":
        # --- IN-PROCESSING
        prot_attr = list(priv_groups[0].keys())[0]
        class_attr = dataset_train.label_names[0]
        
        # Use MinMaxScaler to prevent negative numbers
        min_max_scaler = MinMaxScaler()
        dataset_train_scaled = dataset_train.copy()
        dataset_test_scaled = dataset_test.copy()
        
        dataset_train_scaled.features = min_max_scaler.fit_transform(dataset_train.features)
        dataset_test_scaled.features = min_max_scaler.transform(dataset_test.features)
        
        # Initialize the Prejudice Remover Model
        pr_model = PrejudiceRemover(eta=0.1, sensitive_attr=prot_attr, class_attr=class_attr)
        
        # Fit and predict safely
        pr_model.fit(dataset_train_scaled)
        temp_preds_dataset = pr_model.predict(dataset_test_scaled)
        
        # Inject the new labels into a clean copy
        dataset_test_preds_mitigated = dataset_test.copy()
        dataset_test_preds_mitigated.labels = temp_preds_dataset.labels
        
        mitigated_accuracy = accuracy_score(dataset_test.labels.ravel(), dataset_test_preds_mitigated.labels.ravel())

    elif algorithm_name == "Thresholding (Calibrated Equalized Odds)":
        # --- POST-PROCESSING: 
        # 1. Train a standard, biased baseline model
        X_train_scaled = scaler.transform(dataset_train.features)
        y_train = dataset_train.labels.ravel()

        baseline_model = LogisticRegression(solver='liblinear', random_state=42)
        baseline_model.fit(X_train_scaled, y_train)

        # 2. Get biased predictions AND probabilities 
        dataset_train_preds = dataset_train.copy()
        dataset_train_preds.labels = baseline_model.predict(X_train_scaled).reshape(-1, 1)
        dataset_train_preds.scores = baseline_model.predict_proba(X_train_scaled)[:, 1].reshape(-1, 1)

        dataset_test_preds = dataset_test.copy()
        dataset_test_preds.labels = baseline_model.predict(scaler.transform(dataset_test.features)).reshape(-1, 1)
        dataset_test_preds.scores = baseline_model.predict_proba(scaler.transform(dataset_test.features))[:, 1].reshape(-1, 1)

        # 3. Initialize and fit the Post-Processor (Threshold Approach)
        cpp = CalibratedEqOddsPostprocessing(
            privileged_groups=priv_groups,
            unprivileged_groups=unpriv_groups,
            cost_constraint='fnr',
            seed=42
        )
        cpp = cpp.fit(dataset_train, dataset_train_preds)

        # 4. Transform the biased test predictions into FAIR test predictions
        dataset_test_preds_mitigated = cpp.predict(dataset_test_preds)

        mitigated_accuracy = accuracy_score(dataset_test.labels.ravel(), dataset_test_preds_mitigated.labels.ravel())

    else:
        st.error(f"Algorithm '{algorithm_name}' not recognized.")
        return None

    # --- COMMON EVALUATION PHASE ---
    metric_mitigated = ClassificationMetric(
        dataset_test, 
        dataset_test_preds_mitigated,
        unprivileged_groups=unpriv_groups,
        privileged_groups=priv_groups
    )

    return {
        "accuracy": mitigated_accuracy,
        "stat_parity": metric_mitigated.statistical_parity_difference(),
        "equal_opp": metric_mitigated.equal_opportunity_difference(),
        "disp_impact": metric_mitigated.disparate_impact()
    }