from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from aif360.metrics import ClassificationMetric

def train_baseline(dataset_train, dataset_test, priv_groups, unpriv_groups):
    """
    Trains a baseline Logistic Regression model and calculates fairness metrics.
    """
    # 1. Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(dataset_train.features)
    y_train = dataset_train.labels.ravel()
    
    X_test_scaled = scaler.transform(dataset_test.features)
    y_test = dataset_test.labels.ravel()

    # 2. Train Baseline Model
    baseline_model = LogisticRegression(solver='liblinear', random_state=42)
    baseline_model.fit(X_train_scaled, y_train)

    # 3. Make Predictions
    test_preds = baseline_model.predict(X_test_scaled)
    baseline_accuracy = accuracy_score(y_test, test_preds)

    # 4. Calculate Bias Metrics
    dataset_test_preds = dataset_test.copy()
    dataset_test_preds.labels = test_preds.reshape(-1, 1)

    metric_baseline = ClassificationMetric(
        dataset_test, 
        dataset_test_preds,
        unprivileged_groups=unpriv_groups,
        privileged_groups=priv_groups
    )

    # Return a dictionary containing all the calculated math
    return {
        "model": baseline_model,
        "scaler": scaler,
        "accuracy": baseline_accuracy,
        "stat_parity": metric_baseline.statistical_parity_difference(),
        "equal_opp": metric_baseline.equal_opportunity_difference(),
        "disp_impact": metric_baseline.disparate_impact(),
        "dataset_test_preds": dataset_test_preds
    }