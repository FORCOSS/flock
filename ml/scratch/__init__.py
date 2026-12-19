"""From-scratch NumPy ML algorithms, metrics, and grouped cross-validation for Flock."""

from .cv import cross_val_score, grouped_kfold, learning_curve, validation_curve
from .linear import (
    Lasso,
    LinearRegression,
    LogisticRegressionBinary,
    LogisticRegressionOvR,
    Ridge,
)
from .metrics import (
    accuracy,
    brier_score,
    confusion_matrix,
    expected_calibration_error,
    inertia,
    mae,
    mse,
    precision_recall_f1,
    r2,
    rmse,
    roc_auc_ovr,
    silhouette_score,
)
from .neighbors import KNNClassifier, KNNRegressor, pairwise_distances_chunked
from .preprocessing import StandardScaler, grouped_train_test_split, one_hot
from .unsupervised import KMeans, PCA

__all__ = [
    "StandardScaler",
    "grouped_train_test_split",
    "one_hot",
    "LinearRegression",
    "Ridge",
    "Lasso",
    "LogisticRegressionBinary",
    "LogisticRegressionOvR",
    "pairwise_distances_chunked",
    "KNNClassifier",
    "KNNRegressor",
    "PCA",
    "KMeans",
    "confusion_matrix",
    "accuracy",
    "precision_recall_f1",
    "roc_auc_ovr",
    "mse",
    "rmse",
    "mae",
    "r2",
    "brier_score",
    "expected_calibration_error",
    "inertia",
    "silhouette_score",
    "grouped_kfold",
    "cross_val_score",
    "learning_curve",
    "validation_curve",
]
