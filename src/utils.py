import os
import sys

import dill
import yaml
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from src.exception import CustomException


def save_object(file_path, obj):
    """Serialize a Python object to disk using dill."""
    try:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    """Load a dill-serialized Python object from disk."""
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys)


def load_yaml_config(file_path: str) -> dict:
    """Load a YAML configuration file and validate that it parses to a mapping."""
    try:
        with open(file_path, "r", encoding="utf-8") as file_obj:
            config = yaml.safe_load(file_obj)

        if config is None:
            return {}
        if not isinstance(config, dict):
            raise ValueError(f"Expected a YAML mapping in '{file_path}', got {type(config).__name__}")

        return config

    except Exception as e:
        raise CustomException(e, sys)


def diagnose_fit(
    train_score: float,
    cv_score: float,
    cv_std: float,
    underfit_threshold: float = 0.60,
    overfit_gap_threshold: float = 0.10,
    cv_std_threshold: float = 0.10,
) -> str:
    """Classify training vs. CV performance to surface underfitting, overfitting, or high variance."""
    gap = train_score - cv_score
    if train_score < underfit_threshold and cv_score < underfit_threshold:
        return "Potential underfitting (both train and CV R2 are low)"
    if gap > overfit_gap_threshold:
        return "Potential overfitting (notable gap between train R2 and CV R2)"
    if cv_score < underfit_threshold or cv_std > cv_std_threshold:
        return "Poor generalization (low or unstable CV R2 across folds)"
    return "Well-generalized fit (high and consistent train and CV R2)"


def evaluate_regression_metrics(y_true, y_pred) -> dict:
    """Compute standard regression evaluation metrics (R2, MAE, RMSE)."""
    try:
        return {
            "r2_score": float(r2_score(y_true, y_pred)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
        }
    except Exception as e:
        raise CustomException(e, sys)


def _build_search_param_grid(estimator, raw_params: dict | None) -> dict:
    """Prefix hyperparameter keys with the final Pipeline step name when tuning a Pipeline."""
    params = raw_params or {}
    if not isinstance(params, dict):
        raise ValueError(f"Hyperparameter grid must be a mapping, got {type(params).__name__}")

    if isinstance(estimator, Pipeline):
        final_step_name = estimator.steps[-1][0]
        return {
            (key if "__" in key else f"{final_step_name}__{key}"): values
            for key, values in params.items()
        }
    return dict(params)


def evaluate_models(
    X_train,
    y_train,
    models: dict,
    param_grids: dict,
    cv_splits: int = 5,
    random_state: int = 42,
    n_jobs: int = -1,
) -> dict:
    """Tune and compare candidate models strictly via K-Fold cross-validation on training data."""
    try:
        cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        report = {}

        for model_name, estimator in models.items():
            if model_name not in param_grids:
                raise KeyError(f"Missing hyperparameter configuration for model '{model_name}'")

            search_grid = _build_search_param_grid(estimator, param_grids[model_name])

            grid_search = GridSearchCV(
                estimator=estimator,
                param_grid=search_grid,
                cv=cv,
                scoring="r2",
                n_jobs=n_jobs,
                return_train_score=True,
                refit=True,
            )
            grid_search.fit(X_train, y_train)

            best_idx = grid_search.best_index_
            mean_train_r2 = float(grid_search.cv_results_["mean_train_score"][best_idx])
            std_train_r2 = float(grid_search.cv_results_["std_train_score"][best_idx])
            best_cv_r2 = float(grid_search.best_score_)
            std_cv_r2 = float(grid_search.cv_results_["std_test_score"][best_idx])
            train_cv_gap = mean_train_r2 - best_cv_r2

            report[model_name] = {
                "best_cv_score": best_cv_r2,
                "cv_std_score": std_cv_r2,
                "mean_train_score": mean_train_r2,
                "train_std_score": std_train_r2,
                "train_cv_gap": train_cv_gap,
                "fit_diagnosis": diagnose_fit(mean_train_r2, best_cv_r2, std_cv_r2),
                "best_params": grid_search.best_params_,
                "best_estimator": grid_search.best_estimator_,
            }

        return report

    except Exception as e:
        raise CustomException(e, sys)
