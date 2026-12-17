import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exception import CustomException
from src.logger import logging
from src.utils import (
    evaluate_models,
    evaluate_regression_metrics,
    load_yaml_config,
    save_object,
)


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")
    preprocessor_file_path: str = os.path.join("artifacts", "preprocessor.pkl")
    model_params_config_path: str = os.path.join("config", "model_params.yaml")
    min_acceptable_cv_r2: float = 0.6
    cv_splits: int = 5
    random_state: int = 42


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig | None = None):
        self.model_trainer_config = config or ModelTrainerConfig()

    def _get_candidate_models(self) -> dict:
        """Instantiate candidate regression estimators with fixed random seeds."""
        random_state = self.model_trainer_config.random_state
        return {
            "Decision Tree": DecisionTreeRegressor(random_state=random_state),
            "Random Forest": RandomForestRegressor(random_state=random_state, n_jobs=1),
            "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
            "Linear Regression": LinearRegression(),
            "XGBoost": XGBRegressor(
                random_state=random_state,
                n_jobs=1,
                verbosity=0,
            ),
            "CatBoost": CatBoostRegressor(
                random_seed=random_state,
                verbose=False,
                allow_writing_files=False,
                thread_count=1,
            ),
            "AdaBoost": AdaBoostRegressor(random_state=random_state),
        }

    @staticmethod
    def _validate_model_param_alignment(models: dict, param_grids: dict) -> None:
        """Ensure configured parameter grids match the registered candidate models 1-to-1."""
        missing_in_config = set(models) - set(param_grids)
        missing_in_models = set(param_grids) - set(models)
        if missing_in_config or missing_in_models:
            raise ValueError(
                "Mismatch between candidate models and YAML config. "
                f"Missing in YAML: {sorted(missing_in_config)}; "
                f"Missing in Python models: {sorted(missing_in_models)}"
            )

    @staticmethod
    def _separate_features_and_target(train_data, test_data, target_column: str | None = None):
        """Split train/test inputs into (X_train, y_train, X_test, y_test) for arrays or DataFrames."""
        if isinstance(train_data, np.ndarray) and isinstance(test_data, np.ndarray):
            if train_data.ndim != 2 or test_data.ndim != 2:
                raise ValueError("Expected 2D NumPy arrays for training and testing datasets")
            if train_data.shape[1] < 2 or test_data.shape[1] != train_data.shape[1]:
                raise ValueError("Training and testing arrays must have >= 2 columns and matching width")

            return (
                train_data[:, :-1],
                train_data[:, -1],
                test_data[:, :-1],
                test_data[:, -1],
            )

        if isinstance(train_data, pd.DataFrame) and isinstance(test_data, pd.DataFrame):
            if not target_column:
                raise ValueError("target_column must be specified when passing DataFrames")
            if target_column not in train_data.columns or target_column not in test_data.columns:
                raise ValueError(f"Target column '{target_column}' not found in datasets")

            return (
                train_data.drop(columns=[target_column]),
                train_data[target_column],
                test_data.drop(columns=[target_column]),
                test_data[target_column],
            )

        raise TypeError("train_data and test_data must both be 2D NumPy arrays or pandas DataFrames")

    @staticmethod
    def _build_pipeline_estimators(models: dict, preprocessor) -> dict:
        """Wrap each estimator in a Pipeline with a fresh preprocessor clone for leak-free CV."""
        if preprocessor is None:
            return models
        return {
            name: Pipeline(
                steps=[
                    ("preprocessor", clone(preprocessor)),
                    ("regressor", model),
                ]
            )
            for name, model in models.items()
        }

    def initiate_model_trainer(
        self,
        train_data,
        test_data,
        preprocessor=None,
        target_column: str = "math_score",
    ) -> dict:
        """Tune candidate models via CV, select by CV R2, evaluate once on test data, and save best model."""
        try:
            logging.info("Separating features and target variable")
            X_train, y_train, X_test, y_test = self._separate_features_and_target(
                train_data, test_data, target_column=target_column
            )

            param_grids = load_yaml_config(self.model_trainer_config.model_params_config_path)
            base_models = self._get_candidate_models()
            self._validate_model_param_alignment(base_models, param_grids)

            candidate_estimators = self._build_pipeline_estimators(base_models, preprocessor)

            logging.info("Starting GridSearchCV model evaluation across candidate models")
            model_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                models=candidate_estimators,
                param_grids=param_grids,
                cv_splits=self.model_trainer_config.cv_splits,
                random_state=self.model_trainer_config.random_state,
                n_jobs=-1,
            )

            for name, stats in model_report.items():
                logging.info(
                    "Model=%s | Train R2=%.4f | CV R2=%.4f (+/- %.4f) | Gap=%.4f | %s",
                    name,
                    stats["mean_train_score"],
                    stats["best_cv_score"],
                    stats["cv_std_score"],
                    stats["train_cv_gap"],
                    stats["fit_diagnosis"],
                )

            best_model_name = max(
                model_report,
                key=lambda name: model_report[name]["best_cv_score"],
            )
            best_result = model_report[best_model_name]
            best_cv_score = best_result["best_cv_score"]
            best_params = best_result["best_params"]
            best_estimator = best_result["best_estimator"]

            if best_cv_score < self.model_trainer_config.min_acceptable_cv_r2:
                raise CustomException(
                    f"No acceptable model found: best CV R2 ({best_cv_score:.4f}) is below "
                    f"threshold ({self.model_trainer_config.min_acceptable_cv_r2:.4f})",
                    sys,
                )

            logging.info(
                "Selected best model via CV: %s | CV R2=%.4f | Params=%s",
                best_model_name,
                best_cv_score,
                best_params,
            )

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_estimator,
            )

            if isinstance(best_estimator, Pipeline) and "preprocessor" in best_estimator.named_steps:
                save_object(
                    file_path=self.model_trainer_config.preprocessor_file_path,
                    obj=best_estimator.named_steps["preprocessor"],
                )

            # Held-out test evaluation performed once on the already-refitted best_estimator_
            y_test_pred = best_estimator.predict(X_test)
            test_metrics = evaluate_regression_metrics(y_test, y_test_pred)

            logging.info(
                "Final test evaluation (%s): R2=%.4f | MAE=%.4f | RMSE=%.4f",
                best_model_name,
                test_metrics["r2_score"],
                test_metrics["mae"],
                test_metrics["rmse"],
            )

            comparison_summary = {
                name: {
                    "mean_train_score": stats["mean_train_score"],
                    "best_cv_score": stats["best_cv_score"],
                    "cv_std_score": stats["cv_std_score"],
                    "train_cv_gap": stats["train_cv_gap"],
                    "fit_diagnosis": stats["fit_diagnosis"],
                    "best_params": stats["best_params"],
                }
                for name, stats in model_report.items()
            }

            return {
                "best_model_name": best_model_name,
                "best_params": best_params,
                "best_cv_score": best_cv_score,
                "test_metrics": test_metrics,
                "model_comparison": comparison_summary,
                "trained_model_path": self.model_trainer_config.trained_model_file_path,
            }

        except Exception as e:
            raise CustomException(e, sys)
