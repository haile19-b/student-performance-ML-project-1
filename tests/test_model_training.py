import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.components.model_trainer import ModelTrainer, ModelTrainerConfig
from src.exception import CustomException
from src.utils import evaluate_models, load_object, load_yaml_config


def test_yaml_config_matches_candidate_models():
    trainer = ModelTrainer()
    models = trainer._get_candidate_models()
    param_grids = load_yaml_config(trainer.model_trainer_config.model_params_config_path)

    assert set(models.keys()) == set(param_grids.keys())
    expected_models = {
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "Linear Regression",
        "XGBoost",
        "CatBoost",
        "AdaBoost",
    }
    assert set(models.keys()) == expected_models


def test_separate_features_and_target_2d_arrays():
    train_arr = np.array([[1.0, 2.0, 10.0], [3.0, 4.0, 20.0]])
    test_arr = np.array([[5.0, 6.0, 30.0]])

    X_train, y_train, X_test, y_test = ModelTrainer._separate_features_and_target(
        train_arr, test_arr
    )

    assert X_train.shape == (2, 2)
    assert y_train.shape == (2,)
    assert X_test.shape == (1, 2)
    assert y_test.shape == (1,)
    np.testing.assert_array_equal(X_test, np.array([[5.0, 6.0]]))
    np.testing.assert_array_equal(y_test, np.array([30.0]))


def test_separate_features_and_target_dataframes():
    train_df = pd.DataFrame(
        {"gender": ["female", "male"], "reading_score": [70, 80], "math_score": [72, 82]}
    )
    test_df = pd.DataFrame(
        {"gender": ["female"], "reading_score": [75], "math_score": [76]}
    )

    X_train, y_train, X_test, y_test = ModelTrainer._separate_features_and_target(
        train_df, test_df, target_column="math_score"
    )

    assert list(X_train.columns) == ["gender", "reading_score"]
    assert list(X_test.columns) == ["gender", "reading_score"]
    assert y_train.tolist() == [72, 82]
    assert y_test.tolist() == [76]


def test_evaluate_models_returns_cv_and_train_diagnostics():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 3))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(scale=0.1, size=60)

    models = {"Linear Regression": LinearRegression()}
    param_grids = {"Linear Regression": {"fit_intercept": [True, False]}}

    report = evaluate_models(
        X_train=X,
        y_train=y,
        models=models,
        param_grids=param_grids,
        cv_splits=5,
        random_state=42,
        n_jobs=1,
    )

    res = report["Linear Regression"]
    assert res["best_cv_score"] > 0.95
    assert res["mean_train_score"] > 0.95
    assert "train_cv_gap" in res
    assert "fit_diagnosis" in res
    assert res["best_params"] in [{"fit_intercept": True}, {"fit_intercept": False}]
    check_is_fitted(res["best_estimator"])


def test_model_trainer_pipeline_saves_fitted_model(tmp_path):
    rng = np.random.default_rng(42)
    n_train, n_test = 80, 20

    def make_df(n):
        reading = rng.integers(40, 100, size=n)
        writing = rng.integers(40, 100, size=n)
        gender = rng.choice(["female", "male"], size=n)
        math = 0.5 * reading + 0.5 * writing + np.where(gender == "male", 3.0, 0.0)
        return pd.DataFrame(
            {
                "gender": gender,
                "reading_score": reading,
                "writing_score": writing,
                "math_score": math,
            }
        )

    train_df = make_df(n_train)
    test_df = make_df(n_test)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["reading_score", "writing_score"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["gender"]),
        ]
    )

    yaml_path = tmp_path / "model_params.yaml"
    yaml_path.write_text("Linear Regression: {}\n", encoding="utf-8")

    model_path = tmp_path / "model.pkl"
    preproc_path = tmp_path / "preprocessor.pkl"

    config = ModelTrainerConfig(
        trained_model_file_path=str(model_path),
        preprocessor_file_path=str(preproc_path),
        model_params_config_path=str(yaml_path),
        min_acceptable_cv_r2=0.6,
        cv_splits=5,
        random_state=42,
    )
    trainer = ModelTrainer(config=config)
    trainer._get_candidate_models = lambda: {"Linear Regression": LinearRegression()}

    results = trainer.initiate_model_trainer(
        train_data=train_df,
        test_data=test_df,
        preprocessor=preprocessor,
        target_column="math_score",
    )

    assert results["best_model_name"] == "Linear Regression"
    assert results["best_cv_score"] > 0.99
    assert results["test_metrics"]["r2_score"] > 0.99
    assert "mae" in results["test_metrics"]
    assert "rmse" in results["test_metrics"]

    saved_pipeline = load_object(str(model_path))
    assert isinstance(saved_pipeline, Pipeline)
    check_is_fitted(saved_pipeline)
    preds = saved_pipeline.predict(test_df.drop(columns=["math_score"]))
    assert preds.shape == (n_test,)


def test_model_trainer_raises_when_below_threshold(tmp_path):
    rng = np.random.default_rng(7)
    train_arr = np.column_stack([rng.normal(size=(40, 2)), rng.normal(size=40)])
    test_arr = np.column_stack([rng.normal(size=(10, 2)), rng.normal(size=10)])

    yaml_path = tmp_path / "model_params.yaml"
    yaml_path.write_text("Linear Regression: {}\n", encoding="utf-8")

    config = ModelTrainerConfig(
        trained_model_file_path=str(tmp_path / "model.pkl"),
        preprocessor_file_path=str(tmp_path / "preprocessor.pkl"),
        model_params_config_path=str(yaml_path),
        min_acceptable_cv_r2=0.9,
        cv_splits=5,
        random_state=42,
    )
    trainer = ModelTrainer(config=config)
    trainer._get_candidate_models = lambda: {"Linear Regression": LinearRegression()}

    with pytest.raises(CustomException):
        trainer.initiate_model_trainer(train_arr, test_arr)
