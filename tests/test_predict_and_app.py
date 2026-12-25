from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from pydantic import ValidationError
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app import StudentPerformanceApp
from src.exception import CustomException
from src.pipeline.predict_pipeline import (
    CustomData,
    PredictPipeline,
    PredictPipelineConfig,
)
from src.utils import save_object


def _create_dummy_pipeline_artifact(tmp_path):
    train_df = pd.DataFrame(
        {
            "gender": ["female", "male", "female", "male"],
            "race_ethnicity": ["group A", "group B", "group C", "group D"],
            "parental_level_of_education": [
                "bachelor's degree",
                "some college",
                "master's degree",
                "high school",
            ],
            "lunch": ["standard", "free/reduced", "standard", "standard"],
            "test_preparation_course": ["none", "completed", "completed", "none"],
            "reading_score": [70.0, 80.0, 90.0, 60.0],
            "writing_score": [75.0, 85.0, 88.0, 55.0],
        }
    )
    # Deliberately asymmetric weights on reading_score vs writing_score to catch field swaps
    y = 0.8 * train_df["reading_score"] + 0.2 * train_df["writing_score"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["reading_score", "writing_score"]),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [
                    "gender",
                    "race_ethnicity",
                    "parental_level_of_education",
                    "lunch",
                    "test_preparation_course",
                ],
            ),
        ]
    )
    pipe = Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])
    pipe.fit(train_df, y)

    model_path = tmp_path / "model.pkl"
    save_object(str(model_path), pipe)
    return model_path


def test_custom_data_validation_and_dataframe_conversion():
    data = CustomData(
        gender=" female ",
        race_ethnicity="group B",
        parental_level_of_education="bachelor's degree",
        lunch="standard",
        test_preparation_course="none",
        reading_score=72,
        writing_score=74,
    )
    df = data.get_data_as_data_frame()

    assert list(df.columns) == [
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
        "reading_score",
        "writing_score",
    ]
    assert df.loc[0, "gender"] == "female"
    assert df.loc[0, "reading_score"] == 72.0
    assert df.loc[0, "writing_score"] == 74.0

    with pytest.raises(ValidationError):
        CustomData(
            gender="female",
            race_ethnicity="group B",
            parental_level_of_education="bachelor's degree",
            lunch="standard",
            test_preparation_course="none",
            reading_score=105,
            writing_score=74,
        )


def test_predict_pipeline_with_saved_pipeline_artifact(tmp_path):
    model_path = _create_dummy_pipeline_artifact(tmp_path)
    pipeline = PredictPipeline(PredictPipelineConfig(model_path=str(model_path)))

    sample = CustomData(
        gender="female",
        race_ethnicity="group B",
        parental_level_of_education="bachelor's degree",
        lunch="standard",
        test_preparation_course="none",
        reading_score=80,
        writing_score=70,
    )
    pred = pipeline.predict_one(sample)
    assert isinstance(pred, float)
    assert np.isfinite(pred)


def test_predict_pipeline_raises_custom_exception_when_missing(tmp_path):
    pipeline = PredictPipeline(
        PredictPipelineConfig(model_path=str(tmp_path / "missing.pkl"))
    )
    with pytest.raises(CustomException):
        pipeline.load_model()


def test_fastapi_routes_html_and_json_endpoints(tmp_path):
    model_path = _create_dummy_pipeline_artifact(tmp_path)
    pipeline = PredictPipeline(PredictPipelineConfig(model_path=str(model_path)))
    web_app = StudentPerformanceApp(predict_pipeline=pipeline).app

    with TestClient(web_app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "/predictdata" in index_resp.text

        form_get_resp = client.get("/predictdata")
        assert form_get_resp.status_code == 200
        assert 'action="http://testserver/predictdata"' in form_get_resp.text
        assert "THE prediction is" not in form_get_resp.text

        form_post_resp = client.post(
            "/predictdata",
            data={
                "gender": "female",
                "ethnicity": "group B",
                "parental_level_of_education": "bachelor's degree",
                "lunch": "standard",
                "test_preparation_course": "none",
                "reading_score": "90",
                "writing_score": "50",
            },
        )
        assert form_post_resp.status_code == 200
        assert "THE prediction is" in form_post_resp.text

        api_resp = client.post(
            "/api/predict",
            json={
                "gender": "female",
                "race_ethnicity": "group B",
                "parental_level_of_education": "bachelor's degree",
                "lunch": "standard",
                "test_preparation_course": "none",
                "reading_score": 90,
                "writing_score": 50,
            },
        )
        assert api_resp.status_code == 200
        api_pred = api_resp.json()["predicted_math_score"]
        assert str(api_pred) in form_post_resp.text

        invalid_resp = client.post(
            "/api/predict",
            json={
                "gender": "female",
                "race_ethnicity": "group B",
                "parental_level_of_education": "bachelor's degree",
                "lunch": "standard",
                "test_preparation_course": "none",
                "reading_score": -5,
                "writing_score": 50,
            },
        )
        assert invalid_resp.status_code == 422


def test_fastapi_with_real_trained_artifact():
    from app import app

    with TestClient(app) as client:
        resp = client.post(
            "/api/predict",
            json={
                "gender": "female",
                "race_ethnicity": "group B",
                "parental_level_of_education": "bachelor's degree",
                "lunch": "standard",
                "test_preparation_course": "none",
                "reading_score": 72,
                "writing_score": 74,
            },
        )
        assert resp.status_code == 200
        score = resp.json()["predicted_math_score"]
        assert 0.0 <= score <= 100.0
