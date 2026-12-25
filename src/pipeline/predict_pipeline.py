from dataclasses import dataclass
import os
import sys

import pandas as pd
from pydantic import BaseModel, Field, field_validator
from sklearn.pipeline import Pipeline

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object


@dataclass
class PredictPipelineConfig:
    model_path: str = os.path.join("artifacts", "model.pkl")
    preprocessor_path: str = os.path.join("artifacts", "preprocessor.pkl")


class CustomData(BaseModel):
    """Validated student input schema for prediction requests."""

    gender: str = Field(..., min_length=1)
    race_ethnicity: str = Field(..., min_length=1)
    parental_level_of_education: str = Field(..., min_length=1)
    lunch: str = Field(..., min_length=1)
    test_preparation_course: str = Field(..., min_length=1)
    reading_score: float = Field(..., ge=0.0, le=100.0)
    writing_score: float = Field(..., ge=0.0, le=100.0)

    @field_validator(
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
        mode="before",
    )
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Field must be a non-empty string")
        return value.strip()

    def get_data_as_data_frame(self) -> pd.DataFrame:
        """Convert validated student attributes into a single-row DataFrame."""
        try:
            custom_data_input_dict = {
                "gender": [self.gender],
                "race_ethnicity": [self.race_ethnicity],
                "parental_level_of_education": [self.parental_level_of_education],
                "lunch": [self.lunch],
                "test_preparation_course": [self.test_preparation_course],
                "reading_score": [self.reading_score],
                "writing_score": [self.writing_score],
            }
            return pd.DataFrame(custom_data_input_dict)
        except Exception as e:
            raise CustomException(e, sys)


class PredictionResponse(BaseModel):
    """Structured API response for predicted math score."""

    predicted_math_score: float


class PredictPipeline:
    """Loads and caches the trained model artifact for single and batch predictions."""

    def __init__(self, config: PredictPipelineConfig | None = None):
        self.config = config or PredictPipelineConfig()
        self._model = None
        self._preprocessor = None

    def load_model(self):
        """Load and cache the fitted model (or full preprocessing+model Pipeline)."""
        try:
            if self._model is None:
                if not os.path.exists(self.config.model_path):
                    raise FileNotFoundError(
                        f"Trained model artifact not found at '{self.config.model_path}'"
                    )
                logging.info("Loading trained model from %s", self.config.model_path)
                self._model = load_object(file_path=self.config.model_path)
            return self._model
        except Exception as e:
            raise CustomException(e, sys)

    def _load_preprocessor(self):
        """Load fallback preprocessor only when serving a standalone non-Pipeline estimator."""
        if self._preprocessor is None:
            if not os.path.exists(self.config.preprocessor_path):
                raise FileNotFoundError(
                    f"Preprocessor artifact not found at '{self.config.preprocessor_path}'"
                )
            self._preprocessor = load_object(file_path=self.config.preprocessor_path)
        return self._preprocessor

    def predict(self, features: pd.DataFrame):
        """Generate predictions from raw feature DataFrames."""
        try:
            model = self.load_model()
            if isinstance(model, Pipeline):
                return model.predict(features)

            preprocessor = self._load_preprocessor()
            data_scaled = preprocessor.transform(features)
            return model.predict(data_scaled)
        except Exception as e:
            raise CustomException(e, sys)

    def predict_one(self, data: CustomData) -> float:
        """Predict math score for a single validated CustomData record."""
        try:
            features_df = data.get_data_as_data_frame()
            predictions = self.predict(features_df)
            return float(predictions[0])
        except Exception as e:
            raise CustomException(e, sys)
