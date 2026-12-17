
import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataTransformationConfig:
    pre_processor_obj_file_path: str = os.path.join(
        "artifacts", "preprocessor.pkl"
    )
    target_column_name: str = "math_score"


class DataTransformation:

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_obj(self, X_train):
        try:
            numerical_columns = list(
                X_train.select_dtypes(include=["number"]).columns
            )
            categorical_columns = list(
                X_train.select_dtypes(include=["object", "category", "string"]).columns
            )

            # Numerical Pipeline
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )

            # Categorical Pipeline
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "one_hot_encoder",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False,
                        ),
                    ),
                ]
            )

            # Combine both pipelines without fitting so CV folds stay leak-free
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_columns),
                    ("cat_pipeline", cat_pipeline, categorical_columns),
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        """Load train/test splits, validate schema, and return raw splits with an unfitted preprocessor."""
        try:
            logging.info("Reading training and testing datasets")

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            target_column_name = self.data_transformation_config.target_column_name

            if target_column_name not in train_df.columns or target_column_name not in test_df.columns:
                raise ValueError(f"Target column '{target_column_name}' is missing")

            feature_columns_train = train_df.drop(columns=[target_column_name]).columns
            feature_columns_test = test_df.drop(columns=[target_column_name]).columns

            if not feature_columns_train.equals(feature_columns_test):
                raise ValueError("Training and testing features do not match")

            logging.info("Building unfitted preprocessing ColumnTransformer for CV Pipeline")

            preprocessing_obj = self.get_data_transformer_obj(
                train_df.drop(columns=[target_column_name])
            )

            logging.info("Data transformation preparation completed without pre-CV fitting")

            return (
                train_df,
                test_df,
                preprocessing_obj,
            )

        except Exception as e:
            raise CustomException(e, sys)
