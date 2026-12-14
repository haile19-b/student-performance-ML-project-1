
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from exception import CustomException
from logger import logging
from utils import save_object


@dataclass
class DataTransformationConfig:
    pre_processor_obj_file_path: str = os.path.join(
        "artifacts", "preprocessor.pkl"
    )


class DataTransformation:

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_obj(self, X_train):
        try:

            numerical_columns = X_train.select_dtypes(
                include=["number"]
            ).columns

            categorical_columns = X_train.select_dtypes(
                include=["object", "category"]
            ).columns

            # Numerical Pipeline
            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler())
                ]
            )

            # Categorical Pipeline
            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("one_hot_encoder", OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    ))
                ]
            )

            # Combine both pipelines
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_columns),
                    ("cat_pipeline", cat_pipeline, categorical_columns)
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):

        try:

            logging.info("Reading training and testing datasets")

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            target_column_name = "math_score"

            if target_column_name not in train_df.columns or target_column_name not in test_df.columns:
                raise ValueError(f"Target column '{target_column_name}' is missing")

            # Separate input features and target
            input_feature_train_df = train_df.drop(
                columns=[target_column_name]
            )

            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(
                columns=[target_column_name]
            )

            target_feature_test_df = test_df[target_column_name]

            if not input_feature_train_df.columns.equals(
                input_feature_test_df.columns
            ):
                raise ValueError("Training and testing features do not match")

            logging.info("Obtaining preprocessing object")

            preprocessing_obj = self.get_data_transformer_obj(
                input_feature_train_df
            )

            logging.info("Applying preprocessing to training data")

            preprocessed_input_train_feature = (
                preprocessing_obj.fit_transform(input_feature_train_df)
            )

            logging.info("Applying preprocessing to testing data")

            preprocessed_input_test_feature = (
                preprocessing_obj.transform(input_feature_test_df)
            )

            # Combine transformed features with target
            train_arr = np.c_[
                preprocessed_input_train_feature,
                target_feature_train_df.to_numpy()
            ]

            test_arr = np.c_[
                preprocessed_input_test_feature,
                target_feature_test_df.to_numpy()
            ]

            logging.info("Saving preprocessing object")

            save_object(
                file_path=self.data_transformation_config.pre_processor_obj_file_path,
                obj=preprocessing_obj
            )

            logging.info("Data transformation completed successfully")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.pre_processor_obj_file_path
            )

        except Exception as e:
            raise CustomException(e, sys)
