import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exception import CustomException


class TrainPipeline:
    """End-to-end training pipeline: ingestion -> transformation setup -> CV model training."""

    def run(self) -> dict:
        try:
            ingestion = DataIngestion()
            train_path, test_path = ingestion.initiate_data_ingestion()

            transformation = DataTransformation()
            train_df, test_df, preprocessor = transformation.initiate_data_transformation(
                train_path, test_path
            )

            trainer = ModelTrainer()
            results = trainer.initiate_model_trainer(
                train_data=train_df,
                test_data=test_df,
                preprocessor=preprocessor,
                target_column=transformation.data_transformation_config.target_column_name,
            )
            return results
        except Exception as e:
            raise CustomException(e, sys)


def print_training_report(results: dict) -> None:
    """Print a readable summary of CV model comparison and final held-out test metrics."""
    print("\n=== Cross-Validation Model Comparison (Train vs. 5-Fold CV R2) ===")
    for name, stats in sorted(
        results["model_comparison"].items(),
        key=lambda item: item[1]["best_cv_score"],
        reverse=True,
    ):
        print(
            f"- {name:20s} | Train R2: {stats['mean_train_score']:.4f} "
            f"| CV R2: {stats['best_cv_score']:.4f} (+/- {stats['cv_std_score']:.4f}) "
            f"| Gap: {stats['train_cv_gap']:+.4f} | {stats['fit_diagnosis']}"
        )

    print("\n=== Selected Model (Chosen Strictly by CV Score) ===")
    print(f"Best Model:       {results['best_model_name']}")
    print(f"Best CV R2:       {results['best_cv_score']:.4f}")
    print(f"Best Parameters:  {results['best_params']}")

    test_metrics = results["test_metrics"]
    print("\n=== Final Held-Out Test Evaluation ===")
    print(f"Test R2:          {test_metrics['r2_score']:.4f}")
    print(f"Test MAE:         {test_metrics['mae']:.4f}")
    print(f"Test RMSE:        {test_metrics['rmse']:.4f}")
    print(f"Saved Model Path: {results['trained_model_path']}")


if __name__ == "__main__":
    pipeline = TrainPipeline()
    training_results = pipeline.run()
    print_training_report(training_results)
