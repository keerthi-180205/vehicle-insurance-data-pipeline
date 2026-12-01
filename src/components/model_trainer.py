import sys
from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score

from src.exception import MyException
from src.logger import logging
from src.utils.main_utils import load_numpy_array_data, load_object, save_object
from src.entity.config_entity import ModelTrainerConfig
from src.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact, ClassificationMetricArtifact
from src.entity.estimator import MyModel

class ModelTrainer:
    def __init__(self, data_transformation_artifact: DataTransformationArtifact,
                 model_trainer_config: ModelTrainerConfig):
        """
        :param data_transformation_artifact: Output reference of data transformation artifact stage
        :param model_trainer_config: Configuration for model training
        """
        self.data_transformation_artifact = data_transformation_artifact
        self.model_trainer_config = model_trainer_config

    @staticmethod
    def find_best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
        """
        Returns the probability threshold that gives the highest F1 score.
        A row is predicted positive when its probability is >= the threshold.
        """
        precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
        # The last precision/recall pair has no matching threshold
        precision, recall = precision[:-1], recall[:-1]
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        return float(thresholds[np.argmax(f1)])

    def get_model_object_and_report(self, train: np.array, valid: np.array) -> Tuple[object, ClassificationMetricArtifact]:
        """
        Method Name :   get_model_object_and_report
        Description :   This function trains a RandomForestClassifier with specified parameters,
                        then picks the decision threshold on the validation data

        Output      :   Returns trained model object and its validation metric artifact
        On Failure  :   Write an exception log and then raise an exception
        """
        try:
            logging.info("Training RandomForestClassifier with specified parameters")

            # Splitting the train and validation data into features and target variables
            x_train, y_train, x_valid, y_valid = train[:, :-1], train[:, -1], valid[:, :-1], valid[:, -1]

            # Initialize RandomForestClassifier with specified parameters
            model = RandomForestClassifier(
                n_estimators = self.model_trainer_config._n_estimators,
                min_samples_split = self.model_trainer_config._min_samples_split,
                min_samples_leaf = self.model_trainer_config._min_samples_leaf,
                max_depth = self.model_trainer_config._max_depth,
                criterion = self.model_trainer_config._criterion,
                random_state = self.model_trainer_config._random_state
            )

            # Fit the model
            logging.info("Model training going on...")
            model.fit(x_train, y_train)
            logging.info("Model training done.")

            # Threshold and metrics come from validation data, which has the real class balance
            probabilities = model.predict_proba(x_valid)[:, 1]
            threshold = self.find_best_threshold(y_valid, probabilities)
            y_pred = (probabilities >= threshold).astype(int)

            # Creating metric artifact
            metric_artifact = ClassificationMetricArtifact(
                f1_score=f1_score(y_valid, y_pred),
                precision_score=precision_score(y_valid, y_pred),
                recall_score=recall_score(y_valid, y_pred),
                decision_threshold=threshold
            )
            return model, metric_artifact

        except Exception as e:
            raise MyException(e, sys) from e

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        logging.info("Entered initiate_model_trainer method of ModelTrainer class")
        """
        Method Name :   initiate_model_trainer
        Description :   This function initiates the model training steps

        Output      :   Returns model trainer artifact
        On Failure  :   Write an exception log and then raise an exception
        """
        try:
            print("------------------------------------------------------------------------------------------------")
            print("Starting Model Trainer Component")
            # Load transformed train and validation data
            train_arr = load_numpy_array_data(file_path=self.data_transformation_artifact.transformed_train_file_path)
            valid_arr = load_numpy_array_data(file_path=self.data_transformation_artifact.transformed_valid_file_path)
            logging.info("train and validation data loaded")

            # Train model and get metrics
            trained_model, metric_artifact = self.get_model_object_and_report(train=train_arr, valid=valid_arr)
            logging.info(f"Validation metrics: {metric_artifact}")

            # Load preprocessing object
            preprocessing_obj = load_object(file_path=self.data_transformation_artifact.transformed_object_file_path)
            logging.info("Preprocessing obj loaded.")

            # Check if the model's validation F1 score meets the expected minimum
            if metric_artifact.f1_score < self.model_trainer_config.expected_f1_score:
                raise Exception(f"Validation F1 score {metric_artifact.f1_score:.4f} is below the minimum "
                                f"{self.model_trainer_config.expected_f1_score}")

            # Save the final model object that includes both preprocessing and the trained model
            my_model = MyModel(preprocessing_object=preprocessing_obj, trained_model_object=trained_model,
                               threshold=metric_artifact.decision_threshold)
            save_object(self.model_trainer_config.trained_model_file_path, my_model)
            logging.info("Saved final model object that includes both preprocessing and the trained model")

            # Create and return the ModelTrainerArtifact
            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metric_artifact,
            )
            logging.info(f"Model trainer artifact: {model_trainer_artifact}")
            return model_trainer_artifact

        except Exception as e:
            raise MyException(e, sys) from e
