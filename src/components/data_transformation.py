import sys
import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer

from src.constants import TARGET_COLUMN, SCHEMA_FILE_PATH
from src.entity.config_entity import DataTransformationConfig
from src.entity.artifact_entity import DataTransformationArtifact, DataIngestionArtifact, DataValidationArtifact
from src.exception import MyException
from src.logger import logging
from src.utils.feature_utils import encode_features
from src.utils.main_utils import save_object, save_numpy_array_data, read_yaml_file


class DataTransformation:
    def __init__(self, data_ingestion_artifact: DataIngestionArtifact,
                 data_transformation_config: DataTransformationConfig,
                 data_validation_artifact: DataValidationArtifact):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_transformation_config = data_transformation_config
            self.data_validation_artifact = data_validation_artifact
            self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
        except Exception as e:
            raise MyException(e, sys)

    @staticmethod
    def read_data(file_path) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise MyException(e, sys)

    def get_data_transformer_object(self) -> Pipeline:
        """
        Creates and returns the preprocessing pipeline that scales the encoded features.
        """
        logging.info("Entered get_data_transformer_object method of DataTransformation class")

        try:
            # Initialize transformers
            numeric_transformer = StandardScaler()
            min_max_scaler = MinMaxScaler()
            logging.info("Transformers Initialized: StandardScaler-MinMaxScaler")

            # Load schema configurations
            num_features = self._schema_config['num_features']
            mm_columns = self._schema_config['mm_columns']
            logging.info("Cols loaded from schema.")

            # Creating preprocessor pipeline
            preprocessor = ColumnTransformer(
                transformers=[
                    ("StandardScaler", numeric_transformer, num_features),
                    ("MinMaxScaler", min_max_scaler, mm_columns)
                ],
                remainder='passthrough'  # Leaves other columns as they are
            )

            # Wrapping everything in a single pipeline
            final_pipeline = Pipeline(steps=[("Preprocessor", preprocessor)])
            logging.info("Final Pipeline Ready!!")
            logging.info("Exited get_data_transformer_object method of DataTransformation class")
            return final_pipeline

        except Exception as e:
            logging.exception("Exception occurred in get_data_transformer_object method of DataTransformation class")
            raise MyException(e, sys) from e

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        """
        Initiates the data transformation component for the pipeline.

        Only the training set is used here. It is divided into a training part, which
        is resampled to balance the classes, and a validation part, which keeps the
        real class balance. The test set is left untouched for model evaluation.
        """
        try:
            logging.info("Data Transformation Started !!!")
            if not self.data_validation_artifact.validation_status:
                raise Exception(self.data_validation_artifact.message)

            train_df = self.read_data(file_path=self.data_ingestion_artifact.trained_file_path)
            logging.info("Train data loaded")

            input_features = encode_features(train_df.drop(columns=[TARGET_COLUMN]))
            target = train_df[TARGET_COLUMN]

            x_train, x_valid, y_train, y_valid = train_test_split(
                input_features, target,
                test_size=self.data_transformation_config.validation_split_ratio,
                stratify=target,
                random_state=self.data_transformation_config.random_state
            )
            logging.info(f"Train-validation split done: train={len(x_train)}, validation={len(x_valid)}")

            logging.info("Starting data transformation")
            preprocessor = self.get_data_transformer_object()
            x_train_arr = preprocessor.fit_transform(x_train)
            x_valid_arr = preprocessor.transform(x_valid)
            logging.info("Transformation done end to end to train and validation df.")

            logging.info("Applying SMOTEENN to the training data to handle the imbalanced dataset.")
            smt = SMOTEENN(sampling_strategy="minority",
                           random_state=self.data_transformation_config.random_state)
            x_train_final, y_train_final = smt.fit_resample(x_train_arr, y_train)
            logging.info("SMOTEENN applied to training data.")

            train_arr = np.c_[x_train_final, np.array(y_train_final)]
            valid_arr = np.c_[x_valid_arr, np.array(y_valid)]
            logging.info("feature-target concatenation done for train and validation data.")

            save_object(self.data_transformation_config.transformed_object_file_path, preprocessor)
            save_numpy_array_data(self.data_transformation_config.transformed_train_file_path, array=train_arr)
            save_numpy_array_data(self.data_transformation_config.transformed_valid_file_path, array=valid_arr)
            logging.info("Saving transformation object and transformed files.")

            logging.info("Data transformation completed successfully")
            return DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_valid_file_path=self.data_transformation_config.transformed_valid_file_path
            )

        except Exception as e:
            raise MyException(e, sys) from e
