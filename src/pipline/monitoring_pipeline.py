import sys
from typing import Optional, Tuple

import pandas as pd
from pandas import DataFrame

from src.cloud_storage.aws_storage import SimpleStorageService
from src.components.data_drift import DataDrift
from src.entity.artifact_entity import DataDriftArtifact, ModelPusherArtifact
from src.entity.config_entity import DataDriftConfig
from src.exception import MyException
from src.logger import logging
from src.pipline.training_pipeline import TrainPipeline


class MonitoringPipeline:
    def __init__(self, data_drift_config: Optional[DataDriftConfig] = None):
        self.data_drift_config = data_drift_config or DataDriftConfig()

    def load_reference_data(self, reference_path: Optional[str] = None) -> DataFrame:
        """
        Loads the reference data from a local file if one is given, otherwise from S3,
        where it is saved together with the production model.
        """
        try:
            if reference_path is not None:
                return pd.read_csv(reference_path)

            bucket_name = self.data_drift_config.bucket_name
            key = self.data_drift_config.s3_reference_key_path
            storage = SimpleStorageService()
            if not storage.s3_key_path_available(bucket_name=bucket_name, s3_key=key):
                raise FileNotFoundError(f"'{key}' is not in bucket '{bucket_name}'. It is uploaded when a newly "
                                        f"trained model is accepted. You can also pass a local reference file.")
            return storage.read_csv(key, bucket_name)
        except Exception as e:
            raise MyException(e, sys) from e

    def run_pipeline(self, current_path: str, reference_path: Optional[str] = None,
                     retrain: bool = True) -> Tuple[DataDriftArtifact, Optional[ModelPusherArtifact]]:
        """
        Checks the current data for drift and runs the training pipeline when drift is detected.
        Training reads its data from MongoDB and replaces the production model only if the
        new model is better.

        Returns the drift artifact, and the model pusher artifact if a new model was pushed.
        """
        try:
            reference_df = self.load_reference_data(reference_path)
            current_df = pd.read_csv(current_path)
            drift_artifact = DataDrift(self.data_drift_config).initiate_data_drift_detection(
                reference_df=reference_df, current_df=current_df)

            model_pusher_artifact = None
            if drift_artifact.drift_detected and retrain:
                logging.info("Data drift detected. Starting the training pipeline.")
                model_pusher_artifact = TrainPipeline().run_pipeline()
            return drift_artifact, model_pusher_artifact
        except Exception as e:
            raise MyException(e, sys) from e
